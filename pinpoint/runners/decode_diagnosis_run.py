import argparse, gc, json, os, re, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

PREFILL_ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")
ARM_B = "fast_big96_R16"
STEP_EV, STEP_WALL = [], []
USE_EVENTS = True
CHUNKS = []


def jwrite(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def make_decode_ev(L, torch):
    def _decode_ev(G, first, steps, eos=None, timed=False, keep_logits=False, forced=None):
        toks, times, logits = [first], [], []
        G.tok[0] = first
        if eos is not None and first in eos:
            return dict(tokens=toks, times=times, logits=logits, finish="stop")
        finish = "length"
        for i in range(steps - 1):
            if timed:
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                w0 = time.perf_counter()
                e0.record()
            G.step()
            if timed:
                e1.record()
                torch.cuda.synchronize()
                w1 = time.perf_counter()
                ev = float(e0.elapsed_time(e1))
                times.append(ev / 1e3)
                STEP_EV.append(ev)
                STEP_WALL.append((w1 - w0) * 1e3)
            if keep_logits:
                logits.append(G.logits_out[0].to(torch.float32).cpu())
            t = int(G.tok[0])
            if forced is not None and i + 1 < len(forced):
                G.tok[0] = forced[i + 1]
                t = forced[i + 1]
            toks.append(t)
            if eos is not None and t in eos:
                finish = "stop"
                break
        return dict(tokens=toks, times=times, logits=logits, finish=finish)
    return _decode_ev


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


def refresh_parts_bench(S, spec, nsel, L, FAST, FASTREF, reps=3):
    torch = L.torch
    G = S.G
    last = FAST.last_rows(spec)
    sel, pak = [], []
    tops = {}
    for _ in range(reps):
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True); e3 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for lid, st in G.st.items():
            tops[lid] = FAST.fused_select_fast(st._gq_qring, st.Kd[0], st.cld, st._gq_nblk, nsel=nsel, last=last)
        e1.record(); e2.record()
        for lid, st in G.st.items():
            FASTREF.pack_exact(st, tops[lid], nsel=nsel)
        e3.record()
        torch.cuda.synchronize()
        sel.append(float(e0.elapsed_time(e1))); pak.append(float(e2.elapsed_time(e3)))
    return dict(select_ms_per_event=pct(sel, 50), pack_ms_per_event=pct(pak, 50), select_reps=sel, pack_reps=pak, layers=len(G.st))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--groups-json", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=None, help="ref_tokens_lq.json (A/B token ids of the LQ rows)")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--max-dumps", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from pinpoint.runners import exact_vs_pointpref_run as D2
    cases = D2.read_group(a.groups_json, a.group)
    todo = D2.pending(a.out, cases)
    print(f"[diag] group {a.group}: {len(cases)} cases, {len(todo)} pending", flush=True)
    if not todo:
        print("[diag] ZZFINISHEDZZ", flush=True)
        return
    import numpy as np
    from pinpoint.decode import refresh_arms as REFRESH
    from pinpoint.decode import quality_arms as QUALITY
    from pinpoint.decode import fast_refresh_arms as FASTREF
    from pinpoint.decode import fast_arms as FAST
    parsed = FAST.parse_any(ARM_B)
    spec = parsed[1]
    need = FAST.lcap_needed([spec])
    if int(os.environ.get("PINPOINT_LCAP", "0")) < need:
        raise SystemExit(f"PINPOINT_LCAP must be >= {need}")
    from pinpoint.runners import refresh_arm_run as R1
    from pinpoint.runners import session_setup as A
    from pinpoint.decode import harness as ph
    from pinpoint.decode import gpu_loops as L
    from pinpoint.prefill import pointpref_v1 as PPF
    from pinpoint.prefill import pointpref_v2 as PREFILL_V2
    from pinpoint.prefill import pointpref as PREFILL_V3
    from pinpoint.loops import run_guards as DG
    L.MEMLOG.update(path=os.path.join(a.out, f"diag_memory_{a.group}.jsonl"), card="D2DIAG", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "REFRESH_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    L._decode = make_decode_ev(L, torch)
    cj = os.path.join(a.out, f"cases_diag_{a.group}.json")
    json.dump([[t, int(d)] for t, d in cases], open(cj, "w"))
    B = ph.Backend(mods, a.items, cj)
    Sx = L.Session(B, a.max_new, once=True)
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    G = Sx.G
    cap = {}
    _orig = G.prefill_into

    def _pi(b, ids):
        lg = _orig(b, ids)
        cap["logits"] = lg.detach().float().clone()
        return lg
    G.prefill_into = _pi
    try:
        model = G.R.model

        def _pre_hook(mod, args, kwargs):
            e = torch.cuda.Event(enable_timing=True); e.record(); CHUNKS.append([e, None])

        def _post_hook(mod, args, kwargs, out):
            e = torch.cuda.Event(enable_timing=True); e.record()
            if CHUNKS and CHUNKS[-1][1] is None:
                CHUNKS[-1][1] = e
        model.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        model.register_forward_hook(_post_hook, with_kwargs=True)
        print("[diag] chunk timing hooks installed", flush=True)
    except Exception as e:
        print(f"[diag] chunk timing hooks NOT installed: {type(e).__name__}: {e}", flush=True)
    reg = FASTREF.Registry()
    rp = os.path.join(a.out, f"diag_rows_{a.group}.jsonl")
    sp = os.path.join(a.out, f"diag_steps_{a.group}.jsonl")
    stp = os.path.join(a.out, f"diag_stages_{a.group}.jsonl")
    gp = os.path.join(a.out, f"diag_guard_{a.group}.jsonl")
    ckp = os.path.join(a.out, f"diag_check_{a.group}.jsonl")
    ip = os.path.join(a.out, f"diag_identity_{a.group}.jsonl")
    os.makedirs(os.path.join(a.out, "dumps"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "positions"), exist_ok=True)
    ref = json.load(open(a.ref, encoding="utf-8")) if a.ref and os.path.isfile(a.ref) else {}
    classes = {}
    for line in open(a.items, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            classes[(r["task"], int(r["doc_id"]))] = r.get("family")
    digit_ids = {str(d): B.tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)}
    print(f"[diag] digit token ids {digit_ids}", flush=True)

    def prefill(case, pp):
        gc.collect(); torch.cuda.empty_cache()
        PPF.enable(G, False); PREFILL_V2.enable(G, False)
        PREFILL_V3.enable(G, ())
        if pp:
            PREFILL_V2.enable(G, True, mode="slice")
            PREFILL_V3.enable(G, PREFILL_ALL)
        torch.cuda.synchronize()
        del CHUNKS[:]
        w0 = time.perf_counter()
        Sx.prefill(case)
        torch.cuda.synchronize()
        wall = (time.perf_counter() - w0) * 1e3
        chunk_ms = [float(c[0].elapsed_time(c[1])) for c in CHUNKS if c[1] is not None]
        span = float(CHUNKS[0][0].elapsed_time(CHUNKS[-1][1])) if CHUNKS and CHUNKS[-1][1] is not None else None
        st = dict(kind="pointpref_v3" if pp else "exact", prefill_into_ms=Sx.pre_ms, session_prefill_wall_ms=wall, tokenize_ms=Sx.tok_ms,
                  n_chunks=len(chunk_ms), chunk_ms=chunk_ms, chunks_sum_ms=sum(chunk_ms), chunks_span_ms=span,
                  handoff_ms=(None if span is None else Sx.pre_ms - span), outside_prefill_into_ms=wall - Sx.pre_ms,
                  build=(PREFILL_V3.summary() if pp else None), prefill_v2=(PREFILL_V2.summary() if pp else None))
        return Sx.pre_ms, st

    def arm_steps(cid, arm, r, kinds=None, reasons=None, rows=None, warm_k=12):
        out = []
        toks = r["tokens"]
        if rows is None:
            for i, ev in enumerate(STEP_EV):
                row = dict(case_id=cid, arm=arm, i=i, tok_out=toks[i + 1] if i + 1 < len(toks) else None, ev_ms=ev,
                           wall_ms=STEP_WALL[i] if i < len(STEP_WALL) else None)
                if kinds is not None:
                    if i < warm_k:
                        row["phase"] = "dense_warm"
                    else:
                        row["phase"] = "sparse"; row["kind"] = kinds[i - warm_k]; row["reason"] = reasons[i - warm_k] if reasons else None
                else:
                    row["phase"] = "dense"
                out.append(row)
        else:
            for i, ev in enumerate(STEP_EV[:warm_k]):
                out.append(dict(case_id=cid, arm=arm, i=i, phase="dense_warm", tok_out=toks[i + 1], ev_ms=ev, wall_ms=STEP_WALL[i]))
            for x in rows:
                out.append(dict(case_id=cid, arm=arm, i=warm_k + x["j"], phase="sparse", kind=x["kind"], reason=x["reason"], tok_out=x["tok_out"],
                                tok_sparse=x["tok_sparse"], ev_ms=x["ev_ms"], wall_ms=x["wall_ms"], save_ms=x["save_ms"], guard_ms=x["guard_ms"]))
        for x in out:
            jwrite(sp, x)

    def run_guarded(case_id, sep, ids_all):
        S, arm = Sx, ARM_B
        pir = S.pir
        ids = list(G.st)
        mode_ev, key_ev = FAST.event_mode(spec), FAST.event_key(spec)
        nsel = spec["nblocks"]
        if L.PACK_LCAP < QUALITY.pack_width(nsel):
            raise RuntimeError(f"{arm}: PINPOINT_LCAP {L.PACK_LCAP} < pack width {QUALITY.pack_width(nsel)}")
        FAST._SPECS[mode_ev] = spec
        FAST.ensure_fast_buffers(G, nsel)
        keys = {"pin": REFRESH.KEY_PINQ, "refresh": key_ev}

        def cap_(ctx, key, modes):
            c, s, cold = REFRESH._capture(S, key, modes)
            reg.note(key, c, s, cold)
            REFRESH._account(ctx, c, s, cold)

        def pre(ctx):
            for st in G.st.values():
                L.GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
            cap_(ctx, key_ev, REFRESH.uniform_modes(ids, mode_ev))

        del STEP_EV[:]; del STEP_WALL[:]
        ctx = REFRESH._prepare(S, pre)
        if ctx is None:
            return None
        for st in G.st.values():
            L.GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
        cap_(ctx, REFRESH.KEY_PINQ, REFRESH.uniform_modes(ids, REFRESH.PINQ_MODE))

        def dump_cb(j, idx):
            d = {}
            for lid, st in G.st.items():
                P = L.GA.block_mass_dev(st._gq_qring, st.Kd[0], st.cld, st._gq_nblk).float().cpu().numpy()
                d[f"P_{lid}"] = P
                d[f"ids_{lid}"] = st._fast_ids[nsel].to(torch.int32).cpu().numpy()
            d["n_cache"] = np.array([int(next(iter(G.st.values())).cld[0])])
            path = os.path.join(a.out, "dumps", f"{D2.safe_name(case_id)}__trig{idx}.npz")
            np.savez_compressed(path, **d)
            return dict(path=os.path.relpath(path, a.out), step=j, trig=idx)

        plan = lambda sp_, j, last, cur, ntok: QUALITY.plan_step(sp_, j, last, cur, ntok, sep)
        loop = DG.sparse_loop(S, spec, ctx, keys, S.max_new, plan, pir.ensure_graph, torch, USE_EVENTS, pir=pir, guard_ids=set(S.eos),
                              dump_cb=dump_cb, max_dumps=a.max_dumps)
        for st in G.st.values():
            st.mode = REFRESH.DENSE_MODE
        tokens, step_ms, kinds, reasons = loop["tokens"], loop["step_ms"], loop["kinds"], loop["reasons"]
        step_ev = [x["ev_ms"] for x in loop["rows"]]
        sparse_tokens = len(tokens) - (ctx["k"] + 1)
        r = dict(tokens=tokens, route="sparse", sparse_tokens=sparse_tokens, sparse_ran=1 if sparse_tokens >= 1 else 0,
                 dense_warm_ms=sum(ctx["d1"]["times"]), decode_sparse_ms=sum(step_ms), select_ms=ctx["sel_ms"], topin_ms=ctx["topin_ms"],
                 pack_ms=ctx["pack_ms"], switch_ms=ctx["switch_ms"], capture_cold_ms=ctx["cap_cold_ms"],
                 capture_warm_ms=ctx["cap_warm_ms"], step_ms=ctx["d1"]["times"] + step_ms, sparse_step_ms=step_ms,
                 step_kinds=kinds, kind="refresh", R=spec["R"], dense_layers=[], graph_keys=keys)
        st0 = next(iter(G.st.values()))
        r["refresh"] = QUALITY.event_stats(step_ev, kinds, reasons, QUALITY.pack_bytes_per_event(len(ids), st0.Hq, nsel, st0.dh, st0.dv, st0.Kd.element_size()))
        r["refresh"]["variant"] = "fast_" + FAST.event_tag(spec) + "_guard"
        return r, loop, ctx

    first = True
    for task, doc in todo:
        cid = f"{task}|{doc}"
        B.cases_sel = [[task, int(doc)]]
        case = B.case_list()[0]
        if first:
            first = False
            t0 = time.time()
            try:
                _, wst = prefill(case, True)
                jwrite(stp, dict(case_id="warmup_discarded", **wst))
                print(f"[diag] warm-up v3 prefill discarded ({time.time() - t0:.0f} s)", flush=True)
            except Exception as e:
                print(f"[diag] warm-up v3 FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
            t0 = time.time()
            _, wst = prefill(case, False)
            jwrite(stp, dict(case_id="warmup_discarded", **wst))
            print(f"[diag] warm-up exact prefill discarded ({time.time() - t0:.0f} s)", flush=True)
        cls = classes.get((task, int(doc)))
        ok = True
        tcase = time.time()
        sep = set()
        try:
            t0 = time.time()
            prompt_ids = B.tok(B.m["br"].render(B.tok, case["prompt"], False), return_tensors="pt", add_special_tokens=False).input_ids[0].numpy()
            print(f"[diag] {cid}: prompt re-tokenised for item positions ({len(prompt_ids)} tokens, {time.time() - t0:.0f} s)", flush=True)
            answers = {}
            pre_e, st_e = prefill(case, False)
            exact_logits, exact_first = cap["logits"], int(Sx.first)
            jwrite(stp, dict(case_id=cid, **st_e))
            del STEP_EV[:]; del STEP_WALL[:]
            t0 = time.time()
            r = L.run_arm(Sx, "dense_FA3")
            dense_tokens = [int(x) for x in r["tokens"]]
            r.pop("_ids", None)
            mk = R1.make_row(A, L, Sx, "dense_FA3", r, dense_tokens, {})
            rowA = D2.cell_row(cid, task, cls, "exact", "dense_FA3", mk, pre_e,
                               dict(arm_seconds=time.time() - t0, tag="A", stage=dict(prefill=st_e, capture_cold_ms=r["capture_cold_ms"], capture_warm_ms=r["capture_warm_ms"],
                                                                                 steps_ev_n=len(STEP_EV), nrem_end=list(G.nrem), nsink_end=list(G.nsink))))
            jwrite(rp, rowA); arm_steps(cid, "A", r)
            answers["A"] = mk["answer_text"]
            print(f"[diag] {cid} A: F1 {rowA['item_f1']} ntok {rowA['ntok']} T_pre {rowA['T_prefill']:.1f} ms/tok {rowA['ms_per_token']}", flush=True)
            try:
                L._after_arm_graphs(Sx, "dense_FA3")
            except Exception:
                pass
            pre_p, st_p = prefill(case, True)
            d = float((cap["logits"] - exact_logits).abs().max())
            jwrite(ip, dict(case_id=cid, logits_max_abs_diff=d, identical=bool(d == 0.0), first_token_exact=exact_first, first_token_pp=int(Sx.first)))
            jwrite(stp, dict(case_id=cid, **st_p))
            print(f"[diag] {cid} IDENTITY logits max abs diff {d}", flush=True)
            exact_logits = None
            base_extra = dict(identity_logits_maxdiff=d, identity_first_token_equal=bool(int(Sx.first) == exact_first))
            del STEP_EV[:]; del STEP_WALL[:]
            t0 = time.time()
            kind, par = parsed
            rB = FAST.run_fast(Sx, ARM_B, par, sep, reg)
            if rB is None:
                raise RuntimeError("arm B: answer ended inside the warm-up")
            rB.pop("_ids", None)
            mkB = R1.make_row(A, L, Sx, ARM_B, rB, dense_tokens, dict(spec=dict(par), event_key=FAST.event_key(par)))
            parts = refresh_parts_bench(Sx, par, par["nblocks"], L, FAST, FASTREF)
            rowB = D2.cell_row(cid, task, cls, "pointpref", ARM_B, mkB, pre_p,
                               dict(arm_seconds=time.time() - t0, tag="B", prefill_build=st_p["build"], **base_extra,
                                    stage=dict(prefill=st_p, warm_steps_ms=rB["step_ms"][:12], select_ms=rB["select_ms"], topin_ms=rB["topin_ms"], pack_ms=rB["pack_ms"],
                                               switch_ms=rB["switch_ms"], capture_cold_ms=rB["capture_cold_ms"], capture_warm_ms=rB["capture_warm_ms"],
                                               refresh=rB.get("refresh"), refresh_parts=parts, nrem_end=list(G.nrem), nsink_end=list(G.nsink))))
            jwrite(rp, rowB); arm_steps(cid, "B", rB, kinds=rB["step_kinds"], reasons=None)
            answers["B"] = mkB["answer_text"]
            print(f"[diag] {cid} B: F1 {rowB['item_f1']} ntok {rowB['ntok']} refresh {rowB.get('refresh_count')} first_div {rowB['first_div_vs_dense']} "
                  f"ms/tok {rowB['ms_per_token']} parts {parts['select_ms_per_event']:.2f}+{parts['pack_ms_per_event']:.2f} ms", flush=True)
            try:
                L._after_arm_graphs(Sx, ARM_B)
            except Exception:
                pass
            del STEP_EV[:]; del STEP_WALL[:]
            t0 = time.time()
            rC = L.run_arm(Sx, "dense_FA3")
            rC.pop("_ids", None)
            mkC = R1.make_row(A, L, Sx, "dense_FA3", rC, dense_tokens, {})
            rowC = D2.cell_row(cid, task, cls, "pointpref", "dense_FA3", mkC, pre_p,
                               dict(arm_seconds=time.time() - t0, tag="C", prefill_build=st_p["build"], **base_extra,
                                    stage=dict(prefill=st_p, capture_cold_ms=rC["capture_cold_ms"], capture_warm_ms=rC["capture_warm_ms"],
                                               nrem_end=list(G.nrem), nsink_end=list(G.nsink))))
            jwrite(rp, rowC); arm_steps(cid, "C", rC)
            answers["C"] = mkC["answer_text"]
            print(f"[diag] {cid} C: F1 {rowC['item_f1']} ntok {rowC['ntok']} first_div {rowC['first_div_vs_dense']} ms/tok {rowC['ms_per_token']}", flush=True)
            t0 = time.time()
            out = run_guarded(cid, sep, None)
            if out is None:
                raise RuntimeError("arm D: answer ended inside the warm-up")
            rD, loop, ctxD = out
            mkD = R1.make_row(A, L, Sx, ARM_B + "+guard", rD, dense_tokens, dict(spec=dict(par), event_key=FAST.event_key(par)))
            g = loop["guard"]
            rowD = D2.cell_row(cid, task, cls, "pointpref", ARM_B + "+guard", mkD, pre_p,
                               dict(arm_seconds=time.time() - t0, tag="D", prefill_build=st_p["build"], **base_extra,
                                    guard=dict(n_triggers=g["n_triggers"], n_overrides=g["n_overrides"], n_accepted=g["n_accepted"], saver_ms_total=g["saver_ms_total"],
                                               n_saves=g["n_saves"], recheck_ms_total=g["recheck_ms_total"], restore_ms_total=g["restore_ms_total"]),
                                    stage=dict(prefill=st_p, warm_steps_ms=rD["step_ms"][:12], select_ms=rD["select_ms"], topin_ms=rD["topin_ms"], pack_ms=rD["pack_ms"],
                                               switch_ms=rD["switch_ms"], capture_cold_ms=rD["capture_cold_ms"], capture_warm_ms=rD["capture_warm_ms"],
                                               refresh=rD.get("refresh"), nrem_end=list(G.nrem), nsink_end=list(G.nsink))))
            jwrite(rp, rowD); arm_steps(cid, "D", rD, rows=loop["rows"])
            for ev in g["events"]:
                jwrite(gp, dict(case_id=cid, **ev))
            answers["D"] = mkD["answer_text"]
            print(f"[diag] {cid} D: F1 {rowD['item_f1']} ntok {rowD['ntok']} triggers {g['n_triggers']} overrides {g['n_overrides']} accepted {g['n_accepted']} "
                  f"first_div {rowD['first_div_vs_dense']} ms/tok {rowD['ms_per_token']} saver_total {g['saver_ms_total']:.0f} ms", flush=True)
            try:
                L._after_arm_graphs(Sx, ARM_B)
            except Exception:
                pass
            rc = ref.get(cid)
            if rc:
                def cmp(mine, theirs):
                    a_, b_ = [int(x) for x in mine], [int(x) for x in theirs["token_ids"]]
                    fd = next((i for i, (x, y) in enumerate(zip(a_, b_)) if x != y), None)
                    return dict(identical=(a_ == b_), len_mine=len(a_), len_ref=len(b_), first_mismatch=(fd if fd is not None else (None if len(a_) == len(b_) else min(len(a_), len(b_)))))
                jwrite(ckp, dict(case_id=cid, A=cmp(rowA["token_ids"], rc["A"]), B=cmp(rowB["token_ids"], rc["B"]),
                                 D_prefix_equals_B_until_first_trigger=None))
            allitems = set()
            for txt in answers.values():
                allitems.update(re.findall(r"(?<!\d)\d{7}(?!\d)", txt or ""))
            pos = DG.find_item_positions(prompt_ids, sorted(allitems), digit_ids)
            json.dump(dict(case_id=cid, n_prompt=int(len(prompt_ids)), lo0=int(Sx.lo0), block=512, items=pos, answers=answers),
                      open(os.path.join(a.out, "positions", D2.safe_name(cid) + ".json"), "w"))
        except Exception as e:
            ok = False
            jwrite(rp, dict(case_id=cid, task=task, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
            print(f"[diag] {cid} FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}", flush=True)
        if ok:
            D2.mark_done(a.out, cid)
        print(f"[diag] {cid} case seconds {time.time() - tcase:.0f}", flush=True)
        gc.collect()
    print("[diag] ZZFINISHEDZZ", flush=True)


if __name__ == "__main__":
    main()
