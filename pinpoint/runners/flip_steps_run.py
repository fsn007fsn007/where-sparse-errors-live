import argparse, gc, json, os, re, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

PREFILL_ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")
ARM_B = "fast_big96_R16"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--groups-json", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", required=True, help="ref_tokens_lq.json (A/B token ids of the LQ rows)")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--passes", default="T,F,O")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from pinpoint.runners import exact_vs_pointpref_run as D2
    from pinpoint.runners import decode_diagnosis_run as DR
    cases = D2.read_group(a.groups_json, a.group)
    todo = D2.pending(a.out, cases)
    print(f"[flip] group {a.group}: {len(cases)} cases, {len(todo)} pending", flush=True)
    if not todo:
        print("[flip] ZZFINISHEDZZ", flush=True)
        return
    passes = [x for x in a.passes.split(",") if x]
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
    from pinpoint.decode import graph_arms as GA
    from pinpoint.prefill import pointpref_v1 as PPF
    from pinpoint.prefill import pointpref_v2 as PREFILL_V2
    from pinpoint.prefill import pointpref as PREFILL_V3
    from pinpoint.loops import run_guards as DG
    from pinpoint.decode import bulk_arms as DB
    from pinpoint.loops import flip_loops as FL
    from pinpoint.decode import packed_attend as PA
    L.MEMLOG.update(path=os.path.join(a.out, f"flip_memory_{a.group}.jsonl"), card="FLIP", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "REFRESH_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    L._decode = DR.make_decode_ev(L, torch)
    cj = os.path.join(a.out, f"cases_flip_{a.group}.json")
    json.dump([[t, int(d)] for t, d in cases], open(cj, "w"))
    B = ph.Backend(mods, a.items, cj)
    Sx = L.Session(B, a.max_new, once=True)
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    G = Sx.G
    dev = G.tok.device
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
            e = torch.cuda.Event(enable_timing=True); e.record(); DR.CHUNKS.append([e, None])

        def _post_hook(mod, args, kwargs, out):
            e = torch.cuda.Event(enable_timing=True); e.record()
            if DR.CHUNKS and DR.CHUNKS[-1][1] is None:
                DR.CHUNKS[-1][1] = e
        model.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        model.register_forward_hook(_post_hook, with_kwargs=True)
        print("[flip] chunk timing hooks installed", flush=True)
    except Exception as e:
        print(f"[flip] chunk timing hooks NOT installed: {type(e).__name__}: {e}", flush=True)
    reg = FASTREF.Registry()
    jwrite = DR.jwrite
    rp = os.path.join(a.out, f"flip_rows_{a.group}.jsonl")
    sp = os.path.join(a.out, f"flip_steps_{a.group}.jsonl")
    stp = os.path.join(a.out, f"flip_stages_{a.group}.jsonl")
    ckp = os.path.join(a.out, f"flip_check_{a.group}.jsonl")
    ip = os.path.join(a.out, f"flip_identity_{a.group}.jsonl")
    os.makedirs(os.path.join(a.out, "tokens"), exist_ok=True)
    ref = json.load(open(a.ref, encoding="utf-8"))
    classes = {}
    for line in open(a.items, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            classes[(r["task"], int(r["doc_id"]))] = r.get("family")
    sep = set()
    nsel = spec["nblocks"]
    ids_layers = list(G.st)
    cov_fn = FL.make_cov_fn(G, PA.attend_lse, torch)

    def prefill(case, pp):
        gc.collect(); torch.cuda.empty_cache()
        PPF.enable(G, False); PREFILL_V2.enable(G, False)
        PREFILL_V3.enable(G, ())
        if pp:
            PREFILL_V2.enable(G, True, mode="slice")
            PREFILL_V3.enable(G, PREFILL_ALL)
        torch.cuda.synchronize()
        del DR.CHUNKS[:]
        w0 = time.perf_counter()
        Sx.prefill(case)
        torch.cuda.synchronize()
        wall = (time.perf_counter() - w0) * 1e3
        chunk_ms = [float(c[0].elapsed_time(c[1])) for c in DR.CHUNKS if c[1] is not None]
        span = float(DR.CHUNKS[0][0].elapsed_time(DR.CHUNKS[-1][1])) if DR.CHUNKS and DR.CHUNKS[-1][1] is not None else None
        st = dict(kind="pointpref_v3" if pp else "exact", prefill_into_ms=Sx.pre_ms, session_prefill_wall_ms=wall, tokenize_ms=Sx.tok_ms,
                  n_chunks=len(chunk_ms), chunk_ms=chunk_ms, chunks_sum_ms=sum(chunk_ms), chunks_span_ms=span,
                  handoff_ms=(None if span is None else Sx.pre_ms - span), outside_prefill_into_ms=wall - Sx.pre_ms,
                  build=(PREFILL_V3.summary() if pp else None), prefill_v2=(PREFILL_V2.summary() if pp else None))
        return Sx.pre_ms, st

    ks = DB.keysets(nsel, spec)["base"]

    def prepare(forced, pre):
        S = Sx
        S.cold_force = False
        k = ph.arm_plan("PinDec_k12", S.max_new)["warm_k"]
        d1 = L.dense_part(S, k + 1, forced=(forced[:k + 1] if forced is not None else None), keep=forced is not None)
        toksA = d1["tokens"]
        if len(toksA) < k + 1 or toksA[-1] in S.eos:
            return None
        n_cur = int(next(iter(G.st.values())).cld[0])
        L.PINPOINT.check_warmup(S.n0, k, n_cur)
        ctx = dict(k=k, d1=d1, toksA=toksA, sw=toksA[-1], cap_ms=0.0, cap_cold_ms=0.0, cap_warm_ms=0.0, switch_ms=0.0)
        if pre is not None:
            pre(ctx)
        sel, sel_ms, topin_ms = L._select_once(S, "question_pinned", "PinDec_k12", S.lo0)
        L.ACC["pack_ms"] = 0.0
        t0 = L._now()
        S.qg.fill_pack(G, sel, S.n0, S.max_new + 16)
        ctx.update(sel_ms=sel_ms, topin_ms=topin_ms, pack_ms=L._now() - t0, sel=sel)
        return ctx

    def run_pass(mode, forced, ref_logits):
        FAST._SPECS[FAST.event_mode(spec)] = spec
        FAST.ensure_fast_buffers(G, nsel)
        DB.CFG["spec"] = spec

        def cap_(ctx, key, modes):
            c, s, cold = REFRESH._capture(Sx, key, modes)
            reg.note(key, c, s, cold)
            REFRESH._account(ctx, c, s, cold)

        def pre(ctx):
            for st in G.st.values():
                GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
            cap_(ctx, ks["keys"]["refresh"], REFRESH.uniform_modes(ids_layers, ks["mode_ev"]))
        ctx = prepare(forced, pre)
        if ctx is None:
            return None
        for st in G.st.values():
            GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
        cap_(ctx, ks["keys"]["pin"], REFRESH.uniform_modes(ids_layers, ks["mode_pin"]))
        saver = None
        if mode != "timing":
            if "fa3dense" not in Sx.graphs:
                raise RuntimeError("fa3dense graph missing (the dense forced pass must run first)")
            saver = DB.TSaver(G, Sx.pir, DG)
        lp = FL.flip_loop(Sx, spec, ctx, ks["keys"], Sx.pir, DG, saver, QUALITY.plan_step, sep, Sx.max_new, mode, torch, forced=forced, ref_logits=ref_logits,
                          cov_fn=(cov_fn if mode == "forced" else None), use_events=True)
        del saver
        for st in G.st.values():
            st.mode = REFRESH.DENSE_MODE
        return ctx, lp

    def result_dict(ctx, lp):
        sparse_tokens = len(lp["tokens"]) - (ctx["k"] + 1)
        r = dict(tokens=lp["tokens"], route="sparse", sparse_tokens=sparse_tokens, sparse_ran=1 if sparse_tokens >= 1 else 0, dense_warm_ms=sum(ctx["d1"]["times"]),
                 decode_sparse_ms=sum(lp["step_ms"]), select_ms=ctx["sel_ms"], topin_ms=ctx["topin_ms"], pack_ms=ctx["pack_ms"], switch_ms=ctx["switch_ms"],
                 capture_cold_ms=ctx["cap_cold_ms"], capture_warm_ms=ctx["cap_warm_ms"], step_ms=ctx["d1"]["times"] + lp["step_ms"], sparse_step_ms=lp["step_ms"],
                 step_kinds=lp["kinds"], kind="refresh", R=spec["R"], dense_layers=[], graph_keys={"base": ks["keys"]})
        st0 = next(iter(G.st.values()))
        r["refresh"] = QUALITY.event_stats([x["ev_sparse_ms"] for x in lp["rows"]], lp["kinds"], lp["reasons"],
                                       QUALITY.pack_bytes_per_event(len(ids_layers), st0.Hq, nsel, st0.dh, st0.dv, st0.Kd.element_size()))
        return r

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
                print(f"[flip] warm-up v3 prefill discarded ({time.time() - t0:.0f} s)", flush=True)
            except Exception as e:
                print(f"[flip] warm-up v3 FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
            t0 = time.time()
            _, wst = prefill(case, False)
            jwrite(stp, dict(case_id="warmup_discarded", **wst))
            print(f"[flip] warm-up exact prefill discarded ({time.time() - t0:.0f} s)", flush=True)
        cls = classes.get((task, int(doc)))
        ok = True
        tcase = time.time()
        try:
            T = [int(x) for x in ref[cid]["A"]["token_ids"]]
            Bref = [int(x) for x in ref[cid]["B"]["token_ids"]]
            first_div_BA = next((i for i, (x, y) in enumerate(zip(Bref, T)) if x != y), None)
            if first_div_BA is None and len(Bref) != len(T):
                first_div_BA = min(len(Bref), len(T))
            print(f"[flip] {cid}: recorded FA3 answer {len(T)} tokens, B first divergence {first_div_BA}", flush=True)
            pre_e, st_e = prefill(case, False)
            exact_logits, exact_first = cap["logits"], int(Sx.first)
            jwrite(stp, dict(case_id=cid, **st_e))
            del DR.STEP_EV[:]; del DR.STEP_WALL[:]
            t0 = time.time()
            r = L.run_arm(Sx, "dense_FA3", T=T, keep=True)
            ref_logits = r.pop("logits")
            dense_step_ms = list(DR.STEP_EV)
            r.pop("_ids", None)
            agree = [int(ref_logits[i].argmax()) == T[i + 1] for i in range(min(len(ref_logits), len(T) - 1))]
            first_bad = next((i + 1 for i, g in enumerate(agree) if not g), None)
            mk = R1.make_row(A, L, Sx, "dense_FA3_forced", r, T, {})
            jwrite(rp, dict(case_id=cid, tag="A", arm="dense_FA3_forced", item_f1=mk.get("item_f1"), ntok=mk.get("ntok"), first_token_exact=exact_first,
                            first_equal_T0=bool(exact_first == T[0]), n_steps=len(ref_logits), n_agree=int(sum(agree)), first_disagree_idx=first_bad,
                            T_prefill=pre_e / 1e3, dense_step_ms=dense_step_ms, arm_seconds=time.time() - t0, answer_text=mk.get("answer_text"), class_=cls))
            print(f"[flip] {cid} A forced: own top-1 equals the FA3 token in {sum(agree)}/{len(agree)} steps (first miss {first_bad}); F1 {mk.get('item_f1')} "
                  f"dense step p50 {sorted(dense_step_ms)[len(dense_step_ms) // 2]:.2f} ms", flush=True)
            try:
                L._after_arm_graphs(Sx, "dense_FA3")
            except Exception:
                pass
            pre_p, st_p = prefill(case, True)
            d = float((cap["logits"] - exact_logits).abs().max())
            jwrite(ip, dict(case_id=cid, logits_max_abs_diff=d, identical=bool(d == 0.0), first_token_exact=exact_first, first_token_pp=int(Sx.first)))
            jwrite(stp, dict(case_id=cid, **st_p))
            print(f"[flip] {cid} IDENTITY logits max abs diff {d}", flush=True)
            exact_logits = None
            pass_failed = False
            tokinfo = dict(case_id=cid, T=T, T_str=[B.tok.decode([t]) for t in T], B=Bref, first_div_B_vs_A=first_div_BA)
            for mode, tag in (("timing", "T"), ("forced", "F"), ("oracle", "O")):
                if tag not in passes:
                    continue
                t0 = time.time()
                try:
                    del DR.STEP_EV[:]; del DR.STEP_WALL[:]
                    out = run_pass(mode, (T if mode != "oracle" else None), (ref_logits if mode == "forced" else None))
                    if out is None:
                        raise RuntimeError(f"pass {tag}: answer ended inside the warm-up")
                    ctx, lp = out
                    rX = result_dict(ctx, lp)
                    if mode == "forced":
                        for w in FL.warm_rows(ctx["d1"]["logits"], T, ref_logits, torch, dev):
                            jwrite(sp, dict(case_id=cid, tag=tag, **w))
                    for x in lp["rows"]:
                        jwrite(sp, dict(case_id=cid, tag=tag, **x))
                    summ = dict(case_id=cid, tag=tag, mode=mode, n_steps=len(lp["rows"]), n_tokens=len(lp["tokens"]), n_override=lp["n_override"], totals=lp["totals"],
                                warm_ms=ctx["d1"]["times"], select_ms=ctx["sel_ms"], topin_ms=ctx["topin_ms"], pack_ms=ctx["pack_ms"], switch_ms=ctx["switch_ms"],
                                capture_cold_ms=ctx["cap_cold_ms"], capture_warm_ms=ctx["cap_warm_ms"], T_prefill_pp=pre_p / 1e3, identity_maxdiff=d,
                                refresh_count=sum(1 for k_ in lp["kinds"] if k_ == "refresh"), refresh=rX["refresh"], arm_seconds=time.time() - t0)
                    if mode == "oracle":
                        mkX = R1.make_row(A, L, Sx, "PinDec_oracle_corrector", rX, T, dict(spec=dict(spec)))
                        summ.update(item_f1=mkX.get("item_f1"), ntok=mkX.get("ntok"), first_div_vs_dense=mkX.get("first_div_vs_dense"), finished=mkX.get("finished"),
                                    hit_cap=mkX.get("hit_cap"), answer_text=mkX.get("answer_text"), token_ids=[int(x) for x in lp["tokens"]],
                                    first_div_vs_B=next((i for i, (x, y) in enumerate(zip(lp["tokens"], Bref)) if x != y), None),
                                    overrides=[dict(idx=x["idx"], j=x["j"], kind=x["kind"], age=x["age"], tok_sparse=x["tok_sparse"], tok_dense=x["tok_dense_cache"],
                                                    sp_margin=x["sp_margin"], dc_margin=x["dc_margin"]) for x in lp["rows"] if x.get("override")])
                        tokinfo["O"] = [int(x) for x in lp["tokens"]]
                        tokinfo["O_str"] = [B.tok.decode([t]) for t in lp["tokens"]]
                    if mode == "forced":
                        fl = [x for x in lp["rows"] if x["flip_tgt"]]
                        summ.update(n_flip_tgt=len(fl), flip_idx=[x["idx"] for x in fl], n_flip_dc=sum(1 for x in lp["rows"] if x["flip_dc"]),
                                    n_flip_do=sum(1 for x in lp["rows"] if x.get("flip_do")))
                    jwrite(rp, summ)
                    msg = f"[flip] {cid} pass {tag}: steps {len(lp['rows'])} refresh {summ['refresh_count']} secs {time.time() - t0:.0f}"
                    if mode == "forced":
                        msg += f" flips(FA3 tok) {summ['n_flip_tgt']} at {summ['flip_idx'][:12]} (dense-on-cache flips {summ['n_flip_dc']})"
                    if mode == "oracle":
                        msg += f" overrides {lp['n_override']} F1 {summ.get('item_f1')} ntok {summ.get('ntok')} first_div_vs_A {summ.get('first_div_vs_dense')}"
                    print(msg, flush=True)
                except Exception as e:
                    jwrite(rp, dict(case_id=cid, tag=tag, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
                    print(f"[flip] {cid} pass {tag} FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
                try:
                    L._after_arm_graphs(Sx, ARM_B)
                except Exception:
                    pass
                for st in G.st.values():
                    st.mode = REFRESH.DENSE_MODE
            ref_logits = None
            json.dump(tokinfo, open(os.path.join(a.out, "tokens", D2.safe_name(cid) + ".json"), "w"))
            jwrite(ckp, dict(case_id=cid, len_T=len(T), len_B=len(Bref), first_div_B_vs_A=first_div_BA))
            if pass_failed:
                print(f"[flip] {cid}: a pass failed; stopping the run (case not marked done) so the fault can be fixed", flush=True)
                sys.exit(3)
        except Exception as e:
            ok = False
            jwrite(rp, dict(case_id=cid, task=task, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
            print(f"[flip] {cid} FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}", flush=True)
        if ok:
            D2.mark_done(a.out, cid)
        print(f"[flip] {cid} case seconds {time.time() - tcase:.0f}", flush=True)
        gc.collect()
    print("[flip] ZZFINISHEDZZ", flush=True)


if __name__ == "__main__":
    main()
