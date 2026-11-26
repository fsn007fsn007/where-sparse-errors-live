import argparse, gc, json, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

PREFILL_ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")
ARM_B = "fast_big96_R16"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="B,V1,Corr")
    ap.add_argument("--group", required=True)
    ap.add_argument("--groups-json", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", required=True, help="ref_tokens_lq.json (A = FA3, B = PinDec token ids and F1 of the LQ rows)")
    ap.add_argument("--model-config", default=None)
    ap.add_argument("--max-new", type=int, default=512)
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    os.makedirs(a.out, exist_ok=True)
    from pinpoint.runners import exact_vs_pointpref_run as D2
    from pinpoint.runners import decode_diagnosis_run as DR
    from pinpoint.loops import layer_subset_loops as DQ
    from pinpoint.correction import correction_loops as PC
    from pinpoint.correction import damped_correction_loops as PCV
    cases = D2.read_group(a.groups_json, a.group)
    todo = D2.pending(a.out, cases)
    print(f"[dcorr] arms {arms} group {a.group}: {len(cases)} cases, {len(todo)} pending", flush=True)
    if not todo:
        print("[corr] ZZFINISHEDZZ", flush=True)
        return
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
    L.MEMLOG.update(path=os.path.join(a.out, f"corr_memory_{a.group}.jsonl"), card="CORR", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "REFRESH_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    L._decode = DR.make_decode_ev(L, torch)
    cj = os.path.join(a.out, f"cases_corr_{a.group}.json")
    json.dump([[t, int(d)] for t, d in cases], open(cj, "w"))
    B = ph.Backend(mods, a.items, cj)
    Sx = L.Session(B, a.max_new, once=True)
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    G = Sx.G
    GA = L.GA
    ids = list(G.st)
    PC.install(L.MODS["ch"], L.MODS["pk"].MODE, GA, FASTREF, FAST, torch, FASTREF.SINK, FASTREF.BLOCK)
    PCV.install(L.MODS["ch"], L.MODS["pk"].MODE, GA, FASTREF, FAST, torch, FASTREF.SINK, FASTREF.BLOCK)
    PC.CFG["spec"] = spec
    first12, last4 = DQ.split_ids(ids)
    lay = dict(session_layer_ids=sorted(ids), first12=first12, last4=last4)
    if a.model_config and os.path.isfile(a.model_config):
        lay["config_check"] = DQ.check_layers_vs_config(ids, a.model_config)
    lay.update(sink=FASTREF.SINK, block=FASTREF.BLOCK, nsel=spec["nblocks"], tail_max=FASTREF.TAIL_MAX, exact_chunk=PC.CHUNK, pack_chunk=PC.PACK_CHUNK,
               cap=int(os.environ.get("LEAN_CAP", "0")), pack_lcap=L.PACK_LCAP)
    json.dump(lay, open(os.path.join(a.out, f"corr_layers_{a.group}.json"), "w"), indent=1)
    print(f"[corr] full-attention layers {sorted(ids)}; config check {lay.get('config_check')}; cap {lay['cap']} pack lcap {lay['pack_lcap']}", flush=True)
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
        print("[corr] chunk timing hooks installed", flush=True)
    except Exception as e:
        print(f"[corr] chunk timing hooks NOT installed: {type(e).__name__}: {e}", flush=True)
    reg = FASTREF.Registry()
    jwrite = DR.jwrite
    P = lambda nm: os.path.join(a.out, f"{nm}_{a.group}.jsonl")
    rp, sp, stp, ckp, dgp = P("corr_rows"), P("corr_steps"), P("corr_stages"), P("corr_check"), P("corr_diag")
    os.makedirs(os.path.join(a.out, "tokens"), exist_ok=True)
    ref = json.load(open(a.ref, encoding="utf-8"))
    classes = {}
    for line in open(a.items, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            classes[(r["task"], int(r["doc_id"]))] = r.get("family")
    nsel = spec["nblocks"]
    mode_ev, key_ev = FAST.event_mode(spec), FAST.event_key(spec)
    if L.PACK_LCAP < QUALITY.pack_width(nsel):
        raise SystemExit(f"PINPOINT_LCAP {L.PACK_LCAP} < pack width {QUALITY.pack_width(nsel)}")
    KEYS = {"B": {"pin": REFRESH.KEY_PINQ, "refresh": key_ev}, "V1": PC.KEYS["V1"], "Corr": PCV.KEYS["Corr"]}
    MODES = {"B": (DQ.layer_modes(ids, [], mode_ev), DQ.layer_modes(ids, [], REFRESH.PINQ_MODE)),
             "V1": (DQ.layer_modes(ids, [], PC.PC_EV), DQ.layer_modes(ids, [], PC.PC_V1)),
             "Corr": (DQ.layer_modes(ids, [], PC.PC_EV), DQ.layer_modes(ids, [], PCV.PC_CORR))}
    print(f"[corr] graph keys {KEYS}", flush=True)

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

    def cap_(ctx, key, modes):
        c, s, cold = REFRESH._capture(Sx, key, modes)
        reg.note(key, c, s, cold)
        REFRESH._account(ctx, c, s, cold)

    def run_arm(variant, sep):
        pir = Sx.pir
        FAST._SPECS[mode_ev] = spec
        FAST.ensure_fast_buffers(G, nsel)
        PC.ensure_state(G, torch)
        PC.CFG["spec"] = spec
        keys = KEYS[variant]
        m_ev, m_pin = MODES[variant]
        DR.STEP_EV[:] = []; DR.STEP_WALL[:] = []

        def pre(ctx):
            for st in G.st.values():
                GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
            cap_(ctx, keys["refresh"], m_ev)
        ctx = REFRESH._prepare(Sx, pre)
        if ctx is None:
            return None
        for st in G.st.values():
            GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
        cap_(ctx, keys["pin"], m_pin)
        PC.reset_state(G)
        plan = lambda spec_, j, last, cur, ntok: QUALITY.plan_step(spec_, j, last, cur, ntok, sep)
        if variant == "B":
            loop = DQ.run_loop(DG, Sx, spec, ctx, keys, Sx.max_new, plan, pir.ensure_graph, torch, DR.USE_EVENTS, pir)
            loop["diags"] = []
        else:
            loop = PC.pc_loop(Sx, spec, ctx, keys, Sx.max_new, plan, pir.ensure_graph, torch, DR.USE_EVENTS, variant)
        for st in G.st.values():
            st.mode = REFRESH.DENSE_MODE
        tokens, step_ms, kinds, reasons = loop["tokens"], loop["step_ms"], loop["kinds"], loop["reasons"]
        sparse_tokens = len(tokens) - (ctx["k"] + 1)
        r = dict(tokens=tokens, route="sparse", sparse_tokens=sparse_tokens, sparse_ran=1 if sparse_tokens >= 1 else 0,
                 dense_warm_ms=sum(ctx["d1"]["times"]), decode_sparse_ms=sum(step_ms), select_ms=ctx["sel_ms"], topin_ms=ctx["topin_ms"],
                 pack_ms=ctx["pack_ms"], switch_ms=ctx["switch_ms"], capture_cold_ms=ctx["cap_cold_ms"],
                 capture_warm_ms=ctx["cap_warm_ms"], step_ms=ctx["d1"]["times"] + step_ms, sparse_step_ms=step_ms,
                 step_kinds=kinds, kind="refresh", R=spec["R"], dense_layers=[], graph_keys=keys)
        if "refresh" in kinds:
            step_ev = [x["ev_ms"] for x in loop["rows"]]
            st0 = next(iter(G.st.values()))
            try:
                r["refresh"] = QUALITY.event_stats(step_ev, kinds, reasons, QUALITY.pack_bytes_per_event(len(ids), st0.Hq, nsel, st0.dh, st0.dv, st0.Kd.element_size()))
                r["refresh"]["variant"] = "fast_" + FAST.event_tag(spec) + "_" + variant
            except Exception as e:
                print(f"[corr] event_stats failed {type(e).__name__}: {e}", flush=True)
        return r, loop, ctx

    first = True
    ok = True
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
                print(f"[corr] warm-up v3 prefill discarded ({time.time() - t0:.0f} s)", flush=True)
            except Exception as e:
                print(f"[corr] warm-up v3 FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
        ok = True
        tcase = time.time()
        try:
            rc = ref[cid]
            Aref = [int(x) for x in rc["A"]["token_ids"]]
            Bref = [int(x) for x in rc["B"]["token_ids"]]
            sep = set()
            if QUALITY is not None and spec.get("bound"):
                sep = QUALITY.build_sep_ids(lambda i: B.tok.decode([i]), len(B.tok))
            pre_p, st_p = prefill(case, True)
            jwrite(stp, dict(case_id=cid, **st_p))
            print(f"[corr] {cid} PointPref v3 prefill {pre_p / 1e3:.0f} s, first token {Sx.first} (FA3 T[0] {Aref[0]})", flush=True)
            for arm in arms:
                t0 = time.time()
                try:
                    out = run_arm(arm, sep)
                    if out is None:
                        raise RuntimeError("answer ended inside the warm-up")
                    r, loop, ctx = out
                    mk = R1.make_row(A, L, Sx, arm, r, Aref, dict(arm_layers=lay))
                    row = D2.cell_row(cid, task, classes.get((task, int(doc))), "pointpref", arm, mk, pre_p, dict(arm_seconds=time.time() - t0))
                    tk = [int(x) for x in r["tokens"]]
                    ss = DQ.step_stats(loop["rows"], ctx["d1"]["times"])
                    fm_a, fm_b = DQ.first_mismatch(tk, Aref), DQ.first_mismatch(tk, Bref)
                    row.update(arm_name=arm, ref_A=dict(item_f1=rc["A"].get("item_f1"), ntok=len(Aref)), ref_B=dict(item_f1=rc["B"].get("item_f1"), ntok=len(Bref)),
                               first_div_vs_FA3=fm_a, first_div_vs_PinDec=fm_b, equal_FA3=(fm_a is None), equal_PinDec=(fm_b is None),
                               stopped_eos=bool(tk[-1] in Sx.eos), stop_index=len(tk), stop_minus_FA3_len=len(tk) - len(Aref), last_tokens=tk[-4:], timing=ss,
                               layer_summary=PC.layer_summary(loop["diags"], sorted(ids)),
                               stage=dict(prefill_ms=pre_p, prefill_stage=st_p, warm_steps_ms=ctx["d1"]["times"], select_ms=ctx["sel_ms"], topin_ms=ctx["topin_ms"], pack_ms=ctx["pack_ms"],
                                          switch_ms=ctx["switch_ms"], capture_cold_ms=ctx["cap_cold_ms"], capture_warm_ms=ctx["cap_warm_ms"],
                                          decode_total_ms=ss["decode_total_ms"], refresh=r.get("refresh"), graph_keys=KEYS[arm],
                                          whole_request_ms=pre_p + ss["decode_total_ms"] + ctx["sel_ms"] + ctx["pack_ms"] + ctx["switch_ms"] + ctx["cap_cold_ms"] + ctx["cap_warm_ms"]))
                    jwrite(rp, row)
                    for x in loop["rows"]:
                        jwrite(sp, dict(case_id=cid, arm=arm, **x))
                    for dgx in loop["diags"]:
                        jwrite(dgp, dict(case_id=cid, arm=arm, **dgx))
                    jwrite(ckp, dict(case_id=cid, arm=arm, first_token_equal_FA3=bool(Sx.first == Aref[0]),
                                     vs_FA3=dict(identical=(fm_a is None), len_mine=len(tk), len_ref=len(Aref), first_mismatch=fm_a),
                                     vs_PinDec=dict(identical=(fm_b is None), len_mine=len(tk), len_ref=len(Bref), first_mismatch=fm_b)))
                    json.dump(dict(case_id=cid, arm=arm, tokens=tk, answer=row.get("answer_text")), open(os.path.join(a.out, "tokens", D2.safe_name(cid) + "__" + arm + ".json"), "w"))
                    print(f"[corr] {cid} {arm}: F1 {row['item_f1']} ntok {row['ntok']} (FA3 {len(Aref)} / PinDec {len(Bref)}) first_div_FA3 {fm_a} first_div_PinDec {fm_b} "
                          f"stop_eos {row['stopped_eos']} steady p50 {ss['steady_p50']} p90 {ss['steady_p90']} refresh p50 {ss['refresh_p50']} n_ref {ss['n_refresh']} "
                          f"decode {ss['decode_total_ms']:.0f} ms ({time.time() - t0:.0f} s)", flush=True)
                    if loop["diags"]:
                        d0 = loop["diags"][0]
                        print(f"[corr] {cid} {arm} first refresh: mean(1-alpha) over layers {sum(x[0] for x in d0['mean']) / len(d0['mean']):.4f} "
                              f"relerr SP vs exact {sum(x[1] for x in d0['mean']) / len(d0['mean']):.4f} lse check max {d0['lse_check_max']:.2e}", flush=True)
                except Exception as e:
                    ok = False
                    jwrite(rp, dict(case_id=cid, task=task, arm=arm, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
                    print(f"[corr] {cid} {arm} FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
                for st in G.st.values():
                    st.mode = REFRESH.DENSE_MODE
                try:
                    L._after_arm_graphs(Sx, ARM_B)
                except Exception:
                    pass
                gc.collect()
        except Exception as e:
            ok = False
            jwrite(rp, dict(case_id=cid, task=task, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
            print(f"[corr] {cid} FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
        if ok:
            D2.mark_done(a.out, cid)
        print(f"[corr] {cid} case seconds {time.time() - tcase:.0f}", flush=True)
        gc.collect()
    print("[corr] ZZFINISHEDZZ" if ok else "[corr] FAILED", flush=True)


if __name__ == "__main__":
    main()
