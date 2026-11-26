import argparse, gc, json, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


PREFILL_ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--groups-json", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", required=True, help="ref_tokens_lq.json (A = FA3, B = PinDec token ids and F1 of the LQ rows)")
    ap.add_argument("--model-config", default=None)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--rec-corr", default=None, help="json {case_id: recorded Corr token list} (dcorr run)")
    ap.add_argument("--budget-s", type=float, default=1e9, help="optional run budget in seconds; default: none")
    a = ap.parse_args()
    T0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    from pinpoint.correction import protected_layer_loops as SSPL
    from pinpoint.runners import exact_vs_pointpref_run as D2
    from pinpoint.runners import decode_diagnosis_run as DR
    from pinpoint.loops import layer_subset_loops as DQ
    from pinpoint.correction import correction_loops as PC
    from pinpoint.correction import damped_correction_loops as PCV
    sys.path.insert(0, os.path.join(HERE, "correction"))
    from pinpoint.correction import correction_refresh_kernel as PCK
    EXACT0 = PC.exact_pass
    REC = json.load(open(a.rec_corr, encoding="utf-8")) if a.rec_corr and os.path.isfile(a.rec_corr) else {}
    cases = D2.read_group(a.groups_json, a.group)
    print(f"[protect] group {a.group}: {len(cases)} cases; recorded Corr for {len(REC)}; budget {a.budget_s:.0f} s", flush=True)
    from pinpoint.decode import refresh_arms as REFRESH
    from pinpoint.decode import quality_arms as QUALITY
    from pinpoint.decode import fast_refresh_arms as FASTREF
    from pinpoint.decode import fast_arms as FAST
    from pinpoint.runners import refresh_arm_run as R1
    from pinpoint.runners import session_setup as A
    from pinpoint.decode import harness as ph
    from pinpoint.decode import gpu_loops as L
    from pinpoint.prefill import pointpref_v1 as PPF
    from pinpoint.prefill import pointpref_v2 as PREFILL_V2
    from pinpoint.prefill import pointpref as PREFILL_V3
    from pinpoint.correction import mass_correction_loops as PA
    spec = FAST.parse_any("fast_big96_R16")[1]
    need = FAST.lcap_needed([spec])
    if int(os.environ.get("PINPOINT_LCAP", "0")) < need:
        raise SystemExit(f"PINPOINT_LCAP must be >= {need}")
    L.MEMLOG.update(path=os.path.join(a.out, f"protect_memory_{a.group}.jsonl"), card="PROTECT", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "REFRESH_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    L._decode = DR.make_decode_ev(L, torch)
    cj = os.path.join(a.out, f"cases_protect_{a.group}.json")
    json.dump([[t, int(d)] for t, d in cases], open(cj, "w"))
    B = ph.Backend(mods, a.items, cj)
    Sx = L.Session(B, a.max_new, once=True)
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    G = Sx.G
    GA = L.GA
    ids = list(G.st)
    PC.install(L.MODS["ch"], L.MODS["pk"].MODE, GA, FASTREF, FAST, torch, FASTREF.SINK, FASTREF.BLOCK)
    PCV.install(L.MODS["ch"], L.MODS["pk"].MODE, GA, FASTREF, FAST, torch, FASTREF.SINK, FASTREF.BLOCK)
    PA.install_attend(GA, lambda: GA._FG)
    PC.CFG["spec"] = spec
    first12, last4 = DQ.split_ids(ids)
    lay = dict(session_layer_ids=sorted(ids), arms={k: SSPL.dense_layers(k, ids) for k in SSPL.ARM_ORDER}, sink=FASTREF.SINK, block=FASTREF.BLOCK,
               nsel=spec["nblocks"], tail_max=FASTREF.TAIL_MAX, exact_chunk=PC.CHUNK, pack_chunk=PC.PACK_CHUNK,
               cap=int(os.environ.get("LEAN_CAP", "0")), pack_lcap=L.PACK_LCAP)
    if a.model_config and os.path.isfile(a.model_config):
        lay["config_check"] = DQ.check_layers_vs_config(ids, a.model_config)
    json.dump(lay, open(os.path.join(a.out, f"protect_layers_{a.group}.json"), "w"), indent=1)
    print(f"[protect] full-attention layers {sorted(ids)}; arm dense sets {lay['arms']}; config check {lay.get('config_check')}", flush=True)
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
        print("[protect] chunk timing hooks installed", flush=True)
    except Exception as e:
        print(f"[protect] chunk timing hooks NOT installed: {type(e).__name__}: {e}", flush=True)
    reg = FASTREF.Registry()
    jwrite = DR.jwrite
    P = lambda nm: os.path.join(a.out, f"{nm}_{a.group}.jsonl")
    rp, sp, stp, ckp, dgp = P("protect_rows"), P("protect_steps"), P("protect_stages"), P("protect_check"), P("protect_diag")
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

    def modes_of(arm):
        dense = SSPL.dense_layers(arm, ids)
        return DQ.layer_modes(ids, dense, PC.PC_EV), DQ.layer_modes(ids, dense, PCV.PC_CORR), dense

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

    cid_cur = [""]

    def run_arm(arm, sep):
        m_ev, m_pin, dense = modes_of(arm)
        keys = SSPL.graph_keys_of(arm)
        FAST._SPECS[mode_ev] = spec
        FAST.ensure_fast_buffers(G, nsel)
        PC.ensure_state(G, torch)
        PA.ensure_lse(G, torch)
        PC.CFG["spec"] = spec
        PC.exact_pass = PCK.exact_pass_triton
        PA.set_arm(G, False)
        st0 = next(iter(G.st.values()))
        PCK.get_workspace(st0.Hq, st0.Hkv, st0.dh, st0.Kd[0].shape[0], st0.Kd.device)
        DR.STEP_EV[:] = []; DR.STEP_WALL[:] = []

        def pre(ctx):
            for st in G.st.values():
                GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
            st1 = next(iter(G.st.values()))
            qt = (torch.randn(st1.Hq, st1.dh, device=st1.Kd.device) * 2).to(torch.bfloat16)
            topt = st1._fast_ids[nsel]
            topt.copy_(torch.stack([torch.randperm(max(int(st1._gq_lo.item()) // FASTREF.BLOCK, nsel), device=st1.Kd.device)[:nsel].sort().values for _ in range(st1.Hq)]).to(topt.dtype))
            o1 = PCK.exact_pass_triton(qt, st1.Kd[0], st1.Vd[0], st1.cld, st1._gq_lo, topt, st1.scaling, st1.G, FASTREF.SINK, FASTREF.BLOCK)
            o1 = {k: v.clone() for k, v in o1.items()}
            o0 = EXACT0(qt, st1.Kd[0], st1.Vd[0], st1.cld, st1._gq_lo, topt, st1.scaling, st1.G, FASTREF.SINK, FASTREF.BLOCK)
            torch.cuda.synchronize()
            relv = lambda x, y: float(((x - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-30)).max())
            chk = dict(alpha=float((o1["alpha"] - o0["alpha"]).abs().max()), Zu=float((o1["Zu"] - o0["Zu"]).abs().max()), u=relv(o1["u"], o0["u"]), o=relv(o1["o"], o0["o"]),
                       n=int(st1.cld.item()), lo=int(st1._gq_lo.item()))
            print(f"[protect] {arm} layer-0 hook check on the real cache (random q, random ids): {chk}", flush=True)
            jwrite(ckp, dict(case_id=cid_cur[0], arm=arm, hook_check_real_cache=chk))
            cap_(ctx, keys["refresh"], m_ev)
        ctx = REFRESH._prepare(Sx, pre)
        if ctx is None:
            return None
        for st in G.st.values():
            GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
        cap_(ctx, keys["pin"], m_pin)
        PC.reset_state(G)
        plan = lambda spec_, j, last, cur, ntok: QUALITY.plan_step(spec_, j, last, cur, ntok, sep)
        loop = PC.pc_loop(Sx, spec, ctx, keys, Sx.max_new, plan, pir.ensure_graph, torch, DR.USE_EVENTS, "CorrTriton")
        for st in G.st.values():
            st.mode = REFRESH.DENSE_MODE
        tokens, step_ms, kinds, reasons = loop["tokens"], loop["step_ms"], loop["kinds"], loop["reasons"]
        sparse_tokens = len(tokens) - (ctx["k"] + 1)
        r = dict(tokens=tokens, route="sparse", sparse_tokens=sparse_tokens, sparse_ran=1 if sparse_tokens >= 1 else 0,
                 dense_warm_ms=sum(ctx["d1"]["times"]), decode_sparse_ms=sum(step_ms), select_ms=ctx["sel_ms"], topin_ms=ctx["topin_ms"],
                 pack_ms=ctx["pack_ms"], switch_ms=ctx["switch_ms"], capture_cold_ms=ctx["cap_cold_ms"],
                 capture_warm_ms=ctx["cap_warm_ms"], step_ms=ctx["d1"]["times"] + step_ms, sparse_step_ms=step_ms,
                 step_kinds=kinds, kind="refresh", R=spec["R"], dense_layers=list(dense), graph_keys=keys)
        if "refresh" in kinds:
            step_ev = [x["ev_ms"] for x in loop["rows"]]
            try:
                r["refresh"] = QUALITY.event_stats(step_ev, kinds, reasons, QUALITY.pack_bytes_per_event(len(ids), st0.Hq, nsel, st0.dh, st0.dv, st0.Kd.element_size()))
                r["refresh"]["variant"] = "protect_" + arm
            except Exception as e:
                print(f"[protect] event_stats failed {type(e).__name__}: {e}", flush=True)
        return r, loop, ctx, dense, keys

    cases_by_id = {f"{t}|{d}": (t, d) for t, d in cases}
    task0, doc0 = cases[0]
    B.cases_sel = [[task0, int(doc0)]]
    try:
        t0 = time.time()
        _, wst = prefill(B.case_list()[0], True)
        jwrite(stp, dict(case_id="warmup_discarded", **wst))
        print(f"[protect] warm-up v3 prefill discarded ({time.time() - t0:.0f} s); elapsed {time.time() - T0:.0f} s", flush=True)
    except Exception as e:
        print(f"[protect] warm-up v3 FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
    pir = Sx.pir
    sep = set()
    if QUALITY is not None and spec.get("bound"):
        sep = QUALITY.build_sep_ids(lambda i: B.tok.decode([i]), len(B.tok))

    status = dict(group=a.group, n_cases=len(cases), resumed_done=0, items=[], failed=[], arms=list(SSPL.ARM_ORDER))
    item_secs = []

    def run_item(cid, arms):
        task, doc = cases_by_id[cid]
        cid_cur[0] = cid
        B.cases_sel = [[task, int(doc)]]
        case = B.case_list()[0]
        ti = time.time()
        rc = ref[cid]
        Aref = [int(x) for x in rc["A"]["token_ids"]]
        Bref = [int(x) for x in rc["B"]["token_ids"]]
        pre_p, st_p = prefill(case, True)
        jwrite(stp, dict(case_id=cid, phase="A", **st_p))
        print(f"[protect] {cid} PointPref v3 prefill {pre_p / 1e3:.0f} s, first token {Sx.first} (FA3 T[0] {Aref[0]})", flush=True)
        all_ok = True
        for arm in arms:
            t0 = time.time()
            try:
                out = run_arm(arm, sep)
                if out is None:
                    raise RuntimeError("answer ended inside the warm-up")
                r, loop, ctx, dense, keys = out
                mk = R1.make_row(A, L, Sx, arm, r, Aref, dict(arm_layers=lay))
                row = D2.cell_row(cid, task, classes.get((task, int(doc))), "pointpref", arm, mk, pre_p, dict(arm_seconds=time.time() - t0))
                tk = [int(x) for x in r["tokens"]]
                ss = DQ.step_stats(loop["rows"], ctx["d1"]["times"])
                fm_a, fm_b = DQ.first_mismatch(tk, Aref), DQ.first_mismatch(tk, Bref)
                row.update(phase="A", arm_name=arm, dense_layers=list(dense), ref_A=dict(item_f1=rc["A"].get("item_f1"), ntok=len(Aref)),
                           ref_B=dict(item_f1=rc["B"].get("item_f1"), ntok=len(Bref)),
                           first_div_vs_FA3=fm_a, first_div_vs_PinDec=fm_b, equal_FA3=(fm_a is None), equal_PinDec=(fm_b is None),
                           stopped_eos=bool(tk[-1] in Sx.eos), stop_index=len(tk), stop_minus_FA3_len=len(tk) - len(Aref), last_tokens=tk[-4:], timing=ss,
                           layer_summary=PC.layer_summary(loop["diags"], sorted(ids)),
                           stage=dict(prefill_ms=pre_p, prefill_stage=st_p, warm_steps_ms=ctx["d1"]["times"], select_ms=ctx["sel_ms"], topin_ms=ctx["topin_ms"], pack_ms=ctx["pack_ms"],
                                      switch_ms=ctx["switch_ms"], capture_cold_ms=ctx["cap_cold_ms"], capture_warm_ms=ctx["cap_warm_ms"],
                                      decode_total_ms=ss["decode_total_ms"], refresh=r.get("refresh"), graph_keys=keys,
                                      whole_request_ms=pre_p + ss["decode_total_ms"] + ctx["sel_ms"] + ctx["pack_ms"] + ctx["switch_ms"] + ctx["cap_cold_ms"] + ctx["cap_warm_ms"]))
                jwrite(rp, row)
                for x in loop["rows"]:
                    jwrite(sp, dict(case_id=cid, arm=arm, phase="A", **x))
                for dgx in loop["diags"]:
                    jwrite(dgp, dict(case_id=cid, arm=arm, **dgx))
                jwrite(ckp, dict(case_id=cid, arm=arm, phase="A", first_token_equal_FA3=bool(Sx.first == Aref[0]),
                                 vs_FA3=dict(identical=(fm_a is None), len_mine=len(tk), len_ref=len(Aref), first_mismatch=fm_a),
                                 vs_PinDec=dict(identical=(fm_b is None), len_mine=len(tk), len_ref=len(Bref), first_mismatch=fm_b)))
                if cid in REC:
                    fm_r = DQ.first_mismatch(tk, [int(x) for x in REC[cid]])
                    jwrite(ckp, dict(case_id=cid, arm=arm, vs_recorded_Corr=dict(identical=(fm_r is None), len_mine=len(tk), len_ref=len(REC[cid]), first_mismatch=fm_r)))
                json.dump(dict(case_id=cid, arm=arm, tokens=tk, answer=row.get("answer_text")), open(os.path.join(a.out, "tokens", D2.safe_name(cid) + "__" + arm + ".json"), "w"))
                status["items"].append(dict(cid=cid, arm=arm, f1=row.get("item_f1"), ntok=row.get("ntok"), eos=bool(tk[-1] in Sx.eos),
                                            steady_p50=ss["steady_p50"], refresh_p50=ss["refresh_p50"], decode_ms=ss["decode_total_ms"]))
                print(f"[protect] {cid} {arm}: F1 {row['item_f1']} ntok {row['ntok']} (FA3 {len(Aref)} / PinDec {len(Bref)}) first_div_FA3 {fm_a} "
                      f"first_div_PinDec {fm_b} stop_eos {row['stopped_eos']} steady p50 {ss['steady_p50']} refresh p50 {ss['refresh_p50']} "
                      f"n_ref {ss['n_refresh']} decode {ss['decode_total_ms']:.0f} ms ({time.time() - t0:.0f} s)", flush=True)
            except Exception as e:
                all_ok = False
                jwrite(rp, dict(case_id=cid, task=task, arm=arm, phase="A", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
                status["failed"].append(dict(cid=cid, arm=arm, error=f"{type(e).__name__}: {e}"))
                print(f"[protect] {cid} {arm} FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
            for st in G.st.values():
                st.mode = REFRESH.DENSE_MODE
            gc.collect()
        dt = time.time() - ti
        item_secs.append(dt)
        print(f"[protect] {cid} case seconds {dt:.0f}; elapsed {time.time() - T0:.0f} s", flush=True)
        return all_ok

    todo = []
    for task, doc in cases:
        cid = f"{task}|{doc}"
        if os.path.isfile(D2.done_path(a.out, cid)):
            status["resumed_done"] += 1
        else:
            todo.append(cid)
    print(f"[protect] to run {len(todo)} cases (resumed done {status['resumed_done']})", flush=True)
    for cid in todo:
        el = time.time() - T0
        if el + (max(item_secs) if item_secs else 0.0) > a.budget_s:
            print(f"[protect] BUDGET_STOP before {cid}: elapsed {el:.0f} s", flush=True)
            break
        if run_item(cid, list(SSPL.ARM_ORDER)):
            D2.mark_done(a.out, cid)
        json.dump(status, open(os.path.join(a.out, "protect_status.json"), "w"), indent=1)
    status["elapsed_s"] = round(time.time() - T0)
    status["done_now"] = len(os.listdir(os.path.join(a.out, "done"))) if os.path.isdir(os.path.join(a.out, "done")) else 0
    json.dump(status, open(os.path.join(a.out, "protect_status.json"), "w"), indent=1)
    if status["failed"]:
        print(f"[protect] FAILED items {len(status['failed'])}", flush=True)
    print(f"[protect] ZZFINISHEDZZ elapsed {status['elapsed_s']} s done {status['done_now']}", flush=True)


if __name__ == "__main__":
    main()
