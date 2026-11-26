import argparse, gc, json, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PREFILL_ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")
ARM = "CorrTriton"


def fp64_reference(torch, q, st, top, FASTREF, G, scaling, chunk=16384):
    K = st.Kd[0]; V = st.Vd[0]
    CAP, Hkv, dh = K.shape; dv = V.shape[2]; Hq = q.shape[0]
    n = int(st.cld.item()); lo = int(st._gq_lo.item()); block = FASTREF.BLOCK; sink = FASTREF.SINK
    dev = q.device
    pos = torch.arange(n, device=dev)
    nbt = (CAP + block - 1) // block
    bm = torch.zeros(Hq, nbt, dtype=torch.bool, device=dev)
    bm.scatter_(1, top.long(), True)
    bk = bm[:, :, None].expand(-1, -1, block).reshape(Hq, nbt * block)[:, :n]
    sel = bk | (pos[None, :] < sink) | (pos[None, :] >= lo)
    qf = q.double().reshape(Hkv, G, dh)
    S = torch.empty(Hq, n, dtype=torch.float64, device=dev)
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        Kc = K[c0:c1].double().permute(1, 2, 0)
        S[:, c0:c1] = torch.matmul(qf, Kc).reshape(Hq, c1 - c0) * scaling
    Z = torch.logsumexp(S, 1)
    Zu = torch.logsumexp(S.masked_fill(sel, float("-inf")), 1)
    P = torch.exp(S - Z[:, None])
    alpha = (P * sel).sum(1)
    Pu = P.masked_fill(sel, 0.0)
    denom = Pu.sum(1)
    del S, P
    acc = torch.zeros(Hkv, G, dv, dtype=torch.float64, device=dev)
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        Vc = V[c0:c1].double().permute(1, 0, 2)
        acc += torch.matmul(Pu[:, c0:c1].reshape(Hkv, G, c1 - c0), Vc)
    u = acc.reshape(Hq, dv) / denom.clamp_min(1e-300)[:, None]
    return dict(alpha=alpha, Zu=Zu, u=u)


def jwrite(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=str) + "\n"); f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True); ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--group", default="F")
    a = ap.parse_args()
    T0 = time.time()
    os.makedirs(os.path.join(a.out, "tokens"), exist_ok=True); os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    task, doc = a.case.split("|"); doc = int(doc); cid = f"{task}|{doc}"
    donef = os.path.join(a.out, "done", cid.replace("|", "_") + ".done")
    if os.path.isfile(donef):
        print(f"[fin-F] {cid} already done", flush=True); print("ZZFINISHEDZZ", flush=True); return 0
    from pinpoint.runners import exact_vs_pointpref_run as D2
    from pinpoint.runners import decode_diagnosis_run as DR
    from pinpoint.loops import layer_subset_loops as DQ
    from pinpoint.correction import correction_loops as PC
    from pinpoint.correction import damped_correction_loops as PCV
    from pinpoint.runners import long_context_run as D3
    EXACT0 = PC.exact_pass
    sys.path.insert(0, os.path.join(HERE, "correction"))
    from pinpoint.correction import correction_refresh_kernel as PCK
    from pinpoint.decode import refresh_arms as REFRESH
    from pinpoint.decode import fast_refresh_arms as FASTREF
    from pinpoint.decode import fast_arms as FAST
    from pinpoint.decode import quality_arms as QUALITY
    from pinpoint.runners import refresh_arm_run as R1
    from pinpoint.runners import session_setup as A
    from pinpoint.decode import harness as ph
    from pinpoint.decode import gpu_loops as L
    from pinpoint.prefill import pointpref_v1 as PPF
    from pinpoint.prefill import pointpref_v2 as PREFILL_V2
    from pinpoint.prefill import pointpref as PREFILL_V3
    from pinpoint.correction import mass_correction_loops as PA
    spec = FAST.parse_any("fast_big96_R16")[1]
    if int(os.environ.get("PINPOINT_LCAP", "0")) < FAST.lcap_needed([spec]):
        raise SystemExit("PINPOINT_LCAP too small")
    L.MEMLOG.update(path=os.path.join(a.out, "memory_F.jsonl"), card="MILLION_F", records=[], case_index=-1, case_id=cid)
    open(L.MEMLOG["path"], "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    L._decode = DR.make_decode_ev(L, torch)
    cj = os.path.join(a.out, "cases_F.json"); json.dump([[task, doc]], open(cj, "w"))
    B = ph.Backend(mods, a.items, cj)
    Sx = L.Session(B, a.max_new, once=True)
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    G = Sx.G; GA = L.GA
    ids = list(G.st)
    PC.install(L.MODS["ch"], L.MODS["pk"].MODE, GA, FASTREF, FAST, torch, FASTREF.SINK, FASTREF.BLOCK)
    PCV.install(L.MODS["ch"], L.MODS["pk"].MODE, GA, FASTREF, FAST, torch, FASTREF.SINK, FASTREF.BLOCK)
    PA.install_attend(GA, lambda: GA._FG)
    PC.CFG["spec"] = spec
    nsel = spec["nblocks"]
    jwrite(os.path.join(a.out, "layers_F.json"), dict(session_layer_ids=sorted(ids), dense_layers=[], nsel=nsel, sink=FASTREF.SINK,
           block=FASTREF.BLOCK, tail_max=FASTREF.TAIL_MAX, cap=int(os.environ.get("LEAN_CAP", "0")), yarn_len=os.environ.get("ENGINE_YARN_LEN")))
    classes = {}
    for line in open(a.items, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); classes[(r["task"], int(r["doc_id"]))] = r.get("family")
    cls = classes.get((task, doc))
    B.cases_sel = [[task, doc]]
    case = B.case_list()[0]
    sep = QUALITY.build_sep_ids(lambda i: B.tok.decode([i]), len(B.tok)) if spec.get("bound") else set()
    reg = FASTREF.Registry()
    keys = {"pin": f"fin_{ARM}_pin", "refresh": f"fin_{ARM}_ref"}
    rp = os.path.join(a.out, "rows_F.jsonl")
    try:
        gc.collect(); torch.cuda.empty_cache()
        PPF.enable(G, False); PREFILL_V2.enable(G, False); PREFILL_V3.enable(G, ())
        PREFILL_V2.enable(G, True, mode="slice"); PREFILL_V3.enable(G, PREFILL_ALL)
        torch.cuda.synchronize()
        del DR.CHUNKS[:]
        Sx.prefill(case)
        torch.cuda.synchronize()
        pre_ms = Sx.pre_ms
        build = PREFILL_V3.summary()
        print(f"[fin-F] {cid} PointPref prefill {pre_ms / 1e3:.1f} s first token {Sx.first}", flush=True)
        FAST._SPECS[FAST.event_mode(spec)] = spec
        FAST.ensure_fast_buffers(G, nsel)
        PC.ensure_state(G, torch)
        PA.ensure_lse(G, torch)
        PA.set_arm(G, False)
        PC.exact_pass = PCK.exact_pass_triton
        pir = Sx.pir
        st0 = next(iter(G.st.values()))
        PCK.get_workspace(st0.Hq, st0.Hkv, st0.dh, st0.Kd[0].shape[0], st0.Kd.device)
        DR.STEP_EV[:] = []; DR.STEP_WALL[:] = []
        m_ev = DQ.layer_modes(ids, [], PC.PC_EV)
        m_pin = DQ.layer_modes(ids, [], PCV.PC_CORR)

        def pre(ctx):
            for st in G.st.values():
                GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
            st1 = next(iter(G.st.values()))
            import torch as _t
            qt = (_t.randn(st1.Hq, st1.dh, device=st1.Kd.device) * 2).to(_t.bfloat16)
            topt = st1._fast_ids[nsel]
            topt.copy_(_t.stack([_t.randperm(max(int(st1._gq_lo.item()) // FASTREF.BLOCK, nsel), device=st1.Kd.device)[:nsel].sort().values for _ in range(st1.Hq)]).to(topt.dtype))
            o1 = PCK.exact_pass_triton(qt, st1.Kd[0], st1.Vd[0], st1.cld, st1._gq_lo, topt, st1.scaling, st1.G, FASTREF.SINK, FASTREF.BLOCK)
            o1 = {k: v.clone() for k, v in o1.items()}
            o0 = EXACT0(qt, st1.Kd[0], st1.Vd[0], st1.cld, st1._gq_lo, topt, st1.scaling, st1.G, FASTREF.SINK, FASTREF.BLOCK)
            torch.cuda.synchronize()
            relv = lambda x, y: float(((x - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-30)).max())
            chk = dict(alpha=float((o1["alpha"] - o0["alpha"]).abs().max()), Zu=float((o1["Zu"] - o0["Zu"]).abs().max()),
                       u=relv(o1["u"], o0["u"]), o=relv(o1["o"], o0["o"]), n=int(st1.cld.item()), lo=int(st1._gq_lo.item()))
            print(f"[fin-F] layer-0 hook check on the real cache: {chk}", flush=True)
            jwrite(os.path.join(a.out, "check_F.jsonl"), dict(case_id=cid, hook_check_real_cache=chk))
            if os.environ.get("MILLION_P1") == "1":
                ref64 = fp64_reference(torch, qt, st1, topt, FASTREF, st1.G, st1.scaling)
                kern = dict(alpha=o1["alpha"].double(), Zu=o1["Zu"].double(), u=o1["u"].double())
                p1 = {k: float((kern[k] - ref64[k]).abs().max()) for k in ("alpha", "Zu")}
                p1["u_rel"] = float(((kern["u"] - ref64["u"]).norm(dim=-1) / ref64["u"].norm(dim=-1).clamp_min(1e-300)).max())
                p1["n"] = int(st1.cld.item()); p1["lo"] = int(st1._gq_lo.item()); p1["nsel"] = nsel
                print(f"[fin-F] P1(ii) fp64 check: {p1}", flush=True)
                jwrite(os.path.join(a.out, "check_F.jsonl"), dict(case_id=cid, P1_fp64_vs_kernel=p1))
            REFRESH_cap(ctx, keys["refresh"], m_ev)

        def REFRESH_cap(ctx, key, modes):
            c, s, cold = REFRESH._capture(Sx, key, modes)
            reg.note(key, c, s, cold); REFRESH._account(ctx, c, s, cold)

        ctx = REFRESH._prepare(Sx, pre)
        if ctx is None:
            raise RuntimeError("answer ended inside the dense warm-up")
        for st in G.st.values():
            GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
        REFRESH_cap(ctx, keys["pin"], m_pin)
        PC.reset_state(G)
        plan = lambda spec_, j, last, cur, ntok: QUALITY.plan_step(spec_, j, last, cur, ntok, sep)
        t0 = time.time()
        loop = PC.pc_loop(Sx, spec, ctx, keys, Sx.max_new, plan, pir.ensure_graph, torch, DR.USE_EVENTS, "CorrTriton")
        for st in G.st.values():
            st.mode = REFRESH.DENSE_MODE
        tokens, step_ms, kinds = loop["tokens"], loop["step_ms"], loop["kinds"]
        sparse_tokens = len(tokens) - (ctx["k"] + 1)
        r = dict(tokens=tokens, route="sparse", sparse_tokens=sparse_tokens, sparse_ran=1 if sparse_tokens >= 1 else 0,
                 dense_warm_ms=sum(ctx["d1"]["times"]), decode_sparse_ms=sum(step_ms), select_ms=ctx["sel_ms"], topin_ms=ctx["topin_ms"],
                 pack_ms=ctx["pack_ms"], switch_ms=ctx["switch_ms"], capture_cold_ms=ctx["cap_cold_ms"], capture_warm_ms=ctx["cap_warm_ms"],
                 step_ms=ctx["d1"]["times"] + step_ms, sparse_step_ms=step_ms, step_kinds=kinds, kind="refresh", R=spec["R"],
                 dense_layers=[], graph_keys=keys)
        mk = R1.make_row(A, L, Sx, "F_" + ARM, r, None, dict(arm_layers=dict(dense=[], nsel=nsel)))
        ss = DQ.step_stats(loop["rows"], ctx["d1"]["times"])
        ex = dict(arm_seconds=time.time() - t0, prefill_build=build, process_kind="F", max_new=a.max_new, yarn_len=os.environ.get("ENGINE_YARN_LEN"),
                  step_p50=ss.get("steady_p50"), refresh_p50=ss.get("refresh_p50"), decode_total_ms=ss.get("decode_total_ms"),
                  peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
        row = D3.cell_row(cid, task, cls, "pointpref", "F_" + ARM, mk, pre_ms, ex)
        row["cell"] = "F_PinDec_Corr_triton"
        row["stage"] = dict(prefill_ms=pre_ms, warm_steps_ms=ctx["d1"]["times"], refresh=r.get("refresh"), timing=ss)
        jwrite(rp, row)
        for x in loop["rows"]:
            jwrite(os.path.join(a.out, "steps_F.jsonl"), dict(case_id=cid, **x))
        json.dump(dict(case_id=cid, tokens=[int(x) for x in tokens], answer=row.get("answer_text")), open(os.path.join(a.out, "tokens", cid.replace("|", "_") + ".json"), "w"))
        print(f"[fin-F] {cid}: F1 {row.get('item_f1')} ntok {row.get('ntok')} cap {row.get('hit_cap')} T_pre {pre_ms / 1e3:.1f} s "
              f"steady p50 {ss.get('steady_p50')} refresh p50 {ss.get('refresh_p50')} ms/tok {row.get('ms_per_token')} whole {row.get('T_total_request')} s "
              f"({time.time() - T0:.0f} s)", flush=True)
        open(donef, "w").write("ok\n")
        print("ZZFINISHEDZZ", flush=True)
        return 0
    except Exception as e:
        oom = "out of memory" in str(e).lower()
        jwrite(rp, dict(case_id=cid, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3000:]))
        print(f"[fin-F] {cid} FAILED {type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-2000:]}", flush=True)
        return 3 if oom else 4


if __name__ == "__main__":
    sys.exit(main())
