"""Runner for the 27B accumulation curves and the four selection rules (stage-wise, resumable)."""
import argparse, gc, json, os, sys, time, traceback, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

PREFILL_ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")
ARM_B = "fast_big96_R16"
KEYS = {"pin": "swt_Corr_pin", "refresh": "swt_Corr_ref", "dense": "swt_control_dense"}
METHODS = ("PINPOINT", "PINPOINT_NOCORR", "QUEST", "RANDOM")
ACC_PASSES = (("none", 0, False), ("k0", 0, True), ("k1", 1, True), ("k16", 16, True), ("k64", 64, True))
N_SITES = 3
SW_ARMS = ["A", "B", "C", "D", "SELF"]
MAX_TRIES = 2


def safe(cid):
    return cid.replace("|", "_")


def jwrite(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=str) + "\n"); f.flush()


def build_env(a, long_mode=False):
    E = types.SimpleNamespace()
    sys.path.insert(0, os.path.join(HERE, "correction"))
    from pinpoint.loops import layer_subset_loops as DQ
    from pinpoint.correction import correction_loops as PC
    from pinpoint.correction import damped_correction_loops as PCV
    from pinpoint.correction import correction_refresh_kernel as PCK
    from pinpoint.decode import refresh_arms as REFRESH
    from pinpoint.decode import quality_arms as QUALITY
    from pinpoint.decode import fast_refresh_arms as FASTREF
    from pinpoint.decode import fast_arms as FAST
    from pinpoint.runners import session_setup as A
    from pinpoint.decode import harness as ph
    from pinpoint.decode import gpu_loops as L
    from pinpoint.prefill import pointpref_v1 as PPF
    from pinpoint.prefill import pointpref_v2 as PREFILL_V2
    from pinpoint.prefill import pointpref as PREFILL_V3
    from pinpoint.correction import mass_correction_loops as PA
    from pinpoint.loops import run_guards as DG
    from pinpoint.loops import swap_loops as SL
    from pinpoint.loops import swap_trial_loops as RL
    from pinpoint.loops import state_swap_loops as CL
    from pinpoint.loops import accumulation_loops as OL
    if long_mode:
        FASTREF.TAIL_MAX = 6000
        QUALITY.TAIL_MAX = 6000
    E.__dict__.update(DQ=DQ, PC=PC, PCV=PCV, PCK=PCK, REFRESH=REFRESH, QUALITY=QUALITY, FASTREF=FASTREF, FAST=FAST, A=A, ph=ph, L=L, PPF=PPF, PREFILL_V2=PREFILL_V2, PREFILL_V3=PREFILL_V3, PA=PA, DG=DG, SL=SL, RL=RL, CL=CL, OL=OL)
    EXACT0 = PC.exact_pass
    spec = FAST.parse_any(ARM_B)[1]
    need = FAST.lcap_needed([spec])
    if int(os.environ.get("PINPOINT_LCAP", "0")) < need:
        raise SystemExit(f"PINPOINT_LCAP must be >= {need}")
    L.MEMLOG.update(path=os.path.join(a.out, "swap_memory.jsonl"), card="OBJ", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "REFRESH_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    cj = os.path.join(a.out, "cases_obj.json")
    cases = []
    for line in open(a.items, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); cases.append((r["task"], int(r["doc_id"])))
    if getattr(a, "only", ""):
        want = set(a.only.split(","))
        cases = [c for c in cases if f"{c[0]}|{c[1]}" in want]
    json.dump([[t, int(d)] for t, d in cases], open(cj, "w"))
    B = ph.Backend(mods, a.items, cj)
    Sx = L.Session(B, 512 if long_mode else a.max_new, once=True)
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    G = Sx.G
    GA = L.GA
    ids = list(G.st)
    PC.install(L.MODS["ch"], L.MODS["pk"].MODE, GA, FASTREF, FAST, torch, FASTREF.SINK, FASTREF.BLOCK)
    PCV.install(L.MODS["ch"], L.MODS["pk"].MODE, GA, FASTREF, FAST, torch, FASTREF.SINK, FASTREF.BLOCK)
    CL.install(L.MODS["ch"], torch, dense_mode=REFRESH.DENSE_MODE)
    OL.install(L.MODS["ch"], torch, GA, FASTREF)
    OL.install_head_tap(G, torch)
    PA.install_attend(GA, lambda: GA._FG)
    PC.CFG["spec"] = spec
    nsel = spec["nblocks"]
    mode_ev = FAST.event_mode(spec)
    reg = FASTREF.Registry()
    sep = QUALITY.build_sep_ids(lambda i: B.tok.decode([i]), len(B.tok)) if spec.get("bound") else set()
    E.__dict__.update(torch=torch, spec=spec, nsel=nsel, mode_ev=mode_ev, B=B, Sx=Sx, G=G, GA=GA, ids=ids, reg=reg, sep=sep, cases=cases, EXACT0=EXACT0,
                      pir=Sx.pir, plan_step=QUALITY.plan_step, mods=mods)
    E.m_ev = DQ.layer_modes(ids, [], PC.PC_EV)
    E.m_pin = DQ.layer_modes(ids, [], PCV.PC_CORR)
    E.m_controld = {lid: CL.CONTROL_DENSE for lid in ids}
    E.cid_cur = [""]
    E.KEYS_M = {"PINPOINT": dict(KEYS), "PINPOINT_NOCORR": {"pin": REFRESH.KEY_PINQ, "refresh": FAST.event_key(spec)}, "RANDOM": {"pin": REFRESH.KEY_PINQ, "refresh": "swap_rnd_ev"},
                "QUEST": {"pin": "swap_quest", "refresh": "swap_quest"}}
    ps = QUALITY.plan_step

    def plan_pp(spec_, j, last, cur, ntok, sep_):
        return ps(spec_, j, last, cur, ntok, sep_)

    def plan_rnd(spec_, j, last, cur, ntok, sep_):
        if j == 0:
            return "refresh", "first"
        return ps(spec_, j, last, cur, ntok, sep_)

    def plan_qst(spec_, j, last, cur, ntok, sep_):
        return "refresh", "quest"
    E.PLAN6 = {"PINPOINT": plan_pp, "PINPOINT_NOCORR": plan_pp, "RANDOM": plan_rnd, "QUEST": plan_qst}

    def prefill(case, pp):
        gc.collect(); torch.cuda.empty_cache()
        PPF.enable(G, False); PREFILL_V2.enable(G, False)
        PREFILL_V3.enable(G, ())
        if pp:
            PREFILL_V2.enable(G, True, mode="slice")
            PREFILL_V3.enable(G, PREFILL_ALL)
        torch.cuda.synchronize()
        w0 = time.perf_counter()
        Sx.prefill(case)
        torch.cuda.synchronize()
        return Sx.pre_ms, dict(kind="pointpref_v3" if pp else "exact", prefill_into_ms=Sx.pre_ms, wall_ms=(time.perf_counter() - w0) * 1e3,
                               build=(PREFILL_V3.summary() if pp else None))
    E.prefill = prefill

    def setup_corr():
        FAST._SPECS[mode_ev] = spec
        FAST.ensure_fast_buffers(G, nsel)
        PC.ensure_state(G, torch)
        PA.ensure_lse(G, torch)
        PC.CFG["spec"] = spec
        PC.exact_pass = PCK.exact_pass_triton
        PA.set_arm(G, False)
        st0 = next(iter(G.st.values()))
        PCK.get_workspace(st0.Hq, st0.Hkv, st0.dh, st0.Kd[0].shape[0], st0.Kd.device)
    E.setup_corr = setup_corr

    def cap_(ctx, key, modes):
        c, s, cold = REFRESH._capture(Sx, key, modes)
        reg.note(key, c, s, cold)
        REFRESH._account(ctx, c, s, cold)
    E.cap_ = cap_

    def pre_corr(ctx):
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
        chk = dict(alpha=float((o1["alpha"] - o0["alpha"]).abs().max()), Zu=float((o1["Zu"] - o0["Zu"]).abs().max()), u=relv(o1["u"], o0["u"]),
                   o=relv(o1["o"], o0["o"]), n=int(st1.cld.item()), lo=int(st1._gq_lo.item()))
        print(f"[items] layer-0 Triton hook check (random q): {chk}", flush=True)
        jwrite(os.path.join(a.out, "swap_check.jsonl"), dict(case_id=E.cid_cur[0], hook_check_real_cache=chk))
        cap_(ctx, KEYS["refresh"], E.m_ev)

    def pre_psp(ctx):
        for st in G.st.values():
            GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
        cap_(ctx, E.KEYS_M["PINPOINT_NOCORR"]["refresh"], REFRESH.uniform_modes(ids, mode_ev))

    def pre_rnd(ctx):
        for st in G.st.values():
            GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
        cap_(ctx, E.KEYS_M["RANDOM"]["refresh"], REFRESH.uniform_modes(ids, OL.SWAP_RANDOM))

    def pre_qst(ctx):
        for st in G.st.values():
            GA.setup_arm(st, Sx.lo0, "questdyn_G")
        cap_(ctx, E.KEYS_M["QUEST"]["refresh"], REFRESH.uniform_modes(ids, OL.SWAP_QUEST))
    E.PRE = {"PINPOINT": pre_corr, "PINPOINT_NOCORR": pre_psp, "RANDOM": pre_rnd, "QUEST": pre_qst}

    def prepare(forced, pre):
        S = Sx
        S.cold_force = False
        k = ph.arm_plan("PinDec_k12", S.max_new)["warm_k"]
        if forced is None:
            d1 = L.dense_part(S, k + 1)
        else:
            d1 = L.dense_part(S, k + 1, forced=forced[:k + 1], keep=True)
        toksA = d1["tokens"]
        if len(toksA) < k + 1 or toksA[-1] in S.eos:
            return None
        n_cur = int(next(iter(G.st.values())).cld[0])
        L.PINPOINT.check_warmup(S.n0, k, n_cur)
        ctx = dict(k=k, d1=d1, toksA=toksA, sw=toksA[-1], cap_ms=0.0, cap_cold_ms=0.0, cap_warm_ms=0.0, switch_ms=0.0)
        pre(ctx)
        sel, sel_ms, topin_ms = L._select_once(S, "question_pinned", "PinDec_k12", S.lo0)
        L.ACC["pack_ms"] = 0.0
        t0 = L._now()
        S.qg.fill_pack(G, sel, S.n0, S.max_new + 16)
        ctx.update(sel_ms=sel_ms, topin_ms=topin_ms, pack_ms=L._now() - t0, sel=sel)
        return ctx
    E.prepare = prepare

    def method_pass(M, forced, make_loop, saver_cls=None, extra=()):
        setup_corr()
        ctx = prepare(forced, E.PRE[M])
        if ctx is None:
            return None
        if M == "PINPOINT":
            for st in G.st.values():
                GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
            cap_(ctx, KEYS["pin"], E.m_pin)
        elif M in ("PINPOINT_NOCORR", "RANDOM"):
            for st in G.st.values():
                GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
            cap_(ctx, REFRESH.KEY_PINQ, REFRESH.uniform_modes(ids, REFRESH.PINQ_MODE))
        else:
            for st in G.st.values():
                GA.setup_arm(st, Sx.lo0, "questdyn_G")
        for key, modes in extra:
            cap_(ctx, key, modes)
        PC.reset_state(G)
        saver = saver_cls(G, E.pir, DG) if saver_cls is not None else None
        try:
            res = make_loop(ctx, saver)
        finally:
            del saver
            for st in G.st.values():
                st.mode = REFRESH.DENSE_MODE
        return ctx, res
    E.method_pass = method_pass

    def dense_graph_ready(key, modes):
        E.pir.restore(G, Sx.snap)
        for st in G.st.values():
            st.mode = REFRESH.DENSE_MODE
        if modes is None:
            E.pir.ensure_graph(G, Sx.graphs, key)
        else:
            c, s, cold = REFRESH._capture(Sx, key, modes)
            for st in G.st.values():
                st.mode = REFRESH.DENSE_MODE
            E.pir.ensure_graph(G, Sx.graphs, key)
        E.pir.restore(G, Sx.snap)
    E.dense_graph_ready = dense_graph_ready

    def drop_graphs():
        for k in list(Sx.graphs):
            if k != "fa3dense":
                Sx.graphs.pop(k)
        gc.collect(); torch.cuda.empty_cache()
    E.drop_graphs = drop_graphs
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--only", default="", help="comma list of task|doc to run (default: all items)")
    ap.add_argument("--skip", default="", help="comma list of stage names to skip")
    ap.add_argument("--methods", default=",".join(METHODS))
    a = ap.parse_args()
    T0 = time.time()
    os.makedirs(os.path.join(a.out, "stages"), exist_ok=True); os.makedirs(os.path.join(a.out, "tokens"), exist_ok=True)
    methods = [m for m in a.methods.split(",") if m]
    skip = set(x for x in a.skip.split(",") if x)
    STAGES = ["ref", "dms"] + ["free_" + m for m in methods] + ["sw_" + m for m in methods] + ["acc_" + n for n, _, _ in ACC_PASSES]
    stages = [s for s in STAGES if s not in skip]
    cases = []
    for line in open(a.items, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); cases.append((r["task"], int(r["doc_id"])))
    if a.only:
        want = set(a.only.split(","))
        cases = [c for c in cases if f"{c[0]}|{c[1]}" in want]

    def stage_path(cid, st):
        return os.path.join(a.out, "stages", f"{safe(cid)}__{st}.json")

    def stage_done(cid, st):
        return os.path.isfile(stage_path(cid, st))

    def stage_mark(cid, st, obj):
        tmp = stage_path(cid, st) + ".tmp"
        json.dump(obj, open(tmp, "w")); os.replace(tmp, stage_path(cid, st))

    def stage_load(cid, st):
        return json.load(open(stage_path(cid, st)))

    def fail_path(cid, st):
        return os.path.join(a.out, "stages", f"{safe(cid)}__{st}.fails")

    def fail_count(cid, st):
        p = fail_path(cid, st)
        return int(open(p).read().strip() or 0) if os.path.isfile(p) else 0

    def fail_bump(cid, st):
        open(fail_path(cid, st), "w").write(str(fail_count(cid, st) + 1))

    def pending(cid):
        return [s for s in stages if not stage_done(cid, s) and fail_count(cid, s) < MAX_TRIES]

    todo = [c for c in cases if pending(f"{c[0]}|{c[1]}")]
    print(f"[items] {len(cases)} cases, {len(todo)} with pending stages, methods {methods}, skip {sorted(skip)}", flush=True)
    if not todo:
        print("[items] ZZFINISHEDZZ", flush=True)
        return 0
    E = build_env(a)
    torch, L, PC, SL, RL, CL, OL, REFRESH, DG = E.torch, E.L, E.PC, E.SL, E.RL, E.CL, E.OL, E.REFRESH, E.DG
    Sx, G, pir, spec, sep = E.Sx, E.G, E.pir, E.spec, E.sep
    json.dump(dict(session_layer_ids=sorted(E.ids), gdn_layers=len(G.lin.rec), nsel=E.nsel, methods=methods, keys=E.KEYS_M, n_sites=N_SITES, acc_passes=[list(x) for x in ACC_PASSES],
                   cap=int(os.environ.get("LEAN_CAP", "0")), refresh_R=spec["R"], quest_pages=OL.QUEST_PAGES, quest_page=OL.PAGE, rnd_nsel=OL.RANDOM_NSEL),
              open(os.path.join(a.out, "swap_layers.json"), "w"), indent=1)
    rp = os.path.join(a.out, "swap_rows.jsonl")
    tp = os.path.join(a.out, "swap_trials.jsonl")
    sp = os.path.join(a.out, "swap_steps.jsonl")
    ckp = os.path.join(a.out, "swap_check.jsonl")
    stp = os.path.join(a.out, "swap_stages.jsonl")
    msp = os.path.join(a.out, "swap_ms.jsonl")
    c8p = os.path.join(a.out, "swap_acc.jsonl")
    cid_to_case = {f"{t}|{d}": (t, d) for t, d in cases}

    def r_pass(T, flips):
        E.dense_graph_ready("fa3dense", None)
        res = OL.dense_loop_h(Sx, T, torch, flips=flips, keep_lp=True, keep_hid=True)
        if flips:
            Mmax = max(flips) - 1
            n0 = Sx.n0
            res["kv"] = {lid: (st.Kd[0, n0:n0 + Mmax].detach().cpu().clone(), st.Vd[0, n0:n0 + Mmax].detach().cpu().clone()) for lid, st in G.st.items()}
        else:
            res["kv"] = {}
        return res

    def run_case(cid):
        task, doc = cid_to_case[cid]
        E.cid_cur[0] = cid
        E.B.cases_sel = [[task, int(doc)]]
        case = E.B.case_list()[0]
        if not stage_done(cid, "ref"):
            t0 = time.time()
            pre_e, st_e = E.prefill(case, False)
            jwrite(stp, dict(case_id=cid, stage="ref", **st_e))
            r = L.run_arm(Sx, "dense_FA3")
            if r is None:
                raise RuntimeError("FA3 run: answer ended inside the warm-up")
            Atok = [int(x) for x in r["tokens"]]
            f1A = L._score(Sx, Atok)
            try:
                L._after_arm_graphs(Sx, "dense_FA3")
            except Exception:
                pass
            jwrite(rp, dict(case_id=cid, tag="FA3_free", ntok=len(Atok), item_f1=f1A, first_token=int(Sx.first), n0=Sx.n0, T_prefill_s=pre_e / 1e3, arm_seconds=time.time() - t0))
            json.dump(dict(case_id=cid, tokens=Atok), open(os.path.join(a.out, "tokens", safe(cid) + "__FA3.json"), "w"))
            stage_mark(cid, "ref", dict(tokens=Atok, item_f1=f1A, T_prefill_s=pre_e / 1e3))
            print(f"[items] {cid} FA3 free run: F1 {f1A} ntok {len(Atok)} exact prefill {pre_e / 1e3:.0f} s ({time.time() - t0:.0f} s)", flush=True)
        ref = stage_load(cid, "ref")
        T = [int(x) for x in ref["tokens"]]
        if not pending(cid):
            return
        t0 = time.time()
        pre_p, st_p = E.prefill(case, True)
        jwrite(stp, dict(case_id=cid, stage="pp_prefill", **st_p))
        print(f"[items] {cid} PointPref v3 prefill {pre_p / 1e3:.0f} s, first token {Sx.first} (FA3 T[0] {T[0]}), n0 {Sx.n0} lo0 {Sx.lo0}", flush=True)

        def run_stage(name, fn):
            if name not in stages or stage_done(cid, name) or fail_count(cid, name) >= MAX_TRIES:
                return
            t1 = time.time()
            try:
                fn()
            except Exception as e:
                fail_bump(cid, name)
                jwrite(rp, dict(case_id=cid, tag="ERROR", stage=name, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:], seconds=time.time() - t1))
                print(f"[items] {cid} stage {name} FAILED {type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-2500:]}", flush=True)
                try:
                    for st in G.st.values():
                        st.mode = REFRESH.DENSE_MODE
                    gc.collect(); torch.cuda.empty_cache()
                except Exception:
                    pass

        def st_dms():
            t1 = time.time()
            E.dense_graph_ready("fa3dense", None)
            toks, ev, wall = OL.dense_free_timed(Sx, T[0], a.max_new, torch)
            f1d = L._score(Sx, toks)
            jwrite(msp, dict(case_id=cid, method="DENSE", ev_ms=ev, wall_ms=wall, kinds=["dense"] * len(ev)))
            jwrite(rp, dict(case_id=cid, tag="DENSE_PINPOINT_free", ntok=len(toks), item_f1=f1d, equals_FA3=bool(toks == T), first_div_vs_FA3=RL.first_div(T, toks), arm_seconds=time.time() - t1))
            stage_mark(cid, "dms", dict(item_f1=f1d, ntok=len(toks)))
            print(f"[items] {cid} dense free run on the PointPref prefill: F1 {f1d} ntok {len(toks)} median step {sorted(ev)[len(ev) // 2]:.1f} ms ({time.time() - t1:.0f} s)", flush=True)
        run_stage("dms", st_dms)

        def mk_free(M):
            def st_free():
                t1 = time.time()
                plan5 = lambda spec_, j, last, cur, ntok: E.PLAN6[M](spec_, j, last, cur, ntok, sep)

                def mk(ctx, sv):
                    res = PC.pc_loop(Sx, spec, ctx, E.KEYS_M[M], Sx.max_new, plan5, pir.ensure_graph, torch, True, None)
                    res["keys"] = OL.read_clp(G, torch)
                    return res
                out = E.method_pass(M, None, mk)
                if out is None:
                    raise RuntimeError("free run: answer ended inside the warm-up")
                ctx, loop = out
                tok = [int(x) for x in loop["tokens"]]
                f1m = L._score(Sx, tok)
                fd = RL.first_div(T, tok)
                kr = loop["keys"]
                keys_read = dict(sel_mean_min_over_layers=min(x["sel_mean"] for x in kr), sel_mean_max_over_layers=max(x["sel_mean"] for x in kr),
                                 sel_min=min(x["sel_min"] for x in kr), sel_max=max(x["sel_max"] for x in kr), tail=kr[0]["tail"], clp_mean=sum(x["clp_mean"] for x in kr) / len(kr))
                jwrite(msp, dict(case_id=cid, method=M, ev_ms=loop["step_ms"], wall_ms=loop["step_wall_ms"], kinds=loop["kinds"]))
                jwrite(rp, dict(case_id=cid, tag="FREE", method=M, ntok=len(tok), item_f1=f1m, f1_index=fd, lenT=len(T), keys_read=keys_read, n_refresh=sum(1 for k in loop["kinds"] if k == "refresh"),
                                capture_ms=dict(cold=ctx["cap_cold_ms"], warm=ctx["cap_warm_ms"]), arm_seconds=time.time() - t1))
                json.dump(dict(case_id=cid, tokens=tok), open(os.path.join(a.out, "tokens", safe(cid) + "__free_" + M + ".json"), "w"))
                stage_mark(cid, "free_" + M, dict(item_f1=f1m, f1=fd, ntok=len(tok)))
                med = sorted(loop["step_ms"])[len(loop["step_ms"]) // 2]
                print(f"[items] {cid} free {M}: F1 {f1m} ntok {len(tok)} first divergence {fd} median step {med:.1f} ms keys-read {keys_read['sel_mean_min_over_layers']:.0f}..{keys_read['sel_mean_max_over_layers']:.0f} ({time.time() - t1:.0f} s)", flush=True)
            return st_free
        for M in methods:
            run_stage("free_" + M, mk_free(M))

        S0C = {}

        def get_s0(M):
            if M in S0C:
                return S0C[M]
            t1 = time.time()
            out0 = E.method_pass(M, T, lambda ctx, sv: SL.swap_loop(Sx, spec, ctx, E.KEYS_M[M], pir, DG, None, E.PLAN6[M], sep, Sx.max_new, T, torch,
                                                                    flips=set(range(len(T))), trial_fn=None))
            if out0 is None:
                raise RuntimeError("S0 pass: answer ended inside the warm-up")
            ctx0, lp0 = out0
            fl = [x["idx"] for x in lp0["rows"] if x["flip_tgt"]]
            sites = fl[:N_SITES]
            if not stage_done(cid, "s0_" + M):
                for x in lp0["rows"]:
                    jwrite(sp, dict(case_id=cid, method=M, tag="S0", **x))
                f1m = stage_load(cid, "free_" + M)["f1"] if stage_done(cid, "free_" + M) else None
                jwrite(rp, dict(case_id=cid, tag="S0", method=M, n_steps=len(lp0["rows"]), n_flips=len(fl), sites=sites, first_flip=(fl[0] if fl else None), f1_free=f1m,
                                first_flip_equals_f1=bool(fl and fl[0] == f1m), tokens_equal_T=bool(lp0["tokens"] == T[:len(lp0["tokens"])]), arm_seconds=time.time() - t1))
                stage_mark(cid, "s0_" + M, dict(sites=sites, n_flips=len(fl)))
                print(f"[items] {cid} S0 {M}: steps {len(lp0['rows'])} flips {len(fl)} sites {sites} ({time.time() - t1:.0f} s)", flush=True)
            S0C[M] = (lp0, sites)
            return S0C[M]

        sw_todo = [M for M in methods if "sw_" + M in stages and not stage_done(cid, "sw_" + M) and fail_count(cid, "sw_" + M) < MAX_TRIES]
        acc_todo = [n for n, _, _ in ACC_PASSES if "acc_" + n in stages and not stage_done(cid, "acc_" + n) and fail_count(cid, "acc_" + n) < MAX_TRIES]
        union = set()
        for M in sw_todo:
            try:
                union |= set(get_s0(M)[1])
            except Exception as e:
                fail_bump(cid, "sw_" + M)
                jwrite(rp, dict(case_id=cid, tag="ERROR", stage="s0_" + M, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
                print(f"[items] {cid} S0 {M} FAILED {type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-2500:]}", flush=True)
        sw_todo = [M for M in sw_todo if M in S0C]
        Rd = None
        if sw_todo or acc_todo:
            t1 = time.time()
            Rd = r_pass(T, union)
            jwrite(rp, dict(case_id=cid, tag="R", n_steps=Rd["n_steps"], n_agree=Rd["n_agree"], first_miss=Rd["first_miss"], n_state_saved=len(Rd["state"]), n_lp=len(Rd["lp"]),
                            joint_sites=sorted(union), arm_seconds=time.time() - t1))
            print(f"[items] {cid} pass R: dense own top-1 equals FA3 in {Rd['n_agree']}/{Rd['n_steps']} steps (first miss {Rd['first_miss']}), swap sites {sorted(union)} {time.time() - t1:.0f} s", flush=True)

        def mk_sw(M):
            def st_sw():
                lp0, sites = S0C[M]
                if not sites:
                    stage_mark(cid, "sw_" + M, dict(skipped="no flip inside the answer")); return
                t1 = time.time()
                holder = {}
                f1m = stage_load(cid, "free_" + M)["f1"] if stage_done(cid, "free_" + M) else None

                def mk_loop(ctx, saver):
                    swp = CL.ControlSwapper(G, Sx.n0, Rd["kv"], Rd["state"], torch)
                    arms = SL.make_arms(sorted(G.st), sorted(G.lin.rec), SW_ARMS)

                    def tf(info):
                        rows = RL.run_trials2(info, arms, swp, G, pir, Sx, saver, torch, Rd["logits"][info["idx"]], info["ls0"], T)
                        for r in rows:
                            jwrite(tp, dict(case_id=cid, method=M, f1_free=f1m, **r))
                        holder.setdefault("s0_identical", []).append((info["idx"], bool(torch.equal(info["ls0"].cpu(), lp0["flip_logits"][info["idx"]]))))
                        return rows
                    return SL.swap_loop(Sx, spec, ctx, E.KEYS_M[M], pir, DG, saver, E.PLAN6[M], sep, Sx.max_new, T, torch, flips=set(sites), trial_fn=tf)
                outw = E.method_pass(M, T, mk_loop, RL.CorrSaver)
                if outw is None:
                    raise RuntimeError("SW pass: answer ended inside the warm-up")
                ctxw, lpw = outw
                same_top = len(lp0["rows"]) == len(lpw["rows"]) and all(x["sp_top"] == y["sp_top"] and x["sp_val"] == y["sp_val"] for x, y in zip(lp0["rows"], lpw["rows"]))
                s0id = holder.get("s0_identical", [])
                jwrite(rp, dict(case_id=cid, tag="SW", method=M, arms=SW_ARMS, sites=sites, f1_free=f1m, n_trials=len(s0id), n_replay_bad=lpw["n_replay_bad"], s0_identical=s0id,
                                continuation_equals_S0_pass=bool(same_top), n_trial_rows=len(lpw["trial_rows"]), arm_seconds=time.time() - t1))
                print(f"[items] {cid} SW {M}: trials {len(s0id)} replay_bad {lpw['n_replay_bad']} S0 logits identical to pass S0 {sum(1 for _, v in s0id if v)}/{len(s0id)} "
                      f"continuation equals S0 pass {same_top} ({time.time() - t1:.0f} s)", flush=True)
                stage_mark(cid, "sw_" + M, dict(sites=sites, replay_bad=lpw["n_replay_bad"]))
            return st_sw
        for M in sw_todo:
            run_stage("sw_" + M, mk_sw(M))

        for name, k, sparse in ACC_PASSES:
            def st_acc(name=name, k=k, sparse=sparse):
                t1 = time.time()
                out = E.method_pass("PINPOINT", T, lambda ctx, sv: OL.acc_loop(Sx, spec, ctx, E.KEYS_M["PINPOINT"], KEYS["dense"], pir, E.plan_step, sep, T, torch, k, sparse, Rd["lp"], Rd["hid"]),
                                    None, extra=[(KEYS["dense"], E.m_controld)])
                if out is None:
                    raise RuntimeError("ACC pass: answer ended inside the warm-up")
                ctxk, res = out
                for x in res["rows"]:
                    jwrite(c8p, dict(case_id=cid, pass_name=name, k=k, sparse=sparse, **x))
                allq = all(x["lp_equal"] and x["kl"] == 0.0 and x["hid_equal"] and x["l2"] == 0.0 for x in res["rows"])
                summ = dict(case_id=cid, tag="ACC", pass_name=name, k=k, sparse=sparse, last_idx=res["last_idx"], stop=res["stop"], n_rows=len(res["rows"]), all_bit_identical_to_dense=allq,
                            n_flips=sum(1 for x in res["rows"] if x["flip"]), arm_seconds=time.time() - t1)
                jwrite(rp, summ)
                if name == "none":
                    jwrite(ckp, dict(case_id=cid, control="ACC_none_equals_dense_lp_and_hidden", n_rows=len(res["rows"]), all_bit_identical=allq))
                stage_mark(cid, "acc_" + name, summ)
                print(f"[items] {cid} ACC {name}: rows {len(res['rows'])} to idx {res['stop']} bit-identical (lp and hidden) {allq} flips {summ['n_flips']} ({time.time() - t1:.0f} s)", flush=True)
            if Rd is not None or stage_done(cid, "acc_" + name):
                run_stage("acc_" + name, st_acc)
        Rd = None
        S0C.clear()
        gc.collect()

    for t, d in todo:
        cid = f"{t}|{d}"
        tc = time.time()
        try:
            run_case(cid)
        except Exception as e:
            jwrite(rp, dict(case_id=cid, tag="ERROR", stage="case", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
            print(f"[items] {cid} CASE FAILED {type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-2500:]}", flush=True)
        try:
            E.drop_graphs()
        except Exception:
            pass
        print(f"[items] {cid} case seconds {time.time() - tc:.0f}; elapsed {time.time() - T0:.0f} s", flush=True)
    left = [c for c in cases if pending(f"{c[0]}|{c[1]}")]
    print(("[items] ZZFINISHEDZZ" if not left else f"[items] INCOMPLETE {len(left)} cases") + f" elapsed {time.time() - T0:.0f} s", flush=True)
    return 0 if not left else 5


if __name__ == "__main__":
    sys.exit(main())
