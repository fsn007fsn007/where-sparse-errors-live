"""Runner for the state-swap study on the corrected system (8 prompts) and, with stages skipped, the frozen 32-case estimation set."""
import argparse, gc, json, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

PREFILL_ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")
ARM_B = "fast_big96_R16"
KEYS = {"pin": "swt_Corr_pin", "refresh": "swt_Corr_ref", "dense": "swt_control_dense", "c4": "swt_control_c4"}
C3_STEPS = (16, 48, 96, 160, 240)
C1_PASSES = (("none", 0, False), ("k0", 0, True), ("k1", 1, True), ("k16", 16, True), ("k4", 4, True), ("k64", 64, True))
CONT = (("contS0", None), ("contB", "B"), ("contR1", 1), ("contR2", 2))
STAGES = ("ref", "corr", "swap") + tuple("c1_" + n for n, _, _ in C1_PASSES) + tuple(n for n, _ in CONT) + ("c4a", "c4b")
C4_SEED = 20261125
MAX_TRIES = 2


def safe(cid):
    return cid.replace("|", "_")


def jwrite(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=str) + "\n"); f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--only", default="", help="comma list of task|doc to run (default: all items)")
    ap.add_argument("--skip", default="", help="comma list of stage names to skip (cost cut: e.g. c4b or c1_k4,c1_k64)")
    a = ap.parse_args()
    T0 = time.time()
    os.makedirs(os.path.join(a.out, "stages"), exist_ok=True); os.makedirs(os.path.join(a.out, "tokens"), exist_ok=True)
    skip = set(x for x in a.skip.split(",") if x)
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
    print(f"[control] {len(cases)} cases, {len(todo)} with pending stages, skip {sorted(skip)}", flush=True)
    if not todo:
        print("[control] ZZFINISHEDZZ", flush=True)
        return 0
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
    EXACT0 = PC.exact_pass
    spec = FAST.parse_any(ARM_B)[1]
    need = FAST.lcap_needed([spec])
    if int(os.environ.get("PINPOINT_LCAP", "0")) < need:
        raise SystemExit(f"PINPOINT_LCAP must be >= {need}")
    L.MEMLOG.update(path=os.path.join(a.out, "control_memory.jsonl"), card="CONTROL", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "REFRESH_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    cj = os.path.join(a.out, "cases_control.json")
    json.dump([[t, int(d)] for t, d in cases], open(cj, "w"))
    B = ph.Backend(mods, a.items, cj)
    Sx = L.Session(B, a.max_new, once=True)
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    G = Sx.G
    GA = L.GA
    ids = list(G.st)
    PC.install(L.MODS["ch"], L.MODS["pk"].MODE, GA, FASTREF, FAST, torch, FASTREF.SINK, FASTREF.BLOCK)
    PCV.install(L.MODS["ch"], L.MODS["pk"].MODE, GA, FASTREF, FAST, torch, FASTREF.SINK, FASTREF.BLOCK)
    CL.install(L.MODS["ch"], torch, dense_mode=REFRESH.DENSE_MODE)
    PA.install_attend(GA, lambda: GA._FG)
    PC.CFG["spec"] = spec
    nsel = spec["nblocks"]
    mode_ev = FAST.event_mode(spec)
    m_ev = DQ.layer_modes(ids, [], PC.PC_EV)
    m_pin = DQ.layer_modes(ids, [], PCV.PC_CORR)
    m_controld = {lid: CL.CONTROL_DENSE for lid in ids}
    m_c4 = {lid: CL.CONTROL_C4 for lid in ids}
    reg = FASTREF.Registry()
    pir = Sx.pir
    sep = QUALITY.build_sep_ids(lambda i: B.tok.decode([i]), len(B.tok)) if spec.get("bound") else set()
    plan_step = QUALITY.plan_step
    rp = os.path.join(a.out, "control_rows.jsonl")
    tp = os.path.join(a.out, "control_trials.jsonl")
    sp = os.path.join(a.out, "control_steps.jsonl")
    ckp = os.path.join(a.out, "control_check.jsonl")
    stp = os.path.join(a.out, "control_stages.jsonl")
    c1p = os.path.join(a.out, "control_c1.jsonl")
    c4p = os.path.join(a.out, "control_c4.jsonl")
    json.dump(dict(session_layer_ids=sorted(ids), gdn_layers=len(G.lin.rec), nsel=nsel, sink=FASTREF.SINK, block=FASTREF.BLOCK, keys=KEYS,
                   cap=int(os.environ.get("LEAN_CAP", "0")), refresh_R=spec["R"], c3_steps=C3_STEPS, c1_passes=[list(x) for x in C1_PASSES],
                   c4_scale=CL.C4_SCALE, c4_seed=C4_SEED), open(os.path.join(a.out, "control_layers.json"), "w"), indent=1)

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

    def cap_(ctx, key, modes):
        c, s, cold = REFRESH._capture(Sx, key, modes)
        reg.note(key, c, s, cold)
        REFRESH._account(ctx, c, s, cold)

    cid_cur = [""]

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
        print(f"[control] layer-0 Triton hook check (random q): {chk}", flush=True)
        jwrite(ckp, dict(case_id=cid_cur[0], hook_check_real_cache=chk))
        cap_(ctx, KEYS["refresh"], m_ev)

    def prepare(forced):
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
        pre_corr(ctx)
        sel, sel_ms, topin_ms = L._select_once(S, "question_pinned", "PinDec_k12", S.lo0)
        L.ACC["pack_ms"] = 0.0
        t0 = L._now()
        S.qg.fill_pack(G, sel, S.n0, S.max_new + 16)
        ctx.update(sel_ms=sel_ms, topin_ms=topin_ms, pack_ms=L._now() - t0, sel=sel)
        return ctx

    def corr_pass(forced, make_loop, saver_cls=None, extra=()):
        setup_corr()
        ctx = prepare(forced)
        if ctx is None:
            return None
        for st in G.st.values():
            GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
        cap_(ctx, KEYS["pin"], m_pin)
        for key, modes in extra:
            cap_(ctx, key, modes)
        PC.reset_state(G)
        saver = saver_cls(G, pir, DG) if saver_cls is not None else None
        try:
            res = make_loop(ctx, saver)
        finally:
            del saver
            for st in G.st.values():
                st.mode = REFRESH.DENSE_MODE
        return ctx, res

    def dense_graph_ready(key, modes):
        pir.restore(G, Sx.snap)
        CL.ensure_c4_buffers(G, torch)
        for st in G.st.values():
            st.mode = REFRESH.DENSE_MODE
        if modes is None:
            pir.ensure_graph(G, Sx.graphs, key)
        else:
            c, s, cold = REFRESH._capture(Sx, key, modes)
            for st in G.st.values():
                st.mode = REFRESH.DENSE_MODE
            pir.ensure_graph(G, Sx.graphs, key)
        pir.restore(G, Sx.snap)

    def r_pass(T, flips):
        dense_graph_ready("fa3dense", None)
        res = CL.dense_loop(Sx, T, torch, flips=flips, keep_lp=True)
        if flips:
            Mmax = max(flips) - 1
            n0 = Sx.n0
            res["kv"] = {lid: (st.Kd[0, n0:n0 + Mmax].detach().cpu().clone(), st.Vd[0, n0:n0 + Mmax].detach().cpu().clone()) for lid, st in G.st.items()}
        else:
            res["kv"] = {}
        return res

    cid_to_case = {f"{t}|{d}": (t, d) for t, d in cases}

    def run_case(cid):
        task, doc = cid_to_case[cid]
        cid_cur[0] = cid
        B.cases_sel = [[task, int(doc)]]
        case = B.case_list()[0]
        if not stage_done(cid, "ref"):
            t0 = time.time()
            pre_e, st_e = prefill(case, False)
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
            stage_mark(cid, "ref", dict(tokens=Atok, item_f1=f1A))
            print(f"[control] {cid} FA3 free run: F1 {f1A} ntok {len(Atok)} ({time.time() - t0:.0f} s)", flush=True)
        ref = stage_load(cid, "ref")
        T = [int(x) for x in ref["tokens"]]
        if not pending(cid):
            return
        t0 = time.time()
        pre_p, st_p = prefill(case, True)
        jwrite(stp, dict(case_id=cid, stage="pp_prefill", **st_p))
        print(f"[control] {cid} PointPref v3 prefill {pre_p / 1e3:.0f} s, first token {Sx.first} (FA3 T[0] {T[0]})", flush=True)

        def run_stage(name, fn):
            if name not in stages or stage_done(cid, name) or fail_count(cid, name) >= MAX_TRIES:
                return
            t1 = time.time()
            try:
                fn()
            except Exception as e:
                fail_bump(cid, name)
                jwrite(rp, dict(case_id=cid, tag="ERROR", stage=name, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:], seconds=time.time() - t1))
                print(f"[control] {cid} stage {name} FAILED {type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-2500:]}", flush=True)
                try:
                    for st in G.st.values():
                        st.mode = REFRESH.DENSE_MODE
                    gc.collect(); torch.cuda.empty_cache()
                except Exception:
                    pass

        def st_corr():
            t1 = time.time()
            plan = lambda spec_, j, last, cur, ntok: plan_step(spec_, j, last, cur, ntok, sep)
            out = corr_pass(None, lambda ctx, sv: PC.pc_loop(Sx, spec, ctx, KEYS, Sx.max_new, plan, pir.ensure_graph, torch, False, "CorrTriton"))
            if out is None:
                raise RuntimeError("corrected free run: answer ended inside the warm-up")
            ctxc, loop = out
            Btok = [int(x) for x in loop["tokens"]]
            f1B = L._score(Sx, Btok)
            f1_ = RL.first_div(T, Btok)
            note = "B longer than A: first difference at len(A), no teacher-forced checkpoint" if (f1_ is not None and f1_ >= len(T)) else None
            nref = sum(1 for k in loop["kinds"] if k == "refresh")
            jwrite(rp, dict(case_id=cid, tag="CORR_free", ntok=len(Btok), item_f1=f1B, f1_index=f1_, f1_note=note, n_refresh=nref, lenA=len(T), arm_seconds=time.time() - t1))
            json.dump(dict(case_id=cid, tokens=Btok), open(os.path.join(a.out, "tokens", safe(cid) + "__CORR.json"), "w"))
            stage_mark(cid, "corr", dict(tokens=Btok, item_f1=f1B, f1=f1_, f1_note=note))
            print(f"[control] {cid} corrected PinDec free run: F1 {f1B} ntok {len(Btok)} first divergence from FA3: {f1_} ({time.time() - t1:.0f} s)", flush=True)
        run_stage("corr", st_corr)
        if not stage_done(cid, "corr"):
            raise RuntimeError("stage corr missing: later stages need f1")
        corr = stage_load(cid, "corr")
        f1 = corr["f1"]
        Btok = [int(x) for x in corr["tokens"]]
        f1_ok = f1 is not None and 12 < f1 < len(T)
        c3 = sorted(s for s in C3_STEPS if 13 < s < len(T))
        fset = set(c3) | ({int(f1)} if f1_ok else set())
        jwrite(rp, dict(case_id=cid, tag="PLAN", f1=f1, f1_ok=f1_ok, lenT=len(T), c3_steps=c3, flips=sorted(fset)))
        need_R = [s for s in stages if s not in ("ref", "corr") and not stage_done(cid, s) and fail_count(cid, s) < MAX_TRIES and not (s in ("swap",) and not fset)
                  and not (s.startswith("cont") and not f1_ok) and s not in ("c4a",)]
        Rd = None
        if need_R:
            t1 = time.time()
            Rd = r_pass(T, fset)
            jwrite(rp, dict(case_id=cid, tag="R", n_steps=Rd["n_steps"], n_agree=Rd["n_agree"], first_miss=Rd["first_miss"], n_state_saved=len(Rd["state"]), n_lp=len(Rd["lp"]),
                            arm_seconds=time.time() - t1))
            print(f"[control] {cid} pass R: dense own top-1 equals FA3 in {Rd['n_agree']}/{Rd['n_steps']} steps (first miss {Rd['first_miss']}) {time.time() - t1:.0f} s", flush=True)
        arm_names = ["A", "B", "C", "D", "SELF", "RANDOM1", "RANDOM2"]
        swp_holder = {}

        def st_swap():
            if not fset:
                stage_mark(cid, "swap", dict(skipped="no flip step inside the answer")); return
            t1 = time.time()
            out0 = corr_pass(T, lambda ctx, sv: SL.swap_loop(Sx, spec, ctx, KEYS, pir, DG, None, plan_step, sep, Sx.max_new, T, torch, flips=fset, trial_fn=None))
            if out0 is None:
                raise RuntimeError("S0 pass: answer ended inside the warm-up")
            ctx0, lp0 = out0
            for x in lp0["rows"]:
                jwrite(sp, dict(case_id=cid, tag="S0", **x))
            fl0 = [x["idx"] for x in lp0["rows"] if x["flip_tgt"]]
            first_flip = fl0[0] if fl0 else None
            jwrite(rp, dict(case_id=cid, tag="S0", n_steps=len(lp0["rows"]), n_flips=len(fl0), first_flip=first_flip, first_flip_equals_f1=bool(first_flip == f1),
                            tokens_equal_T=bool(lp0["tokens"] == T[:len(lp0["tokens"])]), arm_seconds=time.time() - t1))
            print(f"[control] {cid} pass S0 (forced): steps {len(lp0['rows'])} flips {len(fl0)} first flip {first_flip} == f1 {f1}: {first_flip == f1} {time.time() - t1:.0f} s", flush=True)
            t1 = time.time()
            holder = {}

            def mk_loop(ctx, saver):
                swp = CL.ControlSwapper(G, Sx.n0, Rd["kv"], Rd["state"], torch)
                swp_holder["swp"] = swp
                arms = CL.make_control_arms(sorted(G.st), sorted(G.lin.rec), arm_names)

                def tf(info):
                    rows = RL.run_trials2(info, arms, swp, G, pir, Sx, saver, torch, Rd["logits"][info["idx"]], info["ls0"], T)
                    for r in rows:
                        jwrite(tp, dict(case_id=cid, **r))
                    holder.setdefault("s0_identical", []).append((info["idx"], bool(torch.equal(info["ls0"].cpu(), lp0["flip_logits"][info["idx"]]))))
                    return rows
                return SL.swap_loop(Sx, spec, ctx, KEYS, pir, DG, saver, plan_step, sep, Sx.max_new, T, torch, flips=fset, trial_fn=tf)
            outw = corr_pass(T, mk_loop, RL.CorrSaver)
            if outw is None:
                raise RuntimeError("SW pass: answer ended inside the warm-up")
            ctxw, lpw = outw
            for x in lpw["rows"]:
                jwrite(sp, dict(case_id=cid, tag="SW", **x))
            same_top = len(lp0["rows"]) == len(lpw["rows"]) and all(x["sp_top"] == y["sp_top"] and x["sp_val"] == y["sp_val"] for x, y in zip(lp0["rows"], lpw["rows"]))
            s0id = holder.get("s0_identical", [])
            for x in swp_holder["swp"].rnd_log:
                jwrite(ckp, dict(case_id=cid, rnd_log=x))
            jwrite(rp, dict(case_id=cid, tag="SW", arms=arm_names, flips=sorted(fset), f1=f1, n_flip_trials=len(s0id), n_replay_bad=lpw["n_replay_bad"], s0_identical=s0id,
                            continuation_equals_S0_pass=bool(same_top), n_trial_rows=len(lpw["trial_rows"]), arm_seconds=time.time() - t1))
            print(f"[control] {cid} pass SW: trials {len(s0id)} replay_bad {lpw['n_replay_bad']} S0 logits identical to pass S0 {sum(1 for _, v in s0id if v)}/{len(s0id)} "
                  f"continuation equals S0 pass {same_top} {time.time() - t1:.0f} s", flush=True)
            stage_mark(cid, "swap", dict(f1=f1, flips=sorted(fset), replay_bad=lpw["n_replay_bad"]))
        run_stage("swap", st_swap)

        for name, k, sparse in C1_PASSES:
            def st_c1(name=name, k=k, sparse=sparse):
                t1 = time.time()
                out = corr_pass(T, lambda ctx, sv: CL.c1_loop(Sx, spec, ctx, KEYS, KEYS["dense"], pir, plan_step, sep, T, torch, k, sparse, Rd["lp"]), None, extra=[(KEYS["dense"], m_controld)])
                if out is None:
                    raise RuntimeError("C1 pass: answer ended inside the warm-up")
                ctxk, res = out
                for x in res["rows"]:
                    jwrite(c1p, dict(case_id=cid, pass_name=name, k=k, sparse=sparse, **x))
                allq = all(x["lp_equal"] and x["kl"] == 0.0 for x in res["rows"])
                summ = dict(case_id=cid, tag="C1", pass_name=name, k=k, sparse=sparse, last_idx=res["last_idx"], stop=res["stop"], n_rows=len(res["rows"]), all_bit_identical_to_dense=allq,
                            n_flips=sum(1 for x in res["rows"] if x["flip"]), arm_seconds=time.time() - t1)
                jwrite(rp, summ)
                if name == "none":
                    jwrite(ckp, dict(case_id=cid, control="C1_i_no_sparse_equals_dense", n_rows=len(res["rows"]), all_bit_identical=allq))
                stage_mark(cid, "c1_" + name, summ)
                print(f"[control] {cid} C1 {name}: rows {len(res['rows'])} to idx {res['stop']} bit-identical-to-dense {allq} flips {summ['n_flips']} {time.time() - t1:.0f} s", flush=True)
            if Rd is not None or stage_done(cid, "c1_" + name):
                run_stage("c1_" + name, st_c1)

        for sname, who in CONT:
            def st_cont(sname=sname, who=who):
                if not f1_ok:
                    stage_mark(cid, sname, dict(skipped=f"no checkpoint (f1={f1})")); return
                t1 = time.time()
                holder = {}

                def mk_cont(ctx, saver):
                    swp = CL.ControlSwapper(G, Sx.n0, Rd["kv"], Rd["state"], torch) if who is not None else None
                    holder["swp"] = swp
                    gdn = sorted(G.lin.rec)
                    if who is None:
                        fn = None
                    elif who == "B":
                        fn = lambda idx: swp.apply_gdn(gdn, idx)
                    else:
                        rl = CL.RndLayers(gdn); rl.seed = int(who)
                        fn = lambda idx: swp.apply_gdn(rl, idx)
                    return RL.cont_loop(Sx, spec, ctx, KEYS, pir, plan_step, sep, Sx.max_new, T, torch, f1, swap_fn=fn)
                outc = corr_pass(T, mk_cont)
                if outc is None:
                    raise RuntimeError(f"{sname}: answer ended inside the warm-up")
                ctxk, res = outc
                toks = [int(x) for x in res["tokens"]]
                f1c = L._score(Sx, toks)
                eq_corr = bool(toks == Btok)
                jwrite(rp, dict(case_id=cid, tag=sname, f1=f1, ntok=len(toks), item_f1=f1c, own_tok_at_f1=res["own_tok_f1"], fa3_tok_at_f1=T[f1],
                                restored_at_f1=bool(res["own_tok_f1"] == T[f1]), forced_phase_agree_all=bool(all(res["agree_before_f1"])), n_forced=len(res["agree_before_f1"]),
                                equals_corr_free_run=eq_corr, first_div_vs_FA3=RL.first_div(T, toks), first_div_vs_corr_free=RL.first_div(Btok, toks), n_free=res["n_free"],
                                ended_eos=bool(toks[-1] in Sx.eos), arm_seconds=time.time() - t1))
                if holder.get("swp") is not None:
                    for x in holder["swp"].rnd_log:
                        jwrite(ckp, dict(case_id=cid, stage=sname, rnd_log=x))
                json.dump(dict(case_id=cid, tokens=toks), open(os.path.join(a.out, "tokens", safe(cid) + "__" + sname + ".json"), "w"))
                stage_mark(cid, sname, dict(item_f1=f1c, ntok=len(toks), equals_corr_free_run=eq_corr))
                print(f"[control] {cid} {sname}: F1 {f1c} ntok {len(toks)} own top-1 at f1 restored {res['own_tok_f1'] == T[f1]} equals corrected free run {eq_corr} ({time.time() - t1:.0f} s)", flush=True)
            if Rd is not None or stage_done(cid, sname) or not f1_ok:
                run_stage(sname, st_cont)

        def st_c4a():
            t1 = time.time()
            dense_graph_ready("fa3dense", None)
            P_tok = CL.dense_free(Sx, T[0], a.max_new)
            f1P = L._score(Sx, P_tok)
            CL.set_c4_scale(G, CL.C4_SCALE)
            dense_graph_ready(KEYS["c4"], m_c4)
            refill = CL.make_refill(G, torch, C4_SEED)
            Q_tok = CL.dense_free(Sx, T[0], a.max_new, refill=refill)
            f1Q = L._score(Sx, Q_tok)
            CL.set_c4_scale(G, 0.0)
            fd = RL.first_div(P_tok, Q_tok)
            jwrite(rp, dict(case_id=cid, tag="C4a", ntok_plain=len(P_tok), ntok_pert=len(Q_tok), item_f1_plain=f1P, item_f1_pert=f1Q, first_div_plain_vs_pert=fd,
                            plain_equals_FA3_ref=bool(P_tok == T), first_div_plain_vs_FA3=RL.first_div(T, P_tok), first_div_pert_vs_FA3=RL.first_div(T, Q_tok),
                            c4_out=dict(CL.INFO), seed=C4_SEED, scale=CL.C4_SCALE, arm_seconds=time.time() - t1))
            json.dump(dict(case_id=cid, plain=P_tok, pert=Q_tok), open(os.path.join(a.out, "tokens", safe(cid) + "__C4a.json"), "w"))
            stage_mark(cid, "c4a", dict(first_div=fd, f1_plain=f1P, f1_pert=f1Q))
            print(f"[control] {cid} C4a: plain F1 {f1P} ntok {len(P_tok)}; perturbed F1 {f1Q} ntok {len(Q_tok)}; first difference {fd} ({time.time() - t1:.0f} s) out {CL.INFO}", flush=True)
        run_stage("c4a", st_c4a)

        def st_c4b():
            t1 = time.time()
            dense_graph_ready(KEYS["c4"], m_c4)
            CL.set_c4_scale(G, 0.0)
            control = CL.dense_loop(Sx, T, torch, lp_ref=Rd["lp"], nmax=48, refill=CL.make_refill(G, torch, C4_SEED))
            ok0 = all(x["lp_equal"] and x["kl"] == 0.0 for x in control["rows"])
            jwrite(ckp, dict(case_id=cid, control="C4b_scale0_equals_dense", n_rows=len(control["rows"]), all_bit_identical=ok0))
            dense_graph_ready(KEYS["c4"], None)
            CL.set_c4_scale(G, CL.C4_SCALE)
            res = CL.dense_loop(Sx, T, torch, lp_ref=Rd["lp"], refill=CL.make_refill(G, torch, C4_SEED))
            CL.set_c4_scale(G, 0.0)
            for x in res["rows"]:
                jwrite(c4p, dict(case_id=cid, **x))
            nfl = sum(1 for x in res["rows"] if x["flip"])
            jwrite(rp, dict(case_id=cid, tag="C4b", n_steps=len(res["rows"]), n_flips_vs_T=nfl, first_flip=next((x["idx"] for x in res["rows"] if x["flip"]), None),
                            kl_median=sorted(x["kl"] for x in res["rows"])[len(res["rows"]) // 2], kl_max=max(x["kl"] for x in res["rows"]), n_lp_equal=sum(1 for x in res["rows"] if x["lp_equal"]),
                            control_scale0_identical=ok0, arm_seconds=time.time() - t1))
            stage_mark(cid, "c4b", dict(n_steps=len(res["rows"]), n_flips=nfl, control_scale0_identical=ok0))
            print(f"[control] {cid} C4b: steps {len(res['rows'])} flips vs T {nfl} scale-0 control identical {ok0} ({time.time() - t1:.0f} s)", flush=True)
        if Rd is not None or stage_done(cid, "c4b"):
            run_stage("c4b", st_c4b)
        Rd = None
        gc.collect()

    for t, d in todo:
        cid = f"{t}|{d}"
        tc = time.time()
        try:
            run_case(cid)
        except Exception as e:
            jwrite(rp, dict(case_id=cid, tag="ERROR", stage="case", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
            print(f"[control] {cid} CASE FAILED {type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-2500:]}", flush=True)
        try:
            for k in list(Sx.graphs):
                if k.startswith("swt_"):
                    Sx.graphs.pop(k)
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass
        print(f"[control] {cid} case seconds {time.time() - tc:.0f}; elapsed {time.time() - T0:.0f} s", flush=True)
    left = [c for c in cases if pending(f"{c[0]}|{c[1]}")]
    print(("[control] ZZFINISHEDZZ" if not left else f"[control] INCOMPLETE {len(left)} cases") + f" elapsed {time.time() - T0:.0f} s", flush=True)
    return 0 if not left else 5


if __name__ == "__main__":
    sys.exit(main())
