"""Runner for the 27B layer-matched test, factorial, transplants and the context-extension conditions."""
import argparse, gc, json, os, sys, time, traceback, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

PREFILL_ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")
ARM_B = "fast_big96_R16"
KEYS = {"pin": "swt_Corr_pin", "refresh": "swt_Corr_ref", "dense": "swt_control_dense"}
METHODS = ("PINPOINT",)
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
    from pinpoint.loops import layer_matched_loops as OM
    if long_mode:
        FASTREF.TAIL_MAX = 6000
        QUALITY.TAIL_MAX = 6000
    E.__dict__.update(DQ=DQ, PC=PC, PCV=PCV, PCK=PCK, REFRESH=REFRESH, QUALITY=QUALITY, FASTREF=FASTREF, FAST=FAST, A=A, ph=ph, L=L, PPF=PPF, PREFILL_V2=PREFILL_V2, PREFILL_V3=PREFILL_V3, PA=PA, DG=DG, SL=SL, RL=RL, CL=CL, OL=OL, OM=OM)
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
    ap.add_argument("--profile", default="e1", choices=["e1", "e3"])
    ap.add_argument("--only", default="", help="comma list of task|doc to run (default: all items)")
    ap.add_argument("--skip", default="", help="comma list of stage names to skip")
    a = ap.parse_args()
    T0 = time.time()
    os.makedirs(os.path.join(a.out, "stages"), exist_ok=True); os.makedirs(os.path.join(a.out, "tokens"), exist_ok=True)
    skip = set(x for x in a.skip.split(",") if x)
    STAGES = ["dms", "free_PINPOINT", "sw_FD"] + (["x_sites"] if a.profile == "e1" else []) + ["acc_k64"]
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
    print(f"[items] {len(cases)} cases, {len(todo)} with pending stages, profile {a.profile}, skip {sorted(skip)}, yarn_len {os.environ.get('ENGINE_YARN_LEN')}", flush=True)
    if not todo:
        print("[items] ZZFINISHEDZZ", flush=True)
        return 0
    E = build_env(a)
    torch, L, PC, SL, RL, CL, OL, OM, REFRESH, DG = E.torch, E.L, E.PC, E.SL, E.RL, E.CL, E.OL, E.OM, E.REFRESH, E.DG
    Sx, G, pir, spec, sep = E.Sx, E.G, E.pir, E.spec, E.sep
    json.dump(dict(session_layer_ids=sorted(E.ids), gdn_layer_ids=sorted(G.lin.rec), nsel=E.nsel, profile=a.profile, keys=E.KEYS_M["PINPOINT"], cap=int(os.environ.get("LEAN_CAP", "0")),
                   yarn_len=os.environ.get("ENGINE_YARN_LEN"), refresh_R=spec["R"], first=OM.FIRST, window=OM.WINDOW, sites_fixed=OM.SITES_FIXED, r16=OM.r16_groups(sorted(G.lin.rec)),
                   arms=sorted(OM.make_min_arms(sorted(G.st), sorted(G.lin.rec), a.profile))),
              open(os.path.join(a.out, "swap_layers.json"), "w"), indent=1)
    rp = os.path.join(a.out, "swap_rows.jsonl")
    tp = os.path.join(a.out, "swap_trials.jsonl")
    xp = os.path.join(a.out, "swap_x.jsonl")
    stp = os.path.join(a.out, "swap_stages.jsonl")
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
        if not pending(cid):
            return
        t0 = time.time()
        pre_p, st_p = E.prefill(case, True)
        jwrite(stp, dict(case_id=cid, stage="pp_prefill", **st_p))
        print(f"[items] {cid} PointPref v3 prefill {pre_p / 1e3:.0f} s, first token {Sx.first}, n0 {Sx.n0} lo0 {Sx.lo0}", flush=True)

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
            toks, ev, wall = OL.dense_free_timed(Sx, int(Sx.first), a.max_new, torch)
            f1d = L._score(Sx, toks)
            jwrite(rp, dict(case_id=cid, tag="DENSE_T", ntok=len(toks), item_f1=f1d, n0=Sx.n0, median_step_ms=sorted(ev)[len(ev) // 2] if ev else None, arm_seconds=time.time() - t1))
            json.dump(dict(case_id=cid, tokens=toks), open(os.path.join(a.out, "tokens", safe(cid) + "__T.json"), "w"))
            stage_mark(cid, "dms", dict(tokens=toks, item_f1=f1d, prefill_s=pre_p / 1e3))
            print(f"[items] {cid} dense free run (T): F1 {f1d} ntok {len(toks)} ({time.time() - t1:.0f} s)", flush=True)
        run_stage("dms", st_dms)
        if not stage_done(cid, "dms"):
            return
        T = [int(x) for x in stage_load(cid, "dms")["tokens"]]

        def st_free():
            t1 = time.time()
            plan5 = lambda spec_, j, last, cur, ntok: E.PLAN6["PINPOINT"](spec_, j, last, cur, ntok, sep)

            def mk(ctx, sv):
                res = PC.pc_loop(Sx, spec, ctx, E.KEYS_M["PINPOINT"], Sx.max_new, plan5, pir.ensure_graph, torch, True, None)
                res["keys"] = OL.read_clp(G, torch)
                return res
            out = E.method_pass("PINPOINT", None, mk)
            if out is None:
                raise RuntimeError("free run: answer ended inside the warm-up")
            ctx, loop = out
            tok = [int(x) for x in loop["tokens"]]
            f1m = L._score(Sx, tok)
            fd = RL.first_div(T, tok)
            kr = loop["keys"]
            keys_read = dict(sel_mean_min_over_layers=min(x["sel_mean"] for x in kr), sel_mean_max_over_layers=max(x["sel_mean"] for x in kr), tail=kr[0]["tail"])
            jwrite(rp, dict(case_id=cid, tag="FREE", method="PINPOINT", ntok=len(tok), item_f1=f1m, f1_index=fd, lenT=len(T), keys_read=keys_read,
                            n_refresh=sum(1 for k in loop["kinds"] if k == "refresh"), median_step_ms=sorted(loop["step_ms"])[len(loop["step_ms"]) // 2], arm_seconds=time.time() - t1))
            json.dump(dict(case_id=cid, tokens=tok), open(os.path.join(a.out, "tokens", safe(cid) + "__free_PINPOINT.json"), "w"))
            stage_mark(cid, "free_PINPOINT", dict(item_f1=f1m, f1=fd, ntok=len(tok)))
            print(f"[items] {cid} free PINPOINT: F1 {f1m} ntok {len(tok)} first divergence {fd} ({time.time() - t1:.0f} s)", flush=True)
        run_stage("free_PINPOINT", st_free)
        f1 = stage_load(cid, "free_PINPOINT")["f1"] if stage_done(cid, "free_PINPOINT") else None
        fd_site = f1 if (f1 is not None and 14 <= f1 <= len(T) - 1) else None
        fixed = {i: n for i, n in OM.SITES_FIXED.items() if i <= len(T) - 1} if a.profile == "e1" else {}
        need_r = any(s in stages and not stage_done(cid, s) and fail_count(cid, s) < MAX_TRIES for s in ("sw_FD", "x_sites", "acc_k64"))
        Rd = None
        if need_r:
            t1 = time.time()
            union = set(fixed) | ({fd_site} if fd_site is not None else set())
            Rd = r_pass(T, union)
            jwrite(rp, dict(case_id=cid, tag="R", n_steps=Rd["n_steps"], n_agree=Rd["n_agree"], first_miss=Rd["first_miss"], joint_sites=sorted(union), arm_seconds=time.time() - t1))
            print(f"[items] {cid} pass R: dense own top-1 equals T in {Rd['n_agree']}/{Rd['n_steps']} steps (first miss {Rd['first_miss']}), sites {sorted(union)} {time.time() - t1:.0f} s", flush=True)

        def write_trials(rows, site_tag):
            for r in rows:
                jwrite(tp, dict(case_id=cid, set=site_tag, f1_free=f1, **r))

        def mk_trial_fn(site_label, holder):
            swp = CL.ControlSwapper(G, Sx.n0, Rd["kv"], Rd["state"], torch)
            arms = OM.make_min_arms(sorted(G.st), sorted(G.lin.rec), a.profile)

            def tf(info):
                h0 = info.get("h0")
                if h0 is None:
                    h0 = OL.read_hid(G)
                idx = info["idx"]
                lab = site_label if site_label else info.get("site")
                rows = OM.run_trials_min(dict(info, site=lab), arms, swp, G, pir, Sx, holder["saver"], torch, Rd["logits"][idx], Rd["hid"][idx], info["ls0"], h0)
                write_trials(rows, lab)
                holder.setdefault("n", []).append((lab, idx, len(rows)))
                return rows
            return tf

        def st_swfd():
            t1 = time.time()
            if fd_site is None:
                stage_mark(cid, "sw_FD", dict(skipped=f"no first divergence inside the answer (f1={f1}, len(T)={len(T)})")); return
            holder = {}

            def mk_loop(ctx, saver):
                holder["saver"] = saver
                tf = mk_trial_fn("FD", holder)
                return SL.swap_loop(Sx, spec, ctx, E.KEYS_M["PINPOINT"], pir, DG, saver, E.PLAN6["PINPOINT"], sep, fd_site + 1, T, torch, flips={fd_site}, trial_fn=tf)
            outw = E.method_pass("PINPOINT", T, mk_loop, RL.CorrSaver)
            if outw is None:
                raise RuntimeError("SW pass: answer ended inside the warm-up")
            ctxw, lpw = outw
            jwrite(rp, dict(case_id=cid, tag="SW_FD", site=fd_site, n_replay_bad=lpw["n_replay_bad"], n_trial_blocks=len(holder.get("n", [])), arm_seconds=time.time() - t1))
            stage_mark(cid, "sw_FD", dict(site=fd_site, replay_bad=lpw["n_replay_bad"]))
            print(f"[items] {cid} SW FD idx {fd_site}: trial blocks {len(holder.get('n', []))} replay_bad {lpw['n_replay_bad']} ({time.time() - t1:.0f} s)", flush=True)
        run_stage("sw_FD", st_swfd)

        def st_x():
            t1 = time.time()
            if not fixed:
                stage_mark(cid, "x_sites", dict(skipped=f"answer shorter than the first pre-fixed site (len(T)={len(T)})")); return
            holder = {}

            def mk_loop(ctx, saver):
                holder["saver"] = saver
                tf = mk_trial_fn(None, holder)
                return OM.x_loop(Sx, spec, ctx, E.KEYS_M["PINPOINT"], KEYS["dense"], pir, E.plan_step, sep, T, torch, saver, tf, fixed, Rd["lp"], Rd["hid"])
            out = E.method_pass("PINPOINT", T, mk_loop, RL.CorrSaver, extra=[(KEYS["dense"], E.m_controld)])
            if out is None:
                raise RuntimeError("X pass: answer ended inside the warm-up")
            ctxx, res = out
            for x in res["rows"]:
                jwrite(xp, dict(case_id=cid, **x))
            jwrite(rp, dict(case_id=cid, tag="X", sites=sorted(fixed), n_rows=len(res["rows"]), n_replay_bad=res["n_replay_bad"], last_idx=res["last_idx"], arm_seconds=time.time() - t1))
            stage_mark(cid, "x_sites", dict(sites=sorted(fixed), replay_bad=res["n_replay_bad"]))
            print(f"[items] {cid} X sites {sorted(fixed)}: rows {len(res['rows'])} trial blocks {len(holder.get('n', []))} replay_bad {res['n_replay_bad']} ({time.time() - t1:.0f} s)", flush=True)
        run_stage("x_sites", st_x)

        def st_acc():
            t1 = time.time()
            out = E.method_pass("PINPOINT", T, lambda ctx, sv: OL.acc_loop(Sx, spec, ctx, E.KEYS_M["PINPOINT"], KEYS["dense"], pir, E.plan_step, sep, T, torch, OM.WINDOW, True, Rd["lp"], Rd["hid"],
                                                                    first=OM.FIRST, horizon=160),
                                None, extra=[(KEYS["dense"], E.m_controld)])
            if out is None:
                raise RuntimeError("ACC pass: answer ended inside the warm-up")
            ctxk, res = out
            for x in res["rows"]:
                jwrite(c8p, dict(case_id=cid, pass_name="k64", k=OM.WINDOW, **x))
            summ = dict(case_id=cid, tag="ACC", pass_name="k64", last_idx=res["last_idx"], stop=res["stop"], n_rows=len(res["rows"]), n_flips=sum(1 for x in res["rows"] if x["flip"]), arm_seconds=time.time() - t1)
            jwrite(rp, summ)
            stage_mark(cid, "acc_k64", summ)
            print(f"[items] {cid} ACC k64 window: rows {len(res['rows'])} to idx {res['stop']} flips {summ['n_flips']} ({time.time() - t1:.0f} s)", flush=True)
        if Rd is not None or stage_done(cid, "acc_k64"):
            run_stage("acc_k64", st_acc)
        Rd = None
        gc.collect()
        jwrite(rp, dict(case_id=cid, tag="CASE_DONE", seconds=time.time() - t0, yarn_len=os.environ.get("ENGINE_YARN_LEN"), n0=Sx.n0))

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
