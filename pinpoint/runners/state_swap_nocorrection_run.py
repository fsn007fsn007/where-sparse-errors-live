import argparse, gc, json, os, sys, time, traceback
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
    ap.add_argument("--flips", required=True, help="json {case_id: [answer idx of every flip on the forced FA3 path (flip)]}")
    ap.add_argument("--arms", default="A,B,C,D,SELF")
    ap.add_argument("--max-new", type=int, default=512)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from pinpoint.runners import exact_vs_pointpref_run as D2
    from pinpoint.runners import decode_diagnosis_run as DR
    cases = D2.read_group(a.groups_json, a.group)
    todo = D2.pending(a.out, cases)
    print(f"[swap] group {a.group}: {len(cases)} cases, {len(todo)} pending, arms {a.arms}", flush=True)
    if not todo:
        print("[swap] ZZFINISHEDZZ", flush=True)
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
    from pinpoint.runners import session_setup as A
    from pinpoint.decode import harness as ph
    from pinpoint.decode import gpu_loops as L
    from pinpoint.decode import graph_arms as GA
    from pinpoint.prefill import pointpref_v1 as PPF
    from pinpoint.prefill import pointpref_v2 as PREFILL_V2
    from pinpoint.prefill import pointpref as PREFILL_V3
    from pinpoint.loops import run_guards as DG
    from pinpoint.decode import bulk_arms as DB
    from pinpoint.loops import swap_loops as SL
    L.MEMLOG.update(path=os.path.join(a.out, f"swap_memory_{a.group}.jsonl"), card="D2SWAP", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "REFRESH_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    L._decode = DR.make_decode_ev(L, torch)
    cj = os.path.join(a.out, f"cases_swap_{a.group}.json")
    json.dump([[t, int(d)] for t, d in cases], open(cj, "w"))
    B = ph.Backend(mods, a.items, cj)
    Sx = L.Session(B, a.max_new, once=True)
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    G = Sx.G
    reg = FASTREF.Registry()
    jwrite = DR.jwrite
    rp = os.path.join(a.out, f"swap_rows_{a.group}.jsonl")
    tp = os.path.join(a.out, f"swap_trials_{a.group}.jsonl")
    sp = os.path.join(a.out, f"swap_steps_{a.group}.jsonl")
    stp = os.path.join(a.out, f"swap_stages_{a.group}.jsonl")
    os.makedirs(os.path.join(a.out, "tokens"), exist_ok=True)
    ref = json.load(open(a.ref, encoding="utf-8"))
    flipmap = json.load(open(a.flips, encoding="utf-8"))
    sep = set()
    nsel = spec["nblocks"]
    ids_layers = list(G.st)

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
        return Sx.pre_ms, dict(kind="pointpref_v3" if pp else "exact", prefill_into_ms=Sx.pre_ms, session_prefill_wall_ms=wall,
                               build=(PREFILL_V3.summary() if pp else None), prefill_v2=(PREFILL_V2.summary() if pp else None))

    ks = DB.keysets(nsel, spec)["base"]

    def prepare(forced, pre):
        S = Sx
        S.cold_force = False
        k = ph.arm_plan("PinDec_k12", S.max_new)["warm_k"]
        d1 = L.dense_part(S, k + 1, forced=forced[:k + 1], keep=True)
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

    def s_pass(T, flips, trial_builder):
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
        ctx = prepare(T, pre)
        if ctx is None:
            return None
        for st in G.st.values():
            GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
        cap_(ctx, ks["keys"]["pin"], REFRESH.uniform_modes(ids_layers, ks["mode_pin"]))
        saver = DB.TSaver(G, Sx.pir, DG) if trial_builder is not None else None
        tf = trial_builder(saver) if trial_builder is not None else None
        lp = SL.swap_loop(Sx, spec, ctx, ks["keys"], Sx.pir, DG, saver, QUALITY.plan_step, sep, Sx.max_new, T, torch, flips=flips, trial_fn=tf)
        del saver
        for st in G.st.values():
            st.mode = REFRESH.DENSE_MODE
        return ctx, lp

    def r_pass(T, flips):
        pir = Sx.pir
        pir.restore(G, Sx.snap)
        for st in G.st.values():
            st.mode = "fa3dense"
        pir.ensure_graph(G, Sx.graphs, "fa3dense")
        pir.restore(G, Sx.snap)
        G.tok[0] = T[0]
        logits, state = {}, {}
        n_agree = 0
        first_miss = None
        for m in range(len(T) - 1):
            idx = m + 1
            if idx in flips:
                state[idx] = dict(rec={l: G.lin.rec[l].detach().cpu().clone() for l in G.lin.rec}, conv={l: G.lin.conv[l].detach().cpu().clone() for l in G.lin.conv})
            G.step()
            tok = int(G.tok[0])
            if idx in flips:
                logits[idx] = G.logits_out[0].detach().float().cpu().clone()
            if tok == T[idx]:
                n_agree += 1
            elif first_miss is None:
                first_miss = idx
            G.tok[0] = T[idx]
        Mmax = max(flips) - 1
        n0 = Sx.n0
        kv = {lid: (st.Kd[0, n0:n0 + Mmax].detach().cpu().clone(), st.Vd[0, n0:n0 + Mmax].detach().cpu().clone()) for lid, st in G.st.items()}
        return dict(logits=logits, state=state, kv=kv, n_agree=n_agree, n_steps=len(T) - 1, first_miss=first_miss)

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
                print(f"[swap] warm-up v3 prefill discarded ({time.time() - t0:.0f} s)", flush=True)
            except Exception as e:
                print(f"[swap] warm-up v3 FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
        ok = True
        tcase = time.time()
        try:
            T = [int(x) for x in ref[cid]["A"]["token_ids"]]
            flips = sorted(int(x) for x in flipmap[cid])
            fset = set(flips)
            print(f"[swap] {cid}: recorded FA3 answer {len(T)} tokens, {len(flips)} flip steps {flips}", flush=True)
            pre_p, st_p = prefill(case, True)
            jwrite(stp, dict(case_id=cid, **st_p))
            print(f"[swap] {cid} PointPref v3 prefill {pre_p / 1e3:.0f} s, first token {Sx.first} (FA3 T[0] {T[0]})", flush=True)
            t0 = time.time()
            Rd = r_pass(T, fset)
            jwrite(rp, dict(case_id=cid, tag="R", first_token_equal=bool(Sx.first == T[0]), n_steps=Rd["n_steps"], n_agree=Rd["n_agree"], first_miss=Rd["first_miss"],
                            n_state_saved=len(Rd["state"]), arm_seconds=time.time() - t0))
            print(f"[swap] {cid} pass R: own top-1 equals the FA3 token in {Rd['n_agree']}/{Rd['n_steps']} steps (first miss {Rd['first_miss']}) {time.time() - t0:.0f} s", flush=True)
            t0 = time.time()
            out0 = s_pass(T, fset, None)
            if out0 is None:
                raise RuntimeError("S0 pass: answer ended inside the warm-up")
            ctx0, lp0 = out0
            for x in lp0["rows"]:
                jwrite(sp, dict(case_id=cid, tag="S0", **x))
            fl0 = [x["idx"] for x in lp0["rows"] if x["flip_tgt"]]
            jwrite(rp, dict(case_id=cid, tag="S0", n_steps=len(lp0["rows"]), flips=fl0, n_flips=len(fl0), flips_equal_flip=bool(sorted(fl0) == flips),
                            tokens_equal_T=bool(lp0["tokens"] == T[:len(lp0["tokens"])]), arm_seconds=time.time() - t0))
            print(f"[swap] {cid} pass S0: steps {len(lp0['rows'])} flips {len(fl0)} equal to flip list: {sorted(fl0) == flips} {time.time() - t0:.0f} s", flush=True)
            t0 = time.time()
            arm_names = [x for x in a.arms.split(",") if x]
            holder = {}

            def builder(saver):
                swp = SL.Swapper(G, Sx.n0, Rd["kv"], Rd["state"], torch)
                arms = SL.make_arms(sorted(G.st), sorted(G.lin.rec), arm_names)

                def tf(info):
                    rows = SL.run_trials(info, arms, swp, G, Sx.pir, Sx, saver, torch, Rd["logits"][info["idx"]], info["ls0"], T)
                    for r in rows:
                        jwrite(tp, dict(case_id=cid, **r))
                    ident = bool(torch.equal(info["ls0"].cpu(), lp0["flip_logits"][info["idx"]]))
                    holder.setdefault("s0_identical", []).append((info["idx"], ident))
                    return rows
                return tf
            outw = s_pass(T, fset, builder)
            if outw is None:
                raise RuntimeError("SW pass: answer ended inside the warm-up")
            ctxw, lpw = outw
            for x in lpw["rows"]:
                jwrite(sp, dict(case_id=cid, tag="SW", **x))
            flw = [x["idx"] for x in lpw["rows"] if x["flip_tgt"]]
            same_top = all(x["sp_top"] == y["sp_top"] and x["sp_val"] == y["sp_val"] for x, y in zip(lp0["rows"], lpw["rows"])) and len(lp0["rows"]) == len(lpw["rows"])
            s0id = holder.get("s0_identical", [])
            jwrite(rp, dict(case_id=cid, tag="SW", arms=arm_names, n_steps=len(lpw["rows"]), flips=flw, n_flip_trials=len(s0id), n_replay_bad=lpw["n_replay_bad"],
                            n_s0_logits_identical_to_pass_S0=sum(1 for _, v in s0id if v), s0_identical=s0id, continuation_equals_S0_pass=bool(same_top),
                            flips_equal_S0_pass=bool(flw == fl0), n_trial_rows=len(lpw["trial_rows"]), arm_seconds=time.time() - t0))
            print(f"[swap] {cid} pass SW: trials {len(s0id)} replay_bad {lpw['n_replay_bad']} S0 logits identical {sum(1 for _, v in s0id if v)}/{len(s0id)} "
                  f"continuation equals S0 pass: {same_top} {time.time() - t0:.0f} s", flush=True)
            json.dump(dict(case_id=cid, T=T, flips=flips), open(os.path.join(a.out, "tokens", D2.safe_name(cid) + ".json"), "w"))
            Rd = None
            gc.collect()
        except Exception as e:
            ok = False
            jwrite(rp, dict(case_id=cid, task=task, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
            print(f"[swap] {cid} FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
        if ok:
            D2.mark_done(a.out, cid)
        print(f"[swap] {cid} case seconds {time.time() - tcase:.0f}", flush=True)
    print("[swap] ZZFINISHEDZZ" if ok else "[swap] FAILED", flush=True)


if __name__ == "__main__":
    main()
