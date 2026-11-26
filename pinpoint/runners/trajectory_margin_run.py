import argparse, json, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PREFILL_ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")


def jwrite(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=str) + "\n"); f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["triton", "eager"])
    ap.add_argument("--items", required=True); ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--max-new", type=int, default=512)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    refs = json.load(open(a.refs, encoding="utf-8"))
    out = os.path.join(a.out, f"p1i_{a.mode}.jsonl")
    from pinpoint.runners import exact_vs_pointpref_run as D2
    from pinpoint.runners import decode_diagnosis_run as DR
    from pinpoint.loops import layer_subset_loops as DQ
    from pinpoint.correction import correction_loops as PC
    from pinpoint.correction import damped_correction_loops as PCV
    sys.path.insert(0, os.path.join(HERE, "correction"))
    from pinpoint.correction import correction_refresh_kernel as PCK
    from pinpoint.decode import refresh_arms as REFRESH
    from pinpoint.decode import fast_refresh_arms as FASTREF
    from pinpoint.decode import fast_arms as FAST
    from pinpoint.decode import quality_arms as QUALITY
    from pinpoint.runners import session_setup as A
    from pinpoint.decode import harness as ph
    from pinpoint.decode import gpu_loops as L
    from pinpoint.prefill import pointpref_v1 as PPF
    from pinpoint.prefill import pointpref_v2 as PREFILL_V2
    from pinpoint.prefill import pointpref as PREFILL_V3
    from pinpoint.correction import mass_correction_loops as PA
    import torch as _torch
    EXACT0 = PC.exact_pass
    spec = FAST.parse_any("fast_big96_R16")[1]
    if int(os.environ.get("PINPOINT_LCAP", "0")) < FAST.lcap_needed([spec]):
        raise SystemExit("PINPOINT_LCAP too small")
    L.MEMLOG.update(path=os.path.join(a.out, f"p1i_memory_{a.mode}.jsonl"), card="P1I", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    L._decode = DR.make_decode_ev(L, torch)
    items = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()]
    cj = os.path.join(a.out, f"cases_p1i_{a.mode}.json")
    json.dump([[r["task"], int(r["doc_id"])] for r in items], open(cj, "w"))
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
    sep = QUALITY.build_sep_ids(lambda i: B.tok.decode([i]), len(B.tok)) if spec.get("bound") else set()
    reg = FASTREF.Registry()
    keys = {"pin": f"p1i_{a.mode}_pin", "refresh": f"p1i_{a.mode}_ref"}
    m_ev = DQ.layer_modes(ids, [], PC.PC_EV); m_pin = DQ.layer_modes(ids, [], PCV.PC_CORR)
    plan = lambda spec_, j, last, cur, ntok: QUALITY.plan_step(spec_, j, last, cur, ntok, sep)
    classes = {}
    for r in items:
        classes[(r["task"], int(r["doc_id"]))] = r
    try:
        for it in items:
            cid = f"{it['task']}|{it['doc_id']}"
            ref = refs[it["case_id"]] if it["case_id"] in refs else refs[cid]
            d = int(ref["d"]); Aref = [int(x) for x in ref["A"]]; Bref = [int(x) for x in ref["B"]]
            assert Aref[:d] == Bref[:d] and Aref[d] != Bref[d], f"{cid}: divergence index inconsistent"
            own = Aref[d] if a.mode == "triton" else Bref[d]
            B.cases_sel = [[it["task"], int(it["doc_id"])]]
            case = B.case_list()[0]
            gc = __import__("gc"); gc.collect(); torch.cuda.empty_cache()
            PPF.enable(G, False); PREFILL_V2.enable(G, False); PREFILL_V3.enable(G, ())
            PREFILL_V2.enable(G, True, mode="slice"); PREFILL_V3.enable(G, PREFILL_ALL)
            torch.cuda.synchronize(); del DR.CHUNKS[:]
            Sx.prefill(case); torch.cuda.synchronize()
            FAST._SPECS[FAST.event_mode(spec)] = spec
            FAST.ensure_fast_buffers(G, nsel)
            PC.ensure_state(G, torch); PA.ensure_lse(G, torch); PA.set_arm(G, False)
            PC.exact_pass = PCK.exact_pass_triton if a.mode == "triton" else EXACT0
            pir = Sx.pir
            st0 = next(iter(G.st.values()))
            PCK.get_workspace(st0.Hq, st0.Hkv, st0.dh, st0.Kd[0].shape[0], st0.Kd.device)
            DR.STEP_EV[:] = []; DR.STEP_WALL[:] = []
            diffs = {"last": None, "n_refresh": 0}

            def pre(ctx):
                for st in G.st.values():
                    GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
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
            tokens = list(ctx["toksA"]); cur = int(ctx["sw"])
            if tokens != Aref[:len(tokens)]:
                jwrite(out, dict(case_id=it["case_id"], error="warm-up tokens differ from the common prefix", toksA=tokens))
                raise SystemExit(5)
            if d <= len(tokens) or cur != tokens[-1]:
                raise SystemExit(5)
            j, last, prefix_mismatch, n_ref = 0, 0, 0, 0
            top = None
            while True:
                sk, why = plan(spec, j, last, cur, len(tokens))
                if sk == "refresh":
                    last = j
                ensure = pir.ensure_graph
                ensure(G, Sx.graphs, keys[sk])
                G.tok[0] = cur
                G.step()
                if sk == "refresh":
                    qt = (torch.randn(st0.Hq, st0.dh, device=st0.Kd.device) * 2).to(torch.bfloat16)
                    topt = st0._fast_ids[nsel]
                    o_t = {k: v.clone() for k, v in PCK.exact_pass_triton(qt, st0.Kd[0], st0.Vd[0], st0.cld, st0._gq_lo, topt, st0.scaling, st0.G, FASTREF.SINK, FASTREF.BLOCK).items()}
                    o_e = {k: v.clone() for k, v in EXACT0(qt, st0.Kd[0], st0.Vd[0], st0.cld, st0._gq_lo, topt, st0.scaling, st0.G, FASTREF.SINK, FASTREF.BLOCK).items()}
                    torch.cuda.synchronize()
                    zu_fin = o_t["Zu"].isfinite() & o_e["Zu"].isfinite()
                    diffs["last"] = dict(j=j, alpha=float((o_t["alpha"] - o_e["alpha"]).abs().max()),
                                         Zu=float((o_t["Zu"] - o_e["Zu"]).abs()[zu_fin].max()) if bool(zu_fin.any()) else None,
                                         u=float((o_t["u"] - o_e["u"]).abs().max()))
                    n_ref += 1
                if len(tokens) == d:
                    logits = G.logits_out[0].float()
                    t2 = torch.topk(logits, 2)
                    top = dict(top1=int(t2.indices[0]), top2=int(t2.indices[1]), logit1=float(t2.values[0]), logit2=float(t2.values[1]),
                               margin=float(t2.values[0] - t2.values[1]), argmax_gpu=int(G.tok[0]))
                    break
                got = int(G.tok[0])
                if got != Aref[len(tokens)] and a.mode == "triton" or got != Bref[len(tokens)] and a.mode == "eager":
                    prefix_mismatch += 1
                tokens.append(Aref[len(tokens)])
                cur = tokens[-1]
                j += 1
            row = dict(case_id=it["case_id"], task=it["task"], doc_id=int(it["doc_id"]), mode=a.mode, d=d, own_token=own,
                       other_token=(Bref[d] if a.mode == "triton" else Aref[d]), forced_prefix_len=d, steps=j + 1,
                       prefix_argmax_mismatches=prefix_mismatch, refresh_count=n_ref, last_refresh_before_d=diffs["last"],
                       argmax_equals_own=(top["argmax_gpu"] == own), **top)
            jwrite(out, row)
            print(f"[p1i {a.mode}] {it['case_id']} d {d} margin {row['margin']:.4f} top1 {row['top1']} top2 {row['top2']} own {own} "
                  f"argmax_ok {row['argmax_equals_own']} prefix_mismatch {prefix_mismatch} last_refresh {diffs['last']}", flush=True)
        print("P1I_DONE", flush=True)
        return 0
    except SystemExit as e:
        print(f"[p1i {a.mode}] stop {e}", flush=True); return int(e.code or 4)
    except Exception as e:
        oom = "out of memory" in str(e).lower()
        jwrite(out, dict(error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2500:]))
        print(f"[p1i {a.mode}] FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        return 3 if oom else 4


if __name__ == "__main__":
    sys.exit(main())
