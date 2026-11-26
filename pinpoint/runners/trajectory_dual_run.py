import argparse, json, os, sys, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PREFILL_ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")
KEYS = ("alpha", "Zu", "u", "o")


def jwrite(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=str) + "\n"); f.flush()


def hstats(torch, a, b):
    a2 = a.detach().double().reshape(a.shape[0], -1); b2 = b.detach().double().reshape(b.shape[0], -1)
    fin = torch.isfinite(a2) & torch.isfinite(b2)
    d = torch.where(fin, (a2 - b2).abs(), torch.zeros_like(a2)).amax(1)
    m = torch.where(fin, b2.abs(), torch.zeros_like(b2)).amax(1)
    return d, m


def summ(d, m):
    rel = d / m.clamp_min(1e-30)
    return {"max_abs": float(d.max()), "max_rel": float(rel.max()), "head_argmax": int(d.argmax()), "mag_max": float(m.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["triton", "eager"])
    ap.add_argument("--items", required=True); ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--max-new", type=int, default=512)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    refs = json.load(open(a.refs, encoding="utf-8"))
    pre_name = os.path.join(a.out, f"trajdual_{a.mode}")
    f_ref, f_step, f_top = pre_name + "_refresh.jsonl", pre_name + "_steps.jsonl", pre_name + "_top.json"
    import numpy as np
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
    from pinpoint.runners import million_token_run as FR
    EXACT0 = PC.exact_pass
    spec = FAST.parse_any("fast_big96_R16")[1]
    if int(os.environ.get("PINPOINT_LCAP", "0")) < FAST.lcap_needed([spec]):
        raise SystemExit("PINPOINT_LCAP too small")
    L.MEMLOG.update(path=os.path.join(a.out, f"trajdual_memory_{a.mode}.jsonl"), card="TRAJDUAL", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    L._decode = DR.make_decode_ev(L, torch)
    items = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()]
    cj = os.path.join(a.out, f"cases_trajdual_{a.mode}.json")
    json.dump([[r["task"], int(r["doc_id"])] for r in items], open(cj, "w"))
    B = ph.Backend(mods, a.items, cj)
    Sx = L.Session(B, a.max_new, once=True)
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    Gx = Sx.G; GA = L.GA
    ids = list(Gx.st)
    PC.install(L.MODS["ch"], L.MODS["pk"].MODE, GA, FASTREF, FAST, torch, FASTREF.SINK, FASTREF.BLOCK)
    PCV.install(L.MODS["ch"], L.MODS["pk"].MODE, GA, FASTREF, FAST, torch, FASTREF.SINK, FASTREF.BLOCK)
    PA.install_attend(GA, lambda: GA._FG)
    PC.CFG["spec"] = spec
    nsel = spec["nblocks"]
    sep = QUALITY.build_sep_ids(lambda i: B.tok.decode([i]), len(B.tok)) if spec.get("bound") else set()
    reg = FASTREF.Registry()
    keys = {"pin": f"trajdual_{a.mode}_pin", "refresh": f"trajdual_{a.mode}_ref"}
    m_ev = DQ.layer_modes(ids, [], PC.PC_EV); m_pin = DQ.layer_modes(ids, [], PCV.PC_CORR)
    plan = lambda spec_, j, last, cur, ntok: QUALITY.plan_step(spec_, j, last, cur, ntok, sep)

    STATE = {"mode": a.mode, "LID": {}, "STATES": [], "BUF": {}, "OUTB": {}}

    H = L.MODS["ch"].BStateHybrid
    prev_step = H.step

    def rec_step(self, q, k, v):
        out = prev_step(self, q, k, v)
        lid = STATE["LID"].get(self.Kd[0].data_ptr())
        if lid is not None:
            ob = STATE["OUTB"].get(lid)
            if ob is None:
                ob = {"out": torch.empty_like(out.float()), "q": torch.empty_like(q.float())}
                STATE["OUTB"][lid] = ob
            ob["out"].copy_(out.float()); ob["q"].copy_(q.float())
        return out
    H.step = rec_step

    def dual(q, K, V, n, lo, top, scaling, Gq, sink, block, chunk=None, **kw):
        ot = PCK.exact_pass_triton(q, K, V, n, lo, top, scaling, Gq, sink, block)
        lid = STATE["LID"][K.data_ptr()]
        bf = STATE["BUF"].get(lid)
        if bf is None:
            bf = {"q": torch.empty_like(q), "top": torch.empty_like(top), "t": {}, "e": {}}
            for k_ in KEYS:
                bf["t"][k_] = torch.empty_like(ot[k_]); bf["e"][k_] = None
            STATE["BUF"][lid] = bf
        bf["q"].copy_(q); bf["top"].copy_(top)
        for k_ in KEYS:
            bf["t"][k_].copy_(ot[k_])
        oe = EXACT0(q, K, V, n, lo, top, scaling, Gq, sink, block)
        for k_ in KEYS:
            if bf["e"][k_] is None:
                bf["e"][k_] = torch.empty_like(oe[k_])
            bf["e"][k_].copy_(oe[k_])
        return ot if STATE["mode"] == "triton" else oe

    ARR = {"logits": [], "out": [], "q": []}
    top_rec = {}
    lids = []
    reg_key_note = []

    def REFRESH_cap(ctx, key, modes):
        c, s, cold = REFRESH._capture(Sx, key, modes)
        reg.note(key, c, s, cold); REFRESH._account(ctx, c, s, cold)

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
            PPF.enable(Gx, False); PREFILL_V2.enable(Gx, False); PREFILL_V3.enable(Gx, ())
            PREFILL_V2.enable(Gx, True, mode="slice"); PREFILL_V3.enable(Gx, PREFILL_ALL)
            torch.cuda.synchronize(); del DR.CHUNKS[:]
            Sx.prefill(case); torch.cuda.synchronize()
            FAST._SPECS[FAST.event_mode(spec)] = spec
            FAST.ensure_fast_buffers(Gx, nsel)
            PC.ensure_state(Gx, torch); PA.ensure_lse(Gx, torch); PA.set_arm(Gx, False)
            PC.exact_pass = dual
            STATE["STATES"] = list(Gx.st.values())
            STATE["LID"] = {st.Kd[0].data_ptr(): i for i, st in enumerate(STATE["STATES"])}
            STATE["BUF"] = {}; STATE["OUTB"] = {}
            lids = sorted(STATE["LID"].values())
            pir = Sx.pir
            st0 = STATE["STATES"][0]
            PCK.get_workspace(st0.Hq, st0.Hkv, st0.dh, st0.Kd[0].shape[0], st0.Kd.device)
            DR.STEP_EV[:] = []; DR.STEP_WALL[:] = []

            def pre(ctx):
                for st in Gx.st.values():
                    GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
                REFRESH_cap(ctx, keys["refresh"], m_ev)

            ctx = REFRESH._prepare(Sx, pre)
            if ctx is None:
                raise RuntimeError("answer ended inside the dense warm-up")
            for st in Gx.st.values():
                GA.setup_arm(st, Sx.lo0, REFRESH.RSEL_MODE)
            REFRESH_cap(ctx, keys["pin"], m_pin)
            PC.reset_state(Gx)
            tokens = list(ctx["toksA"]); cur = int(ctx["sw"])
            if tokens != Aref[:len(tokens)]:
                jwrite(pre_name + "_error.jsonl", dict(case_id=it["case_id"], error="warm-up tokens differ from the common prefix"))
                raise SystemExit(5)
            if d <= len(tokens) or cur != tokens[-1]:
                raise SystemExit(5)
            j, last, prefix_mismatch = 0, 0, 0
            while True:
                sk, why = plan(spec, j, last, cur, len(tokens))
                if sk == "refresh":
                    last = j
                pir.ensure_graph(Gx, Sx.graphs, keys[sk])
                Gx.tok[0] = cur
                Gx.step()
                torch.cuda.synchronize()
                lg = Gx.logits_out[0].float()
                t2 = torch.topk(lg, 2)
                ARR["logits"].append(lg.detach().cpu().numpy())
                ARR["out"].append(np.stack([STATE["OUTB"][l]["out"].detach().float().cpu().numpy()[0] for l in lids]))
                ARR["q"].append(np.stack([STATE["OUTB"][l]["q"].detach().float().cpu().numpy()[0] for l in lids]))
                got = int(Gx.tok[0])
                row = dict(j=j, idx=len(tokens), sk=sk, argmax_gpu=got, top1=int(t2.indices[0]), top2=int(t2.indices[1]),
                           logit1=float(t2.values[0]), logit2=float(t2.values[1]), margin=float(t2.values[0] - t2.values[1]),
                           expect_common=Aref[len(tokens)] if len(tokens) < d else None)
                jwrite(f_step, row)
                if sk == "refresh":
                    rec = {"step": j, "idx": len(tokens), "driver": a.mode, "layers": {}}
                    top_rec[str(j)] = {}
                    for l in lids:
                        st = STATE["STATES"][l]; bf = STATE["BUF"][l]
                        fp = FR.fp64_reference(torch, bf["q"], st, bf["top"], FASTREF, st.G, st.scaling)
                        r = {}
                        for k_ in KEYS:
                            t_ = bf["t"][k_]; e_ = bf["e"][k_]
                            d_te, m_e = hstats(torch, t_, e_)
                            rr = {"t_vs_e": summ(d_te, m_e), "te_abs_head": [float(x) for x in d_te.tolist()]}
                            if k_ in fp:
                                d_tr, m_r = hstats(torch, t_, fp[k_]); d_er, _ = hstats(torch, e_, fp[k_])
                                rr["t_vs_fp64"] = summ(d_tr, m_r); rr["e_vs_fp64"] = summ(d_er, m_r)
                            r[k_] = rr
                        sc = {}
                        for nm, sv, kk in (("alpha", st._pc_alpha, "alpha"), ("u", st._pc_u, "u"), ("Zu", st._pc_zu, "Zu")):
                            d1, m1 = hstats(torch, sv, bf["t"][kk]); d2, m2 = hstats(torch, sv, bf["e"][kk])
                            sc[nm] = {"vs_t": summ(d1, m1), "vs_e": summ(d2, m2)}
                        r["state"] = sc
                        rec["layers"][str(l)] = r
                        top_rec[str(j)][str(l)] = bf["top"].detach().cpu().tolist()
                    jwrite(f_ref, rec)
                    print(f"[trajdual {a.mode}] refresh step {j} idx {len(tokens)} layers {len(lids)} done", flush=True)
                if len(tokens) == d:
                    break
                if got != Aref[len(tokens)]:
                    prefix_mismatch += 1
                tokens.append(Aref[len(tokens)])
                cur = tokens[-1]
                j += 1
            json.dump(top_rec, open(f_top, "w"))
            np.savez(pre_name + "_arrays.npz", logits=np.stack(ARR["logits"]), out=np.stack(ARR["out"]),
                     q=np.stack(ARR["q"]), lids=np.array(lids))
            done = dict(case_id=it["case_id"], mode=a.mode, d=d, own_token=own, other_token=(Bref[d] if a.mode == "triton" else Aref[d]),
                        steps=j + 1, prefix_argmax_mismatches=prefix_mismatch, top1_at_d=row["top1"], top2_at_d=row["top2"],
                        margin_at_d=row["margin"], argmax_gpu_at_d=row["argmax_gpu"], argmax_equals_own=(row["argmax_gpu"] == own),
                        layers=len(lids))
            json.dump(done, open(pre_name + "_done.json", "w"))
            print(f"[trajdual {a.mode}] {it['case_id']} d {d} steps {j + 1} top1 {row['top1']} top2 {row['top2']} margin {row['margin']:.4f} "
                  f"own {own} argmax_ok {row['argmax_gpu'] == own} prefix_mismatch {prefix_mismatch}", flush=True)
        print("TRAJDUAL_DONE", flush=True)
        return 0
    except SystemExit as e:
        print(f"[trajdual {a.mode}] stop {e}", flush=True); return int(e.code or 4)
    except Exception as e:
        oom = "out of memory" in str(e).lower()
        jwrite(pre_name + "_error.jsonl", dict(error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2500:]))
        print(f"[trajdual {a.mode}] FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        return 3 if oom else 4


if __name__ == "__main__":
    sys.exit(main())
