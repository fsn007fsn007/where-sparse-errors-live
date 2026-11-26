"""Runner for long forced answers (1K, 2K, 4K tokens): dense decoding against PinPoint on the same PointPref prefill."""
import argparse, gc, json, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pinpoint.runners import accumulation_run as OR

REPEAT = 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nsteps", type=int, default=4096)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "stages"), exist_ok=True)
    T0 = time.time()
    rows_by = {}
    for line in open(a.items, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); rows_by[f"{r['task']}|{int(r['doc_id'])}"] = r
    rp = os.path.join(a.out, "longans_rows.jsonl")
    done = os.path.join(a.out, "stages")
    todo = [k for k in rows_by if (not a.only or k in a.only.split(",")) and not os.path.isfile(os.path.join(done, OR.safe(k) + "__longans.json"))]
    print(f"[longans] {len(rows_by)} cases, {len(todo)} pending, nsteps {a.nsteps}", flush=True)
    if not todo:
        print("[longans] ZZFINISHEDZZ", flush=True); return 0
    E = OR.build_env(a, long_mode=True)
    torch, L, Sx, G, spec, sep = E.torch, E.L, E.Sx, E.G, E.spec, E.sep
    OL = E.OL
    tok = E.B.tok
    nsteps = int(a.nsteps)
    for cid in todo:
        tc = time.time()
        try:
            task, doc = cid.split("|"); doc = int(doc)
            E.cid_cur[0] = cid
            E.B.cases_sel = [[task, doc]]
            case = E.B.case_list()[0]
            Sx.max_new = 512
            pre_ms, st_p = E.prefill(case, True)
            Sx.max_new = nsteps + 40
            print(f"[longans] {cid} PointPref prefill {pre_ms / 1e3:.0f} s n0 {Sx.n0} lo0 {Sx.lo0} tail {Sx.n0 - Sx.lo0}", flush=True)
            base = tok(rows_by[cid]["reference"], add_special_tokens=False).input_ids
            base = [int(x) for x in base if int(x) not in Sx.eos]
            if len(base) < 50:
                raise RuntimeError("reference text too short for the forced tokens")
            F = [int(Sx.first)] + (base * (1 + (nsteps + 20) // len(base)))[:nsteps + 20]
            t1 = time.time()
            E.dense_graph_ready("fa3dense", None)
            d1 = L.dense_part(Sx, 13, forced=F[:13], keep=False)
            ctx_d = dict(toksA=d1["tokens"], sw=d1["tokens"][-1])
            dn = OL.long_forced_loop(Sx, spec, ctx_d, None, None, sep, F, torch, nsteps, dense_key="fa3dense")
            print(f"[longans] {cid} dense: {dn['n']} steps, median {sorted(dn['ms'])[dn['n'] // 2]:.1f} ms, total {sum(dn['ms']) / 1e3:.1f} s ({time.time() - t1:.0f} s)", flush=True)
            def _pp_loop(ctx):
                r = OL.long_forced_loop(Sx, spec, ctx, E.KEYS_M["PINPOINT"], E.plan_step, sep, F, torch, nsteps)
                r["clp_end"] = OL.read_clp(G, torch)
                return r
            t1 = time.time()
            out = E.method_pass("PINPOINT", F, lambda ctx, sv: _pp_loop(ctx), None)
            if out is None:
                raise RuntimeError("PinPoint arm: answer ended inside the warm-up")
            ctx_p, pp = out
            tail_end = Sx.n0 + 13 + pp["n"] - Sx.lo0
            print(f"[longans] {cid} PinPoint: {pp['n']} steps, median {sorted(pp['ms'])[pp['n'] // 2]:.1f} ms, total {sum(pp['ms']) / 1e3:.1f} s, tail at the end {tail_end} rows ({time.time() - t1:.0f} s)", flush=True)
            E.dense_graph_ready("fa3dense", None)
            d1b = L.dense_part(Sx, 13, forced=F[:13], keep=False)
            dn2 = OL.long_forced_loop(Sx, spec, dict(toksA=d1b["tokens"], sw=d1b["tokens"][-1]), None, None, sep, F, torch, REPEAT, dense_key="fa3dense")
            OR.jwrite(rp, dict(case_id=cid, n0=Sx.n0, lo0=Sx.lo0, prefill_ms=pre_ms, nsteps=nsteps, forced_tokens=len(F),
                               dense=dict(warm_ms=d1["times"], ms=dn["ms"], wall_ms=dn["wall"]),
                               dense_repeat=dict(warm_ms=d1b["times"], ms=dn2["ms"]),
                               pinpoint=dict(warm_ms=ctx_p["d1"]["times"], sel_ms=ctx_p["sel_ms"], topin_ms=ctx_p["topin_ms"], pack_ms=ctx_p["pack_ms"], switch_ms=ctx_p["switch_ms"],
                                             capture_cold_ms=ctx_p["cap_cold_ms"], capture_warm_ms=ctx_p["cap_warm_ms"], ms=pp["ms"], wall_ms=pp["wall"], kinds=pp["kinds"]),
                               tail_rows_at_end=tail_end, clp_end=pp.get('clp_end'), arm_seconds=time.time() - tc))
            json.dump(dict(done=True), open(os.path.join(done, OR.safe(cid) + "__longans.json"), "w"))
        except Exception as e:
            OR.jwrite(rp, dict(case_id=cid, tag="ERROR", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
            print(f"[longans] {cid} FAILED {type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-2500:]}", flush=True)
        try:
            E.drop_graphs()
        except Exception:
            pass
        print(f"[longans] {cid} case seconds {time.time() - tc:.0f}; elapsed {time.time() - T0:.0f} s", flush=True)
    left = [k for k in rows_by if (not a.only or k in a.only.split(",")) and not os.path.isfile(os.path.join(done, OR.safe(k) + "__longans.json"))]
    print(("[longans] ZZFINISHEDZZ" if not left else f"[longans] INCOMPLETE {len(left)}") + f" elapsed {time.time() - T0:.0f} s", flush=True)
    return 0 if not left else 5


if __name__ == "__main__":
    sys.exit(main())
