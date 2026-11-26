import argparse, gc, json, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pinpoint.decode import refresh_arms as REFRESH


def make_row(A, L, S, arm, r, dense_tokens, extra=None):
    row = A.make_row(S, arm, r, dense_tokens)
    row.pop("calibration_excluded", None)
    row["step_kinds"] = r.get("step_kinds")
    for key in ("kind", "R", "dense_layers", "graph_keys"):
        if key in r:
            row[key] = r[key]
    if "refresh" in r:
        row.update(r["refresh"])
    if "pulse" in r:
        row.update(r["pulse"])
    if extra:
        row.update(extra)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items-a0", required=True)
    ap.add_argument("--case", default="long_listmvn48_524288|26")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--arms", nargs="+", default=list(REFRESH.DEFAULT_ARMS))
    ap.add_argument("--hybrid-d4", default=None, help="comma-separated layer ids (else env REFRESH_HYBRID_D4, else placeholder)")
    ap.add_argument("--hybrid-d8", default=None, help="comma-separated layer ids (else env REFRESH_HYBRID_D8, else placeholder)")
    ap.add_argument("--patch-step", type=int, default=None, help="override the measured first divergence index")
    ap.add_argument("--refresh-pool", action="store_true", help="add the optional refresh_pool arm (stub, NOT_IMPLEMENTED)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    arms = list(a.arms)
    if a.refresh_pool and "refresh_pool" not in arms:
        arms.append("refresh_pool")
    for x in arms:
        REFRESH.parse_arm(x)
    from pinpoint.runners import session_setup as A
    from pinpoint.decode import harness as ph
    from pinpoint.decode import gpu_loops as L
    L.MEMLOG.update(path=os.path.join(a.out, "refresh_memory.jsonl"), card="REFRESH", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "REFRESH_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    task, doc = a.case.split("|")
    json.dump([[task, int(doc)]], open(os.path.join(a.out, "cases_refresh.json"), "w"))
    B = ph.Backend(mods, a.items_a0, os.path.join(a.out, "cases_refresh.json"))
    Sx = L.Session(B, a.max_new, once=True)
    REFRESH.install(L.MODS["ch"])
    B.cases_sel = [[task, int(doc)]]
    case = B.case_list()[0]
    valid = list(Sx.G.st)
    d4 = REFRESH.hybrid_layers(4, a.hybrid_d4, os.environ.get("REFRESH_HYBRID_D4"), valid)
    d8 = REFRESH.hybrid_layers(8, a.hybrid_d8, os.environ.get("REFRESH_HYBRID_D8"), valid)
    print(f"[refresh] hybrid CARD4 {d4}  D8 {d8}  full-attention layers {valid}", flush=True)
    rp = os.path.join(a.out, "refresh_rows.jsonl")
    rows = [json.loads(l) for l in open(rp, encoding="utf-8") if l.strip()] if os.path.isfile(rp) else []
    done = {x["arm"] for x in rows if x.get("kind") in ("arm", "patch_sweep", "stub") and "error" not in x}
    gc.collect(); torch.cuda.empty_cache()
    Sx.prefill(case)
    print(f"[refresh] prefill n0={Sx.n0} lo0={Sx.lo0} prefill_ms={Sx.pre_ms:.0f}", flush=True)

    def tokens_of(name):
        return next((x["token_ids"] for x in rows if x.get("arm") == name and "token_ids" in x and "error" not in x), None)

    dense_tokens = tokens_of("dense_FA3")
    for arm in arms:
        if arm in done:
            print(f"[refresh] skip {arm} (row exists)", flush=True)
            continue
        try:
            t0 = time.time()
            kind, par = REFRESH.parse_arm(arm)
            if kind == "control":
                r = L.run_arm(Sx, arm)
            elif kind in ("pulse", "refresh"):
                r = REFRESH.run_pin_family(Sx, arm, kind, R=par)
            elif kind == "hybrid":
                r = REFRESH.run_pin_family(Sx, arm, "hybrid", dense_ids=d4 if par == 4 else d8)
            elif kind == "pool":
                row = dict(kind="stub", arm=arm, status="NOT_IMPLEMENTED", case_id=Sx.case_id, note=REFRESH.run_refresh_pool.__doc__)
                REFRESH.append_row(rp, row); rows.append(row)
                print(f"[refresh] {arm}: NOT_IMPLEMENTED", flush=True)
                continue
            elif kind == "patch":
                ptoks = tokens_of("PinDec_k12")
                if dense_tokens is None or ptoks is None:
                    raise RuntimeError("patch_sweep needs the dense_FA3 and PinDec_k12 rows")
                k = ph.arm_plan("PinDec_k12", Sx.max_new)["warm_k"]
                f, why = REFRESH.divergence_for_sweep(ptoks, dense_tokens, k, a.patch_step)
                if f is None:
                    row = dict(kind="patch_sweep", arm=arm, case_id=Sx.case_id, skipped=why)
                else:
                    res = REFRESH.run_patch_sweep(Sx, ptoks, dense_tokens, f)
                    row = dict(kind="patch_sweep", arm=arm, case_id=Sx.case_id, n0=Sx.n0, lo0=Sx.lo0, T_prefill=Sx.pre_ms, **res)
                    print(f"[refresh] patch_sweep step {f}: restoring layers {res['restoring_layers']}", flush=True)
                row["arm_seconds"] = time.time() - t0
                REFRESH.append_row(rp, row); rows.append(row)
                continue
            if r is None:
                row = dict(kind="arm", arm=arm, case_id=Sx.case_id, note="answer ended inside the warm-up", error=None)
            else:
                if arm == "dense_FA3":
                    dense_tokens = [int(x) for x in r["tokens"]]
                row = make_row(A, L, Sx, arm, r, dense_tokens)
                row["arm_seconds"] = time.time() - t0
            REFRESH.append_row(rp, row); rows.append(row)
            print(f"[refresh] {arm}: F1 {row.get('item_f1')} ntok {row.get('ntok')} cap {row.get('hit_cap')} "
                  f"div {row.get('first_div_vs_dense')} ms/tok(warm) {row.get('ms_per_token_warm')} "
                  f"refresh {row.get('refresh_count')} E_mean {row.get('E_mean_ms')}", flush=True)
        except Exception as e:
            row = dict(kind="arm", arm=arm, case_id=Sx.case_id, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3000:])
            REFRESH.append_row(rp, row); rows.append(row)
            print(f"[refresh] {arm} FAILED {row['error']}", flush=True)
        try:
            L._after_arm_graphs(Sx, arm)
        except Exception:
            pass
    control = REFRESH.control_check(rows)
    summ = dict(controls=control, target=REFRESH.target_check(rows),
                note="REFRESH numbers are a distance to the target, never a kill gate (plan v3 section 5).")
    json.dump(summ, open(os.path.join(a.out, "refresh_summary.json"), "w"), indent=1)
    print("[refresh] SUMMARY " + json.dumps(summ), flush=True)
    if control["CONTROLS_NOT_REPRODUCED"]:
        print("[refresh] CONTROLS_NOT_REPRODUCED", flush=True)
    print("[refresh] ZZFINISHEDZZ", flush=True)


if __name__ == "__main__":
    main()
