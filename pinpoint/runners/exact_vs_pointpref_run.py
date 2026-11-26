import argparse, gc, json, os, re, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

CELLS = (("exact", "dense_FA3"), ("pp", "fast_big96_R16"))
PREFILL_ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")
_L1 = re.compile(r"(?<!\d)\d{7}(?!\d)")
_L2 = re.compile(r"\bvar_[a-z]{6}\b")


def safe_name(cid):
    return re.sub(r"[^A-Za-z0-9_-]", "_", cid)


def read_group(path, group):
    d = json.load(open(path, encoding="utf-8"))
    g = d["groups"] if "groups" in d else d
    return [x.split("|") for x in g[group]]


def done_path(out, cid):
    return os.path.join(out, "done", safe_name(cid) + ".done")


def is_done(out, cid):
    return os.path.isfile(done_path(out, cid))


def mark_done(out, cid):
    os.makedirs(os.path.join(out, "done"), exist_ok=True)
    with open(done_path(out, cid), "w") as f:
        f.write("ok\n")


def pending(out, cases):
    return [(t, d) for t, d in cases if not is_done(out, f"{t}|{d}")]


def item_stats(task, reply):
    if task.startswith("long_listmv"):
        found = _L1.findall(reply or "")
    elif task.startswith("long_listvt"):
        found = _L2.findall((reply or "").lower())
    else:
        return None, None
    n = len(set(found))
    return n, (0.0 if not found else 1.0 - n / len(found))


def cell_row(cid, task, cls, prefill_kind, arm, mk, pre_ms, extra=None):
    dec = mk.get("decode_cycle_ms_warm")
    distinct, dup = item_stats(task, mk.get("answer_text", ""))
    row = dict(case_id=cid, task=task, arm=arm, prefill_kind=prefill_kind, cell=f"{prefill_kind}+{arm}",
               T_prefill=pre_ms / 1e3, decode_ms=dec, ms_per_token=mk.get("ms_per_token_warm"), ms_per_token_charged=mk.get("ms_per_token"),
               ntok=mk.get("ntok"), T_total_request=(None if dec is None else pre_ms / 1e3 + dec / 1e3),
               item_f1=mk.get("item_f1"), hit_cap=mk.get("hit_cap"), finished=mk.get("finished"),
               distinct_items=distinct, duplicate_rate=dup, answer_text=mk.get("answer_text"), token_ids=mk.get("token_ids"),
               refresh_count=mk.get("refresh_count"), E_ms=mk.get("E_ms"), E_mean_ms=mk.get("E_mean_ms"),
               first_div_vs_dense=mk.get("first_div_vs_dense"), n0=mk.get("n0"))
    row["class"] = cls
    if extra:
        row.update(extra)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--groups-json", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=512)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cases = read_group(a.groups_json, a.group)
    todo = pending(a.out, cases)
    print(f"[xvp] group {a.group}: {len(cases)} cases, {len(todo)} pending", flush=True)
    if not todo:
        print("[xvp] ZZFINISHEDZZ", flush=True)
        return
    from pinpoint.decode import refresh_arms as REFRESH
    from pinpoint.decode import quality_arms as QUALITY
    from pinpoint.decode import fast_refresh_arms as FASTREF
    from pinpoint.decode import fast_arms as FAST
    arms = [x[1] for x in CELLS]
    parsed = {x: FAST.parse_any(x) for x in arms}
    specs = [p[1] for p in parsed.values() if p[0] == "fast"]
    need = FAST.lcap_needed(specs)
    if int(os.environ.get("PINPOINT_LCAP", "0")) < need:
        raise SystemExit(f"PINPOINT_LCAP must be >= {need}")
    from pinpoint.runners import refresh_arm_run as R1
    from pinpoint.runners import session_setup as A
    from pinpoint.decode import harness as ph
    from pinpoint.decode import gpu_loops as L
    from pinpoint.prefill import pointpref_v1 as PPF
    from pinpoint.prefill import pointpref_v2 as PREFILL_V2
    from pinpoint.prefill import pointpref as PREFILL_V3
    L.MEMLOG.update(path=os.path.join(a.out, f"xvp_memory_{a.group}.jsonl"), card="D2V3", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "REFRESH_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    cj = os.path.join(a.out, f"cases_xvp_{a.group}.json")
    json.dump([[t, int(d)] for t, d in cases], open(cj, "w"))
    B = ph.Backend(mods, a.items, cj)
    Sx = L.Session(B, a.max_new, once=True)
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    sep = set()
    if any(s["bound"] for s in specs):
        sep = QUALITY.build_sep_ids(lambda i: B.tok.decode([i]), len(B.tok))
    G = Sx.G
    cap = {}
    _orig = G.prefill_into

    def _pi(b, ids):
        lg = _orig(b, ids)
        cap["logits"] = lg.detach().float().clone()
        return lg
    G.prefill_into = _pi
    reg = FASTREF.Registry()
    rp = os.path.join(a.out, f"xvp_rows_{a.group}.jsonl")
    ip = os.path.join(a.out, f"xvp_identity_{a.group}.jsonl")
    classes = {}
    for line in open(a.items, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            classes[(r["task"], int(r["doc_id"]))] = r.get("family")

    def prefill(case, pp):
        gc.collect(); torch.cuda.empty_cache()
        PPF.enable(G, False); PREFILL_V2.enable(G, False)
        PREFILL_V3.enable(G, ())
        if pp:
            PREFILL_V2.enable(G, True, mode="slice")
            PREFILL_V3.enable(G, PREFILL_ALL)
        torch.cuda.synchronize()
        Sx.prefill(case)
        torch.cuda.synchronize()
        return Sx.pre_ms

    first = True
    for task, doc in todo:
        cid = f"{task}|{doc}"
        B.cases_sel = [[task, int(doc)]]
        case = B.case_list()[0]
        if first:
            first = False
            t0 = time.time()
            try:
                prefill(case, True)
                print(f"[xvp] warm-up v3 prefill discarded ({time.time() - t0:.0f} s) counts {PREFILL_V3.summary()['counts']}", flush=True)
            except Exception as e:
                print(f"[xvp] warm-up v3 FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
            t0 = time.time()
            prefill(case, False)
            print(f"[xvp] warm-up exact prefill discarded ({time.time() - t0:.0f} s)", flush=True)
        cls = classes.get((task, int(doc)))
        ok = True
        dense_tokens, exact_logits, exact_first = None, None, None
        pre = {}
        build = {}
        for mode, arm in CELLS:
            try:
                if mode not in pre:
                    pre[mode] = prefill(case, mode == "pp")
                    build[mode] = PREFILL_V3.summary()
                    if mode == "exact":
                        exact_logits, exact_first = cap["logits"], int(Sx.first)
                    else:
                        d = float((cap["logits"] - exact_logits).abs().max())
                        REFRESH.append_row(ip, dict(case_id=cid, logits_max_abs_diff=d, identical=bool(d == 0.0), first_token_exact=exact_first,
                                               first_token_pp=int(Sx.first), T_prefill_exact_s=pre["exact"] / 1e3,
                                               T_prefill_pp_s=pre["pp"] / 1e3, prefill_build=build[mode]))
                        print(f"[xvp] IDENTITY {cid}: logits max abs diff {d}", flush=True)
                kind, par = parsed[arm]
                t0 = time.time()
                if kind == "control":
                    r = L.run_arm(Sx, arm)
                else:
                    r = FAST.run_fast(Sx, arm, par, sep, reg)
                if r is None:
                    raise RuntimeError("answer ended inside the warm-up")
                if arm == "dense_FA3":
                    dense_tokens = [int(x) for x in r["tokens"]]
                r.pop("_ids", None)
                extra = dict(spec=dict(par), event_key=FAST.event_key(par)) if kind == "fast" else {}
                mk = R1.make_row(A, L, Sx, arm, r, dense_tokens, extra)
                ex = dict(arm_seconds=time.time() - t0, prefill_build=build[mode])
                if mode == "pp":
                    ex["identity_logits_maxdiff"] = float((cap["logits"] - exact_logits).abs().max())
                    ex["identity_first_token_equal"] = bool(int(Sx.first) == exact_first)
                row = cell_row(cid, task, cls, "exact" if mode == "exact" else "pointpref", arm, mk, pre[mode], ex)
                REFRESH.append_row(rp, row)
                print(f"[xvp] {cid} {row['cell']}: F1 {row['item_f1']} ntok {row['ntok']} cap {row['hit_cap']} T_pre {row['T_prefill']:.1f} "
                      f"ms/tok {row['ms_per_token']} T_tot {row['T_total_request']}", flush=True)
            except Exception as e:
                ok = False
                REFRESH.append_row(rp, dict(case_id=cid, task=task, arm=arm, prefill_kind=mode, error=f"{type(e).__name__}: {e}",
                                       tb=traceback.format_exc()[-3000:]))
                print(f"[xvp] {cid} {mode}/{arm} FAILED {type(e).__name__}: {e}", flush=True)
            try:
                L._after_arm_graphs(Sx, arm)
            except Exception:
                pass
            if not ok and mode not in pre:
                break
        if ok:
            mark_done(a.out, cid)
        exact_logits = None
        gc.collect()
    print("[xvp] ZZFINISHEDZZ", flush=True)


if __name__ == "__main__":
    main()
