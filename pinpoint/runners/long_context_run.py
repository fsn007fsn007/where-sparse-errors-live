import argparse, gc, json, os, re, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

FAST = "fast_big96_R16"
CELL_SETS = {
    "C2": (("exact", "dense_FA3"), ("pp", FAST)),
    "C4": (("exact", "dense_FA3"), ("exact", FAST), ("pp", "dense_FA3"), ("pp", FAST)),
}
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


def cell_label(mode, arm):
    return f"{'exact' if mode == 'exact' else 'pointpref'}+{arm}"


def read_rows(path):
    rows = []
    if os.path.isfile(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return rows


def pilot_verdict(rows, case_ids, cells):
    reasons = []
    for cid in case_ids:
        for mode, arm in cells:
            lab = cell_label(mode, arm)
            mine = [r for r in rows if r.get("case_id") == cid and (r.get("cell") == lab or (r.get("arm") == arm and r.get("prefill_kind") == ("exact" if mode == "exact" else "pointpref")))]
            if not mine:
                reasons.append(f"{cid} {lab}: no row")
                continue
            r = mine[-1]
            if r.get("error"):
                reasons.append(f"{cid} {lab}: error {str(r['error'])[:300]}")
            elif r.get("answer_inside_warmup"):
                reasons.append(f"{cid} {lab}: answer ended inside the warm-up")
            elif r.get("T_total_request") is None:
                reasons.append(f"{cid} {lab}: no total request time")
    return (not reasons), reasons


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
               first_div_vs_dense=mk.get("first_div_vs_dense"), n0=mk.get("n0"), answer_inside_warmup=False)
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
    ap.add_argument("--cells", required=True, choices=sorted(CELL_SETS))
    ap.add_argument("--pilot-cases", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=512)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    CELLS = CELL_SETS[a.cells]
    cases = read_group(a.groups_json, a.group)
    todo = pending(a.out, cases)
    rp = os.path.join(a.out, f"long_rows_{a.group}.jsonl")
    ip = os.path.join(a.out, f"long_identity_{a.group}.jsonl")
    pjp = os.path.join(a.out, f"pilot_{a.group}.json")
    pilot_ids = [f"{t}|{d}" for t, d in cases[:a.pilot_cases]]

    def pilot_check():
        ok, why = pilot_verdict(read_rows(rp), pilot_ids, CELLS)
        json.dump(dict(group=a.group, cases=pilot_ids, cells=[cell_label(*c) for c in CELLS], ok=ok, reasons=why,
                       utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(pjp, "w"), indent=1)
        print(f"[d3] PILOT {'PASSED' if ok else 'FAILED'} {why}", flush=True)
        return ok

    print(f"[d3] group {a.group}: {len(cases)} cases, {len(todo)} pending, cells {a.cells} {[cell_label(*c) for c in CELLS]}", flush=True)
    if a.pilot_cases and all(is_done(a.out, c) for c in pilot_ids) and not os.path.isfile(pjp):
        if not pilot_check():
            print("[d3] ZZPILOTFAILEDZZ", flush=True)
            return
    if not todo:
        print("[d3] ZZFINISHEDZZ", flush=True)
        return
    from pinpoint.decode import refresh_arms as REFRESH
    from pinpoint.decode import quality_arms as QUALITY
    from pinpoint.decode import fast_refresh_arms as FASTREF
    from pinpoint.decode import fast_arms as FAST
    arms = sorted({x[1] for x in CELLS})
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
    L.MEMLOG.update(path=os.path.join(a.out, f"long_memory_{a.group}.jsonl"), card="D3", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "REFRESH_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    cj = os.path.join(a.out, f"cases_long_{a.group}.json")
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
    n_seen = len(cases) - len(todo)
    for task, doc in todo:
        cid = f"{task}|{doc}"
        B.cases_sel = [[task, int(doc)]]
        case = B.case_list()[0]
        if first:
            first = False
            t0 = time.time()
            try:
                prefill(case, True)
                print(f"[d3] warm-up v3 prefill discarded ({time.time() - t0:.0f} s) counts {PREFILL_V3.summary()['counts']}", flush=True)
            except Exception as e:
                print(f"[d3] warm-up v3 FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
            t0 = time.time()
            prefill(case, False)
            print(f"[d3] warm-up exact prefill discarded ({time.time() - t0:.0f} s)", flush=True)
        cls = classes.get((task, int(doc)))
        ok = True
        dense_by_mode = {}
        exact_logits, exact_first = None, None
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
                        print(f"[d3] IDENTITY {cid}: logits max abs diff {d}", flush=True)
                kind, par = parsed[arm]
                t0 = time.time()
                if kind == "control":
                    r = L.run_arm(Sx, arm)
                else:
                    r = FAST.run_fast(Sx, arm, par, sep, reg)
                if r is None:
                    REFRESH.append_row(rp, dict(case_id=cid, task=task, arm=arm, prefill_kind=("exact" if mode == "exact" else "pointpref"),
                                           cell=cell_label(mode, arm), T_prefill=pre[mode] / 1e3, answer_inside_warmup=True, **{"class": cls},
                                           prefill_build=build[mode], dense_ref=f"{mode}+dense_FA3" if mode in dense_by_mode else "exact+dense_FA3"))
                    print(f"[d3] {cid} {cell_label(mode, arm)}: answer ended inside the warm-up (flagged, no score)", flush=True)
                else:
                    if arm == "dense_FA3":
                        dense_by_mode[mode] = [int(x) for x in r["tokens"]]
                    r.pop("_ids", None)
                    extra = dict(spec=dict(par), event_key=FAST.event_key(par)) if kind == "fast" else {}
                    ref_mode = mode if mode in dense_by_mode else "exact"
                    mk = R1.make_row(A, L, Sx, arm, r, dense_by_mode.get(ref_mode), extra)
                    ex = dict(arm_seconds=time.time() - t0, prefill_build=build[mode], dense_ref=f"{ref_mode}+dense_FA3")
                    if mode == "pp":
                        ex["identity_logits_maxdiff"] = float((cap["logits"] - exact_logits).abs().max())
                        ex["identity_first_token_equal"] = bool(int(Sx.first) == exact_first)
                    row = cell_row(cid, task, cls, "exact" if mode == "exact" else "pointpref", arm, mk, pre[mode], ex)
                    REFRESH.append_row(rp, row)
                    print(f"[d3] {cid} {row['cell']}: F1 {row['item_f1']} ntok {row['ntok']} cap {row['hit_cap']} T_pre {row['T_prefill']:.1f} "
                          f"ms/tok {row['ms_per_token']} T_tot {row['T_total_request']}", flush=True)
            except Exception as e:
                ok = False
                REFRESH.append_row(rp, dict(case_id=cid, task=task, arm=arm, prefill_kind=("exact" if mode == "exact" else "pointpref"),
                                       cell=cell_label(mode, arm), error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3000:]))
                print(f"[d3] {cid} {mode}/{arm} FAILED {type(e).__name__}: {e}", flush=True)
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
        n_seen += 1
        if a.pilot_cases and (n_seen == a.pilot_cases or (n_seen < a.pilot_cases and not ok)) and not os.path.isfile(pjp):
            if not pilot_check():
                print("[d3] ZZPILOTFAILEDZZ", flush=True)
                return
    print("[d3] ZZFINISHEDZZ", flush=True)


if __name__ == "__main__":
    main()
