import argparse, gc, json, os, re, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pinpoint.decode import refresh_arms as REFRESH
from pinpoint.decode import quality_arms as QUALITY
from pinpoint.decode import fast_refresh_arms as FASTREF
from pinpoint.decode import fast_arms as FAST

ARMS = ("dense_FA3", "fast_big96_R16")
ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")
ITEM = re.compile(r"(?<!\d)\d{7}(?!\d)")


def jl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=str) + "\n"); f.flush(); os.fsync(f.fileno())


def total_request(pre_ms, ms_per_token, ntok):
    return pre_ms + ms_per_token * max(1, ntok - 1)


def item_stats(text):
    items = ITEM.findall(text or "")
    distinct = len(set(items))
    return dict(items_total=len(items), items_distinct=distinct, dup_rate=(1.0 - distinct / len(items)) if items else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items-a0", required=True)
    ap.add_argument("--case", required=True, help="task|doc (ONE case per process)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--smoke", action="store_true", help="truncated prompt for a quick wiring test")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(os.path.join(a.out, "answers"), exist_ok=True)
    arms = list(ARMS)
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
    L.MEMLOG.update(path=os.path.join(a.out, "wholereq_memory.jsonl"), card="WHOLEREQ", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "REFRESH_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    task, doc = a.case.split("|")
    json.dump([[task, int(doc)]], open(os.path.join(a.out, "cases_wholereq.json"), "w"))
    B = ph.Backend(mods, a.items_a0, os.path.join(a.out, "cases_wholereq.json"))
    Sx = L.Session(B, a.max_new, once=True)
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    sep = set()
    if any(s["bound"] for s in specs):
        sep = QUALITY.build_sep_ids(lambda i: B.tok.decode([i]), len(B.tok))
    G = Sx.G
    reg = FASTREF.Registry()
    B.cases_sel = [[task, int(doc)]]
    case = B.case_list()[0]
    if a.smoke:
        p = case["prompt"]; case = dict(case); case["prompt"] = p[:60000] + p[-20000:]
    cid = f"{task}|{doc}"
    safe = cid.replace("|", "_")
    rows = os.path.join(a.out, "wholereq_rows.jsonl")
    t_start = time.time()
    print(f"[wholereq] start case {cid} smoke {a.smoke} chunk {os.environ.get('ENGINE_PREFILL_CHUNK')}", flush=True)

    def set_mode(mode):
        PPF.enable(G, False); PREFILL_V2.enable(G, False); PREFILL_V3.enable(G, ())
        if mode == "exact":
            return
        PREFILL_V2.enable(G, True, mode="slice")
        PREFILL_V3.enable(G, ALL)

    def prefill(mode):
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        set_mode(mode)
        Sx.prefill(case)
        torch.cuda.synchronize()
        return Sx.pre_ms

    t = prefill("v3")
    jl(rows, dict(kind="warmup", case_id=cid, prefill_ms=t, n0=Sx.n0, prefill_v3=PREFILL_V3.summary(), note="discarded warm-up prefill, all fusions on"))
    print(f"[wholereq] warm-up prefill {t:.0f} ms (discarded) n0={Sx.n0} counts {PREFILL_V3.summary()['counts']}", flush=True)
    chunk = int(os.environ.get("ENGINE_PREFILL_CHUNK", "32768"))
    n_chunks = -(-Sx.n0 // chunk)

    res = {}
    dense_capture_ms = None
    for mode in ("exact", "v3"):
        pre_ms = prefill(mode)
        pf3s = PREFILL_V3.summary()
        n0 = Sx.n0
        warn = None
        if mode == "v3":
            cnt = pf3s["counts"]
            if cnt.get("cache") != 16 * n_chunks or not cnt.get("layout") or not cnt.get("norm") or not cnt.get("silu"):
                warn = f"fusion counters unexpected for {n_chunks} chunks: {cnt}"
        elif pf3s["counts"]:
            warn = f"exact prefill has fusion counts {pf3s['counts']}"
        print(f"[wholereq] {cid} prefill {mode}: {pre_ms:.0f} ms n0={n0} counts {pf3s['counts']} {('WARN ' + warn) if warn else ''}", flush=True)
        jl(rows, dict(kind="prefill", case_id=cid, mode=mode, prefill_ms=pre_ms, n0=n0, n_chunks=n_chunks, prefill_v3=pf3s, v2=PREFILL_V2.summary(), warn=warn,
                      mem_alloc_gb=torch.cuda.max_memory_allocated() / 1e9))
        r_mode = dict(pre_ms=pre_ms, tokens={}, ids={})
        res[mode] = r_mode
        dense_tokens = res["exact"]["tokens"].get("dense_FA3") if mode == "v3" else None
        for arm in arms:
            try:
                t0 = time.time()
                kind, par = parsed[arm]
                if kind == "control":
                    r = L.run_arm(Sx, arm)
                else:
                    r = FAST.run_fast(Sx, arm, par, sep, reg)
                if r is None:
                    row = dict(kind="arm", arm=arm, case_id=cid, prefill_mode=mode, note="answer ended inside the warm-up", error=None)
                    jl(rows, row); continue
                if arm == "dense_FA3" and mode == "exact":
                    dense_tokens = [int(x) for x in r["tokens"]]
                ev_ids = r.pop("_ids", None)
                extra = dict(spec={k: v for k, v in par.items()}, sep_count=len(sep), event_key=FAST.event_key(par)) if kind == "fast" else {}
                row = R1.make_row(A, L, Sx, arm, r, dense_tokens, extra)
                row["arm_seconds"] = time.time() - t0
                row["case_id"] = cid; row["prefill_mode"] = mode; row["kind"] = "arm"
                row["prefill_ms_warm"] = pre_ms
                nstep = max(1, len(r["tokens"]) - 1)
                if kind == "fast":
                    own = [REFRESH.KEY_PINQ, FAST.event_key(par)]
                    cap_ms = sum(reg.cold.get(k, {}).get("capture_ms", 0.0) + reg.cold.get(k, {}).get("snapshot_ms", 0.0) for k in own)
                else:
                    if mode == "exact":
                        dense_capture_ms = float(row.get("T_capture_cold") or 0.0)
                    cap_ms = dense_capture_ms or 0.0
                row["capture_once_ms"] = cap_ms
                row["ms_per_token_charged_once"] = FAST.charged_ms_per_token(row["ms_per_token_warm"], cap_ms, nstep)
                row["T_request_warm_ms"] = total_request(pre_ms, row["ms_per_token_warm"], row["ntok"])
                row["T_request_charged_once_ms"] = total_request(pre_ms, row["ms_per_token_charged_once"], row["ntok"])
                row.update(item_stats(row.get("answer_text")))
                row["token_ids"] = [int(x) for x in r["tokens"]]
                r_mode["tokens"][arm] = row["token_ids"]
                with open(os.path.join(a.out, "answers", f"{safe}_{mode}_{arm}.txt"), "w", encoding="utf-8") as f:
                    f.write(row.get("answer_text") or "")
                if ev_ids is not None:
                    ev16 = [x.to(torch.int16) for x in ev_ids]
                    r_mode["ids"][arm] = [x.tolist() for x in ev16]
                    row["ids_events"] = len(ev16)
                row["prefill_v3"] = pf3s if mode == "v3" else None
                row["registry"] = reg.summary()
                jl(rows, row)
                print(f"[wholereq] {mode}/{arm}: F1 {row.get('item_f1')} ntok {row.get('ntok')} cap {row.get('hit_cap')} distinct {row['items_distinct']}/{row['items_total']} "
                      f"ms/tok warm {row.get('ms_per_token_warm'):.2f} charged {row['ms_per_token_charged_once']:.2f} "
                      f"T_req_warm {row['T_request_warm_ms'] / 1e3:.1f}s charged {row['T_request_charged_once_ms'] / 1e3:.1f}s", flush=True)
            except Exception as e:
                jl(rows, dict(kind="arm", arm=arm, case_id=cid, prefill_mode=mode, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3000:]))
                print(f"[wholereq] {mode}/{arm} FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
            try:
                L._after_arm_graphs(Sx, arm)
            except Exception:
                pass
    dec = dict(kind="decode_identity", case_id=cid)
    for arm in arms:
        te, tv = res["exact"]["tokens"].get(arm), res["v3"]["tokens"].get(arm)
        if te is None or tv is None:
            dec[arm] = dict(error="missing tokens"); continue
        x = dict(tokens_equal=bool(te == tv), first_div=REFRESH.first_div(tv, te), ntok_exact=len(te), ntok_v3=len(tv))
        ie, iv = res["exact"]["ids"].get(arm), res["v3"]["ids"].get(arm)
        if ie is not None and iv is not None:
            x["ids"] = FASTREF.ids_compare(ie, iv)
        dec[arm] = x
    jl(rows, dec)
    print(f"[wholereq] DECODE IDENTITY {cid}: {json.dumps(dec)[:700]}", flush=True)
    jl(rows, dict(kind="end", case_id=cid, seconds=time.time() - t_start))
    print("[wholereq] ZZFINISHEDZZ", flush=True)


if __name__ == "__main__":
    main()
