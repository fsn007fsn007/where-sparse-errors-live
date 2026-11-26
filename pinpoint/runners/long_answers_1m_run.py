import argparse, gc, json, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

from pinpoint.runners import long_context_run as D3

FAST = D3.FAST
KINDS = {"exact": ("exact", "dense_FA3"), "ppd": ("pp", "dense_FA3")}
CELLS = (KINDS["exact"], KINDS["ppd"])
GIB = 2 ** 30


def done_name(kind, cid):
    return f"{kind}__{D3.safe_name(cid)}"


def is_done(out, kind, cid):
    return os.path.isfile(os.path.join(out, "done", done_name(kind, cid) + ".done"))


def mark_done(out, kind, cid):
    os.makedirs(os.path.join(out, "done"), exist_ok=True)
    with open(os.path.join(out, "done", done_name(kind, cid) + ".done"), "w") as f:
        f.write("ok\n")


def check_pilot(a):
    rows = D3.read_rows(os.path.join(a.out, f"m1_rows_{a.group}.jsonl"))
    ids = [c for c in a.cases.split(",") if c]
    ok, why = D3.pilot_verdict(rows, ids, CELLS)
    out = dict(group=a.group, cases=ids, cells=[D3.cell_label(*c) for c in CELLS], ok=ok, reasons=why, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(out, open(os.path.join(a.out, f"pilot_m1_{a.group}.json"), "w"), indent=1)
    print(f"[m1] PILOT {'PASSED' if ok else 'FAILED'} {why}", flush=True)
    return 0 if ok else 1


def append_json(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=sorted(KINDS))
    ap.add_argument("--case", help="task|doc_id (one case per process)")
    ap.add_argument("--group", default="P5")
    ap.add_argument("--items")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--discard", action="store_true")
    ap.add_argument("--check-pilot", action="store_true")
    ap.add_argument("--cases", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.check_pilot:
        return check_pilot(a)
    if not (a.kind and a.case and a.items):
        raise SystemExit("--kind, --case and --items are required")
    task, doc = a.case.split("|"); doc = int(doc); cid = f"{task}|{doc}"
    mode, arm = KINDS[a.kind]
    if not a.discard and is_done(a.out, a.kind, cid):
        print(f"[m1] {a.kind} {cid} already done", flush=True)
        print("[m1] ZZFINISHEDZZ", flush=True)
        return 0
    rp = os.path.join(a.out, f"m1_warmup_rows_{a.group}.jsonl" if a.discard else f"m1_rows_{a.group}.jsonl")
    pp_path = os.path.join(a.out, f"m1_proc_{a.group}.jsonl")
    from pinpoint.decode import refresh_arms as REFRESH
    from pinpoint.decode import quality_arms as QUALITY
    from pinpoint.decode import fast_refresh_arms as FASTREF
    from pinpoint.decode import fast_arms as FAST
    kind_, par = FAST.parse_any(arm)
    if kind_ == "fast":
        need = FAST.lcap_needed([par])
        if int(os.environ.get("PINPOINT_LCAP", "0")) < need:
            raise SystemExit(f"PINPOINT_LCAP must be >= {need}")
    from pinpoint.runners import refresh_arm_run as R1
    from pinpoint.runners import session_setup as A
    from pinpoint.decode import harness as ph
    from pinpoint.decode import gpu_loops as L
    from pinpoint.prefill import pointpref_v1 as PPF
    from pinpoint.prefill import pointpref_v2 as PREFILL_V2
    from pinpoint.prefill import pointpref as PREFILL_V3
    L.MEMLOG.update(path=os.path.join(a.out, f"m1_memory_{a.group}.jsonl"), card="M1", records=[], case_index=-1, case_id=cid)
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "M1_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    cj = os.path.join(a.out, f"cases_m1_{a.group}_{a.kind}.json")
    json.dump([[task, doc]], open(cj, "w"))
    B = ph.Backend(mods, a.items, cj)
    Sx = L.Session(B, a.max_new, once=True)
    Sx.eos = set()
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    sep = set()
    if kind_ == "fast" and par["bound"]:
        sep = QUALITY.build_sep_ids(lambda i: B.tok.decode([i]), len(B.tok))
    G = Sx.G
    reg = FASTREF.Registry()
    classes = {}
    for line in open(a.items, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            classes[(r["task"], int(r["doc_id"]))] = r.get("family")
    B.cases_sel = [[task, doc]]
    case = B.case_list()[0]
    cls = classes.get((task, doc))
    proc = dict(kind=a.kind, case_id=cid, discard=bool(a.discard), utc_start=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                total_gib=round(torch.cuda.get_device_properties(0).total_memory / GIB, 2),
                alloc_gib_before_prefill=round(torch.cuda.memory_allocated() / GIB, 2))
    t_proc = time.time()

    def finish(rc, **kw):
        proc.update(kw)
        proc["rc"] = rc; proc["seconds"] = round(time.time() - t_proc, 1)
        proc["peak_alloc_gib_end"] = round(torch.cuda.max_memory_allocated() / GIB, 2)
        proc["alloc_gib_end"] = round(torch.cuda.memory_allocated() / GIB, 2)
        append_json(pp_path, proc)
        return rc

    stage = "prefill"
    try:
        gc.collect(); torch.cuda.empty_cache()
        PPF.enable(G, False); PREFILL_V2.enable(G, False); PREFILL_V3.enable(G, ())
        if mode == "pp":
            PREFILL_V2.enable(G, True, mode="slice")
            PREFILL_V3.enable(G, D3.PREFILL_ALL)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t_req0 = time.time()
        Sx.prefill(case)
        torch.cuda.synchronize()
        pre_ms = Sx.pre_ms
        build = PREFILL_V3.summary()
        proc.update(T_prefill_s=round(pre_ms / 1e3, 3), peak_alloc_gib_prefill=round(torch.cuda.max_memory_allocated() / GIB, 2),
                    alloc_gib_after_prefill=round(torch.cuda.memory_allocated() / GIB, 2))
        h = L._holders(Sx, "after_prefill")
        if h:
            proc["holders_gib_after_prefill"] = {k: round(v / GIB, 2) for k, v in h.items() if isinstance(v, (int, float)) and k not in ("case_index",)}
        print(f"[m1] {a.kind} {cid} prefill {pre_ms / 1e3:.1f} s, peak {proc['peak_alloc_gib_prefill']} GiB, allocated {proc['alloc_gib_after_prefill']} GiB", flush=True)
        stage = "arm"
        t0 = time.time()
        r = L.run_arm(Sx, arm) if kind_ == "control" else FAST.run_fast(Sx, arm, par, sep, reg)
        label = D3.cell_label(mode, arm)
        pk = "exact" if mode == "exact" else "pointpref"
        if r is None:
            REFRESH.append_row(rp, dict(case_id=cid, task=task, arm=arm, prefill_kind=pk, cell=label, T_prefill=pre_ms / 1e3, answer_inside_warmup=True,
                                   prefill_build=build, dense_ref="exact+dense_FA3", **{"class": cls}))
            print(f"[m1] {cid} {label}: answer ended inside the warm-up (flagged, no score)", flush=True)
        else:
            r.pop("_ids", None)
            extra = dict(spec=dict(par), event_key=FAST.event_key(par)) if kind_ == "fast" else {}
            mk = R1.make_row(A, L, Sx, arm, r, None, extra)
            ex = dict(arm_seconds=time.time() - t0, prefill_build=build, dense_ref="exact+dense_FA3", first_token=int(Sx.first), process_kind=a.kind,
                      peak_alloc_gib_prefill=proc["peak_alloc_gib_prefill"], peak_alloc_gib_arm=round(torch.cuda.max_memory_allocated() / GIB, 2),
                      max_new=a.max_new, step_ms=mk.get("step_ms"), step_kinds=mk.get("step_kinds"), sparse_tokens=mk.get("sparse_tokens"),
                      step_p50=mk.get("step_p50"), step_p95=mk.get("step_p95"), sparse_step_p50=mk.get("sparse_step_p50"),
                      sparse_step_p95=mk.get("sparse_step_p95"), sparse_step_mean=mk.get("sparse_step_mean"), T_capture_cold=mk.get("T_capture_cold"),
                      T_switch=mk.get("T_switch"), T_select=mk.get("T_select"), T_pack=mk.get("T_pack"), decode_cycle_ms=mk.get("decode_cycle_ms"),
                      prompt_tokens_n0=mk.get("n0"), wall_request_s=time.time() - t_req0, forced_len=a.max_new, ttft_s=pre_ms / 1e3)
            row = D3.cell_row(cid, task, cls, pk, arm, mk, pre_ms, ex)
            if mode == "pp":
                row["first_div_vs_dense"] = None
            REFRESH.append_row(rp, row)
            print(f"[m1] {cid} {row['cell']}: F1 {row['item_f1']} ntok {row['ntok']} cap {row['hit_cap']} T_pre {row['T_prefill']:.1f} "
                  f"ms/tok {row['ms_per_token']} T_tot {row['T_total_request']}", flush=True)
        L._holders(Sx, "after_arm")
        Sx.snap = None
        if not a.discard:
            mark_done(a.out, a.kind, cid)
        return finish(0, stage="done")
    except Exception as e:
        oom = "out of memory" in str(e).lower()
        if oom:
            try:
                L._oom_dump(Sx, e)
            except Exception:
                pass
        REFRESH.append_row(rp, dict(case_id=cid, task=task, arm=arm, prefill_kind=("exact" if mode == "exact" else "pointpref"), cell=D3.cell_label(mode, arm),
                               error=f"{type(e).__name__}: {e}", stage=stage, tb=traceback.format_exc()[-3000:]))
        print(f"[m1] {cid} {a.kind} FAILED at {stage}: {type(e).__name__}: {str(e)[:300]}", flush=True)
        return finish(3 if oom else 4, stage=stage, error=f"{type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
    sys.exit(main())
