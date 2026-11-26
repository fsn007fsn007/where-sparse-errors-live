"""Model session setup (weights, rotary configuration, graphs) shared by the 27B runners."""
import argparse, json, os, shutil, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pinpoint.decode import harness as ph
from pinpoint.decode import gpu_loops as L
from pinpoint.selection import pack_check as PINPOINT
from pinpoint.decode import joint_lookup_arm as J

ARMS = ["dense_FA3", "PinDec_k12", "PinDec_reselect_k12_G", "U1", "U2", "U3"]
SAVE_LAYERS = (47, 51)
CONTROL_EXPECT = dict(dense=0.88, pinned=0.08, reselect=0.92)
U3_LCAP_NOTE = "U3 uses its own pack buffers (WIDTH %d rows per head); PINPOINT_LCAP is not involved" % J.WIDTH


def setup():
    mods = ph._import_backend()
    global _IM
    _IM = mods["torch"].inference_mode(); _IM.__enter__()
    from pinpoint.engine import lean_cache
    from pinpoint.engine import graph_decode as qg
    from pinpoint.engine import pack as pk
    from pinpoint.engine import qwen_fastgen as fg
    from pinpoint.engine import step_timing as stt
    from pinpoint.engine import select_topin_kernel as xk
    mods.update(qg=qg, pk=pk, fg=fg, stt=stt, xk=xk)
    L.MODS.update(mods)
    L.MODS.update(ph=ph, qg=qg, pk=pk, fg=fg, stt=stt, xk=xk, xc=mods["xc"], ch=mods["ch"], pir=mods["pir"], sa=mods["sa"],
                  hdr_s=ph.read_header(ph.SPEED_SCHEMA), hdr_q=ph.read_header(ph.QUALITY_SCHEMA))
    L.GA.bind(fg)
    L._install_keep_dense_release()
    return mods


def append_row(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def first_div(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


def dense_logged(S, steps):
    G, pir = S.G, S.pir
    pir.restore(G, S.snap)
    for st in G.st.values():
        J.ensure(st)
        J.set_logging(st, True)
        st._jp_n0.fill_(S.n0)
        st.mode = J.LOG_MODE
    G.graph = None
    pir.ensure_graph(G, S.graphs, "dense_log")
    pir.restore(G, S.snap)
    for st in G.st.values():
        st._jp_qlog.zero_()
    d = L._decode(G, S.first, steps, eos=S.eos, timed=True)
    ns = len(d["tokens"]) - 1
    q = {lid: st._jp_qlog[:ns].clone() for lid, st in G.st.items()}
    for st in G.st.values():
        J.set_logging(st, False)
        st.mode = "fa3dense"
    return list(d["tokens"]), [x * 1e3 for x in d["times"]], q


def calibrate(S, B, cal_cases, out, keys_dir, tpath, max_new, skip_disk_check=False):
    torch = L.torch
    os.makedirs(keys_dir, exist_ok=True)
    t_all = time.time()
    qt, qd, info = {}, {}, []
    for pi, case in enumerate(cal_cases):
        t0 = time.time()
        for st in S.G.st.values():
            J.release(st)
        L.torch.cuda.empty_cache()
        S.prefill(case)
        qt[pi], qd[pi] = {}, {}
        for lid, st in S.G.st.items():
            J.ensure(st)
            qt[pi][lid] = st.qtail.float().cpu()
            Kr = st.Kd[0, J.SINK:S.lo0].permute(1, 0, 2).contiguous()
            if pi == 0 and lid == next(iter(S.G.st)) and not skip_disk_check:
                need = len(cal_cases) * len(S.G.st) * Kr.numel() * Kr.element_size()
                free = shutil.disk_usage(keys_dir).free
                print(f"[a0] key spool needs {need / 2**30:.1f} GiB, free {free / 2**30:.1f} GiB", flush=True)
                if free < need * 1.05:
                    raise RuntimeError(f"not enough disk for the key spool: need {need / 2**30:.1f} GiB, free {free / 2**30:.1f}")
            torch.save(Kr.cpu(), os.path.join(keys_dir, f"p{pi}_L{lid}.pt"))
            del Kr
        toks, times, ql = dense_logged(S, max_new)
        for lid in ql:
            qd[pi][lid] = ql[lid].cpu()
        info.append(dict(prompt=pi, case=f"{case['task']}|{case['doc_id']}", n0=S.n0, lo0=S.lo0, prefill_ms=S.pre_ms,
                         answer_tokens=len(toks), hit_cap=len(toks) >= max_new and toks[-1] not in S.eos,
                         seconds=time.time() - t0))
        print(f"[a0] cal prompt {pi}: n0={S.n0} lo0={S.lo0} answer {len(toks)} tokens ({time.time() - t0:.0f}s)", flush=True)
        L._free_arm_graphs(S)
    t_fit = time.time()
    tables, stats = {}, []
    G0 = next(iter(S.G.st.values()))
    for lid, st in S.G.st.items():
        K_list = [torch.load(os.path.join(keys_dir, f"p{pi}_L{lid}.pt"), map_location="cpu") for pi in range(len(cal_cases))]
        res = J.calibrate_layer({"t1": [qt[pi][lid] for pi in range(len(cal_cases))],
                                 "t2": [qd[pi][lid] for pi in range(len(cal_cases))]},
                                K_list, st.Hq, st.Hkv, st.Kd.device)
        tables[lid] = dict(t1=res["t1"], t2=res["t2"])
        stats += [dict(layer=lid, **x) for x in res["stats"]]
        del K_list
        for pi in range(len(cal_cases)):
            try:
                os.remove(os.path.join(keys_dir, f"p{pi}_L{lid}.pt"))
            except OSError:
                pass
        print(f"[a0] fit layer {lid} done ({time.time() - t_fit:.0f}s)", flush=True)
    torch.cuda.empty_cache()
    torch.save(dict(tables=tables, meta=dict(seed=20261124, prompts=info, Hq=G0.Hq, Hkv=G0.Hkv, dh=G0.dh)), tpath)
    cal = dict(prefill_and_dense_answer_s=t_fit - t_all, fit_s=time.time() - t_fit, total_s=time.time() - t_all,
               one_time_cost=True, prompts=info,
               mean_ceiling_all={t: _mean([x["ceiling_all"] for x in stats if x["table"] == t]) for t in ("t1", "t2")},
               mean_ceiling_kept={t: _mean([x["ceiling_kept"] for x in stats if x["table"] == t]) for t in ("t1", "t2")},
               stats=stats)
    json.dump(cal, open(os.path.join(out, "a0_calibration.json"), "w"), indent=1)
    print(f"[a0] calibration done {cal['total_s']:.0f}s (fit {cal['fit_s']:.0f}s)", flush=True)
    return tables


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def to_device(tables, dev):
    return {lid: {t: {k: v.to(dev) for k, v in d.items()} for t, d in tt.items()} for lid, tt in tables.items()}


def select_pinned(S, nsel):
    stt = L.MODS["stt"]
    old = stt.NSEL
    try:
        stt.NSEL = nsel
        return L._select_once(S, "question_pinned", "PinDec_k12", S.lo0)
    finally:
        stt.NSEL = old


def run_u(S, arm, tabs, keep_sel=None):
    torch = L.torch
    spec = J.MODE_SPEC[arm]
    G, pir = S.G, S.pir
    k = ph.arm_plan("PinDec_k12", S.max_new)["warm_k"]
    d1 = L.dense_part(S, k + 1)
    toksA = d1["tokens"]
    if len(toksA) < k + 1 or toksA[-1] in S.eos:
        return None
    sw = toksA[-1]
    n_cur = int(next(iter(G.st.values())).cld[0])
    PINPOINT.check_warmup(S.n0, k, n_cur)
    sel, sel_ms, topin_ms = select_pinned(S, spec["nsel"])
    for lid, st in G.st.items():
        J.ensure(st)
        J.set_logging(st, False)
        st._jp_nt = spec["tables"]
        for t in range(spec["tables"]):
            J.load_table(st, t, tabs[lid][f"t{t + 1}"])
    t0 = L._now()
    for lid, st in G.st.items():
        J.setup_static(st, sel[lid], S.lo0, S.n0)
    pack_ms = L._now() - t0
    t0 = L._now()
    for lid, st in G.st.items():
        for t in range(spec["tables"]):
            J.build_ids(st, t, S.lo0)
    build_ms = L._now() - t0
    chk = []
    for lid in (next(iter(G.st)), 47):
        if lid in G.st:
            st = G.st[lid]
            ck = J.selfcheck(st, st.qtail[:, -1].float(), spec["tables"], sel[lid], S.lo0, heads=(0, st.Hq - 1))
            chk.append(dict(layer=lid, **ck))
            if not ck["ok"]:
                raise RuntimeError(f"{arm}: pack selfcheck failed: {ck}")
    if keep_sel is not None:
        for lid in SAVE_LAYERS:
            if lid in sel:
                keep_sel[lid] = sel[lid].cpu().to(torch.int32)
    for st in G.st.values():
        st.mode = spec["mode"]
    t0 = L._now(); s2 = pir.snapshot(G); snap_ms = L._now() - t0
    G.graph = None
    key = "joint16_" + arm
    cold = bool(S.cold_force) or key not in S.graphs
    if cold:
        S.graphs.pop(key, None)
    t0 = L._now(); pir.ensure_graph(G, S.graphs, key); cap_ms = L._now() - t0
    t0 = L._now(); pir.restore(G, s2); switch_ms = snap_ms + (L._now() - t0)
    del s2
    d2 = L._decode(G, sw, S.max_new - k, eos=S.eos, timed=True)
    tokens = ph.splice_free_tokens(toksA, d2["tokens"], sw)
    nsp = len(d2["tokens"]) - 1
    att = torch.stack([st._jp_len for st in G.st.values()]).float()
    for st in G.st.values():
        st.mode = "fa3dense"
    return dict(tokens=tokens, route="sparse", sparse_tokens=nsp, sparse_ran=1 if nsp >= 1 else 0,
                dense_warm_ms=sum(d1["times"]), decode_sparse_ms=sum(d2["times"]) * 1e3, select_ms=sel_ms + build_ms,
                topin_ms=topin_ms, pack_ms=pack_ms, switch_ms=switch_ms, capture_cold_ms=cap_ms if cold else 0.0,
                capture_warm_ms=0.0 if cold else cap_ms, step_ms=d1["times"] + [x * 1e3 for x in d2["times"]],
                build_ms=build_ms, selector_ms=sel_ms, attended_last_step_mean=float(att.mean()),
                attended_last_step_max=float(att.max()), selfcheck=chk, tables=spec["tables"], nsel=spec["nsel"])


def make_row(S, arm, r, dense_tokens):
    t = L.timing_split(S, r)
    toks = r["tokens"]
    reply = S.B.tok.decode(toks, skip_special_tokens=True)
    finished = toks[-1] in S.eos
    steps = r["step_ms"]
    sparse_steps = steps[-r["sparse_tokens"]:] if r.get("sparse_tokens") else []
    nstep = max(1, len(toks) - 1)
    capture = t["capture_cold_ms"]
    cycle_charged = t["decode_ms"]
    cycle_warm = cycle_charged - capture
    return dict(
        kind="arm", arm=arm, case_id=S.case_id, n0=S.n0, lo0=S.lo0, max_new=S.max_new,
        answer_text=reply, token_ids=[int(x) for x in toks], ntok=len(toks),
        item_f1=L._score(S, toks), hit_cap=(len(toks) >= S.max_new and not finished), finished=bool(finished),
        first_div_vs_dense=(-1 if dense_tokens is None else first_div(toks, dense_tokens)),
        decode_cycle_ms=cycle_charged, decode_cycle_ms_warm=cycle_warm,
        ms_per_token=cycle_charged / nstep, ms_per_token_warm=cycle_warm / nstep,
        step_ms=[float(x) for x in steps], step_p50=pct(steps, 50), step_p95=pct(steps, 95),
        sparse_step_p50=pct(sparse_steps, 50), sparse_step_p95=pct(sparse_steps, 95),
        sparse_step_mean=_mean(sparse_steps), sparse_tokens=r.get("sparse_tokens"),
        T_tokenize=t["tokenize_ms"], T_prefill=t["prefill_ms"], T_decode_loop=t["decode_loop_ms"],
        T_select=t["select_ms"], T_pack=t["pack_ms"], T_switch=t["switch_ms"], T_capture_cold=capture,
        T_capture_warm=t["capture_warm_ms"], T_total_request=t["request_ms"], T_total_request_warm=t["request_ms"] - capture,
        table_build_ms=r.get("build_ms", 0.0), selector_ms=r.get("selector_ms"),
        attended_per_head=r.get("attended_per_head", r.get("attended_last_step_mean")),
        selfcheck=r.get("selfcheck"), calibration_excluded="one-time offline cost, see a0_calibration.json")


def controls_and_target(rows):
    by = {x["arm"]: x for x in rows if x.get("kind") == "arm" and "item_f1" in x and "error" not in x}
    out = dict(expect=CONTROL_EXPECT)
    d, p, rs = (by.get(a, {}).get("item_f1") for a in ("dense_FA3", "PinDec_k12", "PinDec_reselect_k12_G"))
    out.update(dense=d, pinned=p, reselect=rs)
    bad = (d is None or rs is None or p is None or d < 0.80 or rs < 0.80 or p > 0.30)
    out["CONTROLS_NOT_REPRODUCED"] = bool(bad)
    tgt = {}
    if d is not None and "dense_FA3" in by:
        for a in ("U1", "U2", "U3"):
            x = by.get(a)
            if not x:
                continue
            sp = by["dense_FA3"]["ms_per_token_warm"] / x["ms_per_token_warm"] if x["ms_per_token_warm"] else None
            tgt[a] = dict(item_f1=x["item_f1"], within_0p10_of_dense=(x["item_f1"] >= d - 0.10 and x["item_f1"] >= 0.78),
                          no_run_on=not x["hit_cap"], speedup_per_token_warm=sp,
                          speedup_per_token_charged=(by["dense_FA3"]["ms_per_token"] / x["ms_per_token"]),
                          faster_1p10=(sp is not None and sp >= 1.10))
            tgt[a]["A0_TARGET_MET"] = bool(tgt[a]["within_0p10_of_dense"] and tgt[a]["no_run_on"] and tgt[a]["faster_1p10"])
    out["u_arms"] = tgt
    out["note"] = "A0 is a tuning case; these numbers are never reported as a result (plan v2 section 5). Not a kill gate."
    return out


def save_followup(S, out, dense_q, sel_keep):
    torch = L.torch
    sd = os.path.join(out, "saved")
    os.makedirs(sd, exist_ok=True)
    torch.save({lid: q.half().cpu() for lid, q in dense_q.items()}, os.path.join(sd, "dense_decode_queries_fp16.pt"))
    for lid in SAVE_LAYERS:
        if lid not in S.G.st:
            continue
        st = S.G.st[lid]
        Kr = st.Kd[0, J.SINK:S.lo0].permute(1, 0, 2).contiguous()
        finite = bool(torch.isfinite(Kr.float()).all()) and float(Kr.float().abs().max()) < 6e4
        torch.save(dict(keys=(Kr.half() if finite else Kr).cpu(), dtype="fp16" if finite else "bf16", sink=J.SINK, lo0=S.lo0),
                   os.path.join(sd, f"remote_keys_L{lid}_fp16.pt"))
        del Kr
    print("[a0] saved queries and remote keys", flush=True)


def recall_after_u2(S, out, dense_q):
    torch = L.torch
    res = {}
    for lid in SAVE_LAYERS:
        if lid not in S.G.st or lid not in dense_q:
            continue
        st = S.G.st[lid]
        rec = J.recall_steps(st, dense_q[lid], S.lo0, nt=2)
        torch.save(rec, os.path.join(out, "saved", f"recall_L{lid}.pt"))
        res[str(lid)] = J.summarize_recall(rec)
    json.dump(res, open(os.path.join(out, "a0_recall_summary.json"), "w"), indent=1)
    print("[a0] recall " + json.dumps(res)[:400], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items-a0", required=True); ap.add_argument("--case", default="long_listmvn48_524288|26")
    ap.add_argument("--items-cal", required=True); ap.add_argument("--cases-cal", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--keys-dir", default=None)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--no-disk-check", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    keys_dir = a.keys_dir or os.path.join(a.out, "calkeys")
    L.MEMLOG.update(path=os.path.join(a.out, "a0_memory.jsonl"), card="A0", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "A0_holders.jsonl"), "a").close()
    print("[a0] " + U3_LCAP_NOTE, flush=True)
    mods = setup(); torch = mods["torch"]; L.torch = torch
    task, doc = a.case.split("|")
    json.dump([[task, int(doc)]], open(os.path.join(a.out, "cases_a0.json"), "w"))
    B = ph.Backend(mods, a.items_a0, os.path.join(a.out, "cases_a0.json"))
    for l in open(a.items_cal, encoding="utf-8"):
        if l.strip():
            x = json.loads(l)
            B.items[(x["task"], int(x["doc_id"]))] = x
    S = L.Session(B, a.max_new, once=True)
    J.install(L.MODS["ch"])
    tpath = os.path.join(a.out, "a0_tables.pt")
    B.cases_sel = json.load(open(a.cases_cal))
    cal_cases = B.case_list()
    if len(cal_cases) != 3:
        raise SystemExit(f"[a0] expected 3 calibration prompts, got {len(cal_cases)}")
    if os.path.isfile(tpath):
        tables = torch.load(tpath, map_location="cpu")["tables"]
        print("[a0] tables loaded from disk, calibration skipped", flush=True)
    else:
        tables = calibrate(S, B, cal_cases, a.out, keys_dir, tpath, a.max_new, a.no_disk_check)
    tabs = to_device(tables, "cuda")
    B.cases_sel = [[task, int(doc)]]
    case = B.case_list()[0]
    if case.get("case_id") is not None:
        print(f"[a0] A0 case {a.case} item case_id {case.get('case_id')}", flush=True)
    rp = os.path.join(a.out, "a0_rows.jsonl")
    rows = [json.loads(l) for l in open(rp, encoding="utf-8") if l.strip()] if os.path.isfile(rp) else []
    done = {x["arm"] for x in rows if x.get("kind") == "arm" and "error" not in x}
    for st in S.G.st.values():
        J.release(st)
    torch.cuda.empty_cache()
    S.prefill(case)
    print(f"[a0] A0 prefill n0={S.n0} lo0={S.lo0} prefill_ms={S.pre_ms:.0f}", flush=True)
    dense_tokens = next((x["token_ids"] for x in rows if x.get("arm") == "dense_FA3" and "token_ids" in x), None)
    sel_keep, dense_q = {}, None
    qpath = os.path.join(a.out, "saved", "dense_decode_queries_fp16.pt")
    if os.path.isfile(qpath):
        dense_q = {lid: q.float().cuda() for lid, q in torch.load(qpath, map_location="cpu").items()}
    for arm in a.arms:
        if arm in done:
            print(f"[a0] skip {arm} (row exists)", flush=True)
            continue
        try:
            t0 = time.time()
            if arm in ("dense_FA3", "PinDec_k12", "PinDec_reselect_k12_G"):
                r = L.run_arm(S, arm)
            else:
                if dense_tokens is None:
                    raise RuntimeError("dense_FA3 row missing: U arms are compared with it")
                r = run_u(S, arm, tabs, keep_sel=sel_keep if arm == "U1" else None)
            if r is None:
                row = dict(kind="arm", arm=arm, case_id=S.case_id, note="answer ended inside the warm-up", error=None)
            else:
                if arm == "dense_FA3":
                    dense_tokens = [int(x) for x in r["tokens"]]
                row = make_row(S, arm, r, dense_tokens)
                row["arm_seconds"] = time.time() - t0
            append_row(rp, row)
            rows.append(row)
            print(f"[a0] {arm}: F1 {row.get('item_f1')} ntok {row.get('ntok')} cap {row.get('hit_cap')} div {row.get('first_div_vs_dense')} "
                  f"ms/tok(warm) {row.get('ms_per_token_warm')} build {row.get('table_build_ms')}", flush=True)
            if arm == "dense_FA3":
                toks, _, dense_q = dense_logged(S, S.max_new)
                same = [int(x) for x in toks] == dense_tokens
                append_row(rp, dict(kind="dense_log_check", tokens_identical=same, n=len(toks)))
                print(f"[a0] dense_log pass tokens identical to dense_FA3: {same}", flush=True)
                save_followup(S, a.out, dense_q, sel_keep)
            if arm == "U2" and dense_q is not None:
                rec = recall_after_u2(S, a.out, dense_q)
                append_row(rp, dict(kind="recall", summary=rec))
        except Exception as e:
            row = dict(kind="arm", arm=arm, case_id=S.case_id, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3000:])
            append_row(rp, row)
            rows.append(row)
            print(f"[a0] {arm} FAILED {row['error']}", flush=True)
        try:
            L._after_arm_graphs(S, arm)
        except Exception:
            pass
    if sel_keep:
        torch.save(sel_keep, os.path.join(a.out, "saved", "pinned_sel_64blocks_L47_L51.pt"))
    summ = controls_and_target(rows)
    json.dump(summ, open(os.path.join(a.out, "a0_summary.json"), "w"), indent=1)
    print("[a0] SUMMARY " + json.dumps(summ), flush=True)
    if summ["CONTROLS_NOT_REPRODUCED"]:
        print("[a0] CONTROLS_NOT_REPRODUCED", flush=True)
    print("[a0] ZZFINISHEDZZ", flush=True)


if __name__ == "__main__":
    main()
