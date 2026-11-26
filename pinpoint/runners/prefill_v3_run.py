import argparse, gc, json, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pinpoint.decode import refresh_arms as REFRESH
from pinpoint.decode import quality_arms as QUALITY
from pinpoint.decode import fast_refresh_arms as FASTREF
from pinpoint.decode import fast_arms as FAST

ARMS = ("dense_FA3", "fast_big96_R16")
ALL = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")


def jl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=str) + "\n"); f.flush(); os.fsync(f.fileno())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items-a0", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--singles", default=",".join(ALL))
    ap.add_argument("--no-arms", action="store_true")
    ap.add_argument("--only", action="store_true", help="round-2 plan: v2 (ref + tokens), v3all vs v2 (+tokens), then one more timing repeat of each; no exact, no singles")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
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
    L.MEMLOG.update(path=os.path.join(a.out, "prefill_v2_memory.jsonl"), card="PREFILL_V2", records=[], case_index=-1, case_id="")
    open(L.MEMLOG["path"], "a").close(); open(os.path.join(a.out, "REFRESH_holders.jsonl"), "a").close()
    mods = A.setup(); torch = mods["torch"]; L.torch = torch
    task, doc = a.case.split("|")
    json.dump([[task, int(doc)]], open(os.path.join(a.out, "cases_prefill_v2.json"), "w"))
    B = ph.Backend(mods, a.items_a0, os.path.join(a.out, "cases_prefill_v2.json"))
    Sx = L.Session(B, a.max_new, once=True)
    REFRESH.install(L.MODS["ch"]); FAST.install(L.MODS["ch"])
    sep = set()
    if any(s["bound"] for s in specs):
        sep = QUALITY.build_sep_ids(lambda i: B.tok.decode([i]), len(B.tok))
    G = Sx.G
    cap = {}
    _orig_pi = G.prefill_into

    def _pi(b, ids):
        lg = _orig_pi(b, ids)
        cap["logits"] = lg.detach().float().clone()
        return lg
    G.prefill_into = _pi
    reg = FASTREF.Registry()
    B.cases_sel = [[task, int(doc)]]
    case = B.case_list()[0]
    if a.smoke:
        p = case["prompt"]; case = dict(case); case["prompt"] = p[:60000] + p[-20000:]
    cid = f"{task}|{doc}"
    rows = os.path.join(a.out, "prefill_v2_rows.jsonl")
    t_start = time.time()
    print(f"[prefill_v2] start case {cid} smoke {a.smoke} chunk {os.environ.get('ENGINE_PREFILL_CHUNK')}", flush=True)

    def set_mode(mode):
        PPF.enable(G, False); PREFILL_V2.enable(G, False)
        PREFILL_V3.enable(G, ())
        if mode == "exact":
            return
        PREFILL_V2.enable(G, True, mode="slice")
        if mode != "v2":
            PREFILL_V3.enable(G, mode)

    def prefill(mode):
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        set_mode(mode)
        Sx.prefill(case)
        torch.cuda.synchronize()
        return Sx.pre_ms

    def run_arms(tag):
        out = {}
        dense_tokens = None
        for arm in arms:
            kind, par = parsed[arm]
            t0 = time.time()
            if kind == "control":
                r = L.run_arm(Sx, arm)
            elif kind == "ref":
                r = FASTREF.run_refresh_variant(Sx, arm, par, "ref", reg)
            else:
                r = FAST.run_fast(Sx, arm, par, sep, reg)
            r.pop("_ids", None)
            if arm == "dense_FA3":
                dense_tokens = [int(x) for x in r["tokens"]]
            extra = dict(spec=dict(par), sep_count=len(sep), event_key=FAST.event_key(par)) if kind == "fast" else {}
            row = R1.make_row(A, L, Sx, arm, r, dense_tokens, extra)
            row.update(case_id=cid, tag=tag, arm_seconds=time.time() - t0, tokens=[int(x) for x in r["tokens"]])
            out[arm] = row
            jl(rows, {k: v for k, v in row.items() if k != "tokens"})
            print(f"[prefill_v2] arms {tag}/{arm}: ntok {row.get('ntok')} F1 {row.get('item_f1')}", flush=True)
            try:
                L._after_arm_graphs(Sx, arm)
            except Exception:
                pass
        return out

    def snapshot():
        n0 = Sx.n0
        return dict(logits=cap["logits"].clone(), first=int(Sx.first), n0=n0, qtail={l: st.qtail.clone() for l, st in G.st.items()},
                    K={l: st.Kd[0, :n0].cpu() for l, st in G.st.items()}, V={l: st.Vd[0, :n0].cpu() for l, st in G.st.items()},
                    conv={l: v.clone().cpu() for l, v in G.lin.conv.items()}, rec={l: v.clone().cpu() for l, v in G.lin.rec.items()})

    def md(x, ref):
        if x.shape != ref.shape:
            return float("inf"), False
        return float((x.float() - ref.float()).abs().max()), bool(torch.equal(x, ref))

    def rel_rms(x, r, step=1 << 16):
        num = torch.zeros((), dtype=torch.float64, device=x.device); den = torch.zeros((), dtype=torch.float64, device=x.device)
        for s in range(0, x.shape[0], step):
            xs, rs = x[s:s + step].float(), r[s:s + step].float()
            num += (xs - rs).pow(2).sum().double(); den += rs.pow(2).sum().double()
        return float((num / den.clamp_min(1e-30)).sqrt())

    def compare(ref, name):
        n0 = Sx.n0
        res = dict(vs=name)
        d, eq = md(cap["logits"], ref["logits"])
        res["logits"] = dict(max_abs_diff=d, identical=eq, first_equal=int(Sx.first) == ref["first"])
        kvd, kv_eq, qd_, q_eq, per = 0.0, True, 0.0, True, {}
        kvmax, relmax = 0.0, 0.0
        for l, st in G.st.items():
            rk = ref["K"][l].to(st.Kd.device); rv = ref["V"][l].to(st.Vd.device)
            dk, ek = md(st.Kd[0, :n0], rk)
            dv, ev = md(st.Vd[0, :n0], rv)
            dq, eq_ = md(st.qtail, ref["qtail"][l])
            rel = [rel_rms(x, r) for x, r in ((st.Kd[0, :n0], rk), (st.Vd[0, :n0], rv))]
            kvmax = max(kvmax, float(rk.abs().max()), float(rv.abs().max())); relmax = max(relmax, *rel)
            per[str(l)] = dict(K=dk, V=dv, qtail=dq, K_rel_rms=rel[0], V_rel_rms=rel[1])
            del rk, rv
            kvd = max(kvd, dk, dv); kv_eq &= ek and ev; qd_ = max(qd_, dq); q_eq &= eq_
        res.update(kv_max_abs_value_in_ref=kvmax, kv_max_rel_rms_diff=relmax, kv_max_abs_diff=kvd, kv_identical=kv_eq, qtail_max_abs_diff=qd_, qtail_identical=q_eq, kv_qtail_per_layer=per)
        gd, g_eq = 0.0, True
        for l, v in G.lin.rec.items():
            x, e = md(v.cpu(), ref["rec"][l]); gd = max(gd, x); g_eq &= e
        for l, v in G.lin.conv.items():
            x, e = md(v.cpu(), ref["conv"][l]); gd = max(gd, x); g_eq &= e
        res.update(gdn_state_max_abs_diff=gd, gdn_identical=g_eq)
        res["ALL_BIT_IDENTICAL"] = bool(eq and kv_eq and q_eq and g_eq)
        return res

    def tokens_vs(ar, ref_ar):
        return {arm: dict(tokens_equal=bool(ar[arm]["tokens"] == ref_ar[arm]["tokens"]), first_div=REFRESH.first_div(ar[arm]["tokens"], ref_ar[arm]["tokens"]),
                          ntok=len(ar[arm]["tokens"]), ntok_ref=len(ref_ar[arm]["tokens"])) for arm in arms}

    REF = {}
    TIMES = {}

    def measure(label, mode, vs=("exact", "v2"), keep=False, arms_on=True):
        try:
            t = prefill(mode)
            TIMES.setdefault(label, []).append(t)
            row = dict(kind="measure", label=label, mode=mode if isinstance(mode, str) else sorted(mode), prefill_ms=t, n0=Sx.n0, prefill_v3=PREFILL_V3.summary(),
                       v2=PREFILL_V2.summary(), mem_alloc_gb=torch.cuda.max_memory_allocated() / 1e9)
            print(f"[prefill_v2] {label}: prefill {t:.0f} ms  prefill_v3 counts {PREFILL_V3.summary()['counts']}", flush=True)
            if vs:
                row["identity"] = {}
                for r in vs:
                    if r in REF:
                        row["identity"][r] = compare(REF[r][0], r)
                        i = row["identity"][r]
                        print(f"[prefill_v2]   identity {label} vs {r}: ALL {i['ALL_BIT_IDENTICAL']} logits {i['logits']['max_abs_diff']:.4g} kv {i['kv_max_abs_diff']:.4g} (relrms {i.get('kv_max_rel_rms_diff', 0):.3g}, max|ref| {i.get('kv_max_abs_value_in_ref', 0):.4g}) qtail {i['qtail_max_abs_diff']:.4g} gdn {i['gdn_state_max_abs_diff']:.4g}", flush=True)
            snap = snapshot() if keep else None
            ident_v2 = (row.get("identity", {}).get("v2") or {}).get("ALL_BIT_IDENTICAL")
            ar = None
            if arms_on and not a.no_arms and not (ident_v2 and label not in ("v2", "exact")):
                if ident_v2 is None and False:
                    pass
                ar = run_arms(f"{label}_after_prefill")
                row["decode"] = {}
                for r in vs:
                    if r in REF and REF[r][1] is not None:
                        row["decode"][r] = tokens_vs(ar, REF[r][1])
                print(f"[prefill_v2]   decode {label}: {json.dumps(row.get('decode'))[:600]}", flush=True)
            if ident_v2 and label not in ("v2", "exact"):
                row["decode"] = "skipped: state and logits bit-identical to v2, so decode tokens are identical by construction"
            if keep:
                REF[label] = (snap, ar)
            jl(rows, row)
            return t
        except Exception as e:
            jl(rows, dict(kind="measure", label=label, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
            print(f"[prefill_v2] {label} FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}", flush=True)
            return None

    try:
        t = prefill(ALL)
        jl(rows, dict(kind="warmup", mode="v3all", prefill_ms=t, n0=Sx.n0, prefill_v3=PREFILL_V3.summary(), note="discarded cold-start prefill, all fusions on"))
        print(f"[prefill_v2] warm-up v3all prefill {t:.0f} ms (discarded) n0={Sx.n0} counts {PREFILL_V3.summary()['counts']}", flush=True)
    except Exception as e:
        jl(rows, dict(kind="warmup", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3500:]))
        print(f"[prefill_v2] warm-up FAILED {e}\n{traceback.format_exc()[-2500:]}", flush=True)
        prefill("v2")
    P = a.prefix
    if a.only:
        measure(P + "v2", "v2", vs=(), keep=True)
        measure(P + "v3all", ALL, vs=(P + "v2",))
        measure(P + "v2", "v2", vs=(), arms_on=False)
        measure(P + "v3all", ALL, vs=(), arms_on=False)
        mean = {k: sum(v) / len(v) for k, v in TIMES.items()}
        jl(rows, dict(kind="summary", times_ms=TIMES, mean_ms=mean, saving_s={k: (mean[P + "v2"] - v) / 1e3 for k, v in mean.items()}))
        print(f"[prefill_v2] SUMMARY mean ms {json.dumps(mean)}", flush=True)
        jl(rows, dict(kind="end", seconds=time.time() - t_start)); print("[prefill_v2] ZZFINISHEDZZ", flush=True)
        return
    measure("exact", "exact", vs=(), keep=True)
    measure("v2", "v2", vs=("exact",), keep=True)
    measure("v3all", ALL, vs=("exact", "v2"))
    for f in [x for x in a.singles.split(",") if x]:
        measure(f"single_{f}", (f,), vs=("v2",))
    measure("v2", "v2", vs=(), arms_on=False)
    measure("v3all", ALL, vs=(), arms_on=False)
    mean = {k: sum(v) / len(v) for k, v in TIMES.items()}
    jl(rows, dict(kind="summary", times_ms=TIMES, mean_ms=mean, v2_mean_ms=mean.get("v2"), v3all_mean_ms=mean.get("v3all"),
                  saving_s={k: (mean["v2"] - v) / 1e3 for k, v in mean.items() if "v2" in mean}))
    print(f"[prefill_v2] SUMMARY mean ms {json.dumps(mean)}", flush=True)
    jl(rows, dict(kind="end", seconds=time.time() - t_start))
    print("[prefill_v2] ZZFINISHEDZZ", flush=True)


if __name__ == "__main__":
    main()
