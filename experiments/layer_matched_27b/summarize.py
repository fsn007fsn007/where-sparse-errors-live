import argparse, glob, json, os, statistics as st
import numpy as np

SEED, NBOOT = 20261127, 10000
L2_MIN, KL_MIN = 0.01, 0.01
STEPS = {"e1": "C3_524K_YaRN", "e3y": "C2_262K_YaRN", "e3n": "C1_262K_noYaRN"}
CELLS = ["R", "K", "A", "RK", "RA", "KA", "RKA"]
RC = ["RC0", "RC1", "RC2"]
RR = [f"RR{i}" for i in range(1, 11)]
SITES = ["F1", "F16", "F64", "FD"]


def rd(p):
    out = []
    if os.path.isfile(p):
        for l in open(p, encoding="utf-8"):
            l = l.strip()
            if l:
                try:
                    out.append(json.loads(l))
                except Exception:
                    pass
    return out


def base_doc(cid):
    d = int(cid.split("|")[1])
    return d - 200000 if d >= 200000 else d


def boot(x, fn=np.median, seed=SEED):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (NBOOT, len(x)))
    bs = fn(x[idx], axis=1)
    return dict(n=len(x), stat=float(fn(x)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else None)


def fmt(b, d=3):
    if not b:
        return "n/a"
    return f"{b['stat']:+.{d}f} [{b['lo']:+.{d}f}, {b['hi']:+.{d}f}] (n={b['n']})"


def load(root):
    D = {c: {} for c in STEPS.values()}
    checks = dict(replay_bad=0, self_bad=[], rka_bad=[], tr_bad=[], nbad=[], rm_blocks=0, fd_unconfirmed=[], r_disagree=[], errors=[])
    meta = {}
    for step, cond in STEPS.items():
        for out in glob.glob(os.path.join(root, "host*", "out", step)):
            host = out.split(os.sep)[-3]
            for r in rd(os.path.join(out, "swap_trials.jsonl")):
                b = base_doc(r["case_id"]); d = D[cond].setdefault(b, dict(trials={}, acc=[], x=[], rows=[], host=host, cid=r["case_id"]))
                d["trials"].setdefault(r["set"], {})[r["arm"]] = r
            for r in rd(os.path.join(out, "swap_acc.jsonl")):
                b = base_doc(r["case_id"]); D[cond].setdefault(b, dict(trials={}, acc=[], x=[], rows=[], host=host, cid=r["case_id"]))["acc"].append(r)
            for r in rd(os.path.join(out, "swap_x.jsonl")):
                b = base_doc(r["case_id"]); D[cond].setdefault(b, dict(trials={}, acc=[], x=[], rows=[], host=host, cid=r["case_id"]))["x"].append(r)
            for r in rd(os.path.join(out, "swap_rows.jsonl")):
                b = base_doc(r["case_id"]); D[cond].setdefault(b, dict(trials={}, acc=[], x=[], rows=[], host=host, cid=r["case_id"]))["rows"].append(r)
                if r.get("tag") == "ERROR":
                    checks["errors"].append((cond, r["case_id"], r.get("stage"), r.get("error")))
                if r.get("tag") in ("SW_FD", "X") and r.get("n_replay_bad"):
                    checks["replay_bad"] += r["n_replay_bad"]
                if r.get("tag") == "R" and r.get("first_miss") is not None:
                    checks["r_disagree"].append((cond, r["case_id"], r["first_miss"]))
    for cond, dd in D.items():
        for b, d in dd.items():
            for site, arms in d["trials"].items():
                checks["rm_blocks"] += 1
                s0 = arms.get("S0")
                if "SELF" in arms and not arms["SELF"].get("same_as_S0"):
                    checks["self_bad"].append((cond, b, site))
                if "RKA" in arms and not (arms["RKA"].get("lp_equal_R") and arms["RKA"].get("hid_equal_R")):
                    checks["rka_bad"].append((cond, b, site))
                for t in ("TR_R", "TR_K"):
                    if t in arms and not arms[t].get("equals_cell_bits"):
                        checks["tr_bad"].append((cond, b, site, t))
                if any(a.get("n_bad") for a in arms.values()):
                    checks["nbad"].append((cond, b, site))
                if site == "FD" and s0 and not s0.get("flip"):
                    checks["fd_unconfirmed"].append((cond, b))
    return D, checks


def share(arms, arm, key):
    s0 = arms.get("S0"); a = arms.get(arm)
    if not s0 or not a:
        return None
    v0 = s0["l2_S0"] if key == "l2" else s0["kl_S0"]
    thr = L2_MIN if key == "l2" else KL_MIN
    if v0 < thr:
        return None
    va = a["l2"] if key == "l2" else a["kl_R"]
    return 1.0 - va / v0


def delta(arms, key, groups):
    sk = share(arms, "K", key)
    sg = [share(arms, g, key) for g in groups]
    if sk is None or any(v is None for v in sg):
        return None
    return float(np.mean(sg)) - sk


def verdict(b, nmin=8):
    if not b or b["n"] == 0:
        return "NOT TESTED"
    if b["n"] < nmin:
        return "INCONCLUSIVE (n<8)"
    if b["lo"] > 0:
        return "SUPPORTED"
    if b["hi"] < 0:
        return "NOT SUPPORTED"
    return "MIXED"


def contrasts(arms, key):
    s0 = arms.get("S0")
    if not s0:
        return None
    v0 = s0["l2_S0"] if key == "l2" else s0["kl_S0"]
    if v0 < (L2_MIN if key == "l2" else KL_MIN):
        return None
    y = {"": 1.0}
    for c in CELLS:
        if c not in arms:
            return None
        y[c] = (arms[c]["l2"] if key == "l2" else arms[c]["kl_R"]) / v0
    sgn = lambda cell, f: 1 if f in cell else -1
    cellkeys = [""] + CELLS
    out = {}
    for name, fs in (("R", "R"), ("K", "K"), ("A", "A"), ("RxK", "RK"), ("RxA", "RA"), ("KxA", "KA"), ("RxKxA", "RKA")):
        out[name] = float(np.mean([np.prod([sgn(c, f) for f in fs]) * y[c] for c in cellkeys]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.environ.get("PINPOINT_ROOT", "."), "layer_matched"))
    a = ap.parse_args()
    D, checks = load(a.root)
    L = []
    P = lambda s="": L.append(s)
    res = {}
    e1 = D["C3_524K_YaRN"]
    P("# LAYER_MATCHED tables (generated by summarize.py; rules = docs/protocols/layer_matched_and_context_extension_27b.md)\n")
    P(f"Prompts with any E1 data: {len(e1)}; E3 C2: {len(D['C2_262K_YaRN'])}; C1: {len(D['C1_262K_noYaRN'])}\n")
    P("## Primary contrast (E1, site F16 idx 143, L2): Delta = mean share(RC0..RC2) - share(K16)\n")
    vals = {}
    for b, d in sorted(e1.items()):
        arms = d["trials"].get("F16")
        vals[b] = delta(arms, "l2", RC) if arms else None
    good = [v for v in vals.values() if v is not None]
    bm = boot(good)
    res["primary"] = dict(boot=bm, verdict=verdict(bm), effect_size=(bm["mean"] / bm["sd"] if bm and bm["sd"] else None), n_valid=len(good), n_total=len(e1), per_prompt=vals)
    P(f"- median Delta {fmt(bm)}; mean {bm['mean']:+.3f}, SD {bm['sd']:.3f}, paired effect size {res['primary']['effect_size']:+.2f}" if bm and bm["sd"] else f"- {fmt(bm)}")
    P(f"- verdict: **{verdict(bm)}**; valid {len(good)} of {len(e1)} prompts; invalid/missing: {sorted(b for b, v in vals.items() if v is None)}\n")
    P("## Shares of the single arms and the contrast, per site (median [95% CI over prompts])\n")
    P("| site | measure | n valid | share R16 contig (mean RC) | share R16 random (mean RR) | share K16 | Delta contig-K | Delta random-K | share R | share A | R16c verdict |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    sec = {}
    for site in SITES:
        for key in ("l2", "kl"):
            rows = []
            for b, d in sorted(e1.items()):
                arms = d["trials"].get(site)
                if not arms:
                    continue
                sk = share(arms, "K", key)
                if sk is None:
                    continue
                rc = [share(arms, g, key) for g in RC]; rr = [share(arms, g, key) for g in RR]
                rc = None if any(v is None for v in rc) else float(np.mean(rc))
                rr = None if any(v is None for v in rr) else float(np.mean(rr))
                rows.append(dict(b=b, rc=rc, rr=rr, k=sk, r=share(arms, "R", key), a=share(arms, "A", key)))
            col = lambda f: boot([r[f] for r in rows if r[f] is not None])
            dc = boot([r["rc"] - r["k"] for r in rows if r["rc"] is not None]); dr = boot([r["rr"] - r["k"] for r in rows if r["rr"] is not None])
            sec[f"{site}_{key}"] = dict(n=len(rows), rc=col("rc"), rr=col("rr"), k=col("k"), dc=dc, dr=dr, r=col("r"), a=col("a"), per=rows)
            P(f"| {site} | {key} | {len(rows)} | {fmt(col('rc'),2)} | {fmt(col('rr'),2)} | {fmt(col('k'),2)} | {fmt(dc,2)} | {fmt(dr,2)} | {fmt(col('r'),2)} | {fmt(col('a'),2)} | {verdict(dc)} |")
    res["sites"] = {k: {kk: vv for kk, vv in v.items() if kk != "per"} for k, v in sec.items()}
    P("\n### Per-subset medians (L2, site F16): share of each random subset and contiguous group\n")
    P("| group | median share | n |"); P("|---|---|---|")
    for g in RC + RR + ["K"]:
        xs = [share(d["trials"]["F16"], g, "l2") for d in e1.values() if "F16" in d["trials"]]
        b = boot([x for x in xs if x is not None]); P(f"| {g} | {fmt(b,2)} | {b['n'] if b else 0} |")
    P("\n## First divergence vs pre-fixed sites (paired, L2): Delta_FD - Delta_site\n")
    for site in ("F1", "F16", "F64"):
        diffs = []
        for b, d in e1.items():
            if "FD" in d["trials"] and site in d["trials"]:
                x, y = delta(d["trials"]["FD"], "l2", RC), delta(d["trials"][site], "l2", RC)
                if x is not None and y is not None:
                    diffs.append(x - y)
        bb = boot(diffs)
        strong = bool(bb and (bb["lo"] > 0 or bb["hi"] < 0) and abs(bb["stat"]) >= 0.20)
        res[f"fd_vs_{site}"] = dict(boot=bb, strong=strong)
        P(f"- FD minus {site}: median diff {fmt(bb,2)} -> {'DIFFERS STRONGLY (CI excludes 0 and |median| >= 0.20)' if strong else 'not strongly different'}")
    P("\n## Factorial effects on y = cell / S0 (2^3, standard coding; median [95% CI over prompts])\n")
    P("| site | measure | n | R | K | A | RxK | RxA | KxA | RxKxA |"); P("|---|---|---|---|---|---|---|---|---|---|")
    for site in SITES:
        for key in ("l2", "kl"):
            cs = [contrasts(d["trials"][site], key) for d in e1.values() if site in d["trials"]]
            cs = [c for c in cs if c]
            P(f"| {site} | {key} | {len(cs)} | " + " | ".join(fmt(boot([c[n] for c in cs]), 2) for n in ("R", "K", "A", "RxK", "RxA", "KxA", "RxKxA")) + " |")
    P("\n## Transplants (y = value / S0) and repair cells\n")
    P("| site | measure | n | TR_R (sparse R into dense) | TR_K (sparse K into dense) | P(TR_R > TR_K) |"); P("|---|---|---|---|---|---|")
    for site in SITES:
        for key in ("l2", "kl"):
            xs, ys = [], []
            for d in e1.values():
                arms = d["trials"].get(site)
                if arms and "TR_R" in arms and "S0" in arms:
                    v0 = arms["S0"]["l2_S0"] if key == "l2" else arms["S0"]["kl_S0"]
                    if v0 >= (L2_MIN if key == "l2" else KL_MIN):
                        g = (lambda r: r["l2"]) if key == "l2" else (lambda r: r["kl_R"])
                        xs.append(g(arms["TR_R"]) / v0); ys.append(g(arms["TR_K"]) / v0)
            frac = (sum(1 for x, y in zip(xs, ys) if x > y) / len(xs)) if xs else None
            P(f"| {site} | {key} | {len(xs)} | {fmt(boot(xs),2)} | {fmt(boot(ys),2)} | {('%.2f' % frac) if frac is not None else 'n/a'} |")
    P("\n## Window pass (64 pinned steps 64..127, dense afterwards): L2 / KL after the window (rel = idx - 127), median [CI]\n")
    P("| condition | rel | n | L2 | KL |"); P("|---|---|---|---|---|")
    for cond in STEPS.values():
        for rel in (1, 16, 64, 128):
            l2s, kls = [], []
            for d in D[cond].values():
                m = [r for r in d["acc"] if r.get("rel") == rel]
                if m:
                    l2s.append(m[0]["l2"]); kls.append(m[0]["kl"])
            P(f"| {cond} | +{rel} | {len(l2s)} | {fmt(boot(l2s),3)} | {fmt(boot(kls),3)} |")
    P("\nFlips in rel 1..128 and during the window (median over prompts):\n")
    for cond in STEPS.values():
        fa = [sum(1 for r in d["acc"] if 1 <= r.get("rel", 0) <= 128 and r["flip"]) for d in D[cond].values() if d["acc"]]
        fw = [sum(1 for r in d["acc"] if r.get("rel", 1) <= 0 and r["idx"] > 63 and r["flip"]) for d in D[cond].values() if d["acc"]]
        P(f"- {cond}: flips after window median {st.median(fa) if fa else 'n/a'} (n={len(fa)}), during window median {st.median(fw) if fw else 'n/a'}")
    P("\n## E3 (16 paired prompts): contrasts, paired by prompt\n")
    def outc(cond, name):
        o = {}
        for b, d in D[cond].items():
            acc = d["acc"]
            if name == "l2_p16":
                m = [r["l2"] for r in acc if r.get("rel") == 16]
            elif name == "l2_p128":
                m = [r["l2"] for r in acc if r.get("rel") == 128]
            elif name == "kl_win":
                m = [np.mean([r["kl"] for r in acc if r["idx"] > 63 and r.get("rel", 1) <= 0])] if any(r["idx"] > 63 and r.get("rel", 1) <= 0 for r in acc) else []
            elif name == "l2_win":
                m = [np.mean([r["l2"] for r in acc if r["idx"] > 63 and r.get("rel", 1) <= 0])] if any(r["idx"] > 63 and r.get("rel", 1) <= 0 for r in acc) else []
            elif name == "flips":
                m = [sum(1 for r in acc if 1 <= r.get("rel", 0) <= 128 and r["flip"])] if acc else []
            elif name.startswith("fd_"):
                arms = d["trials"].get("FD")
                m = [share(arms, name[3:], "l2")] if arms and share(arms, name[3:], "l2") is not None else []
            else:
                m = []
            if m:
                o[b] = float(m[0])
        return o
    e3res = {}
    P("| outcome | contrast | n pairs | mean diff [CI] | median diff [CI] | mean of baseline | reading |"); P("|---|---|---|---|---|---|---|")
    for name in ("l2_p16", "kl_win", "l2_win", "flips", "l2_p128", "fd_R", "fd_K", "fd_A"):
        for cname, ca, cb in (("YaRN effect C2-C1", "C2_262K_YaRN", "C1_262K_noYaRN"), ("length effect C3-C2", "C3_524K_YaRN", "C2_262K_YaRN")):
            oa, ob = outc(ca, name), outc(cb, name)
            common = sorted(set(oa) & set(ob) & set(range(14001, 14017)))
            diffs = [oa[b] - ob[b] for b in common]
            bmean, bmed = boot(diffs, np.mean), boot(diffs, np.median)
            base = float(np.mean([ob[b] for b in common])) if common else None
            large = bool(bmean and (bmean["lo"] > 0 or bmean["hi"] < 0) and base and abs(bmean["stat"]) >= 0.5 * abs(base))
            e3res[f"{name}|{cname}"] = dict(mean=bmean, median=bmed, base=base, large=large)
            P(f"| {name} | {cname} | {len(common)} | {fmt(bmean,3)} | {fmt(bmed,3)} | {('%.3f' % base) if base is not None else 'n/a'} | {'LARGE' if large else 'small / not distinguishable'} |")
    res["e3"] = e3res
    P("\nE3 per-condition medians (C1 / C2 / C3 on the 16 prompts):\n")
    P("| outcome | C1 262K noYaRN | C2 262K YaRN | C3 524K YaRN |"); P("|---|---|---|---|")
    for name in ("l2_p16", "kl_win", "l2_win", "flips", "fd_R", "fd_K", "fd_A"):
        cells = []
        for cond in ("C1_262K_noYaRN", "C2_262K_YaRN", "C3_524K_YaRN"):
            o = outc(cond, name); o = [v for b, v in o.items() if 14001 <= b <= 14016]
            cells.append(fmt(boot(o), 3))
        P(f"| {name} | " + " | ".join(cells) + " |")
    P("\nF1 and first divergence (descriptive), median over prompts:\n")
    P("| condition | n | dense F1 | sparse F1 | sparse-dense | median f1 (first divergence) | prompts without divergence |"); P("|---|---|---|---|---|---|---|")
    for cond in STEPS.values():
        fd, fs, f1s, nodiv, n = [], [], [], 0, 0
        for b, d in D[cond].items():
            if not (14001 <= b <= 14016):
                continue
            t = [r for r in d["rows"] if r.get("tag") == "DENSE_T"]; f = [r for r in d["rows"] if r.get("tag") == "FREE"]
            if t and f:
                n += 1; fd.append(t[0]["item_f1"]); fs.append(f[0]["item_f1"])
                if f[0]["f1_index"] is None:
                    nodiv += 1
                else:
                    f1s.append(f[0]["f1_index"])
        P(f"| {cond} | {n} | {st.median(fd) if fd else 'n/a'} | {st.median(fs) if fs else 'n/a'} | {(st.median(fs) - st.median(fd)) if fd else 'n/a'} | {st.median(f1s) if f1s else 'n/a'} | {nodiv} |")
    P("\n## Checks and failures\n")
    for k, v in checks.items():
        P(f"- {k}: {v if not isinstance(v, list) else (len(v), v[:12])}")
    json.dump(res, open(os.path.join(a.root, "summarize.json"), "w"), indent=1, default=float)
    open(os.path.join(a.root, "layer_matched_tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
