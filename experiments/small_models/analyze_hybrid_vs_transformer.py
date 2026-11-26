import argparse, glob, json, os
import numpy as np

INJ, WIN = 32, 512
EPS = 1e-12


def med_rng(xs):
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)], dtype=float)
    if xs.size == 0:
        return None
    return [float(np.median(xs)), float(xs.min()), float(xs.max())]


def fmt(v, p=3):
    if v is None:
        return "n/a"
    m, lo, hi = v
    f = lambda x: (f"{x:.{p}g}")
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


def readouts(w, wf):
    t_pk = int(np.argmax(w)); pk = float(w[t_pk])
    amp = pk / max(float(w[0]), EPS)
    hl = WIN
    for t in range(t_pk + 1, WIN):
        if w[t] <= pk / 2:
            hl = t; break
    auc = float(w.sum() - wf.sum())
    fl = float(wf.mean())
    rec = WIN
    ok = (w <= 2 * fl)
    run = 0
    for t in range(WIN):
        run = run + 1 if ok[t] else 0
        if run >= 32:
            rec = t - 31; break
    tail = float(w[-32:].mean() / max(pk, EPS))
    return dict(e0=float(w[0]), peak=pk, t_peak=t_pk, amp=amp, half_life=hl, auc_net=auc, recovery=rec, tail_ratio=tail, floor_mean=fl)


def load(dirpath):
    items = {}
    for jf in sorted(glob.glob(os.path.join(dirpath, "out", "*.json"))):
        if os.path.basename(jf).startswith("_"):
            continue
        meta = json.load(open(jf))
        z = np.load(jf[:-5] + ".npz", allow_pickle=False)
        names = [str(x) for x in z["names"]]
        items[meta["case_id"]] = dict(meta=meta, names=names, e=z["e"], kl=z["kl"], flip=z["flip"])
    return items


def per_item(it):
    names = it["names"]; idx = {n: i for i, n in enumerate(names)}
    e = it["e"][:, INJ:].astype(np.float64); kl = it["kl"][:, INJ:].astype(np.float64); fl = it["flip"][:, INJ:]
    wf = e[idx["floor"]]
    out = {}
    for n in names:
        if n in ("clean", "control"):
            continue
        r = readouts(e[idx[n]], wf)
        a_ = it["meta"]["arms"][n]
        te = (a_.get("p2_k", 1) - 1) if a_.get("p2_k") else 0
        w = e[idx[n]]; e_end = float(w[te]); fm = float(wf.mean())
        r["t_end"] = te; r["e_end"] = e_end
        r["post_max_over_end"] = float(w[te + 1:te + 65].max() / max(e_end, EPS)) if te + 1 < WIN else None
        r["persist16"] = float(w[min(te + 16, WIN - 1)] / max(e_end, EPS))
        r["persist64"] = float(w[min(te + 64, WIN - 1)] / max(e_end, EPS))
        r["persist_end"] = float(w[-32:].mean() / max(e_end, EPS))
        r["end_over_floor"] = float(w[-32:].mean() / max(fm, EPS))
        r["kl_mean"] = float(kl[idx[n]].mean()); r["flip_rate"] = float(fl[idx[n]].mean())
        r["kl_floor"] = float(kl[idx["floor"]].mean()); r["flip_floor"] = float(fl[idx["floor"]].mean())
        out[n] = r
    meta = it["meta"]
    mid = [a for a in meta["arms"] if a.startswith("P1_d50_")][0].split("_L")[1].split("_")[0]
    base_name = {"P1mid": f"P1_d50_L{mid}_r0.1", "P2k16": "P2_k16"}
    for n in names:
        if not n.startswith("SW_"):
            continue
        a = meta["arms"][n]; ssw = a["swap_step"]; b = base_name[a["base"]]
        t0 = ssw - INJ
        F = wf[t0:].sum(); A = e[idx[b]][t0:].sum(); X = e[idx[n]][t0:].sum()
        share = 1.0 - X / A if A > EPS else None
        share_above_floor = float(np.clip((A - X) / (A - F), 0.0, 1.0)) if (A - F) > EPS else None
        klA = float(it["kl"][idx[b], ssw]); klX = float(it["kl"][idx[n], ssw])
        klshare = 1.0 - klX / klA if klA > 1e-9 else None
        out[n].update(swap_step=ssw, kind=a["swap_kind"], base=a["base"], delay=a["delay"], share=share, share_above_floor=share_above_floor, kl_share_next=klshare,
                      post_max_e=float(e[idx[n]][t0:].max()), post_auc_raw=float(X), A_post_auc_raw=float(A), A_post_floor_auc=float(F))
    return out


def aggregate(items):
    keys = None
    per = {cid: per_item(it) for cid, it in items.items()}
    agg = {}
    for cid, r in per.items():
        for n, v in r.items():
            for k, x in v.items():
                if isinstance(x, (int, float)) or x is None:
                    agg.setdefault(n, {}).setdefault(k, []).append(x)
    return per, {n: {k: med_rng(xs) for k, xs in d.items()} for n, d in agg.items()}


def verdict_state(amp_med, hl_med, tail_med, peak_med, floor_med):
    if peak_med is None or peak_med < 2 * floor_med:
        return "UNDETERMINED (peak < 2x floor)"
    if amp_med >= 1.5:
        return "AMPLIFIES"
    if hl_med < WIN and tail_med < 0.5:
        return "DAMPS"
    return "HOLDS"


def verdict_post(post_max, persist64, e_end, floor_mean):
    if e_end is None or e_end < 2 * floor_mean:
        return "UNDETERMINED (e at end < 2x floor)"
    if post_max is not None and post_max >= 1.5:
        return "AMPLIFIES"
    if persist64 >= 0.5:
        return "HOLDS"
    return "DAMPS"


def group(agg, prefix, key):
    xs = [v[key][0] for n, v in agg.items() if n.startswith(prefix) and v.get(key)]
    return float(np.median(xs)) if xs else None


def md_tables(model, ctx, agg, per, items):
    L = [f"#### {model} / ctx {ctx} ({len(items)} prompts)", ""]
    cs = {}
    L.append("| arm | peak amp | half-life | AUC-floor (sum e) | recovery | tail/peak | e at inj | e at end | post-window max/end | e(end+64)/e(end) | last-32 mean / floor | KL mean | flip rate |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, v in agg.items():
        if n.startswith("SW_") or n == "floor":
            continue
        L.append(f"| {n} | {fmt(v['amp'])} | {fmt(v['half_life'],4)} | {fmt(v['auc_net'])} | {fmt(v['recovery'],4)} | {fmt(v['tail_ratio'])} | {fmt(v['e0'])} | {fmt(v['e_end'])} | {fmt(v.get('post_max_over_end'))} | {fmt(v['persist64'])} | {fmt(v['end_over_floor'])} | {fmt(v['kl_mean'])} | {fmt(v['flip_rate'])} |")
    sw = [n for n in agg if n.startswith("SW_")]
    if sw:
        L += ["", "Swap shares (1 - AUC_arm/AUC_A on the post-swap window, raw; and the clipped fraction of the above-floor error removed) and next-token KL share:", "",
              "| arm | share (raw AUC) | share above floor | KL share at swap step | max e after swap |", "|---|---|---|---|---|"]
        for n in sw:
            v = agg[n]
            L.append(f"| {n} | {fmt(v.get('share'))} | {fmt(v.get('share_above_floor'))} | {fmt(v.get('kl_share_next'))} | {fmt(v.get('post_max_e'))} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", action="append", required=True, help="kind=dir (dir contains out/)")
    ap.add_argument("--out", required=True); ap.add_argument("--md", default="")
    a = ap.parse_args()
    result = {}; md = []
    for spec in a.host:
        kind, d = spec.split("=", 1)
        items = load(d)
        for ctx in (4096, 16384):
            sub = {c: v for c, v in items.items() if v["meta"]["ctx"] == ctx}
            if not sub:
                continue
            per, agg = aggregate(sub)
            ck = dict(
                n=len(sub), control_max_e=max(float(v["meta"]["ctrl_dev"]) for v in sub.values()),
                pre_inj_max_e=max(float(v["meta"]["pre_inj_max_e"]) for v in sub.values()),
                clean_next_mismatch_total=int(sum(v["meta"]["clean_next_mismatch"] for v in sub.values())),
                natural_len=med_rng([v["meta"]["natural_len"] if v["meta"]["natural_len"] is not None else NSTEPS_FALLBACK for v in sub.values()]),
                prompt_tokens=med_rng([v["meta"]["prompt_tokens"] for v in sub.values()]),
                realised_rel=med_rng([x for v in sub.values() for x in v["meta"]["realized"].values()]),
                inv_check=[v["meta"]["inv_check"] for v in list(sub.values())[:1]])
            result[f"{kind}_{ctx}"] = dict(checks=ck, agg=agg)
            md.append(md_tables(kind, ctx, agg, per, sub))
            if kind == "trf":
                post = [v["post_max_e"] for n, v in agg.items() if n.startswith("SW_") and "post_max_e" in v]
                result[f"{kind}_{ctx}"]["trf_C_positive_control_max_post_e"] = max((p[2] for p in post), default=None)
            else:
                post = [v["post_max_e"] for n, v in agg.items() if n.startswith("SW_") and "_D_" in n and "post_max_e" in v]
                result[f"{kind}_{ctx}"]["hybrid_D_positive_control_max_post_e"] = max((p[2] for p in post), default=None)
            fl_med = float(np.median([per_[n]["floor_mean"] for per_ in per.values() for n in per_ if n.startswith("P1_")]))
            for fam in ("P1_", "P2_"):
                names = [n for n in agg if n.startswith(fam)]
                for n in names:
                    v = agg[n]
                    agg[n]["verdict"] = verdict_state(v["amp"][0], v["half_life"][0], v["tail_ratio"][0], v["peak"][0], fl_med)
                    pm = v["post_max_over_end"][0] if v.get("post_max_over_end") else None
                    agg[n]["verdict_post"] = verdict_post(pm, v["persist64"][0], v["e_end"][0], fl_med)
                result[f"{kind}_{ctx}"][f"verdict_{fam}"] = {n: agg[n]["verdict"] for n in names}
                result[f"{kind}_{ctx}"][f"verdict_post_{fam}"] = {n: agg[n]["verdict_post"] for n in names}
            if kind == "hybrid":
                sh = {}
                for base in ("P1mid", "P2k16"):
                    for kd in ("B", "C", "D", "RANDOM"):
                        for dly in (1, 16, 64):
                            v = agg.get(f"SW_{base}_{kd}_d{dly}")
                            sh[f"{base}_{kd}_d{dly}"] = v["share"][0] if v and v.get("share") else None
                result[f"{kind}_{ctx}"]["swap_share_medians"] = sh
            else:
                sh = {}
                for base in ("P1mid", "P2k16"):
                    for dly in (1, 16, 64):
                        v = agg.get(f"SW_{base}_C_d{dly}")
                        sh[f"{base}_C_d{dly}"] = v["share"][0] if v and v.get("share") else None
                result[f"{kind}_{ctx}"]["swap_share_medians"] = sh
    json.dump(result, open(a.out, "w"), indent=1)
    if a.md:
        open(a.md, "w", encoding="utf-8").write("\n".join(md))
    print("wrote", a.out)


NSTEPS_FALLBACK = 544

if __name__ == "__main__":
    main()
