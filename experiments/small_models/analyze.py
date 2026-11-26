import argparse, glob, json, os
import numpy as np

INJ, T_END, HOR = 32, 47, 64
DELAYS = (1, 16, 64)


def load(dirs):
    items = []
    for d in dirs:
        for jf in sorted(glob.glob(os.path.join(d, "*.json"))):
            if os.path.basename(jf).startswith("_"):
                continue
            meta = json.load(open(jf))
            z = np.load(jf[:-5] + ".npz")
            names = [str(x) for x in z["names"]]
            it = dict(meta=meta, names={n: i for i, n in enumerate(names)}, e=z["e"], kl=z["kl"], flip=z["flip"],
                      snaps={int(k.split("_")[0][4:]): {} for k in z.files if k.startswith("snap")})
            for k in z.files:
                if k.startswith("snap"):
                    d_, f_ = k[4:].split("_", 1)
                    it["snaps"][int(d_)][f_] = z[k]
            items.append(it)
    return items


def row(it, n, key="e"):
    return it[key][it["names"][n]]


def has(it, n):
    return n in it["names"]


def Y(it, n, ss, key="e"):
    return float(row(it, n, key)[ss:ss + HOR].mean())


def med(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    return (float(np.median(x)), float(x.min()), float(x.max()), len(x)) if len(x) else (float("nan"),) * 3 + (0,)


def fmt(m):
    return "n/a" if m[3] == 0 else f"{m[0]:.3g} [{m[1]:.3g}, {m[2]:.3g}]"


def scen(it, sc):
    if sc.startswith("F") and sc != "FD":
        d = int(sc[1:]); ss = T_END + d + 1
        return ss, dict(PINPOINT="P2_k16", RC=f"{sc}_RC_d", KC=f"{sc}_KC_d", PPs=f"{sc}_PINPOINT_s", RCs=f"{sc}_RC_s", KCs=f"{sc}_KC_s", CCs=f"{sc}_CC_s",
                        D=f"{sc}_D", RANDOM=f"{sc}_RANDOM", TRR=f"{sc}_TR_Ronly", TRK=f"{sc}_TR_Konly")
    ft = it["meta"]["fd_trig"]
    if ft < 0:
        return None
    return ft + 1, dict(PINPOINT="FD_PINPOINT_d", RC="FD_RC_d", KC="FD_KC_d", PPs="FD_PINPOINT_s", RCs="FD_RC_s", KCs="FD_KC_s", CCs="FD_CC_s", D="FD_D", RANDOM="FD_RANDOM",
                        TRR="FD_TR_Ronly", TRK="FD_TR_Konly")


def h4(items, sc):
    rows = []
    for it in items:
        s = scen(it, sc)
        if s is None:
            continue
        ss, nm = s
        if not all(has(it, v) for v in (nm["PINPOINT"], nm["RC"], nm["KC"], nm["TRR"], nm["TRK"])):
            continue
        phi = Y(it, "floor", ss); ypp = Y(it, nm["PINPOINT"], ss)
        valid = ypp >= 2 * phi
        rows.append(dict(case=it["meta"]["case_id"], ss=ss, valid=valid, floor=phi, Ypp=ypp, Yrc=Y(it, nm["RC"], ss), Ykc=Y(it, nm["KC"], ss),
                         Ytrr=Y(it, nm["TRR"], ss), Ytrk=Y(it, nm["TRK"], ss),
                         tr_eq=max(float(np.abs(row(it, nm["TRR"])[ss:] - row(it, nm["KC"])[ss:]).max()), float(np.abs(row(it, nm["TRK"])[ss:] - row(it, nm["RC"])[ss:]).max())),
                         Dmax=float(row(it, nm["D"])[ss:].max()) if has(it, nm["D"]) else float("nan")))
    v = [r for r in rows if r["valid"]]
    out = dict(scenario=sc, n_items=len(rows), n_valid=len(v))
    if len(v) < 8:
        out["verdict"] = "UNDETERMINED"; out["rows"] = rows; return out
    repR = np.array([(r["Ypp"] - r["Yrc"]) / r["Ypp"] for r in v]); repK = np.array([(r["Ypp"] - r["Ykc"]) / r["Ypp"] for r in v])
    trR = np.array([r["Ytrr"] / r["Ypp"] for r in v]); trK = np.array([r["Ytrk"] / r["Ypp"] for r in v])
    dr, dt = repR - repK, trR - trK
    frac_r, frac_t = float((dr > 0).mean()), float((dt > 0).mean())
    if np.median(dr) >= .10 and np.median(dt) >= .10 and frac_r >= .75 and frac_t >= .75:
        vd = "SUPPORTED"
    elif np.median(dr) <= -.10 and np.median(dt) <= -.10 and (1 - frac_r) >= .75 and (1 - frac_t) >= .75:
        vd = "NOT SUPPORTED"
    else:
        vd = "MIXED"
    add = np.array([(r["Ypp"] - r["Yrc"] - r["Ykc"]) / r["Ypp"] for r in v])
    out.update(verdict=vd, rep_R=med(repR), rep_K=med(repK), tr_R=med(trR), tr_K=med(trK), diff_rep=med(dr), diff_tr=med(dt), frac_pos_rep=frac_r, frac_pos_tr=frac_t,
               additivity_gap=med(add), floor=med([r["floor"] for r in v]), Ypp=med([r["Ypp"] for r in v]), max_transplant_vs_repair_dev=max(r["tr_eq"] for r in rows),
               max_D_after_swap=max(r["Dmax"] for r in rows if np.isfinite(r["Dmax"])) if any(np.isfinite(r["Dmax"]) for r in rows) else None)
    return out


def contrasts(items, sc, key="e"):
    res = []
    for it in items:
        s = scen(it, sc)
        if s is None:
            continue
        ss, nm = s
        if not all(has(it, nm[k]) for k in ("PINPOINT", "RC", "KC", "PPs", "RCs", "KCs", "CCs")):
            continue
        if Y(it, nm["PINPOINT"], ss) < 2 * Y(it, "floor", ss):
            continue
        c = {(1, 1, -1): Y(it, nm["PINPOINT"], ss, key), (-1, 1, -1): Y(it, nm["RC"], ss, key), (1, -1, -1): Y(it, nm["KC"], ss, key), (-1, -1, -1): 0.0,
             (1, 1, 1): Y(it, nm["PPs"], ss, key), (-1, 1, 1): Y(it, nm["RCs"], ss, key), (1, -1, 1): Y(it, nm["KCs"], ss, key), (-1, -1, 1): Y(it, nm["CCs"], ss, key)}
        eff = {}
        for lab, f in (("R", lambda r, k, a: r), ("K", lambda r, k, a: k), ("A", lambda r, k, a: a), ("RxK", lambda r, k, a: r * k), ("RxA", lambda r, k, a: r * a),
                       ("KxA", lambda r, k, a: k * a), ("RxKxA", lambda r, k, a: r * k * a)):
            eff[lab] = sum(f(*cell) * y for cell, y in c.items()) / 4.0
        eff["total_PPd"] = c[(1, 1, -1)]
        res.append(eff)
    return {k: med([r[k] for r in res]) for k in (res[0] if res else [])}, len(res)


def size_matched(items, sc):
    rows = []
    for it in items:
        s = scen(it, sc if sc != "F16" else "F16")
        if s is None:
            continue
        ss, nm = s
        pre = "G16_" if sc == "F16" else "FDG_"
        gn = [n for n in it["names"] if n.startswith(pre)]
        if not gn or not has(it, nm["KC"]):
            continue
        ypp = Y(it, nm["PINPOINT"], ss)
        if ypp < 2 * Y(it, "floor", ss):
            continue
        rows.append(dict(repK=(ypp - Y(it, nm["KC"], ss)) / ypp, **{n[len(pre):]: (ypp - Y(it, n, ss)) / ypp for n in gn}))
    out = dict(scenario=sc, n_valid=len(rows))
    if len(rows) < 8:
        out["verdict"] = "UNDETERMINED"; return out
    keys = [k for k in rows[0] if k != "repK"]
    out["per_group"] = {k: med([r[k] for r in rows]) for k in keys}
    out["rep_K_all_attention_KV"] = med([r["repK"] for r in rows])
    rk = np.median([r["repK"] for r in rows])
    cont = np.median([r[k] for r in rows for k in keys if k.startswith("c")]); rand_v = np.median([r[k] for r in rows for k in keys if k.startswith("r")])
    out["median_contiguous"], out["median_random"] = float(cont), float(rand_v)
    out["verdict"] = "SUPPORTED" if (cont >= rk + .05 and rand_v >= rk + .05) else "NOT SUPPORTED" if (cont <= rk - .05 and rand_v <= rk - .05) else "MIXED"
    return out


def window(items):
    out = {}
    for k in (1, 16, 64):
        rows = []
        for it in items:
            n = f"P2_k{k}"
            e = row(it, n); fl = row(it, "floor")
            end = INJ + k - 1
            fm = float(fl[INJ:].mean())
            e_end = float(e[end])
            rows.append(dict(e_inj=float(e[INJ]), e_end=e_end, peak=float(e[INJ:end + 1].max() / e[INJ]), postmax=float(e[end + 1:end + 65].max() / e_end),
                             tail=float(e[end + 64] / e_end), last32=float(e[-32:].mean() / fm), flip=float(row(it, n, "flip")[INJ:].mean()), floor=fm, above=e_end >= 2 * fm))
        m = {key: med([r[key] for r in rows]) for key in ("e_inj", "e_end", "peak", "postmax", "tail", "last32", "flip", "floor")}
        if m["e_end"][0] < 2 * m["floor"][0]:
            vd = "UNDETERMINED"
        elif m["postmax"][0] >= 1.5:
            vd = "AMPLIFIES"
        elif m["tail"][0] <= 0.5:
            vd = "DAMPS"
        else:
            vd = "HOLDS"
        out[f"k{k}"] = dict(m, after_window_verdict=vd, n=len(rows))
    return out


def h7(items, kind):
    a, b, c, d_ = {}, {}, {}, {}
    prom = []
    for it in items:
        sn = it["snaps"]
        if set(sn) != {0, 1, 16, 64}:
            continue
        r = {}
        for d in (16, 64):
            s = sn[d]
            ok = float((s["dnorm"] ** 2).sum()) >= 4 * float((s["fnorm"] ** 2).sum())
            m = s["dnorm"] > 2 * s["fnorm"]
            corr = float(np.corrcoef(np.log(s["hnorm"][m] + 1e-30), np.log(s["dnorm"][m] + 1e-30))[0, 1]) if m.sum() > 5 else float("nan")
            r[d] = dict(valid=ok, rho=float((s["hnorm"] ** 2).sum() / (s["dnorm"] ** 2).sum()), corr=corr, driven=float((s["rnorm"] ** 2).sum() / (s["dnorm"] ** 2).sum()))
        s0, s64 = sn[0], sn[64]
        slow = np.exp(s64["cum_logg"]) >= 0.1
        e0 = (s0["dnorm"] ** 2); e64 = (s64["dnorm"] ** 2)
        rho = np.exp(s64["cum_logg"])
        r["slow_frac64"] = float(e64[slow].sum() / e64.sum()); r["resid_meas"] = float(e64.sum() / e0.sum()); r["resid_pred"] = float((rho ** 2 * e0).sum() / e0.sum())
        r["slow_head_frac"] = float(slow.mean())
        r["resid_pred_delta"] = float((s64["hnorm"] ** 2).sum() / e0.sum())
        r["align_ratio"] = float(np.nanmedian(np.nanmedian(s0["al_real"] / np.maximum(s0["al_rand"], 1e-30), axis=1)))
        r["out_factor_rand_over_real"] = float(np.sqrt((s0["rand_out"] ** 2).sum() / max((s0["real_out"] ** 2).sum(), 1e-30)))
        r["srank"] = float(np.median(s0["srank"])); r["top4"] = float(np.median(s0["top4"]))
        r["e_rnd_over_tr"] = float(row(it, "F1_RANDOM")[T_END + 2] / max(row(it, "F1_TR_Ronly")[T_END + 2], 1e-30)) if has(it, "F1_RANDOM") else float("nan")
        r["tr_above_floor"] = bool(row(it, "F1_TR_Ronly")[T_END + 2] >= 2 * row(it, "floor")[T_END + 2]) if has(it, "F1_TR_Ronly") else False
        prom.append(r)
    out = dict(n=len(prom))
    if not prom:
        return out
    for d in (16, 64):
        v = [p for p in prom if p[d]["valid"]]
        out[f"H7a_d{d}"] = dict(n_valid=len(v), rho_E=med([p[d]["rho"] for p in v]), corr=med([p[d]["corr"] for p in v]), driven=med([p[d]["driven"] for p in v]))
    ra = [out[f"H7a_d{d}"] for d in (16, 64)]
    if all(x["n_valid"] < len(prom) / 2 for x in ra):
        out["H7a"] = "UNDETERMINED"
    elif all(0.5 <= x["rho_E"][0] <= 2 and x["corr"][0] >= 0.8 for x in ra if x["n_valid"] >= 8):
        out["H7a"] = "SUPPORTED"
    elif all((x["rho_E"][0] < .25 or x["rho_E"][0] > 4) for x in ra if x["n_valid"] >= 8):
        out["H7a"] = "NOT SUPPORTED"
    else:
        out["H7a"] = "MIXED"
    out["slow_frac64"] = med([p["slow_frac64"] for p in prom]); out["slow_head_frac"] = med([p["slow_head_frac"] for p in prom])
    out["resid_meas"] = med([p["resid_meas"] for p in prom]); out["resid_pred"] = med([p["resid_pred"] for p in prom])
    ratio = np.median([p["resid_meas"] / max(p["resid_pred"], 1e-30) for p in prom])
    c1 = out["slow_frac64"][0] >= .8; c2 = 0.5 <= ratio <= 2
    out["resid_ratio_meas_over_pred"] = float(ratio)
    out["resid_pred_with_delta_rule"] = med([p["resid_pred_delta"] for p in prom])
    out["H7b"] = "UNDETERMINED" if out.get("H7a") == "UNDETERMINED" else ("SUPPORTED" if c1 and c2 else "MIXED" if (c1 or c2) else "NOT SUPPORTED")
    out["align_ratio"] = med([p["align_ratio"] for p in prom]); out["out_factor_rand_over_real"] = med([p["out_factor_rand_over_real"] for p in prom])
    out["e_rnd_over_tr_first_step"] = med([p["e_rnd_over_tr"] for p in prom]); out["srank"] = med([p["srank"] for p in prom]); out["top4"] = med([p["top4"] for p in prom])
    if sum(not p["tr_above_floor"] for p in prom) > len(prom) / 2:
        out["H7c"] = "UNDETERMINED"
    elif out["align_ratio"][0] <= .5 and out["e_rnd_over_tr_first_step"][0] >= 2:
        out["H7c"] = "SUPPORTED"
    elif out["align_ratio"][0] >= .9 and out["e_rnd_over_tr_first_step"][0] <= 1.5:
        out["H7c"] = "NOT SUPPORTED"
    else:
        out["H7c"] = "MIXED"
    return out


def per_model(items):
    r = dict(n_items=len(items), window=window(items) if items else {}, ctrl_max=max((it["meta"]["ctrl_dev"] for it in items), default=None),
             pre_inj_max=max((it["meta"]["pre_inj_max_e"] for it in items), default=None), fd_trig=[it["meta"]["fd_trig"] for it in items],
             clean_next_mismatch=[it["meta"]["clean_next_mismatch"] for it in items], elapsed_s=[round(it["meta"]["elapsed_s"]) for it in items])
    r["H4"] = {sc: h4(items, sc) for sc in ("F1", "F16", "F64", "FD")}
    r["contrasts_e"] = {sc: contrasts(items, sc) for sc in ("F16", "FD")}
    r["contrasts_kl"] = {sc: contrasts(items, sc, "kl") for sc in ("F16", "FD")}
    r["size"] = {sc: size_matched(items, sc) for sc in ("F16", "FD")}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", nargs="*", default=[]); ap.add_argument("--nemo", nargs="*", default=[]); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for k, dirs in (("hybrid", a.hybrid), ("nemo", a.nemo)):
        if dirs:
            items = load(dirs)
            res[k] = per_model(items)
            res[k]["H7"] = h7(items, k)
    nem = res.get("nemo")
    if nem:
        w = nem["window"]
        f16 = nem["H4"]["F16"]["verdict"]
        peak_ok = w["k16"]["peak"][0] >= 1.5 and w["k64"]["peak"][0] >= 1.5
        if w["k16"]["after_window_verdict"] == "UNDETERMINED":
            rep = "UNDETERMINED"
        elif peak_ok and w["k16"]["after_window_verdict"] == "DAMPS" and f16 == "SUPPORTED":
            rep = "SUPPORTED"
        elif f16 == "NOT SUPPORTED":
            rep = "NOT SUPPORTED"
        else:
            rep = "MIXED"
        nem["pattern_replication"] = rep
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "readouts.json"), "w"), indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
    L = []
    for k, r in res.items():
        L.append(f"## {k} ({r['n_items']} prompts)\ncontrol max e {r['ctrl_max']}, pre-injection max e {r['pre_inj_max']}, first-divergence steps {r['fd_trig']}\n")
        L.append("### window (median [min,max])\n| k | e(inj) | e(end) | peak amp | post max/e(end) | e(end+64)/e(end) | last32/floor | flip rate | verdict |\n|---|---|---|---|---|---|---|---|---|")
        for kk, w in r["window"].items():
            L.append(f"| {kk} | {fmt(w['e_inj'])} | {fmt(w['e_end'])} | {fmt(w['peak'])} | {fmt(w['postmax'])} | {fmt(w['tail'])} | {fmt(w['last32'])} | {fmt(w['flip'])} | {w['after_window_verdict']} |")
        L.append("\n### H4 (recurrent state vs KV)\n| scenario | valid/items | rep_R | rep_K | tr_R | tr_K | frac R>K (rep, tr) | additivity gap | max |TR-cell| | max e after D | verdict |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for sc, h in r["H4"].items():
            if "rep_R" in h:
                L.append(f"| {sc} | {h['n_valid']}/{h['n_items']} | {fmt(h['rep_R'])} | {fmt(h['rep_K'])} | {fmt(h['tr_R'])} | {fmt(h['tr_K'])} | {h['frac_pos_rep']:.2f}, {h['frac_pos_tr']:.2f} | {fmt(h['additivity_gap'])} | {h['max_transplant_vs_repair_dev']:.3g} | {h['max_D_after_swap']} | {h['verdict']} |")
            else:
                L.append(f"| {sc} | {h['n_valid']}/{h['n_items']} | - | - | - | - | - | - | - | - | {h['verdict']} |")
        for key in ("contrasts_e", "contrasts_kl"):
            for sc, (c, n) in r[key].items():
                L.append(f"\n2^3 contrasts on horizon-mean {key[-1:] if False else key.split('_')[1]} , {sc}, n={n}: " + "; ".join(f"{kk}={fmt(v)}" for kk, v in c.items()))
        L.append("\n### size-matched control")
        for sc, s in r["size"].items():
            L.append(f"{sc}: " + json.dumps(s, default=lambda o: o))
        if "H7" in r and r["H7"].get("n"):
            L.append("\n### #7 linearised state error\n```\n" + json.dumps(r["H7"], indent=1, default=lambda o: o) + "\n```")
        if "pattern_replication" in r:
            L.append(f"\nPattern replication (#6): {r['pattern_replication']}")
    open(os.path.join(a.out, "tables.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L)[:6000])


if __name__ == "__main__":
    main()
