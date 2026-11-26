import argparse, glob, json, os, statistics as st


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.isfile(p) else []


def fm(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def mr(v, nd=3):
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    return f"{st.median(v):.{nd}f} [{min(v):.{nd}f}, {max(v):.{nd}f}] (n={len(v)})"


def sci(v):
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    return f"{st.median(v):.2e} [{min(v):.2e}, {max(v):.2e}] (n={len(v)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--md-out", required=True); ap.add_argument("--json-out", required=True)
    a = ap.parse_args()
    rows, trials, c1, c4, chk = [], [], [], [], []
    for d in sorted(glob.glob(os.path.join(a.root, "host[1-4]", "out"))):
        rows += load(os.path.join(d, "control_rows.jsonl")); trials += load(os.path.join(d, "control_trials.jsonl"))
        c1 += load(os.path.join(d, "control_c1.jsonl")); c4 += load(os.path.join(d, "control_c4.jsonl")); chk += load(os.path.join(d, "control_check.jsonl"))
    by = {}
    for r in rows:
        by.setdefault(r["case_id"], {}).setdefault(r.get("tag"), []).append(r)
    last = lambda c, t: (by.get(c, {}).get(t) or [None])[-1]
    cids = sorted(by)
    short = lambda c: c.split("|")[1] if "|" in c else c
    out = dict(cases=cids)
    L = []
    L.append("## Prompts: reference runs and first divergence")
    L.append("| doc | lenT | FA3 F1 | corrected F1 (ntok) | f1 | R reproduces T | S0 first flip == f1 | replay_bad | S0 logits equal in SW (k/n) | contS0 == corrected free run |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for c in cids:
        fa, co, pl, rr, s0, sw, cs = last(c, "FA3_free"), last(c, "CORR_free"), last(c, "PLAN"), last(c, "R"), last(c, "S0"), last(c, "SW"), last(c, "contS0")
        s0id = (sw or {}).get("s0_identical") or []
        L.append(f"| {short(c)} | {fm(pl and pl.get('lenT'))} | {fm(fa and fa.get('item_f1'))} | {fm(co and co.get('item_f1'))} ({fm(co and co.get('ntok'))}) | {fm(co and co.get('f1_index'))} | "
                 f"{fm(rr and rr.get('n_agree'))}/{fm(rr and rr.get('n_steps'))} | {fm(s0 and s0.get('first_flip_equals_f1'))} | {fm(sw and sw.get('n_replay_bad'))} | "
                 f"{sum(1 for _, v in s0id if v)}/{len(s0id)} | {fm(cs and cs.get('equals_corr_free_run'))} |")
    L.append("")
    L.append("## C1: persistence or accumulation (KL(dense || arm) in nats at +d steps after the last perturbing step; forced on the dense tokens)")
    passes = ["none", "k0", "k1", "k4", "k16", "k64"]
    kof = {"none": None, "k0": 0, "k1": 1, "k4": 4, "k16": 16, "k64": 64}
    ser = {}
    for r in c1:
        ser.setdefault((r["case_id"], r["pass_name"]), {})[r["rel"]] = r
    c1s = {}
    L.append("Control (i) no sparse step: " + "; ".join(f"{short(c)}: all {len(ser.get((c, 'none'), {}))} rows bit-identical = {fm(all(x['lp_equal'] for x in ser.get((c, 'none'), {}).values())) if ser.get((c, 'none')) else 'n/a'}" for c in cids))
    L.append("")
    L.append("| pass | window | KL at last step (+0) | +1 | +16 | +64 | +128 | max KL in +1..+128 | flips vs dense tokens (+1..+128) | KL(+128)/KL(+1) per prompt |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for p in passes[1:]:
        cols = {d: [] for d in (0, 1, 16, 64, 128)}
        mx, fl, ratio = [], [], []
        for c in cids:
            s = ser.get((c, p))
            if not s:
                continue
            for d in cols:
                cols[d].append(s[d]["kl"] if d in s else None)
            after = [s[d] for d in s if d >= 1]
            mx.append(max((x["kl"] for x in after), default=None))
            fl.append(sum(1 for x in after if x["flip"]))
            if 1 in s and 128 in s and s[1]["kl"] > 0:
                ratio.append(s[128]["kl"] / s[1]["kl"])
        c1s[p] = dict(cols=cols, max=mx, flips=fl, ratio=ratio)
        L.append(f"| {p} | {'refresh at 31 only' if p == 'k0' else f'refresh + {kof[p]} pinned'} | {sci(cols[0])} | {sci(cols[1])} | {sci(cols[16])} | {sci(cols[64])} | {sci(cols[128])} | {sci(mx)} | "
                 f"{mr([float(x) for x in fl], 1)} | {mr(ratio, 2)} |")
    L.append("")
    L.append("Per prompt KL at +1 / +16 / +64 / +128 (nats):")
    L.append("| doc | pass | -k..: KL at window start (idx 31) | +0 | +1 | +16 | +64 | +128 | first flip after window (rel) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for c in cids:
        for p in passes[1:]:
            s = ser.get((c, p))
            if not s:
                continue
            g = lambda d: (f"{s[d]['kl']:.2e}" if d in s else "n/a")
            fr = next((d for d in sorted(s) if d >= 1 and s[d]["flip"]), None)
            first = min(s) if s else None
            L.append(f"| {short(c)} | {p} | {s[first]['kl']:.2e} | {g(0)} | {g(1)} | {g(16)} | {g(64)} | {g(128)} | {fm(fr)} |")
    tr = {}
    for t in trials:
        tr.setdefault(t["case_id"], {}).setdefault(t["idx"], {})[t["arm"]] = t
    arms = ["A", "B", "C", "D", "RANDOM1", "RANDOM2", "SELF", "R0"]
    L.append("")
    L.append("## C2: matched random GDN-state change at the first divergence f1 (next-token share removed and restored top-1; share = 1 - KL_arm / KL_S0)")
    L.append("| doc | f1 | KL(R||S0) | B share (restored) | RANDOM1 share (restored) | RANDOM2 share (restored) | B KL | RANDOM1 KL | RANDOM2 KL |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    c2 = {}
    for c in cids:
        pl = last(c, "PLAN")
        f1 = pl and pl.get("f1")
        d = tr.get(c, {}).get(f1) if (pl and pl.get("f1_ok")) else None
        if not d:
            L.append(f"| {short(c)} | {fm(f1)} | no checkpoint | | | | | | |")
            continue
        g = lambda a_: (f"{d[a_]['frac_removed']:.3f} ({'Y' if d[a_]['restored'] else 'n'})" if a_ in d and d[a_]['frac_removed'] is not None else "n/a")
        k = lambda a_: (f"{d[a_]['kl_R']:.3f}" if a_ in d else "n/a")
        L.append(f"| {short(c)} | {f1} | {d['S0']['kl_S0']:.3f} | {g('B')} | {g('RANDOM1')} | {g('RANDOM2')} | {k('B')} | {k('RANDOM1')} | {k('RANDOM2')} |")
        c2[c] = {x: d[x]["frac_removed"] for x in ("B", "RANDOM1", "RANDOM2") if x in d}
    for x in ("B", "RANDOM1", "RANDOM2"):
        L.append(f"- share removed {x}: {mr([v.get(x) for v in c2.values()])}")
    L.append("")
    L.append("C2 answer level (item F1; direction only):")
    L.append("| doc | f1 | FA3 F1 | corrected F1 | S0-continued | B-continued | RANDOM1-continued | RANDOM2-continued | contS0 == free | B restored top-1 | RANDOM1 restored | RANDOM2 restored |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    f1s = {k: [] for k in ("contS0", "contB", "contR1", "contR2")}
    for c in cids:
        g = lambda t, key="item_f1": (last(c, t) or {}).get(key)
        for k in f1s:
            f1s[k].append(g(k))
        co = last(c, "CORR_free")
        L.append(f"| {short(c)} | {fm(co and co.get('f1_index'))} | {fm(g('FA3_free'))} | {fm(g('CORR_free'))} | {fm(g('contS0'))} | {fm(g('contB'))} | {fm(g('contR1'))} | {fm(g('contR2'))} | "
                 f"{fm(g('contS0', 'equals_corr_free_run'))} | {fm(g('contB', 'restored_at_f1'))} | {fm(g('contR1', 'restored_at_f1'))} | {fm(g('contR2', 'restored_at_f1'))} |")
    for k, v in f1s.items():
        L.append(f"- {k} item F1: {mr(v)}")
    pair = lambda a_, b_: [x - y for x, y in zip(f1s[a_], f1s[b_]) if x is not None and y is not None]
    L.append(f"- B - S0: {mr(pair('contB', 'contS0'))}; RANDOM1 - S0: {mr(pair('contR1', 'contS0'))}; RANDOM2 - S0: {mr(pair('contR2', 'contS0'))}")
    rl = [x["rnd_log"] for x in chk if "rnd_log" in x]
    if rl:
        L.append(f"- RANDOM norm check (applied change norm / ||dense - sparse|| over all layers and tensors): min {min(x['ratio_min'] for x in rl):.6f}, max {max(x['ratio_max'] for x in rl):.6f}; max |cos| with the dense direction {max(x['abs_cos_max'] for x in rl):.3f} (n applications {len(rl)})")
    L.append("")
    L.append("## C3: swaps at fixed steps (share removed; KL_S0 < 0.01 nats flagged no_divergence and excluded from the median)")
    L.append("| doc | step | kind | KL(R||S0) | flag | A | B (GDN) | C | D | RANDOM1 | RANDOM2 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    c3 = {}
    for c in cids:
        for idx in sorted(tr.get(c, {})):
            d = tr[c][idx]
            k0 = d["S0"]["kl_S0"]
            flag = "no_divergence" if k0 < 0.01 else ""
            f = lambda a_: (f"{d[a_]['frac_removed']:.3f}" if a_ in d and d[a_]["frac_removed"] is not None else "n/a")
            L.append(f"| {short(c)} | {idx} | {d['S0']['kind']} | {k0:.4f} | {flag} | {f('A')} | {f('B')} | {f('C')} | {f('D')} | {f('RANDOM1')} | {f('RANDOM2')} |")
            for a_ in ("A", "B", "C", "D", "RANDOM1", "RANDOM2"):
                if a_ in d and d[a_]["frac_removed"] is not None and not flag:
                    c3.setdefault(idx, {}).setdefault(a_, []).append(d[a_]["frac_removed"])
    L.append("")
    L.append("Median share removed [min, max] by step (rows with divergence only):")
    L.append("| step | n | A | B (GDN) | C | D | RANDOM1 | RANDOM2 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for idx in sorted(c3):
        n = len(c3[idx].get("B", []))
        L.append(f"| {idx} | {n} | " + " | ".join(mr(c3[idx].get(a_), 2) for a_ in ("A", "B", "C", "D", "RANDOM1", "RANDOM2")) + " |")
    ctr = []
    for c in cids:
        for idx, d in tr.get(c, {}).items():
            ctr.append((d.get("R0", {}).get("restored"), d.get("SELF", {}).get("same_as_S0")))
    L.append(f"- controls over all {len(ctr)} step checkpoints: R0 restores the dense token {sum(1 for x, _ in ctr if x)}/{len(ctr)}; SELF equals S0 bit for bit {sum(1 for _, y in ctr if y)}/{len(ctr)}")
    L.append("")
    L.append("## C4: dense versus dense (attention output x (1 + 1e-5 N(0,1)))")
    L.append("(a) free greedy decode: plain dense vs perturbed dense on the same PointPref prefill")
    L.append("| doc | ntok plain / pert | first differing index | F1 plain | F1 pert | plain first diff vs FA3 ref | pert first diff vs FA3 ref | output dtype |")
    L.append("|---|---|---|---|---|---|---|---|")
    fds = []
    for c in cids:
        r = last(c, "C4a")
        if not r:
            L.append(f"| {short(c)} | n/a | | | | | | |"); continue
        fds.append(r["first_div_plain_vs_pert"])
        L.append(f"| {short(c)} | {r['ntok_plain']} / {r['ntok_pert']} | {fm(r['first_div_plain_vs_pert'])} | {fm(r['item_f1_plain'])} | {fm(r['item_f1_pert'])} | {fm(r['first_div_plain_vs_FA3'])} | {fm(r['first_div_pert_vs_FA3'])} | {(r.get('c4_out') or {}).get('c4_out_dtype')} |")
    done = [x for x in [last(c, 'C4a') for c in cids] if x]
    if done:
        L.append(f"- prompts where the perturbation changed some token within the run: {sum(1 for x in done if x['first_div_plain_vs_pert'] is not None)}/{len(done)}; first differing indices: {sorted(x['first_div_plain_vs_pert'] for x in done if x['first_div_plain_vs_pert'] is not None)}")
    L.append("")
    L.append("(b) forced on the dense tokens: KL(plain dense || perturbed dense) per step (nats)")
    L.append("| doc | steps | scale-0 control bit-identical | steps with lp bit-identical | median KL | max KL | KL median in steps 1-100 | 101-200 | 201-300 | 301+ | flips vs T |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    c4s = {}
    for r in c4:
        c4s.setdefault(r["case_id"], []).append(r)
    for c in cids:
        s = c4s.get(c)
        b = last(c, "C4b")
        if not s or not b:
            L.append(f"| {short(c)} | n/a | | | | | | | | | |"); continue
        med = lambda lo, hi: (f"{st.median([x['kl'] for x in s if lo <= x['idx'] <= hi]):.2e}" if any(lo <= x['idx'] <= hi for x in s) else "n/a")
        L.append(f"| {short(c)} | {len(s)} | {fm(b.get('control_scale0_identical'))} | {b.get('n_lp_equal')}/{len(s)} | {st.median([x['kl'] for x in s]):.2e} | {max(x['kl'] for x in s):.2e} | "
                 f"{med(1, 100)} | {med(101, 200)} | {med(201, 300)} | {med(301, 9999)} | {b.get('n_flips_vs_T')} |")
    r5, k5 = [], []
    for d in sorted(glob.glob(os.path.join(a.root, "host[5-6]", "out"))):
        r5 += load(os.path.join(d, "control_rows.jsonl")); k5 += load(os.path.join(d, "control_c4.jsonl"))
    if r5:
        by5 = {}
        for r in r5:
            by5.setdefault(r["case_id"], {}).setdefault(r.get("tag"), []).append(r)
        l5 = lambda c, t: (by5.get(c, {}).get(t) or [None])[-1]
        L.append("")
        L.append("## C4s (follow-up, 2 hosts): the same 1e-5 perturbation realised on the bf16 grid by stochastic rounding")
        L.append("(a) free greedy decode, plain vs perturbed, same PointPref prefill")
        L.append("| doc | ntok plain / pert | first differing index | F1 plain | F1 pert |")
        L.append("|---|---|---|---|---|")
        fl, nn = 0, 0
        for c in sorted(by5):
            r = l5(c, "C4sa")
            if not r:
                continue
            nn += 1; fl += 1 if r["first_div_plain_vs_pert"] is not None else 0
            L.append(f"| {short(c)} | {r['ntok_plain']} / {r['ntok_pert']} | {fm(r['first_div_plain_vs_pert'])} | {fm(r['item_f1_plain'])} | {fm(r['item_f1_pert'])} |")
        L.append(f"- prompts where the perturbation changed a token: {fl}/{nn}")
        L.append("")
        L.append("(b) forced on the dense tokens: KL(plain || perturbed) per step")
        L.append("| doc | steps | scale-0 control bit-identical | steps lp bit-identical | median KL | max KL | KL median steps 1-100 | 101-200 | 201-300 | 301+ | flips vs T |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        k5s = {}
        for r in k5:
            k5s.setdefault(r["case_id"], []).append(r)
        for c in sorted(by5):
            s_, b = k5s.get(c), l5(c, "C4sb")
            if not s_ or not b:
                continue
            med = lambda lo, hi: (f"{st.median([x['kl'] for x in s_ if lo <= x['idx'] <= hi]):.2e}" if any(lo <= x['idx'] <= hi for x in s_) else "n/a")
            L.append(f"| {short(c)} | {len(s_)} | {fm(b.get('control_scale0_identical'))} | {b.get('n_lp_equal')}/{len(s_)} | {st.median([x['kl'] for x in s_]):.2e} | {max(x['kl'] for x in s_):.2e} | {med(1, 100)} | {med(101, 200)} | {med(201, 300)} | {med(301, 9999)} | {b.get('n_flips_vs_T')} |")
        e5 = [r for r in r5 if r.get("tag") == "ERROR"]
        L.append(f"- errors logged (hosts 5, 6): {len(e5)}")
        for r in e5:
            L.append(f"  - {short(r['case_id'])} stage {r.get('stage')}: {r['error'][:300]}")
    L.append("")
    L.append("## Checks and failures")
    for x in chk:
        if "control" in x:
            L.append(f"- {short(x['case_id'])}: {x['control']}: rows {x.get('n_rows')} bit-identical {x.get('all_bit_identical')}")
    for x in chk:
        if "hook_check_real_cache" in x:
            h = x["hook_check_real_cache"]
            L.append(f"- {short(x['case_id'])}: layer-0 Triton hook vs eager exact pass (random q): o {h['o']:.2e}, u {h['u']:.2e}, alpha {h['alpha']:.2e}, Zu {h['Zu']:.2e}")
            break
    errs = [r for r in rows if r.get("tag") == "ERROR"]
    L.append(f"- errors logged: {len(errs)}")
    for r in errs:
        L.append(f"  - {short(r['case_id'])} stage {r.get('stage')}: {r['error'][:300]}")
    out.update(c1=c1s, c2=c2, c3={str(k): v for k, v in c3.items()}, f1=f1s, n_errors=len(errs))
    open(a.md_out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(out, open(a.json_out, "w"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    main()
