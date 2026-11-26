import argparse, json, os, statistics as st


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.isfile(p) else []


def fm(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True); ap.add_argument("--json-out", required=True)
    a = ap.parse_args()
    rows = load(os.path.join(a.out_dir, "swaptrial_rows.jsonl"))
    trials = load(os.path.join(a.out_dir, "swaptrial_trials.jsonl"))
    by = {}
    for r in rows:
        by.setdefault(r["case_id"], {}).setdefault(r.get("tag"), []).append(r)
    last = lambda cid, tag: (by.get(cid, {}).get(tag) or [None])[-1]
    cids = sorted(by)
    short = lambda c: c.split("|")[1]
    arms = ["A", "B", "C", "D", "S0", "SELF", "R0"]
    tr = {}
    for t in trials:
        tr.setdefault(t["case_id"], {})[t["arm"]] = t
    out = dict(cases={})
    lines = []
    lines.append("## Per prompt: first divergence and answer-level F1")
    lines.append("| case | f1 | FA3 F1 | corrected PinDec F1 | S0-continued F1 | B-continued F1 | B restored top-1 at f1 | contS0 == corrected free run | B first div vs FA3 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for c in cids:
        fa, co = last(c, "FA3_free"), last(c, "CORR_free")
        s0, b = last(c, "contS0"), last(c, "contB")
        f1 = co.get("f1_index") if co else None
        lines.append(f"| {short(c)} | {fm(f1)} | {fm(fa and fa.get('item_f1'))} | {fm(co and co.get('item_f1'))} | {fm(s0 and s0.get('item_f1'))} | {fm(b and b.get('item_f1'))} | "
                     f"{fm(b and b.get('restored_at_f1'))} | {fm(s0 and s0.get('equals_corr_free_run'))} | {fm(b and b.get('first_div_vs_FA3'))} |")
        out["cases"][c] = dict(f1=f1, fa3_f1=fa and fa.get("item_f1"), corr_f1=co and co.get("item_f1"), contS0_f1=s0 and s0.get("item_f1"), contB_f1=b and b.get("item_f1"),
                               B_restored=b and b.get("restored_at_f1"), contS0_equals_free=s0 and s0.get("equals_corr_free_run"), ntok=dict(fa3=fa and fa.get("ntok"), corr=co and co.get("ntok"),
                               contS0=s0 and s0.get("ntok"), contB=b and b.get("ntok")))
    def mean(key):
        v = [out["cases"][c][key] for c in cids if out["cases"][c].get(key) is not None]
        return (sum(v) / len(v)) if v else None
    lines.append(f"| mean | | {fm(mean('fa3_f1'))} | {fm(mean('corr_f1'))} | {fm(mean('contS0_f1'))} | {fm(mean('contB_f1'))} | | | |")
    out["mean_f1"] = {k: mean(k) for k in ("fa3_f1", "corr_f1", "contS0_f1", "contB_f1")}
    lines.append("")
    lines.append("## E4 at the first divergence: restored top-1 (frac_removed in brackets); KL(dense || S0) per prompt")
    lines.append("| case | f1 | kind | KL(R||S0) | " + " | ".join(arms) + " |")
    lines.append("|---|---|---|---|" + "---|" * len(arms))
    agg = {k: dict(rest=0, n=0, fr=[]) for k in arms}
    for c in cids:
        d = tr.get(c)
        if not d:
            continue
        s0 = d.get("S0", {})
        cells = []
        for k in arms:
            t = d.get(k)
            if not t:
                cells.append("n/a"); continue
            cells.append(("Y" if t["restored"] else "n") + (f" ({t['frac_removed']:.2f})" if t.get("frac_removed") is not None else ""))
            agg[k]["n"] += 1; agg[k]["rest"] += int(bool(t["restored"]))
            if t.get("frac_removed") is not None:
                agg[k]["fr"].append(t["frac_removed"])
        lines.append(f"| {short(c)} | {s0.get('idx')} | {s0.get('kind')} | {fm(s0.get('kl_S0'), 4)} | " + " | ".join(cells) + " |")
        out["cases"][c]["trials"] = {k: dict(restored=d[k]["restored"], frac_removed=d[k].get("frac_removed"), kl=d[k]["kl_R"], top1=d[k]["top1"], lp_tgt=d[k].get("lp_tgt")) for k in d}
    lines.append("")
    lines.append("## E4 aggregate (descriptive, n = prompts with a checkpoint)")
    lines.append("| arm | restored | mean frac_removed | per-prompt frac_removed |")
    lines.append("|---|---|---|---|")
    for k in arms:
        g = agg[k]
        lines.append(f"| {k} | {g['rest']}/{g['n']} | {fm(sum(g['fr']) / len(g['fr']) if g['fr'] else None, 2)} | {', '.join(f'{x:.2f}' for x in g['fr'])} |")
        out.setdefault("agg", {})[k] = dict(restored=g["rest"], n=g["n"], mean_frac=(sum(g["fr"]) / len(g["fr"]) if g["fr"] else None), frac=g["fr"])
    lines.append("")
    lines.append("## Control rows")
    for c in cids:
        sw, s0p, rp = last(c, "SW"), last(c, "S0"), last(c, "R")
        ck = [x for x in load(os.path.join(a.out_dir, "swaptrial_check.jsonl")) if x.get("case_id") == c]
        lines.append(f"- {short(c)}: R own top-1 == FA3 in {rp and rp.get('n_agree')}/{rp and rp.get('n_steps')} steps; S0 first flip == f1: {s0p and s0p.get('first_flip_equals_f1')}; "
                     f"replay_bad {sw and sw.get('n_replay_bad')}; S0 logits identical to pass S0: {sw and sw.get('s0_identical')}; continuation equals S0 pass: {sw and sw.get('continuation_equals_S0_pass')}; "
                     f"SELF == S0: {tr.get(c, {}).get('SELF', {}).get('same_as_S0')}; Triton hook check max rel (o): {max([x['hook_check_real_cache']['o'] for x in ck if 'hook_check_real_cache' in x], default=None)}")
    errs = [r for r in rows if r.get("tag") == "ERROR"]
    if errs:
        lines.append("")
        lines.append("## Errors recorded")
        for e in errs:
            lines.append(f"- {e['case_id']}: {e['error']}")
    print("\n".join(lines))
    json.dump(out, open(a.json_out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
