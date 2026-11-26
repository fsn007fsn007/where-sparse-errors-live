import argparse, glob, json, os, random, statistics, sys

BOOT = 10000
SEED = 20261125


def jlines(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def boot_ci(vals_by_prompt, stat=statistics.mean):
    keys = sorted(vals_by_prompt)
    if not keys:
        return None, None, None
    xs = [vals_by_prompt[k] for k in keys]
    point = stat(xs)
    if len(xs) == 1:
        return point, None, None
    rng = random.Random(SEED)
    bs = []
    for _ in range(BOOT):
        s = [xs[rng.randrange(len(xs))] for _ in xs]
        bs.append(stat(s))
    bs.sort()
    return point, bs[int(0.025 * BOOT)], bs[int(0.975 * BOOT) - 1]


def e4(root_groups):
    trials = []
    for root in root_groups:
        for g in glob.glob(os.path.join(root, "out", "*", "swap", "swap_trials_*.jsonl")):
            trials += jlines(g)
    ckpts = []
    for root in root_groups:
        for g in glob.glob(os.path.join(root, "out", "*", "ckpt_*.json")):
            ckpts += json.load(open(g, encoding="utf-8"))
    kind_of = {}
    for c in ckpts:
        cks = c.get("checkpoints") or []
        if len(cks) >= 1:
            kind_of[(c["case_id"], cks[0])] = "first"
        if len(cks) >= 2:
            kind_of[(c["case_id"], cks[1])] = "plus16"
    by_all = {}
    for r in trials:
        by_all.setdefault(r["arm"], {}).setdefault(r["case_id"], []).append(r)
    arms = ["A", "B", "C", "D", "SELF", "S0", "R0"]
    out = {"n_prompts_checkpoint": len({r["case_id"] for r in trials}), "n_trials": len(trials), "arms": {}, "controls": {}}
    for kind in ("first", "plus16"):
        by = {a: {c: [r for r in rows if kind_of.get((c, r["idx"])) == kind] for c, rows in per.items()} for a, per in by_all.items()}
        by = {a: {c: rows for c, rows in per.items() if rows} for a, per in by.items()}
        out["arms"][kind] = {}
        for a in arms:
            per = by.get(a, {})
            rest, klrem = {}, {}
            for cid, rows in per.items():
                rest[cid] = statistics.mean(1.0 if r["restored"] else 0.0 for r in rows)
                fr = [r["frac_removed"] for r in rows if r.get("frac_removed") is not None]
                klrem[cid] = statistics.mean(fr) if fr else None
            klrem = {k: v for k, v in klrem.items() if v is not None}
            pt_r, lo_r, hi_r = boot_ci(rest)
            pt_k, lo_k, hi_k = boot_ci(klrem)
            out["arms"][kind][a] = dict(n_prompts=len(per), n_trials=sum(len(v) for v in per.values()), restored=pt_r, restored_ci=[lo_r, hi_r],
                                        kl_removed=pt_k, kl_removed_ci=[lo_k, hi_k],
                                        mean_kl_R=statistics.mean([statistics.mean(x["kl_R"] for x in v) for v in per.values()]) if per else None)
    by = by_all
    r0 = by.get("R0", {}); bad = []
    for cid, rows in r0.items():
        for r in rows:
            if not r["restored"]:
                bad.append(f"R0 not restored {cid} idx {r['idx']}")
    s0 = {}
    for cid, rows in by.get("S0", {}).items():
        for r in rows:
            s0[(cid, r["idx"])] = r
    for cid, rows in by.get("SELF", {}).items():
        for r in rows:
            ref = s0.get((cid, r["idx"]))
            if ref is None or abs(r["kl_R"] - ref["kl_R"]) > 1e-9 or r["top1"] != ref["top1"]:
                bad.append(f"SELF differs from S0 {cid} idx {r['idx']}")
    out["controls"] = dict(passed=not bad, violations=bad[:20], n_violations=len(bad))
    out["checkpoints"] = ckpts
    return out


def e5(root_groups):
    res = {}
    for root in root_groups:
        for g in glob.glob(os.path.join(root, "out", "*")):
            if not os.path.isdir(g):
                continue
            gid = os.path.basename(g)
            refp = os.path.join(g, f"ref_{gid}.json")
            ref = json.load(open(refp, encoding="utf-8")) if os.path.exists(refp) else {}
            arms = {"first4": jlines(os.path.join(g, "e5_first4", f"lsub_rows_{gid}.jsonl")),
                    "last4": jlines(os.path.join(g, "e5_last4", f"lsub_rows_{gid}.jsonl"))}
            for cid, rr in ref.items():
                f_fa3 = rr["A"].get("item_f1"); f_pin = rr["B"].get("item_f1")
                row = dict(case_id=cid, group=gid, F1_FA3=f_fa3, F1_PinDec=f_pin)
                for name, rows in arms.items():
                    m = [x for x in rows if x.get("case_id") == cid and "item_f1" in x]
                    row[f"F1_{name}"] = m[-1]["item_f1"] if m else None
                    gap = (f_fa3 - f_pin) if (f_fa3 is not None and f_pin is not None) else None
                    row[f"recovery_{name}"] = ((row[f"F1_{name}"] - f_pin) / gap) if (gap not in (None, 0) and row[f"F1_{name}"] is not None) else None
                res[cid] = row
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True, help="folders causal\\G1 causal\\G2 (contain out\\G<i>)")
    ap.add_argument("--json-out", required=True)
    a = ap.parse_args(argv)
    E4 = e4(a.roots)
    E5 = e5(a.roots)
    rec_f = {}
    for k, v in E5.items():
        for name in ("first4", "last4"):
            if v.get(f"recovery_{name}") is not None:
                rec_f.setdefault(name, {})[k] = v[f"recovery_{name}"]
    E5agg = {name: dict(zip(("mean", "ci_lo", "ci_hi"), boot_ci(rec_f.get(name, {})))) for name in ("first4", "last4")}
    json.dump(dict(E4=E4, E5_per_prompt=E5, E5_recovery=E5agg), open(a.json_out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("E4 arms (by checkpoint kind; 'first' = first divergence, 'plus16' = first+16):")
    for kind, arms_d in E4["arms"].items():
        print(f" [{kind}]")
        for k, v in arms_d.items():
            print(f"  {k}: prompts {v['n_prompts']} trials {v['n_trials']} restored {v['restored']} CI {v['restored_ci']} KL removed {v['kl_removed']} CI {v['kl_removed_ci']}")
    print("controls:", E4["controls"])
    print("E5 per prompt:")
    for k, v in sorted(E5.items()):
        print(f"  {k}: FA3 {v['F1_FA3']} PinDec {v['F1_PinDec']} first4 {v['F1_first4']} last4 {v['F1_last4']} rec4 {v['recovery_first4']} recL {v['recovery_last4']}")
    print("E5 recovery aggregate:", E5agg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
