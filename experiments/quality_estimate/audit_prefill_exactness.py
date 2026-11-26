import csv, glob, json, os, statistics
ROOT = os.environ.get("PINPOINT_ROOT", ".")
OUT = os.path.join(ROOT, "paper")


def jl(pattern):
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, pattern))):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    r["_src"] = os.path.relpath(p, ROOT).replace("\\", "/")
                    rows.append(r)
    return rows


def b(x):
    return str(x) == "True"


recs = []
for r in jl("lq/G*/out/G*/xvp_identity_G*.jsonl"):
    recs.append(dict(set="lq", **r))
for r in jl("xvp/G*/out/G*/xvp_identity_G*.jsonl"):
    recs.append(dict(set="xvp", **r))
print("identity records:", len(recs), {s: sum(1 for x in recs if x["set"] == s) for s in ["lq", "xvp"]})
ids = [x["case_id"] for x in recs]
dup = len(ids) - len(set(ids))
print("duplicate case_ids within identity records:", dup)

fields = ["set", "case_id", "src", "logits_max_abs_diff", "identical", "first_token_exact", "first_token_pp",
          "first_token_equal", "T_prefill_exact_s", "T_prefill_pp_s", "pp_over_exact", "prefill_flags", "prefill_counts"]
rows = []
for x in recs:
    fe, fp = str(x["first_token_exact"]), str(x["first_token_pp"])
    te, tp = float(x["T_prefill_exact_s"]), float(x["T_prefill_pp_s"])
    pb = str(x.get("prefill_build") or "")
    rows.append(dict(set=x["set"], case_id=x["case_id"], src=x["_src"], logits_max_abs_diff=float(x["logits_max_abs_diff"]),
                     identical=b(x["identical"]), first_token_exact=fe, first_token_pp=fp,
                     first_token_equal=(fe == fp), T_prefill_exact_s=round(te, 3), T_prefill_pp_s=round(tp, 3),
                     pp_over_exact=round(tp / te, 4), prefill_flags=pb[:200], prefill_counts=""))
with open(os.path.join(OUT, "prefill_115.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    for r in rows:
        w.writerow(r)

mx = [r["logits_max_abs_diff"] for r in rows]
ident = sum(1 for r in rows if r["identical"])
fte = sum(1 for r in rows if r["first_token_equal"])
ratios = [r["pp_over_exact"] for r in rows]
audit = dict(n=len(rows), by_set={s: sum(1 for r in rows if r["set"] == s) for s in ["lq", "xvp"]},
             max_abs_values=sorted(set(mx)), n_max_abs_0625=sum(1 for v in mx if v == 0.0625),
             n_max_abs_eq_0=sum(1 for v in mx if v == 0.0),
             bit_identical=ident, first_token_equal=fte,
             first_token_equal_by_set={s: sum(1 for r in rows if r["set"] == s and r["first_token_equal"]) for s in ["lq", "xvp"]},
             pp_over_exact_mean=statistics.mean(ratios), pp_over_exact_median=statistics.median(ratios),
             exact_prefill_mean_s=statistics.mean(r["T_prefill_exact_s"] for r in rows),
             pp_prefill_mean_s=statistics.mean(r["T_prefill_pp_s"] for r in rows))
print(json.dumps(audit, indent=1))

diag = [dict(r) for r in jl("diag/G*/out/D/diag_rows_D.jsonl")]
diag_src = {r["case_id"] for r in diag}
lq = jl("lq/G*/out/G*/xvp_rows_G*.jsonl")
rec = {}
for r in lq:
    if r["cell"] in ("exact+dense_FA3", "pointpref+fast_big96_R16"):
        rec[(r["case_id"], r["cell"])] = r
arm_cell = {"A": "exact+dense_FA3", "B": "pointpref+fast_big96_R16", "C": "pointpref+dense_FA3", "D": "pointpref+fast_big96_R16+guard"}
res = []
for cid in sorted(diag_src):
    got = {}
    for arm, cell in arm_cell.items():
        m = [r for r in diag if r["case_id"] == cid and r["cell"] == cell]
        got[arm] = m[0] if m else None
    t = {k: (v["token_ids"] if v else None) for k, v in got.items()}
    recA = rec[(cid, "exact+dense_FA3")]["token_ids"]
    recB = rec[(cid, "pointpref+fast_big96_R16")]["token_ids"]
    res.append(dict(case_id=cid,
                    A_eq_recorded_FA3=t["A"] == recA,
                    B_eq_recorded_U=t["B"] == recB,
                    C_eq_A=t["C"] == t["A"],
                    D_eq_B=t["D"] == t["B"],
                    lenA=len(t["A"] or []), lenB=len(t["B"] or []), lenC=len(t["C"] or []), lenD=len(t["D"] or []),
                    recA_len=len(recA), recB_len=len(recB),
                    F1_A=got["A"]["item_f1"], F1_B=got["B"]["item_f1"], F1_C=got["C"]["item_f1"], F1_D=got["D"]["item_f1"]))
for r in res:
    print(r)
tot = {k: sum(1 for r in res if r[k]) for k in ["A_eq_recorded_FA3", "B_eq_recorded_U", "C_eq_A", "D_eq_B"]}
print("diag token checks (of %d cases):" % len(res), tot)
with open(os.path.join(OUT, "p0_pointpref_audit_summary.json"), "w", encoding="utf-8") as fh:
    json.dump(dict(audit=audit, diag=res, diag_totals=tot), fh, indent=2, default=str)
