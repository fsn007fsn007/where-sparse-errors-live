import csv, glob, json, math, os, re, sys
import numpy as np
from scipy import stats

ROOT = os.environ.get("PINPOINT_ROOT", ".")
OUT = os.path.join(ROOT, "paper")
L1 = re.compile(r"(?<!\d)\d{7}(?!\d)")
BOOT_N = 10000
SEED = 20261125
MARGIN = -0.03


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


def f1_parts(answer, ref):
    s = set(L1.findall(answer or ""))
    r = set(ref)
    inter = len(s & r)
    prec = inter / len(s) if s else 0.0
    rec = inter / len(r) if r else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return f1, prec, rec, len(s)


items = {}
with open(os.path.join(ROOT, "lq", "work", "items", "items_lq.jsonl"), encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            r = json.loads(line)
            key = f"{r['task']}|{r['doc_id']}"
            ref = [str(x) for x in r["reference_items"]]
            items[key] = ref

lq = jl("lq/G*/out/G*/xvp_rows_G*.jsonl")
dcorr = jl("dcorr/G*/out/G*/corr_rows_G*.jsonl")
protect = jl("protect/G*/out/G*/protect_rows_G*.jsonl")

ARMS = {
    "FA3": (lq, "exact+dense_FA3"),
    "U": (lq, "pointpref+fast_big96_R16"),
    "E": (dcorr, "pointpref+Corr"),
    "F": (protect, "pointpref+CorrTriton"),
    "S2": (protect, "pointpref+S2"),
    "B": (dcorr, "pointpref+B"),
}

by = {a: {} for a in ARMS}
dups = []
for arm, (rows, cell) in ARMS.items():
    for r in rows:
        if r.get("cell") != cell or "error" in r:
            continue
        if r["case_id"] in by[arm]:
            dups.append((arm, r["case_id"]))
        by[arm][r["case_id"]] = r
print("duplicate rows per arm:", dups)

protect_cases = sorted(set(by["F"]) & set(by["S2"]))
all_protect = sorted(set(by["F"]) | set(by["S2"]))
print("PROTECT cases with both arms:", len(protect_cases), "| any PROTECT row:", len(all_protect))
missing = sorted(c for c in set(k for r in protect for k in [r["case_id"]]) if False)

lq_set = sorted(by["FA3"].keys())
print("LQ FA3 cases:", len(lq_set))
not_in_protect = sorted(set(lq_set) - set(protect_cases))
print("LQ cases not in PROTECT 64:", not_in_protect)

cases = [c for c in protect_cases if c in by["FA3"] and c in by["U"] and c in by["E"]]
print("analysed cases (have FA3,U,E,F):", len(cases))
assert len(cases) == 64, "expected 64 cases"

defects = []
rowsout = []
for c in cases:
    task, doc = c.split("|")
    ref = items[f"{task}|{doc}"]
    rec = {"case_id": c, "task": task, "doc_id": doc, "n_ref_items": len(ref)}
    for a in ["FA3", "U", "E", "F", "S2", "B"]:
        if c not in by[a]:
            rec[a] = None
            continue
        r = by[a][c]
        f1, p, rc, nset = f1_parts(r.get("answer_text"), ref)
        stored = r.get("item_f1")
        if stored is None or abs(stored - f1) > 1e-9:
            defects.append(f"{c} arm {a}: stored item_f1={stored} recomputed={f1:.12f} src={r['_src']}")
        rec[f"{a}_f1"] = f1
        rec[f"{a}_stored_f1"] = stored
        rec[f"{a}_prec"] = p
        rec[f"{a}_rec"] = rc
        rec[f"{a}_ntok"] = r.get("ntok")
        rec[f"{a}_dup"] = r.get("duplicate_rate")
        rec[f"{a}_hit_cap"] = r.get("hit_cap")
        rec[f"{a}_finished"] = r.get("finished")
        rec[f"{a}_T_total_s"] = r.get("T_total_request")
        rec[f"{a}_T_prefill_s"] = r.get("T_prefill")
        rec[f"{a}_src"] = r["_src"]
    rowsout.append(rec)

ctrl_mismatch = [c for c in cases if by["B"].get(c) and by["U"].get(c) and
                 by["B"][c].get("token_ids") != by["U"][c].get("token_ids")]
print("control B token stream != U token stream on", len(ctrl_mismatch), "cases:", ctrl_mismatch[:10])
ctrl_f1 = [c for c in cases if by["B"].get(c) and by["U"].get(c) and abs(by["B"][c]["item_f1"] - by["U"][c]["item_f1"]) > 1e-12]
print("control B f1 != U f1 on", len(ctrl_f1), "cases")

for k in ["FA3", "U", "E", "F", "S2"]:
    print(k, "mean F1 (recomputed) = %.4f" % np.mean([x[f"{k}_f1"] for x in rowsout]))


def contrast(name, a, b):
    xa = np.array([x[f"{a}_f1"] for x in rowsout])
    xb = np.array([x[f"{b}_f1"] for x in rowsout])
    d = xa - xb
    n = len(d)
    m = d.mean()
    sd = d.std(ddof=1)
    tcrit = stats.t.ppf(0.975, n - 1)
    t_lo, t_hi = m - tcrit * sd / math.sqrt(n), m + tcrit * sd / math.sqrt(n)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(BOOT_N, n))
    bm = d[idx].mean(axis=1)
    b_lo, b_hi = np.percentile(bm, [2.5, 97.5])
    w = stats.wilcoxon(d, zero_method="wilcox", correction=True, method="approx")
    W = int(np.sum(d > 1e-12)); L = int(np.sum(d < -1e-12)); T = n - W - L
    return dict(contrast=name, n=n, mean=m, sd=sd, boot_lo=b_lo, boot_hi=b_hi,
                t_lo=t_lo, t_hi=t_hi, wilcoxon_p=float(w.pvalue), W=W, T=T, L=L,
                noninferior_vs_margin_m003=bool(b_lo >= MARGIN))


contrasts = [contrast("F-FA3", "F", "FA3"), contrast("F-U", "F", "U"), contrast("F-E", "F", "E"),
             contrast("E-FA3", "E", "FA3"), contrast("U-FA3", "U", "FA3"), contrast("S2-F", "S2", "F"),
             contrast("E-U", "E", "U")]
for c in contrasts:
    print("%-8s mean=%+.4f boot95=[%+.4f,%+.4f] t95=[%+.4f,%+.4f] wilcoxon_p=%.4f W/T/L=%d/%d/%d NI(-0.03)=%s" % (
        c["contrast"], c["mean"], c["boot_lo"], c["boot_hi"], c["t_lo"], c["t_hi"], c["wilcoxon_p"], c["W"], c["T"], c["L"], c["noninferior_vs_margin_m003"]))

desc = {}
for k in ["FA3", "U", "E", "F", "S2"]:
    f1 = np.array([x[f"{k}_f1"] for x in rowsout])
    prec = np.array([x[f"{k}_prec"] for x in rowsout])
    rec = np.array([x[f"{k}_rec"] for x in rowsout])
    dup = np.array([x[f"{k}_dup"] or 0.0 for x in rowsout])
    nt = np.array([x[f"{k}_ntok"] or 0 for x in rowsout], dtype=float)
    cap = sum(1 for x in rowsout if x[f"{k}_hit_cap"])
    eos = sum(1 for x in rowsout if (x[f"{k}_finished"] and not x[f"{k}_hit_cap"]))
    desc[k] = dict(n=len(f1), mean_f1=float(f1.mean()), sd_f1=float(f1.std(ddof=1)),
                   mean_prec=float(prec.mean()), mean_rec=float(rec.mean()),
                   mean_dup=float(dup.mean()), cases_dup_gt0=int((dup > 0).sum()),
                   eos=eos, hit_cap=cap, mean_ntok=float(nt.mean()), median_ntok=float(np.median(nt)))
    print(k, {x: (round(v, 4) if isinstance(v, float) else v) for x, v in desc[k].items()})

pertask = {}
for task in ["long_listmv48_524288", "long_listmvn48_524288"]:
    sub = [x for x in rowsout if x["task"] == task]
    for a, b in [("F", "FA3"), ("F", "U"), ("F", "E")]:
        d = np.array([x[f"{a}_f1"] - x[f"{b}_f1"] for x in sub])
        pertask[f"{task}:{a}-{b}"] = dict(n=len(d), mean=float(d.mean()))
        print(task, a, "-", b, "n=%d mean=%+.4f" % (len(d), d.mean()))

os.makedirs(OUT, exist_ok=True)
fields = list(rowsout[0].keys())
with open(os.path.join(OUT, "quality_524k_paired.csv"), "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=fields)
    wr.writeheader()
    for x in rowsout:
        wr.writerow(x)

missing_row = {"case_id": "long_listmvn48_524288|7031",
               "in_lq_fa3": "7031" in " ".join(by["FA3"].keys()) or "long_listmvn48_524288|7031" in by["FA3"],
               "in_dcorr_E": "long_listmvn48_524288|7031" in by["E"],
               "in_protect_F": "long_listmvn48_524288|7031" in by["F"],
               "in_protect_S2": "long_listmvn48_524288|7031" in by["S2"]}
print("missing case:", missing_row)

summary = dict(contrasts=contrasts, descriptive=desc, per_task=pertask, defects=defects,
               duplicates=dups, control_B_vs_U_token_mismatch=ctrl_mismatch,
               not_in_protect=not_in_protect, missing_case=missing_row, margin=MARGIN,
               bootstrap=dict(n=BOOT_N, seed=SEED, unit="prompt (case_id)"))
with open(os.path.join(OUT, "p0_quality_summary.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2, default=float)
print("defects (stored item_f1 vs recomputed):", len(defects))
for d_ in defects[:20]:
    print("  ", d_)
