import csv, glob, json, os, statistics
import numpy as np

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


lq = jl("lq/G*/out/G*/xvp_rows_G*.jsonl")
dcorr = jl("dcorr/G*/out/G*/corr_rows_G*.jsonl")
protect = jl("protect/G*/out/G*/protect_rows_G*.jsonl")
ARMS = {"FA3": (lq, "exact+dense_FA3"), "U": (lq, "pointpref+fast_big96_R16"),
        "E": (dcorr, "pointpref+Corr"), "F": (protect, "pointpref+CorrTriton")}
by = {a: {} for a in ARMS}
for a, (rows, cell) in ARMS.items():
    for r in rows:
        if r.get("cell") == cell:
            by[a][r["case_id"]] = r

with open(os.path.join(ROOT, "paper", "p0_quality_summary.json"), encoding="utf-8") as fh:
    qs = json.load(fh)
cases = sorted(set(by["F"]) & set(by["FA3"]) & set(by["U"]) & set(by["E"]))
assert len(cases) == 64, len(cases)

hdr = ["case_id", "arm", "host_group_src", "prefill_kind", "T_prefill_s", "decode_ms", "ntok",
       "ms_per_token_stored", "ms_per_token_check_decode_over_ntok_minus1", "ms_per_token_charged_stored",
       "T_total_request_s", "steady_p50_ms", "refresh_p50_ms", "refresh_count", "n_steps",
       "hit_cap", "finished"]
rows_out = []
mism = []
for c in cases:
    for a in ["FA3", "U", "E", "F"]:
        r = by[a][c]
        t = r.get("timing") or {}
        chk = r["decode_ms"] / (r["ntok"] - 1) if r.get("ntok", 0) > 1 else float("nan")
        if abs(chk - r["ms_per_token"]) > 1e-6 * max(1, abs(chk)):
            mism.append((c, a, "ms_per_token", r["ms_per_token"], chk))
        rows_out.append({
            "case_id": c, "arm": a, "host_group_src": r["_src"], "prefill_kind": r.get("prefill_kind"),
            "T_prefill_s": r.get("T_prefill"), "decode_ms": r.get("decode_ms"), "ntok": r.get("ntok"),
            "ms_per_token_stored": r.get("ms_per_token"), "ms_per_token_check_decode_over_ntok_minus1": chk,
            "ms_per_token_charged_stored": r.get("ms_per_token_charged"),
            "T_total_request_s": r.get("T_total_request"),
            "steady_p50_ms": t.get("steady_p50", None), "refresh_p50_ms": t.get("refresh_p50", None),
            "refresh_count": r.get("refresh_count"), "n_steps": t.get("n_steps"),
            "hit_cap": r.get("hit_cap"), "finished": r.get("finished")})

with open(os.path.join(OUT, "timing_524k.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=hdr)
    w.writeheader()
    for x in rows_out:
        w.writerow(x)


def agg(a, key):
    v = [x[key] for x in rows_out if x["arm"] == a and x[key] is not None]
    return (float(np.mean(v)), float(np.median(v)), len(v)) if v else (None, None, 0)


summary = {}
for a in ["FA3", "U", "E", "F"]:
    summary[a] = {k: agg(a, k) for k in ["T_prefill_s", "ms_per_token_stored", "T_total_request_s",
                                         "steady_p50_ms", "refresh_p50_ms", "decode_ms", "ntok"]}
    print(a, {k: (round(v[0], 3) if v[0] is not None else None, v[2]) for k, v in summary[a].items()})

def ratio(a, b, key):
    rs = []
    for c in cases:
        x = [r for r in rows_out if r["case_id"] == c and r["arm"] == a][0]
        y = [r for r in rows_out if r["case_id"] == c and r["arm"] == b][0]
        if x[key] and y[key]:
            rs.append(x[key] / y[key])
    return float(np.mean(rs)), len(rs)

ratios = {
    "F/FA3 prefill": ratio("F", "FA3", "T_prefill_s"),
    "F/FA3 ms_per_token": ratio("F", "FA3", "ms_per_token_stored"),
    "F/FA3 whole_request": ratio("F", "FA3", "T_total_request_s"),
    "U/FA3 prefill": ratio("U", "FA3", "T_prefill_s"),
    "U/FA3 ms_per_token": ratio("U", "FA3", "ms_per_token_stored"),
    "U/FA3 whole_request": ratio("U", "FA3", "T_total_request_s"),
    "F/U ms_per_token (both PointPref, different hosts)": ratio("F", "U", "ms_per_token_stored"),
    "E/U ms_per_token (both dcorr vs lq)": ratio("E", "U", "ms_per_token_stored"),
    "F/E ms_per_token (Triton vs eager, both protect/dcorr hosts)": ratio("F", "E", "ms_per_token_stored"),
    "F/E whole_request": ratio("F", "E", "T_total_request_s"),
}
for k, v in ratios.items():
    print("%-55s mean per-case ratio %.4f (n=%d)" % (k, v[0], v[1]))

groups = {}
for x in rows_out:
    groups.setdefault(x["arm"], set()).add(x["host_group_src"].split("/")[0] + "/" + x["host_group_src"].split("/")[1])
print("source groups per arm:", {k: sorted(v) for k, v in groups.items()})

same_pod = [g for g in groups["FA3"] if g in groups["F"]]
print("same run family FA3 vs F:", same_pod)

with open(os.path.join(OUT, "p0_timing_summary.json"), "w", encoding="utf-8") as fh:
    json.dump({"summary": summary, "ratios": {k: v for k, v in ratios.items()},
               "ms_per_token_definition_mismatches": mism[:50], "n_mismatches": len(mism),
               "groups": {k: sorted(v) for k, v in groups.items()}}, fh, indent=2, default=float)
print("ms_per_token definition mismatches (decode_ms/(ntok-1) vs stored):", len(mism))
for m in mism[:10]:
    print("  ", m)

dcorr_B = {r["case_id"]: r for r in dcorr if r.get("cell") == "pointpref+B"}
dcorr_V = {r["case_id"]: r for r in dcorr if r.get("cell") == "pointpref+Corr"}
lq_U = {r["case_id"]: r for r in lq if r.get("cell") == "pointpref+fast_big96_R16"}
def pair_ratio(num, den, key, keys):
    rs = [num[c][key] / den[c][key] for c in keys if num.get(c) and den.get(c) and num[c].get(key) and den[c].get(key)]
    return float(np.mean(rs)), len(rs)
same_pod = {
    "same host dcorr: Corr(eager)/B(uncorrected) ms_per_token": pair_ratio(dcorr_V, dcorr_B, "ms_per_token", cases),
    "same host dcorr: Corr(eager)/B T_total_request": pair_ratio(dcorr_V, dcorr_B, "T_total_request", cases),
    "repeat arm, different hosts: dcorr B / lq U ms_per_token": pair_ratio(dcorr_B, lq_U, "ms_per_token", cases),
    "repeat arm, different hosts: dcorr B / lq U T_total_request": pair_ratio(dcorr_B, lq_U, "T_total_request", cases),
}
for k, v in same_pod.items():
    print("%-68s mean per-case ratio %.4f (n=%d)" % (k, v[0], v[1]))
with open(os.path.join(OUT, "p0_timing_summary.json"), "r", encoding="utf-8") as fh:
    tj = json.load(fh)
tj["same_host_and_repeat_checks"] = same_pod
with open(os.path.join(OUT, "p0_timing_summary.json"), "w", encoding="utf-8") as fh:
    json.dump(tj, fh, indent=2, default=float)
