import json, os, sys
R = os.path.join(os.environ.get("PINPOINT_ROOT", "."), "engine")
CASES = ["long_listmvn48_524288_26", "long_listmv48_524288_44", "long_listmv48_524288_4"]


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.isfile(p) else []


def first_div(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def cell(rs, mode, arm):
    return next((r for r in rs if r.get("kind") == "arm" and r.get("prefill_mode") == mode and r.get("arm") == arm and "error" not in r), None)


out = {}
for c in CASES:
    rs = rows(os.path.join(R, "whole_request_run", "out", c, "wholereq_rows.jsonl"))
    pp = rows(os.path.join(R, "pp_run", "out", c, "pp_rows.jsonl"))
    pre = {r["mode"]: r for r in rs if r.get("kind") == "prefill"}
    base, new = cell(rs, "exact", "dense_FA3"), cell(rs, "v3", "fast_big96_R16")
    d = dict(case=c)
    if not (base and new):
        out[c] = dict(case=c, error="missing cells"); continue
    for tag, x in (("base", base), ("new", new)):
        d[tag] = dict(prefill_s=x["prefill_ms_warm"] / 1e3, ms_tok_steady=x["ms_per_token_warm"], ms_tok_charged=x["ms_per_token_charged_once"], ntok=x["ntok"],
                      hit_cap=x["hit_cap"], f1=x["item_f1"], req_s=x["T_request_warm_ms"] / 1e3, req_charged_s=x["T_request_charged_once_ms"] / 1e3,
                      distinct=x["items_distinct"], total=x["items_total"], dup_rate=x["dup_rate"], capture_ms=x["capture_once_ms"], arm=x["arm"], mode=x["prefill_mode"])
    ident = {}
    for (m_new, arm) in (("v3", "fast_big96_R16"), ("v3", "dense_FA3"), ("exact", "fast_big96_R16"), ("exact", "dense_FA3")):
        a = cell(rs, m_new, arm)
        if not a:
            continue
        for m_old in ("pp", "exact"):
            b = next((r for r in pp if r.get("prefill_mode") == m_old and r.get("arm") == arm and "token_ids" in r and "error" not in r), None)
            if b:
                ident[f"wholereq[{m_new}/{arm}] vs pp_run[{m_old}/{arm}]"] = dict(equal=a["token_ids"] == b["token_ids"], first_div=first_div(a["token_ids"], b["token_ids"]),
                                                                           n_wholereq=len(a["token_ids"]), n_pp=len(b["token_ids"]))
    d["identity"] = ident
    d["prefill_exact_s"] = pre.get("exact", {}).get("prefill_ms", 0) / 1e3
    d["prefill_v3_s"] = pre.get("v3", {}).get("prefill_ms", 0) / 1e3
    d["prefill_v3_counts"] = pre.get("v3", {}).get("prefill_v3", {}).get("counts")
    out[c] = d
ok = [out[c] for c in CASES if "base" in out[c]]
mean = lambda k, t: sum(x[t][k] for x in ok) / len(ok)
summ = {}
if ok:
    for t in ("base", "new"):
        summ[t] = {k: mean(k, t) for k in ("prefill_s", "ms_tok_steady", "ms_tok_charged", "ntok", "f1", "req_s", "req_charged_s", "distinct", "total", "dup_rate")}
    summ["speedup"] = dict(prefill=summ["base"]["prefill_s"] / summ["new"]["prefill_s"], decode_steady=summ["base"]["ms_tok_steady"] / summ["new"]["ms_tok_steady"],
                           decode_charged=summ["base"]["ms_tok_charged"] / summ["new"]["ms_tok_charged"], request=summ["base"]["req_s"] / summ["new"]["req_s"],
                           request_charged=summ["base"]["req_charged_s"] / summ["new"]["req_charged_s"],
                           per_case_request=[x["base"]["req_s"] / x["new"]["req_s"] for x in ok], per_case_request_charged=[x["base"]["req_charged_s"] / x["new"]["req_charged_s"] for x in ok])
    summ["saved_s"] = dict(prefill=summ["base"]["prefill_s"] - summ["new"]["prefill_s"], request=summ["base"]["req_s"] - summ["new"]["req_s"])
json.dump(dict(cases=out, means=summ), open(os.path.join(R, "whole_request_run", "wholereq_summary.json"), "w"), indent=1)
print("| case | arm | prefill s | ms/tok steady | ms/tok charged | tokens | cap | F1 | distinct/total | dup | request s (steady) | request s (charged) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for c in CASES:
    x = out[c]
    if "base" not in x:
        print(f"| {c} | MISSING |"); continue
    for t, lab in (("base", "exact + dense"), ("new", "v3 + fast_big96_R16")):
        y = x[t]
        print(f"| {c} | {lab} | {y['prefill_s']:.2f} | {y['ms_tok_steady']:.2f} | {y['ms_tok_charged']:.2f} | {y['ntok']} | {y['hit_cap']} | {y['f1']:.3f} | {y['distinct']}/{y['total']} | {y['dup_rate']:.3f} | {y['req_s']:.1f} | {y['req_charged_s']:.1f} |")
if ok:
    print("\nMEANS", json.dumps(summ, indent=1))
for c in CASES:
    print("\nIDENTITY", c, json.dumps(out[c].get("identity"), indent=0))
