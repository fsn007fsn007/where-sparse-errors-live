import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pinpoint.tasks import case_plan as C
from pinpoint.tasks import list_task_generator as G
from pinpoint.tasks import long_items_1m as D

SPECS = [("long_listmvn48_524288", 3000), ("long_listmvn48_524288", 3001), ("long_listmvn48_524288", 3002),
         ("long_listmv48_524288", 3003), ("long_listmv48_524288", 3004), ("long_listmv48_524288", 3005)]
BUDGET = 1048576
MAX_NEW = 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--overlap-ref", required=True)
    ap.add_argument("--m1-manifest", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sha = C.sha256_file(a.src)
    if sha != C.INFBENCH_SHA256:
        print(f"[fin] source sha {sha} != pinned"); return 2
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    count_doc = lambda t: len(tok(t, add_special_tokens=False).input_ids)
    count_full = lambda p: len(tok(C.render_no_think(tok, p), add_special_tokens=False).input_ids)
    paragraphs = G.load_paragraphs(a.src); forb = G.forbidden_numbers(paragraphs)
    rows, cases = D.build_rows(SPECS, paragraphs, forb, count_doc, count_full, BUDGET, MAX_NEW)
    for r in rows:
        r["case_id"] = r["case_id"].replace("M1-", "MILLION-")
    for c in cases:
        c["case_id"] = c["case_id"].replace("M1-", "MILLION-")
    ref = json.load(open(a.overlap_ref, encoding="utf-8"))
    bad = D.overlap_problems(cases, ref)
    m1 = json.load(open(a.m1_manifest, encoding="utf-8"))
    m1_sha = {c["prompt_sha256"]: c["case_id"] for c in m1["cases"]}
    m1_keys = {f"{c['task']}|{c['doc_id']}": c["case_id"] for c in m1["cases"]}
    for c in cases:
        if c["prompt_sha256"] in m1_sha: bad.append(f"{c['case_id']}: equals M1 {m1_sha[c['prompt_sha256']]}")
        if f"{c['task']}|{c['doc_id']}" in m1_keys: bad.append(f"{c['case_id']}: key equals M1")
    if bad:
        print("[fin] OVERLAP/DUP:\n  " + "\n  ".join(bad)); return 6
    items = os.path.join(a.out, "items_long_1m.jsonl")
    with open(items, "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(dict(source_sha256=sha, budget=BUDGET, max_new=MAX_NEW, cases=cases, items_sha256=C.sha256_file(items),
                   tokenizer_dir=a.tokenizer, overlap_ref=a.overlap_ref, m1_checked=True, zero_overlap=True),
              open(os.path.join(a.out, "manifest_long_1m.json"), "w"), indent=1)
    for c in cases:
        print(f"[fin] {c['case_id']} {c['task']}|{c['doc_id']} n0 {c['prompt_tokens']} n0%512 {c['n0_mod_512']} ref {c['reference_tokens']} sha {c['prompt_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
