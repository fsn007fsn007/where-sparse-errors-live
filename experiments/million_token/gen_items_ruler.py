import argparse, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pinpoint.tasks import case_plan as C
from pinpoint.tasks import long_items_1m as D

BUDGET = 1048576
MAX_NEW = 1024
RESIDUE = 20
FILLER = " and"
TASKS = [("niah_single_1", 2), ("niah_multikey_1", 2), ("niah_multivalue", 2)]
DOC0 = 3100


def tune(prompt, count_full, budget=BUDGET):
    cut = prompt.rfind("\nWhat ") + 1
    if cut <= 0:
        raise SystemExit("question marker not found")
    body, question = prompt[:cut], prompt[cut:]
    n0 = count_full(prompt)
    k = (RESIDUE - n0) % 512
    for _ in range(12):
        cand = body + (FILLER.strip() + FILLER * (k - 1) + "\n" if k > 0 else "") + question
        n = count_full(cand)
        if n % 512 == RESIDUE and n <= budget:
            return cand, n, k
        k = max(0, k + ((RESIDUE - n) % 512 if (RESIDUE - n) % 512 < 256 else (RESIDUE - n) % 512 - 512))
    raise SystemExit(f"could not tune n0 {n0} (k {k})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruler-out", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--overlap-ref", required=True)
    ap.add_argument("--long-manifest", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    count_full = lambda p: len(tok(C.render_no_think(tok, p), add_special_tokens=False).input_ids)
    ref = json.load(open(a.overlap_ref, encoding="utf-8"))
    long_m = json.load(open(a.long_manifest, encoding="utf-8"))
    long_sha = {c["prompt_sha256"]: c["case_id"] for c in long_m["cases"]}
    rows, cases, bad = [], [], []
    doc = DOC0
    for base, count in TASKS:
        recs = [json.loads(l) for l in open(os.path.join(a.ruler_out, base, "validation.jsonl"), encoding="utf-8") if l.strip()]
        for idx in range(count):
            r = recs[idx]
            prompt, k0 = r["input"], None
            cand, n, k = tune(prompt, count_full)
            if not D.tail_ok(n, MAX_NEW) or n > BUDGET or n < BUDGET - 4096:
                raise SystemExit(f"{base}[{idx}]: gate failed n {n}")
            task = C.ruler_item_task(base, BUDGET)
            sha = C.sha256_text(cand)
            outputs = [str(x) for x in r["outputs"]]
            ref_text = ", ".join(outputs)
            ref_tokens = len(tok(ref_text, add_special_tokens=False).input_ids)
            fam = "T2" if base in C.HARD_TASKS else "T1"
            row = {"task": task, "doc_id": doc, "case_id": f"MILLION-{BUDGET}-{base}-{doc}", "family": fam, "prompt": cand,
                   "prompt_hash": sha, "target": str(outputs), "reference": ref_text, "reference_items": None,
                   "prompt_tokens": n, "reference_tokens": ref_tokens, "ruler_base": base, "ruler_index": idx, "length": BUDGET}
            if sha in long_sha: bad.append(f"{row['case_id']} equals long {long_sha[sha]}")
            if sha in ref.get("sha256", {}): bad.append(f"{row['case_id']}: sha equals {ref['sha256'][sha]}")
            if f"{task}|{doc}" in ref.get("keys", {}): bad.append(f"{row['case_id']}: key equals ref")
            rows.append(row)
            cases.append(dict(case_id=row["case_id"], task=task, doc_id=doc, family=fam, prompt_sha256=sha, prompt_tokens=n,
                              reference_tokens=ref_tokens, filler_words=k, n0_mod_512=n % 512, ruler_base=base, ruler_index=idx,
                              raw_length=r["length"]))
            print(f"[ruler1m] {row['case_id']} n0 {n} n0%512 {n % 512} filler {k} ref {ref_tokens} sha {sha[:16]}", flush=True)
            doc += 1
    if bad:
        print("[ruler1m] OVERLAP/DUP:\n  " + "\n  ".join(bad)); return 6
    items = os.path.join(a.out, "items_ruler_1m.jsonl")
    with open(items, "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(dict(budget=BUDGET, max_new=MAX_NEW, cases=cases, items_sha256=C.sha256_file(items), seed=20261130,
                   generator="RULER niah.py via million_token/ruler_samples.py (pinned db43f92f)", zero_overlap=True),
              open(os.path.join(a.out, "manifest_ruler_1m.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
