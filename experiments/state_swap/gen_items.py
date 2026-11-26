import argparse, hashlib, json, os, sys, time
CODE = os.environ.get("PINPOINT_CODE_DIR_LOCAL", os.path.join(os.environ.get("PINPOINT_ROOT", "."), "code"))
sys.path.insert(0, CODE)
from pinpoint.tasks import case_plan as C
from pinpoint.tasks import list_task_generator as G

ROOT = 20261125
PLAN = [(C.L1_TASK, 9301), (C.L1N_TASK, 9701), (C.L1_TASK, 9401), (C.L1N_TASK, 9801),
        (C.L1_TASK, 9501), (C.L1N_TASK, 9901), (C.L1_TASK, 9601), (C.L1N_TASK, 10001)]
HOSTS = {f"P{i + 1}": [f"{PLAN[2 * i][0]}|{PLAN[2 * i][1]}", f"{PLAN[2 * i + 1][0]}|{PLAN[2 * i + 1][1]}"] for i in range(4)}


def control_seed(task, doc):
    return int.from_bytes(hashlib.sha256(f"{bytes.fromhex('43544c').decode()}|{ROOT}|{task}|{int(doc)}".encode()).digest()[:8], "big")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--overlap-ref", required=True); ap.add_argument("--lq-manifest", required=True); ap.add_argument("--p3-manifest", required=True)
    ap.add_argument("--r2-manifest", required=True); ap.add_argument("--r1-items", required=True)
    a = ap.parse_args(argv)
    sha = C.sha256_file(a.src)
    if sha != C.INFBENCH_SHA256:
        print(f"[control] source sha256 {sha} != pinned. Stop."); return 2
    try:
        from transformers import AutoTokenizer
    except Exception:
        from transformers import PreTrainedTokenizerFast as AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    count_doc = lambda t: len(tok(t, add_special_tokens=False).input_ids)
    count_full = lambda p: len(tok(C.render_no_think(tok, p), add_special_tokens=False).input_ids)
    paragraphs = G.load_paragraphs(a.src); forb = G.forbidden_numbers(paragraphs)
    os.makedirs(a.out, exist_ok=True)
    rows, cases = [], []
    t0 = time.time()
    for task, doc in PLAN:
        seed = control_seed(task, doc)
        res = G.build_case(task, doc, paragraphs, count_doc, count_full, budget=C.RULER_LEN, forbidden=forb, seed=seed)
        row = {"task": task, "doc_id": doc, "role": "long", "case_id": f"CONTROL-{res['family']}-{doc}", "family": res["family"],
               "prompt": res["prompt"], "prompt_hash": C.sha256_text(res["prompt"]), "target": repr(res["reference_items"]),
               "reference": res["reference"], "reference_items": res["reference_items"], "prompt_tokens": res["prompt_tokens"],
               "reference_tokens": res["reference_tokens"], "ruler_base": None, "ruler_index": None}
        rows.append(row)
        cases.append({"case_id": row["case_id"], "task": task, "doc_id": doc, "role": "long", "family": res["family"],
                      "prompt_sha256": row["prompt_hash"], "prompt_tokens": res["prompt_tokens"], "reference_tokens": res["reference_tokens"],
                      "n_items": res["n_items"], "haystack_start": res["haystack_start"], "case_seed": seed})
        print(f"[control] {task}|{doc}: tokens {res['prompt_tokens']}, ref {res['reference_tokens']} ({time.time() - t0:.0f}s)", flush=True)
    ref = json.load(open(a.overlap_ref, encoding="utf-8"))
    d2 = json.load(open(a.lq_manifest, encoding="utf-8"))
    p3 = json.load(open(a.p3_manifest, encoding="utf-8"))
    r2 = json.load(open(a.r2_manifest, encoding="utf-8"))
    r1 = [json.loads(l) for l in open(a.r1_items, encoding="utf-8") if l.strip()]
    other_sha = {c["prompt_sha256"]: c["case_id"] for c in d2["cases"]}
    other_sha.update({c["prompt_sha256"]: c["case_id"] for c in p3["cases"]})
    other_sha.update({c["prompt_sha256"]: c["case_id"] for c in r2["cases"]})
    other_sha.update({C.sha256_text(r["prompt"]): "LONGANS1M-" + str(r.get("case_id", r.get("doc_id"))) for r in r1})
    other_keys = {f"{c['task']}|{c['doc_id']}" for m in (d2, p3, r2) for c in m["cases"]} | {f"{r['task']}|{r['doc_id']}" for r in r1}
    bad, seen = [], set()
    for c in cases:
        s = c["prompt_sha256"]
        if s in seen: bad.append(f"duplicate inside CONTROL: {c['case_id']}")
        seen.add(s)
        if s in ref.get("sha256", {}): bad.append(f"{c['case_id']}: equals earlier prompt {ref['sha256'][s]}")
        if s in other_sha: bad.append(f"{c['case_id']}: equals {other_sha[s]}")
        k = f"{c['task']}|{c['doc_id']}"
        if k in ref.get("keys", {}) or k in other_keys: bad.append(f"{k}: key used earlier")
    byk = {f"{r['task']}|{r['doc_id']}": r for r in rows}
    with open(os.path.join(a.out, "control_items.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for pn, keys in HOSTS.items():
        with open(os.path.join(a.out, f"control_items_{pn}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for k in keys: f.write(json.dumps(byk[k], ensure_ascii=False) + "\n")
    C.write_json_atomic(os.path.join(a.out, "CONTROL_GROUPS.json"), {"rule": "CONTROL: 8 predeclared prompts, 4 hosts x 2. Cids are task|doc.", "groups": HOSTS})
    C.write_json_atomic(os.path.join(a.out, "manifest_control.json"), {
        "source_sha256": sha, "root_seed": ROOT, "n_cases": len(cases), "items_sha256": C.sha256_file(os.path.join(a.out, "control_items.jsonl")),
        "tokenizer_revision": C.MODEL_REVISION, "cases": cases,
        "overlap": dict(n_ref_prompts=len(ref.get("sha256", {})), n_other_prompts=len(other_sha), checked_against=["LONG_OVERLAP_REF", "LQ 65", "replication 8", "SwapTrial 4", "LongAns1M 4"],
                        problems=bad, zero_overlap=not bad)})
    if bad:
        print("[control] OVERLAP, STOP:\n  " + "\n  ".join(bad)); return 6
    print(f"[control] zero overlap; wrote {len(rows)} rows", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
