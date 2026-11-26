import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.environ.get("PINPOINT_CODE_DIR_LOCAL", os.path.join(os.environ.get("PINPOINT_ROOT", "."), "code"))
sys.path.insert(0, CODE)
from pinpoint.tasks import case_plan as C
from pinpoint.tasks import list_task_generator as G

ROOT = 20261125
PLAN = [
    (C.L1_TASK, 8101, "long"), (C.L1_TASK, 8201, "long"), (C.L1_TASK, 8301, "long"),
    (C.L1N_TASK, 8401, "long"), (C.L1N_TASK, 8501, "long"), (C.L1N_TASK, 8601, "long"),
    (C.L1_TASK, 8701, "control"), (C.L1N_TASK, 8801, "control"),
]


def p3_seed(task, doc):
    return int.from_bytes(hashlib.sha256(f"{bytes.fromhex('503343415553414c').decode()}|{ROOT}|{task}|{int(doc)}".encode()).digest()[:8], "big")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--overlap-ref", required=True); ap.add_argument("--lq-manifest", required=True)
    a = ap.parse_args(argv)
    sha = C.sha256_file(a.src)
    if sha != C.INFBENCH_SHA256:
        print(f"[p3] source sha256 {sha} != pinned. Stop."); return 2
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
    for task, doc, role in PLAN:
        seed = p3_seed(task, doc)
        res = G.build_case(task, doc, paragraphs, count_doc, count_full, budget=C.RULER_LEN, forbidden=forb, seed=seed)
        row = {"task": task, "doc_id": doc, "role": role, "case_id": f"P3CAUSAL-{res['family']}-{doc}", "family": res["family"],
               "prompt": res["prompt"], "prompt_hash": C.sha256_text(res["prompt"]), "target": repr(res["reference_items"]),
               "reference": res["reference"], "reference_items": res["reference_items"], "prompt_tokens": res["prompt_tokens"],
               "reference_tokens": res["reference_tokens"], "ruler_base": None, "ruler_index": None}
        rows.append(row)
        cases.append({"case_id": row["case_id"], "task": task, "doc_id": doc, "role": role, "family": res["family"],
                      "prompt_sha256": row["prompt_hash"], "prompt_tokens": res["prompt_tokens"], "reference_tokens": res["reference_tokens"],
                      "n_items": res["n_items"], "haystack_start": res["haystack_start"], "case_seed": seed})
        print(f"[p3] {case_id_short(task, doc)}: tokens {res['prompt_tokens']}, ref {res['reference_tokens']} ({time.time() - t0:.0f}s)", flush=True)
    ref = json.load(open(a.overlap_ref, encoding="utf-8"))
    d2 = json.load(open(a.lq_manifest, encoding="utf-8"))
    long_sha = {c["prompt_sha256"]: c["case_id"] for c in d2["cases"]}
    long_keys = {f"{c['task']}|{c['doc_id']}" for c in d2["cases"]}
    bad, seen = [], set()
    for c in cases:
        s = c["prompt_sha256"]
        if s in seen: bad.append(f"duplicate inside P3: {c['case_id']}")
        seen.add(s)
        if s in ref.get("sha256", {}): bad.append(f"{c['case_id']}: equals earlier prompt {ref['sha256'][s]}")
        if s in long_sha: bad.append(f"{c['case_id']}: equals LQ {long_sha[s]}")
        k = f"{c['task']}|{c['doc_id']}"
        if k in ref.get("keys", {}) or k in long_keys: bad.append(f"{k}: key used earlier")
    with open(os.path.join(a.out, "items_p3causal.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    C.write_json_atomic(os.path.join(a.out, "manifest_p3causal.json"), {
        "source_sha256": sha, "root_seed": ROOT, "n_cases": len(cases), "items_sha256": C.sha256_file(os.path.join(a.out, "items_p3causal.jsonl")),
        "tokenizer_revision": C.MODEL_REVISION, "cases": cases,
        "overlap": dict(n_ref_prompts=len(ref.get("sha256", {})), n_lq_prompts=len(long_sha), problems=bad, zero_overlap=not bad)})
    if bad:
        print("[p3] OVERLAP, STOP:\n  " + "\n  ".join(bad)); return 6
    print(f"[p3] zero overlap; wrote {len(rows)} rows", flush=True)
    return 0


def case_id_short(task, doc):
    return f"{task}|{doc}"


if __name__ == "__main__":
    sys.exit(main())
