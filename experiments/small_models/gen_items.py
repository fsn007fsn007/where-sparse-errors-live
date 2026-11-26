import argparse, hashlib, json, os, sys, time
CODE = os.environ.get("PINPOINT_CODE_DIR_LOCAL", os.path.join(os.environ.get("PINPOINT_ROOT", "."), "code"))
sys.path.insert(0, CODE)
from pinpoint.tasks import case_plan as C
from pinpoint.tasks import list_task_generator as G

ROOT = 20261125
SUFFIX = "\n\nAnswer:"
CTX = 4096
DOC0 = 31000


def plan():
    return [(C.L1_TASK, DOC0 + i) for i in range(1, 9)] + [(C.L1N_TASK, DOC0 + 100 + i) for i in range(1, 9)]


def hybtrf_seed(task, doc):
    return int.from_bytes(hashlib.sha256(f"{bytes.fromhex('485654').decode()}|{ROOT}|{task}|{int(doc)}".encode()).digest()[:8], "big")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tok", default="nvidia/Nemotron-H-4B-Base-8K")
    a = ap.parse_args(argv)
    sha = C.sha256_file(a.src)
    if sha != C.INFBENCH_SHA256:
        print(f"[items] source sha256 {sha} != pinned. Stop."); return 2
    from transformers import AutoTokenizer
    paragraphs = G.load_paragraphs(a.src); forb = G.forbidden_numbers(paragraphs)
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tok)
    count_doc = lambda t: len(tok(t, add_special_tokens=False).input_ids)
    count_full = lambda p: len(tok(p + SUFFIX, add_special_tokens=False).input_ids)
    rows = []
    for task, doc in plan():
        res = G.build_case(task, doc, paragraphs, count_doc, count_full, budget=CTX, ref_min=100, ref_max=2000, forbidden=forb, min_slack=CTX // 6, seed=hybtrf_seed(task, doc))
        prompt = res["prompt"] + SUFFIX
        ids = tok(prompt, add_special_tokens=False).input_ids
        rows.append({"case_id": f"SW-nemo-{CTX}-{res['family']}-{doc}", "task": task, "doc_id": doc, "family": res["family"], "ctx": CTX, "model": "nemo",
                     "prompt": prompt, "prompt_sha256": C.sha256_text(prompt), "prompt_tokens": len(ids), "reference_items": res["reference_items"],
                     "n_items": res["n_items"], "case_seed": res["case_seed"]})
    fn = "swap_items_nemo_4096.jsonl"
    with open(os.path.join(a.out, fn), "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man = {"source_sha256": sha, "root_seed": ROOT, "suffix": SUFFIX, "tokenizer": a.tok, "files": {fn: {"sha256": C.sha256_file(os.path.join(a.out, fn)), "n": len(rows), "tokens": [r["prompt_tokens"] for r in rows]}}}
    C.write_json_atomic(os.path.join(a.out, "manifest_obj.json"), man)
    print(f"[items] {fn}: {len(rows)} prompts, tokens {min(r['prompt_tokens'] for r in rows)}..{max(r['prompt_tokens'] for r in rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
