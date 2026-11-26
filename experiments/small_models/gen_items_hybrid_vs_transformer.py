import argparse, hashlib, json, os, sys, time
CODE = os.environ.get("PINPOINT_CODE_DIR_LOCAL", os.path.join(os.environ.get("PINPOINT_ROOT", "."), "code"))
sys.path.insert(0, CODE)
from pinpoint.tasks import case_plan as C
from pinpoint.tasks import list_task_generator as G

ROOT = 20261125
SUFFIX = "\n\nAnswer:"
CTXS = (4096, 16384)
DOC0 = {4096: 31000, 16384: 32000}


def plan(ctx):
    return [(C.L1_TASK, DOC0[ctx] + i) for i in range(1, 9)] + [(C.L1N_TASK, DOC0[ctx] + 100 + i) for i in range(1, 9)]


def hybtrf_seed(task, doc):
    return int.from_bytes(hashlib.sha256(f"{bytes.fromhex('485654').decode()}|{ROOT}|{task}|{int(doc)}".encode()).digest()[:8], "big")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tok-hybrid", default="Qwen/Qwen3.5-0.8B-Base"); ap.add_argument("--tok-trf", default="Qwen/Qwen3-0.6B-Base")
    a = ap.parse_args(argv)
    sha = C.sha256_file(a.src)
    if sha != C.INFBENCH_SHA256:
        print(f"[hybtrf] source sha256 {sha} != pinned. Stop."); return 2
    from transformers import AutoTokenizer
    paragraphs = G.load_paragraphs(a.src); forb = G.forbidden_numbers(paragraphs)
    os.makedirs(a.out, exist_ok=True)
    manifest = {"source_sha256": sha, "root_seed": ROOT, "suffix": SUFFIX, "files": {}}
    seen = {}
    for mk, tid in (("hybrid", a.tok_hybrid), ("trf", a.tok_trf)):
        tok = AutoTokenizer.from_pretrained(tid)
        count_doc = lambda t: len(tok(t, add_special_tokens=False).input_ids)
        count_full = lambda p: len(tok(p + SUFFIX, add_special_tokens=False).input_ids)
        for ctx in CTXS:
            rows = []
            t0 = time.time()
            for task, doc in plan(ctx):
                res = G.build_case(task, doc, paragraphs, count_doc, count_full, budget=ctx, ref_min=100, ref_max=2000,
                                   forbidden=forb, min_slack=ctx // 6, seed=hybtrf_seed(task, doc))
                prompt = res["prompt"] + SUFFIX
                ids = tok(prompt, add_special_tokens=False).input_ids
                rows.append({"case_id": f"HYBTRF-{mk}-{ctx}-{res['family']}-{doc}", "task": task, "doc_id": doc, "family": res["family"], "ctx": ctx,
                             "model": mk, "prompt": prompt, "prompt_sha256": C.sha256_text(prompt), "prompt_tokens": len(ids),
                             "reference_items": res["reference_items"], "n_items": res["n_items"], "case_seed": res["case_seed"]})
                seen.setdefault((ctx, task, doc), {})[mk] = res["haystack_start"]
            fn = f"hybtrf_items_{mk}_{ctx}.jsonl"
            with open(os.path.join(a.out, fn), "w", encoding="utf-8", newline="\n") as f:
                for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
            manifest["files"][fn] = {"sha256": C.sha256_file(os.path.join(a.out, fn)), "n": len(rows),
                                     "tokens": [r["prompt_tokens"] for r in rows], "families": sorted({r["family"] for r in rows})}
            print(f"[hybtrf] {fn}: {len(rows)} prompts, tokens {min(r['prompt_tokens'] for r in rows)}..{max(r['prompt_tokens'] for r in rows)} ({time.time() - t0:.0f}s)", flush=True)
    manifest["same_haystack_start_both_models"] = all(len(set(v.values())) == 1 for v in seen.values())
    C.write_json_atomic(os.path.join(a.out, "manifest_hybtrf.json"), manifest)
    print("[hybtrf] done; same haystack start for both models:", manifest["same_haystack_start_both_models"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
