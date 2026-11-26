import argparse, hashlib, json, os, sys, time
CODE = os.environ.get("PINPOINT_CODE_DIR_LOCAL", os.path.join(os.environ.get("PINPOINT_ROOT", "."), "code"))
sys.path.insert(0, CODE)
from pinpoint.tasks import case_plan as C
from pinpoint.tasks import list_task_generator as G

ROOT = 20261126
E3_OFFSET = 200000
B262 = 262144


def plan_for(which):
    e1 = [((C.L1_TASK if (i % 2 == 1) else C.L1N_TASK), 14000 + i) for i in range(1, 33)]
    if which == "e1":
        return [(t, d, d, C.RULER_LEN) for t, d in e1]
    if which == "e3":
        return [(t, d + E3_OFFSET, d, B262) for t, d in e1[:16]]
    if which == "smoke":
        return [(C.L1_TASK, 19101, 19101, C.RULER_LEN)]
    if which == "smoke262":
        return [(C.L1_TASK, 19101 + E3_OFFSET, 19101, B262)]
    raise SystemExit("unknown set " + which)


def swap_seed(task, doc):
    return int.from_bytes(hashlib.sha256(f"{bytes.fromhex('4f424a').decode()}|{ROOT}|{task}|{int(doc)}".encode()).digest()[:8], "big")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=["e1", "e3", "smoke", "smoke262"])
    ap.add_argument("--src", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--overlap-ref", required=True); ap.add_argument("--lq-manifest", required=True); ap.add_argument("--p3-manifest", required=True)
    ap.add_argument("--r2-manifest", required=True); ap.add_argument("--extra-manifests", default="", help="comma list of more manifests whose prompts / keys are excluded (large_model curves / estimate / smoke, and E1 when generating E3 is NOT an overlap)"); ap.add_argument("--r1-items", required=True); ap.add_argument("--control-manifest", required=True)
    a = ap.parse_args(argv)
    sha = C.sha256_file(a.src)
    if sha != C.INFBENCH_SHA256:
        print(f"[items] source sha256 {sha} != pinned. Stop."); return 2
    try:
        from transformers import AutoTokenizer
    except Exception:
        from transformers import PreTrainedTokenizerFast as AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    count_doc = lambda t: len(tok(t, add_special_tokens=False).input_ids)
    count_full = lambda p: len(tok(C.render_no_think(tok, p), add_special_tokens=False).input_ids)
    paragraphs = G.load_paragraphs(a.src); forb = G.forbidden_numbers(paragraphs)
    os.makedirs(a.out, exist_ok=True)
    budget = B262 if a.set in ("e3", "smoke262") else C.RULER_LEN
    rows, cases = [], []
    t0 = time.time()
    for task, doc, sdoc, bud in plan_for(a.set):
        seed = swap_seed(task, sdoc)
        res = G.build_case(task, sdoc, paragraphs, count_doc, count_full, budget=bud, forbidden=forb, seed=seed)
        row = {"task": task, "doc_id": doc, "role": "long", "case_id": f"SW-{res['family']}-{doc}", "family": res["family"],
               "prompt": res["prompt"], "prompt_hash": C.sha256_text(res["prompt"]), "target": repr(res["reference_items"]),
               "reference": res["reference"], "reference_items": res["reference_items"], "prompt_tokens": res["prompt_tokens"],
               "reference_tokens": res["reference_tokens"], "ruler_base": None, "ruler_index": None}
        rows.append(row)
        cases.append({"case_id": row["case_id"], "task": task, "doc_id": doc, "role": "long", "family": res["family"],
                      "prompt_sha256": row["prompt_hash"], "prompt_tokens": res["prompt_tokens"], "reference_tokens": res["reference_tokens"],
                      "n_items": res["n_items"], "haystack_start": res["haystack_start"], "case_seed": seed, "seed_doc": sdoc})
        print(f"[items] {task}|{doc}: tokens {res['prompt_tokens']}, ref {res['reference_tokens']} ({time.time() - t0:.0f}s)", flush=True)
    ref = json.load(open(a.overlap_ref, encoding="utf-8"))
    d2 = json.load(open(a.lq_manifest, encoding="utf-8"))
    p3 = json.load(open(a.p3_manifest, encoding="utf-8"))
    r2 = json.load(open(a.r2_manifest, encoding="utf-8"))
    ct = json.load(open(a.control_manifest, encoding="utf-8"))
    r1 = [json.loads(l) for l in open(a.r1_items, encoding="utf-8") if l.strip()]
    ex = [json.load(open(x, encoding="utf-8")) for x in a.extra_manifests.split(",") if x]
    other_sha = {c["prompt_sha256"]: c["case_id"] for m in (d2, p3, r2, ct, *ex) for c in m["cases"]}
    other_sha.update({C.sha256_text(r["prompt"]): "LONGANS1M-" + str(r.get("case_id", r.get("doc_id"))) for r in r1})
    other_keys = {f"{c['task']}|{c['doc_id']}" for m in (d2, p3, r2, ct, *ex) for c in m["cases"]} | {f"{r['task']}|{r['doc_id']}" for r in r1}
    bad, seen = [], set()
    for c in cases:
        s = c["prompt_sha256"]
        if s in seen: bad.append(f"duplicate inside {a.set}: {c['case_id']}")
        seen.add(s)
        if s in ref.get("sha256", {}): bad.append(f"{c['case_id']}: equals earlier prompt {ref['sha256'][s]}")
        if s in other_sha: bad.append(f"{c['case_id']}: equals {other_sha[s]}")
        k = f"{c['task']}|{c['doc_id']}"
        if k in ref.get("keys", {}) or k in other_keys: bad.append(f"{k}: key used earlier")
    name = f"{a.set}_items.jsonl"
    with open(os.path.join(a.out, name), "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    keys = [f"{r['task']}|{r['doc_id']}" for r in rows]
    C.write_json_atomic(os.path.join(a.out, f"{a.set}_GROUPS.json"), {"rule": f"LAYER_MATCHED {a.set}: cids are task|doc.", "groups": {"ALL": keys}})
    C.write_json_atomic(os.path.join(a.out, f"manifest_{a.set}.json"), {
        "source_sha256": sha, "root_seed": ROOT, "set": a.set, "budget": budget, "n_cases": len(cases), "items_sha256": C.sha256_file(os.path.join(a.out, name)),
        "tokenizer_revision": C.MODEL_REVISION, "cases": cases,
        "overlap": dict(n_ref_prompts=len(ref.get("sha256", {})), n_other_prompts=len(other_sha),
                        checked_against=["LONG_OVERLAP_REF", "LQ 65", "replication 8", "SwapTrial 4", "LongAns1M 4", "CONTROL 8", "large_model curves 8 / estimate 32 / smoke 1 (via --extra-manifests)"], problems=bad, zero_overlap=not bad)})
    if bad:
        print("[items] OVERLAP, STOP:\n  " + "\n  ".join(bad)); return 6
    print(f"[items] zero overlap; wrote {len(rows)} rows to {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
