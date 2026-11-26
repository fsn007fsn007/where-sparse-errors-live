import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pinpoint.tasks import case_plan as C
from pinpoint.tasks import list_task_generator as G

ROOT_SEED = 20261123
N_GROUPS = 4
PLAN = ((C.L1N_TASK, 7000, 33), (C.L1_TASK, 7100, 32))


def lq_seed(task, doc):
    return int.from_bytes(hashlib.sha256(f"{bytes.fromhex('44324c51').decode()}|{ROOT_SEED}|{task}|{int(doc)}".encode()).digest()[:8], "big")


def deal(cases):
    g = {f"G{i + 1}": {C.L1_TASK: [], C.L1N_TASK: []} for i in range(N_GROUPS)}
    for task in (C.L1_TASK, C.L1N_TASK):
        mine = sorted(d for t, d in cases if t == task)
        for k, d in enumerate(mine):
            g[f"G{k % N_GROUPS + 1}"][task].append(d)
    out = {}
    for name, per in g.items():
        a, b, seq = per[C.L1_TASK], per[C.L1N_TASK], []
        for i in range(max(len(a), len(b))):
            if i < len(a): seq.append(f"{C.L1_TASK}|{a[i]}")
            if i < len(b): seq.append(f"{C.L1N_TASK}|{b[i]}")
        out[name] = seq
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--overlap-ref", required=True)
    ap.add_argument("--only", default="", help="comma list of task|doc to build (test)")
    a = ap.parse_args(argv)
    sha = C.sha256_file(a.src)
    if sha != C.INFBENCH_SHA256:
        print(f"[lq] source sha256 {sha} != pinned. Stop."); return 2
    try:
        from transformers import AutoTokenizer
    except Exception:
        from transformers import PreTrainedTokenizerFast as AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    count_doc = lambda t: len(tok(t, add_special_tokens=False).input_ids)
    count_full = lambda p: len(tok(C.render_no_think(tok, p), add_special_tokens=False).input_ids)
    paragraphs = G.load_paragraphs(a.src); forb = G.forbidden_numbers(paragraphs)
    print(f"[lq] {len(paragraphs)} paragraphs, {len(forb)} forbidden numbers", flush=True)
    specs = [(t, d + i) for t, d, n in PLAN for i in range(n)]
    if a.only:
        keep = set(a.only.split(",")); specs = [s for s in specs if f"{s[0]}|{s[1]}" in keep]
    os.makedirs(a.out, exist_ok=True)
    rows, cases = [], []
    t0 = time.time()
    for task, doc in specs:
        seed = lq_seed(task, doc)
        res = G.build_case(task, doc, paragraphs, count_doc, count_full, budget=C.RULER_LEN, forbidden=forb, seed=seed)
        row = {"task": task, "doc_id": doc, "case_id": f"LQ-{res['family']}-{doc}", "family": res["family"], "prompt": res["prompt"],
               "prompt_hash": C.sha256_text(res["prompt"]), "target": repr(res["reference_items"]), "reference": res["reference"],
               "reference_items": res["reference_items"], "prompt_tokens": res["prompt_tokens"], "reference_tokens": res["reference_tokens"],
               "ruler_base": None, "ruler_index": None}
        rows.append(row)
        cases.append({"case_id": row["case_id"], "task": task, "doc_id": doc, "family": res["family"], "prompt_sha256": row["prompt_hash"],
                      "prompt_tokens": res["prompt_tokens"], "reference_tokens": res["reference_tokens"], "n_items": res["n_items"],
                      "haystack_start": res["haystack_start"], "case_seed": seed, "detail": res["detail"]})
        print(f"[lq] {task}|{doc}: tokens {res['prompt_tokens']}, ref {res['reference_tokens']}, rounds {res['retry_rounds']} ({time.time() - t0:.0f}s)", flush=True)
    ref = json.load(open(a.overlap_ref, encoding="utf-8"))
    bad, seen = [], set()
    for c in cases:
        if c["prompt_sha256"] in seen: bad.append(f"duplicate prompt inside LQ: {c['case_id']}")
        seen.add(c["prompt_sha256"])
        if c["prompt_sha256"] in ref.get("sha256", {}): bad.append(f"{c['case_id']}: prompt sha256 equals {ref['sha256'][c['prompt_sha256']]}")
        k = f"{c['task']}|{c['doc_id']}"
        if k in ref.get("keys", {}): bad.append(f"{k}: key equals {ref['keys'][k]}")
        if c["case_seed"] in {int.from_bytes(hashlib.sha256(f"{bytes.fromhex('4432').decode()}|{C.LONG_LONG_SEED}|{c['task']}|{d}".encode()).digest()[:8], 'big') for d in range(50)}:
            bad.append(f"{k}: seed equals a CARD2 case seed")
    groups = deal([(c["task"], c["doc_id"]) for c in cases])
    by = {f"{r['task']}|{r['doc_id']}": r for r in rows}
    for g, ids in groups.items():
        with open(os.path.join(a.out, f"items_lq_{g}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for i in ids:
                if i in by: f.write(json.dumps(by[i], ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "items_lq.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"rule": "cases of each type are dealt round-robin over 4 groups (group 1 gets the extra case); inside a group the types alternate, starting with long_listmv48 then long_listmvn48", "groups": groups}, open(os.path.join(a.out, "LQ_GROUPS.json"), "w"), indent=1)
    C.write_json_atomic(os.path.join(a.out, "manifest_lq.json"), {
        "source_sha256": sha, "root_seed": ROOT_SEED, "n_cases": len(cases), "items_sha256": C.sha256_file(os.path.join(a.out, "items_lq.jsonl")),
        "tokenizer_revision": C.MODEL_REVISION, "cases": cases, "groups": groups,
        "overlap": dict(n_ref_prompts=len(ref.get("sha256", {})), n_ref_keys=len(ref.get("keys", {})), problems=bad, zero_overlap=not bad)})
    if bad:
        print("[lq] OVERLAP, STOP:\n  " + "\n  ".join(bad)); return 6
    print(f"[lq] zero overlap; wrote {len(rows)} rows", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
