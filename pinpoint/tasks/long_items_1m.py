"""Long-answer prompts at 1,048,576 tokens."""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pinpoint.tasks import case_plan as C
from pinpoint.tasks import list_task_generator as G

LENGTH = 1048576
LEAN_CAP = 1050624
TAIL_MAX = 1600
TAIL_BLOCK = 512
RESIDUE = 20
FILLER = " and"
NN = chr(10) * 2
DEFAULT_CASES = "long_listmvn48_524288|2000,long_listmv48_524288|2001"


def new_task(list_task, budget):
    return list_task.replace("_524288", f"_{budget}")


def overlap_problems(cases, ref):
    bad, seen = [], set()
    for c in cases:
        keys = {f"{c['task']}|{c['doc_id']}", f"{c['list_task']}|{c['doc_id']}"}
        if c["prompt_sha256"] in seen:
            bad.append(f"duplicate prompt inside M1: {c['task']}|{c['doc_id']}")
        seen.add(c["prompt_sha256"])
        if c["prompt_sha256"] in ref.get("sha256", {}):
            bad.append(f"{c['task']}|{c['doc_id']}: prompt sha256 equals {ref['sha256'][c['prompt_sha256']]}")
        for k in sorted(keys):
            if k in ref.get("keys", {}):
                bad.append(f"{k}: (task, doc_id) equals {ref['keys'][k]}")
    return bad


def tail_ok(n0, max_new):
    lo = max(((n0 - 1 - 512 + 1) // TAIL_BLOCK) * TAIL_BLOCK, 4)
    return (n0 - lo) + max_new + 2 <= TAIL_MAX


def tune_length(prompt, count_full, budget, residue=RESIDUE):
    cut = prompt.rfind(NN) + 2
    body, question = prompt[:cut], prompt[cut:]
    n0 = count_full(prompt)
    k = (residue - n0) % 512
    for _ in range(12):
        cand = body + (FILLER.strip() + FILLER * (k - 1) + NN if k > 0 else "") + question
        n = count_full(cand)
        if n % 512 == residue and n <= budget:
            return cand, n, k
        k = max(0, k + ((residue - n) % 512 if (residue - n) % 512 < 256 else (residue - n) % 512 - 512))
    raise SystemExit(f"[m1] could not tune the prompt length to n % 512 == {residue} (last n {n}, k {k})")


def build_rows(case_specs, paragraphs, forb, count_doc, count_full, budget, max_new):
    rows, cases = [], []
    for list_task, doc in case_specs:
        res = G.build_case(list_task, doc, paragraphs, count_doc, count_full, budget=budget - 511, forbidden=forb)
        res["prompt"], res["prompt_tokens"], k_fill = tune_length(res["prompt"], count_full, budget)
        if not tail_ok(res["prompt_tokens"], max_new) or res["prompt_tokens"] < budget - 4096 - 512:
            raise SystemExit(f"[m1] {list_task}|{doc}: tail check or band failed for n0 {res['prompt_tokens']}")
        if res["prompt_tokens"] + max_new > LEAN_CAP:
            raise SystemExit(f"[m1] {list_task}|{doc}: prompt {res['prompt_tokens']} + max_new {max_new} > LEAN_CAP {LEAN_CAP}")
        task = new_task(list_task, budget)
        sha = C.sha256_text(res["prompt"])
        row = {"task": task, "doc_id": doc, "case_id": f"M1-{budget}-{res['family']}-{doc}", "family": res["family"], "prompt": res["prompt"],
               "prompt_hash": sha, "target": repr(res["reference_items"]), "reference": res["reference"], "reference_items": res["reference_items"],
               "prompt_tokens": res["prompt_tokens"], "reference_tokens": res["reference_tokens"], "ruler_base": None, "ruler_index": None, "length": budget}
        rows.append(row)
        cases.append({"case_id": row["case_id"], "task": task, "list_task": list_task, "doc_id": doc, "family": res["family"], "prompt_sha256": sha,
                      "prompt_tokens": res["prompt_tokens"], "reference_tokens": res["reference_tokens"], "n_items": res["n_items"],
                      "n_sentences": res["n_sentences"], "haystack_paragraphs": res["haystack_paragraphs"], "haystack_start": res["haystack_start"],
                      "retry_rounds": res["retry_rounds"], "case_seed": res["case_seed"], "detail": res["detail"], "length_tune_filler_words": k_fill,
                      "n0_mod_512": res["prompt_tokens"] % 512})
        print(f"[m1] {task}|{doc}: prompt {res['prompt_tokens']} tokens, reference {res['reference_tokens']}, paragraphs {res['haystack_paragraphs']}, rounds {res['retry_rounds']}, filler words {k_fill}, n0 % 512 = {res['prompt_tokens'] % 512}", flush=True)
    return rows, cases


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--items", required=True); ap.add_argument("--overlap-ref", required=True)
    ap.add_argument("--budget", type=int, default=LENGTH); ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--cases", default=DEFAULT_CASES)
    a = ap.parse_args(argv)
    sha = C.sha256_file(a.src)
    if sha != C.INFBENCH_SHA256:
        print(f"[m1] source sha256 {sha} != pinned {C.INFBENCH_SHA256}. Stop."); return 2
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    count_doc = lambda t: len(tok(t, add_special_tokens=False).input_ids)
    count_full = lambda p: len(tok(C.render_no_think(tok, p), add_special_tokens=False).input_ids)
    t0 = time.time()
    paragraphs = G.load_paragraphs(a.src); forb = G.forbidden_numbers(paragraphs)
    print(f"[m1] {len(paragraphs)} paragraphs ({sum(len(p) for p in paragraphs)} chars), {len(forb)} forbidden numbers", flush=True)
    specs = [(c.split("|")[0], int(c.split("|")[1])) for c in a.cases.split(",") if c]
    rows, cases = build_rows(specs, paragraphs, forb, count_doc, count_full, a.budget, a.max_new)
    ref = json.load(open(a.overlap_ref, encoding="utf-8"))
    bad = overlap_problems(cases, ref)
    os.makedirs(a.out, exist_ok=True)
    with open(a.items + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(a.items + ".tmp", a.items)
    C.write_json_atomic(os.path.join(a.out, "manifest_m1.json"), {
        "source": C.INFBENCH_REPO + "/" + C.INFBENCH_FILE, "source_sha256": sha, "budget": a.budget, "seed": C.LONG_LONG_SEED, "max_new": a.max_new,
        "cases": cases, "items_sha256": C.sha256_file(a.items), "tokenizer_dir": a.tokenizer, "tokenizer_revision": C.MODEL_REVISION,
        "n_paragraphs": len(paragraphs), "gen_seconds": round(time.time() - t0, 1),
        "overlap": dict(checked_against=ref.get("sources"), n_ref_prompts=len(ref.get("sha256", {})), n_ref_keys=len(ref.get("keys", {})), problems=bad, zero_overlap=not bad)})
    if bad:
        print("[m1] OVERLAP, STOP:\n  " + "\n  ".join(bad)); return 6
    print(f"[m1] zero overlap against {len(ref.get('sha256', {}))} reference prompts and {len(ref.get('keys', {}))} keys; wrote {len(rows)} rows", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
