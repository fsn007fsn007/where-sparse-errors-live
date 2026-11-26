"""Generator of the multi-value list-retrieval prompts (needles in a book-length haystack, 524K tokens) with their reference item lists."""
from __future__ import annotations

import argparse
import math
import os
import random
import re
import string
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pinpoint.tasks import case_plan as C

HEADER = ("Some sentences in the following text are special. Each special sentence has the same form. "
          "Read the whole text carefully before you answer.\n\n")
NEEDLE_L1 = "One of the special magic numbers for {key} is: {value}."
QUESTION_L1 = ("Search the text above for ALL the special magic numbers for {key}. "
               "List every one of them, separated by commas, and give nothing else.")
HEADER_L1N = ("Some special magic numbers are hidden within the following text. Make sure to memorize it. "
              "I will quiz you about the numbers afterwards.\n")
QUESTION_L1N = "What are all the special magic numbers for {key} mentioned in the provided text?"
LINE_L2 = "Let {name} be {ref}."
QUESTION_L2 = ("Some variables in the text above are, through chains of 'Let ... be ...' sentences, ultimately equal "
               "to the number {value}. List the names of ALL such variables, separated by commas, and give nothing "
               "else.")
SEVEN_DIGIT = re.compile(r"(?<!\d)\d{7}(?!\d)")


class GateError(ValueError):
    pass


def draw_numbers(rng: random.Random, k: int, forbidden, taken: set) -> list:
    out = []
    while len(out) < k:
        v = str(rng.randrange(10 ** 6, 10 ** 7))
        if v in forbidden or v in taken:
            continue
        taken.add(v)
        out.append(v)
    return out


def draw_names(rng: random.Random, k: int, taken: set) -> list:
    out = []
    while len(out) < k:
        name = "var_" + "".join(rng.choice(string.ascii_lowercase) for _ in range(6))
        if name in taken:
            continue
        taken.add(name)
        out.append(name)
    return out


def draw_key(rng: random.Random, taken: set) -> str:
    while True:
        key = "".join(rng.choice(string.ascii_lowercase) for _ in range(7))
        if key not in taken:
            taken.add(key)
            return key


def build_l1(rng: random.Random, forbidden, n_items: int, n_distract: int) -> dict:
    taken: set = set()
    key = draw_key(rng, taken)
    key2 = draw_key(rng, taken)
    values = draw_numbers(rng, n_items, forbidden, taken)
    distract = draw_numbers(rng, n_distract, forbidden, taken)
    sentences = [NEEDLE_L1.format(key=key, value=v) for v in values]
    sentences += [NEEDLE_L1.format(key=key2, value=v) for v in distract]
    items = sorted(values, key=int)
    return {"sentences": sentences, "items": items, "question": QUESTION_L1.format(key=key),
            "detail": {"key": key, "distractor_key": key2, "distractor_values": len(distract)}}


def build_l1n(rng: random.Random, forbidden, n_items: int) -> dict:
    taken: set = set()
    key = draw_key(rng, taken)
    values = draw_numbers(rng, n_items, forbidden, taken)
    sentences = [NEEDLE_L1.format(key=key, value=v) for v in values]
    items = sorted(values, key=int)
    return {"sentences": sentences, "items": items, "question": QUESTION_L1N.format(key=key),
            "detail": {"key": key, "distractor_key": None, "distractor_values": 0}}


def build_chain(rng: random.Random, taken_names: set, taken_nums: set, forbidden, size: int, value: str = None):
    if value is None:
        value = draw_numbers(rng, 1, forbidden, taken_nums)[0]
    names = draw_names(rng, size, taken_names)
    lines = [LINE_L2.format(name=names[0], ref=value)]
    for i in range(1, size):
        parent = names[rng.randrange(i)]
        lines.append(LINE_L2.format(name=names[i], ref=parent))
    return names, lines, value


def build_l2(rng: random.Random, forbidden, n_items: int, chain_size: int) -> dict:
    taken_names: set = set()
    taken_nums: set = set()
    target_names, target_lines, value = build_chain(rng, taken_names, taken_nums, forbidden, n_items)
    _, lines_a, _ = build_chain(rng, taken_names, taken_nums, forbidden, chain_size)
    _, lines_b, _ = build_chain(rng, taken_names, taken_nums, forbidden, chain_size)
    lines = target_lines + lines_a + lines_b
    rng.shuffle(lines)
    items = sorted(target_names)
    return {"sentences": lines, "items": items, "question": QUESTION_L2.format(value=value),
            "detail": {"value": value, "distractor_names": 2 * chain_size}}


def haystack_order(paragraphs: list, start: int) -> list:
    n = len(paragraphs)
    return [paragraphs[(start + i) % n] for i in range(n)]


def build_case(task: str, doc_id: int, paragraphs: list, count_doc, count_full, budget: int = C.RULER_LEN,
               ref_min: int = C.LONG_ANSWER_MIN_TOKENS, ref_max: int = C.LONG_ANSWER_MAX_TOKENS, forbidden=frozenset(),
               min_slack: int = C.LONG_MIN_SLACK, n_items: int = None,
               n_distract: int = C.L1_DISTRACTOR_VALUES, chain_size: int = C.L2_CHAIN_SIZE, seed: int = None,
               max_rounds: int = 60) -> dict:
    family = C.long_family(task)
    if n_items is None:
        n_items = C.ITEMS_BY_TASK[task]
    rng = random.Random(C.case_seed(task, doc_id) if seed is None else seed)
    if family == "L1":
        spec = build_l1(rng, forbidden, n_items, n_distract)
    elif family == "L1n":
        spec = build_l1n(rng, forbidden, n_items)
    else:
        spec = build_l2(rng, forbidden, n_items, chain_size)
    header = HEADER_L1N if family == "L1n" else HEADER
    question = spec["question"]
    reference_text = ", ".join(spec["items"])
    ref_tokens = count_doc(reference_text)
    if not (ref_min <= ref_tokens <= ref_max):
        raise GateError(f"{task} doc {doc_id}: reference {ref_tokens} tokens, gate {ref_min}..{ref_max}")

    if not paragraphs:
        raise GateError("empty haystack")
    start = rng.randrange(len(paragraphs))
    order = haystack_order(paragraphs, start)
    us = [rng.random() for _ in spec["sentences"]]
    needle_tok = sum(count_doc(s) for s in spec["sentences"])
    fixed = count_doc(question) + count_doc(header) + needle_tok
    aim = budget - min_slack // 2
    if aim - fixed <= 0:
        raise GateError("needles and question do not fit the budget")

    pc_cache: dict = {}

    def pcount(i: int) -> int:
        if i not in pc_cache:
            pc_cache[i] = max(1, count_doc(order[i]))
        return pc_cache[i]

    m, cum = 0, 0
    while m < len(order) and cum + pcount(m) <= aim - fixed:
        cum += pcount(m)
        m += 1
    if m == 0:
        raise GateError("no haystack paragraph fits")

    def render(m_: int) -> str:
        slots = sorted((min(m_, int(u * (m_ + 1))), j) for j, u in enumerate(us))
        seq, k = [], 0
        for i in range(m_ + 1):
            while k < len(slots) and slots[k][0] == i:
                seq.append(spec["sentences"][slots[k][1]])
                k += 1
            if i < m_:
                seq.append(order[i])
        return header + "".join(p + "\n\n" for p in seq) + question

    best = None
    tried, rounds = set(), 0
    while True:
        rounds += 1
        if rounds > max_rounds:
            break
        if m in tried:
            break
        tried.add(m)
        prompt = render(m)
        exact = count_full(prompt)
        if exact <= budget and (best is None or exact > best[0]):
            best = (exact, prompt, m)
        avg = max(1.0, sum(pcount(i) for i in range(m)) / m)
        if exact > budget:
            step = max(1, int(math.ceil((exact - budget + 16) / avg)))
            new_m = m - step
        elif exact < aim:
            new_m = m + max(1, int((aim - exact) // avg))
        else:
            break
        if new_m <= 0 or new_m > len(order):
            break
        m = new_m
    if best is None or best[0] < budget - min_slack:
        raise GateError(f"{task} doc {doc_id}: no haystack length fills the budget {budget} within {min_slack} "
                        f"tokens (best {None if best is None else best[0]})")
    exact, prompt, m = best
    return {
        "task": task, "doc_id": doc_id, "family": family, "prompt": prompt,
        "prompt_tokens": exact, "reference": reference_text, "reference_items": spec["items"],
        "reference_tokens": ref_tokens, "n_items": len(spec["items"]), "n_sentences": len(spec["sentences"]),
        "haystack_paragraphs": m, "haystack_start": start, "retry_rounds": rounds, "case_seed": C.case_seed(task, doc_id)
        if seed is None else seed, "detail": spec["detail"],
    }


def load_paragraphs(src: str) -> list:
    paras = []
    with open(src, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            for p in str(r["context"]).split("\n"):
                p = p.strip()
                if 40 <= len(p) <= 2000:
                    paras.append(p)
    random.Random(C.LONG_LONG_SEED).shuffle(paras)
    return paras


def forbidden_numbers(paragraphs: list) -> frozenset:
    found = set()
    for p in paragraphs:
        found.update(SEVEN_DIGIT.findall(p))
    return frozenset(found)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True, help="directory for the manifest")
    ap.add_argument("--items", required=True, help="output JSONL with the 100 long rows (prompts)")
    ap.add_argument("--budget", type=int, default=C.RULER_LEN)
    ap.add_argument("--skip-sha", action="store_true", help="local test file only; the manifest says so")
    args = ap.parse_args(argv)

    sha = C.sha256_file(args.src)
    if not args.skip_sha and sha != C.INFBENCH_SHA256:
        print(f"[long] source sha256 {sha} != pinned {C.INFBENCH_SHA256}. Stop.")
        return 2
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    def count_doc(text: str) -> int:
        return len(tok(text, add_special_tokens=False).input_ids)

    def count_full(prompt: str) -> int:
        return len(tok(C.render_no_think(tok, prompt), add_special_tokens=False).input_ids)

    paragraphs = load_paragraphs(args.src)
    forb = forbidden_numbers(paragraphs)
    print(f"[long] {len(paragraphs)} paragraphs, {len(forb)} 7-digit numbers forbidden", flush=True)

    rows, cases = [], []
    for e in C.build_case_plan():
        if e["class"] != "long":
            continue
        res = build_case(e["task"], e["doc_id"], paragraphs, count_doc, count_full, budget=args.budget,
                         forbidden=forb)
        row = {"task": res["task"], "doc_id": res["doc_id"], "case_id": e["case_id"], "family": res["family"],
               "prompt": res["prompt"], "prompt_hash": C.sha256_text(res["prompt"]),
               "target": repr(res["reference_items"]), "reference": res["reference"],
               "reference_items": res["reference_items"], "prompt_tokens": res["prompt_tokens"],
               "reference_tokens": res["reference_tokens"], "ruler_base": None, "ruler_index": None}
        rows.append(row)
        cases.append({"case_id": e["case_id"], "task": res["task"], "doc_id": res["doc_id"], "shard": e["shard"],
                      "family": res["family"], "prompt_sha256": row["prompt_hash"],
                      "prompt_tokens": res["prompt_tokens"], "reference_tokens": res["reference_tokens"],
                      "n_items": res["n_items"], "n_sentences": res["n_sentences"],
                      "haystack_paragraphs": res["haystack_paragraphs"], "haystack_start": res["haystack_start"],
                      "retry_rounds": res["retry_rounds"], "case_seed": res["case_seed"], "detail": res["detail"]})
        print(f"[long] {e['case_id']} {res['task']} doc {res['doc_id']}: tokens {res['prompt_tokens']}, "
              f"reference {res['reference_tokens']}", flush=True)

    tmp = args.items + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, args.items)
    C.write_json_atomic(os.path.join(args.out, "manifest_long_long.json"), {
        "source": C.INFBENCH_REPO + "/" + C.INFBENCH_FILE, "source_sha256": sha,
        "source_sha256_checked": not args.skip_sha, "budget": args.budget, "seed": C.LONG_LONG_SEED,
        "answer_gate_tokens": [C.LONG_ANSWER_MIN_TOKENS, C.LONG_ANSWER_MAX_TOKENS], "cases": cases,
        "items_sha256": C.sha256_file(args.items), "tokenizer_dir": args.tokenizer,
        "tokenizer_revision": C.MODEL_REVISION, "forbidden_numbers": len(forb),
    })
    print(f"[long] wrote {len(rows)} rows to {args.items}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
