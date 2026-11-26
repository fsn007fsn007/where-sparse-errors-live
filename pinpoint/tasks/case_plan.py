"""Constants, seeds and case plan of the long-answer prompt sets."""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics

RULER_REPO = "https://github.com/NVIDIA/RULER"
RULER_PINNED_SHA = "db43f92ff634bbce1c33d1fb15858aec4bba509a"

INFBENCH_REPO = "xinrongzhang2022/InfiniteBench"
INFBENCH_FILE = "longbook_sum_eng.jsonl"
INFBENCH_SIZE = 78601868
INFBENCH_SHA256 = "4e4279cc06c07778f646cda1335755cf5ccdcc38fe9c8a62f1631642fc031027"

MODEL_REPO = "Qwen/Qwen3.8-27B"
MODEL_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"

CARD1_RULER_SEED = 42
CARD1_T3_SEED = 20261120
LONG_RULER_SEED = 20261121
LONG_LONG_SEED = 20261122

RULER_LEN = 524288
SHORT_POOL_PER_TASK = 13
SHORT_COUNTS = (
    ("niah_single_3", 13),
    ("niah_multikey_2", 13),
    ("niah_multikey_3", 13),
    ("niah_multiquery", 13),
    ("niah_multivalue", 12),
    ("vt", 12),
    ("qa_squad", 12),
    ("qa_hotpot", 12),
)
RULER_TASKS = tuple(b for b, _ in SHORT_COUNTS)
HARD_TASKS = frozenset({"niah_multikey_2", "niah_multikey_3", "niah_multivalue"})
SHORT_ANSWER_MAX_TOKENS = 255

L1_BASE = "listmv48"
L1N_BASE = "listmvn48"
L2_BASE = "listvt60"
L1_TASK = "long_listmv48_524288"
L1N_TASK = "long_listmvn48_524288"
L2_TASK = "long_listvt60_524288"
LONG_TASKS = (L1_TASK, L1N_TASK)
L1_ITEMS = 48
L2_ITEMS = 60
ITEMS_BY_TASK = {L1_TASK: L1_ITEMS, L1N_TASK: L1_ITEMS, L2_TASK: L2_ITEMS}
LONG_PER_TASK = 50
LONG_ANSWER_MIN_TOKENS = 256
LONG_ANSWER_MAX_TOKENS = 448
LONG_MAX_NEW = 512
LONG_MIN_SLACK = 4096
L1_DISTRACTOR_VALUES = 16
L2_CHAIN_SIZE = 24

N_SHARDS = 4

MARGIN_POINTS = 3.0
ALPHA_ONE_SIDED = 0.05
POWER = 0.80

NO_THINK = "<think></think>"


def ruler_item_task(base: str, length: int = RULER_LEN) -> str:
    return f"ruler_{base}_{length}"


def ruler_base_of(item_task: str) -> str:
    if not item_task.startswith("ruler_"):
        raise ValueError(f"not a RULER item task: {item_task}")
    return item_task[len("ruler_"):].rsplit("_", 1)[0]


def is_long_task(task: str) -> bool:
    return task in LONG_TASKS


def long_family(task: str) -> str:
    if task == L1_TASK:
        return "L1"
    if task == L1N_TASK:
        return "L1n"
    if task == L2_TASK:
        return "L2"
    raise ValueError(f"not a long CARD2 task: {task}")


def case_seed(task: str, doc_id: int) -> int:
    h = hashlib.sha256(f"{bytes.fromhex('4432').decode()}|{LONG_LONG_SEED}|{task}|{int(doc_id)}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def build_case_plan() -> list:
    plan, n = [], 0
    for base, count in SHORT_COUNTS:
        for doc in range(count):
            n += 1
            plan.append({"case_id": f"CARD2-{n:03d}", "class": "short", "task": ruler_item_task(base),
                         "ruler_base": base, "doc_id": doc,
                         "family": "T2" if base in HARD_TASKS else "T1", "shard": None})
    for task in LONG_TASKS:
        for doc in range(LONG_PER_TASK):
            n += 1
            plan.append({"case_id": f"CARD2-{n:03d}", "class": "long", "task": task, "ruler_base": None,
                         "doc_id": doc, "family": long_family(task), "shard": None})
    return plan


def assign_shards(plan: list) -> list:
    for cls in ("short", "long"):
        idx = 0
        for entry in plan:
            if entry["class"] == cls:
                entry["shard"] = idx % N_SHARDS
                idx += 1
    return plan


def check_plan(plan: list) -> list:
    problems = []
    if len(plan) != 200:
        problems.append(f"plan has {len(plan)} cases, want 200")
    ids = [e["case_id"] for e in plan]
    if len(set(ids)) != len(ids):
        problems.append("duplicate case_id")
    keys = [(e["task"], e["doc_id"]) for e in plan]
    if len(set(keys)) != len(keys):
        problems.append("duplicate (task, doc_id)")
    for cls in ("short", "long"):
        got = sum(1 for e in plan if e["class"] == cls)
        if got != 100:
            problems.append(f"{cls}: {got} cases, want 100")
    for base, count in SHORT_COUNTS:
        got = sum(1 for e in plan if e.get("ruler_base") == base)
        if got != count:
            problems.append(f"{base}: {got} cases, want {count}")
        for e in plan:
            if e.get("ruler_base") == base and not (0 <= e["doc_id"] < SHORT_POOL_PER_TASK):
                problems.append(f"{base} doc {e['doc_id']} outside the pool of {SHORT_POOL_PER_TASK}")
    for task in LONG_TASKS:
        got = sum(1 for e in plan if e["task"] == task)
        if got != LONG_PER_TASK:
            problems.append(f"{task}: {got} cases, want {LONG_PER_TASK}")
    if any(e["shard"] is None for e in plan):
        problems.append("shard not assigned")
    for s in range(N_SHARDS):
        for cls in ("short", "long"):
            got = sum(1 for e in plan if e["shard"] == s and e["class"] == cls)
            if got != 25:
                problems.append(f"shard {s} has {got} {cls} cases, want 25")
    for task in [ruler_item_task(b) for b in RULER_TASKS] + list(LONG_TASKS):
        per = [sum(1 for e in plan if e["task"] == task and e["shard"] == s) for s in range(N_SHARDS)]
        if max(per) - min(per) > 1:
            problems.append(f"{task} unbalanced across shards: {per}")
    if LONG_RULER_SEED in (CARD1_RULER_SEED, CARD1_T3_SEED) or LONG_LONG_SEED in (CARD1_RULER_SEED, CARD1_T3_SEED):
        problems.append("CARD2 seeds collide with CARD1 seeds")
    if LONG_RULER_SEED == LONG_LONG_SEED:
        problems.append("CARD2 RULER and long seeds are equal")
    return problems


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json_atomic(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def render_no_think(tok, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(msgs + [{"role": "assistant", "content": NO_THINK}], tokenize=False,
                                   continue_final_message=True, enable_thinking=False)


Z_ONE_SIDED = statistics.NormalDist().inv_cdf(1 - ALPHA_ONE_SIDED)
Z_POWER = statistics.NormalDist().inv_cdf(POWER)


def n_required(sigma: float, margin_points: float = MARGIN_POINTS) -> int:
    delta = margin_points / 100.0
    return int(math.ceil(((Z_ONE_SIDED + Z_POWER) * sigma / delta) ** 2))


if __name__ == "__main__":
    plan = assign_shards(build_case_plan())
    problems = check_plan(plan)
    print("plan OK" if not problems else "\n".join(problems))
    raise SystemExit(1 if problems else 0)
