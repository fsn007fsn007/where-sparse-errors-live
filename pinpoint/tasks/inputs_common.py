"""Shared constants for the RULER and long-answer input generators."""
from __future__ import annotations

import hashlib
import json
import os

RULER_REPO = "https://github.com/NVIDIA/RULER"
RULER_PINNED_SHA = "db43f92ff634bbce1c33d1fb15858aec4bba509a"

INFBENCH_REPO = "xinrongzhang2022/InfiniteBench"
INFBENCH_FILE = "longbook_sum_eng.jsonl"
INFBENCH_SIZE = 78601868
INFBENCH_SHA256 = "4e4279cc06c07778f646cda1335755cf5ccdcc38fe9c8a62f1631642fc031027"

MODEL_REPO = "Qwen/Qwen3.8-27B"
MODEL_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"

RULER_LEN = 524288
RULER_SEED = 42
RULER_POOL_PER_TASK = 9
POOL_DOC_IDS = tuple(range(RULER_POOL_PER_TASK))

RULER_TASKS = (
    "niah_single_3",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multiquery",
    "niah_multivalue",
    "vt",
    "qa_squad",
    "qa_hotpot",
)
HARD_TASKS = frozenset({"niah_multikey_2", "niah_multikey_3", "niah_multivalue"})

T3_SEED = 20261120
T3_TASK = "t3_ensum_524288"
T3_MIN_REF_TOKENS = 256
T3_POOL_MAX = 24
T3_D1_N = 8


def ruler_item_task(base: str, length: int = RULER_LEN) -> str:
    return f"ruler_{base}_{length}"


CONTROL_LEN = 32768
CONTROL_PAIRS = (("niah_single_3", 0), ("niah_single_3", 1), ("qa_squad", 0))


def ruler_base_of(item_task: str) -> str:
    if not item_task.startswith("ruler_"):
        raise ValueError(f"not a RULER item task: {item_task}")
    return item_task[len("ruler_"):].rsplit("_", 1)[0]


def family_of(item_task: str, base_hard: frozenset = HARD_TASKS) -> str:
    if item_task == T3_TASK:
        return "T3"
    base = ruler_base_of(item_task)
    return "T2" if base in base_hard else "T1"


CARD_PLAN = {
    "CARD1-0": {"ruler": (("niah_single_3", 0), ("vt", 0)), "t3": 0},
    "CARD1-1": {"ruler": (("niah_multikey_2", 0), ("niah_multiquery", 0), ("qa_squad", 0)), "t3": 0},
    "CARD1-3": {"ruler": (("niah_multikey_2", 1), ("niah_multivalue", 1), ("niah_multikey_3", 1),
                       ("niah_single_3", 1), ("niah_multiquery", 1), ("vt", 1), ("qa_squad", 1), ("qa_hotpot", 1)),
             "t3": T3_D1_N},
    "CARD1-4": {"ruler": (("niah_multivalue", 2), ("niah_multikey_3", 2), ("qa_hotpot", 2)), "t3": 0},
}
CARD_COUNTS = {"CARD1-0": 2, "CARD1-1": 3, "CARD1-3": 16, "CARD1-4": 3}


def card_pairs(card: str) -> list:
    spec = CARD_PLAN[card]
    pairs = [[ruler_item_task(b), int(d)] for b, d in spec["ruler"]]
    pairs += [[T3_TASK, i] for i in range(spec["t3"])]
    return pairs


def d1_joint_pairs() -> list:
    seen, out = set(), []
    for card in ("CARD1-0", "CARD1-1", "CARD1-3", "CARD1-4"):
        for p in card_pairs(card):
            key = (p[0], p[1])
            if key not in seen:
                seen.add(key)
                out.append(p)
    return out


def check_plan() -> list:
    problems = []
    for card, want in CARD_COUNTS.items():
        got = len(card_pairs(card))
        if got != want:
            problems.append(f"{card}: {got} cases, want {want}")
        keys = [tuple(p) for p in card_pairs(card)]
        if len(set(keys)) != len(keys):
            problems.append(f"{card}: duplicate case")
    for base, doc in (b for c in CARD_PLAN.values() for b in c["ruler"]):
        if base not in RULER_TASKS:
            problems.append(f"task {base} not in the 8-task list")
        if doc not in POOL_DOC_IDS:
            problems.append(f"doc {doc} outside the pool of {RULER_POOL_PER_TASK}")
    if CARD_PLAN["CARD1-3"]["t3"] != 8:
        problems.append("CARD1-3 needs 8 T3 cases")
    hard = sum(1 for b, _ in CARD_PLAN["CARD1-3"]["ruler"] if b in HARD_TASKS)
    if hard != 3:
        problems.append(f"CARD1-3 needs 3 hard cases, has {hard}")
    return problems


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


NO_THINK = "<think></think>"


def render_no_think(tok, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(msgs + [{"role": "assistant", "content": NO_THINK}], tokenize=False,
                                   continue_final_message=True, enable_thinking=False)
