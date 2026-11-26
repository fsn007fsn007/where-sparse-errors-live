"""Scoring of list-retrieval items (item F1) and RULER items."""
from __future__ import annotations

import re

_WORD = re.compile(r"\w+")


def words(text: str) -> list:
    return _WORD.findall(text.lower())


def lcs_len(a: list, b: list) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            if x == y:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(cur[j - 1] if cur[j - 1] >= prev[j] else prev[j])
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> dict:
    p, r = words(pred), words(ref)
    lcs = lcs_len(p, r)
    if not p or not r or lcs == 0:
        return {"p": 0.0, "r": 0.0, "f": 0.0, "lcs": lcs, "pred_words": len(p), "ref_words": len(r)}
    prec, rec = lcs / len(p), lcs / len(r)
    f = 2 * prec * rec / (prec + rec)
    return {"p": prec, "r": rec, "f": f, "lcs": lcs, "pred_words": len(p), "ref_words": len(r)}


def is_t3(task: str) -> bool:
    return task.startswith("t3_")


def score_item(task: str, reply: str, target, reference, grade_fn) -> float:
    if is_t3(task):
        if reference is None:
            raise ValueError(f"T3 item {task} has no reference text")
        return rouge_l(reply, reference)["f"]
    return float(grade_fn("ruler32k", task, reply, target)["score"])


_L1_ITEM = re.compile(r"(?<!\d)\d{7}(?!\d)")
_L2_ITEM = re.compile(r"\bvar_[a-z]{6}\b")


def is_long_list(task: str) -> bool:
    return task.startswith("long_listmv") or task.startswith("long_listvt")


def list_items(task: str, reply: str) -> set:
    if task.startswith("long_listmv"):
        return set(_L1_ITEM.findall(reply or ""))
    if task.startswith("long_listvt"):
        return set(_L2_ITEM.findall((reply or "").lower()))
    raise ValueError(f"not a CARD2 list task: {task}")


def list_f1(pred: set, ref: set) -> dict:
    if not ref:
        raise ValueError("empty reference item set")
    tp = len(pred & ref)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(ref)
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"p": p, "r": r, "f": f, "tp": tp, "n_pred": len(pred), "n_ref": len(ref)}


def score_item_d2(task: str, reply: str, target, reference, reference_items, grade_fn) -> float:
    if is_long_list(task):
        if reference_items is None:
            raise ValueError(f"list item {task} has no reference_items")
        return list_f1(list_items(task, reply), set(reference_items))["f"]
    return score_item(task, reply, target, reference, grade_fn)


def secondary_rouge_l(task: str, reply: str, reference) -> float:
    if not is_long_list(task):
        raise ValueError(f"secondary ROUGE-L is reported on the long class only, got {task}")
    if reference is None:
        raise ValueError(f"list item {task} has no reference text")
    return rouge_l(reply or "", reference)["f"]
