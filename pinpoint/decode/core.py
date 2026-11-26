"""Pure-Python constants and checks shared by the decode code (block size, window, capacities)."""
from __future__ import annotations

import math

SINK = 4
BLOCK = 128
NSEL = 64
KSEL = NSEL * BLOCK
PAGE = 16
QUEST_PAGES = KSEL // PAGE
TAIL_MAX = 1600
MAX_NEW_CAP = 512
PACK_WIDTH = SINK + TAIL_MAX + KSEL
TAIL_BLOCK = 512
LOGIT_TOL = 2e-2
SEL_MIN_FRAC = 0.999


class CaseError(ValueError):
    pass


def answer_class(n_tokens):
    if n_tokens is None or int(n_tokens) < 0:
        raise CaseError("answer length must be a non-negative count, got %r" % (n_tokens,))
    n = int(n_tokens)
    if n < 128:
        return "short"
    if n >= 256:
        return "long"
    return "mid"


def tail_start(n_prompt, block=TAIL_BLOCK, window=512, sink=SINK):
    p = n_prompt - 1
    nb = max(0, (p - window + 1) // block)
    return max(nb * block, sink)


def check_tail_width(n_prompt, lo, max_new, tail_max=TAIL_MAX):
    need = (n_prompt - lo) + max_new + 2
    if need > tail_max:
        raise CaseError("tail needs %d rows > TAIL_MAX %d (prompt %d, lo %d, max_new %d)"
                      % (need, tail_max, n_prompt, lo, max_new))
    return need


def check_lcap(lcap, width=PACK_WIDTH):
    if lcap < width:
        raise CaseError("PINPOINT_LCAP %d < fixed pack width %d" % (lcap, width))
    return True


def check_blocks(cap, block=BLOCK, page=PAGE):
    if cap % block or cap % page:
        raise CaseError("cap %d must be a multiple of the block %d and page %d" % (cap, block, page))
    return cap // block, cap // page


def masked_topk(vals, nvalid, k):
    if nvalid < k:
        raise CaseError("only %d valid entries for top-%d" % (nvalid, k))
    idx = sorted(range(nvalid), key=lambda j: (-vals[j], j))[:k]
    return sorted(idx)


def block_keys_fixed(top_blocks, nblk, block=BLOCK, sink=SINK):
    out = []
    for b in sorted(top_blocks):
        for i in range(block):
            p = b * block + i
            out.append(p if (b < nblk and p >= sink) else -1)
    return out


def quest_keys_fixed(page_scores, npages, lo, pages=QUEST_PAGES, page=PAGE, sink=SINK):
    scores = [s if i < npages else -math.inf for i, s in enumerate(page_scores)]
    top = masked_topk(scores, len(scores), pages)
    keys = []
    for p in top:
        for i in range(page):
            j = p * page + i
            keys.append(j if (sink <= j < lo) else -1)
    return keys


def fixed_pack(n_cur, lo, sel_row, tail_max=TAIL_MAX, sink=SINK):
    if not (0 <= sink <= lo <= n_cur):
        raise CaseError("bad layout: sink %d, lo %d, n_cur %d" % (sink, lo, n_cur))
    sinks = list(range(sink))
    tail = [lo + i if lo + i < n_cur else -1 for i in range(tail_max)]
    sel = [p if p < lo else -1 for p in sel_row]
    pos = sinks + tail + sel
    valid = [p for p in pos if p >= 0]
    if len(valid) > PACK_WIDTH:
        raise CaseError("pack holds %d rows > fixed width %d" % (len(valid), PACK_WIDTH))
    return valid


def capture_charge(key_cached, cold_force, capture_ms):
    cold = bool(cold_force) or not key_cached
    return (float(capture_ms) if cold else 0.0), cold


def capture_once_verdict(rows):
    by_arm = {}
    for r in rows:
        if r["arm"].endswith("_cold"):
            continue
        by_arm.setdefault(r["arm"], []).append(r)
    if not by_arm:
        return dict(state="NO_DATA", problems=[], arms=[])
    problems = []
    for arm, rs in by_arm.items():
        rs = sorted(rs, key=lambda r: r["case_index"])
        if not rs[0]["cold"] or not rs[0]["T_graph_capture_ms"] > 0:
            problems.append("%s: first case not charged a capture" % arm)
        for r in rs[1:]:
            if r["cold"] or r["T_graph_capture_ms"] != 0:
                problems.append("%s: case %s re-captured" % (arm, r["case_index"]))
    return dict(state="PASS" if not problems else "FAIL", problems=problems, arms=sorted(by_arm))


def graph_eager_verdict(sel_identical_frac, max_abs_logit, logit_tol=LOGIT_TOL, sel_min_frac=SEL_MIN_FRAC, n_compared=0):
    if n_compared <= 0:
        return dict(state="NO_DATA", n_compared=0)
    sel_ok = sel_identical_frac >= sel_min_frac
    logit_ok = max_abs_logit <= logit_tol
    return dict(state="PASS" if (sel_ok and logit_ok) else "FAIL", sel_identical_frac=sel_identical_frac,
                sel_min_frac=sel_min_frac, max_abs_logit=max_abs_logit, logit_tol=logit_tol, n_compared=n_compared,
                sel_ok=sel_ok, logit_ok=logit_ok)


MEM_TAGS = ("after_prefill", "after_arm", "after_capture", "graph_evict", "case_end")


def mem_record(case_index, case_id, card, tag, arm, allocated, max_allocated, reserved):
    if tag not in MEM_TAGS:
        raise CaseError("unknown memory tag %r" % (tag,))
    for name, v in (("allocated", allocated), ("max_allocated", max_allocated), ("reserved", reserved)):
        if int(v) < 0:
            raise CaseError("negative %s" % name)
    return dict(case_index=int(case_index), case_id=case_id, card=card, tag=tag, arm=arm or "",
                allocated_bytes=int(allocated), max_allocated_bytes=int(max_allocated), reserved_bytes=int(reserved))


def flat_memory_verdict(records, tol_bytes=256 * 2 ** 20):
    ends = {}
    for r in records:
        if r["tag"] == "case_end":
            ends[r["case_index"]] = r
    idx = sorted(ends)
    if len(idx) < 3:
        return dict(state="NO_DATA", cases=len(idx))
    first, last = ends[idx[1]], ends[idx[-1]]
    d_alloc = last["allocated_bytes"] - first["allocated_bytes"]
    d_resv = last["reserved_bytes"] - first["reserved_bytes"]
    ok = d_alloc <= tol_bytes and d_resv <= tol_bytes
    return dict(state="PASS" if ok else "FAIL", cases=len(idx), from_case=idx[1], to_case=idx[-1],
                growth_allocated_bytes=d_alloc, growth_reserved_bytes=d_resv, tol_bytes=tol_bytes)


def sidecar_row(case_id, arm, rep, dense_tokens, answer_tokens, t_prefill, t_decode, t_request, t_graph_capture):
    return dict(case_id=case_id, arm=arm, rep=int(rep), dense_answer_tokens=int(dense_tokens),
                answer_class=answer_class(dense_tokens), answer_tokens=int(answer_tokens),
                T_prefill=t_prefill, T_decode_cycle=t_decode, T_total_request=t_request,
                T_graph_capture=t_graph_capture)


GRAPH_ARM_MODES = {"PinDec_reselect_k12_G": "rsel_G", "Quest_page16_reselect_k12_G": "questdyn_G"}
