"""Pure-Python reference semantics of the block selectors: causal softmax mass per block, group sums, pooling, top-k with a stated tie rule, Quest-style page bounds, token-level and pooled selectors, packed-buffer layout, KL and argmax helpers."""
from __future__ import annotations

import math

SINK = 4
BLOCK = 128
NSEL = 64
BUDGET_KEYS = NSEL * BLOCK
PAGE = 16
QUEST_PAGES = BUDGET_KEYS // PAGE
BC_POOL = 7
SNAP_POOL = 7
SNAP_WINDOW = 32
BC_WINDOW = 64


class SelectError(ValueError):
    pass


def causal_softmax_mass(scores, qpos):
    out = []
    for head in scores:
        if not head:
            raise SelectError("empty observation window")
        N = len(head[0])
        if len(head) != len(qpos):
            raise SelectError("qpos length must equal the number of query rows")
        acc = [0.0] * N
        for r, row in enumerate(head):
            if len(row) != N:
                raise SelectError("ragged scores")
            vis = [j for j in range(N) if j <= qpos[r]]
            if not vis:
                continue
            m = max(row[j] for j in vis)
            e = {j: math.exp(row[j] - m) for j in vis}
            den = sum(e.values())
            for j in vis:
                acc[j] += e[j] / den
        out.append(acc)
    return out


def group_sum(per_head, G):
    if len(per_head) % G:
        raise SelectError("query heads not divisible by G")
    N = len(per_head[0])
    return [[sum(per_head[g * G + i][j] for i in range(G)) for j in range(N)] for g in range(len(per_head) // G)]


def avg_pool_same(xs, k):
    if k % 2 == 0 or k < 1:
        raise SelectError("pool width must be odd")
    p, n = k // 2, len(xs)
    out = []
    for i in range(n):
        s = 0.0
        for j in range(i - p, i - p + k):
            if 0 <= j < n:
                s += xs[j]
        out.append(s / k)
    return out


def max_pool_same(xs, k):
    if k % 2 == 0 or k < 1:
        raise SelectError("pool width must be odd")
    p, n = k // 2, len(xs)
    return [max(xs[j] for j in range(max(0, i - p), min(n, i - p + k))) for i in range(n)]


def topin_sorted_in_range(vals, lo, hi, keep):
    if keep < 0:
        raise SelectError("negative keep")
    if hi <= lo or keep == 0:
        return []
    idx = sorted(range(lo, min(hi, len(vals))), key=lambda j: (-vals[j], j))[:keep]
    return sorted(idx)


def bytecross_select(scores, qpos, G, lo, keep=BUDGET_KEYS, pool=BC_POOL):
    mass = group_sum(causal_softmax_mass(scores, qpos), G)
    return [topin_sorted_in_range(avg_pool_same(v, pool), SINK, lo, min(keep, max(0, lo - SINK))) for v in mass]


def snapkv_select(scores, qpos, G, lo, keep=BUDGET_KEYS, pool=SNAP_POOL):
    mass = group_sum(causal_softmax_mass(scores, qpos), G)
    return [topin_sorted_in_range(max_pool_same(v, pool), SINK, lo, min(keep, max(0, lo - SINK))) for v in mass]


def token_pinned_select(scores, qpos, G, lo, keep=BUDGET_KEYS):
    mass = group_sum(causal_softmax_mass(scores, qpos), G)
    return [topin_sorted_in_range(v, SINK, lo, min(keep, max(0, lo - SINK))) for v in mass]


def quest_page_bounds(keys, lo, page=PAGE):
    npg = lo // page
    out = []
    for p in range(npg):
        blk = keys[p * page:(p + 1) * page]
        D = len(blk[0])
        out.append(([min(k[d] for k in blk) for d in range(D)], [max(k[d] for k in blk) for d in range(D)]))
    return out


def quest_page_score(q, mins, maxs):
    return sum(max(q[d] * mins[d], q[d] * maxs[d]) for d in range(len(q)))


def quest_select(q_heads, bounds, G, keep_pages=QUEST_PAGES):
    if len(q_heads) != G * len(bounds):
        raise SelectError("q_heads must be G times the number of KV heads")
    out = []
    for h, q in enumerate(q_heads):
        pages = bounds[h // G]
        sc = [quest_page_score(q, mn, mx) for mn, mx in pages]
        idx = sorted(range(len(pages)), key=lambda p: (-sc[p], p))[:keep_pages]
        out.append(sorted(idx))
    return out


def pages_to_keys(page_ids, lo, page=PAGE):
    keys = set()
    for p in page_ids:
        for j in range(p * page, (p + 1) * page):
            if SINK <= j < lo:
                keys.add(j)
    return sorted(keys)


def blocks_to_keys(blocks, lo, block=BLOCK):
    keys = set()
    for b in blocks:
        for j in range(b * block, (b + 1) * block):
            if SINK <= j < lo:
                keys.add(j)
    return sorted(keys)


def pack_layout(n, lo, selected, capacity):
    for j in selected:
        if not (SINK <= j < lo):
            raise SelectError(f"selected key {j} outside [SINK, lo={lo})")
    keys = sorted(set(list(range(min(SINK, n)))) | set(range(lo, n)) | set(selected))
    if len(keys) > capacity:
        raise SelectError(f"pack layout {len(keys)} exceeds capacity {capacity} (H8)")
    return keys


def kl_from_logits(ref_logits, arm_logits):
    if len(ref_logits) != len(arm_logits):
        raise SelectError("logit vectors differ in length")

    def logsm(v):
        m = max(v)
        lse = m + math.log(sum(math.exp(x - m) for x in v))
        return [x - lse for x in v]

    lp, lq = logsm(ref_logits), logsm(arm_logits)
    return sum(math.exp(a) * (a - b) for a, b in zip(lp, lq))


def argmax_index(v):
    best = 0
    for i in range(1, len(v)):
        if v[i] > v[best]:
            best = i
    return best


def selector_identity_gate(pairs, threshold=0.98):
    if not pairs:
        raise SelectError("no pairs")
    same = sum(1 for a, b in pairs if set(a) == set(b))
    mean_overlap = sum((len(set(a) & set(b)) / float(max(len(set(a)), len(set(b)), 1))) for a, b in pairs) / len(pairs)
    frac = same / float(len(pairs))
    return dict(n=len(pairs), identical=same, frac=frac, mean_overlap=mean_overlap, threshold=threshold,
                state="GATE_MET" if frac >= threshold else "GATE_NOT_MET")
