"""Guards for the packed key layout (capacity, offsets, row map). Standard library only."""
from __future__ import annotations

SINK = 4
TAIL_BLOCK = 512


class PackCheckError(RuntimeError):
    pass


def tail_start(n_prompt, window=512, block=TAIL_BLOCK, sink=SINK):
    p = n_prompt - 1
    nb = max(0, (p - window + 1) // block)
    return max(nb * block, sink)


def check_warmup(n_prompt, k, n_cache):
    want = n_prompt + k
    if n_cache != want:
        raise PackCheckError(f"cache length after {k} warm-up steps is {n_cache}, expected {want} (prompt {n_prompt} + {k})")
    return True


def fill_positions(n_cur, lo, sel_row, sink=SINK):
    if not (0 <= sink <= lo <= n_cur):
        raise PackCheckError(f"bad layout: sink {sink}, lo {lo}, n_cur {n_cur}")
    sel = [p if (0 <= p < lo) else -1 for p in sel_row]
    pos = list(range(sink)) + list(range(lo, n_cur)) + sel
    return [p for p in pos if p >= 0]


def head_stats(n_cur, lo, sel_row, sink=SINK):
    valid = fill_positions(n_cur, lo, sel_row, sink)
    sel_valid = [p for p in sel_row if sink <= p < lo]
    return dict(len=len(valid), dups=len(valid) - len(set(valid)), selected=len(set(sel_valid)),
                expected_len=sink + (n_cur - lo) + len(set(sel_valid)))


def check_pack_lengths(clp_by_layer, n_cur, lo, sel_by_layer, sink=SINK):
    tot_len, tot_sel, cnt = 0.0, 0.0, 0
    for lid, lens in clp_by_layer.items():
        rows = sel_by_layer[lid]
        if len(rows) != len(lens):
            raise PackCheckError(f"layer {lid}: {len(rows)} selection rows for {len(lens)} heads")
        for h, (got, row) in enumerate(zip(lens, rows)):
            s = head_stats(n_cur, lo, row, sink)
            if s["dups"]:
                raise PackCheckError(f"layer {lid} head {h}: {s['dups']} duplicate key(s) in the pack")
            if got != s["expected_len"]:
                raise PackCheckError(f"layer {lid} head {h}: pack length {got}, expected {s['expected_len']} "
                                     f"(sink {sink} + tail {n_cur - lo} + selected {s['selected']})")
            tot_len += got
            tot_sel += s["selected"]
            cnt += 1
    if cnt == 0:
        raise PackCheckError("no layers checked")
    return tot_len / cnt, tot_sel / cnt


def kv_head_of(h, group):
    return h // group


def covers_exactly_once(positions, n):
    return len(positions) == n and sorted(positions) == list(range(n))


def selected_total_per_head(total_valid_over_heads, n_heads):
    return total_valid_over_heads // max(1, n_heads)
