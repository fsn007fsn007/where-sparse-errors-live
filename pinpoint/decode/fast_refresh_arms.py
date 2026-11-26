"""Fast refresh path: fused scan, log-sum-exp and top-k, and a single-kernel pack rewrite of the packed buffer."""
from __future__ import annotations

import json
import os
import re
import time

from pinpoint.decode import refresh_arms as REFRESH

SINK, BLOCK, NSEL, TAIL_MAX = 4, 128, 64, 1600
KSEL = NSEL * BLOCK
KEY_EV_PREFIX = "fastref_ev_"
VARIANTS = {
    "F": ("fused", "ref"), "P": ("ref", "exact"), "D": ("ref", "delta"),
    "FP": ("fused", "exact"), "FD": ("fused", "delta"),
    "XP": ("fused8", "exact"),
    "SP": ("summary", "exact"),
}
APPROX_VARIANTS = ("SP",)
DEFAULT_ARMS = ("dense_FA3", "refresh_R16", "spF_R16", "spP_R16", "spD_R16", "spFP_R16", "spFD_R16")


def parse_sp_arm(name):
    m = re.fullmatch(r"sp([A-Z]+)_R(\d+)", name)
    if not m or m.group(1) not in VARIANTS or int(m.group(2)) < 1:
        raise ValueError(f"unknown FastRef arm {name!r}")
    v = m.group(1)
    return dict(kind="sp", variant=v, R=int(m.group(2)), scan=VARIANTS[v][0], pack=VARIANTS[v][1], mode="sp_" + v)


def parse_any(name):
    if name == "dense_FA3":
        return "control", None
    m = re.fullmatch(r"refresh_R(\d+)", name)
    if m and int(m.group(1)) >= 1:
        return "ref", int(m.group(1))
    return "sp", parse_sp_arm(name)


def event_key(variant):
    return REFRESH.KEY_RSEL if variant == "ref" else KEY_EV_PREFIX + variant


def assign_slots_py(prev, new):
    K = len(new)
    where_prev = {b: s for s, b in enumerate(prev) if b >= 0}
    slot_of = {}
    for b in new:
        if b in where_prev:
            slot_of[b] = where_prev[b]
    free = [s for s in range(K) if prev[s] not in set(new)]
    fi = 0
    for b in new:
        if b not in slot_of:
            slot_of[b] = free[fi]; fi += 1
    slot_ids = list(prev)
    for b, s in slot_of.items():
        slot_ids[s] = b
    return slot_ids, [a != b for a, b in zip(slot_ids, prev)]


def delta_layout_rows(slot_ids, lo, n, nsel=NSEL, block=BLOCK, sink=SINK):
    b0 = 1 if 0 in slot_ids else 0
    rows = list(range(sink))
    for b in slot_ids:
        for r in range(block):
            rows.append(lo + r if (b == 0 and r < sink) else b * block + r)
    rows += list(range(lo + sink * b0, n))
    return rows


def exact_layout_rows(top_sorted, lo, n, nsel=NSEL, block=BLOCK, sink=SINK):
    rows = list(range(sink)) + list(range(lo, n))
    for b in top_sorted:
        rows += [b * block + r for r in range(block) if b * block + r >= sink]
    return rows


def predict_ms_per_token(pinned_ms, E_ms, R):
    return pinned_ms + E_ms / R


def categorize_kernel(name):
    n = name.lower()
    if "_blk_lse" in n or "_scan_k" in n:
        return "scan"
    if "_mass" in n or "_lse_k" in n or "logsumexp" in n or "log_softmax" in n:
        return "score_reduce"
    if "topk" in n or "radixsort" in n or "radix" in n or "bitonic" in n or "gathertopk" in n or "sbtopk" in n or "mbtopk" in n:
        return "topk"
    if any(w in n for w in ("index", "gather", "scatter", "sort", "argsort", "catarray", "cat_", "cumsum", "copy", "_pack_", "_slots_k",
                            "_tail_k", "where", "fill", "arange")):
        return "pack"
    if "reduce" in n or "exp" in n:
        return "score_reduce"
    return "other"


def split_by_category(kernel_us):
    out = {}
    for k, v in kernel_us.items():
        c = categorize_kernel(k)
        out[c] = out.get(c, 0.0) + v
    out["total"] = sum(v for k, v in out.items() if k != "total")
    return out


def parse_chrome_trace(path, steps=1):
    with open(path, encoding="utf-8") as f:
        tr = json.load(f)
    acc = {}
    for e in tr.get("traceEvents", []):
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e:
            acc[e["name"]] = acc.get(e["name"], 0.0) + float(e["dur"])
    return {k: v / steps for k, v in acc.items()}


def ids_compare(ref_events, new_events):
    n = min(len(ref_events), len(new_events))
    ev_eq = 0; ht = 0; he = 0; mo = 1.0; so = 0.0
    for a, b in zip(ref_events[:n], new_events[:n]):
        ok = True
        for la, lb in zip(a, b):
            for ha, hb in zip(la, lb):
                ht += 1
                ov = len(set(ha) & set(hb)) / max(1, len(ha))
                so += ov
                if list(ha) == list(hb):
                    he += 1
                else:
                    ok = False
                    mo = min(mo, ov)
        ev_eq += int(ok)
    return dict(events_ref=len(ref_events), events_new=len(new_events), events_compared=n, events_equal=ev_eq,
                heads_total=ht, heads_equal=he, min_overlap=mo, mean_overlap=(so / ht if ht else None), ALL_EQUAL=bool(n > 0 and ev_eq == n and len(ref_events) == len(new_events)))


def event_stats(sparse_step_ms, kinds):
    st = REFRESH.refresh_stats(sparse_step_ms, kinds, 0)
    st.pop("bytes_written_per_event", None); st.pop("bytes_written_total", None)
    return st


class Registry:

    def __init__(self):
        self.cold = {}
        self.warm_hits = {}

    def note(self, key, cap_ms, snap_ms, cold):
        if cold:
            self.cold[key] = dict(capture_ms=cap_ms, snapshot_ms=snap_ms)
        else:
            self.warm_hits[key] = self.warm_hits.get(key, 0) + 1

    def summary(self):
        return dict(cold_captures=self.cold, warm_reuses=self.warm_hits,
                    cold_total_ms=sum(v["capture_ms"] + v["snapshot_ms"] for v in self.cold.values()))


try:
    import torch
    import triton
    import triton.language as tl
    from pinpoint.decode import graph_arms as GA
    from pinpoint.decode import core as core
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False

if HAVE_TORCH:
    @triton.jit
    def _scan_k(q_ptr, k_ptr, t_ptr, out_all, out_b0, G: tl.constexpr, SINK: tl.constexpr,
                M: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr, KT: tl.constexpr,
                sqh, sqm, skh, skn):
        h = tl.program_id(0)
        b = tl.program_id(1)
        t = tl.load(t_ptr) - 1
        g = h // G
        NB = tl.num_programs(1)
        rm = tl.arange(0, M)
        rn = b * BN + tl.arange(0, BN)
        acc = tl.zeros((M, BN), dtype=tl.float32)
        for d0 in range(0, D, BD):
            rd = d0 + tl.arange(0, BD)
            q = tl.load(q_ptr + h * sqh + rm[:, None] * sqm + rd[None, :])
            if KT:
                kk = tl.load(k_ptr + g * skh + rn[:, None] * skn + rd[None, :], mask=rn[:, None] <= t, other=0.0)
                acc += tl.dot(q, tl.trans(kk))
            else:
                kk = tl.load(k_ptr + g * skh + rn[None, :] * skn + rd[:, None], mask=rn[None, :] <= t, other=0.0)
                acc += tl.dot(q, kk)
        s = acc.to(tl.bfloat16).to(tl.float32)
        valid = rn[None, :] <= t
        s = tl.where(valid, s, float("-inf"))
        m = tl.max(s, 1)
        m_safe = tl.where(m == float("-inf"), 0.0, m)
        lse_all = m_safe + tl.log(tl.sum(tl.exp(s - m_safe[:, None]), 1))
        lse_all = tl.where(m == float("-inf"), float("-inf"), lse_all)
        tl.store(out_all + (h * NB + b) * M + rm, lse_all)
        if b == 0:
            sb = tl.where(rn[None, :] < SINK, float("-inf"), s)
            mb = tl.max(sb, 1)
            mb_safe = tl.where(mb == float("-inf"), 0.0, mb)
            lse_b = mb_safe + tl.log(tl.sum(tl.exp(sb - mb_safe[:, None]), 1))
            lse_b = tl.where(mb == float("-inf"), float("-inf"), lse_b)
            tl.store(out_b0 + h * M + rm, lse_b)

    @triton.jit
    def _mass_k(all_ptr, b0_ptr, p_ptr, NB, M: tl.constexpr, CB: tl.constexpr):
        h = tl.program_id(0)
        rm = tl.arange(0, M)
        base = all_ptr + h * NB * M
        mx = tl.full((M,), float("-inf"), dtype=tl.float32)
        for c in range(0, NB, CB):
            rb = c + tl.arange(0, CB)
            x = tl.load(base + rb[:, None] * M + rm[None, :], mask=rb[:, None] < NB, other=float("-inf"))
            mx = tl.maximum(mx, tl.max(x, 0))
        mxs = tl.where(mx == float("-inf"), 0.0, mx)
        sm = tl.zeros((M,), dtype=tl.float32)
        for c in range(0, NB, CB):
            rb = c + tl.arange(0, CB)
            x = tl.load(base + rb[:, None] * M + rm[None, :], mask=rb[:, None] < NB, other=float("-inf"))
            sm += tl.sum(tl.exp(x - mxs[None, :]), 0)
        lse = tl.where(mx == float("-inf"), float("-inf"), mxs + tl.log(sm))
        b0row = tl.load(b0_ptr + h * M + rm)
        for c in range(0, NB, CB):
            rb = c + tl.arange(0, CB)
            x = tl.load(base + rb[:, None] * M + rm[None, :], mask=rb[:, None] < NB, other=float("-inf"))
            x = tl.where((rb == 0)[:, None], b0row[None, :], x)
            p = tl.sum(tl.exp(x - lse[None, :]), 1)
            tl.store(p_ptr + h * NB + rb, p, mask=rb < NB)

    @triton.jit
    def _lse_k(all_ptr, lse_ptr, NB, M: tl.constexpr, MR: tl.constexpr, CB: tl.constexpr):
        h = tl.program_id(0)
        rm = tl.program_id(1) * MR + tl.arange(0, MR)
        base = all_ptr + h * NB * M
        mx = tl.full((MR,), float("-inf"), dtype=tl.float32)
        for c in range(0, NB, CB):
            rb = c + tl.arange(0, CB)
            x = tl.load(base + rb[:, None] * M + rm[None, :], mask=rb[:, None] < NB, other=float("-inf"))
            mx = tl.maximum(mx, tl.max(x, 0))
        mxs = tl.where(mx == float("-inf"), 0.0, mx)
        sm = tl.zeros((MR,), dtype=tl.float32)
        for c in range(0, NB, CB):
            rb = c + tl.arange(0, CB)
            x = tl.load(base + rb[:, None] * M + rm[None, :], mask=rb[:, None] < NB, other=float("-inf"))
            sm += tl.sum(tl.exp(x - mxs[None, :]), 0)
        tl.store(lse_ptr + h * M + rm, tl.where(mx == float("-inf"), float("-inf"), mxs + tl.log(sm)))

    @triton.jit
    def _mass2_k(all_ptr, b0_ptr, lse_ptr, p_ptr, NB, M: tl.constexpr, CB: tl.constexpr):
        h = tl.program_id(0)
        rb = tl.program_id(1) * CB + tl.arange(0, CB)
        rm = tl.arange(0, M)
        lse = tl.load(lse_ptr + h * M + rm)
        b0row = tl.load(b0_ptr + h * M + rm)
        x = tl.load(all_ptr + h * NB * M + rb[:, None] * M + rm[None, :], mask=rb[:, None] < NB, other=float("-inf"))
        x = tl.where((rb == 0)[:, None], b0row[None, :], x)
        tl.store(p_ptr + h * NB + rb, tl.sum(tl.exp(x - lse[None, :]), 1), mask=rb < NB)

    @triton.jit
    def _topin_k(p_ptr, nblk_ptr, out_ptr, NB, NBP: tl.constexpr, K: tl.constexpr):
        h = tl.program_id(0)
        b = tl.arange(0, NBP)
        nblk = tl.load(nblk_ptr)
        x = tl.load(p_ptr + h * NB + b, mask=(b < NB) & (b < nblk), other=-1.0)
        bits = x.to(tl.int32, bitcast=True)
        lo = tl.sum(tl.zeros((1,), dtype=tl.int32), 0)
        hi = lo + 0x7F800000
        for _ in range(31):
            mid = lo + (hi - lo + 1) // 2
            c = tl.sum((bits >= mid).to(tl.int32), 0)
            ok = c >= K
            lo = tl.where(ok, mid, lo)
            hi = tl.where(ok, hi, mid - 1)
        gt = bits > lo
        eq = bits == lo
        need = K - tl.sum(gt.to(tl.int32), 0)
        ceq = tl.cumsum(eq.to(tl.int32), 0)
        sel = gt | (eq & (ceq <= need))
        rank = tl.cumsum(sel.to(tl.int32), 0) - 1
        tl.store(out_ptr + h * K + rank, b.to(tl.int64), mask=sel)

    SCAN_CFG = dict(BD=32, KT=False, num_warps=4, num_stages=3)
    SCAN_CFG_EXACT = dict(BD=32, KT=False, num_warps=8, num_stages=4)

    def fused_select(Q, kd0, len_dev, nblk_dev, nsel=NSEL, block=BLOCK, sink=SINK, cfg=None):
        cfg = dict(SCAN_CFG, **(cfg or {}))
        Hq, M, D = Q.shape
        CAP, Hkv, dh = kd0.shape
        G = Hq // Hkv
        NB = CAP // block
        Qb = Q.to(torch.bfloat16).contiguous()
        out_all = torch.empty(Hq, NB, M, device=Q.device, dtype=torch.float32)
        out_b0 = torch.empty(Hq, M, device=Q.device, dtype=torch.float32)
        _scan_k[(Hq, NB)](Qb, kd0, len_dev, out_all, out_b0, G=G, SINK=sink, M=M, D=D, BN=block, BD=cfg["BD"], KT=cfg["KT"],
                          sqh=Qb.stride(0), sqm=Qb.stride(1), skh=dh, skn=Hkv * dh, num_warps=cfg["num_warps"],
                          num_stages=cfg["num_stages"])
        lse = torch.empty(Hq, M, device=Q.device, dtype=torch.float32)
        _lse_k[(Hq, M // 8)](out_all, lse, NB, M=M, MR=8, CB=256, num_warps=4)
        P = torch.empty(Hq, NB, device=Q.device, dtype=torch.float32)
        _mass2_k[(Hq, triton.cdiv(NB, 64))](out_all, out_b0, lse, P, NB, M=M, CB=64, num_warps=4)
        ids = torch.zeros(Hq, nsel, device=Q.device, dtype=torch.int64)
        _topin_k[(Hq,)](P, nblk_dev, ids, NB, NBP=triton.next_power_of_2(NB), K=nsel, num_warps=8)
        return ids

    @triton.jit
    def _pack_exact_k(top_ptr, kd_ptr, vd_ptr, kp_ptr, vp_ptr, n_ptr, lo_ptr, G: tl.constexpr, KS: tl.constexpr,
                      SINK: tl.constexpr, BLOCK: tl.constexpr, DH: tl.constexpr, DV: tl.constexpr, RB: tl.constexpr,
                      skn, svn, pkh, pvh):
        h = tl.program_id(0)
        c = tl.program_id(1)
        g = h // G
        n = tl.load(n_ptr).to(tl.int32)
        lo = tl.load(lo_ptr).to(tl.int32)
        b0 = (tl.load(top_ptr + h * KS) == 0).to(tl.int32)
        T = n - lo
        Ltot = SINK + T + KS * BLOCK - SINK * b0
        r = c * RB + tl.arange(0, RB)
        valid = r < Ltot
        j = r - SINK - T
        u = j + SINK * b0
        i = u // BLOCK
        w = u % BLOCK
        blk = tl.load(top_ptr + h * KS + i, mask=valid & (j >= 0), other=0).to(tl.int32)
        pos = tl.where(r < SINK, r, tl.where(j < 0, lo + (r - SINK), blk * BLOCK + w))
        rd = tl.arange(0, DH)
        kv = tl.load(kd_ptr + pos[:, None] * skn + g * DH + rd[None, :], mask=valid[:, None], other=0.0)
        tl.store(kp_ptr + h * pkh + r[:, None] * DH + rd[None, :], kv, mask=valid[:, None])
        rv = tl.arange(0, DV)
        vv = tl.load(vd_ptr + pos[:, None] * svn + g * DV + rv[None, :], mask=valid[:, None], other=0.0)
        tl.store(vp_ptr + h * pvh + r[:, None] * DV + rv[None, :], vv, mask=valid[:, None])

    @triton.jit
    def _slots_k(slot_ptr, chg_ptr, kd_ptr, vd_ptr, kp_ptr, vp_ptr, lo_ptr, G: tl.constexpr, KS: tl.constexpr,
                 SINK: tl.constexpr, BLOCK: tl.constexpr, DH: tl.constexpr, DV: tl.constexpr, RB: tl.constexpr,
                 skn, svn, pkh, pvh):
        h = tl.program_id(0)
        s = tl.program_id(1)
        g = h // G
        blk = tl.load(slot_ptr + h * KS + s).to(tl.int32)
        ch = tl.load(chg_ptr + h * KS + s)
        lo = tl.load(lo_ptr).to(tl.int32)
        rd = tl.arange(0, DH)
        rv = tl.arange(0, DV)
        if s == 0:
            rs = tl.arange(0, SINK)
            ks = tl.load(kd_ptr + rs[:, None] * skn + g * DH + rd[None, :])
            tl.store(kp_ptr + h * pkh + rs[:, None] * DH + rd[None, :], ks)
            vs = tl.load(vd_ptr + rs[:, None] * svn + g * DV + rv[None, :])
            tl.store(vp_ptr + h * pvh + rs[:, None] * DV + rv[None, :], vs)
        if ch != 0:
            for r0 in range(0, BLOCK, RB):
                r = r0 + tl.arange(0, RB)
                pos = tl.where((blk == 0) & (r < SINK), lo + r, blk * BLOCK + r)
                dst = SINK + s * BLOCK + r
                kv = tl.load(kd_ptr + pos[:, None] * skn + g * DH + rd[None, :])
                tl.store(kp_ptr + h * pkh + dst[:, None] * DH + rd[None, :], kv)
                vv = tl.load(vd_ptr + pos[:, None] * svn + g * DV + rv[None, :])
                tl.store(vp_ptr + h * pvh + dst[:, None] * DV + rv[None, :], vv)

    @triton.jit
    def _tail_k(b0_ptr, kd_ptr, vd_ptr, kp_ptr, vp_ptr, n_ptr, lo_ptr, G: tl.constexpr, KS: tl.constexpr,
                SINK: tl.constexpr, BLOCK: tl.constexpr, DH: tl.constexpr, DV: tl.constexpr, RB: tl.constexpr,
                skn, svn, pkh, pvh):
        h = tl.program_id(0)
        c = tl.program_id(1)
        g = h // G
        n = tl.load(n_ptr).to(tl.int32)
        lo = tl.load(lo_ptr).to(tl.int32)
        b0 = tl.load(b0_ptr + h).to(tl.int32)
        i = c * RB + tl.arange(0, RB)
        key = lo + SINK * b0 + i
        valid = key < n
        dst = SINK + KS * BLOCK + i
        rd = tl.arange(0, DH)
        rv = tl.arange(0, DV)
        kv = tl.load(kd_ptr + key[:, None] * skn + g * DH + rd[None, :], mask=valid[:, None], other=0.0)
        tl.store(kp_ptr + h * pkh + dst[:, None] * DH + rd[None, :], kv, mask=valid[:, None])
        vv = tl.load(vd_ptr + key[:, None] * svn + g * DV + rv[None, :], mask=valid[:, None], other=0.0)
        tl.store(vp_ptr + h * pvh + dst[:, None] * DV + rv[None, :], vv, mask=valid[:, None])

    def _pack_strides(st):
        kd, vd = st.Kd[0], st.Vd[0]
        Hkv, dh = kd.shape[1], kd.shape[2]
        dv = vd.shape[2]
        return dict(skn=Hkv * dh, svn=Hkv * dv, pkh=st.Kp.stride(0), pvh=st.Vp.stride(0), DH=dh, DV=dv)

    @triton.jit
    def _scan_cand(q_ptr, k_ptr, t_ptr, cand_ptr, out_all, out_blk, G: tl.constexpr, SINK: tl.constexpr, M: tl.constexpr,
                   D: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr, sqh, sqm, skh, skn):
        h = tl.program_id(0)
        c = tl.program_id(1)
        NC = tl.num_programs(1)
        b = tl.load(cand_ptr + h * NC + c).to(tl.int32)
        t = tl.load(t_ptr) - 1
        g = h // G
        rm = tl.arange(0, M)
        rn = b * BN + tl.arange(0, BN)
        acc = tl.zeros((M, BN), dtype=tl.float32)
        for d0 in range(0, D, BD):
            rd = d0 + tl.arange(0, BD)
            q = tl.load(q_ptr + h * sqh + rm[:, None] * sqm + rd[None, :])
            kk = tl.load(k_ptr + g * skh + rn[None, :] * skn + rd[:, None], mask=rn[None, :] <= t, other=0.0)
            acc += tl.dot(q, kk)
        s = acc.to(tl.bfloat16).to(tl.float32)
        s = tl.where(rn[None, :] <= t, s, float("-inf"))
        m = tl.max(s, 1)
        m_safe = tl.where(m == float("-inf"), 0.0, m)
        lse_all = tl.where(m == float("-inf"), float("-inf"), m_safe + tl.log(tl.sum(tl.exp(s - m_safe[:, None]), 1)))
        sb = tl.where(rn[None, :] < SINK, float("-inf"), s)
        mb = tl.max(sb, 1)
        mb_safe = tl.where(mb == float("-inf"), 0.0, mb)
        lse_b = tl.where(mb == float("-inf"), float("-inf"), mb_safe + tl.log(tl.sum(tl.exp(sb - mb_safe[:, None]), 1)))
        tl.store(out_all + (h * NC + c) * M + rm, lse_all)
        tl.store(out_blk + (h * NC + c) * M + rm, lse_b)

    @triton.jit
    def _massc_k(blk_ptr, lse_ptr, p_ptr, NC, M: tl.constexpr, CB: tl.constexpr):
        h = tl.program_id(0)
        rb = tl.program_id(1) * CB + tl.arange(0, CB)
        rm = tl.arange(0, M)
        lse = tl.load(lse_ptr + h * M + rm)
        x = tl.load(blk_ptr + h * NC * M + rb[:, None] * M + rm[None, :], mask=rb[:, None] < NC, other=float("-inf"))
        tl.store(p_ptr + h * NC + rb, tl.sum(tl.exp(x - lse[None, :]), 1), mask=rb < NC)

    NCAND = 4 * NSEL

    def build_summaries(st, nblk):
        kd0 = st.Kd[0]
        CAP, Hkv, dh = kd0.shape
        NB = CAP // BLOCK
        if not hasattr(st, "_sp_kmin"):
            st._sp_kmin = torch.zeros(Hkv, NB, dh, dtype=kd0.dtype, device=kd0.device)
            st._sp_kmax = torch.zeros_like(st._sp_kmin)
        kmin, kmax = st._sp_kmin, st._sp_kmax
        for c0 in range(0, nblk, 512):
            c1 = min(nblk, c0 + 512)
            kv = kd0[c0 * BLOCK:c1 * BLOCK].view(c1 - c0, BLOCK, Hkv, dh)
            kmin[:, c0:c1] = kv.amin(1).permute(1, 0, 2)
            kmax[:, c0:c1] = kv.amax(1).permute(1, 0, 2)

    def summary_select(st, ncand=NCAND, nsel=NSEL):
        Q = st._gq_qring
        Hq, M, dh = Q.shape
        Hkv, NB = st._sp_kmax.shape[0], st._sp_kmax.shape[1]
        G = Hq // Hkv
        qp = Q.clamp(min=0).to(torch.bfloat16).view(Hkv, G * M, dh)
        qn = Q.clamp(max=0).to(torch.bfloat16).view(Hkv, G * M, dh)
        ub = torch.bmm(qp, st._sp_kmax.transpose(1, 2)).float() + torch.bmm(qn, st._sp_kmin.transpose(1, 2)).float()
        ub = ub.view(Hq, M, NB)
        bidx = torch.arange(NB, device=Q.device)
        ub = torch.where(bidx[None, None, :] < st._gq_nblk.view(1, 1, 1), ub, torch.full_like(ub, float("-inf")))
        w = torch.exp(ub - ub.amax(2, keepdim=True)).sum(1)
        cand = w.topk(ncand, 1).indices.sort(1).values.contiguous()
        Qb = Q.to(torch.bfloat16).contiguous()
        oall = torch.empty(Hq, ncand, M, device=Q.device, dtype=torch.float32)
        oblk = torch.empty_like(oall)
        _scan_cand[(Hq, ncand)](Qb, st.Kd[0], st.cld, cand, oall, oblk, G=G, SINK=SINK, M=M, D=dh, BN=BLOCK, BD=32,
                                sqh=Qb.stride(0), sqm=Qb.stride(1), skh=dh, skn=Hkv * dh, num_warps=4, num_stages=3)
        lse = torch.logsumexp(oall, 1)
        P = torch.empty(Hq, ncand, device=Q.device, dtype=torch.float32)
        _massc_k[(Hq, triton.cdiv(ncand, 64))](oblk, lse, P, ncand, M=M, CB=64, num_warps=4)
        idx = torch.zeros(Hq, nsel, device=Q.device, dtype=torch.int64)
        _topin_k[(Hq,)](P, torch.full((1,), ncand, dtype=torch.long, device=Q.device), idx, ncand, NBP=triton.next_power_of_2(ncand), K=nsel, num_warps=4)
        return torch.gather(cand, 1, idx).sort(1).values

    PACK_CFG = dict(rb=16, nw=4)

    def pack_exact(st, top, nsel=NSEL, rb=None, nw=None):
        rb = rb or PACK_CFG["rb"]; nw = nw or PACK_CFG["nw"]
        Hq = st.Hq
        n = st.cld
        lo = st._gq_lo
        b0 = (top[:, 0] == 0)
        st.clp.copy_((SINK + (n.long() - lo) + nsel * BLOCK - SINK * b0.long()).to(torch.int32))
        W = SINK + TAIL_MAX + nsel * BLOCK
        sd = _pack_strides(st)
        _pack_exact_k[(Hq, triton.cdiv(W, rb))](top, st.Kd[0], st.Vd[0], st.Kp, st.Vp, n, lo, G=st.G, KS=nsel, SINK=SINK,
                                                BLOCK=BLOCK, RB=rb, num_warps=nw, **sd)

    def assign_slots(prev, new):
        eq = new[:, :, None] == prev[:, None, :]
        retained = eq.any(2)
        slot_ret = eq.to(torch.int32).argmax(2)
        free = ~eq.any(1)
        free_order = torch.argsort((~free).to(torch.int32), dim=1, stable=True)
        rank = (torch.cumsum((~retained).to(torch.int32), 1) - 1).clamp_min(0).long()
        slot_new = torch.gather(free_order, 1, rank)
        slot = torch.where(retained, slot_ret, slot_new)
        slot_ids = prev.clone().scatter_(1, slot, new)
        return slot_ids, slot_ids != prev

    def pack_delta(st, top, nsel=NSEL, rb=16):
        Hq = st.Hq
        slot_ids, changed = assign_slots(st._sp_prev, top)
        st._sp_prev.copy_(slot_ids)
        b0 = (slot_ids == 0).any(1)
        n = st.cld
        lo = st._gq_lo
        st.clp.copy_((SINK + nsel * BLOCK + (n.long() - lo) - SINK * b0.long()).to(torch.int32))
        sd = _pack_strides(st)
        chg = changed.to(torch.int32).contiguous()
        _slots_k[(Hq, nsel)](slot_ids.contiguous(), chg, st.Kd[0], st.Vd[0], st.Kp, st.Vp, lo, G=st.G, KS=nsel, SINK=SINK,
                             BLOCK=BLOCK, RB=rb * 2, num_warps=4, **sd)
        _tail_k[(Hq, triton.cdiv(TAIL_MAX, rb))](b0.to(torch.int32).contiguous(), st.Kd[0], st.Vd[0], st.Kp, st.Vp, n, lo,
                                                 G=st.G, KS=nsel, SINK=SINK, BLOCK=BLOCK, RB=rb, num_warps=4, **sd)

    def sp_step(st, q, k, v, variant):
        scan, pack = VARIANTS[variant]
        GA._append(st, k, v)
        qn = (q[0].float() * st.scaling)[:, None, :]
        st._gq_qring.copy_(torch.cat([st._gq_qring[:, 1:], qn], 1))
        if scan == "summary":
            top = summary_select(st)
        elif scan in ("fused", "fused8"):
            top = fused_select(st._gq_qring, st.Kd[0], st.cld, st._gq_nblk, cfg=(SCAN_CFG_EXACT if scan == "fused8" else None))
        else:
            P = GA.block_mass_dev(st._gq_qring, st.Kd[0], st.cld, st._gq_nblk)
            top = P.topk(NSEL, 1).indices.sort(1).values
        st._sp_ids.copy_(top)
        if pack == "ref":
            sel = GA.block_keys(top, st._gq_nblk)
            st._gq_sel.copy_(sel)
            GA.pack_fixed(st, sel, st._gq_lo)
        elif pack == "exact":
            pack_exact(st, top)
        else:
            pack_delta(st, top)
        return GA._attend(st, q)

    def ensure_sp_buffers(st):
        if getattr(st, "_sp_ready", False):
            return
        st._sp_prev = torch.full((st.Hq, NSEL), -1, dtype=torch.long, device=st.Kd.device)
        st._sp_ids = torch.zeros(st.Hq, NSEL, dtype=torch.long, device=st.Kd.device)
        st._sp_ready = True

    def reset_sp_state(G):
        for st in G.st.values():
            ensure_sp_buffers(st)
            st._sp_prev.fill_(-1)

    def install(ch):
        if getattr(ch.BStateHybrid, "_fastref_on", False):
            return
        prev = ch.BStateHybrid.step

        def _dispatch(self, q, k, v):
            m = self.mode
            if isinstance(m, str) and m.startswith("sp_"):
                return sp_step(self, q, k, v, m[3:])
            return prev(self, q, k, v)

        ch.BStateHybrid.step = _dispatch
        ch.BStateHybrid._fastref_on = True

    def ids_of_layer(st, mode):
        if mode == REFRESH.RSEL_MODE:
            return (st._gq_sel.view(st.Hq, NSEL, BLOCK).max(2).values // BLOCK).to(torch.int32)
        return st._sp_ids.to(torch.int32)

    def run_refresh_variant(S, arm, R, variant, reg=None, ref_ids=None):
        L = REFRESH._L()
        G, pir = S.G, S.pir
        ids = list(G.st)
        mode = REFRESH.RSEL_MODE if variant == "ref" else "sp_" + variant
        key_ev = event_key(variant)
        keys = {"pin": REFRESH.KEY_PINQ, "refresh": key_ev}
        reset_sp_state(G)
        summary_build_ms = 0.0
        if VARIANTS.get(variant, ("", ""))[0] == "summary":
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for st in G.st.values():
                build_summaries(st, S.lo0 // BLOCK)
            torch.cuda.synchronize(); summary_build_ms = (time.perf_counter() - t0) * 1e3

        def cap(ctx, key, modes):
            c, s, cold = REFRESH._capture(S, key, modes)
            if reg is not None:
                reg.note(key, c, s, cold)
            REFRESH._account(ctx, c, s, cold)

        def pre(ctx):
            for st in G.st.values():
                GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
            cap(ctx, key_ev, REFRESH.uniform_modes(ids, mode))

        ctx = REFRESH._prepare(S, pre)
        if ctx is None:
            return None
        reset_sp_state(G)
        for st in G.st.values():
            GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
        cap(ctx, REFRESH.KEY_PINQ, REFRESH.uniform_modes(ids, REFRESH.PINQ_MODE))
        tokens, step_ms, kinds, ev_ids = list(ctx["toksA"]), [], [], []
        cur, j = ctx["sw"], 0
        while len(tokens) < S.max_new and tokens[-1] not in S.eos:
            sk = REFRESH.step_kind("refresh", j, R)
            pir.ensure_graph(G, S.graphs, keys[sk])
            d = L._decode(G, cur, 2, eos=S.eos, timed=True)
            new = d["tokens"][1:]
            if not new:
                break
            if sk == "refresh":
                ev_ids.append(torch.stack([ids_of_layer(st, mode) for st in G.st.values()]).cpu())
            tokens += new
            step_ms += [x * 1e3 for x in d["times"]]
            kinds.append(sk)
            cur = new[-1]
            j += 1
        for st in G.st.values():
            st.mode = REFRESH.DENSE_MODE
        sparse_tokens = len(tokens) - (ctx["k"] + 1)
        r = dict(tokens=tokens, route="sparse", sparse_tokens=sparse_tokens, sparse_ran=1 if sparse_tokens >= 1 else 0,
                 dense_warm_ms=sum(ctx["d1"]["times"]), decode_sparse_ms=sum(step_ms), select_ms=ctx["sel_ms"], topin_ms=ctx["topin_ms"],
                 pack_ms=ctx["pack_ms"], switch_ms=ctx["switch_ms"], capture_cold_ms=ctx["cap_cold_ms"],
                 capture_warm_ms=ctx["cap_warm_ms"], step_ms=ctx["d1"]["times"] + step_ms, sparse_step_ms=step_ms,
                 step_kinds=kinds, kind="refresh", R=R, dense_layers=[], graph_keys=keys)
        r["refresh"] = event_stats(step_ms, kinds)
        r["refresh"]["variant"] = variant
        r["refresh"]["summary_build_ms"] = summary_build_ms
        r["_ids"] = ev_ids
        return r

    def _ev_time(fn, reps=5, warm=2):
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); fn(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        ts.sort()
        return ts[len(ts) // 2]

    def component_times(S, lids):
        out = {}
        for lid in lids:
            st = S.G.st[lid]
            GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
            kd0 = st.Kd[0]
            P = GA.block_mass_dev(st._gq_qring, kd0, st.cld, st._gq_nblk)
            top = P.topk(NSEL, 1).indices
            sel = GA.block_keys(top, st._gq_nblk)
            out[lid] = dict(
                scan_ms=_ev_time(lambda: GA.block_mass_dev(st._gq_qring, kd0, st.cld, st._gq_nblk)),
                topin_ms=_ev_time(lambda: P.topk(NSEL, 1).indices),
                keypos_ms=_ev_time(lambda: GA.block_keys(top, st._gq_nblk)),
                pack_ms=_ev_time(lambda: GA.pack_fixed(st, sel, st._gq_lo)),
                fused_select_ms=_ev_time(lambda: fused_select(st._gq_qring, kd0, st.cld, st._gq_nblk)),
            )
        return out

    def profile_refresh(S, out_dir, n_rep=3):
        L = REFRESH._L()
        G, pir = S.G, S.pir
        ids = list(G.st)
        reset_sp_state(G)

        def pre(ctx):
            for st in G.st.values():
                GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
            REFRESH._account(ctx, *REFRESH._capture(S, REFRESH.KEY_RSEL, REFRESH.uniform_modes(ids, REFRESH.RSEL_MODE)))

        ctx = REFRESH._prepare(S, pre)
        for st in G.st.values():
            GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
        REFRESH._account(ctx, *REFRESH._capture(S, REFRESH.KEY_PINQ, REFRESH.uniform_modes(ids, REFRESH.PINQ_MODE)))
        cur = ctx["sw"]
        res = {}
        os.makedirs(out_dir, exist_ok=True)
        for tag, key in (("pinned", REFRESH.KEY_PINQ), ("refresh", REFRESH.KEY_RSEL)):
            pir.ensure_graph(G, S.graphs, key)
            d = L._decode(G, cur, 4, eos=None, timed=True)
            cur = d["tokens"][-1]
            ms = [x * 1e3 for x in d["times"]]
            path = os.path.join(out_dir, f"trace_{tag}.json")
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]) as prof:
                d = L._decode(G, cur, n_rep + 1, eos=None, timed=True)
                torch.cuda.synchronize()
            cur = d["tokens"][-1]
            prof.export_chrome_trace(path)
            ku = parse_chrome_trace(path, steps=n_rep)
            res[tag] = dict(step_ms=[x * 1e3 for x in d["times"]], warm_step_ms=ms, kernel_us=ku, split_us=split_by_category(ku))
            os.remove(path)
        ev, pn = res["refresh"]["split_us"], res["pinned"]["split_us"]
        res["event_split_ms"] = {c: (ev.get(c, 0.0) - pn.get(c, 0.0)) / 1e3 for c in set(ev) | set(pn)}
        res["event_step_ms_mean"] = sum(res["refresh"]["step_ms"]) / len(res["refresh"]["step_ms"])
        res["pinned_step_ms_mean"] = sum(res["pinned"]["step_ms"]) / len(res["pinned"]["step_ms"])
        res["E_graph_ms"] = res["event_step_ms_mean"] - res["pinned_step_ms_mean"]
        for st in G.st.values():
            st.mode = REFRESH.DENSE_MODE
        return res

    def dump_layers(S, out_dir, lids):
        os.makedirs(out_dir, exist_ok=True)
        for lid in lids:
            st = S.G.st[lid]
            GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
            n = int(st.cld[0])
            P = GA.block_mass_dev(st._gq_qring, st.Kd[0], st.cld, st._gq_nblk)
            top = P.topk(NSEL, 1).indices.sort(1).values
            torch.save(dict(K=st.Kd[0][:n].cpu(), V=st.Vd[0][:n].cpu(), ring=st._gq_qring.cpu(), n=n, lo=S.lo0, cap=st.Kd.shape[1],
                            P_ref=P.cpu(), ids_ref=top.cpu(), Hq=st.Hq, Hkv=st.Hkv, dh=st.dh, dv=st.dv, scaling=float(st.scaling)),
                       os.path.join(out_dir, f"layer{lid}.pt"))
