"""Graph-safe every-step re-selection arms (Quest-style and PinKV re-selection) used as comparison in the selection-rule experiment."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from pinpoint.decode import core as core

SINK = core.SINK
BLOCK = core.BLOCK
NSEL = core.NSEL
KSEL = core.KSEL
PAGE = core.PAGE
QUEST_PAGES = core.QUEST_PAGES
TAIL_MAX = core.TAIL_MAX
PACK_WIDTH = core.PACK_WIDTH
MODES = ("rsel_G", "questdyn_G")

_FG = {}


def bind(fg_module):
    _FG["fg"] = fg_module


@triton.jit
def _blk_lse_dev(q_ptr, k_ptr, t_ptr, out_all, out_blk, G: tl.constexpr, SINK: tl.constexpr,
                 M: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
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
        k = tl.load(k_ptr + g * skh + rn[None, :] * skn + rd[:, None], mask=rn[None, :] <= t, other=0.0)
        acc += tl.dot(q, k)
    s = acc.to(tl.bfloat16).to(tl.float32)
    valid = rn[None, :] <= t
    s = tl.where(valid, s, float("-inf"))
    m = tl.max(s, 1)
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    lse_all = m_safe + tl.log(tl.sum(tl.exp(s - m_safe[:, None]), 1))
    lse_all = tl.where(m == float("-inf"), float("-inf"), lse_all)
    sb = tl.where(rn[None, :] < SINK, float("-inf"), s)
    mb = tl.max(sb, 1)
    mb_safe = tl.where(mb == float("-inf"), 0.0, mb)
    lse_b = mb_safe + tl.log(tl.sum(tl.exp(sb - mb_safe[:, None]), 1))
    lse_b = tl.where(mb == float("-inf"), float("-inf"), lse_b)
    tl.store(out_all + (h * NB + b) * M + rm, lse_all)
    tl.store(out_blk + (h * NB + b) * M + rm, lse_b)


def block_mass_dev(Q, kd0, len_dev, nblk_dev, sink=SINK):
    Hq, M, D = Q.shape
    CAP, Hkv, dh = kd0.shape
    G = Hq // Hkv
    NB = CAP // BLOCK
    Qb = Q.to(torch.bfloat16).contiguous()
    out_all = torch.empty(Hq, NB, M, device=Q.device, dtype=torch.float32)
    out_blk = torch.empty_like(out_all)
    _blk_lse_dev[(Hq, NB)](Qb, kd0, len_dev, out_all, out_blk, G=G, SINK=sink, M=M, D=D, BN=BLOCK, BD=64,
                           sqh=Qb.stride(0), sqm=Qb.stride(1), skh=dh, skn=Hkv * dh, num_warps=8, num_stages=2)
    lse = torch.logsumexp(out_all, 1)
    P = torch.exp(out_blk - lse[:, None, :]).sum(2)
    bidx = torch.arange(NB, device=Q.device)
    return torch.where(bidx[None, :] < nblk_dev, P, torch.full_like(P, float("-inf")))


def _append(st, k, v):
    slot = st.cld.long()
    st.Kd[st.ar, slot] = k
    st.Vd[st.ar, slot] = v
    st.cld.add_(1)


def _attend(st, q):
    o = _FG["fg"]._fai.flash_attn_with_kvcache(q[0][:, None, None, :].contiguous(), st.Kp, st.Vp,
                                               cache_seqlens=st.clp, softmax_scale=st.scaling, causal=False)
    o = o[0] if isinstance(o, (tuple, list)) else o
    return o.view(st.Bt, st.Hq, st.dv).float()


def block_keys(top, nblk_dev):
    blk = top.sort(1).values.long()
    base = torch.arange(BLOCK, device=top.device, dtype=torch.long)
    pos = blk[:, :, None] * BLOCK + base[None, None, :]
    bad = (blk[:, :, None] >= nblk_dev.view(1, 1, 1)) | (pos < SINK)
    pos = torch.where(bad, torch.full_like(pos, -1), pos)
    return pos.reshape(top.shape[0], NSEL * BLOCK)


def pack_fixed(st, sel, lo_dev):
    R = st.Hq
    dev = st.Kd.device
    n = st.cld.long()
    sel = torch.where(sel >= lo_dev.view(1, 1), torch.full_like(sel, -1), sel)
    sinks = torch.arange(SINK, device=dev, dtype=torch.long)[None].expand(R, -1)
    tp = lo_dev.view(1, 1) + torch.arange(TAIL_MAX, device=dev, dtype=torch.long)[None]
    tail = torch.where(tp < n.view(1, 1), tp, torch.full_like(tp, -1)).expand(R, -1)
    pos = torch.cat([sinks, tail, sel.long()], 1)
    valid = pos >= 0
    order = torch.argsort(valid.to(torch.int32), dim=1, descending=True, stable=True)
    pos = pos.gather(1, order)
    valid = valid.gather(1, order)
    lens = valid.sum(1).to(torch.int32)
    pc = pos.clamp_min(0)
    gidx = (torch.arange(R, device=dev) // st.G)[:, None]
    kt = st.Kd[0].permute(1, 0, 2)
    vt = st.Vd[0].permute(1, 0, 2)
    W = pos.shape[1]
    st.Kp[:, :W, 0] = kt[gidx, pc]
    st.Vp[:, :W, 0] = vt[gidx, pc]
    st.clp.copy_(lens)


def _rsel_step(st, q, k, v):
    _append(st, k, v)
    qn = (q[0].float() * st.scaling)[:, None, :]
    st._gq_qring.copy_(torch.cat([st._gq_qring[:, 1:], qn], 1))
    P = block_mass_dev(st._gq_qring, st.Kd[0], st.cld, st._gq_nblk)
    top = P.topk(NSEL, 1).indices
    sel = block_keys(top, st._gq_nblk)
    st._gq_sel.copy_(sel)
    pack_fixed(st, sel, st._gq_lo)
    return _attend(st, q)


def _quest_step(st, q, k, v):
    _append(st, k, v)
    Hkv, Gq, dh = st.Hkv, st.G, st.dh
    qv = (q[0].float() * st.scaling).view(Hkv, Gq, dh)
    qp, qn = qv.clamp(min=0), qv.clamp(max=0)
    sc = torch.bmm(qp, st._gq_qmax.transpose(1, 2)) + torch.bmm(qn, st._gq_qmin.transpose(1, 2))
    pmax = st._gq_qmax.shape[1]
    pid = torch.arange(pmax, device=sc.device, dtype=torch.long)
    sc = torch.where(pid[None, None, :] < st._gq_pages.view(1, 1, 1), sc, torch.full_like(sc, float("-inf")))
    top = sc.reshape(st.Hq, -1).topk(QUEST_PAGES, 1).indices
    keys = (top[:, :, None] * PAGE + torch.arange(PAGE, device=sc.device, dtype=torch.long)).reshape(st.Hq, -1)
    keys = torch.where(keys < SINK, torch.full_like(keys, -1), keys)
    st._gq_sel.copy_(keys)
    pack_fixed(st, keys, st._gq_lo)
    return _attend(st, q)


def graph_step(st, q, k, v):
    if st.mode == "rsel_G":
        return _rsel_step(st, q, k, v)
    if st.mode == "questdyn_G":
        return _quest_step(st, q, k, v)
    raise RuntimeError("graph_step called in mode %r" % (st.mode,))


def ensure_buffers(st, cap):
    dev = st.Kd.device
    if getattr(st, "_gq_ready", False):
        return
    core.check_blocks(cap)
    st._gq_qring = torch.zeros(st.Hq, core.NSEL, st.dh, dtype=torch.float32, device=dev)
    st._gq_lo = torch.zeros(1, dtype=torch.long, device=dev)
    st._gq_nblk = torch.zeros(1, dtype=torch.long, device=dev)
    st._gq_pages = torch.zeros(1, dtype=torch.long, device=dev)
    st._gq_sel = torch.full((st.Hq, KSEL), -1, dtype=torch.long, device=dev)
    pmax = cap // PAGE
    st._gq_qmin = torch.zeros(st.Hkv, pmax, st.dh, dtype=torch.float32, device=dev)
    st._gq_qmax = torch.zeros(st.Hkv, pmax, st.dh, dtype=torch.float32, device=dev)
    st._gq_ready = True


def setup_arm(st, lo0, mode):
    st._gq_lo.fill_(int(lo0))
    st._gq_nblk.fill_(int(lo0) // BLOCK)
    st._gq_pages.fill_(int(lo0) // PAGE)
    if mode == "rsel_G":
        st._gq_qring.copy_(st.qtail[:, -core.NSEL:].float() * st.scaling)
    elif mode == "questdyn_G":
        quest_meta(st)
    else:
        raise RuntimeError("setup_arm: unknown mode %r" % (mode,))


def quest_meta(st):
    cap = st.Kd.shape[1]
    kv = st.Kd[0].reshape(cap // PAGE, PAGE, st.Hkv, st.dh)
    st._gq_qmin.copy_(kv.amin(1).float().permute(1, 0, 2))
    st._gq_qmax.copy_(kv.amax(1).float().permute(1, 0, 2))
