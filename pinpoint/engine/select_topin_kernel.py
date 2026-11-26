from __future__ import annotations

import time

import torch
import triton
import triton.language as tl

from pinpoint.engine import pack_core as xc
from pinpoint.engine import qtail_cache as sa
from pinpoint.engine import step_timing as stt

BS = stt.BS


@triton.jit
def _blk_lse(q_ptr, k_ptr, out_all, out_blk, t, NB, G: tl.constexpr, SINK: tl.constexpr,
             M: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
             sqh, sqm, skh, skn):
    h = tl.program_id(0); b = tl.program_id(1)
    g = h // G
    rm = tl.arange(0, M); rn = b * BN + tl.arange(0, BN)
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


def block_mass_fused(Q, K, t, nblk):
    Hq, M, D = Q.shape; Hkv = K.shape[0]; G = Hq // Hkv
    Qb = Q.to(torch.bfloat16).contiguous(); Kc = K.contiguous()
    NB = (t + 1 + BS - 1) // BS
    out_all = torch.empty(Hq, NB, M, device=Q.device, dtype=torch.float32)
    out_blk = torch.empty_like(out_all)
    _blk_lse[(Hq, NB)](Qb, Kc, out_all, out_blk, t, NB, G=G, SINK=sa.SINK, M=M, D=D, BN=BS, BD=64,
                       sqh=Qb.stride(0), sqm=Qb.stride(1), skh=Kc.stride(0), skn=Kc.stride(1), num_warps=8, num_stages=2)
    lse = torch.logsumexp(out_all, 1)
    return torch.exp(out_blk[:, :nblk] - lse[:, None, :]).sum(2)



def _t():
    torch.cuda.synchronize(); return time.perf_counter()


def sel_fused(G, led):
    out = {}
    for lid, st in G.st.items():
        n, K, nb, lo, Q = stt._layer_inputs(st)
        nblk = nb * 512 // BS
        t0 = _t(); P = block_mass_fused(Q, K, n - 1, nblk)
        t1 = _t(); top = P.topk(stt.NSEL, 1).indices.sort(1).values
        out[lid] = xc.blocks_to_pos(top, BS, sa.SINK)
        t2 = _t(); led["sel_logits"] += (t1 - t0) * 1e3; led["sel_pick"] += (t2 - t1) * 1e3
    return out
