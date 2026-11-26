"""Triton kernel for the refresh step of the complement correction: one split-KV pass over the cache that returns, per query head, the softmax mass on the selected set (alpha), the normalised output of the omitted keys (u) and the log-normalisers."""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

SINK = 4
BLOCK = 128
LOG2E = 1.4426950408889634


@triton.jit
def pc_split_kernel(Q, K, V, IDX, N_PTR, LO_PTR, MP, LP, OP, scale_log2, NSEL,
                    sq_h, sk_n, sk_h, sv_n, sv_h, si_h, sm_h, sm_r, so_h, so_r, so_s,
                    G: tl.constexpr, SINK: tl.constexpr, BLOCK: tl.constexpr, CH: tl.constexpr, D: tl.constexpr,
                    BN: tl.constexpr, NSELP: tl.constexpr, NSTAGE: tl.constexpr, PVM: tl.constexpr, UPC: tl.constexpr):
    s = tl.program_id(0)
    g = tl.program_id(1).to(tl.int64)
    n = tl.load(N_PTR).to(tl.int32)
    lo = tl.load(LO_PTR).to(tl.int32)
    rows = tl.arange(0, 16)
    rh = rows % 8
    is_s = rows < 8
    rowv = rh < G
    hq = g * G + rh
    od = tl.arange(0, D)
    ar = tl.arange(0, BN)
    cols = tl.arange(0, NSELP)
    q = tl.load(Q + hq[:, None] * sq_h + od[None, :], mask=rowv[:, None], other=0.0)
    if UPC:
        qd = q.to(tl.float32)
    else:
        qd = q.to(tl.bfloat16)
    idxv = tl.load(IDX + hq[:, None] * si_h + cols[None, :], mask=rowv[:, None] & (cols < NSEL)[None, :], other=-1).to(tl.int32)
    start = s * CH
    nit = tl.minimum((tl.maximum(n - start, 0) + BN - 1) // BN, CH // BN)
    m_i = tl.full([16], float("-inf"), tl.float32)
    l_i = tl.zeros([16], tl.float32)
    acc = tl.zeros([16, D], tl.float32)
    for it in tl.range(0, nit, num_stages=NSTAGE):
        t0 = start + it * BN
        pos = t0 + ar
        valid = pos < n
        bsel = tl.sum((idxv == (t0 // BLOCK)).to(tl.int32), 1) > 0
        ts = (pos < SINK) | (pos >= lo)
        sel2 = bsel[:, None] | ts[None, :]
        inset = tl.where(is_s[:, None], sel2, sel2 == 0) & valid[None, :] & rowv[:, None]
        p64 = pos.to(tl.int64)
        k = tl.load(K + g * sk_h + p64[:, None] * sk_n + od[None, :], mask=valid[:, None], other=0.0)
        if UPC:
            sc = tl.dot(qd, tl.trans(k.to(tl.float32)), input_precision="ieee") * scale_log2
        else:
            sc = tl.dot(qd, tl.trans(k)) * scale_log2
        sc = tl.where(inset, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        al = tl.exp2(m_i - m_safe)
        p = tl.where(inset, tl.exp2(sc - m_safe[:, None]), 0.0)
        v = tl.load(V + g * sv_h + p64[:, None] * sv_n + od[None, :], mask=valid[:, None], other=0.0)
        if UPC:
            pv = tl.dot(p, v.to(tl.float32), input_precision="ieee")
        elif PVM == 0:
            ph = p.to(tl.bfloat16)
            pl = (p - ph.to(tl.float32)).to(tl.bfloat16)
            pv = tl.dot(ph, v) + tl.dot(pl, v)
        elif PVM == 1:
            pv = tl.dot(p, v.to(tl.float32), input_precision="ieee")
        else:
            pv = tl.dot(p.to(tl.bfloat16), v)
        acc = acc * al[:, None] + pv
        l_i = l_i * al + tl.sum(p, 1)
        m_i = m_new
    half = rows // 8
    tl.store(MP + hq * sm_h + half * sm_r + s, m_i, mask=rowv)
    tl.store(LP + hq * sm_h + half * sm_r + s, l_i, mask=rowv)
    tl.store(OP + hq[:, None] * so_h + half[:, None] * so_r + s * so_s + od[None, :], acc, mask=rowv[:, None])


@triton.jit
def pc_merge_kernel(MP, LP, OP, O, U, SC, NS, sm_h, sm_r, so_h, so_r, so_s, so_oh, ssc_h,
                    NSP: tl.constexpr, D: tl.constexpr, DB: tl.constexpr):
    h = tl.program_id(0)
    db = tl.program_id(1)
    os_ = tl.arange(0, NSP)
    od = db * DB + tl.arange(0, DB)
    mk = os_ < NS
    ms0 = tl.load(MP + h * sm_h + os_, mask=mk, other=float("-inf"))
    ls0 = tl.load(LP + h * sm_h + os_, mask=mk, other=0.0)
    msA = tl.load(MP + h * sm_h + sm_r + os_, mask=mk, other=float("-inf"))
    lsA = tl.load(LP + h * sm_h + sm_r + os_, mask=mk, other=0.0)
    mx0 = tl.max(ms0, 0)
    mx0 = tl.where(mx0 == float("-inf"), 0.0, mx0)
    mxA = tl.max(msA, 0)
    mxA = tl.where(mxA == float("-inf"), 0.0, mxA)
    w0 = tl.where(ls0 > 0, tl.exp2(ms0 - mx0), 0.0)
    w1 = tl.where(lsA > 0, tl.exp2(msA - mxA), 0.0)
    L0 = tl.sum(w0 * ls0, 0)
    L1 = tl.sum(w1 * lsA, 0)
    o0 = tl.load(OP + h * so_h + os_[:, None] * so_s + od[None, :], mask=mk[:, None], other=0.0)
    o1 = tl.load(OP + h * so_h + so_r + os_[:, None] * so_s + od[None, :], mask=mk[:, None], other=0.0)
    n0 = tl.sum(w0[:, None] * o0, 0)
    n1 = tl.sum(w1[:, None] * o1, 0)
    Zs = tl.where(L0 > 0, (mx0 + tl.log2(tl.where(L0 > 0, L0, 1.0))) * 0.6931471805599453, float("-inf"))
    Zu = tl.where(L1 > 0, (mxA + tl.log2(tl.where(L1 > 0, L1, 1.0))) * 0.6931471805599453, float("-inf"))
    Zm = tl.maximum(Zs, Zu)
    Zm = tl.where(Zm == float("-inf"), 0.0, Zm)
    Z = Zm + tl.log(tl.exp(Zs - Zm) + tl.exp(Zu - Zm))
    alpha = tl.exp(Zs - Z)
    beta = tl.exp(Zu - Z)
    osel = n0 / tl.where(L0 > 0, L0, 1.0)
    u = n1 / tl.where(L1 > 0, L1, 1.0)
    tl.store(O + h * so_oh + od, alpha * osel + beta * u)
    tl.store(U + h * so_oh + od, u)
    first = db == 0
    tl.store(SC + 0 * ssc_h + h, alpha, mask=first)
    tl.store(SC + 1 * ssc_h + h, beta, mask=first)
    tl.store(SC + 2 * ssc_h + h, Zu, mask=first)
    tl.store(SC + 3 * ssc_h + h, Zs, mask=first)
    tl.store(SC + 4 * ssc_h + h, Z, mask=first)


class PCWorkspace:

    def __init__(self, Hq, Hkv, D, cap, ch=4096, device="cuda"):
        assert Hq % Hkv == 0 and Hq // Hkv <= 8 and ch % BLOCK == 0
        self.Hq, self.Hkv, self.D, self.cap, self.ch, self.G = Hq, Hkv, D, cap, ch, Hq // Hkv
        self.NS = -(-cap // ch)
        f = dict(device=device, dtype=torch.float32)
        self.MP = torch.empty(Hq, 2, self.NS, **f)
        self.LP = torch.empty_like(self.MP)
        self.OP = torch.empty(Hq, 2, self.NS, D, **f)
        self.o = torch.empty(Hq, D, **f)
        self.u = torch.empty(Hq, D, **f)
        self.sc = torch.empty(5, Hq, **f)


def correction_refresh_kernel(q, K, V, idx, n_dev, lo_dev, scaling, ws, bn=64, num_warps=4, num_stages=2, merge_db=64, pvm="split2"):
    Hq, D = q.shape
    CAP, Hkv, _ = K.shape
    assert Hq == ws.Hq and D == ws.D and Hkv == ws.Hkv and CAP <= ws.NS * ws.ch and K.stride(2) == 1 and V.stride(2) == 1
    assert BLOCK % bn == 0 and ws.ch % bn == 0 and q.stride(1) == 1 and idx.shape[0] == Hq and D % merge_db == 0
    upc = os.environ.get("TRITON_INTERPRET") == "1"
    nsel = idx.shape[1]
    pv = {"split2": 0, "ieee": 1, "bf16": 2}[pvm]
    pc_split_kernel[(ws.NS, Hkv)](q, K, V, idx, n_dev, lo_dev, ws.MP, ws.LP, ws.OP, float(scaling) * LOG2E, nsel,
                                  q.stride(0), K.stride(0), K.stride(1), V.stride(0), V.stride(1), idx.stride(0),
                                  ws.MP.stride(0), ws.MP.stride(1), ws.OP.stride(0), ws.OP.stride(1), ws.OP.stride(2),
                                  G=ws.G, SINK=SINK, BLOCK=BLOCK, CH=ws.ch, D=D, BN=bn, NSELP=triton.next_power_of_2(nsel),
                                  NSTAGE=num_stages, PVM=pv, UPC=upc, num_warps=num_warps)
    pc_merge_kernel[(Hq, D // merge_db)](ws.MP, ws.LP, ws.OP, ws.o, ws.u, ws.sc, ws.NS, ws.MP.stride(0), ws.MP.stride(1),
                                         ws.OP.stride(0), ws.OP.stride(1), ws.OP.stride(2), ws.o.stride(0), ws.sc.stride(0),
                                         NSP=triton.next_power_of_2(ws.NS), D=D, DB=merge_db, num_warps=4)
    sc = ws.sc
    return dict(o=ws.o, u=ws.u, alpha=sc[0], beta=sc[1], Zu=sc[2], Zs=sc[3], Z=sc[4])


_WS = {}


def get_workspace(Hq, Hkv, D, cap, device, ch=4096):
    key = (Hq, Hkv, D, cap, str(device), ch)
    if key not in _WS:
        _WS[key] = PCWorkspace(Hq, Hkv, D, cap, ch=ch, device=device)
    return _WS[key]


def exact_pass_triton(q, K, V, n, lo, top, scaling, G, sink, block, chunk=None, ws=None, **kw):
    assert sink == SINK and block == BLOCK and V.shape[2] == K.shape[2], "kernel is built for SINK=4, BLOCK=128, dv == dh"
    CAP, Hkv, dh = K.shape
    if q.dtype != torch.bfloat16:
        q = q.to(torch.bfloat16)
    if ws is None:
        ws = get_workspace(q.shape[0], Hkv, dh, CAP, q.device)
    return correction_refresh_kernel(q.contiguous(), K, V, top, n, lo, scaling, ws, **kw)
