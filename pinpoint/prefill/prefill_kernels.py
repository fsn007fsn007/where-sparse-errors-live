"""Triton kernels used by PointPref: RMSNorm with the same reduction order as the framework, fused residual add, SiLU-multiply, gated norm and gate math for Gated DeltaNet layers."""
from __future__ import annotations
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _add_rms_kernel(X, R, W, Y, S, N, inv_n, eps, XH, XS0, XSA, ONE: tl.constexpr, HAS_R: tl.constexpr, STRIDED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    if STRIDED:
        xoff = (row // XH) * XS0 + (row % XH) * XSA
    else:
        xoff = row * N
    x = tl.load(X + xoff + cols, mask=m, other=0.0)
    if HAS_R:
        r = tl.load(R + row * N + cols, mask=m, other=0.0)
        s = (x.to(tl.float32) + r.to(tl.float32)).to(x.dtype)
        tl.store(S + row * N + cols, s, mask=m)
        x = s
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) * inv_n
    rs = tl.math.rsqrt(var + eps)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    if ONE:
        w = 1.0 + w
    y = (xf * rs) * w
    tl.store(Y + row * N + cols, y.to(x.dtype), mask=m)


def add_rms(x, res, weight, eps, one_plus=True):
    N = x.shape[-1]
    x2 = x.reshape(-1, N)
    rows = x2.shape[0]
    y = torch.empty_like(x2)
    s = torch.empty_like(x2) if res is not None else None
    BLOCK = triton.next_power_of_2(N)
    nw = 4 if BLOCK <= 2048 else 8
    if BLOCK <= 256:
        nw = 2
    _add_rms_kernel[(rows,)](x2, res.reshape(-1, N) if res is not None else x2, weight, y, s if s is not None else y, N, float(torch.tensor(1.0 / N, dtype=torch.float32)), eps,
                             1, 0, 0, ONE=one_plus, HAS_R=res is not None, STRIDED=False, BLOCK=BLOCK, num_warps=nw)
    return y.view(x.shape), (s.view(x.shape) if s is not None else None)


@triton.jit
def _silu_mul_kernel(G, U, O, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    g = tl.load(G + offs, mask=m, other=0.0)
    u = tl.load(U + offs, mask=m, other=0.0)
    gf = g.to(tl.float32)
    sil = libdevice.div_rn(gf, 1.0 + libdevice.exp(-gf))
    sb = sil.to(g.dtype)
    o = (sb.to(tl.float32) * u.to(tl.float32)).to(g.dtype)
    tl.store(O + offs, o, mask=m)


def silu_mul(gate, up):
    g = gate.contiguous(); u = up.contiguous()
    o = torch.empty_like(g)
    n = g.numel()
    BLOCK = 2048
    _silu_mul_kernel[(triton.cdiv(n, BLOCK),)](g, u, o, n, BLOCK=BLOCK, num_warps=8)
    return o


@triton.jit
def _gated_rms_kernel(X, Z, W, Y, N, inv_n, eps, W_F32: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(X + row * N + cols, mask=m, other=0.0)
    z = tl.load(Z + row * N + cols, mask=m, other=0.0).to(tl.float32)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) * inv_n
    hb = (xf * tl.math.rsqrt(var + eps)).to(x.dtype)
    w = tl.load(W + cols, mask=m, other=0.0)
    if W_F32:
        h2 = w * hb.to(tl.float32)
    else:
        h2 = (w.to(tl.float32) * hb.to(tl.float32)).to(x.dtype).to(tl.float32)
    sil = libdevice.div_rn(z, 1.0 + libdevice.exp(-z))
    y = h2 * sil
    tl.store(Y + row * N + cols, y.to(x.dtype), mask=m)


def gated_rms(x, z, weight, eps):
    N = x.shape[-1]
    x2 = x.reshape(-1, N).contiguous(); z2 = z.reshape(-1, N).contiguous()
    y = torch.empty_like(x2)
    BLOCK = triton.next_power_of_2(N)
    _gated_rms_kernel[(x2.shape[0],)](x2, z2, weight, y, N, float(torch.tensor(1.0 / N, dtype=torch.float32)), eps, W_F32=(weight.dtype == torch.float32),
                                      BLOCK=BLOCK, num_warps=1 if BLOCK <= 128 else 2)
    return y.view(x.shape)


@triton.jit
def _gates_kernel(A, B, NEGA, DTB, G, BETA, n_elem, H, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    h = offs % H
    a = tl.load(A + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=m, other=0.0).to(tl.float32)
    nega = tl.load(NEGA + h, mask=m, other=0.0)
    dtb = tl.load(DTB + h, mask=m, other=0.0).to(tl.float32)
    x = a + dtb
    sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
    tl.store(G + offs, nega * sp, mask=m)
    beta = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-b))
    tl.store(BETA + offs, beta.to(tl.bfloat16), mask=m)


def gates(a, b, neg_exp_A, dt_bias):
    H = a.shape[-1]
    a_ = a.contiguous(); b_ = b.contiguous()
    g = torch.empty(a_.shape, dtype=torch.float32, device=a.device)
    beta = torch.empty_like(b_)
    n = a_.numel()
    _gates_kernel[(triton.cdiv(n, 1024),)](a_, b_, neg_exp_A, dt_bias, g, beta, n, H, BLOCK=1024)
    return g, beta


def rms_strided(x, weight, eps, one_plus=True):
    assert x.dim() == 4 and x.shape[0] == 1 and x.stride(-1) == 1
    _, n, H, N = x.shape
    y = torch.empty((1, n, H, N), dtype=x.dtype, device=x.device)
    BLOCK = triton.next_power_of_2(N)
    _add_rms_kernel[(n * H,)](x, x, weight, y, y, N, float(torch.tensor(1.0 / N, dtype=torch.float32)), eps, H, x.stride(1), x.stride(2),
                              ONE=one_plus, HAS_R=False, STRIDED=True, BLOCK=BLOCK, num_warps=2 if BLOCK <= 256 else 8)
    return y


EXACT = True


@triton.jit
def _mul_rn(a, b):
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _lane_sq(X, R, xoff, roff, o, HAS_R: tl.constexpr):
    x = tl.load(X + xoff + o)
    if HAS_R:
        r = tl.load(R + roff + o)
        x = (x.to(tl.float32) + r.to(tl.float32)).to(x.dtype)
    xf = x.to(tl.float32)
    return _mul_rn(xf, xf)


@triton.jit
def _sumsq_torch(X, R, xoff, roff, HAS_R: tl.constexpr, VEC: tl.constexpr, S: tl.constexpr):
    t = tl.arange(0, 32)
    a0 = tl.zeros([32], tl.float32); a1 = tl.zeros([32], tl.float32); a2 = tl.zeros([32], tl.float32); a3 = tl.zeros([32], tl.float32)
    for s in tl.static_range(S):
        if VEC == 4:
            base = (s * 32 + t) * 4
            o0 = base; o1 = base + 1; o2 = base + 2; o3 = base + 3
        else:
            base = s * 128 + t
            o0 = base; o1 = base + 32; o2 = base + 64; o3 = base + 96
        a0 = a0 + _lane_sq(X, R, xoff, roff, o0, HAS_R)
        a1 = a1 + _lane_sq(X, R, xoff, roff, o1, HAS_R)
        a2 = a2 + _lane_sq(X, R, xoff, roff, o2, HAS_R)
        a3 = a3 + _lane_sq(X, R, xoff, roff, o3, HAS_R)
    v = ((a0 + a1) + a2) + a3
    v = tl.sum(tl.reshape(v, [16, 2]), axis=1)
    v = tl.sum(tl.reshape(v, [8, 2]), axis=1)
    v = tl.sum(tl.reshape(v, [4, 2]), axis=1)
    v = tl.sum(tl.reshape(v, [2, 2]), axis=1)
    return tl.sum(v, axis=0)


@triton.jit
def _add_rms_exact_kernel(X, R, W, Y, S, N, inv_n, eps, XH, XS0, XSA, ONE: tl.constexpr, HAS_R: tl.constexpr, STRIDED: tl.constexpr,
                          VEC: tl.constexpr, STEPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if STRIDED:
        xoff = (row // XH) * XS0 + (row % XH) * XSA
    else:
        xoff = row * N
    roff = row * N
    ssq = _sumsq_torch(X, R, xoff, roff, HAS_R, VEC, STEPS)
    mean = _mul_rn(ssq, inv_n)
    rs = tl.math.rsqrt(mean + eps)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(X + xoff + cols, mask=m, other=0.0)
    if HAS_R:
        r = tl.load(R + roff + cols, mask=m, other=0.0)
        x = (x.to(tl.float32) + r.to(tl.float32)).to(x.dtype)
        tl.store(S + roff + cols, x, mask=m)
    xf = x.to(tl.float32)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    if ONE:
        w = 1.0 + w
    y = (xf * rs) * w
    tl.store(Y + roff + cols, y.to(x.dtype), mask=m)


def _exact_cfg(N):
    if N > 128:
        return 4, N // 128
    return 1, N // 128


def add_rms_exact(x, res, weight, eps, one_plus=True):
    N = x.shape[-1]
    x2 = x.reshape(-1, N)
    rows = x2.shape[0]
    assert N % 128 == 0 and rows >= 64
    y = torch.empty_like(x2)
    s = torch.empty_like(x2) if res is not None else None
    VEC, STEPS = _exact_cfg(N)
    BLOCK = triton.next_power_of_2(N)
    _add_rms_exact_kernel[(rows,)](x2, res.reshape(-1, N) if res is not None else x2, weight, y, s if s is not None else y, N,
                                   float(torch.tensor(1.0 / N, dtype=torch.float32)), eps, 1, 0, 0,
                                   ONE=one_plus, HAS_R=res is not None, STRIDED=False, VEC=VEC, STEPS=STEPS, BLOCK=BLOCK, num_warps=4)
    return y.view(x.shape), (s.view(x.shape) if s is not None else None)


def rms_strided_exact(x, weight, eps, one_plus=True):
    assert x.dim() == 4 and x.shape[0] == 1 and x.stride(-1) == 1
    _, n, H, N = x.shape
    assert N % 128 == 0 and n * H >= 64
    y = torch.empty((1, n, H, N), dtype=x.dtype, device=x.device)
    VEC, STEPS = _exact_cfg(N)
    _add_rms_exact_kernel[(n * H,)](x, x, weight, y, y, N, float(torch.tensor(1.0 / N, dtype=torch.float32)), eps, H, x.stride(1), x.stride(2),
                                    ONE=one_plus, HAS_R=False, STRIDED=True, VEC=VEC, STEPS=STEPS, BLOCK=triton.next_power_of_2(N), num_warps=4)
    return y


@triton.jit
def _gated_rms_exact_kernel(X, Z, W, Y, N, inv_n, eps, W_F32: tl.constexpr, VEC: tl.constexpr, STEPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    off = row * N
    ssq = _sumsq_torch(X, X, off, off, False, VEC, STEPS)
    mean = _mul_rn(ssq, inv_n)
    rs = tl.math.rsqrt(mean + eps)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(X + off + cols, mask=m, other=0.0)
    z = tl.load(Z + off + cols, mask=m, other=0.0).to(tl.float32)
    xf = x.to(tl.float32)
    hb = (xf * rs).to(x.dtype)
    w = tl.load(W + cols, mask=m, other=0.0)
    if W_F32:
        h2 = w * hb.to(tl.float32)
    else:
        h2 = (w.to(tl.float32) * hb.to(tl.float32)).to(x.dtype).to(tl.float32)
    sil = libdevice.div_rn(z, 1.0 + libdevice.exp(-z))
    y = h2 * sil
    tl.store(Y + off + cols, y.to(x.dtype), mask=m)


def gated_rms_exact(x, z, weight, eps):
    N = x.shape[-1]
    x2 = x.reshape(-1, N).contiguous(); z2 = z.reshape(-1, N).contiguous()
    assert N % 128 == 0 and x2.shape[0] >= 64
    y = torch.empty_like(x2)
    VEC, STEPS = _exact_cfg(N)
    _gated_rms_exact_kernel[(x2.shape[0],)](x2, z2, weight, y, N, float(torch.tensor(1.0 / N, dtype=torch.float32)), eps,
                                            W_F32=(weight.dtype == torch.float32), VEC=VEC, STEPS=STEPS, BLOCK=triton.next_power_of_2(N), num_warps=1)
    return y.view(x.shape)
