"""Arms on the fast refresh path (the PinDec arm with 96 blocks per query head and a refresh every 16 steps)."""
from __future__ import annotations

import re

from pinpoint.decode import refresh_arms as REFRESH
from pinpoint.decode import quality_arms as QUALITY
from pinpoint.decode import fast_refresh_arms as FASTREF

SINK, BLOCK, NSEL = FASTREF.SINK, FASTREF.BLOCK, FASTREF.NSEL
KEY_PREFIX = "fast_ev_"
MODE_PREFIX = "fast_"
RING = QUALITY.RING
DEFAULT_ARMS = ("dense_FA3", "refresh_R16", "fast_R16", "fast_big128_R16", "fast_mq4_bound_R16", "fast_big96_R16")
GATE_ARM = "fast_R16"


def parse_fast_arm(name):
    m = re.fullmatch(r"fast_(.+)", name)
    if not m:
        raise ValueError(f"unknown FAST arm {name!r}")
    rest = m.group(1)
    mr = re.fullmatch(r"R(\d+)", rest)
    if mr and int(mr.group(1)) >= 1:
        spec = QUALITY.base_spec(int(mr.group(1)))
    else:
        spec = QUALITY.parse_quality_arm(rest)
    if spec["merge"] or spec["guard"]:
        raise ValueError(f"{name!r}: merge / guard are not on the fast path")
    spec = dict(spec, name=name, fast=True)
    return spec


def parse_any(name):
    if name == "dense_FA3":
        return "control", None
    m = re.fullmatch(r"refresh_R(\d+)", name)
    if m and int(m.group(1)) >= 1:
        return "ref", int(m.group(1))
    return "fast", parse_fast_arm(name)


def last_rows(spec):
    M = spec["M"]
    return None if (M is None or M >= RING) else int(M)


def event_tag(spec):
    return f"m{last_rows(spec) or 0}_n{spec['nblocks']}"


def event_key(spec):
    return KEY_PREFIX + event_tag(spec)


def event_mode(spec):
    return MODE_PREFIX + event_tag(spec)


def lcap_needed(specs):
    return QUALITY.lcap_needed(list(specs))


def mass_last_ref(lse_blk, lse_row, last):
    import math
    M = len(lse_row)
    ms = 0 if last is None else M - last
    return [sum(math.exp(lse_blk[b][m] - lse_row[m]) for m in range(ms, M)) for b in range(len(lse_blk))]


def topin_ref(P, nblk, k):
    order = sorted(range(nblk), key=lambda b: (-P[b], b))[:k]
    return sorted(order)


def charged_ms_per_token(steady_ms, capture_ms, nstep):
    return steady_ms + capture_ms / max(1, nstep)


def speedup(dense_ms, arm_ms):
    return dense_ms / arm_ms if arm_ms else None


HAVE_TORCH = FASTREF.HAVE_TORCH
if HAVE_TORCH:
    import torch
    import triton
    import triton.language as tl
    from pinpoint.decode import graph_arms as GA

    @triton.jit
    def _mass3_k(all_ptr, b0_ptr, lse_ptr, p_ptr, NB, MS, M: tl.constexpr, CB: tl.constexpr):
        h = tl.program_id(0)
        rb = tl.program_id(1) * CB + tl.arange(0, CB)
        rm = tl.arange(0, M)
        lse = tl.load(lse_ptr + h * M + rm)
        b0row = tl.load(b0_ptr + h * M + rm)
        x = tl.load(all_ptr + h * NB * M + rb[:, None] * M + rm[None, :], mask=rb[:, None] < NB, other=float("-inf"))
        x = tl.where((rb == 0)[:, None], b0row[None, :], x)
        e = tl.exp(x - lse[None, :])
        e = tl.where(rm[None, :] >= MS, e, 0.0)
        tl.store(p_ptr + h * NB + rb, tl.sum(e, 1), mask=rb < NB)

    def fused_select_fast(Q, kd0, len_dev, nblk_dev, nsel=NSEL, last=None, cfg=None):
        if last is None:
            return FASTREF.fused_select(Q, kd0, len_dev, nblk_dev, nsel=nsel, cfg=cfg)
        cfgd = dict(FASTREF.SCAN_CFG, **(cfg or {}))
        Hq, M, D = Q.shape
        CAP, Hkv, dh = kd0.shape
        G = Hq // Hkv
        NB = CAP // BLOCK
        Qb = Q.to(torch.bfloat16).contiguous()
        out_all = torch.empty(Hq, NB, M, device=Q.device, dtype=torch.float32)
        out_b0 = torch.empty(Hq, M, device=Q.device, dtype=torch.float32)
        FASTREF._scan_k[(Hq, NB)](Qb, kd0, len_dev, out_all, out_b0, G=G, SINK=SINK, M=M, D=D, BN=BLOCK, BD=cfgd["BD"], KT=cfgd["KT"],
                              sqh=Qb.stride(0), sqm=Qb.stride(1), skh=dh, skn=Hkv * dh, num_warps=cfgd["num_warps"],
                              num_stages=cfgd["num_stages"])
        lse = torch.empty(Hq, M, device=Q.device, dtype=torch.float32)
        FASTREF._lse_k[(Hq, M // 8)](out_all, lse, NB, M=M, MR=8, CB=256, num_warps=4)
        P = torch.empty(Hq, NB, device=Q.device, dtype=torch.float32)
        _mass3_k[(Hq, triton.cdiv(NB, 64))](out_all, out_b0, lse, P, NB, M - last, M=M, CB=64, num_warps=4)
        ids = torch.zeros(Hq, nsel, device=Q.device, dtype=torch.int64)
        FASTREF._topin_k[(Hq,)](P, nblk_dev, ids, NB, NBP=triton.next_power_of_2(NB), K=nsel, num_warps=8)
        return ids

    _SPECS = {}

    def ensure_fast_buffers(G, nsel):
        for st in G.st.values():
            d = getattr(st, "_fast_ids", None)
            if d is None:
                d = st._fast_ids = {}
            if nsel not in d:
                d[nsel] = torch.zeros(st.Hq, nsel, dtype=torch.long, device=st.Kd.device)

    def fast_step(st, q, k, v, spec):
        GA._append(st, k, v)
        qn = (q[0].float() * st.scaling)[:, None, :]
        st._gq_qring.copy_(torch.cat([st._gq_qring[:, 1:], qn], 1))
        nsel = spec["nblocks"]
        top = fused_select_fast(st._gq_qring, st.Kd[0], st.cld, st._gq_nblk, nsel=nsel, last=last_rows(spec))
        st._fast_ids[nsel].copy_(top)
        FASTREF.pack_exact(st, top, nsel=nsel)
        return GA._attend(st, q)

    def install(ch):
        if getattr(ch.BStateHybrid, "_fast_on", False):
            return
        prev = ch.BStateHybrid.step

        def _dispatch(self, q, k, v):
            sp = _SPECS.get(self.mode)
            if sp is not None:
                return fast_step(self, q, k, v, sp)
            return prev(self, q, k, v)

        ch.BStateHybrid.step = _dispatch
        ch.BStateHybrid._fast_on = True

    def run_fast(S, arm, spec, sep, reg=None, limit=None):
        L = REFRESH._L()
        G, pir = S.G, S.pir
        ids = list(G.st)
        mode_ev, key_ev = event_mode(spec), event_key(spec)
        nsel = spec["nblocks"]
        if L.PACK_LCAP < QUALITY.pack_width(nsel):
            raise RuntimeError(f"{arm}: PINPOINT_LCAP {L.PACK_LCAP} < pack width {QUALITY.pack_width(nsel)}")
        _SPECS[mode_ev] = spec
        ensure_fast_buffers(G, nsel)
        keys = {"pin": REFRESH.KEY_PINQ, "refresh": key_ev}

        def cap(ctx, key, modes):
            c, s, cold = REFRESH._capture(S, key, modes)
            if reg is not None:
                reg.note(key, c, s, cold)
            REFRESH._account(ctx, c, s, cold)

        def pre(ctx):
            for st in G.st.values():
                GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
            cap(ctx, key_ev, REFRESH.uniform_modes(ids, mode_ev))

        ctx = REFRESH._prepare(S, pre)
        if ctx is None:
            return None
        for st in G.st.values():
            GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
        cap(ctx, REFRESH.KEY_PINQ, REFRESH.uniform_modes(ids, REFRESH.PINQ_MODE))
        cap_n = S.max_new if limit is None else min(S.max_new, limit)
        tokens, step_ms, kinds, reasons, ev_ids = list(ctx["toksA"]), [], [], [], []
        cur, j, last = ctx["sw"], 0, 0
        while len(tokens) < cap_n and tokens[-1] not in S.eos:
            sk, why = QUALITY.plan_step(spec, j, last, cur, len(tokens), sep)
            if sk == "refresh":
                last = j
            pir.ensure_graph(G, S.graphs, keys[sk])
            d = L._decode(G, cur, 2, eos=S.eos, timed=True)
            new = d["tokens"][1:]
            if not new:
                break
            if sk == "refresh":
                ev_ids.append(torch.stack([st._fast_ids[nsel].to(torch.int32) for st in G.st.values()]).cpu())
            tokens += new
            step_ms += [x * 1e3 for x in d["times"]]
            kinds.append(sk)
            reasons.append(why)
            cur = new[-1]
            j += 1
        for st in G.st.values():
            st.mode = REFRESH.DENSE_MODE
        sparse_tokens = len(tokens) - (ctx["k"] + 1)
        r = dict(tokens=tokens, route="sparse", sparse_tokens=sparse_tokens, sparse_ran=1 if sparse_tokens >= 1 else 0,
                 dense_warm_ms=sum(ctx["d1"]["times"]), decode_sparse_ms=sum(step_ms), select_ms=ctx["sel_ms"], topin_ms=ctx["topin_ms"],
                 pack_ms=ctx["pack_ms"], switch_ms=ctx["switch_ms"], capture_cold_ms=ctx["cap_cold_ms"],
                 capture_warm_ms=ctx["cap_warm_ms"], step_ms=ctx["d1"]["times"] + step_ms, sparse_step_ms=step_ms,
                 step_kinds=kinds, kind="refresh", R=spec["R"], dense_layers=[], graph_keys=keys)
        st0 = next(iter(G.st.values()))
        r["refresh"] = QUALITY.event_stats(step_ms, kinds, reasons, QUALITY.pack_bytes_per_event(len(ids), st0.Hq, nsel, st0.dh, st0.dv,
                                                                                        st0.Kd.element_size()))
        r["refresh"]["variant"] = "fast_" + event_tag(spec)
        r["_ids"] = ev_ids
        return r
