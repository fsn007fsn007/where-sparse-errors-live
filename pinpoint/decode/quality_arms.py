"""Quality options on top of the refresh arms (number of selected blocks per head, capacity of the packed buffer)."""
from __future__ import annotations

import re

from pinpoint.decode import refresh_arms as REFRESH

SINK, BLOCK = REFRESH.SINK, REFRESH.BLOCK
NSEL_BASE = 64
TAIL_MAX = 1600
FORCE_AFTER = 24
GUARD_AFTER = 448
RING = 64
MODE_PREFIX = "quality_"
KEY_DENSE = "fa3dense"
SEP_CHARS = ",;|\n"


def parse_quality_arm(name):
    m = re.fullmatch(r"([a-z0-9_]+?)_R(\d+)", name)
    if not m or int(m.group(2)) < 1:
        raise ValueError(f"unknown Quality arm {name!r}")
    spec = dict(R=int(m.group(2)), M=None, merge=False, bound=False, nblocks=NSEL_BASE, guard=False,
                force=FORCE_AFTER, guard_after=GUARD_AFTER, name=name)
    seen = set()
    for f in m.group(1).split("_"):
        if f in seen:
            raise ValueError(f"{name!r}: duplicate feature {f!r}")
        seen.add(f)
        mm = re.fullmatch(r"mq(\d+)", f)
        mb = re.fullmatch(r"big(\d+)", f)
        if mm and 1 <= int(mm.group(1)) <= RING:
            spec["M"] = int(mm.group(1))
        elif f == "merge":
            spec["merge"] = True
        elif f == "bound":
            spec["bound"] = True
        elif f == "guard":
            spec["guard"] = True
        elif mb and NSEL_BASE < int(mb.group(1)) <= 256:
            spec["nblocks"] = int(mb.group(1))
        else:
            raise ValueError(f"{name!r}: unknown feature {f!r}")
    if spec["merge"] and spec["nblocks"] != NSEL_BASE:
        raise ValueError(f"{name!r}: merge keeps 64 blocks, it cannot combine with big<N>")
    if spec["force"] < spec["R"]:
        spec["force"] = spec["R"]
    return spec


def base_spec(R=16):
    return dict(R=R, M=None, merge=False, bound=False, nblocks=NSEL_BASE, guard=False, force=max(FORCE_AFTER, R),
                guard_after=GUARD_AFTER, name=f"base_R{R}")


def parse_any(name):
    try:
        return REFRESH.parse_arm(name)
    except ValueError:
        return "quality", parse_quality_arm(name)


def is_baseline_step(spec):
    return spec["M"] is None and not spec["merge"] and spec["nblocks"] == NSEL_BASE


def event_tag(spec):
    return f"m{spec['M'] or 0}_g{int(spec['merge'])}_n{spec['nblocks']}"


def event_mode(spec):
    return REFRESH.RSEL_MODE if is_baseline_step(spec) else MODE_PREFIX + event_tag(spec)


def event_key(spec):
    return REFRESH.KEY_RSEL if is_baseline_step(spec) else MODE_PREFIX + event_tag(spec)


def pack_width(nblocks):
    return SINK + TAIL_MAX + int(nblocks) * BLOCK


def lcap_needed(specs):
    w = max([pack_width(NSEL_BASE)] + [pack_width(s["nblocks"]) for s in specs])
    return -(-max(w, 10240) // 2048) * 2048


def is_separator_text(s):
    if not s:
        return False
    return ("\n" in s) or (s.rstrip(" ")[-1:] in (",", ";", "|"))


def build_sep_ids(decode, n_vocab):
    out = set()
    for i in range(int(n_vocab)):
        try:
            t = decode(i)
        except Exception:
            continue
        if is_separator_text(t):
            out.add(i)
    return out


def plan_step(spec, j, last, prev_tok, n_tokens, sep):
    if spec["guard"] and n_tokens > spec["guard_after"]:
        return "dense", "guard"
    since = j - last
    if spec["bound"]:
        if since >= spec["force"]:
            return "refresh", "forced"
        if since >= spec["R"] and prev_tok in sep:
            return "refresh", "boundary"
        return "pin", ""
    if since >= spec["R"]:
        return "refresh", "period"
    return "pin", ""


def simulate_schedule(spec, tokens, sep, n_warm=13):
    kinds, reasons, last = [], [], 0
    for j in range(len(tokens) - n_warm):
        prev = tokens[n_warm - 1 + j]
        k, why = plan_step(spec, j, last, prev, n_warm + j, sep)
        if k == "refresh":
            last = j
        kinds.append(k)
        reasons.append(why)
    return kinds, reasons, [j for j, k in enumerate(kinds) if k == "refresh"]


def ring_push(ring, row, size=RING):
    return (list(ring) + [row])[-size:]


def ring_window(ring, M):
    return list(ring) if M is None else list(ring)[-M:]


def row_mass(logits_per_block, block_start):
    import math
    allv = [x for b in logits_per_block for x in b]
    mx = max(allv)
    z = sum(math.exp(x - mx) for x in allv)
    return [sum(math.exp(x - mx) for x in b[block_start:]) / z if i == 0 else sum(math.exp(x - mx) for x in b) / z
            for i, b in enumerate(logits_per_block)]


def window_mass(row_masses, M):
    rows = ring_window(row_masses, M)
    return [sum(r[b] for r in rows) for b in range(len(rows[0]))]


def merge_ref(old, mass, nsel=NSEL_BASE):
    get = (lambda b: mass[b])
    keep_n = nsel // 2
    kept = sorted(old, key=lambda b: (-get(b), b))[:keep_n]
    ks = set(kept)
    rest = sorted((b for b in range(len(mass)) if b not in ks), key=lambda b: (-get(b), b))[:nsel - keep_n]
    return sorted(kept + rest)


def pack_bytes_per_event(n_layers, Hq, nblocks, dh, dv, elem_bytes=2):
    return REFRESH.pack_bytes_per_refresh(n_layers, Hq, pack_width(nblocks), dh, dv, elem_bytes)


def event_stats(step_ms, kinds, reasons, bytes_per_event):
    st = REFRESH.refresh_stats(step_ms, kinds, bytes_per_event)
    steps = st["refresh_steps"]
    gaps = [b - a for a, b in zip([0] + steps[:-1], steps)]
    st.update(refresh_reasons=[reasons[j] for j in steps], refresh_gaps=gaps,
              dense_step_count=sum(1 for k in kinds if k == "dense"))
    return st


_SPECS = {}


def _L():
    from pinpoint.decode import gpu_loops as L
    return L


def ensure_blk_buffers(G):
    import torch
    for st in G.st.values():
        if getattr(st, "_quality_blk", None) is None:
            st._quality_blk = torch.zeros(st.Hq, NSEL_BASE, dtype=torch.long, device=st.Kd.device)


def mass_rows(Q, kd0, len_dev, nblk_dev, last=None):
    import torch
    from pinpoint.decode import graph_arms as GA
    if last is None or last >= Q.shape[1]:
        return GA.block_mass_dev(Q, kd0, len_dev, nblk_dev)
    Hq, M, D = Q.shape
    CAP, Hkv, dh = kd0.shape
    G = Hq // Hkv
    NB = CAP // GA.BLOCK
    Qb = Q.to(torch.bfloat16).contiguous()
    out_all = torch.empty(Hq, NB, M, device=Q.device, dtype=torch.float32)
    out_blk = torch.empty_like(out_all)
    GA._blk_lse_dev[(Hq, NB)](Qb, kd0, len_dev, out_all, out_blk, G=G, SINK=GA.SINK, M=M, D=D, BN=GA.BLOCK, BD=64,
                              sqh=Qb.stride(0), sqm=Qb.stride(1), skh=dh, skn=Hkv * dh, num_warps=8, num_stages=2)
    lse = torch.logsumexp(out_all, 1)
    P = torch.exp(out_blk - lse[:, None, :])[:, :, -last:].sum(2)
    bidx = torch.arange(NB, device=Q.device)
    return torch.where(bidx[None, :] < nblk_dev, P, torch.full_like(P, float("-inf")))


def choose_blocks(P, old, nsel, merge):
    import torch
    if not merge:
        return P.topk(nsel, 1).indices
    half = nsel // 2
    kept = old.gather(1, P.gather(1, old).topk(half, 1).indices)
    new = P.scatter(1, kept, float("-inf")).topk(nsel - half, 1).indices
    return torch.cat([kept, new], 1)


def block_keys_n(top, nblk_dev, nsel):
    import torch
    blk = top.sort(1).values.long()
    base = torch.arange(BLOCK, device=top.device, dtype=torch.long)
    pos = blk[:, :, None] * BLOCK + base[None, None, :]
    bad = (blk[:, :, None] >= nblk_dev.view(1, 1, 1)) | (pos < SINK)
    pos = torch.where(bad, torch.full_like(pos, -1), pos)
    return pos.reshape(top.shape[0], nsel * BLOCK)


def quality_step(st, q, k, v, spec):
    import torch
    from pinpoint.decode import graph_arms as GA
    GA._append(st, k, v)
    qn = (q[0].float() * st.scaling)[:, None, :]
    st._gq_qring.copy_(torch.cat([st._gq_qring[:, 1:], qn], 1))
    P = mass_rows(st._gq_qring, st.Kd[0], st.cld, st._gq_nblk, last=spec["M"])
    top = choose_blocks(P, getattr(st, "_quality_blk", None), spec["nblocks"], spec["merge"])
    if spec["merge"]:
        st._quality_blk.copy_(top.sort(1).values)
    sel = block_keys_n(top, st._gq_nblk, spec["nblocks"])
    GA.pack_fixed(st, sel, st._gq_lo)
    return GA._attend(st, q)


def install(ch):
    if getattr(ch.BStateHybrid, "_quality_on", False):
        return
    prev = ch.BStateHybrid.step

    def _dispatch(self, q, k, v):
        sp = _SPECS.get(self.mode)
        if sp is not None:
            return quality_step(self, q, k, v, sp)
        return prev(self, q, k, v)

    ch.BStateHybrid.step = _dispatch
    ch.BStateHybrid._quality_on = True


def _prepare(S, pre=None):
    L = REFRESH._L()
    G = S.G
    ph = L.MODS["ph"]
    S.cold_force = False
    k = ph.arm_plan("PinDec_k12", S.max_new)["warm_k"]
    d1 = L.dense_part(S, k + 1)
    toksA = d1["tokens"]
    if len(toksA) < k + 1 or toksA[-1] in S.eos:
        return None
    n_cur = int(next(iter(G.st.values())).cld[0])
    L.PINPOINT.check_warmup(S.n0, k, n_cur)
    ctx = dict(k=k, d1=d1, toksA=toksA, sw=toksA[-1], cap_ms=0.0, cap_cold_ms=0.0, cap_warm_ms=0.0, switch_ms=0.0)
    if pre is not None:
        pre(ctx)
    sel, sel_ms, topin_ms = L._select_once(S, "question_pinned", "PinDec_k12", S.lo0)
    L.ACC["pack_ms"] = 0.0
    t0 = L._now()
    S.qg.fill_pack(G, sel, S.n0, S.max_new + 16)
    ctx.update(sel_ms=sel_ms, topin_ms=topin_ms, pack_ms=L._now() - t0, sel=sel)
    return ctx


def run_quality(S, arm, spec, sep, limit=None):
    L = REFRESH._L()
    G, pir, GA = S.G, S.pir, L.GA
    ids = list(G.st)
    mode_ev, key_ev = event_mode(spec), event_key(spec)
    if spec["nblocks"] != NSEL_BASE and L.PACK_LCAP < pack_width(spec["nblocks"]):
        raise RuntimeError(f"{arm}: PINPOINT_LCAP {L.PACK_LCAP} < pack width {pack_width(spec['nblocks'])}")
    if mode_ev != REFRESH.RSEL_MODE:
        _SPECS[mode_ev] = spec
    ensure_blk_buffers(G)
    keys = {"pin": REFRESH.KEY_PINQ, "refresh": key_ev, "dense": KEY_DENSE}

    def pre(ctx):
        for st in G.st.values():
            GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
        REFRESH._account(ctx, *REFRESH._capture(S, key_ev, REFRESH.uniform_modes(ids, mode_ev)))

    ctx = _prepare(S, pre)
    if ctx is None:
        return None
    for st in G.st.values():
        GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
    if spec["merge"]:
        t0 = L._now()
        for lid, st in G.st.items():
            blk = ctx["sel"][lid].long().view(st.Hq, NSEL_BASE, BLOCK)[:, :, -1] // BLOCK
            if int(blk.min()) < 0 or int(blk.max()) >= int(st._gq_nblk[0]):
                raise RuntimeError(f"{arm}: layer {lid} initial block ids outside [0, nblk)")
            st._quality_blk.copy_(blk)
        ctx["switch_ms"] += L._now() - t0
    REFRESH._account(ctx, *REFRESH._capture(S, REFRESH.KEY_PINQ, REFRESH.uniform_modes(ids, REFRESH.PINQ_MODE)))
    cap = S.max_new if limit is None else min(S.max_new, limit)
    tokens, step_ms, kinds, reasons = list(ctx["toksA"]), [], [], []
    cur, j, last = ctx["sw"], 0, 0
    while len(tokens) < cap and tokens[-1] not in S.eos:
        sk, why = plan_step(spec, j, last, cur, len(tokens), sep)
        if sk == "refresh":
            last = j
        pir.ensure_graph(G, S.graphs, keys[sk])
        d = L._decode(G, cur, 2, eos=S.eos, timed=True)
        new = d["tokens"][1:]
        if not new:
            break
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
    r["refresh"] = event_stats(step_ms, kinds, reasons, pack_bytes_per_event(len(ids), st0.Hq, spec["nblocks"], st0.dh, st0.dv,
                                                                           st0.Kd.element_size()))
    return r
