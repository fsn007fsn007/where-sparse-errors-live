"""Decode arms that add Gaussian or moment summaries of the omitted keys (negative result)."""
from __future__ import annotations

import time
import types

SINK, BLOCK = 4, 128
NEG = -1e30
BETA = {"h2": 0.8, "g1t": 1.0}
WINDOW = 96
MARGIN_THR = 1.5
MODES = {}
for _v in ("h2", "g1t", "n0"):
    MODES[f"bulk_pin_{_v}"] = ("pin", _v)
for _v in ("h2", "g1t", "n0", "nm"):
    MODES[f"bulk_ev_{_v}"] = ("ev", _v)
MERGE = ("h2", "g1t")
BUILD = ("h2", "g1t", "nm")

try:
    import torch
    HAVE_TORCH = True
except Exception:
    torch = None
    HAVE_TORCH = False


class _exact_fp32:

    def __enter__(self):
        self.old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

    def __exit__(self, *a):
        torch.backends.cuda.matmul.allow_tf32 = self.old


def pack_width(nsel):
    return SINK + 1600 + nsel * BLOCK


def total_moments(Kfn, Vfn, lo, Hkv, dk, dv, dev, chunk=8192, start=SINK):
    d = torch.float64
    ssum = torch.zeros(Hkv, dk, dtype=d, device=dev)
    for a in range(start, lo, chunk):
        ssum += Kfn(a, min(lo, a + chunk)).to(d).sum(1)
    n = max(0, lo - start)
    m32 = (ssum / max(1, n)).float()
    Sk = torch.zeros(Hkv, dk, dtype=d, device=dev)
    Sv = torch.zeros(Hkv, dv, dtype=d, device=dev)
    Skk = torch.zeros(Hkv, dk, dk, dtype=d, device=dev)
    Svk = torch.zeros(Hkv, dv, dk, dtype=d, device=dev)
    with _exact_fp32():
        for a in range(start, lo, chunk):
            b = min(lo, a + chunk)
            Kc = Kfn(a, b).float() - m32[:, None, :]
            V = Vfn(a, b).float()
            Sk += Kc.sum(1).to(d)
            Sv += V.sum(1).to(d)
            Skk += torch.bmm(Kc.transpose(1, 2), Kc).to(d)
            Svk += torch.bmm(V.transpose(1, 2), Kc).to(d)
    return dict(n=float(n), m32=m32, Sk=Sk, Skk=Skk, Sv=Sv, Svk=Svk)


def sel_moments(Kp, Vp, wmask, mg, chunk=2048):
    Hq, W = wmask.shape
    dk, dv = Kp.shape[-1], Vp.shape[-1]
    d = torch.float64
    dev = wmask.device
    n = wmask.sum(1, dtype=d)
    Sk = torch.zeros(Hq, dk, dtype=d, device=dev)
    Sv = torch.zeros(Hq, dv, dtype=d, device=dev)
    Skk = torch.zeros(Hq, dk, dk, dtype=d, device=dev)
    Svk = torch.zeros(Hq, dv, dk, dtype=d, device=dev)
    with _exact_fp32():
        for c0 in range(0, W, chunk):
            c1 = min(W, c0 + chunk)
            w = wmask[:, c0:c1, None]
            Kc = (Kp[:, c0:c1, 0, :].float() - mg[:, None, :]) * w
            V = Vp[:, c0:c1, 0, :].float() * w
            Sk += Kc.sum(1).to(d)
            Sv += V.sum(1).to(d)
            Skk += torch.bmm(Kc.transpose(1, 2), Kc).to(d)
            Svk += torch.bmm(V.transpose(1, 2), Kc).to(d)
    return n, Sk, Skk, Sv, Svk


def bulk_terms(hd, qs, beta):
    qd = qs.double()
    n = hd.n_un
    ok = n > 0.5
    nn = n.clamp_min(1.0)
    c0 = (qd * hd.m64g).sum(-1)
    REFRESH = (qd * hd.Sk_un).sum(-1)
    S2 = (torch.bmm(qd[:, None, :], hd.Skk_un)[:, 0, :] * qd).sum(-1)
    SVS = torch.bmm(hd.Svk_un, qd[:, :, None])[:, :, 0]
    mean = REFRESH / nn
    var = (S2 / nn - mean * mean).clamp_min(0)
    vb = hd.Sv_un / nn[:, None]
    cv = SVS / nn[:, None] - mean[:, None] * vb
    lse = torch.log(nn) + mean + c0 + beta * var / 2
    ob = vb + beta * cv
    return ob.float(), lse.float(), ok


def combine(o_p, l_p, o_b, l_b, ok):
    lb = torch.where(ok, l_b, torch.full_like(l_b, NEG))
    m = torch.maximum(l_p, lb)
    w1 = torch.exp(l_p - m)
    w2 = torch.exp(lb - m)
    den = w1 + w2
    o = (o_p * w1[:, None] + o_b * w2[:, None]) / den[:, None]
    o = torch.where(ok[:, None], o, o_p)
    return o, w2 / den


def make_handle_tensors(tot, gidx, Hq, dk, dv, W, dev):
    hd = types.SimpleNamespace()
    d = torch.float64
    hd.gidx = gidx
    hd.m32g = tot["m32"][gidx].contiguous()
    hd.m64g = hd.m32g.to(d)
    hd.tot_n = torch.tensor(float(tot["n"]), dtype=d, device=dev)
    hd.tot_Sk = tot["Sk"][gidx].contiguous()
    hd.tot_Skk = tot["Skk"][gidx].contiguous()
    hd.tot_Sv = tot["Sv"][gidx].contiguous()
    hd.tot_Svk = tot["Svk"][gidx].contiguous()
    hd.n_un = torch.zeros(Hq, dtype=d, device=dev)
    hd.Sk_un = torch.zeros(Hq, dk, dtype=d, device=dev)
    hd.Skk_un = torch.zeros(Hq, dk, dk, dtype=d, device=dev)
    hd.Sv_un = torch.zeros(Hq, dv, dtype=d, device=dev)
    hd.Svk_un = torch.zeros(Hq, dv, dk, dtype=d, device=dev)
    hd.W = W
    hd.jj = torch.arange(W, device=dev, dtype=torch.long)
    hd.wmask = torch.zeros(Hq, W, device=dev, dtype=torch.float32)
    hd.stat = torch.zeros(3, device=dev, dtype=torch.float32)
    return hd


def update_handle(hd, tot):
    gidx = hd.gidx
    hd.m32g.copy_(tot["m32"][gidx])
    hd.m64g.copy_(hd.m32g.to(torch.float64))
    hd.tot_n.fill_(float(tot["n"]))
    hd.tot_Sk.copy_(tot["Sk"][gidx])
    hd.tot_Skk.copy_(tot["Skk"][gidx])
    hd.tot_Sv.copy_(tot["Sv"][gidx])
    hd.tot_Svk.copy_(tot["Svk"][gidx])
    hd.n_un.zero_(); hd.Sk_un.zero_(); hd.Skk_un.zero_(); hd.Sv_un.zero_(); hd.Svk_un.zero_(); hd.wmask.zero_(); hd.stat.zero_()


def refresh_unsel(Kp, Vp, hd):
    n, Sk, Skk, Sv, Svk = sel_moments(Kp, Vp, hd.wmask, hd.m32g)
    hd.n_un.copy_(hd.tot_n - n)
    hd.Sk_un.copy_(hd.tot_Sk - Sk)
    hd.Skk_un.copy_(hd.tot_Skk - Skk)
    hd.Sv_un.copy_(hd.tot_Sv - Sv)
    hd.Svk_un.copy_(hd.tot_Svk - Svk)


def set_wmask(st, hd, pos, valid):
    Hq, K = pos.shape
    lo = st._gq_lo
    a = SINK + (st.cld.long() - lo)
    ok = valid & (pos >= SINK) & (pos < lo.view(1, 1))
    jj = hd.jj[None, :] - a.view(1, 1)
    inr = (jj >= 0) & (jj < K)
    src = jj.clamp(0, K - 1).expand(Hq, -1)
    hd.wmask.copy_((ok.gather(1, src) & inr).to(torch.float32))


def wmask_from_top(st, hd, top, nsel):
    K = nsel * BLOCK
    b0 = (top[:, 0] == 0).long()
    idx = torch.arange(K, device=top.device)[None, :] + SINK * b0[:, None]
    i = (idx // BLOCK).clamp(max=nsel - 1)
    pos = top.long().gather(1, i) * BLOCK + (idx % BLOCK)
    set_wmask(st, hd, pos, idx < K)


def wmask_from_sel(st, hd, sel):
    lo = st._gq_lo
    pos = sel.long()
    pos = torch.where(pos >= lo.view(1, 1), torch.full_like(pos, -1), pos)
    valid = pos >= 0
    order = torch.argsort(valid.to(torch.int32), dim=1, descending=True, stable=True)
    set_wmask(st, hd, pos.gather(1, order), valid.gather(1, order))


CFG = dict(spec=None)
GA = REFRESH = QUALITY = FASTREF = FAST = PA = None


def _bind():
    global GA, REFRESH, QUALITY, FASTREF, FAST, PA
    if GA is not None:
        return
    from pinpoint.decode import graph_arms as _GA
    from pinpoint.decode import refresh_arms as _REFRESH
    from pinpoint.decode import quality_arms as _QUALITY
    from pinpoint.decode import fast_refresh_arms as _FASTREF
    from pinpoint.decode import fast_arms as _FAST
    from pinpoint.decode import packed_attend as _PA
    GA, REFRESH, QUALITY, FASTREF, FAST, PA = _GA, _REFRESH, _QUALITY, _FASTREF, _FAST, _PA


def _finish(st, hd, q, o_p, l_p, variant):
    if variant not in MERGE:
        return o_p.view(st.Bt, st.Hq, st.dv)
    qs = q[0].float() * st.scaling
    o_b, l_b, ok = bulk_terms(hd, qs, BETA[variant])
    o, share = combine(o_p, l_p, o_b, l_b, ok)
    hd.stat.add_(torch.stack([share.mean(), torch.ones((), device=share.device), (~ok).float().sum()]))
    return o.view(st.Bt, st.Hq, st.dv)


def pin_step(st, q, k, v, variant):
    hd = getattr(st, "_d2b", None)
    qn = (q[0].float() * st.scaling)[:, None, :]
    st._gq_qring.copy_(torch.cat([st._gq_qring[:, 1:], qn], 1))
    slot = st.cld.long()
    st.Kd[st.ar, slot] = k
    st.Vd[st.ar, slot] = v
    st.cld.add_(1)
    s = st.clp.long()
    st.Kp[st.arh, s, 0] = k[0].repeat_interleave(st.G, 0)
    st.Vp[st.arh, s, 0] = v[0].repeat_interleave(st.G, 0)
    st.clp.add_(1)
    if variant == "nm":
        return GA._attend(st, q).view(st.Bt, st.Hq, st.dv)
    o_p, l_p = PA.attend_lse(st, q)
    return _finish(st, hd, q, o_p, l_p, variant)


def ev_step(st, q, k, v, variant):
    hd = getattr(st, "_d2b", None)
    spec = CFG["spec"]
    nsel = spec["nblocks"]
    GA._append(st, k, v)
    qn = (q[0].float() * st.scaling)[:, None, :]
    st._gq_qring.copy_(torch.cat([st._gq_qring[:, 1:], qn], 1))
    top = FAST.fused_select_fast(st._gq_qring, st.Kd[0], st.cld, st._gq_nblk, nsel=nsel, last=FAST.last_rows(spec))
    st._fast_ids[nsel].copy_(top)
    FASTREF.pack_exact(st, top, nsel=nsel)
    if variant in BUILD:
        wmask_from_top(st, hd, top, nsel)
        refresh_unsel(st.Kp, st.Vp, hd)
    if variant == "nm":
        return GA._attend(st, q).view(st.Bt, st.Hq, st.dv)
    o_p, l_p = PA.attend_lse(st, q)
    return _finish(st, hd, q, o_p, l_p, variant)


def install(ch):
    _bind()
    if getattr(ch.BStateHybrid, "_bulk_on", False):
        return
    prev = ch.BStateHybrid.step

    def _dispatch(self, q, k, v):
        m = MODES.get(self.mode)
        if m is None:
            return prev(self, q, k, v)
        return pin_step(self, q, k, v, m[1]) if m[0] == "pin" else ev_step(self, q, k, v, m[1])

    ch.BStateHybrid.step = _dispatch
    ch.BStateHybrid._bulk_on = True


def build_totals(S, nsel, log=print):
    _bind()
    G = S.G
    per = {}
    W = pack_width(nsel)
    for lid, st in G.st.items():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dev = st.Kd.device
        dk, dv, Hkv, Hq = st.dh, st.dv, st.Hkv, st.Hq
        tot = total_moments(lambda a, b, st=st: st.Kd[0, a:b].permute(1, 0, 2), lambda a, b, st=st: st.Vd[0, a:b].permute(1, 0, 2),
                            int(S.lo0), Hkv, dk, dv, dev)
        hd = getattr(st, "_d2b", None)
        if hd is None:
            gidx = torch.arange(Hq, device=dev) // st.G
            st._d2b = make_handle_tensors(tot, gidx, Hq, dk, dv, W, dev)
        else:
            update_handle(hd, tot)
        torch.cuda.synchronize()
        per[lid] = (time.perf_counter() - t0) * 1e3
    log(f"[bulk] totals built: {sum(per.values()):.0f} ms for {len(per)} layers, {int(S.lo0) - SINK} remote keys")
    return dict(total_ms=sum(per.values()), per_layer_ms=per, n_keys=int(S.lo0) - SINK, lo0=int(S.lo0))


def reset_stats(G):
    for st in G.st.values():
        if getattr(st, "_d2b", None) is not None:
            st._d2b.stat.zero_()


def read_stats(G):
    out = {}
    for lid, st in G.st.items():
        hd = getattr(st, "_d2b", None)
        if hd is None:
            continue
        s = hd.stat.tolist()
        out[lid] = dict(steps=int(s[1]), mean_bulk_share=(s[0] / s[1] if s[1] else None), heads_without_unselected=int(s[2]))
    return out


@torch.inference_mode() if HAVE_TORCH else (lambda f: f)
def sanity_check(S, layers, chunk=65536):
    _bind()
    G = S.G
    out = {}
    for lid in layers:
        st = G.st[lid]
        hd = st._d2b
        q = (st._gq_qring[:, -1, :].float() / st.scaling).to(torch.bfloat16)[None]
        qs = q[0].float() * st.scaling
        o_p, l_p = PA.attend_lse(st, q)
        n = int(st.cld[0])
        Hq, G_ = st.Hq, st.G
        ex = torch.zeros(Hq, st.dv, device=qs.device)
        ml = torch.full((Hq,), float("-inf"), device=qs.device)
        for g in range(st.Hkv):
            hs = slice(g * G_, (g + 1) * G_)
            mg = torch.full((G_,), float("-inf"), device=qs.device)
            lg = torch.zeros(G_, device=qs.device)
            acc = torch.zeros(G_, st.dv, device=qs.device)
            for a in range(0, n, chunk):
                b = min(n, a + chunk)
                s = (qs[hs] @ st.Kd[0, a:b, g].float().T)
                mc = s.max(1).values
                mn = torch.maximum(mg, mc)
                w = torch.exp(s - mn[:, None])
                lg = lg * torch.exp(mg - mn) + w.sum(1)
                acc = acc * torch.exp(mg - mn)[:, None] + w @ st.Vd[0, a:b, g].float()
                mg = mn
            ex[hs] = acc / lg[:, None]
        res = {}
        nrm = ex.norm(dim=-1)
        res["pack_only"] = ((o_p - ex).norm(dim=-1) / nrm)
        for v in MERGE:
            o_b, l_b, ok = bulk_terms(hd, qs, BETA[v])
            o, share = combine(o_p, l_p, o_b, l_b, ok)
            res[v] = ((o - ex).norm(dim=-1) / nrm)
            res[v + "_share_mean"] = share
        out[lid] = {k: dict(mean=float(x.mean()), max=float(x.max())) for k, x in res.items()}
        out[lid]["n_sel_mean"] = float(hd.wmask.sum(1).mean())
        out[lid]["n_un_mean"] = float(hd.n_un.mean())
    return out


def keysets(nsel, spec):
    _bind()
    base_ev_mode, base_ev_key = FAST.event_mode(spec), FAST.event_key(spec)
    out = {"base": dict(keys={"pin": REFRESH.KEY_PINQ, "refresh": base_ev_key}, mode_pin=REFRESH.PINQ_MODE, mode_ev=base_ev_mode)}
    for v in ("h2", "g1t", "n0"):
        out[v] = dict(keys={"pin": f"bulk_pin_{v}", "refresh": f"bulk_ev_{v}_n{nsel}"}, mode_pin=f"bulk_pin_{v}", mode_ev=f"bulk_ev_{v}")
    out["nm"] = dict(keys={"pin": REFRESH.KEY_PINQ, "refresh": f"bulk_ev_nm_n{nsel}"}, mode_pin=REFRESH.PINQ_MODE, mode_ev="bulk_ev_nm")
    return out


ARMS = {
    "N0": dict(base="n0", used=("n0",), window=None, recheck=None),
    "H": dict(base="h2", used=("h2",), window=None, recheck=None),
    "G": dict(base="g1t", used=("g1t",), window=None, recheck=None),
    "W": dict(base="h2", used=("h2", "base"), window=WINDOW, recheck=None),
    "T": dict(base="nm", used=("nm", "h2"), window=None, recheck="h2"),
}


def _prepare_h(S, pre=None):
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


class TSaver:

    def __init__(self, G, pir, DG):
        self.G = G
        self.base = DG.StateSaver(G, pir, torch)
        self.layers = list(G.st.values())
        self.clp = [st.clp.clone() for st in self.layers]
        self.ring = [st._gq_qring.clone() for st in self.layers]

    def save(self):
        self.base.save(self.G)
        for b, st in zip(self.clp, self.layers):
            b.copy_(st.clp)
        for b, st in zip(self.ring, self.layers):
            b.copy_(st._gq_qring)

    def restore(self):
        self.base.restore(self.G)
        for b, st in zip(self.clp, self.layers):
            st.clp.copy_(b)
        for b, st in zip(self.ring, self.layers):
            st._gq_qring.copy_(b)


def margin_of(G, torch_):
    v = torch_.topk(G.logits_out[0].detach().float().reshape(-1), 2).values
    return float(v[0] - v[1])


def bulk_loop(S, spec, ctx, pol, ks, pir, DG, saver, thr, use_events, plan_step, sep, cap_n):
    G = S.G
    tokens = list(ctx["toksA"])
    step_ms, step_wall, kinds, reasons, rows = [], [], [], [], []
    cur, j, last = ctx["sw"], 0, 0
    n_bulk = n_recheck = 0
    save_ms_total = margin_ms_total = restore_ms_total = recheck_ms_total = 0.0
    while len(tokens) < cap_n and tokens[-1] not in S.eos:
        sk, why = plan_step(spec, j, last, cur, len(tokens), sep)
        if sk == "refresh":
            last = j
        if pol["window"] is not None:
            name = pol["base"] if len(tokens) < pol["window"] else "base"
        else:
            name = pol["base"]
        bulk_on = name in MERGE
        pir.ensure_graph(G, S.graphs, ks[name]["keys"][sk])
        G.tok[0] = cur
        save_ms = margin_ms = 0.0
        if saver is not None:
            w0 = time.perf_counter()
            if use_events:
                torch.cuda.synchronize()
            saver.save()
            if use_events:
                torch.cuda.synchronize()
            save_ms = (time.perf_counter() - w0) * 1e3
            save_ms_total += save_ms
        tok, ev, wall = DG.timed_step(G, torch, use_events)
        row = dict(j=j, kind=sk, reason=why, keyset=name, bulk=bool(bulk_on), tok_in=int(cur), tok_first=tok, ev_ms=ev, wall_ms=wall, save_ms=save_ms,
                   n_tokens_before=len(tokens), age_before=(j - last if sk != "refresh" else 0), recheck=False)
        extra = 0.0
        if saver is not None:
            w0 = time.perf_counter()
            mg = margin_of(G, torch)
            margin_ms = (time.perf_counter() - w0) * 1e3
            margin_ms_total += margin_ms
            row["margin"] = mg
            row["margin_ms"] = margin_ms
            if mg < thr:
                w0 = time.perf_counter()
                saver.restore()
                if use_events:
                    torch.cuda.synchronize()
                restore_ms = (time.perf_counter() - w0) * 1e3
                pir.ensure_graph(G, S.graphs, ks[pol["recheck"]]["keys"][sk])
                G.tok[0] = cur
                tok2, ev2, wall2 = DG.timed_step(G, torch, use_events)
                row.update(recheck=True, tok_recheck=tok2, recheck_ev_ms=ev2, recheck_wall_ms=wall2, restore_ms=restore_ms, tok_changed=bool(tok2 != tok))
                tok = tok2
                extra = ev2 + restore_ms
                n_recheck += 1
                recheck_ms_total += ev2
                restore_ms_total += restore_ms
                bulk_on = True
                row["bulk"] = True
        n_bulk += 1 if bulk_on else 0
        row["tok_out"] = int(tok)
        tokens.append(int(tok))
        step_ms.append(ev + extra)
        step_wall.append(wall + extra)
        kinds.append(sk)
        reasons.append(why)
        rows.append(row)
        cur = int(tok)
        j += 1
    return dict(tokens=tokens, step_ms=step_ms, step_wall=step_wall, kinds=kinds, reasons=reasons, rows=rows, n_bulk=n_bulk, n_recheck=n_recheck,
                save_ms_total=save_ms_total, margin_ms_total=margin_ms_total, restore_ms_total=restore_ms_total, recheck_ms_total=recheck_ms_total)


def run_bulk(S, arm, spec, sep, reg, DG, use_events=True, thr=MARGIN_THR, window=WINDOW, hook_sanity=None):
    _bind()
    L = REFRESH._L()
    G, pir = S.G, S.pir
    ids = list(G.st)
    nsel = spec["nblocks"]
    pol = ARMS[arm]
    if L.PACK_LCAP < QUALITY.pack_width(nsel):
        raise RuntimeError(f"{arm}: PINPOINT_LCAP {L.PACK_LCAP} < pack width {QUALITY.pack_width(nsel)}")
    FAST._SPECS[FAST.event_mode(spec)] = spec
    FAST.ensure_fast_buffers(G, nsel)
    CFG["spec"] = spec
    ks = keysets(nsel, spec)
    need_bulk = any(v in BUILD for v in pol["used"])
    if need_bulk and any(getattr(st, "_d2b", None) is None for st in G.st.values()):
        raise RuntimeError(f"{arm}: bulk totals not built for this prefill (call build_totals first)")

    def cap(ctx, key, modes):
        c, s, cold = REFRESH._capture(S, key, modes)
        reg.note(key, c, s, cold)
        REFRESH._account(ctx, c, s, cold)

    def pre(ctx):
        for st in G.st.values():
            GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
        for name in pol["used"]:
            cap(ctx, ks[name]["keys"]["refresh"], REFRESH.uniform_modes(ids, ks[name]["mode_ev"]))

    ctx = _prepare_h(S, pre)
    if ctx is None:
        return None
    for st in G.st.values():
        GA.setup_arm(st, S.lo0, REFRESH.RSEL_MODE)
    init_ms = 0.0
    sanity = None
    if need_bulk:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for lid in ids:
            st = G.st[lid]
            wmask_from_sel(st, st._d2b, ctx["sel"][lid])
            refresh_unsel(st.Kp, st.Vp, st._d2b)
        torch.cuda.synchronize()
        init_ms = (time.perf_counter() - t0) * 1e3
        if hook_sanity is not None:
            sanity = hook_sanity()
    for name in pol["used"]:
        cap(ctx, ks[name]["keys"]["pin"], REFRESH.uniform_modes(ids, ks[name]["mode_pin"]))
    reset_stats(G)
    saver = TSaver(G, pir, DG) if pol["recheck"] else None
    lp = bulk_loop(S, spec, ctx, pol, ks, pir, DG, saver, thr, use_events, QUALITY.plan_step, sep, S.max_new)
    tokens, step_ms, step_wall, kinds, reasons, rows = lp["tokens"], lp["step_ms"], lp["step_wall"], lp["kinds"], lp["reasons"], lp["rows"]
    n_bulk, n_recheck = lp["n_bulk"], lp["n_recheck"]
    save_ms_total, margin_ms_total, restore_ms_total, recheck_ms_total = lp["save_ms_total"], lp["margin_ms_total"], lp["restore_ms_total"], lp["recheck_ms_total"]
    for st in G.st.values():
        st.mode = REFRESH.DENSE_MODE
    sparse_tokens = len(tokens) - (ctx["k"] + 1)
    keys_used = {name: ks[name]["keys"] for name in pol["used"]}
    r = dict(tokens=tokens, route="sparse", sparse_tokens=sparse_tokens, sparse_ran=1 if sparse_tokens >= 1 else 0,
             dense_warm_ms=sum(ctx["d1"]["times"]), decode_sparse_ms=sum(step_ms), select_ms=ctx["sel_ms"], topin_ms=ctx["topin_ms"],
             pack_ms=ctx["pack_ms"], switch_ms=ctx["switch_ms"], capture_cold_ms=ctx["cap_cold_ms"], capture_warm_ms=ctx["cap_warm_ms"],
             step_ms=ctx["d1"]["times"] + step_ms, sparse_step_ms=step_ms, step_kinds=kinds, kind="refresh", R=spec["R"], dense_layers=[],
             graph_keys=keys_used)
    st0 = next(iter(G.st.values()))
    step_ev = [x["ev_ms"] for x in rows]
    r["refresh"] = QUALITY.event_stats(step_ev, kinds, reasons, QUALITY.pack_bytes_per_event(len(ids), st0.Hq, nsel, st0.dh, st0.dv, st0.Kd.element_size()))
    r["refresh"]["variant"] = f"bulk_{arm}"
    info = dict(arm=arm, bulk_steps=n_bulk, steps=len(rows), rechecks=n_recheck, bulk_init_ms=init_ms, save_ms_total=save_ms_total,
                margin_ms_total=margin_ms_total, restore_ms_total=restore_ms_total, recheck_ms_total=recheck_ms_total, window=pol["window"],
                thr=(thr if saver is not None else None), stats=read_stats(G) if need_bulk else {}, sanity=sanity,
                n_saves=(saver.base.n_saves if saver is not None else 0))
    del saver
    return r, rows, info
