from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from pinpoint.decode import joint_lookup_single_arm as J128
from pinpoint.decode import graph_arms as GA

try:
    from pinpoint.decode import core as _core
    TAIL_MAX = _core.TAIL_MAX
except Exception:
    TAIL_MAX = 1600

NC, NCELL, CAP = J128.NC, J128.NCELL, J128.CAP
SINK, BLOCK = 4, 128
MAXLOG = 640
KPIN_MAX = 128 * BLOCK
E_MAX = 2 * CAP
WIDTH = SINK + KPIN_MAX + E_MAX + TAIL_MAX
LOG_MODE = "joint16_dense_log"
MODE_SPEC = {
    "U1": dict(mode="joint16_U1", tables=1, nsel=64),
    "U2": dict(mode="joint16_U2", tables=2, nsel=64),
    "U3": dict(mode="joint16_U3", tables=2, nsel=128),
}
JOINT_MODES = tuple(v["mode"] for v in MODE_SPEC.values())
MODES = JOINT_MODES + (LOG_MODE,)


def fit_centers_seed(Qh, seed=0):
    x = Qh / Qh.norm(dim=1, keepdim=True).clamp_min(1e-12)
    s = x.shape[1] // 2
    rng = np.random.default_rng(seed)
    return J128.kmeans(x[:, :s], NC, rng), J128.kmeans(x[:, s:], NC, rng)


def calibrate_layer(q_sets, K_list, Hq, Hkv, dev, seed=0):
    G = Hq // Hkv
    names = [t for t in ("t1", "t2") if q_sets.get(t)]
    acc = {t: dict(A=[None] * Hq, B=[None] * Hq, cu=[None] * Hq, cv=[None] * Hq) for t in names}
    stats = []
    for g in range(Hkv):
        Kg = [k[g].to(dev).float() for k in K_list]
        for h in range(g * G, (g + 1) * G):
            for t in names:
                qh = [q[h].to(dev).float() for q in q_sets[t]]
                a, b = fit_centers_seed(torch.cat(qh), seed)
                H = torch.cat([J128.cell_hits(qq, Kn, a, b) for qq, Kn in zip(qh, Kg)])
                keep = J128.greedy_cells(H)
                acc[t]["A"][h], acc[t]["B"][h] = a.cpu(), b.cpu()
                acc[t]["cu"][h], acc[t]["cv"][h] = (keep // NC).cpu(), (keep % NC).cpu()
                kk = keep.to(H.device)
                stats.append(dict(table=t, head=h, rows=int(H.shape[0]), ceiling_all=float(H.max(1).values.mean() / 16),
                                  ceiling_kept=float(H[:, kk].max(1).values.mean() / 16),
                                  dirs_left=int((keep // NC).unique().numel()), dirs_right=int((keep % NC).unique().numel())))
        del Kg
    out = {t: {k: torch.stack(v) for k, v in acc[t].items()} for t in names}
    out["stats"] = stats
    return out


def _new_tab(st, dev):
    Hq, dh = st.Hq, st.dh
    s = dh // 2
    return dict(A=torch.zeros(Hq, NC, s, dtype=torch.float32, device=dev), B=torch.zeros(Hq, NC, s, dtype=torch.float32, device=dev),
                A2=torch.zeros(Hq, NC, dtype=torch.float32, device=dev), B2=torch.zeros(Hq, NC, dtype=torch.float32, device=dev),
                cu=torch.zeros(Hq, NCELL, dtype=torch.long, device=dev), cv=torch.zeros(Hq, NCELL, dtype=torch.long, device=dev),
                ids=torch.zeros(Hq, NCELL, CAP, dtype=torch.long, device=dev))


def ensure(st):
    if getattr(st, "_jp_ready", False):
        return
    dev = st.Kd.device
    Hq = st.Hq
    st._jp_K = torch.zeros(Hq, WIDTH, 1, st.dh, dtype=st.Kd.dtype, device=dev)
    st._jp_V = torch.zeros(Hq, WIDTH, 1, st.dv, dtype=st.Vd.dtype, device=dev)
    st._jp_K3 = st._jp_K.view(Hq, WIDTH, st.dh)
    st._jp_V3 = st._jp_V.view(Hq, WIDTH, st.dv)
    st._jp_len = torch.zeros(Hq, dtype=torch.int32, device=dev)
    st._jp_ls = torch.zeros(Hq, dtype=torch.long, device=dev)
    st._jp_arh = torch.arange(Hq, device=dev)
    st._jp_lo = torch.zeros(1, dtype=torch.long, device=dev)
    st._jp_n0 = torch.zeros(1, dtype=torch.long, device=dev)
    st._jp_hblk = torch.zeros(Hq, st.Kd.shape[1] // BLOCK + 1, dtype=torch.bool, device=dev)
    st._jp_tab = [_new_tab(st, dev), _new_tab(st, dev)]
    st._jp_nt = 1
    st._jp_qlog = None
    st._jp_ready = True


def release(st):
    if not getattr(st, "_jp_ready", False):
        return
    for n in ("_jp_K", "_jp_V", "_jp_K3", "_jp_V3", "_jp_len", "_jp_ls", "_jp_arh", "_jp_lo", "_jp_n0", "_jp_hblk",
              "_jp_tab", "_jp_qlog"):
        if hasattr(st, n):
            setattr(st, n, None)
    st._jp_ready = False
    st._jp_logon = False


def set_logging(st, on):
    if st._jp_qlog is None:
        st._jp_qlog = torch.zeros(MAXLOG, st.Hq, st.dh, dtype=torch.float32, device=st.Kd.device)
    st._jp_logon = bool(on)


def load_table(st, t, T):
    tab = st._jp_tab[t]
    tab["A"].copy_(T["A"].float()); tab["B"].copy_(T["B"].float())
    tab["A2"].copy_((tab["A"] ** 2).sum(2)); tab["B2"].copy_((tab["B"] ** 2).sum(2))
    tab["cu"].copy_(T["cu"].long()); tab["cv"].copy_(T["cv"].long())


def build_ids(st, t, lo0):
    tab = st._jp_tab[t]
    tab["ids"].copy_(J128.build_table(st, lo0, tab))


def setup_static(st, sel, lo0, n0):
    R, dev = st.Hq, st.Kd.device
    sel = sel.long()
    if sel.shape[1] > KPIN_MAX:
        raise RuntimeError(f"pinned selection {sel.shape[1]} > {KPIN_MAX}")
    sel = torch.where((sel >= lo0) | (sel < SINK), torch.full_like(sel, -1), sel)
    sinks = torch.arange(SINK, device=dev)[None].expand(R, -1)
    pos = torch.cat([sinks, sel], 1)
    valid = pos >= 0
    order = torch.argsort(valid.int(), dim=1, descending=True, stable=True)
    pos = pos.gather(1, order)
    valid = valid.gather(1, order)
    ls = valid.sum(1)
    L0 = int(ls.max())
    gidx = (torch.arange(R, device=dev) // st.G)[:, None]
    pc = pos[:, :L0].clamp_min(0)
    st._jp_K3[:, :L0] = st.Kd[0].permute(1, 0, 2)[gidx, pc]
    st._jp_V3[:, :L0] = st.Vd[0].permute(1, 0, 2)[gidx, pc]
    st._jp_ls.copy_(ls)
    st._jp_lo.fill_(int(lo0))
    st._jp_n0.fill_(int(n0))
    dummy = st._jp_hblk.shape[1] - 1
    st._jp_hblk.zero_()
    blk = torch.where(sel >= 0, sel // BLOCK, torch.full_like(sel, dummy))
    st._jp_hblk.scatter_(1, blk, torch.ones_like(sel, dtype=torch.bool))
    st._jp_hblk[:, dummy] = False
    return int(ls.min()), L0


def route(tab, qf):
    s = tab["A"].shape[2]
    qn = qf / qf.norm(dim=1, keepdim=True).clamp_min(1e-12)
    pl = 2 * torch.einsum("hcd,hd->hc", tab["A"], qn[:, :s]) - tab["A2"]
    pr = 2 * torch.einsum("hcd,hd->hc", tab["B"], qn[:, s:]) - tab["B2"]
    return (pl.gather(1, tab["cu"]) + pr.gather(1, tab["cv"])).argmax(1)


def gather_extras(ids_list, hblk):
    ex = []
    for ids in ids_list:
        blk = (ids // BLOCK).clamp(max=hblk.shape[1] - 1)
        ex.append(torch.where(hblk.gather(1, blk), torch.full_like(ids, -1), ids))
    for j in range(1, len(ex)):
        for i in range(j):
            dup = (ex[j][:, :, None] == ex[i][:, None, :]).any(2) & (ex[j] >= 0)
            ex[j] = torch.where(dup, torch.full_like(ex[j], -1), ex[j])
    return torch.cat(ex, 1)


def dynamic_positions(ex, lo, n, tail_max=None):
    tail_max = TAIL_MAX if tail_max is None else tail_max
    R = ex.shape[0]
    tp = lo.view(1, 1) + torch.arange(tail_max, device=ex.device, dtype=torch.long)[None]
    tail = torch.where(tp < n.view(1, 1), tp, torch.full_like(tp, -1)).expand(R, -1)
    pos = torch.cat([ex, tail], 1)
    valid = pos >= 0
    order = torch.argsort(valid.to(torch.int32), dim=1, descending=True, stable=True)
    return pos.gather(1, order), valid.sum(1)


def opened_cells(st, qf, nt):
    return [route(st._jp_tab[t], qf) for t in range(nt)]


def joint_pack(st, qf, nt):
    cells = opened_cells(st, qf, nt)
    ids = [st._jp_tab[t]["ids"][st._jp_arh, c] for t, c in enumerate(cells)]
    ex = gather_extras(ids, st._jp_hblk)
    pos, nv = dynamic_positions(ex, st._jp_lo, st.cld.long())
    Wd = pos.shape[1]
    gidx = (st._jp_arh // st.G)[:, None]
    pc = pos.clamp_min(0)
    rows = st._jp_ls[:, None] + torch.arange(Wd, device=pos.device, dtype=torch.long)[None]
    ar = st._jp_arh[:, None]
    st._jp_K3[ar, rows] = st.Kd[0].permute(1, 0, 2)[gidx, pc]
    st._jp_V3[ar, rows] = st.Vd[0].permute(1, 0, 2)[gidx, pc]
    st._jp_len.copy_((st._jp_ls + nv).to(torch.int32))
    return cells


def _log_q(st, qf):
    if getattr(st, "_jp_logon", False):
        idx = (st.cld.long() - 1 - st._jp_n0).clamp(0, MAXLOG - 1)
        st._jp_qlog.index_copy_(0, idx, qf[None])


def _attend(st, q):
    o = GA._FG["fg"]._fai.flash_attn_with_kvcache(q[0][:, None, None, :].contiguous(), st._jp_K, st._jp_V,
                                                  cache_seqlens=st._jp_len, softmax_scale=st.scaling, causal=False)
    o = o[0] if isinstance(o, (tuple, list)) else o
    return o.view(st.Bt, st.Hq, st.dv).float()


def joint16_step(st, q, k, v):
    GA._append(st, k, v)
    qf = q[0].float()
    _log_q(st, qf)
    joint_pack(st, qf, st._jp_nt)
    return _attend(st, q)


def install(ch):
    if getattr(ch.BStateHybrid, "_joint16_on", False):
        return
    prev = ch.BStateHybrid.step

    def _dispatch(self, q, k, v):
        m = self.mode
        if m in JOINT_MODES:
            return joint16_step(self, q, k, v)
        if m == LOG_MODE:
            _log_q(self, q[0].float())
            self.mode = "fa3dense"
            try:
                return prev(self, q, k, v)
            finally:
                self.mode = m
        return prev(self, q, k, v)

    ch.BStateHybrid.step = _dispatch
    ch.BStateHybrid._joint16_on = True


def reference_rows(st, h, sel_h, lo, n, extras_h):
    stat = list(range(SINK)) + [int(p) for p in sel_h.tolist() if SINK <= int(p) < lo]
    dyn = [int(p) for p in extras_h.tolist() if p >= 0] + list(range(lo, min(n, lo + TAIL_MAX)))
    return stat, dyn


def selfcheck(st, qf, nt, sel, lo0, heads=(0,)):
    cells = joint_pack(st, qf, nt)
    ids = [st._jp_tab[t]["ids"][st._jp_arh, c] for t, c in enumerate(cells)]
    ex = gather_extras(ids, st._jp_hblk)
    n = int(st.cld[0])
    res = dict(ok=True, heads=[])
    for h in heads:
        stat, dyn = reference_rows(st, h, sel[h].long(), int(lo0), n, ex[h])
        want = stat + dyn
        g = h // st.G
        Kd = st.Kd[0, :, g]
        Vd = st.Vd[0, :, g]
        idx = torch.tensor(want, dtype=torch.long, device=Kd.device)
        ln = int(st._jp_len[h])
        okk = ln == len(want) and bool(torch.equal(st._jp_K3[h, :ln], Kd[idx])) and bool(torch.equal(st._jp_V3[h, :ln], Vd[idx]))
        uniq = len(set(want)) == len(want)
        res["heads"].append(dict(head=h, len=ln, expected=len(want), extras=int((ex[h] >= 0).sum()), unique=uniq, match=okk))
        res["ok"] = res["ok"] and okk and uniq
    return res


def gold_topk(Kn, Q, topn=16, chunk=64):
    out = []
    for r0 in range(0, Q.shape[0], chunk):
        out.append(torch.topk(Q[r0:r0 + chunk] @ Kn.T, topn, dim=1).indices)
    return torch.cat(out, 0)


def route_head(tab, h, Q):
    s = tab["A"].shape[2]
    qn = Q / Q.norm(dim=1, keepdim=True).clamp_min(1e-12)
    pl = 2 * qn[:, :s] @ tab["A"][h].T - tab["A2"][h]
    pr = 2 * qn[:, s:] @ tab["B"][h].T - tab["B2"][h]
    return (pl[:, tab["cu"][h]] + pr[:, tab["cv"][h]]).argmax(1)


def recall_steps(st, qsteps, lo0, nt=2, chunk=64):
    S, Hq = qsteps.shape[0], st.Hq
    keys = ("pin", "tab1", "tab2", "u1", "u2")
    out = {k: torch.zeros(S, Hq, dtype=torch.int32) for k in keys}
    for g in range(st.Hkv):
        Kn = st.Kd[0, SINK:lo0, g].float()
        for h in range(g * st.G, (g + 1) * st.G):
            Q = qsteps[:, h].to(Kn.device).float()
            gold = gold_topk(Kn, Q, 16, chunk) + SINK
            inpin = st._jp_hblk[h][(gold // BLOCK).clamp(max=st._jp_hblk.shape[1] - 1)]
            ins = []
            for t in range(nt):
                tab = st._jp_tab[t]
                ids = tab["ids"][h][route_head(tab, h, Q)]
                ins.append((gold[:, :, None] == ids[:, None, :]).any(2))
            u = inpin.clone()
            out["pin"][:, h] = inpin.sum(1).cpu().int()
            for t in range(nt):
                out[f"tab{t + 1}"][:, h] = ins[t].sum(1).cpu().int()
                u = u | ins[t]
                out[f"u{t + 1}"][:, h] = u.sum(1).cpu().int()
    return out


def summarize_recall(rec, phases=((0, 12), (12, 100), (100, 10 ** 9))):
    out = {}
    for k, v in rec.items():
        if k in ("tab2", "u2") and not bool(v.any()):
            continue
        d = {"all": float(v.float().mean() / 16)}
        for a, b in phases:
            if v.shape[0] > a:
                d[f"steps_{a}_{min(b, v.shape[0])}"] = float(v[a:b].float().mean() / 16)
        out[k] = d
    return out
