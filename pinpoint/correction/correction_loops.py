"""Decode loops with the full complement correction: at each refresh the exact statistics of the omitted keys are computed once and reused at the pinned steps."""
from __future__ import annotations

import time

from pinpoint.loops import layer_subset_loops as DQ

PC_EV, PC_V1, PC_V2 = "corr_ev", "corr_v1", "corr_v2"
PC_MODES = (PC_EV, PC_V1, PC_V2)
ARMS = ("B", "V1", "V2")
KEYS = {"V1": {"pin": "corr_v1_pin", "refresh": "corr_ev"}, "V2": {"pin": "corr_v2_pin", "refresh": "corr_ev"}}
PIN_MODE_OF = {"V1": PC_V1, "V2": PC_V2}
CFG = {"spec": None}
CHUNK = 32768
PACK_CHUNK = 4096
NEG = float("-inf")


def exact_pass(q, K, V, n, lo, top, scaling, G, sink, block, chunk=CHUNK):
    import torch
    CAP, Hkv, dh = K.shape
    dv = V.shape[2]
    Hq = q.shape[0]
    dev = q.device
    pos = torch.arange(CAP, device=dev)
    nn_, ll = n.reshape(1, 1).long(), lo.reshape(1, 1).long()
    valid = pos[None, :] < nn_
    nbt = (CAP + block - 1) // block
    bm = torch.zeros(Hq, nbt, dtype=torch.bool, device=dev)
    bm.scatter_(1, top.long(), True)
    bk = bm[:, :, None].expand(-1, -1, block).reshape(Hq, nbt * block)[:, :CAP]
    sel = (bk | (pos[None, :] < sink) | ((pos[None, :] >= ll) & (pos[None, :] < nn_))) & valid
    uns = valid & ~sel
    qf = q.float().reshape(Hkv, G, dh)
    S = torch.empty(Hq, CAP, dtype=torch.float32, device=dev)
    for c0 in range(0, CAP, chunk):
        c1 = min(CAP, c0 + chunk)
        Kc = K[c0:c1].float().permute(1, 2, 0)
        S[:, c0:c1] = torch.matmul(qf, Kc).reshape(Hq, c1 - c0) * scaling
    ninf = torch.full_like(S, NEG)
    Sv = torch.where(valid, S, ninf)
    Z = torch.logsumexp(Sv, 1)
    Zs = torch.logsumexp(torch.where(sel, S, ninf), 1)
    Zu = torch.logsumexp(torch.where(uns, S, ninf), 1)
    P = torch.exp(Sv - Z[:, None])
    Pu = torch.where(uns, P, torch.zeros_like(P))
    alpha = torch.where(sel, P, torch.zeros_like(P)).sum(1)
    beta = Pu.sum(1)
    acc = torch.zeros(Hkv, 2 * G, dv, dtype=torch.float32, device=dev)
    for c0 in range(0, CAP, chunk):
        c1 = min(CAP, c0 + chunk)
        Vc = V[c0:c1].float().permute(1, 0, 2)
        Pc = torch.cat([P[:, c0:c1].reshape(Hkv, G, c1 - c0), Pu[:, c0:c1].reshape(Hkv, G, c1 - c0)], 1)
        acc += torch.matmul(Pc, Vc)
    o = acc[:, :G].reshape(Hq, dv)
    ou = acc[:, G:].reshape(Hq, dv)
    u = ou / beta.clamp_min(1e-30)[:, None]
    return dict(o=o, alpha=alpha, beta=beta, u=u, Zu=Zu, Zs=Zs, Z=Z)


def pack_lse(q, Kp, clp, scaling, chunk=PACK_CHUNK):
    import torch
    Hq, L = Kp.shape[0], Kp.shape[1]
    qf = q.float().reshape(Hq, 1, -1)
    ar = torch.arange(L, device=q.device)
    parts = []
    for c0 in range(0, L, chunk):
        c1 = min(L, c0 + chunk)
        s = torch.matmul(Kp[:, c0:c1, 0, :].float(), qf.transpose(1, 2)).reshape(Hq, c1 - c0) * scaling
        s = torch.where(ar[None, c0:c1] < clp.reshape(Hq, 1).long(), s, torch.full_like(s, NEG))
        parts.append(torch.logsumexp(s, 1))
    return torch.logsumexp(torch.stack(parts, 0), 0)


def blend_v1(sp, alpha, u):
    a = alpha.reshape(1, -1, 1)
    return a * sp + (1 - a) * u.reshape(1, *u.shape)


def blend_v2(sp, zsel, zu, u):
    import torch
    w = torch.sigmoid(zsel - zu)
    wv = w.reshape(1, -1, 1)
    return wv * sp + (1 - wv) * u.reshape(1, *u.shape), w


def rel_l2(a, b):
    return (a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-30)


def ensure_state(G, torch):
    for st in G.st.values():
        if getattr(st, "_pc_alpha", None) is None:
            dev = st.Kd.device
            st._pc_alpha = torch.ones(st.Hq, dtype=torch.float32, device=dev)
            st._pc_u = torch.zeros(st.Hq, st.dv, dtype=torch.float32, device=dev)
            st._pc_zu = torch.full((st.Hq,), NEG, dtype=torch.float32, device=dev)
            st._pc_diag = torch.zeros(4, st.Hq, dtype=torch.float32, device=dev)
            st._pc_w = torch.ones(st.Hq, dtype=torch.float32, device=dev)


def reset_state(G):
    for st in G.st.values():
        st._pc_alpha.fill_(1.0)
        st._pc_u.zero_()
        st._pc_zu.fill_(NEG)
        st._pc_diag.zero_()
        st._pc_w.fill_(1.0)


def pc_refresh_step(st, q, k, v, spec, GA, FASTREF, FAST, torch, sink, block):
    GA._append(st, k, v)
    qn = (q[0].float() * st.scaling)[:, None, :]
    st._gq_qring.copy_(torch.cat([st._gq_qring[:, 1:], qn], 1))
    nsel = spec["nblocks"]
    top = FAST.fused_select_fast(st._gq_qring, st.Kd[0], st.cld, st._gq_nblk, nsel=nsel, last=FAST.last_rows(spec))
    st._fast_ids[nsel].copy_(top)
    FASTREF.pack_exact(st, top, nsel=nsel)
    sp = GA._attend(st, q)
    ex = exact_pass(q[0], st.Kd[0], st.Vd[0], st.cld, st._gq_lo, top, st.scaling, st.G, sink, block)
    st._pc_alpha.copy_(ex["alpha"])
    st._pc_u.copy_(ex["u"])
    st._pc_zu.copy_(ex["Zu"])
    zp = pack_lse(q[0], st.Kp, st.clp, st.scaling)
    st._pc_diag[0].copy_(ex["beta"])
    st._pc_diag[1].copy_(rel_l2(sp[0], ex["o"]))
    st._pc_diag[2].copy_(ex["Zs"] - ex["Zu"])
    st._pc_diag[3].copy_((zp - ex["Zs"]).abs())
    return ex["o"].reshape(sp.shape).to(sp.dtype)


def install(ch, pack_mode, GA, FASTREF, FAST, torch, sink, block):
    if getattr(ch.BStateHybrid, "_corr_on", False):
        return
    prev = ch.BStateHybrid.step

    def _dispatch(self, q, k, v):
        m = self.mode
        if m == PC_EV:
            return pc_refresh_step(self, q, k, v, CFG["spec"], GA, FASTREF, FAST, torch, sink, block)
        if m in (PC_V1, PC_V2):
            qn = (q[0].float() * self.scaling)[:, None, :]
            self._gq_qring.copy_(torch.cat([self._gq_qring[:, 1:], qn], 1))
            self.mode = pack_mode
            try:
                sp = prev(self, q, k, v)
            finally:
                self.mode = m
            if m == PC_V1:
                return blend_v1(sp, self._pc_alpha, self._pc_u)
            zs = pack_lse(q[0], self.Kp, self.clp, self.scaling)
            out, w = blend_v2(sp, zs, self._pc_zu, self._pc_u)
            self._pc_w.copy_(w)
            return out
        return prev(self, q, k, v)

    ch.BStateHybrid.step = _dispatch
    ch.BStateHybrid._corr_on = True


def read_diag(G, torch):
    d = torch.stack([st._pc_diag for st in G.st.values()], 0).detach().float().cpu()
    return dict(mean=d.mean(2).tolist(), lse_check_max=float(d[:, 3].max()), beta_max=d[:, 0].max(1).values.tolist(), beta_min=d[:, 0].min(1).values.tolist())


def read_w(G, torch):
    w = torch.stack([st._pc_w for st in G.st.values()], 0).detach().float().cpu()
    return w.mean(1).tolist()


def pc_loop(S, spec, ctx, keys, cap_n, plan_step, ensure_graph, torch, use_events, variant):
    G = S.G
    tokens = list(ctx["toksA"])
    step_ms, step_wall, kinds, reasons, rows = [], [], [], [], []
    diags = []
    cur, j, last = ctx["sw"], 0, 0
    while len(tokens) < cap_n and tokens[-1] not in S.eos:
        sk, why = plan_step(spec, j, last, cur, len(tokens))
        if sk == "refresh":
            last = j
        ensure_graph(G, S.graphs, keys[sk])
        G.tok[0] = cur
        tok, ev, wall = _timed_step(G, torch, use_events)
        row = dict(j=j, kind=sk, reason=why, tok_in=int(cur), tok_out=int(tok), ev_ms=ev, wall_ms=wall, n_tokens_before=len(tokens),
                   age_before=j - last if sk != "refresh" else 0)
        if variant is not None:
            if sk == "refresh":
                dg = read_diag(G, torch)
                dg["j"] = j
                diags.append(dg)
            elif variant == "V2":
                row["w_mean_layers"] = read_w(G, torch)
        tokens.append(int(tok))
        step_ms.append(ev)
        step_wall.append(wall)
        kinds.append(sk)
        reasons.append(why)
        rows.append(row)
        cur = int(tok)
        j += 1
    return dict(tokens=tokens, step_ms=step_ms, step_wall_ms=step_wall, kinds=kinds, reasons=reasons, rows=rows, diags=diags)


def _timed_step(G, torch, use_events):
    if use_events:
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        w0 = time.perf_counter()
        e0.record()
        G.step()
        e1.record()
        torch.cuda.synchronize()
        w1 = time.perf_counter()
        return int(G.tok[0]), float(e0.elapsed_time(e1)), (w1 - w0) * 1e3
    w0 = time.perf_counter()
    G.step()
    w1 = time.perf_counter()
    return int(G.tok[0]), (w1 - w0) * 1e3, (w1 - w0) * 1e3


def layer_summary(diags, layer_ids):
    if not diags:
        return []
    out = []
    for i, lid in enumerate(layer_ids):
        cols = [d["mean"][i] for d in diags]
        n = len(cols)
        out.append(dict(layer=lid, one_minus_alpha_mean=sum(c[0] for c in cols) / n, one_minus_alpha_first=cols[0][0], one_minus_alpha_last=cols[-1][0],
                        relerr_sp_vs_exact_mean=sum(c[1] for c in cols) / n, zs_minus_zu_mean=sum(c[2] for c in cols) / n,
                        lse_check_abs_mean=sum(c[3] for c in cols) / n, n_refresh=n))
    return out
