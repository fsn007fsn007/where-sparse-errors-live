import numpy as np
import torch

from pinpoint.decode import graph_arms as GA

NC, NCELL, CAP, MAXLOG, SINK, BLOCK = 32, 128, 256, 640, 4, 128
MODES = ("joint_G", "jointh_G")


def kmeans(x, k, rng, it=12):
    c = x[torch.as_tensor(rng.choice(len(x), k, replace=False), device=x.device)].clone()
    for _ in range(it):
        lab = (2 * x @ c.T - (c * c).sum(1)).argmax(1)
        n = c.clone()
        for j in range(k):
            m = lab == j
            if m.any():
                n[j] = x[m].mean(0)
        if torch.equal(n, c):
            break
        c = n
    return c


def fit_centers(Qh):
    x = Qh / Qh.norm(dim=1, keepdim=True).clamp_min(1e-12)
    s = x.shape[1] // 2
    rng = np.random.default_rng(0)
    return kmeans(x[:, :s], NC, rng), kmeans(x[:, s:], NC, rng)


def cell_hits(Qh, Kn, A, B):
    s = A.shape[1]
    L = A @ Kn[:, :s].T
    R = B @ Kn[:, s:].T
    n = Kn.shape[0]
    M = torch.zeros(NC * NC, n, dtype=torch.bool, device=Kn.device)
    for u in range(NC):
        idx = torch.topk(L[u][None] + R, CAP, dim=1).indices
        M[u * NC:(u + 1) * NC].scatter_(1, idx, True)
    T = torch.topk(Qh @ Kn.T, 16, dim=1).indices
    return M[:, T].sum(2).T.float()


def greedy_cells(H, S=NCELL):
    keep, cur = [], torch.zeros(H.shape[0], device=H.device)
    for _ in range(S):
        gain = torch.clamp(H - cur[:, None], min=0).sum(0)
        if keep:
            gain[torch.tensor(keep, device=H.device)] = -1
        c = int(gain.argmax())
        keep.append(c)
        cur = torch.maximum(cur, H[:, c])
    return torch.tensor(keep, dtype=torch.long)


def calibrate(cal):
    Hq = cal[0][0].shape[0]
    Hkv = cal[0][1].shape[1]
    G = Hq // Hkv
    A, B, CU, CV, stats = [], [], [], [], []
    for h in range(Hq):
        g = h // G
        dev = cal[0][0].device
        a, b = fit_centers(torch.cat([q[h] for q, _ in cal]))
        H = torch.cat([cell_hits(q[h], K[:, g].to(dev).float(), a, b) for q, K in cal])
        keep = greedy_cells(H)
        A.append(a); B.append(b); CU.append(keep // NC); CV.append(keep % NC)
        stats.append(dict(head=h, ceiling_all=float(H.max(1).values.mean() / 16),
                          ceiling_kept=float(H[:, keep.to(H.device)].max(1).values.mean() / 16),
                          dirs_left=int((keep // NC).unique().numel()), dirs_right=int((keep % NC).unique().numel())))
    return dict(A=torch.stack(A), B=torch.stack(B), cu=torch.stack(CU), cv=torch.stack(CV), stats=stats)


def build_table(st, lo0, T):
    Hq, G = st.Hq, st.G
    s = T["A"].shape[2]
    out = torch.empty(Hq, NCELL, CAP, dtype=torch.long, device=st.Kd.device)
    for g in range(st.Hkv):
        Kn = st.Kd[0, SINK:lo0, g].float()
        for h in range(g * G, (g + 1) * G):
            L = T["A"][h] @ Kn[:, :s].T
            R = T["B"][h] @ Kn[:, s:].T
            sc = L[T["cu"][h]] + R[T["cv"][h]]
            out[h] = torch.topk(sc, CAP, dim=1).indices + SINK
    return out


def ensure(st, T):
    if getattr(st, "_joint_ready", False):
        return
    dev = st.Kd.device
    st._joint_A = T["A"].to(dev).float().contiguous()
    st._joint_B = T["B"].to(dev).float().contiguous()
    st._joint_A2 = (st._joint_A ** 2).sum(2)
    st._joint_B2 = (st._joint_B ** 2).sum(2)
    st._joint_cu = T["cu"].to(dev).long()
    st._joint_cv = T["cv"].to(dev).long()
    st._joint_ids = torch.zeros(st.Hq, NCELL, CAP, dtype=torch.long, device=dev)
    st._joint_ar = torch.arange(st.Hq, device=dev)
    st._joint_lo = torch.zeros(1, dtype=torch.long, device=dev)
    st._joint_n0 = torch.zeros(1, dtype=torch.long, device=dev)
    st._joint_qlog = torch.zeros(MAXLOG, st.Hq, st.dh, dtype=torch.float32, device=dev)
    nb = st.Kd.shape[1] // BLOCK + 1
    st._joint_hblk = torch.zeros(st.Hq, nb, dtype=torch.bool, device=dev)
    st._joint_pin = torch.full((st.Hq, 8192), -1, dtype=torch.long, device=dev)
    st._joint_ready = True


def setup_case(st, ids, lo0, n0, pin_sel=None):
    st._joint_ids.copy_(ids)
    st._joint_lo.fill_(int(lo0))
    st._joint_n0.fill_(int(n0))
    st._joint_qlog.zero_()
    st._joint_hblk.zero_()
    if pin_sel is not None:
        p = pin_sel.long()
        w = min(p.shape[1], st._joint_pin.shape[1])
        st._joint_pin.fill_(-1)
        st._joint_pin[:, :w] = p[:, :w]
        ok = p >= 0
        dummy = st._joint_hblk.shape[1] - 1
        blk = torch.where(ok, p // BLOCK, torch.full_like(p, dummy))
        st._joint_hblk.scatter_(1, blk, torch.ones_like(ok))
        st._joint_hblk[:, dummy] = False


def route(st, qf):
    s = st._joint_A.shape[2]
    qn = qf / qf.norm(dim=1, keepdim=True).clamp_min(1e-12)
    pl = 2 * torch.einsum("hcd,hd->hc", st._joint_A, qn[:, :s]) - st._joint_A2
    pr = 2 * torch.einsum("hcd,hd->hc", st._joint_B, qn[:, s:]) - st._joint_B2
    return (pl.gather(1, st._joint_cu) + pr.gather(1, st._joint_cv)).argmax(1)


def joint_step(st, q, k, v):
    GA._append(st, k, v)
    qf = q[0].float()
    idx = (st.cld.long() - 1 - st._joint_n0).clamp(0, MAXLOG - 1)
    st._joint_qlog.index_copy_(0, idx, qf[None])
    ids = st._joint_ids[st._joint_ar, route(st, qf)]
    if st.mode == "jointh_G":
        blk = (ids // BLOCK).clamp(max=st._joint_hblk.shape[1] - 1)
        ids = torch.where(st._joint_hblk.gather(1, blk), torch.full_like(ids, -1), ids)
        sel = torch.cat([st._joint_pin, ids], 1)
    else:
        sel = ids
    GA.pack_fixed(st, sel, st._joint_lo)
    return GA._attend(st, q)


def install(ch):
    if getattr(ch.BStateHybrid, "_joint_on", False):
        return
    prev = ch.BStateHybrid.step

    def _dispatch(self, q, k, v):
        if self.mode in MODES:
            return joint_step(self, q, k, v)
        return prev(self, q, k, v)

    ch.BStateHybrid.step = _dispatch
    ch.BStateHybrid._joint_on = True


def recall_rows3(st, qrows, lo0):
    out = []
    for qf in qrows:
        ids = st._joint_ids[st._joint_ar, route(st, qf)]
        for h in range(st.Hq):
            Kn = st.Kd[0, SINK:lo0, h // st.G].float()
            gold = torch.topk(Kn @ qf[h], 16).indices + SINK
            inpin = st._joint_hblk[h, gold // BLOCK]
            injl = torch.isin(gold, ids[h])
            out.append((int(inpin.sum()), int(injl.sum()), int((inpin | injl).sum())))
    return out


def recall_rows(st, qrows, lo0):
    out = []
    for qf in qrows:
        c = route(st, qf)
        ids = st._joint_ids[st._joint_ar, c]
        for h in range(st.Hq):
            Kn = st.Kd[0, SINK:lo0, h // st.G].float()
            gold = torch.topk(Kn @ qf[h], 16).indices + SINK
            out.append(int(torch.isin(gold, ids[h]).sum()))
    return out
