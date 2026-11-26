"""Accumulation loops: k sparse steps from a fixed step, then dense steps, with relative L2 error of the final hidden state and KL per step; also the four selection rules."""
from __future__ import annotations

import time

from pinpoint.loops import state_swap_loops as CL
from pinpoint.loops import flip_loops as FL

SWAP_QUEST = "swap_quest"
SWAP_RANDOM = "swap_rnd_ev"
PAGE = 16
QUEST_PAGES = 768
RANDOM_NSEL = 96
BLOCK = 128
SINK = 4
MASK32 = 0xFFFFFFFF
SALT = 20261126


def quest_select_keys(qv, qmin, qmax, pages, qp, page, sink, torch):
    qpos, qneg = qv.clamp(min=0), qv.clamp(max=0)
    sc = torch.bmm(qpos, qmax.transpose(1, 2)) + torch.bmm(qneg, qmin.transpose(1, 2))
    pid = torch.arange(sc.shape[2], device=sc.device, dtype=torch.long)
    sc = torch.where(pid[None, None, :] < pages.reshape(1, 1, 1), sc, torch.full_like(sc, float("-inf")))
    top = sc.reshape(-1, sc.shape[2]).topk(qp, 1).indices
    keys = (top[:, :, None] * page + torch.arange(page, device=sc.device, dtype=torch.long)).reshape(top.shape[0], -1)
    return torch.where(keys < sink, torch.full_like(keys, -1), keys)


def quest_scores_ref(q, mins, maxs):
    out = []
    for mn, mx in zip(mins, maxs):
        out.append(sum(max(qi * a, qi * b) for qi, a, b in zip(q, mn, mx)))
    return out


def rand_block_ids(nblk, n, Hq, nsel, nb_max, torch, salt=SALT):
    dev = nblk.device
    b = torch.arange(nb_max, device=dev, dtype=torch.int64)[None, :]
    h = torch.arange(Hq, device=dev, dtype=torch.int64)[:, None]
    x = (b * 2654435761 + h * 40503 + n.long().reshape(1, 1) * 97 + salt) & MASK32
    for _ in range(2):
        x = (((x >> 16) ^ x) * 73244475) & MASK32
    x = ((x >> 16) ^ x) & MASK32
    x = torch.where(b < nblk.long().reshape(1, 1), x, torch.full_like(x, -1))
    ids = x.double().topk(nsel, 1).indices
    return ids.sort(1).values


def quest_step(st, q, k, v, GA, torch):
    GA._append(st, k, v)
    qv = (q[0].float() * st.scaling).view(st.Hkv, st.G, st.dh)
    keys = quest_select_keys(qv, st._gq_qmin, st._gq_qmax, st._gq_pages, QUEST_PAGES, PAGE, SINK, torch)
    GA.pack_fixed(st, keys, st._gq_lo)
    return GA._attend(st, q)


def rnd_step(st, q, k, v, GA, FASTREF, torch):
    GA._append(st, k, v)
    top = rand_block_ids(st._gq_nblk, st.cld, st.Hq, RANDOM_NSEL, st.Kd.shape[1] // BLOCK, torch)
    FASTREF.pack_exact(st, top, nsel=RANDOM_NSEL)
    return GA._attend(st, q)


def install(ch, torch, GA, FASTREF):
    if getattr(ch.BStateHybrid, "_swap_on", False):
        return
    prev = ch.BStateHybrid.step

    def _dispatch(self, q, k, v):
        m = self.mode
        if m == SWAP_QUEST:
            return quest_step(self, q, k, v, GA, torch)
        if m == SWAP_RANDOM:
            return rnd_step(self, q, k, v, GA, FASTREF, torch)
        return prev(self, q, k, v)

    ch.BStateHybrid.step = _dispatch
    ch.BStateHybrid._swap_on = True


def read_clp(G, torch):
    out = []
    for lid, st in G.st.items():
        n = int(st.cld[0]); lo = int(st._gq_lo[0])
        clp = st.clp.detach().float().cpu()
        sel = clp - SINK - (n - lo)
        out.append(dict(layer=int(lid), n=n, lo=lo, tail=n - lo, clp_mean=float(clp.mean()), sel_mean=float(sel.mean()), sel_min=float(sel.min()), sel_max=float(sel.max())))
    return out


def install_head_tap(G, torch):
    if getattr(G, "hid_buf", None) is not None:
        return G.hid_buf
    hs = int(G.model.config.text_config.hidden_size)

    class HeadTap(torch.nn.Module):
        def __init__(self, head, buf):
            super().__init__()
            self.head = head
            self.buf = buf

        def forward(self, x):
            self.buf.copy_(x.float())
            return self.head(x)

    buf = torch.zeros(G.Bt, hs, dtype=torch.float32, device=G.dev)
    G.head = HeadTap(G.head, buf)
    G.hid_buf = buf
    return buf


def read_hid(G):
    return G.hid_buf[0].detach().float().clone()


def rel_l2(h, ref):
    return float((h - ref).norm() / ref.norm().clamp_min(1e-30))


def dense_loop_h(S, T, torch, flips=(), keep_lp=False, keep_hid=False, lp_ref=None, hid_ref=None, nmax=None):
    G = S.G
    G.tok[0] = T[0]
    last = len(T) - 1 if nmax is None else min(len(T) - 1, int(nmax))
    flips = set(flips)
    lp_all, hid_all, logits, state, rows = {}, {}, {}, {}, []
    n_agree, first_miss = 0, None
    for idx in range(1, last + 1):
        if idx in flips:
            state[idx] = dict(rec={l: G.lin.rec[l].detach().cpu().clone() for l in G.lin.rec}, conv={l: G.lin.conv[l].detach().cpu().clone() for l in G.lin.conv})
        G.step()
        tok = int(G.tok[0])
        lg = G.logits_out[0].detach().float()
        h = read_hid(G) if (keep_hid or hid_ref is not None) else None
        if keep_lp or lp_ref is not None:
            lp = torch.log_softmax(lg, 0)
            if keep_lp:
                lp_all[idx] = lp.cpu()
            if lp_ref is not None:
                ref = lp_ref[idx].to(lp.device)
                row = dict(idx=idx, kl=FL.kl(ref, lp), flip=bool(tok != T[idx]), tok=tok, tgt=int(T[idx]), lp_equal=bool(torch.equal(ref, lp)))
                if hid_ref is not None:
                    hr = hid_ref[idx].to(h.device)
                    row.update(l2=rel_l2(h, hr), hid_equal=bool(torch.equal(h, hr)))
                rows.append(row)
            del lp
        if keep_hid:
            hid_all[idx] = h.cpu()
        if idx in flips:
            logits[idx] = lg.cpu().clone()
        if tok == T[idx]:
            n_agree += 1
        elif first_miss is None:
            first_miss = idx
        G.tok[0] = T[idx]
    return dict(lp=lp_all, hid=hid_all, logits=logits, state=state, n_agree=n_agree, n_steps=last, first_miss=first_miss, rows=rows)


def _timed_step(G, torch):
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


def dense_free_timed(S, T0, max_new, torch):
    G = S.G
    G.tok[0] = int(T0)
    toks, ev, wall = [int(T0)], [], []
    while len(toks) < max_new and toks[-1] not in S.eos:
        tok, e, w = _timed_step(G, torch)
        toks.append(tok); ev.append(e); wall.append(w)
    return toks, ev, wall


def acc_loop(S, spec, ctx, keys, key_dense, pir, plan_step, sep, T, torch, k, sparse, lp_dense, hid_dense, first=CL.C1_START - 1, horizon=160, nmax=None):
    G = S.G
    tokens = list(ctx["toksA"])
    cur = ctx["sw"]
    idx = len(tokens)
    last_idx = CL.c1_last_idx(k, sparse, first)
    stop = min(last_idx + horizon, len(T) - 1)
    if nmax is not None:
        stop = min(stop, int(nmax))
    lastr = 0
    rows = []
    while idx <= stop and tokens[-1] not in S.eos:
        kind = CL.c1_kind(idx, k, sparse, first)
        why = ""
        if kind == "refresh":
            lastr = 0
            gk = keys["refresh"]
        elif kind == "pinned":
            jr = idx - first
            sk, why = plan_step(spec, jr, lastr, cur, idx, sep)
            if sk == "refresh":
                lastr = jr
                kind = "refresh_natural"
            gk = keys[sk]
        else:
            gk = key_dense
        pir.ensure_graph(G, S.graphs, gk)
        G.tok[0] = cur
        G.step()
        tok = int(G.tok[0])
        tgt = int(T[idx])
        if idx >= first:
            lg = G.logits_out[0].detach().float()
            lp = torch.log_softmax(lg, 0)
            ref = lp_dense[idx].to(lp.device)
            h = read_hid(G)
            hr = hid_dense[idx].to(h.device)
            rows.append(dict(idx=idx, kind=kind, why=why, kl=FL.kl(ref, lp), flip=bool(tok != tgt), tok=tok, tgt=tgt, lp_equal=bool(torch.equal(ref, lp)),
                             l2=rel_l2(h, hr), cos=float((h * hr).sum() / (h.norm() * hr.norm()).clamp_min(1e-30)), hid_equal=bool(torch.equal(h, hr)), rel=idx - last_idx))
            del lp
        tokens.append(tgt)
        cur = tgt
        idx += 1
    return dict(rows=rows, last_idx=last_idx, stop=stop, k=k, sparse=sparse)


def long_forced_loop(S, spec, ctx, keys, plan_step, sep, F, torch, nsteps, dense_key=None):
    G = S.G
    tokens = list(ctx["toksA"])
    cur = ctx["sw"]
    j, last = 0, 0
    ms, wall, kinds = [], [], []
    pir = S.pir
    while j < nsteps:
        idx = len(tokens)
        if idx >= len(F):
            break
        if keys is None:
            sk, gk = "dense", dense_key
        else:
            sk, _why = plan_step(spec, j, last, cur, len(tokens), sep)
            if sk == "refresh":
                last = j
            gk = keys[sk]
        pir.ensure_graph(G, S.graphs, gk)
        G.tok[0] = cur
        _tok, e, w = _timed_step(G, torch)
        ms.append(e); wall.append(w); kinds.append(sk)
        nxt = int(F[idx])
        tokens.append(nxt)
        cur = nxt
        j += 1
    return dict(ms=ms, wall=wall, kinds=kinds, n=len(ms))
