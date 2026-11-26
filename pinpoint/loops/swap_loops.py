"""State-swap decode loops: restore the recurrent state, the generated key-value cache or the current attention step from the dense run at chosen steps."""
from __future__ import annotations

import time

from pinpoint.loops import flip_loops as FL


def hash_w(dh, torch, device, seed=20261123):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(1, 2 ** 62, (dh,), generator=g, dtype=torch.int64)
    return (w * 2 + 1).to(device)


def row_hash(x, w, torch):
    if x.dtype in (torch.bfloat16, torch.float16):
        xi = x.contiguous().view(torch.int16).to(torch.int64)
    elif x.dtype == torch.float32:
        xi = x.contiguous().view(torch.int32).to(torch.int64)
    else:
        xi = x.to(torch.int64)
    return (xi * w).sum(-1)


def pack_rowmap(st, n0, m, w, torch, chunk=8):
    Hq, G = st.Hq, st.G
    hg = row_hash(st.Kd[0, n0:n0 + m], w, torch)
    clp = st.clp.long()
    Lmax = int(clp.max())
    rm = torch.zeros(Hq, m, dtype=torch.long, device=st.Kd.device)
    nbad = 0
    ar = torch.arange(Lmax, device=st.Kd.device)
    for a in range(0, Hq, chunk):
        hs = torch.arange(a, min(a + chunk, Hq), device=st.Kd.device)
        kp = st.Kp[hs, :Lmax, 0, :]
        hp = row_hash(kp, w, torch)
        valid = ar[None, :] < clp[hs][:, None]
        tgt = hg[:, hs // G].T
        eq = (hp[:, None, :] == tgt[:, :, None]) & valid[:, None, :]
        cnt = eq.sum(-1)
        nbad += int((cnt != 1).sum())
        rm[hs] = eq.to(torch.int32).argmax(-1)
    return rm, nbad


class Swapper:

    def __init__(self, G, n0, R_kv, R_state, torch, w=None):
        self.G, self.n0, self.R_kv, self.R_state, self.torch = G, n0, R_kv, R_state, torch
        any_st = next(iter(G.st.values()))
        self.dev = any_st.Kd.device
        self.w = w if w is not None else hash_w(any_st.Kd.shape[-1], torch, self.dev)

    def apply_kv(self, layers, m, with_pack, own=False):
        torch, G, n0 = self.torch, self.G, self.n0
        undo, nbad = [], 0
        for lid in layers:
            st = G.st[lid]
            b = dict(lid=lid, Kd=st.Kd[0, n0:n0 + m].clone(), Vd=st.Vd[0, n0:n0 + m].clone(), rm=None)
            if own:
                Kr, Vr = b["Kd"].clone(), b["Vd"].clone()
            else:
                Kr, Vr = (x[:m].to(self.dev) for x in self.R_kv[lid])
            if with_pack:
                rm, nb = pack_rowmap(st, n0, m, self.w, torch)
                nbad += nb
                hidx = torch.arange(st.Hq, device=self.dev)[:, None]
                b["rm"] = rm
                b["Kp"] = st.Kp[hidx, rm, 0].clone()
                b["Vp"] = st.Vp[hidx, rm, 0].clone()
                gi = torch.arange(st.Hq, device=self.dev) // st.G
                st.Kp[hidx, rm, 0] = Kr.permute(1, 0, 2)[gi]
                st.Vp[hidx, rm, 0] = Vr.permute(1, 0, 2)[gi]
            st.Kd[0, n0:n0 + m] = Kr
            st.Vd[0, n0:n0 + m] = Vr
            undo.append(b)
        return undo, nbad

    def undo_kv(self, undo):
        torch, G, n0 = self.torch, self.G, self.n0
        for b in reversed(undo):
            st = G.st[b["lid"]]
            m = b["Kd"].shape[0]
            st.Kd[0, n0:n0 + m] = b["Kd"]
            st.Vd[0, n0:n0 + m] = b["Vd"]
            if b["rm"] is not None:
                hidx = torch.arange(st.Hq, device=self.dev)[:, None]
                st.Kp[hidx, b["rm"], 0] = b["Kp"]
                st.Vp[hidx, b["rm"], 0] = b["Vp"]

    def apply_gdn(self, layers, idx):
        s = self.R_state[idx]
        for l in layers:
            self.G.lin.rec[l].copy_(s["rec"][l].to(self.dev))
            self.G.lin.conv[l].copy_(s["conv"][l].to(self.dev))


def make_arms(kv_ids, gdn_ids, names):
    out = {}
    def grp(ids, k):
        n = len(ids) // 4
        return list(ids[(k - 1) * n:(k * n if k < 4 else len(ids))])
    for nm in names:
        if nm == "A":
            out[nm] = dict(kv=list(kv_ids), gdn=[], dense=False, own=False)
        elif nm == "B":
            out[nm] = dict(kv=[], gdn=list(gdn_ids), dense=False, own=False)
        elif nm == "C":
            out[nm] = dict(kv=list(kv_ids), gdn=list(gdn_ids), dense=False, own=False)
        elif nm == "D":
            out[nm] = dict(kv=[], gdn=[], dense=True, own=False)
        elif nm == "SELF":
            out[nm] = dict(kv=list(kv_ids), gdn=[], dense=False, own=True)
        elif nm.startswith("A_g"):
            out[nm] = dict(kv=grp(kv_ids, int(nm[3:])), gdn=[], dense=False, own=False)
        elif nm.startswith("B_g"):
            out[nm] = dict(kv=[], gdn=grp(gdn_ids, int(nm[3:])), dense=False, own=False)
        else:
            raise ValueError(nm)
    return out


def swap_loop(S, spec, ctx, keys, pir, DG, saver, plan_step, sep, cap_n, forced, torch, flips=None, trial_fn=None, keep_flip_logits=True, dense_key="fa3dense"):
    G = S.G
    tokens = list(ctx["toksA"])
    cur, j, last = ctx["sw"], 0, 0
    rows, flip_logits, trial_rows = [], {}, []
    n_replay_bad = 0
    flips = set(flips or ())
    while len(tokens) < cap_n and tokens[-1] not in S.eos:
        idx = len(tokens)
        if idx >= len(forced):
            break
        tgt = int(forced[idx])
        sk, why = plan_step(spec, j, last, cur, len(tokens), sep)
        if sk == "refresh":
            last = j
        row = dict(phase="sparse", j=j, idx=idx, kind=sk, reason=why, age=j - last, tok_in=int(cur), tgt=tgt)
        trial = (trial_fn is not None) and (idx in flips)
        pir.ensure_graph(G, S.graphs, keys[sk])

        def plain():
            pir.ensure_graph(G, S.graphs, keys[sk])
            G.tok[0] = cur
            G.step()
            return int(G.tok[0]), G.logits_out[0].detach().float().clone()

        if trial:
            saver.save()
        tok_s, ls = plain()
        if trial:
            ls0 = ls.clone()
            saver.restore()
            info = dict(idx=idx, j=j, kind=sk, tgt=tgt, cur=int(cur), ls0=ls0, keys=keys, n_before=int(next(iter(G.st.values())).cld[0]))
            trial_rows.extend(trial_fn(info))
            saver.restore()
            tok_s, ls = plain()
            same = bool(torch.equal(ls, ls0))
            row["replay_identical"] = same
            if not same:
                n_replay_bad += 1
            del ls0
        pk, lp = FL.lstats(ls, tgt, torch)
        row.update(FL.unpack(pk.tolist(), "sp"))
        row["tok_sparse"] = int(tok_s)
        row["flip_tgt"] = bool(row["sp_top"][0] != tgt)
        if keep_flip_logits and idx in flips:
            flip_logits[idx] = ls.cpu()
        del ls, lp
        row["tok_out"] = tgt
        tokens.append(tgt)
        rows.append(row)
        cur = tgt
        j += 1
    return dict(tokens=tokens, rows=rows, trial_rows=trial_rows, flip_logits=flip_logits, n_replay_bad=n_replay_bad)


def run_trials(info, arms, swapper, G, pir, S, saver, torch, R_logits_idx, ls0, T, dense_key="fa3dense"):
    dev = swapper.dev
    idx, sk, tgt, cur = info["idx"], info["kind"], info["tgt"], info["cur"]
    m = idx - 1
    lR = R_logits_idx.to(dev)
    pkR, lpR = FL.lstats(lR, tgt, torch)
    pin0, lp0 = FL.lstats(ls0, tgt, torch)
    kl0 = FL.kl(lpR, lp0)
    rows = []
    uR = FL.unpack(pkR.tolist(), "x")
    rows.append(dict(arm="R0", idx=idx, j=info["j"], kind=sk, top1=int(uR["x_top"][0]), restored=bool(uR["x_top"][0] == tgt), kl_R=0.0, kl_S0=kl0, frac_removed=1.0,
                     rank=uR["x_rank_tgt"], margin=uR["x_margin"], rm_ok=None, n_bad=0))
    u0 = FL.unpack(pin0.tolist(), "x")
    rows.append(dict(arm="S0", idx=idx, j=info["j"], kind=sk, top1=int(u0["x_top"][0]), restored=bool(u0["x_top"][0] == tgt), kl_R=kl0, kl_S0=kl0, frac_removed=0.0,
                     rank=u0["x_rank_tgt"], margin=u0["x_margin"], rm_ok=None, n_bad=0))
    for name, a in arms.items():
        undo, nbad = [], 0
        try:
            if a["kv"]:
                undo, nbad = swapper.apply_kv(a["kv"], m, with_pack=(sk != "refresh" and not a["dense"]), own=a["own"])
            if a["gdn"]:
                swapper.apply_gdn(a["gdn"], idx)
            pir.ensure_graph(G, S.graphs, dense_key if a["dense"] else info["keys"][sk])
            G.tok[0] = cur
            G.step()
            tok = int(G.tok[0])
            la = G.logits_out[0].detach().float().clone()
        finally:
            if undo:
                swapper.undo_kv(undo)
            saver.restore()
        pk, lp = FL.lstats(la, tgt, torch)
        u = FL.unpack(pk.tolist(), "x")
        klA = FL.kl(lpR, lp)
        rows.append(dict(arm=name, idx=idx, j=info["j"], kind=sk, top1=int(u["x_top"][0]), restored=bool(u["x_top"][0] == tgt), kl_R=klA, kl_S0=kl0,
                         frac_removed=((1.0 - klA / kl0) if kl0 > 0 else None), rank=u["x_rank_tgt"], margin=u["x_margin"], rm_ok=(nbad == 0), n_bad=nbad,
                         same_as_S0=bool(torch.equal(la, ls0)), tok_step=tok))
        del la, lp
    del lR, lpR, lp0
    return rows
