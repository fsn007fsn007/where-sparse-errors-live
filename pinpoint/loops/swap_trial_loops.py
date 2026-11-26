"""Swap trials and answer-level continuation after a swap."""
from __future__ import annotations

from pinpoint.decode import bulk_arms as DB
from pinpoint.loops import flip_loops as FL


class CorrSaver(DB.TSaver):

    def __init__(self, G, pir, DG):
        super().__init__(G, pir, DG)
        self.pc = [(st._pc_alpha.clone(), st._pc_u.clone(), st._pc_zu.clone()) for st in self.layers]

    def save(self):
        super().save()
        for b, st in zip(self.pc, self.layers):
            b[0].copy_(st._pc_alpha); b[1].copy_(st._pc_u); b[2].copy_(st._pc_zu)

    def restore(self):
        super().restore()
        for b, st in zip(self.pc, self.layers):
            st._pc_alpha.copy_(b[0]); st._pc_u.copy_(b[1]); st._pc_zu.copy_(b[2])


def first_div(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def _row(arm, idx, j, kind, u, tgt, kl_R, kl0, frac, extra=None):
    r = dict(arm=arm, idx=idx, j=j, kind=kind, top1=int(u["x_top"][0]), restored=bool(u["x_top"][0] == tgt), kl_R=kl_R, kl_S0=kl0, frac_removed=frac,
             rank=u["x_rank_tgt"], margin=u["x_margin"], lp_tgt=u["x_lp_tgt"], ptop=u["x_ptop"])
    if extra:
        r.update(extra)
    return r


def run_trials2(info, arms, swapper, G, pir, S, saver, torch, R_logits_idx, ls0, T, dense_key="fa3dense"):
    dev = swapper.dev
    idx, sk, tgt, cur = info["idx"], info["kind"], info["tgt"], info["cur"]
    m = idx - 1
    lR = R_logits_idx.to(dev)
    pkR, lpR = FL.lstats(lR, tgt, torch)
    pin0, lp0 = FL.lstats(ls0, tgt, torch)
    kl0 = FL.kl(lpR, lp0)
    rows = []
    uR = FL.unpack(pkR.tolist(), "x")
    rows.append(_row("R0", idx, info["j"], sk, uR, tgt, 0.0, kl0, 1.0, dict(rm_ok=None, n_bad=0)))
    u0 = FL.unpack(pin0.tolist(), "x")
    rows.append(_row("S0", idx, info["j"], sk, u0, tgt, kl0, kl0, 0.0, dict(rm_ok=None, n_bad=0)))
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
        rows.append(_row(name, idx, info["j"], sk, u, tgt, klA, kl0, ((1.0 - klA / kl0) if kl0 > 0 else None),
                         dict(rm_ok=(nbad == 0), n_bad=nbad, same_as_S0=bool(torch.equal(la, ls0)), tok_step=tok)))
        del la, lp
    del lR, lpR, lp0
    return rows


def cont_loop(S, spec, ctx, keys, pir, plan_step, sep, cap_n, forced, torch, f1, swap_fn=None):
    G = S.G
    tokens = list(ctx["toksA"])
    cur, j, last = ctx["sw"], 0, 0
    kinds, own_f1, agree = [], None, []
    while len(tokens) < cap_n and tokens[-1] not in S.eos:
        idx = len(tokens)
        sk, why = plan_step(spec, j, last, cur, len(tokens), sep)
        if sk == "refresh":
            last = j
        pir.ensure_graph(G, S.graphs, keys[sk])
        if idx == f1 and swap_fn is not None:
            swap_fn(idx)
        G.tok[0] = cur
        G.step()
        tok = int(G.tok[0])
        kinds.append(sk)
        if idx < f1:
            tgt = int(forced[idx])
            agree.append(bool(tok == tgt))
            nxt = tgt
        else:
            if idx == f1:
                own_f1 = tok
            nxt = tok
        tokens.append(nxt)
        cur = nxt
        j += 1
    return dict(tokens=tokens, kinds=kinds, own_tok_f1=own_f1, agree_before_f1=agree, n_free=max(0, len(tokens) - f1))
