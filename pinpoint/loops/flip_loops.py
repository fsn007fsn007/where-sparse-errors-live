"""Forced-decoding loops that record the steps where the sparse top token differs from the dense token."""
from __future__ import annotations

import time


def lstats(x, t, torch):
    x = x.detach().float().reshape(-1)
    lp = torch.log_softmax(x, 0)
    v, i = torch.topk(x, 5)
    ent = -(lp.exp() * lp).sum()
    rank = (x > x[int(t)]).sum() + 1
    pk = torch.cat([v, i.to(torch.float32), lp[i[0]][None], ent[None], rank.to(torch.float32)[None], lp[int(t)][None]])
    return pk, lp


def unpack(pk, pre):
    return {f"{pre}_top": [int(a) for a in pk[5:10]], f"{pre}_val": [round(float(a), 4) for a in pk[0:5]], f"{pre}_margin": float(pk[0] - pk[1]),
            f"{pre}_ptop": float(2.718281828459045 ** pk[10]), f"{pre}_ent": float(pk[11]), f"{pre}_rank_tgt": int(pk[12]), f"{pre}_lp_tgt": float(pk[13])}


def kl(lpa, lpb):
    return float((lpa.exp() * (lpa - lpb)).sum())


def dense_lse(st, qs, n, torch, chunk=32768):
    Hkv = st.Hkv
    G_ = qs.shape[0] // Hkv
    q = qs.view(Hkv, G_, qs.shape[-1]).float()
    acc = None
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        K = st.Kd[0, a:b].float()
        s = torch.einsum("kgd,ckd->kgc", q, K)
        c = torch.logsumexp(s, dim=-1)
        acc = c if acc is None else torch.logaddexp(acc, c)
    return acc.reshape(-1)


def make_cov_fn(G, attend_lse, torch, chunk=32768):
    ids = list(G.st)

    def cov():
        mean_, min_, p10_, max_ = [], [], [], []
        for lid in ids:
            st = G.st[lid]
            qs = st._gq_qring[:, -1, :].float()
            q = (qs / st.scaling).to(torch.bfloat16)[None]
            qd = q[0].float() * st.scaling
            _, l_p = attend_lse(st, q)
            n = int(st.cld[0])
            l_d = dense_lse(st, qd, n, torch, chunk)
            c = torch.exp(l_p - l_d)
            mean_.append(float(c.mean()))
            min_.append(float(c.min()))
            p10_.append(float(torch.quantile(c, 0.1)))
            max_.append(float(c.max()))
        return dict(cov_mean=[round(x, 5) for x in mean_], cov_min=[round(x, 5) for x in min_], cov_p10=[round(x, 5) for x in p10_], cov_max=[round(x, 5) for x in max_])
    return cov


def flip_loop(S, spec, ctx, keys, pir, DG, saver, plan_step, sep, cap_n, mode, torch, forced=None, ref_logits=None, cov_fn=None, use_events=True,
              dense_key="fa3dense"):
    if mode not in ("forced", "oracle", "timing"):
        raise ValueError(mode)
    if mode in ("forced", "timing") and forced is None:
        raise ValueError("forced tokens needed")
    G = S.G
    dev = G.tok.device
    dense = mode in ("forced", "oracle")
    tokens = list(ctx["toksA"])
    cur, j, last = ctx["sw"], 0, 0
    force_refresh = False
    rows, step_ms, step_wall, kinds, reasons = [], [], [], [], []
    n_over = 0
    tot = dict(save_ms=0.0, restore_ms=0.0, dense_ms=0.0, dense_wall_ms=0.0)
    while len(tokens) < cap_n and tokens[-1] not in S.eos:
        idx = len(tokens)
        if forced is not None and idx >= len(forced):
            break
        tgt = int(forced[idx]) if forced is not None else None
        sk, why = plan_step(spec, j, last, cur, len(tokens), sep)
        if force_refresh and sk != "refresh":
            sk, why = "refresh", "oracle_reselect"
        force_refresh = False
        if sk == "refresh":
            last = j
        row = dict(phase="sparse", j=j, idx=idx, kind=sk, reason=why, age=j - last, tok_in=int(cur), tgt=tgt)
        ld = None
        tok_d = None
        if dense:
            w0 = time.perf_counter()
            if use_events:
                torch.cuda.synchronize()
            saver.save()
            if use_events:
                torch.cuda.synchronize()
            save_ms = (time.perf_counter() - w0) * 1e3
            pir.ensure_graph(G, S.graphs, dense_key)
            G.tok[0] = cur
            tok_d, ev_d, wall_d = DG.timed_step(G, torch, use_events)
            ld = G.logits_out[0].detach().float().clone()
            w0 = time.perf_counter()
            saver.restore()
            if use_events:
                torch.cuda.synchronize()
            restore_ms = (time.perf_counter() - w0) * 1e3
            row.update(save_ms=save_ms, restore_ms=restore_ms, ev_dense_ms=ev_d, wall_dense_ms=wall_d)
            tot["save_ms"] += save_ms; tot["restore_ms"] += restore_ms; tot["dense_ms"] += ev_d; tot["dense_wall_ms"] += wall_d
        pir.ensure_graph(G, S.graphs, keys[sk])
        G.tok[0] = cur
        tok_s, ev_s, wall_s = DG.timed_step(G, torch, use_events)
        row.update(ev_sparse_ms=ev_s, wall_sparse_ms=wall_s, tok_sparse=int(tok_s))
        if dense:
            ls = G.logits_out[0].detach().float().clone()
            tref = tgt if tgt is not None else int(tok_s)
            pin_s, lps = lstats(ls, tref, torch)
            row.update(unpack(pin_s.tolist(), "sp"))
            pin_c, lpc = lstats(ld, tref, torch)
            row.update(unpack(pin_c.tolist(), "dc"))
            row["tok_dense_cache"] = int(tok_d)
            row["kl_dc_sp"] = kl(lpc, lps)
            if mode == "forced":
                row["flip_tgt"] = bool(row["sp_top"][0] != tgt)
                row["flip_dc"] = bool(row["sp_top"][0] != row["dc_top"][0])
                if ref_logits is not None and idx - 1 < len(ref_logits):
                    lo = ref_logits[idx - 1].to(dev)
                    pin_o, lpo = lstats(lo, tgt, torch)
                    row.update(unpack(pin_o.tolist(), "do"))
                    row["kl_do_sp"] = kl(lpo, lps)
                    row["kl_do_dc"] = kl(lpo, lpc)
                    row["flip_do"] = bool(row["sp_top"][0] != row["do_top"][0])
                    del lo, lpo
                if cov_fn is not None:
                    row.update(cov_fn())
            else:
                over = bool(int(tok_s) != int(tok_d))
                row["override"] = over
                if over:
                    n_over += 1
                    force_refresh = True
            del ls, ld, lps, lpc
        nxt = int(tok_d) if mode == "oracle" else tgt
        row["tok_out"] = nxt
        tokens.append(nxt)
        step_ms.append(ev_s)
        step_wall.append(wall_s)
        kinds.append(sk)
        reasons.append(why)
        rows.append(row)
        cur = nxt
        j += 1
    return dict(tokens=tokens, rows=rows, step_ms=step_ms, step_wall=step_wall, kinds=kinds, reasons=reasons, n_override=n_over, totals=tot)


def warm_rows(d1_logits, T, ref_logits, torch, dev):
    rows = []
    for m, lg in enumerate(d1_logits):
        if m + 1 >= len(T):
            break
        tgt = int(T[m + 1])
        pin_w, lpw = lstats(lg.to(dev), tgt, torch)
        row = dict(phase="warm", idx=m + 1, j=-1, tgt=tgt)
        row.update(unpack(pin_w.tolist(), "sp"))
        row["flip_tgt"] = bool(row["sp_top"][0] != tgt)
        if ref_logits is not None and m < len(ref_logits):
            pin_o, lpo = lstats(ref_logits[m].to(dev), tgt, torch)
            row.update(unpack(pin_o.tolist(), "do"))
            row["kl_do_sp"] = kl(lpo, lpw)
            row["flip_do"] = bool(row["sp_top"][0] != row["do_top"][0])
        rows.append(row)
    return rows
