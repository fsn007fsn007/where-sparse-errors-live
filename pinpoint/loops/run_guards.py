"""Run guards and logit summaries shared by the runners."""
from __future__ import annotations

import time


class StateSaver:

    def __init__(self, G, pir, torch):
        self.G, self.pir, self.torch = G, pir, torch
        snap = pir.snapshot(G)
        self.xs = [x for x, _ in snap["t"]]
        self.bufs = [c for _, c in snap["t"]]
        self.nr0 = dict(snap["nr"])
        self.host = (list(G.n), list(G.nrem), list(G.nsink))
        self.n_saves = 0
        try:
            self._foreach = torch._foreach_copy_
            self._foreach(self.bufs, self.xs)
        except Exception:
            self._foreach = None

    def save(self, G=None):
        G = G or self.G
        if self._foreach is not None:
            self._foreach(self.bufs, self.xs)
        else:
            for x, b in zip(self.xs, self.bufs):
                b.copy_(x)
        self.host = (list(G.n), list(G.nrem), list(G.nsink))
        self.n_saves += 1

    def restore(self, G=None):
        G = G or self.G
        self.pir.restore(G, dict(t=list(zip(self.xs, self.bufs)), host=self.host, nr=self.nr0))

    def nr_unchanged(self):
        return all(int(st.nr[0]) == self.nr0[l] for l, st in self.G.st.items())


def timed_step(G, torch, use_events):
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
        tok = int(G.tok[0])
        return tok, float(e0.elapsed_time(e1)), (w1 - w0) * 1e3
    w0 = time.perf_counter()
    G.step()
    w1 = time.perf_counter()
    tok = int(G.tok[0])
    return tok, (w1 - w0) * 1e3, (w1 - w0) * 1e3


def logit_summary(logits, eos_ids, torch, k=5):
    x = logits.detach().float().reshape(-1)
    lse = torch.logsumexp(x, 0)
    v, i = torch.topk(x, k)
    p_eos = float(sum(torch.exp(x[e] - lse) for e in sorted(eos_ids))) if eos_ids else 0.0
    return dict(top_ids=[int(a) for a in i.tolist()], top_logits=[float(a) for a in v.tolist()],
                top_probs=[float(torch.exp(a - lse)) for a in v], p_eos=p_eos, argmax=int(i[0]))


def sparse_loop(S, spec, ctx, keys, cap_n, plan_step, ensure_graph, torch, use_events, pir=None, guard_ids=None, dump_cb=None,
                max_dumps=3, post_kind_hook=None):
    G = S.G
    tokens = list(ctx["toksA"])
    step_ms, step_wall, kinds, reasons, rows = [], [], [], [], []
    refresh_steps = []
    cur, j, last = ctx["sw"], 0, 0
    force_refresh = False
    saver = post = None
    guard_events, trig_idx = [], 0
    save_ms_total = recheck_ms_total = restore_ms_total = 0.0
    if guard_ids:
        saver = StateSaver(G, pir, torch)
    while len(tokens) < cap_n and tokens[-1] not in S.eos:
        sk, why = plan_step(spec, j, last, cur, len(tokens))
        if force_refresh and sk != "refresh":
            sk, why = "refresh", "guard_reselect"
        force_refresh = False
        if sk == "refresh":
            last = j
        ensure_graph(G, S.graphs, keys[sk])
        G.tok[0] = cur
        save_ms = 0.0
        if guard_ids:
            w0 = time.perf_counter()
            if use_events:
                torch.cuda.synchronize()
            saver.save(G)
            if use_events:
                torch.cuda.synchronize()
            save_ms = (time.perf_counter() - w0) * 1e3
            save_ms_total += save_ms
        tok, ev, wall = timed_step(G, torch, use_events)
        row = dict(j=j, kind=sk, reason=why, tok_in=int(cur), tok_sparse=tok, ev_ms=ev, wall_ms=wall, save_ms=save_ms, guard_ms=0.0,
                   n_tokens_before=len(tokens), age_before=j - last if sk != "refresh" else 0)
        new_tok = tok
        guard_ms = 0.0
        if guard_ids and tok in guard_ids:
            ev_rec = dict(step=j, ans_index=len(tokens), kind=sk, reason=why, age=j - last, sparse_tok=tok)
            sp_logits = G.logits_out[0].detach().float().clone()
            ev_rec["sparse"] = logit_summary(sp_logits, S.eos, torch)
            if dump_cb is not None and trig_idx < max_dumps:
                ev_rec["dump"] = dump_cb(j, trig_idx)
            w0 = time.perf_counter()
            if post is None:
                post = StateSaver(G, pir, torch)
            post.save(G)
            n_post = int(next(iter(G.st.values())).cld[0])
            slot = n_post - 1
            kv = [(st.Kd[:, slot].clone(), st.Vd[:, slot].clone()) for st in G.st.values()]
            saver.restore(G)
            ev_rec["nr_unchanged"] = saver.nr_unchanged()
            restore_ms = (time.perf_counter() - w0) * 1e3
            ensure_graph(G, S.graphs, "fa3dense")
            tok_d, ev_d, wall_d = timed_step(G, torch, use_events)
            dn_logits = G.logits_out[0].detach().float().clone()
            ev_rec["dense"] = logit_summary(dn_logits, S.eos, torch)
            ev_rec["dense_tok"] = tok_d
            ev_rec["dense_ev_ms"] = ev_d
            ev_rec["dense_wall_ms"] = wall_d
            w0 = time.perf_counter()
            if tok_d == tok:
                ev_rec["accepted"], ev_rec["overridden"] = True, False
                post.restore(G)
                for st, (k, v) in zip(G.st.values(), kv):
                    st.Kd[:, slot] = k
                    st.Vd[:, slot] = v
                new_tok = tok
            else:
                ev_rec["accepted"], ev_rec["overridden"] = False, True
                new_tok = tok_d
                force_refresh = True
            restore_ms += (time.perf_counter() - w0) * 1e3
            guard_ms = ev_d + restore_ms
            ev_rec["guard_ms"] = guard_ms
            ev_rec["restore_ms"] = restore_ms
            recheck_ms_total += ev_d
            restore_ms_total += restore_ms
            guard_events.append(ev_rec)
            trig_idx += 1
            row["guard_ms"] = guard_ms
            row["tok_dense"] = tok_d
            row["accepted"] = ev_rec["accepted"]
        row["tok_out"] = int(new_tok)
        if sk == "refresh":
            refresh_steps.append(j)
        tokens.append(int(new_tok))
        step_ms.append(ev + guard_ms)
        step_wall.append(wall + guard_ms)
        kinds.append(sk)
        reasons.append(why)
        rows.append(row)
        cur = int(new_tok)
        j += 1
    n_saves = saver.n_saves if saver else 0
    del saver, post
    guard = dict(enabled=bool(guard_ids), n_triggers=len(guard_events), n_overrides=sum(1 for e in guard_events if e["overridden"]),
                 n_accepted=sum(1 for e in guard_events if e["accepted"]), events=guard_events, saver_ms_total=save_ms_total,
                 n_saves=n_saves, recheck_ms_total=recheck_ms_total, restore_ms_total=restore_ms_total)
    return dict(tokens=tokens, step_ms=step_ms, step_wall_ms=step_wall, kinds=kinds, reasons=reasons, rows=rows, guard=guard)


def find_item_positions(ids, items, digit_ids, cap=32):
    import numpy as np
    ids = np.asarray(ids)
    dset = np.isin(ids, np.array(sorted(set(digit_ids.values()))))
    out = {}
    for it in items:
        n = len(it)
        if n == 0 or ids.shape[0] < n + 2:
            out[it] = []
            continue
        m = np.ones(ids.shape[0] - n + 1, dtype=bool)
        for i, ch in enumerate(it):
            m &= ids[i:ids.shape[0] - n + 1 + i] == digit_ids[ch]
        pos = np.nonzero(m)[0]
        good = []
        for p in pos.tolist():
            before = bool(dset[p - 1]) if p > 0 else False
            after = bool(dset[p + n]) if p + n < ids.shape[0] else False
            if not before and not after:
                good.append(p)
        out[it] = good[:cap]
    return out
