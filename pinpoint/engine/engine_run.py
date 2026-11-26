from __future__ import annotations

import time

import torch

CAP_D = 526336

STATE_T = ("kc", "vc", "cc", "Fv", "cnt", "logc", "cl", "nr", "cld")


def snapshot(G):
    t = [G.tok, G.pos] + list(G.lin.conv.values()) + list(G.lin.rec.values())
    for st in G.st.values():
        for name in STATE_T:
            x = getattr(st, name, None)
            if isinstance(x, torch.Tensor):
                t.append(x)
    return dict(t=[(x, x.clone()) for x in t], host=(list(G.n), list(G.nrem), list(G.nsink)),
                nr={l: int(st.nr[0]) for l, st in G.st.items()})


def restore(G, snap):
    for x, c in snap["t"]:
        x.copy_(c)
    G.n, G.nrem, G.nsink = (list(h) for h in snap["host"])


def set_mode(G, mode):
    for st in G.st.values():
        st.mode = mode


def decode(G, first, steps, eos=None, timed=False, keep_logits=False, forced=None):
    toks, times, logits = [first], [], []
    G.tok[0] = first
    if eos is not None and first in eos:
        return dict(tokens=toks, times=times, logits=logits, finish="stop")
    finish = "length"
    for i in range(steps - 1):
        if timed:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        G.step()
        if timed:
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        if keep_logits:
            logits.append(G.logits_out[0].to(torch.float32).clone())
        t = int(G.tok[0])
        if forced is not None and i + 1 < len(forced):
            G.tok[0] = forced[i + 1]
            t = forced[i + 1]
        toks.append(t)
        if eos is not None and t in eos:
            finish = "stop"
            break
    return dict(tokens=toks, times=times, logits=logits, finish=finish)


def ensure_graph(G, graphs, arm):
    if arm not in graphs:
        G.graph = None
        G._capture()
        graphs[arm] = (G.graph, G.logits_out)
    G.graph, G.logits_out = graphs[arm]


def pct(x, q):
    if not x:
        return None
    s = sorted(x)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]
