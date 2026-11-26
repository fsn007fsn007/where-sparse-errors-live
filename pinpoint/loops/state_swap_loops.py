"""Swap loops on the corrected system, with positive and negative controls (self swap, random state change)."""
from __future__ import annotations

from pinpoint.loops import flip_loops as FL
from pinpoint.loops import swap_loops as SL
from pinpoint.loops import swap_trial_loops as RL

CONTROL_DENSE = "control_dense"
CONTROL_C4 = "control_c4"
C4_SCALE = 1e-5
C1_START = 32
C1_HORIZON = 128
INFO = {}


def ensure_c4_buffers(G, torch):
    for st in G.st.values():
        if getattr(st, "_c4_noise", None) is None:
            dev = st.Kd.device
            st._c4_noise = torch.zeros(st.Hq, st.dv, dtype=torch.float32, device=dev)
            st._c4_scale = torch.zeros((), dtype=torch.float32, device=dev)


def set_c4_scale(G, value):
    for st in G.st.values():
        st._c4_scale.fill_(float(value))


def make_refill(G, torch, seed):
    dev = next(iter(G.st.values())).Kd.device
    g = torch.Generator(device=dev)
    g.manual_seed(int(seed))

    def refill():
        for st in G.st.values():
            st._c4_noise.copy_(torch.randn(st._c4_noise.shape, generator=g, device=dev, dtype=torch.float32))
    return refill


def install(ch, torch, dense_mode="fa3dense"):
    if getattr(ch.BStateHybrid, "_control_on", False):
        return
    prev = ch.BStateHybrid.step

    def _dispatch(self, q, k, v):
        m = self.mode
        if m == CONTROL_DENSE:
            qn = (q[0].float() * self.scaling)[:, None, :]
            self._gq_qring.copy_(torch.cat([self._gq_qring[:, 1:], qn], 1))
            self.mode = dense_mode
            try:
                return prev(self, q, k, v)
            finally:
                self.mode = m
        if m == CONTROL_C4:
            self.mode = dense_mode
            try:
                o = prev(self, q, k, v)
            finally:
                self.mode = m
            INFO["c4_out_dtype"], INFO["c4_out_shape"] = str(o.dtype), list(o.shape)
            fac = 1.0 + self._c4_scale * self._c4_noise.reshape(-1)
            return (o.float().reshape(-1, fac.numel()) * fac).reshape(o.shape).to(o.dtype)
        return prev(self, q, k, v)

    ch.BStateHybrid.step = _dispatch
    ch.BStateHybrid._control_on = True


class RndLayers(list):
    seed = 0


def make_control_arms(kv_ids, gdn_ids, names, seeds=(1, 2)):
    out = SL.make_arms(kv_ids, gdn_ids, [n for n in names if not n.startswith("RANDOM")])
    for n in names:
        if n.startswith("RANDOM"):
            r = RndLayers(gdn_ids)
            r.seed = int(seeds[int(n[len("RANDOM"):]) - 1])
            out[n] = dict(kv=[], gdn=r, dense=False, own=False)
    return out


class ControlSwapper(SL.Swapper):

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rnd_log = []

    def apply_gdn(self, layers, idx):
        if isinstance(layers, RndLayers):
            return self.apply_rnd(layers, idx, layers.seed)
        return super().apply_gdn(layers, idx)

    def apply_rnd(self, layers, idx, seed):
        torch = self.torch
        s = self.R_state[idx]
        ratios, coss = [], []
        for n, l in enumerate(sorted(layers)):
            for t, (store, key) in enumerate(((self.G.lin.rec, "rec"), (self.G.lin.conv, "conv"))):
                cur = store[l]
                ref = s[key][l].to(self.dev)
                old = cur.detach().float().clone()
                d = ref.float() - old
                nd = d.norm()
                g = torch.Generator(device=self.dev)
                g.manual_seed(int(seed) * 1000003 + n * 2 + t)
                z = torch.randn(cur.shape, generator=g, device=self.dev, dtype=torch.float32)
                z = z * (nd / z.norm().clamp_min(1e-30))
                cur.copy_((old + z).to(cur.dtype))
                got = (cur.detach().float() - old).norm()
                ratios.append(float(got / nd.clamp_min(1e-30)) if float(nd) > 0 else 1.0)
                coss.append(abs(float((z * d).sum() / (z.norm() * nd).clamp_min(1e-30))))
        self.rnd_log.append(dict(seed=int(seed), idx=int(idx), ratio_min=min(ratios), ratio_max=max(ratios), abs_cos_max=max(coss), abs_cos_mean=sum(coss) / len(coss), n_tensors=len(ratios)))


def dense_loop(S, T, torch, flips=(), keep_lp=False, lp_ref=None, nmax=None, refill=None):
    G = S.G
    G.tok[0] = T[0]
    last = len(T) - 1 if nmax is None else min(len(T) - 1, int(nmax))
    flips = set(flips)
    lp_all, logits, state, rows = {}, {}, {}, []
    n_agree, first_miss = 0, None
    for idx in range(1, last + 1):
        if idx in flips:
            state[idx] = dict(rec={l: G.lin.rec[l].detach().cpu().clone() for l in G.lin.rec}, conv={l: G.lin.conv[l].detach().cpu().clone() for l in G.lin.conv})
        if refill is not None:
            refill()
        G.step()
        tok = int(G.tok[0])
        lg = G.logits_out[0].detach().float()
        if keep_lp or lp_ref is not None:
            lp = torch.log_softmax(lg, 0)
            if keep_lp:
                lp_all[idx] = lp.cpu()
            if lp_ref is not None:
                ref = lp_ref[idx].to(lp.device)
                rows.append(dict(idx=idx, kl=FL.kl(ref, lp), flip=bool(tok != T[idx]), tok=tok, tgt=int(T[idx]), lp_equal=bool(torch.equal(ref, lp))))
            del lp
        if idx in flips:
            logits[idx] = lg.cpu().clone()
        if tok == T[idx]:
            n_agree += 1
        elif first_miss is None:
            first_miss = idx
        G.tok[0] = T[idx]
    return dict(lp=lp_all, logits=logits, state=state, n_agree=n_agree, n_steps=last, first_miss=first_miss, rows=rows)


def dense_free(S, T0, max_new, refill=None):
    G = S.G
    G.tok[0] = int(T0)
    toks = [int(T0)]
    while len(toks) < max_new and toks[-1] not in S.eos:
        if refill is not None:
            refill()
        G.step()
        toks.append(int(G.tok[0]))
    return toks


def c1_kind(idx, k, sparse, first):
    if not sparse:
        return "dense"
    if idx == first:
        return "refresh"
    if first < idx <= first + k:
        return "pinned"
    return "dense"


def c1_last_idx(k, sparse, first):
    return first + k if (sparse and k >= 1) else first


def c1_loop(S, spec, ctx, keys, key_dense, pir, plan_step, sep, T, torch, k, sparse, lp_dense, first=C1_START - 1, horizon=C1_HORIZON, nmax=None):
    G = S.G
    tokens = list(ctx["toksA"])
    cur = ctx["sw"]
    idx = len(tokens)
    last_idx = c1_last_idx(k, sparse, first)
    stop = min(last_idx + horizon, len(T) - 1)
    if nmax is not None:
        stop = min(stop, int(nmax))
    lastr = 0
    rows = []
    while idx <= stop and tokens[-1] not in S.eos:
        kind = c1_kind(idx, k, sparse, first)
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
            rows.append(dict(idx=idx, kind=kind, why=why, kl=FL.kl(ref, lp), flip=bool(tok != tgt), tok=tok, tgt=tgt, lp_equal=bool(torch.equal(ref, lp)),
                             rel=idx - last_idx))
            del lp
        tokens.append(tgt)
        cur = tgt
        idx += 1
    return dict(rows=rows, last_idx=last_idx, stop=stop, k=k, sparse=sparse)
