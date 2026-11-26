from __future__ import annotations

import copy
import inspect
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

BLOCK = 128
KEEP_FRAC = 12288.0 / 524288.0
MIN_TOP_BLOCKS = 2
INJ = 32
WIN = 512
NSTEPS = INJ + WIN
K_WIN = 16
T_END = INJ + K_WIN - 1
DELAYS = (1, 16, 64)
HORIZON = 64
M_SPARSE = 16
FD_LAST = NSTEPS - 1 - HORIZON
SNAPS = (0, 1, 16, 64)
FLOOR_SCALE = 1e-5
BIG = 10 ** 9
_MEMLOG = bool(os.environ.get("SWAP_MEMLOG"))


class _State:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step = -1
        self.sparse_idx = None
        self.floor = None
        self.gen = None
        self.active = False
        self.rec_on = False
        self.rec = {}
        self.rec_i = 0
        self.lin_layers = []


S = _State()


def sparse_decode(q, k, v, scaling):
    b, H, _, D = q.shape
    Hkv, T = k.shape[1], k.shape[2]
    G = H // Hkv
    qg = q.reshape(b, Hkv, G, D).float()
    sc = torch.matmul(qg, k.float().transpose(-1, -2)) * scaling
    nb = (T + BLOCK - 1) // BLOCK
    pad = nb * BLOCK - T
    scp = F.pad(sc, (0, pad), value=float("-inf")) if pad else sc
    bs = scp.reshape(b, Hkv, G, nb, BLOCK).amax(-1)
    n_top = min(nb, max(MIN_TOP_BLOCKS, int(round(KEEP_FRAC * nb))))
    top = bs.topk(n_top, dim=-1).indices
    bk = torch.zeros_like(bs, dtype=torch.bool).scatter_(-1, top, True)
    keep = bk.repeat_interleave(BLOCK, dim=-1)[..., :T]
    pos = torch.arange(T, device=q.device)
    keep = keep | (pos < BLOCK) | (pos >= T - BLOCK)
    sc = sc.masked_fill(~keep, float("-inf"))
    p = torch.softmax(sc, dim=-1)
    out = torch.matmul(p, v.float())
    return out.reshape(b, 1, H, D)


def kept_fraction(T):
    nb = (T + BLOCK - 1) // BLOCK
    n_top = min(nb, max(MIN_TOP_BLOCKS, int(round(KEEP_FRAC * nb))))
    return min(1.0, (n_top + 2) * BLOCK / T)


_ORIG_SDPA = None


def _make_attention_fn(orig):
    def swap_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        out, w = orig(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
        if S.active and S.sparse_idx is not None and query.shape[2] == 1:
            idx = S.sparse_idx
            sp = sparse_decode(query[idx], key[idx], value[idx], scaling).to(out.dtype)
            out = out.clone()
            out[idx] = sp
        return out, w
    return swap_attention


def install_attention():
    global _ORIG_SDPA
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    if _ORIG_SDPA is None:
        _ORIG_SDPA = sdpa_attention_forward
    AttentionInterface.register("sdpa", _make_attention_fn(_ORIG_SDPA))


def stochastic_round_bf16(y, rand_v):
    yi = y.contiguous().view(torch.int32)
    return ((yi + rand_v) & -65536).view(torch.float32)


def _attn_hook_factory(layer_idx):
    def hook(mod, args, kwargs, out):
        if not S.active:
            return None
        o = out[0]
        if o.shape[1] != 1:
            return None
        if S.step >= INJ and S.floor is not None:
            of = o.float()
            g = S.gen
            nz = torch.randn(of.shape, generator=g, device=of.device, dtype=torch.float32)
            rand_v = torch.randint(0, 65536, of.shape, generator=g, device=of.device, dtype=torch.int32)
            y = stochastic_round_bf16(of * (1.0 + FLOOR_SCALE * nz), rand_v).to(o.dtype)
            new = torch.where(S.floor.view(-1, 1, 1), y, o)
            return (new,) + tuple(out[1:])
        return None
    return hook


def _l2(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def install_recorders(kind):
    if kind == "hybrid":
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M
        if getattr(M, "_swap_wrapped", False):
            return
        orig = M.torch_recurrent_gated_delta_rule

        def wrap(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kw):
            if S.rec_on and key.shape[1] == 1 and S.rec_i < len(S.lin_layers):
                li = S.lin_layers[S.rec_i]
                S.rec_i += 1
                nk, nv = key.shape[2], value.shape[2]
                k0 = key[0, 0].float(); q0 = query[0, 0].float()
                if nk != nv:
                    k0 = k0.repeat_interleave(nv // nk, 0); q0 = q0.repeat_interleave(nv // nk, 0)
                if use_qk_l2norm_in_kernel:
                    k0 = _l2(k0); q0 = _l2(q0)
                q0 = q0 / (q0.shape[-1] ** 0.5)
                S.rec[li] = dict(k=k0.detach(), q=q0.detach(), logg=g[0, 0].float().detach(), beta=beta[0, 0].float().detach())
            return orig(query, key, value, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
        M.torch_recurrent_gated_delta_rule = wrap
        M._swap_wrapped = True
    elif kind == "nemo":
        from transformers.models.nemotron_h import modeling_nemotron_h as M
        if getattr(M, "_swap_wrapped", False):
            return
        orig = M.mamba2_selective_state_update

        def wrap(state, hidden_states, dt, A, B, C, D=None, dt_bias=None, dt_softplus=False, z=None, **kw):
            if S.rec_on and S.rec_i < len(S.lin_layers):
                li = S.lin_layers[S.rec_i]
                S.rec_i += 1
                dtv = dt[0, :, 0].float()
                if dt_bias is not None:
                    dtv = dtv + dt_bias[:, 0].float()
                if dt_softplus:
                    dtv = F.softplus(dtv)
                logg = dtv * A[:, 0, 0].float()
                H = logg.shape[0]
                Cg = C[0].float()
                Cv = Cg.repeat_interleave(H // Cg.shape[0], 0)
                S.rec[li] = dict(q=Cv.detach(), logg=logg.detach())
            return orig(state, hidden_states, dt, A, B, C, D=D, dt_bias=dt_bias, dt_softplus=dt_softplus, z=z, **kw)
        M.mamba2_selective_state_update = wrap
        M._swap_wrapped = True


def apply_J(Dh, rec, kind):
    if kind == "hybrid":
        k = rec["k"]; beta = rec["beta"]; g = rec["logg"].exp()
        kTD = torch.einsum("hk,hkv->hv", k, Dh)
        return g[:, None, None] * (Dh - beta[:, None, None] * k[:, :, None] * kTD[:, None, :])
    return rec["logg"].exp()[:, None, None] * Dh


def readout_out(dS, q, kind):
    if kind == "hybrid":
        return torch.einsum("hkv,hk->hv", dS, q)
    return torch.einsum("hdn,hn->hd", dS, q)


def contracted_dim(dS, kind):
    return dS.shape[1] if kind == "hybrid" else dS.shape[2]


class Model:

    def __init__(self, hf_model, tokenizer, kind):
        self.m = hf_model
        self.tok = tokenizer
        self.kind = kind
        self.tm = hf_model.model
        self.lm_head = hf_model.lm_head
        cfg = hf_model.config.get_text_config()
        self.cfg = cfg
        n = cfg.num_hidden_layers if kind != "nemo" else len(cfg.layer_types)
        lt = getattr(cfg, "layer_types", None) or ["full_attention"] * n
        self.layer_types = list(lt)
        self.full_layers = [i for i, t in enumerate(self.layer_types) if t == "full_attention"]
        self.lin_layers = [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]
        self.device = next(hf_model.parameters()).device
        eos = set()
        for src in (cfg, hf_model.config, getattr(hf_model, "generation_config", None)):
            e = getattr(src, "eos_token_id", None) if src is not None else None
            if e is None:
                continue
            for x in (e if isinstance(e, (list, tuple)) else [e]):
                eos.add(int(x))
        if tokenizer is not None:
            for t in ("<|endoftext|>", "<|im_end|>", "</s>"):
                try:
                    i = tokenizer.convert_tokens_to_ids(t)
                    if i is not None and i >= 0 and i != tokenizer.unk_token_id:
                        eos.add(int(i))
                except Exception:
                    pass
            if tokenizer.eos_token_id is not None:
                eos.add(int(tokenizer.eos_token_id))
        self.eos_ids = sorted(eos)
        self._cache_kw = "cache" if "cache" in inspect.signature(self.tm.forward).parameters else "past_key_values"
        self.hooks = []
        for i in self.full_layers:
            lay = self.tm.layers[i]
            attn = getattr(lay, "self_attn", None) or lay.mixer
            self.hooks.append(attn.register_forward_hook(_attn_hook_factory(i), with_kwargs=True))
        S.lin_layers = list(self.lin_layers)

    def new_cache(self):
        from transformers import DynamicCache
        return DynamicCache(config=self.m.config)

    def forward(self, ids, pos, cache):
        o = self.tm(input_ids=ids, position_ids=pos, use_cache=True, **{self._cache_kw: cache})
        return o.last_hidden_state

    def logits(self, h):
        return self.lm_head(h).float()

    def ban_eos(self, lg):
        lg = lg.clone()
        lg[..., self.eos_ids] = float("-inf")
        return lg


def _is_lin(layer):
    return hasattr(layer, "recurrent_states") and layer.recurrent_states.get(0) is not None


def _has_kv(layer):
    k = getattr(layer, "keys", None)
    return k is not None and getattr(k, "numel", lambda: 0)() > 0


def expand_cache(cache, B):
    for layer in cache.layers:
        if _has_kv(layer):
            layer.keys = layer.keys.expand(B, -1, -1, -1).contiguous()
            layer.values = layer.values.expand(B, -1, -1, -1).contiguous()
        if hasattr(layer, "recurrent_states"):
            for i, t in list(layer.recurrent_states.items()):
                if t is not None:
                    layer.recurrent_states[i] = t.expand(B, *t.shape[1:]).contiguous()
            for i, t in list(layer.conv_states.items()):
                if t is not None:
                    layer.conv_states[i] = t.expand(B, *t.shape[1:]).contiguous()
    return cache


def restore(cache, model, row, src, R, K, rand_v, P, s, gen):
    lo, hi = P + INJ, P + s
    if R is not None:
        layers = model.lin_layers if R == "all" else list(R)
        for li in layers:
            layer = cache.layers[li]
            for tdict in (layer.recurrent_states, layer.conv_states):
                t = tdict[0]
                if t is None:
                    continue
                diff_norm = (t[row].float() - t[src].float()).norm()
                t[row].copy_(t[src])
                if rand_v:
                    z = torch.randn(t[row].shape, generator=gen, device=t.device, dtype=torch.float32)
                    z = z * (diff_norm / z.norm().clamp_min(1e-30))
                    t[row].copy_((t[src].float() + z).to(t.dtype))
    if K:
        for li in model.full_layers:
            layer = cache.layers[li]
            layer.keys[row, :, lo:hi, :].copy_(layer.keys[src, :, lo:hi, :])
            layer.values[row, :, lo:hi, :].copy_(layer.values[src, :, lo:hi, :])


def lin_groups(model, n_random=3, seed=1234):
    L, n = model.lin_layers, len(model.full_layers)
    groups = []
    for i in range(0, len(L) - n + 1, n):
        groups.append((f"c{i // n}", tuple(L[i:i + n])))
    rs = np.random.RandomState(seed)
    for j in range(n_random):
        groups.append((f"r{j}", tuple(sorted(int(x) for x in rs.choice(L, n, replace=False)))))
    return groups


def _P_arm(name, k=K_WIN, ev=None, extra_win=None, **kw):
    win = [(INJ, INJ + k)] + (extra_win or [])
    a = dict(name=name, win=win, ev=ev or [])
    a.update(kw)
    return a


def make_plan(model, chunk):
    base = [dict(name="clean", win=[], ev=[]), dict(name="control", win=[], ev=[]), dict(name="floor", win=[], ev=[], floor=True)]
    hyb = model.kind in ("hybrid", "nemo")
    arms = list(base)
    if chunk == "main":
        for k in (1, 16, 64):
            arms.append(_P_arm(f"P2_k{k}", k=k))
        for d in DELAYS:
            ss = T_END + d + 1
            tag = f"F{d}"
            sp = [(ss, ss + M_SPARSE)]
            cells = [("RC_d", dict(R="all", K=False), []), ("KC_d", dict(R=None, K=True), []),
                     ("PINPOINT_s", None, sp), ("RC_s", dict(R="all", K=False), sp), ("KC_s", dict(R=None, K=True), sp), ("CC_s", dict(R="all", K=True), sp),
                     ("D", dict(R="all", K=True), []), ("RANDOM", dict(R="all", K=True, rand_v=True), [])]
            for nm, ev, ex in cells:
                if not hyb and ev is not None and ev.get("R"):
                    continue
                evl = [] if ev is None else [dict(step=ss, src="clean", R=ev.get("R"), K=ev.get("K", False), rand_v=ev.get("rand_v", False))]
                arms.append(_P_arm(f"{tag}_{nm}", ev=evl, extra_win=ex))
            if hyb:
                arms.append(dict(name=f"{tag}_TR_Ronly", win=[], ev=[dict(step=ss, src="P2_k16", R="all", K=False, rand_v=False)]))
                arms.append(dict(name=f"{tag}_TR_Konly", win=[], ev=[dict(step=ss, src="P2_k16", R=None, K=True, rand_v=False)]))
            else:
                arms.append(dict(name=f"{tag}_TR_Konly", win=[], ev=[dict(step=ss, src="P2_k16", R=None, K=True, rand_v=False)]))
    elif chunk == "fd":
        def fd(name, track, R, K, m, rand_v=False, src="clean"):
            return dict(name=name, win=[], ev=[], fd=dict(track=track, R=R, K=K, m=m, rand_v=rand_v, src=src))
        arms.append(fd("FD_PINPOINT_d", "P", None, False, 0))
        arms.append(fd("FD_RC_d", "P", "all", False, 0)); arms.append(fd("FD_KC_d", "P", None, True, 0))
        arms.append(fd("FD_PINPOINT_s", "P", None, False, M_SPARSE)); arms.append(fd("FD_RC_s", "P", "all", False, M_SPARSE))
        arms.append(fd("FD_KC_s", "P", None, True, M_SPARSE)); arms.append(fd("FD_CC_s", "P", "all", True, M_SPARSE))
        arms.append(fd("FD_D", "P", "all", True, 0)); arms.append(fd("FD_RANDOM", "P", "all", True, 0, rand_v=True))
        arms.append(fd("FD_TR_Ronly", "C", "all", False, 0, src="FD_PINPOINT_d")); arms.append(fd("FD_TR_Konly", "C", None, True, 0, src="FD_PINPOINT_d"))
        if hyb:
            for gn, g in lin_groups(model):
                arms.append(_P_arm(f"G16_{gn}", ev=[dict(step=T_END + 16 + 1, src="clean", R=g, K=False, rand_v=False)]))
            for gn, g in lin_groups(model):
                arms.append(fd(f"FDG_{gn}", "P", g, False, 0))
    else:
        raise ValueError(chunk)
    return arms


def static_sparse(arms, device):
    by = {}
    for i, a in enumerate(arms):
        for (x, y) in a.get("win", []):
            for s in range(x, min(y, NSTEPS)):
                by.setdefault(s, []).append(i)
    return {s: torch.tensor(sorted(set(v)), dtype=torch.long, device=device) for s, v in by.items()}


@torch.no_grad()
def prefill(model, ids_list):
    dev = model.device
    ids = torch.tensor([ids_list], dtype=torch.long, device=dev)
    P = ids.shape[1]
    cache = model.new_cache()
    S.active = False
    pos = torch.arange(P, device=dev).view(1, -1)
    h = model.forward(ids, pos, cache)
    lg = model.logits(h[:, -1])
    return cache, lg, P


@torch.no_grad()
def greedy(model, cache, lg0, P, n):
    dev = model.device
    S.active = False
    toks, nat = [], None
    lg = lg0
    for s in range(n):
        if nat is None and int(lg[0].argmax()) in model.eos_ids:
            nat = s
        t = model.ban_eos(lg)[0].argmax()
        toks.append(int(t))
        if s == n - 1:
            break
        h = model.forward(t.view(1, 1), torch.full((1, 1), P + s, dtype=torch.long, device=dev), cache)
        lg = model.logits(h[:, 0])
    return toks, nat


def _lin_states(cache, model):
    return {li: cache.layers[li].recurrent_states[0] for li in model.lin_layers}


@torch.no_grad()
def snapshot(model, states, rp, rf, Dh, cum, kind, gen):
    out = {k: [] for k in ("dnorm", "hnorm", "rnorm", "snorm", "fnorm", "al_real", "al_rand", "srank", "top4", "cum_logg", "pred_out", "real_out", "rand_out")}
    for li in model.lin_layers:
        st = states[li].float()
        S0, SP, SF = st[0], st[rp], st[rf]
        dS = SP - S0
        dn = dS.flatten(1).norm(dim=1)
        hn = Dh[li].flatten(1).norm(dim=1)
        rn = (dS - Dh[li]).flatten(1).norm(dim=1)
        sn = S0.flatten(1).norm(dim=1)
        fn = (SF - S0).flatten(1).norm(dim=1)
        rec = S.rec.get(li)
        if rec is not None:
            q = rec["q"]
            ro = readout_out(dS, q, kind).flatten(1).norm(dim=1)
            R = torch.randn(dS.shape, generator=gen, device=dS.device, dtype=torch.float32)
            R = R * (dn / R.flatten(1).norm(dim=1).clamp_min(1e-30)).view(-1, 1, 1)
            rr = readout_out(R, q, kind).flatten(1).norm(dim=1)
            qn = q.norm(dim=1).clamp_min(1e-30)
            al_real = ro / (dn.clamp_min(1e-30) * qn); al_rand = rr / (dn.clamp_min(1e-30) * qn)
            pred = readout_out(Dh[li], q, kind).flatten(1).norm(dim=1)
        else:
            z = torch.full_like(dn, float("nan"))
            al_real = al_rand = ro = rr = pred = z
        sv = torch.linalg.svdvals(dS)
        e2 = (sv ** 2).sum(-1).clamp_min(1e-30)
        out["dnorm"].append(dn); out["hnorm"].append(hn); out["rnorm"].append(rn); out["snorm"].append(sn); out["fnorm"].append(fn)
        out["al_real"].append(al_real); out["al_rand"].append(al_rand)
        out["srank"].append(e2 / (sv[..., 0] ** 2).clamp_min(1e-30)); out["top4"].append((sv[..., :4] ** 2).sum(-1) / e2)
        out["cum_logg"].append(cum[li]); out["pred_out"].append(pred); out["real_out"].append(ro); out["rand_out"].append(rr)
    return {k: torch.stack(v).cpu().numpy().astype(np.float32) for k, v in out.items()}


@torch.no_grad()
def run_chunk(model, template, P, tokens, arms, seed, track_state=False):
    dev = model.device
    B = len(arms)
    names = [a["name"] for a in arms]
    ix = {n: i for i, n in enumerate(names)}
    assert names[0] == "clean"
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    cache = copy.deepcopy(template)
    expand_cache(cache, B)
    S.reset(); S.lin_layers = list(model.lin_layers)
    S.floor = torch.tensor([bool(a.get("floor", False)) for a in arms], dtype=torch.bool, device=dev)
    g = torch.Generator(device=dev); g.manual_seed(int(seed) & 0x7FFFFFFF); S.gen = g
    gsw = torch.Generator(device=dev); gsw.manual_seed((int(seed) + 7) & 0x7FFFFFFF)
    gsn = torch.Generator(device=dev); gsn.manual_seed((int(seed) + 11) & 0x7FFFFFFF)
    sp_static = static_sparse(arms, dev)
    ev_by = {}
    for i, a in enumerate(arms):
        for e in a.get("ev", []):
            ev_by.setdefault(e["step"], []).append((i, e))
    fd_rows = [i for i, a in enumerate(arms) if a.get("fd")]
    fd_q = ix.get("FD_PINPOINT_d")
    fd_trig = None
    fd_dyn = {}
    tok_t = torch.tensor(tokens, dtype=torch.long, device=dev)
    e = torch.zeros(B, NSTEPS, device=dev); kl = torch.zeros(B, NSTEPS, device=dev)
    flip = torch.zeros(B, NSTEPS, dtype=torch.bool, device=dev); lp_exact = torch.zeros(B, NSTEPS, device=dev)
    clean_next_ok = torch.zeros(NSTEPS, dtype=torch.bool, device=dev)
    rp, rf = ix.get("P2_k16"), ix.get("floor")
    track = track_state and rp is not None
    Dh, cum, snaps = {}, {}, {}
    S.active = True
    t0 = time.time()
    for s in range(NSTEPS):
        S.step = s
        for (i, ev) in ev_by.get(s, []):
            src = 0 if ev["src"] == "clean" else ix[ev["src"]]
            restore(cache, model, i, src, ev["R"], ev["K"], ev["rand_v"], P, s, gsw)
        if fd_trig is not None and s == fd_trig + 1:
            for i in fd_rows:
                f = arms[i]["fd"]
                src = 0 if f["src"] == "clean" else ix[f["src"]]
                if f["R"] is not None or f["K"]:
                    restore(cache, model, i, src, f["R"], f["K"], f["rand_v"], P, s, gsw)
                if f["m"] > 0:
                    fd_dyn[i] = (s, s + f["m"])
        rows = list(sp_static[s].tolist()) if s in sp_static else []
        if fd_rows:
            if fd_trig is None:
                if s >= INJ:
                    rows += [i for i in fd_rows if arms[i]["fd"]["track"] == "P"]
            else:
                rows += [i for i, (a_, b_) in fd_dyn.items() if a_ <= s < b_]
        S.sparse_idx = torch.tensor(sorted(set(rows)), dtype=torch.long, device=dev) if rows else None
        S.rec_on = bool(track and T_END <= s <= T_END + max(SNAPS))
        S.rec_i = 0
        ids = tok_t[s].view(1, 1).expand(B, 1)
        pos = torch.full((B, 1), P + s, dtype=torch.long, device=dev)
        h = model.forward(ids, pos, cache)[:, 0]
        if _MEMLOG and s % 4 == 0:
            print(f"    [mem] step {s} rows {B} sparse {0 if S.sparse_idx is None else len(S.sparse_idx)} alloc {torch.cuda.memory_allocated()/2**30:.2f} peak {torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)
        hf = h.float(); h0 = hf[0:1]
        e[:, s] = (hf - h0).norm(dim=-1) / h0.norm(dim=-1).clamp_min(1e-30)
        lg = model.logits(h)
        lp = torch.log_softmax(lg, dim=-1)
        p0 = lp[0:1].exp()
        kl[:, s] = (p0 * (lp[0:1] - lp)).sum(-1)
        flip[:, s] = lg.argmax(-1) != lg[0].argmax()
        if s + 1 < NSTEPS:
            lp_exact[:, s] = lp[:, tok_t[s + 1]]
            clean_next_ok[s] = model.ban_eos(lg[0:1])[0].argmax() == tok_t[s + 1]
        if fd_q is not None and fd_trig is None and INJ <= s <= FD_LAST and bool(flip[fd_q, s]):
            fd_trig = s
        if track and S.rec_on:
            states = _lin_states(cache, model)
            if s == T_END:
                for li in model.lin_layers:
                    st = states[li].float()
                    Dh[li] = (st[rp] - st[0]).clone()
                    cum[li] = torch.zeros(st.shape[1], device=dev)
            else:
                for li in model.lin_layers:
                    rec = S.rec[li]
                    Dh[li] = apply_J(Dh[li], rec, model.kind)
                    cum[li] = cum[li] + rec["logg"]
            if (s - T_END) in SNAPS:
                snaps[s - T_END] = snapshot(model, states, rp, rf, Dh, cum, model.kind, gsn)
            S.rec_on = False
    S.active = False
    S.sparse_idx = None
    torch.cuda.synchronize() if dev.type == "cuda" else None
    out = dict(e=e.cpu().numpy(), kl=kl.cpu().numpy(), flip=flip.cpu().numpy(), lp=lp_exact.cpu().numpy(), names=names,
               clean_next_mismatch=int((~clean_next_ok[:-1]).sum()), seconds=time.time() - t0, fd_trig=-1 if fd_trig is None else int(fd_trig), snaps=snaps)
    del cache
    import gc; gc.collect()
    return out


def run_item(model, ids_list, seed, log=print, chunks=("main", "fd"), track_state=True):
    cache, lg0, P = prefill(model, ids_list)
    tmpl = copy.deepcopy(cache)
    toks, nat = greedy(model, cache, lg0, P, NSTEPS)
    del cache
    import gc; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    res = {}
    meta = dict(P=P, natural_len=nat, tokens=toks, clean_next_mismatch=0, seconds=0.0, fd_trig=-1, chunks={})
    snaps = {}
    for ch in chunks:
        arms = make_plan(model, ch)
        r = run_chunk(model, tmpl, P, toks, arms, seed, track_state=(track_state and ch == "main"))
        meta["clean_next_mismatch"] = max(meta["clean_next_mismatch"], r["clean_next_mismatch"])
        meta["seconds"] += r["seconds"]
        meta["chunks"][ch] = dict(rows=len(arms), seconds=r["seconds"])
        if ch == "fd":
            meta["fd_trig"] = r["fd_trig"]
        if r["snaps"]:
            snaps = r["snaps"]
        for j, a in enumerate(arms):
            nm = a["name"]
            if nm in res:
                res[nm]["ctrl_dev"] = max(res[nm].get("ctrl_dev", 0.0), float(r["e"][j].max()))
                continue
            res[nm] = dict(e=r["e"][j], kl=r["kl"][j], flip=r["flip"][j], lp=r["lp"][j], arm=dict(a))
        log(f"  chunk {ch} rows={len(arms)} {r['seconds']:.0f}s mismatch={r['clean_next_mismatch']} fd_trig={r['fd_trig']}")
    return res, meta, snaps
