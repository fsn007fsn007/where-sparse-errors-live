from __future__ import annotations

import copy
import inspect
import math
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
FLOOR_SCALE = 1e-5
DELAYS = (1, 16, 64)


class _State:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step = -1
        self.sparse_idx = None
        self.p1_layer = None
        self.p1_rel = None
        self.floor = None
        self.noise_dirs = {}
        self.gen = None
        self.realized = {}
        self.active = False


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
    def hybtrf_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        out, w = orig(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
        if S.active and S.sparse_idx is not None and query.shape[2] == 1:
            idx = S.sparse_idx
            sp = sparse_decode(query[idx], key[idx], value[idx], scaling).to(out.dtype)
            out = out.clone()
            out[idx] = sp
        return out, w
    return hybtrf_attention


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
        new = o
        if S.step == INJ and S.p1_layer is not None:
            rows = (S.p1_layer == layer_idx)
            nd = S.noise_dirs.get(layer_idx)
            if nd is not None:
                of = o.float()
                add = nd / nd.norm() * (S.p1_rel.view(-1, 1, 1) * of.norm(dim=-1, keepdim=True))
                pert = (of + add).to(o.dtype)
                new = torch.where(rows.view(-1, 1, 1), pert, new)
                S.realized[layer_idx] = ((new.float() - of).norm(dim=-1) / of.norm(dim=-1).clamp_min(1e-30)).reshape(-1).detach()
        if S.step >= INJ and S.floor is not None:
            of = new.float()
            g = S.gen
            nz = torch.randn(of.shape, generator=g, device=of.device, dtype=torch.float32)
            rand_v = torch.randint(0, 65536, of.shape, generator=g, device=of.device, dtype=torch.int32)
            y = stochastic_round_bf16(of * (1.0 + FLOOR_SCALE * nz), rand_v).to(o.dtype)
            new = torch.where(S.floor.view(-1, 1, 1), y, new)
        if new is o:
            return None
        return (new,) + tuple(out[1:])
    return hook


class Model:

    def __init__(self, hf_model, tokenizer, kind):
        self.m = hf_model
        self.tok = tokenizer
        self.kind = kind
        self.tm = hf_model.model
        self.lm_head = hf_model.lm_head
        cfg = hf_model.config.get_text_config()
        self.cfg = cfg
        n = cfg.num_hidden_layers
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
            for t in ("<|endoftext|>", "<|im_end|>"):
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
            attn = self.tm.layers[i].self_attn
            self.hooks.append(attn.register_forward_hook(_attn_hook_factory(i), with_kwargs=True))

    def mid_layers(self):
        n = len(self.layer_types)
        out = []
        for f in (0.25, 0.5, 0.75):
            tgt = f * n
            out.append(min(self.full_layers, key=lambda i: (abs(i - tgt), i)))
        return out

    def new_cache(self):
        from transformers import DynamicCache
        return DynamicCache(config=self.m.config)

    def forward(self, ids, pos, cache):
        kw = {self._cache_kw: cache}
        o = self.tm(input_ids=ids, position_ids=pos, use_cache=True, **kw)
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


def do_swap(cache, rows, kind, P, s, gen):
    if not rows:
        return
    lo, hi = P + INJ, P + s
    for layer in cache.layers:
        lin = _is_lin(layer)
        if lin and kind in ("B", "D", "RANDOM"):
            for tdict in (layer.recurrent_states, layer.conv_states):
                t = tdict[0]
                for r in rows:
                    diff_norm = (t[r].float() - t[0].float()).norm()
                    t[r].copy_(t[0])
                    if kind == "RANDOM":
                        z = torch.randn(t[r].shape, generator=gen, device=t.device, dtype=torch.float32)
                        z = z * (diff_norm / z.norm().clamp_min(1e-30))
                        t[r].copy_((t[0].float() + z).to(t.dtype))
        if _has_kv(layer) and kind in ("C", "D", "RANDOM"):
            for r in rows:
                layer.keys[r, :, lo:hi, :].copy_(layer.keys[0, :, lo:hi, :])
                layer.values[r, :, lo:hi, :].copy_(layer.values[0, :, lo:hi, :])


def make_arms(model, which=("p1", "p2", "swap")):
    arms = [dict(name="clean"), dict(name="control"), dict(name="floor", floor=True)]
    depths = model.mid_layers()
    mid = depths[1]
    if "p1" in which:
        for dl, lay in zip((25, 50, 75), depths):
            for rel in (1e-2, 1e-1):
                arms.append(dict(name=f"P1_d{dl}_L{lay}_r{rel:g}", p1_layer=lay, p1_rel=rel, depth=dl))
    if "p2" in which:
        for k in (1, 16, 64):
            arms.append(dict(name=f"P2_k{k}", p2_k=k))
    if "swap" in which:
        kinds = ("B", "C", "D", "RANDOM") if model.kind == "hybrid" else ("C",)
        for base, spec, t_end in (("P1mid", dict(p1_layer=mid, p1_rel=1e-1), INJ), ("P2k16", dict(p2_k=16), INJ + 16 - 1)):
            for kd in kinds:
                for d in DELAYS:
                    a = dict(name=f"SW_{base}_{kd}_d{d}", swap_kind=kd, swap_step=t_end + d + 1, base=base, delay=d)
                    a.update(spec)
                    arms.append(a)
    return arms


def arm_tensors(arms, device):
    B = len(arms)
    p1l = torch.tensor([a.get("p1_layer", -1) for a in arms], dtype=torch.long, device=device)
    p1r = torch.tensor([a.get("p1_rel", 0.0) for a in arms], dtype=torch.float32, device=device)
    fl = torch.tensor([bool(a.get("floor", False)) for a in arms], dtype=torch.bool, device=device)
    sparse_by_step = {}
    for i, a in enumerate(arms):
        k = a.get("p2_k", 0)
        for s in range(INJ, INJ + k):
            sparse_by_step.setdefault(s, []).append(i)
    sparse_by_step = {s: torch.tensor(v, dtype=torch.long, device=device) for s, v in sparse_by_step.items()}
    swaps = {}
    for i, a in enumerate(arms):
        if a.get("swap_kind"):
            swaps.setdefault((a["swap_step"], a["swap_kind"]), []).append(i)
    return p1l, p1r, fl, sparse_by_step, swaps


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


@torch.no_grad()
def run_chunk(model, template, P, tokens, arms, seed, collect_hidden=False):
    dev = model.device
    B = len(arms)
    assert arms[0]["name"] == "clean"
    cache = copy.deepcopy(template)
    expand_cache(cache, B)
    p1l, p1r, fl, sparse_by_step, swaps = arm_tensors(arms, dev)
    S.reset()
    S.p1_layer, S.p1_rel, S.floor = p1l, p1r, fl
    g = torch.Generator(device=dev)
    g.manual_seed(int(seed) & 0x7FFFFFFF)
    S.gen = g
    gsw = torch.Generator(device=dev)
    gsw.manual_seed((int(seed) + 7) & 0x7FFFFFFF)
    for li in model.full_layers:
        gl = torch.Generator(device=dev)
        gl.manual_seed((int(seed) * 1000003 + li) & 0x7FFFFFFF)
        S.noise_dirs[li] = torch.randn((1, 1, model.cfg.hidden_size), generator=gl, device=dev, dtype=torch.float32)
    tok_t = torch.tensor(tokens, dtype=torch.long, device=dev)
    e = torch.zeros(B, NSTEPS, device=dev)
    kl = torch.zeros(B, NSTEPS, device=dev)
    flip = torch.zeros(B, NSTEPS, dtype=torch.bool, device=dev)
    lp_exact = torch.zeros(B, NSTEPS, device=dev)
    clean_next_ok = torch.zeros(NSTEPS, dtype=torch.bool, device=dev)
    S.active = True
    t0 = time.time()
    for s in range(NSTEPS):
        S.step = s
        for (ss, kind), rows in swaps.items():
            if ss == s:
                do_swap(cache, rows, kind, P, s, gsw)
        S.sparse_idx = sparse_by_step.get(s)
        ids = tok_t[s].view(1, 1).expand(B, 1)
        pos = torch.full((B, 1), P + s, dtype=torch.long, device=dev)
        h = model.forward(ids, pos, cache)[:, 0]
        hf = h.float()
        h0 = hf[0:1]
        e[:, s] = (hf - h0).norm(dim=-1) / h0.norm(dim=-1).clamp_min(1e-30)
        lg = model.logits(h)
        lp = torch.log_softmax(lg, dim=-1)
        p0 = lp[0:1].exp()
        kl[:, s] = (p0 * (lp[0:1] - lp)).sum(-1)
        flip[:, s] = lg.argmax(-1) != lg[0].argmax()
        if s + 1 < NSTEPS:
            lp_exact[:, s] = lp[:, tok_t[s + 1]]
            clean_next_ok[s] = model.ban_eos(lg[0:1])[0].argmax() == tok_t[s + 1]
    S.active = False
    torch.cuda.synchronize() if dev.type == "cuda" else None
    realized = {int(k): v.cpu().numpy() for k, v in S.realized.items()}
    out = dict(e=e.cpu().numpy(), kl=kl.cpu().numpy(), flip=flip.cpu().numpy(), lp=lp_exact.cpu().numpy(),
               clean_next_mismatch=int((~clean_next_ok[:-1]).sum()), realized=realized, seconds=time.time() - t0)
    del cache
    return out


def split_chunks(arms, max_rows):
    head, rest = arms[:2], arms[2:]
    per = max(1, max_rows - 2)
    return [head + rest[i:i + per] for i in range(0, len(rest), per)]


def run_item(model, ids_list, arms, seed, max_rows, log=print):
    cache, lg0, P = prefill(model, ids_list)
    tmpl = copy.deepcopy(cache)
    toks, nat = greedy(model, cache, lg0, P, NSTEPS)
    del cache
    chunks = split_chunks(arms, max_rows)
    res = {}
    meta = dict(P=P, natural_len=nat, tokens=toks, chunks=len(chunks), clean_next_mismatch=0, realized={}, seconds=0.0)
    for ci, ch in enumerate(chunks):
        r = run_chunk(model, tmpl, P, toks, ch, seed)
        meta["clean_next_mismatch"] = max(meta["clean_next_mismatch"], r["clean_next_mismatch"])
        meta["seconds"] += r["seconds"]
        for k, v in r["realized"].items():
            for j, a in enumerate(ch):
                if a.get("p1_layer") == k and a.get("p1_rel") is not None:
                    meta["realized"][a["name"]] = float(v[j])
        for j, a in enumerate(ch):
            nm = a["name"]
            if nm in res:
                res[nm]["ctrl_dev"] = max(res[nm].get("ctrl_dev", 0.0), float(r["e"][j].max()))
                continue
            res[nm] = dict(e=r["e"][j], kl=r["kl"][j], flip=r["flip"][j], lp=r["lp"][j], arm=a)
        log(f"  chunk {ci + 1}/{len(chunks)} rows={len(ch)} {r['seconds']:.0f}s mismatch={r['clean_next_mismatch']}")
    return res, meta
