"""GPU decode loops and per-arm timing used by the harness (torch, Triton, FlashAttention-3)."""
from __future__ import annotations

import json
import os

import time

import torch
import torch.nn.functional as F

from pinpoint.selection import selection_reference as sel_ref
from pinpoint.selection import pack_check as PINPOINT
from pinpoint.decode import core as core
from pinpoint.decode import graph_arms as GA

PACK_LCAP = int(os.environ.get("PINPOINT_LCAP", "40960"))
RESERVED_BUDGET_GB = float(os.environ.get("PINPOINT_RESERVED_BUDGET_GB", "120"))
MEMLOG = {"path": None, "card": "", "case_index": -1, "case_id": "", "records": []}
KEY_CHUNK = 8192
SINK = sel_ref.SINK
BLOCK = sel_ref.BLOCK
NSEL = sel_ref.NSEL
BUDGET = sel_ref.BUDGET_KEYS
PAGE = sel_ref.PAGE
QUEST_PAGES = sel_ref.QUEST_PAGES
ACC = {"select_ms": 0.0, "pack_ms": 0.0}
_HOOK = {"installed": False}
MODS = {}


class LoopError(RuntimeError):
    pass


def _now():
    torch.cuda.synchronize()
    return time.perf_counter() * 1e3


_STATE_NAMES = ("kc", "vc", "cc", "Fv", "cnt", "logc", "cl", "nr", "nr_t", "npl_t", "cld")


def _tensor_walk(root, depth=3, top=12):
    sizes, seen = {}, set()
    def visit(obj, path, d):
        if d < 0 or id(obj) in seen:
            return
        seen.add(id(obj))
        items = []
        if isinstance(obj, dict):
            items = [(f"{path}[{k}]", v) for k, v in obj.items()]
        elif isinstance(obj, (list, tuple)):
            items = [(f"{path}[{i}]", v) for i, v in enumerate(obj)]
        elif hasattr(obj, "__dict__") and not isinstance(obj, torch.nn.Module):
            items = [(f"{path}.{k}", v) for k, v in vars(obj).items()]
        for p, v in items:
            if isinstance(v, torch.Tensor):
                if v.is_cuda and id(v) not in seen:
                    seen.add(id(v))
                    sizes[p] = sizes.get(p, 0) + v.numel() * v.element_size()
            elif isinstance(v, (dict, list, tuple)) or (hasattr(v, "__dict__") and not isinstance(v, type)):
                visit(v, p, d - 1)
    visit(root, "G", depth)
    best = sorted(sizes.items(), key=lambda kv: -kv[1])[:top]
    return [[p, round(b / 2 ** 30, 3)] for p, b in best]


def _holders(S, tag):
    if MEMLOG["path"] is None:
        return None
    def nb(x):
        if isinstance(x, tuple):
            return sum(nb(y) for y in x)
        return x.numel() * x.element_size() if isinstance(x, torch.Tensor) else 0
    named = {}
    def add(key, n):
        named[key] = named.get(key, 0) + n
    for st in S.G.st.values():
        for name in _STATE_NAMES:
            add("state_" + name, nb(getattr(st, name, None)))
        for name in ("Kd", "Vd", "Kp", "Vp", "_gq_qmin", "_gq_qmax", "_gq_qring", "_gq_sel", "_qmeta"):
            add(name, nb(getattr(st, name, None)))
    snap = getattr(S, "snap", None)
    add("snapshot_clones", sum(nb(c) for _, c in snap["t"]) if snap else 0)
    add("model_params", sum(nb(p) for p in S.B.model.parameters()))
    alloc = torch.cuda.memory_allocated()
    rep = dict(tag=tag, case_index=MEMLOG["case_index"], case_id=MEMLOG["case_id"], allocated=alloc,
               reserved=torch.cuda.memory_reserved(), named_total=sum(named.values()),
               unnamed=alloc - sum(named.values()), **named)
    rep["walk_top"] = _tensor_walk(S.G)
    path = os.path.join(os.path.dirname(MEMLOG["path"]), f"{MEMLOG['card']}_holders.jsonl")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rep) + "\n")
    return rep


def _oom_dump(S, exc):
    if "out of memory" not in str(exc).lower():
        return
    d = os.path.dirname(MEMLOG["path"])
    with open(os.path.join(d, f"{MEMLOG['card']}_oom_summary.txt"), "w", encoding="utf-8") as f:
        f.write(str(exc)[:2000] + "\n\n")
        f.write(torch.cuda.memory_summary(abbreviated=False))
        import gc
        groups = {}
        for o in gc.get_objects():
            try:
                if torch.is_tensor(o) and o.is_cuda:
                    k = (tuple(o.shape), str(o.dtype))
                    groups[k] = groups.get(k, 0) + o.numel() * o.element_size()
            except Exception:
                pass
        f.write("\nLIVE CUDA TENSORS BY (shape, dtype), largest first (GiB)\n")
        for (shape, dt), b in sorted(groups.items(), key=lambda kv: -kv[1])[:25]:
            f.write(f"{b / 2 ** 30:9.3f}  {dt:16s} {shape}\n")
    _holders(S, "oom")


def _mem(tag, arm=""):
    if MEMLOG["path"] is None:
        return
    rec = core.mem_record(MEMLOG["case_index"], MEMLOG["case_id"], MEMLOG["card"], tag, arm,
                          torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated(), torch.cuda.memory_reserved())
    MEMLOG["records"].append(rec)
    with open(MEMLOG["path"], "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _decode(G, first, steps, eos=None, timed=False, keep_logits=False, forced=None):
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
            logits.append(G.logits_out[0].to(torch.float32).cpu())
        t = int(G.tok[0])
        if forced is not None and i + 1 < len(forced):
            G.tok[0] = forced[i + 1]
            t = forced[i + 1]
        toks.append(t)
        if eos is not None and t in eos:
            finish = "stop"
            break
    return dict(tokens=toks, times=times, logits=logits, finish=finish)


def _trace(S, G, src):
    if getattr(S, "trace", None) is None:
        return
    S.trace.append([torch.sort(getattr(st, src).to(torch.int32), dim=1).values.clone() for st in G.st.values()])


def _ensure_pack(st, cap_rows, lcap=PACK_LCAP):
    if getattr(st, "Kp", None) is None or st.Kp.shape[1] < cap_rows or st.Kp.shape[0] != st.Hq:
        if cap_rows > lcap:
            raise LoopError(f"pack needs {cap_rows} rows > PINPOINT_LCAP {lcap} (H8)")
        st.Kp = torch.zeros(st.Hq, lcap, 1, st.dh, dtype=st.Kd.dtype, device=st.dev)
        st.Vp = torch.zeros(st.Hq, lcap, 1, st.dv, dtype=st.Vd.dtype, device=st.dev)
        st.clp = torch.zeros(st.Hq, dtype=torch.int32, device=st.dev)
        st.arh = torch.arange(st.Hq, device=st.dev)


def _pack_layer(st, sel, lo, n):
    t0 = _now()
    R = st.Hq
    if sel.shape[0] != R:
        raise LoopError(f"selection rows {sel.shape[0]} != Hq {R}")
    K = st.Kd[0].permute(1, 0, 2)[:, :n]
    V = st.Vd[0].permute(1, 0, 2)[:, :n]
    sel = sel.long()
    sel = torch.where(sel >= lo, torch.full_like(sel, -1), sel)
    dev = sel.device
    sinks = torch.arange(SINK, device=dev)[None].expand(R, -1)
    tail = torch.arange(lo, n, device=dev)[None].expand(R, -1)
    pos = torch.cat([sinks, tail, sel], 1)
    valid = pos >= 0
    L0 = int(valid.sum(1).max())
    order = torch.argsort(valid.int(), dim=1, descending=True, stable=True)
    pos = pos.gather(1, order)[:, :L0]
    valid = valid.gather(1, order)[:, :L0]
    lens = valid.sum(1).int()
    _ensure_pack(st, L0)
    gidx = (torch.arange(R, device=dev) // st.G)[:, None]
    pc = pos.clamp_min(0)
    st.Kp[:, :L0, 0] = K[gidx, pc]
    st.Vp[:, :L0, 0] = V[gidx, pc]
    st.clp.copy_(lens)
    ACC["pack_ms"] += _now() - t0


def _attend(self, q):
    fg = MODS["fg"]
    o = fg._fai.flash_attn_with_kvcache(q[0][:, None, None, :].contiguous(), self.Kp, self.Vp, cache_seqlens=self.clp,
                                        softmax_scale=self.scaling, causal=False)
    o = o[0] if isinstance(o, (tuple, list)) else o
    return o.view(self.Bt, self.Hq, self.dv).float()


def _append(self, k, v):
    slot = self.cld.long()
    self.Kd[self.ar, slot] = k
    self.Vd[self.ar, slot] = v
    self.cld.add_(1)


def _rsel_step(self, q, k, v):
    _append(self, k, v)
    n = int(self.cld[0])
    t0 = _now()
    self._qring = torch.cat([self._qring[:, 1:], (q[0].float() * self.scaling)[:, None, :]], 1)
    assert self._qring.shape == (self.Hq, 64, self.dh), self._qring.shape
    K = self.Kd[0].permute(1, 0, 2)[:, :n]
    P = MODS["xk"].block_mass_fused(self._qring, K, n - 1, self._lo0 // BLOCK)
    self._trace_P = P
    top = P.topk(NSEL, 1).indices.sort(1).values
    pos = MODS["xc"].blocks_to_pos(top, BLOCK, SINK).long()
    ACC["select_ms"] += _now() - t0
    self._trace_sel = pos
    _pack_layer(self, pos, self._lo0, n)
    return _attend(self, q)


def _quest_meta(st, lo0):
    P = lo0 // PAGE
    assert P >= QUEST_PAGES, f"Quest needs at least {QUEST_PAGES} pages below lo, got {P}"
    K = st.Kd[0].permute(1, 0, 2)[:, :lo0].reshape(st.Hkv, P, PAGE, st.dh)
    st._qmeta = (K.min(2).values.float(), K.max(2).values.float())


def _quest_step(self, q, k, v):
    _append(self, k, v)
    n = int(self.cld[0])
    t0 = _now()
    mins, maxs = self._qmeta
    qv = (q[0].float() * self.scaling).view(self.Hkv, self.G, self.dh)
    qp, qn = qv.clamp(min=0), qv.clamp(max=0)
    sc = torch.bmm(qp, maxs.transpose(1, 2)) + torch.bmm(qn, mins.transpose(1, 2))
    top = sc.reshape(self.Hq, -1).topk(QUEST_PAGES, 1).indices
    assert top.shape == (self.Hq, QUEST_PAGES), top.shape
    keys = (top[:, :, None] * PAGE + torch.arange(PAGE, device=top.device)).reshape(self.Hq, -1)
    keys = torch.where(keys < SINK, torch.full_like(keys, -1), keys)
    ACC["select_ms"] += _now() - t0
    self._trace_sel = keys
    _pack_layer(self, keys, self._lo0, n)
    return _attend(self, q)


def _install_qtail_capture():
    from pinpoint.engine import prefill_layer as ea
    cls = ea.ExactPrefillLayer
    if getattr(cls, "_pp_qtail_on", False):
        return
    orig = cls.__call__

    def _call(self, q, k, v, scaling):
        out = orig(self, q, k, v, scaling)
        if q.shape[2] > 1:
            self._pp_qtail = q[0][:, -64:].detach().clone()
        return out

    cls.__call__ = _call
    cls._pp_qtail_on = True


def _install_keep_dense_release():
    ch = MODS["ch"]
    if getattr(ch.BStateHybrid, "_pp_keep_dense", False):
        return

    def _release_keep_dense(self):
        pass

    ch.BStateHybrid.release = _release_keep_dense
    ch.BStateHybrid._pp_keep_dense = True


def install_hooks():
    if _HOOK["installed"]:
        return
    ch = MODS["ch"]
    prev = ch.BStateHybrid.step

    def _dispatch(self, q, k, v):
        if self.mode == "rsel":
            return _rsel_step(self, q, k, v)
        if self.mode == "questdyn":
            return _quest_step(self, q, k, v)
        if self.mode in GA.MODES:
            return GA.graph_step(self, q, k, v)
        return prev(self, q, k, v)

    ch.BStateHybrid.step = _dispatch
    _HOOK["installed"] = True


def kv_mass_torch(st, n, W):
    Hq, Hkv, G, dh = st.Hq, st.Hkv, st.G, st.dh
    dev = st.dev
    Q = st.qtail[:, -W:].float() * st.scaling
    assert Q.shape == (Hq, W, dh), Q.shape
    Kall = st.Kd[0].permute(1, 0, 2)[:, :n]
    Qg = Q.view(Hkv, G, W, dh)
    qpos = torch.arange(n - W, n, device=dev)
    lse = torch.full((Hkv, G, W), float("-inf"), device=dev)
    for a0 in range(0, n, KEY_CHUNK):
        a1 = min(n, a0 + KEY_CHUNK)
        lg = torch.einsum("hgwd,hjd->hgwj", Qg, Kall[:, a0:a1].float())
        vis = torch.arange(a0, a1, device=dev)[None, None, None, :] <= qpos[None, None, :, None]
        lse = torch.logaddexp(lse, torch.logsumexp(lg.masked_fill(~vis, float("-inf")), dim=-1))
    mass = torch.zeros(Hkv, n, device=dev)
    for a0 in range(0, n, KEY_CHUNK):
        a1 = min(n, a0 + KEY_CHUNK)
        lg = torch.einsum("hgwd,hjd->hgwj", Qg, Kall[:, a0:a1].float())
        vis = torch.arange(a0, a1, device=dev)[None, None, None, :] <= qpos[None, None, :, None]
        P = torch.exp(lg.masked_fill(~vis, float("-inf")) - lse[..., None])
        mass[:, a0:a1] = P.sum(dim=(1, 2))
    return mass


def kv_selection_torch(st, n, W, mode, lo):
    mass = kv_mass_torch(st, n, W)
    if mode == "bytecross":
        pooled = F.avg_pool1d(mass[:, None, :], 7, 1, 3, count_include_pad=True)[:, 0, :]
    elif mode == "snapkv":
        pooled = F.max_pool1d(mass[:, None, :], 7, 1, 3)[:, 0, :]
    elif mode == "token":
        pooled = mass
    else:
        raise LoopError(f"unknown scorer {mode}")
    keep = min(BUDGET, max(0, lo - SINK))
    cand = pooled[:, SINK:lo]
    idx = cand.topk(keep, 1).indices + SINK
    idx = idx.sort(1).values
    assert idx.shape == (st.Hkv, keep), idx.shape
    return idx.repeat_interleave(st.G, dim=0)


def control_selection(st, kind, lo, seed):
    nblk = lo // BLOCK
    rows = []
    for h in range(st.Hq):
        blocks = MODS["ph"].control_blocks(kind, nblk, NSEL, seed=seed * 1000 + h) if kind == "random" else \
            list(range(max(0, nblk - NSEL), nblk))
        keys = [b * BLOCK + i for b in blocks for i in range(BLOCK) if b * BLOCK + i >= SINK]
        rows.append(keys)
    L = max(1, max(len(r) for r in rows))
    out = torch.full((st.Hq, L), -1, dtype=torch.long, device=st.dev)
    for h, r in enumerate(rows):
        if r:
            out[h, :len(r)] = torch.tensor(r, dtype=torch.long, device=st.dev)
    return out


class Session:

    def __init__(self, B, max_new, once=False):
        self.B = B
        self.G = B.G
        self.pir = B.m["pir"]
        self.qg = B.m["qg"]
        self.sa = B.m["sa"]
        self.graphs = {}
        self.max_new = max_new
        self.cold_force = False
        self.eos = B.eos
        self.once = bool(once)
        self.trace = None
        self.dense_len = None
        install_hooks()

    def prefill(self, case):
        B, G, pir = self.B, self.G, self.pir
        t0 = time.perf_counter()
        ids = B.tok(B.m["br"].render(B.tok, case["prompt"], False), return_tensors="pt",
                    add_special_tokens=False).input_ids[0]
        self.tok_ms = (time.perf_counter() - t0) * 1e3
        import gc
        G.graph = None
        self.snap = None
        if not self.once:
            self.graphs.clear()
            for st in G.st.values():
                st.Kd = None
                st.Vd = None
            gc.collect()
            torch.cuda.empty_cache()
            _holders(self, "prefill_start")
        else:
            gc.collect()
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        _install_qtail_capture()
        pir.set_mode(G, "prefill")
        with torch.inference_mode():
            t0 = _now()
            lgt = G.prefill_into(0, ids.cuda())
            self.first = int(lgt.argmax())
            for l, st in G.st.items():
                st.qtail = G.R.layers[l]._pp_qtail
            self.pre_ms = _now() - t0
            for st in G.st.values():
                _ensure_pack(st, 1)
                st.mode = "fa3dense"
            self.snap = pir.snapshot(G)
        self.n0 = int(next(iter(G.st.values())).cld[0])
        if self.n0 != int(ids.numel()):
            raise LoopError(f"prompt length {ids.numel()} != cache {self.n0}")
        self.lo0 = self.sa.lo_of(self.n0 - 1)[1]
        self.case = case
        self.doc = int(case["doc_id"])
        self.task = case["task"]
        self.case_id = f"{case['task']}|{case['doc_id']}"
        if self.once:
            core.check_tail_width(self.n0, self.lo0, self.max_new)
            core.check_lcap(PACK_LCAP)
            if self.lo0 // core.BLOCK < core.NSEL or self.lo0 // core.PAGE < core.QUEST_PAGES:
                raise LoopError(f"case too short for the graph-safe arms: lo0 {self.lo0}")
            cap = next(iter(G.st.values())).Kd.shape[1]
            for st in G.st.values():
                GA.ensure_buffers(st, cap)
        _mem("after_prefill")


def dense_part(S, steps, forced=None, keep=False):
    pir, G = S.pir, S.G
    pir.restore(G, S.snap)
    for st in G.st.values():
        st.mode = "fa3dense"
    cold = "fa3dense" not in S.graphs
    t0 = _now()
    pir.ensure_graph(G, S.graphs, "fa3dense")
    cap = _now() - t0
    _mem("after_capture", "fa3dense")
    pir.restore(G, S.snap)
    d = _decode(G, S.first, steps, eos=S.eos, timed=True, keep_logits=keep, forced=forced)
    return dict(tokens=list(d["tokens"]), times=[x * 1e3 for x in d["times"]], logits=list(d["logits"]),
                cap_ms=cap, cap_cold=cold)


def _after_arm_graphs(S, arm):
    if not S.once:
        _free_arm_graphs(S)
        return []
    if torch.cuda.memory_reserved() / 2 ** 30 <= RESERVED_BUDGET_GB:
        return []
    import gc
    dropped = [k for k in list(S.graphs) if k not in ("fa3dense", "pack_" + arm, "step_" + arm)]
    for k in dropped:
        S.graphs.pop(k)
    gc.collect()
    torch.cuda.empty_cache()
    _mem("graph_evict", arm)
    return dropped


def _select_once(S, scorer, arm, lo):
    G = S.G
    if scorer == "question_pinned":
        led = {"sel_logits": 0.0, "sel_pick": 0.0}
        sel = MODS["xk"].sel_fused(G, led)
        return sel, led["sel_logits"] + led["sel_pick"], led["sel_pick"]
    out, t_total, t_topk = {}, 0.0, 0.0
    for lid, st in G.st.items():
        t0 = _now()
        if scorer == "bytecross_kvselect":
            s = kv_selection_torch(st, S.n0, 64, "bytecross", lo)
        elif scorer == "snapkv_pooled":
            s = kv_selection_torch(st, S.n0, 32, "snapkv", lo)
        elif scorer == "token_pinned":
            s = kv_selection_torch(st, S.n0, 64, "token", lo)
        elif scorer == "random_blocks":
            s = control_selection(st, "random", lo, seed=7 + lid)
        elif scorer == "recent_blocks":
            s = control_selection(st, "recent", lo, seed=0)
        elif scorer == "none":
            s = torch.full((st.Hq, 1), -1, dtype=torch.long, device=st.dev)
        elif scorer == "all_keys":
            s = torch.arange(SINK, lo, device=st.dev)[None].expand(st.Hq, -1)
        else:
            raise LoopError(f"{arm}: unknown scorer {scorer}")
        t_total += _now() - t0
        out[lid] = s.long()
    return out, t_total, 0.0


def run_once(S, arm, plan, T=None, keep=False):
    G, pir = S.G, S.pir
    k = plan["warm_k"]
    d1 = dense_part(S, k + 1, forced=T, keep=keep)
    toksA = d1["tokens"]
    if len(toksA) < k + 1 or toksA[-1] in S.eos:
        return dict(tokens=toksA, route="dense_only", sparse_tokens=0, sparse_ran=0, dense_warm_ms=sum(d1["times"]),
                    decode_sparse_ms=0.0, select_ms=0.0, topin_ms=0.0, pack_ms=0.0, switch_ms=0.0, capture_cold_ms=0.0,
                    capture_warm_ms=0.0, step_ms=d1["times"], logits=d1["logits"], selected_keys=0, cold=False)
    sw = toksA[-1]
    n_cur = int(next(iter(G.st.values())).cld[0])
    PINPOINT.check_warmup(S.n0, k, n_cur)
    sel, sel_ms, topin_ms = _select_once(S, plan["scorer"], arm, S.lo0)
    ACC["pack_ms"] = 0.0
    t0 = _now()
    S.qg.fill_pack(G, sel, S.n0, S.max_new + 16)
    pack_ms = _now() - t0
    t0 = _now()
    s2 = pir.snapshot(G)
    snap_ms = _now() - t0
    G.graph = None
    key = "pack_" + arm
    cold = bool(S.cold_force) or key not in S.graphs
    if cold:
        S.graphs.pop(key, None)
    t0 = _now()
    pir.ensure_graph(G, S.graphs, key)
    cap_ms = _now() - t0
    _mem("after_capture", key)
    t0 = _now()
    pir.restore(G, s2)
    switch_ms = snap_ms + (_now() - t0)
    del s2
    lens = {lid: [int(x) for x in st.clp.tolist()] for lid, st in G.st.items()}
    sel_rows = {lid: [[int(p) for p in row] for row in sel[lid].tolist()] for lid in G.st}
    attended, selected = PINPOINT.check_pack_lengths(lens, n_cur, S.lo0, sel_rows)
    d2 = _decode(G, sw, S.max_new - k, eos=S.eos, timed=True, keep_logits=keep,
                    forced=(T[k:] if T is not None else None))
    tokens = MODS["ph"].splice_free_tokens(toksA, d2["tokens"], sw)
    sparse_tokens = len(d2["tokens"]) - 1
    finished = tokens[-1] in S.eos
    n_target = len(tokens) if finished else S.max_new
    sparse_ran = MODS["ph"].check_sparse_phase(arm, n_target, sparse_tokens)
    return dict(tokens=tokens, route="sparse" if sparse_ran else "dense_only", sparse_tokens=sparse_tokens,
                sparse_ran=sparse_ran, dense_warm_ms=sum(d1["times"]), decode_sparse_ms=sum(d2["times"]) * 1e3,
                select_ms=sel_ms, topin_ms=topin_ms, pack_ms=pack_ms, switch_ms=switch_ms,
                capture_cold_ms=cap_ms if cold else 0.0, capture_warm_ms=0.0 if cold else cap_ms,
                step_ms=d1["times"] + [x * 1e3 for x in d2["times"]], logits=d1["logits"] + d2["logits"],
                selected_keys=int(round(selected)), attended_per_head=attended, cold=cold)


def run_every(S, arm, plan, scorer, T=None, keep=False):
    G, pir = S.G, S.pir
    k = plan["warm_k"]
    d1 = dense_part(S, k + 1, forced=T, keep=keep)
    toksA = d1["tokens"]
    if len(toksA) < k + 1 or toksA[-1] in S.eos:
        return dict(tokens=toksA, route="dense_only", sparse_tokens=0, sparse_ran=0, dense_warm_ms=sum(d1["times"]),
                    decode_sparse_ms=0.0, select_ms=0.0, topin_ms=0.0, pack_ms=0.0, switch_ms=0.0, capture_cold_ms=0.0,
                    capture_warm_ms=0.0, step_ms=d1["times"], logits=d1["logits"], selected_keys=0, cold=False)
    G.graph = None
    ACC["select_ms"] = 0.0
    ACC["pack_ms"] = 0.0
    t0 = _now()
    for lid, st in G.st.items():
        st._lo0 = S.lo0
        if scorer == "own_scorer_every_step":
            st._qring = (st.qtail[:, -64:].float() * st.scaling).clone()
            st.mode = "rsel"
        else:
            _quest_meta(st, S.lo0)
            st.mode = "questdyn"
    setup_ms = _now() - t0
    tokens, logits, step_ms = list(toksA), list(d1["logits"]), []
    cur = toksA[-1]
    i = 0
    while len(tokens) < S.max_new and tokens[-1] not in S.eos:
        fz = T[k + i: k + i + 2] if T is not None else None
        if fz is not None and len(fz) < 2:
            break
        d = _decode(G, cur, 2, eos=S.eos, timed=True, keep_logits=keep, forced=fz)
        new = d["tokens"][1:]
        if not new:
            break
        tokens += new
        logits += list(d["logits"])
        step_ms += [x * 1e3 for x in d["times"]]
        cur = new[-1]
        i += 1
        _trace(S, G, "_trace_sel")
        _trace_mass(S, G, graph=False)
    for st in G.st.values():
        st.mode = "fa3dense"
        for attr in ("_qmeta", "_qring", "_trace_sel", "_trace_P"):
            if hasattr(st, attr):
                delattr(st, attr)
    torch.cuda.empty_cache()
    sparse_tokens = len(tokens) - (k + 1)
    total = sum(step_ms)
    dec_sparse = max(0.0, total - ACC["select_ms"] - ACC["pack_ms"])
    finished = tokens[-1] in S.eos
    n_target = len(tokens) if finished else S.max_new
    sparse_ran = MODS["ph"].check_sparse_phase(arm, n_target, sparse_tokens)
    return dict(tokens=tokens, route="sparse" if sparse_ran else "dense_only", sparse_tokens=sparse_tokens,
                sparse_ran=sparse_ran, dense_warm_ms=sum(d1["times"]), decode_sparse_ms=dec_sparse,
                select_ms=ACC["select_ms"] + setup_ms, topin_ms=ACC["select_ms"] + setup_ms, pack_ms=ACC["pack_ms"],
                switch_ms=0.0, capture_cold_ms=0.0, capture_warm_ms=0.0, step_ms=d1["times"] + step_ms,
                logits=logits, selected_keys=NSEL * BLOCK, cold=False, every_step_inside_steps_ms=total)


def run_graph_every(S, arm, plan, scorer, T=None, keep=False):
    G, pir = S.G, S.pir
    k = plan["warm_k"]
    d1 = dense_part(S, k + 1, forced=T, keep=keep)
    toksA = d1["tokens"]
    if len(toksA) < k + 1 or toksA[-1] in S.eos:
        return dict(tokens=toksA, route="dense_only", sparse_tokens=0, sparse_ran=0, dense_warm_ms=sum(d1["times"]),
                    decode_sparse_ms=0.0, select_ms=0.0, topin_ms=0.0, pack_ms=0.0, switch_ms=0.0, capture_cold_ms=0.0,
                    capture_warm_ms=0.0, step_ms=d1["times"], logits=d1["logits"], selected_keys=0, cold=False)
    mode = core.GRAPH_ARM_MODES[arm]
    for st in G.st.values():
        GA.setup_arm(st, S.lo0, mode)
        st.mode = mode
    qring_saved = [st._gq_qring.clone() for st in G.st.values()] if mode == "rsel_G" else None
    key = "step_" + arm
    was_cached = key in S.graphs
    if S.cold_force or not was_cached:
        S.graphs.pop(key, None)
    snap = pir.snapshot(G)
    G.graph = None
    t0 = _now()
    pir.ensure_graph(G, S.graphs, key)
    cap_ms = _now() - t0
    pir.restore(G, snap)
    if qring_saved is not None:
        for st, qr in zip(G.st.values(), qring_saved):
            st._gq_qring.copy_(qr)
    del snap, qring_saved
    _mem("after_capture", key)
    charged, cold = core.capture_charge(was_cached, S.cold_force, cap_ms)
    tokens, logits, step_ms = list(toksA), list(d1["logits"]), []
    cur = toksA[-1]
    i = 0
    while len(tokens) < S.max_new and tokens[-1] not in S.eos:
        fz = T[k + i: k + i + 2] if T is not None else None
        if fz is not None and len(fz) < 2:
            break
        d = _decode(G, cur, 2, eos=S.eos, timed=True, keep_logits=keep, forced=fz)
        new = d["tokens"][1:]
        if not new:
            break
        tokens += new
        logits += list(d["logits"])
        step_ms += [x * 1e3 for x in d["times"]]
        cur = new[-1]
        i += 1
        _trace(S, G, "_gq_sel")
        _trace_mass(S, G, graph=True)
    for st in G.st.values():
        st.mode = "fa3dense"
    sparse_tokens = len(tokens) - (k + 1)
    finished = tokens[-1] in S.eos
    n_target = len(tokens) if finished else S.max_new
    sparse_ran = MODS["ph"].check_sparse_phase(arm, n_target, sparse_tokens)
    return dict(tokens=tokens, route="sparse" if sparse_ran else "dense_only", sparse_tokens=sparse_tokens,
                sparse_ran=sparse_ran, dense_warm_ms=sum(d1["times"]), decode_sparse_ms=sum(step_ms),
                select_ms=0.0, topin_ms=0.0, pack_ms=0.0, switch_ms=0.0, capture_cold_ms=charged, capture_warm_ms=0.0,
                step_ms=d1["times"] + step_ms, logits=logits, selected_keys=core.KSEL, cold=cold,
                every_step_inside_steps_ms=sum(step_ms))


def forced_metrics(ref_logits, arm_logits, T):
    m = min(len(ref_logits), len(arm_logits), len(T) - 1)
    kls, agree, maxabs = [], [], 0.0
    for i in range(m):
        a = ref_logits[i].float()
        b = arm_logits[i].float()
        maxabs = max(maxabs, float((a - b).abs().max()))
        lpa = torch.log_softmax(a, -1)
        lpb = torch.log_softmax(b, -1)
        kls.append(float((lpa.exp() * (lpa - lpb)).sum()))
        agree.append(int(int(b.argmax()) == int(T[i + 1])))
    if m == 0:
        raise LoopError("forced metrics on an empty overlap")
    srt = sorted(kls)
    p95 = srt[min(len(srt) - 1, int(0.95 * len(srt)))]
    return dict(argmax_match=sum(agree) / float(m), kl_mean=sum(kls) / m, kl_p95=p95, max_abs=maxabs, n=m,
                kls=kls, agree=agree)


def run_arm(S, arm_name, T=None, keep=False):
    ph = MODS["ph"]
    cold_suffix = arm_name.endswith("_cold")
    base = arm_name[:-5] if cold_suffix else arm_name
    S.cold_force = cold_suffix
    spec = ph.ARMS[base]
    fam = spec["family"]
    if fam == "dense":
        d = dense_part(S, S.max_new, forced=T, keep=keep)
        S.dense_len = len(d["tokens"])
        r = dict(tokens=d["tokens"], route="dense_only", sparse_tokens=0, sparse_ran=0,
                 dense_warm_ms=sum(d["times"]), decode_sparse_ms=0.0, select_ms=0.0, topin_ms=0.0, pack_ms=0.0,
                 switch_ms=0.0, capture_cold_ms=d["cap_ms"] if d["cap_cold"] else 0.0,
                 capture_warm_ms=0.0 if d["cap_cold"] else d["cap_ms"], step_ms=d["times"],
                 logits=d["logits"], selected_keys=0, cold=d["cap_cold"], plan=ph.arm_plan(base, S.max_new),
                 arm=arm_name)
        _mem("after_arm", arm_name)
        return r
    if fam == "allkeys" and S.n0 > spec["context"]:
        return None
    plan = ph.arm_plan(base, S.max_new)
    if plan["route"] == "dense_only":
        d = dense_part(S, S.max_new, forced=T, keep=keep)
        return dict(tokens=d["tokens"], route="dense_only", sparse_tokens=0, sparse_ran=0,
                    dense_warm_ms=sum(d["times"]), decode_sparse_ms=0.0, select_ms=0.0, topin_ms=0.0, pack_ms=0.0,
                    switch_ms=0.0, capture_cold_ms=0.0, capture_warm_ms=0.0, step_ms=d["times"], logits=d["logits"],
                    selected_keys=0, cold=False, plan=plan, arm=arm_name)
    if plan["select"] == "every_step":
        r = run_every(S, base, plan, plan["scorer"], T=T, keep=keep)
    elif plan["select"] == "every_step_graph":
        r = run_graph_every(S, base, plan, plan["scorer"], T=T, keep=keep)
    else:
        r = run_once(S, base, plan, T=T, keep=keep)
    r.update(plan=plan, arm=arm_name)
    _mem("after_arm", arm_name)
    return r


def timing_split(S, r):
    ph = MODS["ph"]
    decode_loop = r["dense_warm_ms"] + r["decode_sparse_ms"]
    t = ph.split_times(prefill_ms=S.pre_ms, decode_loop_ms=decode_loop, select_ms=r["select_ms"], pack_ms=r["pack_ms"],
                       switch_ms=r["switch_ms"], capture_cold_ms=r["capture_cold_ms"], tokenize_ms=S.tok_ms,
                       capture_warm_ms=r["capture_warm_ms"], n_tokens=len(r["tokens"]))
    t.update(topin_ms=r["topin_ms"], dense_warm_ms=r["dense_warm_ms"], decode_sparse_ms=r["decode_sparse_ms"],
             other_ms=0.0)
    return t


def emit_rows(S, card, args, r, rep, quality=None, forced=None):
    ph = MODS["ph"]
    hdr_s, hdr_q = MODS["hdr_s"], MODS["hdr_q"]
    t = timing_split(S, r)
    steps = r["step_ms"]
    p50 = MODS["pir"].pct(steps, 0.5) if steps else "NA"
    p95 = MODS["pir"].pct(steps, 0.95) if steps else "NA"
    flags = ["switch_token_fix=post", f"lcap={PACK_LCAP}", "lean_cache=1"]
    step_path = os.path.join(args.out, f"{card}_steps.jsonl")
    with open(step_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(case=S.case_id, arm=r["arm"], rep=rep, steps_ms=steps)) + "\n")
    scope = {"every_step": "per_step_inside_decode_ms", "every_step_graph": "per_step_inside_graph_replay"}
    extra = dict(num_repetitions=rep + 1, step_time_log_path=step_path,
                 answer_length_protocol="P-free", selected_keys_actual=r["selected_keys"],
                 attended_keys_per_query_head=r.get("attended_per_head", ph.NOT_RECORDED),
                 selector_timing_scope=scope.get(r["plan"]["select"], "once_before_decode"))
    sv = ph.speed_values(hdr_s, r["arm"], r["plan"], S.case_id, S.task, S.n0, len(r["tokens"]), t, p50, p95,
                         r["sparse_ran"], r["sparse_tokens"], flags, extra)
    ph.write_csv_row(os.path.join(args.out, f"{card}_speed.csv"), hdr_s, ph.build_row(hdr_s, sv))
    if quality is not None:
        qv = ph.quality_values(hdr_q, r["arm"], r["plan"], S.case_id, S.task, quality["score"],
                               quality["dense_score"], forced, r["tokens"], quality["dense_tokens"],
                               r["sparse_ran"], r["sparse_tokens"], flags,
                               attended=r.get("attended_per_head"))
        ph.write_csv_row(os.path.join(args.out, f"{card}_quality.csv"), hdr_q, ph.build_row(hdr_q, qv))
    if MEMLOG["path"] is not None and S.dense_len is not None:
        side = core.sidecar_row(S.case_id, r["arm"], rep, S.dense_len, len(r["tokens"]), t["prefill_ms"],
                                t["decode_ms"], t["request_ms"], t["capture_cold_ms"])
        with open(os.path.join(args.out, f"{card}_answer_class.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(side) + "\n")
    return sv


def _score(S, tokens):
    return S.B.score(S.case, tokens)[0]


def allkeys_summary(noise_list, allkeys_list):
    ph = MODS["ph"]
    if not noise_list or not allkeys_list:
        return dict(state="NO_DATA")

    def p95(xs):
        s = sorted(xs)
        return s[min(len(s) - 1, int(0.95 * len(s)))]

    kl_n = [x for m in noise_list for x in m["kls"]]
    kl_p = [x for m in allkeys_list for x in m["kls"]]
    agree = [a for m in allkeys_list for a in m["agree"]]
    return ph.allkeys_verdict(
        noise_maxabs=max(m["max_abs"] for m in noise_list),
        dev_maxabs=max(m["max_abs"] for m in allkeys_list),
        forced_argmax_agree=sum(agree) / float(len(agree)),
        kl_noise_p95=p95(kl_n), kl_noise_mean=sum(kl_n) / len(kl_n),
        kl_pin_p95=p95(kl_p), kl_pin_mean=sum(kl_p) / len(kl_p),
        n_forced=len(agree))


def _free_arm_graphs(S):
    import gc
    for key in list(S.graphs):
        if key != "fa3dense":
            S.graphs.pop(key)
    gc.collect()
    torch.cuda.empty_cache()


def card_quality(S, card, args, arms, dense_repeat=False):
    dense = run_arm(S, "dense_FA3", keep=True)
    dense_score = _score(S, dense["tokens"])
    T = dense["tokens"]
    ref_logits = dense["logits"]
    qdense = dict(score=dense_score, dense_score=dense_score, dense_tokens=T)
    emit_rows(S, card, args, dense, 0, quality=qdense, forced=forced_metrics(ref_logits, ref_logits, T)
              if ref_logits else None)
    results = {"dense": dense}
    if dense_repeat:
        d2 = run_arm(S, "dense_FA3", T=T, keep=True)
        fm = forced_metrics(ref_logits, d2["logits"], T)
        emit_rows(S, card, args, dict(d2, arm="dense_FA3_rep2"), 1, quality=dict(qdense, tokens=d2["tokens"]),
                  forced=fm)
        results["noise"] = fm
    for arm in arms:
        if arm == "dense_FA3":
            continue
        r = run_arm(S, arm, keep=False)
        if r is None:
            results.setdefault("skipped", []).append(arm)
            continue
        sc = _score(S, r["tokens"])
        rf = run_arm(S, arm, T=T, keep=True)
        fm = forced_metrics(ref_logits, rf["logits"], T) if rf is not None else None
        emit_rows(S, card, args, r, 0, quality=dict(score=sc, dense_score=dense_score, dense_tokens=T), forced=fm)
        results[arm] = fm
        _after_arm_graphs(S, arm[:-5] if arm.endswith("_cold") else arm)
    return results


def card_timing(S, card, args, arms, reps):
    for arm in arms:
        run_arm(S, arm)
    for rep in range(reps):
        for arm in arms:
            r = run_arm(S, arm)
            if r is None:
                continue
            emit_rows(S, card, args, r, rep)


def card_validity(S, card, args, arms):
    return card_quality(S, card, args, arms, dense_repeat=True)


def card_microbench(S, args, lid_limit=None):
    G = S.G
    ph = MODS["ph"]
    xk = MODS["xk"]
    pairs, rows = [], []
    for lid, st in G.st.items():
        n = int(st.cld[0])
        nb, lo = S.sa.lo_of(n - 1)
        nblk = nb * 512 // BLOCK
        Q = st.qtail[:, -64:].float() * st.scaling
        K = st.Kd[0].permute(1, 0, 2)[:, :n]
        t0 = _now(); Kc = K.contiguous(); t_copy = _now() - t0; del Kc
        t0 = _now(); P_ref = MODS["stt"].block_mass_fast(Q, K, n - 1, nblk); top_ref = P_ref.topk(NSEL, 1).indices.sort(1).values
        t_ref = _now() - t0
        t0 = _now(); P_f = xk.block_mass_fused(Q, K, n - 1, nblk); top_f = P_f.topk(NSEL, 1).indices.sort(1).values
        t_fused = _now() - t0
        assert top_ref.shape == top_f.shape == (st.Hq, NSEL)
        for h in range(st.Hq):
            pairs.append((top_ref[h].tolist(), top_f[h].tolist()))
        rows.append(dict(layer=lid, n=n, copy_live_ms=t_copy, ref_with_copy_ms=t_ref, fused_with_copy_ms=t_fused,
                         identical_heads=int(sum(1 for a, b in zip(top_ref.tolist(), top_f.tolist()) if a == b))))
        if lid_limit is not None and len(rows) >= lid_limit:
            break
    gate = sel_ref.selector_identity_gate(pairs, threshold=0.98)
    with open(os.path.join(args.out, "CARD1-1_microbench.json"), "w", encoding="utf-8") as f:
        json.dump(dict(gate=gate, layers=rows, copy_scope="live length n, not buffer cap (H3 note)",
                       topin_tie_rule="torch topk, not the reference tie rule"), f, indent=1)
    return gate


def run_card(card, args, ph):
    mods = ph._import_backend()
    _IM = mods["torch"].inference_mode()
    _IM.__enter__()
    from pinpoint.engine import lean_cache
    from pinpoint.engine import graph_decode as qg
    from pinpoint.engine import pack as pk
    from pinpoint.engine import qwen_fastgen as fg
    from pinpoint.engine import step_timing as stt
    from pinpoint.engine import select_topin_kernel as xk
    mods.update(qg=qg, pk=pk, fg=fg, stt=stt, xk=xk)
    MODS.update(mods)
    MODS.update(ph=ph, qg=qg, pk=pk, fg=fg, stt=stt, xk=xk, xc=mods["xc"], ch=mods["ch"], pir=mods["pir"],
                sa=mods["sa"], hdr_s=ph.read_header(ph.SPEED_SCHEMA), hdr_q=ph.read_header(ph.QUALITY_SCHEMA))
    if card == "CARD1-2":
        raise ph.BlockedArm("CARD1-2 (captured-mass diagnostic) is not written in this build")
    d2 = card.startswith("D2")
    MEMLOG.update(path=os.path.join(args.out, f"{card}_memory.jsonl"), card=card, records=[], case_index=-1, case_id="")
    os.makedirs(args.out, exist_ok=True)
    open(MEMLOG["path"], "w", encoding="utf-8").close()
    open(os.path.join(args.out, f"{card}_holders.jsonl"), "w", encoding="utf-8").close()
    if d2:
        GA.bind(fg)
        _install_keep_dense_release()
    B = ph.Backend(mods, args.items, args.cases)
    S = Session(B, args.max_new, once=d2)
    cases = B.case_list()[: args.max_cases or None]
    card_arms = ph.CARDS[card]["arms"]
    if card == "CARD2-CAL":
        try:
            return calibrate_dense(S, cases, args)
        except torch.OutOfMemoryError as e:
            _oom_dump(S, e)
            raise
    if card == "CARD2-V":
        try:
            return validate_d2(S, cases, args)
        except torch.OutOfMemoryError as e:
            _oom_dump(S, e)
            raise
    if card == "CARD1-1":
        for case in cases:
            S.prefill(case)
            gate = card_microbench(S, args)
            print("CARD1-1 gate", gate, flush=True)
        return None
    if card == "CARD1-0":
        arms = [a for a in card_arms if a != "dense_FA3"]
        noise, allk = [], []
        for ci, case in enumerate(cases):
            MEMLOG["case_index"], MEMLOG["case_id"] = ci, f"{case['task']}|{case['doc_id']}"
            S.prefill(case)
            res = card_validity(S, card, args, arms)
            _mem("case_end")
            if "noise" in res:
                noise.append(res["noise"])
            if "AllKeys_packed_32K_k0" in res and res["AllKeys_packed_32K_k0"] is not None:
                allk.append(res["AllKeys_packed_32K_k0"])
        verdict = allkeys_summary(noise, allk)
        with open(os.path.join(args.out, "CARD1-0_allkeys_verdict.json"), "w", encoding="utf-8") as f:
            json.dump(dict(verdict=verdict, cases=len(cases), allkeys_cases=len(allk),
                           kl_floor_source="REVIEWER DECISION 4 not set: PENDING if reruns are bit-identical"), f, indent=1)
    elif card in ("CARD1-3", "CARD2-G"):
        arms = [a for a in card_arms if a != "dense_FA3"]
        for ci, case in enumerate(cases):
            MEMLOG["case_index"], MEMLOG["case_id"] = ci, f"{case['task']}|{case['doc_id']}"
            S.prefill(case)
            card_quality(S, card, args, arms)
            _mem("case_end")
    elif card == "CARD1-4":
        arms = ["dense_FA3"] + [a for a in card_arms if a != "dense_FA3"]
        for ci, case in enumerate(cases):
            MEMLOG["case_index"], MEMLOG["case_id"] = ci, f"{case['task']}|{case['doc_id']}"
            S.prefill(case)
            card_timing(S, card, args, arms, reps=args.reps)
            _mem("case_end")
    return None


def calibrate_dense(S, cases, args):
    path = os.path.join(args.out, "CARD2-CAL_dense.jsonl")
    with open(path, "w", encoding="utf-8"):
        pass
    for ci, case in enumerate(cases):
        MEMLOG["case_index"], MEMLOG["case_id"] = ci, f"{case['task']}|{case['doc_id']}"
        S.prefill(case)
        r = run_arm(S, "dense_FA3", keep=False)
        f1 = _score(S, r["tokens"])
        reply = S.B.tok.decode(r["tokens"], skip_special_tokens=True)
        row = dict(case_index=ci, case_id=case.get("case_id"), task=case["task"], doc_id=int(case["doc_id"]),
                   prompt_tokens=S.n0, answer_tokens=len(r["tokens"]), answer_cap=args.max_new,
                   f1_dense=f1, reply=reply)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[CARD2-CAL] case {ci} {case['task']} doc {case['doc_id']}: prompt {S.n0} tokens, "
              f"answer {len(r['tokens'])} tokens, dense item F1 {f1:.4f}", flush=True)
        _mem("case_end")
    f1s = [json.loads(l)["f1_dense"] for l in open(path, encoding="utf-8") if l.strip()]
    if f1s:
        mean = sum(f1s) / len(f1s)
        inside = 0.2 <= mean <= 0.95
        print(f"[CARD2-CAL] mean dense item F1 {mean:.4f} over {len(f1s)} cases; range 0.2-0.95: "
              f"{'INSIDE' if inside else 'OUTSIDE (reviewer decision)'}", flush=True)
    return None


VALIDATE_PAIRS =[("PinDec_reselect_k12", "PinDec_reselect_k12_G"),
                  ("Quest_page16_reselect_k12", "Quest_page16_reselect_k12_G")]


def _compare_traces(tr_e, tr_g):
    same, total = 0, 0
    for se, sg in zip(tr_e, tr_g):
        for a, b in zip(se, sg):
            eq = (a == b).all(dim=1)
            same += int(eq.sum())
            total += int(a.shape[0])
    return same, total


def _first_mismatch(tr_e, tr_g):
    for step, (se, sg) in enumerate(zip(tr_e, tr_g)):
        for layer, (a, b) in enumerate(zip(se, sg)):
            eq = (a == b).all(dim=1)
            if not bool(eq.all()):
                h = int((~eq).nonzero()[0, 0])
                return dict(step=step, layer=layer, head=h, n_heads_differ=int((~eq).sum()),
                            eager_keys=int(a.shape[1]), graph_keys=int(b.shape[1]),
                            eager_head=a[h, :8].tolist(), graph_head=b[h, :8].tolist())
    return None


def _trace_mass(S, G, graph):
    if getattr(S, "trace_mass", None) is None or not getattr(S, "trace_mass_on", False):
        return
    rows = []
    for st in G.st.values():
        if graph:
            P = GA.block_mass_dev(st._gq_qring, st.Kd[0], st.cld, st._gq_nblk)
        else:
            P = getattr(st, "_trace_P", None)
            if P is None:
                return
        rows.append(P.float().clone())
    S.trace_mass.append(rows)


def _block_masks(keys, nb):
    valid = keys >= 0
    blk = keys.clamp(min=0).long() // BLOCK
    cnt = torch.zeros(keys.shape[0], nb, dtype=torch.int32, device=keys.device)
    cnt.scatter_add_(1, blk, valid.int())
    return cnt > 0


def _block_compare(tr_e, tr_g, m_e, m_g, lo0):
    inter_tot = card_tot = heads_mis = heads_tot = keys_ge_lo0 = 0
    worst_rel, worst_abs, max_key = 0.0, 0.0, -1
    for step, (se, sg) in enumerate(zip(tr_e, tr_g)):
        for layer, (a, b) in enumerate(zip(se, sg)):
            max_key = max(max_key, int(b.max()))
            keys_ge_lo0 += int((b >= lo0).sum())
            Pg = m_g[step][layer].float()
            nb = int(Pg.shape[1])
            Pe = torch.full_like(Pg, float("-inf"))
            Pe[:, : m_e[step][layer].shape[1]] = m_e[step][layer].float()
            Me = _block_masks(a.long(), nb)
            Mg = _block_masks(b.long(), nb)
            inter_tot += int((Me & Mg).sum())
            card_tot += int(Me.sum())
            diff = (Me != Mg).any(1)
            heads_tot += int(diff.numel())
            for h in diff.nonzero()[:, 0].tolist():
                heads_mis += 1
                ea = torch.where(Me[h] & ~Mg[h], Pe[h], torch.full_like(Pe[h], float("-inf"))).sort(descending=True).values
                gb = torch.where(Mg[h] & ~Me[h], Pg[h], torch.full_like(Pg[h], float("-inf"))).sort(descending=True).values
                ok = torch.isfinite(ea) & torch.isfinite(gb)
                if not bool(ok.any()):
                    continue
                gap = float((ea[ok] - gb[ok]).abs().max())
                sel_mass = float(Pe[h][Me[h]].sum())
                worst_abs = max(worst_abs, gap)
                worst_rel = max(worst_rel, gap / max(sel_mass, 1e-12))
    return dict(overlap=inter_tot / float(max(card_tot, 1)), worst_swap_rel_mass=worst_rel,
                worst_swap_abs_mass=worst_abs, heads_differ=heads_mis, heads_total=heads_tot,
                max_key=max_key, lo0=int(lo0), keys_ge_lo0=keys_ge_lo0)


def _numeric_verdict(block, kl_graph, kl_noise):
    ok_overlap = block["overlap"] >= 0.995
    ok_swap = block["worst_swap_rel_mass"] <= 1e-3
    ok_kl = kl_graph <= kl_noise
    ok_stale = block["keys_ge_lo0"] == 0
    verdict = "NUMERICALLY_EQUIVALENT" if (ok_overlap and ok_swap and ok_kl and ok_stale) else "BUG"
    return dict(verdict=verdict, overlap_ok=ok_overlap, swap_ok=ok_swap, kl_ok=ok_kl, stale_ok=ok_stale)


def _max_logit_diff(a_list, b_list):
    m = 0.0
    for a, b in zip(a_list, b_list):
        m = max(m, float((a.float() - b.float()).abs().max()))
    return m


def validate_d2(S, cases, args):
    rows = {g: [] for _, g in VALIDATE_PAIRS}
    cmp = {g: dict(same=0, total=0, max_abs=0.0, trace_ok=True) for _, g in VALIDATE_PAIRS}
    cold_rows = []
    blocks = {g: [] for _, g in VALIDATE_PAIRS}
    for ci, case in enumerate(cases):
        MEMLOG["case_index"], MEMLOG["case_id"] = ci, f"{case['task']}|{case['doc_id']}"
        S.prefill(case)
        dense = run_arm(S, "dense_FA3", keep=True)
        T = dense["tokens"]
        dense2 = run_arm(S, "dense_FA3", T=T, keep=True)
        kl_noise = forced_metrics(dense["logits"], dense2["logits"], T)["kl_mean"]
        for eager, graphed in VALIDATE_PAIRS:
            S.trace, S.trace_mass = [], []
            S.trace_mass_on = graphed.startswith("PinDec")
            r_e = run_arm(S, eager, T=T, keep=True)
            tr_e, mass_e = S.trace, S.trace_mass
            S.trace, S.trace_mass = [], []
            r_g = run_arm(S, graphed, T=T, keep=True)
            tr_g, mass_g = S.trace, S.trace_mass
            S.trace, S.trace_mass, S.trace_mass_on = None, None, False
            same, total = _compare_traces(tr_e, tr_g)
            print(f"[CARD2-V] first mismatch {graphed} case {ci}: {_first_mismatch(tr_e, tr_g)}", flush=True)
            if mass_e and mass_g:
                blk = _block_compare(tr_e, tr_g, mass_e, mass_g, S.lo0)
            else:
                blk = dict(overlap=float("nan"), worst_swap_rel_mass=float("nan"), worst_swap_abs_mass=float("nan"),
                           heads_differ=0, heads_total=0,
                           max_key=max((int(x.max()) for se in tr_g for x in se), default=-1), lo0=int(S.lo0),
                           keys_ge_lo0=sum(int((x >= S.lo0).sum()) for se in tr_g for x in se))
            fm = forced_metrics(r_e["logits"], r_g["logits"], T)
            blocks[graphed].append(dict(case_index=ci, kl_graph_vs_eager=fm["kl_mean"], kl_p95=fm["kl_p95"],
                                        max_abs=fm["max_abs"], kl_fa3_noise=kl_noise, **blk))
            print(f"[CARD2-V] block {graphed} case {ci}: overlap {blk['overlap']:.6f} "
                  f"worst_swap_rel {blk['worst_swap_rel_mass']:.3e} heads_differ {blk['heads_differ']}/{blk['heads_total']} "
                  f"max_key {blk['max_key']} lo0 {blk['lo0']} keys>=lo0 {blk['keys_ge_lo0']} "
                  f"KL(graph||eager) {fm['kl_mean']:.3e} p95 {fm['kl_p95']:.3e} max_abs {fm['max_abs']:.3e} "
                  f"KL(FA3||FA3) {kl_noise:.3e}", flush=True)
            c = cmp[graphed]
            c["same"] += same
            c["total"] += total
            c["trace_ok"] = c["trace_ok"] and len(tr_e) == len(tr_g) and len(tr_g) > 0
            c["max_abs"] = max(c["max_abs"], _max_logit_diff(r_e["logits"], r_g["logits"]))
            rows[graphed].append(dict(case_index=ci, arm=graphed, cold=r_g["cold"],
                                      T_graph_capture_ms=r_g["capture_cold_ms"]))
            print(f"[CARD2-V] case {ci} {graphed}: steps {len(tr_g)} identical {same}/{total} "
                  f"cold {r_g['cold']} capture {r_g['capture_cold_ms']:.1f} ms", flush=True)
        name_c = VALIDATE_PAIRS[0][1] + "_cold"
        r_c = run_arm(S, name_c, T=T, keep=False)
        cold_rows.append(dict(case_index=ci, arm=name_c, cold=r_c["cold"], T_graph_capture_ms=r_c["capture_cold_ms"]))
        _mem("case_end")
    pairs_out = {}
    for eager, graphed in VALIDATE_PAIRS:
        c = cmp[graphed]
        frac = c["same"] / float(c["total"]) if c["total"] else 0.0
        ident = core.graph_eager_verdict(frac, c["max_abs"], n_compared=c["total"])
        ident["trace_ok"] = c["trace_ok"]
        if not c["trace_ok"]:
            ident["state"] = "FAIL"
        b = blocks[graphed]
        mb = [x for x in b if x["overlap"] == x["overlap"]]
        measured = bool(mb)
        agg = dict(overlap=min(x["overlap"] for x in mb) if measured else None,
                   worst_swap_rel_mass=max(x["worst_swap_rel_mass"] for x in mb) if measured else None,
                   measured_cases=len(mb), total_cases=len(b),
                   keys_ge_lo0=sum(x["keys_ge_lo0"] for x in b), max_key=max(x["max_key"] for x in b),
                   lo0=b[0]["lo0"] if b else -1)
        kl_g = sum(x["kl_graph_vs_eager"] for x in mb) / len(mb) if mb else float("inf")
        kl_n = sum(x["kl_fa3_noise"] for x in mb) / len(mb) if mb else 0.0
        num = _numeric_verdict(agg, kl_g, kl_n) if measured else dict(verdict="NOT_MEASURED_BLOCK_LEVEL",
                                                                          keys_ge_lo0_ok=agg["keys_ge_lo0"] == 0)
        pairs_out[graphed] = dict(vs_eager=eager, identity=ident, capture_once=core.capture_once_verdict(rows[graphed]),
                                  block_level=dict(per_case=b, aggregate=agg, kl_graph_vs_eager_mean=kl_g,
                                                   kl_fa3_noise_mean=kl_n, numeric_verdict=num))
        print(f"[CARD2-V] NUMERIC {graphed}: {num} aggregate {agg} KL_graph {kl_g:.3e} KL_noise {kl_n:.3e}", flush=True)
    cold_ok = bool(cold_rows) and all(r["cold"] and r["T_graph_capture_ms"] > 0 for r in cold_rows)
    mem = core.flat_memory_verdict(MEMLOG["records"])
    report = dict(card="CARD2-V", cases=len(cases), max_new=args.max_new, pairs=pairs_out,
                  cold_disclosure=dict(state="PASS" if cold_ok else "FAIL", arm=VALIDATE_PAIRS[0][1] + "_cold",
                                       rows=cold_rows),
                  flat_memory=mem, lcap=PACK_LCAP, reserved_budget_gb=RESERVED_BUDGET_GB)
    with open(os.path.join(args.out, "CARD2-V_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    checks = []
    for graphed, p in pairs_out.items():
        checks.append((f"identity {graphed}", p["identity"]["state"]))
        checks.append((f"capture once {graphed}", p["capture_once"]["state"]))
    checks.append(("cold variant charges capture each case", report["cold_disclosure"]["state"]))
    checks.append(("flat memory over cases", mem["state"]))
    all_pass = True
    for name, state in checks:
        print(f"[CARD2-V] {name}: {'PASS' if state == 'PASS' else 'FAIL' if state == 'FAIL' else state}", flush=True)
        all_pass = all_pass and state == "PASS"
    print("[CARD2-V] OVERALL " + ("PASS" if all_pass else "FAIL"), flush=True)
    return all_pass
