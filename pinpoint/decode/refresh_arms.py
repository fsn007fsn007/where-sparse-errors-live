"""PinKV/PinDec arm definitions: arm-name parsing, refresh schedule, pinned step and refresh step."""
from __future__ import annotations

import json
import os
import re

SINK, BLOCK = 4, 128
PINQ_MODE = "refresh_pinq"
PULSE_MODE = "refresh_pulse"
DENSE_MODE = "fa3dense"
RSEL_MODE = "rsel_G"
KEY_PIN = "pack_PinDec_k12"
KEY_PINQ = "refresh_pinq"
KEY_PULSE = "refresh_pulse"
KEY_RSEL = "step_PinDec_reselect_k12_G"
DEFAULT_D4 = (47, 51, 55, 59)
DEFAULT_D8 = (35, 39, 43, 47, 51, 55, 59, 63)
CONTROL_ARMS = ("dense_FA3", "PinDec_k12", "PinDec_reselect_k12_G")
DEFAULT_ARMS = CONTROL_ARMS + ("pulse_R16", "refresh_R16", "refresh_R24", "hybrid_D4", "hybrid_D8", "patch_sweep")
CONTROL_EXPECT = dict(dense=0.88, pinned=0.08, reselect=0.92)


def parse_arm(name):
    if name in CONTROL_ARMS:
        return "control", None
    if name == "patch_sweep":
        return "patch", None
    if name == "refresh_pool":
        return "pool", None
    m = re.fullmatch(r"(pulse|refresh)_R(\d+)", name)
    if m and int(m.group(2)) >= 1:
        return m.group(1), int(m.group(2))
    m = re.fullmatch(r"hybrid_D(\d+)", name)
    if m and int(m.group(1)) >= 1:
        return "hybrid", int(m.group(1))
    raise ValueError(f"unknown REFRESH arm {name!r}")


def event_step(j, R):
    return R is not None and R >= 1 and j >= R and j % R == 0


def step_kind(kind, j, R):
    if kind == "refresh" and event_step(j, R):
        return "refresh"
    if kind == "pulse" and event_step(j, R):
        return "pulse"
    return "pin"


def schedule(kind, n_steps, R):
    return [step_kind(kind, j, R) for j in range(n_steps)]


def event_indices(kind, n_steps, R):
    return [j for j in range(n_steps) if step_kind(kind, j, R) != "pin"]


def parse_layers(text, valid=None):
    if text is None:
        return []
    out = []
    for tok in re.split(r"[,\s]+", str(text).strip()):
        if not tok:
            continue
        if not re.fullmatch(r"\d+", tok):
            raise ValueError(f"bad layer id {tok!r} in {text!r}")
        v = int(tok)
        if v not in out:
            out.append(v)
    if valid is not None:
        vs = set(valid)
        bad = [v for v in out if v not in vs]
        if bad:
            raise ValueError(f"layer ids {bad} are not full-attention layers {sorted(vs)}")
    return out


def hybrid_layers(which, cli=None, env=None, valid=None):
    default = {4: DEFAULT_D4, 8: DEFAULT_D8}[which]
    text = cli if cli else (env if env else None)
    lay = parse_layers(text, valid) if text else list(default)
    if valid is not None:
        parse_layers(",".join(map(str, lay)), valid)
    if len(lay) != which and text:
        raise ValueError(f"hybrid_D{which} needs {which} layers, got {len(lay)}: {lay}")
    return lay


def hybrid_modes(all_ids, dense_ids, pack_mode, dense_mode=DENSE_MODE):
    ds = set(dense_ids)
    unknown = ds - set(all_ids)
    if unknown:
        raise ValueError(f"dense layers {sorted(unknown)} not in the full-attention layer list")
    return {lid: (dense_mode if lid in ds else pack_mode) for lid in all_ids}


def uniform_modes(all_ids, mode):
    return {lid: mode for lid in all_ids}


def graph_keys(kind, dense_ids=()):
    if kind == "pulse":
        return {"pin": KEY_PIN, "pulse": KEY_PULSE}
    if kind == "refresh":
        return {"pin": KEY_PINQ, "refresh": KEY_RSEL}
    if kind == "hybrid":
        return {"pin": "refresh_hyb_" + "-".join(str(x) for x in dense_ids)}
    return {"pin": KEY_PIN}


def first_div(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def median(xs):
    return pct(xs, 50)


def refresh_stats(sparse_step_ms, kinds, bytes_per_event):
    base = median([t for t, k in zip(sparse_step_ms, kinds) if k == "pin"])
    ev = [(j, t) for j, (t, k) in enumerate(zip(sparse_step_ms, kinds)) if k == "refresh"]
    E = [t - base for _, t in ev] if base is not None else []
    return dict(refresh_count=len(ev), refresh_steps=[j for j, _ in ev], refresh_step_ms=[t for _, t in ev],
                pinned_step_median_ms=base, E_ms=E, E_mean_ms=mean(E), E_p95_ms=pct(E, 95),
                bytes_written_per_event=bytes_per_event, bytes_written_total=bytes_per_event * len(ev))


def pulse_stats(sparse_step_ms, kinds):
    base = median([t for t, k in zip(sparse_step_ms, kinds) if k == "pin"])
    ev = [(j, t) for j, (t, k) in enumerate(zip(sparse_step_ms, kinds)) if k == "pulse"]
    extra = [t - base for _, t in ev] if base is not None else []
    return dict(pulse_count=len(ev), pulse_steps=[j for j, _ in ev], pulse_step_ms=[t for _, t in ev],
                pinned_step_median_ms=base, pulse_extra_ms=extra, pulse_extra_mean_ms=mean(extra))


def pack_bytes_per_refresh(n_layers, Hq, width, dh, dv, elem_bytes=2):
    return int(n_layers) * int(Hq) * int(width) * (int(dh) + int(dv)) * int(elem_bytes)


def patch_variants(layer_ids):
    out = [dict(name="pinned_all", dense_layers=[], ref=True), dict(name="dense_all", dense_layers=list(layer_ids), ref=True)]
    out += [dict(name=f"dense_L{lid}", dense_layers=[lid], ref=False, layer=lid) for lid in layer_ids]
    return out


def logit_margin(logits, dense_token):
    ld = float(logits[dense_token])
    others = [float(x) for i, x in enumerate(logits) if i != dense_token]
    return ld - max(others)


def patch_record(variant, tok, dense_tok, pinned_tok, margin, pinned_logit_gap=None, ms=None):
    return dict(variant=variant["name"], layer=variant.get("layer"), dense_layers=variant["dense_layers"], ref=variant["ref"],
                token=int(tok), equals_dense=bool(int(tok) == int(dense_tok)), equals_pinned=bool(int(tok) == int(pinned_tok)),
                dense_token_margin=margin, pinned_logit_gap=pinned_logit_gap, ms=ms)


def rank_layers(records):
    rows = [r for r in records if not r["ref"]]
    rows.sort(key=lambda r: (not r["equals_dense"], -(r["dense_token_margin"] if r["dense_token_margin"] is not None else -1e30)))
    return [dict(layer=r["layer"], restores=r["equals_dense"], margin=r["dense_token_margin"]) for r in rows]


def divergence_for_sweep(pinned_tokens, dense_tokens, k_warm, override=None):
    f = override if override is not None else first_div(pinned_tokens, dense_tokens)
    if f is None or f < 0:
        return None, "pinned and dense answers are identical: no divergence to patch"
    if f <= k_warm:
        return None, f"divergence index {f} is inside the dense warm-up (k={k_warm})"
    if f >= len(dense_tokens):
        return None, f"divergence index {f} is beyond the dense answer ({len(dense_tokens)} tokens)"
    return int(f), None


def control_check(rows):
    by = {x["arm"]: x for x in rows if x.get("kind") == "arm" and "item_f1" in x and "error" not in x}
    d, p, rs = (by.get(a, {}).get("item_f1") for a in CONTROL_ARMS)
    bad = (d is None or rs is None or p is None or d < 0.80 or rs < 0.80 or p > 0.30)
    return dict(expect=CONTROL_EXPECT, dense=d, pinned=p, reselect=rs, CONTROLS_NOT_REPRODUCED=bool(bad))


def target_check(rows):
    by = {x["arm"]: x for x in rows if x.get("kind") == "arm" and "item_f1" in x and "error" not in x}
    dn = by.get("dense_FA3")
    out = {}
    if not dn:
        return out
    for a, x in by.items():
        if a == "dense_FA3" or "ms_per_token_warm" not in x:
            continue
        sp_w = dn["ms_per_token_warm"] / x["ms_per_token_warm"] if x["ms_per_token_warm"] else None
        sp_c = dn["ms_per_token"] / x["ms_per_token"] if x["ms_per_token"] else None
        within = x["item_f1"] >= dn["item_f1"] - 0.10 and x["item_f1"] >= 0.78
        out[a] = dict(item_f1=x["item_f1"], within_0p10_of_dense=bool(within), no_run_on=not x["hit_cap"],
                      speedup_warm=sp_w, speedup_charged=sp_c, faster_1p10=bool(sp_w is not None and sp_w >= 1.10),
                      TARGET_MET=bool(within and not x["hit_cap"] and sp_w is not None and sp_w >= 1.10))
    return out


def append_row(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _L():
    from pinpoint.decode import gpu_loops as L
    return L


def install(ch):
    if getattr(ch.BStateHybrid, "_refresh_on", False):
        return
    import torch
    L = _L()
    pack_mode = L.MODS["pk"].MODE
    prev = ch.BStateHybrid.step

    def _dispatch(self, q, k, v):
        m = self.mode
        if m == PINQ_MODE:
            qn = (q[0].float() * self.scaling)[:, None, :]
            self._gq_qring.copy_(torch.cat([self._gq_qring[:, 1:], qn], 1))
            self.mode = pack_mode
            try:
                return prev(self, q, k, v)
            finally:
                self.mode = m
        if m == PULSE_MODE:
            s = self.clp.long()
            self.Kp[self.arh, s, 0] = k[0].repeat_interleave(self.G, 0)
            self.Vp[self.arh, s, 0] = v[0].repeat_interleave(self.G, 0)
            self.clp.add_(1)
            self.mode = DENSE_MODE
            try:
                return prev(self, q, k, v)
            finally:
                self.mode = m
        return prev(self, q, k, v)

    ch.BStateHybrid.step = _dispatch
    ch.BStateHybrid._refresh_on = True


def _capture(S, key, modes):
    L = _L()
    G, pir = S.G, S.pir
    if key in S.graphs:
        t0 = L._now()
        pir.ensure_graph(G, S.graphs, key)
        return L._now() - t0, 0.0, False
    for lid, st in G.st.items():
        st.mode = modes[lid]
    rings = [st._gq_qring.clone() for st in G.st.values()]
    t0 = L._now(); snap = pir.snapshot(G); snap_ms = L._now() - t0
    G.graph = None
    t0 = L._now(); pir.ensure_graph(G, S.graphs, key); cap = L._now() - t0
    L._mem("after_capture", key)
    t0 = L._now(); pir.restore(G, snap); snap_ms += L._now() - t0
    for st, r in zip(G.st.values(), rings):
        st._gq_qring.copy_(r)
    del snap, rings
    return cap, snap_ms, True


def _prepare(S, pre=None):
    L = _L()
    G = S.G
    ph = L.MODS["ph"]
    S.cold_force = False
    k = ph.arm_plan("PinDec_k12", S.max_new)["warm_k"]
    d1 = L.dense_part(S, k + 1)
    toksA = d1["tokens"]
    if len(toksA) < k + 1 or toksA[-1] in S.eos:
        return None
    n_cur = int(next(iter(G.st.values())).cld[0])
    L.PINPOINT.check_warmup(S.n0, k, n_cur)
    ctx = dict(k=k, d1=d1, toksA=toksA, sw=toksA[-1], cap_ms=0.0, cap_cold_ms=0.0, cap_warm_ms=0.0, switch_ms=0.0)
    if pre is not None:
        pre(ctx)
    sel, sel_ms, topin_ms = L._select_once(S, "question_pinned", "PinDec_k12", S.lo0)
    L.ACC["pack_ms"] = 0.0
    t0 = L._now()
    S.qg.fill_pack(G, sel, S.n0, S.max_new + 16)
    ctx.update(sel_ms=sel_ms, topin_ms=topin_ms, pack_ms=L._now() - t0)
    return ctx


def _account(ctx, cap, snap_ms, cold):
    ctx["switch_ms"] += snap_ms
    if cold:
        ctx["cap_cold_ms"] += cap
    else:
        ctx["cap_warm_ms"] += cap


def run_pin_family(S, arm, kind, R=None, dense_ids=()):
    L = _L()
    G, pir = S.G, S.pir
    GA = L.GA
    pack_mode = L.MODS["pk"].MODE
    ids = list(G.st)
    keys = graph_keys(kind, dense_ids)

    def pre(ctx):
        if kind == "refresh":
            for st in G.st.values():
                GA.setup_arm(st, S.lo0, RSEL_MODE)
            _account(ctx, *_capture(S, KEY_RSEL, uniform_modes(ids, RSEL_MODE)))

    ctx = _prepare(S, pre)
    if ctx is None:
        return None
    if kind == "refresh":
        for st in G.st.values():
            GA.setup_arm(st, S.lo0, RSEL_MODE)
    if kind == "pulse":
        modes = {"pin": uniform_modes(ids, pack_mode), "pulse": uniform_modes(ids, PULSE_MODE)}
    elif kind == "refresh":
        modes = {"pin": uniform_modes(ids, PINQ_MODE), "refresh": uniform_modes(ids, RSEL_MODE)}
    elif kind == "hybrid":
        modes = {"pin": hybrid_modes(ids, dense_ids, pack_mode)}
    else:
        raise ValueError(kind)
    for sk, key in keys.items():
        if sk == "refresh":
            continue
        _account(ctx, *_capture(S, key, modes[sk]))
    tokens, step_ms, kinds = list(ctx["toksA"]), [], []
    cur = ctx["sw"]
    j = 0
    while len(tokens) < S.max_new and tokens[-1] not in S.eos:
        sk = step_kind(kind, j, R)
        pir.ensure_graph(G, S.graphs, keys[sk])
        d = L._decode(G, cur, 2, eos=S.eos, timed=True)
        new = d["tokens"][1:]
        if not new:
            break
        tokens += new
        step_ms += [x * 1e3 for x in d["times"]]
        kinds.append(sk)
        cur = new[-1]
        j += 1
    for st in G.st.values():
        st.mode = DENSE_MODE
    sparse_tokens = len(tokens) - (ctx["k"] + 1)
    r = dict(tokens=tokens, route="sparse", sparse_tokens=sparse_tokens, sparse_ran=1 if sparse_tokens >= 1 else 0,
             dense_warm_ms=sum(ctx["d1"]["times"]), decode_sparse_ms=sum(step_ms), select_ms=ctx["sel_ms"], topin_ms=ctx["topin_ms"],
             pack_ms=ctx["pack_ms"], switch_ms=ctx["switch_ms"], capture_cold_ms=ctx["cap_cold_ms"],
             capture_warm_ms=ctx["cap_warm_ms"], step_ms=ctx["d1"]["times"] + step_ms, sparse_step_ms=step_ms,
             step_kinds=kinds, kind=kind, R=R, dense_layers=list(dense_ids), graph_keys=keys)
    if kind == "refresh":
        st0 = next(iter(G.st.values()))
        width = L.core.PACK_WIDTH
        r["refresh"] = refresh_stats(step_ms, kinds, pack_bytes_per_refresh(len(ids), st0.Hq, width, st0.dh, st0.dv,
                                                                           st0.Kd.element_size()))
    if kind == "pulse":
        r["pulse"] = pulse_stats(step_ms, kinds)
    return r


def run_patch_sweep(S, pinned_tokens, dense_tokens, f):
    L = _L()
    import torch
    G, pir = S.G, S.pir
    pack_mode = L.MODS["pk"].MODE
    ids = list(G.st)
    ctx = _prepare(S)
    if ctx is None:
        raise RuntimeError("patch sweep: answer ended inside the warm-up")
    k = ctx["k"]
    if f <= k:
        raise RuntimeError(f"patch sweep: divergence index {f} <= warm-up {k}")
    modes = uniform_modes(ids, pack_mode)
    _account(ctx, *_capture(S, KEY_PIN, modes))
    for st in G.st.values():
        st.mode = pack_mode
    d = L._decode(G, ctx["sw"], f - k, eos=None, timed=False, forced=list(pinned_tokens[k:]))
    prefix = ctx["toksA"] + d["tokens"][1:]
    if [int(x) for x in prefix] != [int(x) for x in pinned_tokens[:f]]:
        raise RuntimeError("patch sweep: forced pinned prefix does not match the pinned tokens")
    cur = int(pinned_tokens[f - 1])
    snap = pir.snapshot(G)
    dtok, ptok = int(dense_tokens[f]), int(pinned_tokens[f])
    recs = []
    G.graph = None
    for var in patch_variants(ids):
        pir.restore(G, snap)
        for lid, st in G.st.items():
            st.mode = DENSE_MODE if lid in var["dense_layers"] else pack_mode
        G.tok[0] = cur
        t0 = L._now()
        G.step()
        ms = L._now() - t0
        tok = int(G.tok[0])
        lg = G.logits_out[0].float()
        margin = logit_margin(lg.cpu().tolist(), dtok)
        gap = float(lg[ptok] - lg[dtok])
        recs.append(patch_record(var, tok, dtok, ptok, margin, gap, ms))
    pir.restore(G, snap)
    del snap
    for st in G.st.values():
        st.mode = DENSE_MODE
    torch.cuda.empty_cache()
    base = next(r for r in recs if r["variant"] == "pinned_all")
    return dict(divergence_step=int(f), dense_token=dtok, pinned_token=ptok, records=recs, ranking=rank_layers(recs),
                eager_pinned_reproduces_pinned_token=bool(base["token"] == ptok),
                restoring_layers=[r["layer"] for r in recs if not r["ref"] and r["equals_dense"]],
                capture_cold_ms=ctx["cap_cold_ms"], switch_ms=ctx["switch_ms"])


def run_refresh_pool(S, *a, **kw):
    return None
