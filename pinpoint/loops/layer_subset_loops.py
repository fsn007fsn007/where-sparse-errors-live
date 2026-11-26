"""Loops that keep a subset of the full-attention layers dense."""
from __future__ import annotations

import json

N_FIRST, N_LAST = 12, 4
ARMS = ("P0", "P1", "P2", "P3")
DENSE_MODE = "fa3dense"


def split_ids(ids):
    s = sorted(ids)
    if len(s) != N_FIRST + N_LAST:
        raise ValueError(f"expected {N_FIRST + N_LAST} full-attention layers, got {len(s)}: {s}")
    return s[:N_FIRST], s[N_FIRST:]


def dense_ids_of(arm, ids):
    first, last = split_ids(ids)
    if arm == "P0":
        return []
    if arm == "P1":
        return list(last)
    if arm == "P2":
        return list(first)
    if arm == "P3":
        return list(first) + list(last)
    raise ValueError(arm)


def pin_ids_of(arm, ids):
    d = set(dense_ids_of(arm, ids))
    return [l for l in sorted(ids) if l not in d]


def layer_modes(ids, dense_ids, other_mode, dense_mode=DENSE_MODE):
    ds = set(dense_ids)
    unknown = ds - set(ids)
    if unknown:
        raise ValueError(f"dense layers {sorted(unknown)} not in the layer list")
    return {lid: (dense_mode if lid in ds else other_mode) for lid in ids}


def graph_keys_of(arm, key_pin, key_refresh, dense_key=DENSE_MODE):
    if arm == "P0":
        return {"pin": key_pin, "refresh": key_refresh}
    if arm == "P3":
        return {"pin": dense_key, "refresh": dense_key}
    return {"pin": f"lsub_{arm}_pin", "refresh": f"lsub_{arm}_ref"}


def make_plan(arm, ids, plan_step, sep):
    if not pin_ids_of(arm, ids):
        return lambda spec, j, last, cur, ntok: ("pin", "no_pindec_layers")
    return lambda spec, j, last, cur, ntok: plan_step(spec, j, last, cur, ntok, sep)


def check_layers_vs_config(ids, cfg_path):
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    lt = tc.get("layer_types")
    out = dict(session_ids=sorted(ids), config_ids=None, equal=None, n_layers=tc.get("num_hidden_layers"))
    if lt:
        cid = [i for i, t in enumerate(lt) if t == "full_attention"]
        out.update(config_ids=cid, equal=(cid == sorted(ids)))
    elif tc.get("full_attention_interval"):
        n, k = int(tc["num_hidden_layers"]), int(tc["full_attention_interval"])
        cid = [i for i in range(n) if (i + 1) % k == 0]
        out.update(config_ids=cid, equal=(cid == sorted(ids)))
    return out


def first_mismatch(a, b):
    a, b = [int(x) for x in a], [int(x) for x in b]
    fd = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if fd is not None:
        return fd
    return None if len(a) == len(b) else min(len(a), len(b))


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


def step_stats(rows, warm_ms):
    pin = [x["ev_ms"] for x in rows if x["kind"] == "pin"]
    ref = [x["ev_ms"] for x in rows if x["kind"] == "refresh"]
    allms = [x["ev_ms"] for x in rows]
    return dict(n_steps=len(rows), n_pin=len(pin), n_refresh=len(ref),
                steady_p50=pct(pin, 50), steady_p90=pct(pin, 90), steady_mean=(sum(pin) / len(pin) if pin else None),
                refresh_p50=pct(ref, 50), refresh_p90=pct(ref, 90), refresh_steps_j=[x["j"] for x in rows if x["kind"] == "refresh"],
                refresh_ms=ref, loop_total_ms=sum(allms), warm_total_ms=sum(warm_ms), warm_p50=pct(warm_ms, 50),
                decode_total_ms=sum(allms) + sum(warm_ms))


def run_loop(DG, S, spec, ctx, keys, cap_n, plan, ensure_graph, torch, use_events, pir):
    return DG.sparse_loop(S, spec, ctx, keys, cap_n, plan, ensure_graph, torch, use_events, pir=pir, guard_ids=None)
