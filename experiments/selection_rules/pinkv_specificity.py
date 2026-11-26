import json
import os
import time

import torch

torch.set_num_threads(3)

STATE_DIR = os.path.join(os.environ.get("PINPOINT_ROOT", "."), "block_statistics")
RESULT_JSON = os.path.join(os.environ.get("PINPOINT_ROOT", "."), "pinkv_specificity_results.json")
LAYERS = [47, 51]
RING, REFRESH, FIRST = 64, 16, 63
HKV, G = 4, 6
K_PER_HEAD = 96
PACKED_PER_GROUP = G * K_PER_HEAD

METHODS = [
    "a_perhead96",
    "c_union",
    "sum_Ueq",
    "max_Ueq",
    "sum_96",
    "max_96",
    "sum_576",
    "max_576",
]


def load_state(L):
    return torch.load(os.path.join(STATE_DIR, f"state_L{L}.pt"), map_location="cpu", weights_only=False)


def block_mass(st, t):
    Sb, mrow, lse0, tl = st["Sb"], st["mrow"], st["lse0"], st["tl"]
    rows = slice(t - RING + 1, t + 1)
    Z = torch.logaddexp(lse0[rows], torch.logsumexp(tl[rows][:, :, : t + 1], -1))
    return (Sb[rows] * torch.exp(mrow[rows] - Z)[:, :, None]).sum(0)


def topin_mask(score, k):
    idx = torch.topk(score, k, dim=-1).indices
    m = torch.zeros(score.shape, dtype=torch.bool)
    m.scatter_(1, idx, True)
    return m


def prefix_mask(score, k_rows):
    order = torch.argsort(score, dim=-1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(score.shape[1]).expand_as(order))
    return rank < k_rows[:, None]


def select(method, Pt, nbr):
    if method == "a_perhead96":
        m = topin_mask(Pt, K_PER_HEAD)
        return m, torch.full((HKV,), float(PACKED_PER_GROUP))
    if method == "c_union":
        a = topin_mask(Pt, K_PER_HEAD)
        union = a.view(HKV, G, nbr).any(1)
        return union.repeat_interleave(G, 0), union.sum(-1).double()
    agg, size = method.split("_")
    S = Pt.view(HKV, G, nbr)
    score = S.sum(1) if agg == "sum" else S.max(1).values
    if size == "Ueq":
        a = topin_mask(Pt, K_PER_HEAD)
        kg = a.view(HKV, G, nbr).any(1).sum(-1)
        mg = prefix_mask(score, kg)
        blocks = kg.double()
    else:
        k = int(size) if int(size) <= nbr else nbr
        mg = topin_mask(score, k)
        blocks = torch.full((HKV,), float(k))
    return mg.repeat_interleave(G, 0), blocks


def run_layer(L):
    st = load_state(L)
    T, Hq, nbr = st["T"], st["Hq"], st["nbr"]
    assert Hq == HKV * G, (Hq, HKV, G)
    steps = list(range(FIRST, T, REFRESH))
    print(f"L{L}: T={T} Hq={Hq} nbr={nbr} refresh steps={len(steps)}", flush=True)
    per = {m: {"mean": [], "min": [], "frac_ge_a": [], "blocks": [], "sel_ms": []} for m in METHODS}
    distinct_U, tot_mean = [], []
    for t in steps:
        Pt = block_mass(st, t)
        tot = Pt.sum(-1).clamp_min(1e-30)
        tot_mean.append(tot.mean().item())
        mask_a, _ = select("a_perhead96", Pt, nbr)
        cap_a = (Pt * mask_a).sum(-1) / tot
        _, U = select("c_union", Pt, nbr)
        distinct_U.append(U.tolist())
        for m in METHODS:
            select(m, Pt, nbr)
            t0 = time.perf_counter()
            mask, blocks = select(m, Pt, nbr)
            dt = (time.perf_counter() - t0) * 1000.0
            cap = (Pt * mask).sum(-1) / tot
            d = per[m]
            d["mean"].append(cap.mean().item())
            d["min"].append(cap.min().item())
            d["frac_ge_a"].append((cap >= cap_a - 1e-12).double().mean().item())
            d["blocks"].append(blocks.tolist())
            d["sel_ms"].append(dt)
    return {
        "steps": steps,
        "tot_block_mass_mean": tot_mean,
        "U": distinct_U,
        "per": per,
    }


def summarize(runs):
    rows = {}
    all_U = []
    for L, r in runs.items():
        all_U += [u for step in r["U"] for u in step]
    for m in METHODS:
        means, worst_head, worst_single, frac, blocks, ms = [], [], [], [], [], []
        for L, r in runs.items():
            d = r["per"][m]
            means += d["mean"]
            worst_head += d["min"]
            frac += d["frac_ge_a"]
            ms += d["sel_ms"]
            blocks += [b for step in d["blocks"] for b in step]
        rows[m] = {
            "mean_captured": sum(means) / len(means),
            "worst_head_mean_over_steps": sum(worst_head) / len(worst_head),
            "worst_single_head_step": min(worst_head),
            "frac_heads_ge_a": sum(frac) / len(frac),
            "blocks_per_group_mean": sum(blocks) / len(blocks),
            "sel_ms_mean": sum(ms) / len(ms),
            "n_samples": len(means),
        }
    return rows, all_U


def per_layer_table(runs):
    out = {}
    for L, r in runs.items():
        out[L] = {}
        for m in METHODS:
            d = r["per"][m]
            out[L][m] = {
                "mean_captured": sum(d["mean"]) / len(d["mean"]),
                "worst_head_mean_over_steps": sum(d["min"]) / len(d["min"]),
                "worst_single_head_step": min(d["min"]),
                "frac_heads_ge_a": sum(d["frac_ge_a"]) / len(d["frac_ge_a"]),
            }
    return out


def main():
    runs = {}
    for L in LAYERS:
        runs[L] = run_layer(L)
    rows, all_U = summarize(runs)
    U_mean = sum(all_U) / len(all_U)
    print(f"\nDistinct blocks read per KV group per refresh (U_g): mean {U_mean:.1f}, min {min(all_U):.0f}, max {max(all_U):.0f}")
    print(f"Packed per-head bytes per group: {PACKED_PER_GROUP} block reads (6 x 96)")
    print(f"Blocks-to-distinct ratio packed/U: {PACKED_PER_GROUP / U_mean:.2f}x")
    print("\nPOOLED (both layers, all refresh steps)")
    print(f"{'method':<12}{'blocks/grp':>11}{'mean cap':>10}{'worst-hd':>10}{'worst1':>9}{'>=a frac':>10}{'sel ms':>9}")
    for m in METHODS:
        r = rows[m]
        print(f"{m:<12}{r['blocks_per_group_mean']:>11.1f}{r['mean_captured']:>10.4f}{r['worst_head_mean_over_steps']:>10.4f}"
              f"{r['worst_single_head_step']:>9.4f}{r['frac_heads_ge_a']:>10.4f}{r['sel_ms_mean']:>9.3f}")
    pl = per_layer_table(runs)
    print("\nPER LAYER")
    for L in LAYERS:
        print(f"L{L}")
        for m in METHODS:
            r = pl[L][m]
            print(f"  {m:<12}mean {r['mean_captured']:.4f} worst-hd {r['worst_head_mean_over_steps']:.4f} "
                  f"worst1 {r['worst_single_head_step']:.4f} >=a {r['frac_heads_ge_a']:.4f}")
    for L in LAYERS:
        ts = runs[L]["tot_block_mass_mean"]
        print(f"L{L} total block mass per head (excl. sinks/tail), mean over refresh steps: {sum(ts)/len(ts):.4f}")
    out = {"rows_pooled": rows, "per_layer": {str(k): v for k, v in pl.items()}, "U_mean": U_mean,
           "U_min": min(all_U), "U_max": max(all_U),
           "n_refresh_steps": {str(L): len(runs[L]["steps"]) for L in LAYERS}}
    os.makedirs(os.path.dirname(RESULT_JSON), exist_ok=True)
    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("\nwrote", RESULT_JSON)


if __name__ == "__main__":
    main()
