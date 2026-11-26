import json, os, sys
import torch
torch.set_num_threads(3)
SAVED = os.path.join(os.environ.get("PINPOINT_ROOT", "."), "saved")
OUT = os.path.join(os.environ.get("PINPOINT_ROOT", "."), "block_statistics")
SCALE, BLK, SINK, RING = 0.0625, 128, 4, 64
BUDGETS = [1, 2, 4, 8, 16, 96]


def state(L):
    cache = os.path.join(OUT, f"state_L{L}.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    K = torch.load(os.path.join(SAVED, f"remote_keys_L{L}_fp16.pt"), map_location="cpu", weights_only=False)["keys"].float()
    qd = torch.load(os.path.join(SAVED, "dense_decode_queries_fp16.pt"), map_location="cpu", weights_only=False)
    Q = (qd[L].float() * SCALE).to(torch.bfloat16).float()
    T, Hq, D = Q.shape
    Hkv, Nr, _ = K.shape
    G = Hq // Hkv
    N0 = Nr - T
    nbr = N0 // BLK
    Kb = K.to(torch.bfloat16).float()
    del K
    Sb = torch.empty(T, Hq, nbr); mrow = torch.empty(T, Hq); lse0 = torch.empty(T, Hq); tl = torch.empty(T, Hq, T)
    for t in range(T):
        for g in range(Hkv):
            Lg = (Q[t, g * G:(g + 1) * G] @ Kb[g].T).to(torch.bfloat16).float()
            base = Lg[:, :N0]
            m = base.max(-1).values
            e = torch.exp(base - m[:, None]); e[:, :SINK] = 0.0
            Sb[t, g * G:(g + 1) * G] = e[:, :nbr * BLK].view(G, nbr, BLK).sum(-1)
            mrow[t, g * G:(g + 1) * G] = m
            lse0[t, g * G:(g + 1) * G] = torch.logsumexp(base, -1)
            tl[t, g * G:(g + 1) * G] = Lg[:, N0:]
        if t % 50 == 0:
            print(L, "state", t, flush=True)
    st = dict(Sb=Sb, mrow=mrow, lse0=lse0, tl=tl, T=T, Hq=Hq, nbr=nbr)
    os.makedirs(OUT, exist_ok=True)
    torch.save(st, cache)
    return st


def main(L):
    st = state(L)
    Sb, mrow, lse0, tl, T, Hq, nbr = (st[k] for k in ("Sb", "mrow", "lse0", "tl", "T", "Hq", "nbr"))
    P = {}
    for t in range(RING - 1, T):
        rows = torch.arange(t - RING + 1, t + 1)
        Z = torch.logaddexp(lse0[rows], torch.logsumexp(tl[rows][:, :, :t + 1], -1))
        P[t] = (Sb[rows] * torch.exp(mrow[rows] - Z)[:, :, None]).sum(0)
    top = lambda x, k: torch.argsort(-x, dim=-1, stable=True)[:, :k]
    ratio = lambda Pt, sel, ex: (torch.gather(Pt, 1, sel).sum(-1) / torch.gather(Pt, 1, ex).sum(-1))
    t_first = RING - 1
    res = {}
    for k in BUDGETS:
        acc = {}
        def add(n, v):
            acc.setdefault(n, []).append(v)
        once = top(P[t_first], k)
        for t in range(t_first + 1, T):
            Pt = P[t]; ex = top(Pt, k)
            r_once = ratio(Pt, once, ex)
            add("pinned_once_mean", r_once.mean().item()); add("pinned_once_worst_head", r_once.min().item())
            for R in (4, 16, 64):
                t0 = t_first + ((t - t_first) // R) * R
                r = ratio(Pt, top(P[t0], k), ex)
                add(f"stale_R{R}_mean", r.mean().item()); add(f"stale_R{R}_worst_head", r.min().item())
                for name, size in ((f"pool4x", 4 * k), (f"pool8x", 8 * k), ("pool384", 384)):
                    if R != 64 and name != "pool384":
                        continue
                    pool = top(P[t0], size)
                    sel = torch.gather(pool, 1, top(torch.gather(Pt, 1, pool), k))
                    rp = ratio(Pt, sel, ex)
                    add(f"{name}_Rfull{R}_mean", rp.mean().item()); add(f"{name}_Rfull{R}_worst_head", rp.min().item())
        res[f"k{k}"] = {n: {"mean": sum(v) / len(v), "min_step": min(v)} for n, v in acc.items()}
        print(L, k, json.dumps({n: round(v["mean"], 4) for n, v in res[f"k{k}"].items() if n.endswith("_mean")}), flush=True)
    json.dump(res, open(os.path.join(OUT, f"pool_budget_L{L}.json"), "w"), indent=1)
    print(L, "DONE", flush=True)


if __name__ == "__main__":
    for L in [int(x) for x in sys.argv[1].split(",")]:
        main(L)
