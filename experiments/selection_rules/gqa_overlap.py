import json, os, sys
import torch
torch.set_num_threads(3)
CAP = os.path.join(os.environ.get("PINPOINT_ROOT", "."), "cache_dump", "layer{L}.pt")
BLK, TOPK, SINK, LOCAL = 128, 96, 64, 2048
out = {}
for L in [int(x) for x in sys.argv[1].split(",")]:
    cap = torch.load(CAP.format(L=L), map_location="cpu", weights_only=False)
    K, Q, sc = cap["k"], cap["q"].float(), float(cap["scaling"])
    Hkv, N, D = K.shape
    Hq, NT = Q.shape[0], Q.shape[1]
    G = Hq // Hkv
    remN = N - NT - LOCAL
    nb = remN // BLK
    rows = {"union": [], "inter": [], "cov_own": [], "cov_union": []}
    for g in range(Hkv):
        Kg = K[g, :nb * BLK].float()
        sets, masses = [], []
        for h in range(g * G, (g + 1) * G):
            s = (Q[h] @ Kg.T) * sc
            s[:, :SINK] = float("-inf")
            p = torch.softmax(s, -1)
            bm = p.view(NT, nb, BLK).sum(-1)
            masses.append(bm)
            sets.append(bm.topk(TOPK, -1).indices)
        for t in range(NT):
            ss = [set(x[t].tolist()) for x in sets]
            u = set().union(*ss)
            it = set.intersection(*ss)
            rows["union"].append(len(u) / TOPK)
            rows["inter"].append(len(it) / TOPK)
            ui = torch.tensor(sorted(u))
            for k in range(G):
                tot = masses[k][t].sum()
                rows["cov_own"].append(float(masses[k][t][sets[k][t]].sum() / tot))
                rows["cov_union"].append(float(masses[k][t][ui].sum() / tot))
        del Kg
    r = {k: sum(v) / len(v) for k, v in rows.items()}
    u = torch.tensor(rows["union"])
    r["joint_p10_p50_p90"] = [float(u.quantile(q)) for q in (0.1, 0.5, 0.9)]
    r["G"] = G
    out[f"L{L}"] = r
    print(L, json.dumps(r), flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gqa_overlap.json"), "w"), indent=1)
print("DONE")
