import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
from pinpoint.runners import small_models_core as H

BLOCK = 128
N_TOP = 2
REC = {}


def install_recorder():
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def rec(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
        out, w = sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
        if REC.get("on") and query.shape[2] == 1:
            REC[module.layer_idx] = (query[0].float().clone(), key[0].float().clone(), value[0].float().clone(), scaling)
        return out, w
    AttentionInterface.register("sdpa", rec)


def build_M(model, li):
    tm = model.model
    nxt = tm.layers[li + 1]
    assert nxt.block_type == "linear_attention", nxt.block_type
    gdn = nxt.linear_attn
    Wqkv = gdn.in_proj_qkv.weight.float()
    Wv = Wqkv[-gdn.value_dim:]
    nw = nxt.input_layernorm.weight.float()
    g = torch.exp(-gdn.A_log.float().exp() * F.softplus(gdn.dt_bias.float()))
    rho = g ** 16
    scale = torch.sqrt(rho * 0.5).repeat_interleave(gdn.head_v_dim)
    Wo = tm.layers[li].self_attn.o_proj.weight.float()
    D = tm.layers[li].self_attn.head_dim
    return [(scale[:, None] * (Wv * nw[None, :])) @ Wo[:, h * D:(h + 1) * D] for h in range(Wo.shape[1] // D)]


def analyse(q, k, v, scaling, Ms, n_top=N_TOP):
    Hq, _, D = q.shape
    Hkv, T = k.shape[0], k.shape[1]
    G = Hq // Hkv
    nb = (T + BLOCK - 1) // BLOCK
    res = []
    for h in range(Hq):
        kk, vv = k[h // G], v[h // G]
        s = (kk @ q[h, 0]) * scaling
        p = torch.softmax(s, 0)
        pad = nb * BLOCK - T
        sp = F.pad(s, (0, pad), value=float("-inf")).view(nb, BLOCK)
        pp = F.pad(p, (0, pad)).view(nb, BLOCK)
        vp = F.pad(vv, (0, 0, 0, pad)).view(nb, BLOCK, D)
        m = pp.sum(1)
        ob = (pp[:, :, None] * vp).sum(1) / m.clamp_min(1e-30)[:, None]
        anchor = torch.zeros(nb, dtype=torch.bool); anchor[0] = True; anchor[-2:] = True
        cand = (~anchor).nonzero().flatten()
        mass_score = sp.amax(1)
        k_mass = cand[mass_score[cand].topk(n_top).indices]
        akeys = torch.zeros(T, dtype=torch.bool); akeys[:BLOCK] = True; akeys[-BLOCK:] = True
        pa = torch.softmax(s.masked_fill(~akeys, float("-inf")), 0)
        o_anchor = pa @ vv
        M = Ms[h]
        sa_score = m * (((ob - o_anchor[None, :]) @ M.T).norm(dim=1))
        k_sa = cand[sa_score[cand].topk(n_top).indices]

        def stats(sel):
            keep = akeys.clone()
            for b in sel.tolist():
                keep[b * BLOCK:min((b + 1) * BLOCK, T)] = True
            pk = torch.softmax(s.masked_fill(~keep, float("-inf")), 0)
            ok = pk @ vv
            o_full = p @ vv
            exact = float((M @ (ok - o_full)).norm())
            kept_blocks = set(sel.tolist()) | {0, nb - 2, nb - 1}
            bound = float(sum(m[b] * (M @ (ok - ob[b])).norm() for b in range(nb) if b not in kept_blocks))
            return exact, bound
        ex_m, bd_m = stats(k_mass); ex_s, bd_s = stats(k_sa)
        a, b = set(k_mass.tolist()), set(k_sa.tolist())
        res.append(dict(jac=len(a & b) / len(a | b), exact_mass=ex_m, exact_sa=ex_s, bound_mass=bd_m, bound_sa=bd_s))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True); ap.add_argument("--items", required=True); ap.add_argument("--n", type=int, default=3); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    install_recorder()
    m = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.float32, attn_implementation="sdpa").eval()
    model = H.Model(m, tok, "hybrid")
    for hk in model.hooks:
        hk.remove()
    Ms = {li: build_M(m, li) for li in model.full_layers if li + 1 < len(model.layer_types)}
    allr = []
    rows = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()][:a.n]
    for r in rows:
        t0 = time.time()
        ids = tok(r["prompt"], add_special_tokens=False).input_ids
        cache, lg0, P = H.prefill(model, ids)
        toks, _ = H.greedy(model, cache, lg0, P, 33)
        REC.clear(); REC["on"] = True
        model.forward(torch.tensor([[toks[32]]]), torch.full((1, 1), P + 32), cache)
        REC["on"] = False
        for li, (q, k, v, sc) in [(l, REC[l]) for l in sorted(x for x in REC if isinstance(x, int))]:
            if li not in Ms:
                continue
            for x in analyse(q, k, v, sc, Ms[li]):
                x.update(layer=li, case=r["case_id"]); allr.append(x)
        print(f"{r['case_id']} {time.time() - t0:.0f}s cells={len(allr)}", flush=True)
    jac = np.array([x["jac"] for x in allr])
    out = dict(cells=len(allr), n_prompts=len(rows), mean_jaccard=float(jac.mean()), frac_identical=float((jac == 1).mean()),
               mean_bound_mass=float(np.mean([x["bound_mass"] for x in allr])), mean_bound_sa=float(np.mean([x["bound_sa"] for x in allr])),
               mean_exact_mass=float(np.mean([x["exact_mass"] for x in allr])), mean_exact_sa=float(np.mean([x["exact_sa"] for x in allr])))
    out["bound_reduction"] = 1 - out["mean_bound_sa"] / out["mean_bound_mass"]
    out["exact_reduction"] = 1 - out["mean_exact_sa"] / out["mean_exact_mass"]
    out["per_cell_bound_reduction_median"] = float(np.median([1 - x["bound_sa"] / max(x["bound_mass"], 1e-30) for x in allr]))
    out["gate3_pass"] = bool(out["mean_jaccard"] <= 0.90 and out["bound_reduction"] >= 0.10)
    json.dump(dict(summary=out, cells=allr), open(a.out, "w"))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
