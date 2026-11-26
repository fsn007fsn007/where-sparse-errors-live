"""Runner for the hybrid-versus-Transformer error-dynamics experiment."""
import argparse, json, os, sys, time, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from pinpoint.runners import hybrid_vs_transformer_core as H


def log(msg, fh=None):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)


def rows_for(model, P, free_gb_reserve=3.0):
    if model.device.type != "cuda":
        return 40
    free, _ = torch.cuda.mem_get_info()
    n_full = len(model.full_layers)
    cfg = model.cfg
    hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    per_tok = 2 * n_full * cfg.num_key_value_heads * hd * 2
    kv_row = (P + H.NSTEPS) * per_tok
    avail = free - free_gb_reserve * 2 ** 30 - (P + H.NSTEPS) * per_tok * 2
    rows = int(avail // (kv_row * 1.35))
    return max(4, min(40, rows))


def row_invariance_check(model):
    rs = np.random.RandomState(0)
    ids = [int(x) for x in rs.randint(100, 5000, 400)]
    cache, lg0, P = H.prefill(model, ids)
    H.expand_cache(cache, 8)
    H.S.reset(); H.S.active = False
    worst = 0.0
    for s in range(6):
        h = model.forward(torch.tensor([[ids[s]]], device=model.device).expand(8, 1), torch.full((8, 1), P + s, dtype=torch.long, device=model.device), cache)
        worst = max(worst, float((h.float() - h[0:1].float()).abs().max()))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["hybrid", "trf"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--shard", default="0/1", help="i/n: this process handles items with index %% n == i (parallel processes on one host; CPU launch-bound hybrid decode)")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    H.install_attention()
    m = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=getattr(torch, a.dtype), attn_implementation="sdpa").to(dev).eval()
    model = H.Model(m, tok, a.kind)
    os.makedirs(a.out, exist_ok=True)
    log(f"model {a.model_dir} kind={a.kind} layers={len(model.layer_types)} full={model.full_layers} lin={len(model.lin_layers)} mid={model.mid_layers()} eos={model.eos_ids} dev={dev}")
    inv = row_invariance_check(model) if dev.type == "cuda" else -1
    si0 = int(a.shard.split("/")[0])
    log(f"row_invariance_max_abs_diff={inv}")
    json.dump({"row_invariance_max_abs_diff": inv, "mid_layers": model.mid_layers(), "full_layers": model.full_layers, "eos_ids": model.eos_ids},
              open(os.path.join(a.out, f"_env{si0}.json"), "w"))
    for fn in a.items:
        rows = [json.loads(l) for l in open(fn, encoding="utf-8") if l.strip()]
        if a.limit:
            rows = rows[:a.limit]
        si, sn = [int(x) for x in a.shard.split("/")]
        for ri, r in enumerate(rows):
            if ri % sn != si:
                continue
            cid = r["case_id"]
            if os.path.exists(os.path.join(a.out, cid + ".json")):
                continue
            ids = tok(r["prompt"], add_special_tokens=False).input_ids
            t0 = time.time()
            mr = a.max_rows or rows_for(model, len(ids))
            arms = H.make_arms(model)
            log(f"item {cid} P={len(ids)} arms={len(arms)} max_rows={mr}")
            res, meta = H.run_item(model, ids, arms, seed=int(r["case_seed"]) & 0x7FFFFFFF, max_rows=mr, log=lambda s: log(s))
            names = list(res.keys())
            np.savez_compressed(os.path.join(a.out, cid + ".npz"), names=np.array(names),
                                e=np.stack([res[n]["e"] for n in names]).astype(np.float32), kl=np.stack([res[n]["kl"] for n in names]).astype(np.float32),
                                flip=np.stack([res[n]["flip"] for n in names]), lp=np.stack([res[n]["lp"] for n in names]).astype(np.float32))
            pre = max(float(res[n]["e"][:H.INJ].max()) for n in names)
            meta.update(case_id=cid, family=r["family"], ctx=r["ctx"], kind=a.kind, prompt_tokens=len(ids), arms={n: res[n]["arm"] for n in names},
                        pre_inj_max_e=pre, ctrl_dev=max(float(res["control"]["e"].max()), res["control"].get("ctrl_dev", 0.0), res["clean"].get("ctrl_dev", 0.0)),
                        elapsed_s=time.time() - t0, inv_check=inv)
            tmp = os.path.join(a.out, cid + ".json.tmp")
            json.dump(meta, open(tmp, "w")); os.replace(tmp, os.path.join(a.out, cid + ".json"))
            log(f"done {cid} {time.time() - t0:.0f}s natural_len={meta['natural_len']} pre_inj_max_e={pre:.3g} ctrl_dev={meta['ctrl_dev']:.3g} mismatch={meta['clean_next_mismatch']}")
            torch.cuda.empty_cache() if dev.type == "cuda" else None
    log("ALL ITEMS DONE")


if __name__ == "__main__":
    main()
