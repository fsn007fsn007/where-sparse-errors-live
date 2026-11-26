"""Runner for the small hybrid models (window experiment, factorial swap, linearised analysis)."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from pinpoint.runners import small_models_core as H


def log(msg):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


@torch.no_grad()
def row_invariance_check(model, bos):
    rs = np.random.RandomState(0)
    ids = ([bos] if bos is not None else []) + [int(x) for x in rs.randint(100, 5000, 400)]
    cache, lg0, P = H.prefill(model, ids)
    H.expand_cache(cache, 8)
    H.S.reset(); H.S.active = False
    worst = 0.0
    for s in range(6):
        h = model.forward(torch.tensor([[ids[s]]], device=model.device).expand(8, 1), torch.full((8, 1), P + s, dtype=torch.long, device=model.device), cache)
        worst = max(worst, float((h.float() - h[0:1].float()).abs().max()))
    return worst


def sanity_nll(model, text):
    ids = model.tok(text, add_special_tokens=False).input_ids
    bos = getattr(model.tok, "bos_token_id", None)
    if model.kind == "nemo" and bos is not None:
        ids = [bos] + ids
    x = torch.tensor([ids], device=model.device)
    with torch.no_grad():
        h = model.tm(input_ids=x, use_cache=False).last_hidden_state
        lg = model.logits(h)[0, :-1]
    return float(torch.nn.functional.cross_entropy(lg, x[0, 1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["hybrid", "nemo"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--select", default="0/1")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--no-state", action="store_true")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    H.install_attention()
    H.install_recorders(a.kind)
    m = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=getattr(torch, a.dtype), attn_implementation="sdpa").to(dev).eval()
    model = H.Model(m, tok, a.kind)
    bos = tok.bos_token_id if a.kind == "nemo" else None
    os.makedirs(a.out, exist_ok=True)
    si, sn = [int(x) for x in a.shard.split("/")]
    pa, pb = [int(x) for x in a.select.split("/")]
    nll = sanity_nll(model, "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome.")
    inv = row_invariance_check(model, bos) if dev.type == "cuda" else -1
    import gc; gc.collect()
    torch.cuda.empty_cache() if dev.type == "cuda" else None
    log(f"model {a.model_dir} kind={a.kind} layers={len(model.layer_types)} full={model.full_layers} lin={len(model.lin_layers)} eos={model.eos_ids} dev={dev} sanity_nll={nll:.3f} row_invariance={inv}")
    if nll > 6.0:
        log("FATAL sanity NLL > 6: weights probably not loaded correctly"); sys.exit(7)
    json.dump({"row_invariance_max_abs_diff": inv, "sanity_nll": nll, "full_layers": model.full_layers, "lin_layers": model.lin_layers, "eos_ids": model.eos_ids,
               "groups": [(g, list(v)) for g, v in H.lin_groups(model)], "kernels": os.environ.get("SWAP_KERNELS", "0")}, open(os.path.join(a.out, f"_env_{pa}of{pb}_{si}of{sn}.json"), "w"))
    rows = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    mine = [r for i, r in enumerate(rows) if i % pb == pa]
    for ri, r in enumerate(mine):
        if ri % sn != si:
            continue
        cid = r["case_id"]
        if os.path.exists(os.path.join(a.out, cid + ".json")):
            continue
        ids = tok(r["prompt"], add_special_tokens=False).input_ids
        if bos is not None:
            ids = [bos] + ids
        t0 = time.time()
        log(f"item {cid} P={len(ids)}")
        res, meta, snaps = H.run_item(model, ids, seed=int(r["case_seed"]) & 0x7FFFFFFF, log=log, track_state=not a.no_state)
        names = list(res.keys())
        sn_arr = {}
        for d, dd in snaps.items():
            for k, v in dd.items():
                sn_arr[f"snap{d}_{k}"] = v
        np.savez_compressed(os.path.join(a.out, cid + ".npz"), names=np.array(names),
                            e=np.stack([res[n]["e"] for n in names]).astype(np.float32), kl=np.stack([res[n]["kl"] for n in names]).astype(np.float32),
                            flip=np.stack([res[n]["flip"] for n in names]), lp=np.stack([res[n]["lp"] for n in names]).astype(np.float32), **sn_arr)
        pre = max(float(res[n]["e"][:H.INJ].max()) for n in names)
        meta.update(case_id=cid, family=r["family"], ctx=r["ctx"], kind=a.kind, prompt_tokens=len(ids), pre_inj_max_e=pre,
                    ctrl_dev=max(float(res["control"]["e"].max()), res["control"].get("ctrl_dev", 0.0), res["clean"].get("ctrl_dev", 0.0)),
                    elapsed_s=time.time() - t0, inv_check=inv, arms={n: res[n]["arm"] for n in names},
                    first_tokens=tok.decode(meta["tokens"][:24]))
        tmp = os.path.join(a.out, cid + ".json.tmp")
        json.dump(meta, open(tmp, "w"), default=lambda o: list(o) if isinstance(o, tuple) else str(o))
        os.replace(tmp, os.path.join(a.out, cid + ".json"))
        log(f"done {cid} {time.time() - t0:.0f}s natural_len={meta['natural_len']} pre_inj_max_e={pre:.3g} ctrl_dev={meta['ctrl_dev']:.3g} fd_trig={meta['fd_trig']}")
        torch.cuda.empty_cache() if dev.type == "cuda" else None
    log("ALL ITEMS DONE")


if __name__ == "__main__":
    main()
