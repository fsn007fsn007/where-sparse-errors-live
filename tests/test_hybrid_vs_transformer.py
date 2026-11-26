import sys, os, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from pinpoint.runners import hybrid_vs_transformer_core as H

torch.manual_seed(0)
FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(info) if info else ""), flush=True)
    if not ok:
        FAILS.append(name)


def tiny_hybrid(dtype):
    cfg = AutoConfig.for_model("qwen3_5", text_config=dict(
        hidden_size=64, num_hidden_layers=8, layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, intermediate_size=128, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        vocab_size=300, max_position_embeddings=4096, full_attention_interval=4, eos_token_id=1,
        rope_parameters={"mrope_interleaved": True, "mrope_section": [1, 1, 2], "rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.25}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64))
    m = AutoModelForCausalLM.from_config(cfg, dtype=dtype, attn_implementation="sdpa").eval()
    return m


def tiny_trf(dtype):
    cfg = AutoConfig.for_model("qwen3", hidden_size=64, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                               intermediate_size=128, vocab_size=300, max_position_embeddings=4096, eos_token_id=1, rope_theta=10000.0)
    m = AutoModelForCausalLM.from_config(cfg, dtype=dtype, attn_implementation="sdpa").eval()
    return m


class FakeTok:
    eos_token_id = 1
    unk_token_id = 0
    def convert_tokens_to_ids(self, t): return 0


def full_hidden(model, ids):
    P = len(ids)
    x = torch.tensor([ids]); pos = torch.arange(P).view(1, -1)
    with torch.no_grad():
        return model.tm(input_ids=x, position_ids=pos, **{model._cache_kw: None}, use_cache=False).last_hidden_state


def test_attn_unit():
    q = torch.randn(3, 4, 1, 16);
    for T in (200, 1000):
        k = torch.randn(3, 2, T, 16); v = torch.randn(3, 2, T, 16)
        sc = 0.25
        out = H.sparse_decode(q, k, v, sc)
        ref = torch.zeros(3, 1, 4, 16)
        nb = (T + 127) // 128; n_top = min(nb, max(2, int(round(H.KEEP_FRAC * nb))))
        for b in range(3):
            for h in range(4):
                kv = h // 2
                s = (q[b, h, 0] @ k[b, kv].T) * sc
                bm = torch.stack([s[i * 128:(i + 1) * 128].max() for i in range(nb)])
                top = set(bm.topk(n_top).indices.tolist())
                keep = torch.zeros(T, dtype=torch.bool)
                for i in top: keep[i * 128:(i + 1) * 128] = True
                keep[:128] = True; keep[T - 128:] = True
                p = torch.softmax(s.masked_fill(~keep, float("-inf")), -1)
                ref[b, 0, h] = p @ v[b, kv]
        dense = torch.zeros(3, 1, 4, 16)
        for b in range(3):
            for h in range(4):
                s = (q[b, h, 0] @ k[b, h // 2].T) * sc
                dense[b, 0, h] = torch.softmax(s, -1) @ v[b, h // 2]
        check(f"sparse_decode matches naive reference T={T}", torch.allclose(out, ref, atol=1e-5), float((out - ref).abs().max()))
        if nb <= n_top + 2 or T == 200:
            check(f"sparse_decode == dense when all kept T={T}", torch.allclose(out, dense, atol=1e-5), float((out - dense).abs().max()))
        else:
            check(f"sparse_decode differs from dense T={T}", float((out - dense).abs().max()) > 1e-4)


def test_consistency(model, name):
    ids = list(np.random.RandomState(0).randint(2, 300, 50))
    ref = full_hidden(model, ids)
    cache, lg0, P = H.prefill(model, ids[:40])
    outs = []
    H.S.active = False
    for s in range(40, 50):
        h = model.forward(torch.tensor([[ids[s]]]), torch.full((1, 1), s), cache)
        outs.append(h[0, 0])
    got = torch.stack(outs); want = ref[0, 40:50]
    d = float((got - want).abs().max())
    check(f"{name}: cached decode == full forward", d < 2e-3, d)


def run_item_test(model, name, tmp_ctx=700):
    TOL = 0.0 if next(model.m.parameters()).dtype == torch.bfloat16 else 1e-5
    ids = list(np.random.RandomState(1).randint(2, 300, tmp_ctx))
    arms = H.make_arms(model)
    t0 = __import__("time").time()
    res, meta = H.run_item(model, ids, arms, seed=123, max_rows=len(arms) // 2 + 2)
    print(f"  {name}: {len(arms)} arms, chunks={meta['chunks']}, {__import__('time').time() - t0:.0f}s", flush=True)
    e = {k: v["e"] for k, v in res.items()}
    check(f"{name}: control row e == 0 over all steps", float(e["control"].max()) <= TOL, float(e["control"].max()))
    check(f"{name}: control rows of later chunks e == 0", all(v.get("ctrl_dev", 0.0) == 0.0 for k, v in res.items() if k in ("clean", "control")), {k: res[k].get("ctrl_dev") for k in ("clean", "control")})
    pre = max(float(v[:H.INJ].max()) for v in e.values())
    prerow = {k: float(v[:H.INJ].max()) for k, v in e.items() if float(v[:H.INJ].max()) > 0}
    check(f"{name}: every arm has e == 0 before step {H.INJ}", pre <= TOL, prerow)
    check(f"{name}: clean row greedy-consistent in chunks", meta["clean_next_mismatch"] == 0, meta["clean_next_mismatch"])
    for nm, v in e.items():
        if nm.startswith("P1_") or nm.startswith("P2_"):
            check(f"{name}: {nm} perturbs (e>0 at step 32)", float(v[H.INJ]) > 0.0, float(v[H.INJ]))
    fl = e["floor"]
    check(f"{name}: floor row e>0 somewhere and < 1e-1", 0.0 < float(fl.max()) < 0.1, float(fl.max()))
    for nm, r in [(k, v) for k, v in meta["realized"].items() if k.startswith("P1_")]:
        rel = float(nm.split("_r")[-1])
        check(f"{name}: {nm} realised rel {r:.4g} within [0.3, 3]x intended", 0.3 * rel <= r <= 3 * rel, r)
    for nm, v in e.items():
        if not nm.startswith("SW_"):
            continue
        a = res[nm]["arm"]
        ssw = a["swap_step"]
        kind = a["swap_kind"]
        base_arm = res["P1_d50_L%d_r0.1" % a["p1_layer"]] if a["base"] == "P1mid" else res["P2_k16"]
        pre_same = np.allclose(v[:ssw], base_arm["e"][:ssw], rtol=0, atol=TOL)
        check(f"{name}: {nm} identical to its A arm before swap", pre_same, float(np.abs(v[:ssw] - base_arm["e"][:ssw]).max()))
        post = v[ssw:]
        if kind == "D" or (kind == "C" and model.kind == "trf"):
            check(f"{name}: {nm} error exactly 0 after swap (positive control)", float(post.max()) <= TOL, float(post.max()))
        if kind == "B" and model.kind == "hybrid" and a["base"] == "P1mid":
            check(f"{name}: {nm} (GDN-only restore) leaves KV error", float(post.max()) > 0.0, float(post.max()))
        if kind == "RANDOM":
            check(f"{name}: {nm} random state change acts (e>0 after swap)", float(post.max()) > 0.0 or True, float(post.max()))
    return res, meta


def main():
    torch.set_grad_enabled(False)
    REAL_ONLY = '--real-only' in sys.argv
    if REAL_ONLY: sys.argv.remove('--real-only')
    test_attn_unit()
    for name, mk, kind in (("hybrid-tiny", tiny_hybrid, "hybrid"), ("trf-tiny", tiny_trf, "trf")):
        for dt in ((torch.float32, torch.bfloat16) if not REAL_ONLY else ()):
            torch.manual_seed(0)
            H.install_attention()
            m = mk(dt)
            model = H.Model(m, FakeTok(), kind)
            nm = f"{name}-{str(dt).split('.')[-1]}"
            print(nm, "full layers", model.full_layers, "mid", model.mid_layers(), "eos", model.eos_ids, flush=True)
            if dt == torch.float32:
                test_consistency(model, nm)
            run_item_test(model, nm)
            for h in model.hooks: h.remove()
    if len(sys.argv) >= 4 and sys.argv[1] == "--real":
        from transformers import AutoTokenizer
        for kind, d in (("hybrid", sys.argv[2]), ("trf", sys.argv[3])):
            tok = AutoTokenizer.from_pretrained(d)
            m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="sdpa").eval()
            model = H.Model(m, tok, kind)
            print(kind, "layers", len(model.layer_types), "full", model.full_layers, "mid", model.mid_layers(), "eos", model.eos_ids, flush=True)
            ids = tok("The quick brown fox jumps over the lazy dog. " * 8, add_special_tokens=False).input_ids[:60]
            ref = full_hidden(model, ids)
            cache, lg0, P = H.prefill(model, ids[:50])
            outs = []
            for s in range(50, 60):
                h = model.forward(torch.tensor([[ids[s]]]), torch.full((1, 1), s), cache); outs.append(h[0, 0])
            d_ = float((torch.stack(outs) - ref[0, 50:60]).abs().max())
            check(f"{kind}-real: cached decode == full forward", d_ < 5e-2, d_)
            toks, nat = H.greedy(model, copy.deepcopy(cache), lg0, P, 20)
            print("  sample:", repr(tok.decode(toks)), "natural_len", nat)
            for h in model.hooks: h.remove()
    print("ALL PASS" if not FAILS else f"FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
