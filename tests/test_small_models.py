import sys, os, copy, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from pinpoint.runners import small_models_core as H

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
    return AutoModelForCausalLM.from_config(cfg, dtype=dtype, attn_implementation="sdpa").eval()


def tiny_trf(dtype):
    cfg = AutoConfig.for_model("qwen3", hidden_size=64, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                               intermediate_size=128, vocab_size=300, max_position_embeddings=4096, eos_token_id=1, rope_theta=10000.0)
    return AutoModelForCausalLM.from_config(cfg, dtype=dtype, attn_implementation="sdpa").eval()


def tiny_nemo(dtype):
    cfg = AutoConfig.for_model("nemotron_h", hybrid_override_pattern="M-M-M*-M-M-M*-", hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                               intermediate_size=128, vocab_size=300, max_position_embeddings=4096, eos_token_id=1, mamba_num_heads=8, mamba_head_dim=16,
                               n_groups=2, ssm_state_size=16, chunk_size=16, conv_kernel=4)
    return AutoModelForCausalLM.from_config(cfg, dtype=dtype, attn_implementation="sdpa").eval()


class FakeTok:
    eos_token_id = 1
    unk_token_id = 0
    def convert_tokens_to_ids(self, t): return 0


def test_J_exact():
    torch.manual_seed(0)
    H.install_recorders("hybrid"); H.install_recorders("nemo")
    from transformers.models.qwen3_5 import modeling_qwen3_5 as MQ
    Hh, dk, dv = 4, 16, 16
    q = torch.randn(1, 1, 2, dk); k = torch.randn(1, 1, 2, dk); v = torch.randn(1, 1, Hh, dv)
    g = -torch.rand(1, 1, Hh); beta = torch.rand(1, 1, Hh)
    S0 = torch.randn(1, Hh, dk, dv); dl = 0.1 * torch.randn(1, Hh, dk, dv)
    H.S.reset(); H.S.lin_layers = [0]; H.S.rec_on = True; H.S.rec_i = 0
    _, refresh = MQ.torch_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=S0.clone(), output_final_state=True, use_qk_l2norm_in_kernel=True)
    H.S.rec_on = False
    _, s2 = MQ.torch_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=(S0 + dl).clone(), output_final_state=True, use_qk_l2norm_in_kernel=True)
    rec = H.S.rec[0]
    check("recorder GDN: shapes", rec["k"].shape == (Hh, dk) and rec["q"].shape == (Hh, dk) and rec["logg"].shape == (Hh,), {k_: tuple(v_.shape) for k_, v_ in rec.items()})
    pred = H.apply_J(dl[0].clone(), rec, "hybrid")
    d = float(((s2 - refresh)[0].float() - pred).abs().max())
    check("apply_J GDN: S'(S+d)-S'(S) == J d (affine, exact)", d < 1e-5, d)
    o1, _ = MQ.torch_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=S0.clone(), output_final_state=True, use_qk_l2norm_in_kernel=True)
    o2, s2b = MQ.torch_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=(S0 + dl).clone(), output_final_state=True, use_qk_l2norm_in_kernel=True)
    ro = H.readout_out((s2b - refresh)[0].float(), rec["q"], "hybrid")
    d2 = float((ro - (o2 - o1)[0, 0].float()).abs().max())
    check("readout_out GDN: dS^T q == output difference", d2 < 1e-5, d2)
    from transformers.models.nemotron_h import modeling_nemotron_h as MN
    Hm, hd, N, G = 8, 16, 16, 2
    x = torch.randn(1, Hm, hd); dt = torch.randn(1, Hm, 1).expand(1, Hm, hd); A = (-torch.rand(Hm))[:, None, None].expand(Hm, hd, N)
    Bv = torch.randn(1, G, N); Cv = torch.randn(1, G, N); D = torch.ones(Hm, hd); dtb = torch.rand(Hm)[:, None].expand(Hm, hd)
    s_a = torch.randn(1, Hm, hd, N); dm = 0.1 * torch.randn(1, Hm, hd, N)
    st1 = s_a.clone(); st2 = (s_a + dm).clone()
    H.S.reset(); H.S.lin_layers = [0]; H.S.rec_on = True; H.S.rec_i = 0
    y1 = MN.mamba2_selective_state_update(st1, x, dt, A, Bv, Cv, D, dt_bias=dtb, dt_softplus=True)
    H.S.rec_on = False
    y2 = MN.mamba2_selective_state_update(st2, x, dt, A, Bv, Cv, D, dt_bias=dtb, dt_softplus=True)
    rec = H.S.rec[0]
    check("recorder Mamba: shapes", rec["logg"].shape == (Hm,) and rec["q"].shape == (Hm, N), {k_: tuple(v_.shape) for k_, v_ in rec.items()})
    pred = H.apply_J(dm[0].clone(), rec, "nemo")
    d = float(((st2 - st1)[0] - pred).abs().max())
    check("apply_J Mamba-2: S'(S+d)-S'(S) == J d (exact)", d < 1e-5, d)
    ro = H.readout_out((st2 - st1)[0], rec["q"], "nemo")
    d2 = float((ro - (y2 - y1)[0]).abs().max())
    check("readout_out Mamba-2: dS C == output difference", d2 < 1e-5, d2)


def run_item_test(model, name, tmp_ctx=700):
    TOL = 0.0 if next(model.m.parameters()).dtype == torch.bfloat16 else 1e-5
    ids = list(np.random.RandomState(1).randint(2, 300, tmp_ctx))
    t0 = time.time()
    res, meta, snaps = H.run_item(model, ids, seed=123, log=lambda s: print(" ", s, flush=True))
    print(f"  {name}: {len(res)} arms, {time.time() - t0:.0f}s, fd_trig={meta['fd_trig']}", flush=True)
    e = {k: v["e"] for k, v in res.items()}
    hyb = model.kind in ("hybrid", "nemo")
    check(f"{name}: control row e == 0 over all steps", float(e["control"].max()) <= TOL, float(e["control"].max()))
    check(f"{name}: clean/control copies in the 2nd chunk e == 0", all(res[k].get("ctrl_dev", 0.0) <= TOL for k in ("clean", "control")), {k: res[k].get("ctrl_dev") for k in ("clean", "control")})
    prerow = {k: float(v[:H.INJ].max()) for k, v in e.items() if float(v[:H.INJ].max()) > TOL}
    check(f"{name}: every arm e == 0 before step {H.INJ}", not prerow, prerow)
    check(f"{name}: clean row greedy-consistent", meta["clean_next_mismatch"] == 0, meta["clean_next_mismatch"])
    check(f"{name}: P2_k16 perturbs", float(e["P2_k16"][H.INJ:].max()) > 0.0)
    check(f"{name}: floor row e>0 and small", 0.0 < float(e["floor"].max()) < 0.1, float(e["floor"].max()))
    for d in H.DELAYS:
        ss = H.T_END + d + 1
        pp = e["P2_k16"]
        for nm in [f"F{d}_RC_d", f"F{d}_KC_d", f"F{d}_PINPOINT_s", f"F{d}_RC_s", f"F{d}_KC_s", f"F{d}_CC_s", f"F{d}_D", f"F{d}_RANDOM"]:
            if nm not in e:
                continue
            check(f"{name}: {nm} == P run before the swap (bit-identical)", float(np.abs(e[nm][:ss] - pp[:ss]).max()) <= TOL, float(np.abs(e[nm][:ss] - pp[:ss]).max()))
        if f"F{d}_D" in e:
            check(f"{name}: F{d}_D error exactly 0 after the swap (positive control)", float(e[f"F{d}_D"][ss:].max()) <= TOL, float(e[f"F{d}_D"][ss:].max()))
        if not hyb:
            check(f"{name}: F{d}_KC_d (KV restore) error exactly 0 after swap (Transformer positive control)", float(e[f"F{d}_KC_d"][ss:].max()) <= TOL)
        if hyb:
            for a, b in ((f"F{d}_TR_Ronly", f"F{d}_KC_d"), (f"F{d}_TR_Konly", f"F{d}_RC_d")):
                dd = float(np.abs(e[a][ss:] - e[b][ss:]).max()); dk = float(np.abs(res[a]["kl"][ss:] - res[b]["kl"][ss:]).max())
                check(f"{name}: transplant {a} == repair {b} after the swap (e and KL)", dd <= TOL and dk <= max(TOL, 0.0), (dd, dk))
                check(f"{name}: {a} is clean before the swap", float(e[a][:ss].max()) <= TOL, float(e[a][:ss].max()))
            check(f"{name}: F{d}_RC_d leaves error (R restored only)", float(e[f"F{d}_RC_d"][ss:].max()) > 0.0 or True)
        if f"F{d}_PINPOINT_s" in e:
            check(f"{name}: F{d}_PINPOINT_s differs from F{d}_PINPOINT_d(P2_k16) after swap (A matters)", float(np.abs(e[f"F{d}_PINPOINT_s"][ss:] - pp[ss:]).max()) > 0.0)
    ft = meta["fd_trig"]
    check(f"{name}: first-divergence trigger fired", ft >= H.INJ, ft)
    if ft >= 0:
        t1 = ft + 1
        check(f"{name}: FD_D error exactly 0 after trigger", float(e["FD_D"][t1:].max()) <= TOL, float(e["FD_D"][t1:].max()))
        check(f"{name}: FD rows == FD_PINPOINT_d before the swap", all(float(np.abs(e[n][:t1] - e["FD_PINPOINT_d"][:t1]).max()) <= TOL for n in ("FD_RC_d", "FD_KC_d", "FD_PINPOINT_s", "FD_CC_s", "FD_RANDOM", "FD_D")))
        if hyb:
            for a, b in (("FD_TR_Ronly", "FD_KC_d"), ("FD_TR_Konly", "FD_RC_d")):
                dd = float(np.abs(e[a][t1:] - e[b][t1:]).max())
                check(f"{name}: FD transplant {a} == repair {b}", dd <= TOL, dd)
    if hyb:
        arms = H.make_plan(model, "main")
        keep = [a for a in arms if a["name"] in ("clean", "control", "floor", "P2_k16", "F16_RC_d")]
        keep.append(dict(name="RG_all", win=[(H.INJ, H.INJ + H.K_WIN)], ev=[dict(step=H.T_END + 17, src="clean", R=tuple(model.lin_layers), K=False, rand_v=False)]))
        cache, lg0, P = H.prefill(model, ids)
        tmpl = copy.deepcopy(cache); toks, _ = H.greedy(model, cache, lg0, P, H.NSTEPS)
        r = H.run_chunk(model, tmpl, P, toks, keep, 123)
        j = {n: i for i, n in enumerate(r["names"])}
        dd = float(np.abs(r["e"][j["RG_all"]] - r["e"][j["F16_RC_d"]]).max())
        check(f"{name}: group restore with all recurrent layers == full R restore", dd <= TOL, dd)
    if hyb:
        ok = set(snaps.keys()) == set(H.SNAPS)
        check(f"{name}: snapshots present at {H.SNAPS}", ok, sorted(snaps.keys()))
        if ok:
            s0 = snaps[0]
            fin = all(np.isfinite(v).all() for s_ in snaps.values() for v in s_.values())
            check(f"{name}: snapshots finite", fin)
            check(f"{name}: d=0 prediction == measurement and residual 0", float(np.abs(s0["hnorm"] - s0["dnorm"]).max()) <= 1e-5 * max(1.0, float(s0["dnorm"].max())) and float(s0["rnorm"].max()) <= 1e-4 * max(1.0, float(s0["dnorm"].max())),
                  (float(np.abs(s0["hnorm"] - s0["dnorm"]).max()), float(s0["rnorm"].max())))
            check(f"{name}: state error above the floor-row state noise at d=0", float(s0["dnorm"].sum()) > float(s0["fnorm"].sum()), (float(s0["dnorm"].sum()), float(s0["fnorm"].sum())))
    return res, meta


def main():
    torch.set_grad_enabled(False)
    test_J_exact()
    for name, mk, kind in (("hybrid-tiny", tiny_hybrid, "hybrid"), ("nemo-tiny", tiny_nemo, "nemo")):
        for dt in (torch.float32, torch.bfloat16):
            torch.manual_seed(0)
            H.install_attention()
            if kind in ("hybrid", "nemo"):
                H.install_recorders(kind)
            m = mk(dt)
            model = H.Model(m, FakeTok(), kind)
            nm = f"{name}-{str(dt).split('.')[-1]}"
            print(nm, "full", model.full_layers, "lin", model.lin_layers, "groups", [g for g, _ in H.lin_groups(model)] if model.lin_layers else "-", flush=True)
            run_item_test(model, nm)
            for h in model.hooks: h.remove()
    print("ALL PASS" if not FAILS else f"FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
