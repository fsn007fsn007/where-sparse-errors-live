
import copy

NATIVE_MAX = 262144

YARN = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "rope_type": "yarn",
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.25,
    "factor": 40.0,
    "original_max_position_embeddings": 262144,
}


def _text(config):
    text = getattr(config, "text_config", None)
    return text if text is not None else config


def apply_yarn(config, target_len, factor=None):
    out = copy.deepcopy(config)
    if target_len <= NATIVE_MAX:
        return out
    rope = dict(YARN)
    if factor is not None:
        rope["factor"] = float(factor)
    if target_len > NATIVE_MAX * rope["factor"]:
        raise ValueError(f"target_len {target_len} exceeds the YaRN table {int(NATIVE_MAX * rope['factor'])}")
    _text(out).rope_parameters = rope
    return out


def check_model(model):
    m = getattr(model, "model", model)
    lm = getattr(m, "language_model", m)
    rot = getattr(lm, "rotary_emb", None)
    if rot is None:
        return {"ok": False, "error": "no rotary_emb on the language model"}
    inv = rot.inv_freq.detach().float().cpu()
    out = {
        "rope_type": rot.rope_type,
        "attention_scaling": float(rot.attention_scaling),
        "inv_freq_len": int(inv.numel()),
        "inv_freq_first": float(inv[0]),
        "inv_freq_last": float(inv[-1]),
        "mrope_section": list(getattr(rot, "mrope_section", []) or []),
    }
    cfg = _text(model.config)
    rope = getattr(cfg, "rope_parameters", None) or {}
    out["ok"] = rot.rope_type == rope.get("rope_type")
    if rope.get("rope_type") == "yarn":
        try:
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

            exp_inv, exp_scale = ROPE_INIT_FUNCTIONS["yarn"](cfg, device=None)
            diff = float((exp_inv.float().cpu() - inv).abs().max())
            out["expected_attention_scaling"] = float(exp_scale)
            out["max_abs_inv_freq_diff"] = diff
            out["ok"] = out["ok"] and diff < 1e-6 and abs(float(exp_scale) - float(rot.attention_scaling)) < 1e-6
        except Exception as e:
            out["expected_error"] = repr(e)
            out["ok"] = False
    return out
