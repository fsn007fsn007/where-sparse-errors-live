import os

import torch

def load_cfg(path=None):
    """Model-loading settings: a YAML file with a `model` section, or the built-in default (the model path is filled in by
    pinpoint.decode.checkpoint.install)."""
    if path:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {"model": {"path": None, "attn_impl_preference": ["flash_attention_3"]}}


def pick_attn_impl(cfg):
    for name in cfg["model"].get("attn_impl_preference", ["flash_attention_2", "sdpa"]):
        if name == "flash_attention_2":
            try:
                import flash_attn  # noqa: F401  (availability probe)
                return name
            except Exception:
                continue
        return name
    return "sdpa"


def load_model(cfg):
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    path = cfg["model"]["path"]
    impl = pick_attn_impl(cfg)
    tok = AutoTokenizer.from_pretrained(path)
    kw = {}
    yl = int(os.environ.get("ENGINE_YARN_LEN", "0"))
    if yl:
        from transformers import AutoConfig
        from pinpoint.engine import rope_cfg
        kw["config"] = rope_cfg.apply_yarn(AutoConfig.from_pretrained(path), yl, factor=(float(os.environ["ENGINE_YARN_FACTOR"]) if os.environ.get("ENGINE_YARN_FACTOR") else None))
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, device_map="cuda", attn_implementation=impl, **kw)
    if yl:
        print("rope:", rope_cfg.check_model(model), flush=True)
    model.eval()
    model._eng_impl = impl
    return model, tok


def text_model(model):
    m = getattr(model, "model", model)
    return getattr(m, "language_model", m)
