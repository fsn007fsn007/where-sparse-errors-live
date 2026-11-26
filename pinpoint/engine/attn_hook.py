import sys

IMPL_NAME = "eng"

_S = {"orig": None, "modes": {}}


def attention_modules(model):
    return {m.layer_idx: m for m in model.modules()
            if hasattr(m, "q_proj") and hasattr(m, "k_proj") and hasattr(m, "layer_idx")
            and hasattr(m, "scaling")}


def _native_fn(module):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    fn = None
    if _S["orig"] != "eager":
        try:
            fn = ALL_ATTENTION_FUNCTIONS[_S["orig"]]
        except KeyError:
            fn = None
    if fn is None:
        fn = sys.modules[type(module).__module__].eager_attention_forward
    return fn


def eng_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    idx = getattr(module, "layer_idx", None)
    cfg = _S["modes"].get(idx)
    if cfg is None:
        c = module.config
        saved = c._attn_implementation
        c._attn_implementation = _S["orig"]
        try:
            out, w = _native_fn(module)(module, query, key, value, attention_mask,
                                        dropout=dropout, scaling=scaling, **kwargs)
        finally:
            c._attn_implementation = saved
    else:
        out, w = _eng_forward(cfg, query, key, value, scaling), None
    return out, w


def _eng_forward(cfg, q, k, v, scaling):
    h = cfg["params"].get("engdec")
    if h is None:
        raise ValueError(f"unknown attention mode {cfg['mode']!r}")
    return h(q, k, v, scaling)


def register(model, orig_impl=None):
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
    cfgs = [model.config, getattr(model.config, "text_config", None)]
    cfgs += [getattr(m, "config", None) for m in attention_modules(model).values()]
    cfgs = [c for c in cfgs if c is not None]
    if orig_impl is None:
        orig_impl = None
        for c in cfgs:
            cur = getattr(c, "_attn_implementation", None)
            if cur and cur != IMPL_NAME:
                orig_impl = cur
                break
        orig_impl = orig_impl or _S["orig"] or "sdpa"
    _S["orig"] = orig_impl
    AttentionInterface.register(IMPL_NAME, eng_attention)
    gm = ALL_MASK_ATTENTION_FUNCTIONS._global_mapping
    AttentionMaskInterface.register(IMPL_NAME, gm[orig_impl if orig_impl in gm else "sdpa"])
    seen = set()
    for c in cfgs:
        if id(c) not in seen:
            seen.add(id(c))
            c._attn_implementation = IMPL_NAME
    _S["modes"] = {}
    return orig_impl


def reset_modes():
    _S["modes"] = {}
