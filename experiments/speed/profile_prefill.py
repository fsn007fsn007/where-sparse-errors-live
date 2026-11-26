from __future__ import annotations
import json, subprocess, threading, time


class Prof:
    def __init__(self):
        self.rec = []
        self.chunk = -1
        self.cur_layer = -1
        self.handles = []
        self.restore = []
        self.fa3 = dict(calls=0, shapes=None, fallback=False)
        self.dense = dict(calls=0, bytes_copy=0)
        self.rprefill_wall = None
        self.util = []
        self._proc = None
        self.t_attach = None
        self.shapes63 = {}


def _ev(torch):
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def attach(G, torch):
    from pinpoint.engine import fastgen_base as fq
    from pinpoint.engine import attn_hook
    from pinpoint.engine import qwen_fastgen as fg
    P = Prof()
    pend = {}

    def pre(label, layer=None):
        def h(mod, args=None, kwargs=None):
            pend[(label, layer, id(mod))] = _ev(torch)
            if (layer == 63 or label in ("final_norm", "lm_head")) and args:
                try:
                    P.shapes63.setdefault(f"{label}", {})[P.chunk] = list(args[0].shape)
                except Exception:
                    pass
            if label == "layer":
                P.cur_layer = layer
        return h

    def post(label, layer=None):
        def h(mod, args=None, output=None, *a):
            s = pend.pop((label, layer, id(mod)), None)
            if s is not None:
                P.rec.append((label, P.cur_layer if layer is None else layer, P.chunk, s, _ev(torch)))
        return h

    def hook(mod, label, layer=None):
        P.handles.append(mod.register_forward_pre_hook(lambda m, a, _f=pre(label, layer): _f(m, a)))
        P.handles.append(mod.register_forward_hook(lambda m, a, o, _f=post(label, layer): _f(m)))

    tm = G.tm
    def _embed_pre(m, a):
        P.chunk += 1
    P.handles.append(tm.embed_tokens.register_forward_pre_hook(_embed_pre))
    hook(tm.embed_tokens, "embed")
    hook(tm.norm, "final_norm")
    hook(G.head, "lm_head")
    hook(G.R.model, "model_fwd")
    for i, ly in enumerate(tm.layers):
        hook(ly, "layer", i)
        hook(ly.input_layernorm, "in_norm", i)
        hook(ly.post_attention_layernorm, "post_norm", i)
        hook(ly.mlp, "mlp", i)
        if hasattr(ly, "self_attn"):
            a = ly.self_attn
            hook(a, "self_attn", i)
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
                hook(getattr(a, nm), nm, i)
        else:
            g = ly.linear_attn
            hook(g, "gdn", i)
            for nm in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "norm", "out_proj"):
                hook(getattr(g, nm), "gdn_" + nm, i)

    def wrap(obj, name, label, extra=None):
        orig = getattr(obj, name)

        def w(*a, **k):
            s = _ev(torch)
            if extra:
                extra(a, k)
            try:
                return orig(*a, **k)
            finally:
                P.rec.append((label, P.cur_layer, P.chunk, s, _ev(torch)))
        setattr(obj, name, w)
        P.restore.append((obj, name, orig))

    def dense_extra(a, k):
        qh, kh, vh = a[0], a[1], a[2]
        P.dense["calls"] += 1
        nb = sum(int(t.numel()) * t.element_size() for t in (qh, kh, vh)) * 2 + int(qh.shape[0] * qh.shape[1] * vh.shape[-1]) * qh.element_size() * 2
        P.dense["bytes_copy"] += nb

    def fa3_extra(a, k):
        P.fa3["calls"] += 1
        if P.fa3["shapes"] is None:
            P.fa3["shapes"] = dict(q=list(a[0].shape), k=list(a[1].shape), v=list(a[2].shape))

    wrap(fq, "_dense_causal", "dense_causal", dense_extra)
    fai = getattr(fg, "_fai", None)
    if fai is not None:
        wrap(fai, "flash_attn_func", "fa3_kernel", fa3_extra)
    wrap(attn_hook, "_eng_forward", "handler")
    from transformers.cache_utils import DynamicCache
    wrap(DynamicCache, "update", "cache_update")
    R = G.R
    orig_prefill = R.prefill

    def prefill_w(ids, keep=1):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = orig_prefill(ids, keep)
        torch.cuda.synchronize()
        P.rprefill_wall = time.perf_counter() - t
        return out
    R.prefill = prefill_w
    P.restore.append((R, "prefill_inst", orig_prefill))
    try:
        P._proc = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-lms", "250"],
                                   stdout=subprocess.PIPE, text=True)

        def rd():
            for line in P._proc.stdout:
                try:
                    u, m = [float(x) for x in line.strip().split(",")]
                    P.util.append((time.time(), u, m))
                except Exception:
                    pass
        threading.Thread(target=rd, daemon=True).start()
    except Exception:
        P._proc = None
    P.t_attach = time.time()
    return P


def detach(P, G):
    for h in P.handles:
        h.remove()
    P.handles = []
    for obj, name, orig in reversed(P.restore):
        if name == "prefill_inst":
            try:
                del obj.__dict__["prefill"]
            except KeyError:
                pass
        else:
            setattr(obj, name, orig)
    P.restore = []
    if P._proc is not None:
        try:
            P._proc.terminate()
        except Exception:
            pass


def summarize(P, torch, pre_ms):
    torch.cuda.synchronize()
    tot, per = {}, {}
    for label, ly, ch, s, e in P.rec:
        ms = s.elapsed_time(e)
        tot[label] = tot.get(label, 0.0) + ms
        d = per.setdefault(label, {})
        d[ly] = d.get(ly, 0.0) + ms
    S = {k: v / 1e3 for k, v in tot.items()}
    g = lambda k: S.get(k, 0.0)
    gdn_children = sum(g(k) for k in S if k.startswith("gdn_"))
    out = dict(
        pre_ms_wall=pre_ms, rprefill_wall_s=P.rprefill_wall, tail_after_forward_s=(pre_ms / 1e3 - (P.rprefill_wall or 0.0)),
        model_forward_gpu_timeline_s=g("model_fwd"),
        attn_fa3_kernel_s=g("fa3_kernel"), attn_dense_causal_total_s=g("dense_causal"),
        attn_layout_copies_and_wrapper_s=g("dense_causal") - g("fa3_kernel"),
        handler_overhead_s=g("handler") - g("dense_causal"),
        cache_update_kv_concat_s=g("cache_update"),
        qkvo_proj_s=g("q_proj") + g("k_proj") + g("v_proj") + g("o_proj"),
        q_proj_s=g("q_proj"), k_proj_s=g("k_proj"), v_proj_s=g("v_proj"), o_proj_s=g("o_proj"),
        norms_s=g("in_norm") + g("post_norm") + g("q_norm") + g("k_norm") + g("final_norm"),
        in_norm_s=g("in_norm"), post_norm_s=g("post_norm"), qk_norm_s=g("q_norm") + g("k_norm"), final_norm_s=g("final_norm"),
        mlp_s=g("mlp"), gdn_total_s=g("gdn"), gdn_children_s=gdn_children, gdn_core_conv_other_s=g("gdn") - gdn_children,
        gdn_proj_in_s=g("gdn_in_proj_qkv") + g("gdn_in_proj_z") + g("gdn_in_proj_b") + g("gdn_in_proj_a"), gdn_norm_s=g("gdn_norm"), gdn_out_proj_s=g("gdn_out_proj"),
        embed_s=g("embed"), lm_head_s=g("lm_head"),
        self_attn_total_s=g("self_attn"),
        self_attn_other_s=g("self_attn") - (g("q_proj") + g("k_proj") + g("v_proj") + g("o_proj") + g("q_norm") + g("k_norm") + g("handler") + g("cache_update")),
        layers_total_s=g("layer"),
        layer_other_residual_s=g("layer") - (g("in_norm") + g("post_norm") + g("mlp") + g("self_attn") + g("gdn")),
    )
    leaves = (out["attn_fa3_kernel_s"] + out["attn_layout_copies_and_wrapper_s"] + out["handler_overhead_s"] + out["cache_update_kv_concat_s"] + out["qkvo_proj_s"]
              + out["norms_s"] - out["final_norm_s"] + out["mlp_s"] + out["gdn_total_s"] + out["self_attn_other_s"] + out["layer_other_residual_s"])
    out["sum_layer_leaves_s"] = leaves
    out["gap_wall_minus_all_attributed_s"] = pre_ms / 1e3 - (leaves + out["final_norm_s"] + out["embed_s"] + out["lm_head_s"])
    out["gdn_per_layer_mean_s"] = out["gdn_total_s"] / 48.0
    out["fa3_per_layer_s"] = {str(k): v / 1e3 for k, v in sorted(per.get("fa3_kernel", {}).items())}
    out["gdn_per_layer_s"] = {str(k): v / 1e3 for k, v in sorted(per.get("gdn", {}).items())}
    out["layer_total_per_layer_s"] = {str(k): v / 1e3 for k, v in sorted(per.get("layer", {}).items())}
    out["fa3_calls"] = P.fa3["calls"]; out["fa3_shapes_first_call"] = P.fa3["shapes"]
    out["dense_causal_calls"] = P.dense["calls"]; out["layout_copy_bytes_total"] = P.dense["bytes_copy"]
    out["chunks"] = P.chunk + 1
    u = [x[1] for x in P.util if P.t_attach and x[0] >= P.t_attach]
    out["gpu_util_pct_mean"] = (sum(u) / len(u)) if u else None
    out["gpu_util_samples"] = len(u)
    out["gpu_mem_used_mib_max"] = max([x[2] for x in P.util], default=None)
    out["n_event_pairs"] = len(P.rec)
    out["layer63_input_shapes_by_chunk"] = P.shapes63
    return out


def table(out):
    keys = ["attn_fa3_kernel_s", "attn_layout_copies_and_wrapper_s", "handler_overhead_s", "cache_update_kv_concat_s", "qkvo_proj_s", "self_attn_other_s",
            "gdn_total_s", "mlp_s", "norms_s", "embed_s", "lm_head_s", "layer_other_residual_s", "gap_wall_minus_all_attributed_s"]
    return "\n".join(f"{k:40s} {out[k]:9.3f}" for k in keys)
