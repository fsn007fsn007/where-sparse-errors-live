"""Arm registry, routes, schedules, row builders and statistics helpers shared by the decode experiments."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
SCHEMA_DIR = os.path.join(HERE, "schemas")
QUALITY_SCHEMA = os.path.join(SCHEMA_DIR, "QUALITY_PAIRED_SCHEMA.csv")
SPEED_SCHEMA = os.path.join(SCHEMA_DIR, "SPEED_LEDGER_SCHEMA.csv")

NSEL = 64
BLOCK = 128
BUDGET_KEYS = NSEL * BLOCK
SINK = 4
PAGE = 16
CONTEXT_MAIN = 524288
CONTEXT_CONTROL = 32768
ANSWER_CAP = 512
ANSWER_LENGTHS = [8, 28, 72, 79, 128, 256, 512, 2048]
BOOT_RESAMPLES = 10000
ALPHA_ONE_SIDED = 0.05
POWER = 0.80
KEY_TOL_FACTOR = 2.0

NA = "NA"

class HarnessError(RuntimeError):
    pass


class RunFailure(HarnessError):
    pass


class BlockedArm(HarnessError):
    pass


ARMS = {
    "dense_FA3": dict(family="dense", k=None, select=None, context=CONTEXT_MAIN, public="dense FA3 baseline"),
    "PinDec_k0": dict(family="pin", k=0, select="question_pinned", context=CONTEXT_MAIN, public="PinDec, 0 dense steps"),
    "PinDec_k12": dict(family="pin", k=12, select="question_pinned", context=CONTEXT_MAIN, public="PinDec, 12 dense steps"),
    "PinDec_k48": dict(family="pin", k=48, select="question_pinned", context=CONTEXT_MAIN, public="PinDec, 48 dense steps"),
    "PinDec_reselect_k12": dict(family="reselect", k=12, select="own_scorer_every_step", context=CONTEXT_MAIN,
                                public="own scorer, re-selected and re-packed every decode step"),
    "Quest_page16_reselect_k12": dict(family="quest", k=12, select="quest_page16_every_step", page=PAGE,
                                      context=CONTEXT_MAIN, public="Quest-style dynamic, page 16 (re-selected every step)"),
    "PinDec_reselect_k12_G": dict(family="reselect_graph", k=12, select="own_scorer_every_step_graph", context=CONTEXT_MAIN,
                                  public="own scorer, re-selected and re-packed every step inside one CUDA graph (capture once)"),
    "Quest_page16_reselect_k12_G": dict(family="quest_graph", k=12, select="quest_page16_every_step_graph", page=PAGE,
                                        context=CONTEXT_MAIN,
                                        public="Quest-style page 16, re-selected every step inside one CUDA graph (capture once)"),
    "ByteCross_ported_k12": dict(family="bytecross", k=12, select="bytecross_kvselect", context=CONTEXT_MAIN,
                                 public="ByteCross-style (ported from commit 8122c749)",
                                 status="PORTED_UNVERIFIED_VERBATIM"),
    "SnapKV_style_pinned_k12": dict(family="snapkv", k=12, select="snapkv_pooled", context=CONTEXT_MAIN,
                                    public="SnapKV-style pooled token selection, once per prompt"),
    "token_pinned_k12": dict(family="token", k=12, select="token_pinned", context=CONTEXT_MAIN,
                             public="token-level question-pinned, shared across the GQA group (SparseVILA-style control)"),
    "Random_blocks_pinned_k12": dict(family="control", k=12, select="random_blocks", context=CONTEXT_MAIN,
                                     public="random blocks, same budget, pinned"),
    "Recent_blocks_pinned_k12": dict(family="control", k=12, select="recent_blocks", context=CONTEXT_MAIN,
                                     public="most recent blocks, same budget, pinned"),
    "Window_only_pinned_k12": dict(family="control", k=12, select="none", context=CONTEXT_MAIN,
                                   public="sinks + exact tail only (zero long-range blocks)"),
    "AllKeys_packed_32K_k0": dict(family="allkeys", k=0, select="all_keys", context=CONTEXT_CONTROL,
                                  public="all keys packed, 32K control only"),
}

CARDS = {
    "CARD1-0": dict(arms=["dense_FA3", "AllKeys_packed_32K_k0", "Window_only_pinned_k12", "Random_blocks_pinned_k12",
                       "Recent_blocks_pinned_k12"], note="validity and noise floor; dense_FA3 is run twice; AllKeys only at 32K"),
    "CARD1-1": dict(arms=["PinDec_selector_reference", "PinDec_selector_fused", "Quest_selector_page16"], note="selector microbench on the real 524K cache (per-layer top-64 overlap, timing with and without copy)"),
    "CARD1-2": dict(arms=["dense_FA3", "PinDec_k12", "Quest_page16_reselect_k12"], note="captured-mass diagnostic (no pass or fail)"),
    "CARD1-3": dict(arms=["dense_FA3", "PinDec_k0", "PinDec_k12", "PinDec_k48", "PinDec_reselect_k12",
                       "Quest_page16_reselect_k12", "ByteCross_ported_k12", "SnapKV_style_pinned_k12",
                       "token_pinned_k12", "Random_blocks_pinned_k12",
                       "Recent_blocks_pinned_k12"], note="quality screen, 16 cases (3 hard, 5 clean, 8 long-answer); no verdict"),
    "CARD1-4": dict(arms=["dense_FA3", "PinDec_k12", "PinDec_k48", "PinDec_k12_cold"], note="whole-request timing pilot, 5 repeats, capture once vs cold"),
    "CARD2-V": dict(arms=["dense_FA3", "PinDec_reselect_k12", "PinDec_reselect_k12_G", "Quest_page16_reselect_k12",
                       "Quest_page16_reselect_k12_G", "PinDec_reselect_k12_G_cold"], note="CARD2 validation on 3 cases: graph vs eager identity, capture once, flat memory (no verdict on quality)"),
    "CARD2-CAL": dict(arms=["dense_FA3"], note="CARD2 dense FA3 calibration on the long cases (2 L1, 2 L2, 512 answer cap): item F1 per case; "
                        "range check 0.2 to 0.95 only (protocol A2 section 10 item 6), no quality verdict"),
    "CARD2-G": dict(arms=["dense_FA3", "PinDec_k12", "PinDec_k0", "PinDec_k48",
                       "PinDec_reselect_k12_G", "Quest_page16_reselect_k12_G",
                       "token_pinned_k12", "ByteCross_ported_k12", "SnapKV_style_pinned_k12",
                       "Random_blocks_pinned_k12", "Recent_blocks_pinned_k12", "Window_only_pinned_k12"],
                 note="CARD2 quality and speed rows: graph-captured every-step arms against their eager references"),
}


def arm_k(name):
    if name.endswith("_cold"):
        base = name[: -len("_cold")]
        return arm_k(base)
    if name not in ARMS:
        raise HarnessError(f"unknown arm {name!r}")
    spec = ARMS[name]
    k = spec["k"]
    if k is not None and f"_k{k}" not in name:
        raise HarnessError(f"arm name {name!r} does not carry k={k} (H4)")
    return k


def check_arm_names():
    problems = []
    for name, spec in ARMS.items():
        if spec["k"] is not None and f"_k{spec['k']}" not in name:
            problems.append(f"{name}: name lacks _k{spec['k']}")
        if spec["family"] == "dense" and spec["k"] is not None:
            problems.append(f"{name}: dense arm must not have k")
    return problems


def pre_route(arm, max_new):
    spec = ARMS[arm]
    if spec["family"] == "dense":
        return "dense_only"
    if max_new <= spec["k"] + 1:
        return "dense_only"
    return "sparse"


def post_route(sparse_phase_tokens):
    return "sparse" if sparse_phase_tokens >= 1 else "dense_only"


def check_sparse_phase(arm, n_target, sparse_phase_tokens):
    spec = ARMS[arm]
    if spec["family"] == "dense":
        if sparse_phase_tokens != 0:
            raise HarnessError("dense arm reported sparse tokens")
        return 0
    ran = 1 if sparse_phase_tokens >= 1 else 0
    if n_target > spec["k"] + 1 and ran == 0:
        raise RunFailure(f"{arm}: target {n_target} > k+1={spec['k'] + 1} but sparse phase did not run (H2)")
    return ran


ARM_SCHEDULE = {
    "dense": "none", "pin": "once", "control": "once", "bytecross": "once", "snapkv": "once",
    "token": "once", "allkeys": "once", "reselect": "every_step", "quest": "every_step",
    "reselect_graph": "every_step_graph", "quest_graph": "every_step_graph",
}


def arm_plan(arm, max_new):
    spec = ARMS[arm]
    fam = spec["family"]
    scorer = spec["select"] if spec["select"] is not None else "none"
    if fam == "dense":
        return dict(route="dense_only", warm_k=None, select="none", scorer=scorer)
    k = arm_k(arm)
    if max_new < 1:
        raise HarnessError("max_new must be at least 1")
    route = pre_route(arm, max_new)
    return dict(route=route, warm_k=k, select=ARM_SCHEDULE[fam] if route == "sparse" else "none", scorer=scorer)


def splice_free_tokens(out_tokens, new_tokens, switch_tok):
    if not new_tokens:
        return list(out_tokens)
    if new_tokens[0] != switch_tok:
        raise HarnessError(f"decoder must return its input first (got {new_tokens[0]}, switch {switch_tok})")
    return list(out_tokens) + list(new_tokens[1:])


def naive_free_tokens(out_tokens, new_tokens):
    return list(out_tokens) + list(new_tokens)


def split_times(prefill_ms, decode_loop_ms, select_ms=0.0, pack_ms=0.0, switch_ms=0.0, capture_cold_ms=0.0,
                tokenize_ms=0.0, capture_warm_ms=0.0, n_tokens=None):
    decode_ms = decode_loop_ms + select_ms + pack_ms + switch_ms + capture_cold_ms
    request_ms = tokenize_ms + prefill_ms + decode_ms
    out = dict(tokenize_ms=tokenize_ms, prefill_ms=prefill_ms, decode_loop_ms=decode_loop_ms,
               select_ms=select_ms, pack_ms=pack_ms, switch_ms=switch_ms, capture_cold_ms=capture_cold_ms,
               capture_warm_ms=capture_warm_ms, decode_ms=decode_ms, request_ms=request_ms)
    out["ttft_ms"] = tokenize_ms + prefill_ms
    if n_tokens is not None and n_tokens > 1:
        out["tpot_ms"] = decode_loop_ms / (n_tokens - 1)
    return out


def packed_lo(n0, window, block=512):
    p = n0 - 1
    nb = max(0, (p - window + 1) // block)
    return nb, nb * block


def check_pack_capacity(clp, lcap):
    if clp >= lcap:
        raise HarnessError(f"pack write position {clp} >= capacity {lcap} (H8)")
    return True


def control_blocks(kind, nblk, nsel, seed):
    if kind == "none" or nblk <= 0:
        return []
    m = min(nsel, nblk)
    if kind == "recent":
        return list(range(nblk - m, nblk))
    if kind == "random":
        rng = random.Random(seed)
        return sorted(rng.sample(range(nblk), m))
    raise HarnessError(f"unknown control kind {kind!r}")


def topin_overlap(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / float(max(len(sa), len(sb)))


def allkeys_verdict(noise_maxabs, dev_maxabs, forced_argmax_agree, kl_noise_p95, kl_noise_mean,
                    kl_pin_p95, kl_pin_mean, n_forced, kl_floor=None):
    res = dict(noise_maxabs=noise_maxabs, dev_maxabs=dev_maxabs, n_forced=n_forced)
    if n_forced < 1000:
        res["state"] = "FAIL"
        res["reason"] = "fewer than 1000 forced positions; the 99.9% argmax rule allows zero misses (protocol section 2)"
        return res
    cond_a = dev_maxabs <= KEY_TOL_FACTOR * noise_maxabs
    cond_b = forced_argmax_agree >= 0.999
    if noise_maxabs == 0.0 and kl_noise_p95 == 0.0 and kl_noise_mean == 0.0 and kl_floor is None:
        res.update(cond_a=cond_a, cond_b=cond_b, state="PENDING_KL_FLOOR")
        return res
    floor = 0.0 if kl_floor is None else kl_floor
    cond_c = (kl_pin_p95 <= max(KEY_TOL_FACTOR * kl_noise_p95, floor)) and \
             (kl_pin_mean <= max(KEY_TOL_FACTOR * kl_noise_mean, floor))
    res.update(cond_a=cond_a, cond_b=cond_b, cond_c=cond_c, kl_floor=floor,
               state="PASS" if (cond_a and cond_b and cond_c) else "FAIL")
    return res


def mean(xs):
    return sum(xs) / len(xs)


def bootstrap_ci_stratified(by_task, n_boot=BOOT_RESAMPLES, seed=20261120, alpha=0.05):
    rng = random.Random(seed)
    tasks = sorted(by_task)
    flat = [x for t in tasks for x in by_task[t]]
    if not flat:
        raise HarnessError("no paired deltas")
    stats = []
    for _ in range(n_boot):
        acc, cnt = 0.0, 0
        for t in tasks:
            xs = by_task[t]
            for _ in range(len(xs)):
                acc += xs[rng.randrange(len(xs))]
            cnt += len(xs)
        stats.append(acc / cnt)
    stats.sort()
    lo = stats[int(math.floor(alpha / 2 * n_boot))]
    hi = stats[min(n_boot - 1, int(math.ceil((1 - alpha / 2) * n_boot)) - 1)]
    return dict(mean=mean(flat), ci_low=lo, ci_high=hi, n=len(flat), n_boot=n_boot)


def holm(pvals, alpha=0.05):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        running = max(running, val)
        adj[i] = running
    return adj


def read_header(path):
    with open(path, encoding="utf-8", newline="") as f:
        return next(csv.reader(f))


def build_row(header, values, na_fields=()):
    unknown = set(values) - set(header)
    if unknown:
        raise HarnessError(f"fields not in schema: {sorted(unknown)}")
    row = []
    for h in header:
        if h in values and values[h] is not None:
            row.append(values[h])
        elif h in na_fields:
            row.append(NA)
        else:
            raise HarnessError(f"missing schema field {h!r} (write NA only for not-applicable fields)")
    return row


SPARSE_FIELDS = ["k_dense_steps", "attended_keys_per_query_head", "sparse_phase_tokens", "sparse_phase_ran",
                 "selector_timing_scope", "selector_copy_ms", "eviction_events", "boundary_crossed_at_token",
                 "step_time_log_path", "answer_length_protocol", "T_select", "T_topk", "T_pack", "T_graph_capture",
                 "T_dense_warmup", "T_decode_sparse", "T_fallback", "bytes_packed_KV", "bytes_selector_read"]

CHARGED_CAPTURE_FIELDS = ("T_graph_capture",)


def dense_na_fields():
    return [f for f in SPARSE_FIELDS if f not in CHARGED_CAPTURE_FIELDS]


def write_csv_row(path, header, row):
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


NOT_RECORDED = "NOT_RECORDED"


def _base_values(header, given):
    unknown = set(given) - set(header)
    if unknown:
        raise HarnessError(f"fields not in schema: {sorted(unknown)}")
    vals = {h: NOT_RECORDED for h in header}
    vals.update({k: v for k, v in given.items() if v is not None})
    return vals


def count_not_recorded(header, row):
    return sum(1 for h, v in zip(header, row) if v == NOT_RECORDED)


def speed_values(header, arm, plan, case_id, task, doc_len, n_tokens, t, step_p50, step_p95, sparse_ran, sparse_tokens,
                 flags, extra):
    dense = plan["warm_k"] is None
    given = dict(case_id=case_id, task_name=task, document_length_tokens=doc_len, answer_length_tokens=n_tokens,
                 method=arm, arm_name_with_k=arm, route=plan["route"], switch_fix_state="post",
                 scorer_id="grade_one", harness_flags=";".join(flags) if flags else "none",
                 T_tokenize=t["tokenize_ms"], T_prefill=t["prefill_ms"], T_select=t["select_ms"], T_topk=t["topin_ms"],
                 T_pack=t["pack_ms"], T_graph_capture=t["capture_cold_ms"], T_dense_warmup=t["dense_warm_ms"],
                 T_decode_sparse=t["decode_sparse_ms"], T_fallback=0.0,
                 T_other=t["switch_ms"] + t["other_ms"], T_total_request=t["request_ms"], T_decode_cycle=t["decode_ms"],
                 step_latency_p50=step_p50, step_latency_p95=step_p95,
                 throughput_tok_s=(n_tokens / (t["decode_ms"] / 1000.0)) if t["decode_ms"] > 0 else NOT_RECORDED,
                 num_warmups=extra.get("num_warmups", NOT_RECORDED), num_repetitions=extra.get("num_repetitions", 1),
                 step_time_log_path=extra.get("step_time_log_path", NOT_RECORDED),
                 answer_length_protocol=extra.get("answer_length_protocol", NOT_RECORDED),
                 bytes_dense_KV=extra.get("bytes_dense_KV", NOT_RECORDED),
                 bytes_selector_read=extra.get("bytes_selector_read", NOT_RECORDED),
                 bytes_packed_KV=extra.get("bytes_packed_KV", NOT_RECORDED),
                 bytes_live_KV=extra.get("bytes_live_KV", NOT_RECORDED),
                 selected_keys_actual=extra.get("selected_keys_actual", NOT_RECORDED),
                 selector_timing_scope=extra.get("selector_timing_scope", "per_step_inside_decode_ms"),
                 selector_copy_ms=extra.get("selector_copy_ms", NOT_RECORDED),
                 eviction_events=extra.get("eviction_events", NOT_RECORDED),
                 boundary_crossed_at_token=extra.get("boundary_crossed_at_token", NOT_RECORDED),
                 k_dense_steps=NA if dense else plan["warm_k"],
                 attended_keys_per_query_head=NA if dense else extra.get("attended_keys_per_query_head", NOT_RECORDED),
                 sparse_phase_tokens=sparse_tokens, sparse_phase_ran=sparse_ran)
    if dense:
        for f in dense_na_fields():
            given[f] = NA
    return _base_values(header, given)


def quality_values(header, arm, plan, case_id, task, score, dense_score, forced, free_tokens, dense_tokens,
                   sparse_ran, sparse_tokens, flags, attended=None):
    dense = plan["warm_k"] is None
    div = -1
    for i, (a, b) in enumerate(zip(free_tokens, dense_tokens)):
        if a != b:
            div = i
            break
    else:
        if len(free_tokens) != len(dense_tokens):
            div = min(len(free_tokens), len(dense_tokens))
    given = dict(case_id=case_id, task_name=task, method=arm, arm_name_with_k=arm, route=plan["route"],
                 quality_score=score, paired_score_delta=0.0 if dense else score - dense_score,
                 first_divergence_step=div, matched_fa3_answer=(div == -1),
                 answer_length_tokens=len(free_tokens), correctness_bug_flags="none",
                 paired_reference_arm="dense_FA3", scorer_id="grade_one", switch_fix_state="post",
                 harness_flags=";".join(flags) if flags else "none", sparse_phase_ran=sparse_ran,
                 sparse_phase_tokens=sparse_tokens,
                 k_dense_steps=NA if dense else plan["warm_k"],
                 attended_keys_per_query_head=NA if dense else (NOT_RECORDED if attended is None else attended))
    if forced is not None:
        given.update(argmax_match=forced["argmax_match"], forced_kl=forced["kl_mean"], forced_kl_p95=forced["kl_p95"],
                     max_abs_logit_diff_forced=forced["max_abs"])
    if dense:
        for f in dense_na_fields():
            if f in header:
                given[f] = NA
    return _base_values(header, given)


def plan(card):
    if card not in CARDS:
        raise HarnessError(f"unknown card {card}")
    lines = [f"card {card}: {CARDS[card]['note']}"]
    for a in CARDS[card]["arms"]:
        if a in ARMS:
            spec = ARMS[a]
            status = spec.get("status", "ok")
            kk = spec["k"] if spec["k"] is not None else "-"
            lines.append(f"  {a:30s} family={spec['family']:9s} k={kk!s:4s} context={spec['context']} status={status}")
        else:
            lines.append(f"  {a:30s} (measurement arm, see gpu backend)")
    return lines


def dry_run(card):
    problems = check_arm_names()
    for line in plan(card):
        print(line)
    hdr_q = read_header(QUALITY_SCHEMA)
    hdr_s = read_header(SPEED_SCHEMA)
    print(f"schema fields: quality={len(hdr_q)} speed={len(hdr_s)}")
    if problems:
        print("ARM NAME PROBLEMS:", problems)
        return 1
    return 0


def _import_backend():
    import torch
    from pinpoint.engine import generation_bench as br
    from pinpoint.engine import qwen_decode as qd
    from pinpoint.engine import fastgen_base as fq
    from pinpoint.engine import dense_engine as pe
    from pinpoint.engine import engine_run as pir
    from pinpoint.engine import qtail_cache as sa
    from pinpoint.engine import grade as lg
    from pinpoint.engine import prefill_layer as ea
    from pinpoint.engine import step_timing as stt
    from pinpoint.engine import pack_core as xc
    from pinpoint.engine import pack as pk
    from pinpoint.engine import hybrid_engine as ch
    mods = dict(torch=torch, br=br, qd=qd, fq=fq, pe=pe, pir=pir, sa=sa, lg=lg, ea=ea, stt=stt, xc=xc, pk=pk, ch=ch)
    from pinpoint.decode import checkpoint
    mods["ckpt_info"] = checkpoint.install(mods)
    return mods


class Backend:

    def __init__(self, mods, items_path, cases_path):
        self.m = mods
        self.torch = mods["torch"]
        R, self.model, self.tok = mods["qd"].load_runner()
        self.G = mods["fq"].FastGenBase(R, Bt=1, check_every=16)
        mods["ea"].switch(self.G, "exact")
        mods["pe"].install(self.G, dense_cap=mods["pir"].CAP_D)
        self.eos = set(R.eos)
        self.G.set_sampling(0.0, 1.0, 0, 1)
        self.items = {(x["task"], int(x["doc_id"])): x for x in
                      (json.loads(l) for l in open(items_path, encoding="utf-8") if l.strip())}
        self.cases_sel = json.load(open(cases_path))

    def case_list(self):
        return [self.items[(t, int(d))] for t, d in self.cases_sel if (t, int(d)) in self.items]

    def prefill(self, case):
        torch, m = self.torch, self.m
        ids = self.tok(m["br"].render(self.tok, case["prompt"], False), return_tensors="pt",
                       add_special_tokens=False).input_ids[0]
        m["pir"].set_mode(self.G, "prefill")
        with torch.inference_mode():
            lgt = self.G.prefill_into(0, ids.cuda())
            first = int(lgt.argmax())
            torch.cuda.synchronize()
            snap = m["pir"].snapshot(self.G)
        n0 = int(next(iter(self.G.st.values())).cld[0])
        return n0, first, snap, {}

    def fa3_decode(self, snap, first, steps, graphs, eos, forced=None):
        pir = self.m["pir"]
        pir.restore(self.G, snap)
        for st in self.G.st.values():
            st.mode = "fa3dense"
        pir.ensure_graph(self.G, graphs, "fa3dense")
        pir.restore(self.G, snap)
        d = pir.decode(self.G, first, steps, eos=eos, timed=True, keep_logits=forced is not None, forced=forced)
        return dict(tokens=list(d["tokens"]), times_ms=[x * 1e3 for x in d["times"]], logits=d.get("logits"))

    def score(self, case, reply_tokens):
        reply = self.tok.decode(reply_tokens, skip_special_tokens=True)
        from pinpoint.tasks import scoring as psc
        score = psc.score_item_d2(case["task"], reply, case.get("target"), case.get("reference"),
                                  case.get("reference_items"), self.m["lg"].grade_one)
        return score, reply


def run_card(card, args):
    if card not in CARDS:
        raise HarnessError(f"unknown card {card}")
    os.makedirs(args.out, exist_ok=True)
    from pinpoint.decode import gpu_loops as gl
    return gl.run_card(card, args, sys.modules[__name__])


def main(argv=None):
    p = argparse.ArgumentParser(description="PinPoint CARD1 harness (public names).")
    p.add_argument("--card", required=True, choices=sorted(CARDS))
    p.add_argument("--dry-run", action="store_true", help="CPU only: print the plan and check names and schema")
    p.add_argument("--items", default="items.jsonl")
    p.add_argument("--cases", default="cases.json")
    p.add_argument("--out", default="./work/pinpoint_d1/out")
    p.add_argument("--max-new", type=int, default=ANSWER_CAP, help="free-answer cap in tokens (P-free, 512)")
    p.add_argument("--max-cases", type=int, default=0, help="0 = all cases in --cases")
    p.add_argument("--reps", type=int, default=5, help="CARD1-4 interleaved repeats after one discarded warm-up pass")
    a = p.parse_args(argv)
    if a.dry_run:
        return dry_run(a.card)
    ok = run_card(a.card, a)
    return 1 if ok is False else 0


if __name__ == "__main__":
    sys.exit(main())
