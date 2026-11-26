from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from pinpoint.decode import harness as ph
from pinpoint.decode import sample_size as ss

FROZEN_SHA = {
    "SPEED_LEDGER_SCHEMA.csv": "709c02ec6a8c6d56f44f3e716c0e7bf7d24a65663cef2cf85c6c54bd7f2895c0",
    "QUALITY_PAIRED_SCHEMA.csv": "556e66cfbd64065001e27bc66ac1ff5707fe698a6a6fb8696b053175694a5fd0",
}


class SchemaTests(unittest.TestCase):
    def test_schema_copies_match_frozen_hashes(self):
        for name, want in FROZEN_SHA.items():
            with open(os.path.join(ph.SCHEMA_DIR, name), "rb") as f:
                got = hashlib.sha256(f.read()).hexdigest()
            self.assertEqual(got, want, name)

    def test_header_field_counts(self):
        hq = ph.read_header(ph.QUALITY_SCHEMA)
        hs = ph.read_header(ph.SPEED_SCHEMA)
        for field in ["k_dense_steps", "arm_name_with_k", "switch_fix_state", "scorer_id", "route",
                      "sparse_phase_ran", "control_pass", "max_abs_logit_diff_forced"]:
            self.assertIn(field, hq)
        for field in ["T_prefill", "T_decode_sparse", "selector_copy_ms", "T_total_request", "step_latency_p50",
                      "step_time_log_path", "eviction_events", "sparse_phase_ran", "arm_name_with_k"]:
            self.assertIn(field, hs)
        self.assertEqual(len(set(hq)), len(hq), "duplicate field in quality schema")
        self.assertEqual(len(set(hs)), len(hs), "duplicate field in speed schema")

    def test_build_row_fills_na_only_when_allowed(self):
        hdr = ["a", "b", "c"]
        self.assertEqual(ph.build_row(hdr, {"a": 1, "b": 2, "c": 3}), [1, 2, 3])
        self.assertEqual(ph.build_row(hdr, {"a": 1, "b": 2}, na_fields=["c"]), [1, 2, ph.NA])
        with self.assertRaises(ph.HarnessError):
            ph.build_row(hdr, {"a": 1, "b": 2})
        with self.assertRaises(ph.HarnessError):
            ph.build_row(hdr, {"a": 1, "b": 2, "zz": 9}, na_fields=["c"])

    def test_dense_row_has_na_sparse_fields(self):
        hdr = ph.read_header(ph.SPEED_SCHEMA)
        vals = {h: 1 for h in hdr if h not in ph.dense_na_fields()}
        row = ph.build_row(hdr, vals, na_fields=ph.dense_na_fields())
        for h in ph.dense_na_fields():
            self.assertEqual(row[hdr.index(h)], ph.NA, h)
        self.assertEqual(len(row), len(hdr))


class ArmTests(unittest.TestCase):
    def test_every_arm_name_carries_k(self):
        self.assertEqual(ph.check_arm_names(), [])

    def test_arm_k_values(self):
        self.assertEqual(ph.arm_k("PinDec_k12"), 12)
        self.assertEqual(ph.arm_k("PinDec_k48"), 48)
        self.assertEqual(ph.arm_k("PinDec_k12_cold"), 12)
        self.assertIsNone(ph.arm_k("dense_FA3"))

    def test_name_without_k_is_refused(self):
        saved = dict(ph.ARMS["PinDec_k12"])
        try:
            ph.ARMS["PinDec_k12"]["k"] = 48
            with self.assertRaises(ph.HarnessError):
                ph.arm_k("PinDec_k12")
            self.assertTrue(ph.check_arm_names())
        finally:
            ph.ARMS["PinDec_k12"] = saved

    def test_dense_arm_has_no_k(self):
        self.assertEqual(ph.ARMS["dense_FA3"]["family"], "dense")
        self.assertIsNone(ph.ARMS["dense_FA3"]["k"])

    def test_allkeys_control_is_32k_only(self):
        self.assertEqual(ph.ARMS["AllKeys_packed_32K_k0"]["context"], 32768)
        for name, spec in ph.ARMS.items():
            if name != "AllKeys_packed_32K_k0":
                self.assertEqual(spec["context"], 524288, name)

    def test_bytecross_is_ported_and_labelled_unverified(self):
        self.assertEqual(ph.ARMS["ByteCross_ported_k12"].get("status"), "PORTED_UNVERIFIED_VERBATIM")
        self.assertIn("8122c749", ph.ARMS["ByteCross_ported_k12"]["public"])

    def test_new_competitor_arms_registered(self):
        for name in ("SnapKV_style_pinned_k12", "token_pinned_k12"):
            self.assertIn(name, ph.ARMS)
            self.assertIn(name, ph.CARDS["CARD1-3"]["arms"])

    def test_every_family_has_a_schedule(self):
        fams = {spec["family"] for spec in ph.ARMS.values()}
        self.assertLessEqual(fams - {"dense"}, set(ph.ARM_SCHEDULE))

    def test_every_card_arm_is_registered_or_measurement(self):
        for card, spec in ph.CARDS.items():
            for a in spec["arms"]:
                if a in ph.ARMS:
                    continue
                base = a[:-5] if a.endswith("_cold") else a
                if base in ph.ARMS:
                    continue
                self.assertIn(a, {"PinDec_selector_reference", "PinDec_selector_fused", "Quest_selector_page16",
                                  "PinDec_k12_cold"}, (card, a))

    def test_dry_run_exit_code_zero(self):
        for card in ph.CARDS:
            self.assertEqual(ph.main(["--card", card, "--dry-run"]), 0, card)


class RouteTests(unittest.TestCase):
    def test_short_answer_inside_warmup_is_dense_only(self):
        self.assertEqual(ph.pre_route("PinDec_k48", 20), "dense_only")
        self.assertEqual(ph.pre_route("PinDec_k48", 49), "dense_only")
        self.assertEqual(ph.pre_route("PinDec_k48", 50), "sparse")
        self.assertEqual(ph.pre_route("dense_FA3", 512), "dense_only")

    def test_post_route(self):
        self.assertEqual(ph.post_route(0), "dense_only")
        self.assertEqual(ph.post_route(5), "sparse")

    def test_short_run_is_dense_only_with_zero_sparse_tokens(self):
        self.assertEqual(ph.check_sparse_phase("PinDec_k12", 8, 0), 0)
        self.assertEqual(ph.check_sparse_phase("PinDec_k12", 13, 0), 0)

    def test_long_run_without_sparse_phase_fails(self):
        with self.assertRaises(ph.RunFailure):
            ph.check_sparse_phase("PinDec_k12", 72, 0)

    def test_long_run_with_sparse_phase_passes(self):
        self.assertEqual(ph.check_sparse_phase("PinDec_k12", 72, 60), 1)

    def test_dense_arm_with_sparse_tokens_is_refused(self):
        with self.assertRaises(ph.HarnessError):
            ph.check_sparse_phase("dense_FA3", 72, 3)


class SwitchTokenTests(unittest.TestCase):

    def test_fixed_splice_has_no_duplicate(self):
        out = [11]
        out = ph.splice_free_tokens(out, [11, 12, 13], 11)
        out = ph.splice_free_tokens(out, [13, 14, 15], 13)
        self.assertEqual(out, [11, 12, 13, 14, 15])

    def test_positive_control_naive_splice_duplicates(self):
        out = [11]
        naive = ph.naive_free_tokens(out, [11, 12, 13])
        self.assertEqual(naive, [11, 11, 12, 13])

    def test_decoder_not_returning_input_first_is_refused(self):
        with self.assertRaises(ph.HarnessError):
            ph.splice_free_tokens([11], [12, 13], 11)

    def test_empty_call_is_noop(self):
        self.assertEqual(ph.splice_free_tokens([1, 2], [], 2), [1, 2])

    def test_number_split_at_switch_is_not_corrupted(self):
        out = [7]
        out = ph.splice_free_tokens(out, [7, 3, 9], 7)
        out = ph.splice_free_tokens(out, [9, 1, 2], 9)
        self.assertEqual(out, [7, 3, 9, 1, 2])


class TimingTests(unittest.TestCase):
    def test_decode_charges_select_pack_switch_and_cold_capture(self):
        t = ph.split_times(prefill_ms=1000.0, decode_loop_ms=500.0, select_ms=30.0, pack_ms=20.0,
                           switch_ms=5.0, capture_cold_ms=100.0, tokenize_ms=2.0, capture_warm_ms=3.0, n_tokens=11)
        self.assertAlmostEqual(t["decode_ms"], 500 + 30 + 20 + 5 + 100)
        self.assertAlmostEqual(t["request_ms"], 2 + 1000 + 655)
        self.assertAlmostEqual(t["ttft_ms"], 1002)
        self.assertAlmostEqual(t["tpot_ms"], 50.0)

    def test_warm_capture_is_not_charged(self):
        a = ph.split_times(100, 10, capture_cold_ms=0, capture_warm_ms=50)
        b = ph.split_times(100, 10, capture_cold_ms=0, capture_warm_ms=0)
        self.assertEqual(a["request_ms"], b["request_ms"])
        self.assertEqual(a["capture_warm_ms"], 50)

    def test_request_equals_sum_of_parts(self):
        t = ph.split_times(7.5, 3.25, select_ms=1.0, pack_ms=2.0, switch_ms=0.5, capture_cold_ms=4.0, tokenize_ms=0.25)
        self.assertAlmostEqual(t["request_ms"], 0.25 + 7.5 + 3.25 + 1.0 + 2.0 + 0.5 + 4.0)

    def test_tpot_needs_two_tokens(self):
        self.assertNotIn("tpot_ms", ph.split_times(1, 1, n_tokens=1))


class CapacityAndBoundaryTests(unittest.TestCase):
    def test_pack_bound_refuses_overflow(self):
        self.assertTrue(ph.check_pack_capacity(9, 10))
        with self.assertRaises(ph.HarnessError):
            ph.check_pack_capacity(10, 10)

    def test_block_boundary_uses_n0_minus_one(self):
        self.assertEqual(ph.packed_lo(513, window=1), (1, 512))
        legacy_nb = (515 - 4 + 1) // 512
        self.assertEqual(legacy_nb, 1)
        self.assertEqual(ph.packed_lo(515, window=4), (0, 0))


class ControlSelectionTests(unittest.TestCase):
    def test_recent_takes_blocks_just_before_tail(self):
        self.assertEqual(ph.control_blocks("recent", nblk=100, nsel=64, seed=0), list(range(36, 100)))

    def test_recent_when_fewer_blocks_than_budget(self):
        self.assertEqual(ph.control_blocks("recent", nblk=10, nsel=64, seed=0), list(range(10)))

    def test_random_is_seeded_distinct_and_in_range(self):
        a = ph.control_blocks("random", nblk=500, nsel=64, seed=7)
        b = ph.control_blocks("random", nblk=500, nsel=64, seed=7)
        c = ph.control_blocks("random", nblk=500, nsel=64, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 64)
        self.assertEqual(len(set(a)), 64)
        self.assertTrue(all(0 <= x < 500 for x in a))

    def test_window_only_has_no_blocks(self):
        self.assertEqual(ph.control_blocks("none", nblk=500, nsel=64, seed=0), [])

    def test_budget_equals_8192_keys(self):
        self.assertEqual(ph.BUDGET_KEYS, 8192)
        self.assertEqual(ph.NSEL * ph.BLOCK, 8192)

    def test_unknown_kind_refused(self):
        with self.assertRaises(ph.HarnessError):
            ph.control_blocks("bogus", 10, 4, 0)


class OverlapTests(unittest.TestCase):
    def test_identical_and_disjoint(self):
        self.assertEqual(ph.topin_overlap([1, 2, 3], [3, 2, 1]), 1.0)
        self.assertEqual(ph.topin_overlap([1, 2], [3, 4]), 0.0)
        self.assertAlmostEqual(ph.topin_overlap([1, 2, 3, 4], [1, 2, 3, 9]), 0.75)


class AllKeysVerdictTests(unittest.TestCase):
    def test_too_few_forced_positions_fail(self):
        r = ph.allkeys_verdict(0.1, 0.1, 1.0, 0.01, 0.01, 0.01, 0.01, n_forced=500)
        self.assertEqual(r["state"], "FAIL")

    def test_bit_identical_dense_runs_are_pending_not_pass(self):
        r = ph.allkeys_verdict(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, n_forced=2000)
        self.assertEqual(r["state"], "PENDING_KL_FLOOR")

    def test_pass_with_noise(self):
        r = ph.allkeys_verdict(noise_maxabs=0.1, dev_maxabs=0.15, forced_argmax_agree=0.9995,
                               kl_noise_p95=0.01, kl_noise_mean=0.001, kl_pin_p95=0.015, kl_pin_mean=0.0015,
                               n_forced=2000)
        self.assertEqual(r["state"], "PASS")

    def test_fail_when_deviation_exceeds_twice_noise(self):
        r = ph.allkeys_verdict(0.1, 0.25, 0.9995, 0.01, 0.001, 0.01, 0.001, n_forced=2000)
        self.assertEqual(r["state"], "FAIL")
        self.assertFalse(r["cond_a"])

    def test_kl_floor_engines_zero_noise_case_only_when_given(self):
        r = ph.allkeys_verdict(0.0, 0.0, 1.0, 0.0, 0.0, 0.004, 0.0005, n_forced=2000, kl_floor=0.005)
        self.assertEqual(r["state"], "PASS")


class StatsTests(unittest.TestCase):
    def test_holm_monotone_and_bounded(self):
        adj = ph.holm([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[2], 0.06)
        self.assertAlmostEqual(adj[1], 0.06)
        self.assertTrue(all(0 <= x <= 1 for x in adj))

    def test_bootstrap_ci_contains_mean_and_is_deterministic(self):
        by_task = {"t1": [0.0, 0.1, -0.1, 0.05] * 4, "t2": [0.2, 0.0, 0.1, -0.05] * 4}
        a = ph.bootstrap_ci_stratified(by_task, n_boot=500, seed=1)
        b = ph.bootstrap_ci_stratified(by_task, n_boot=500, seed=1)
        self.assertEqual(a, b)
        self.assertLessEqual(a["ci_low"], a["mean"])
        self.assertGreaterEqual(a["ci_high"], a["mean"])
        self.assertEqual(a["n"], 32)


class SampleSizeTests(unittest.TestCase):
    def test_d0_table_values(self):
        self.assertEqual(ss.n_required(0.168, 3), 194)
        self.assertEqual(ss.n_required(0.1409, 3), 137)
        self.assertEqual(ss.n_required(0.114, 2), 201)
        self.assertEqual(ss.n_required(0.168, 2), 437)
        self.assertEqual(ss.n_required(0.19, 4), 140)

    def test_mde_at_150(self):
        self.assertAlmostEqual(ss.mde_points(150, 0.1409), 2.86, places=1)

    def test_sd_upper_bound_above_sample_sd(self):
        s = 0.14
        self.assertGreater(ss.sd_upper_bound(s, 54), s)

    def test_sd_upper_bound_shrinks_with_n(self):
        self.assertLess(ss.sd_upper_bound(0.14, 500), ss.sd_upper_bound(0.14, 54))

    def test_sample_size_cli_runs(self):
        out = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(HERE), "pinpoint", "decode", "sample_size.py"), "--sigma", "0.168",
                              "--margin", "3"], capture_output=True, text=True, check=True).stdout
        self.assertIn("new cases required (one-sided 0.05, power 0.80): 194", out)


from pinpoint.selection import selection_reference as sr
import random as _random


class SelectorReferenceTests(unittest.TestCase):
    def test_causal_mass_rows_sum_to_one_on_visible_keys(self):
        scores = [[[0.1, 0.5, 0.2, 0.9], [0.3, 0.1, 0.4, 0.2]]]
        m = sr.causal_softmax_mass(scores, [1, 3])
        self.assertAlmostEqual(sum(m[0]), 2.0, places=9)
        only_row0 = sr.causal_softmax_mass([[[0.1, 0.5, 0.2, 0.9]]], [1])
        self.assertEqual(only_row0[0][2], 0.0)
        self.assertEqual(only_row0[0][3], 0.0)
        self.assertAlmostEqual(sum(only_row0[0]), 1.0, places=9)

    def test_group_sum(self):
        per = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
        self.assertEqual(sr.group_sum(per, 2), [[4.0, 6.0], [12.0, 14.0]])
        with self.assertRaises(sr.SelectError):
            sr.group_sum(per, 3)

    def test_avg_pool_same_counts_padding(self):
        out = sr.avg_pool_same([7, 0, 0, 0, 0, 0, 0, 0], 7)
        self.assertAlmostEqual(out[0], 1.0)
        self.assertAlmostEqual(out[3], 1.0)
        self.assertAlmostEqual(out[4], 0.0)
        ones = sr.avg_pool_same([1.0] * 8, 7)
        self.assertAlmostEqual(ones[0], 4.0 / 7.0)
        self.assertAlmostEqual(ones[3], 1.0)
        self.assertAlmostEqual(ones[7], 4.0 / 7.0)

    def test_max_pool_same(self):
        out = sr.max_pool_same([0, 5, 0, 0, 0], 3)
        self.assertEqual(out, [5, 5, 5, 0, 0])
        with self.assertRaises(sr.SelectError):
            sr.max_pool_same([1, 2], 4)

    def test_topin_range_and_ties(self):
        vals = [9, 1, 5, 5, 0, 7]
        self.assertEqual(sr.topin_sorted_in_range(vals, 1, 6, 2), [2, 5])
        self.assertEqual(sr.topin_sorted_in_range(vals, 1, 4, 2), [2, 3])
        self.assertEqual(sr.topin_sorted_in_range(vals, 1, 6, 0), [])
        self.assertEqual(sr.topin_sorted_in_range(vals, 1, 3, 10), [1, 2])
        self.assertEqual(sr.topin_sorted_in_range(vals, 4, 4, 2), [])

    def _case(self, big_key, G=2, Hq=4, N=12, rows=3):
        scores = []
        for h in range(Hq):
            head = []
            for r in range(rows):
                row = [0.0] * N
                row[big_key] = 8.0
                head.append(row)
            scores.append(head)
        qpos = [N - rows + r for r in range(rows)]
        return scores, qpos

    def test_bytecross_picks_the_heaviest_candidate_and_never_sinks(self):
        scores, qpos = self._case(big_key=7)
        out = sr.bytecross_select(scores, qpos, G=2, lo=10, keep=1, pool=1)
        self.assertEqual(out, [[7], [7]])
        scores0, qpos0 = self._case(big_key=0)
        out0 = sr.bytecross_select(scores0, qpos0, G=2, lo=10, keep=1, pool=1)
        self.assertNotIn(0, out0[0])
        for row in out0:
            self.assertTrue(all(sr.SINK <= j < 10 for j in row))

    def test_bytecross_output_shape_and_sorted(self):
        scores, qpos = self._case(big_key=6)
        out = sr.bytecross_select(scores, qpos, G=2, lo=10, keep=5, pool=1)
        self.assertEqual(len(out), 2)
        for row in out:
            self.assertEqual(row, sorted(row))
            self.assertLessEqual(len(row), 5)

    def test_snapkv_and_token_variants(self):
        scores, qpos = self._case(big_key=8)
        self.assertEqual(sr.token_pinned_select(scores, qpos, G=2, lo=10, keep=1), [[8], [8]])
        self.assertEqual(sr.snapkv_select(scores, qpos, G=2, lo=10, keep=1, pool=1), [[8], [8]])

    def test_quest_bound_is_an_upper_bound_on_dot_products(self):
        rng = _random.Random(3)
        D, lo = 5, 32
        keys = [[rng.uniform(-1, 1) for _ in range(D)] for _ in range(lo)]
        bounds = sr.quest_page_bounds(keys, lo, page=16)
        self.assertEqual(len(bounds), 2)
        for _ in range(50):
            q = [rng.uniform(-1, 1) for _ in range(D)]
            for p, (mn, mx) in enumerate(bounds):
                bound = sr.quest_page_score(q, mn, mx)
                for j in range(p * 16, (p + 1) * 16):
                    dot = sum(q[d] * keys[j][d] for d in range(D))
                    self.assertLessEqual(dot, bound + 1e-12)

    def test_quest_select_per_group_and_sorted(self):
        rng = _random.Random(5)
        D, lo, G = 4, 64, 2
        bounds_kv = [sr.quest_page_bounds([[rng.uniform(-1, 1) for _ in range(D)] for _ in range(lo)], lo, page=16)
                     for _ in range(2)]
        q_heads = [[rng.uniform(-1, 1) for _ in range(D)] for _ in range(4)]
        out = sr.quest_select(q_heads, bounds_kv, G, keep_pages=2)
        self.assertEqual(len(out), 4)
        for row in out:
            self.assertEqual(len(row), 2)
            self.assertEqual(row, sorted(row))
        best = max(range(len(bounds_kv[0])), key=lambda p: sr.quest_page_score(q_heads[0], *bounds_kv[0][p]))
        self.assertIn(best, out[0])
        with self.assertRaises(sr.SelectError):
            sr.quest_select(q_heads[:3], bounds_kv, G)

    def test_pages_and_blocks_exclude_sinks_and_tail(self):
        self.assertEqual(sr.pages_to_keys([0], 128), list(range(sr.SINK, 16)))
        self.assertEqual(sr.pages_to_keys([7], 100), [])
        self.assertEqual(sr.blocks_to_keys([0], 256), list(range(sr.SINK, 128)))
        self.assertEqual(sr.blocks_to_keys([1], 200), list(range(128, 200)))

    def test_pack_layout_sinks_tail_and_selected(self):
        keys = sr.pack_layout(n=20, lo=12, selected=[5, 9, 5], capacity=40)
        self.assertEqual(keys, [0, 1, 2, 3, 5, 9, 12, 13, 14, 15, 16, 17, 18, 19])
        with self.assertRaises(sr.SelectError):
            sr.pack_layout(20, 12, [5, 9], capacity=5)
        with self.assertRaises(sr.SelectError):
            sr.pack_layout(20, 12, [2], capacity=40)
        with self.assertRaises(sr.SelectError):
            sr.pack_layout(20, 12, [12], capacity=40)

    def test_identity_gate_states(self):
        same = [([1, 2, 3], [3, 2, 1])] * 4
        g = sr.selector_identity_gate(same)
        self.assertEqual(g["state"], "GATE_MET")
        self.assertEqual(g["frac"], 1.0)
        mixed = same[:3] + [([1, 2, 3], [1, 2, 4])]
        g2 = sr.selector_identity_gate(mixed)
        self.assertEqual(g2["state"], "GATE_NOT_MET")
        self.assertAlmostEqual(g2["frac"], 0.75)
        self.assertAlmostEqual(g2["mean_overlap"], (3 * 1.0 + 2.0 / 3.0) / 4.0)

    def test_kl_and_argmax(self):
        self.assertAlmostEqual(sr.kl_from_logits([1.0, 2.0, 0.5], [1.0, 2.0, 0.5]), 0.0, places=12)
        self.assertGreater(sr.kl_from_logits([3.0, 0.0], [0.0, 3.0]), 0.0)
        self.assertEqual(sr.argmax_index([1, 5, 5, 2]), 1)
        with self.assertRaises(sr.SelectError):
            sr.kl_from_logits([1.0], [1.0, 2.0])


class ArmPlanTests(unittest.TestCase):
    def test_plan_routes_and_schedules(self):
        p = ph.arm_plan("PinDec_k48", 20)
        self.assertEqual((p["route"], p["select"]), ("dense_only", "none"))
        p = ph.arm_plan("PinDec_k48", 512)
        self.assertEqual((p["route"], p["select"], p["warm_k"]), ("sparse", "once", 48))
        self.assertEqual(ph.arm_plan("PinDec_reselect_k12", 512)["select"], "every_step")
        self.assertEqual(ph.arm_plan("Quest_page16_reselect_k12", 512)["select"], "every_step")
        self.assertEqual(ph.arm_plan("token_pinned_k12", 512)["select"], "once")
        self.assertEqual(ph.arm_plan("Window_only_pinned_k12", 512)["scorer"], "none")
        d = ph.arm_plan("dense_FA3", 512)
        self.assertEqual((d["route"], d["warm_k"], d["select"]), ("dense_only", None, "none"))

    def test_plan_refuses_zero_length(self):
        with self.assertRaises(ph.HarnessError):
            ph.arm_plan("PinDec_k12", 0)


class RowBuilderTests(unittest.TestCase):
    def test_speed_row_complete_and_dense_na(self):
        hdr = ph.read_header(ph.SPEED_SCHEMA)
        t = ph.split_times(prefill_ms=1000.0, decode_loop_ms=500.0, select_ms=30.0, pack_ms=20.0, switch_ms=5.0,
                           capture_cold_ms=0.0, tokenize_ms=2.0, capture_warm_ms=3.0, n_tokens=11)
        t.update(topin_ms=10.0, dense_warm_ms=100.0, decode_sparse_ms=400.0, other_ms=0.0)
        plan = ph.arm_plan("PinDec_k12", 512)
        vals = ph.speed_values(hdr, "PinDec_k12", plan, "case|1", "task", 524000, 11, t, 40.0, 60.0, 1, 500,
                               ["switch_token_fix=post"], dict(num_repetitions=3))
        row = ph.build_row(hdr, vals)
        self.assertEqual(len(row), len(hdr))
        self.assertEqual(row[hdr.index("k_dense_steps")], 12)
        self.assertEqual(row[hdr.index("arm_name_with_k")], "PinDec_k12")
        self.assertEqual(row[hdr.index("T_total_request")], t["request_ms"])
        self.assertEqual(row[hdr.index("T_decode_cycle")], t["decode_ms"])
        self.assertEqual(row[hdr.index("T_select")], 30.0)
        self.assertEqual(ph.count_not_recorded(hdr, row), sum(1 for v in row if v == ph.NOT_RECORDED))
        self.assertGreater(ph.count_not_recorded(hdr, row), 0)
        dplan = ph.arm_plan("dense_FA3", 512)
        dvals = ph.speed_values(hdr, "dense_FA3", dplan, "case|1", "task", 524000, 11, t, 40.0, 60.0, 0, 0, [], {})
        drow = ph.build_row(hdr, dvals)
        for f in ph.dense_na_fields():
            self.assertEqual(drow[hdr.index(f)], ph.NA, f)
        self.assertEqual(drow[hdr.index("T_decode_cycle")], t["decode_ms"])

    def test_quality_row_divergence_and_delta(self):
        hdr = ph.read_header(ph.QUALITY_SCHEMA)
        dense = [5, 6, 7, 8]
        plan = ph.arm_plan("PinDec_k12", 512)
        q = ph.quality_values(hdr, "PinDec_k12", plan, "c|1", "t", 0.8, 1.0, None, [5, 6, 9, 8], dense, 1, 3, [])
        row = ph.build_row(hdr, q)
        self.assertAlmostEqual(row[hdr.index("paired_score_delta")], -0.2)
        self.assertEqual(row[hdr.index("first_divergence_step")], 2)
        self.assertEqual(row[hdr.index("matched_fa3_answer")], False)
        same = ph.quality_values(hdr, "PinDec_k12", plan, "c|1", "t", 1.0, 1.0,
                                 dict(argmax_match=1.0, kl_mean=0.0, kl_p95=0.0, max_abs=0.0), dense, dense, 1, 3, [])
        self.assertEqual(same["first_divergence_step"], -1)
        self.assertEqual(same["matched_fa3_answer"], True)
        self.assertEqual(same["forced_kl"], 0.0)
        dplan = ph.arm_plan("dense_FA3", 512)
        dq = ph.quality_values(hdr, "dense_FA3", dplan, "c|1", "t", 1.0, 1.0, None, dense, dense, 0, 0, [])
        self.assertEqual(dq["paired_score_delta"], 0.0)
        self.assertEqual(dq["k_dense_steps"], ph.NA)
        self.assertEqual(ph.build_row(hdr, dq)[hdr.index("forced_kl")], ph.NOT_RECORDED)

    def test_speed_builder_refuses_quality_header(self):
        hdr = ph.read_header(ph.QUALITY_SCHEMA)
        t = ph.split_times(1, 1)
        t.update(topin_ms=0.0, dense_warm_ms=0.0, decode_sparse_ms=0.0, other_ms=0.0)
        with self.assertRaises(ph.HarnessError):
            ph.speed_values(hdr, "PinDec_k12", ph.arm_plan("PinDec_k12", 512), "c", "t", 1, 1, t, 1, 1, 0, 0, [], {})


class GpuModuleStaticTests(unittest.TestCase):

    def test_harness_import_does_not_load_torch(self):
        self.assertNotIn("torch", sys.modules)

    def test_gpu_module_compiles(self):
        path = os.path.join(os.path.dirname(HERE), "pinpoint", "decode", "gpu_loops.py")
        with open(path, encoding="utf-8") as f:
            compile(f.read(), path, "exec")

    @unittest.skip("driver script is not part of the release")
    def test_d1_run_is_lf_and_has_no_pkill(self):
        path = os.path.join(HERE, "d1_run.sh")
        with open(path, "rb") as f:
            raw = f.read()
        self.assertNotIn(b"\r", raw)
        code_lines = [ln for ln in raw.split(b"\n") if not ln.lstrip().startswith(b"#")]
        self.assertFalse(any(b"pkill -f" in ln for ln in code_lines))


if __name__ == "__main__":
    unittest.main(verbosity=2)
