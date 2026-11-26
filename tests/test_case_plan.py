from __future__ import annotations

import ast
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from pinpoint.decode import core as C
from pinpoint.decode import harness as ph
from pinpoint.selection import pack_check as PINPOINT
from pinpoint.selection import selection_reference as sel_ref

GRAPH_STEP_FUNCS = ("_rsel_step", "_quest_step", "graph_step", "block_mass_dev", "pack_fixed", "block_keys",
                    "_append", "_attend")


class AnswerClassTests(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(C.answer_class(0), "short")
        self.assertEqual(C.answer_class(127), "short")
        self.assertEqual(C.answer_class(128), "mid")
        self.assertEqual(C.answer_class(255), "mid")
        self.assertEqual(C.answer_class(256), "long")
        self.assertEqual(C.answer_class(512), "long")

    def test_refuses_negative_and_missing(self):
        for bad in (-1, None):
            with self.assertRaises(C.CaseError):
                C.answer_class(bad)

    def test_sidecar_keeps_the_three_times(self):
        row = C.sidecar_row("niah|0", "PinDec_k12", 0, 300, 290, 135000.0, 9000.0, 144000.0, 0.0)
        self.assertEqual(row["answer_class"], "long")
        self.assertEqual(row["T_prefill"], 135000.0)
        self.assertEqual(row["T_decode_cycle"], 9000.0)
        self.assertEqual(row["T_total_request"], 144000.0)
        self.assertEqual(row["T_graph_capture"], 0.0)


class FixedLayoutTests(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(C.KSEL, 8192)
        self.assertEqual(C.QUEST_PAGES * C.PAGE, C.KSEL)
        self.assertEqual(C.PACK_WIDTH, C.SINK + C.TAIL_MAX + C.KSEL)
        self.assertLessEqual(C.PACK_WIDTH, 10240)
        C.check_lcap(10240)
        with self.assertRaises(C.CaseError):
            C.check_lcap(C.PACK_WIDTH - 1)

    def test_worst_case_tail_fits(self):
        n0 = 524288 + 300
        lo0 = C.tail_start(n0)
        self.assertLess(n0 - lo0, 1024)
        self.assertGreaterEqual(n0 - lo0, 512)
        C.check_tail_width(n0, lo0, C.MAX_NEW_CAP)
        with self.assertRaises(C.CaseError):
            C.check_tail_width(n0, lo0 - 2000, C.MAX_NEW_CAP)

    def test_tail_start_twin_of_pack_check(self):
        rng = random.Random(3)
        for _ in range(300):
            n = rng.randrange(600, 600000)
            self.assertEqual(C.tail_start(n), PINPOINT.tail_start(n))

    def test_blocks_and_pages_must_divide_cap(self):
        self.assertEqual(C.check_blocks(526336), (4112, 32896))
        with self.assertRaises(C.CaseError):
            C.check_blocks(526337)


class MaskedSelectionTests(unittest.TestCase):
    def test_masked_topin_equals_reference_on_valid_prefix(self):
        rng = random.Random(5)
        vals = [rng.random() for _ in range(200)]
        for k in (1, 7, 64):
            self.assertEqual(C.masked_topk(vals, 200, k), sel_ref.topin_sorted_in_range(vals, 0, 200, k))

    def test_entries_beyond_nvalid_never_win(self):
        vals = [0.1, 9.0, 0.2, 99.0, 0.3]
        self.assertEqual(C.masked_topk(vals, 3, 2), [1, 2])

    def test_ties_go_to_the_lower_index(self):
        self.assertEqual(C.masked_topk([1.0, 1.0, 1.0, 0.0], 4, 2), [0, 1])

    def test_too_few_valid_entries_refused(self):
        with self.assertRaises(C.CaseError):
            C.masked_topk([1.0, 2.0], 2, 3)

    def test_block_keys_match_reference_and_mask_beyond_nblk(self):
        nblk = 10
        top = [0, 3, 9, 10, 15]
        fixed = C.block_keys_fixed(top, nblk)
        self.assertEqual(len(fixed), len(top) * C.BLOCK)
        valid = {p for p in fixed if p >= 0}
        expect = set(sel_ref.blocks_to_keys([0, 3, 9], nblk * C.BLOCK))
        self.assertEqual(valid, expect)
        self.assertNotIn(0, valid)
        self.assertTrue(all(p == -1 for p in fixed[-2 * C.BLOCK:]))

    def test_quest_keys_match_reference_pages(self):
        rng = random.Random(9)
        scores = [rng.random() for _ in range(64)]
        npages = 40
        lo = npages * C.PAGE
        pages = 8
        fixed = C.quest_keys_fixed(scores, npages, lo, pages=pages)
        self.assertEqual(len(fixed), pages * C.PAGE)
        top_pages = C.masked_topk(scores, npages, pages)
        expect = set(sel_ref.pages_to_keys(top_pages, lo))
        self.assertEqual({p for p in fixed if p >= 0}, expect)
        self.assertTrue(all(p < npages * C.PAGE for p in fixed if p >= 0))


class FixedPackTests(unittest.TestCase):
    def _sel(self, seed, nblk):
        rng = random.Random(seed)
        top = sorted(rng.sample(range(nblk), C.NSEL))
        return C.block_keys_fixed(top, nblk)

    def test_same_key_set_as_reference_layout(self):
        for seed, n_extra in ((1, 0), (2, 1), (3, 37), (4, 700)):
            nblk = 80
            lo = nblk * C.BLOCK
            n = lo + 900 + n_extra
            sel = self._sel(seed, nblk)
            got = C.fixed_pack(n, lo, sel)
            ref = sel_ref.pack_layout(n, lo, [p for p in sel if p >= 0], capacity=C.PACK_WIDTH)
            self.assertEqual(sorted(got), ref)
            self.assertEqual(len(got), len(set(got)))
            self.assertLessEqual(len(got), C.PACK_WIDTH)

    def test_order_is_sinks_then_tail_then_selected(self):
        lo, n = 512, 512 + 20
        sel = [130, -1, 300, -1]
        got = C.fixed_pack(n, lo, sel)
        self.assertEqual(got[:4], [0, 1, 2, 3])
        self.assertEqual(got[4:4 + 20], list(range(512, 532)))
        self.assertEqual(got[24:], [130, 300])

    def test_tail_grows_with_the_cache_length(self):
        lo, sel = 512, [200]
        a = C.fixed_pack(540, lo, sel)
        b = C.fixed_pack(541, lo, sel)
        self.assertEqual(len(b), len(a) + 1)
        self.assertIn(540, b)
        self.assertNotIn(540, a)

    def test_selected_at_or_beyond_lo_is_dropped(self):
        got = C.fixed_pack(530, 512, [600, 511])
        self.assertNotIn(600, got)
        self.assertIn(511, got)

    def test_bad_layout_refused(self):
        with self.assertRaises(C.CaseError):
            C.fixed_pack(100, 512, [])

    def test_matches_warmup_length_rule(self):
        n0, k = 5000, 12
        self.assertEqual(PINPOINT.check_warmup(n0, k, n0 + k), True)


class CaptureOnceTests(unittest.TestCase):
    def test_charge_rule(self):
        self.assertEqual(C.capture_charge(key_cached=False, cold_force=False, capture_ms=480.0), (480.0, True))
        self.assertEqual(C.capture_charge(key_cached=True, cold_force=False, capture_ms=0.2), (0.0, False))
        self.assertEqual(C.capture_charge(key_cached=True, cold_force=True, capture_ms=480.0), (480.0, True))

    def _rows(self, first_charged=True, later_zero=True, cold=False):
        rows = []
        for ci in range(3):
            first = ci == 0
            rows.append(dict(case_index=ci, arm="PinDec_reselect_k12_G",
                             cold=(first and first_charged) or cold,
                             T_graph_capture_ms=(480.0 if first and first_charged else (0.0 if later_zero else 5.0))))
        return rows

    def test_pass_when_first_case_only_is_charged(self):
        self.assertEqual(C.capture_once_verdict(self._rows())["state"], "PASS")

    def test_fail_when_later_case_recaptures(self):
        v = C.capture_once_verdict(self._rows(later_zero=False))
        self.assertEqual(v["state"], "FAIL")

    def test_fail_when_first_case_not_charged(self):
        self.assertEqual(C.capture_once_verdict(self._rows(first_charged=False))["state"], "FAIL")

    def test_cold_variant_rows_are_ignored(self):
        rows = [dict(case_index=i, arm="X_k12_G_cold", cold=True, T_graph_capture_ms=400.0) for i in range(3)]
        self.assertEqual(C.capture_once_verdict(rows)["state"], "NO_DATA")


class VerdictTests(unittest.TestCase):
    def test_graph_eager_identity_and_tolerance(self):
        self.assertEqual(C.graph_eager_verdict(1.0, 0.0, n_compared=10)["state"], "PASS")
        self.assertEqual(C.graph_eager_verdict(0.99, 0.0, n_compared=10)["state"], "FAIL")
        self.assertEqual(C.graph_eager_verdict(1.0, 0.05, n_compared=10)["state"], "FAIL")
        self.assertEqual(C.graph_eager_verdict(1.0, 0.0, n_compared=0)["state"], "NO_DATA")

    def _rec(self, ci, alloc, resv, tag="case_end"):
        return C.mem_record(ci, "c", "CARD2-V", tag, "", alloc, alloc, resv)

    def test_flat_memory_verdict(self):
        mb = 2 ** 20
        flat = [self._rec(i, 100 * mb, 120 * mb) for i in range(3)]
        self.assertEqual(C.flat_memory_verdict(flat)["state"], "PASS")
        grow = [self._rec(0, 100 * mb, 120 * mb), self._rec(1, 100 * mb, 120 * mb),
                self._rec(2, 900 * mb, 920 * mb)]
        self.assertEqual(C.flat_memory_verdict(grow)["state"], "FAIL")
        self.assertEqual(C.flat_memory_verdict(flat[:2])["state"], "NO_DATA")

    def test_flat_memory_ignores_non_case_records(self):
        mb = 2 ** 20
        recs = [self._rec(i, 100 * mb, 120 * mb) for i in range(3)]
        recs.append(C.mem_record(2, "c", "CARD2-V", "after_arm", "X", 5000 * mb, 5000 * mb, 5000 * mb))
        self.assertEqual(C.flat_memory_verdict(recs)["state"], "PASS")

    def test_mem_record_refuses_unknown_tag_and_negative_bytes(self):
        with self.assertRaises(C.CaseError):
            C.mem_record(0, "c", "CARD2-V", "later", "", 1, 1, 1)
        with self.assertRaises(C.CaseError):
            C.mem_record(0, "c", "CARD2-V", "case_end", "", -1, 1, 1)


class RegistryTests(unittest.TestCase):
    def test_graph_arms_registered_with_k_and_modes(self):
        for name, mode in C.GRAPH_ARM_MODES.items():
            self.assertIn(name, ph.ARMS)
            self.assertEqual(ph.arm_k(name), 12)
            self.assertIn(mode, ("rsel_G", "questdyn_G"))
        self.assertEqual(ph.ARMS["PinDec_reselect_k12_G"]["family"], "reselect_graph")
        self.assertEqual(ph.ARMS["Quest_page16_reselect_k12_G"]["family"], "quest_graph")

    def test_plans_are_graph_every_step_and_sparse(self):
        for name in C.GRAPH_ARM_MODES:
            plan = ph.arm_plan(name, 512)
            self.assertEqual(plan["select"], "every_step_graph")
            self.assertEqual(plan["route"], "sparse")
            self.assertEqual(ph.arm_plan(name, 12)["route"], "dense_only")

    def test_cold_variant_names_carry_k(self):
        self.assertEqual(ph.arm_k("PinDec_reselect_k12_G_cold"), 12)
        self.assertEqual(ph.arm_plan("PinDec_reselect_k12_G", 512)["select"], "every_step_graph")

    def test_long_cards_present(self):
        for card in ("CARD2-V", "CARD2-G"):
            self.assertIn(card, ph.CARDS)
            for a in ph.CARDS[card]["arms"]:
                base = a[:-5] if a.endswith("_cold") else a
                self.assertIn(base, ph.ARMS)
        self.assertEqual(ph.check_arm_names(), [])

    def test_eager_arms_unchanged_in_schedule(self):
        self.assertEqual(ph.ARM_SCHEDULE["reselect"], "every_step")
        self.assertEqual(ph.ARM_SCHEDULE["quest"], "every_step")

    def test_quality_row_attended_is_measured_not_constant(self):
        hdr = ph.read_header(ph.QUALITY_SCHEMA)
        plan = dict(route="sparse", warm_k=12, select="every_step", scorer="own")
        row = ph.quality_values(hdr, "Window_only_pinned_k12", plan, "c|1", "t", 1.0, 1.0, None, [5, 6], [5, 6],
                                1, 1, [])
        self.assertEqual(row["attended_keys_per_query_head"], ph.NOT_RECORDED)
        row2 = ph.quality_values(hdr, "Window_only_pinned_k12", plan, "c|1", "t", 1.0, 1.0, None, [5, 6], [5, 6],
                                 1, 1, [], attended=812)
        self.assertEqual(row2["attended_keys_per_query_head"], 812)


class StaticTests(unittest.TestCase):
    def _funcs(self, path):
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), path)
        return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

    def test_core_has_no_torch_import(self):
        with open(os.path.join(os.path.dirname(HERE), "pinpoint", "decode", "core.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        names = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                names.update(a.name.split(".")[0] for a in n.names)
            if isinstance(n, ast.ImportFrom) and n.module:
                names.add(n.module.split(".")[0])
        self.assertNotIn("torch", names)
        self.assertNotIn("triton", names)

    def test_graph_step_functions_have_no_host_sync(self):
        path = os.path.join(os.path.dirname(HERE), "pinpoint", "decode", "graph_arms.py")
        funcs = self._funcs(path)
        for name in GRAPH_STEP_FUNCS:
            self.assertIn(name, funcs, name)
            for node in ast.walk(funcs[name]):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute):
                        self.assertNotIn(node.func.attr, ("item", "cpu", "tolist", "synchronize", "numpy"),
                                         "%s calls .%s" % (name, node.func.attr))
                    if isinstance(node.func, ast.Name):
                        self.assertNotIn(node.func.id, ("int", "bool", "_now", "len", "print"),
                                         "%s calls %s()" % (name, node.func.id))

    @unittest.skip("driver script is not part of the release")
    def test_gpu_modules_compile_and_harness_is_clean(self):
        for name in ("graph_arms.py", "gpu_loops.py"):
            with open(os.path.join(HERE, name), encoding="utf-8") as f:
                compile(f.read(), name, "exec")
        with open(os.path.join(os.path.dirname(HERE), "pinpoint", "decode", "gpu_loops.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("pir.decode(", src)
        self.assertIn("def validate_d2(", src)
        self.assertNotIn("\r", src)

    @unittest.skip("driver script is not part of the release")
    def test_validation_script_is_lf_no_pkill_and_runs_the_card(self):
        path = os.path.join(HERE, "long_validate_gpu.sh")
        with open(path, "rb") as f:
            raw = f.read()
        self.assertNotIn(b"\r", raw)
        code_lines = [ln for ln in raw.split(b"\n") if not ln.lstrip().startswith(b"#")]
        self.assertFalse(any(b"pkill -f" in ln for ln in code_lines))
        self.assertIn(b"--card CARD2-V", raw)
        git_bash = "bash"
        if os.path.exists(git_bash):
            posix = "/" + path[0].lower() + path[2:].replace("\\", "/")
            r = subprocess.run([git_bash, "-n", posix], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_mem_log_writes_jsonl_record_shape(self):
        rec = C.mem_record(1, "a|0", "CARD2-V", "after_prefill", "", 10, 20, 30)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            with open(p, encoding="utf-8") as f:
                back = json.loads(f.readline())
        self.assertEqual(back, rec)
        self.assertTrue(math.isfinite(back["allocated_bytes"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
