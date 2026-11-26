import sys
import unittest

sys.path.insert(0, ".")
from pinpoint.decode import refresh_arms as S

IDS = list(range(3, 64, 4))


class T(unittest.TestCase):
    def test_parse_arm(self):
        self.assertEqual(S.parse_arm("pulse_R16"), ("pulse", 16))
        self.assertEqual(S.parse_arm("refresh_R24"), ("refresh", 24))
        self.assertEqual(S.parse_arm("hybrid_D8"), ("hybrid", 8))
        self.assertEqual(S.parse_arm("patch_sweep"), ("patch", None))
        self.assertEqual(S.parse_arm("refresh_pool"), ("pool", None))
        self.assertEqual(S.parse_arm("PinDec_k12"), ("control", None))
        for bad in ("refresh_R0", "pulse_16", "hybrid_D", "foo"):
            with self.assertRaises(ValueError):
                S.parse_arm(bad)

    def test_schedule_refresh(self):
        sch = S.schedule("refresh", 100, 16)
        ev = [j for j, k in enumerate(sch) if k == "refresh"]
        self.assertEqual(ev, [16, 32, 48, 64, 80, 96])
        self.assertEqual(S.event_indices("refresh", 100, 24), [24, 48, 72, 96])
        self.assertEqual(sch[0], "pin")
        self.assertEqual(set(sch), {"pin", "refresh"})

    def test_schedule_pulse_and_others(self):
        sch = S.schedule("pulse", 40, 16)
        self.assertEqual([j for j, k in enumerate(sch) if k == "pulse"], [16, 32])
        self.assertEqual(set(S.schedule("hybrid", 50, None)), {"pin"})
        self.assertEqual(set(S.schedule("pin", 50, 16)), {"pin"})
        self.assertEqual(S.schedule("refresh", 10, 16), ["pin"] * 10)
        self.assertFalse(S.event_step(0, 16))
        self.assertTrue(S.event_step(16, 16))
        self.assertFalse(S.event_step(17, 16))

    def test_parse_layers(self):
        self.assertEqual(S.parse_layers("47,51, 55 59"), [47, 51, 55, 59])
        self.assertEqual(S.parse_layers("47,47,51"), [47, 51])
        self.assertEqual(S.parse_layers(""), [])
        self.assertEqual(S.parse_layers(None), [])
        with self.assertRaises(ValueError):
            S.parse_layers("47,x")
        with self.assertRaises(ValueError):
            S.parse_layers("47,48", valid=IDS)
        self.assertEqual(S.parse_layers("47,51", valid=IDS), [47, 51])

    def test_hybrid_layers_priority(self):
        self.assertEqual(S.hybrid_layers(4, None, None, IDS), list(S.DEFAULT_D4))
        self.assertEqual(S.hybrid_layers(8, None, None, IDS), list(S.DEFAULT_D8))
        self.assertEqual(S.hybrid_layers(4, None, "3,7,11,15", IDS), [3, 7, 11, 15])
        self.assertEqual(S.hybrid_layers(4, "19,23,27,31", "3,7,11,15", IDS), [19, 23, 27, 31])
        with self.assertRaises(ValueError):
            S.hybrid_layers(4, "3,7", None, IDS)
        with self.assertRaises(ValueError):
            S.hybrid_layers(4, "3,7,11,16", None, IDS)

    def test_hybrid_modes(self):
        m = S.hybrid_modes(IDS, S.DEFAULT_D4, "PK")
        self.assertEqual(sorted(k for k, v in m.items() if v == "fa3dense"), sorted(S.DEFAULT_D4))
        self.assertEqual(sum(1 for v in m.values() if v == "PK"), 12)
        self.assertEqual(len(m), 16)
        m8 = S.hybrid_modes(IDS, S.DEFAULT_D8, "PK")
        self.assertEqual(sum(1 for v in m8.values() if v == "fa3dense"), 8)
        with self.assertRaises(ValueError):
            S.hybrid_modes(IDS, [4], "PK")
        self.assertEqual(set(S.uniform_modes(IDS, "X").values()), {"X"})

    def test_graph_keys(self):
        self.assertEqual(S.graph_keys("pulse"), {"pin": S.KEY_PIN, "pulse": S.KEY_PULSE})
        self.assertEqual(S.graph_keys("refresh"), {"pin": S.KEY_PINQ, "refresh": S.KEY_RSEL})
        self.assertEqual(S.graph_keys("hybrid", (47, 51)), {"pin": "refresh_hyb_47-51"})
        self.assertNotEqual(S.graph_keys("hybrid", S.DEFAULT_D4), S.graph_keys("hybrid", S.DEFAULT_D8))

    def test_refresh_stats(self):
        kinds = S.schedule("refresh", 50, 16)
        ms = [20.0] * 50
        ms[16], ms[32], ms[48] = 47.0, 49.0, 53.0
        st = S.refresh_stats(ms, kinds, 1000)
        self.assertEqual(st["refresh_count"], 3)
        self.assertEqual(st["refresh_steps"], [16, 32, 48])
        self.assertEqual(st["pinned_step_median_ms"], 20.0)
        self.assertEqual(st["E_ms"], [27.0, 29.0, 33.0])
        self.assertAlmostEqual(st["E_mean_ms"], 29.6666666, places=4)
        self.assertEqual(st["E_p95_ms"], 33.0)
        self.assertEqual(st["bytes_written_total"], 3000)
        none = S.refresh_stats([20.0] * 5, ["pin"] * 5, 1000)
        self.assertEqual(none["refresh_count"], 0)
        self.assertIsNone(none["E_mean_ms"])
        p = S.pulse_stats([20.0, 20.0, 50.0], ["pin", "pin", "pulse"])
        self.assertEqual(p["pulse_extra_ms"], [30.0])

    def test_bytes(self):
        self.assertEqual(S.pack_bytes_per_refresh(16, 24, 9796, 256, 256, 2), 16 * 24 * 9796 * 512 * 2)

    def test_patch_variants_and_margin(self):
        v = S.patch_variants(IDS)
        self.assertEqual(len(v), 18)
        self.assertEqual([x["name"] for x in v[:2]], ["pinned_all", "dense_all"])
        singles = [x for x in v if not x["ref"]]
        self.assertEqual(len(singles), 16)
        self.assertTrue(all(len(x["dense_layers"]) == 1 for x in singles))
        self.assertEqual(sorted(x["layer"] for x in singles), IDS)
        self.assertAlmostEqual(S.logit_margin([1.0, 5.0, 3.0], 1), 2.0)
        self.assertAlmostEqual(S.logit_margin([1.0, 5.0, 3.0], 2), -2.0)

    def test_patch_records_and_ranking(self):
        v = S.patch_variants([47, 51, 55])
        dense_tok, pinned_tok = 7, 9
        outs = {"pinned_all": (9, -2.0), "dense_all": (7, 1.0), "dense_L47": (9, -0.5), "dense_L51": (7, 0.2), "dense_L55": (7, 0.9)}
        recs = [S.patch_record(x, outs[x["name"]][0], dense_tok, pinned_tok, outs[x["name"]][1]) for x in v]
        by = {r["variant"]: r for r in recs}
        self.assertFalse(by["pinned_all"]["equals_dense"])
        self.assertTrue(by["pinned_all"]["equals_pinned"])
        self.assertTrue(by["dense_all"]["equals_dense"])
        rk = S.rank_layers(recs)
        self.assertEqual([r["layer"] for r in rk], [55, 51, 47])
        self.assertEqual([r["restores"] for r in rk], [True, True, False])

    def test_divergence_for_sweep(self):
        d = list(range(100))
        p = list(range(53)) + [999] + list(range(54, 100))
        self.assertEqual(S.divergence_for_sweep(p, d, 12), (53, None))
        self.assertEqual(S.divergence_for_sweep(p, d, 12, override=60), (60, None))
        f, why = S.divergence_for_sweep(d, d, 12)
        self.assertIsNone(f)
        self.assertIn("identical", why)
        f, why = S.divergence_for_sweep([0, 1, 2, 9], [0, 1, 2, 3], 12)
        self.assertIsNone(f)
        self.assertIn("warm-up", why)
        self.assertEqual(S.first_div([1, 2, 3], [1, 2, 3, 4]), 3)

    def test_control_check(self):
        def row(a, f1):
            return dict(kind="arm", arm=a, item_f1=f1)
        ok = S.control_check([row("dense_FA3", 0.88), row("PinDec_k12", 0.08), row("PinDec_reselect_k12_G", 0.92)])
        self.assertFalse(ok["CONTROLS_NOT_REPRODUCED"])
        bad = S.control_check([row("dense_FA3", 0.88), row("PinDec_k12", 0.08), row("PinDec_reselect_k12_G", 0.30)])
        self.assertTrue(bad["CONTROLS_NOT_REPRODUCED"])
        self.assertTrue(S.control_check([row("dense_FA3", 0.88)])["CONTROLS_NOT_REPRODUCED"])

    def test_target_check(self):
        mk = lambda a, f1, w, c, cap=False: dict(kind="arm", arm=a, item_f1=f1, ms_per_token_warm=w, ms_per_token=c, hit_cap=cap)
        rows = [mk("dense_FA3", 0.88, 26.0, 26.0), mk("refresh_R16", 0.85, 22.0, 23.0), mk("pulse_R16", 0.5, 20.0, 20.0)]
        t = S.target_check(rows)
        self.assertTrue(t["refresh_R16"]["TARGET_MET"])
        self.assertFalse(t["pulse_R16"]["TARGET_MET"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
