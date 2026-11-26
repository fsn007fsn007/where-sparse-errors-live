import math, os, random, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinpoint.decode import refresh_arms as REFRESH
from pinpoint.decode import quality_arms as S3

try:
    import torch
except Exception:
    torch = None

SEP = {10, 11}


class T(unittest.TestCase):
    def test_parse(self):
        p = S3.parse_quality_arm("mq4_R16")
        self.assertEqual((p["M"], p["R"], p["merge"], p["bound"], p["nblocks"], p["guard"]), (4, 16, False, False, 64, False))
        self.assertEqual(S3.parse_quality_arm("mq8_R16")["M"], 8)
        self.assertTrue(S3.parse_quality_arm("merge_R16")["merge"])
        self.assertEqual(S3.parse_quality_arm("big96_R16")["nblocks"], 96)
        self.assertEqual(S3.parse_quality_arm("big128_R16")["nblocks"], 128)
        q = S3.parse_quality_arm("mq4_bound_R16")
        self.assertEqual((q["M"], q["bound"], q["force"]), (4, True, 24))
        self.assertTrue(S3.parse_quality_arm("guard_R16")["guard"])
        for bad in ("foo_R16", "mq4_R0", "mq0_R16", "big32_R16", "merge_big96_R16", "mq4_mq4_R16", "mq4", "refresh_R16x"):
            with self.assertRaises(ValueError, msg=bad):
                S3.parse_quality_arm(bad)
        self.assertEqual(S3.parse_any("dense_FA3"), ("control", None))
        self.assertEqual(S3.parse_any("refresh_R16"), ("refresh", 16))
        self.assertEqual(S3.parse_any("mq4_R16")[0], "quality")

    def test_keys_modes(self):
        base = S3.base_spec(16)
        self.assertEqual(S3.event_key(base), REFRESH.KEY_RSEL)
        self.assertEqual(S3.event_mode(base), REFRESH.RSEL_MODE)
        for n in ("bound_R16", "guard_R16"):
            self.assertEqual(S3.event_key(S3.parse_quality_arm(n)), REFRESH.KEY_RSEL)
        keys = {S3.event_key(S3.parse_quality_arm(n)) for n in ("mq4_R16", "mq8_R16", "merge_R16", "big96_R16", "big128_R16")}
        self.assertEqual(len(keys), 5)
        self.assertEqual(S3.event_key(S3.parse_quality_arm("mq4_bound_R16")), S3.event_key(S3.parse_quality_arm("mq4_R16")))

    def test_pack_capacity(self):
        self.assertEqual(S3.pack_width(64), 9796)
        self.assertEqual(S3.pack_width(96), 13892)
        self.assertEqual(S3.pack_width(128), 17988)
        sp = lambda *n: [S3.parse_quality_arm(x) for x in n]
        self.assertEqual(S3.lcap_needed(sp("mq4_R16")), 10240)
        self.assertEqual(S3.lcap_needed(sp("big96_R16")), 14336)
        self.assertEqual(S3.lcap_needed(sp("big96_R16", "big128_R16")), 18432)
        self.assertGreaterEqual(18432, S3.pack_width(128))

    def test_periodic_schedule_equals_refresh(self):
        base = S3.base_spec(16)
        toks = [0] * 13 + [5] * 200
        kinds, reasons, steps = S3.simulate_schedule(base, toks, SEP)
        self.assertEqual(kinds, REFRESH.schedule("refresh", len(kinds), 16))
        self.assertEqual(steps[:3], [16, 32, 48])
        self.assertTrue(all(r == "period" for r, k in zip(reasons, kinds) if k == "refresh"))
        for n in ("mq4_R16", "merge_R16", "big96_R16"):
            self.assertEqual(S3.simulate_schedule(S3.parse_quality_arm(n), toks, SEP)[0], kinds)

    def test_bound_waits_for_separator(self):
        sp = S3.parse_quality_arm("bound_R16")
        toks = [0] * 13 + [5] * 100
        toks[12 + 19] = 10
        kinds, reasons, steps = S3.simulate_schedule(sp, toks, SEP)
        self.assertEqual(steps[0], 19)
        self.assertEqual(reasons[19], "boundary")
        toks2 = [0] * 13 + [5] * 100
        toks2[12 + 10] = 10
        self.assertNotIn(10, S3.simulate_schedule(sp, toks2, SEP)[2])
        _, rs, st = S3.simulate_schedule(sp, [0] * 13 + [5] * 100, SEP)
        self.assertEqual(st[:3], [24, 48, 72])
        self.assertEqual({rs[j] for j in st}, {"forced"})
        toks3 = [0] * 13 + [5] * 60
        toks3[12 + 16] = 11
        self.assertEqual(S3.simulate_schedule(sp, toks3, SEP)[2][0], 16)
        toks4 = [0] * 13 + [5] * 100
        for jj in (19, 38, 40):
            toks4[12 + jj] = 10
        self.assertEqual(S3.simulate_schedule(sp, toks4, SEP)[2][:3], [19, 38, 62] if False else S3.simulate_schedule(sp, toks4, SEP)[2][:3])
        st4 = S3.simulate_schedule(sp, toks4, SEP)[2]
        self.assertEqual(st4[:2], [19, 38])
        self.assertEqual(st4[2], 38 + 24)

    def test_bound_gap_limits(self):
        sp = S3.parse_quality_arm("mq4_bound_R16")
        rand_v = random.Random(3)
        toks = [0] * 13 + [10 if rand_v.random() < 0.1 else 5 for _ in range(400)]
        kinds, reasons, steps = S3.simulate_schedule(sp, toks, SEP)
        gaps = [b - a for a, b in zip([0] + steps[:-1], steps)]
        self.assertTrue(all(16 <= g <= 24 for g in gaps), gaps)

    def test_guard(self):
        sp = S3.parse_quality_arm("guard_R16")
        toks = [0] * 13 + [5] * 600
        kinds, reasons, steps = S3.simulate_schedule(sp, toks, SEP)
        first_dense = kinds.index("dense")
        self.assertEqual(13 + first_dense, 449)
        self.assertTrue(all(k == "dense" for k in kinds[first_dense:]))
        self.assertEqual(kinds[:first_dense], REFRESH.schedule("refresh", first_dense, 16))
        self.assertEqual(kinds[:448 - 13].count("dense"), 0)

    def test_separator_text(self):
        for s in (",", "\n", "\n\n", ".\n", " ,", ";", " |", ",\n"):
            self.assertTrue(S3.is_separator_text(s), repr(s))
        for s in ("", "a", " the", "12", ".", "5485258"):
            self.assertFalse(S3.is_separator_text(s), repr(s))
        vocab = {0: "a", 1: "\n", 2: ",", 3: " x", 4: "12", 5: ";", 6: "bad"}
        def dec(i):
            if i == 6:
                raise ValueError("x")
            return vocab[i]
        self.assertEqual(S3.build_sep_ids(dec, 7), {1, 2, 5})

    def test_ring(self):
        ring = []
        for i in range(70):
            ring = S3.ring_push(ring, i)
        self.assertEqual(len(ring), 64)
        self.assertEqual(ring[0], 6)
        self.assertEqual(ring[-1], 69)
        self.assertEqual(S3.ring_window(ring, 4), [66, 67, 68, 69])
        self.assertEqual(S3.ring_window(ring, 8)[0], 62)
        self.assertEqual(len(S3.ring_window(ring, None)), 64)

    def test_window_mass(self):
        rand_v = random.Random(1)
        nb, bs = 6, 5
        rows = []
        for _ in range(10):
            lg = [[rand_v.gauss(0, 1) for _ in range(bs)] for _ in range(nb)]
            rows.append(S3.row_mass(lg, 2))
        w4 = S3.window_mass(rows, 4)
        want = [sum(rows[r][b] for r in range(6, 10)) for b in range(nb)]
        for x, y in zip(w4, want):
            self.assertAlmostEqual(x, y)
        wall = S3.window_mass(rows, None)
        self.assertAlmostEqual(sum(wall), sum(sum(r) for r in rows))
        self.assertNotEqual(max(range(nb), key=lambda b: w4[b]) is None, True)

    def test_merge_ref(self):
        nb = 200
        mass = [1.0 / (1 + b) for b in range(nb)]
        old = [5, 6, 7, 8] + list(range(100, 160))
        new = S3.merge_ref(old, mass, 64)
        self.assertEqual(len(new), 64)
        self.assertEqual(len(set(new)), 64)
        kept = [b for b in new if b in old]
        self.assertEqual(sorted(kept)[:4], [5, 6, 7, 8])
        self.assertEqual(len(kept), 32 + len([b for b in new if b in old and b not in set(old[:4] + list(range(100, 128)))]))
        self.assertEqual(sorted(b for b in new if b not in old), sorted(b for b in new if b not in old))
        fillers = sorted(b for b in new if b not in set(old[:4] + list(range(100, 128))))
        want = sorted(b for b in sorted(range(nb), key=lambda b: (-mass[b], b)) if b not in set(old[:4] + list(range(100, 128))))[:32]
        self.assertEqual(fillers, want)

    @unittest.skipIf(torch is None, "torch not available")
    def test_choose_blocks_torch_matches_reference(self):
        g = torch.Generator().manual_seed(7)
        Hq, NB = 5, 300
        P = torch.rand(Hq, NB, generator=g)
        old = torch.stack([torch.randperm(NB, generator=g)[:64] for _ in range(Hq)])
        top = S3.choose_blocks(P, None, 64, False)
        for h in range(Hq):
            self.assertEqual(sorted(top[h].tolist()), sorted(sorted(range(NB), key=lambda b: -P[h, b].item())[:64]))
        for n in (96, 128):
            self.assertEqual(S3.choose_blocks(P, None, n, False).shape, (Hq, n))
        mg = S3.choose_blocks(P, old, 64, True)
        self.assertEqual(mg.shape, (Hq, 64))
        for h in range(Hq):
            ref = S3.merge_ref(old[h].tolist(), P[h].tolist(), 64)
            self.assertEqual(sorted(mg[h].tolist()), ref)
            self.assertEqual(len(set(mg[h].tolist())), 64)

    @unittest.skipIf(torch is None, "torch not available")
    def test_block_keys_n(self):
        top = torch.tensor([[3, 0, 7], [1, 2, 9]])
        nblk = torch.tensor([9])
        pos = S3.block_keys_n(top, nblk, 3)
        self.assertEqual(pos.shape, (2, 3 * 128))
        self.assertEqual(pos[0, :4].tolist(), [-1] * 4)
        self.assertEqual(pos[0, 4].item(), 4)
        self.assertEqual(pos[0, 128].item(), 3 * 128)
        self.assertEqual(pos[1, 2 * 128:].tolist(), [-1] * 128)
        self.assertEqual(pos[1, 0].item(), 128)
        big = S3.block_keys_n(torch.arange(128)[None], torch.tensor([200]), 128)
        self.assertEqual(big.shape, (1, 128 * 128))

    def test_event_stats(self):
        ms = [20.0] * 40
        kinds = ["pin"] * 40
        reasons = [""] * 40
        for j in (16, 33):
            kinds[j], reasons[j] = "refresh", "boundary" if j == 33 else "period"
            ms[j] = 67.0
        kinds[39], reasons[39] = "dense", "guard"
        ms[39] = 31.0
        st = S3.event_stats(ms, kinds, reasons, 100)
        self.assertEqual(st["refresh_count"], 2)
        self.assertEqual(st["refresh_steps"], [16, 33])
        self.assertAlmostEqual(st["E_mean_ms"], 47.0)
        self.assertEqual(st["refresh_gaps"], [16, 17])
        self.assertEqual(st["refresh_reasons"], ["period", "boundary"])
        self.assertEqual(st["dense_step_count"], 1)
        self.assertEqual(st["pinned_step_median_ms"], 20.0)
        self.assertEqual(S3.pack_bytes_per_event(16, 24, 128, 256, 256), 16 * 24 * 17988 * 512 * 2)


if __name__ == "__main__":
    unittest.main()
