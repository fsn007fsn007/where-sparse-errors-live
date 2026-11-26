import math, os, sys, types, unittest
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinpoint.decode import refresh_arms as REFRESH
from pinpoint.decode import quality_arms as QUALITY
from pinpoint.decode import fast_refresh_arms as FASTREF
from pinpoint.decode import fast_arms as FAST

HAVE = FAST.HAVE_TORCH
if HAVE:
    import torch
    from pinpoint.decode import graph_arms as GA


class Pure(unittest.TestCase):
    def test_parse(self):
        k, p = FAST.parse_any("fast_R16")
        self.assertEqual(k, "fast")
        self.assertEqual((p["R"], p["M"], p["nblocks"], p["bound"]), (16, None, 64, False))
        _, p = FAST.parse_any("fast_big128_R16")
        self.assertEqual((p["nblocks"], p["M"]), (128, None))
        _, p = FAST.parse_any("fast_big96_R16")
        self.assertEqual(p["nblocks"], 96)
        _, p = FAST.parse_any("fast_mq4_bound_R16")
        self.assertEqual((p["M"], p["bound"], p["force"], p["nblocks"]), (4, True, 24, 64))
        self.assertEqual(FAST.parse_any("refresh_R16"), ("ref", 16))
        self.assertEqual(FAST.parse_any("dense_FA3"), ("control", None))
        for bad in ("fast_merge_R16", "fast_guard_R16", "fast_mq0_R16", "fast_R0", "fast_", "spFP_R16", "mq4_R16", "fast_big32_R16"):
            with self.assertRaises(ValueError, msg=bad):
                FAST.parse_any(bad)

    def test_default_arms_parse(self):
        for a in FAST.DEFAULT_ARMS:
            FAST.parse_any(a)
        self.assertEqual(FAST.DEFAULT_ARMS[0], "dense_FA3")
        self.assertEqual(FAST.DEFAULT_ARMS[1], "refresh_R16")

    def test_keys_modes(self):
        sp = lambda n: FAST.parse_any(n)[1]
        self.assertEqual(FAST.event_key(sp("fast_R16")), "fast_ev_m0_n64")
        self.assertEqual(FAST.event_key(sp("fast_big128_R16")), "fast_ev_m0_n128")
        self.assertEqual(FAST.event_key(sp("fast_mq4_bound_R16")), "fast_ev_m4_n64")
        self.assertEqual(FAST.event_mode(sp("fast_big96_R16")), "fast_m0_n96")
        keys = {FAST.event_key(sp(n)) for n in ("fast_R16", "fast_big128_R16", "fast_mq4_bound_R16", "fast_big96_R16")}
        self.assertEqual(len(keys), 4)
        self.assertNotIn(REFRESH.KEY_RSEL, keys)
        self.assertEqual(FAST.last_rows(sp("fast_mq4_bound_R16")), 4)
        self.assertIsNone(FAST.last_rows(sp("fast_R16")))

    def test_lcap(self):
        sp = lambda n: FAST.parse_any(n)[1]
        self.assertEqual(FAST.lcap_needed([sp("fast_R16")]), 10240)
        self.assertEqual(FAST.lcap_needed([sp(n) for n in FAST.DEFAULT_ARMS if n.startswith("fast")]), 18432)
        self.assertGreaterEqual(18432, QUALITY.pack_width(128))

    def test_schedule_fast_base_equals_refresh(self):
        sp = FAST.parse_any("fast_R16")[1]
        toks = [0] * 13 + [5] * 200
        kinds, _, steps = QUALITY.simulate_schedule(sp, toks, {10, 11})
        self.assertEqual(kinds, REFRESH.schedule("refresh", len(kinds), 16))

    def test_bound_schedule(self):
        sp = FAST.parse_any("fast_mq4_bound_R16")[1]
        toks = [0] * 13 + [5] * 100
        _, reasons, steps = QUALITY.simulate_schedule(sp, toks, {10, 11})
        self.assertEqual(steps[:2], [24, 48])
        toks2 = [0] * 13 + ([5] * 17 + [10]) * 6
        _, reasons2, steps2 = QUALITY.simulate_schedule(sp, toks2, {10, 11})
        self.assertTrue(all(b - a >= 16 for a, b in zip(steps2, steps2[1:])))

    def test_mass_and_topin_ref(self):
        lse_blk = [[0.0, -1.0, -2.0], [1.0, 0.5, 0.0]]
        lse_row = [2.0, 1.5, 1.0]
        full = FAST.mass_last_ref(lse_blk, lse_row, None)
        last1 = FAST.mass_last_ref(lse_blk, lse_row, 1)
        self.assertAlmostEqual(last1[0], math.exp(-2.0 - 1.0))
        self.assertAlmostEqual(full[1], sum(math.exp(lse_blk[1][m] - lse_row[m]) for m in range(3)))
        self.assertEqual(FAST.topin_ref([1, 5, 3, 5, 2], 5, 2), [1, 3])
        self.assertEqual(FAST.topin_ref([1, 5, 3, 5, 2], 3, 2), [1, 2])

    def test_charged(self):
        self.assertAlmostEqual(FAST.charged_ms_per_token(24.0, 1000.0, 500), 26.0)
        self.assertAlmostEqual(FAST.speedup(29.4, 24.5), 29.4 / 24.5)


def make_st(Hq=2, Hkv=1, dh=256, nb=110, n=None, lo=None, lcap=14336, seed=0):
    cap = 128 * nb
    n = n if n is not None else 128 * 105 + 40
    lo = lo if lo is not None else 128 * 105
    g = torch.Generator().manual_seed(seed)
    st = types.SimpleNamespace(Hq=Hq, Hkv=Hkv, G=Hq // Hkv, dh=dh, dv=dh, scaling=dh ** -0.5)
    st.Kd = torch.zeros(1, cap, Hkv, dh, dtype=torch.bfloat16)
    st.Vd = torch.zeros(1, cap, Hkv, dh, dtype=torch.bfloat16)
    st.Kd[0, :n] = (torch.randn(n, Hkv, dh, generator=g) * 0.5).to(torch.bfloat16)
    st.Vd[0, :n] = (torch.randn(n, Hkv, dh, generator=g)).to(torch.bfloat16)
    st.Kp = torch.zeros(Hq, lcap, 1, dh, dtype=torch.bfloat16)
    st.Vp = torch.zeros(Hq, lcap, 1, dh, dtype=torch.bfloat16)
    st.clp = torch.zeros(Hq, dtype=torch.int32)
    st.cld = torch.tensor([n], dtype=torch.int32)
    st._gq_lo = torch.tensor([lo], dtype=torch.long)
    st._gq_nblk = torch.tensor([lo // 128], dtype=torch.long)
    return st


@unittest.skipUnless(HAVE, "torch/triton not importable")
class Kernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)

    def test_mass3_matches_torch_and_mass2(self):
        Hq, NB, M, nblk = 3, 40, 64, 33
        oa = torch.randn(Hq, NB, M) * 2 + 5
        oa[:, nblk + 3:, :] = float("-inf")
        ob0 = torch.randn(Hq, M) * 2 + 4.9
        lse = torch.empty(Hq, M)
        FASTREF._lse_k[(Hq, M // 8)](oa, lse, NB, M=M, MR=8, CB=16, num_warps=4)
        blk = oa.clone()
        blk[:, 0] = ob0
        full = torch.exp(blk - lse[:, None, :])
        for last in (4, 8, 64):
            P = torch.empty(Hq, NB)
            FAST._mass3_k[(Hq, (NB + 15) // 16)](oa, ob0, lse, P, NB, M - last, M=M, CB=16, num_warps=4)
            Pr = full[:, :, -last:].sum(2)
            self.assertTrue(torch.allclose(P, Pr, rtol=1e-5, atol=1e-7), (last, (P - Pr).abs().max()))
        P2 = torch.empty(Hq, NB)
        FASTREF._mass2_k[(Hq, (NB + 15) // 16)](oa, ob0, lse, P2, NB, M=M, CB=16, num_warps=4)
        P3 = torch.empty(Hq, NB)
        FAST._mass3_k[(Hq, (NB + 15) // 16)](oa, ob0, lse, P3, NB, 0, M=M, CB=16, num_warps=4)
        self.assertTrue(torch.equal(P2, P3))

    def test_mass3_matches_quality_formula(self):
        Hq, NB, M = 2, 12, 64
        oall = torch.randn(Hq, NB, M) + 3
        oblk = oall.clone()
        oblk[:, 0] -= 0.3
        lse = torch.logsumexp(oall, 1)
        ref = torch.exp(oblk - lse[:, None, :])[:, :, -4:].sum(2)
        P = torch.empty(Hq, NB)
        FAST._mass3_k[(Hq, 1)](oall, oblk[:, 0].contiguous(), lse, P, NB, M - 4, M=M, CB=16, num_warps=4)
        self.assertTrue(torch.allclose(P, ref, rtol=1e-5, atol=1e-7))

    def test_topin_k96_k128(self):
        Hq, NB, nblk = 3, 256, 200
        P = torch.rand(Hq, NB)
        for K in (96, 128):
            ids = torch.zeros(Hq, K, dtype=torch.int64)
            FASTREF._topin_k[(Hq,)](P, torch.tensor([nblk]), ids, NB, NBP=256, K=K, num_warps=4)
            Pm = torch.where(torch.arange(NB)[None] < nblk, P, torch.full_like(P, -1.0))
            ref = Pm.topk(K, 1).indices.sort(1).values
            self.assertTrue(torch.equal(ids, ref), K)

    def _rows(self, st, h, count):
        return [bytes(st.Kp[h, r, 0].view(torch.int16).numpy().tobytes()) + bytes(st.Vp[h, r, 0].view(torch.int16).numpy().tobytes())
                for r in range(count)]

    def test_pack_exact_bytes_96_and_128(self):
        for nsel, nb, lcap in ((96, 110, 14336), (128, 140, 18432)):
            lo = 128 * (nb - 5)
            st = make_st(nb=nb, n=lo + 40, lo=lo, lcap=lcap)
            nblk = lo // 128
            tops = [torch.stack([torch.arange(5, 5 + nsel), torch.arange(0, nsel)]).long(),
                    torch.stack([torch.arange(nblk - nsel, nblk), torch.arange(1, 1 + nsel)]).long()]
            for top in tops:
                self.assertEqual(top.shape, (2, nsel))
                self.assertLess(int(top.max()), nblk)
                sel = QUALITY.block_keys_n(top, st._gq_nblk, nsel)
                GA.pack_fixed(st, sel, st._gq_lo)
                ref_clp = st.clp.clone()
                ref_rows = [self._rows(st, h, int(ref_clp[h])) for h in range(st.Hq)]
                st.Kp.zero_()
                st.Vp.zero_()
                st.clp.zero_()
                FASTREF.pack_exact(st, top, nsel=nsel)
                self.assertTrue(torch.equal(st.clp, ref_clp), (nsel, st.clp, ref_clp))
                for h in range(st.Hq):
                    self.assertEqual(self._rows(st, h, int(ref_clp[h])), ref_rows[h], (nsel, h))
                self.assertLessEqual(int(ref_clp.max()), lcap)


if __name__ == "__main__":
    unittest.main(verbosity=2)
