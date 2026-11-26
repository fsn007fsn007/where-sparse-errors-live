import os, sys, types, unittest
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinpoint.decode import refresh_arms as REFRESH
from pinpoint.decode import fast_refresh_arms as S3

HAVE = S3.HAVE_TORCH
if HAVE:
    import torch
    from pinpoint.decode import graph_arms as GA


class Pure(unittest.TestCase):
    def test_parse(self):
        p = S3.parse_sp_arm("spFD_R16")
        self.assertEqual((p["variant"], p["R"], p["scan"], p["pack"], p["mode"]), ("FD", 16, "fused", "delta", "sp_FD"))
        self.assertEqual(S3.parse_any("refresh_R16"), ("ref", 16))
        self.assertEqual(S3.parse_any("dense_FA3")[0], "control")
        for bad in ("spX_R16", "spF_R0", "sp_R16", "refreshL4_R8"):
            with self.assertRaises(ValueError):
                S3.parse_any(bad)
        self.assertEqual(S3.event_key("ref"), REFRESH.KEY_RSEL)
        self.assertEqual(S3.event_key("FD"), "fastref_ev_FD")
        self.assertEqual(S3.parse_sp_arm("spXP_R8")["scan"], "fused8")

    def test_categories(self):
        c = S3.categorize_kernel
        self.assertEqual(c("_blk_lse_dev_0d1d"), "scan")
        self.assertEqual(c("_scan_k"), "scan")
        self.assertEqual(c("void at::native::(anonymous namespace)::radixSortKVInPlace"), "topk")
        self.assertEqual(c("void at::native::sbtopk::gatherTopK<float>"), "topk")
        self.assertEqual(c("void at_cuda_detail::cub::DeviceRadixSort"), "topk")
        self.assertEqual(c("elementwise_kernel index_put"), "pack")
        self.assertEqual(c("_slots_k"), "pack")
        self.assertEqual(c("void at::native::reduce_kernel<logsumexp>"), "score_reduce")
        self.assertEqual(c("_mass2_k"), "score_reduce")
        self.assertEqual(c("_lse_k"), "score_reduce")
        self.assertEqual(c("flash_fwd_splitkv_kernel"), "other")
        s = S3.split_by_category({"_blk_lse_dev": 10.0, "gatherTopK": 2.0, "index": 3.0, "gemm": 5.0})
        self.assertEqual((s["scan"], s["topk"], s["pack"], s["other"], s["total"]), (10.0, 2.0, 3.0, 5.0, 20.0))

    def test_predict(self):
        self.assertAlmostEqual(S3.predict_ms_per_token(22.7, 47.3, 16), 22.7 + 47.3 / 16)
        self.assertAlmostEqual(S3.predict_ms_per_token(22.7, 20.0, 8), 25.2)

    def test_assign_slots_py(self):
        s, ch = S3.assign_slots_py([-1, -1, -1, -1], [5, 2, 9, 7])
        self.assertEqual(sorted(s), [2, 5, 7, 9]); self.assertTrue(all(ch))
        s2, ch2 = S3.assign_slots_py(s, [5, 2, 9, 11])
        self.assertEqual(sum(ch2), 1); self.assertEqual(sorted(s2), [2, 5, 9, 11])
        self.assertEqual([i for i, b in enumerate(s) if b == 7], [i for i, c in enumerate(ch2) if c])
        s3, ch3 = S3.assign_slots_py(s2, [5, 2, 9, 11])
        self.assertEqual(sum(ch3), 0)

    def test_layout_multisets(self):
        lo, n = 1000, 1013
        for top in ([3, 8, 20, 40], [0, 8, 20, 40]):
            slots, _ = S3.assign_slots_py([-1] * 4, top)
            ref = S3.exact_layout_rows(top, lo, n)
            dl = S3.delta_layout_rows(slots, lo, n)
            self.assertEqual(sorted(ref), sorted(dl))
            self.assertEqual(len(ref), len(set(ref)))

    def test_ids_compare(self):
        a = [[[[1, 2, 3], [4, 5, 6]]]]
        self.assertTrue(S3.ids_compare(a, a)["ALL_EQUAL"])
        b = [[[[1, 2, 3], [4, 5, 7]]]]
        r = S3.ids_compare(a, b)
        self.assertFalse(r["ALL_EQUAL"]); self.assertAlmostEqual(r["min_overlap"], 2 / 3)

    def test_registry(self):
        g = S3.Registry(); g.note("a", 100.0, 5.0, True); g.note("a", 1.0, 0.0, False); g.note("b", 50.0, 1.0, True)
        s = g.summary(); self.assertEqual(s["cold_total_ms"], 156.0); self.assertEqual(s["warm_reuses"], {"a": 1})


def make_st(Hq=2, Hkv=1, dh=256, cap=128 * 74, n=128 * 70 + 40, lo=128 * 70, lcap=10240, seed=0):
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
    st._gq_qring = torch.randn(Hq, 64, dh, generator=g) * 0.08
    return st


@unittest.skipUnless(HAVE, "torch/triton not importable")
class Kernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)

    def ref_top(self, st):
        P = GA.block_mass_dev(st._gq_qring, st.Kd[0], st.cld, st._gq_nblk)
        return P.topk(S3.NSEL, 1).indices.sort(1).values

    def test_scan_matches_original_kernel_fp32(self):
        Hq, Hkv, M, D, NB = 2, 1, 64, 256, 4
        Q = (torch.randn(Hq, M, D) * 0.1).float().contiguous()
        K = (torch.randn(NB * 128, Hkv, D) * 0.5).float().contiguous()
        t = torch.tensor([NB * 128 - 37], dtype=torch.int32)
        oa, ob = torch.empty(Hq, NB, M), torch.empty(Hq, NB, M)
        GA._blk_lse_dev[(Hq, NB)](Q, K, t, oa, ob, G=2, SINK=4, M=M, D=D, BN=128, BD=64, sqh=Q.stride(0), sqm=Q.stride(1),
                                  skh=D, skn=Hkv * D, num_warps=8, num_stages=2)
        na, nb0 = torch.empty(Hq, NB, M), torch.empty(Hq, M)
        for kt in (False, True):
            S3._scan_k[(Hq, NB)](Q, K, t, na, nb0, G=2, SINK=4, M=M, D=D, BN=128, BD=64, KT=kt, sqh=Q.stride(0), sqm=Q.stride(1),
                                 skh=D, skn=Hkv * D, num_warps=8, num_stages=2)
            self.assertTrue(torch.equal(na, oa), kt)
            self.assertTrue(torch.equal(nb0, ob[:, 0]), kt)
            self.assertTrue(torch.equal(ob[:, 1:], oa[:, 1:]))

    def test_mass_and_topin_kernels(self):
        Hq, NB, M, nblk = 3, 40, 64, 33
        oa = torch.randn(Hq, NB, M) * 2 + 5
        oa[:, nblk + 3:, :] = float("-inf")
        ob0 = torch.randn(Hq, M) * 2 + 4.9
        P = torch.empty(Hq, NB)
        S3._mass_k[(Hq,)](oa, ob0, P, NB, M=M, CB=16, num_warps=4)
        lse = torch.logsumexp(oa, 1)
        blk = oa.clone(); blk[:, 0] = ob0
        Pr = torch.exp(blk - lse[:, None, :]).sum(2)
        self.assertTrue(torch.allclose(P, Pr, rtol=1e-5, atol=1e-7), (P - Pr).abs().max())
        K = 8
        ids = torch.zeros(Hq, K, dtype=torch.int64)
        nb = torch.tensor([nblk], dtype=torch.long)
        S3._topin_k[(Hq,)](P, nb, ids, NB, NBP=64, K=K, num_warps=4)
        Pm = torch.where(torch.arange(NB)[None] < nblk, P, torch.full_like(P, -1.0))
        ref = Pm.topk(K, 1).indices.sort(1).values
        self.assertTrue(torch.equal(ids, ref), (ids, ref))

    def test_scan_cand_matches_scan_fp32(self):
        Hq, Hkv, M, D, NB = 2, 1, 64, 256, 6
        Q = (torch.randn(Hq, M, D) * 0.1).float().contiguous()
        K = (torch.randn(NB * 128, Hkv, D) * 0.5).float().contiguous()
        t = torch.tensor([NB * 128 - 1], dtype=torch.int32)
        na, nb0 = torch.empty(Hq, NB, M), torch.empty(Hq, M)
        S3._scan_k[(Hq, NB)](Q, K, t, na, nb0, G=2, SINK=4, M=M, D=D, BN=128, BD=64, KT=False, sqh=Q.stride(0), sqm=Q.stride(1),
                             skh=D, skn=Hkv * D, num_warps=8, num_stages=2)
        cand = torch.tensor([[0, 2, 5], [1, 3, 4]], dtype=torch.int64)
        oa, ob = torch.empty(Hq, 3, M), torch.empty(Hq, 3, M)
        S3._scan_cand[(Hq, 3)](Q, K, t, cand, oa, ob, G=2, SINK=4, M=M, D=D, BN=128, BD=64, sqh=Q.stride(0), sqm=Q.stride(1),
                               skh=D, skn=Hkv * D, num_warps=8, num_stages=2)
        for h in range(Hq):
            for c, b in enumerate(cand[h].tolist()):
                self.assertTrue(torch.equal(oa[h, c], na[h, b]))
                self.assertTrue(torch.equal(ob[h, c], nb0[h] if b == 0 else na[h, b]))

    def test_lse_and_mass2_kernels(self):
        Hq, NB, M, nblk = 3, 40, 64, 33
        oa = torch.randn(Hq, NB, M) * 2 + 5
        oa[:, nblk + 3:, :] = float("-inf")
        ob0 = torch.randn(Hq, M) * 2 + 4.9
        lse = torch.empty(Hq, M)
        S3._lse_k[(Hq, M // 8)](oa, lse, NB, M=M, MR=8, CB=16, num_warps=4)
        self.assertTrue(torch.allclose(lse, torch.logsumexp(oa, 1), rtol=1e-6, atol=1e-6))
        P = torch.empty(Hq, NB)
        S3._mass2_k[(Hq, (NB + 15) // 16)](oa, ob0, lse, P, NB, M=M, CB=16, num_warps=4)
        blk = oa.clone(); blk[:, 0] = ob0
        Pr = torch.exp(blk - torch.logsumexp(oa, 1)[:, None, :]).sum(2)
        self.assertTrue(torch.allclose(P, Pr, rtol=1e-5, atol=1e-7), (P - Pr).abs().max())

    def test_topin_ties_lowest_index(self):
        P = torch.zeros(1, 16); P[0, [2, 5, 9, 11, 12]] = 1.0; P[0, 7] = 2.0
        ids = torch.zeros(1, 4, dtype=torch.int64)
        S3._topin_k[(1,)](P, torch.tensor([16]), ids, 16, NBP=16, K=4, num_warps=4)
        self.assertEqual(ids[0].tolist(), [2, 5, 7, 9])

    def ref_top(self, st):
        return torch.stack([torch.arange(5, 69), torch.arange(0, 64)]).long()

    def _rows(self, st, h, count):
        return [bytes(st.Kp[h, r, 0].view(torch.int16).numpy().tobytes()) + bytes(st.Vp[h, r, 0].view(torch.int16).numpy().tobytes())
                for r in range(count)]

    def _ref_pack(self, st, top):
        sel = GA.block_keys(top, st._gq_nblk)
        GA.pack_fixed(st, sel, st._gq_lo)

    def test_pack_exact_bytes(self):
        st = make_st()
        for top in (self.ref_top(st), torch.stack([torch.arange(0, 64), torch.arange(3, 67)]).long()):
            self._ref_pack(st, top)
            ref_clp = st.clp.clone()
            ref_rows = [self._rows(st, h, int(ref_clp[h])) for h in range(st.Hq)]
            st.Kp.zero_(); st.Vp.zero_(); st.clp.zero_()
            S3.pack_exact(st, top)
            self.assertTrue(torch.equal(st.clp, ref_clp), (st.clp, ref_clp))
            for h in range(st.Hq):
                self.assertEqual(self._rows(st, h, int(ref_clp[h])), ref_rows[h])

    def test_pack_delta_multiset_and_not_rewritten(self):
        st = make_st()
        S3.ensure_sp_buffers(st)
        tops = [torch.stack([torch.arange(5, 69), torch.arange(0, 64)]).long(),
                torch.stack([torch.arange(5, 69), torch.arange(1, 65)]).long(),
                torch.stack([torch.arange(6, 70), torch.arange(0, 64)]).long()]
        for i, top in enumerate(tops):
            if i > 0:
                for _ in range(2):
                    n = int(st.cld[0])
                    st.Kd[0, n] = torch.randn(1, 256).to(torch.bfloat16); st.Vd[0, n] = torch.randn(1, 256).to(torch.bfloat16)
                    st.cld += 1
            prev = st._sp_prev.clone()
            sl, chg = S3.assign_slots(prev, top)
            for h in range(2):
                ps, pc = S3.assign_slots_py(prev[h].tolist(), top[h].tolist())
                self.assertEqual(ps, sl[h].tolist()); self.assertEqual(pc, chg[h].tolist())
            before = st.Kp.clone()
            S3.pack_delta(st, top)
            n, lo = int(st.cld[0]), int(st._gq_lo[0])
            ref = make_st()
            ref.Kd, ref.Vd, ref.cld = st.Kd, st.Vd, st.cld
            self._ref_pack(ref, top)
            self.assertTrue(torch.equal(ref.clp, st.clp), (ref.clp, st.clp))
            for h in range(2):
                self.assertEqual(sorted(self._rows(st, h, int(st.clp[h]))), sorted(self._rows(ref, h, int(ref.clp[h]))))
                rows = self._rows(st, h, int(st.clp[h]))
                self.assertEqual(len(rows), len(set(rows)))
            if i == 1:
                same = (~chg[0]).nonzero().flatten()
                self.assertGreater(len(same), 50)
                for s in same[:5].tolist():
                    a, b = 4 + 128 * s, 4 + 128 * (s + 1)
                    self.assertTrue(torch.equal(before[0, a:b], st.Kp[0, a:b]))
            self.assertEqual(int(st.clp[0]) if True else 0, int(ref.clp[0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
