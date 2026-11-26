import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from pinpoint.prefill import pointpref_v1 as PINPOINT


def ref_dense_causal(qh, kh, vh, scaling, chunk=4096):
    Hq, n, _ = qh.shape
    G = Hq // kh.shape[0]
    off = kh.shape[1] - n
    kk, vv = kh.repeat_interleave(G, 0), vh.repeat_interleave(G, 0)
    out = torch.empty(Hq, n, vh.shape[-1], dtype=qh.dtype, device=qh.device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        mask = torch.arange(off + e)[None, :] <= (off + torch.arange(s, e))[:, None]
        out[:, s:e] = torch.nn.functional.scaled_dot_product_attention(qh[None, :, s:e], kk[None, :, :off + e], vv[None, :, :off + e],
                                                                       attn_mask=mask, scale=scaling)[0]
    return out


def mk(Hq=8, Hkv=2, n=200, nk=None, dh=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    nk = n if nk is None else nk
    return (torch.randn(Hq, n, dh, generator=g), torch.randn(Hkv, nk, dh, generator=g), torch.randn(Hkv, nk, dh, generator=g), dh ** -0.5)


class Rows(unittest.TestCase):
    def test_rows_needed(self):
        self.assertEqual(PINPOINT.rows_needed(1), 64)
        self.assertEqual(PINPOINT.rows_needed(64), 64)
        self.assertEqual(PINPOINT.rows_needed(100), 100)

    def check(self, n, nk, R):
        q, k, v, s = mk(n=n, nk=nk)
        full = ref_dense_causal(q, k, v, s)
        out = PINPOINT.attn_rows(q, k, v, s, R, ref_dense_causal)
        r = min(R, n)
        self.assertEqual(out.shape, full.shape)
        self.assertTrue(torch.allclose(out[:, n - r:], full[:, n - r:], atol=1e-6, rtol=1e-6))
        self.assertEqual(float(out[:, :n - r].abs().max()) if n > r else 0.0, 0.0)

    def test_square(self):
        self.check(200, 200, 64)

    def test_chunked_offset(self):
        self.check(120, 500, 64)

    def test_small_R(self):
        self.check(130, 130, 1)

    def test_R_ge_n(self):
        self.check(50, 80, 64)

    def test_last_row_equals_full_last_row(self):
        q, k, v, s = mk(n=300, nk=300)
        full = ref_dense_causal(q, k, v, s)
        out = PINPOINT.attn_rows(q, k, v, s, 64, ref_dense_causal)
        self.assertTrue(torch.equal(out[:, -1], full[:, -1]) or float((out[:, -1] - full[:, -1]).abs().max()) < 1e-6)


class Wrapper(unittest.TestCase):
    def setUp(self):
        PINPOINT.STATE.update(active=False, R=64, calls=0, rows=0, verify=False, verify_max=None, verify_n=0)
        self.calls = []

        def orig(qh, kh, vh, scaling, chunk=4096):
            self.calls.append(qh.shape[1])
            return ref_dense_causal(qh, kh, vh, scaling, chunk)
        self.w = PINPOINT._wrap(orig)

    def test_inactive_is_passthrough(self):
        q, k, v, s = mk(n=200)
        out = self.w(q, k, v, s)
        self.assertEqual(self.calls, [200])
        self.assertTrue(torch.equal(out, ref_dense_causal(q, k, v, s)))

    def test_active_slices_rows(self):
        q, k, v, s = mk(n=200, nk=350)
        PINPOINT.STATE["active"] = True
        out = self.w(q, k, v, s)
        self.assertEqual(self.calls, [64])
        full = ref_dense_causal(q, k, v, s)
        self.assertTrue(torch.allclose(out[:, -64:], full[:, -64:], atol=1e-6))
        self.assertEqual(float(out[:, :-64].abs().max()), 0.0)
        self.assertEqual((PINPOINT.STATE["calls"], PINPOINT.STATE["rows"]), (1, 64))

    def test_active_short_chunk_full(self):
        q, k, v, s = mk(n=40, nk=40)
        PINPOINT.STATE["active"] = True
        out = self.w(q, k, v, s)
        self.assertEqual(self.calls, [40])
        self.assertTrue(torch.equal(out, ref_dense_causal(q, k, v, s)))

    def test_R_param(self):
        q, k, v, s = mk(n=200)
        PINPOINT.STATE.update(active=True, R=100)
        self.w(q, k, v, s)
        self.assertEqual(self.calls, [100])


class Helpers(unittest.TestCase):
    @unittest.skip("driver script is not part of the release")
    def test_pp_run_helpers(self):
        import pp_run as P
        a = torch.randn(3, 5)
        self.assertEqual(P.maxdiff(a, a.clone()), (0.0, True))
        b = a.clone(); b[1, 2] += 0.5
        d, eq = P.maxdiff(a, b)
        self.assertFalse(eq); self.assertAlmostEqual(d, 0.5, places=5)
        self.assertEqual(P.total_request(10000.0, 20.0, 512), 10000.0 + 20.0 * 511)
        self.assertEqual(P.CELLS, (("exact", "dense_FA3"), ("exact", "fast_big96_R16"), ("pp", "dense_FA3"), ("pp", "fast_big96_R16")))


if __name__ == "__main__":
    unittest.main(verbosity=1)
