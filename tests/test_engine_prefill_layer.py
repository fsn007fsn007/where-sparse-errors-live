"""CPU check of the exact prefill layer: output equals plain causal attention and K/V are stashed for the decode-state loader."""
import os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from pinpoint.engine import fastgen_base as fb
from pinpoint.engine import qwen_decode as qd


class PrefillLayerTest(unittest.TestCase):
    def test_exact_output_and_stash(self):
        torch.manual_seed(0)
        Hq, Hkv, n, d = 4, 2, 37, 8
        q, k, v = torch.randn(1, Hq, n, d), torch.randn(1, Hkv, n, d), torch.randn(1, Hkv, n, d)
        h = qd.DecLayer(3)
        h.__class__ = fb.PrefillLayer
        qd.CHUNK["last"] = True
        out = h(q, k, v, d ** -0.5)
        ref = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(Hq // Hkv, 1), v.repeat_interleave(Hq // Hkv, 1),
                                                               is_causal=True, scale=d ** -0.5).transpose(1, 2)
        self.assertEqual(tuple(out.shape), (1, n, Hq, d))
        self.assertTrue(torch.allclose(out, ref, atol=1e-5))
        self.assertEqual(tuple(h.stash["k"].shape), (Hkv, n, d))
        self.assertTrue(torch.equal(h.stash["k"], k[0]))

    def test_non_last_chunk_does_not_stash(self):
        q, k, v = torch.randn(1, 2, 5, 4), torch.randn(1, 1, 5, 4), torch.randn(1, 1, 5, 4)
        h = qd.DecLayer(3)
        h.__class__ = fb.PrefillLayer
        qd.CHUNK["last"] = False
        try:
            h(q, k, v, 0.5)
        finally:
            qd.CHUNK["last"] = True
        self.assertIsNone(h.stash)

    def test_single_token_call_is_an_error(self):
        h = qd.DecLayer(3)
        h.__class__ = fb.PrefillLayer
        with self.assertRaises(RuntimeError):
            h(torch.randn(1, 2, 1, 4), torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4), 0.5)


if __name__ == "__main__":
    unittest.main()
