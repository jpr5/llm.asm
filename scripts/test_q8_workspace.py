"""Check Q8_0 row packing against deterministic pre-change bytes."""
import hashlib
import unittest

import numpy as np

import export_weights as ew


class PackingTests(unittest.TestCase):
    def test_wire_bytes(self):
        # Integer-derived weights include zeros, signed ties and a strided input.
        x = np.arange(7 * 512).reshape(7, 512)
        w = (((x * 37) % 257 - 128) / 128).astype(np.float32)[:, ::2]
        w[0] = 0
        w[1, :32] = -0.5
        original = w.copy()
        with np.errstate(divide="raise"):
            data = ew.quantize_matrix_q8_0_row_split(w, "fp16")
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "5817c6f0bd2a592db4a1a31c6345456c380170490a576b03ba6426798dc494a7")
        with np.errstate(divide="raise"):
            data = ew.quantize_matrix_q8_0_row_split(w, "fp32")
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "fbe320593baee0922009074a554d0abb9f8a5c7faeab3a69aeabcbdf98749fa8")
        np.testing.assert_array_equal(w, original)


if __name__ == "__main__":
    unittest.main()
