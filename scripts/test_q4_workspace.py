"""Check Q4_0 row packing against deterministic pre-change bytes."""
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
        imp = np.arange(256, dtype=np.float32) / 256
        data = ew.quantize_matrix_q4_0_row_split(w)
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "7cf7118980c4c89adbe37b6cd0bc64de6e3e084d0fd7c869c1f1a70ebe4cd6c8")
        data = ew.quantize_matrix_q4_0_row_split(w, "none")
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "714a6534b31cfd862eb0c39acfcd5dd4908a7efbe62a7ab34ff3326b233f4683")
        data = ew.quantize_matrix_q4_0_row_split(w, imp=imp)
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "54415cf69f3315a46b5ff549bb330384f861971249d6566743afb7888a222ca0")
        data = ew.quantize_matrix_q4_0_row_split(w, "none", imp)
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "54415cf69f3315a46b5ff549bb330384f861971249d6566743afb7888a222ca0")
        np.testing.assert_array_equal(w, original)


if __name__ == "__main__":
    unittest.main()
