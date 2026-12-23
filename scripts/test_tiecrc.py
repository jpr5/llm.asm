#!/usr/bin/env python3
"""The model check file's two writers agree: scripts/tiecrc.py (the reference)
and the Go tool server/cmd/tie-crc (TIE_CRC=build/tie-crc; skipped without it).

    TIE_CRC=build/tie-crc python3 scripts/test_tiecrc.py
"""

import os
import random
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiecrc  # noqa: E402

TOOL = os.environ.get("TIE_CRC")


class TieCrc(unittest.TestCase):
    def test_check_value(self):
        self.assertEqual(tiecrc.crc32c(b"123456789"), 0xE3069283)
        self.assertEqual(tiecrc.crc32c(b"6789", tiecrc.crc32c(b"12345")), 0xE3069283)

    def test_round_trip_and_damage(self):
        data = random.Random(1).randbytes(200001)
        side = tiecrc.build(data, 4096)
        self.assertIsNone(tiecrc.check(data, side))
        bad = bytearray(data)
        bad[150000] ^= 4
        self.assertEqual(tiecrc.check(bytes(bad), side), "CRC32C mismatch at offset %d" % (150000 // 4096 * 4096))
        self.assertIn("damaged", tiecrc.check(data, side[:-1]))
        self.assertIn("has 1000 bytes", tiecrc.check(data[:1000], side))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m")
            with open(p, "wb") as f:
                f.write(data)
            self.assertEqual(tiecrc.build_file(p, 4096), side)

    @unittest.skipUnless(TOOL, "TIE_CRC not set")
    def test_same_files_as_the_go_tool(self):
        with tempfile.TemporaryDirectory() as d:
            for n, bs, part in ((1, 4096, 0), (65536, 65536, 0), (300001, 65536, 0), (300001, 8 << 20, 0), (12345, 4096, 0),
                                (300001, 65536, 131072), (131072, 65536, 131072), (12345, 4096, 4096)):
                data = random.Random(n).randbytes(n)
                m = os.path.join(d, "m")
                with open(m, "wb") as f:
                    f.write(data)
                subprocess.run([TOOL, "write", "-block", str(bs), "-part", str(part), m], check=True, stdout=subprocess.DEVNULL)
                with open(m + ".crc", "rb") as f:
                    side = f.read()
                self.assertEqual(side, tiecrc.build(data, bs, part), "n=%d block=%d part=%d" % (n, bs, part))
                self.assertEqual(int.from_bytes(side[24:28], "little"), part if n > part else 0)
                self.assertIsNone(tiecrc.check(data, side))


if __name__ == "__main__":
    unittest.main()
