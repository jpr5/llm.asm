#!/usr/bin/env python3
"""Load damaged checkpoint headers through the Mini-GPT CLI."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


BINARY = Path(__file__).resolve().parents[1] / "build/asm-gpt-train"
FIELDS = ("V", "D", "L", "H", "FF", "T")


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "corpus"
        self.data.write_bytes(b"the quick brown fox jumps over a lazy dog " * 40)
        self.ckpt = self.root / "good.ckpt"
        result = subprocess.run(
            [BINARY, "--data", self.data, "--layers", "1", "--dim", "16",
             "--heads", "1", "--hidden", "16", "--seq", "16", "--steps", "1",
             "--batch", "1", "-t", "1", "--eval-every", "0",
             "--sample-every", "0", "--plain", "--save", self.ckpt],
            capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def damaged(self, **change):
        # Rewrite one header field and size n_params and the weights to match
        data = self.ckpt.read_bytes()
        shape = dict(zip(FIELDS, struct.unpack_from("<6I", data, 8)))
        shape.update(change)
        v, d, l, h, ff, t = (shape[k] for k in FIELDS)
        n = 2 * v * d + d + l * (2 * d + 4 * d * d + 3 * d * ff)
        header = bytearray(data[:64])
        struct.pack_into("<6I", header, 8, v, d, l, h, ff, t)
        struct.pack_into("<Q", header, 40, n)
        path = self.root / "bad.ckpt"
        path.write_bytes(bytes(header) + data[64:576] + bytes(4 * n))
        return path

    def sample(self, ckpt):
        return subprocess.run(
            [BINARY, "--load", ckpt, "--sample-only", "--prompt", "the ",
             "--sample-tokens", "8", "--temp", "0", "-t", "1"],
            capture_output=True, timeout=10,
        )

    def test_saved_checkpoint_loads(self):
        result = self.sample(self.ckpt)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_bad_header_is_rejected(self):
        for change in [{"H": 0}, {"H": 3, "D": 32}, {"D": 24}, {"FF": 24},
                       {"T": 0}, {"V": 0}, {"V": 300}]:
            with self.subTest(**change):
                result = self.sample(self.damaged(**change))
                self.assertEqual(result.returncode, 4, result.stderr)
                self.assertIn(b"failed to load checkpoint", result.stderr)

    def test_shape_past_64_bits_is_rejected(self):
        # sizes of the activation arena that would leave 64 bits: refused before anything is allocated
        for change in [{"T": 0x80000000}, {"T": 0xFFFFFFFF}, {"T": 65536}, {"L": 0, "FF": 0xFFFFFFF0, "T": 0x10000000}]:
            with self.subTest(**change):
                result = self.sample(self.damaged(**change))
                self.assertEqual(result.returncode, 4, result.stderr)
                self.assertIn(b"failed to load checkpoint", result.stderr)

    def sample_table(self, table):
        # every token decodes to the bytes of the table in turn
        data = bytearray(self.ckpt.read_bytes())
        data[64:320] = (table * 256)[:256]
        path = self.root / "table.ckpt"
        path.write_bytes(data)
        result = subprocess.run(
            [BINARY, "--load", path, "--sample-only", "--sample-tokens", "200", "--temp", "5", "-t", "1"],
            capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_control_codes_are_written_as_text(self):
        for byte in (0x00, 0x07, 0x08, 0x0D, 0x1B, 0x7F):
            with self.subTest(byte=byte):
                out = self.sample_table(bytes([byte]))
                self.assertNotIn(bytes([byte]), out)
                self.assertIn(b"\\x%02x" % byte, out)
        out = self.sample_table(b"\xc2\x9b")
        self.assertNotIn(b"\xc2\x9b", out)

    def test_text_is_written_as_it_is(self):
        for table in (b"\n", b"\t", b"~", b" ", b"\xe2\x80\x94"):
            with self.subTest(table=table):
                self.assertLessEqual(set(self.sample_table(table)), set(table + b"\n"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
