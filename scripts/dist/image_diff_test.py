#!/usr/bin/env python3
"""image_diff_test.py -- image-diff.py with a stand-in for crane: a changed program is never "the same", whatever stands beside
it. Run by scripts/dist/test.sh."""
import io
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest

DIFF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "image-diff.py")


class Diff(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        with open(os.path.join(self.d.name, "crane"), "w") as f:
            f.write('#!/bin/sh\ncase $1 in config) echo "{}" ;; export) cat "%s/$4" ;; esac\n' % self.d.name)
        os.chmod(f.name, 0o755)

    def image(self, name, entries):
        with tarfile.open(os.path.join(self.d.name, name), "w") as t:
            for n, x in entries:
                i = tarfile.TarInfo(n)
                if isinstance(x, bytes):
                    i.size = len(x)
                    t.addfile(i, io.BytesIO(x))
                else:
                    i.type, i.linkname = x
                    t.addfile(i)

    def diff(self, a, b):
        self.image("a", a)
        self.image("b", b)
        r = subprocess.run([sys.executable, DIFF, "a", "b", "--expect-same", "/asm-llm"], capture_output=True, text=True,
                           env=dict(os.environ, PATH=self.d.name + os.pathsep + os.environ["PATH"]))
        return r.returncode, r.stdout + r.stderr

    def test_same(self):
        self.assertEqual(self.diff([("asm-llm", b"1"), ("server", b"1")], [("./asm-llm", b"1"), ("server", b"2")])[0], 0)

    def test_changed(self):
        old = [("asm-llm", b"1")]
        for new in ([("asm-llm", b"2")], [("asm-llm", b"2"), (".asm-llm", b"1")], [("asm-llm", b"2"), ("..asm-llm", b"1")], [(".asm-llm", b"1")],
                    [("asm-llm", (tarfile.SYMTYPE, "x"))], [("x", b"1"), ("asm-llm", (tarfile.LNKTYPE, "x"))], [("asm-llm", (tarfile.CHRTYPE, ""))],
                    [("asm-llm", b"2"), ("./asm-llm", b"1")]):
            code, said = self.diff(old, new)
            self.assertNotEqual(code, 0, (new, said))
            self.assertNotIn("Traceback", said)


if __name__ == "__main__":
    unittest.main()
