#!/usr/bin/env python3
"""run_exact_test.py -- run_exact.py with made-up drivers: a run in which nothing was compared is no pass."""
import os
import struct
import subprocess
import sys
import tempfile
import unittest

RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_exact.py")
DRIVER = """import struct, sys
how = sys.argv[1]
b = sys.stdin.buffer.read()
sel = len(b) >= 8 and struct.unpack_from("<Q", b)[0] == 30
if sel:
    b = b[192:]
    if how == "crash": sys.exit(3)
    if how == "silent": sys.exit(0)
    if how == "short": sys.stdout.buffer.write(b"1234"); sys.exit(0)
    sys.stdout.buffer.write(struct.pack("<q", {"no": -1, "bits": 1}.get(how, 3)))
if b:
    out = {"wrong": b"12345679", "less": b"1234567", "more": b"123456789"}.get(how, b"12345678")
    if how == "all-left-out":
        open(sys.argv[2], "w").write("1\\n")
        out = b""
    if how == "strange-number":
        open(sys.argv[2], "w").write("7\\n")
    sys.stdout.buffer.write(out)
"""


class Run(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = d.name
        for name, b in (("g.bin", b"x" * 192), ("g.exp", b"12345678"), ("g.idx", b"one\t1\t8\n"), ("driver.py", DRIVER.encode())):
            with open(os.path.join(self.d, name), "wb") as f:
                f.write(b)

    def run_it(self, *drivers, more=()):
        args = [x for h in drivers for x in ("--driver", "%s=%s %s/driver.py %s@%s" % (h, sys.executable, self.d, h, "1:3"))]
        r = subprocess.run([sys.executable, RUN, "--golden", self.d] + args + list(more), capture_output=True, text=True)
        self.assertNotIn("Traceback", r.stderr)
        return r.returncode, r.stdout

    def test_good(self):
        self.assertEqual(self.run_it("good")[0], 0)
        for other in ("no", "bits"):            # one that this CPU can't run, beside one that it can
            code, said = self.run_it(other, "good")
            self.assertEqual((code, "SKIP" in said), (0, True), said)

    def test_not_asked(self):
        for how in ("crash", "silent", "short"):
            for drivers in ((how,), (how, "good")):
                code, said = self.run_it(*drivers)
                self.assertEqual((code, "no answer" in said), (1, True), (drivers, said))

    def test_nothing_ran(self):
        for drivers, more in ((("no",), ()), (("no", "bits"), ()), (("good",), ("--groups", "nothing*")), (("good",), ("--skip-groups", "g")), (("all-left-out",), ("--skips",))):
            self.assertEqual(self.run_it(*drivers, more=more)[0], 1, (drivers, more))

    def test_other_bytes(self):
        for how in ("wrong", "less", "more"):
            self.assertEqual(self.run_it(how)[0], 1, how)
        self.assertEqual(self.run_it("strange-number", more=("--skips",))[0], 1)


if __name__ == "__main__":
    unittest.main()
