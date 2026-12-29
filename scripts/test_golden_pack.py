"""A golden pack of another machine is data: golden_pack.py unpacks plain files into its folder or nothing at all, and the
tests that read a pack take no name, path or argument from it that isn't their own."""
import gzip
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(os.path.dirname(HERE), "aarch64", "tests")
sys.path.insert(0, TESTS)
import e2e  # noqa: E402
import golden_pack  # noqa: E402


def run(script, *a):
    r = subprocess.run([sys.executable, os.path.join(TESTS, script), *a], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


class Pack(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = t.name

    def pack(self, *members, cut=0, gz=0):
        b = io.BytesIO()
        with tarfile.open(fileobj=b, mode="w") as t:
            for name, what in members:
                i = tarfile.TarInfo(name)
                if isinstance(what, bytes):
                    i.size = len(what)
                    t.addfile(i, io.BytesIO(what))
                else:
                    i.type, i.linkname = what
                    t.addfile(i)
        with open(self.d + "/p.tar.gz", "wb") as f:
            f.write(gzip.compress(b.getvalue()[:-cut or None])[:-gz or None])
        return run("golden_pack.py", "unpack", self.d + "/p.tar.gz", self.d + "/to")

    def test_unpack(self):
        rc, say = self.pack(("golden", (tarfile.DIRTYPE, "")), ("golden/a.in", b"x" * 3000), ("golden-e2e/cases/t0.8-p0.9.stdout", b""))
        self.assertEqual(rc, 0, say)
        self.assertEqual(os.path.getsize(self.d + "/to/golden/a.in"), 3000)
        self.assertTrue(os.path.exists(self.d + "/to/golden-e2e/cases/t0.8-p0.9.stdout"))

    def test_all_or_nothing(self):
        good = ("golden/a.in", b"x")
        for bad in (("golden/../../out", b"x"), ("/golden/a", b"x"), ("other/a", b"x"), ("golden/a b", b"x"), ("golden/-n", b"x"),
                    ("golden/l", (tarfile.SYMTYPE, "/")), ("golden/h", (tarfile.LNKTYPE, "golden/a.in")), ("golden/f", (tarfile.FIFOTYPE, "")), good):
            rc, say = self.pack(good, bad)
            self.assertNotEqual(rc, 0, bad)
            self.assertNotIn("Traceback", say)
            self.assertFalse(os.path.exists(self.d + "/to"), bad)
        for cut, gz in ((6000, 0), (0, 20)):          # in the middle of a file, and of the compressed pack
            rc, say = self.pack(good, ("golden/b", os.urandom(5000)), cut=cut, gz=gz)
            self.assertNotEqual(rc, 0)
            self.assertNotIn("Traceback", say)

    def kernels(self, **change):
        k = dict(name="matmul", cases=1, chunks=[dict(base="matmul.0", cases=1, out_lens=[4], labels=["one"], sha256_in="", sha256_out="")])
        for x, v in change.items():
            (k if x in k else k["chunks"][0])[x] = v
        with open(self.d + "/MANIFEST.json", "w") as f:
            json.dump({"kernels": [k]}, f)
        return run("cmp_golden.py", "--a64", "x", "--golden", self.d, "--list")

    def test_kernel_names(self):
        self.assertEqual(self.kernels()[0], 0)
        for change in (dict(name="a;b"), dict(name="$(b)"), dict(name="a b"), dict(base="../a"), dict(base="/a"), dict(labels=["\x1b[2J"]), dict(cases="1")):
            rc, say = self.kernels(**change)
            self.assertNotEqual(rc, 0, change)
            self.assertIn("is not one that gen_golden.py writes", say)

    def test_cases_are_this_trees(self):
        for matrix, cases in (("qwen3", e2e.build_matrix()), ("qwen35", e2e.build_matrix_q35())):
            self.assertTrue(all(golden_pack.plain(c["name"]) for c in cases))
            man = json.loads(json.dumps(dict(matrix=matrix, cases=[dict(c, files={}) for c in cases], models=dict(models=[dict(file="m.asmbin")]))))
            e2e.check_manifest("g", man)
            for change in (lambda m: m["cases"][0].update(name="../x"), lambda m: m["cases"][0]["args"].append("--dump-logits"),
                           lambda m: m["cases"][0].update(stdin="x"), lambda m: m["cases"][0].update(files={"../x": None}),
                           lambda m: m["models"]["models"][0].update(file="/x"), lambda m: m.pop("cases")):
                bad = json.loads(json.dumps(man))
                change(bad)
                with self.assertRaises(SystemExit):
                    e2e.check_manifest("g", bad)


if __name__ == "__main__":
    unittest.main()
