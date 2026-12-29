#!/usr/bin/env python3
"""test_image_kit.py -- image_kit.py on a small made-up image: what `load` writes has the packed image's configuration and
layers, bit for bit; another model, a changed layer or a changed configuration is refused. Run by scripts/dist/test.sh."""
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest

KIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "image_kit.py")


def tar(*files, gz=False):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w") as t:
        for name, data in files:
            i = tarfile.TarInfo(name)
            i.size, i.mode, i.mtime = len(data), 0o555, 1234567
            t.addfile(i, io.BytesIO(data))
    return gzip.compress(b.getvalue()) if gz else b.getvalue()


def run(*a):
    return subprocess.run([sys.executable, KIT] + list(a), capture_output=True)


class Kit(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.model = os.urandom(5 << 20) + b"end"
        self.layers = [tar(("server", b"S" * 700)), tar(("model/model.gguf", self.model)), tar(("firmware/a.bin", b"A"), ("firmware/b.bin", b"B" * 999))]
        self.config = json.dumps({"config": {"Labels": {"org.opencontainers.image.ref.name": "gpu-x-v1.2.3", "k": "v"}},
                                  "rootfs": {"type": "layers", "diff_ids": ["sha256:" + hashlib.sha256(x).hexdigest() for x in self.layers]}}).encode()
        self.id = hashlib.sha256(self.config).hexdigest()
        names = ["%d.tar.gz" % i for i in range(3)]
        with open(self.p("img.tar"), "wb") as f:
            f.write(tar(("sha256:" + self.id, self.config), *((n, gzip.compress(x) if i else x) for i, (n, x) in enumerate(zip(names, self.layers))),
                        ("manifest.json", json.dumps([{"Config": "sha256:" + self.id, "RepoTags": None, "Layers": names}]).encode())))
        with open(self.p("m.gguf"), "wb") as f:
            f.write(self.model)
        self.assertEqual(run("pack", self.p("img.tar"), self.p("kit")).returncode, 0)

    def p(self, name):
        return os.path.join(self.d.name, name)

    def test_the_same_image(self):
        self.assertLess(os.path.getsize(self.p("kit")), 5000)
        r = run("load", self.p("kit"), self.p("m.gguf"))
        self.assertEqual(r.returncode, 0, r.stderr)
        with tarfile.open(fileobj=io.BytesIO(r.stdout)) as t:
            m = json.load(t.extractfile("manifest.json"))[0]
            self.assertEqual(t.extractfile(m["Config"]).read(), self.config)
            self.assertEqual([t.extractfile(x).read() for x in m["Layers"]], self.layers)
            self.assertEqual(m["RepoTags"], ["localhost/tie-kit:gpu-x-v1.2.3"])

    def test_without_a_model(self):
        """The image of a row that downloads its model: the kit is all of it"""
        layers = [self.layers[0], self.layers[2]]
        config = json.dumps({"config": {}, "rootfs": {"type": "layers", "diff_ids": ["sha256:" + hashlib.sha256(x).hexdigest() for x in layers]}}).encode()
        with open(self.p("small.tar"), "wb") as f:
            f.write(tar(("c.json", config), ("0", layers[0]), ("1", layers[1]), ("manifest.json", json.dumps([{"Config": "c.json", "Layers": ["0", "1"]}]).encode())))
        self.assertEqual(run("pack", self.p("small.tar"), self.p("small")).returncode, 0)
        r = run("load", self.p("small"))
        self.assertEqual(r.returncode, 0, r.stderr)
        with tarfile.open(fileobj=io.BytesIO(r.stdout)) as t:
            m = json.load(t.extractfile("manifest.json"))[0]
            self.assertEqual(([t.extractfile(x).read() for x in m["Layers"]], t.extractfile(m["Config"]).read()), (layers, config))
        self.assertIsNone(json.loads(run("about", self.p("small")).stdout)["model"])
        for a, why in ((("load", self.p("small"), self.p("m.gguf")), b"has no model in it"), (("load", self.p("kit")), b"needs its model")):
            r = run(*a)
            self.assertTrue(r.returncode and why in r.stderr, r.stderr)

    def test_about_and_files(self):
        a = json.loads(run("about", self.p("kit")).stdout)
        self.assertEqual((a["image"], a["labels"]["k"], a["model"]), (self.id, "v", {"sha256": hashlib.sha256(self.model).hexdigest(), "bytes": len(self.model)}))
        self.assertEqual(run("files", self.p("kit"), self.p("out")).returncode, 0)
        got = sorted(os.path.relpath(os.path.join(d, f), self.p("out")) for d, _, fs in os.walk(self.p("out")) for f in fs)
        self.assertEqual(got, ["firmware/a.bin", "firmware/b.bin", "server"])

    def test_a_layer_that_ends_early(self):
        """in the middle of the model file: an error, and soon"""
        cut = self.layers[1][:3 << 20]
        with open(self.p("cut.tar"), "wb") as f:
            f.write(tar(("c.json", self.config), ("0", cut), ("manifest.json", json.dumps([{"Config": "c.json", "Layers": ["0"]}]).encode())))
        r = subprocess.run([sys.executable, KIT, "pack", self.p("cut.tar"), self.p("cut")], capture_output=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(b"before the end of its model/model.gguf", r.stderr)

    def test_refused(self):
        def refuses(kit, model, why):
            r = run("load", kit, model)
            self.assertNotEqual(r.returncode, 0)
            self.assertEqual(r.stdout, b"")
            self.assertIn(why, r.stderr)
        with open(self.p("other.gguf"), "wb") as f:
            f.write(bytes([self.model[0] ^ 1]) + self.model[1:])
        refuses(self.p("kit"), self.p("other.gguf"), b"is not the image's model")
        for name, why in (("layer-0.tar", b"layer-0.tar is not the image's"), ("config.json", b"the configuration is not"), ("layer-1.tar.head", b"the model's layer is not")):
            with tarfile.open(self.p("kit")) as t:
                files = [(i.name, t.extractfile(i).read()) for i in t]
            with open(self.p("bad"), "wb") as f:
                f.write(tar(*((n, d[:-1] + b"!" if n == name else d) for n, d in files), gz=True))
            refuses(self.p("bad"), self.p("m.gguf"), why)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1], verbosity=0)
