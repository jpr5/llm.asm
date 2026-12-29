#!/usr/bin/env python3
"""parts_test.py -- parts.py against a stand-in registry with small images. Run by test.sh."""
import gzip
import hashlib
import http.server
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "parts.py")


def sha(b):
    return "sha256:" + hashlib.sha256(b).hexdigest()


def layer(**files):
    o = io.BytesIO()
    with tarfile.open(fileobj=o, mode="w") as t:
        for n, b in files.items():
            i = tarfile.TarInfo(n.replace("__", "/").replace("asm_llm", "asm-llm").replace("tie_gpu", "tie-gpu").replace("BUILD", "BUILD.JSON"))
            i.size = len(b)
            t.addfile(i, io.BytesIO(b))
    return gzip.compress(o.getvalue(), mtime=0)


class Parts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blobs, cls.tags = {}, {}

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                at = self.path.rsplit("/", 1)[1]
                b = cls.tags.get(at) or cls.blobs.get(at)
                self.send_response(200 if b else 404)
                self.send_header("Content-Length", str(len(b or b"")))
                self.end_headers()
                self.wfile.write(b or b"")

            def log_message(self, *a):
                pass
        cls.s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=cls.s.serve_forever, daemon=True).start()
        cls.repo = "127.0.0.1:%d/o/tie" % cls.s.server_port
        cls.image("q3", "qwen3")
        cls.image("q35", "qwen35")
        cls.image("proof", "qwen3", attest=True)
        cls.image("later", "qwen35", version="2.0.0")
        cls.image("other", "qwen35", server=b"another server")
        cls.image("joined", "qwen3", joined=True)
        cls.image("gpu", "qwen3", gpu=True, server=b"gpu server")

    @classmethod
    def tearDownClass(cls):
        cls.s.shutdown()
        cls.s.server_close()

    @classmethod
    def put(cls, b):
        if not isinstance(b, bytes):
            b = json.dumps(b).encode()
        cls.blobs[sha(b)] = b
        return {"digest": sha(b), "size": len(b)}

    @classmethod
    def image(cls, tag, arch, version="1.2.3", attest=False, server=b"server", joined=False, gpu=False):
        index = [{"digest": sha(b"x"), "size": 1, "platform": {"architecture": "unknown", "os": "unknown"}}]
        for machine in ("amd64",) if gpu else ("amd64", "arm64"):
            engine = machine.encode() + (arch.encode() if machine == "amd64" else b"")
            layers = [layer(asm_llm=engine), layer(model__model=b"weights"), layer(server=server + machine.encode() + (b"+" if attest else b"")),
                      layer(licenses__BUILD=json.dumps({"model": {"arch": arch}}).encode())]
            if joined:
                layers[0:3] = [layer(asm_llm=engine, server=server)]
            oci = "org.opencontainers.image."
            labels = {oci + "version": version, oci + "revision": "ab" * 20, oci + "created": "2026-12-23T09:34:45-08:00", "x.build.attest": "1" if attest else "0"}
            if gpu:
                layers[0] = layer(tie_gpu=b"\x7fELF gpu")
                labels["io.github.jpr5.tie.gpu-family"] = "nvidia-linux"
            m = cls.put({"config": cls.put({"config": {"Labels": labels}}), "layers": [cls.put(l) for l in layers]})
            index.append(dict(m, platform={"architecture": machine, "os": "linux"}))
        cls.tags[tag] = json.dumps({"manifests": index}).encode()

    def run_parts(self, *args):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        out = os.path.join(self.dir.name, "parts.json")
        r = subprocess.run([sys.executable, PARTS, "--out", out] + [a.replace("DIR", self.dir.name) for a in args], capture_output=True, text=True)
        if r.returncode:
            self.assertFalse(os.path.exists(out))
            return r.stderr
        with open(out) as f:
            return json.load(f)

    def refs(self, *tags):
        return ["%s:%s" % (self.repo, t) for t in tags]

    def test_list(self):
        p = self.run_parts(*self.refs("q3", "q35", "proof"))
        self.assertEqual((p["version"], p["revision"]), ("1.2.3", "ab" * 20))
        have = {(x["name"], x["platform"], x.get("arch")): x for x in p["parts"]}
        self.assertEqual(set(have), {(n, "linux/" + m, a) for m in ("amd64", "arm64") for n, a in
                                     (("engine", "qwen3"), ("engine", "qwen35"), ("server", None), ("server-attest", None))})
        self.assertEqual(have["engine", "linux/arm64", "qwen3"]["layer"], have["engine", "linux/arm64", "qwen35"]["layer"])
        x = have["engine", "linux/amd64", "qwen35"]
        flat = gzip.decompress(self.blobs[x["layer"]])
        self.assertEqual((x["diff_id"], x["sha256"], x["repository"]), (sha(flat), hashlib.sha256(b"amd64qwen35").hexdigest(), self.repo))

    def test_gpu(self):
        p = self.run_parts(*self.refs("q3", "gpu"))
        servers = {x["name"]: x["sha256"] for x in p["parts"] if x["name"].startswith("server") and x["platform"] == "linux/amd64"}
        self.assertEqual(servers, {n: hashlib.sha256(b + b"amd64").hexdigest() for n, b in (("server", b"server"), ("server-gpu", b"gpu server"))})
        x = [x for x in p["parts"] if x["name"].startswith("gpu")]
        self.assertEqual([(i["name"], i["platform"], i["sha256"]) for i in x], [("gpu-nvidia-linux", "linux/amd64", hashlib.sha256(b"\x7fELF gpu").hexdigest())])

    def test_refused(self):
        self.assertIn("another release", self.run_parts(*self.refs("q3", "later")))
        self.assertIn("another server", self.run_parts(*self.refs("q3", "other")))
        self.assertIn("each in its own layer", self.run_parts(*self.refs("joined")))
        self.assertIn("404", self.run_parts(*self.refs("none")))
        self.assertIn("--boot needs --layout", self.run_parts("--boot", "arm64=x", *self.refs("q3")))

    def test_digest(self):
        top = self.tags["q3"]
        self.tags[sha(top)] = top
        ref = self.refs("q3")[0] + "@"
        self.assertEqual(self.run_parts(ref + sha(top)), self.run_parts(*self.refs("q3")))
        # the tag was moved, or the registry gives other bytes under the digest
        other = sha(b"signed")
        self.tags[other] = top
        self.assertIn("other bytes than its digest says", self.run_parts(ref + other))
        self.assertIn("want REGISTRY/NAME:TAG", self.run_parts(ref + "sha256:0"))

    def test_layout(self):
        with tempfile.TemporaryDirectory() as t:
            for n in ("a", "b"):
                with open(os.path.join(t, n), "wb") as f:
                    f.write(b"MZ" + n.encode())
            with open(os.path.join(t, "no"), "wb") as f:
                f.write(b"ELF")
            with open(os.path.join(t, "gpu"), "wb") as f:
                f.write(b"\x7fELF gpu")
            self.assertIn("no boot file", self.run_parts("--layout", "DIR/l", "--boot", "arm64=%s/no" % t, *self.refs("q3")))
            p = self.run_parts("--layout", "DIR/l", "--boot", "arm64=%s/a" % t, "--boot", "amd64:qwen3=%s/b" % t, "--boot", "amd64:qwen35:attest=%s/a" % t,
                               "--boot", "gpu-nvidia-linux=%s/gpu" % t, "--boot", "gpu-nvidia-ad10x:disk=%s/b" % t, "--boot", "server-gpu=%s/gpu" % t,
                               *self.refs("q3", "q35"))
        gpu = [x for x in p["parts"] if x["name"] == "server-gpu"]
        self.assertEqual([(x["platform"], x["sha256"]) for x in gpu], [("linux/amd64", hashlib.sha256(b"\x7fELF gpu").hexdigest())])
        boots = {(x["name"], x["platform"], x.get("arch")): x for x in p["parts"] if x["name"].startswith("boot")}
        self.assertEqual(set(boots), {("boot", "linux/arm64", "qwen3"), ("boot", "linux/arm64", "qwen35"), ("boot", "linux/amd64", "qwen3"),
                                      ("boot-attest", "linux/amd64", "qwen35"), ("boot-gpu-nvidia-ad10x", "linux/amd64", None)})
        d = os.path.join(self.dir.name, "l")

        def blob(x):
            with open(os.path.join(d, "blobs", *x["digest"].split(":")), "rb") as f:
                b = f.read()
            self.assertEqual((sha(b), len(b)), (x["digest"], x["size"]))
            return b
        with open(os.path.join(d, "index.json")) as f:
            index = json.load(f)
        layers = {}
        for m in index["manifests"]:
            i = json.loads(blob(m))
            c = json.loads(blob(i["config"]))
            self.assertEqual(c["rootfs"]["diff_ids"], [sha(gzip.decompress(blob(l))) for l in i["layers"]])
            layers.update({l["digest"]: l for l in i["layers"]})
        self.assertEqual(set(layers), {x["layer"] for x in p["parts"]})     # every part is in it, each once

    def test_firmware(self):
        # NVIDIA's files are not here: only that another file is refused, and what stands beside them
        with tempfile.TemporaryDirectory() as t:
            for n in ("gsp_ga10x.bin", "LICENSE"):
                with open(os.path.join(t, n), "wb") as f:
                    f.write(b"another")
            self.assertIn("is not NVIDIA's of", self.run_parts("--layout", "DIR/l", "--boot", "firmware-nvidia=" + t, *self.refs("q3")))
        sys.path.insert(0, HERE)
        import parts
        pins = {n: (7, hashlib.sha256(b"another").hexdigest()) for n in ("gsp_ga10x.bin", "LICENSE")}
        with tempfile.TemporaryDirectory() as t:
            os.makedirs(os.path.join(t, "gpu"))
            os.makedirs(os.path.join(t, "scripts", "gpu"))
            with open(os.path.join(t, "gpu", "firmware.pins"), "w") as f:
                f.write("version 1.2\n" + "".join("file x/%s %d %s\n" % ((n,) + p) for n, p in pins.items()))
            with open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts", "gpu", "firmware.sh")) as f, \
                    open(os.path.join(t, "scripts", "gpu", "firmware.sh"), "w") as g:
                g.write(f.read())
            for n in pins:
                with open(os.path.join(t, n), "wb") as f:
                    f.write(b"another")
            was, parts.ROOT = parts.ROOT, t
            try:
                x, b = parts.firmware(t, "r/n")
            finally:
                parts.ROOT = was
        self.assertEqual((x["name"], x["version"], x["sha256"], x["layer"]), ("firmware-nvidia", "1.2", pins["LICENSE"][1], sha(b)))
        with tarfile.open(fileobj=io.BytesIO(b)) as l:
            files = {m.name: l.extractfile(m).read() for m in l}
        self.assertEqual(list(files), ["GSP.DAT", "NVIDIA/LICENSE.txt", "NVIDIA/README.txt"])
        self.assertIn(b"driver package 1.2,", files["NVIDIA/README.txt"])

    def test_rows(self):
        def rows(m, *gpu):
            r = subprocess.run([sys.executable, PARTS, "--rows", json.dumps(m), "r/n", "1.2.3"] + list(gpu), capture_output=True, text=True)
            return r.stdout.split() if r.returncode == 0 else r.stderr
        s = [{"row": r, "kind": "server"} for r in ("qwen3-0.6b-q4_k_m", "qwen3-4b-q4_k_m", "kev-4b-q8_0")]     # the first runs on ARM64 only
        p = {"row": "qwen3-4b-q4_k_m", "kind": "server", "attest": "-attest"}
        self.assertEqual(rows([{"row": "qwen3-0.6b-q8_0", "kind": "eval"}] + s + [p]),
                         ["r/n:server-qwen3-4b-q4_k_m-v1.2.3", "r/n:server-kev-4b-q8_0-v1.2.3", "r/n:server-qwen3-4b-q4_k_m-v1.2.3-attest"])
        self.assertEqual(rows(s + [p], "a b")[-1], "r/n:gpu-a-v1.2.3")
        # the server of an image that downloads its model is another one
        self.assertEqual(rows([{"row": "gpt-oss-20b-mxfp4", "kind": "server"}] + s, "gpt-oss-20b-mxfp4 qwen3-4b-q4_k_m"),
                         ["r/n:server-qwen3-4b-q4_k_m-v1.2.3", "r/n:server-kev-4b-q8_0-v1.2.3", "r/n:gpu-qwen3-4b-q4_k_m-v1.2.3"])
        self.assertIn("no server image of each engine build", rows(s[:2]))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1], verbosity=0)
