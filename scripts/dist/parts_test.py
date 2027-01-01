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


def tar(*entries):
    """A layer with these entries: (name, bytes), or (name, type of tar, where it points)"""
    o = io.BytesIO()
    with tarfile.open(fileobj=o, mode="w") as t:
        for name, *x in entries:
            i = tarfile.TarInfo(name)
            if len(x) == 2:
                i.type, i.linkname = x
                t.addfile(i)
            else:
                i.size = len(x[0])
                t.addfile(i, io.BytesIO(x[0]))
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
        cls.image("proof", "qwen3", attest=False)
        cls.image("later", "qwen35", version="2.0.0")
        cls.image("other", "qwen35", server=b"another server")
        cls.image("joined", "qwen3", joined=True)
        cls.image("gpu", "qwen3", gpu=True, server=b"gpu server")
        cls.image("whole3", "qwen3", says=b" built without splitting")         # as published
        cls.image("whole35", "qwen35", says=b" built without splitting")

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
    def image(cls, tag, arch, version="1.2.3", attest=True, server=b"server", joined=False, gpu=False, more=(), says=b""):
        index = [{"digest": sha(b"x"), "size": 1, "platform": {"architecture": "unknown", "os": "unknown"}}]
        for machine in ("amd64",) if gpu else ("amd64", "arm64"):
            engine = machine.encode() + (arch.encode() if machine == "amd64" else b"") + says
            layers = [layer(asm_llm=engine), layer(model__model=b"weights"), layer(server=server + machine.encode() + says),
                      layer(licenses__BUILD=json.dumps({"model": {"arch": arch}}).encode())]
            if joined:
                layers[0:3] = [layer(asm_llm=engine, server=server)]
            layers += more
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
        p = self.run_parts(*self.refs("q3", "q35"))
        self.assertEqual((p["version"], p["revision"]), ("1.2.3", "ab" * 20))
        have = {(x["name"], x["platform"], x.get("arch")): x for x in p["parts"]}
        self.assertEqual(set(have), {(n, "linux/" + m, a) for m in ("amd64", "arm64") for n, a in
                                     (("engine", "qwen3"), ("engine", "qwen35"), ("server", None))})
        self.assertEqual(have["engine", "linux/arm64", "qwen3"]["layer"], have["engine", "linux/arm64", "qwen35"]["layer"])
        x = have["engine", "linux/amd64", "qwen35"]
        flat = gzip.decompress(self.blobs[x["layer"]])
        self.assertEqual((x["diff_id"], x["sha256"], x["repository"]), (sha(flat), hashlib.sha256(b"amd64qwen35").hexdigest(), self.repo))

    def test_a_server_without_attestation(self):
        self.assertIn("its server was built without attestation", self.run_parts(*self.refs("q3", "proof")))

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

    def test_a_layer_that_covers(self):
        """What tie build takes is what runs in the image that was signed, or nothing"""
        def engine(*more):
            self.image("covered", "qwen3", more=[tar(*l) for l in more])
            p = self.run_parts(*self.refs("covered"))
            return p if isinstance(p, str) else {x["sha256"] for x in p["parts"] if x["name"] == "engine" and x["platform"] == "linux/amd64" and x["arch"] == "qwen3"}
        own, other = {hashlib.sha256(b"amd64qwen3").hexdigest()}, {hashlib.sha256(b"other").hexdigest()}
        for name in ("asm-llm", "./asm-llm", "/asm-llm", "x/../asm-llm", ".//asm-llm"):
            self.assertEqual(engine([(name, b"other")]), other, name)                                   # a layer of its own: that is the engine
            self.assertIn("each in its own layer", engine([(name, b"other"), ("more", b"x")]), name)    # and here no layer has it alone
        for mark in (".wh.asm-llm", "./.wh.asm-llm", ".wh..wh..opq"):
            self.assertIn("each in its own layer", engine([(mark, b"")]), mark)
        for what in (tarfile.DIRTYPE, ), (tarfile.SYMTYPE, ), (tarfile.LNKTYPE, ):
            self.assertIsInstance(engine([("asm-llm", what[0], "server")]), str)
        self.assertIsInstance(engine([("asm-llm/more", b"x")]), str)
        # these are other files, whatever they look like
        for name in (".asm-llm", "..asm-llm", "x/asm-llm", "asm-llm.", "x/.wh.asm-llm"):
            self.assertEqual(engine([(name, b"other")]), own, name)
        for name in (".licenses/BUILD.JSON", "..licenses/BUILD.JSON"):
            self.assertEqual(engine([(name, b'{"model": {"arch": "qwen35"}}')]), own, name)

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

    def test_steering(self):
        """Programs with the module that steers and without it: the file says which it is, and there is no list with half of either kind"""
        def elf(machine, what):
            return (b"\x7fELF".ljust(18) + machine + what)
        x86, arm, none = b"\x3e\0", b"\xb7\0", b" error: --steer: this engine was built without steering"
        with tempfile.TemporaryDirectory() as t:
            def boot(name, data):
                with open(os.path.join(t, name.replace(":", "-")), "wb") as f:
                    f.write(data)
                return ["--boot", "%s=%s" % (name, f.name)]
            half = boot("engine-amd64:qwen3", elf(x86, b"3" + none)) + boot("engine-amd64:qwen35", elf(x86, b"35" + none)) + boot("engine-arm64", elf(arm, none))
            whole = half + boot("server-amd64", elf(x86, none)) + boot("server-arm64", elf(arm, none))
            run = lambda *a: self.run_parts("--layout", "DIR/l", *a, *self.refs("q3", "q35"))
            self.assertIn("server for linux/amd64: only the one with steering is there", run(*half))
            self.assertIn("boot qwen3 for linux/arm64: only the one without steering is there", run(*whole, *boot("arm64", b"MZ" + none)))
            p = run(*whole)["parts"]
            self.assertIn("is no program for arm64", run(*whole, *boot("engine-arm64", elf(x86, none))))
        kinds = {}
        for x in p:
            kinds.setdefault((x["name"], x["platform"], x.get("arch")), []).append(x.get("steering"))
        self.assertEqual((len(kinds), {tuple(k) for k in kinds.values()}), (6, {(None, True)}))

    def test_from(self):
        """The folders of build-parts.sh: with one of them every program that tie build can ask for has to be there, with every choice of modules"""
        with tempfile.TemporaryDirectory() as t:
            sets = ("10", "00", "11", "01")
            for v in sets:
                d = os.path.join(t, v)
                subprocess.run(["sh", os.path.join(HERE, "build-parts.sh"), d], check=True, capture_output=True, env=dict(os.environ, DRY_RUN="1", STEERING=v[0], SPLITTING=v[1]))
                says = (b"" if v[0] == "1" else b" built without steering") + (b"" if v[1] == "1" else b" built without splitting")
                with open(os.path.join(d, "parts.list")) as f:
                    for name, file in (l.split() for l in f):
                        head = b"MZ" if file.endswith(".efi") else b"\x7fELF".ljust(18) + (b"\xb7\0" if "arm64" in file else b"\x3e\0")
                        with open(os.path.join(d, file), "wb") as g:
                            g.write(head + file.encode() + says)
            run = lambda *l: self.run_parts("--layout", "DIR/l", *(x for v in l for x in ("--from", os.path.join(t, v))), *self.refs("whole3", "whole35"))
            said = run(*sets)
            self.assertIn("tie build would miss: firmware-nvidia", said)
            self.assertNotIn(";", said)
            for gone in sets[1:]:       # each of the sets is missed, and by its modules' names
                self.assertRegex(run(*(v for v in sets if v != gone)), "steering|splitting")
            # one program with splitting but not without steering
            with open(os.path.join(t, "01", "parts.list")) as f:
                l = f.readlines()
            with open(os.path.join(t, "01", "parts.list"), "w") as f:
                f.writelines(x for x in l if not x.startswith("server-arm64 "))
            self.assertRegex(run(*sets), "server for linux/arm64")

    def test_splitting(self):
        """The module that only the CPU containers' programs can have: a boot file and a GPU's program are never asked about it"""
        def elf(machine, what):
            return (b"\x7fELF".ljust(18) + machine + what)
        x86, arm, none = b"\x3e\0", b"\xb7\0", b" error: --split: this engine was built without splitting"
        with tempfile.TemporaryDirectory() as t:
            def boot(name, data):
                with open(os.path.join(t, name.replace(":", "-")), "wb") as f:
                    f.write(data)
                return ["--boot", "%s=%s" % (name, f.name)]
            half = boot("engine-amd64:qwen3", elf(x86, b"3" + none)) + boot("engine-amd64:qwen35", elf(x86, b"35" + none)) + boot("engine-arm64", elf(arm, none))
            whole = half + boot("server-amd64", elf(x86, none)) + boot("server-arm64", elf(arm, none))
            run = lambda *a: self.run_parts("--layout", "DIR/l", *a, *self.refs("q3", "q35", "gpu"))
            self.assertIn("server for linux/amd64: only the one with splitting is there", run(*half))
            p = run(*whole, *boot("arm64", b"MZ" + none))["parts"]
            # without steering as well: then each of the two has to be there with splitting and without
            both = b" built without steering" + none
            self.assertIn("only the one", run(*whole, *boot("server-arm64", elf(arm, both))))
        kinds = {}
        for x in p:
            kinds.setdefault((x["name"], x["platform"], x.get("arch")), []).append(x.get("splitting"))
        cpu = {k: tuple(v) for k, v in kinds.items() if k[0] in ("engine", "server")}
        self.assertEqual((len(cpu), set(cpu.values())), (6, {(None, True)}))
        self.assertEqual({k[0]: v for k, v in kinds.items() if k not in cpu}, {"boot": [None], "gpu-nvidia-linux": [None], "server-gpu": [None]})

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
        self.assertEqual(rows([{"row": "qwen3-0.6b-q8_0", "kind": "eval"}] + s),
                         ["r/n:server-qwen3-4b-q4_k_m-v1.2.3", "r/n:server-kev-4b-q8_0-v1.2.3"])
        self.assertEqual(rows(s, "a b")[-1], "r/n:gpu-a-v1.2.3")
        # the server of an image that downloads its model is another one
        self.assertEqual(rows([{"row": "gpt-oss-20b-mxfp4", "kind": "server"}] + s, "gpt-oss-20b-mxfp4 qwen3-4b-q4_k_m"),
                         ["r/n:server-qwen3-4b-q4_k_m-v1.2.3", "r/n:server-kev-4b-q8_0-v1.2.3", "r/n:gpu-qwen3-4b-q4_k_m-v1.2.3"])
        self.assertIn("no server image of each engine build", rows(s[:2]))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1], verbosity=0)
