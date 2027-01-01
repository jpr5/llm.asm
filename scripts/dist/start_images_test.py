#!/usr/bin/env python3
"""start_images_test.py -- start-images.py against a registry of its own on this
machine: one small image, good and spoiled. Run by scripts/dist/test.sh."""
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

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "start-images.py")


def sha(b):
    return "sha256:" + hashlib.sha256(b).hexdigest()


def layer(files):
    f = io.BytesIO()
    with tarfile.open(fileobj=f, mode="w:gz") as t:
        for name, b in files.items():
            i = tarfile.TarInfo(name)
            i.size = len(b)
            t.addfile(i, io.BytesIO(b))
    return f.getvalue()


class Registry(http.server.BaseHTTPRequestHandler):
    blobs, tags, realm, asked = {}, {}, None, []

    def do_GET(self):
        # as ghcr.io: a token first, for nothing
        self.asked.append(self.headers.get("Authorization"))
        if self.path.startswith("/token"):
            return self.answer(200, b'{"token":"t"}')
        if self.headers.get("Authorization") != "Bearer t":
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Bearer realm="%s",service="s",scope="repository:o/tie:pull"' % (self.realm or "http://%s/token" % self.headers["Host"]))
            self.send_header("Content-Length", "0")
            return self.end_headers()
        ref = self.path.split("/")[-1]
        b = self.blobs.get(self.tags.get(ref, ref))
        self.answer(200 if b is not None else 404, b or b"")

    def answer(self, code, b):
        self.send_response(code)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


class Test(unittest.TestCase):
    def setUp(self):
        Registry.blobs, Registry.tags, Registry.realm, Registry.asked = {}, {}, None, []
        self.s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Registry)
        threading.Thread(target=self.s.serve_forever, daemon=True).start()
        self.host = "127.0.0.1:%d" % self.s.server_port
        self.dir = tempfile.mkdtemp()
        self.out = os.path.join(self.dir, "images.json")

    def tearDown(self):
        self.s.shutdown()
        self.s.server_close()

    def put(self, b):
        Registry.blobs[sha(b)] = b
        return {"digest": sha(b), "size": len(b)}

    def push(self, tag, attest=True, files=None, arch="amd64", model=True, more=None):
        build = json.dumps({"attest": attest, "model": {"sha256": "ab" * 32} if model else {}}).encode() + b"\n"
        files = files or {"server": b"the server", "asm-llm": b"the engine"}
        layers = [self.put(layer(files)), self.put(layer({"./licenses/BUILD.JSON": build})),
                  {"digest": "sha256:" + "0" * 64, "size": 3 << 30}]      # the model: never asked for
        layers += [self.put(layer(more))] if more else []
        man = self.put(json.dumps({"layers": layers}).encode())
        man["platform"] = {"os": "linux", "architecture": arch}
        att = dict(self.put(b"{}"), platform={"os": "unknown", "architecture": "unknown"})
        index = json.dumps({"manifests": [man, att]}).encode()
        Registry.tags[tag] = self.put(index)["digest"]
        return sha(index), build

    def run_it(self, *args):
        p = subprocess.run([sys.executable, SCRIPT, "--out", self.out] + list(args), capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def test_good(self):
        digest, build = self.push("v1-attest")
        code, said = self.run_it("m=%s/o/tie:v1-attest" % self.host)
        self.assertEqual(code, 0, said)
        with open(self.out) as f:
            i, = json.load(f)["images"]
        self.assertEqual(i, {"model": "m", "image": "%s/o/tie@%s" % (self.host, digest), "manifest": build.decode(),
                             "server_sha256": hashlib.sha256(b"the server").hexdigest(), "engine_sha256": hashlib.sha256(b"the engine").hexdigest()})

    def test_refused(self):
        self.push("plain", attest=False)
        self.push("arm", arch="arm64")
        self.push("empty", files={"other": b""})
        self.push("nomodel", model=False)
        digest, _ = self.push("changed")
        Registry.blobs[digest] += b" "          # the registry hands out other bytes
        for ref, want in (("plain", "built without attestation"), ("arm", "no image for linux/amd64"), ("empty", "no /"), ("nomodel", "names no model"),
                          ("nothing", "404")):
            code, said = self.run_it("m=%s/o/tie:%s" % (self.host, ref))
            self.assertEqual((code, want in said, os.path.exists(self.out)), (1, True, False), said)
        code, said = self.run_it("m=%s/o/tie@%s" % (self.host, digest))
        self.assertTrue(code == 1 and "other bytes" in said, said)
        for arg in ("m", "M X=y:z", "m=no-tag/at-all"):
            self.assertEqual(self.run_it(arg)[0], 1, arg)

    def test_a_layer_that_covers(self):
        """The list has the programs that run in the image, not those of a layer that a later one covers"""
        for files, want in (({"./server": b"new"}, b"new"), ({"x/../server": b"new", "more": b""}, b"new"), ({".server": b"new", "..server": b"new"}, b"the server"),
                            ({".wh.server": b""}, None), ({".wh..wh..opq": b"", "asm-llm": b"e"}, None)):
            self.push("v1", more=files)
            code, said = self.run_it("m=%s/o/tie:v1" % self.host)
            if want is None:
                self.assertTrue(code == 1 and "no /" in said, (files, said))
                continue
            self.assertEqual(code, 0, said)
            with open(self.out) as f:
                self.assertEqual(json.load(f)["images"][0]["server_sha256"], hashlib.sha256(want).hexdigest(), files)
            os.unlink(self.out)

    def test_token_from_elsewhere(self):
        self.push("v1-attest")
        kept = os.path.join(self.dir, "kept.json")
        with open(kept, "w") as f:
            json.dump({"token": "of-this-machine"}, f)
        for realm in ("file://" + kept, "file://" + kept + "#", "file://127.0.0.1" + kept, "FILE:" + kept, "ftp://127.0.0.1/x", "http://example.invalid/token", "", kept):
            Registry.realm, Registry.asked = realm or "/", []
            code, said = self.run_it("m=%s/o/tie:v1-attest" % self.host)
            self.assertEqual((code, "no https address" in said, Registry.asked), (1, True, [None]), (realm, said))

    def test_containers(self):
        def push(tag, env):
            layer_ = {"digest": "sha256:" + "0" * 64, "size": 3 * 10**9}            # never asked for
            man = self.put(json.dumps({"config": self.put(json.dumps({"config": {"Env": env}}).encode()), "layers": [layer_]}).encode())
            man["platform"] = {"os": "linux", "architecture": "amd64"}
            Registry.tags[tag] = self.put(json.dumps({"manifests": [man]}).encode())["digest"]
            return Registry.tags[tag]
        digest = push("big", ["TIE_ENGINE_PATH=/tie-gpu", "TIE_MODEL_SIZE=12100000001", "TIE_PLE_SIZE=5"])
        push("cpu", ["TIE_ENGINE_PATH=/asm-llm"])
        code, said = self.run_it("--container", "gpt-oss-20b-mxfp4=%s/o/tie:big" % self.host, "--container", "qwen3-0.6b-q8_0=%s/o/tie:big" % self.host)
        self.assertEqual((code, "left out" in said), (0, True), said)
        with open(self.out) as f:
            i, = json.load(f)["images"]
        self.assertEqual(i, {"model": "gpt-oss-20b", "kind": "gpu-container", "cloud": "aws", "image": "%s/o/tie@%s" % (self.host, digest),
                             "cards": ["g6", "g5", "g6e"], "disk_gb": 39})
        for spec in ("gpt-oss-20b-mxfp4=%s/o/tie:cpu" % self.host, "gpt-oss-20b=%s/o/tie:big" % self.host, "gpt-oss-20b-mxfp4"):
            self.assertEqual(self.run_it("--container", spec)[0], 1, spec)

    def test_machines(self):
        e = {"image_digest_sha384": "a", "image_digest_sha256": "b", "config": "c", "manifest": "m"}
        name = os.path.join(self.dir, "x.expect.json")
        def write(d):
            with open(name, "w") as f:
                json.dump(d, f)
        write(e)
        code, said = self.run_it("--machine", "gpt-oss-20b:gpu:aws:nvidia-ad10x:tie-gpt-oss-20b-mxfp4-v1-amd64-nvidia-ad10x:111122223333=" + name, "--machine", "m:no-os:azure::/CommunityGalleries/g/Images/i/Versions/1.0.0=" + name)
        self.assertEqual(code, 0, said)
        with open(self.out) as f:
            gpu, noos = json.load(f)["images"]
        self.assertEqual((gpu["image"], gpu["owner"], gpu["family"], gpu["expect"]), ("tie-gpt-oss-20b-mxfp4-v1-amd64-nvidia-ad10x", "111122223333", "nvidia-ad10x", e))
        self.assertEqual(gpu["cards"], ["g6", "g5", "g6e"])
        self.assertEqual((noos["cloud"], "owner" in noos), ("azure", False))
        self.assertNotIn("regions", gpu)
        two = ["--machine", "gpt-oss-20b:gpu:aws:nvidia-ad10x:tie-gpt-oss-20b-mxfp4-v1-amd64-nvidia-ad10x:111122223333=" + name, "--machine", "m:no-os:azure::x=" + name]
        self.assertEqual(self.run_it(*two, "--regions", "us-west-2 eu-central-1")[0], 0)
        with open(self.out) as f:
            self.assertEqual([i.get("regions") for i in json.load(f)["images"]], [["us-west-2", "eu-central-1"], None])
        self.assertEqual(self.run_it(*two, "--regions", "us-west-2,eu-central-1")[0], 1)
        cc = "qwen3-4b:gpu:google:nvidia-gb20x-cc:p/tie-qwen3-4b-q4-k-m-v1-0-0-amd64-nvidia-gb20x-cc"
        self.assertEqual(self.run_it("--machine", cc + "=" + name, "--regions", "us-west-2")[0], 0)
        with open(self.out) as f:
            i = json.load(f)["images"][0]
        self.assertEqual((i["cards"], i["family"], "owner" in i, "regions" in i), (["g4"], "nvidia-gb20x-cc", False, False))
        # a model that no such card has run, no project, an AMI's owner, another family
        for spec in (cc.replace("qwen3-4b:", "qwen3.5-4b:"), cc.replace("p/", ""), cc + ":111122223333", cc.replace("nvidia-gb20x-cc:", "nvidia-ad10x:")):
            self.assertEqual(self.run_it("--machine", spec + "=" + name)[0], 1, spec)
        for spec in ("m:gpu:aws::x:111122223333", "m:gpu:aws:nvidia-ad10x:tie-m-v1:111122223333", "m:gpu:aws:f:x", "m:gpu:azure:f:x:111122223333", "m:other:aws:f:x"):
            self.assertEqual(self.run_it("--machine", spec + "=" + name)[0], 1, spec)
        write({k: v for k, v in e.items() if k != "image_digest_sha256"})
        self.assertEqual(self.run_it("--machine", "m:no-os:azure::x=" + name)[0], 1)
        self.assertEqual(self.run_it("--machine", cc + "=" + name)[0], 1)
        write({"config": "c"})
        self.assertEqual(self.run_it("--machine", "gpt-oss-20b:gpu:aws:nvidia-ad10x:tie-gpt-oss-20b-mxfp4-v1:111122223333=" + name)[0], 1)


if __name__ == "__main__":
    unittest.main()
