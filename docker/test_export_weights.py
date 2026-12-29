#!/usr/bin/env python3
"""test_export_weights.py -- the names that a download's index gives: export_weights.sh fetches plain .safetensors files
into its own folder, and nothing under any other name. The source is a server on this machine. Run by scripts/dist/test.sh."""
import http.server
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


class Source(http.server.BaseHTTPRequestHandler):
    index, asked = b"", []

    def do_GET(self):
        self.asked.append(self.path)
        b = self.index if self.path.endswith("index.json") else b"{}"
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


class Names(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.mkdtemp(prefix="weights-test")
        self.addCleanup(shutil.rmtree, self.t)
        for d in ("in", "tmp"):
            os.mkdir(self.t + "/" + d)
        with open(self.t + "/export.py", "w") as f:       # what stands in for the exporter lists what it was given
            f.write("import os, sys; d = sys.argv[sys.argv.index('--model-dir') + 1]\n"
                    "open(sys.argv[sys.argv.index('--out') + 1], 'w').write(' '.join(sorted(os.listdir(d))))\n")
        self.s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Source)
        threading.Thread(target=self.s.serve_forever, daemon=True).start()
        self.addCleanup(self.s.server_close)
        self.addCleanup(self.s.shutdown)

    def go(self, index):
        Source.index, Source.asked = json.dumps(index).encode(), []
        e = dict(os.environ, WEIGHTS_IN=self.t + "/in", OUT=self.t + "/out/model.asmbin", EXPORT_PY=self.t + "/export.py", TMPDIR=self.t + "/tmp",
                 HF_DOWNLOAD="1", HF_REPO="o/r", HF_ENDPOINT="http://127.0.0.1:%d" % self.s.server_port, no_proxy="127.0.0.1")
        return subprocess.run(["sh", HERE + "/export_weights.sh"], env=e, capture_output=True, text=True, cwd=self.t)

    def test_shards(self):
        p = self.go({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors", "c": "model-00001-of-00002.safetensors"}})
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(self.t + "/out/model.asmbin") as f:
            self.assertEqual(f.read().split(), ["config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                                                "model.safetensors.index.json", "tokenizer.json"])

    def test_other_names(self):
        good = "model-00001-of-00002.safetensors"
        for bad in ("../export.py", "../x.safetensors", "/x.safetensors", "a/b.safetensors", "a b.safetensors", "a\nb.safetensors", "a.safetensors\n",
                    "-o.safetensors", ".safetensors", "..", "", "config.json", "*.safetensors", "$(id).safetensors", 7, None, ["a.safetensors"]):
            with self.subTest(bad):
                p = self.go({"weight_map": {"a": good, "b": bad}})
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("nothing of it is fetched", p.stderr)
                self.assertEqual([a.rsplit("/", 1)[-1] for a in Source.asked], ["config.json", "tokenizer.json", "model.safetensors.index.json"])

    def test_no_names(self):
        for index in ({}, [], {"weight_map": {}}, {"weight_map": []}, {"weight_map": {str(i): "%d.safetensors" % i for i in range(1001)}}):
            p = self.go(index)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("model.safetensors.index.json", p.stderr)
            self.assertEqual(len(Source.asked), 3)


if __name__ == "__main__":
    unittest.main()
