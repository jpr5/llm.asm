#!/usr/bin/env python3
"""rehearse_test.py -- rehearse.py: what it keeps of an image is what parts.py reads of it. Run by test.sh."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parts_test  # noqa: E402  (its registry and its images)
import rehearse  # noqa: E402


class Rehearse(unittest.TestCase):
    setUpClass, tearDownClass = parts_test.Parts.setUpClass, parts_test.Parts.tearDownClass

    def serve(self, *dirs):
        s = rehearse.serve(0, dirs)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        return "127.0.0.1:%d" % s.server_port

    def parts(self, repo, out, *more):
        subprocess.run([sys.executable, parts_test.PARTS, "--out", out] + list(more) + ["%s:%s" % (repo, t) for t in ("q3", "q35", "proof", "gpu")],
                       check=True, stdout=subprocess.DEVNULL)
        with open(out) as f:
            return json.loads(f.read().replace(repo, "REPO"))

    def test_the_same_parts(self):
        with tempfile.TemporaryDirectory() as t:
            repo = parts_test.Parts.repo
            dirs = []
            for tag in ("q3", "q35", "proof", "gpu"):
                dirs.append(os.path.join(t, tag))
                rehearse.keep("%s:%s" % (repo, tag), dirs[-1])
            host = self.serve(*dirs)
            layout = os.path.join(t, "layout")
            self.assertEqual(self.parts(host + "/o/tie", os.path.join(t, "a"), "--layout", layout), self.parts(repo, os.path.join(t, "b")))
            # an OCI layout is a folder that it serves too
            with open(os.path.join(layout, "index.json")) as f:
                d = json.load(f)["manifests"][0]["digest"]
            r = urllib.request.Request("http://%s/v2/any/name/manifests/%s" % (self.serve(layout), d), method="HEAD")
            with urllib.request.urlopen(r) as f:
                self.assertEqual((f.headers["Docker-Content-Digest"], f.read()), (d, b""))

    def test_no_model(self):
        with tempfile.TemporaryDirectory() as t:
            most, rehearse.si.LAYER_MAX = rehearse.si.LAYER_MAX, 0
            self.addCleanup(setattr, rehearse.si, "LAYER_MAX", most)
            rehearse.keep(parts_test.Parts.repo + ":q3", t)
            have = os.listdir(os.path.join(t, "blobs", "sha256"))
            self.assertEqual(len(have), 3)      # the index and two platforms: every layer is too large
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen("http://%s/v2/o/tie/blobs/sha256:%s" % (self.serve(t), "0" * 64))
            self.assertEqual(e.exception.code, 404)

    def test_only_from_this_machine(self):
        with self.assertRaises(rehearse.si.Refused):
            rehearse.keep("ghcr.io/jpr5/tie:x", "/nowhere")


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1], verbosity=0)
