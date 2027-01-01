"""test_tie_build_registry.py -- the registry that test_tie_build.py starts gives out what is in it, and no other file of the computer
(any user of the computer can ask it while the test runs)."""
import http.client
import os
import tempfile
import types
import unittest

import test_tie_build


class Registry(unittest.TestCase):
    def test_blobs_alone(self):
        with tempfile.TemporaryDirectory() as d:
            more, blob = os.path.join(d, "layout"), "ab" * 32
            os.makedirs(os.path.join(more, "blobs", "sha256", "x"))
            for name, text in ((os.path.join(more, "blobs", "sha256", blob), b"blob"), (os.path.join(d, "own"), b"own"), (os.path.join(more, "blobs", "sha256", "x", "own"), b"own"),
                               (os.path.join(more, "index.json"), b"own")):
                with open(name, "wb") as f:
                    f.write(text)
            at, tags = test_tie_build.registry([types.SimpleNamespace(blobs={"sha256:" + "cd" * 32: b"layer"}, ref="h/x:v1", index=b"index")], more)
            host = at.split("/")[0]

            def ask(name):
                c = http.client.HTTPConnection(host, timeout=10)
                c.putrequest("GET", "/v2/o/tie/blobs/" + name, skip_accept_encoding=True)
                c.endheaders()
                r = c.getresponse()
                return r.status, r.read()
            self.assertEqual(tags, ["v1"])
            self.assertEqual([ask("sha256:" + blob), ask("sha256:" + "cd" * 32), ask("v1")], [(200, b"blob"), (200, b"layer"), (200, b"index")])
            for name in ("..:..:own", "sha256:..:..:..:own", "sha256:x:own", "..:index.json", "sha256:%s:" % blob, "sha256", "sha256:" + "ee" * 32, "::%s" % (d + "/own").replace("/", ":"),
                         ":" + (d + "/own")[1:].replace("/", ":"), "sha256:" + "AB" * 32):
                self.assertEqual(ask(name), (404, b""), name)


if __name__ == "__main__":
    unittest.main()
