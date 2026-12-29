#!/usr/bin/env python3
"""The tools that send a server's token follow no redirect with it: neither to another address, nor to another path."""
import http.server
import importlib.util
import os
import threading
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    spec = importlib.util.spec_from_file_location("tool_" + os.path.basename(path)[:-3], os.path.join(ROOT, path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Server(http.server.HTTPServer):
    """Redirects everything to TO, or answers {}, and keeps the tokens that it was sent."""

    def __init__(self, status=200, to=None):
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(h):
                self.got.append(h.headers.get("Authorization"))
                h.rfile.read(int(h.headers.get("Content-Length") or 0))
                h.send_response(status)
                if to:
                    h.send_header("Location", to)
                h.send_header("Content-Length", "2")
                h.end_headers()
                h.wfile.write(b"{}")
            do_POST = do_GET

            def log_message(h, *a):
                pass
        super().__init__(("127.0.0.1", 0), H)
        self.got, self.url = [], "http://127.0.0.1:%d" % self.server_port
        threading.Thread(target=self.serve_forever, daemon=True).start()


class TokenRedirect(unittest.TestCase):
    def tools(self):
        answers, stop, cold, choice = (load(p) for p in ("tests/exact/answers.py", "scripts/baremetal/azure/stoptest.py",
                                                         "scripts/baremetal/coldstart.py", "gpu/vfio/choice_test.py"))
        yield "answers.py", lambda url, body: answers.call(url, "secret", "/x", body and {})
        yield "stoptest.py", lambda url, body: stop.http(url + "/x", "secret")
        yield "coldstart.py", lambda url, body: cold.http(url + "/x", "secret", body)
        yield "choice_test.py", lambda url, body: choice.Image(url, "secret").post(b"{}")

    def test_no_redirect(self):
        for name, ask in self.tools():
            good = Server()
            ask(good.url, None)
            self.assertEqual(good.got, ["Bearer secret"], name)
            for status in (301, 302, 303, 307, 308):
                for body in (None, b"{}"):
                    other = Server()
                    first = Server(status, other.url + "/y")
                    try:
                        said = ask(first.url, body)
                    except urllib.error.HTTPError as e:
                        said = (e.code,)
                    self.assertEqual((said[0], first.got, other.got), (status, ["Bearer secret"], []), "%s, %d" % (name, status))


if __name__ == "__main__":
    unittest.main()
