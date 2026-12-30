#!/usr/bin/env python3
"""cache_default_test.py --server SERVER --gpu TIE_GPU --model MODEL.gguf [--one-slot]

The start of a prompt is kept and used again by default (server/keep.go), from the HTTP API to the container's worker and without a
GPU (scripts/gpu/test_slots_server.sh: a test's model writes the graphs, whose answer hangs on every token before it).  In exact and in fast mode:

  - a client that sends nothing about a cache has its chat's next message read from where the last one ended: cached_tokens says so,
    and every answer is the one of a server with PROMPT_CACHE=off
  - with another client certificate, another prompt_cache_key, or from another address of a server that asks for neither token nor certificate, the
    same prompt has no cached tokens, and its answer is the same
  - after the engine has been started again nothing is there
  - PROMPT_CACHE=key keeps nothing without a key, and its answers don't mention a cache
  - with several slots two chats with the same instructions in turns, and a third that begins, take nothing from each other
    (--one-slot: not for an engine that has one)

On a Mac without the certificates (its openssl makes others) and the second address (it has none).
"""
import argparse
import http.client
import json
import os
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../scripts")]
import fuzz_gguf                        # noqa: E402
import slots_server_test as st          # noqa: E402
from slots_server_test import check     # noqa: E402

CTX = 8192


class Server(st.Server):
    def __init__(self, a, tmp, name, slots, cert=None, **env):
        self.cert = cert
        super().__init__(a, tmp, name, slots, **dict({"CTX_LEN": str(CTX), "REQUEST_TIMEOUT": "60s", "TRUSTED_PROXIES": ""}, **env))

    def ask(self, how, path, body=None, who=None, frm="127.0.0.1", token=None):
        head = {"Content-Type": "application/json"}
        if token:
            head["Authorization"] = "Bearer " + token
        if self.cert:
            c = ssl.create_default_context(cafile=self.cert + "/ca.pem")
            c.verify_flags &= ~getattr(ssl, "VERIFY_X509_STRICT", 0)     # (Python 3.13 and later: this CA has only what the test needs)
            c.load_cert_chain(self.cert + "/%s.pem" % (who or "one"), self.cert + "/%s.key" % (who or "one"))
            h = http.client.HTTPSConnection("127.0.0.1", self.port, timeout=60, context=c, source_address=(frm, 0))
        else:
            h = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60, source_address=(frm, 0))
        try:
            h.request(how, path, body=body, headers=head)
            r = h.getresponse()
            return r.status, r.read()
        finally:
            h.close()

    def chat(self, msgs, key=None, **how):
        """(the answer's text, the tokens that were kept or None, the prompt's)"""
        b = {"messages": msgs, "max_tokens": 12}
        if key:
            b["prompt_cache_key"] = key
        s, raw = self.ask("POST", "/v1/chat/completions", json.dumps(b), **how)
        if s != 200:
            sys.exit("status %d %r" % (s, raw[:300]))
        d = json.loads(raw)
        return d["choices"][0]["message"]["content"], d["usage"].get("prompt_tokens_details", {}).get("cached_tokens"), d["usage"]["prompt_tokens"]


def certs(d):
    run = lambda *w: subprocess.run(("openssl",) + w, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    run("req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes", "-keyout", d + "/ca.key", "-out", d + "/ca.pem", "-subj", "/CN=test", "-days", "2",
        "-addext", "keyUsage=critical,keyCertSign")                        # (Python 3.13 and later want this and the key identifier)
    for n in ("server", "one", "two"):
        run("req", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes", "-keyout", "%s/%s.key" % (d, n), "-out", "%s/%s.csr" % (d, n), "-subj", "/CN=" + n)
        open(d + "/ext", "w").write("subjectAltName=IP:127.0.0.1\nextendedKeyUsage=serverAuth,clientAuth\nauthorityKeyIdentifier=keyid\n")
        run("x509", "-req", "-in", "%s/%s.csr" % (d, n), "-CA", d + "/ca.pem", "-CAkey", d + "/ca.key", "-CAcreateserial", "-out", "%s/%s.pem" % (d, n), "-days", "2", "-extfile", d + "/ext")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--one-slot", action="store_true")
    a = ap.parse_args()
    user = lambda t: {"role": "user", "content": t}
    text = lambda w, n: " ".join("%s %d" % (w, i) for i in range(n))
    with tempfile.TemporaryDirectory() as tmp:
        pki = certs(tmp)
        g = fuzz_gguf.Gguf(a.model)         # (the file's own context is too short for a whole chunk in fast mode)
        a.model = os.path.join(tmp, "long.gguf")
        fuzz_gguf.apply(g, [["num", g.arch + ".context_length", CTX]], a.model)
        for mode, env in (("exact", {"TIE_EXACT": "1"}), ("fast", {"TIE_EXACT": "", "TIE_FAST": "t", "ENGINE_DEFAULT_MODE": "fast"})):
            srv = []

            def start(name, slots=1, cert=None, **more):
                srv.append(Server(a, tmp, mode + "-" + name, slots, cert, **dict(env, **more)))
                return srv[-1]
            say = lambda w: "%s: %s" % (mode, w)
            try:
                off = start("off", PROMPT_CACHE="off")
                s = start("default", NO_API_KEY="", API_KEY="secret")
                want = lambda msgs: off.chat(msgs)[0]
                # a chat, by a client that knows nothing of a cache
                msgs, ok, kept, total = [{"role": "system", "content": text("rule", 500)}], True, [], []
                for turn in range(4):
                    msgs.append(user(text("turn %d word" % turn, 60)))
                    t, k, n = s.chat(msgs, token="secret")
                    ok, kept, total = ok and t == want(msgs), kept + [k], total + [n]
                    msgs.append({"role": "assistant", "content": t})
                check(say("a chat's answers are those of a server without a cache"), ok)
                check(say("the first message has nothing kept, the next ones most of it"), kept[0] == 0 and all(k and k * 3 > n for k, n in zip(kept[1:], total[1:])), "%s of %s" % (kept, total))
                q = msgs[:-1]
                t, k, _ = s.chat(q, key="somebody's", token="secret")
                check(say("another prompt_cache_key: nothing kept, the same answer"), k == 0 and t == want(q), k)
                t, k, _ = s.chat(q, key="somebody's", token="secret")
                check(say("the same key again: kept"), bool(k) and t == want(q), k)
                t, k, _ = s.chat(q, token="secret")
                check(say("and without the key again: nothing of that"), k == 0 and t == want(q), k)
                # the engine is gone, and with it what it kept
                old = s.engine()
                os.kill(old, signal.SIGKILL)
                end = time.time() + 60
                while time.time() < end and (s.engine() in (None, old) or s.ask("GET", "/readyz")[0] != 200):
                    time.sleep(.05)
                t, k, _ = s.chat(q, token="secret")
                check(say("after the engine's restart: nothing kept, the same answer"), s.engine() not in (None, old) and k == 0 and t == want(q), k)
                # who has another certificate
                if sys.platform != "darwin":
                    c = start("certificates", cert=pki, NO_API_KEY="", TLS_CERT=pki + "/server.pem", TLS_KEY=pki + "/server.key", TLS_CLIENT_CA=pki + "/ca.pem")
                    r = [c.chat(q, who=w) for w in ("one", "one", "two", "two", "one")]
                    check(say("two client certificates: neither has cached tokens from the other"), [bool(k) for _, k, _ in r] == [False, True, False, True, False] and all(t == want(q) for t, _, _ in r),
                          [k for _, k, _ in r])
                # neither token nor certificate: the address
                o = start("open")
                frm = ("127.0.0.1", "127.0.0.1") + (() if sys.platform == "darwin" else ("127.0.0.2", "127.0.0.2"))
                r = [o.chat(q, frm=f) for f in frm]
                check(say("an open server: only the same address shares"), [bool(k) for _, k, _ in r] == [False, True, False, True][:len(frm)] and all(t == want(q) for t, _, _ in r), [k for _, k, _ in r])
                b = start("key", PROMPT_CACHE="key", NO_API_KEY="", API_KEY="secret")
                r = [b.chat(q, token="secret") for _ in range(2)] + [b.chat(q, token="secret", key="k") for _ in range(2)]
                check(say("PROMPT_CACHE=key: nothing without one"), [k for _, k, _ in r[:3]] == [None, None, 0] and bool(r[3][1]) and all(t == want(q) for t, _, _ in r), [k for _, k, _ in r])
                if a.one_slot:
                    continue
                # two chats with the same instructions, in turns, and others that come
                m = start("slots", 4, NO_API_KEY="", API_KEY="secret")
                chats, seen, ok = [[{"role": "system", "content": text("rule", 500)}] for _ in range(2)], [], True
                for turn in range(3):
                    for i, c2 in enumerate(chats):
                        c2.append(user(text("chat %d turn %d" % (i, turn), 60)))
                        t, k, n = m.chat(c2, token="secret")
                        ok, seen = ok and t == want(c2), seen + [(turn, k, n)]
                        c2.append({"role": "assistant", "content": t})
                    m.chat([{"role": "system", "content": text("rule", 500)}, user("a third %d" % turn)], token="secret")
                check(say("two chats in turns in four slots: both go on from their own"), ok and all(k * 3 > n for turn, k, n in seen if turn), seen)
            finally:
                for x in srv:
                    x.stop()
    print("%d failed" % len(st.bad) if st.bad else "all passed")
    return 1 if st.bad else 0


if __name__ == "__main__":
    sys.exit(main())
