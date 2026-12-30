#!/usr/bin/env python3
"""test_receipt.py -- replay receipts end to end (docs/RECEIPTS.md): the Go
server and a real engine on a small model, against the engine's own CLI.

  scripts/test_receipt.py --server build/server/server --bin build/asm-llm --model M.gguf
                          [--run "qemu-aarch64 -cpu max"] [--long M2.gguf] [--tie build/tie]

Checks: the prompt and output fingerprints are those of the token ids the CLI
prints for the same prompt; the streamed receipt is the same; tie replay says
match for a sampled answer, and names the field for a changed version, seed,
request and model file; the same for an answer of /v1/decide; no receipt in a fast mode. --long: a model whose
context holds over 2000 tokens, so the prompt's ids come in several frames.
--tie: tie itself (make tie).
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

TIE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "tie")
FAILS = []


def ok(cond, what):
    print("%s %s" % ("ok  " if cond else "FAIL", what))
    if not cond:
        FAILS.append(what)


class Server:
    def __init__(self, a, model, mode="--exact"):
        with socket.socket() as k:
            k.bind(("127.0.0.1", 0))
            addr = "127.0.0.1:%d" % k.getsockname()[1]
        self.url = "http://" + addr
        self.p = subprocess.Popen([a.server, "-listen", addr, "-engine", a.bin, "-engine-run", a.run, "-model", model,
                                   "-engine-args", mode, "-ctx", "8192", "-no-api-key"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(1200):
            try:
                urllib.request.urlopen(self.url + "/readyz", timeout=5).close()
                return
            except OSError:
                time.sleep(0.1)
        raise SystemExit("the server did not start")

    def post(self, raw, route="/v1/chat/completions"):
        try:
            with urllib.request.urlopen(self.url + route, data=raw, timeout=900) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def close(self):
        self.p.terminate()
        self.p.wait()


def digest(ids):
    return hashlib.sha256(struct.pack("<%dI" % len(ids), *ids)).hexdigest()


def cli(a, model, prompt, n):
    r = subprocess.run(shlex.split(a.run) + [a.bin, "-m", model, "-c", "8192", "-p", prompt, "-n", str(n), "--exact",
                                             "--print-tokens"], capture_output=True)
    f = lambda k: [int(x) for x in re.search(k + r"_TOKENS:([0-9,]*)", r.stderr.decode("utf-8", "replace")).group(1).split(",") if x]
    return f("PROMPT"), f("GEN")


def against_cli(a, s, model, prompt, n, what):
    p, g = cli(a, model, prompt, n)
    code, out = s.post(json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "receipt": True}).encode())
    r = json.loads(out)["receipt"] if code == 200 else {}
    while g and r and len(g) > r["output"]["tokens"]:      # the CLI lists the end of turn; the receipt does not
        g.pop()
    ok(r and r["prompt"] == {"sha256": digest(p), "tokens": len(p)}, "%s: prompt fingerprint of the CLI's %d ids" % (what, len(p)))
    ok(r and r["output"]["sha256"] == digest(g), "%s: output fingerprint of the CLI's %d ids" % (what, len(g)))


def main():
    ap = argparse.ArgumentParser()
    for k in ("server", "bin", "model"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--long")
    ap.add_argument("--tie", default=TIE)
    a = ap.parse_args()
    tmp = tempfile.TemporaryDirectory()
    at = lambda n: os.path.join(tmp.name, n)

    def tie(rec, req, url):
        with open(at("rec"), "w") as f:
            json.dump(rec, f)
        with open(at("req"), "wb") as f:
            f.write(req)
        r = subprocess.run([a.tie, "replay", at("rec"), at("req"), "--url", url], capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    s = Server(a, a.model)
    try:
        against_cli(a, s, a.model, "Hello there!", 12, "greedy")
        body = {"messages": [{"role": "user", "content": "Tell me a story."}], "temperature": 0.8, "max_tokens": 16, "receipt": True}
        req = json.dumps(body).encode()
        answer = json.loads(s.post(req)[1])
        rec = answer["receipt"]
        ok(rec["output"]["text_sha256"] == hashlib.sha256(answer["choices"][0]["message"]["content"].encode()).hexdigest(), "the text's fingerprint")
        again = json.dumps(dict(body, seed=rec["settings"]["seed"], stream=True)).encode()
        ev = [e[6:] for e in s.post(again)[1].decode().split("\n\n") if e]
        st = json.loads(ev[-2])["receipt"]
        ok(ev[-1] == "[DONE]" and all(st[k] == rec[k] for k in rec if k not in ("input", "created"))
           and st["input"]["sha256"] == hashlib.sha256(again).hexdigest(), "streamed: the same receipt")
        rc, out = tie(rec, req, s.url)
        ok(rc == 0 and out.startswith("MATCH"), "replay: " + out.splitlines()[0])
        rc, out = tie(answer, req, s.url)
        ok(rc == 0 and "and the same text" in out.splitlines()[0], "replay of the whole answer: its text too")
        bad = json.loads(json.dumps(answer))
        bad["choices"][0]["message"]["content"] += "."
        rc, out = tie(bad, req, s.url)
        ok(rc == 1 and out.startswith("NO MATCH: text"), "replay of an answer whose text was changed: " + out.splitlines()[0][:70])
        old = json.loads(json.dumps(answer))
        del old["receipt"]["output"]["text_sha256"]
        rc, out = tie(old, req, s.url)
        ok(rc == 0 and "and the same text" in out.splitlines()[0], "replay of a receipt from before text_sha256: " + out.splitlines()[0][:40])
        rc, out = tie(dict(rec, signature={"alg": "ed25519", "key": "", "value": ""}), req, s.url)
        ok(rc == 0 and out.startswith("MATCH") and "does not check the receipt's signature" in out, "replay of a signed receipt: the same, and says so")
        for path, val in (("arithmetic", "tie-exact/0.9"), ("engine.version", "0.0.1"), ("model.sha256", "0" * 64), ("settings.seed", 7)):
            bad = json.loads(json.dumps(rec))
            d = bad
            for k in path.split(".")[:-1]:
                d = d[k]
            d[path.split(".")[-1]] = val
            rc, out = tie(bad, req, s.url)
            want = "output." if path == "settings.seed" else path    # the replay runs with the receipt's seed
            ok(rc == 1 and out.startswith("NO MATCH: " + want), "replay, another %s: %s" % (path, out.splitlines()[0][:70]))
        for v, tok, note in (("0.8.5", "0" * 64, True), ("0.8.5", rec["output"]["sha256"], False), ("0.8.6", "0" * 64, False)):
            bad = json.loads(json.dumps(rec))
            bad["engine"]["version"], bad["output"]["sha256"] = v, tok
            note = note and rec["arithmetic"] == "tie-exact/0.1"    # what was corrected
            rc, out = tie(bad, req, s.url)
            ok(rc == 1 and ("release 0.8.6 corrected errors of tie-exact/0.1" in out) == note and
               ("the output tokens are " + ("different" if tok[:9] == "0" * 9 else "the same")) in out,
               "replay, a receipt of %s with %s tokens: %s of the corrections" % (v, "other" if tok[:9] == "0" * 9 else "the same", "speaks" if note else "nothing"))
        rc, out = tie(rec, req + b" ", s.url)
        ok(rc == 1 and out.startswith("NO MATCH: input.sha256"), "replay, another request: " + out.splitlines()[0][:70])
        ask = json.dumps({"input": "My card was charged twice.", "questions": [{"prompt": "A complaint?", "type": "bool"}, {"options": ["billing", "a long one", "<b>"]}], "receipt": True}).encode()
        code, out = s.post(ask, "/v1/decide")
        decided = json.loads(out)
        rc, out = tie(decided["receipt"], ask, s.url)
        ok(code == 200 and rc == 0 and out.startswith("MATCH: 2 decisions"), "/v1/decide, replay: " + out.splitlines()[0])
        with open(at("ans"), "wb") as f:                         # (as it came: its fingerprint is of the bytes)
            f.write(s.post(ask, "/v1/decide")[1])
        r = subprocess.run([a.tie, "replay", at("ans"), at("req"), "--url", s.url], capture_output=True, text=True)
        ok(r.returncode == 0 and "and the answer has the same" in r.stdout, "/v1/decide, replay of the whole answer")
    finally:
        s.close()
    if a.long:
        s = Server(a, a.long)
        try:
            against_cli(a, s, a.long, "word " * 1200, 1, "long prompt")
        finally:
            s.close()
    s = Server(a, a.model, "--fast")
    try:
        code, out = s.post(req)
        ok(code == 400 and b"receipt_unavailable" in out, "fast mode: %d %s" % (code, out.decode().strip()[:120]))
        rc, out = tie(rec, req, s.url)
        ok(rc == 2 and "exact mode" in out, "replay on a server in fast mode: exit %d" % rc)
    finally:
        s.close()
    print("%d failure(s)" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
