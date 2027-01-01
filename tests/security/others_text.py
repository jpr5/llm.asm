#!/usr/bin/env python3
"""others_text.py (--server SERVER --engine ENGINE --model MODEL.gguf [--slots N] | --at PORT) -- what the numbers of an answer say about another client's text.

One client asks the same thing again and again.  Before each time, and while it is answered, another client sends a text of its own: the very
same words, the same but for the end, the same length and nothing in common, or none at all.  Everything that the first client gets has
to be the same each time: the status, every header, every count (tokens, cached tokens, passes, a receipt's hashes, the log-probabilities)
and a refusal's words, on each route, whole and streamed.  Only what says when it was made, how long it took and which answer it is may differ:

    created, id, ms, timing, the Date header, and the parts of a stream (how many tokens leave together depends on the machine)

The times themselves: whoever could go on from another's prompt would have it read many times faster.  So the time that the engine needed for a
long prompt (timing.prefill_ms of /v1/decide) after the very same words of another one is held against the time after other words: the
shortest of several, and at least half of it.  What stays, and docs/SECURITY.md says so: that others are at work shows in how long one waits.

--at PORT: of an image that runs already (aarch64/baremetal/tests/multi_test.py others).  An image doesn't read X-Forwarded-For, so its two clients
are two names in "user", which part kept prompts as two addresses do; /v1/decide has no such field, so there the time is a chat's.  Its texts are
shorter (--words), and as one client only two routes are asked: such an image often runs in an emulator.

--share: both are one client (the same address).  Then the second one's counts and times have to differ, or this program sees nothing."""
import argparse
import collections
import http.client
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from own_port import free_port                 # noqa: E402

OWN = re.compile(r'"(created|id|ms)":("[^"]*"|[-\d.e+]+)')
WORDS = ["river", "stone", "paper", "green", "seven", "table", "north", "cloud", "music", "bread", "glass", "night", "horse", "field", "money", "light"]


class Server:
    def __init__(self, a, d, share):
        self.port = free_port()
        self.share, self.who, self.n = share, {"a": "10.0.0.1", "b": "10.0.0.2", "x": "10.0.0.3"}, 0
        self.log = os.path.join(d, "log")
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR")}
        env.update(TIE_ENGINE_PATH=os.path.abspath(a.engine), TIE_MODEL_PATH=os.path.abspath(a.model), TIE_MODEL_NAME="m", TIE_LISTEN="127.0.0.1:%d" % self.port, TIE_EXACT="1", TIE_NO_API_KEY="1",
                   TIE_SLOTS=str(a.slots), TIE_CTX_LEN="4096", TIE_THREADS="1", TIE_TRUSTED_PROXIES="127.0.0.1/32", TIE_DATE="2026-01-02")
        self.f = open(self.log, "wb")
        self.p = subprocess.Popen([os.path.abspath(a.server)], env=env, stdout=self.f, stderr=self.f)
        end = time.monotonic() + 120
        while True:
            try:
                if self.ask("x", "/readyz")[0] == 200:
                    return
            except OSError:
                pass
            if self.p.poll() is not None or time.monotonic() > end:
                said = [x for x in open(self.log, errors="replace").read().split("\n") if "path=/readyz" not in x]
                sys.exit("the server did not start: " + "\n".join(said)[-1500:])
            time.sleep(0.05)

    def anew(self):
        """both are clients that nobody has seen before: what one's own last request has left is one's own to know"""
        self.n += 1
        for k in "ab":
            self.who[k] = "10.%d.%d.%d" % (1 + (k == "b"), self.n >> 8, self.n & 255)

    def ask(self, who, path, body=None):
        """(status, headers, body); who: a or b, two addresses behind a load balancer"""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            c.request("POST" if body else "GET", path, json.dumps(body) if body else None,
                      {"X-Forwarded-For": "10.0.0.1" if self.share else self.who[who], "Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, sorted((k, v) for k, v in r.getheaders() if k != "Date"), r.read().decode()
        finally:
            c.close()


class At(Server):
    def __init__(self, port, share):
        self.port, self.share, self.who, self.n = port, share, {}, 0
        self.anew()

    def ask(self, who, path, body=None):
        if body and path == "/v1/chat/completions" and isinstance(body["messages"], list):
            body = dict(body, user="one" if self.share else self.who[who])
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        try:
            c.request("POST" if body else "GET", path, json.dumps(body) if body else None, {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, sorted((k, v) for k, v in r.getheaders() if k != "Date"), r.read().decode()
        finally:
            c.close()


def told(answer):
    """what an answer says, without when, how long and which one"""
    status, head, body = answer
    if body.startswith("data: "):
        parts = [x[6:] for x in body.split("\n\n") if x.startswith("data: ")]
        text, rest = collections.defaultdict(str), []
        for x in parts:
            if x == "[DONE]":
                continue
            j = json.loads(x)
            for k in ("id", "created"):
                j.pop(k, None)
            for c in j.get("choices", []):
                for k in ("content", "reasoning_content"):
                    text[k] += c.get("delta", {}).pop(k, None) or ""
                for y in (c.pop("logprobs", None) or {}).get("content", []):
                    text["logprobs"] += json.dumps(y, sort_keys=True)
            if j != (rest[-1] if rest else None):
                rest.append(j)
        body = json.dumps([text, rest], sort_keys=True)
    else:
        try:
            j = json.loads(body)
            if isinstance(j, dict):
                j.pop("timing", None)
            body = json.dumps(j, sort_keys=True, separators=(",", ":"))
        except ValueError:
            pass
    return status, [h for h in head if h[0] != "Content-Length"], OWN.sub(r'"\1":0', body)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server")
    ap.add_argument("--engine")
    ap.add_argument("--model")
    ap.add_argument("--at", type=int)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--counts", action="store_true", help="an engine whose scores and times are made up: only what needs none")
    ap.add_argument("--words", type=int, help="of a text (260; 100 for an image)")
    a = ap.parse_args()
    if not a.at and not (a.server and a.engine and a.model):
        ap.error("--server, --engine and --model, or --at")
    r, bad, seen, N = random.Random(7), 0, 0, a.words or (100 if a.at else 260)

    def check(what, ok, more=""):
        nonlocal bad
        bad += not ok
        print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else ": " + more[:900]), flush=True)
    text = " ".join(r.choice(WORDS) for _ in range(N))
    half = len(text) // 2
    cut = text.index(" ", half)
    others = {"other words": " ".join(r.choice(WORDS) for _ in range(N)), "the very same": text, "the same but for the end": text[:cut] + " " + " ".join(r.choice(WORDS) for _ in range(N // 2)),
              "the same and more": text + " and more", "nobody": None}
    tool = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}]
    chat = lambda t, **more: dict({"messages": [{"role": "user", "content": t}], "max_tokens": 6, "temperature": 0}, **more)
    asks = {
        "chat": ("/v1/chat/completions", lambda t: chat(t)),
        "chat, sampled": ("/v1/chat/completions", lambda t: chat(t, temperature=0.8, seed=5)),
        "chat, streamed": ("/v1/chat/completions", lambda t: chat(t, stream=True, stream_options={"include_usage": True})),
        "chat, log-probabilities and a receipt": ("/v1/chat/completions", lambda t: chat(t, logprobs=True, top_logprobs=3, receipt=True, seed=3)),
        "chat with functions": ("/v1/chat/completions", lambda t: chat(t, tools=tool, tool_choice="required", max_tokens=40)),
        "chat, its key": ("/v1/chat/completions", lambda t: chat(t, prompt_cache_key="k")),
        "decide": ("/v1/decide", lambda t: {"input": t, "questions": [{"prompt": "p?", "options": ["a", "b"]}, {"prompt": "q?", "options": ["c", "d", "e"]}], "receipt": True}),
        "a prompt that is too long": ("/v1/chat/completions", lambda t: chat(t + " " + " ".join([t] * (2400 // N)))),
        "no JSON": ("/v1/chat/completions", None),
        "models": ("/v1/models", None),
    }
    if a.at:
        del asks["chat, its key"]           # (one address and one key: one client, whatever "user" says)
        for k in ("chat, log-probabilities and a receipt", "decide"):       # (a test's image knows no fingerprint of its model, so it signs nothing)
            path, make = asks.pop(k)
            asks[k.replace(" and a receipt", "")] = path, lambda t, make=make: {k: v for k, v in make(t).items() if k != "receipt"}
        if a.share:
            asks = {k: asks[k] for k in ("chat", "chat, streamed")}
    if a.counts:
        asks = {k: v for k, v in asks.items() if k in ("chat", "chat, streamed", "chat, its key", "a prompt that is too long", "no JSON", "models")}
    moved = 0
    with tempfile.TemporaryDirectory(prefix="others-") as d:
        s = At(a.at, a.share) if a.at else Server(a, d, a.share)
        try:
            for name, (path, make) in asks.items():
                mine = make(text) if make else {"messages": 5} if name == "no JSON" else None
                got = {}
                for what, t in others.items():
                    for when in ("before", "meanwhile"):
                        if t is None and when == "meanwhile":
                            continue
                        s.anew()
                        run = None
                        if t is not None:
                            body = make(t) if make else chat(t)
                            if when == "before":
                                s.ask("b", path if make else "/v1/chat/completions", body)
                            else:
                                run = threading.Thread(target=s.ask, args=("b", "/v1/chat/completions", chat(t, max_tokens=60)))
                                run.start()
                                time.sleep(0.02)
                        got[what, when] = told(s.ask("a", path, mine))
                        seen += 1
                        if run:
                            run.join()
                usual = got["other words", "before"]
                want = {"a prompt that is too long": 400, "no JSON": 400}.get(name, 200)
                check("%s: answered with %d" % (name, want), usual[0] == want, str(usual))
                if a.share and make and want == 200:
                    moved += len({json.dumps(v) for v in got.values()}) > 1
                diff = [k for k, v in got.items() if v != usual]
                if not a.share:
                    check("%s: the same, whatever the other one sends (%d times)" % (name, len(got)), not diff, "%s: %s, usually %s" % (diff[:1], got[diff[0]] if diff else "", usual))
            # the time that a long prompt takes to read
            best = {}
            for turn in range(0 if a.counts else 3 if a.at else 6):
                for what in ("other words", "the very same"):
                    s.anew()
                    path, q = asks["decide"] if not a.at else (asks["chat"][0], lambda t: chat(t, max_tokens=1))
                    s.ask("b", path, q(others[what]))
                    t0 = time.monotonic()
                    got = s.ask("a", path, q(text))[2]
                    ms = 1000 * (time.monotonic() - t0) if a.at else json.loads(got)["timing"]["prefill_ms"]
                    best[what] = min(best.get(what, 1e9), ms)
            say = "" if a.counts else "a long prompt takes %.1f ms after the very same words of another one, %.1f after others" % (best["the very same"], best["other words"])
            if a.share:
                check("as one client the counts move on %d routes" % moved, moved >= 2, "this program doesn't see what it is for")
            elif not a.counts:
                check(say, best["the very same"] >= best["other words"] / 2, "whoever asks finds out what the other one asked")
        finally:
            if not a.at:
                s.p.terminate()
                s.p.wait()
    print("others_text: %d answers compared, %d failure(s)" % (seen, bad))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
