#!/usr/bin/env python3
"""server_test.py -- a steered server with a real engine (docs/STEERING.md), on a small made-up model.

  server_test.py --bin build/asm-llm --server build/server/server --tie build/tie --gguf MODEL.gguf    (make test-steer)

  1. requests that are answered together, and one after the other so that a kept prompt may be used, get the
     answers that a server with one place gives; and none is the unsteered one
     (with a draft model too, whose guesses the steered model has to correct)
  2. tie replay computes a steered answer again from the file, and refuses it without the file, with another file,
     and a receipt from an unsteered server with a file
  3. a file that doesn't fit the model (another width, or a layer that it doesn't have) ends the server: it never answers

python3 and numpy."""
import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import steer_test as st  # noqa: E402

PROMPTS = ["Hello there", "Name three rivers, and say where each of them ends. " * 4, "x", "Name three rivers, and say where each of them ends. " * 4 + "Quickly."]


def ask(port, prompt, receipt=True):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": 24, "temperature": 0, **({"receipt": True} if receipt else {})}).encode()
    r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, body, {"Content-Type": "application/json"})
    try:
        return body, urllib.request.urlopen(r, timeout=300).read()
    except urllib.error.HTTPError as e:
        raise SystemExit("status %d: %s" % (e.code, e.read().decode()))


class Server:
    def __init__(self, a, **env):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = tempfile.TemporaryFile()
        self.p = subprocess.Popen([a.server, "-engine", a.bin, "-model", a.gguf, "-exact"], stdout=self.log, stderr=self.log,
                                  env={**os.environ, "LISTEN": "127.0.0.1:%d" % self.port, "NO_API_KEY": "1", "CTX_LEN": "512", **env})

    def ready(self):
        """True once it answers, False when it has ended"""
        for _ in range(600):
            if self.p.poll() is not None:
                return False
            try:
                urllib.request.urlopen("http://127.0.0.1:%d/readyz" % self.port, timeout=5).read()
                return True
            except OSError:
                time.sleep(0.1)
        raise SystemExit("the server neither answers nor ends:\n" + self.said())

    def said(self):
        self.log.seek(0)
        return self.log.read().decode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.p.terminate()
        self.p.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("bin", "server", "tie", "gguf"):
        ap.add_argument("--" + x, required=True)
    a = ap.parse_args()
    cfg = st.gguf_ref.reference(a.gguf).cfg
    dim, layers = cfg["hidden_size"], cfg["num_hidden_layers"]
    with tempfile.TemporaryDirectory() as t:
        files = {}
        for name, s in (("steer", st.Steer("s", list(range(layers)), dim, rank=2, probes=True, relu=True, alpha=4)), ("other", st.Steer("s", [1], dim)),
                        ("narrow", st.Steer("s", [1], dim + 32)), ("deep", st.Steer("s", [1, layers], dim))):
            files[name] = os.path.join(t, name + ".gguf")
            s.write(files[name])

        def text(answer):
            return json.loads(answer)["receipt"]["output"]
        with Server(a, SLOTS="1") as s:
            assert s.ready(), s.said()
            plain = [ask(s.port, p) for p in PROMPTS]
        with Server(a, SLOTS="1", TIE_STEER=files["steer"]) as s:
            assert s.ready(), s.said()
            alone = [ask(s.port, p) for p in PROMPTS]
            again = [ask(s.port, p) for p in reversed(PROMPTS)][::-1]
        st.check("steered answers are others than unsteered ones", all(text(x[1]) != text(y[1]) for x, y in zip(plain, alone)))
        st.check("one after the other, in another order: the same answers", [text(x[1]) for x in again] == [text(x[1]) for x in alone])
        with Server(a, SLOTS="4", TIE_STEER=files["steer"]) as s:
            assert s.ready(), s.said()
            ask(s.port, "x")  # (the first receipt waits for the model's hash, and others would be told to come back)
            with cf.ThreadPoolExecutor(8) as ex:
                try:
                    got = list(ex.map(lambda p: text(ask(s.port, p)[1]), PROMPTS * 6))
                except SystemExit as e:
                    raise SystemExit("%s\n%s" % (e, s.said()[-3000:]))
        st.check("24 requests, 4 at a time: the same answers", got == [text(x[1]) for x in alone] * 6, got)

        draft = os.path.join(t, "draft.gguf")
        shutil.copy(a.gguf, draft)
        for name, path in (("a draft model", draft), ("the model itself as its draft", a.gguf)):
            with Server(a, TIE_STEER=files["steer"], DRAFT_MODEL_PATH=path, DRAFT_K="4", DRAFT_P_MIN="0") as s:
                assert s.ready(), s.said()
                got = [ask(s.port, p, receipt=False)[1] for p in PROMPTS * 2]
                m = urllib.request.urlopen("http://127.0.0.1:%d/metrics" % s.port).read().decode()
            drafted, kept = (int(re.search(r"^asmllm_spec_%s_total (\d+)" % w, m, re.M)[1]) for w in ("drafted", "accepted"))
            want = [json.loads(ask1)["choices"][0]["message"]["content"] for _, ask1 in alone] * 2
            st.check("%s: the same answers" % name, [json.loads(g)["choices"][0]["message"]["content"] for g in got] == want, got)
            st.check("%s: it guessed, and was corrected" % name, 0 <= kept < drafted, (kept, drafted))

        def replay(kept, *more):
            for name, b in zip(("request", "answer"), kept):
                open(os.path.join(t, name), "wb").write(b)
            r = subprocess.run([a.tie, "replay", os.path.join(t, "answer"), os.path.join(t, "request"), "--engine", a.bin, "--server", a.server, "--model", a.gguf, *more],
                               capture_output=True, text=True, timeout=300)
            return r.returncode, r.stdout + r.stderr
        for what, kept, more, code, says in (
                ("a steered answer with its file", alone[1], ["--steer", files["steer"]], 0, "MATCH"), ("without it", alone[1], [], 1, "NO MATCH: steering"),
                ("with another file", alone[1], ["--steer", files["other"]], 1, "NO MATCH: steering.sha256"),
                ("an unsteered answer", plain[1], [], 0, "MATCH"), ("an unsteered answer with a file", plain[1], ["--steer", files["steer"]], 1, "NO MATCH: steering")):
            r = replay(kept, *more)
            st.check("tie replay: " + what, r[0] == code and says in r[1], r)
        for name, says in (("narrow", "the file is for models of width"), ("deep", "the file has a direction for layer")):
            with Server(a, TIE_STEER=files[name]) as s:
                st.check("a file for a model that is too %s: the server ends" % {"narrow": "wide", "deep": "deep"}[name], not s.ready() and s.p.returncode != 0 and says in s.said(), s.said()[-400:])
    print("server_test: %s" % ("FAIL, %d" % st.bad if st.bad else "ok"))
    return 1 if st.bad else 0


if __name__ == "__main__":
    sys.exit(main())
