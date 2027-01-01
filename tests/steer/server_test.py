#!/usr/bin/env python3
"""server_test.py -- a steered server with a real engine (docs/STEERING.md), on a small made-up model.

  server_test.py --bin build/asm-llm --server build/server/server --tie build/tie --gguf MODEL.gguf    (make test-steer)

  1. requests that are answered together, and one after the other so that a kept prompt may be used, get the
     answers that a server with one place gives; and none is the unsteered one
     (with a draft model too, whose guesses the steered model has to correct)
  2. tie replay computes a steered answer again from the file, and refuses it without the file, with another file,
     and a receipt from an unsteered server with a file
  3. a server with files to choose from (TIE_STEER_DIR): 48 requests, 4 at a time, each with a file and a strength of its own or none: the
     answers of servers with that file alone; the prompts begin alike, so that one that is kept for one steering would
     show in another's answer; with a draft model too. Their receipts are replayed, also one of /v1/decide
  4. a file that doesn't fit the model (another width, or a layer that it doesn't have) ends the server: it never answers

python3 and numpy."""
import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import steer_test as st  # noqa: E402
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from own_port import free_port                 # noqa: E402

PROMPTS = ["Hello there", "Name three rivers, and say where each of them ends. " * 4, "x", "Name three rivers, and say where each of them ends. " * 4 + "Quickly."]


def ask(port, prompt, receipt=True, **more):
    body = json.dumps({**more, "messages": [{"role": "user", "content": prompt}], "max_tokens": 24, "temperature": 0, **({"receipt": True} if receipt else {})}).encode()
    r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, body, {"Content-Type": "application/json"})
    try:
        return body, urllib.request.urlopen(r, timeout=300).read()
    except urllib.error.HTTPError as e:
        raise SystemExit("status %d: %s" % (e.code, e.read().decode()))


class Server:
    def __init__(self, a, **env):
        self.port = free_port()
        self.log = tempfile.TemporaryFile()
        self.p = subprocess.Popen([a.server, "-engine", a.bin, "-model", a.gguf, "-exact"], stdout=self.log, stderr=self.log,
                                  env={**os.environ, "TIE_LISTEN": "127.0.0.1:%d" % self.port, "TIE_NO_API_KEY": "1", "TIE_CTX_LEN": "512", **({"TIE_STEERING": "1"} if any(k.startswith("TIE_STEER") for k in env) else {}), **env})

    def ready(self):
        """True once it answers, False when it has ended"""
        end = time.monotonic() + 60
        while time.monotonic() < end:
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
    ap.add_argument("--no-draft", action="store_true", help="an engine that takes no draft model (the Mac's)")
    a = ap.parse_args()
    cfg = st.gguf_ref.reference(a.gguf).cfg
    dim, layers = cfg["hidden_size"], cfg["num_hidden_layers"]
    with tempfile.TemporaryDirectory() as t:
        files = {}
        for name, s in (("steer", st.Steer("s", list(range(layers)), dim, rank=2, probes=True, relu=True, alpha=4)), ("other", st.Steer("s", list(range(layers)), dim, alpha=3)),
                        ("narrow", st.Steer("s", [1], dim + 32)), ("deep", st.Steer("s", [1, layers], dim))):
            files[name] = os.path.join(t, name + ".gguf")
            s.write(files[name])

        def text(answer):
            return json.loads(answer)["receipt"]["output"]
        with Server(a, TIE_SLOTS="1") as s:
            assert s.ready(), s.said()
            plain = [ask(s.port, p) for p in PROMPTS]
        with Server(a, TIE_SLOTS="1", TIE_STEER=files["steer"]) as s:
            assert s.ready(), s.said()
            alone = [ask(s.port, p) for p in PROMPTS]
            again = [ask(s.port, p) for p in reversed(PROMPTS)][::-1]
        st.check("steered answers are others than unsteered ones", all(text(x[1]) != text(y[1]) for x, y in zip(plain, alone)))
        st.check("one after the other, in another order: the same answers", [text(x[1]) for x in again] == [text(x[1]) for x in alone])
        with Server(a, TIE_SLOTS="4", TIE_STEER=files["steer"]) as s:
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
        for name, path in () if a.no_draft else (("a draft model", draft), ("the model itself as its draft", a.gguf)):
            with Server(a, TIE_STEER=files["steer"], TIE_DRAFT_MODEL_PATH=path, TIE_DRAFT_K="4", TIE_DRAFT_P_MIN="0") as s:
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
        folder = os.path.join(t, "folder")
        os.mkdir(folder)
        for name in ("steer", "other"):
            shutil.copy(files[name], folder)
        # (what a request says, the settings of a server that steers every request so)
        ways = [({}, {}), ({"steering": "none"}, {}), ({"steering": "steer"}, {"TIE_STEER": files["steer"]}), ({"steering": {"name": "steer", "strength": 1.5}}, {"TIE_STEER": files["steer"], "TIE_STEER_ALPHA": "1.5"}),
                ({"steering": {"name": "other", "strength": 2}}, {"TIE_STEER": files["other"], "TIE_STEER_ALPHA": "2"}), ({"steering": {"name": "steer", "strength": 0}}, {})]
        want = []
        for _, env in ways:
            with Server(a, TIE_SLOTS="1", **env) as s:
                assert s.ready(), s.said()
                want.append([text(ask(s.port, p)[1]) for p in PROMPTS])
        st.check("the ways of steering give %d different answers" % len({json.dumps(w) for w in want}), len({json.dumps(w) for w in want}) == 4)
        jobs = [(w, p) for w in range(len(ways)) for p in range(len(PROMPTS))] * 2
        random.Random(1).shuffle(jobs)
        for slots in ("1", "4"):
            with Server(a, TIE_SLOTS=slots, TIE_STEER_DIR=folder) as s:
                assert s.ready(), s.said()
                ask(s.port, "x")
                with cf.ThreadPoolExecutor(8) as ex:
                    got = list(ex.map(lambda j: ask(s.port, PROMPTS[j[1]], **ways[j[0]][0]), jobs))
                st.check("%d requests that choose, TIE_SLOTS=%s: each as on a server with its file alone" % (len(jobs), slots), [text(g[1]) for g in got] == [want[w][p] for w, p in jobs])
                said = {json.dumps([json.loads(g[1])["receipt"]["steering"], json.loads(g[1])["receipt"].get("steering_list")]) for g in got}
                st.check("their receipts: none, and 4 files and strengths, of one list", len(said) == 5 and sum('"none"' in x for x in said) == 1 and len({json.loads(x)[1] for x in said}) == 1, said)
                decide = json.dumps({"input": "x", "questions": [{"type": "bool"}, {"options": ["a", "bc"]}], "receipt": True, "steering": {"name": "steer", "strength": 1.5}}).encode()
                r = urllib.request.Request("http://127.0.0.1:%d/v1/decide" % s.port, decide, {"Content-Type": "application/json"})
                decided = decide, urllib.request.urlopen(r, timeout=300).read()
        if not a.no_draft:
            with Server(a, TIE_STEER_DIR=folder, TIE_DRAFT_MODEL_PATH=draft, TIE_DRAFT_K="4", TIE_DRAFT_P_MIN="0") as s:
                assert s.ready(), s.said()
                got = [json.loads(ask(s.port, PROMPTS[p], receipt=False, **ways[w][0])[1])["choices"][0]["message"]["content"] for w, p in jobs[:24]]
        with Server(a, TIE_SLOTS="4", TIE_STEER_DIR=folder) as s:
            assert s.ready(), s.said()
            kept = {(w, p): ask(s.port, PROMPTS[p], **ways[w][0]) for w in range(len(ways)) for p in range(len(PROMPTS))}
        a.no_draft or st.check("with a draft model: the same answers", got == [json.loads(kept[j][1])["choices"][0]["message"]["content"] for j in jobs[:24]])
        for what, k, more, code, says in (
                ("one that chose, with its file", kept[3, 1], ["--steer", files["steer"]], 0, "MATCH"), ("without it", kept[3, 1], [], 1, "NO MATCH: steering"),
                ("with the other file", kept[3, 1], ["--steer", files["other"]], 1, "NO MATCH: steering.sha256"), ("one that chose none", kept[1, 1], [], 0, "MATCH"),
                ("one that chose none, with a file", kept[1, 1], ["--steer", files["steer"]], 1, "NO MATCH: steering"), ("strength 0", kept[5, 1], ["--steer", files["steer"]], 0, "MATCH"),
                ("decisions that chose", decided, ["--steer", files["steer"]], 0, "MATCH: 2 decisions"), ("decisions that chose, without the file", decided, [], 1, "NO MATCH: steering")):
            r = replay(k, *more)
            st.check("tie replay: " + what, r[0] == code and says in r[1], r)
        shutil.copy(files["deep"], folder)
        with Server(a, TIE_STEER_DIR=folder) as s:
            st.check("a folder with one file that doesn't fit: the server ends", not s.ready() and s.p.returncode != 0 and "the file has a direction for layer" in s.said(), s.said()[-400:])
        with Server(a, TIE_SLOTS="1", TIE_STEER=files["steer"], TIE_STEERING="0") as s:
            assert s.ready(), s.said()
            off = ask(s.port, PROMPTS[1])
            st.check("a file, and TIE_STEERING=0: the model's own answer, and its receipt says so", text(off[1]) == text(plain[1][1]) and json.loads(off[1])["receipt"]["steering"] == "none", off[1][-400:])
        with Server(a, TIE_STEER=files["steer"], TIE_STEERING="") as s:
            st.check("a file, and no TIE_STEERING=1: the server ends", not s.ready() and s.p.returncode != 0 and "TIE_STEERING=1 (-steering 1) is missing" in s.said(), s.said()[-400:])
        for name, says in (("narrow", "the file is for models of width"), ("deep", "the file has a direction for layer")):
            with Server(a, TIE_STEER=files[name]) as s:
                st.check("a file for a model that is too %s: the server ends" % {"narrow": "wide", "deep": "deep"}[name], not s.ready() and s.p.returncode != 0 and says in s.said(), s.said()[-400:])
    print("server_test: %s" % ("FAIL, %d" % st.bad if st.bad else "ok"))
    return 1 if st.bad else 0


if __name__ == "__main__":
    sys.exit(main())
