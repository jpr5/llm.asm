#!/usr/bin/env python3
"""TIE's server against llama.cpp's, each with its own prompt cache on, as they come: chats and questions about a document, from
one user and from several at a time (docs/BENCHMARKS.md "Kept prompts").

  chats.py --tie-server build/server/server --tie build/asm-llm --llama llama.cpp/build/bin/llama-server --model FILE --out DIR
           [--threads N] [--rounds 3] [--users 1,2,4,8] [--only chat,document] [--long-rounds 1] [--first 1] [--key]
  chats.py table DIR/runs.jsonl ..      each file's messages, then all cases side by side with their geometric means

Each round starts every server anew, one at a time, and the order turns round every second time. A user sends the next message when
the answer to the last one is there, with that server's own answers in the history, as a client does. Every user and every round has
a first sentence of its own, so nobody finds anything of another one's. Temperature 0, thinking off, streamed. Taken are the seconds
to the first word (a thought's, too) and to the end of the answer, by the client's clock, and what each server says of its cached tokens.
--long-rounds: rounds of the document with several users, which takes long. --first: the number of the first one,
where rounds are run one by one. --key: each user sends TIE a prompt_cache_key of its own
with every message. python3 alone."""
import argparse
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
CHAT = ["When may I bring a book back?", "And if I lose it?", "Can my children borrow films?", "How do I get a card?",
        "Is there a room where a group of six can read together?", "Which newspapers would such a library have?",
        "Write a short notice about quiet hours.", "Make it friendlier.", "Now translate it into Spanish.", "Thanks. Sum up what we said."]
DOC = ["What is this text about?", "Which settings limit memory?", "Who shares a kept prompt?", "Name three endpoints.", "What happens at a restart?"]
KEY = "k" * 40


def words():
    return open(os.path.join(HERE, "..", "..", "server", "README.md"), encoding="utf-8").read().split()


class Server:
    def __init__(self, a, who):
        self.extra = {"reasoning_effort": a.effort} if a.effort else {}
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        log = open(os.path.join(a.out, who + ".log"), "a")
        if who == "tie":
            env = dict(os.environ, TIE_LISTEN="127.0.0.1:%d" % self.port, TIE_API_KEY=KEY, TIE_MODEL_PATH=a.model, TIE_ENGINE_PATH=a.tie, TIE_THREADS=str(a.threads),
                       TIE_CTX_LEN=str(a.ctx), TIE_SLOTS=str(a.slots), TIE_REQUEST_TIMEOUT="60m", TIE_WRITE_TIMEOUT="60m")
            self.p, ready = subprocess.Popen([a.tie_server], env=env, stdout=log, stderr=log), "/readyz"
        else:   # as many slots as TIE, one KV cache for all of them, as with its own count; its cache in the machine's memory and the rest are its defaults
            self.p = subprocess.Popen([a.llama, "-m", a.model, "--port", str(self.port), "-t", str(a.threads), "-c", str(a.ctx * a.slots), "-np", str(a.slots), "-kvu",
                                       "--jinja"] + a.llama_args.split(), stdout=log, stderr=log)
            ready = "/health"
        end = time.time() + 900
        while True:
            try:
                if urllib.request.urlopen("http://127.0.0.1:%d%s" % (self.port, ready), timeout=5).status == 200 and self.p.poll() is None:       # (not another program's that has the port)
                    break
            except OSError:
                pass
            if self.p.poll() is not None or time.time() > end:
                raise SystemExit("%s didn't start: %s.log" % (who, who))
            time.sleep(0.5)
        self.ask([{"role": "user", "content": " ".join(words()[-600:])}], 8)     # (the first pass touches the engine's memory)

    def ask(self, messages, n, key=None):
        """-> seconds to the first word and to the end, the text, prompt tokens, of these cached, tokens written, and what went wrong"""
        body = json.dumps(dict(messages=messages, max_tokens=n, temperature=0, stream=True, stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": False}, **self.extra,
                               **({"prompt_cache_key": key} if key else {})))
        r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % self.port, body.encode(), {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
        t0, first, text, usage, cached, wrong = time.time(), 0, "", {}, None, ""
        with urllib.request.urlopen(r, timeout=3600) as f:
            for line in f:
                if not line.startswith(b"data: {"):
                    continue
                d = json.loads(line[6:])
                usage = d.get("usage") or usage
                wrong = str(d.get("error") or wrong)
                cached = (d.get("timings") or {}).get("cache_n", cached)
                for c in d.get("choices", []):
                    s = c["delta"].get("content") or ""
                    if (s or c["delta"].get("reasoning_content")) and not first:
                        first = time.time() - t0
                    text += s
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", cached)
        end = time.time() - t0
        if not usage:   # (a server that can't read its model's answer ends without: it has the time of all n tokens)
            return first or end, end, text, 0, cached, n, wrong or "ended without its counts"
        return first or end, end, text, usage["prompt_tokens"], cached, usage["completion_tokens"], wrong

    def stop(self):
        self.p.terminate()
        self.p.wait()


def user(server, what, begin, w, put, key):
    if what == "chat":
        said = [{"role": "system", "content": begin + "You are the help desk of a town library. Answer in a few plain sentences."}]
        for i, q in enumerate(CHAT):
            said.append({"role": "user", "content": q})
            x = server.ask(said, 120, key)
            put(i + 1, x)
            said.append({"role": "assistant", "content": x[2]})
    else:
        for i, q in enumerate(DOC):
            put(i + 1, server.ask([{"role": "user", "content": begin + " ".join(w[:4200]) + "\n\n" + q}], 60, key))


def run(a):
    os.makedirs(a.out, exist_ok=True)
    out, lock, w = open(os.path.join(a.out, "runs.jsonl"), "a"), threading.Lock(), words()
    for rnd in range(a.first - 1, a.first - 1 + a.rounds):
        for who in a.who.split(",")[::1 if rnd % 2 == 0 else -1]:
            s = Server(a, who)
            for what in a.only.split(","):
                for users in map(int, a.users.split(",")):
                    if what == "document" and users > 1 and rnd >= a.long_rounds:
                        continue
                    fails = []

                    def one(k):
                        def put(i, x):
                            with lock:
                                out.write(json.dumps(dict(model=os.path.basename(a.model), threads=a.threads, who=who, round=rnd, what=what, users=users, user=k, n=i,
                                                          first=x[0], whole=x[1], prompt=x[3], cached=x[4], wrote=x[5], text=x[2], wrong=x[6])) + "\n")
                                out.flush()
                        try:
                            user(s, what, "Visitor %d of day %d, %d at a time, %s. " % (k + 1, rnd + 1, users, what), w, put,
                                 str(uuid.uuid4()) if a.key and who == "tie" else None)
                        except Exception as e:
                            fails.append(repr(e))
                    t0 = time.time()
                    ts = [threading.Thread(target=one, args=(k,)) for k in range(users)]
                    [t.start() for t in ts], [t.join() for t in ts]
                    print("round %d %-5s %-8s %d at a time: %.0f s %s" % (rnd + 1, who, what, users, time.time() - t0, fails or ""), flush=True)
                    if fails:
                        s.stop()
                        raise SystemExit(1)
            s.stop()


def table(names):
    med = lambda v: statistics.median(v) if v else float("nan")
    whole = "| %s | %.0f / %.0f | %.0f / %.0f | %.2f / %.2f | %.2f / %.2f | %.0f / %.0f | %s |"
    cases = []
    for name in names:
        rows = [json.loads(x) for x in open(name)]
        for what in ("chat", "document"):
            for users in sorted({r["users"] for r in rows if r["what"] == what}):
                mine = [r for r in rows if r["what"] == what and r["users"] == users]
                last = max(r["n"] for r in mine)
                print("\n%s, %s, %d at a time, %d threads, rounds: %d\n\n| message | prompt, tokens: TIE / llama.cpp | cached | first word, s | whole answer, s | tokens written | llama.cpp ahead |\n|---:|---:|---:|---:|---:|---:|---|" % (
                    mine[0]["model"], what, users, mine[0]["threads"], len({r["round"] for r in mine})))
                for n in sorted({r["n"] for r in mine}) + [0]:
                    g = {}
                    for who in ("tie", "llama"):
                        v = [r for r in mine if r["who"] == who and (r["n"] == n or not n)]
                        if n:
                            g[who] = [med([r[k] or 0 for r in v]) for k in ("prompt", "cached", "first", "whole", "wrote")]
                        else:       # each user's whole conversation, if it came to its end
                            per = [[r for r in v if (r["round"], r["user"]) == u] for u in sorted({(r["round"], r["user"]) for r in v})]
                            g[who] = [med([sum(r[k] or 0 for r in p) for p in per if len(p) == last]) for k in ("prompt", "cached", "first", "whole", "wrote")]
                    t, l = g["tie"], g["llama"]
                    ahead = [name for name, i in (("first word", 2), ("whole", 3)) if l[i] < t[i] * 0.97]
                    print(whole % (n or "all", t[0], l[0], t[1], l[1], t[2], l[2], t[3], l[3], t[4], l[4], ", ".join(ahead)))
                cases.append((mine[0]["model"], what, users, t, l))
                for who in ("tie", "llama"):
                    bad = [r["wrong"] for r in mine if r["who"] == who and r.get("wrong")]
                    if bad:
                        print("\n%s: %d answers ended with an error: %s" % (who, len(bad), bad[0][:200]))
    # how many times faster than llama.cpp: to the first word, to the end, and the end by the tokens written, for the two write different texts
    mean = lambda v: math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")
    print("\nllama.cpp's time / TIE's, a conversation: more than 1, TIE is faster\n\n| model | case | users | first word | whole answers | whole, by the token |\n|---|---|---:|---:|---:|---:|")
    ratio = {}
    for model, what, users, t, l in cases:
        x = (l[2] / t[2], l[3] / t[3], l[3] / l[4] / (t[3] / t[4]))
        if any(map(math.isnan, x)):
            print("| %s | %s | %d | not complete | | |" % (model, what, users))
            continue
        ratio.setdefault(users, []).append(x)
        print("| %s | %s | %d | %.2f | %.2f | %.2f |" % ((model, what, users) + x))
    for users, v in sorted(ratio.items()) + [("all", [x for v in ratio.values() for x in v])]:
        print("| geometric mean of %d | | %s | %.2f | %.2f | %.2f |" % ((len(v), users) + tuple(mean([x[k] for x in v]) for k in range(3))))


if __name__ == "__main__":
    if sys.argv[1:2] == ["table"]:
        table(sys.argv[2:])
        sys.exit()
    ap = argparse.ArgumentParser()
    for x in ("--tie-server", "--tie", "--llama", "--model", "--out"):
        ap.add_argument(x, required=True)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--ctx", type=int, default=12000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--long-rounds", type=int, default=1)
    ap.add_argument("--users", default="1,2,4,8")
    ap.add_argument("--slots", type=int, default=8, help="requests at a time, of both servers")
    ap.add_argument("--llama-args", default="", help="more arguments for llama-server")
    ap.add_argument("--key", action="store_true")
    ap.add_argument("--effort", default="", help="reasoning_effort, for a model that always thinks (gpt-oss)")
    ap.add_argument("--who", default="tie,llama")
    ap.add_argument("--only", default="chat,document")
    run(ap.parse_args())
