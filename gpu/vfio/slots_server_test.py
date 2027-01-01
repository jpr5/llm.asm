#!/usr/bin/env python3
"""slots_server_test.py --server SERVER --gpu TIE_GPU --model MODEL.gguf [--seconds N] [--seed N] [--slots N] [--slow N] [--only PART]

The HTTP server and an engine with several slots, at random: the CPU engine (--gpu build/asm-llm, make test-together-server), or the
container's worker (server/, gpu/vfio/worker.asm, gpu/bm/many.inc) without a GPU: TIE_GPU's graphs are written by a test's model (runtime/ops/null_model.inc, scripts/gpu/test_slots_server.sh), whose
answer hangs on every token before it in its slot.  In exact mode.  --slow N, for an engine that takes longer: N times the time everywhere, and the longest answers are shorter.

  crowd    clients at random for N seconds: answers whole and streamed, greedy and sampled, with log-probabilities, a schema, a
           receipt or the turn's end as a stop; calls of tools, that have to come or that the model starts itself; chats whose prompt's start is kept, and is taken by others; decisions, which run alone;
           vectors and documents by their rank; refusals (a stop word, a prompt over the context, no JSON, and those that repeat a word of
           the request); clients that go away while they wait, while
           their prompt is read, in the middle of an answer, or that stop reading; more requests than the queue holds
           - every answer is the one that a server with one slot and no cache gives, and what a client that left had of
             it is how that answer begins; a receipt's hashes are that server's; a refusal is that server's, byte for byte
           - a chat's prompt goes on from a multiple of 128 tokens or from the end of one of its messages, never from elsewhere: counted
             by the server without a cache
           - every request ends, within WAIT seconds
           - afterwards nothing runs or waits, every slot takes a request at once, and the engine is the same process
  chats    fewer clients than slots, so that a chat finds what its last message left, while others come and take it, too
  late     a server that gives a request 150 ms: 504 in time, its slot is free again, and what was done in time is right
  killed   the engine is killed under load: who was in it gets an error, nobody waits, and the next answers are right
  stopped  SIGTERM under load: answers end or say so, and the server is gone in time
"""
import argparse
import collections
import hashlib
import http.client
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from choice_test import TOOLS, calls_fit                                # noqa: E402
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from own_port import free_port                 # noqa: E402

WAIT, CTX, CALL = 20, 1536, 151657              # (the id of <tool_call> in synth-q3-tools.gguf)
MOST, SLOW = 400, 1                             # the longest answer; times slower (--slow)
END = "<|im_end|>"
bad = []


def check(name, ok, info=""):
    print("%-72s %s %s" % (name, "ok  " if ok else "FAIL", info), flush=True)
    if not ok:
        bad.append(name)


class Server:
    def __init__(self, a, tmp, name, slots, **env):
        self.port, self.log = free_port(), os.path.join(tmp, name + ".log")
        keep = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "GORACE")}
        e = dict(keep, TIE_ENGINE_PATH=os.path.abspath(a.gpu), TIE_MODEL_PATH=os.path.abspath(a.model), TIE_MODEL_NAME="m", TIE_LISTEN="127.0.0.1:%d" % self.port, TIE_EXACT="1", TIE_NO_API_KEY="1",
                 TIE_SLOTS=str(slots), TIE_CTX_LEN=str(CTX), TIE_THREADS="1", TIE_TRUSTED_PROXIES="127.0.0.1/32", TIE_MAX_PENDING="64", TIE_ENGINE_CANCEL_TIMEOUT="5s",
                 TIE_WRITE_TIMEOUT="3s", TIE_SHUTDOWN_TIMEOUT="8s", TIE_REQUEST_TIMEOUT="%ds" % (15 * SLOW))
        e.update(env)
        self.f = open(self.log, "wb")
        self.p = subprocess.Popen([os.path.abspath(a.server)], env=e, stdout=self.f, stderr=self.f)
        end = time.time() + 60
        while True:
            try:
                if self.ask("GET", "/readyz")[0] == 200:
                    break
            except OSError:
                pass
            if self.p.poll() is not None or time.time() > end:
                sys.exit("the server did not start:\n" + open(self.log, errors="replace").read()[-2000:])
            time.sleep(0.05)

    def ask(self, how, path, body=None, who="10.0.0.1"):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=WAIT)
        try:
            c.request(how, path, body=body, headers={"X-Forwarded-For": who, "Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def metrics(self):
        t = self.ask("GET", "/metrics")[1].decode()
        return {k: float(v) for k, v in re.findall(r"^asmllm_(\w+) ([-\d.e+]+)$", t, re.M)}

    def engine(self):
        """the engine's process"""
        if not os.path.isdir("/proc"):                  # a Mac
            ps = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout.split()
            return next((int(p) for p, up in zip(ps[::2], ps[1::2]) if int(up) == self.p.pid), None)
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    if int(open("/proc/%s/stat" % d).read().rsplit(")", 1)[1].split()[1]) == self.p.pid:
                        return int(d)
                except (OSError, IndexError):
                    pass

    def quiet(self):
        """nothing runs, nothing waits: how long it took, None: not within WAIT"""
        t = time.time()
        while time.time() < t + WAIT:
            m = self.metrics()
            if m["slots_busy"] == m["requests_in_flight"] == m["queue_depth"] == 0:
                return time.time() - t
            time.sleep(0.02)

    def stop(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait()
        self.f.close()


def plain(body):
    """the request as the server with one slot gets it: whole, nobody's"""
    return json.dumps({k: v for k, v in body.items() if k not in ("stream", "stream_options", "prompt_cache_key")})      # (the order of tools' keys is in the prompt)


def facts(answer):
    """what has to be the same whoever runs beside it"""
    c = answer["choices"][0]
    r = answer.get("receipt")
    return {"text": c["message"]["content"], "calls": [(x["function"]["name"], x["function"]["arguments"]) for x in c["message"].get("tool_calls") or []], "why": c["finish_reason"], "logprobs": (c.get("logprobs") or {}).get("content") or None,
            "n": (answer["usage"]["prompt_tokens"], answer["usage"]["completion_tokens"]),
            "receipt": r and {k: r[k] for k in ("prompt", "settings", "output")}}


class Crowd:
    def __init__(self, srv, seed, chats=4):
        self.chats = chats                      # every so manyth client has chats and little else
        self.srv, self.lock, self.stop = srv, threading.Lock(), False
        self.count, self.wrong, self.answers, self.parts, self.decided, self.told, self.slow = collections.Counter(), [], [], [], [], [], 0
        self.starts = []                        # chats' prompts that went on from no multiple of 128: (from where, all their tokens, messages, tools)
        self.seed, self.beaten = seed, False    # beaten: the engine is killed, or the server stopped: errors are right
        self.fine = {"queue_full", "rate_limited", "receipt_not_ready"}     # (the last: the model file isn't hashed yet)

    def note(self, what, n=1):
        with self.lock:
            self.count[what] += n

    def fault(self, *what):
        with self.lock:
            self.wrong.append(what)

    def words(self, r, n):
        return " ".join("".join(r.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(r.randrange(1, 7))) for _ in range(n))

    def body(self, r):
        b = {"messages": [{"role": "user", "content": self.words(r, r.choice([1, 3, 8, 20, 40]))}], "max_tokens": min(MOST, r.choice([1, 2, 10, 30, 60, 120, 400]))}
        if r.random() < .3:
            b["messages"].insert(0, {"role": "system", "content": self.words(r, r.choice([2, 10]))})
        x = r.random()
        if x < .25:
            b.update(temperature=r.choice([.5, 1.0, 1.5]), top_p=r.choice([.5, .95]), seed=r.randrange(1, 1 << 30))
        elif x < .35:
            b.update(logprobs=True, top_logprobs=r.randrange(0, 4))
        elif x < .42:
            b.update(response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"a": {"enum": ["yes", "no", "a b"]},
                     "b": {"type": "boolean"}}, "required": ["a", "b"], "additionalProperties": False}}})
        elif x < .55:
            b.update(receipt=True, seed=7)
        elif x < .7:
            self.tools(r, b)
        if r.random() < .2:
            b["stop"] = r.choice([END, [END]])
        if r.random() < .4:
            b.update(stream=True, stream_options={"include_usage": True})
        return b

    def tools(self, r, b):
        """b asks for calls: they have to come, or this model starts one by itself (a bias on <tool_call>)"""
        b.update(tools=r.sample(TOOLS, r.randrange(1, 4)), max_tokens=min(MOST, r.choice([10, 60, 120, 400])))
        b["messages"][-1]["content"] = b["messages"][-1]["content"][:60]
        x = r.random()
        if x < .5:
            b["tool_choice"] = "required"
        elif x < .65:
            b["tool_choice"] = {"type": "function", "function": {"name": r.choice(b["tools"])["function"]["name"]}}
        elif x < .9:
            b["logit_bias"] = {str(CALL): 100}
        if r.random() < .4:
            b.update(temperature=r.choice([.5, 1.0]), seed=r.randrange(1, 1 << 30))
        if r.random() < .2:
            b.update(logprobs=True, top_logprobs=2)
        if r.random() < .2:
            b["parallel_tool_calls"] = False
        if r.random() < .3:
            b.update({"receipt": True}, seed=b.get("seed", 7))

    def connect(self, r, body, who):
        s = socket.create_connection(("127.0.0.1", self.srv.port), timeout=WAIT)
        b = json.dumps(body).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nX-Forwarded-For: %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"
                  % (who.encode(), len(b)) + b)
        return s

    @staticmethod
    def content(raw):
        """what has come of an HTTP answer's body"""
        head, _, rest = raw.partition(b"\r\n\r\n")
        if b"chunked" in head.lower():
            out = b""
            while rest:
                n, sep, tail = rest.partition(b"\r\n")
                if not sep or not n:
                    break
                n = int(n, 16)
                out, rest = out + tail[:n], tail[n + 2:]
                if not n:
                    break
            rest = out
        return rest

    @classmethod
    def stream(cls, raw):
        """a streamed answer's text so far, how it ended (None: not yet), usage, receipt, logprobs, an error, its calls"""
        text, why, use, receipt, lp, error, calls = "", None, None, None, None, None, []
        for e in cls.content(raw).split(b"\n\n")[:-1]:
            if not e.startswith(b"data: ") or e == b"data: [DONE]":
                continue
            d = json.loads(e[6:])
            error = d.get("error", error)
            use, receipt = d.get("usage") or use, d.get("receipt") or receipt
            for c in d.get("choices", []):
                text += c["delta"].get("content") or ""
                for x in c["delta"].get("tool_calls") or []:
                    while len(calls) <= x["index"]:
                        calls.append({"function": {"name": "", "arguments": ""}})
                    for k, v in x["function"].items():
                        calls[x["index"]]["function"][k] += v
                why = c["finish_reason"] or why
                if c.get("logprobs"):
                    lp = (lp or []) + c["logprobs"]["content"]
        return text, why, use, receipt, lp, error, calls

    def whole(self, r, body, who):
        """a request that its client waits for -> the answer, or None"""
        t = time.time()
        try:
            s = self.connect(r, body, who)
            raw = b""
            while True:
                x = s.recv(1 << 16)
                if not x:
                    break
                raw += x
            s.close()
        except socket.timeout:
            return self.fault("no end within %d s" % WAIT, body)
        except OSError as e:
            if not self.beaten:
                self.fault("the connection: %s" % e, body)
            return
        with self.lock:
            self.slow = max(self.slow, time.time() - t)
        status = int(raw.split(b" ", 2)[1]) if raw.startswith(b"HTTP/1.1 ") else 0
        if status != 200:
            try:
                code = json.loads(self.content(raw))["error"]["code"]
            except (ValueError, KeyError):
                code = repr(raw[:80])
            self.note(code)
            if code == "context_length_exceeded" and body.get("prompt_cache_key"):      # (a chat that has grown too long)
                return
            if code not in self.fine and not self.beaten:
                self.fault(status, code, body)
            time.sleep(r.random() * .1)
            return
        if not body.get("stream"):
            answer = json.loads(self.content(raw))
        else:
            text, why, use, receipt, lp, error, calls = self.stream(raw)
            if error or not why or not use:
                self.note("an error in a stream")
                code = error and error["code"]
                if not self.beaten and code not in self.fine and not (code == "context_length_exceeded" and body.get("prompt_cache_key")):
                    self.fault("a stream without its end", error, body)
                return
            answer = {"choices": [{"message": {"content": text or None if calls else text, "tool_calls": calls}, "finish_reason": why}], "usage": use}
            if lp is not None:
                answer["choices"][0]["logprobs"] = {"content": lp, "refusal": None}
            if receipt:
                answer["receipt"] = receipt
        self.note("streamed" if body.get("stream") else "whole")
        if "tools" in body:
            choice = answer["choices"][0]
            good, calls = calls_fit(choice)
            if not good or (choice["finish_reason"] == "tool_calls") != (bool(calls) and choice["finish_reason"] != "length"):
                self.fault("calls that don't fit", choice, body)
            self.note("with tools")
            self.note("calls", len(calls))
        with self.lock:
            self.answers.append((plain(body), facts(answer)))
        return answer

    def leaves(self, r, body, who):
        """a client that goes away: before anything has come, after some of the answer, or that stops reading first"""
        body = dict(body, max_tokens=min(MOST, r.choice([60, 200, 400])))
        body.pop("receipt", None)
        body.pop("response_format", None)
        try:
            s = self.connect(r, body, who)
            raw, how = b"", r.random()
            if how < .4:
                time.sleep(r.random() * r.choice([.002, .02, .1]))
            elif how < .9:
                body.update(stream=True)
                t = time.time() + r.random() * .3 * SLOW
                s.settimeout(.05)
                while time.time() < t or SLOW > 1 and raw.count(b"data: ") < 3 and time.time() < t + WAIT / 4:      # (a slow engine: some of the answer)
                    try:
                        x = s.recv(r.choice([100, 5000]))
                    except socket.timeout:
                        continue
                    if not x:
                        break
                    raw += x
            else:
                time.sleep(r.random())
            if r.random() < .5:                     # (a reset, not an end)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\1\0\0\0\0\0\0\0")
            s.close()
        except OSError as e:
            if not self.beaten:
                self.fault("the connection of one that leaves: %s" % e, body)
            return
        self.note("left")
        if raw.startswith(b"HTTP/1.1 200") and b"event-stream" in raw:
            text, *_, calls = self.stream(raw)
            if text or calls:
                with self.lock:
                    self.parts.append((plain(body), text, [(x["function"]["name"], x["function"]["arguments"]) for x in calls]))

    def refused(self, r, who):
        b, want = r.choice([(dict(messages=[{"role": "user", "content": "x"}], stop=list("abcde")), 400), ({"messages": []}, 400), (None, 400),
                            (dict(messages=[{"role": "user", "content": self.words(r, 400)}], max_tokens=5), 400),
                            (dict(messages=[{"role": "user", "content": "x"}], max_tokens=0), 400)])
        st, raw = self.srv.ask("POST", "/v1/chat/completions", "{" if b is None else json.dumps(b), who)
        if st != want and st not in (503, 429, 504 if "timeout" in self.fine else 503) and not self.beaten:
            self.fault("a refusal: %d, not %d" % (st, want), raw[:200], b)
        self.note("refused")

    def told_why(self, r, who):
        """a refusal that repeats what is wrong, from the server or, of a schema, from the engine: a word of this request, and of no other's"""
        w = "".join(r.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(12))
        user, f = {"role": "user", "content": self.words(r, 5)}, {"type": "function", "function": {"name": w}}
        b = r.choice([{"messages": [{"role": w, "content": "x"}]}, {"messages": [user], "model": w}, {"messages": [user], "tools": [f, f]},
                      {"messages": [user], "tools": [f], "tool_choice": {"type": "function", "function": {"name": w + "x"}}},
                      {"messages": [user], "tools": [{"type": "function", "function": {"name": w, "strict": True, "parameters": {"type": "object", w: 1}}}]},
                      {"messages": [user], "response_format": {"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": {"type": "object", w: 1}}}},
                      {"messages": [user], "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": w}}}, "stream": True}])
        self.other(r, who, "/v1/chat/completions", b, "told why")

    def vectors(self, r, who):
        n = r.randrange(1, 4)
        if r.random() < .5:
            self.other(r, who, "/v1/embeddings", {"input": [self.words(r, r.choice([1, 9])) for _ in range(n)]}, "vectors")
        else:
            self.other(r, who, "/v1/rerank", {"query": self.words(r, 2), "documents": [self.words(r, r.choice([1, 9])) for _ in range(n)], "return_documents": True}, "ranks")

    def other(self, r, who, path, b, what):
        b = json.dumps(b)
        st, raw = self.srv.ask("POST", path, b, who)
        if st not in (503, 429, 504 if "timeout" in self.fine else 503) and not self.beaten:
            with self.lock:
                self.told.append((path, b, st, raw))
            self.note(what)

    def decide(self, r, who):
        b = {"input": self.words(r, r.choice([3, 30])), "questions": [{"prompt": self.words(r, 4), "options": ["yes", "no", "maybe"][:r.randrange(2, 4)]} for _ in range(r.randrange(1, 4))]}
        st, raw = self.srv.ask("POST", "/v1/decide", json.dumps(b), who)
        if st == 200:
            d = json.loads(raw)
            with self.lock:
                self.decided.append((json.dumps(b, sort_keys=True), d))
            self.note("decided")
        elif st not in (503, 429, 504 if "timeout" in self.fine else 503) and not self.beaten:
            self.fault("a decision: %d" % st, raw[:200], b)

    def chat(self, r, who):
        """a chat: each message with all before it, its start kept, while others come between"""
        key, tools = "%032x" % r.getrandbits(128), r.sample(TOOLS, 2) if r.random() < .4 else None
        msgs = [{"role": "system", "content": self.words(r, 30)}]
        for _ in range(r.randrange(2, 5)):
            msgs.append({"role": "user", "content": self.words(r, r.choice([4, 25]))})
            b = {"messages": list(msgs), "max_tokens": r.choice([5, 20]), "prompt_cache_key": key, "stream": r.random() < .3}
            if b["stream"]:
                b["stream_options"] = {"include_usage": True}
            else:                                   # (a small model's words can be the same behind another prompt, its numbers aren't)
                b.update(logprobs=True, top_logprobs=1)
            if tools:                               # (the results of its calls are in the next message's prompt)
                b.update(tools=tools, max_tokens=r.choice([20, 100]))
                b.update({"tool_choice": "required"} if r.random() < .5 else {"logit_bias": {str(CALL): 100}} if r.random() < .5 else {})
            if r.random() < .2:
                self.leaves(r, dict(b), who)
            a = self.whole(r, b, who)
            if not a:
                return
            kept = a["usage"].get("prompt_tokens_details", {}).get("cached_tokens")
            now = a["usage"]["prompt_tokens"]
            if kept is None or kept >= now:
                self.fault("cached_tokens %r of %d" % (kept, now), b)
            elif kept % 128:                        # (from a message's end: compare looks)
                with self.lock:
                    self.starts.append((kept, now, list(map(dict, msgs)), tools))
                self.note("from a message's end")
            self.note("chats' messages")
            self.note("tokens kept", kept or 0)
            self.note("starts kept", bool(kept))
            said = a["choices"][0]["message"]
            if a["choices"][0]["finish_reason"] == "tool_calls":
                calls = [dict(x, id="c%d" % i, type="function") for i, x in enumerate(said["tool_calls"])]
                msgs.append({"role": "assistant", "content": said["content"], "tool_calls": calls})
                msgs += [{"role": "tool", "tool_call_id": x["id"], "content": self.words(r, 3)} for x in calls]
                self.note("results of calls", len(calls))
            else:
                msgs.append({"role": "assistant", "content": said["content"] or "-"})
            if r.random() < .3:
                msgs[1]["content"] = "x"            # (an edited one: they part early)
            if self.stop:
                return

    def client(self, i):
        r, who = random.Random(self.seed * 1000 + i), "10.0.%d.%d" % (i // 3, i % 3 + 1)
        try:
            while not self.stop:
                x = r.random() if i % self.chats else .75 + r.random() * .15
                if x < .5:
                    self.whole(r, self.body(r), who)
                elif x < .72:
                    self.leaves(r, self.body(r), who)
                elif x < .88:
                    self.chat(r, who)
                elif x < .92:
                    self.decide(r, who)
                elif x < .94:
                    self.vectors(r, who)
                elif x < .97:
                    self.told_why(r, who)
                else:
                    self.refused(r, who)
                if r.random() < .3:
                    time.sleep(r.random() * .05)
        except OSError as e:
            if not self.beaten:
                self.fault("client %d: %r" % (i, e))
        except Exception as e:                      # (a test's thread mustn't end without a word)
            self.fault("client %d: %r" % (i, e))

    def run(self, clients, seconds, then=None):
        th = [threading.Thread(target=self.client, args=(i,), daemon=True) for i in range(clients)]
        for t in th:
            t.start()
        time.sleep(seconds)
        if then:
            then()
        self.stop = True
        end = time.time() + 2 * WAIT
        for t in th:
            t.join(max(0, end - time.time()))
        return sum(t.is_alive() for t in th)


def compare(c, one, most=10 ** 9):
    """every answer against the server with one slot"""
    want, off = {}, []

    def alone(b):
        if b not in want:
            st, raw = one.ask("POST", "/v1/chat/completions", b)
            want[b] = facts(json.loads(raw)) if st == 200 else {"text": "status %d %r" % (st, raw[:200])}
        return want[b]

    def tokens(msgs, tools=None):
        return alone(json.dumps(dict({"messages": msgs, "max_tokens": 1}, **{"tools": tools} if tools else {})))["n"][0]
    x, y = {"role": "user", "content": "x"}, {"role": "assistant", "content": "-"}
    for kept, now, msgs, tools in c.starts[:most]:
        # x behind the messages up to one of them, less x and what a prompt ends with: the beginning of an answer, with <think>, a line, </think>
        # and a line, where y has its one token, <|im_end|> and the line's end.  (With tools the names of the roles are more tokens)
        one_x, two = tokens([x], tools), tokens([x, x], tools)
        tail = tokens([x, y, x], tools) - two + 1
        ends = [tokens(msgs[:k] + [x], tools) - (two - one_x) - tail - 1 for k in range(1, len(msgs))] + [now - tail - 1]
        if not any(0 <= e - kept <= 3 for e in ends):                   # (a CPU engine: up to three tokens before)
            off.append(("cached_tokens %d of %d, and its messages end at %s" % (kept, now, ends), msgs))
    for b, f in c.answers[:most]:
        w = alone(b)
        if f != w:
            off.append((differ(f, w), b))
    for b, text, calls in c.parts[:most]:
        w = alone(b)
        whole = w.get("calls", [])
        if not (w["text"] or "").startswith(text.rstrip("\ufffd")) or len(calls) > len(whole) or calls[:-1] != whole[:max(0, len(calls) - 1)] or \
                calls and (calls[-1][0] != whole[len(calls) - 1][0] or not whole[len(calls) - 1][1].startswith(calls[-1][1].rstrip("\ufffd"))):
            off.append(("a part", text, calls, w, b))
    for b, d in c.decided[:most]:
        st, raw = one.ask("POST", "/v1/decide", b)
        if st != 200 or strip(json.loads(raw)) != strip(d):
            off.append(("a decision", strip(d), raw[:300], b))
    for path, b, st, raw in c.told[:most]:
        s, w = one.ask("POST", path, b)
        same = raw == w or s == st == 200 and strip(json.loads(raw)) == strip(json.loads(w))
        if s != st or not same:
            off.append((path, st, raw[:300], "alone", s, w[:300], b))
    return off


def differ(a, b, at=""):
    """the first place where two answers are not the same"""
    if isinstance(a, dict) and isinstance(b, dict):
        return next((differ(a.get(k), b.get(k), "%s.%s" % (at, k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)), "")
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return next((differ(x, y, "%s[%d]" % (at, i)) for i, (x, y) in enumerate(zip(a, b)) if x != y), "")
    return "%s: %.200r, alone %.200r" % (at, a, b)


def strip(d):
    """a decision without its times and ids"""
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if k not in ("id", "created") and not k.endswith("ms")}
    return [strip(x) for x in d] if isinstance(d, list) else d


def all_slots(srv, slots, tokens=None, heat=.5):
    """as many requests at once as there are slots: all of them run at the same time"""
    b = json.dumps({"messages": [{"role": "user", "content": "x"}], "max_tokens": tokens or MOST, "logit_bias": {str(151645): -100}, "temperature": heat, "seed": 3})
    got, most = [], 0
    th = [threading.Thread(target=lambda: got.append(srv.ask("POST", "/v1/chat/completions", b)[0]), daemon=True) for _ in range(slots)]
    for t in th:
        t.start()
    while any(t.is_alive() for t in th):
        most = max(most, srv.metrics()["slots_busy"])
        time.sleep(.005)
    return most, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--clients", type=int, default=12)
    ap.add_argument("--slow", type=int, default=1)
    ap.add_argument("--only", choices=("crowd", "chats", "late", "killed", "stopped"))
    ap.add_argument("--log", action="store_true", help="the servers' logs at the end")
    a = ap.parse_args()
    global WAIT, MOST, SLOW
    WAIT, MOST, SLOW = WAIT * a.slow, MOST // a.slow, a.slow
    with tempfile.TemporaryDirectory() as tmp:
        one = Server(a, tmp, "one", 1, TIE_PROMPT_CACHE="off", TIE_QUEUE_SIZE="8")
        srv = []

        def start(name, **env):
            srv.append(Server(a, tmp, name, a.slots, TIE_QUEUE_SIZE="5", **env))
            return srv[-1]
        try:
            if a.only in (None, "crowd"):
                s, c = start("crowd"), None
                pid = s.engine()
                c = Crowd(s, a.seed)
                left = c.run(a.clients, a.seconds * a.slow)
                print("  " + ", ".join("%s %d" % x for x in sorted(c.count.items())) + "; the longest %.1f s" % c.slow)
                check("crowd: every request ended", not left and not c.wrong, "%d clients still wait; %s" % (left, c.wrong[:2]) if left or c.wrong else "")
                q = s.quiet()
                check("crowd: nothing runs or waits afterwards", q is not None, str({k: v for k, v in s.metrics().items() if k in ("slots_busy", "requests_in_flight", "queue_depth")}))
                most, got = all_slots(s, a.slots)
                check("crowd: every slot takes a request", most == a.slots and got == [200] * a.slots, "%d at once, %s" % (most, got))
                m = s.metrics()
                check("crowd: the same engine, and requests ran beside each other", s.engine() == pid and m["engine_restarts_total"] == 0 and m["slot_joins_total"] > 10,
                      "restarts %d, joined %d, cancelled %d" % (m["engine_restarts_total"], m["slot_joins_total"], m["cancelled_total"]))
                off = compare(c, one)
                check("crowd: %d answers, %d parts of one, %d decisions: those of one slot" % (len(c.answers), len(c.parts), len(c.decided)), not off and len(c.answers) > 20 // SLOW,
                      str(off[:1])[:1500] if off else "")
            if a.only in (None, "chats"):
                s = start("chats")
                c = Crowd(s, a.seed + 4, 1)
                left = c.run(a.slots - 1, 5 * a.slow)
                check("chats: every request ended", not left and not c.wrong, "%d clients still wait; %s" % (left, c.wrong[:2]) if left or c.wrong else str(dict(c.count)))
                off = compare(c, one)
                check("chats: %d answers, %d of them behind a kept start: those of one slot" % (len(c.answers), c.count["starts kept"]), not off and s.quiet() is not None and
                      c.count["starts kept"] > 20 // SLOW, str(off[:1])[:1500] if off else "")
            if a.only in (None, "late"):
                s = start("late", TIE_REQUEST_TIMEOUT="%dms" % (150 * a.slow))
                c = Crowd(s, a.seed + 3)
                c.fine |= {"timeout", "wait_too_long"}
                left = c.run(a.clients, 4 * a.slow)
                check("late: every request ended", not left and not c.wrong and c.count["timeout"] > 0,
                      "%d clients still wait; %s" % (left, c.wrong[:2]) if left or c.wrong else str(dict(c.count)))
                q = s.quiet()
                most, got = all_slots(s, a.slots, 20, 0)     # (greedy: choosing at random from a whole vocabulary takes longer than these passes)
                check("late: nothing runs or waits, every slot takes a request", q is not None and most == a.slots and len(got) == a.slots and set(got) <= {200, 504} and s.metrics()["engine_restarts_total"] == 0,
                      "%d at once, %s" % (most, got))
                off = compare(c, one, 200)
                check("late: the answers in time", not off and len(c.answers) > 10 // SLOW, str(off[:1])[:1500] if off else "%d" % len(c.answers))
            if a.only in (None, "killed"):
                s = start("killed")
                c = Crowd(s, a.seed + 1)

                def kill():
                    c.beaten = True
                    pid = s.engine()
                    if pid is None:                     # (it had ended by itself)
                        check("killed: there is an engine to end", False, "none")
                        return
                    os.kill(pid, signal.SIGKILL)
                    time.sleep(1.5)
                left = c.run(a.clients, 2 * a.slow, kill)
                check("killed: every request ended", not left and not c.wrong, "%d clients still wait; %s" % (left, c.wrong[:2]) if left or c.wrong else str(dict(c.count)))
                t = time.time()                         # (until the next engine has loaded its model, 503 is the right answer)
                while s.ask("GET", "/readyz")[0] != 200 and time.time() < t + WAIT:
                    time.sleep(.05)
                q = s.quiet()
                most, got = all_slots(s, a.slots)
                check("killed: nothing runs or waits, every slot takes a request", q is not None and most == a.slots and got == [200] * a.slots and s.metrics()["engine_restarts_total"] == 1,
                      "%d at once, %s, restarts %d" % (most, got, s.metrics()["engine_restarts_total"]))
                off = compare(c, one, 150)
                check("killed: the answers before and after", not off and len(c.answers) > 10 // SLOW, str(off[:1])[:1500] if off else "%d" % len(c.answers))
            if a.only in (None, "stopped"):
                s = start("stopped")
                c = Crowd(s, a.seed + 2)
                gone = []

                def term():
                    c.beaten = True
                    t = time.time()
                    s.p.send_signal(signal.SIGTERM)
                    try:
                        s.p.wait(15)
                        gone.append(time.time() - t)
                    except subprocess.TimeoutExpired:
                        pass
                left = c.run(a.clients, 1.5 * a.slow, term)
                check("stopped: every request ended, and the server in time", not left and not c.wrong and gone and s.p.returncode == 0,
                      "%d wait, %s, %s s, exit %s" % (left, c.wrong[:1], gone, s.p.returncode))
                off = compare(c, one, 100)
                check("stopped: the answers before it", not off, str(off[:1])[:1500] if off else "%d" % len(c.answers))
        finally:
            for s in srv + [one]:
                s.stop()
                if a.log or bad:
                    print("== %s\n%s" % (s.log, "\n".join(x for x in open(s.log, errors="replace").read().split("\n") if "level=ERROR" in x or a.log)[-3000:]))
    print("slots_server_test: %s" % ("FAILED: " + "; ".join(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
