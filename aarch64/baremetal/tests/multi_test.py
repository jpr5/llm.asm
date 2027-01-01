#!/usr/bin/env python3
"""
multi_test.py -- more than one request at a time on the bare-metal image
(python3 stdlib only; QEMU, as bm_test.py boots it).

With the real engine (--model-efi, --model; engine slots, batched decode):
  concurrent  the same requests one at a time, then all at once and staggered:
              every answer the bytes it had alone (id and created aside),
              streamed or not, chunk for chunk
  health      /healthz, /readyz and /v1/models during a long generation
  queue       slots + queue_size= requests at once: the rest get 503 queue_full
              with Retry-After, the others their answers
  gone        clients that leave while waiting or running; the rest unharmed,
              the slots free again
  long        answers that fill their buffers, four at once: text of 250 KB with the echo engine, streamed or not,
              and 1,200 tokens with 20 alternatives each with the real one (over 1 MB): each is the one it was alone
  memory      the largest of everything, again and again, by many at once: the machine's free memory
              after the second round is what it is after the sixth, and small requests are answered
  oneslot     (--model1) slots=1: one slot, requests
              in turn, each its own answer, health answered meanwhile
  kept        what a slot keeps of its last prompt: a chat, two chats in turns in two slots or a chat and other owners in the
              only one, a second question about a long text; every answer the one of a prompt read whole (Cache-Control: no-cache); another prompt_cache_key, an open
              image, prompt_cache=key and a value that is none; each generated GGUF file of --kept, its context made longer
  others      (only by its name) what an answer, its counts and its times say about another client's text (tests/security/others_text.py), on the model of --others
  left        what a request leaves behind: after one with a mark in it, answered, refused, broken off or cut short in every way that
              there is, each kind of request of somebody else, broken ones too, gets the bytes that it gets from an image that has
              just started, and no mark is in them or on the console
With the echo engine (--efi):
  routes      a client of each route at once that stands still: it sends half of its head, or
              half of its body, or everything and reads nothing of the answer; every route
              answers everybody else at once meanwhile, and again when the slow ones are given up.
              Each address in http.asm and http.s has its request here
  steps       an answer of 1.5 MB is ready while another request's steps take a second each: the client that reads it at once
              gets all of it, however many steps that is; one that doesn't read is given up all the same, and the console
              says why
  limit       the largest answer: 4 MiB, and 64 bytes a token where the context is longer than 65,536 (bm.inc OUT_SIZE, SIZE_OF; the echo
              engine's 262,144: 16 MiB).  With 20 alternatives for each token one of just under it comes whole, the next longer one that
              isn't streamed ends with answer_too_large, and as a stream it has no such limit; four at once are what
              each is alone, a small answer behind a refused one, and behind a client that left, has nothing of it, and the memory is as free as before
  slow        a client that does not read keeps nobody waiting and is reset
              after 10 s of a full send buffer; one that reads slowly gets
              all of it; /healthz meanwhile
"""

import argparse
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bm_test                                  # noqa: E402
from bm_test import U, post                     # noqa: E402
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts"))
import fuzz_gguf                                # noqa: E402

FAILS = 0


def check(name, ok, info=""):
    global FAILS
    print("%s %s %s" % ("ok  " if ok else "FAIL", name, info), flush=True)
    FAILS += 0 if ok else 1


def strict(status, hdrs, data, stream):
    """An answer with only what differs between two runs of one request taken out
    (id, created): the rest must be the same bytes, every chunk of a stream."""
    if status != 200:
        return (status, data)
    if not stream:
        j = json.loads(data)
        j.pop("id", None)
        j.pop("created", None)
        return (status, hdrs.get("content-type"), json.dumps(j, sort_keys=True))
    evs = []
    for ev in data.decode("utf-8").split("\n\n"):
        if not ev:
            continue
        if ev == "data: [DONE]":
            evs.append(ev)
            continue
        j = json.loads(ev[6:])
        j.pop("id", None)
        j.pop("created", None)
        evs.append(json.dumps(j, sort_keys=True))
    return (status, hdrs.get("content-type"), tuple(evs))


def ask(port, body, timeout=None):
    st, h, d = post(port, "/v1/chat/completions", body, timeout=timeout)
    return strict(st, h, d, isinstance(body, dict) and body.get("stream", False))


def requests_set(n_long):
    """Requests that differ in prompt, length, sampling, thinking and streaming."""
    return [
        {"messages": [U("hello world")], "max_tokens": n_long},
        {"messages": [U("The quick brown fox")], "max_tokens": n_long // 2 + 3, "stream": True},
        {"messages": [U("pick something")], "max_tokens": n_long, "temperature": 0.8, "seed": 7},
        {"messages": [U("count to ten")], "max_tokens": n_long // 3 + 2, "stream": True,
         "stream_options": {"include_usage": True}},
        {"messages": [{"role": "system", "content": "You are terse."}, U("first question"),
                      {"role": "assistant", "content": "first answer"}, U("second question")],
         "max_tokens": n_long},
        {"messages": [U("think about it")], "max_tokens": n_long // 2 + 1, "think": True, "stream": True},
        {"messages": [U("Erkläre die Sonne — привет")],
         "max_tokens": n_long, "temperature": 1.0, "top_p": 0.9, "seed": 99},
        {"messages": [U("go on")], "max_tokens": n_long + 5, "stream": True, "temperature": 0.7, "seed": 3},
    ]


def all_at_once(port, bodies, stagger=0.03, timeout=None):
    """All requests in flight together. Started 30 ms apart: QEMU's user network
    listens for the forwarded port with a backlog of one, and a Mac resets the
    connections beyond it (Linux makes most repeat the SYN, and resets some); every request still
    runs for far longer than that."""
    res = [None] * len(bodies)

    def one(i):
        try:
            res[i] = ask(port, bodies[i], timeout)
        except Exception as e:
            res[i] = "no answer: " + repr(e)
    ts = []
    for i in range(len(bodies)):
        t = threading.Thread(target=one, args=(i,))
        t.start()
        ts.append(t)
        if stagger:
            time.sleep(stagger)
    for t in ts:
        t.join()
    return res


def stream_times(port, bodies):
    """Streams in flight together -> per stream (time of its first token, time of
    its end), from when the first was sent."""
    out = [None] * len(bodies)
    t0 = time.time()

    def one(i):
        s = raw_request(port, bodies[i])
        buf, first = b"", None
        while True:
            d = s.recv(65536)
            if not d:
                break
            buf += d
            if first is None and b'"delta":{"content":"' in buf.split(b'"role":"assistant"', 1)[-1]:
                first = time.time() - t0
        s.close()
        out[i] = (first, time.time() - t0, buf.endswith(b"data: [DONE]\n\n"))
    ts = []
    for i in range(len(bodies)):
        t = threading.Thread(target=one, args=(i,))
        t.start()
        ts.append(t)
        time.sleep(0.03)
    for t in ts:
        t.join()
    return out


def boot_model(args, model, extra=""):
    port = bm_test.free_port()
    cfg = "mode=server\nmodel_path=model.bin\nthreads=%d\nport=8080\nmodel_name=qwen3\n%s" % (args.smp, extra)
    a = argparse.Namespace(**vars(args))
    a.efi = args.model_efi
    m = bm_test.Machine(a, cfg, args.smp, model, net_port=port)
    s = m.wait_for(b"http: listening")
    line = [ln for ln in s.split(b"\n") if ln.startswith(b"engine:") or ln.startswith(b"http: slots")]
    print(" | ".join(ln.decode("latin1").strip() for ln in line), flush=True)
    return m, port, s


def slots_of(serial):
    """The slots the engine has: "http: slots N, queue M"."""
    for ln in serial.split(b"\n"):
        if ln.startswith(b"http: slots "):
            return int(ln.split()[2].rstrip(b","))
    return None


def case_concurrent(args, m, port):
    bodies = requests_set(args.n)
    t0 = time.time()
    ref = [ask(port, b) for b in bodies]
    t_serial = time.time() - t0
    check("references, one at a time", all(r[0] == 200 for r in ref), "(%.1f s)" % t_serial)
    t0 = time.time()
    got = all_at_once(port, bodies)
    t_conc = time.time() - t0
    bad = [i for i in range(len(bodies)) if got[i] != ref[i]]
    check("%d requests at once: each the bytes it had alone" % len(bodies), not bad,
          "(%.1f s; serial %.1f s)" % (t_conc, t_serial) if not bad else "differ: %s %s" % (bad, got[bad[0]]))
    got = all_at_once(port, bodies, stagger=args.stagger)
    bad = [i for i in range(len(bodies)) if got[i] != ref[i]]
    check("the same, started %.2f s apart (joining running batches)" % args.stagger, not bad,
          "" if not bad else "differ: %s" % bad)
    # every request twice at once: two slots run the same request side by side
    got = all_at_once(port, bodies[:4] + bodies[:4])
    bad = [i for i in range(8) if got[i] != ref[i % 4]]
    check("the same requests twice, side by side", not bad, "" if not bad else "differ: %s" % bad)
    # as many streams as slots: served together, so each one's first token
    # comes before any one's end (one at a time, the second would start after
    # the first had ended)
    tm = stream_times(port, [{"messages": [U("go on %d" % i)], "max_tokens": args.n * 3, "stream": True}
                             for i in range(4)])
    ok = all(t[0] is not None and t[2] for t in tm) and max(t[0] for t in tm) < min(t[1] for t in tm)
    check("4 streams together: every first token before any end", ok,
          "(%s)" % ", ".join("%.2f-%.2f" % (t[0] or -1, t[1]) for t in tm))


def case_health(args, m, port):
    long_body = {"messages": [U("go on")], "max_tokens": args.n_health}
    ref = ask(port, long_body)
    out = {}

    def run():
        t0 = time.time()
        out["got"] = ask(port, long_body)
        out["secs"] = time.time() - t0
    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.3)
    lat, sts, during = [], [], 0
    while t.is_alive():
        for path in ("/healthz", "/readyz", "/v1/models"):
            t0 = time.time()
            st = post(port, path, None, method="GET", timeout=30)[0]
            lat.append(time.time() - t0)
            sts.append(st)
        during += 1
        time.sleep(0.05)
    t.join()
    worst = max(lat) if lat else -1
    check("health and models answered during a %.1f s generation" % out.get("secs", -1),
          during >= 2 and all(s == 200 for s in sts) and worst < args.health_max,
          "(%d rounds, slowest %.3f s)" % (during, worst))
    check("the long answer unchanged by them", out.get("got") == ref)


def case_queue(args, m, port, slots, queue):
    n = slots + queue + 3
    body = json.dumps({"messages": [U("go on")], "max_tokens": args.n_queue}).encode()
    req = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
           b"Content-Length: %d\r\n\r\n" % len(body)) + body
    # connected first: with HTTPS (x86/baremetal/tests/tls_test.py) a connection takes the
    # server a few rounds, in which the first answers could end
    socks = [socket.create_connection(("127.0.0.1", port), timeout=600) for _ in range(n)]
    for s in socks:
        s.sendall(req)
        time.sleep(0.05)                        # in this order

    def read_all(s):
        buf = b""
        while True:
            d = s.recv(65536)
            if not d:
                return buf
            buf += d
    answers = []
    for s in socks:
        answers.append(read_all(s))
        s.close()
    heads = [a.partition(b"\r\n\r\n")[0] for a in answers]
    ok200 = [h.startswith(b"HTTP/1.1 200") for h in heads]
    busy = [h.startswith(b"HTTP/1.1 503") for h in heads]
    first_ok = all(ok200[:slots + queue])
    rest_busy = all(busy[slots + queue:])
    body503 = answers[-1].partition(b"\r\n\r\n")[2]
    try:
        e = json.loads(body503)["error"]
        e_ok = (e["code"], e["type"], e["param"], e["message"]) == (
            "queue_full", "server_error", None, "too many requests waiting; retry later")
    except Exception:
        e_ok = False
    check("%d at once with slots=%d queue_size=%d: the first %d answered, %d refused" %
          (n, slots, queue, slots + queue, n - slots - queue), first_ok and rest_busy,
          "" if first_ok and rest_busy else str([h.split(b"\r\n")[0] for h in heads]))
    check("503 body and Retry-After as server/", e_ok and b"\r\nRetry-After: 1\r\n" in heads[-1],
          "" if e_ok else body503[:200])
    one = json.loads(answers[0].partition(b"\r\n\r\n")[2])
    same = all(json.loads(a.partition(b"\r\n\r\n")[2])["choices"] == one["choices"]
               for a, ok in zip(answers, ok200) if ok)
    check("the answered ones all the same answer", same)


def case_gone(args, m, port, slots):
    body = json.dumps({"messages": [U("go on")], "max_tokens": args.n_queue}).encode()
    req = (b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body)) + body
    ref = ask(port, {"messages": [U("hello world")], "max_tokens": args.n})
    socks = [socket.create_connection(("127.0.0.1", port), timeout=600) for _ in range(slots + 2)]
    for s in socks:                             # slots running, two waiting
        s.sendall(req)
        time.sleep(0.05)
    time.sleep(0.5)
    socks[0].close()                            # one running, one waiting: gone
    socks[-1].close()
    rest = []
    for s in socks[1:-1]:
        buf = b""
        while True:
            d = s.recv(65536)
            if not d:
                break
            buf += d
        s.close()
        rest.append(buf.startswith(b"HTTP/1.1 200"))
    check("clients gone while running and while waiting: the others answered", all(rest), str(rest))
    got = all_at_once(port, [{"messages": [U("hello world")], "max_tokens": args.n}] * slots)
    check("every slot free again afterwards", all(g == ref for g in got))
    s = m.serial()
    check("the gone ones logged as 499", s.count(b"http: 499 POST /v1/chat/completions") >= 2)


def long_echo(args):
    port = bm_test.free_port()
    m = bm_test.Machine(args, "mode=server\nport=8080\nmodel_path=LLM.CFG\n", args.smp, None, net_port=port)
    try:
        m.wait_for(b"http: listening")
        bodies = [{"messages": [U("".join("%s%06d word, " % (c, i) for i in range(18000)))], "max_tokens": 32768, "stream": c in "bd"} for c in "abcd"]
        alone = [ask(port, b) for b in bodies]
        check("four long answers are there alone", all(a[0] == 200 for a in alone), str([(a[0], len(str(a))) for a in alone]))
        for n in range(2):
            both = all_at_once(port, bodies)
            check("four long answers at once are what each was alone, %d" % n, both == alone, unlike(both, alone))
        check("no fault", b"*** " not in m.serial())
    finally:
        m.close()


def case_limit(args):
    port = bm_test.free_port()
    m = bm_test.Machine(args, "mode=server\nport=8080\nmodel_path=LLM.CFG\n", args.smp, None, net_port=port)
    text = "".join("w%05d of a text" % i for i in range(20000))         # (16 bytes each, a token of the echo engine)
    body = lambda n, **kw: dict({"messages": [U(text[:16 * n])], "max_tokens": 32768, "logprobs": True, "top_logprobs": 20}, **kw)
    small = {"messages": [U("small")], "max_tokens": 9, "logprobs": True, "top_logprobs": 2}
    free = lambda: json.loads(post(port, "/v1/internal/boot", None, method="GET")[2])["memory_bytes"]["free"]

    def whole(n):
        """an answer of n tokens that isn't streamed -> its bytes, or None: refused, and with no part of it"""
        st, _, d = post(port, "/v1/chat/completions", body(n), timeout=600)
        if st != 200:
            e = json.loads(d)
            assert (st, e["error"]["code"], "choices" in e, len(d) < 1000) == (400, "answer_too_large", False, True), (st, d[:300])
            return None
        c = json.loads(d)["choices"][0]
        said = c["logprobs"]["content"]
        assert c["message"]["content"] == "".join(t["token"] for t in said) == text[:16 * n].upper() and all(len(t["top_logprobs"]) == 20 for t in said), "another answer of %d tokens" % n
        return len(d)

    try:
        m.wait_for(b"http: listening")
        whole(3)
        lo, hi, before = 1, 8192, free()
        check("an answer of 8,192 tokens with 20 alternatives each isn't written whole", whole(hi) is None)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if whole(mid) else (lo, mid)
        size = whole(lo)
        check("the longest that is has %d tokens and %d bytes: under 16 MiB, by less than one" % (lo, size or 0), size and 15 << 20 < size < 16 << 20)
        alone = ask(port, small)
        check("a small answer behind a refused one", whole(hi) is None and ask(port, small) == alone)
        bodies = [body(lo), body(hi), body(hi, stream=True), body(2 * hi, stream=True)]
        want = [ask(port, b, timeout=600) for b in bodies]
        check("as a stream the next one comes, and one of twice as many tokens", [a[0] for a in want] == [200, 400, 200, 200], str([a[0] for a in want]))
        for n in range(3):
            both = all_at_once(port, bodies, timeout=900)
            check("four of them at once are what each was alone, %d" % n, both == want, unlike(both, want))
        check("small answers in every slot after them", all_at_once(port, [small] * 4) == [alone] * 4)
        # log-probabilities wait at the buffer's end until their answer is written; a client that has left never gets there, so the
        # next one in its slot must not find them: they are the other one's text
        # (when the four are in the middle hangs on how fast this machine is: so at three times, by how long one alone takes)
        gone, most, bad = lambda: m.serial().count(b"http: 499 POST /v1/chat/completions"), 0, ""
        t = time.time()
        whole(hi)
        t = time.time() - t
        for part in (0.6, 1.2, 2.4):
            was, left = gone(), [raw_request(port, body(hi)) for _ in range(4)]
            time.sleep(part * t)
            for s in left:
                s.close()
            end = time.time() + 20 + 4 * t
            while gone() < was + 4 and time.time() < end:
                time.sleep(0.2)
            most = max(most, gone() - was)
            behind = all_at_once(port, [small] * 4)
            bad = bad or unlike(behind, [alone] * 4)
        check("four clients left in the middle of their answers", most == 4, "%d at most, an answer alone takes %.1f s" % (most, t))
        check("small answers behind those who left", not bad, bad)
        check("as much memory is free as before", free() == before, "%d, %d" % (before, free()))
        check("no fault", b"*** " not in m.serial())
    except AssertionError as e:
        check("the answers at the limit", False, str(e))
    finally:
        m.close()


def unlike(got, want):
    """Where an answer is another than the one it was alone, for the test's line."""
    out = []
    for i, (g, w) in enumerate(zip(got, want)):
        if g != w:
            if isinstance(g, str):      # (a broken connection or a time limit: nothing came that could be wrong)
                out.append("%d: %s" % (i, g))
                continue
            a, b = str(g), str(w)
            k = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            out.append("%d: %d and %d bytes, from %d on %r, alone %r" % (i, len(a), len(b), k, a[max(0, k - 60):k + 60], b[max(0, k - 60):k + 60]))
    return "".join("\n     " + o for o in out)


def case_long(args, m, port):
    bodies = [{"messages": [U(t)], "max_tokens": 1200, "temperature": 0, "logprobs": True, "top_logprobs": 20, "stream": i % 2 == 1} for i, t in
              enumerate(("first of them", "the second", "a third one", "and number four"))]
    alone = [ask(port, b, timeout=600) for b in bodies]
    check("four answers with their alternatives are there alone", all(a[0] == 200 for a in alone), str([(a[0], len(str(a))) for a in alone]))
    both = all_at_once(port, bodies, timeout=900)
    resets = [] if both == alone else re.findall(rb"tcp: reset sent.*", m.serial())
    check("four of them at once are what each was alone", both == alone, unlike(both, alone) + "".join("\n     " + r.decode("latin1").strip() for r in resets))


def largest():
    """The largest of everything that a request may have, and a little more than that."""
    obj = {"type": "object", "properties": {"p%d" % i: {"type": "string", "description": "d" * 200, "enum": ["v%d" % j for j in range(20)]} for i in range(60)}, "additionalProperties": False}
    tool = [{"type": "function", "function": {"name": "f%d" % i, "description": "x" * 1000, "parameters": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}}}} for i in range(128)]
    chat = lambda **kw: ("/v1/chat/completions", dict({"messages": [U("hello")], "max_tokens": 4}, **kw))
    return [chat(messages=[U("a word " * 140000)]), chat(messages=[U("\\u00e9" * 100000)]), chat(messages=[U("x")] * 3001), chat(tools=tool), chat(tools=tool, tool_choice="required", stream=True),
            chat(response_format={"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": obj}}), chat(response_format={"type": "json_object"}),
            chat(logit_bias={str(i): 1 for i in range(1024)}), chat(logit_bias={str(i): 1 for i in range(1100)}), chat(stop=["s" * 256] * 4), chat(stop=["s" * 5000] * 9),
            chat(logprobs=True, top_logprobs=20, max_tokens=150), chat(max_tokens=300, stream=True), chat(user="u" * 60000), chat(metadata={"k": "v" * 200000}),
            ("/v1/embeddings", {"input": ["some words"] * 2048}), ("/v1/rerank", {"query": "q" * 50000, "documents": ["d" * 400] * 1000}),
            ("/v1/decide", {"messages": [U("which?")], "options": ["option %d" % i for i in range(300)]}), ("/v1/chat/completions", "[" * 200000), ("/v1/chat/completions", '{"a":' * 100000)]


def case_memory(args, m, port):
    def free():
        return json.loads(post(port, "/v1/internal/boot", None, method="GET")[2])["memory_bytes"]

    def one(path, body):
        try:
            return post(port, path, body, timeout=600)[0]
        except (OSError, http.client.HTTPException) as e:
            return repr(e)[:60]
    # what a slot gets once, at its first request with a schema, comes first: one in each of them at the same time
    all_at_once(port, [{"messages": [U("go %d" % i)], "max_tokens": 200, "response_format": {"type": "json_object"}} for i in range(8)], timeout=600)
    said, was = {}, []
    for n in range(6):
        ts = []
        for i, (path, body) in enumerate(largest()):
            t = threading.Thread(target=lambda i=i, path=path, body=body: said.setdefault(i, set()).add(one(path, body)))
            t.start()
            ts.append(t)
            time.sleep(0.03)
            if len(ts) == 10:
                for t in ts:
                    t.join()
                ts = []
        for t in ts:
            t.join()
        was.append(free())
    check("the free memory after the second round and after the sixth is the same", was[1] == was[-1], str([w["free"] for w in was]))
    check("each of them has an answer", all(isinstance(s, int) for v in said.values() for s in v), str({k: sorted(map(str, v)) for k, v in said.items()}))
    check("a small one after them is answered", ask(port, {"messages": [U("hello")], "max_tokens": 4})[0] == 200)


def case_oneslot(args):
    m, port, s = boot_model(args, args.model1, "slots=1\n")
    try:
        check("slots=1 is one slot", slots_of(s) == 1, "(slots %s)" % slots_of(s))
        bodies = requests_set(args.n)[:4]
        ref = [ask(port, b) for b in bodies]
        got = all_at_once(port, bodies)
        check("4 requests at once, in turn: each its own answer", got == ref)
        tm = stream_times(port, [{"messages": [U("go on %d" % i)], "max_tokens": args.n, "stream": True}
                                 for i in range(2)])
        ok = all(t[0] is not None and t[2] for t in tm) and tm[1][0] > tm[0][1] - 0.05
        check("2 streams: the second starts when the first has ended", ok,
              "(%s)" % ", ".join("%.2f-%.2f" % (t[0] or -1, t[1]) for t in tm))
        case_health(args, m, port)
        check("no fault", b"*** " not in m.serial())
    finally:
        m.close()


def case_others(args, model):
    """what an answer, its counts and its times say about another client's text; as one client they have to move"""
    with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
        g = fuzz_gguf.Gguf(model)
        fuzz_gguf.apply(g, [["num", g.arch + ".context_length", 4096]], f.name)
        m, port, _ = boot_model(args, f.name, "slots=2\n")
        try:
            for more in ([], ["--share"]):
                r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../tests/security/others_text.py"), "--at", str(port)] + more)
                check("an answer says nothing about another client's text" if not more else "and as one client it does", r.returncode == 0)
            check("no fault", b"*** " not in m.serial())
        finally:
            m.close()


def case_kept(args, model):
    auth = {"Authorization": "Bearer secret"}
    text = lambda w, n: " ".join("%s %d" % (w, i) for i in range(n))    # (more than two characters a token)

    def say(port, msgs, headers=auth, **more):
        """(the answer, the tokens that were kept or None, the prompt's), once it is that of the prompt read whole"""
        b = dict(more, messages=msgs, max_tokens=8)
        st, _, d = post(port, "/v1/chat/completions", b, headers)
        s2, _, d2 = post(port, "/v1/chat/completions", b, dict(headers, **{"Cache-Control": "max-age=0, No-Cache"}))
        if st != 200 or s2 != 200:
            check("status 200", False, (st, d, s2, d2))
            return "", None, 0
        j, j2 = json.loads(d), json.loads(d2)
        if j["choices"] != j2["choices"] or "prompt_tokens_details" in j2["usage"]:
            check("the answer of the prompt read whole", False, (j, j2))
        return j["choices"][0]["message"]["content"], j["usage"].get("prompt_tokens_details", {}).get("cached_tokens"), j["usage"]["prompt_tokens"]

    def chat(port, msgs, turns, **more):
        out = []
        for turn in range(turns):
            msgs.append(U(text("turn %d" % turn, 12)))
            t, k, n = say(port, msgs, **more)
            out.append((k, n))
            msgs.append({"role": "assistant", "content": t})
        return out
    # what is asked again without the cache takes a slot too, so four slots for two chats
    m, port, s = boot_model(args, model, "slots=4\napi_key=secret\n" + args.kept_cfg)
    try:
        one = slots_of(s) == 1
        check("the console says for whom", b"kept prompts: client (the default)" in s)
        good = lambda r: r[0][0] == 0 and all(k and k % 128 == 0 and n - k < 400 for k, n in r[1:])
        a = [{"role": "system", "content": text("rule", 60)}]
        first = chat(port, a, 3)
        # (with one slot the prompt that is read whole leaves nothing of the one before)
        check("a chat goes on from its last message", one or good(first), first)
        if not one:
            b = [{"role": "system", "content": text("law", 60)}]
            r = [[], []]
            for turn in range(3):
                r[0] += chat(port, a, 1)
                r[1] += chat(port, b, 1)
            check("two chats in turns: each from its own", all(k for k, _ in r[0]) and good(r[1]), r)
        else:                       # first what goes on from the last prompt, then the same prompts whole
            def ask(msgs, **more):
                h = dict(auth, **{"Cache-Control": "no-cache"}) if more.pop("whole", False) else auth
                j = json.loads(post(port, "/v1/chat/completions", dict(more, messages=msgs, max_tokens=16), h)[2])
                return j["choices"], (j["usage"].get("prompt_tokens_details", {}).get("cached_tokens"), j["usage"]["prompt_tokens"])
            c, asked = [{"role": "system", "content": text("law", 60)}], []
            for turn in range(4):
                c.append(U(text("go %d" % turn, 12)))
                asked.append((list(c),) + ask(c))
                c.append({"role": "assistant", "content": asked[-1][1][0]["message"]["content"]})
            r = [x[2] for x in asked]
            check("a chat in the only slot goes on from its last message", good(r), r)
            check("its answers are those of the prompts read whole", all(ask(x[0], whole=True)[0] == x[1] for x in asked))
            k = [ask(c[:-1], prompt_cache_key=x)[1][0] for x in ("one", "one", "two", "one")]
            check("another owner takes everything with it", k[1] > 0 and k[0] == k[2] == k[3] == 0, k)
        doc = text("page", 200)
        say(port, [U(doc + " what is it?")])
        k = [json.loads(post(port, "/v1/chat/completions", {"messages": [U(doc + q)], "max_tokens": 4}, auth)[2])["usage"]["prompt_tokens_details"]["cached_tokens"]
             for q in (" who?", " and where was that?")]
        check("a second question about a long text", k[1] > 0 and k[1] % 128 == 0, k)
        q = [U(doc + " who?")]
        k = [say(port, q, prompt_cache_key="one")[1], say(port, q, prompt_cache_key="two")[1]]
        check("another prompt_cache_key: nothing is there", k == [0, 0], k)
        # a short chat: nothing without a key (its beginning is shorter than 128 tokens), and from the second message on with one
        r = {}
        for key in (None, "a chat's own"):
            c, asked, more = [U("Hi %s" % ("k" if key else "t"))], [], dict(prompt_cache_key=key) if key else {}
            for turn in range(4):
                j = json.loads(post(port, "/v1/chat/completions", dict(more, messages=c, max_tokens=6), auth)[2])
                asked.append((list(c), j["choices"], j["usage"]["prompt_tokens_details"]["cached_tokens"], j["usage"]["prompt_tokens"]))
                c += [{"role": "assistant", "content": j["choices"][0]["message"]["content"]}, U("and %d?" % turn)]
            r[key] = [x[2:] for x in asked]
            whole = [json.loads(post(port, "/v1/chat/completions", dict(more, messages=x[0], max_tokens=6), dict(auth, **{"Cache-Control": "no-cache"}))[2])["choices"] for x in asked]
            check("a short chat%s: its answers are those of the prompts read whole" % (" with a key" if key else ""), whole == [x[1] for x in asked])
        check("a short chat gains from the second message on with a key", all(k > 0 for k, _ in r["a chat's own"][1:]), r)
        check("and without one only from 128 tokens on", all(k == n // 128 * 128 or k % 128 == 0 and k < n for k, n in r[None]), r[None])
        st, _, d = post(port, "/v1/chat/completions", {"messages": q, "prompt_cache_key": "k" * 513}, auth)
        check("a key of 513 bytes is refused", st == 400 and json.loads(d)["error"]["param"] == "prompt_cache_key", (st, d))
        check("no fault", b"*** " not in m.serial())
    finally:
        m.close()
    m, port, s = boot_model(args, model, "slots=4\nprompt_cache=key\n" + args.kept_cfg)
    try:
        ask1 = lambda **more: json.loads(post(port, "/v1/chat/completions", dict(more, messages=q, max_tokens=4))[2])["usage"].get("prompt_tokens_details")
        k = [ask1(), ask1(), ask1(prompt_cache_key="short"), ask1(prompt_cache_key="short"), ask1(prompt_cache_key="k" * 32), ask1(prompt_cache_key="k" * 32)]
        check("prompt_cache=key without a token: only with a key that nobody guesses", k[:4] == [None] * 4 and k[4]["cached_tokens"] == 0 and k[5]["cached_tokens"] > 0, k)
    finally:
        m.close()
    a = argparse.Namespace(**vars(args))
    a.efi = args.model_efi
    m = bm_test.Machine(a, "mode=server\nmodel_path=model.bin\nprompt_cache=of\n", args.smp, model, net_port=bm_test.free_port())
    try:
        m.wait_for(b"token, key or off")
        check("prompt_cache=of: a line, and nothing is served", b"http: listening" not in m.serial())
    finally:
        m.close()


MARK = "Zq7Mark9Xw"


def raw(port, data, ends="read", pause=0.0):
    """bytes as they are, on a connection of their own -> all that comes back.  ends: "read" to the end of the answer, "gone": close at once,
    N: close after N bytes of it"""
    s = socket.create_connection(("127.0.0.1", port), 120)       # (tls_test.py puts TLS on what this gives)
    out = b""
    try:
        for i, part in enumerate(data if isinstance(data, list) else [data]):
            if i:
                time.sleep(pause)
            s.sendall(part)
        if ends == "gone":
            time.sleep(0.05)
            return out
        while ends == "read" or len(out) < ends:
            d = s.recv(65536)
            if not d:
                break
            out += d
    except OSError:
        pass                                        # (reset: what came until then)
    finally:
        s.close()
    return out


def http(path, body, method="POST", length=None, more=""):
    b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
    return ("%s %s HTTP/1.1\r\nHost: x\r\nConnection: close\r\n%sContent-Length: %d\r\n\r\n" % (method, path, more, len(b) if length is None else length)).encode() + b


def leavers(n):
    """requests with MARK in all that they say -> [(name, bytes, how it ends)]"""
    chat, big = "/v1/chat/completions", (MARK + " ") * (min(n, 8) + 4)      # (twice in a request: short enough for the small model's context of 512)
    say = {"messages": [{"role": "system", "content": big}, U(big + "hello")], "max_tokens": n}
    tool = [{"type": "function", "function": {"name": MARK, "description": MARK, "parameters": {"type": "object", "properties": {MARK: {"enum": [MARK]}}}}}]
    whole = http(chat, say)
    at = whole.index(b"\r\n\r\n") + 4
    return [
        ("answered", whole, "read"),
        ("answered in a stream", http(chat, dict(say, stream=True, logprobs=True, top_logprobs=5)), "read"),
        ("a stream that its client leaves", http(chat, dict(say, stream=True, max_tokens=n * 20)), 600),
        ("a client that leaves before the answer", http(chat, dict(say, max_tokens=n * 20)), "gone"),
        ("a schema", http(chat, dict(say, response_format={"type": "json_schema", "json_schema": {"name": MARK, "schema": {"type": "object", "properties": {MARK: {"const": MARK}}, "required": [MARK]}}})), "read"),
        ("a schema, left", http(chat, dict(say, stream=True, response_format={"type": "json_schema", "json_schema": {"name": MARK, "schema": {"enum": [big]}}})), 400),
        ("functions", http(chat, {"messages": [U(MARK)], "max_tokens": n, "tools": tool, "tool_choice": "required"}), "read"),
        ("a bias, a seed and stop words", http(chat, dict(say, logit_bias={"300": 100, "301": -100}, temperature=1.5, seed=77, stop=[MARK, "a"], top_p=0.3)), "read"),
        ("a key", http(chat, dict(say, prompt_cache_key=MARK * 4, user=MARK)), "read"),
        ("a field that nobody knows", http(chat, dict(say, **{MARK: MARK})), "read"),
        ("a wrong value", http(chat, dict(say, temperature=MARK)), "read"),
        ("another model", http(chat, dict(say, model=MARK)), "read"),
        ("no JSON", http(chat, whole[at:-9]), "read"),
        ("a body that stops half way", whole[:at + 60 + len(big)], "gone"),
        ("headers that stop half way", b"POST /%s HTTP/1.1\r\nAuthorization: Bearer %s\r\nX-%s: " % ((MARK.encode(),) * 3) + big.encode(), "gone"),
        ("headers that are too long", b"GET /healthz HTTP/1.1\r\nHost: a\r\nX-A: " + MARK.encode() * 2000 + b"\r\n\r\n", "read"),
        ("another address", http("/" + MARK, b"", "GET", more="Authorization: Bearer %s\r\n" % MARK), "read"),
        ("a decision", http("/v1/decide", {"messages": [U(big)], "questions": [{"id": MARK, "prompt": big, "options": [MARK, "b"]}]}), "read"),
    ]


def followers(n):
    """requests of somebody else, right and broken ones, that would show the end of a longer one before them -> [(name, bytes)]"""
    chat = "/v1/chat/completions"
    say = {"messages": [U("hello world")], "max_tokens": n}
    b = json.dumps(say).encode()
    cut = [("a body cut at byte %d" % k, http(chat, b[:k])) for k in (1, 14, 32, 45, len(b) - 1)]
    return [("a question", http(chat, say)), ("a stream with its likeliest tokens", http(chat, dict(say, stream=True, logprobs=True, top_logprobs=5, stream_options={"include_usage": True}))),
            ("drawn", http(chat, dict(say, temperature=1.0, seed=5))), ("a schema", http(chat, dict(say, response_format={"type": "json_object"}))),
            ("an empty text", http(chat, {"messages": [U("")], "max_tokens": n})), ("no body", http(chat, b"")), ("no messages", http(chat, {})),
            ("a wrong type", http(chat, {"messages": 5})), ("a decision", http("/v1/decide", {"messages": [U("x")], "questions": [{"id": "d", "options": ["a", "b"]}]})),
            ("an address that isn't there", http("/v1/x", b"", "GET")), ("a method that isn't there", http(chat, b"", "PUT")), ("a line that is no request", b"\r\n\r\n"),
            ("health", http("/healthz", b"", "GET")), ("models", http("/v1/models", b"", "GET"))] + cut


def told(data):
    """an answer without what differs from one time to the next: ids, times, how many tokens were kept"""
    head, _, body = data.partition(b"\r\n\r\n")
    head = [x for x in head.split(b"\r\n") if not x.lower().startswith((b"date:", b"x-request-id:", b"content-length:"))]
    if b"transfer-encoding: chunked" in [x.lower() for x in head]:          # (where the pieces are cut isn't the answer's)
        out, rest = [], body
        while b"\r\n" in rest:
            size, _, rest = rest.partition(b"\r\n")
            k = int(size, 16)
            out.append(rest[:k])
            rest = rest[k + 2:]
        body = b"".join(out) + rest
    body = re.sub(rb'"(?:(?:id|created|cached_tokens)":(?:"[^"]*"|\d+)|ms":[0-9.e+-]+|timing":\{[^{}]*\}),?', b"", body)
    return b"\r\n".join(head) + b"\r\n\r\n" + re.sub(rb",+([}\]])", rb"\1", body)


def case_left(args, m, port, long_headers="431"):
    """m: has serial(), what the console or the log says; it has answered nothing yet"""
    ask_ = followers(args.n)
    want = {name: told(raw(port, b)) for name, b in ask_}
    again = {name: told(raw(port, b)) for name, b in ask_}
    odd = [name for name in want if want[name] != again[name]]
    check("%d kinds of request, each twice: the same bytes" % len(ask_), not odd, "" if not odd else "%s\n  %r\n  %r" % (odd, want[odd[0]][-300:], again[odd[0]][-300:]))
    right = ("a question", "a stream with its likeliest tokens", "drawn", "a schema", "a decision", "health", "models")
    odd = [(k, w[:12], w[-200:]) for k, w in want.items() if (w[9:12] == b"200") != (k in right) and k != "an empty text"]
    check("the right ones are answered, the others refused", not odd, str(odd) if odd else "")
    mark = [MARK.encode(), MARK.lower().encode()]
    for name, b, ends in leavers(args.n):
        got = raw(port, b, ends)
        bad = []
        for what, q in ask_:
            a = raw(port, q)
            if any(x in a for x in mark):
                bad.append("%s: the MARK is in the answer: %r" % (what, a[:400]))
            elif told(a) != want[what]:
                bad.append("%s: another answer: %r, not %r" % (what, told(a)[-300:], want[what][-300:]))
        code = got[9:12].decode("latin1")
        if code != {"a wrong value": "400", "another model": "404", "no JSON": "400", "headers that are too long": long_headers, "another address": "404"}.get(name, "200" if ends != "gone" else ""):
            bad.append("the one with the mark in it didn't end as it should: %r" % got[-400:])
        check("behind %s (%s)" % (name, code or "no answer"), not bad, "\n  ".join([""] + bad[:3]))
    # (the log has each request's method and path, docs/SECURITY.md: so the address that somebody asked for, and nothing else)
    path = re.compile(rb"http: 404 GET /%s|time=\S+ level=INFO msg=request method=GET path=/%s status=404 ms=\d+ bytes=\d+ remote=\S+ error=not_found" % (mark[0], mark[0]))
    seen = [ln[:200] for ln in m.serial().split(b"\n") if any(x in ln for x in mark) and not path.fullmatch(ln.strip())]
    check("no mark on the console", not seen, "%d lines: %r" % (len(seen), seen[:4]) if seen else "")


class Front:
    """the server in front of an engine on this machine, the containers' way: for the same questions"""

    def __init__(self, args, model):
        self.log = tempfile.NamedTemporaryFile()
        self.port = bm_test.free_port()
        self.p = subprocess.Popen([args.go_server, "--listen", "127.0.0.1:%d" % self.port, "--engine", args.linux, "--model", model, "--model-name", "qwen3", "--threads", str(args.smp),
                                   "-exact", "-no-api-key", "-slots", "4"], stdout=self.log, stderr=self.log)
        until = time.monotonic() + 60
        while time.monotonic() < until and self.p.poll() is None:
            try:
                if post(self.port, "/readyz", None, method="GET", timeout=2)[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.1)
        raise SystemExit("the server isn't ready: %r" % self.serial()[-600:])

    def serial(self):
        with open(self.log.name, "rb") as f:
            return f.read()

    def close(self):
        self.p.terminate()
        self.p.wait()


def raw_request(port, body, rcvbuf=None):
    s = socket.socket()
    if rcvbuf:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
    s.settimeout(120)
    s.connect(("127.0.0.1", port))
    b = json.dumps(body).encode()
    s.sendall((b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(b)) + b)
    return s


def given_up(port):
    st, _, data = post(port, "/v1/internal/boot", None, method="GET")
    return json.loads(data).get("nic", {}).get("tcp_given_up", 0)


def case_steps(args):
    """Echo engine: the time that the engine's own steps take isn't the client's."""
    port = bm_test.free_port()
    m = bm_test.Machine(args, "mode=server\nport=8080\nmodel_path=LLM.CFG\n", args.smp, None, net_port=port)
    try:
        m.wait_for(b"http: listening")
        big = {"messages": [U("<" * 250000)], "max_tokens": 32768}      # (6 bytes each in the answer)
        st, h, d = post(port, "/v1/chat/completions", big)
        check("1.5 MB are there alone", st == 200 and len(d) > 1400000, "(%d, %d bytes)" % (st, len(d)))
        ref = strict(st, h, d, False)
        stepper = threading.Thread(target=ask, args=(port, {"messages": [U("#step")], "max_tokens": 10}, 300))
        stepper.start()
        time.sleep(0.5)
        t0 = time.time()
        idle = raw_request(port, dict(big, stream=True), rcvbuf=4096)
        got = all_at_once(port, [big], timeout=300)
        check("a client that reads at once gets its answer, however long the engine's steps are", got == [ref], "(%.1f s)%s" % (time.time() - t0, unlike(got, [ref])))
        stepper.join()
        why = b", connection open, its client did not take the answer in time"
        while why not in m.serial() and time.time() - t0 < 120:
            time.sleep(1)
        s = m.serial()
        check("one that doesn't read is given up all the same, and the console says why", s.count(why) == 1,
              "(after %.0f s) %r" % (time.time() - t0, re.findall(rb"tcp: reset sent.*", s)))
        idle.close()
        check("no fault", b"*** " not in s)
    finally:
        m.close()


def case_slow(args):
    """Echo engine: a client that stops reading, a client that reads slowly."""
    port = bm_test.free_port()
    m = bm_test.Machine(args, "mode=server\nport=8080\nmodel_path=LLM.CFG\n", args.smp, None, net_port=port)
    try:
        m.wait_for(b"http: listening")
        text = "".join("%05d word, " % i for i in range(7000))      # 77 kB: a stream of 1 MB
        big = {"messages": [U(text)], "max_tokens": 32768, "stream": True}
        ref = ask(port, big)
        small = {"messages": [U("Hello, platform")], "max_tokens": 100}
        ref_small = ask(port, small)
        given0 = given_up(port)
        stalled = raw_request(port, big, rcvbuf=4096)
        time.sleep(1.0)
        t0 = time.time()
        got = ask(port, small, timeout=30)
        t_small = time.time() - t0
        h_ok = post(port, "/healthz", None, method="GET", timeout=10)[0] == 200
        check("a client that does not read keeps nobody waiting", got == ref_small and h_ok and t_small < 5,
              "(%.2f s)" % t_small)
        reader = raw_request(port, big, rcvbuf=4096)
        buf = b""
        while True:                                                 # 16 kB every 50 ms
            try:
                d = reader.recv(16384)
            except OSError as e:
                buf += b"<%r>" % e
                break
            if not d:
                break
            buf += d
            time.sleep(0.05)
        reader.close()
        head, _, body = buf.partition(b"\r\n\r\n")
        try:
            slow_ok = strict(200, {"content-type": "text/event-stream"}, body, True)[2] == ref[2]
        except Exception:
            slow_ok = False
        check("a client that reads slowly gets all of it", head.startswith(b"HTTP/1.1 200") and slow_ok,
              "(%d bytes)" % len(buf))
        time.sleep(max(0.0, 12.0 - (time.time() - t0)))
        stalled.settimeout(5)
        tail = b""
        reset = False
        try:
            while True:
                d = stalled.recv(65536)
                if not d:
                    break
                tail += d
        except ConnectionResetError:
            reset = True
        except OSError:
            reset = True
        stalled.close()
        # What reaches the client after the guest gives up depends on the host: QEMU user net
        # writes what it has acked into its own socket, and a Linux host's buffers can hold
        # the whole megabyte (macOS's cannot: there the client sees the reset). The guest's
        # own counter is the check; the bytes are reported.
        given = given_up(port) - given0
        check("the one that never read is given up after 10 s of a full send buffer", given >= 1,
              "(tcp_given_up +%d; client: %d bytes, %s)" % (given, len(tail),
              "reset" if reset else "complete" if tail.endswith(b"data: [DONE]\n\n") else "cut short"))
        check("no fault", b"*** " not in m.serial())
    finally:
        m.close()


CHAT = {"messages": [U("Hello, platform")], "max_tokens": 4}
EVERY = {   # route: its method and body.  None: not asked while others wait: it ends the machine
    "/healthz": ("GET", None), "/readyz": ("GET", None), "/v1/models": ("GET", None), "/v1/chat/completions": ("POST", CHAT),
    "/v1/embeddings": ("POST", {"input": "Hello"}), "/v1/rerank": ("POST", {"query": "Hello", "documents": ["a", "b"]}),
    "/v1/decide": ("POST", {"messages": [U("Yes or no?")], "options": ["yes", "no"]}), "/v1/internal/boot": ("GET", None),
    "/v1/internal/power": ("GET", None), "/v1/internal/power/event": ("GET", None), "/v1/attestation": ("GET", None),
    "/v1/internal/poweroff": None, "/v1/internal/reboot": None}
WAITS = ("/v1/internal/power/event",)       # (its answer comes with the event)


def routes_of(name):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..", name)) as f:
        return set(re.findall(r'^s_p_\w+:\s+(?:db|\.asciz)\s+"(/[^"]+)"', f.read(), re.M))


def standing(port, how, route):
    """A connection of a client that stands still."""
    method, body = EVERY[route] or ("POST", None)
    big = {"messages": [U("".join("%05d word, " % i for i in range(7000)))], "max_tokens": 32768, "stream": True} if route == "/v1/chat/completions" and how == "doesn't read" else body
    b = json.dumps(big).encode() if big else b"x" * 64 if how == "half of its body" else b""
    raw = ("%s %s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % (method, route, len(b))).encode() + b
    s = socket.socket()
    if how == "doesn't read":
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    s.settimeout(20)
    s.connect(("127.0.0.1", port))
    s.sendall(raw[:20] if how == "half of its head" else raw[:len(raw) - len(b) // 2] if how == "half of its body" else raw)
    return s


def others(port, slow, how):
    """Every route, asked by somebody else: what isn't answered within 5 s, or is refused because of the slow ones."""
    bad = []
    for route, ask_it in EVERY.items():
        if not ask_it:
            continue
        t0 = time.time()
        try:
            if route in WAITS:                  # (whether it takes the request: the connection stays open without a word)
                s = socket.create_connection(("127.0.0.1", port), 5)
                s.sendall(("GET %s HTTP/1.1\r\nHost: x\r\n\r\n" % route).encode())
                s.settimeout(1)
                try:
                    got = s.recv(200)
                    st = int(got.split()[1]) if got else 0
                except socket.timeout:
                    st = 200
                s.close()
            else:
                st = post(port, route, ask_it[1], method=ask_it[0], timeout=5)[0]
        except (OSError, http.client.HTTPException) as e:
            st = repr(e)
        if not isinstance(st, int) or st in (0, 429, 503) or time.time() - t0 > 5:
            bad.append("%s: %s after %.1f s beside a client of %s that stands still (%s)" % (route, st, time.time() - t0, slow, how))
    return bad


def case_routes(args):
    for name in ("x86/baremetal/platform/http.asm", "aarch64/baremetal/platform/http.s"):
        check("every address in %s has its request here" % name, routes_of(name) == set(EVERY), str(routes_of(name) ^ set(EVERY) or ""))
    port = bm_test.free_port()
    m = bm_test.Machine(args, "mode=server\nport=8080\nmodel_path=LLM.CFG\n", args.smp, None, net_port=port)
    try:
        m.wait_for(b"http: listening")
        for how in "half of its head", "half of its body", "doesn't read":
            slow = [r for r, a in EVERY.items() if how != "doesn't read" or a]
            held = [standing(port, how, r) for r in slow]
            time.sleep(0.5)
            bad = others(port, "every route", how)
            for s in held:
                s.close()
            if bad:                             # which one it is
                for r in slow:
                    time.sleep(1)
                    s = standing(port, how, r)
                    time.sleep(0.5)
                    bad += others(port, r, how)
                    s.close()
            check("%d clients that stand still, %s" % (len(held), how), not bad, "".join("\n     " + b for b in bad))
        held = [standing(port, "half of its body", r) for r in EVERY]
        time.sleep(33)                          # http.asm READ_TIMEOUT_S
        gone = 0
        for s in held:
            s.settimeout(1)
            try:
                gone += s.recv(4096) == b"" or 1
            except ConnectionResetError:
                gone += 1
            except OSError:
                pass
            s.close()
        check("a request that doesn't come to its end is given up after 30 s", gone == len(held), "(%d of %d)" % (gone, len(held)))
        check("no fault", b"*** " not in m.serial())
    finally:
        m.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--efi", help="echo engine image; without any image: --go-server's case alone")
    ap.add_argument("--model-efi", help="asm-llm engine image")
    ap.add_argument("--model", help=".asmbin with batched decode (Qwen3 Q8_0)")
    ap.add_argument("--model1", help=".asmbin with 4-bit weights, for one slot")
    ap.add_argument("--kept", nargs="*", default=[], help="generated GGUF files")
    ap.add_argument("--others", help="a generated GGUF file whose vocabulary has the tools' tokens")
    ap.add_argument("--kept-cfg", default="", help="lines of LLM.CFG for them")
    ap.add_argument("--go-server", help="the server in front of an engine, for the case left")
    ap.add_argument("--linux", help="its engine: a CPU's, a GPU container's or the Mac's")
    ap.add_argument("--qemu")
    bm_test.add_arch_args(ap)
    ap.add_argument("--mem", default="2G")
    ap.add_argument("--smp", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--n", type=int, default=24, help="tokens of the concurrent requests")
    ap.add_argument("--n-health", type=int, default=300, help="tokens of the long answer")
    ap.add_argument("--n-queue", type=int, default=120, help="tokens of each queue request")
    ap.add_argument("--stagger", type=float, default=0.15)
    ap.add_argument("--health-max", type=float, default=2.0, help="seconds a health check may take")
    ap.add_argument("cases", nargs="*", help="default: all")
    args = ap.parse_args()
    args.run = ""
    args.kept_cfg = args.kept_cfg.replace("\\n", "\n")
    bm_test.fix_arch_args(args)
    want = set(args.cases or ["left", "long", "memory", "concurrent", "health", "queue", "gone", "oneslot", "kept", "routes", "steps", "limit", "slow"])
    if args.model_efi and args.model and want & {"left", "concurrent", "health", "queue", "gone", "long", "memory"}:
        slots, queue = 4, 4
        m, port, s = boot_model(args, args.model, "slots=%d\nqueue_size=%d\n" % (slots, queue))
        try:
            check("the engine has the slots asked for", slots_of(s) == slots, "(slots %s)" % slots_of(s))
            for name, fn in (("left", lambda: case_left(args, m, port)),       # (first: the image has just started)
                             ("concurrent", lambda: case_concurrent(args, m, port)),
                             ("long", lambda: case_long(args, m, port)),
                             ("memory", lambda: case_memory(args, m, port)),
                             ("health", lambda: case_health(args, m, port)),
                             ("queue", lambda: case_queue(args, m, port, slots, queue)),
                             ("gone", lambda: case_gone(args, m, port, slots))):
                if name in want:
                    print("-- %s" % name, flush=True)
                    fn()
            check("no fault", b"*** " not in m.serial())
        finally:
            m.close()
    if args.go_server and args.model and "left" in want:
        print("-- left, the server in front of an engine", flush=True)
        f = Front(args, args.model)
        try:
            case_left(args, f, f.port, "200")                               # (this server takes up to a megabyte of headers)
        finally:
            f.close()
    if args.model1 and "oneslot" in want:
        print("-- oneslot", flush=True)
        case_oneslot(args)
    for model in args.kept if "kept" in want else []:
        print("-- kept, %s" % os.path.basename(model), flush=True)
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            g = fuzz_gguf.Gguf(model)
            fuzz_gguf.apply(g, [["num", g.arch + ".context_length", 4096]], f.name)
            case_kept(args, f.name)
    if args.others and "others" in want:
        print("-- others, %s" % os.path.basename(args.others), flush=True)
        case_others(args, args.others)
    if "long" in want:
        print("-- long, the echo engine", flush=True)
        long_echo(args)
    if "routes" in want:
        print("-- routes", flush=True)
        case_routes(args)
    if "steps" in want:
        print("-- steps")
        case_steps(args)
    if "limit" in want:
        print("-- limit", flush=True)
        case_limit(args)
    if "slow" in want:
        print("-- slow", flush=True)
        case_slow(args)
    print("multi: %s" % ("all passed" if not FAILS else "%d FAILED" % FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
