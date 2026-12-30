#!/usr/bin/env python3
"""
multi_test.py -- more than one request at a time on the bare-metal image
(python3 stdlib only; QEMU, as bm_test.py boots it).

With the real engine (--model-efi, --model; engine slots, batched decode):
  concurrent  the same requests one at a time, then all at once and staggered:
              every answer the bytes it had alone (id and created aside),
              streamed or not, chunk for chunk
  health      /healthz, /readyz and /v1/models during a long generation
  queue       slots + queue= requests at once: the rest get 503 queue_full
              with Retry-After, the others their answers
  gone        clients that leave while waiting or running; the rest unharmed,
              the slots free again
  oneslot     (--model1) a model without batched decode: one slot, requests
              in turn, each its own answer, health answered meanwhile
  kept        what a slot keeps of its last prompt: a chat, two chats in turns in two slots or a chat and other owners in the
              only one, a second question about a long text; every answer the one of a prompt read whole (Cache-Control: no-cache); another prompt_cache_key, an open
              image, prompt_cache=key and a value that is none; each generated GGUF file of --kept, its context made longer
With the echo engine (--efi):
  slow        a client that does not read keeps nobody waiting and is reset
              after 10 s of a full send buffer; one that reads slowly gets
              all of it; /healthz meanwhile
"""

import argparse
import json
import os
import socket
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
            res[i] = repr(e)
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
    cfg = "mode=server\nmodel=model.bin\nthreads=%d\nport=8080\nname=qwen3\n%s" % (args.smp, extra)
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
    check("%d at once with slots=%d queue=%d: the first %d answered, %d refused" %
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


def case_oneslot(args):
    m, port, s = boot_model(args, args.model1)
    try:
        check("a model without batched decode reports one slot", slots_of(s) == 1, "(slots %s)" % slots_of(s))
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
    m, port, s = boot_model(args, model, "slots=4\ntoken=secret\n" + args.kept_cfg)
    try:
        one = slots_of(s) == 1
        check("the console says for whom", b"kept prompts: token (the default)" in s)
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
    m = bm_test.Machine(a, "mode=server\nmodel=model.bin\nprompt_cache=of\n", args.smp, model, net_port=bm_test.free_port())
    try:
        m.wait_for(b"token, key or off")
        check("prompt_cache=of: a line, and nothing is served", b"http: listening" not in m.serial())
    finally:
        m.close()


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


def case_slow(args):
    """Echo engine: a client that stops reading, a client that reads slowly."""
    port = bm_test.free_port()
    m = bm_test.Machine(args, "mode=server\nport=8080\nmodel=LLM.CFG\n", args.smp, None, net_port=port)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--efi", required=True, help="echo engine image")
    ap.add_argument("--model-efi", help="asm-llm engine image")
    ap.add_argument("--model", help=".asmbin with batched decode (Qwen3 Q8_0)")
    ap.add_argument("--model1", help=".asmbin without batched decode (one slot)")
    ap.add_argument("--kept", nargs="*", default=[], help="generated GGUF files")
    ap.add_argument("--kept-cfg", default="", help="lines of LLM.CFG for them")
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
    want = set(args.cases or ["concurrent", "health", "queue", "gone", "oneslot", "kept", "slow"])
    if args.model and want & {"concurrent", "health", "queue", "gone"}:
        slots, queue = 4, 4
        m, port, s = boot_model(args, args.model, "slots=%d\nqueue=%d\n" % (slots, queue))
        try:
            check("the engine has the slots asked for", slots_of(s) == slots, "(slots %s)" % slots_of(s))
            for name, fn in (("concurrent", lambda: case_concurrent(args, m, port)),
                             ("health", lambda: case_health(args, m, port)),
                             ("queue", lambda: case_queue(args, m, port, slots, queue)),
                             ("gone", lambda: case_gone(args, m, port, slots))):
                if name in want:
                    print("-- %s" % name, flush=True)
                    fn()
            check("no fault", b"*** " not in m.serial())
        finally:
            m.close()
    if args.model1 and "oneslot" in want:
        print("-- oneslot", flush=True)
        case_oneslot(args)
    for model in args.kept if "kept" in want else []:
        print("-- kept, %s" % os.path.basename(model), flush=True)
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            g = fuzz_gguf.Gguf(model)
            fuzz_gguf.apply(g, [["num", g.arch + ".context_length", 4096]], f.name)
            case_kept(args, f.name)
    if "slow" in want:
        print("-- slow", flush=True)
        case_slow(args)
    print("multi: %s" % ("all passed" if not FAILS else "%d FAILED" % FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
