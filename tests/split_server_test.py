#!/usr/bin/env python3
"""split_server_test.py -- one model on several machines behind the server (TIE_SPLIT): one machine's answers, over TLS 1.3.

  split_server_test.py --bin ENGINE --server SERVER

A small model of each kind that is split.  One server alone, then 2 and 3 of them on this machine, joined through a relay
that keeps what goes by: the same answers, streamed or not, one after the other, side by side and after a client that left.
Nothing readable goes by.  Then an engine is killed, a server, the line is cut: the group comes back by itself with the same
answers.  Another secret, other arguments, another model: no group, and a line that says why.
"""
import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../aarch64/tests"), os.path.join(HERE, "steer"), os.path.join(HERE, "../scripts")]
import gen_gguf as G  # noqa: E402
from own_port import free_port  # noqa: E402
import split_test as S  # noqa: E402
import steer_test  # noqa: E402

TEXT = "The quick brown fox reads one line after the other"


class Relay:
    """A line to a port that keeps what goes by and can be cut."""

    def __init__(self, to):
        self.to, self.seen, self.ends = to, bytearray(), []
        self.s = socket.create_server(("127.0.0.1", 0))
        self.port = self.s.getsockname()[1]
        threading.Thread(target=self.take, daemon=True).start()

    def take(self):
        while True:
            a = self.s.accept()[0]
            try:
                b = socket.create_connection(("127.0.0.1", self.to))
            except OSError:
                a.close()
                continue
            self.ends += [a, b]
            for x, y in ((a, b), (b, a)):
                x.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                threading.Thread(target=self.carry, args=(x, y), daemon=True).start()

    def carry(self, x, y):
        try:
            while d := x.recv(1 << 16):
                if len(self.seen) < 8 << 20:
                    self.seen += d
                y.sendall(d)
        except OSError:
            pass
        for s in (x, y):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def cut(self):
        for s in self.ends:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.ends = []


class Machine:
    def __init__(self, a, model, table, log, more=None, args="--exact"):
        self.port, self.log = free_port(), log
        env = {**os.environ, "TIE_ENGINE_PATH": a.bin, "TIE_MODEL_PATH": model, "TIE_LISTEN": "127.0.0.1:%d" % self.port, "TIE_NO_API_KEY": "1", "TIE_ENGINE_ARGS": args,
               "TIE_CTX_LEN": "1024", "TIE_THREADS": "1", "TIE_DEFAULT_MAX_TOKENS": "12", **({"TIE_PLE_PATH": table} if table else {}), **(more or {})}
        self.p = subprocess.Popen([a.server], env=env, stdout=subprocess.DEVNULL, stderr=open(log, "ab"))

    def text(self):
        with open(self.log, encoding="utf-8", errors="replace") as f:
            return f.read()

    def get(self, path, body=None, timeout=60):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request("POST" if body else "GET", path, json.dumps(body) if body else None, {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def ready(self, limit=60):
        end = time.time() + limit
        while time.time() < end and self.p.poll() is None:
            try:
                if self.get("/readyz", timeout=5)[0] == 200:
                    return True
            except OSError:
                pass
            time.sleep(0.05)
        return False

    def engine(self):
        """The id of its engine's process."""
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    with open("/proc/%s/stat" % d) as f:
                        if int(f.read().rsplit(")", 1)[1].split()[1]) == self.p.pid:
                            return int(d)
                except (OSError, IndexError):
                    pass

    def ask(self, i, **kw):
        body = {"logprobs": True, "top_logprobs": 3, "messages": [{"role": "user", "content": TEXT + " %d" % i}], "max_tokens": 10 + i, "seed": 5 + i, "temperature": 0.7 * (i % 2), **kw}
        status, b = self.get("/v1/chat/completions", body)
        # the tokens with their probabilities: a small model of random numbers writes next to no text
        got = [json.loads(l[6:]) for l in b.split(b"\n") if l.startswith(b"data: {")] if kw.get("stream") else [json.loads(b)]
        return status, [d["choices"] if "choices" in d else d for d in got]

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(20)
            except subprocess.TimeoutExpired:
                self.p.kill()
        return self.p.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--server", required=True)
    a, bad = ap.parse_args(), []
    a.bin, a.server = os.path.abspath(a.bin), os.path.abspath(a.server)

    def check(ok, what):
        print(("ok   " if ok else "FAIL ") + what, flush=True)
        bad.extend([] if ok else [what])

    with tempfile.TemporaryDirectory(prefix="split-server-") as tmp:
        with open(os.path.join(HERE, "../aarch64/tests/qwen3_chat_template.jinja"), "rb") as f:
            tpl = f.read()
        files = {}
        for kind in filter(S.runs, ("q8_0", "gpt-oss", "deepseek", "qwen3.6", "gemma4 26b", "qwen4")):
            files[kind] = os.path.join(tmp, kind + ".gguf")
            S.small(kind, files[kind])
        other = os.path.join(tmp, "other.gguf")
        with open(other, "wb") as f:                # the same shape and other numbers: only its hash tells
            f.write(G.build(np.random.default_rng(4), tpl, shape=S.SHAPE, mtypes={})[0])
        for name in ("secret", "another"):
            with open(os.path.join(tmp, name), "wb") as f:
                f.write(os.urandom(32))
        count = [0]

        def group(n, kind="q8_0", change=lambda p, more: {}):
            """n servers, each behind a relay; change(p, settings) -> arguments of Machine for machine p"""
            ports = [free_port() for _ in range(n)]
            relays = [Relay(p) for p in ports]
            count[0] += 1
            out = []
            for p in range(n):
                more = {"TIE_SPLIT": "%d/%d" % (p + 1, n), "TIE_SPLIT_AT": "127.0.0.1:%d" % relays[0].port, "TIE_SPLIT_LISTEN": "127.0.0.1:%d" % ports[p],
                        "TIE_SPLIT_SECRET_FILE": os.path.join(tmp, "secret")}
                kw = {"model": files[kind], **change(p, more)}
                table = kw["model"] + ".ple"
                out.append(Machine(a, table=table if os.path.exists(table) else None, log=os.path.join(tmp, "log%d.%d" % (count[0], p)), more=more, **kw))
            return out, relays

        def end(ms):
            return [m.stop() for m in ms]

        engine = a.bin
        for kind in files:
            a.bin = S.engine(engine, kind)
            one = Machine(a, files[kind], files[kind] + ".ple" if kind in ("deepseek", "qwen4") else None, os.path.join(tmp, "one." + kind))
            check(one.ready(), "%s: one machine" % kind)
            want = [one.ask(i) for i in range(4)]
            streamed = one.ask(1, stream=True)
            plain = want if kind == "q8_0" else plain
            one.stop()
            check(all(w[0] == 200 for w in want) and len({str(w[1]) for w in want}) == 4 and all(len(w[1][0][0]["logprobs"]["content"]) >= 5 for w in want), "%s: its answers %s" % (kind, [str(w)[:300] for w in want]))
            for n in (2, 3) if kind == "q8_0" else (2,):
                ms, relays = group(n, kind)
                if not all(m.ready() for m in ms):
                    check(False, "%s, %d machines: %s" % (kind, n, ms[0].text()[-700:]))
                    end(ms)
                    continue
                check([ms[0].ask(i) for i in range(4)] == want, "%s, %d machines: one machine's answers" % (kind, n))
                got = [None] * 4
                ts = [threading.Thread(target=lambda i=i: got.__setitem__(i, ms[0].ask(i))) for i in range(4)]
                [t.start() for t in ts], [t.join() for t in ts]
                again = ms[0].ask(1, stream=True)
                check(got == want and again == streamed, "%s, %d machines: the same side by side, and streamed%s" % (kind, n, "" if got == want and again == streamed else ": %s, not %s" % (str(got)[:900], str(want)[:900])))
                seen = b"".join(bytes(r.seen) for r in relays)
                check(len(seen) > 100000 and not any(x in seen for x in (b"tie split", b"SHA-256", b"TIES", TEXT.encode()[:16], b'"same"')),
                      "%s, %d machines: %d bytes went by, nothing readable in them" % (kind, n, len(seen)))
                status, b = ms[1].get("/v1/chat/completions", {"messages": []})
                check(status == 421 and b"machine 1 answers" in b, "%s, %d machines: machine 2 says whom to ask" % (kind, n))
                if kind == "q8_0":
                    def back(what):
                        time.sleep(0.3)
                        ok = all(m.ready() for m in ms) and [ms[0].ask(i) for i in range(4)] == want
                        check(ok, "%d machines, %s: the group is back, with the same answers%s" % (n, what, "" if ok else ": " + ms[0].text()[-900:]))
                    for i in range(3):              # a client that leaves in the middle
                        c = http.client.HTTPConnection("127.0.0.1", ms[0].port, timeout=20)
                        c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "go on"}], "max_tokens": 800, "stream": True}), {"Content-Type": "application/json"})
                        c.sock.recv(200)
                        time.sleep(0.05 * i)
                        c.close()
                    pids = [m.engine() for m in ms]
                    check([ms[0].ask(i) for i in range(4)] == want and pids == [m.engine() for m in ms], "%d machines: clients that left stopped nothing" % n)
                    os.kill(ms[-1].engine(), signal.SIGKILL)
                    back("the last one's engine killed")
                    os.kill(ms[0].engine(), signal.SIGKILL)
                    back("the first one's engine killed")
                    relays[0].cut()
                    back("the lines cut")
                    ms[1].p.kill()
                    ms[1].p.wait()
                    time.sleep(0.5)
                    check(ms[0].get("/readyz")[0] == 503, "%d machines, one server gone: machine 0 isn't ready" % n)
                    more = {"TIE_SPLIT": "2/%d" % n, "TIE_SPLIT_AT": "127.0.0.1:%d" % relays[0].port, "TIE_SPLIT_LISTEN": "127.0.0.1:%d" % relays[1].to,
                            "TIE_SPLIT_SECRET_FILE": os.path.join(tmp, "secret")}
                    ms[1] = Machine(a, files[kind], None, ms[1].log, more)
                    back("that server started again")
                check(end(ms) == [0] * n, "%s, %d machines: all stop when asked to" % (kind, n))

        a.bin = engine

        def never(what, change, says, at=0):
            ms, _ = group(2, change=change)
            end_at = time.time() + 20
            while time.time() < end_at and says not in ms[at].text():
                time.sleep(0.1)
            time.sleep(0.5)
            ok = says in ms[at].text() and all(m.p.poll() is not None or m.get("/readyz")[0] == 503 for m in ms)
            check(ok, "%s: no group, and machine %d says %r%s" % (what, at, says, "" if ok else ": " + ms[at].text()[-600:]))
            end(ms)

        def secret(p, more):
            if p:
                more["TIE_SPLIT_SECRET_FILE"] = os.path.join(tmp, "another")
            return {}
        # steering: with the same file one machine's steered answers; with two files, or on one machine alone, no group
        steer = [os.path.join(tmp, "steer%d.gguf" % i) for i in range(2)]
        for i, p in enumerate(steer):
            steer_test.Steer("after layer 1", [1], S.SHAPE[0], alpha=1 + i).write(p)
        one = Machine(a, files["q8_0"], None, os.path.join(tmp, "one.steered"), {"TIE_STEERING": "1", "TIE_STEER": steer[0]})
        check(one.ready(), "one machine, steered%s" % ("" if one.ready(1) else ": " + one.text()[-600:]))
        steered = [one.ask(i) for i in range(4)]
        one.stop()
        ms, _ = group(2, change=lambda p, more: more.update(TIE_STEERING="1", TIE_STEER=steer[0]) or {})
        ok = all(m.ready() for m in ms) and [ms[0].ask(i) for i in range(4)] == steered
        check(ok and steered != plain, "2 machines, steered: one steered machine's answers, and not the others%s" % ("" if ok else ": " + ms[0].text()[-600:]))
        end(ms)
        never("another steering file", lambda p, more: more.update(TIE_STEERING="1", TIE_STEER=steer[p]) or {}, "steering (SHA-256)")
        never("one machine steered", lambda p, more: more.update(TIE_STEERING="1", TIE_STEER=steer[0]) or {} if p else {}, "can't join")
        never("another secret", secret, "the other end has another secret", 1)
        never("another model of the same shape", lambda p, more: {"model": other} if p else {}, "can't join")
        never("another mode", lambda p, more: {"args": "--fast"} if p else {}, "can't join")
        never("another context", lambda p, more: more.update(TIE_CTX_LEN="512") or {} if p else {}, "machine 1 refuses this one", 1)
        for what, more, says in (("no secret", {"TIE_SPLIT": "1/2", "TIE_SPLIT_AT": "a:1"}, "TIE_SPLIT needs TIE_SPLIT_SECRET_FILE"),
                                 ("a short secret", {"TIE_SPLIT": "1/2", "TIE_SPLIT_AT": "a:1", "TIE_SPLIT_SECRET_FILE": "/dev/null"}, "32 to 4096 random bytes"),
                                 ("no address", {"TIE_SPLIT": "1/2", "TIE_SPLIT_AT": "a:x", "TIE_SPLIT_SECRET_FILE": tmp + "/secret"}, "is no address of machine 1"),
                                 ("an address alone", {"TIE_SPLIT_AT": "a:1"}, "TIE_SPLIT=P/N isn't given"),
                                 ("two workers", {"TIE_SPLIT": "1/2", "TIE_SPLIT_AT": "a:1", "TIE_SPLIT_SECRET_FILE": tmp + "/secret", "TIE_WORKERS": "2"}, "TIE_WORKERS above 1"),
                                 ("--split too", {"TIE_SPLIT": "1/2", "TIE_SPLIT_AT": "a:1", "TIE_SPLIT_SECRET_FILE": tmp + "/secret", "TIE_ENGINE_ARGS": "--split-wait 3"}, "--split in TIE_ENGINE_ARGS")):
            m = Machine(a, files["q8_0"], None, os.path.join(tmp, "log." + what.replace(" ", "")), more)
            check(m.p.wait(20) == 2 and says in m.text(), "%s: refused at the start (%s)" % (what, m.text().strip()[-140:]))
    print("split_server_test: %s" % ("%d failed" % len(bad) if bad else "one machine's answers"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
