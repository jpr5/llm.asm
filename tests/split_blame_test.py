#!/usr/bin/env python3
"""split_blame_test.py -- a machine of a split model that sends false numbers for a while, behind real servers.

  split_blame_test.py --server SERVER --bin ENGINE [--times N]

Two servers with TIE_SPLIT.  Both run this file as their engine, which starts the real one; on machine 2 it stands in between for the first N
starts, and what the engine says to the other machine about its rows is no number, or a huge one.  The healthy machine's log has to
name the other one, or at least not itself; and once machine 2 is well again, the two come together by themselves and answer as one
engine does, soon.  And a number that spoils no answer isn't told as the reason when machine 2 goes in a later one.
"""
import argparse
import ctypes
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../aarch64/tests"), os.path.join(HERE, "../scripts")]


def engine():
    """as the server's engine"""
    here = os.path.dirname(os.path.abspath(sys.argv[0]))
    with open(os.path.join(here, "plan")) as f:
        plan = json.load(f)
    args = sys.argv[1:]
    die = lambda: ctypes.CDLL(None).prctl(1, signal.SIGKILL)        # with this one
    at = args.index("--split") + 1 if "--split" in args else 0
    starts = os.path.join(here, "starts")
    if at and args[at].startswith("2/2:"):
        n = os.path.getsize(starts) if os.path.exists(starts) else 0
        with open(starts, "a") as f:
            f.write("x")
        if n < plan["times"]:
            import split_hostile_test as H
            line = socket.socket(fileno=int(args[at].split(":")[1]))
            mine, its = socket.socketpair()
            args[at] = "2/2:%d" % its.fileno()

            def there():
                while d := line.recv(1 << 16):
                    mine.sendall(d)

            def back():
                line.sendall(H.exactly(mine, H.HELLO))
                for _ in range(H.START):
                    line.sendall(H.exactly(mine, 16))
                while True:
                    head = H.exactly(mine, 16)
                    first, _, mark = struct.unpack("<QII", head)
                    if mark in (H.ASK, H.WORD):
                        line.sendall(head)
                        continue
                    k = (first & 0xFFFFFFFF) // 4
                    rows = H.exactly(mine, 4 * k)
                    if plan["what"] == "past":              # one score far too low: the answer is one engine's
                        line.sendall(H.signed(head, (struct.pack("<f", -2e19) if k > 10000 and not os.path.exists(os.path.join(here, "later")) else rows[:4]) + rows[4:]))
                    else:
                        line.sendall(H.signed(head, struct.pack("<f", {"nan": float("nan"), "huge": 3.4e38}[plan["what"]]) * k))

            def carry(job):
                try:
                    job()
                except OSError:
                    pass
                for s in (line, mine):
                    try:
                        s.shutdown(2)
                    except OSError:
                        pass
            p = subprocess.Popen([plan["bin"], *args], pass_fds=[its.fileno()], preexec_fn=die)
            its.close()
            for j in (there, back):
                threading.Thread(target=carry, args=(j,), daemon=True).start()
            sys.exit(p.wait() & 0xFF)
    fds = [int(x) for x in args[at].split(":")[1].split(",")] if at else []
    p = subprocess.Popen([plan["bin"], *args], pass_fds=fds, preexec_fn=die)
    for fd in fds:
        os.close(fd)
    s = p.wait()
    sys.exit(s if s >= 0 else 128 - s)


def main():
    import numpy as np
    import gen_gguf as G
    import split_test as S
    from own_port import free_port
    import http.client
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", type=os.path.abspath, required=True)
    ap.add_argument("--bin", type=os.path.abspath, required=True)
    ap.add_argument("--times", type=int, default=3)
    a, bad = ap.parse_args(), []

    def check(ok, what):
        print(("ok   " if ok else "FAIL ") + what, flush=True)
        bad.extend([] if ok else [what])

    def ask(port, i, tokens=9):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "line %d" % i}], "max_tokens": tokens}), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        except (OSError, ValueError, http.client.HTTPException) as e:
            return 0, repr(e)
        finally:
            c.close()
    for what in ("nan", "huge", "past"):
        with tempfile.TemporaryDirectory(prefix="split-blame-") as tmp:
            with open(os.path.join(HERE, "../aarch64/tests/qwen3_chat_template.jinja"), "rb") as f:
                tpl = f.read()
            model, key, wrap = (os.path.join(tmp, x) for x in ("model.gguf", "key", "engine"))
            with open(model, "wb") as f:
                f.write(G.build(np.random.default_rng(3), tpl, shape=S.SHAPE, mtypes={})[0])
            with open(key, "wb") as f:
                f.write(os.urandom(32))
            with open(wrap, "w") as f:
                f.write("#!/bin/sh\nexec %s %s --engine \"$0\" \"$@\"\n" % (sys.executable, os.path.realpath(__file__)))
            os.chmod(wrap, 0o755)
            with open(os.path.join(tmp, "plan"), "w") as f:
                json.dump({"bin": a.bin, "times": a.times, "what": what}, f)
            at, ports, ps, logs = free_port(), [free_port(), free_port()], [], []
            for p in range(2):
                logs.append(open(os.path.join(tmp, "log%d" % p), "w+b"))
                env = {**{k: v for k, v in os.environ.items() if not k.startswith(("TIE_SPLIT", "TIE_API_KEY", "TIE_"))}, "TIE_MODEL_PATH": model, "TIE_ENGINE_PATH": wrap, "TIE_LISTEN": "127.0.0.1:%d" % ports[p], "TIE_NO_API_KEY": "1",
                       "TIE_CTX_LEN": "1024", "TIE_THREADS": "1", "TIE_SPLIT": "%d/2" % (p + 1), "TIE_SPLIT_AT": "127.0.0.1:%d" % at, "TIE_SPLIT_SECRET_FILE": key, "TIE_ENGINE_ARGS": "--exact"}
                ps.append(subprocess.Popen([a.server], env=env, stdout=logs[p], stderr=logs[p]))
            start, well, seen = time.time(), None, []
            while time.time() < start + 150 and all(p.poll() is None for p in ps):
                s, r = ask(ports[0], 1)
                if not seen or seen[-1][0] != s:
                    seen.append((s, round(time.time() - start, 1), str(r)[:120]))
                if s == 200:
                    well = time.time() - start
                    break
                time.sleep(0.2)
            if what == "past" and well is not None:     # the answer was right all the same; later the other machine goes, in another request
                open(os.path.join(tmp, "later"), "w").close()
                threading.Thread(target=ask, args=(ports[0], 2, 400), daemon=True).start()
                time.sleep(0.6)
                ps[1].kill()
                end = time.time() + 20
                while time.time() < end and "error: --split" not in open(logs[0].name, errors="replace").read():
                    time.sleep(0.1)
            text = [open(os.path.join(tmp, "log%d" % p), errors="replace").read() for p in range(2)]
            errors = [sorted(set(re.findall(r"error: [^\"\n]*", t))) for t in text]
            if what == "past":
                check(well is not None and any("connection to machine 2" in e for e in errors[0]) and not any("gave numbers" in e for e in errors[0]),
                      "past: a request ended well, and later machine 2 is gone: machine 1 says that alone: %s, answers %s" % (errors[0], seen))
                for p in ps:
                    p.terminate()
                    p.wait(20)
                continue
            check(well is not None and all(p.poll() is None for p in ps), "%s: well again %s after the start; the answers: %s" % (what, "%.1f s" % well if well else "never", seen))
            check(not any("numbers of this machine" in e or "this engine computes wrongly" in e for e in errors[0]), "%s: machine 1 doesn't blame itself: %s" % (what, errors[0]))
            print("     machine 2 says: %s" % errors[1])
            check(any("machine 2 gave numbers" in e for e in errors[0]), "%s: machine 1 names machine 2" % what)
            if well is None:
                print("\n".join(l for t in text for l in t.split("\n") if "msg=request" not in l)[-6000:])
            for p in ps:
                p.terminate()
            for p in ps:
                p.wait(20)
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        sys.argv[:3] = [sys.argv[2]]
        engine()
    sys.exit(main())
