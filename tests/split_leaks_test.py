#!/usr/bin/env python3
"""split_leaks_test.py -- where the secret of tie serve --split is while two machines run: nowhere but in tie, the server and on machine
1's terminal.  Looked at: command lines, environments, open files, the engines' memory, the whole log, /metrics and the server's other
pages, for the code, its letters without lines and the secret's bytes."""
import argparse
import http.client
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../aarch64/tests")]
import base64  # noqa: E402
import gen_gguf as G  # noqa: E402
import split_serve_test as T  # noqa: E402
import split_test as S  # noqa: E402


def memory(pid):
    with open("/proc/%d/maps" % pid) as f:
        maps = [l.split() for l in f]
    with open("/proc/%d/mem" % pid, "rb", 0) as m:
        for l in maps:
            if l[1].startswith("rw") and l[-1] not in ("[vvar]", "[vsyscall]"):
                a, b = (int(x, 16) for x in l[0].split("-"))
                while a < b:
                    try:
                        m.seek(a)
                        yield m.read(min(b - a, 1 << 24))
                    except OSError:
                        pass
                    a += 1 << 24


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for x in ("tie", "bin", "server"):
        ap.add_argument("--" + x, type=os.path.abspath, required=True)
    a, bad = ap.parse_args(), []

    def check(ok, what):
        print(("ok   " if ok else "FAIL ") + what, flush=True)
        bad.extend([] if ok else [what])
    with tempfile.TemporaryDirectory(prefix="split-leaks-") as tmp:
        with open(os.path.join(HERE, "../aarch64/tests/qwen3_chat_template.jinja"), "rb") as f:
            tpl = f.read()
        model = os.path.join(tmp, "model.gguf")
        with open(model, "wb") as f:
            f.write(G.build(np.random.default_rng(3), tpl, shape=S.SHAPE, mtypes={})[0])
        at = ["--at", "127.0.0.1:%d" % T.free_port(), "--verbose"]
        ms = [T.Serve(a, model, ["--split", "%d/2" % p, *at]) for p in (1, 2)]
        m = ms[0].until(T.CODE.pattern, where="shown")
        code = m.group(0)
        ms[1].type(code)
        ready = all([m.until("engine ready") for m in ms])
        check(ready, "two machines are ready%s" % ("" if ready else ": %s" % [(m.said[-600:], m.shown[-300:]) for m in ms]))
        flat = code.replace("-", "")
        raw = base64.b32decode(flat + "====")
        words = {"the code": code.encode(), "its letters": flat.encode(), "the secret": raw, "the secret in hexadecimal": raw.hex().encode(), "the secret in base64": base64.b64encode(raw)[:42]}

        def look(where, b):
            for k, w in words.items():
                if w in b:
                    check(False, "%s is in %s" % (k, where))
        n = {}
        ms[0].ask(1)
        for i, m in enumerate(ms):
            for pid in m.family():
                exe = os.path.basename(os.readlink("/proc/%d/exe" % pid))
                n[exe] = n.get(exe, 0) + 1
                for f in ("cmdline", "environ"):
                    with open("/proc/%d/%s" % (pid, f), "rb") as g:
                        look("%s of machine %d's %s" % (f, i + 1, exe), g.read())
                files = {fd: os.readlink("/proc/%d/fd/%s" % (pid, fd)) for fd in os.listdir("/proc/%d/fd" % pid)}
                if pid != m.pid and exe != os.path.basename(a.server):      # the engine: its three, one other machine's socket, the model
                    print("     ", exe, files)
                    check(sum(v.startswith("pipe:") for v in files.values()) == 3 and sum(v.startswith("socket:") for v in files.values()) == 1, "machine %d's engine has no pipe but its own three, and one socket" % (i + 1))
                    old = b""
                    for b in memory(pid):
                        look("the memory of machine %d's engine" % (i + 1), old + b)
                        old = b[-64:]
                else:
                    count = sum(b.count(w) for b in memory(pid) for w in (raw, flat.encode()))
                    print("      %s of machine %d has it %d times in its memory (for the record)" % (exe, i + 1, count))
            look("machine %d's log" % (i + 1), m.said.encode())
            for path in ("/metrics", "/healthz", "/readyz", "/v1/models", "/", "/debug/vars", "/debug/pprof/", "/version"):
                c = http.client.HTTPConnection("127.0.0.1", m.port, timeout=20)
                c.request("GET", path)
                look(path + " of machine %d" % (i + 1), repr(c.getresponse().read()).encode())
                c.close()
        look("machine 2's terminal", ms[1].shown.encode())
        check(len(n) == 3, "looked at %s" % n)
        check([m.stop() for m in ms] == [0, 0], "both end when asked to")
        for d, _, l in os.walk(tmp):
            for f in l:
                with open(os.path.join(d, f), "rb") as g:
                    look(f, g.read())
        check(not bad, "the secret is nowhere else")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
