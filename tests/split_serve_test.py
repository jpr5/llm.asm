#!/usr/bin/env python3
"""split_serve_test.py -- tie serve: the same command on every machine, and one machine's answers.

  split_serve_test.py --tie TIE --bin ENGINE --server SERVER

Each machine is a tie serve on this one, on a terminal of its own.  Alone; two and three machines with the code that the first one shows,
and with a key file; started in any order.  A machine that goes, and comes back.  What can't join gets a line that says why, and the
others go on waiting: a wrong code, another model, another engine, another count of machines, the same number twice, no model file.  The
code is in no command line, no environment and no log.  Which models can be split: a small file of each family, and tie serve says the
same as the engine, before the machines meet.
"""
import argparse
import http.client
import json
import os
import pty
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../aarch64/tests"), os.path.join(HERE, "../scripts")]
import gen_gguf as G  # noqa: E402
import split_test as S  # noqa: E402
from own_port import free_port  # noqa: E402

FAMILIES = ("ll-h64", "q2-g4", "gr-g4", "phi3-g4", "gptoss", "gm-g16", "gm-a4b", "gm-e2b", "mu-g16", "ink-g3", "nm-g4", "nl-g4", "gh-g4",
            "q35-g4", "q35moe-g4", "q3moe-g4", "q4-tools", "deepseek")     # (tests/exact/gpu/gen_fam_gguf.py)
CODE = re.compile(r"\b(?:[A-Z2-7]{4}-){12}[A-Z2-7]{4}\b")
ASKS = "The code that machine 1 shows: "


class Serve:
    """tie serve on a terminal; its own output (what a journal would get) apart from what the terminal shows."""

    def __init__(self, a, model, args=(), listen=None, tty=True, engine=None, **env):
        self.port = free_port()
        cmd = [a.tie, "serve", model, "--listen", "127.0.0.1:%d" % self.port, "--engine", engine or a.bin, "--server", a.server, *args]
        e = {**{k: v for k, v in os.environ.items() if not k.startswith(("TIE_SPLIT", "TIE_API_KEY", "TIE_"))}, "TIE_CTX_LEN": "1024", "TIE_THREADS": "1", **env}
        if listen:
            e["TIE_SPLIT_LISTEN"] = "127.0.0.1:%d" % listen
        self.shown, self.said, self.fd, self.status = "", "", None, None
        r, w = os.pipe()
        if tty:
            self.pid, self.fd = pty.fork()
            if self.pid == 0:
                os.dup2(w, 2)
                os.execve(cmd[0], cmd, e)
        else:
            self.pid = subprocess.Popen(cmd, env=e, stdin=subprocess.DEVNULL, stdout=w, stderr=w, start_new_session=True).pid
        os.close(w)
        for fd, what in ((r, "said"), (self.fd, "shown")):
            if fd is not None:
                threading.Thread(target=self.read, args=(fd, what), daemon=True).start()

    def read(self, fd, what):
        while True:
            try:
                b = os.read(fd, 4096)
            except OSError:
                return
            if not b:
                return
            setattr(self, what, getattr(self, what) + b.decode(errors="replace").replace("\r", ""))

    def until(self, what, limit=60, where="said"):
        end = time.time() + limit
        while time.time() < end:
            over = self.over()
            m = re.search(what, getattr(self, where))
            if m:
                return m
            if over:
                time.sleep(0.3)
                return re.search(what, getattr(self, where))
            time.sleep(0.05)

    def over(self):
        if self.status is None:
            p, st = os.waitpid(self.pid, os.WNOHANG)
            if p:
                self.status = os.waitstatus_to_exitcode(st)
        return self.status is not None

    def type(self, line):
        self.until(re.escape(ASKS), where="shown")
        os.write(self.fd, line.encode() + b"\n")

    def ask(self, i):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "line %d" % i}], "max_tokens": 9 + i, "logprobs": True, "top_logprobs": 2}),
                      {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read()).get("choices")
        finally:
            c.close()

    def family(self):
        """The processes of it, by their parents."""
        kids, out = {}, [self.pid]
        for d in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open("/proc/%s/stat" % d) as f:
                    kids.setdefault(int(f.read().rsplit(")", 1)[1].split()[1]), []).append(int(d))
            except (OSError, IndexError):
                pass
        for p in out:
            out += kids.get(p, [])
        return out

    def threads(self):
        """What the engine was started with."""
        for p in self.family():
            with open("/proc/%d/cmdline" % p, "rb") as f:
                c = f.read().split(b"\0")
            if b"--worker" in c:
                return int(c[c.index(b"-t") + 1])

    def stop(self, sig=signal.SIGTERM):
        if not self.over():
            os.kill(self.pid, sig)
            end = time.time() + 20
            while not self.over() and time.time() < end:
                time.sleep(0.05)
            if self.status is None:
                os.kill(self.pid, signal.SIGKILL)
        return self.status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("tie", "bin", "server"):
        ap.add_argument("--" + x, type=os.path.abspath, required=True)
    a, bad = ap.parse_args(), []

    def check(ok, what):
        print(("ok   " if ok else "FAIL ") + what, flush=True)
        bad.extend([] if ok else [what])

    with tempfile.TemporaryDirectory(prefix="split-serve-") as tmp:
        with open(os.path.join(HERE, "../aarch64/tests/qwen3_chat_template.jinja"), "rb") as f:
            tpl = f.read()
        model, other, key, wrong, engine, text = (os.path.join(tmp, x) for x in ("model.gguf", "other.gguf", "key", "wrong", "asm-llm", "text"))
        for path, seed in ((model, 3), (other, 4)):
            with open(path, "wb") as f:
                f.write(G.build(np.random.default_rng(seed), tpl, shape=S.SHAPE, mtypes={})[0])
        for path in (key, wrong):
            with open(path, "wb") as f:
                f.write(os.urandom(32))
        with open(text, "w") as f:
            f.write("correct horse battery staple, and then some more\n")
        with open(a.bin, "rb") as f, open(engine, "wb") as o:       # another build: a byte more at its end
            o.write(f.read() + b"\0")
        os.chmod(engine, 0o755)

        one = Serve(a, model)
        check(one.until(r"ready: http://127\.0\.0\.1:\d+/v1/chat/completions") is not None, "alone: %r" % one.said[-400:])
        want = [one.ask(i) for i in range(3)]
        check(all(s == 200 and c for s, c in want) and one.stop(signal.SIGINT) == 0, "alone: its answers, and Ctrl-C ends it")

        for n, order, how in ((2, (1, 2), "code"), (3, (3, 1, 2), "code"), (2, (2, 1), "key")):
            name = "%d machines, started %s, with the %s" % (n, order, how)
            at, ms, code = ["--at", "127.0.0.1:%d" % free_port()], {}, None
            for p in order:
                ms[p] = Serve(a, model, ["--split", "%d/%d" % (p, n), *at] + (["--key", key] if how == "key" else []), listen=free_port() if 1 < p < n else None, tty=how == "code")
            if how == "code":
                m = ms[1].until(CODE.pattern, where="shown")
                code = m.group(0) if m else "none"
                for p in order:
                    if p > 1:
                        ms[p].type(code)
            ok = all([m.until(r"(?m)^(tie: )?ready: ") for m in ms.values()])
            check(ok, "%s: ready%s" % (name, "" if ok else " %s" % {p: (m.said[-500:], m.shown[-300:]) for p, m in ms.items()}))
            if not ok:
                [m.stop() for m in ms.values()]
                continue
            check([ms[1].ask(i) for i in range(3)] == want, "%s: one machine's answers" % name)
            check("waiting for machine 2" in ms[1].said and "all are there" in ms[1].said and "machine 1 answers the requests" in ms[2].said,
                  "%s: machine 1 says %r, machine 2 %r" % (name, ms[1].said, ms[2].said))
            if how == "code":
                seen = []
                for pid in sum((m.family() for m in ms.values()), []):
                    for f in ("cmdline", "environ"):
                        with open("/proc/%d/%s" % (pid, f), "rb") as g:
                            seen.append(g.read())
                check(len(seen) >= 6 * n and not any(c in s for s in seen for c in (code.encode(), code.replace("-", "").encode())),
                      "%s: the code is in no command line and no environment of %d processes" % (name, len(seen) // 2))
                check(not any(code in m.said for m in ms.values()) and not any(code in ms[p].shown for p in ms if p > 1), "%s: nor in what they say, nor shown where it is typed" % name)
            if n == 2 and how == "code":
                was = len(ms[1].said)
                ms[2].stop()
                m = ms[1].until(r"(?s)\A.{%d}.*machine 2 has ended.*waiting for machine 2" % was)
                check(m is not None, "machine 2 goes: machine 1 says %r" % ms[1].said[was:])
                ms[2] = Serve(a, model, ["--split", "2/2", *at])
                ms[2].type(code.lower().replace("-", " "))
                ok = ms[2].until(r"(?m)^(tie: )?ready: ") and ms[1].until(r"(?s)has ended.*\n(tie: )?ready: ")
                check(ok and [ms[1].ask(i) for i in range(3)] == want, "and comes back: the same answers")
            check([m.stop() for m in ms.values()] == [0] * n, "%s: all end when asked to" % name)

        # one CPU stays free for the server between the engines, unless somebody has said how many threads
        cpus = os.sched_getaffinity(0)
        few = sorted(cpus)[:4]
        at = ["--at", "127.0.0.1:%d" % free_port(), "--key", key]
        os.sched_setaffinity(0, few)
        ms = [Serve(a, model, *x[:1], tty=False, TIE_THREADS=x[1]) for x in ((["--split", "1/2", *at], "0"), (["--split", "2/2", *at], str(len(few))), ([], "0"))]
        os.sched_setaffinity(0, cpus)
        ok = all([m.until(r"(?m)^(tie: )?ready: ") for m in ms])
        got = [m.threads() for m in ms] if ok else [m.said[-300:] for m in ms]
        check(got == [len(few) - (len(few) > 3), len(few), len(few)], "%d CPUs: the threads of a machine of two, of one with TIE_THREADS=%d, and alone: %s" % (len(few), len(few), got))
        [m.stop() for m in ms]

        # who can't join; machine 1 of 3 waits all the time, and is there for the right ones at the end
        at = ["--at", "127.0.0.1:%d" % free_port()]
        first = Serve(a, model, ["--split", "1/3", *at, "--key", key], tty=False)
        first.until("waiting for machine 2, 3")
        second = Serve(a, model, ["--split", "2/3", *at, "--key", key], listen=free_port(), tty=False)
        first.until("machine 2 is there")
        for what, args, kw, says in (
                ("another key", [model, "--split", "3/3", *at, "--key", wrong], {}, "the other end has another secret"),
                ("another model", [other, "--split", "3/3", *at, "--key", key], {}, r"another model \(SHA-256\)"),
                ("another engine", [model, "--split", "3/3", *at, "--key", key], {"engine": engine}, r"another engine \(SHA-256\)"),
                ("another count", [model, "--split", "4/5", *at, "--key", key], {}, "one was started as 4/5 and one as 1/3"),
                ("the same number", [model, "--split", "2/3", *at, "--key", key], {}, "two machines were started as 2/3")):
            m = Serve(a, args[0], args[1:], listen=free_port(), tty=False, **kw)
            check(m.until(says, 20) is not None, "%s: it says why (%s)" % (what, m.said.strip().split("\n")[-1][-200:]))
            m.stop()
        for name, k in (("no model file", key), ("no model file and another key", wrong)):
            m = Serve(a, os.path.join(tmp, "none.gguf"), ["--split", "3/3", *at, "--key", k], tty=False)
            said = m.until(r"none\.gguf: no such file here")
            check(said is not None and (re.search("SHA-256 [0-9a-f]{64}", m.said) is not None) == (k == key), "%s: %s" % (name, m.said.strip()[-200:]))
            m.stop()
        check(not first.over() and "all are there" not in first.said, "machine 1 has waited all the time")
        third = Serve(a, model, ["--split", "3/3", *at, "--key", key], tty=False)
        ok = all([m.until(r"(?m)^(tie: )?ready: ") for m in (first, second, third)])
        check(ok and [first.ask(i) for i in range(3)] == want, "then the right one comes: one machine's answers%s" % ("" if ok else " " + first.said[-500:]))
        [m.stop() for m in (third, second, first)]

        # which models can be split
        no = 0
        for name in FAMILIES:
            f = os.path.join(tmp, "synth-%s.gguf" % name)
            if name in ("gptoss", "deepseek") and not S.runs("deepseek"):
                continue
            if name == "deepseek":
                S.small(name, f)
            else:
                subprocess.run([sys.executable, os.path.join(HERE, "exact/gpu/gen_fam_gguf.py"), "--out", tmp, "--only", os.path.basename(f)], check=True, stdout=subprocess.DEVNULL)
            exe = a.bin + "-qwen35" if name.startswith("q3") or name == "q4-tools" else a.bin
            exe = exe if os.path.exists(exe) else a.bin
            res = S.finish(S.start([exe], 2, lambda p: ["-m", f, *S.table(f), "--tokens", "40,41,42", "-c", "256", "-t", "1", "-n", "1"]), 60)
            one = [r[0] == 78 and "are split yet" in r[2] for r in res]
            m = Serve(a, f, ["--split", "1/2", "--at", "127.0.0.1:%d" % free_port(), "--key", key, *S.table(f)], tty=False, engine=exe)
            said = m.until("runs on one machine only|waiting for machine 2")
            says = said.group(0) if said else m.said[-300:]
            status = m.stop()
            ok = (all(one) and says == "runs on one machine only" and status == 2) or (not any(one) and all(r[0] == 0 for r in res) and says == "waiting for machine 2")
            check(ok, "%s: the engine %s, tie: %s%s" % (name, "refuses it" if all(one) else "splits it", says, "" if ok else " %s" % [(r[0], r[2][-200:]) for r in res]))
            no += all(one)
            os.remove(f)
        check(0 < no < len(FAMILIES), "%d of %d families can't be split" % (no, len(FAMILIES)))

        for what, args, says in (("no terminal and no key", ["--split", "1/2", "--at", "10.0.0.1"], "give every machine the same --key FILE"),
                                 ("no --at", ["--split", "1/2", "--key", key], "--split needs --at"), ("--at alone", ["--at", "10.0.0.1"], "--split 1/2, 2/2"),
                                 ("0/2", ["--split", "0/2", "--at", "a", "--key", key], "such as 1/2 and 2/2"),
                                 ("a sentence for a key", ["--split", "1/2", "--at", "a", "--key", text], "somebody could guess")):
            m = Serve(a, model, args, tty=False)
            check(m.until(re.escape(says), 20) is not None and m.stop() == 2, "%s: refused (%s)" % (what, m.said.strip()[-160:]))
    print("split_serve_test: %s" % ("%d failed" % len(bad) if bad else "one machine's answers"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
