#!/usr/bin/env python3
"""ended_test.py [--server SERVER --gpu TIE_GPU] [--efi BOOTX64.EFI] MODEL.gguf

A GPU engine that ended, whatever it was doing, leaves nothing to the one that is started after it, without a GPU (scripts/gpu/test_ended.sh).
TIE_GPU and BOOTX64.EFI are the null family's: they compute nothing, so a drawn answer hangs on the request's seed alone, and on whatever
an engine finds that it didn't make.  TIE_GPU's graphs take 20 ms each (-DNULL_WAIT_US=20000), so that there is something to end.

The worker, behind TIE's Go server: killed, or told to end, while it loads (six moments), when it has nothing to do, while it reads a prompt,
behind its first and its fourth token, with two more requests waiting, and right behind an answer.  Each time:
  the request     that it was at gets an error, or its whole answer, and never a part that says it is whole; nor a receipt for less
  the others      get their own answer, or an error
  the next        engine is the only one, and its first answers and their receipts are those of a server where nothing ended

The no-OS image, under QEMU: the machine is reset at each line that its start writes, while it answers, and behind an answer.  Its memory
stays as it was, as in a computer that restarts, and before the first start it is full of bytes by chance.  Each time the next start has no error,
and its first answers are those of a machine with empty memory.
"""
import argparse
import json
import os
import re
import signal
import socket
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "gpu", "vfio"), os.path.join(ROOT, "aarch64", "baremetal", "tests")]
from receipt_test import Server, U  # noqa: E402

CHAT = "/v1/chat/completions"
LONG = {"messages": [U("1234567890" * 25)], "max_tokens": 150, "temperature": 0.9, "seed": 11}
FIRST = [{"messages": [U("Hi")], "max_tokens": 40, "temperature": 0.9, "seed": s} for s in (1, 2)] + [dict(LONG, max_tokens=40, seed=3)]
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(info)[-600:]), flush=True)


def post(url, q, timeout=300):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(q).encode()), timeout=timeout) as f:
            return f.status, f.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except (OSError, ValueError) as e:
        return 0, repr(e)


def said(answer):
    """what an answer says, without what is another one each time"""
    s, t = answer
    if s != 200:
        return s, t
    d = json.loads(t)
    r = d.get("receipt") or {}
    return s, d["choices"], d["usage"], r.get("output"), r.get("request"), r.get("model")


def whole(t):
    return '"finish_reason":"' in t


# ---- the worker behind the server
def children(pid):
    res = []
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                f = open("/proc/%s/stat" % p).read().rsplit(")", 1)[1].split()
            except OSError:
                continue
            if int(f[1]) == pid and f[0] != "Z":
                res.append(int(p))
    return res


class Behind:
    """a server with its engine, for one case: one that has lost several engines waits longer before the next"""
    def __init__(self, a, mode, build):
        self.s = Server(a.server, a.gpu, a.models[0], mode, build)
        self.url = self.s.url + CHAT

    def one(self):
        c = children(self.s.p.pid)
        return c[0] if len(c) == 1 else None

    def ready(self, old):
        """an engine that isn't OLD, by itself, and the server says that it's ready"""
        end = time.monotonic() + 60
        while time.monotonic() < end:
            if self.one() not in (None, old):
                try:
                    urllib.request.urlopen(self.s.url + "/readyz", timeout=5).close()
                    return True
                except OSError:
                    pass
            time.sleep(0.02)
        return False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        log = os.pread(self.s.log.fileno(), 1 << 26, 0)
        if b"panic" in log or b"DATA RACE" in log:
            check("the server didn't fall", False, log[-1500:])
        self.s.close()


def worker(a, mode):
    more = {"receipt": True} if mode == "--exact" else {}
    first = [dict(q, **more) for q in FIRST]
    with tempfile.TemporaryDirectory() as d:
        build = os.path.join(d, "BUILD.JSON")
        with open(build, "w") as f:
            json.dump({"engine": {"version": "1.2.3", "revision": "abc"}}, f)
        t = time.monotonic()
        with Behind(a, mode, build) as b:
            loads = time.monotonic() - t
            right = [said(post(b.url, q)) for q in first]
            check("%s: three answers, each another one" % mode[2:], all(r[0] == 200 for r in right) and len({json.dumps(r[1]) for r in right}) == 3, right)
            check("%s: the same again" % mode[2:], [said(post(b.url, q)) for q in first] == right)

        def after(what, b, old):
            check("%s: one new engine" % what, b.ready(old), (old, children(b.s.p.pid)))
            got = [said(post(b.url, q)) for q in first]
            check("%s: its first answers" % what, got == right, [x for x in zip(got, right) if x[0] != x[1]][:1])

        def at_work(what, b, sig, tokens, others):
            res, old = {}, b.one()

            def stream():
                try:
                    f = urllib.request.urlopen(urllib.request.Request(b.url, json.dumps(dict(LONG, stream=True, **more)).encode()), timeout=300)
                    text = b""
                    while True:
                        x = f.read1(65536)
                        if not x:
                            break
                        text += x
                        res["tokens"] = text.count(b'"content":"')
                    res["text"] = text.decode("utf-8", "replace")
                except urllib.error.HTTPError as e:
                    res["text"] = e.read().decode("utf-8", "replace")
                except OSError as e:
                    res["text"] = "error: %r" % e

            def wait(n):
                res[n] = post(b.url, first[n])
            ts = [threading.Thread(target=stream)] + [threading.Thread(target=wait, args=(n,)) for n in range(others)]
            ts[0].start()
            time.sleep(0.03)
            end = time.monotonic() + 60
            while tokens and res.get("tokens", 0) < tokens + 1 and time.monotonic() < end and "text" not in res:    # (the first piece has the role alone)
                time.sleep(0.002)
            for x in ts[1:]:
                x.start()
            time.sleep(0.05 * bool(others))
            running = "text" not in res
            os.kill(old, sig)
            for x in ts:
                x.join()
            t = res["text"]
            check(what + ": it was at it", running, res)
            check(what + ": an error, and no part that says it's whole", "error" in t and not whole(t) and '"receipt":{' not in t, t)
            for n in range(others):
                check("%s: request %d has its own answer, or an error" % (what, n + 1), said(res[n]) == right[n] or res[n][0] >= 500 and not whole(res[n][1]), res[n])
            return old
        for sig, how in (signal.SIGKILL, "ended by force"), (signal.SIGTERM, "asked to end"):   # (no signal's name in a line: prove.py takes that for the machine's doing)
            by = "%s, %s" % (mode[2:], how)
            for what in "with nothing to do", "right behind an answer":
                with Behind(a, mode, build) as b:
                    if what[0] == "r":
                        post(b.url, first[0])
                    old = b.one()
                    os.kill(old, sig)
                    after("%s, %s" % (by, what), b, old)
            for tokens, others in (0, 0), (1, 0), (4, 0), (4, 2):
                what = "%s, %s%s" % (by, "while it reads a prompt" if not tokens else "behind token %d" % tokens, ", two more waiting" if others else "")
                with Behind(a, mode, build) as b:
                    after(what, b, at_work(what, b, sig, tokens, others))
            for n in range(6):                  # the first one ends while it loads
                mine, killed = set(children(os.getpid())), []

                def kill():
                    end = time.monotonic() + 30
                    while time.monotonic() < end and not killed:
                        for p in set(children(os.getpid())) - mine:
                            for c in children(p):
                                time.sleep(loads * n / 6)
                                killed.append(c)
                                try:
                                    os.kill(c, sig)
                                except ProcessLookupError:
                                    pass
                                return
                        time.sleep(0.001)
                x = threading.Thread(target=kill)
                x.start()
                with Behind(a, mode, build) as b:
                    x.join()
                    check("%s, while it loads, %d of 6: it was there" % (by, n + 1), bool(killed))
                    after("%s, while it loads, %d of 6" % (by, n + 1), b, killed and killed[0])


# ---- the image
BANNER = b"llm.asm bare metal"


def qmp(m, cmd):
    c = socket.socket(socket.AF_UNIX)
    c.connect(m.qmp)
    f = c.makefile("rw")
    f.readline()
    for x in ("qmp_capabilities", cmd):
        f.write(json.dumps({"execute": x}) + "\n")
        f.flush()
        while "return" not in json.loads(f.readline()):
            pass
    c.close()


def image(a, step):
    import bm_test
    args = types.SimpleNamespace(arch="x86", efi=a.efi, qemu=None, fw=None, run=None, mem="4G", timeout=400, linux=None)
    bm_test.fix_arch_args(args)
    args.efi = a.efi
    size = 4 << 30
    shm = os.statvfs("/dev/shm")
    where = "/dev/shm" if shm.f_bavail * shm.f_frsize > size * 3 // 2 else None

    def start(full):
        ram = tempfile.NamedTemporaryFile(dir=where)
        ram.truncate(size)
        if full:                                # (the same mebibyte over and over)
            b = bytearray(os.urandom(1 << 20))
            for i in range(0, size, 1 << 20):
                ram.write(b)
            ram.flush()
        port = bm_test.free_port()
        m = bm_test.Machine(args, "mode=server\nmodel_path=model.bin\nport=8080\nmodel_name=m\nengine_args=--exact\nwatchdog=0\n", 2, a.models[0], "virt", net_port=port, reboot=True, qmp=True,
                            more=("-object", "memory-backend-file,id=ram,size=4G,share=on,mem-path=" + ram.name, "-machine", "memory-backend=ram"))
        return m, port, ram

    def boots(m):
        return m.serial().count(BANNER)

    def lines(m):
        return m.serial().rsplit(BANNER, 1)[-1].replace(b"\r", b"").split(b"\n")[1:]

    def ask(port):
        res = []
        for q in FIRST:
            s, _, t = bm_test.post(port, CHAT, q)
            res.append(said((s, t.decode("utf-8", "replace"))))
        return res

    def up(m, n):
        """the N-th start serves"""
        end = time.time() + 200
        while time.time() < end and not (boots(m) >= n and b"http: listening on" in b"\n".join(lines(m))):
            if m.proc.poll() is not None:
                return False
            time.sleep(0.05)
        return time.time() < end

    def after(what, m, port, n):
        ok = up(m, n)
        text = b"\n".join(lines(m)).decode("latin1")
        wrong = [x for x in text.split("\n") if x.startswith("error") or "*** " in x or "FAILED" in x]
        check(what + ": it starts, without an error", ok and not wrong, wrong or text)
        if ok:
            got = ask(port)
            check(what + ": its first answers", got == right, [x for x in zip(got, right) if x[0] != x[1]][:1])
        return ok
    m, port, ram = start(False)
    try:
        check("the image starts", up(m, 1), m.serial()[-1500:])
        right = ask(port)
        check("the image: three answers, each another one", all(r[0] == 200 for r in right) and len({json.dumps(r[1]) for r in right}) == 3, right)
        said_ = [x for x in lines(m) if x.strip()]
        said_ = said_[:next(i for i, x in enumerate(said_) if b"http: listening on" in x) + 1]
    finally:
        m.close()
        ram.close()
    m, port, ram = start(True)
    try:
        n = 1
        if not after("the image, memory full of bytes by chance", m, port, n):
            return
        # reset at each line of its start: one that isn't written a second time is passed over
        for i in range(0, len(said_), step):
            key = re.split(rb"[0-9]", said_[i])[0].strip()
            if len(key) < 6:
                continue
            qmp(m, "system_reset")
            n += 1
            end = time.time() + 60
            while time.time() < end and not (boots(m) >= n and any(x.startswith(key) for x in lines(m))):
                time.sleep(0.002)
            if time.time() >= end:
                check("the image writes the line again: %s" % key.decode("latin1"), False)
                continue
            qmp(m, "system_reset")
            n += 1
            after("the image, reset at \"%s\"" % key.decode("latin1")[:50], m, port, n)
        for tokens in 0, 3:
            c = socket.create_connection(("127.0.0.1", port), timeout=60)
            b = json.dumps(dict(LONG, stream=True, max_tokens=250)).encode()
            c.sendall(b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (CHAT.encode(), len(b), b))
            got = b""
            while tokens and got.count(b'"content":"') < tokens:
                x = c.recv(4096)
                if not x:
                    break
                got += x
            qmp(m, "system_reset")
            n += 1
            c.close()
            after("the image, reset %s" % ("behind token %d" % tokens if tokens else "with a prompt just come"), m, port, n)
        qmp(m, "system_reset")
        after("the image, reset right behind an answer", m, port, n + 1)
    finally:
        m.close()
        ram.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for o in ("--server", "--gpu", "--efi"):
        ap.add_argument(o, type=os.path.abspath)
    ap.add_argument("--step", type=int, default=1, help="the image: every STEP-th line")
    ap.add_argument("--mode", choices=("exact", "fast"), help="one of the two (AMD's in fast mode hears from the GPU that a number isn't finite: without one it always does)")
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    if a.gpu:
        for mode in ["--" + a.mode] if a.mode else ["--exact", "--fast"]:
            worker(a, mode)
    if a.efi:
        image(a, a.step)
    print("ended_test: %s" % ("%d FAILED" % bad if bad else "all right"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
