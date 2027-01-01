#!/usr/bin/env python3
"""steer_test.py TIE_GPU MODEL.gguf PLANS [--server SERVER] -- the GPU container's worker with a steering plan (tie-gpu --steer:
gpu/vfio/worker.asm read_steer; docs/STEERING.md), without a GPU: TIE_GPU is a test's build whose GPU is none
(scripts/gpu/test_steer_worker.sh).  PLANS: what tests/steer/gpu_plans.py wrote.

  the plan through a pipe that gets it in pieces, or from a file: the engine says how many layers it steers, and answers
  a plan that isn't one, for another model, cut off, or that can't be read: status 78, one line, no READY
  a model of another family: the same
  a list of plans: READY says that a request may choose; each that does, or doesn't, is answered; a file that isn't there, another number of
  strengths, one that is no number, a frame that is too short, and a choice where there is no list: refused, and the next request is answered
  the model as the pack is shipped (no TIE_FAST=t): what the pack says about its kernel, or it starts
  --server: the GPU images' server hands a steering file's plan over, says it at /v1/models, and ends when the engine refuses it"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

from gpu_slots_test import DONE, READY, TOKEN, gen
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from own_port import free_port                 # noqa: E402
ERROR, CANCEL, F_STEER, FEAT_STEER = 0x84, 2, 512, 8

bad = []


def check(what, ok, info=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(info)[-600:]), flush=True)
    if not ok:
        bad.append(what)


def worker(prog, model, plan=None, path=None, send=b"", env={"TIE_FAST": "t"}):
    """(status, its frames, what it said): plan goes through a pipe, in pieces"""
    more, fds, w = [], [], None
    if plan is not None:
        r, w = os.pipe()
        path, fds = "/proc/self/fd/%d" % r, [r]
    if path is not None:
        more = ["--steer", path]
    p = subprocess.Popen([prog, "-m", model, "-c", "256", "-t", "1", "--fast", *more, "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, pass_fds=fds, env={**os.environ, **env})
    if w is not None:
        os.close(r)

        def feed():
            with os.fdopen(w, "wb", 0) as f:
                try:
                    for i in range(0, len(plan), 3000):
                        f.write(plan[i:i + 3000])
                        time.sleep(0.002)
                except BrokenPipeError:
                    pass
        threading.Thread(target=feed, daemon=True).start()
    said = []
    listen = threading.Thread(target=lambda: said.append(p.stderr.read()), daemon=True)
    listen.start()
    try:
        p.stdin.write(send)
        p.stdin.flush()
    except BrokenPipeError:
        pass
    frames = []
    while len(h := p.stdout.read(8)) == 8:
        n, _, t, _ = struct.unpack("<IBBH", h)
        frames.append((t, p.stdout.read(n)))
        if t in (READY, DONE) and (t == DONE or not send):  # (the end of its input while it writes would cut the answer off)
            p.stdin.close()
    p.wait(300)
    listen.join(60)
    return p.returncode, frames, said[0].decode(errors="replace")


def choice(frame, file, alphas, n=None):
    """a GENERATE that asks for a file of the list at these strengths (shared/steer_rules.inc)"""
    p = bytearray(frame[8:])
    struct.pack_into("<I", p, 0, struct.unpack_from("<I", p)[0] | F_STEER)
    p += struct.pack("<%dfII" % len(alphas), *alphas, len(alphas) if n is None else n, file)
    return struct.pack("<I", len(p)) + frame[4:8] + bytes(p)


LONG = 4000                             # tokens of the one that is cancelled: a GPU that is none writes 200 before a busy machine has sent the cancel


def talk(prog, model, plan, asks, slots):
    """READY's payload and what each of asks came to: one after the other, (frame, cancelled after its first token)"""
    with tempfile.NamedTemporaryFile() as f:
        f.write(plan)
        f.flush()
        p = subprocess.Popen([prog, "-m", model, "-c", "4096", "-t", "1", "--fast", "--slots", str(slots), "--steer", f.name, "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, env={**os.environ, "TIE_FAST": "t", "TIE_EXACT": "0"})

        def frame():
            h = p.stdout.read(8)
            if len(h) < 8:
                raise SystemExit("steer_test: the worker ended: " + p.stderr.read().decode(errors="replace")[-600:])
            n, _, t, _ = struct.unpack("<IBBH", h)
            return t, p.stdout.read(n)
        t, ready = frame()
        assert t == READY
        got = []
        for ask, cancel in asks:
            p.stdin.write(ask)
            p.stdin.flush()
            tokens = 0
            while True:
                t, b = frame()
                tokens += t == TOKEN
                if t == TOKEN and cancel and tokens == 1:
                    p.stdin.write(struct.pack("<IBBH", 0, 1, CANCEL, struct.unpack_from("<H", ask, 6)[0]))
                    p.stdin.flush()
                if t in (DONE, ERROR):
                    got.append((t, struct.unpack_from("<I", b)[0], tokens))
                    break
        p.stdin.close()
        p.wait(300)
        return ready, got



def beside(prog, model, plan, asks, stop, then):
    """asks sent together; the one in slot stop is cancelled after two tokens, and then is sent there: for each that ended
    (slot, its prompt's tokens, those that DONE counts, the TOKEN frames), the cancelled one without the last two"""
    with tempfile.NamedTemporaryFile() as f:
        f.write(plan)
        f.flush()
        p = subprocess.Popen([prog, "-m", model, "-c", "4096", "-t", "1", "--fast", "--slots", "2", "--steer", f.name, "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, env={**os.environ, "TIE_FAST": "t", "TIE_EXACT": "0"})
        out, tokens, sent = [], {0: 0, 1: 0}, False
        p.stdin.write(b"".join(asks))
        p.stdin.flush()
        while len(out) < len(asks) + 1 and len(h := p.stdout.read(8)) == 8:
            n, _, t, s = struct.unpack("<IBBH", h)
            b = p.stdout.read(n)
            tokens[s] = tokens.get(s, 0) + (t == TOKEN)
            if t == TOKEN and s == stop and tokens[s] == 2 and not sent:
                p.stdin.write(struct.pack("<IBBH", 0, 1, CANCEL, stop))
                p.stdin.flush()
            if t in (DONE, ERROR):
                was = s == stop and not sent
                out.append((s, *struct.unpack_from("<II", b, 8), tokens[s]) if t == DONE else (s, "ERROR", struct.unpack_from("<I", b)[0], tokens[s]))
                if was:
                    ok = t == DONE and struct.unpack_from("<I", b)[0] == 4 and out[-1][2] == tokens[s] < LONG
                    out[-1] = (s, out[-1][1], None, None) if ok else ("not cancelled",) + out[-1]
                    p.stdin.write(then)
                    p.stdin.flush()
                    sent = True
                tokens[s] = 0
        p.stdin.close()
        p.wait(300)
        return sorted(out, key=lambda x: (str(x[0]), x[1] != 15))


def chosen(prog, model, plan):
    a = [struct.unpack_from("<f", plan["all"], 64 + 32 * i + 8)[0] for i in range(struct.unpack_from("<I", plan["all"], 16)[0])]
    nan, inf = float("nan"), float("inf")
    for slots in (1, 2):
        g = [gen(i % slots, list(range(300 + i, 320 + i)), 3) for i in range(20)]
        long = gen(0, list(range(300, 320)), LONG)
        good = [("file 1", choice(g[0], 1, a)), ("none", g[1]), ("file 2, half as strong", choice(g[2], 2, [x / 2 for x in a])), ("strength 0", choice(g[3], 1, [0.0] * len(a)))]
        bad_ = [("file 0", choice(g[4], 0, a)), ("file 3 of 2", choice(g[5], 3, a)), ("a file far away", choice(g[6], 0xffffffff, a)), ("one strength fewer", choice(g[7], 1, a[:-1])),
                ("one more", choice(g[8], 1, a + [1.0])), ("NaN", choice(g[9], 1, a[:-1] + [nan])), ("infinity", choice(g[10], 1, [-inf] + a[1:])),
                ("more than the frame has", choice(g[11], 1, a, 1 << 20)), ("4 billion", choice(g[12], 1, a, 0xffffffff)),
                ("the flag and nothing behind the fixed part", struct.pack("<I", 32) + g[13][4:8] + struct.pack("<I", struct.unpack_from("<I", g[13], 8)[0] | F_STEER) + g[13][12:40])]
        asks = [(f, False) for _, f in good] + [(x, False) for _, f in bad_ for x in (f, g[14])] + [(choice(long, 1, a), True), (g[14 + slots % 2], False)]
        ready, got = talk(prog, model, plan["list"], asks, slots)
        check("a list, --slots %d: READY says that a request may choose" % slots, struct.unpack_from("<I", ready, len(ready) - 4)[0] & FEAT_STEER, ready[-12:])
        for (name, _), r in zip(good, got):
            check("a list, --slots %d: %s: answered" % (slots, name), r[0] == DONE and r[2] == 3, r)
        for i, (name, _) in enumerate(bad_):
            r, n = got[len(good) + 2 * i:][:2]
            check("a list, --slots %d: %s: refused, and the next one is answered" % (slots, name), r == (ERROR, 5, 0) and n[0] == DONE and n[2] == 3, (r, n))
        check("a list, --slots %d: cancelled, and the next one is answered" % slots, got[-2][0] == DONE and got[-2][2] < LONG and got[-1][0] == DONE and got[-1][2] == 3, got[-2:])
        if slots == 2:                  # both at once, with a file each; one is cancelled, and its slot has another at once
            said = beside(prog, model, plan["list"], [choice(gen(0, list(range(300, 310)), 40), 1, a), choice(gen(1, list(range(310, 325)), LONG), 2, a)], 1, gen(1, list(range(330, 337)), 5))
            check("a list, two at a time: each in its own slot, one cancelled, its slot taken again", said == [(0, 10, 40, 40), (1, 15, None, None), (1, 7, 5, 5)], said)
        ready, got = talk(prog, model, plan["all"], [(choice(g[0], 1, a), False), (g[1], False)], slots)
        check("one plan for all, --slots %d: a choice is refused, and the next one is answered" % slots, got[0] == (ERROR, 5, 0) and got[1][0] == DONE and
              not (len(ready) >= 4 and struct.unpack_from("<I", ready, len(ready) - 4)[0] == FEAT_STEER | 2), got)


def server(a, prog, model, file):
    port = free_port()
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen([a, "-engine", prog, "-model", model], stdout=log, stderr=log,
                             env={**os.environ, "TIE_FAST": "t", "TIE_LISTEN": "127.0.0.1:%d" % port, "TIE_NO_API_KEY": "1", "TIE_STEERING": "1", "TIE_STEER": file, "TIE_SLOTS": "1"})
        models = None
        end = time.monotonic() + 60
        while time.monotonic() < end and p.poll() is None:
            try:
                urllib.request.urlopen("http://127.0.0.1:%d/readyz" % port, timeout=5).read()
                models = json.load(urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % port, timeout=5))
                break
            except OSError:
                time.sleep(0.1)
        ended = p.poll()
        p.terminate()
        p.wait()
        log.seek(0)
        return ended, models, log.read().decode(errors="replace")


def main():
    prog, model, plans = sys.argv[1:4]
    plan = {f[:-5]: open(os.path.join(plans, f), "rb").read() for f in os.listdir(plans) if f.endswith(".plan")}
    ask = gen(0, list(range(300, 320)), 3)
    st, fr, said = worker(prog, model, send=ask)
    check("without a plan", st == 0 and [t for t, _ in fr].count(TOKEN) == 3 and "steering" not in said, (st, said))
    for name, layers in (("all", 3), ("att", 2), ("one", 1), ("none", 0)):
        st, fr, said = worker(prog, model, plan[name], send=ask)
        kinds = [t for t, _ in fr]
        check("%s: %d layers, and it answers" % (name, layers), st == 0 and kinds[0] == READY and kinds.count(TOKEN) == 3 and kinds[-1] == DONE and
              "steering: %d layers" % layers in said, (st, kinds, said))
    st, fr, said = worker(prog, model, path=os.path.join(plans, "all.plan"), send=ask)
    check("from a file", st == 0 and "steering: 3 layers" in said, (st, said))
    for name in sorted(plan):
        if name.startswith("bad-"):
            st, fr, said = worker(prog, model, plan[name])
            check("refused: " + name[4:], st == 78 and not fr and "ops: --steer: " in said, (st, fr, said))
    chosen(prog, model, plan)
    for name, path in (("no such file", os.path.join(plans, "nothing")), ("a folder", plans)):
        st, fr, said = worker(prog, model, path=path)
        check("refused: " + name, st == 78 and not fr and "--steer: the plan can't be read" in said, (st, fr, said))
    other = os.path.join(os.path.dirname(model), "synth-ink-g3.gguf")
    if os.path.exists(other):
        st, fr, said = worker(prog, other, plan["all"])
        check("refused: a model of another family", st == 78 and not fr and "doesn't steer this kind of model" in said, (st, fr, said))
    st, fr, said = worker(prog, model, plan["all"], send=ask, env={})
    check("as shipped", (st == 0 and "steering: 3 layers" in said) or (st == 78 and "no card of this kind has steered such a model" in said), (st, said))
    print("     as shipped: " + ("it steers" if st == 0 else "it refuses, as no card has run the kernel"))
    if "--server" in sys.argv:
        srv = sys.argv[sys.argv.index("--server") + 1]
        ended, models, said = server(srv, prog, model, os.path.join(plans, "all.gguf"))
        check("the server: /v1/models says it", ended is None and models and models["data"][0]["steering"]["layers"] == "0,1,2" and "steering: 3 layers" in said, (ended, models, said))
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            b = bytearray(open(os.path.join(plans, "all.gguf"), "rb").read())
            b[-100] ^= 1
            f.write(b)
            f.flush()
            ended, models, said = server(srv, prog, model, f.name)
            check("the server: a damaged file ends it", ended not in (None, 0) and not models, (ended, said))
        if os.path.exists(other):
            ended, models, said = server(srv, prog, other, os.path.join(plans, "all.gguf"))
            check("the server: a model of another family ends it", ended not in (None, 0) and not models, (ended, said))
    print("steer_test: %s" % ("FAIL: " + ", ".join(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
