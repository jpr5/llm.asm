#!/usr/bin/env python3
"""split_hostile_test.py -- a machine of a split model (--split) that is let in and then sends what no engine sends.

  split_hostile_test.py --bin ENGINE [--run PREFIX] [--seeds N]

Between two engines sits this test and changes what one of them says to the other, with a checksum that fits: rows that are not
finite, huge ones and any bits, for each kind of file; a count of slots of 0; a message that is longer or shorter than it has to
be, twice there, or never comes; requests that no server lets through; false rows while four requests run.  Whatever it is, the other engine writes tokens of its vocabulary or ends with a line and status 1:
no signal, no wait, nothing out of its own memory.
"""
import argparse
import collections
import os
import random
import shlex
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../aarch64/tests")]
import split_test as S  # noqa: E402
import worker_test as W  # noqa: E402

HELLO = 96
EXIT_WRONG = 6                                  # a known prompt gives no finite result either (prove.inc): such rows look like a processor that fails
FIRST = 1                                       # the first machine's number
ASK, WORD = 0x41454954, 0x57454954              # split.inc: SP_ASK, SP_WORD, where a message's rows have SP_MARK and the tokens
TABLE = []
for i in range(256):
    c = i
    for _ in range(8):
        c = c >> 1 ^ (0x82F63B78 if c & 1 else 0)
    TABLE.append(c)


def crc(data, c=0):
    """CRC-32C as the instruction does it: neither end turned round."""
    t = TABLE
    for b in data:
        c = c >> 8 ^ t[(c ^ b) & 255]
    return c


def exactly(s, n):
    b = bytearray()
    while len(b) < n:
        d = s.recv(min(n - len(b), 1 << 16))
        if not d:
            raise OSError("closed")
        b += d
    return bytes(b)


START = 5                                       # numbers behind the greeting: the shape and the steering, twice each, and the context (sp_start)


def liar(change, start=None):
    """The two ends of a line.  What the second end says after the greeting and the numbers of the start goes through change(number of the
    message, kind, head, body) -> the bytes that are sent in its place; None: as it is.  kind is "rows" or "least".  start: the same for those numbers."""
    (a, x), (y, b) = S.pair(), S.pair()

    def plain():
        while d := x.recv(1 << 16):
            y.sendall(d)

    def other():
        x.sendall(exactly(y, HELLO))
        for k in range(START):
            head = exactly(y, 16)
            x.sendall(start and start(k, "least", head, b"") or head)
        k = 0
        while True:
            head = exactly(y, 16)
            first, check, mark = struct.unpack("<QII", head)
            body = b"" if mark in (ASK, WORD) else exactly(y, first & 0xFFFFFFFF)
            new = change(k, "least" if mark == WORD else "rows", head, body)
            k += 1
            x.sendall(head + body if new is None else new)

    def carry(job):
        try:
            job()
        except OSError:
            pass
        for s in (x, y):
            try:
                s.shutdown(2)
            except OSError:
                pass
    for job in (plain, other):
        threading.Thread(target=carry, args=(job,), daemon=True).start()
    return a, b


def signed(head, body):
    """The message with a checksum that fits its rows."""
    return head[:8] + struct.pack("<I", crc(body, crc(head[:8]))) + head[12:] + body


def number(head, value):
    """sp_least's message with another number: its checksum begins with the message's place, which is looked for."""
    old, check = head[:8], struct.unpack_from("<I", head, 8)[0]
    place = next(s for s in range(1 << 16) if crc(old, s) == check)
    new = struct.pack("<Q", value)
    return new + struct.pack("<I", crc(new, place)) + head[12:]


def rows(what, rng):
    """What takes the place of n numbers."""
    def f(n):
        v = np.zeros(n, "<f4")
        if what == "any bits":
            return rng.randbytes(4 * n)
        if what == "huge, both signs":
            v[::2], v[1::2] = 3.4e38, -3.4e38
        elif what == "one that is no number":
            v[rng.randrange(n)] = np.nan
        elif what != "zeros":
            v[:] = {"no numbers": np.nan, "infinity": np.inf, "minus infinity": -np.inf, "huge": 3.4e38, "tiny": 1e-45}[what]
        return v.tobytes()
    return f


WHAT = ["no numbers", "one that is no number", "infinity", "minus infinity", "huge", "huge, both signs", "tiny", "zeros", "any bits"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=60)
    a = ap.parse_args()
    cmd, bad = shlex.split(a.run) + [a.bin], []

    def check(ok, what):
        print(("ok   " if ok else "FAIL ") + what, flush=True)
        bad.extend([] if ok else [what])

    def fine(r):
        """An engine that ended well, or with a line."""
        return r[0] == 0 or r[0] == 1 and "error" in r[2]

    def kinds(out):
        """How many frames of each kind a worker said."""
        n = collections.Counter()
        while len(out) >= 8:
            size, _, kind = struct.unpack_from("<IBB", out)
            n[kind] += 1
            out = out[8 + size:]
        return n

    def pair_of(args, x, y, data, wait=0):
        """Two joined workers that get data[0] and data[1], and the end of their input `wait` seconds later: (status, stdout, stderr) of each."""
        ps = [subprocess.Popen(cmd + args + ["--split", "%d/2:%d" % (p + FIRST, s.fileno())], pass_fds=[s.fileno()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
              for p, s in enumerate((x, y))]
        x.close(), y.close()
        for p, d in zip(ps, data):                  # (less than a pipe holds)
            try:
                p.stdin.write(d)
                p.stdin.flush()
            except OSError:
                pass
        end = time.time() + wait
        while time.time() < end and any(p.poll() is None for p in ps):
            time.sleep(0.05)
        res = [None, None]

        def run(i):
            try:
                o, e = ps[i].communicate(timeout=40)
            except subprocess.TimeoutExpired:
                ps[i].kill()
                o, e = ps[i].communicate()
                e += b" (still running after 40 s)"
            res[i] = ps[i].returncode, o, e.decode(errors="replace")
        ts = [threading.Thread(target=run, args=(i,)) for i in range(2)]
        [t.start() for t in ts], [t.join() for t in ts]
        return res

    with tempfile.TemporaryDirectory(prefix="split-hostile-") as tmp:
        ids = ",".join(map(str, S.IDS[:40]))
        q8 = None
        for kind in ("q8_0", "q4_k", "q4_0", "gpt-oss", "deepseek", "gemma4 26b", "qwen3.6", "qwen3.6 q4_k", "qwen4"):
            if not S.runs(kind):
                print("  -  %s: not on this processor" % kind)
                continue
            path = os.path.join(tmp, kind + ".gguf")
            q8 = q8 or path
            S.small(kind, path)
            for mode in ("--exact", "--fast"):
                off, ends, n = [], collections.Counter(), 0
                for what in WHAT:
                    for seed in range(a.seeds):
                        rng = random.Random("%s %s %d" % (kind, what, seed))
                        make, frm = rows(what, rng), rng.choice((0, 0, 3, 9, 20))   # from the first message on, or later
                        alone = rng.random() < 0.5                                  # one message, or all from there on

                        def change(k, _, head, body):
                            return signed(head, make(len(body) // 4)) if body and (k == frm if alone else k >= frm) else None
                        ps = S.start(cmd[:-1] + [S.engine(cmd[-1], kind)], 2, lambda p: ["-m", path, *S.table(path), "--tokens", ids, mode, "-c", "256", "-t", "2", "-n", "6", "--split-wait", "10"], lambda: liar(change))
                        r = S.finish(ps, 60)[0]
                        n += 1
                        ends[r[2].strip().split("\n")[-1][:90] if r[0] else "it answers"] += 1
                        if not fine(r):
                            off.append("%s, seed %d, from message %d%s: status %s %s" % (what, seed, frm, " alone" if alone else "", r[0], r[2][-160:]))
                check(not off, "%s %s: %d lies in another machine's rows, no signal and no wait%s%s" % (kind, mode, n, "".join("\n       %3d %s" % (v, k) for k, v in ends.most_common()), "".join("\n       " + o for o in off)))

        # messages that aren't those that an engine expects
        def said(what, change, wait="5"):
            r = S.finish(S.start(cmd, 2, lambda p: ["-m", q8, "--tokens", ids, "--exact", "-c", "256", "-t", "2", "-n", "6", "--split-wait", wait], lambda: liar(change)), 60)[0]
            check(r[0] == 1 and "error: --split" in r[2], "%s: %s" % (what, r[2].strip().split("\n")[-1][-140:] if r[0] else "status 0"))

        for k in range(START):
            for value in (0, 1, 255, (1 << 64) - 1):
                r = S.finish(S.start(cmd, 2, lambda p: ["-m", q8, "--tokens", ids, "--exact", "-c", "256", "-t", "2", "-n", "6", "--split-wait", "5"],
                                     lambda: liar(lambda *_: None, lambda i, _, h, b: number(h, value) if i == k else None)), 60)[0]
                check(fine(r) and (r[0] == 1 or value > 0 or k in (2, 3)), "number %d of the start is %d: %s" % (k, value, r[2].strip().split("\n")[-1][-140:] if r[0] else "status 0"))

        def size(by):
            def change(k, _, head, body):
                if k != 2:
                    return None
                body = body + bytes(by) if by > 0 else body[:by]
                return signed(struct.pack("<I", len(body)) + head[4:], body)
            return change
        said("a message that is 4 bytes longer", size(4))
        said("a message that is 64 KiB longer", size(1 << 16))
        said("a message that is 4 bytes shorter", size(-4))
        said("a message that says 4 GiB", lambda k, _, h, b: signed(b"\xff\xff\xff\xff" + h[4:], b) if k == 2 else None)
        said("a message twice", lambda k, _, h, b: (h + b) * 2 if k == 2 else None)
        said("another message's number", lambda k, _, h, b: signed(h[:4] + struct.pack("<I", 7) + h[8:], b) if k == 2 else None)
        said("a message that never comes", lambda k, _, h, b: b"" if k == 2 else None, wait="3")
        said("half a message", lambda k, _, h, b: h + b[:100] if k == 2 else None, wait="3")

        # the worker's start: how many slots the other machine says that it has
        for value in (0, 1, 2, 1 << 32, (1 << 64) - 1):
            x, y = liar(lambda k, kind, head, body: number(head, value) if kind == "least" else None)
            ps = [subprocess.Popen(cmd + ["-m", q8, "-c", "1024", "-t", "1", "--exact", "--slots", "4", "--worker", "--split-wait", "5", "--split", "%d/2:%d" % (p + FIRST, s.fileno())],
                                   pass_fds=[s.fileno()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for p, s in enumerate((x, y))]
            x.close(), y.close()
            ask = W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens(S.IDS[:30])], max_tokens=6))
            for p in ps:
                try:
                    p.stdin.write(ask)               # (one slot takes no second one)
                    p.stdin.flush()
                except OSError:
                    pass
            killed = []
            for p in ps:
                threading.Timer(25, lambda p=p: p.poll() is None and (killed.append(p), p.kill())).start()
            time.sleep(4)
            for p in ps:
                try:
                    p.stdin.close()
                except OSError:
                    pass
            err = ps[0].stderr.read().decode(errors="replace")
            status = ps[0].wait()
            ps[1].wait()
            frames = ps[0].stdout.read()
            check(status in (0, 1) and ps[0] not in killed and frames, "%d slots on the other machine: %d bytes of frames, status %d%s" % (value, len(frames), status, "" if status == 0 else ", " + err.strip().split("\n")[-1][-120:]))
        # a context that another machine has room for: whatever it says, requests of every length end, on a machine that has far more room
        off, ends, n = [], collections.Counter(), 0
        for room in (1, 2, 3, 5, 16, 17, 127, 128, 129, 500, 1 << 31, 1 << 32, 1 << 63):
            for slots in (1, 4):
                x, y = liar(lambda *_: None, lambda k, _, head, body: number(head, room) if k == START - 1 else None)
                asks = b"".join(W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens((S.IDS * 5)[:size])], max_tokens=3, top_n=2), reserved=i % slots) for i, size in enumerate((1, room % 700 + 1, 130, 600)[:slots]))
                r = pair_of(["-m", q8, "-c", "1024", "-t", "2", "--exact", "--slots", str(slots), "--worker", "--split-wait", "5"], x, y, (asks, asks), 2)[0]
                n += 1
                ends["status %d, frames %s" % (r[0], " ".join("%02x:%d" % k for k in sorted(kinds(r[1]).items())))] += 1
                if r[0] not in (0, 1, W.EXIT_WORKER) or "still running" in r[2]:
                    off.append("%d tokens, %d slots: status %d, %s" % (room, slots, r[0], r[2].strip().split("\n")[-1][-160:]))
        check(not off, "%d contexts of another machine, 1 token to more than there is: no signal and no wait%s%s" % (n, "".join("\n       %3d %s" % (v, k) for k, v in ends.most_common()), "".join("\n       " + o for o in off)))

        # four people at once, and false rows in between: their requests end, each for itself or with the engine
        off, ends, n = [], collections.Counter(), 0
        for what in WHAT:
            for seed in range(a.seeds):
                rng = random.Random("four %s %d" % (what, seed))
                make, frm, alone = rows(what, rng), rng.choice((0, 3, 9, 20)), rng.random() < 0.5
                x, y = liar(lambda k, kind, head, body: signed(head, make(len(body) // 4)) if body and (k == frm if alone else k >= frm) else None)
                asks = b"".join(W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens(S.IDS[i:i + 9 * i + 5])], max_tokens=5 + i), reserved=i) for i in range(4))
                r = pair_of(["-m", q8, "-c", "512", "-t", "2", rng.choice(("--exact", "--fast")), "--slots", "4", "--worker", "--split-wait", "5"], x, y, (asks, asks), 3)[0]
                n += 1
                ends["%s, frames %s" % (r[2].strip().split("\n")[-1][:90] if r[0] else "status 0", " ".join("%02x:%d" % x for x in sorted(kinds(r[1]).items())))] += 1
                if r[0] not in (0, 1, W.EXIT_WORKER, EXIT_WRONG) or "still running" in r[2]:
                    off.append("%s, seed %d, from message %d%s: status %d, %s" % (what, seed, frm, " alone" if alone else "", r[0], r[2].strip().split("\n")[-1][-160:]))
        check(not off, "four requests at once, %d lies in another machine's rows: no signal and no wait%s%s" % (n, "".join("\n       %3d %s" % (v, k) for k, v in ends.most_common()), "".join("\n       " + o for o in off)))

        # requests that machine 1's server never got from anybody: the other machines' servers hand on what comes from it
        off, ends, n = [], collections.Counter(), 0
        for seed in range(a.rounds):
            rng = random.Random("frames %d" % seed)
            ids30, few = [W.seg_tokens(S.IDS[:30])], [W.seg_tokens(S.IDS[:3])]
            bases = [(W.T_GENERATE, W.generate_payload(ids30, max_tokens=4)), (W.T_GENERATE, W.generate_payload([W.seg_text(b"abc"), *few], max_tokens=3, top_n=3, bias=[(5, 1.0), (6, -2.0)])),
                     (W.T_GENERATE, W.generate_payload([W.seg_chat(b"Hello!")], max_tokens=2, temp=0.7, seed=9)),
                     (W.T_SCORE, W.score_payload(few, [([], [[W.seg_tokens([4])], [W.seg_text(b"ab")]])])), (W.T_POINT, W.point_payload(few, [[[W.seg_tokens([4])], [W.seg_text(b"ab")]]]))]

            def one():
                kind, body = rng.choice(bases)
                x = rng.random()
                if x < 0.7:
                    return W.frame(kind, W.mutate(rng, body))
                if x < 0.8:
                    return W.frame(rng.choice([0, 2, 3, 0x81, 0x84, 0xFF, kind]), body, reserved=rng.choice([0, 0, 1, 3, 0x8000]))
                if x < 0.9:
                    return W.frame(kind, body, length=rng.choice([0, len(body) - 1, len(body) + 1, W.MAX_PAYLOAD + 1, 0xFFFFFFFF]))
                return rng.randbytes(rng.randint(1, 64))
            false, slots = [one() for _ in range(rng.randint(1, 12))], rng.choice((1, 4))
            right = false if rng.random() < 0.6 else [W.frame(*bases[0])] * 2       # machine 1's own engine gets them too, or goes on as if nothing was
            x, y = S.pair()
            res = pair_of(["-m", q8, "-c", "256", "-t", "1", "--slots", str(slots), "--worker", "--split-wait", "4"], x, y, (b"".join(right), b"".join(false)))
            n += 1
            for i, r in enumerate(res):
                ends["machine %d: status %d" % (i + 1, r[0])] += 1
                if r[0] not in (0, 1, W.EXIT_WORKER) or "still running" in r[2]:
                    off.append("round %d, machine %d: status %d, %s, input %s" % (seed, i + 1, r[0], r[2].strip().split("\n")[-1][-120:], b"".join((right, false)[i]).hex()[:600]))
        check(not off, "%d rounds of false requests from machine 1: no signal and no wait (%s)%s" % (n, ", ".join("%s: %d" % x for x in sorted(ends.items())), "".join("\n       " + o for o in off[:10])))
    print("split, hostile: %s" % ("%d failed" % len(bad) if bad else "nothing that another machine says gets an engine out of its bounds"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
