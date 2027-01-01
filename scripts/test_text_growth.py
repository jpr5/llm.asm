#!/usr/bin/env python3
"""test_text_growth.py --bin PROGRAM [--run CMD] [--only WORD] [--show] MODEL..
How an engine's work grows with a request before its model runs: texts of a shape through each tokenizer (a small file of each family),
and requests made of many small parts, each at a quarter, half and all of the largest size.  The engine's own processor time is counted,
not the clock's.  Red where four times the text takes far more than four times the time (a square takes sixteen), where the largest
takes longer than an engine may keep its other requests waiting, or where the engine doesn't answer the request behind it.
make test-text-growth-x86, -a64 and -mac (tie-metal without a GPU).  Another shape: a line in TEXTS or PARTS."""
import argparse
import ctypes
import os
import random
import re
import struct
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "aarch64", "tests")]
import worker_test as W                                 # noqa: E402
from test_jgram_growth import SMALL, STEEP              # noqa: E402

FULL = (1 << 20) - 256      # the largest request to so small a context (limits.inc, REQ_LEAST), and room for a frame's head
LONG = 2.0                  # seconds of processor time that the largest may take

R = random.Random(36)
WORDS = " ".join("".join(R.choice("etaoinshrdlu") for _ in range(R.randint(1, 9))) for _ in range(FULL // 5)).encode()
BYTES = R.randbytes(FULL)


def again(piece):
    return lambda n: (piece * (n // len(piece) + 1))[:n // len(piece) * len(piece)]


TEXTS = {name: again(p if isinstance(p, bytes) else p.encode()) for name, p in {
    "one letter": "a", "two letters": "ab", "capitals": "A", "a capital in each word": "Aa", "a letter without case, and a capital": "\u4e2dA", "marks": "e\u0301",
    "marks alone": "\u0301", "CJK": "\u4e2d\u6587", "kana": "\u3042", "emoji": "\U0001f600", "spaces": " ", "tabs": "\t", "line ends": "\n", "CR": "\r", "line ends and spaces": "\n ",
    "spaces and a line end": "       \n", "spaces before a word": "        a", "digits": "1", "digits and spaces": " 1", "punctuation": "!", "punctuation and letters": "!a",
    "punctuation and line ends": "!\n", "slashes": "/", "apostrophes": "'", "contractions": "'s", "words with contractions": "it's we'll ", "what looks like a special token": "<|im_start|>",
    "what looks like a picture": "<image>", "the character for a space": "\u2581", "controls": "\x01", "a control between letters": "a\x01", "bytes that go on": b"\x80",
    "bytes that begin": b"\xc2", "bytes that begin, and spaces": b"\xc2 ", "characters cut short": b"\xe4\xb8"}.items()}
TEXTS.update({
    "words": lambda n: WORDS[:n], "random bytes": lambda n: BYTES[:n],
    "a letter without case, then capitals": lambda n: "\u4e2d".encode() + b"A" * (n - 3),
    "a word, then spaces": lambda n: b"a" + b" " * (n - 1),
    "spaces, then a word": lambda n: b" " * (n - 1) + b"a",
    "a line end, then spaces, then a word": lambda n: b"\n" + b" " * (n - 2) + b"a",
    "punctuation, then a word": lambda n: b"!" * (n - 1) + b"a"})


def many(piece, room=FULL):
    return lambda n: [piece] * (n // len(piece))


ONE, EMPTY = W.seg_tokens([5]), W.seg_text(b"")
CTX = 1 << 20               # room for a token a byte: a text that doesn't fit isn't read to its end
END = struct.pack("<II", 99, 0)                 # no kind of segment: the engine reads all that is before it, refuses, and computes no model


def generate(parts):
    return W.frame(W.T_GENERATE, W.generate_payload(parts + [END], max_tokens=1))


PARTS = {                   # what one request is made of -> a frame
    "texts of nothing": lambda n: generate(many(EMPTY)(n)),
    "texts of a letter": lambda n: generate(many(W.seg_text(b"a"))(n)),
    "single tokens": lambda n: generate(many(ONE)(n)),
    "biases of one token": lambda n: W.frame(W.T_GENERATE, W.generate_payload([ONE], max_tokens=1, bias=[(5, 1.0)] * (n // 8))),
    "a SCORE of many groups": lambda n: W.frame(W.T_SCORE, W.score_payload([ONE], [([ONE], [[ONE], [ONE]])] * (n // 60))),
    "a SCORE of many candidates": lambda n: W.frame(W.T_SCORE, W.score_payload([ONE], [([ONE], [[ONE]] * (n // 20))])),
    "a POINT of many marks": lambda n: W.frame(W.T_POINT, W.point_payload([ONE], [[[ONE]] * (n // 20)])),
    "no request": lambda n: W.frame(0x55, b"a" * n),
}


def is_text(b):
    try:
        return bool(b.decode() or 1)
    except UnicodeDecodeError:
        return False


def wide(model, folder):
    """-> a copy of the file whose context is CTX (a small file's own is short, and an engine takes no longer one)"""
    data = open(model, "rb").read()
    data, n = re.subn(rb"([._]context_length\x04\0\0\0)....", lambda m: m[1] + struct.pack("<I", CTX), data, flags=re.S)
    if not n:
        sys.exit("test_text_growth.py: %s doesn't say its context" % model)
    path = os.path.join(folder, os.path.basename(model))
    with open(path, "wb") as f:
        f.write(data)
    return path


def mac_busy(pid):
    """a Mac's: the processor time of all of a program's threads, in ns (proc_pid_rusage; its unit is the clock's)"""
    lib, info, base = ctypes.CDLL(None), (ctypes.c_uint64 * 64)(), (ctypes.c_uint32 * 2)()
    if lib.proc_pid_rusage(pid, 0, info) or lib.mach_timebase_info(base):
        sys.exit("test_text_growth.py: no processor time of %d" % pid)
    return (info[2] + info[3]) * base[0] // base[1]             # (behind the 16 bytes of ri_uuid: ri_user_time, ri_system_time)


class Engine(W.Worker):
    def busy(self):
        if sys.platform == "darwin":
            return mac_busy(self.p.pid)
        took = 0                                                # (each one's first thread: the others compute the model)
        for pid in (str(self.p.pid), *open("/proc/%d/task/%d/children" % (self.p.pid, self.p.pid)).read().split()):    # (spark.py's engine is its child)
            with open("/proc/%s/schedstat" % pid) as f:
                took += int(f.read().split()[0])
        return took

    def took(self, data):
        """-> the seconds, and how it ended"""
        t = self.busy()
        self.send(data)
        r = self.result()
        return (self.busy() - t) / 1e9, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True); ap.add_argument("--run", default=""); ap.add_argument("--only", default=""); ap.add_argument("--show", action="store_true")
    ap.add_argument("--ctx", type=int, default=CTX, help="the most tokens that this engine has room for (a GPU's): a text may be longer, and is refused then")
    ap.add_argument("--no-model", action="store_true", help="a GPU's engine without the GPU: the request behind may get an error for an answer, but gets one")
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    if sys.platform != "darwin" and not os.path.exists("/proc/self/schedstat"):
        sys.exit("test_text_growth.py: this needs a Mac, or Linux, which says how long a program has run (/proc/PID/schedstat)")
    bad, rows = 0, []
    path, *more = a.bin.split()
    cfg = types.SimpleNamespace(run=a.run.split(), bin=os.path.abspath(path), engine_args=more, threads=2, timeout=600, models=".")
    folder = tempfile.TemporaryDirectory()
    for i, model in enumerate(a.models):
        model = wide(model, folder.name)
        name = os.path.basename(model)[:-5]
        e = Engine(cfg, model, ctx=a.ctx); f = e.read_frame()
        if f is None or f[0] != W.T_READY:
            print("FAIL %s: no engine" % name); bad += 1
            continue
        if f[0] == W.T_READY and struct.unpack_from("<I", f[1], 8)[0] < a.ctx:
            print("FAIL %s: a context of %d tokens" % (name, struct.unpack_from("<I", f[1], 8)[0])); bad += 1
        shapes = [(k, lambda n, m=m: generate([W.seg_text(m(n))])) for k, m in TEXTS.items()]
        for what, make in shapes + (list(PARTS.items()) if i == 0 else []):         # (the frames are read by the same code for every family)
            if a.only not in what:
                continue
            frames, times = [make(FULL // d) for d in (4, 2, 1)], [LONG * 9] * 3
            for _ in range(3):                                  # (a time says something only if it stays: another program on the machine)
                got = []
                for f in frames:                                # (not the largest one where half of it takes too long already)
                    got.append(got[-1] if got and got[-1][0] > LONG or got and got[-1][1]["kind"] == "eof" else e.took(f))
                times, said = [min(t, g[0]) for t, g in zip(times, got)], got[-1][1]
                steep = times[2] / max(times[0], SMALL / 4) if times[2] > SMALL else 0
                if times[2] <= LONG and steep <= STEEP or times[2] > 4 * LONG or said["kind"] == "eof":
                    break
            after = e.took(W.frame(W.T_GENERATE, W.generate_payload([ONE], max_tokens=1)))[1]
            wrong = times[2] > LONG or steep > STEEP or said["kind"] != "error" or after["kind"] not in (("done", "error") if a.no_model else ("done",))
            if a.ctx == CTX and what in TEXTS and "too long" in said.get("msg", "") and is_text(TEXTS[what](FULL)):
                print("FAIL %s: %s: the text wasn't read to its end: %s" % (name, what, said["msg"])); bad += 1
            bad += wrong
            rows.append((times[2], name, what))
            if wrong or a.show:
                print("%s %-16s %-44s %s ms%s  %s%s" % ("FAIL" if wrong else "ok  ", name, what, " ".join("%8.2f" % (t * 1e3) for t in times), ", %.1f times" % steep if steep else "",
                      said.get("msg", said["kind"]), "" if a.no_model or after["kind"] == "done" else ", and the request behind it: %s" % after["kind"]), flush=True)
            if after["kind"] == "eof":
                e = Engine(cfg, model, ctx=a.ctx); e.read_frame()
        e.close_stdin(); e.p.wait()
    rows.sort(reverse=True)
    print("test_text_growth: %d shapes, the slowest %s; %d wrong" % (len(rows), ", ".join("%.0f ms (%s, %s)" % (t * 1e3, n, w) for t, n, w in rows[:3]), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
