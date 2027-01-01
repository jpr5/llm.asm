#!/usr/bin/env python3
"""test_early_end.py TIE_GPU FOLDER [options] -- a pass that can't be made whole leaves nothing changed behind it: no GPU.

What recording a graph moves (which part of the scratch the launches write, whose turn it is, which graph is the last good one) has to be as
before when the recording ends early, wherever that is.  TIE_GPU is the container's worker on the tracing NVRM, its op runtime built
with -DOPS_FAIL (scripts/gpu/test_early_end.sh): the n-th operation has no kernel, as in a pass whose shape no kernel takes.

For every family, in exact and in fast mode: a request is told off at its first operation, at its second, and so on to the last one it
records.  Behind each, the next request is answered, and its launches (kernel, grid, arguments) are those that it has in a worker in which
nothing failed.  A family that the engine refuses is said, and which do is written down in REFUSED.

And a prompt with a row that is not finite at the last layer (runtime/ops/finite.inc; here the kernel's answer is planted): the request ends
with "not finite" and no token, and the same prompt after it is read from its first token on, as in a worker that has kept nothing.

And each answer of a request's launches in turn (a token, a draft, that a look at the rows ran) that doesn't come: the request ends with an
error behind the tokens that came, never with another token in its place, and the next one is answered (runtime/ops/pass.inc).

  --only TEXT     models whose name has it
  --step N        every N-th operation (1)
  --jobs N        cases at a time (the CPUs, and 3 GB for each)"""
import argparse
import fcntl
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
sys.argv, ARGS = sys.argv[:1], sys.argv[1:]     # (test_slots reads its own)
import test_edges as edges  # noqa: E402
sys.path.append(os.path.join(edges.TOP, "tests/exact/gpu"))
import test_draft  # noqa: E402
from at_once import at_once  # noqa: E402

READY, TOKEN, DONE, ERROR = 0x81, 0x82, 0x83, 0x84
NOT_FINITE = 15                                 # (server/protocol.go errNotFinite)
QWEN4 = "qwen4-draft"                           # (made by test_draft.py)
DRAFTS = (QWEN4, "synth-q35-27b")               # files with a layer that drafts: their steps record and run graphs of their own
# what no card has run, which the worker refuses for that reason alone
REFUSED = {"exact": ("synth-ink-g3", "synth-ink-gz", "synth-q35-27b", "synth-gm-g16", "synth-gm-g8", "synth-gm-g8q", "synth-gm-a4b", "synth-gm-a4q", "synth-gm-ag", "synth-gm-e2q",
                     "synth-gm-e2b", "synth-mu-mix", "synth-nl-g5", "synth-gh-g4", "synth-gh-g6"),
           "fast": ("synth-q3moe-g4", "synth-q35moe-g4", "synth-gm-ag")}


class Worker:
    def __init__(self, prog, model, mode, d, draft=True):
        fd = os.memfd_create("fails")
        self.at, self.trace = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 16), d + "/trace.bin"      # (not 9 itself: dup2 would leave it to close)
        os.close(fd)
        os.write(self.at, bytes(12))
        self.log = open(d + "/log", "wb+")
        env = {**os.environ, "TIE_FAST" if mode == "fast" else "TIE_EXACT": "t"}
        more = []
        if os.path.basename(model)[:-5] in DRAFTS:
            env["TIE_DRAFT"], more = "1" if draft else "0", ["--ple", model + ".ple"] if os.path.exists(model + ".ple") else []
        self.p = subprocess.Popen([prog, "-m", model, *more, "-c", "256", "-t", "1", "--" + mode, "--slots", "1", "--worker"], cwd=d, env=env, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.log, preexec_fn=lambda: os.dup2(self.at, 9), close_fds=False)
        self.ready = self.read()[0] == READY

    def read(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            return None, b""
        n, _, t, _ = struct.unpack("<IBBH", h)
        return t, self.p.stdout.read(n)

    def ask(self, n, ids, most=3, lost=0, mute=0):
        """a request whose n-th operation fails (0: none), whose first chunk has a lost row, or whose mute-th answer doesn't come: (its last frame's kind, how many operations were counted, its launches)"""
        os.pwrite(self.at, struct.pack("<III", n, lost, mute), 0)
        self.why, self.tokens = None, 0
        was = os.path.getsize(self.trace)
        body = struct.pack("<IIffQIIII", 1 | 4, most, 0.0, 0.95, 1, 1, 0, 1, len(ids)) + struct.pack("<%dI" % len(ids), *ids)
        self.p.stdin.write(struct.pack("<IBBH", len(body), 1, 1, 0) + body)
        self.p.stdin.flush()
        t = 0
        while t not in (DONE, ERROR, None):
            t, body = self.read()
            self.tokens += t == TOKEN
        self.why = struct.unpack_from("<I", body)[0] if t == ERROR and len(body) >= 4 else None
        left, _, self.mute = struct.unpack("<III", os.pread(self.at, 12, 0))
        return t, n - left, launches(self.trace, was)

    def close(self):
        self.p.stdin.close()
        self.p.wait(60)
        self.p.stdout.close()
        self.log.close()
        os.close(self.at)


def launches(trace, at):
    with open(trace, "rb") as f:
        f.seek(at)
        b = f.read()
    at, out = 0, []
    while at < len(b):
        if len(b) - at < (16 + 1024 if b[at:at + 1] == b"L" else 32):   # (behind an error the engine reads its known prompt, prove.inc: it is still writing this one)
            break
        if b[at:at + 1] == b"L":
            q, c = struct.unpack_from("<64I", b, at + 16), b[at + 16 + 256 + 0x160:at + 16 + 256 + 0x260]
            out.append((q[48], q[12:15], c))    # the kernel, its grid, its arguments
            at += 16 + 1024
        else:
            at += 32 + (4 * struct.unpack_from("<Q", b, at + 8)[0] if b[at:at + 1] == b"S" else 0)
    return out


def case(prog, folder, name, mode, step):
    long, short = list(range(300, 348)), list(range(310, 330))
    with tempfile.TemporaryDirectory() as d:
        w = Worker(prog, "%s/%s.gguf" % (folder, name), mode, d)
        if not w.ready:
            w.close()
            return (None if name in REFUSED[mode] else False), "the engine refuses it"
        whole = [w.ask(1 << 30, x) for x in (long, short, long, short)]
        want, ops, plain = whole[3][2], whole[2][1], None
        if [x[0] for x in whole] != [DONE] * 4 or not want or not ops:     # (no operations: the worker doesn't read what is planted)
            w.close()
            return False, "without a fault: %s, %d operations" % ([x[0] for x in whole], ops)
        kernels = lambda x: [y[:2] for y in x]
        if name in DRAFTS:                          # an operation of the drafts' own graphs without a kernel: the engine goes on without drafts
            os.mkdir(d + "/plain")
            p = Worker(prog, "%s/%s.gguf" % (folder, name), mode, d + "/plain", False)
            two, three, plain = [kernels(p.ask(1 << 30, *x)[2]) for x in ((long, 2), (long, 3), (short,))]
            one = three[len(two):]                  # what a written token takes, whole
            p.close()
            w.ask(1, long)                          # and each time one that failed goes before, so that the drafting step has to record the
            ops = w.ask(1 << 30, long)[1]           # decode graphs anew
        wrong, told = [], 0
        for n in range(1, ops + 1, step):
            if plain:
                w.ask(1, long)
            t, _, had = w.ask(n, long)
            if t is None:
                wrong.append((n, "the worker ended"))
                break
            told += t == ERROR or bool(plain) and t == DONE
            if plain and t == DONE and not any(kernels(had)[i:i + len(one)] == one for i in range(len(had))):
                wrong.append((n, "an answer of %d launches, and no token of it was written by a whole graph" % len(had)))
            t, _, got = w.ask(0, short)
            if t is None:
                wrong.append((n, "the next request: the worker ended"))
                break
            other = [i for i, (x, y) in enumerate(zip(want, got)) if x != y]
            if t != DONE:
                wrong.append((n, "the next request: " + hex(t)))
            elif plain and kernels(got) == plain:
                w.close()                           # (it drafts no more)
                w = Worker(prog, "%s/%s.gguf" % (folder, name), mode, d)
                w.ask(0, long)
            elif other or len(want) != len(got):
                wrong.append((n, "%d launches, not %d" % (len(got), len(want)) if len(want) != len(got) else "launch %d is another one, and %d more" % (other[0], len(other) - 1)))
        else:
            for ids, was in () if plain else ((long, None), (long, whole[2][2]), (short, want)):      # a lost row, then what goes behind it
                t, _, got = w.ask(0, ids, lost=was is None)
                if was is None and (t, w.why, w.tokens) != (ERROR, NOT_FINITE, 0):
                    wrong.append(("a lost row", "%s, reason %s, %d tokens" % (hex(t or 0), w.why, w.tokens)))
                if was is None and w.ask(0, [])[0] != ERROR:        # (nothing is asked: behind the known prompt, which the engine reads now, gpu/bm/prove.inc)
                    wrong.append(("behind a lost row", "the worker ended, or it answers an empty prompt"))
                    break
                if was is not None and (t != DONE or got != was):
                    wrong.append(("behind a lost row", "%s, %d launches, not %d or others" % (hex(t or 0), len(got), len(was))))
        n = said = 0
        while not wrong:
            n += 1
            t, _, _ = w.ask(0, long, mute=n)
            if w.mute != 0xffffffff:                # (behind the last one)
                break
            if (t, w.tokens < 3, w.why != NOT_FINITE) != (ERROR, True, True):
                wrong.append(("answer %d didn't come" % n, "%s, reason %s, %d tokens" % (hex(t or 0), w.why, w.tokens)))
            said += 1
            t, _, got = w.ask(0, short)
            if t != DONE or not plain and got != want:
                wrong.append(("behind answer %d, which didn't come" % n, "%s, %d launches, not %d or others" % (hex(t or 0), len(got), len(want))))
        if not wrong and said < 2:                  # (a look or a second token, and the prompt's own, which can be the last)
            wrong.append(("answers", "%d" % said))
        t = w.ask(1, long, 0)[0] if not wrong else ERROR    # max_tokens 0: the prompt alone, and it wasn't read
        if t != ERROR:
            wrong.append((1, "a request for the prompt alone: %s" % (hex(t) if t else "the worker ended")))
        w.close()
        ok = not wrong and told == len(range(1, ops + 1, step)) and name not in REFUSED[mode]
        return ok, "%d operations, %d told off, %d answers missed, the next request's %d launches%s" % (ops, told, said, len(want), " as without" if not wrong else ": WRONG behind %d of them: %s" % (len(wrong), wrong[:3]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prog", type=os.path.abspath)
    ap.add_argument("folder", type=os.path.abspath)
    ap.add_argument("--only", default="")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=at_once(3))
    a = ap.parse_args(ARGS)
    names = [n for n in edges.FAMILY + edges.DENSE if a.only in n]
    edges.make(a.folder, names)
    if a.only in QWEN4:
        names.append(QWEN4)
        test_draft.save("%s/%s.gguf" % (a.folder, QWEN4))
    bad = 0
    with ThreadPoolExecutor(a.jobs) as pool:
        jobs = [(n, m, pool.submit(case, a.prog, a.folder, n, m, a.step)) for n in names for m in ("exact", "fast")]
        for n, m, j in jobs:
            ok, says = j.result()
            bad += ok is False
            print("%s  %s, %s: %s" % ("FAIL" if ok is False else "ok  " if ok else "--  ", n, m, says), flush=True)
    print("test_early_end: %s" % ("FAILED" if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
