#!/usr/bin/env python3
"""lost_test.py --elf TOPS_ELF --gpu TIE_GPU [--slots N] MODEL.gguf ...
lost_test.py --elf TOPS_ELF --gpu TIE_GPU --steps FILE ...

A pass that goes to the GPU in two halves, the second of which can't be made, without a GPU (scripts/gpu/test_lost.sh).
The first launches of a pass start while the rest is written (runtime/ops/encoders enc_maybe_split).  When the rest then
has no kernel or no room, the request ends with an error, and the first half is on the GPU.  TIE_GPU is a null build with
-DNULL_FAIL; a copy of it says "no room" right behind the first half.  Per model and mode:

  ends    the first half ends: ERROR 16, and the same worker takes the next request
  stays   it doesn't: ERROR 16 for each request, exit 5, by itself and before another request is there

--steps FILE: every step of the engine that can fail fails once, from its first one on: while it loads, and in two requests, one of
them drawn (its scores are copied out of the card).
  copy     no READY behind it while it loads, but a line that says why, and an exit that isn't 0; in a request ERROR 16 and exit 5;
           nothing more for the GPU, and nothing written where the copy may still be at it
  memory   no READY, the same, or an engine whose answers are those of one that got it all, or errors

--draft FILE: a Qwen4 file with its own draft layer and FILE.ple, TIE_DRAFT=1, three requests of one conversation: each wait of
theirs in turn runs out (the passes, the draft block's, a draft taken back).  ERROR 16, exit 5, and nothing more for the GPU
(gpu/bm/null/family.asm null_asked and the memory it write-protects).
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.dup2(os.memfd_create("fails"), 9)
sys.argv.append("--fails")                  # (gpu_slots_test.Worker hands descriptor 9 on)
import gpu_slots_test as st  # noqa: E402
from fail_test import Fault  # noqa: E402

sys.argv.remove("--fails")


class Half(Fault):
    def half(self, out):
        """enc_maybe_split: behind its call of enc_submit it goes to where it goes when a graph can't be laid out"""
        at, no, submit = (self.sym[x] for x in ("enc_maybe_split", "enc_maybe_split.no", "enc_submit"))
        v, _, data = next(s for s in self.seg if s[0] <= at < s[0] + s[1])
        code = data[at - v:no - v]
        behind = [i + 5 for i in range(len(code) - 5) if code[i] == 0xE8 and at + i + 5 + struct.unpack_from("<i", code, i + 1)[0] == submit]
        assert len(behind) == 1, behind
        i = behind[0]
        self.prog = open(self.write(out, [(self.find("enc_maybe_split", len(code)) + i, b"\xe9" + struct.pack("<i", no - (at + i + 5)))]), "rb").read()
        return out

    def plant(self, out, what):
        """as it was before: nobody waits for the first half (quiet), or a wait that ran out changes nothing (lose)"""
        name, code = {"quiet": ("enc_quiet", b"\xb8\1\0\0\0\xc3"), "lose": ("ops_lose", b"\xc3")}[what]
        return self.write(out, [(self.find(name, 24), code)])


class Loud(st.Worker):
    """a worker that may end before it's ready"""
    def __init__(self, prog, model, mode, more):
        self.err = tempfile.TemporaryFile()
        self.p = subprocess.Popen([prog, "-m", model, "-c", "512", "-t", "1", mode, "--slots", "1", *more, "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.err, pass_fds=[9])
        self.b, self.log = b"", []
        t, _, _ = self.read(300)
        self.up = t == st.READY

    def said(self):
        return os.pread(self.err.fileno(), 1 << 20, 0).decode("utf-8", "replace")


def steps(prog, model, mode, at):
    """each copy (at 16) or each block of memory (at 20) in turn fails -> how many there are, what went wrong"""
    more = ("--ple", model + ".ple") if os.path.exists(model + ".ple") else ()
    ids, wrong, right, n = list(range(20, 60)), [], None, 0

    def go(k):
        os.pwrite(9, bytes(16) + struct.pack("<II", k * (at == 16), k * (at == 20)), 0)
        w = Loud(prog, model, mode, more)
        ends = []
        for temp in (0.0, 0.9) if w.up else ():
            g = {0: st.Got()}
            try:
                w.send(st.gen(0, ids, 3, temp=temp))
                w.take(g, g[0].over)
            except (AssertionError, OSError):
                ends.append("ended")
                break
            ends.append(g[0].error or tuple(g[0].ids))
            if g[0].error == 16:                        # (it ends now)
                break
        left = struct.unpack("<I", os.pread(9, 4, at))[0]
        if w.up and (left or not k):
            rc, _ = w.close()
        else:
            try:
                rc = w.p.wait(5)
            except subprocess.TimeoutExpired:           # it goes on
                rc = w.close()[0] if at == 20 else "none"
                w.p.kill()
        return w, ends, left, rc
    w, right, _, rc = go(0)
    if not w.up:
        return 0, None
    if rc != 0 or any(not isinstance(x, tuple) for x in right):
        return 0, [("as it is", right, rc, w.said()[-300:])]
    while True:
        w, ends, left, rc = go(n + 1)
        if left:                                        # (that many there are not)
            return n, wrong + ([] if ends == right else [(n + 1, ends, "nothing failed")])
        n += 1
        text = w.said()
        if not w.up:
            ok = rc not in (0, 97, "none") and rc > 0 and bool(text.strip())
        elif at == 16:
            ok = ends[-1] == 16 and rc == 5 and ends[:-1] == right[:len(ends) - 1]
        else:
            ok = rc == 0 and all(x == y or isinstance(x, int) for x, y in zip(ends, right)) and len(ends) == 2
        if not ok:
            wrong.append((n, "ready" if w.up else "not ready", ends, rc, text.strip().split("\n")[-1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--elf", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--plant", choices=("quiet", "lose"), help="a copy that does as it did before: every model has to fail")
    ap.add_argument("--draft", action="append", default=[])
    ap.add_argument("--steps", nargs="+", default=[])
    ap.add_argument("models", nargs="*")
    a = ap.parse_args()
    sys.argv.append("--fails")
    n, bad, halves = a.slots, 0, 0
    long = list(range(20, 60))

    def ask(w, reqs):
        got = {s: st.Got() for s in range(len(reqs))}
        w.send(b"".join(st.gen(s, ids, 3) for s, ids in enumerate(reqs)))
        w.take(got, lambda: all(g.over() for g in got.values()))
        return [g.error or "done" for g in got.values()]

    with tempfile.TemporaryDirectory() as td:
        f = Half(a.elf, a.gpu)
        prog = f.half(os.path.join(td, "tie-gpu"))
        if a.plant:
            f.plant(prog, a.plant)
        for m in a.models:
            for mode in ("--exact", "--fast"):
                name = "%s %s" % (os.path.basename(m), mode[2:])
                os.pwrite(9, b"\0", 0)
                try:
                    w = st.Worker(prog, m, n, mode)
                except AssertionError:              # (this mode does without the model)
                    continue
                k = n if w.ready[-2:] == (n, 2) else 1      # (some models run one at a time)
                first, again = ask(w, [long]), ask(w, [long] * k)
                rc, _ = w.close()
                if first == ["done"]:               # (its passes are too short for halves)
                    continue
                ok = first == [16] and again == [16] * k and rc == 0
                w = st.Worker(prog, m, n, mode)
                os.pwrite(9, b"\1", 0)
                try:
                    lost = ask(w, [long] * k)
                except AssertionError:
                    lost = "the worker ended"
                half = os.pread(9, 1, 0) == b"\0"   # the null GPU was asked whether it's over
                os.pwrite(9, b"\0", 0)
                try:
                    end = w.p.wait(5)
                except Exception:                   # it goes on beside the GPU's work
                    w.p.kill()
                    end = "none"
                _, rest = w.close()
                ok = ok and half and lost == [16] * k and end == 5 and not rest
                bad += not ok
                halves += 1
                print("%s  %s: the half ends: %s, %s, exit %d; it stays: %s, %s, exit %s" % ("ok  " if ok else "FAIL", name, first, again, rc,
                      lost, "asked" if half else "NOT ASKED", end), flush=True)
    for m in a.steps:
        prog = a.gpu
        if a.plant:
            f = Half(a.elf, a.gpu)
            prog = f.plant(tempfile.mktemp(), a.plant)
        for mode in ("--exact", "--fast"):
            for at, what in (16, "copy"), (20, "memory"):
                n, wrong = steps(prog, m, mode, at)
                if wrong is None:                       # (this mode does without the model)
                    continue
                bad += bool(wrong) or not n
                print("%s  %s %s: each %s in turn fails, %d of them  %s" % ("FAIL" if wrong or not n else "ok  ", os.path.basename(m), mode[2:], what, n, wrong[:4] or ""), flush=True)
        if a.plant:
            os.unlink(prog)
    for m in a.draft if not a.plant else []:
        os.environ["TIE_DRAFT"] = "1"
        for mode in ("--exact", "--fast"):
            hit, wrong = 0, []
            for k in range(1, 251):
                os.pwrite(9, b"\0", 0)
                w = st.Worker(a.gpu, m, 1, mode, ("--ple", m + ".ple"))
                os.pwrite(9, bytes([k]), 0)
                ids, ends = long[:12], []
                for t in range(3):                  # each goes on from the one before it
                    g = {0: st.Got()}
                    try:
                        w.send(st.gen(0, ids, 4 + t, owner=b"o" * 32))
                        w.take(g, g[0].over)
                    except (AssertionError, OSError):
                        ends.append("ended")
                        break
                    ends.append(g[0].error or "done")
                    if ends[-1] != "done":
                        break
                    ids = ids + g[0].ids + long[t:t + 5 * (t + 1)]
                lost = os.pread(9, 1, 0) == b"\0"
                os.pwrite(9, b"\0", 0)
                if not lost:                        # (that many waits there are not)
                    w.close()
                    if ends != ["done"] * 3:
                        wrong.append((k, ends, "nothing ran out"))
                    break
                hit += 1
                try:
                    end = w.p.wait(5)
                except Exception:
                    w.p.kill()
                    end = "none"
                if ends[-1] != 16 or end != 5:
                    wrong.append((k, ends, end))
            bad += bool(wrong) or not hit
            print("%s  %s %s, drafting: each of %d waits runs out: ERROR 16, exit 5  %s" % ("FAIL" if wrong or not hit else "ok  ", os.path.basename(m), mode[2:], hit,
                  wrong[:3] or ""), flush=True)
        os.environ["TIE_DRAFT"] = "0"
    if not halves and a.models:
        bad += 1
        print("FAIL  no pass went out by halves")
    if a.plant:
        print("lost_test: planted %s: %d of %d found" % (a.plant, bad, halves))
        return not halves or bad != halves
    print("lost_test: %s (%d models and modes)" % ("%d FAILED" % bad if bad else "ok", halves))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
