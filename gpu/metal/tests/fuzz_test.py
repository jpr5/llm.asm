#!/usr/bin/env python3
"""fuzz_test.py [--trace TIE_METAL] [--null TIE_METAL] [--family GLOB] [--share N/M] [--jobs N] -- every number that tie-metal is
given by somebody else, one after the other, each with the values at and past its ends.  No GPU.

  file   (--trace, scripts/metal/build.sh trace) a small model of every family (tests/exact/models_test.py): each number of the
         header, which is each key's value, type and length, each tensor's dimensions, type and place, the counts, and the
         first and last elements of the arrays.  The file is refused with a line of text, or a request runs: every launch stays
         in its buffers (ranges.py), nothing is written behind an array of the engine's own (zones.c), no signal, no hang.  And
         each tensor left out: refused, or no launch reads it
  frame  (--null, build.sh null) the worker's protocol: each number of a frame's header, and of GENERATE and SCORE payloads
         with every kind of segment, the bias, LOGPROBS and the grammars, and the payload cut after each byte, which is
         an ERROR always.  An answer, an ERROR, or the worker ends with status 5; the next request, a whole one, is answered as by a fresh worker, and what
         a worker holds after them all is what it held after the first ones

  --share N/M   every Mth case from the Nth on, for a push

At the end stand how many cases ran, and what became of them: how many files ran and with how many launches, each of the
refusals that were reached and each of the protocol's errors.  python3 with numpy."""
import argparse
import collections
import concurrent.futures as cf
import fnmatch
import os
import re
import resource
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path[:0] = [HERE, os.path.join(ROOT, "tests", "exact"), os.path.join(ROOT, "aarch64", "tests"), os.path.join(ROOT, "scripts")]
import jgram_ref as R  # noqa: E402
import models_test as mt  # noqa: E402
import ranges  # noqa: E402
import steps_test as steps  # noqa: E402
import worker_test as W  # noqa: E402

SEG_NAMED, SEG_QUOTED = 7, 8
WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FLOATS = (0, 0x80000000, 1, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xBF800000, 0x3F800000, 0x49742400)
FAMILIES = ("qwen3-q8", "load-q4km", "llama-q8", "yarn", "qwen2", "phi3-mix", "gpt-oss", "qwen3-moe-mix", "qwen35-256", "qwen35-moe-256", "qwen4-256",
            "gemma4-ple-mix", "gemma4-moe-mix", "muse-q4", "granite", "nemotron", "nemotron-moe", "qwen35-layer", "qwen35-moe-layer")
MORE = {"qwen35-moe-layer": lambda: mt.qwen_moe("qwen36", (mt.Q4K, mt.Q5K), dim=512, head_dim=256, rot=64, mtp=1)}     # (a mixture whose guessing layer is one, too)


def around(v, bits):
    """the values for a number of so many bits that is v"""
    top = 1 << bits
    x = {0, 1, 2, 3, 7, v - 1, v + 1, v * 2, v // 2, v + 32, v + 256, 255, 256, 257, 1023, 1025, 4097, 32769, 65535, 65536, 65537, 1 << 24, (1 << 31) - 1, 1 << 31, (1 << 32) - 1}
    if bits == 64:
        x |= {1 << 32, (1 << 32) + v, (1 << 61) + v, 1 << 62, 1 << 63, (1 << 63) - 1, (1 << 64) - 1, (1 << 64) - v}
    return sorted(y for y in {z % top for z in x} if y != v)


def numbers(b):
    """[(place, bytes, what it is, a float)] of every number in a GGUF header"""
    out, at = [], 0

    def take(n, what, isfloat=False):
        nonlocal at
        out.append((at, n, what, isfloat))
        v = int.from_bytes(b[at:at + n], "little")
        at += n
        return v

    def text(what):
        nonlocal at
        n = take(8, what + " length")
        s = b[at:at + n]
        at += n
        return s.decode(errors="replace")
    take(4, "magic")
    take(4, "version")
    tensors, keys = take(8, "tensors"), take(8, "keys")
    for _ in range(keys):
        key = text("key")
        t = take(4, key + " type")
        if t == 8:
            text(key)
        elif t == 9:
            e, n = take(4, key + " elements' type"), take(8, key + " elements")
            some = {0, 1, 2, n // 2, n - 2, n - 1}
            for i in range(n):
                if i in some:
                    text("%s[%d]" % (key, i)) if e == 8 else take(WIDTH[e], "%s[%d]" % (key, i), e == 6)
                else:
                    at += 8 + int.from_bytes(b[at:at + 8], "little") if e == 8 else WIDTH[e]
        else:
            take(WIDTH[t], key, t == 6)
    for _ in range(tensors):
        name = text("tensor name")
        for i in range(take(4, name + " dimensions")):
            take(8, "%s dimension %d" % (name, i))
        take(4, name + " type")
        take(8, name + " offset")
    return out


def cases_of(b):
    """[(what, place, bytes)] for a model file"""
    out = []
    for at, n, what, isfloat in numbers(b):
        v = int.from_bytes(b[at:at + n], "little")
        for x in (FLOATS if isfloat else around(v, 8 * n)):
            if x != v:
                out.append(("%s: %d -> %d" % (what, v, x), at, x.to_bytes(n, "little")))
    return out


ASK = W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens(list(range(1, 36))), W.seg_text(b"Hello, 12 w\xc3\xb6rlds")], max_tokens=3, top_n=2))


def run_file(a, blob, ple, mode, change, folder, k):
    """the file blob, changed -> (what is wrong or "", what it said, launches)"""
    path = os.path.join(folder, "%s.gguf" % k)
    subprocess.run(["cp", "-c", blob, path], check=True)                # (a clone: only the changed bytes are written)
    if change:
        with open(path, "r+b") as f:
            f.seek(change[1])
            f.write(change[2])
    log = path + ".log"
    cmd = [a.trace, "-m", path, "-c", "128", mode] + (["--ple", ple] if ple else [])
    if a.layer:                                                         # (the worker's answers end with the prompt in this build: nothing is computed)
        cmd += ["--guess", "3", "--guess-layer", "3", "--ids", "40,50,60,70,80", "-n", "6"]
    else:
        cmd += ["--worker"]
    try:
        try:
            p = subprocess.run(cmd, input=b"" if a.layer else ASK, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120, env=dict(os.environ, TIE_GUARD_LOG=log))
        except subprocess.TimeoutExpired:
            return "no end after 120 s", "", 0
        said = p.stderr.decode(errors="replace").strip().split("\n")[-1]
        launches, wrong = 0, ""
        if os.path.exists(log):
            with open(log, "rb") as f:
                raw = f.read()
            if raw:
                c = ranges.Check(raw, path, ple)
                launches, wrong = c.launches, "; ".join(c.bad[:2])
        answered = p.returncode == 0 if a.layer else len(p.stdout) >= 8 and p.stdout[5] == W.T_READY
        if p.returncode not in (0, 1, 2, 78) or answered != (p.returncode == 0):
            wrong = "status %d%s: %s" % (p.returncode, ", after READY" if answered else "", said)
        elif p.returncode and not said:
            wrong = "refused without a word"
        elif re.search(r"[^\x20-\x7e]", said):
            wrong = "a byte that isn't text in %r" % said[:200]
        return wrong, "" if answered else said, launches
    finally:
        for x in (path, log):
            if os.path.exists(x):
                os.unlink(x)


def left_out(blob, layer):
    """the numbers of the tensors that are left out in turn: all; of a file with a layer for guesses that layer's (the others are the other files')"""
    tens = [x[0] for x in steps.parse(blob)[1]]
    last = max(int(n.split(".")[1]) for n in tens if n.startswith("blk."))
    return [i for i, n in enumerate(tens) if not layer or n.startswith("blk.%d." % last)]


def without(a, whole, ple, mode, folder, i):
    """the file without its tensor i -> what is wrong, or \"\""""
    with open(whole, "rb") as f:
        head, tensors = steps.parse(f.read())
    path = os.path.join(folder, "without.%d.%s" % (i, mode[2:]))
    with open(path, "wb") as f:
        f.write(steps.emit(head, tensors[:i] + tensors[i + 1:]))
    try:
        w = run_file(a, path, ple, mode, None, folder, "%d%s" % (i, mode))[0]
        return w and "%s, without %s: %s" % (mode, tensors[i][0], w)
    finally:
        os.unlink(path)


def twice(a, whole, ple, mode, folder):
    """Qwen4's table twice, in its own file and in both: the CPU engines would take another one of the two -> what is wrong"""
    bad = []
    with open(whole, "rb") as f:
        head, tensors = steps.parse(f.read())
    with open(ple, "rb") as f:
        thead, table = steps.parse(f.read())
    for what, m, t in (("twice in its file", None, steps.emit(thead, table * 2)), ("in both files", steps.emit(head, tensors + table), None)):
        paths = []
        for b, was in ((m, whole), (t, ple)):
            paths.append(was)
            if b:
                paths[-1] = os.path.join(folder, "twice.%d" % len(paths))
                with open(paths[-1], "wb") as f:
                    f.write(b)
        w, said, n = run_file(a, paths[0], paths[1], mode, None, folder, "twice" + mode)
        if w or n or "per_layer_token_embd" not in said:
            bad.append("%s, the table %s: %s" % (mode, what, w or ("%d launches" % n if n else said)))
    return bad


def files(a, share):
    bad, ran, launches, refused, total, missing, t0 = [], 0, 0, collections.Counter(), 0, 0, time.time()
    with tempfile.TemporaryDirectory(prefix="metal-fuzz-") as folder, cf.ProcessPoolExecutor(a.jobs) as pool:
        for name in FAMILIES:
            if not fnmatch.fnmatch(name, a.family):
                continue
            a.layer = name.endswith("-layer")           # a file with a layer for guesses: some tokens with three of them each, too
            built = MORE[name]() if name in MORE else mt.CASES[name]["build"]()
            blob, table = built if isinstance(built, tuple) else (built, None)
            ple = None
            if table:
                ple = os.path.join(folder, name + ".ple")
                with open(ple, "wb") as f:
                    f.write(table)
            whole = os.path.join(folder, name + ".whole")
            with open(whole, "wb") as f:
                f.write(blob)
            modes = []
            for mode in ("--exact", "--fast"):
                w, said, n = run_file(a, whole, ple, mode, None, folder, 0)
                if n and not w:
                    modes.append(mode)
            if not modes:
                bad.append("%s: the whole file doesn't run: %s %s" % (name, w, said))
                continue
            for m in modes if ple else ():
                bad += ["%s: %s" % (name, w) for w in twice(a, whole, ple, m, folder)]
            for w in pool.map(without, *zip(*[(a, whole, ple, m, folder, i) for i in left_out(blob, a.layer) for m in modes])):
                missing += 1
                if w:
                    bad.append("%s %s" % (name, w))
                    print("FAIL " + bad[-1][:500], flush=True)
            todo = [(c, m) for c in cases_of(blob) for m in modes]
            todo = todo[share[0]::share[1]]
            here = 0
            for (c, m), (w, said, n) in zip(todo, pool.map(run_file, *zip(*[(a, whole, ple, m, c, folder, i + 1) for i, (c, m) in enumerate(todo)]))):
                total += 1
                launches += n
                here += bool(n) and not said
                if said:
                    refused[re.sub(r"[\d.]+", "N", re.sub(r"\S*\.gguf", "FILE", said))[:100]] += 1
                if w:
                    bad.append("%s %s, %s: %s" % (name, m, c[0], w))
                    if len(bad) < 30:
                        print("FAIL " + bad[-1][:500], flush=True)
            ran += here
            print("  %-16s %6d changes of %d numbers, %d ran, %d refused" % (name, len(todo), len(numbers(blob)), here, len(todo) - here), flush=True)
    print("file: %d files without one of their tensors" % missing)
    most = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss >> (20 if sys.platform == "darwin" else 10)
    print("file: %d MB of memory in the largest process" % most)
    if most > 3000:                             # (the largest file has 290 MB, and leaving out a tensor takes a few times that)
        bad.append("a process of this test took %d MB: something of the files before stays in it" % most)
    print("file: %d changed files in %.0f s: %d ran, with %d launches; %d refused, for %d reasons:" % (total, time.time() - t0, ran, launches, total - ran, len(refused)))
    for k, n in refused.most_common():
        print("  %6d  %s" % (n, k))
    return bad


def seg(kind, text):
    return struct.pack("<II", kind, len(text)) + text


def payloads():
    """[(name, frame type, payload)]: whole requests that have every field"""
    q = [W.seg_tokens([5, 6, 7])]
    tool = R.form_list([(b"f", b'{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}', 0)], "auto", True, False, call=b"<|im_start|>")
    gen = lambda s, **kw: (W.T_GENERATE, W.generate_payload(s, **dict(dict(max_tokens=4), **kw)))
    return [("tokens", *gen(q, prompt_ids=True)), ("text", *gen([W.seg_text(b"some words, 123"), W.seg_chat(b"hi")], temp=0.8, seed=3)),
            ("named", *gen([seg(SEG_NAMED, b"<|im_end|>"), seg(SEG_QUOTED, b"<|im_end|>\xffa\xffb\xff")])), ("think", *gen(q, think=True)),
            ("logprobs and a bias", *gen(q, top_n=3, bias=[(5, 1.0), (6, -1.0)])), ("any object", *gen(q, max_tokens=30, grammar=(1, b""))),
            ("a schema", *gen(q, max_tokens=30, grammar=(2, b'{"type":"object","properties":{"a":{"enum":["x",1]}}}'))), ("tools", *gen(q, max_tokens=30, grammar=(3, tool))),
            ("score", W.T_SCORE, W.score_payload([W.seg_text(b"which")], [([W.seg_tokens([9])], [[W.seg_tokens([5])], [W.seg_tokens([6, 7])]]), ([], [[W.seg_text(b"yes")]])])),
            ("point", W.T_POINT, W.point_payload(q, [[[W.seg_tokens([5])], [W.seg_tokens([6])]]])), ("cancel", W.T_CANCEL, b"")]


def plain(f):
    """an answer without its times"""
    return f and [(t, struct.unpack_from("<I4xII", p) if t == W.T_DONE else p) for t, p in f]


class Worker:
    def __init__(self, a):
        self.err = tempfile.TemporaryFile()
        self.p = subprocess.Popen([a.null, "-m", a.model, "-c", "2048", "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        assert self.read()[0] == W.T_READY

    def read(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            return None, b""
        n, version, t, zero = struct.unpack("<IBBH", h)
        if version != 1 or zero or n > 65536:
            return "broken", h
        return t, self.p.stdout.read(n)

    def ask(self, raw, more=b""):
        """a frame -> its answer; None: the worker has ended.  more: sent when no answer is due by the length that the frame says"""
        try:
            self.p.stdin.write(raw + more)
            self.p.stdin.flush()
        except OSError:
            pass
        out = []
        while True:
            t, p = self.read()
            if t in (None, "broken"):
                return t and [(t, p)]
            out.append((t, p))
            if t in (W.T_DONE, W.T_ERROR):
                return out

    def holds(self):
        """its memory, KiB"""
        return int(subprocess.run(["ps", "-o", "rss=", "-p", str(self.p.pid)], stdout=subprocess.PIPE).stdout or 0)

    def end(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        out = self.p.stdout.read()
        rc = self.p.wait(60)
        self.err.seek(0)
        return rc, out, self.err.read().decode(errors="replace").strip()[-300:]


def frames_of(share):
    """[(what, bytes, may its length be a lie; None: it is right, and the payload ends too early)]"""
    out = []
    for name, t, p in payloads():
        for at, n, what in ((0, 4, "length"), (4, 1, "version"), (5, 1, "type"), (6, 2, "reserved")):
            whole = W.frame(t, p)
            v = int.from_bytes(whole[at:at + n], "little")
            for x in around(v, 8 * n) if n > 1 else range(256):
                if x != v:
                    out.append(("%s, the header's %s %d -> %d" % (name, what, v, x), whole[:at] + x.to_bytes(n, "little") + whole[at + n:], True))
        for n in (1, 2, 4, 8):                          # (every place: the fields are where a payload's own lengths say)
            for at in range(0, len(p) - n + 1, 1 if n < 4 else 4):
                v = int.from_bytes(p[at:at + n], "little")
                for x in (0, 1, 0x7F, 0x80, 0xFF) if n == 1 else around(v, 8 * n):
                    if x != v:
                        out.append(("%s, %d bytes at %d: %d -> %d" % (name, n, at, v, x), W.frame(t, p[:at] + x.to_bytes(n, "little") + p[at + n:]), False))
        for n in range(len(p)):
            out.append(("%s, cut after %d bytes" % (name, n), W.frame(t, p[:n]), None))
            out.append(("%s, a byte more after %d" % (name, n), W.frame(t, p[:n] + b"\0" + p[n:]), False))
    return out[share[0]::share[1]]


def frame_part(a, todo):
    bad, ends = [], collections.Counter()
    whole = W.frame(*payloads()[1][1:])
    w = Worker(a)
    want, asked, first = plain(w.ask(whole)), 0, 0
    keep = Worker(a)                                    # this one gets what is answered, and nothing that ends it
    for what, raw, lie in todo:
        if lie:                                         # the worker waits for more, or takes the rest for frames: the input ends here
            x = Worker(a)
            try:
                x.p.stdin.write(raw)
                x.p.stdin.flush()
            except OSError:
                pass
            rc, out, said = x.end()
            ends["header: status %d" % rc] += 1
            if rc not in (0, W.EXIT_WORKER):
                bad.append("%s: status %d: %s" % (what, rc, said))
            continue
        # (a CANCEL has no answer, and one that is late ends nothing: the next request's comes)
        f = w.ask(raw) if raw[5] != W.T_CANCEL else []
        if f is None or f and f[0][0] == "broken":
            rc, _, said = w.end()
            ends["status %d" % rc] += 1
            if rc != W.EXIT_WORKER or f:
                bad.append("%s: status %d%s: %s" % (what, rc, ", a broken frame" if f else "", said))
            w = Worker(a)
            continue
        if raw[5] != W.T_CANCEL:
            keep.ask(raw)
            asked += 1
            first = keep.holds() if asked == 200 else first
        if lie is None and not (f and f[-1][0] == W.T_ERROR):
            bad.append("%s: answered, not refused" % what)
        ends["error %d" % struct.unpack_from("<I", f[-1][1])[0] if f and f[-1][0] == W.T_ERROR else "an answer"] += 1
        got = plain(w.ask(whole))
        if got != want:
            if got is None:
                rc, _, said = w.end()
                if raw[5] == W.T_CANCEL and rc == W.EXIT_WORKER:
                    ends["status %d" % rc] += 1
                else:
                    bad.append("%s: the next request: status %d: %s" % (what, rc, said))
                w = Worker(a)
            else:
                bad.append("%s: the next request's answer is another: %s" % (what, str(got)[:200]))
    last = keep.holds()
    keep.end()
    if first and last > first + 16384:
        bad.append("a worker held %d KiB after 200 requests and %d after %d" % (first, last, asked))
    ends["requests to workers that go on, %s" % ("whose memory stays" if first else "too few to look at the memory")] += asked
    rc, _, said = w.end()
    if rc:
        bad.append("the end: status %d: %s" % (rc, said))
    return bad, ends


def frames(a, share):
    todo, t0, bad, ends = frames_of(share), time.time(), [], collections.Counter()
    with tempfile.TemporaryDirectory(prefix="metal-fuzz-") as folder, cf.ThreadPoolExecutor(a.jobs) as pool:
        a.model = os.path.join(folder, "m.gguf")
        with open(a.model, "wb") as f:
            f.write(mt.qwen3(drop_key="qwen3.context_length", extra_keys=[("qwen3.context_length", mt.G.U32, 2048)]))
        for b, e in pool.map(lambda i: frame_part(a, todo[i::a.jobs]), range(a.jobs)):
            bad += b
            ends += e
    for x in bad[:30]:
        print("FAIL " + x[:500])
    print("frame: %d changed frames in %.0f s: %s" % (len(todo), time.time() - t0, ", ".join("%d x %s" % (n, k) for k, n in ends.most_common())))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", type=os.path.abspath)
    ap.add_argument("--null", type=os.path.abspath)
    ap.add_argument("--family", default="*")
    ap.add_argument("--share", default="0/1")
    ap.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)))
    a = ap.parse_args()
    share, bad = tuple(map(int, a.share.split("/"))), []
    if a.null:
        bad += frames(a, share)
    if a.trace:
        bad += files(a, share)
    print("fuzz_test: %s" % ("%d FAILED" % len(bad) if bad else "ok"))
    return 1 if bad or not (a.null or a.trace) else 0


if __name__ == "__main__":
    sys.exit(main())
