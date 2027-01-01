#!/usr/bin/env python3
"""gemm.py -- matrix by matrix: the products of a prompt on a DGX Spark's GPU,
with the programs that fast mode runs today and with new ones.

    python3 gpu/spark/gemm.py

No model file is needed.  For each matrix size of Qwen3-4B and Qwen3.5-4B it
makes random weights in the file's types (Q4_K, Q5_K, Q6_K) and the numbers of
512 tokens, and multiplies them with each program several times, with a clock on
every launch.  Today's programs multiply 16-bit numbers; the new ones 8-bit ones
(gpu/bm/kernels/sm86/kq128.inc), in two ways: a tile of the result for each block
of threads, or the work split evenly over all cores.  No Blackwell GPU has run
the new ones: that is what this job is for, and the engine doesn't use them.

Some results of every program are compared with the same sums computed here in
64 bits, and all of them with today's program's.  The first one that is off, or a
launch that the GPU refuses, ends the job; nothing is tried again.  The times and
results of the programs that ended before it are printed all the same.

No root, nothing installed, no setting changed, no network.  It takes less than 1 GiB
of memory and does not start with less than 12 GiB free.  It is over within 10
minutes.  The log goes to ~/tie-spark/logs; the summary holds nothing
private.

Exit status: 0 measured and every result right, 1 not, 2 this can't run here.
"""
import array
import collections
import math
import operator
import os
import random
import statistics
import struct
import subprocess
import sys

import ask
import job
import pace
from look import note, say

LIMIT = 60                      # seconds for one size's run (the program ends itself after 50)
TOKENS, CORES = 512, 48
NEAR = 3e-3                     # of the largest result: how far one may be off (16-bit numbers alone give up to 1e-3)
CHECKED = 12, 8                 # rows and tokens that are computed here
BLOCK = {"Q4_K": 144, "Q5_K": 176, "Q6_K": 210}
SIZES = (("Q4_K", 1024, 2560), ("Q4_K", 4096, 2560), ("Q4_K", 2560, 4096), ("Q4_K", 2560, 9216), ("Q4_K", 2560, 9728), ("Q4_K", 9216, 2560),
         ("Q6_K", 1024, 2560), ("Q6_K", 2560, 9216), ("Q6_K", 2560, 9728), ("Q5_K", 2560, 4096), ("Q5_K", 8192, 2560),
         ("gate|up", 9728, 2560))
RUNS = 4


# ------------------------------------------------------------------- weights --
def scaled(b, at, step):
    """The f16 at `at` in each block of `step` bytes: 0.001 to 0.002"""
    b[at + 1::step] = bytes(b[at + 1::step]).translate(bytes(0x14 | i & 3 for i in range(256)))


def blocks(kind, n, rnd):
    b = bytearray(rnd.randbytes(n * BLOCK[kind]))
    for at in (208,) if kind == "Q6_K" else (0, 2):
        scaled(b, at, BLOCK[kind])
    return bytes(b)


def scales(x):
    """Q4_K's and Q5_K's 12 bytes -> 8 scales, 8 minimums"""
    s = [v & 63 for v in x[4:8]] + [x[12 + i] & 15 | x[4 + i] >> 6 << 4 for i in range(4)]
    return s, [v & 63 for v in x[8:12]] + [x[12 + i] >> 4 | x[8 + i] >> 6 << 4 for i in range(4)]


def values(kind, row):
    """A row of the file's blocks -> its weights in binary64"""
    out = []
    for at in range(0, len(row), BLOCK[kind]):
        x = row[at:at + BLOCK[kind]]
        if kind == "Q6_K":
            d = struct.unpack_from("<e", x, 208)[0]
            sc = struct.unpack_from("<16b", x, 192)
            for i in range(256):
                g, j = i >> 7, i & 127
                n, part = j & 31, j >> 5                # four times 32 in each half
                lo = x[64 * g + n + 32 * (part & 1)] >> (4 * (part >> 1)) & 15
                hi = x[128 + 32 * g + n] >> 2 * part & 3
                out.append(d * sc[i >> 4] * ((lo | hi << 4) - 32))
            continue
        d, dmin = struct.unpack_from("<ee", x, 0)
        s, m = scales(x)
        at4 = 16 if kind == "Q4_K" else 48
        for i in range(256):
            g, n, high = i >> 6, i & 31, i >> 5 & 1
            q = x[at4 + 32 * g + n] >> 4 * high & 15
            if kind == "Q5_K":
                q |= (x[16 + n] >> (2 * g + high) & 1) << 4
            out.append(d * s[i >> 5] * q - dmin * m[i >> 5])
    return out


def dense(kind, w, stride):
    """The file's rows as the engine's copy of them has them (gpu/arm64/pack.s, cv_q4k and cv_q6k) -> rows, a row's bytes"""
    out, n, b = [], BLOCK[kind], b""
    for at in range(0, len(w), stride):
        row = [w[i:i + n] for i in range(at, at + stride, n)]
        if kind == "Q6_K":
            b = b"".join([x[:192] for x in row] + [x[192:208] for x in row] + [x[208:] for x in row])
            b += bytes(-len(b) % 32)
        else:
            groups = []
            for x in row:
                s, m = scales(x)
                for i in range(0, 8, 2):
                    groups += x[:4], bytes((s[i], s[i + 1], m[i], m[i + 1]))
            b = b"".join([x[16:] for x in row] + groups + [x[:16] for x in row])
        out.append(b)
    return b"".join(out), len(b)


def inputs(tokens, k, rnd):
    """-> the tokens' numbers in f32, and each token's 8-bit ones with the scale of each 32: every 32 have a 127, so that
    the GPU's own 8-bit numbers must be these"""
    code = array.array("b", rnd.randbytes(tokens * k).replace(b"\x80", b"\x01"))
    code[::32] = array.array("b", [127]) * len(code[::32])
    sx = [struct.unpack("<f", struct.pack("<f", rnd.uniform(0.004, 0.01)))[0] for _ in range(tokens * k // 32)]
    x = array.array("f")
    for i, s in enumerate(sx):
        x.extend([s * v for v in code[32 * i:32 * i + 32]])
    return x, code, sx


# ---------------------------------------------------------------------- plan --
class Plan:
    """gemm.s's: buffers, graphs of launches"""

    def __init__(self, names):
        self.at, self.buffers, self.graphs, self.launches = names, [], [], []

    def buffer(self, size, data=b"", shared=False):
        self.buffers.append((size + 15 & ~15, shared, data if isinstance(data, bytes) else data.tobytes()))
        return len(self.buffers) - 1

    def graph(self, label, times=1):
        self.graphs.append([label, len(self.launches), 0, times])

    def launch(self, kernel, regs, shared, threads, grid, args, cfg=0, ahead=0):
        """args: {place in the constants: a number, or (buffer, what to add)}"""
        const, rel = bytearray(320), b""
        for at, v in args.items():
            if isinstance(v, tuple):
                rel += struct.pack("<IIQ", at - 0x160, *v)
            else:
                struct.pack_into("<I", const, at - 0x160, v)
        x, y, z = (tuple(grid) + (1, 1))[:3]
        head = struct.pack("<10I", self.at[kernel], regs, shared, threads, x, y, z, cfg, ahead, len(rel) // 16)
        self.launches.append(head + bytes(64 - len(head)) + rel + bytes(256 - len(rel)) + const)
        self.graphs[-1][2] += 1

    def write(self, path):
        """Each piece of data once, on 16 bytes"""
        head = 32 + 32 * len(self.buffers) + 32 * len(self.graphs) + 640 * len(self.launches)
        places, blobs, at = {}, [], head + 15 & ~15
        for _, _, b in self.buffers:
            if id(b) not in places and b:
                places[id(b)] = at
                b_ = b + bytes(-len(b) % 16)
                blobs.append(b_)
                at += len(b_)
        with open(path, "wb") as f:
            f.write(b"TIEGEMM1" + struct.pack("<3Q", len(self.buffers), len(self.graphs), len(self.launches)))
            for size, shared, b in self.buffers:
                f.write(struct.pack("<4Q", size, shared, places.get(id(b), 0) if b else 0, len(b) + 15 & ~15))
            for _, first, n, times in self.graphs:
                f.write(struct.pack("<4Q", first, n, times, 0))
            f.write(b"".join(self.launches) + bytes(-head % 16))
            for b in blobs:
                f.write(b)


def gemm16(p, kernel, w, stride, m, k, tokens, y, ldy, x, state):
    """Today's: tiles of 64 rows by 64 tokens; Q5_K's reads the file's rows and f32"""
    grid = (tokens + 63) // 64, m // 64
    if kernel.endswith("5k_hmma_sm86"):                                     # (the x86-64 engine's: the weights' tiles in x)
        grid = grid[::-1]
    if kernel.startswith("q35_"):
        p.launch(kernel, 126, 0x4000, 128, grid, {0x160: (y, 0), 0x168: w, 0x170: (x, 0), 0x178: (y, 0), 0x180: ldy, 0x184: k, 0x188: stride,
                                                 0x18c: 0, 0x190: tokens}, 17, 4096)
    else:
        p.launch(kernel, 128, 0x4000, 128, grid, {0x160: (y, 0), 0x168: w, 0x170: (x, 0), 0x178: (state, 0), 0x180: m, 0x184: k, 0x188: stride,
                                                 0x18c: 0, 0x190: ldy, 0x194: 1})


def gemm8(p, kernel, w, stride, m, k, tokens, y, q8, state, split):
    """The new ones: tiles of 128 rows by 128 tokens, or `split` equal shares and what joins the tiles they share"""
    codes, sums, parts = q8
    split = min(split, (tokens + 127) // 128 * (m // 128) * (k // 64) // (1 + ("kq6g" in kernel)))    # each share at least one step, kq6g's two
    regs, shared = (248, 0xD400) if "kq6" in kernel else (248 if "kq5" in kernel else 232, 0xD000)
    p.launch(kernel, regs, shared, 256, (split,) if split else ((tokens + 127) // 128, m // 128), {
        0x160: (y, 0), 0x168: w, 0x170: (codes, 0), 0x180: (state, 0), 0x188: m, 0x18c: k, 0x190: stride, 0x198: (sums, 0), 0x1a0: split,
        0x1a4: m // 128, 0x1a8: (parts, 0), 0x1b0: 128})
    if split:
        join = "k_kq_fixup_128" + ("e" if "kq6g" in kernel else "w" if "g_" in kernel else "")
        p.launch(join, 126 if join[-1] in "ew" else 56, 0x400, 512, (split,), {
            0x160: (y, 0), 0x168: (parts, 0), 0x170: (state, 0), 0x178: m, 0x17c: k // 64, 0x180: m // 128, 0x184: split})


def plan(names, kind, m, k, tokens, runs, rnd):
    """One size's plan -> it, what is needed to check it, its variants' names"""
    p, t, pair = Plan(names), (tokens + 127) // 128 * 128, kind == "gate|up"
    typ, rows = ("Q4_K", 2 * m) if pair else (kind, m)
    stride = k // 256 * BLOCK[typ]
    w = blocks(typ, rows * k // 256, rnd)
    x, code, sx = inputs(tokens, k, rnd)
    state = p.buffer(256, struct.pack("<64I", 0, 0, 0, 0, tokens, *[0] * 59))
    xf, f16 = p.buffer(4 * tokens * k, x), p.buffer(2 * t * k)
    q8 = p.buffer(t * k), p.buffer(t * k // 4), p.buffer(CORES * 128 * 128 * 4)
    sc = p.buffer(t * k // 8)
    # several copies of the weights, more than the GPU's caches hold: in a model every matrix is another one
    copies = max(1, min(12, -(-(48 << 20) // len(w)))) if runs > 1 else 1
    file = [p.buffer(len(w), w) for _ in range(copies)]
    wd, sd = dense(typ, w, stride) if typ != "Q5_K" else (b"", 0)
    mine = [p.buffer(len(wd), wd) for _ in range(copies)] if wd else []
    y = p.buffer(4 * tokens * rows)
    p.graph("8-bit numbers", runs)
    p.launch("k_quant_q8_xs_batch", 48, 0x400, 256, (t,), {0x160: (q8[0], 0), 0x168: (sc, 0), 0x170: (xf, 0), 0x178: (state, 0), 0x180: k, 0x188: (q8[1], 0)})
    p.graph("16-bit numbers", runs)
    p.launch("k_f16p", 48, 0x400, 256, (tokens,), {0x160: (f16, 0), 0x168: (xf, 0), 0x170: k})
    out = []

    def keep(label, buf, size):
        """A variant's results, where this program can read them"""
        r = p.buffer(size, shared=True)
        p.graph("", 1)
        p.launch("k_copy16", 24, 0x400, 256, (-(-size // 4096),), {0x160: (buf, 0), 0x168: (r, 0), 0x170: size // 16}, 9, 4096)
        out.append((label, size))

    if pair:
        codes, scale, sums, packed = p.buffer(t * m), p.buffer(t * m // 8), p.buffer(t * m // 4), p.buffer(2 * t * m)
        p.graph("today's two, Q4_K and SwiGLU", runs)
        for c in mine:
            gemm16(p, "k_gemm_q4_k_hmma_sm86", (c, 0), sd, rows, k, tokens, y, rows, f16, state)
            p.launch("k_swiglu_batch_outf16", 32, 0x400, 256, (-(-m // 1024), tokens), {
                0x160: (packed, 0), 0x168: (y, 0), 0x170: (y, 4 * m), 0x178: m, 0x17c: rows})
        keep("both, f32", y, 4 * tokens * rows)
        p.graph("the new one", runs)
        for c in mine:
            p.launch("k_kq4_glu_128", 232, 0xD000, 256, (t // 128, m // 64), {
                0x160: (codes, 0), 0x168: (c, 0), 0x170: (q8[0], 0), 0x178: (scale, 0), 0x180: (state, 0), 0x188: m, 0x18c: k, 0x190: sd, 0x198: (q8[1], 0),
                0x1a0: 0, 0x1a4: m // 64, 0x1b0: 64, 0x1b4: m - 64, 0x1b8: (sums, 0)})
        keep("8-bit", codes, t * m)
        keep("their scales", scale, t * m // 8)
    else:
        ways = {"Q4_K": (("today's", "k_gemm_q4_k_hmma_sm86", mine, 0), ("new, whole tiles", "k_kq4_imma_128", mine, 0), ("new, split", "k_kq4_imma_128", mine, CORES),
                         ("new, split, operands marked", "k_kq4_imma_128r", mine, CORES), ("new, split, on the file's rows", "k_kq4g_imma_128", file, CORES)),
                "Q6_K": (("today's", "k_gemm_q6_k_hmma_sm86", mine, 0), ("new, whole tiles", "k_kq6_imma_128", mine, 0), ("new, split", "k_kq6_imma_128", mine, CORES),
                         ("new, split, on the file's rows", "k_kq6g_imma_128", file, CORES)),
                "Q5_K": (("today's", "q35_k_gemm_q5k_hmma_t", file, 0), ("the x86-64 engine's", "q35_k_gemm_q5k_hmma_sm86", file, 0),
                         ("new, whole tiles", "k_kq5g_imma_128", file, 0), ("new, split", "k_kq5g_imma_128", file, CORES))}
        for label, kernel, where, split in ways[kind]:
            p.graph(label, runs)
            for c in where:
                if "hmma" in kernel:
                    gemm16(p, kernel, (c, 0), stride if where is file else sd, m, k, tokens, y, m, xf if where is file else f16, state)
                else:
                    gemm8(p, kernel, (c, 0), stride if where is file else sd, m, k, tokens, y, q8, state, split)
            keep(label, y, 4 * tokens * m)
    return p, (w, stride, typ, x, code, sx), out


# --------------------------------------------------------------------- checks --
def silu(v):
    return v / (1 + math.exp(-max(-80.0, min(80.0, v))))


def right(kind, m, k, tokens, facts, results, rnd):
    """Some results against sums in binary64, all against today's -> how far off each is (of the largest result), or None.
    results: of the programs that ended, in the plan's order"""
    w, stride, typ, x, code, sx = facts
    rows, some = sorted(rnd.sample(range(m), min(m, CHECKED[0]))), sorted({0, tokens - 1, *rnd.sample(range(tokens), min(tokens, CHECKED[1]))})
    said = []
    if kind == "gate|up":
        if not results:
            return []
        both, whole = array.array("f", results[0][1]), len(results) == 3
        q, s = (array.array("b", results[1][1]), array.array("f", results[2][1])) if whole else ((), (0.0,))
        if not math.isfinite(sum(both)) or not math.isfinite(sum(s)):       # (max() below loses a NaN)
            return [("today's two, Q4_K and SwiGLU", math.inf, None)] + [("the new one", math.inf, None)] * whole
        worst = off = 0.0
        large = max(map(abs, s)) * 127
        for r in rows:
            g, u = (values(typ, w[at * stride:at * stride + stride]) for at in (r, m + r))
            for t in some:
                v = x[t * k:t * k + k]
                a, b = (math.fsum(map(operator.mul, z, v)) for z in (g, u))
                if whole:
                    scale = s[t * (m // 32) + r // 32]
                    worst = max(worst, (abs(q[t * m + r] * scale - silu(a) * b) - 0.51 * scale) / large)
                off = max(off, abs(both[t * 2 * m + r] - a), abs(both[t * 2 * m + m + r] - b))
        largest = max(map(abs, both))
        return [("today's two, Q4_K and SwiGLU", off / largest, None)] + [("the new one", max(worst, 0.0), None)] * whole
    first = None
    want = {}
    for r in rows:
        v = values(typ, w[r * stride:r * stride + stride])
        for t in some:
            want[t, r] = math.fsum(map(operator.mul, v, x[t * k:t * k + k]))
    for label, b in results:
        y = array.array("f", b)
        largest = max(map(abs, y))
        if not math.isfinite(sum(y)) or not largest:
            return [(label, math.inf, None)]
        off = max(abs(y[t * m + r] - z) for (t, r), z in want.items()) / largest
        far = max(map(abs, map(operator.sub, y, first))) / largest if first else None
        first = first or y
        said.append((label, off, far))
    return said


# ----------------------------------------------------------------------- runs --
def link(engine, program, tool=""):
    """gemm.s with parts of the engine that was built in the folder `engine` -> None, or what as or ld said"""
    for c in ([tool + "as", "-I", job.HERE, "-I", os.path.join(engine, "src"), "-o", program + ".o", os.path.join(job.HERE, "gemm.s")],
              [tool + "ld", "-o", program, program + ".o"] + [os.path.join(engine, n + ".o") for n in ("sys", "say", "start", "nvrm", "sm120", "enc")]):
        r = subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=60)
        if r.returncode:
            return r.stdout.decode("utf-8", "replace") or "%s ended with status %d" % (c[0], r.returncode)
    return None


def build(folder):
    """-> the program, or None with the reason said"""
    program = os.path.join(folder, "gemm")
    if not ask.build(folder):
        return None
    bad = link(os.path.join(folder, "arm64"), program)
    if bad:
        say("the program could not be built:")
        for l in bad.splitlines()[:20]:
            say("  " + l)
        return None
    return program


def kept(p, runs):
    """How many of the plan's results are there after its first `runs` runs of graphs"""
    n = 0
    for label, _, _, times in p.graphs:
        runs -= times
        if runs < 0:
            break
        n += not label
    return n


def one(folder, kind, m, k, tokens, runs, go, rnd):
    """One size: go(plan, profile, results) runs the program -> status.  When it stopped, what ended before is said, too"""
    names = {v: a for a, v in pace.kernels().items()}
    p, facts, out = plan(names, kind, m, k, tokens, runs, rnd)
    files = [os.path.join(folder, "gemm-" + n) for n in ("plan", "profile", "results")]
    try:
        p.write(files[0])
        status = go(*files)
        stopped = status != 0
        if stopped and not os.path.exists(files[1]):
            return status
        del pace.LATE[:]
        gs = pace.graphs(files[1])
        ended = kept(p, len(gs))
        results = []
        if os.path.exists(files[2]):
            with open(files[2], "rb") as f:
                for label, size in out:
                    results.append((label, f.read(size + 15 & ~15)[:size]))
        if stopped:                                     # (a buffer that no graph has written yet says nothing)
            results = [r for r, (_, n) in list(zip(results, out))[:ended] if len(r[1]) == n]
            if not gs:
                return status
            say("  what ended before that:")
        elif len(gs) != sum(g[3] for g in p.graphs) or [len(b) for _, b in results] != [n for _, n in out]:
            say("  the profile or the results are not whole")
            return 5
    finally:
        for f in files:
            if os.path.exists(f):
                os.remove(f)
    off = {l: (a, b) for l, a, b in right(kind, m, k, tokens, facts, results, rnd)}
    say("%s, %d x %d, %d tokens%s" % (kind, m, k, tokens, "" if not pace.LATE else "; %d launches without a time" % len(pace.LATE)))
    at, bad, base = 0, 0, None
    for label, _, n, times in p.graphs:
        if at >= len(gs):
            break
        ran = min(times, len(gs) - at)
        took = collections.defaultdict(list)            # by kernel: each launch's time, but the first run's
        for g in gs[at + (ran > 1):at + ran]:
            for name, ns, *_ in g["launches"]:
                took[name].append(ns)
        at += times
        if not label:
            continue
        us = sum(statistics.median(v) for v in took.values()) / 1000
        what = "" if "numbers" in label else "  %5.1f T products/s" % (m * (2 if kind == "gate|up" else 1) * k * tokens / us / 1e6)
        if what:
            base = base or us
            what += "  x %.2f" % (base / us)
        a, b = off.get(label, (None, None))
        if a is not None:
            what += "  off by %.1e%s" % (a, "" if b is None else ", from today's %.1e" % b)
            bad += not a <= NEAR or b is not None and not b <= 2 * NEAR
        if ran < times:
            what += "  (%d of %d runs)" % (ran, times)
        say("  %-32s %8.1f us%s" % (label, us, what))
        note("    " + ", ".join("%s %s" % (k_, " ".join("%.1f" % (v / 1000) for v in t)) for k_, t in took.items()))
    if stopped and bad:
        say("  and %d of these results are not the right ones" % bad)
    return status if stopped else 2 if bad else 0


def play(folder):
    free = ask.available()
    say("memory", "%.0f GiB available; this takes less than 1 and wants 12 free" % free)
    if free < 12:
        return 3
    program = build(folder)
    if not program:
        return 1
    clocks = pace.Clocks()
    try:
        for i, (kind, m, k) in enumerate(SIZES):
            say("")
            status = one(folder, kind, m, k, TOKENS, RUNS, lambda *files: job.attempt([program, *files, str(LIMIT - 10)], LIMIT, []), random.Random(i))
            if status:
                return status
        say("")
        say("clocks", clocks.between(0, float("inf")))
    finally:
        clocks.end()
    return 0


JOB = ("TIE on a DGX Spark: a prompt's products, matrix by matrix", "gemm",
       "Times today's and new matrix programs on a DGX Spark's GPU, and checks their results.", play,
       {0: "MEASURED: every result is right", 2: "OTHER RESULTS than the right ones", 3: "NOT RUN: too little free memory",
        4: "NOT RUN: a file", 5: "NOT MEASURED: the profile is not whole"})

if __name__ == "__main__":
    sys.exit(job.main(*JOB))
