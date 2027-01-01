#!/usr/bin/env python3
"""engine_test.py -- tie-nv (gpu/arm64) without a GPU, against a model of
NVIDIA's driver and of a DGX Spark's GPU (gpu/spark/tests/spark_model.py).

    engine_test.py launches [--trace ENGINE]   every launch is the x86-64 engine's
                                               (and a mixture that no Spark has run is refused)
    engine_test.py shape [--trace ENGINE]      the same for files of Qwen3-4B's, Qwen3.5-4B's, gpt-oss-20b's,
                                               Qwen3.6-35B-A3B's, Nemotron 3.5 Lightning's, Nemotron 3 Nano 4B's,
                                               Gemma 4 26B-A4B's and Qwen4-35B-A3B's shape
    engine_test.py whole [--cpu ENGINE]        small models from file to tokens, the kernels
                                               on the SASS emulator: the CPU engine's scores
    engine_test.py fast [--cpu ENGINE]         the same in fast mode: scores near exact mode's
    engine_test.py keep                        the experts' converted rows kept beside the model: the same scores
    engine_test.py worker --cpu ENGINE         behind the server's protocol (tests/spark.py): every frame of an answer the CPU
                                               engine's worker's, greedy and sampled, with log-probabilities, a bias, a schema,
                                               SCORE, and prompts of which a part was kept
    engine_test.py left                        a conversation behind another one, whose traces are overwritten: the same scores
    engine_test.py sums                        the sum beside a row's 8-bit codes is the codes' own, and who reads the one gets the other
    engine_test.py kept                        Qwen4 behind a kept prompt: the n-gram table's rows are those of the same prompt read cold
    engine_test.py turned                      Qwen3.5's Q5_K GEMM with x and y in each other's place writes the same, and
                                               Qwen3's GEMMs write what Qwen3.5's own do from the same rows

launches: the x86-64 engine's Blackwell build and tie-nv read the same small
file and the same prompts, in exact mode and in fast mode.  Launch by launch, kernel, grid, block, registers,
shared memory, the split of a core's memory, prefetch, barriers and every
argument are compared; addresses must agree buffer by buffer, and each word of
the weights that the CPU wrote.  shape: the real models' layers and sizes, their
weights zeros (3 GB of disk while it runs, 13 GB for gpt-oss-20b, 24 GB for the 35Bs); no weights are compared.  The x86-64 side is the tracing driver's
(scripts/gpu/trace); without --trace it is built here (nasm, make).

--cpu names Qwen3's engine; Qwen3.5's is beside it (make build/asm-llm
build/asm-llm-qwen35).  Qwen3.5's 248,320 embedding rows are converted on the
emulator, too: about three hours of one core.  TOOL names a cross toolchain, RUN what runs its programs (qemu-aarch64).
"""
import argparse
import collections
import functools
import importlib.util
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [os.path.join(ROOT, *p.split("/")) for p in ("gpu/spark", "gpu/spark/tests", "gpu/arm64", "tests/exact")]
import gen_steps    # noqa: E402
import spark_model as model    # noqa: E402
import tape     # noqa: E402
sys.path.append(os.path.join(ROOT, "00-engine", "tools", "trace"))
import synth_gguf   # noqa: E402
sys.path.append(os.path.join(ROOT, "tests", "exact", "gpu"))
import gen_fam_gguf    # noqa: E402
sys.path.append(os.path.join(ROOT, "scripts", "gpu"))
from longer import longer   # noqa: E402
sys.path.append(os.path.join(ROOT, "scripts"))
import fuzz_gguf    # noqa: E402

NATIVE = os.uname().machine == "aarch64"
TOOL = os.environ.get("TOOL", "" if NATIVE else "aarch64-linux-gnu-")
RUN = os.environ.get("RUN", "" if NATIVE else "qemu-aarch64").split()
Wrong = model.Wrong
bad = 0


def check(what, ok, why=""):
    global bad
    print("%s %s%s" % ("ok   " if ok else "FAIL ", what, "" if ok else ": %s" % (why,)), flush=True)
    bad += not ok


def v5_rows():
    """The fields that move from a descriptor of version 3 to one of version 5 (sm120.s)"""
    with open(os.path.join(ROOT, "gpu", "spark", "sm120.s")) as f:
        t = f.read()
    t = t[t.index("qmd5_rows:"):t.index("qmd5_rows_end:")]
    n = [x.split("//")[0].split(None, 1) for x in t.splitlines()[1:]]
    n = [(d[0], [int(v, 0) for v in d[1].split(",")]) for d in n if len(d) == 2 and d[0] in (".hword", ".short", ".2byte", ".byte")]
    return [(a[1][0], a[1][1], b[1][0], b[1][1]) for a, b in zip(n[::2], n[1::2])]


ROWS5 = v5_rows()


def v5(q):
    """A descriptor of version 3 as the GPU gets it"""
    x, y = int.from_bytes(q, "little"), 0
    for a, b, width, shift in ROWS5:
        y |= (x >> a & (1 << width) - 1) >> shift << b
    y |= 5 << 468 | 2 << 151
    r = y >> 1128 & 0x1FF
    return y & ~(0x1FF << 1128) | min(r + 2, 255) << 1128


# What may differ between two engines: where things are (code, what is fetched ahead, constants, the next
# descriptor, the numbers written at the end), and the shader model (the tracer's is none; Gpu checks ours)
ELSEWHERE = [(448, 8), (1024, 53), (1888, 32), (1920, 9), (1344, 51), (384, 32), (480, 40), (544, 64)]


def giving(left):
    """The work of a GPU that computes nothing: it gives the tokens of left, one after the other, and answers what else waits for a word"""
    last = next(a for a, n in kernel_names().items() if n == "k_x_argmax_p2")

    def work(m, l):
        m.answer(l["const"])
        if l["at"] == last:                         # (the state block, the token eight bytes on)
            m.wr(struct.unpack_from("<Q", l["const"], 0x168)[0] + 8, struct.pack("<I", left.pop(0)))
    return work


def fields(q, places):
    return sum((1 << w) - 1 << b for b, w in places)


class Gpu(model.Model):
    """The GPU that runs chains of launches: each is kept, and computed if there is something that can"""
    DROPS, CHAINS = (0x1011, 0x10), True

    def __init__(self, image, work=None, lose=(), **kw):
        super().__init__([], mem=40 << 30, free_kib=100 << 20, **kw)
        self.lose = lose                            # launches whose time the program never sees
        self.image, self.work, self.list, self.base = image, work, [], None
        self.idle = not getattr(work, "computes", False)        # nothing computes the scores: the first one is the highest, by so little that every chance stays the same, so that there is a token
        self.last_first, self.forks = False, 0      # of two branches, the one that was started last goes on first; how often there were two
        self.touch = None                           # a file for what each launch reads and writes (emulator): two that can run at the same time have nothing in common that one of them writes
        self.beside = 0                             # how many pairs of launches were looked at for it

    def answer(self, const):
        """Of what a launch that isn't computed would write: 0 where its arguments point to a word that says that nobody has written it"""
        for va, in struct.iter_unpack("<Q", const[0x160:len(const) & ~7]):
            for at in (va, va + 8):                 # (the word, or the state block whose token it is)
                try:
                    if not at & 3 and self.rd(at, 4) == b"\xfe\xff\xff\xff":
                        self.wr(at, bytes(4))
                except Wrong:                       # (no address)
                    break

    def launch(self, va):
        ready, waits, told = [va], {}, False        # started launches; how many a launch still waits for
        self.began = self.launches
        before, done, first = {va: 0}, [], self.launches        # by launch: a bit for each one that has ended before it starts
        while ready:
            if told:
                raise Wrong("launch %d comes after the last word" % len(self.list))
            va = ready.pop(-1 if self.last_first else 0)
            done.append(before[va])
            behind = before[va] | 1 << len(done) - 1
            q = int.from_bytes(self.rd(va, 384), "little")
            f = lambda bit, width: q >> bit & (1 << width) - 1
            if (f(468, 4), f(464, 4), f(151, 3)) != (5, 0, 2):
                raise Wrong("launch %d: no descriptor at 0x%x" % (len(self.list), va))
            if f(448, 8) != self.code or self.runs is not None and self.launches >= self.runs:
                return self.fault(13)
            if not model.fits(f(1128, 9), f(1088, 16) * f(1104, 16) * f(1120, 8)):
                return self.fault(13)
            code = f(1024, 53) << 4
            if self.base is None:                   # where the kernels are: the buffer that starts with the image
                self.base = next(b for b, (n, _) in self.gpu_maps.items() if b <= code < b + n)
                if self.rd(self.base, len(self.image)) != self.image:
                    raise Wrong("the kernels on the GPU are not the pack's")
            if (f(1920, 9) << 32 | f(1888, 32)) << 8 != code or not f(1077, 9):
                raise Wrong("launch %d: what is fetched ahead is not the code" % len(self.list))
            if code + (f(1077, 9) << 8) > self.base + self.gpu_maps[self.base][0]:      # nothing is mapped there
                return self.fault(31)
            const = bytes(self.rd(f(1344, 51) << 6, f(1395, 13) << 4))
            l = {"at": code - self.base, "q": q, "const": const, "grid": (f(1248, 32), f(1280, 16), f(1312, 16)),
                 "block": (f(1088, 16), f(1104, 16), f(1120, 8)), "shared": f(1152, 11) << 7}
            self.list.append(l)
            self.launches += 1
            if self.idle and kernel_names().get(l["at"]) == "k_x_argmax_p1":
                self.wr(struct.unpack_from("<Q", const, 0x160)[0], struct.pack("<f", 1e-30))
            if self.work:
                self.work(self, l)
            else:
                self.answer(const)
            self.clock += 1000
            for on, size, bar, wide, at, low in ((288, 289, 291, 300, 480, 544), (304, 305, 307, 316, 768, 832)):
                if not f(on, 1):
                    continue
                if f(size, 2) == 0 and not f(wide, 1):              # four words: a number, the time
                    if told:
                        time.sleep(0.001)                           # (the program may be there first)
                    if self.launches not in self.lose:
                        self.wr(f(at, 40), struct.pack("<IIQ", f(low, 32), 0, self.clock))
                elif f(size, 2) == 2 and f(wide, 1) and f(bar, 1) and f(624, 2) == 1:
                    self.wr(f(at, 40), struct.pack("<II", f(low, 32), f(low + 32, 32)))
                    told = True
                else:
                    raise Wrong("a release of another kind")
            for i in range(2):
                how, to = f(336 + 8 * i, 4), f(384 + 32 * i, 32) << 8
                if how in (3, 9):
                    before[to] = before.get(to, 0) | behind
                if how == 3:                                        # on, start it
                    ready.append(to)
                    self.forks += i
                elif how == 9:                                      # on, take one off its count
                    w = self.rd(to, 32)
                    n = struct.unpack_from("<H", w, 16)[0]
                    if n != 2 or struct.unpack_from("<H", w, 24)[0] != n:
                        raise Wrong("launch %d counts for one with a count of %d" % (len(self.list), n))
                    waits[to] = waits.get(to, n) - 1
                    if not waits[to]:
                        ready.append(to)
                elif how:
                    raise Wrong("launch %d: a dependent of another kind, %d" % (len(self.list), how))
            if not (ready or told):
                raise Wrong("a chain that ends without a word")
        if self.touch:
            self.apart(done, first)

    def apart(self, done, first):
        """What launches that can run at the same time have touched, by 64 bytes: nothing that one of them writes is the other's"""
        got = {}
        with open(self.touch, "rb") as f:
            b = f.read()
        os.truncate(self.touch, 0)
        while b:
            n, kind, many = struct.unpack_from("<3I", b)
            got.setdefault((n - first - 1, kind), set()).update(struct.unpack_from("<%dQ" % many, b, 12))
            b = b[12 + 8 * many:]
        none = set()
        for i, was in enumerate(done):
            for j in range(i):
                if was >> j & 1:
                    continue
                self.beside += 1
                r, w, r1, w1 = (got.get(k, none) for k in ((i, 0), (i, 1), (j, 0), (j, 1)))
                both = w & w1 | w & r1 | r & w1
                if both:
                    names = kernel_names()
                    raise Wrong("launch %d (%s) and launch %d (%s) can run at the same time, and both touch 0x%x, which one of them writes" % (
                        j, names.get(self.list[first + j - self.launches].get("at")), i, names.get(self.list[first + i - self.launches].get("at")), min(both) << 6))


def build(folder, **more):
    env = dict(os.environ, TOOL=TOOL, BUILD_DIR=folder, SYS="gpu/spark/tests/sys_model.s", VA_GAP="1", **more)
    p = subprocess.run(["sh", os.path.join(ROOT, "gpu", "arm64", "build.sh")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode:
        sys.exit("engine_test.py: not built:\n" + p.stdout.decode())
    with open(os.path.join(folder, "src", "kernels120.bin"), "rb") as f:
        return os.path.join(folder, "tie-nv"), f.read()


LOOK = 524288                                   # HOW_LOOK
ASKED = {"TIE_EXACT": "t", "TIE_FAST": "t"}     # what a mixture wants that this chip hasn't run (main.s, allowed)


def engine(program, gpu, file, ids, n, context, folder, timeout=600, times=1, more=(), asked=ASKED, look=LOOK):
    """-> status, what it said, the scores.  A prompt's rows are looked at (look=0: as the card has it)"""
    more = [*(more or ("-", "35"))]
    more[1] = str(int(more[1]) | look)
    p, s = os.path.join(folder, "ids"), os.path.join(folder, "scores")
    with open(p, "w") as f:
        for x in ids if isinstance(ids[0], list) else [ids] * times:            # (several prompts, one after the other)
            f.write(" ".join(map(str, [n] + x)) + "\n")
    if os.path.exists(s):
        os.remove(s)
    if os.path.exists(file + ".ple"):               # Qwen4's second file: the last of the program's arguments
        more = [*more, "-", "-", "-"][:3] + [file + ".ple"]
    rc, out = model.run(RUN + [program, file, p, str(context), "0", s, *more], gpu, timeout, env=dict(os.environ, **asked))
    scores = b""
    if os.path.exists(s):
        with open(s, "rb") as f:
            scores = f.read()
    return rc, out, scores


def tried(a, work):
    """At its start the engine records prompts of every length that never run (prog_nv.inc, kernels).  Nothing of that may be left: each launch of the requests
    after it, its kernel, its grid and every byte of its arguments, is the one of an engine that recorded none (build.sh, NO_TRIAL), and so is what
    it says.  The first prompt is long: what an engine makes once, for its first long chunk, it makes then"""
    program, image = build(os.path.join(work, "b"))
    none, other = build(os.path.join(work, "n"), NO_TRIAL="1")
    if other != image:
        sys.exit("engine_test.py: two builds, two packs")
    keep = 4096                                     # HOW_KEEP: under test in exact mode
    ids = [[(i * 79 + k) % 1000 for i in range(n)] for k, n in ((13, 600), (29, 41), (31, 3), (37, 130), (41, 1))]
    names = kernel_names()
    for name, family, _, how, _ in cases(a, [(n, f, (), h, 0) for n, f in (("Qwen3", "qwen3"), ("Qwen3.5", "qwen35"), ("gpt-oss", "gptoss"), ("Qwen3.6", "qwen35moe"), ("Qwen4", "qwen4"),
                                                                           ("Lightning", "nemotronmoe"), ("Nano-4B", "nemotronh"), ("Gemma-4", "gemma4"))
                                             for h in (("-", a.how), ("-", str(35 | keep)))]):
        file, got = os.path.join(work, family + ".gguf"), []       # (a name of its own: Qwen4's table lies beside it)
        tape.model(family, file, ())
        longer(file, 4096)
        if family == "qwen4":
            wider(file, 2048)
        for p in (program, none):
            gpu = Gpu(image)
            rc, out, _ = engine(p, gpu, file, ids, 2, 4096, work, None, more=how)
            got.append((rc, [(l["at"], l["grid"], l["block"], l["shared"], l["const"]) for l in gpu.list], re.findall(r"^(?:looked at|kept beside).*", out, re.M), out[-300:]))
        (rc, x, said, out), (rc0, y, said0, _) = got
        k = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
        check("%s, %s mode: %d launches of five prompts, as if none had been recorded before" % (name, "fast" if how[1] == a.how else "exact", len(x)),
              rc == rc0 == 0 and len(y) > 100 and x == y and said == said0 and
              ((name, how[1]) not in (("Qwen3.6", a.how), ("Qwen3.6", str(35 | keep)), ("Qwen4", str(35 | keep))) or any(names[l[0]].startswith(("k_x_cvf_", "k_x_cvg_")) for l in y)),
              (rc, rc0, len(x), len(y), "the first that differs: %d, %s, there %s" % (k, *(names.get(l[k][0]) if k < len(l) else None for l in (x, y))), said, said0, out))


class Shapes(tape.Trace):
    """A trace of an engine linked without TRACE_DATA: launches, and where they point"""

    def __init__(self, engine, file):
        empty = os.path.join(os.path.dirname(file), "empty")
        open(empty, "wb").close()
        super().__init__(engine, empty)
        with open(file, "rb") as f:
            b = f.read()
        p = 0
        while p < len(b):
            t, x, y = chr(b[p]), *struct.unpack_from("<QQ", b, p + 8)
            if t == "L":
                self.steps.append((t, b[p + 16:p + 272], b[p + 272:p + 1040]))
                p += 1040
                continue
            p += 32 + (4 * x if t == "S" else 0)
            if t == "A":
                self.allocs.append((x, y))


@functools.lru_cache(None)
def kernel_names():
    """offset in the exact image -> name"""
    with open(os.path.join(ROOT, "gpu", "arm64", "kernels120.inc")) as f:
        return {int(l.split(",")[1], 0): l.split(",")[0].split("KO_")[1] for l in f if " KO_" in l}


def xm_all(chunk):
    """The experts' scratch for chunks of so many tokens (exact_moe_args.inc, x_moe_alloc)"""
    return 512 * 32 * (2048 + 2 * 64 * 4) + 256 * 4 + 256 * chunk * 8 + (chunk // 2 + 256) * 4 + chunk * 256 * 4 + 8192 + (64 << 20)


def used(launches, qwen4):
    """[(name, constants, launch)] -> the launches; Qwen4's without the rows made at load that no other one reads: the
    x86-64 engine's program holds the draft block, this engine's doesn't; nor does either read the indexer's yet"""
    if not qwen4:
        return [x for *_, x in launches]
    made = lambda name: name.startswith(("k_x_cv_", "k_x_ip_"))
    read = {v for name, c, _ in launches if not made(name) for v in struct.unpack_from("<52Q", c, 0x160)}
    return [x for name, c, x in launches if not made(name) or struct.unpack_from("<Q", c, 0x160)[0] in read]


def whole_code(b):
    """A kernel without what fills up to the next one: zeros here, NASM's 0x90 there"""
    return b.rstrip(b"\0\x90")


def same(trace, gpu, qwen4=False, chunk=512):
    """Is every launch the trace's? -> how many, or a reason"""
    data, names = not isinstance(trace, Shapes), kernel_names()
    want = used([(trace.kernel(x[1])[3], x[2], x) for x in trace.steps if x[0] == "L"], qwen4)
    here = used([(names[l["at"]], l["const"], l) for l in gpu.list], qwen4)
    if len(want) != len(here):
        a, b = [names[l["at"]] for l in here], [trace.kernel(w[1])[3] for w in want]
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        return "%d launches, not %d; from launch %d on %s, not %s" % (len(a), len(b), i + 1, a[i:i + 6], b[i:i + 6])
    moved = {}                                      # an allocation there -> how far away it is here
    # the x86-64 engine submits a long prompt's launches in two pieces: where one ends (a word written, no next)
    other = fields(0, ELSEWHERE + [(288, 24), (336, 8), (624, 2)])
    for i, (w, l) in enumerate(zip(want, here)):
        _, off, size, name = trace.kernel(w[1])
        at = "launch %d, %s: " % (i + 1, name)
        if whole_code(gpu.image[l["at"]:l["at"] + size]) != whole_code(code(trace, w[1], size)) if data else names.get(l["at"]) != name:
            return at + "another kernel (offset 0x%x)" % l["at"]
        x = v5(w[1]) ^ l["q"]
        if x & ~other:
            b = next(b for b in range(3072) if (x & ~other) >> b & 1)
            return at + "the descriptor from bit %d on" % b
        for k in range(0, 768, 8):
            a, b = (struct.unpack_from("<Q", c, k)[0] for c in (w[2], l["const"]))
            if a == b or name == "k_x_argmax_p2" and k >= 0x170:    # (it has two; the x86-64 engine leaves an earlier launch's after them)
                continue
            j = trace.where(a)
            if j is None:
                return at + "argument 0x%x is 0x%x, not 0x%x" % (k, b, a)
            if moved.setdefault(j[0], b - a) != b - a:
                return at + "argument 0x%x is 0x%x: its buffer was elsewhere before" % (k, b)
    # (the x86-64 engine's scratch for experts ends with 64 MB for the rows of types that this engine's mixtures don't have)
    # and its table of a chunk's RoPE rows has a page more, for Qwen4's indexer
    room, page = xm_all(chunk), chunk * 1024 + 4096
    size = lambda n: room - (64 << 20) if 0 <= n - room < 2 << 20 else n - 4096 if n == page else n
    there = sorted((trace.allocs[j][0] + d, size(trace.allocs[j][1])) for j, d in moved.items())
    for (a, n), (b, _) in zip(there, there[1:]):
        if a + n > b:
            return "two buffers in one place: 0x%x, 0x%x bytes there, and 0x%x" % (a, n, b)
    # what the CPU wrote there and never a kernel did: the weights
    n = 0
    for t, va, data in (x for x in trace.steps if x[0] == "D"):
        j = trace.where(va)
        if j and j[0] in moved and trace.allocs[j[0]][1] > 1 << 20:
            n += len(data)
            here = bytes(gpu.rd(va + moved[j[0]], len(data)))
            if here != data:
                # (a row's last bytes up to 16, which no kernel reads: zeros here, the x86-64 engine leaves what was there)
                odd = [k for k in range(0, len(data), 16) if here[k:k + 16] != data[k:k + 16]]
                k = next((k for k in odd if not (own := len(here[k:k + 16].rstrip(b"\0"))) or here[k:k + own] != data[k:k + own]), None)
                if k is None:
                    continue
                return "the weights at 0x%x differ from byte %d of %d on: %s, not %s" % (va, k, len(data), here[k:k + 16].hex(), data[k:k + 16].hex())
    return len(want), n


# A prompt's kernels in 8 bits, its attention and delta rule (gpu/bm/kernels/sm86/read120_rows.inc).  Qwen3.5's Q4_K and Q6_K
# matrices are the file's blocks there, here a copy in the dense pack's rows: by other names, from elsewhere
READ8 = {"k_quant_q8_xs_batch", "k_kq4_imma_128", "k_kq6_imma_128", "k_kq5g_imma_128", "k_kq4_glu_128", "k_kq6_glu_128", "k_kq_fixup_128", "k_kq_fixup_128w",
         "k_att128f", "k_att256", "q35_k_delta_gates_log_precompute", "q35_k_delta_chunk_prep", "q35_k_delta_chunk_state"}
BLOCKS = {"k_kq4g_imma_128": "k_kq4_imma_128", "k_kq6g_imma_128": "k_kq6_imma_128", "k_kq4g_glu_128": "k_kq4_glu_128"}


def same8(trace, gpu):
    """The launches of READ8's kernels alone, one after the other: is each what the x86-64 engine starts?"""
    names, moved, here = kernel_names(), {}, []
    want = [(trace.kernel(x[1])[3], x) for x in trace.steps if x[0] == "L"]
    want = [(BLOCKS.get(n, n), n in BLOCKS, x) for n, x in want if BLOCKS.get(n, n) in READ8 or n == "k_kq_fixup_128e"]
    here = [(names[l["at"]], l) for l in gpu.list if names[l["at"]] in READ8]
    fix = lambda n: n.rstrip("we") if "fixup" in n else n
    if [fix(n) for n, *_ in want] != [fix(n) for n, _ in here]:
        return "other launches: %s, not %s" % ([n for n, _ in here][:20], [n for n, *_ in want][:20])
    # (which kernel, how much of it is fetched ahead, and a fixup's registers go with the rows' layout)
    other = fields(0, ELSEWHERE + [(288, 24), (336, 8), (624, 2), (1077, 9)])
    for i, ((name, blocks, w), (_, l)) in enumerate(zip(want, here)):
        x = (v5(w[1]) ^ l["q"]) & ~(other | (fields(0, [(1128, 9)]) if "fixup" in name else 0))
        if x:
            return "launch %d, %s: the descriptor from bit %d on" % (i, name, next(b for b in range(3072) if x >> b & 1))
        for k in range(0x160, 0x200, 4):
            if blocks and k in (0x168, 0x16c, 0x190):       # (the weights, their rows' bytes)
                continue
            if blocks and "glu" in name and k == 0x1b4:     # (up's rows: whole ones from the gate's, inside the same file)
                at, stride, up = struct.unpack_from("<Q", w[2], 0x168)[0], struct.unpack_from("<I", w[2], 0x190)[0], struct.unpack_from("<I", w[2], k)[0] + 64
                if up < struct.unpack_from("<I", w[2], 0x188)[0] or trace.where(at + up * stride) is None or trace.where(at + up * stride)[0] != trace.where(at)[0]:
                    return "launch %d, %s: up's rows are %d after the gate's" % (i, name, up)
                continue
            a, b = (struct.unpack_from("<I", c, k)[0] for c in (w[2], l["const"]))
            if a == b:
                continue
            k &= ~7
            a, b = (struct.unpack_from("<Q", c, k)[0] for c in (w[2], l["const"]))
            j = trace.where(a) or trace.where(a + 8)                # (Qwen3.5's state block is handed over by the address 8 bytes before it, where the trace has a hole)
            if j is None or moved.setdefault(j[0], b - a) != b - a and "delta" not in name:             # (the records: one buffer here, another size there)
                return "launch %d, %s: argument 0x%x is 0x%x, not 0x%x" % (i, name, k, b, a)
    return (len(want), 0) if want else "no launches"


def code(trace, q, size):
    """A traced launch's kernel as it was uploaded"""
    pc = struct.unpack_from("<I", q, 192)[0] | (struct.unpack_from("<I", q, 196)[0] & 0x1FFFF) << 32
    d = next(x for x in trace.steps if x[0] == "D" and x[1] <= pc < x[1] + len(x[2]))
    return d[2][pc - d[1]:pc - d[1] + size]


RUNS = (("Q4_K_M", 1, 3, 4096), ("Q4_K_M", 33, 3, 4096), ("Q4_K_M", 600, 2, 1024), ("Q4_K_M", 512, 1, 1000), ("Q4_K_M", 513, 2, 4096),
        ("mixed", 1, 2, 4096), ("mixed", 40, 2, 4096),
        ("Qwen3.5", 1, 3, 4096), ("Qwen3.5", 33, 3, 4096), ("Qwen3.5", 600, 2, 1024), ("Qwen3.5", 513, 2, 4096),
        ("Qwen3.5", 20, 2, 1000), ("Qwen3.5", 1040, 3, 4096), ("gpt-oss", 1, 2, 4096), ("gpt-oss", 7, 1, 4096), ("gpt-oss", 40, 2, 1000),
        ("gpt-oss", 600, 2, 4096), ("gpt-oss-e", 3, 2, 4096), ("gpt-oss-e", 130, 2, 1024), ("gpt-oss-q8", 2, 2, 4096), ("gpt-oss-q8", 20, 1, 4096),
        ("Qwen3.6", 1, 3, 4096), ("Qwen3.6", 7, 1, 4096), ("Qwen3.6", 33, 3, 4096), ("Qwen3.6", 600, 2, 1024), ("Qwen3.6-256", 1, 2, 4096),
        ("Qwen3.6-256", 20, 1, 4096), ("Qwen3.6-256", 600, 2, 4096), ("Qwen3.6-Q4_K_M", 1, 2, 4096), ("Qwen3.6-Q4_K_M", 40, 2, 4096),
        ("Qwen4", 1, 3, 4096), ("Qwen4", 7, 1, 4096), ("Qwen4", 33, 3, 4096), ("Qwen4", 60, 2, 4096),
        ("Lightning", 1, 3, 4096), ("Lightning", 2, 1, 4096), ("Lightning", 7, 2, 4096), ("Lightning", 40, 2, 1000), ("Lightning", 600, 2, 4096),
        ("Nano-4B", 1, 3, 4096), ("Nano-4B", 7, 2, 4096), ("Nano-4B", 40, 2, 1000), ("Nano-4B", 600, 2, 4096),
        ("Gemma-4", 1, 3, 4096), ("Gemma-4", 7, 2, 4096), ("Gemma-4", 12, 2, 4096), ("Gemma-4", 40, 2, 1000), ("Gemma-4", 600, 2, 4096),
        ("Gemma-4-Q4_K_M", 1, 2, 4096), ("Gemma-4-Q4_K_M", 40, 2, 4096))                               # file, prompt, tokens written, context


def tracer(a, work, data):
    if a.trace:
        return a.trace
    exe = os.path.join(work, "trace120")
    built = os.path.join(ROOT, "build", "gpu", "ops_sm120", "tieops")
    if not os.path.exists(built) or os.path.getmtime(built) < max(os.path.getmtime(os.path.join(d, f)) for d, _, names in os.walk(
            os.path.join(ROOT, "gpu", "bm")) for f in names if f.endswith((".inc", ".asm"))):          # (else it says "another kernel" of one that was changed since)
        subprocess.run(["sh", os.path.join(ROOT, "scripts", "gpu", "ops_sm120.sh")], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["sh", os.path.join(ROOT, "scripts", "gpu", "trace", "link120.sh"), "ops", exe], check=True,
                   env=dict(os.environ, TRACE_SMS="48", **{"TRACE_DATA": "1"} if data else {}), stdout=subprocess.DEVNULL)
    return exe


# tie-nv's last arguments: HOW.  547: as before December 28, 2026, which is what the x86-64 engine starts by itself; 43: with
# k_x_attn_p, as a dense Qwen has it without HOW; 59: fast mode with the x86-64 engine's launches; 16,384 more: a mixture's prompt in
# chunks of up to 2,048 tokens, which the x86-64 engine reads for so many SMs with TIE_CHUNK alone
EXACT, NEW, FAST, LONG = ("-", "547"), ("-", "43"), ("-", "59"), ("-", "16427")
LONGER = (("gpt-oss", 40, 1, 4096), ("gpt-oss", 1100, 2, 4096), ("Qwen3.6", 1100, 2, 4096), ("Qwen3.6-Q4_K_M", 2100, 1, 4096), ("Lightning", 1100, 2, 4096),
          ("Gemma-4", 1100, 2, 4096))


def with_token(file):
    """How many ids of a file there are without the UNUSED entries at the end of its list: what an engine chooses among"""
    with open(file, "rb") as f:
        b = f.read(64 << 20)
    key = b"tokenizer.ggml.token_type" + struct.pack("<II", 9, 5)
    p = b.index(key) + len(key)
    types = struct.unpack_from("<%di" % struct.unpack_from("<Q", b, p)[0], b, p + 8)
    return next(n for n in range(len(types), 0, -1) if types[n - 1] != 5)


def more_layers(file):
    """whether a file has tensors of layers that its block_count doesn't"""
    with open(file, "rb") as f:
        head = f.read(1 << 26)
    says = re.search(rb"\.block_count\x04\0\0\0(....)", head, re.S)
    has = [int(x) for x in re.findall(rb"blk\.(\d+)\.[a-z_]+", head)]
    return bool(says and has) and max(has) + 1 > struct.unpack("<I", says[1])[0]


def beside(program, image, trace, file, ids, steps, context, work, how, arch):
    """One file, whoever made it (tests/readers/run.py --rooms): each launch of the x86-64 engine has its buffers with as much behind them here as there
    -> how many launches; None: one of the two doesn't take the file so, or has other kernels for it; or what is too small"""
    os.environ.pop("TIE_PICK", None)
    keep, tape.Trace = tape.Trace, Shapes
    try:
        if arch.startswith(("qwen35", "qwen4")):
            os.environ["TIE_PICK"] = str(with_token(file))
        t = tape.traced(trace, file, work, ids, steps, context, how == NEW or arch == "gpt-oss", how == FAST)
    except (ValueError, struct.error, StopIteration, SystemExit):   # (no list of tokens, or one that isn't whole; or refused)
        return None
    finally:
        tape.Trace = keep
    gpu, names = Gpu(image), kernel_names()
    rc, out, _ = engine(program, gpu, file, ids, steps, context, work, look=LOOK if any(x[0] == "L" and t.kernel(x[1])[3] == "k_x_fin" for x in t.steps) else 0, more=how)
    if gpu.wrong:
        return "the driver's model: %s" % gpu.wrong
    there = used([(t.kernel(x[1])[3], x[2], x) for x in t.steps if x[0] == "L"], arch == "qwen4exp")
    here = used([(names[l["at"]], l["const"], l) for l in gpu.list], arch == "qwen4exp")
    if rc or [t.kernel(x[1])[3] for x in there] != [names[l["at"]] for l in here]:
        return None
    other = xm_all(512), 512 * 1024 + 4096          # (same(): what these two have there for others)
    # Qwen4's rows made at load, and what they are made from: there the draft block's are among them
    made = {j[0] for x in there if arch == "qwen4exp" and t.kernel(x[1])[3].startswith(("k_x_cv_", "k_x_ip_")) for v in struct.unpack_from("<52Q", x[2], 0x160) if (j := t.where(v))}
    # a file with more layers than it says: that engine loads them all, this one those that it says, so the weights' end says nothing
    if more_layers(file):
        made |= {j[0] for x in there if "embed" in t.kernel(x[1])[3] and (j := t.where(struct.unpack_from("<Q", x[2], 0x160)[0]))}
    for x, l in zip(there, here):
        name = names[l["at"]]
        for k in range(0x160, min(len(l["const"]), 768), 8):
            a, b = struct.unpack_from("<Q", x[2], k)[0], struct.unpack_from("<Q", l["const"], k)[0]
            j = t.where(a)
            if j is None or a == b or name == "k_x_argmax_p2" and k >= 0x170:      # (the same on both sides: a number, no address)
                continue
            at, n = t.allocs[j[0]]
            if any(0 <= n - o < 2 << 20 for o in other) or j[0] in made:
                continue
            try:
                gpu.at(b, at + n - a)
            except Wrong:
                return "%s, argument 0x%x: fewer than the 0x%x bytes behind it that it has there" % (name, k, at + n - a)
    return len(there)


def one(name, program, image, trace, file, n, steps, context, work, kind, how=EXACT):
    new, long = how in (NEW, LONG), how == LONG
    ids = [(i * 79 + 13) % 1000 for i in range(n)]
    keep, tape.Trace = tape.Trace, kind
    try:
        if long:
            os.environ["TIE_CHUNK"] = "2048"
        if name.startswith(("Qwen3.5", "Qwen3.6", "Qwen4")):    # (the container's front counts them; the test's x86-64 engine has none)
            os.environ["TIE_PICK"] = str(with_token(file))
        t = tape.traced(trace, file, work, ids, steps, context, new or name.startswith("gpt-oss"), how == FAST)
    finally:
        tape.Trace = keep
        os.environ.pop("TIE_CHUNK", None)
        os.environ.pop("TIE_PICK", None)
    gpu, look = Gpu(image), LOOK if any(x[0] == "L" and t.kernel(x[1])[3] == "k_x_fin" for x in t.steps) else 0     # (x86-64's: on the cards that have run it, and under test)
    rc, out, _ = engine(program, gpu, file, ids, steps, context, work, look=look, more=() if new and name.startswith(("Q", "mixed")) and "3.6" not in name and "Qwen4" not in name else how)
    here = {kernel_names()[l["at"]] for l in gpu.list}
    if how == FAST:
        if rc == 0 and not name.startswith("gpt-oss") and any(k.startswith("k_x_") and not k.startswith(("k_x_argmax", "k_x_fin")) for k in here):
            return check("%s, %d tokens read, fast mode: no kernels of exact mode's" % (name, n), False, sorted(here))
    elif rc == 0 and ("k_x_attn_p" in here) != (new and any(k == "k_x_attn_p" for k in (t.kernel(x[1])[3] for x in t.steps if x[0] == "L"))):
        return check("%s, %d tokens read: %s kernels under test" % (name, n, "the" if new else "no"), False, sorted(here))
    r = same(t, gpu, name.startswith("Qwen4"), 2048 if long else 512) if rc == 0 and not gpu.wrong else (gpu.wrong, out)
    ok = isinstance(r, tuple) and isinstance(r[0], int)
    check("%s, %d tokens read, %d written, context %d%s%s" % (name, n, steps, context, ", chunks of 2,048" if long else ", the kernels under test" if new else ", fast mode" if how == FAST else "", ": %d launches%s as the x86-64 engine's" % (
        r[0], " and %d bytes of weights" % r[1] if r[1] else "") if ok else ""), ok, r)


# files in which no two numbers are the same (tests/exact/models_test.py's apart-gpu-*), of each family that a Spark has
APART = (("Q4_K_M apart", "qwen3"), ("Qwen3.5 apart", "qwen35"), ("Qwen3.6 apart", "qwen35-moe"), ("Qwen4 apart", "qwen4"), ("gpt-oss apart", "gpt-oss"),
         ("Lightning apart", "nemotron-moe"), ("Nano apart", "nemotron"), ("Gemma-4 apart", "gemma4"), ("Gemma-4 apart, experts", "gemma4-moe"))


def apart(a, program, image, trace, work):
    import models_test
    for name, case in APART:
        if a.only not in (None, "apart", name):
            continue
        file = os.path.join(work, "apart.gguf")
        # (Qwen4's with an indexer that keeps every position of the context: a Spark has no kernels for one that chooses)
        blob = models_test.CASES["apart-gpu-" + case]["build"]() if case != "qwen4" else models_test.qwen4(shape=dict(models_test.APART4, top_k=256), table=models_test.IQ4NL, **models_test.UD4)
        for path, b in zip((file, file + ".ple"), blob if isinstance(blob, tuple) else (blob, None)):
            if os.path.exists(path):
                os.unlink(path)
            if b:
                with open(path, "wb") as f:
                    f.write(b)
        longer(file, 4096)
        for n, steps in (1, 2), (20, 2):
            one(name, program, image, trace, file, n, steps, 128, work, tape.Trace, NEW)


def shape(a, work):
    program, image = build(os.path.join(work, "b"))
    file = os.path.join(work, "4b.gguf")
    trace = tracer(a, work, False)
    synth_gguf.MODELS.update({"qwen35-4b": QWEN35_4B, "gpt-oss-20b": GPT_OSS_20B, "qwen36-35b": QWEN36_35B})
    synth_gguf.BLOCK[MXFP4] = (32, 17)
    for name, model_of, runs in (("Qwen3-4B's shape", "qwen3-4b", ((1, 2, 4096), (600, 2, 8192), (30, 1, 32768))),
                                 ("Qwen3.5-4B's shape", "qwen35-4b", ((1, 2, 4096), (600, 2, 8192), (30, 1, 65536))),
                                 ("gpt-oss-20b's shape", "gpt-oss-20b", ((1, 2, 4096), (600, 2, 8192), (30, 1, 32768))),
                                 ("Qwen3.6-35B-A3B's shape", "qwen36-35b", ((1, 2, 4096), (600, 2, 8192))),
                                 ("Lightning's shape", "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf", ((1, 2, 4096), (600, 2, 8192))),
                                 ("Nano-4B's shape", "NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf", ((1, 2, 4096), (600, 2, 8192))),
                                 ("Gemma-4-26B's shape", "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", ((1, 2, 4096), (600, 2, 8192))),
                                 ("Qwen4-35B-A3B's shape", None, ((1, 2, 4096), (600, 2, 4096), (2040, 2, 4096)))):
        if a.only and a.only not in name:
            continue
        if model_of and model_of.endswith(".gguf"):     # a real file's header, with as few layers as have each kind of tensor once
            sys.path.append(os.path.join(ROOT, "tests", "exact", "gpu"))
            import test_real_files
            with open(os.path.join(ROOT, "tests", "exact", "gpu", "real_files.json")) as f:
                head = json.load(f)[model_of]
            test_real_files.write(file, head["keys"], head["tensors"])
        elif model_of:
            head, data, _ = synth_gguf.build(model_of)
            with open(file, "wb") as f:
                f.write(head)
                f.truncate(len(head) + data)
        else:
            qwen4_35b(file)
        for n, steps, context in runs if not name.startswith(("gpt-oss", "Qwen3.6", "Qwen4", "Lightning", "Nano", "Gemma")) else ():
            one(name, program, image, trace, file, n, steps, context, work, Shapes)
        for n, steps, context in runs[:3 if name.startswith("Qwen4") else 2]:
            one(name, program, image, trace, file, n, steps, context, work, Shapes, NEW)
        if name.startswith(("gpt-oss", "Qwen3.6", "Qwen4", "Lightning", "Gemma")):
            one(name, program, image, trace, file, 2040, 1, 4096, work, Shapes, LONG)
        if name.startswith(("Qwen3.6", "Qwen4")):
            tokens(name, program, image, file, work)
        for n, steps, context in runs if not name.startswith(("Qwen3.6", "Qwen4", "Lightning", "Nano", "Gemma")) else ():
            one(name, program, image, trace, file, n, steps, context, work, Shapes, FAST)


def tokens(name, program, image, file, work):
    """A written token at the real sizes, as a Spark takes it and as before (HOW_BEFORE, HOW_NEW): which programs, how many launches, how often two branches"""
    for mode, how in (("fast", 51), ("exact", 35)):
        for more in (0, BEFORE):
            gpu = Gpu(image)
            rc, out, _ = engine(program, gpu, file, [(i * 79 + 13) % 1000 for i in range(40)], 3, 4096, work, more=("-", str(how + more)))
            n = collections.Counter(kernel_names()[l["at"]] for l in gpu.list)
            want = {"k_x_ge_q80", "k_x_rdots_1", "k_x_gate_fma1" if "Qwen4" in name else "k_x_gate_add1"} if not more else set()
            check("%s, %s mode, HOW %d: %d launches, %d times two branches" % (name, mode, how + more, len(gpu.list), gpu.forks), rc == 0 and not gpu.wrong and want <= set(n) and
                  ("k_x_ge_q80" in n) == bool(gpu.forks) == (not more), (rc, gpu.wrong, sorted(want - set(n)), out[-300:]))
            print("     ", ", ".join("%s %d" % x for x in sorted(n.items())))


def qwen4_35b(file):
    """Qwen4-35B-A3B in the types of Unsloth's UD-IQ4_XS by docs/QWEN4.md, and its table of 160 million rows, all zeros"""
    import gen_qwen4_gguf as q4
    t, keep = tape.g, (q4.gguf, q4.PRIMES)
    size = {t.T_F32: (1, 4), t.T_F16: (1, 2), t.T_BF16: (1, 2), t.T_Q8_0: (32, 34), t.T_Q4_K: (256, 144), t.T_Q5_K: (256, 176),
            t.T_Q6_K: (256, 210), q4.T_IQ4_XS: (256, 136), q4.T_IQ4_NL: (32, 18)}

    def gguf(keys, n, tens, rng, fill):             # gen_qwen4_gguf's, without the data
        at, infos = 0, b""
        for name, ty, dims in tens:
            at += -at % 32
            infos += t.s(name.encode()) + struct.pack("<I%dQIQ" % len(dims), len(dims), *dims, ty, at)
            at += math.prod(dims) // size[ty][0] * size[ty][1]
        head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), n) + keys + infos
        return head + bytes(-len(head) % 32), at
    try:
        q4.gguf, q4.PRIMES = gguf, [10000003 + 30 * i for i in range(16)]
        with open(os.path.join(ROOT, "aarch64", "tests", "qwen4_chat_template.jinja"), "rb") as f:
            text = f.read()
        types = {"ffn_gate_exps": q4.T_IQ4_XS, "ffn_up_exps": q4.T_IQ4_XS, "ffn_down_exps": t.T_Q4_K, "attn_qkv_gate": t.T_Q5_K, "hc_attn_up": t.T_Q6_K,
                 "hc_ffn_up": t.T_Q6_K, "ple_key": t.T_BF16, "ple_value": t.T_BF16, "token_embd": t.T_Q5_K, "output": t.T_Q6_K}
        main, rows, width = q4.build(None, text, t.vocabulary(tape.np.random.default_rng(11), q35=True), dim=2048, layers=40, heads=16, kv_heads=2,
                                     head_dim=256, rot=64, hk=16, hv=32, E=256, used=8, F=512, Fs=512, ih=4, top_k=2048, per=8,
                                     mtypes={k + ".weight": v for k, v in types.items()})
        for path, (head, data) in ((file, main), (file + ".ple", q4.build_ple(None, rows, width, q4.T_IQ4_NL))):
            with open(path, "wb") as f:
                f.write(head)
                f.truncate(len(head) + data)
    finally:
        q4.gguf, q4.PRIMES = keep


def qwen35_4b(c, layers, mix):
    """synth_gguf's Qwen3.5 with the 4B's 32 value heads, and a Q4_K_M file's types"""
    meta, t, *rest = synth_gguf.qwen35(c, layers, mix)
    wide = {"attn_gate": 1, "attn_qkv": 1, "ssm_conv1d": 1, "ssm_out": 0, "ssm_a": 0, "ssm_dt": 0, "ssm_alpha": 1, "ssm_beta": 1}
    types = {"token_embd": tape.g.T_Q6_K, "attn_qkv": tape.g.T_Q5_K, "ssm_out": tape.g.T_Q5_K, "ssm_alpha": tape.g.T_Q8_0,
             "ssm_beta": tape.g.T_Q8_0}
    out = []
    for name, shape, ty in t:
        part = name.split(".")[2 if name.startswith("blk.") else 0]
        if part in wide:                            # 2,048 -> 4,096 values, 16 -> 32 heads
            k = wide[part]
            shape = tuple(x + 2048 if i == k and x >= 2048 else 2 * x if i == k else x for i, x in enumerate(shape))
        layer = int(name.split(".")[1]) if name.startswith("blk.") else 0
        q4 = tape.g.T_Q6_K if part in ("attn_v", "ffn_down") and synth_gguf.more_bits(layer, layers) else tape.g.T_Q4_K
        out.append((name, shape, ty if ty == synth_gguf.F32 else types.get(part, q4)))
    meta.update({"qwen35.ssm.time_step_rank": 32, "qwen35.ssm.inner_size": 4096})
    return (meta, out, *rest)


def qwen36_35b(c, layers, mix):
    """Qwen3.6-35B-A3B with experts of a Q4_K_M file's types, the rest in Q8_0, alpha and beta in f32"""
    meta, t, *rest = qwen35_4b(c, layers, mix)
    d, f, e, q4, q5, q6, q8, f32 = c["dim"], 512, 256, tape.g.T_Q4_K, tape.g.T_Q5_K, tape.g.T_Q6_K, tape.g.T_Q8_0, synth_gguf.F32
    out = [("output.weight", (d, c["vocab"]), q6)]
    for name, shape, ty in t:
        part = name.split(".")[2 if name.startswith("blk.") else 0]
        if part in ("ffn_gate", "ffn_up", "ffn_down"):
            up = (d, f) if part != "ffn_down" else (f, d)
            out += [(name.replace(part, part + "_exps"), (*up, e), (q6 if synth_gguf.more_bits(int(name.split(".")[1]), layers) else q5) if part == "ffn_down" else q4),
                    (name.replace(part, part + "_shexp"), up, q8)]
            if part == "ffn_gate":
                b = name[:name.index("ffn_")]
                out += [(b + "ffn_gate_inp.weight", (d, e), f32), (b + "ffn_gate_inp_shexp.weight", (d,), f32)]
            continue
        out.append((name, shape, ty if ty == f32 else f32 if part in ("ssm_alpha", "ssm_beta") else q8))
    meta = {k.replace("qwen35.", "qwen35moe."): v for k, v in meta.items()}
    meta.update({"general.architecture": "qwen35moe", "qwen35moe.expert_count": e, "qwen35moe.expert_used_count": 8,
                 "qwen35moe.expert_feed_forward_length": f, "qwen35moe.expert_shared_feed_forward_length": f})
    return (meta, out, *rest)


QWEN36_35B = qwen36_35b, dict(name="Qwen3.6-35B-A3B", dim=2048, ff=512, heads=16, kv_heads=2, vocab=248320, layers=40), None
MXFP4 = 39


def gpt_oss_20b(c, layers, mix):
    """ggml-org's file of gpt-oss-20b, by its header"""
    p, dim, ff, heads, kv, e = "gpt-oss.", c["dim"], c["ff"], c["heads"], c["kv_heads"], 32
    f32, q8 = synth_gguf.F32, synth_gguf.Q8_0
    meta = {"general.architecture": "gpt-oss", "general.name": c["name"], p + "block_count": layers, p + "context_length": 131072,
            p + "embedding_length": dim, p + "feed_forward_length": ff, p + "attention.head_count": heads, p + "attention.head_count_kv": kv,
            p + "rope.freq_base": 200000.0, p + "attention.layer_norm_rms_epsilon": 1e-5, p + "expert_count": e, p + "expert_used_count": 4,
            p + "attention.key_length": 64, p + "attention.value_length": 64, p + "attention.sliding_window": 128,
            p + "expert_feed_forward_length": ff, p + "rope.scaling.type": "yarn", p + "rope.scaling.factor": 32.0,
            p + "rope.scaling.original_context_length": 4096}
    t = [("output.weight", (dim, c["vocab"]), q8), ("output_norm.weight", (dim,), f32), ("token_embd.weight", (dim, c["vocab"]), q8)]
    for i in range(layers):
        for name, shape, ty in (("attn_k.bias", (64 * kv,), f32), ("attn_k.weight", (dim, 64 * kv), q8), ("attn_norm.weight", (dim,), f32),
                                ("attn_output.bias", (dim,), f32), ("attn_output.weight", (64 * heads, dim), q8), ("attn_q.bias", (64 * heads,), f32),
                                ("attn_q.weight", (dim, 64 * heads), q8), ("attn_sinks.weight", (heads,), f32), ("attn_v.bias", (64 * kv,), f32),
                                ("attn_v.weight", (dim, 64 * kv), q8), ("ffn_down_exps.bias", (dim, e), f32),
                                ("ffn_down_exps.weight", (ff, dim, e), MXFP4), ("ffn_gate_exps.bias", (ff, e), f32),
                                ("ffn_gate_exps.weight", (dim, ff, e), MXFP4), ("ffn_gate_inp.bias", (e,), f32), ("ffn_gate_inp.weight", (dim, e), f32),
                                ("ffn_up_exps.bias", (ff, e), f32), ("ffn_up_exps.weight", (dim, ff, e), MXFP4),
                                ("post_attention_norm.weight", (dim,), f32)):
            t.append(("blk.%d.%s" % (i, name), shape, ty))
    return meta, t, 199998, ["<|startoftext|>", "<|endoftext|>"], {"tokenizer.ggml.pre": "gpt-4o", "tokenizer.ggml.eos_token_id": 199999}


GPT_OSS_20B = gpt_oss_20b, dict(name="gpt-oss-20b", dim=2880, ff=2880, heads=64, kv_heads=8, vocab=201088, layers=24), None
QWEN35_4B = qwen35_4b, dict(name="Qwen3.5-4B", dim=2560, ff=9216, heads=16, kv_heads=4, vocab=248320, layers=32), None


def grids(program, image, file, work):
    """No launch of a file that starts has more workgroups in y or z than the 16 bits that a card reads, so the encoder's limit is another in
    copies of the program: the most that this file has, and one less"""
    sys.path.append(os.path.join(ROOT, "tests", "exact", "gpu"))
    from test_packregs import Program
    p, runs = Program(program), []
    at = p.at(p.syms["enc_grid_max"])
    check("a launch may have 65,535 workgroups in y and z", struct.unpack_from("<I", p.b, at)[0] == 65535)
    for less in (None, 0, 1):
        other = program
        if less is not None:
            other = os.path.join(work, "tie-nv-limit")
            with open(other, "wb") as f:
                f.write(p.b[:at] + struct.pack("<I", most - less) + p.b[at + 4:])
            os.chmod(other, 0o755)
        gpu = Gpu(image)
        rc, out, _ = engine(other, gpu, file, [5] * 40, 2, 512, work)
        runs.append([l["grid"] for l in gpu.list])
        if less is None:
            most = max(max(g[1:]) for g in runs[0])
        elif not less:
            check("  where one may have the %d that a file asks for: the same launches" % most, rc == 0 and runs[1] == runs[0], (rc, out[-300:]))
        else:
            check("  where one may have %d: none has more, and the program says so" % (most - 1), rc != 0 and all(max(g[1:]) < most for g in runs[2]), (rc, out[-300:]))


def launches(a, work):
    program, image = build(os.path.join(work, "b"))
    trace = tracer(a, work, True)
    # a Q4_K_M file's types; then layers whose q, k and v, or gate and up, are of mixed types
    q4, q6, q8 = tape.g.T_Q4_K, tape.g.T_Q6_K, tape.g.T_Q8_0
    mixed = {"blk.0.attn_k.weight": q6, "blk.0.ffn_up.weight": q8, "blk.0.attn_output.weight": q8, "blk.1.attn_v.weight": q8,
             "blk.1.ffn_gate.weight": q6, "blk.1.ffn_up.weight": q6, "blk.1.ffn_down.weight": q8, "token_embd.weight": q4}
    for name, family, types in (("Q4_K_M", "qwen3", ()), ("mixed", "qwen3", mixed), ("Qwen3.5", "qwen35", ()), ("gpt-oss", "gptoss", ()),
                                ("gpt-oss-e", "gptoss-e", ()), ("gpt-oss-q8", "gptoss-q8", ()),
                                ("Qwen3.6", "qwen35moe", ()), ("Qwen3.6-256", "qwen35moe-f4", ()), ("Qwen3.6-Q4_K_M", "qwen35moe-q4", ()),
                                ("Qwen4", "qwen4", ()), ("Lightning", "nemotronmoe", ()), ("Nano-4B", "nemotronh", ()),
                                ("Gemma-4", "gemma4", ()), ("Gemma-4-Q4_K_M", "gemma4-q4", ())):
        if a.only and a.only != name:
            continue
        tape.model(family, os.path.join(work, name + ".gguf"), types)
        longer(os.path.join(work, name + ".gguf"), 4096)
    for name, n, steps, context in RUNS if not a.only else [r for r in RUNS if r[0] == a.only]:
        file = os.path.join(work, name + ".gguf")
        if name.startswith(("gpt-oss", "Qwen3.6", "Qwen4", "Lightning", "Nano", "Gemma")):     # (the x86-64 engine starts them on such a card under test alone)
            one(name, program, image, trace, file, n, steps, context, work, tape.Trace, NEW)
            if not name.startswith("gpt-oss"):       # (no fast mode here yet, or not the x86-64 engine's launches)
                continue
            one(name, program, image, trace, file, n, steps, context, work, tape.Trace, FAST)
            continue
        one(name, program, image, trace, file, n, steps, context, work, tape.Trace)
        if n in (1, 33, 40, 600):
            one(name, program, image, trace, file, n, steps, context, work, tape.Trace, NEW)
        if name != "mixed":
            one(name, program, image, trace, file, n, steps, context, work, tape.Trace, FAST)
    for name, n, steps, context in LONGER:
        if a.only in (None, name):
            one(name, program, image, trace, os.path.join(work, name + ".gguf"), n, steps, context, work, tape.Trace, LONG)
    apart(a, program, image, trace, work)
    # a mixture starts only when it's asked for in its mode
    for name in ("gpt-oss", "Qwen3.6", "Qwen4", "Lightning", "Nano-4B", "Gemma-4"):
        if a.only and name != a.only:
            continue
        file, off = os.path.join(work, name + ".gguf"), {"TIE_EXACT": "1", "TIE_FAST": "1"}
        ran = [m for m, k in (("exact", "sm120-exact-" + generator().exact_version()), ("fast", "sm120-fast"))
               if generator().proofs(k)[1].get(("GB20B", dict(WORKERS)[name])) == []]
        for mode, how, asked in (("exact", EXACT, off), ("exact", EXACT, dict(off, TIE_FAST="t")), ("fast", FAST, off), ("fast", FAST, dict(off, TIE_EXACT="t"))):
            if mode in ran:                             # (gpu/chips.tsv: a Spark has run it with today's kernels)
                continue
            gpu = Gpu(image)
            rc, out, _ = engine(program, gpu, file, [5], 1, 512, work, more=how, asked=asked)
            check("%s, %s mode with %s: refused, nothing launched" % (name, mode, " and ".join("%s=%s" % x for x in asked.items())),
                  rc == 1 and not gpu.list and "no GPU of this kind has run this model yet" in out, (rc, len(gpu.list), out[-300:]))
    # a file of a family that has no graph program here is refused by its name
    if a.only in (None, "Phi-4-mini"):
        file, gpu = os.path.join(work, "Phi-4-mini.gguf"), Gpu(image)
        with open(file, "wb") as f:
            f.write(gen_fam_gguf.build_phi3(np.random.default_rng(3)))
        rc, out, _ = engine(program, gpu, file, [5], 1, 512, work)
        check("Phi-4-mini: refused by its name, nothing launched", rc == 1 and not gpu.list and "does not serve architecture phi3" in out, (rc, len(gpu.list), out[-300:]))
    # fast mode by itself, chunks of every kind of end: it ends well (a chunk of one row takes a written token's kernels)
    for name in ("Q4_K_M", "Qwen3.5"):
        for n in (33, 512, 513, 1025) if a.only in (None, name) else ():
            gpu = Gpu(image)
            rc, out, _ = engine(program, gpu, os.path.join(work, name + ".gguf"), [(i * 79 + 13) % 1000 for i in range(n)], 2, 4096, work, more=("-", "51"))
            here = {kernel_names()[l["at"]] for l in gpu.list}
            check("%s, %d tokens read, fast mode by itself: a prompt's matrices in 8 bits, and the program ends well" % (name, n), rc == 0 and not gpu.wrong and
                  {"k_quant_q8_xs_batch", "k_kq4_glu_128", "k_kq6_imma_128"} <= here and "k_f16p" not in here, (rc, gpu.wrong, sorted(here), out[-300:]))
    # and the x86-64 engine's launches for a card that reads prompts so (TIE_FAST=t: read120_rows.inc)
    for name in ("Q4_K_M", "Qwen3.5"):
        for n in (40, 512, 600, 1100) if a.only in (None, name) else ():
            ids, file, gpu = [(i * 79 + 13) % 1000 for i in range(n)], os.path.join(work, name + ".gguf"), Gpu(image)
            t = tape.traced(trace, file, work, ids, 2, 4096, True, True)
            rc, out, _ = engine(program, gpu, file, ids, 2, 4096, work, more=("-", "51"))
            r = same8(t, gpu) if rc == 0 and not gpu.wrong else (gpu.wrong, out)
            ok = isinstance(r, tuple) and isinstance(r[0], int)
            check("%s, %d tokens read in 8 bits: %s launches as the x86-64 engine's" % (name, n, r[0] if ok else ""), ok, r)
    # matrices cut into a share an SM: none without a step, on any card.  It would write no part of a tile, and the fixup would add what an older launch left there
    synth_gguf.MODELS.update({"qwen35-4b": QWEN35_4B})
    for sms in ("48", "82", "188") if a.only in (None, "shares") else ():
        exe = os.path.join(work, "tieops-" + sms)
        subprocess.run(["sh", os.path.join(ROOT, "scripts", "gpu", "trace", "link120.sh"), "ops", exe], check=True, env=dict(os.environ, TRACE_SMS=sms), stdout=subprocess.DEVNULL)
        for model in ("qwen3-4b", "qwen35-4b"):
            file, cut, bad = os.path.join(work, "shares.gguf"), 0, []
            head, data, _ = synth_gguf.build(model)
            with open(file, "wb") as o:
                o.write(head)
                o.truncate(len(head) + data)
            for n in (100, 200, 300, 500):
                with open(os.path.join(work, "ids"), "w") as o:
                    o.write(",".join(str(i % 1000) for i in range(n)))
                subprocess.run([exe, file, "ids", "ids", "1"], check=True, cwd=work, env=dict(os.environ, TIE_MAX_SEQ="4096", TIE_FAST="t"), stdout=subprocess.DEVNULL)
                t = Shapes(exe, os.path.join(work, "trace.bin"))
                for x in t.steps:
                    if x[0] == "L" and "k_kq_fixup" in t.kernel(x[1])[3]:
                        steps, tiles, shares = struct.unpack_from("<3I", x[2], 0x17c)
                        w = tiles * ((n + 127) // 128) % shares * steps
                        ends = [i * w // shares & ~1 for i in range(shares + 1)]
                        cut += 1
                        if w and any(p == q for p, q in zip(ends, ends[1:])):
                            bad.append((n, steps, tiles, shares))
            check("%s on %s SMs: %d matrices cut into shares, each with a step or more" % (model, sms, cut), cut and not bad, bad[:4])
    # a second conversation in one run starts where the first did
    gen = generator()
    version = gen.exact_version()
    proofs = gen.proofs("sm120-exact-" + version)[1]
    for family, name in (("qwen3", "Q4_K_M"), ("qwen35", "Qwen3.5")):
        if a.only and name != a.only:
            continue
        file = os.path.join(work, name + ".gguf")
        gpu = Gpu(image)
        clean = Recurrent(gpu) if family == "qwen35" else None
        rc, out, _ = engine(program, gpu, file, [5, 6, 7], 3, 4096, work, times=2)
        first = next(i for i, l in enumerate(gpu.list) if kernel_names()[l["at"]].startswith("k_x_embed"))
        talk = [(l["at"], l["const"], l["grid"]) for l in gpu.list[first:]]
        said = True
        for chip, called in (((0x1B0, 0xB), "GB20B"), ((0x1B0, 2), "GB202"), ((0x1C0, 1), "unknown (architecture 0x1c0, implementation 0x1)")):
            rc2, o, _ = engine(program, Gpu(image, chip=chip), file, [5], 1, 512, work)
            words = {None: "are not proven on this chip yet", True: "ran right on this chip before\n",
                     False: "ran right on this chip before, but some have other bytes now"}
            state = not proofs[called, family] if (called, family) in proofs else None
            said = said and rc2 == 0 and "chip: %s, tie-exact/%s: its sm_120 kernels %s" % (called, version, words[state]) in o
        check("%s: the chip is named, and whether it is proven" % name, said, o[:1500])
        check("%s, two prompts in one run: the same launches twice" % name, rc == 0 and not gpu.wrong and talk[:len(talk) // 2] == talk[len(talk) // 2:] and
              out.count(", tokens 0 0 0") == 2, (rc, gpu.wrong, len(talk), out[-500:]))
        # an id past the embedding's last row, and one whose low half is an id: refused, nothing launched for it
        for bad in (1 << 18, (1 << 32) + 5):
            wrong = Gpu(image)
            rc, out, _ = engine(program, wrong, file, [5, bad], 1, 512, work)
            check("%s: a prompt with the id %d is refused" % (name, bad), rc == 1 and "each one of the model's" in out and "answer 1" not in out, (rc, out[-500:]))
        # with a clock on every launch, 500 that do next to nothing go first: what they read and write is computed
        # for some of them (the model's memory refuses an address that nothing is mapped at, as the GPU does)
        small, gpu = Copies(), Gpu(image)
        gpu.work = small.work
        rc, out, _ = engine(program, gpu, file, [5], 1, 4096, work, more=("-", "3", os.path.join(work, "profile")))
        check("%s: the clocked run's first launches copy 256 numbers, and nothing else is touched" % name,
              rc == 0 and not gpu.wrong and small.seen == 500 and small.right == 3, (rc, gpu.wrong, small.seen, small.right, out[-500:]))
        if name == "Q4_K_M":
            grids(program, image, file, work)
        if clean:
            check("%s: the second prompt finds its recurrent states zero" % name, clean.found == [True] * 8, clean.found)


class Copies:
    """nv_floor's launches: the first, the second and the last on the SASS emulator"""

    def __init__(self):
        import xemu
        import xtest

        class Mem(xemu.Memory):                         # the model's, which refuses an address that nothing is mapped at
            def __init__(self, m):
                self.m = m

            def read(self, va, n):
                return bytes(self.m.rd(va, n))

            def write(self, va, data):
                self.m.wr(va, data)
        self.memory = Mem
        self.names, self.seen, self.right = kernel_names(), 0, 0
        self.k = xtest.kernels('%include "exact_kernels.inc"\n%include "exact_tail.inc"\n')

    def work(self, m, l):
        m.answer(l["const"])
        name = self.names[l["at"]]
        if name not in ("k_x_last", "k_x_copy") or self.seen == 500:
            return
        self.seen += 1
        if self.seen not in (1, 2, 500):
            return

        to, at = struct.unpack_from("<QQ", l["const"], 0x160)
        want = struct.pack("<256f", *(self.seen + i / 4 for i in range(256)))
        m.wr(at, want)
        try:
            self.k.launch(name, l["grid"], l["block"][0], bytes(l["const"][0x160:0x300]), self.memory(m), shmem=0x400, audit=False)
        except RuntimeError as e:
            raise Wrong("launch %d: %s" % (m.launches, e))
        self.right += bytes(m.rd(to, 1024)) == want


class Recurrent:
    """What each prompt finds in the DeltaNet layers' states, which this GPU then fills"""

    def __init__(self, gpu):
        self.names, self.found = kernel_names(), []
        gpu.work = self.work

    def work(self, m, l):
        m.answer(l["const"])
        name = self.names[l["at"]]
        at = {"k_x_cstate35": (0x170, 0x190, 12), "k_x_delta35": (0x188, 0x19C, 128 * 128 * 4)}.get(name)
        if at:                                      # state, its rows (a value head's: 128 x 128), a row's bytes
            va, n = struct.unpack_from("<Q", l["const"], at[0])[0], struct.unpack_from("<I", l["const"], at[1])[0] * at[2]
            if struct.unpack_from("<I", l["const"], 0x1A0)[0] == 3:             # a prompt
                self.found.append(not any(m.rd(va, n)))
            m.wr(va, b"\1" * n)


def generator():
    """gpu/arm64/gen.py (under a name of its own)"""
    spec = importlib.util.spec_from_file_location("arm64_gen", os.path.join(ROOT, "gpu", "arm64", "gen.py"))
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    return gen


def alone(name, xemu):
    """A kernel of kernels_sm120_prefill.asm by itself -> its sm_86 form"""
    d = os.path.join(ROOT, "00-engine", "kernels", "sm86", "qwen35-moe")
    with open(os.path.join(d, "kernels_sm120_prefill.asm")) as f:
        t = f.read()
    t = t[t.index("KERNEL " + name[len("q35_"):] + "\n"):]
    with open(os.path.join(d, "kernels.asm")) as f:
        numbers = "".join(re.findall(r"^%define\s+F32_\w+\s+0x\w+[^\n]*\n", f.read(), re.M))
    return xemu.assemble('%include "sass_qwen35_ext.inc"\n' + numbers + t[:t.index("FINISH\n") + 7], extra_inc=[d + "/"])[0]


def one_kernel(o, name):
    """A kernel's bytes from the x86-64 engine's program"""
    sec, v = next((n, v) for s, n, v in o.syms if s == name)
    end = min([x for s, n, x in o.syms if n == sec and x > v and "." not in s and s.startswith(("k_", "q35_", "sass_", "ma_k_"))])
    s = next(s for s in o.sec if s[3] <= v < s[3] + s[5] and s[1] == 1)
    return o.b[s[4] + v - s[3]:s[4] + end - s[3]]


def f16p(xemu):
    """k_f16p's sm_86 form"""
    with open(os.path.join(ROOT, "gpu", "arm64", "f16p.asm")) as f:
        return xemu.assemble(f.read().replace('%include "sass_sm86.inc"\n', ""))[0]


def after(m, l):
    """k_x_attn35_c, _cl: where the keys and values of the positions behind its token's lie, up to the end of a tile of 32: (address, bytes)"""
    c = l["const"]
    keys, values, state = struct.unpack_from("<3Q", c, 0x170)
    n, stride, same = struct.unpack("<I", m.rd(state + 20, 4))[0] + 1, *(struct.unpack_from("<I", c, at)[0] for at in (0x190, 0x1b4))
    return [(va + head * stride + 1024 * n, 1024 * (-n % 32)) for va in (keys, values) for head in {x & ~same for x in range(l["grid"][0])} if n % 32]


def emulator(wrote=None):
    """-> work() for Gpu, which puts (address, bytes) of each write of this process into `wrote`: the sm_86 form of each kernel, by name, on the SASS emulator.  A matrix's groups are
    shared out over this machine's cores."""
    sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
    import replay
    import xemu
    name_at = kernel_names()
    tieops = os.path.join(ROOT, "build", "gpu", "ops", "tieops")
    if not os.path.exists(tieops):
        subprocess.run(["sh", os.path.join(ROOT, "scripts", "gpu", "ops.sh")], check=True, stdout=subprocess.DEVNULL)
    gen = generator()
    obj = gen.Obj(tieops)
    at = {n: v for n, _, v in obj.syms if n}
    with open(tieops, "rb") as f:
        elf = f.read()
    off, size, num = struct.unpack_from("<Q", elf, 32)[0], *struct.unpack_from("<HH", elf, 54)
    seg = [struct.unpack_from("<IIQQQQQQ", elf, off + i * size) for i in range(num)]
    images, fx = {}, {}

    class Mem(xemu.Memory):                         # the model's, which refuses an address that nothing is mapped at
        def __init__(self, m):
            self.m, self.on = m, (set(), set()) if m.touch else None

        def read(self, va, n):
            if self.on:
                self.on[0].update(range(int(va) >> 6, int(va) + n + 63 >> 6))
            return bytes(self.m.rd(va, n))

        def write(self, va, data):
            self.m.wr(va, data)
            if self.on:
                self.on[1].update(range(int(va) >> 6, int(va) + len(data) + 63 >> 6))
            if wrote is not None:
                wrote.append((int(va), len(data)))

    def work(m, l):
        name = l["name"] = name_at[l["at"]]
        a = at.get(name[:-1] if name == "k_kq4_imma_128r" else name)     # (gen.py: marked operands, the same results)
        if name == "k_f16p":                        # this engine's own
            a, s, e = 0, name, None
            if s not in images:
                images[s] = xemu.Kernels(f16p(xemu), {})
        elif name.startswith(("q35_k_delta_chunk_", "q35_k_delta_gates_log")):
            a, s, e = 0, name, None
            if s not in images:
                code, syms = replay.delta_chunks()
                images[s] = xemu.Kernels(code[syms[name[4:]]:], {})
        elif name.startswith("k_fx_") or a is None and name.startswith(("k_x_ge_", "k_x_gate_", "k_x_quant_l")):     # a mixture's own: in no sm_86 build
            s, e = "k_fx", None
            if s not in images:
                images[s] = replay.fast_experts()
                fx.update(images[s].syms)
            a = fx[name]
        elif name.startswith("k_att"):
            a, s, e = 0, name, None
            if s not in images:
                images[s] = xemu.Kernels(replay.attention(name), {})
        elif name.endswith("_hmma_t"):              # one of gen.py's TURNED
            a, s, e = 0, name, None
            if s not in images:
                images[s] = xemu.Kernels(gen.turned(one_kernel(obj, name[:-1] + "sm86")), {})
        elif a is None:                             # one that upstream has for Blackwell alone: its source, assembled for sm_86
            a, s, e = 0, name, None
            if s not in images:
                images[s] = xemu.Kernels(alone(name, xemu), {})
        else:
            s, e = next((at[x], at[y]) for x, y in replay.IMAGES.items() if x in at and at[x] <= a < at[y])
        if s not in images:
            p = next(p for p in seg if p[0] == 1 and p[3] <= s < p[3] + p[5])
            images[s] = xemu.Kernels(elf[p[2] + s - p[3]:p[2] + e - p[3]], {})
        k, grid, t0 = images[s], l["grid"], time.time()
        k.syms = {"e": a - s if e else fx.get(name, 0) if s == "k_fx" else 0}
        ctas = [(x, y, z) for z in range(grid[2]) for y in range(grid[1]) for x in range(grid[0])]
        n = int(os.environ.get("JOBS") or os.cpu_count()) if name.startswith(("k_x_mv_", "k_x_mm_", "k_x_cv_", "k_x_gr_", "k_x_ge_", "k_x_gs_", "k_fx_", "k_x_ip_", "k_matvec_", "k_gemm_", "k_kq", "q35_k_gem", "q35_k_matvec_", "k_att", "q35_k_delta_chunk_")) and len(ctas) > 16 else 1

        # One token's attention computes a tile's 32 scores (exact_attn35b.inc) and leaves those of later positions out: it reads keys there, which the next
        # token of a pass may be writing.  They are no number here while it runs, so if one of them counted, the scores would show it
        later = [(at, m.rd(at, size)) for at, size in after(m, l)] if m.touch and name.startswith("k_x_attn35_c") else []
        for at_, was in later:
            m.wr(at_, b"\xff" * len(was))

        def some(c):
            mem = Mem(m)
            k.launch("e", grid, l["block"][0], bytes(l["const"][0x160:0x300]), mem, shmem=max(l["shared"], 0x400), ctas=c, audit=False)
            if m.touch:
                for at_, was in later:
                    mem.on[0].difference_update(range(at_ >> 6, at_ + len(was) >> 6))
                with open(m.touch, "ab") as f:
                    f.write(b"".join(struct.pack("<3I%dQ" % len(s), m.launches, kind, len(s), *s) for kind, s in enumerate(mem.on)))
                    f.flush()
        pids = []
        for i in range(1, n):                       # (the model's memory is a file that they share)
            pid = os.fork()
            if not pid:
                try:
                    some(ctas[i::n])
                    os._exit(0)
                finally:
                    os._exit(1)
            pids.append(pid)
        some(ctas[::n])
        if any(os.waitpid(p, 0)[1] for p in pids):
            raise Wrong("launch %d, %s: the emulator stopped" % (m.launches, name))
        for at_, was in later:
            m.wr(at_, was)
        print("  %3d %-16s %s x %d  %.1f s" % (m.launches, name, "x".join(map(str, grid)), l["block"][0], time.time() - t0), flush=True)
    work.computes = True
    return work


def wider(path, n):
    """Qwen4's small file attends 64 positions, and this engine's context ends there: n of them"""
    key = b"qwen4exp.attention.indexer.top_k" + struct.pack("<I", 4)
    with open(path, "r+b") as f:
        at = f.read(1 << 24).index(key + struct.pack("<I", 64)) + len(key)
        f.seek(at)
        f.write(struct.pack("<I", n))


def cases(a, table):
    """The table's rows that were asked for; with --prompt each file once, and a prompt of so many tokens"""
    seen = set()
    for name, family, types, prompt, steps in table:
        if a.only in (None, name) and not (a.prompt and name in seen):
            seen.add(name)
            yield (name, family, types, a.prompt, 1) if a.prompt else (name, family, types, prompt, steps)


def whole(a, work):
    """Small models from the file to the tokens"""
    program, image = build(os.path.join(work, "b"))
    # Exact mode reads a layer's Q6_K rows as they are for a written token and as Q8_0 rows for a prompt's (docs/EXACT.md), and
    # the CPU engine shows all scores after a prompt only: after a written token they can be compared where no layer has Q6_K
    q4, q8 = tape.g.T_Q4_K, tape.g.T_Q8_0
    plain = {"blk.0.attn_v.weight": q4, "blk.0.ffn_down.weight": q8}
    for name, family, types, prompt, steps in cases(a, (("Q4_K_M", "qwen3", (), 9, 3), ("no Q6_K in the layers", "qwen3", plain, 40, 2),
                                               ("Qwen3.5", "qwen35", (), 9, 3), ("Qwen3.5-Q8_0", "qwen35-q8", (), 9, 3), ("Qwen3.5-Q8_0", "qwen35-q8", (), 40, 2), ("gpt-oss", "gptoss", (), 9, 3), ("gpt-oss", "gptoss", (), 40, 2),
                                               ("gpt-oss-e", "gptoss-e", (), 21, 3), ("gpt-oss-q8", "gptoss-q8", (), 9, 3), ("Qwen3.6", "qwen35moe", (), 9, 3), ("Qwen3.6", "qwen35moe", (), 40, 2),
                                               ("Qwen3.6-Q4_K_M", "qwen35moe-q4", (), 33, 2),
                                               ("Qwen4", "qwen4", (), 9, 3), ("Qwen4", "qwen4", (), 33, 2),
                                               ("Lightning", "nemotronmoe", (), 9, 3), ("Lightning", "nemotronmoe", (), 40, 2),
                                               ("Lightning-ahead", "nemotronmoe", (), 40, 2),       # (its experts' rows fetched ahead: HOW_AHEAD)
                                               ("Nano-4B", "nemotronh", (), 9, 3), ("Nano-4B", "nemotronh", (), 40, 2),
                                               ("Gemma-4", "gemma4", (), 9, 3), ("Gemma-4", "gemma4", (), 40, 2),
                                               ("Gemma-4-Q4_K_M", "gemma4-q4", (), 9, 3), ("Gemma-4-Q4_K_M", "gemma4-q4", (), 40, 2))):
        file = os.path.join(work, "model.gguf")
        tape.model(family, file, types)
        if a.prompt:
            longer(file, 4096)
            if family == "qwen4":
                wider(file, 2048)
        table = ["--ple", file + ".ple"] if family == "qwen4" else []
        cpu_engine = a.cpu and a.cpu + ("-qwen35" if family.startswith(("qwen35", "qwen4")) and not NATIVE else "")     # (ARM64's one engine has both)
        ids = [(i * 79 + 13) % 1000 for i in range(prompt)]
        gpu = Gpu(image, emulator())
        gpu.last_first = a.last_first
        t0 = time.time()
        rc, out, scores = engine(program, gpu, file, ids, steps, 4096, work, None, more=("-", str(35 + 256)) if name == "Lightning-ahead" else ("-", a.how) if a.prompt else ("-", str(35 + a.more)) if a.more else ())
        if steps > 1:
            newer(name, gpu, False)
        if prompt >= 16 and not (a.prompt and int(a.how) & BEFORE):
            tiled(name, gpu)
        print(out)
        if family == "nemotronmoe" and prompt >= 16:
            ahead = [any(l["const"][0x1d4:0x1e4]) for l in gpu.list if l.get("name") == "k_x_gd_q40"]
            check("%s, %d tokens read: the experts' rows are%s fetched ahead" % (name, prompt, "" if name == "Lightning-ahead" else " not"),
                  ahead and all(x == (name == "Lightning-ahead") for x in ahead), ahead)
        check("%s: %d launches in %.0f s, the program ends well" % (name, gpu.launches, time.time() - t0), rc == 0 and not gpu.wrong, (rc, gpu.wrong))
        got = [int(x) for x in re.search(r", tokens(.*)", out).group(1).split()] if ", tokens" in out else []
        n = len(scores) // steps
        for k in range(steps if a.cpu and n else 0):
            if k == 0 or types or family not in ("qwen3", "gemma4-q4"):     # (the others read one kind of rows for both)
                f = os.path.join(work, "cpu.f32")
                subprocess.run([cpu_engine, "-m", file, "-c", "4096", "--tokens", ",".join(map(str, ids + got[:k])), "-n", "1", "--exact",
                                "--dump-logits", f, *table], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                with open(f, "rb") as g:
                    want = g.read()
                x, y = scores[k * n:(k + 1) * n], want[:n]
                diff = sum(x[i:i + 4] != y[i:i + 4] for i in range(0, n, 4))
                check("%s, %d tokens read, %d written: %d scores are the CPU engine's" % (name, prompt, k, n // 4), not diff and len(x) == len(y),
                      "%d differ" % diff)
        if a.cpu and n:                             # each token as the CPU engine writes it: its id and its log-probability over all scores
            cpu = gen_steps.steps([cpu_engine], file, ids, steps, ["--exact", "-c", "4096", *table])
            lnp = [int(x, 16) for x in re.search(r"# lnp (.*)", out).group(1).split()]
            want = [(struct.unpack_from("<Q", b)[0], struct.unpack_from("<I", b, 16)[0]) for b in cpu] if isinstance(cpu, list) else cpu
            check("%s: %d tokens written, each one and its log-probability the CPU engine's" % (name, steps), want == list(zip(lnp, got)), (want, lnp, got))
    if not a.only or a.only == "not-finite":        # the LM head's first row has a scale that is no number: so has its score, and there is no token
        file = os.path.join(work, "model.gguf")
        tape.model("qwen3", file, ())
        x = fuzz_gguf.Gguf(file)
        head = {name: (kind, off) for name, _, kind, off in x.tn if name in ("output.weight", "token_embd.weight")}
        kind, off = head.get("output.weight", head["token_embd.weight"])
        assert kind == tape.g.T_Q6_K                # (a block's scale is its last two bytes)
        with open(file, "r+b") as f:
            f.seek(x.data + off + 208)
            f.write(struct.pack("<H", 0x7E00))
        rc, out, _ = engine(program, Gpu(image, emulator()), file, [13, 92, 171], 3, 4096, work, None)
        check("scores that are no numbers: no token, and the program says so", rc == 1 and "there is no token" in out and "answer 1" not in out, (rc, out[-400:]))


BEFORE = 512 | 8                        # HOW_BEFORE, HOW_NEW: none of what a card takes by itself


def newer(name, gpu, fast):
    """The programs that a written token's matrices and router run on with Qwen's mixtures (the gate's is for rows of 2,048 values: shape), and two
    branches a layer side by side (with --last-first the second goes first)"""
    if not name.startswith(("Qwen3.6", "Qwen4")):
        return
    n = {l.get("name") for l in gpu.list}
    want = {"k_x_rdots_1"} | ({"k_fx_ge_iq4xs" if fast else "k_x_ge_iq4xs"} if name == "Qwen4" else {"k_x_ge_q4kg"}) | ({"k_x_ge_q80"} if name != "Qwen3.6-Q4_K_M" else set())    # (its other matrices aren't in Q8_0)
    check("%s: a written token on its newer programs, %d times two branches side by side" % (name, gpu.forks), want <= n and gpu.forks, (sorted(want - n), sorted(n)))


def tiled(name, gpu):
    """The programs of a prompt's chunk with Qwen's mixtures: its router, its F32 alpha and beta and its 8-bit rows on the kernels that read a row once,
    and none on the older ones"""
    if not name.startswith(("Qwen3.6", "Qwen4")):
        return
    n = {l.get("name") for l in gpu.list}
    want, old = {"k_x_rdots_c", "k_x_quant_l"}, {"k_x_rdots", "k_x_quant", "k_x_dot_f32f", "k_x_dot_f32g"}
    check("%s: a prompt's router, alpha, beta and 8-bit rows on the newer programs" % name, want <= n, (sorted(want - n), sorted(n & old)))


KEPT = {"k_x_cvf_q5kg", "k_x_cvf_q6kg", "k_x_cvg_iq4xs"}


def keep(a, work):
    """The experts' converted rows kept beside the model: a prompt read twice gives the scores it gives without them, bit by bit, both times (Qwen4 in exact mode alone: its
    small file takes long), and each matrix that is kept is converted once, whole; without the memory for them nothing is kept.  Exact mode is asked for it (HOW_KEEP).  Fast mode does
    it by itself with the Q6_K ones; the others it reads as they are, but for so short a prompt it converts them each time"""
    program, image = build(os.path.join(work, "b"))
    for name, family, prompt, modes in (("Qwen3.6", "qwen35moe", 40, 2), ("Qwen4", "qwen4", 33, 1)):
        if a.only and name != a.only:
            continue
        file = os.path.join(work, "model.gguf")
        tape.model(family, file, ())
        ids = [(i * 79 + 13) % 1000 for i in range(prompt)]
        for mode, how, runs, stay in (("exact", 35, (("as it was", 0, 100, 1), ("kept", 4096, 100, 2), ("no memory for them", 4096, 16, 1)), KEPT),
                                      ("fast", 51, (("no memory for them", 0, 16, 1), ("kept", 0, 100, 2)), {"k_x_cvf_q6kg"}))[:modes]:
            got = {}
            for what, more, free, times in runs:
                gpu = Gpu(image, emulator() if what != "no memory for them" or mode == "fast" else None)
                if free <= 16:
                    gpu.free_kib = free << 20
                rc, out, scores = engine(program, gpu, file, ids, 1, 1024, work, None, times=times, more=("-", str(how + more)))
                made = collections.Counter()
                for l in gpu.list:
                    if kernel_names()[l["at"]] in KEPT:
                        made[kernel_names()[l["at"]]] += l["grid"][0]
                got[what] = scores, made, "kept beside the model" in out
                check("%s, %s mode, the experts' rows %s: the program ends well" % (name, mode, what), rc == 0 and not gpu.wrong, (rc, gpu.wrong, out[-400:]))
            was, kept, none = got[runs[0][0]], got["kept"], got["no memory for them"]
            check("    the same scores, both times", was[0] and was[0] * 2 == kept[0], (len(was[0]), len(kept[0])))
            check("    converted once, not twice", kept[2] and any(was[1][k] for k in stay) and kept[1] == {k: n * (1 if k in stay else 2) for k, n in was[1].items()}, (was[1], kept[1:]))
            check("    without the memory for them: as it was", none[1:] == (was[1], False), (was[1], none[1:]))


def fast(a, work):
    """Fast mode, small models from the file to the scores, against the CPU engine's exact ones.  It keeps no contract:
    the bounds are tests/exact/gpu/fast_prompts.py's.  A score has to be within 0.005 of the scores' spread after a prompt,
    six times that after a written token and for the small Qwen3.5 (there the CPU engine's --fast is 0.016 off on one
    machine and not at all on another, whose cores have no faster way), or 8 times what the CPU engine's own --fast is off; the first choice exact mode's,
    or no further below it than that"""
    import numpy as np
    program, image = build(os.path.join(work, "b"))
    q4 = tape.g.T_Q4_K
    for name, family, types, prompt, steps in cases(a, (("Qwen3", "qwen3", {"blk.0.attn_v.weight": q4, "blk.0.ffn_down.weight": q4}, 9, 3),
                                               ("Qwen3", "qwen3", (), 40, 1), ("Qwen3", "qwen3", (), 100, 1),
                                               ("Qwen3.5", "qwen35", (), 9, 3), ("Qwen3.5", "qwen35", (), 32, 2), ("Qwen3.5", "qwen35", (), 41, 2),
                                               ("Qwen3.5-Q8_0", "qwen35-q8", (), 9, 3), ("Qwen3.5-Q8_0", "qwen35-q8", (), 41, 2),
                                               ("gpt-oss", "gptoss", (), 9, 3), ("gpt-oss", "gptoss", (), 40, 2), ("gpt-oss", "gptoss", (), 130, 1), ("gpt-oss-e", "gptoss-e", (), 21, 3),
                                               ("gpt-oss-q8", "gptoss-q8", (), 9, 3), ("gpt-oss-q8", "gptoss-q8", (), 130, 1), ("Qwen3.6", "qwen35moe", (), 9, 3),
                                               ("Qwen3.6", "qwen35moe", (), 41, 2), ("Qwen3.6-Q4_K_M", "qwen35moe-q4", (), 33, 3), ("Qwen3.6", "qwen35moe", (), 130, 1), ("Qwen3.6-Q4_K_M", "qwen35moe-q4", (), 130, 1),
                                               ("Qwen4", "qwen4", (), 9, 3), ("Qwen4", "qwen4", (), 41, 2),
                                               ("Lightning", "nemotronmoe", (), 9, 3), ("Lightning", "nemotronmoe", (), 41, 2),
                                               ("Nano-4B", "nemotronh", (), 9, 3), ("Nano-4B", "nemotronh", (), 41, 2),
                                               ("Gemma-4", "gemma4", (), 9, 3), ("Gemma-4", "gemma4", (), 41, 2), ("Gemma-4", "gemma4", (), 130, 1),
                                               ("Gemma-4-Q4_K_M", "gemma4-q4", (), 3, 1), ("Gemma-4-Q4_K_M", "gemma4-q4", (), 40, 1))):
        file = os.path.join(work, "model.gguf")
        tape.model(family, file, types)
        if a.prompt:
            longer(file, 4096)
            if family == "qwen4":
                wider(file, 2048)
        table = ["--ple", file + ".ple"] if family == "qwen4" else []
        cpu_engine = a.cpu + ("-qwen35" if family.startswith(("qwen35", "qwen4")) and not NATIVE else "")
        # (Gemma's in Q4_K and Q6_K: scripts/gpu/test_fast_prompts.sh's prompt.  With the other one both engines are KL 7e-3 to 9e-3 off: so small a mixture takes
        # another expert for a rounding, and a third of its answer is that expert's)
        ids = [30 + 27 * i % 980 if family == "gemma4-q4" else (i * 79 + 13) % 1000 for i in range(prompt)]
        gpu = Gpu(image, emulator())
        gpu.last_first = a.last_first
        rc, out, scores = engine(program, gpu, file, ids, steps, 4096, work, None, more=("-", str(int(a.how) + a.more)))
        if steps > 1 and not int(a.how) & BEFORE:
            newer(name, gpu, True)
        if prompt >= 16 and not int(a.how) & BEFORE:
            tiled(name, gpu)
        got = [int(x) for x in re.search(r", tokens(.*)", out).group(1).split()] if ", tokens" in out else []
        check("%s, fast mode, %d tokens read: %d launches, the program ends well" % (name, prompt, gpu.launches), rc == 0 and not gpu.wrong and len(got) == steps,
              (rc, gpu.wrong, out[-500:]))
        dense = {l.get("name") for l in gpu.list} & {"k_gemm_q4_k_hmma_sm86", "k_gemm_q6_k_hmma_sm86"}
        few = {l.get("name") for l in gpu.list}
        if a.how in ("51", "1075") and family in ("qwen3", "qwen35") and prompt > 9:
            check("%s, %d tokens read: a prompt's matrices in 8 bits%s" % (name, prompt, "" if a.how == "51" else ", but Q6_K ones of few rows as f16"), "k_kq4_glu_128" in few and
                  ({"k_f16p", "k_gemm_q6_k_hmma_sm86"} <= few) == (a.how == "1075"), sorted(few))
        if family == "qwen35" and a.how == "563":
            check("%s, %d tokens read: a prompt's Q4_K matrices and all Q6_K ones on Qwen3's kernels" % (name, prompt), len(dense) == 2 and not any(
                l.get("name", "").startswith(("q35_k_gemm_q4k", "q35_k_gemm_q6k", "q35_k_gemv_q6k", "q35_k_matvec_q6")) for l in gpu.list), sorted({l.get("name") for l in gpu.list}))
        for k in range(len(got)):
            f, u = os.path.join(work, "cpu.f32"), {}
            for mode in ("--exact", "--fast"):
                subprocess.run([cpu_engine, "-m", file, "-c", "4096", "--tokens", ",".join(map(str, ids + got[:k])), "-n", "1", mode,
                                "--dump-logits", f, *table], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                u[mode] = np.fromfile(f, np.float32)
            y = u["--exact"]
            x = np.frombuffer(scores, np.float32).reshape(steps, -1)[k][:len(y)]
            y = y[:len(x)]
            spread = float(y.max() - y.min())
            e, own = (float(np.abs(v[:len(y)] - y).max()) / spread for v in (x, u["--fast"]))
            p, q = (np.exp(v.astype(np.float64) - v.max()) for v in (y, x))
            p, q = p / p.sum(), q / q.sum()
            lim = max(0.005 if k == 0 and family == "qwen3" else 0.03, 8 * own)
            check("%s, fast mode, %d tokens read, %d written: %.1e of the spread from exact mode's scores (the CPU engine's fast mode %.1e), KL %.1e, first choice %d (%d)" % (
                name, prompt, k, e, own, float((p * np.log(p / q)).sum()), x.argmax(), y.argmax()),
                bool(np.isfinite(x).all()) and e <= lim and y.max() - y[x.argmax()] <= lim * spread, "at most %.1e" % lim)


def planted(work, nth, prompt, row, value, width):
    """work() for Gpu, and behind the nth embedding (0: the prompt's) that value in that row of what it wrote"""
    seen = []

    def run(m, l):
        import numpy as np
        work(m, l)
        if "embed" not in l["name"]:
            return
        seen.append(l["name"])
        if len(seen) != nth + 1:
            return
        n = prompt if nth == 0 else 1
        for off in (0x160, 0x168, 0x170):           # its output: the one argument with rows of numbers like these
            va, = struct.unpack_from("<Q", l["const"], off)
            try:
                x = np.frombuffer(bytes(m.rd(va, n * width * 4)), np.float32)
            except Exception:                       # (the model says so in its own way when nothing is mapped there)
                continue
            if np.isfinite(x).all() and 1e-6 < np.abs(x).max() < 1e6 and (np.abs(x) > 1e-9).mean() > .9:
                m.wr(va + (row * width + 7) * 4, struct.pack("<f", value))
                run.done = True
                return
    run.done, run.computes = False, True
    return run


def lost(a, work):
    """A prompt's row that isn't finite ends the request in every family (prog_nv.inc, finite), also one that is not the last, which the 8-bit
    rows would hide.  And one of a written token: its scores aren't finite, or are all one number (prog_nv.inc, out_token)"""
    import numpy as np
    program, image = build(os.path.join(work, "b"))
    fast_, exact = ("-", a.how), ()
    for name, family, _, how, rows in cases(a, [(n, f, (), h, r) for n, f in (("Qwen3", "qwen3"), ("Qwen3.5", "qwen35"), ("gpt-oss", "gptoss"), ("Qwen3.6", "qwen35moe"), ("Qwen4", "qwen4"),
                                                                              ("Lightning", "nemotronmoe"), ("Nano-4B", "nemotronh"), ("Gemma-4", "gemma4"))
                                                for h, r in ((fast_, ((20, math.inf), (39, math.nan))), (exact, ((20, math.nan),)))]):
        file = os.path.join(work, "model.gguf")
        tape.model(family, file, ())
        with open(file, "rb") as f:
            width, = struct.unpack("<I", re.search(rb"\.embedding_length\x04\0\0\0(....)", f.read(1 << 24), re.S).group(1))
        ids, mode = [(i * 79 + 13) % 1000 for i in range(40)], "fast" if how else "exact"
        for row, value in rows:
            p = planted(emulator(), 0, len(ids), row, value, width)
            rc, out, _ = engine(program, Gpu(image, p), file, ids, 2, 4096, work, None, more=how)
            check("%s, %s mode: %s in row %d of 40: no token, and the program says so" % (name, mode, value, row), p.done and rc == 1 and "there is no token" in out and "answer 1" not in out,
                  (p.done, rc, out[-300:]))
        if name == "Qwen3":                         # a look that is in the graph and doesn't run: its word still says so
            does, names = emulator(), kernel_names()
            rc, out, _ = engine(program, Gpu(image, lambda m, l: names[l["at"]] == "k_x_fin" or does(m, l)), file, ids, 2, 4096, work, None, more=how)
            check("%s, %s mode: the look at a prompt's rows doesn't run: no token, and the program says so" % (name, mode), rc == 1 and "nobody had written its result" in out and "answer 1" not in out,
                  (rc, out[-300:]))
        if name == "Qwen3" and how:                 # the switch: a card whose line in look_cards.inc says 0 has no look, unless HOW asks
            with open(os.path.join(ROOT, "gpu", "bm", "runtime", "ops", "look_cards.inc")) as f:
                has = re.search(r"^    dd 'sm12', 48, ([01])", f.read(), re.M)[1] == "1"
            for look in (0, LOOK):
                gpu = Gpu(image)
                rc, out, _ = engine(program, gpu, file, ids, 1, 4096, work, None, more=how, look=look)
                looks = sum(kernel_names()[l["at"]] == "k_x_fin" for l in gpu.list)
                check("%s: %d looks at a prompt's rows%s" % (name, looks, ", asked for by HOW" if look else ", as a DGX Spark starts by itself"), looks == (1 if look or has else 0) and
                      re.findall(r"^looked at: (\d+) ", out, re.M) == [str(looks)][:looks], (rc, looks, out[-300:]))
        p = planted(emulator(), 1, len(ids), 0, math.nan, width)
        rc, out, scores = engine(program, Gpu(image, p), file, ids[:9], 2, 4096, work, None, more=how)
        check("%s, %s mode: %s in a written token's row: no token" % (name, mode, math.nan), p.done and rc == 1 and "there is no token" in out,
              (p.done, rc, np.frombuffer(scores, np.float32)[-4:], out[-300:]))


class Filled(Gpu):
    """Gpu, and before embedding number `nth` (from 1; the prompts' and the written tokens' are counted; 0: never) whatever the launches of the prompts so far wrote into the
    GPU's own memory gets another pattern: scratch, caches, states.  What was there before the first prompt (the kernels, the weights, tables) stays"""

    def __init__(self, image, work, nth):
        self.nth, self.embeds, self.was, self.filled = nth, 0, None, 0
        super().__init__(image, self.look)
        self.under, self.idle = work, False

    def places(self):
        for base in self.own:
            n, at = self.gpu_maps[base]
            yield base, np.frombuffer(self.mem.map, np.uint8, n, at)

    def look(self, m, l):
        name = kernel_names()[l["at"]]
        if "embed" in name and "cv" not in name:
            self.embeds += 1
            if self.nth and self.embeds == 1:
                self.was = {base: b.copy() for base, b in self.places()}
            elif self.embeds == self.nth:
                for base, b in self.places():
                    old = self.was.get(base)
                    changed = np.flatnonzero(b != old) if old is not None else np.arange(len(b))
                    lines = np.unique(changed >> 8)     # (whole lines of 256 bytes: a number that happens to be what was there was written, too)
                    for x in lines:
                        b[x << 8:(x + 1) << 8] = 0xFF
                    self.filled += len(lines) << 8
                self.was = None
        self.under(m, l)


def left(a, work):
    """A conversation behind another one that is longer, and whose every trace on the GPU is overwritten when it begins: its scores are those that it has as the
    program's first one, bit by bit, for every family, in exact mode and in fast mode (Qwen4 in exact mode alone: its small file takes long to load)"""
    program, image = build(os.path.join(work, "b"))
    for name, family, _, how, _ in cases(a, [(n, f, (), h, 1) for n, f in (("Qwen3", "qwen3"), ("Qwen3.5", "qwen35"), ("gpt-oss", "gptoss"), ("Qwen3.6", "qwen35moe"), ("Qwen4", "qwen4"),
                                                                          ("Lightning", "nemotronmoe"), ("Nano-4B", "nemotronh"), ("Gemma-4", "gemma4"))
                                             for h in ((), ("-", a.how))[:1 if n == "Qwen4" else 2]]):
        file, mode = os.path.join(work, "model.gguf"), "fast" if how else "exact"
        tape.model(family, file, ())
        one, two = [(i * 53 + 7) % 1000 for i in range(40)], [(i * 79 + 13) % 1000 for i in range(21)]
        got = []
        for what, prompts, nth in (("alone", [two], 0), ("behind another one", [one, two], 3)):         # (two tokens are written: the third embedding is the second prompt's)
            gpu = Filled(image, emulator(), nth)
            rc, out, scores = engine(program, gpu, file, prompts, 2, 1024, work, None, more=how)
            check("%s, %s mode, %s: the program ends well" % (name, mode, what), rc == 0 and not gpu.wrong and gpu.embeds == 2 * len(prompts), (rc, gpu.wrong, gpu.embeds, out[-400:]))
            got.append(np.frombuffer(scores, np.uint32))
        x, y = got[0], got[1][-len(got[0]):]
        check("%s, %s mode: %d scores behind another conversation, %d bytes of it overwritten" % (name, mode, len(x), gpu.filled),
              len(x) and len(got[1]) == 2 * len(x) and (x == y).all() and gpu.filled, (len(x), len(got[1]), int((x != y).sum()) if len(x) == len(y) else -1))


def sums(a, work):
    """A product with a Q4_K or Q5_K matrix is d * sum(codes * weights) - min * s: s has to be the sum of the same rounded codes, and both from one launch
    (tests/exact/gpu/test_code_sums.py has the kernels; here are this engine's own launches of them, in fast mode).  Each kernel of the pack's rows
    that gives such codes runs, its sums are its codes' bit for bit, and whoever is given the codes is given the sums that the same launch wrote"""
    sys.path.insert(0, os.path.join(ROOT, "tests", "exact", "gpu"))
    import test_code_sums
    program, image = build(os.path.join(work, "b"))
    with open(os.path.join(ROOT, "gpu", "arm64", "rows120.s")) as f:
        rows = re.findall(r"\.word +\d+, \w+, \w+, (\w+),.*\n +\.quad +KO_(\w+)", f.read())
    makers = {k for fmt, k in rows if int(fmt, 0) & 0x22}            # (FMT_Q8_1, and the place for a call beside it)
    names, ran = kernel_names(), collections.Counter()

    class Mem:
        def __init__(self, gpu):
            self.gpu = gpu

        def get(self, va, kind, n):
            return np.frombuffer(bytes(self.gpu.rd(int(va), n * np.dtype(kind).itemsize)), kind)
    for name, family, types, prompt, steps in cases(a, (("Qwen3", "qwen3", {"blk.0.attn_v.weight": tape.g.T_Q4_K, "blk.0.ffn_down.weight": tape.g.T_Q4_K}, 9, 3),
                                                        ("Qwen3.5", "qwen35", (), 9, 3), ("Qwen3.5, its own kernels", "qwen35-1024", (), 9, 3))):
        file = os.path.join(work, "model.gguf")
        tape.model(family, file, types)
        wrote, place, wrong, readers = [], {}, [], collections.Counter()
        under = emulator(wrote)

        def work_(m, l):
            wrote.clear()
            name = names[l["at"]]
            at = [v for v, in struct.iter_unpack("<Q", l["const"][0x160:0x300])]
            if name not in makers:
                for codes, (row, who) in place.items():
                    if codes in at:
                        readers[name] += 1
                        if row not in at:
                            wrong.append("launch %d, %s: the codes of launch %d, and not its sums" % (m.launches, name, who))
            under(m, l)
            if name in makers:
                best = test_code_sums.rows_in(Mem(m), np.unique([(v >> 2) + i for v, n in wrote for i in range((n + 3) // 4)]))
                ran[name] += 1
                if best is None or best[0]:
                    wrong.append("launch %d, %s: %s" % (m.launches, name, "no codes with their sums" if best is None else "the sums are up to %.1e of a block's largest value off" % best[0]))
                else:
                    place[best[2]] = best[3], m.launches
        work_.computes = True
        gpu = Gpu(image, work_)
        rc, out, _ = engine(program, gpu, file, [(i * 79 + 13) % 1000 for i in range(prompt)], steps, 4096, work, None, more=("-", "59" if "own" in name else a.how))
        check("%s, fast mode: %d launches, the program ends well" % (name, gpu.launches), rc == 0 and not gpu.wrong, (rc, gpu.wrong, out[-400:]))
        check("%s: each sum beside a row's codes is the codes' own, and %d launches (%s) are given the two of one launch" % (name, sum(readers.values()), ", ".join(sorted(readers))),
              not wrong and readers, wrong[:3] or "nobody reads such a row")
    if not a.only:
        check("every kernel of the pack that gives such codes ran: %s" % ", ".join("%s %d times" % (k, ran[k]) for k in sorted(makers)), makers and all(ran[k] for k in makers))


def dense_rows(w, block, stride):
    """A file's Q4_K or Q6_K rows as the dense pack has them (pack.s, cv_q4k and cv_q6k) -> the rows, a row's bytes"""
    out = []
    for at in range(0, len(w), stride):
        row = [w[at + i:at + i + block] for i in range(0, stride, block)]
        if block == 210:
            b = b"".join(x[:192] for x in row) + b"".join(x[192:208] for x in row) + b"".join(x[208:] for x in row)
            out.append(b + bytes(-len(b) % 32))
            continue
        groups = b""
        for x in row:
            s, m = [], []
            for i in range(4):
                s.append(x[4 + i] & 63), m.append(x[8 + i] & 63)
            for i in range(4):
                s.append(x[12 + i] & 15 | x[4 + i] >> 6 << 4), m.append(x[12 + i] >> 4 | x[8 + i] >> 6 << 4)
            for i in range(0, 8, 2):
                groups += x[:4] + bytes(s[i:i + 2] + m[i:i + 2])
        out.append(b"".join(x[16:] for x in row) + groups + b"".join(x[:16] for x in row))
    return b"".join(out), len(out[0])


def turned(a, work):
    """On the SASS emulator, gen.py's TURNED: the same numbers from a grid lying on its other side.  And for a prompt's Q4_K and
    Q6_K matrices Qwen3's kernels, by way of k_f16p, against Qwen3.5's own: as near as rounding"""
    import random
    sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
    import xemu
    gen, rnd = generator(), random.Random(7)
    tieops = os.path.join(ROOT, "build", "gpu", "ops", "tieops")
    if not os.path.exists(tieops):
        subprocess.run(["sh", os.path.join(ROOT, "scripts", "gpu", "ops.sh")], check=True, stdout=subprocess.DEVNULL)
    o = gen.Obj(tieops)
    rows, k, tokens = 192, 512, 100                 # three tiles of rows, two of tokens
    for name, block in (("k_gemm_q4k_hmma_sm86", 144), ("k_gemm_q5k_hmma_sm86", 176), ("k_gemm_q6k_hmma_sm86", 210)):
        code, stride, got = one_kernel(o, "q35_" + name), k // 256 * block, []
        # blocks of small numbers: codes at random, the two f16 scales of the first two kinds and the one of the last tame
        w = bytearray(rnd.randbytes(rows * stride))
        for at in range(0, len(w), block):
            struct.pack_into("<e" if block == 210 else "<ee", w, at + (208 if block == 210 else 0), *[rnd.random() / 64 for _ in range(1 if block == 210 else 2)])
        x = struct.pack("<%df" % (tokens * k), *(rnd.gauss(0, 1) for _ in range(tokens * k)))
        dense = {144: "k_gemm_q4_k_hmma_sm86", 210: "k_gemm_q6_k_hmma_sm86"}.get(block)
        for c, grid in ((code, (rows // 64, 2, 1)), (one_kernel(o, dense) if dense else gen.turned(code), (2, rows // 64, 1))):
            mem = xemu.Memory()
            for va, b in ((0x10000000, bytes(w)), (0x20000000, x), (0x30000000, bytes(tokens * rows * 4)), (0x50000000, struct.pack("<IIIIII", 0, 0, 0, 0, tokens, 0))):
                mem.write(va, b)
            args = struct.pack("<QQQQIIIIII", 0x30000000, 0x10000000, 0x20000000, 0x30000000, rows, k, stride, 0, tokens, 0)
            if dense and got:                       # packed rows, the number of tokens from the state's block, tokens in x
                mem.write(0x40000000, bytes(128 * k * 2))
                xemu.Kernels(f16p(xemu), {"e": 0}).launch("e", (tokens, 1, 1), 256, struct.pack("<QQI", 0x40000000, 0x20000000, k), mem, audit=False)
                b, wide = dense_rows(bytes(w), block, stride)
                mem.write(0x60000000, b)
                args = struct.pack("<QQQQIIIIII", 0x30000000, 0x60000000, 0x40000000, 0x50000000, rows, k, wide, 0, rows, 1)
            xemu.Kernels(c, {"e": 0}).launch("e", grid, 128, args, mem, shmem=0x4000, audit=False)
            got.append(bytes(mem.read(0x30000000, tokens * rows * 4)))
        if dense:
            p, q = (struct.unpack("<%df" % (tokens * rows), b) for b in got)
            off = max(abs(u - v) for u, v in zip(p, q)) / (max(p) - min(p)) if all(map(math.isfinite, p + q)) else math.inf
            check("%s from k_f16p's rows: %d numbers, %.1e of their spread from %s's" % (dense, tokens * rows, off, name), off < 1e-3 and max(p) > min(p))
            continue
        check("%s with x and y in each other's place: the same %d numbers" % (name, tokens * rows), got[0] == got[1] and len(set(got[0][::4])) > 9 and
              all(any(got[0][(t * rows + r) * 4:][:4]) for t in range(0, tokens, 7) for r in range(0, rows, 9)))
    deltas(xemu, o, rnd)


def deltas(xemu, o, rnd):
    """A prompt's delta rule 32 tokens at a time (fast.s, delta_wy) against a token at a time: outputs and states"""
    import replay               # (beside xemu, whose folder turned() has put on the path)
    code, syms = replay.delta_chunks()
    keys, heads = 2, 4
    for tokens in (41, 160):
        unit = lambda: [x / sum(v * v for v in y) ** 0.5 for _ in range(tokens * keys) for y in [[rnd.gauss(0, 1) for _ in range(128)]] for x in y]
        put = lambda v: struct.pack("<%df" % len(v), *v)
        q, k = put(unit()), put(unit())
        v, state = put([rnd.gauss(0, 1) for _ in range(tokens * heads * 128)]), put([rnd.gauss(0, 0.5) for _ in range(heads << 14)])
        gate, beta = [rnd.uniform(0.9, 1) for _ in range(tokens * heads)], put([rnd.random() for _ in range(tokens * heads)])
        got = []
        for new in (False, True):
            mem = xemu.Memory()
            at = [0x10000000 + (i << 24) for i in range(8)]         # q, k, v, the gate or its logarithm, beta, the state, the output, records
            for va, b in zip(at, (q, k, v, put([math.log2(g) if new else g for g in gate]), beta, state, bytes(tokens * heads * 512), bytes(heads * (tokens + 31) // 32 * 34832))):
                mem.write(va, b)
            if new:
                n = (tokens + 31) // 32
                ks = xemu.Kernels(code, syms)
                ks.launch("k_delta_chunk_prep", (heads, n, 1), 128, struct.pack("<6Q5I", *at[:5], at[7], keys, heads, heads * 128, n, tokens), mem, shmem=0xab00, audit=False)
                ks.launch("k_delta_chunk_state", (heads, 8, 1), 128, struct.pack("<3Q3I", at[7], at[5], at[6], heads * 128, n, tokens), mem, shmem=0x8000, audit=False)
            else:
                xemu.Kernels(one_kernel(o, "q35_k_delta128_prefill"), {"e": 0}).launch(
                    "e", (heads * 4, 1, 1), 128, struct.pack("<7QIIII", *at[:7], keys, heads, heads * 128, tokens), mem, audit=False)
            got.append([struct.unpack("<%df" % (n_ // 4), mem.read(va, n_)) for va, n_ in ((at[5], heads << 16), (at[6], tokens * heads * 512))])
        off = [max(abs(a - b) for a, b in zip(*x)) / max(map(abs, x[0])) if all(map(math.isfinite, x[0] + x[1])) else math.inf for x in zip(*got)]
        check("the delta rule for 32 tokens at a time, %d tokens: the state %.1e and the outputs %.1e off a token's at a time" % (tokens, *off), max(off) < 5e-3 and any(got[1][1]))


WORKERS = (("Q4_K_M", "qwen3"), ("Qwen3.5", "qwen35"), ("gpt-oss", "gptoss"), ("Qwen3.6", "qwen35moe"), ("Qwen4", "qwen4"), ("Lightning", "nemotronmoe"),
           ("Nano-4B", "nemotronh"), ("Gemma-4", "gemma4"))


def worker(a, work):
    """The same requests to tie-nv's worker, its kernels on the SASS emulator, and to the CPU engine's: every frame but READY is the
    same, and so are DONE's counts (its times aren't)"""
    sys.path.insert(0, os.path.join(ROOT, "aarch64", "tests"))
    import worker_test as W
    env = dict(os.environ, SPARK_BUILD=os.path.join(work, "b"), SPARK_GPU="emulated", **ASKED)
    subprocess.run([sys.executable, os.path.join(HERE, "spark.py"), "--build"], check=True, env=env, stdout=subprocess.DEVNULL)
    ids = lambda n, k=79: [(i * k + 13) % 1000 for i in range(n)]
    owner = lambda n, last: W.generate_payload([W.seg_tokens(ids(n) + last)], max_tokens=1, top_n=20, flags=W.F_RESET | W.F_LOGPROBS | 128) + b"M" * 32
    asks = (("greedy, three tokens", W.T_GENERATE, W.generate_payload([W.seg_tokens(ids(9))], max_tokens=3, top_n=20, prompt_ids=True)),
            ("sampled, two tokens", W.T_GENERATE, W.generate_payload([W.seg_tokens(ids(40))], max_tokens=2, temp=0.9, seed=7, top_n=3)),
            ("a bias", W.T_GENERATE, W.generate_payload([W.seg_tokens(ids(20, 7))], max_tokens=1, top_n=2, bias=[(42, 100.0), (7, -100.0)])),
            ("a schema", W.T_GENERATE, W.generate_payload([W.seg_tokens(ids(9))], max_tokens=2, top_n=5, grammar=(2, b'{"enum": ["Paris", "Oslo"]}'))),
            ("candidates", W.T_SCORE, W.score_payload([W.seg_tokens(ids(17))], [([], [[W.seg_tokens([5])], [W.seg_tokens([6, 7])]])])),
            ("a prompt that stays", W.T_GENERATE, owner(140, [])), ("one that goes on from it", W.T_GENERATE, owner(135, [1, 2, 3, 4])))
    for name, family in WORKERS:
        if a.only not in (None, name):
            continue
        file = os.path.join(work, name + ".gguf")
        tape.model(family, file, ())
        longer(file, 4096)
        if family == "qwen4":
            wider(file, 2048)                           # (its small file's context ends at 64: a longer prompt is refused)
        table = ["--ple", file + ".ple"] if family == "qwen4" else []
        cpu = a.cpu + ("-qwen35" if family.startswith(("qwen35", "qwen4")) and not NATIVE else "")
        got = []
        said_so = asks
        if family == "gemma4":                          # its window's rows go round: this engine keeps no prompt of its, READY says so, and the server names no owner then
            said_so = [(what, kind, W.generate_payload([W.seg_tokens(ids(n) + last)], max_tokens=1, top_n=20, flags=W.F_RESET | W.F_LOGPROBS)) for what, kind, n, last in (
                ("a longer prompt", W.T_GENERATE, 140, []), ("one that begins like it", W.T_GENERATE, 135, [1, 2, 3, 4]))]
            said_so = [*asks[:-2], *said_so]
        for program in (cpu, os.path.join(work, "b", "tie-gpu")):
            t0 = time.time()
            with open(os.path.join(work, "said"), "wb") as said:
                p = subprocess.Popen([program, "-m", file, "-c", "4096", "--exact", *table, "--slots", "1", "--worker"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=said)

                def frame():
                    h = p.stdout.read(8)
                    if len(h) < 8:
                        return None, b""
                    n, _, kind, _ = struct.unpack("<IBBH", h)
                    return kind, p.stdout.read(n)
                ready, answers = frame(), []
                for _, kind, payload in said_so if ready[0] else ():
                    try:
                        p.stdin.write(W.frame(kind, payload))
                        p.stdin.flush()
                    except BrokenPipeError:             # (it's gone: what it said is below)
                        break
                    out = []
                    while not out or out[-1][0] not in (W.T_DONE, W.T_ERROR, None):
                        out.append(frame())
                    if out[-1][0] == W.T_DONE:          # {why, flags, read, written, two times, where, the context, what was kept}: where counts
                        out[-1] = W.T_DONE, out[-1][1][:16] + out[-1][1][40:]           # what the CPU engine puts behind an answer, too
                    answers.append(out)
                try:
                    p.stdin.close()
                except BrokenPipeError:
                    pass
                rc = p.wait()
            got.append(answers + [[(None, b"")]] * (len(asks) - len(answers)))
            with open(os.path.join(work, "said"), "rb") as said:
                check("%s: %s ends well, after %.0f s" % (name, os.path.basename(program), time.time() - t0), rc == 0 and ready[0] == W.T_READY, (rc, said.read()[-600:].decode(errors="replace")))
        for (what, *_), x, y in zip(said_so, *got):
            check("%s, %s: %d frames, as the CPU engine's" % (name, what, len(y)), x == y and y[-1][0] == W.T_DONE,
                  next(((i, u[0], u[1][:60].hex(), v[0], v[1][:60].hex()) for i, (u, v) in enumerate(zip(x, y)) if u != v), (len(x), len(y))))


def kept(a, work):
    """Qwen4 looks each token up in a table with the two before it, which the program itself remembers.  A prompt that goes on from the beginning of a kept one
    gets the rows that it gets when it's read cold: the tokens before it are its own, not the kept prompt's last ones.  (Whether the scores are the same,
    `worker` shows, on the emulator, in most of an hour)"""
    sys.path.insert(0, os.path.join(ROOT, "aarch64", "tests"))
    import worker_test as W
    env = dict(os.environ, SPARK_BUILD=os.path.join(work, "b"), SPARK_ROWS=os.path.join(work, "rows"), **ASKED)
    subprocess.run([sys.executable, os.path.join(HERE, "spark.py"), "--build"], check=True, env=env, stdout=subprocess.DEVNULL)
    file = os.path.join(work, "Qwen4.gguf")
    tape.model("qwen4", file, ())
    longer(file, 4096)
    wider(file, 2048)
    ids = [(i * 79 + 13) % 1000 for i in range(140)]
    p = subprocess.Popen([os.path.join(work, "b", "tie-gpu"), "-m", file, "-c", "4096", "--exact", "--ple", file + ".ple", "--slots", "1", "--worker"], env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def frame():
        h = p.stdout.read(8)
        if len(h) < 8:
            return None, b""
        n, _, kind, _ = struct.unpack("<IBBH", h)
        return kind, p.stdout.read(n)
    got, was = [], []
    for prompt, owner in ((None, b""), (ids, b"M"), (ids[:135] + [1, 2, 3, 4], b"M"), (ids[:135] + [1, 2, 3, 4], b"N")):
        if prompt:
            p.stdin.write(W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens(prompt)], max_tokens=1, flags=W.F_RESET | 128) + owner * 32))
            p.stdin.flush()
        kind = b = None
        while kind not in (W.T_READY, W.T_DONE, W.T_ERROR) and (b is None or b):
            kind, b = frame()
        got.append(kind)
        if kind == W.T_DONE:
            was.append(struct.unpack("<I", b[-4:])[0])              # so many of its tokens were kept
        rows = b""
        if os.path.exists(env["SPARK_ROWS"]):
            with open(env["SPARK_ROWS"], "rb") as f:
                x = f.read()
            os.remove(env["SPARK_ROWS"])
            while x:
                n = struct.unpack_from("<I", x)[0]
                rows, x = rows + x[4:4 + n], x[4 + n:]
        got.append(rows)
    p.stdin.close()
    rc = p.wait()
    check("Qwen4: three prompts read, the second goes on from the first, the third from nothing", rc == 0 and got[::2] == [W.T_READY] + [W.T_DONE] * 3 and was[0] == was[2] == 0 < was[1],
          (rc, got[::2], was))
    warm, cold = got[5], got[7]
    a_token = len(cold) // 139
    check("its rows of the n-gram table, for %d tokens behind %d kept ones, are those of the prompt read cold" % (len(warm) // max(a_token, 1), was[1] if len(was) > 1 else 0),
          a_token and len(warm) == (139 - was[1]) * a_token and warm == cold[-len(warm):],
          (len(warm), len(cold), next((i // a_token for i in range(len(warm)) if warm[i] != cold[len(cold) - len(warm) + i]), None) if a_token else None))


def room(a, work):
    """With less and less memory free, from plenty down past what a start needs, the worker says a context that never grows, takes no more than what is
    free beside the 8 GiB that a Spark keeps for itself, and answers a prompt that fills it; or it ends with 78 and a line, nothing asked of the GPU"""
    sys.path.insert(0, os.path.join(ROOT, "aarch64", "tests"))
    import worker_test as W
    env = dict(os.environ, SPARK_BUILD=os.path.join(work, "b"), SPARK_TAKEN=os.path.join(work, "taken"), **ASKED)
    subprocess.run([sys.executable, os.path.join(HERE, "spark.py"), "--build"], check=True, env=env, stdout=subprocess.DEVNULL)
    gib = 1 << 30
    for name, family in (*WORKERS, ("a guessing layer", "dense"), ("a guessing layer, experts", "moe-ud")):
        if a.only not in (None, name):
            continue
        file, layer = os.path.join(work, name + ".gguf"), name.startswith("a guessing layer")
        if layer:
            with open(file, "wb") as f:
                f.write(guess_files()[family]())
        else:
            tape.model(family, file, ())
        longer(file, 262144)
        if family == "qwen4":
            wider(file, 2048)
        table = ["--ple", file + ".ple"] if family == "qwen4" else ["--guess", "auto", "--guess-layer", "3"] if layer else []
        least, seen, wrong = 8 * gib + (64 << 20) + 3 * os.path.getsize(file), [], []
        for more in (16 * gib, 4 * gib, 2 * gib, gib, gib // 2, gib // 4, gib // 8, gib // 16, gib // 32, gib // 64, gib // 256, 65536, 0, -65536, -gib):
            free = least + more
            if os.path.exists(env["SPARK_TAKEN"]):
                os.remove(env["SPARK_TAKEN"])
            p = subprocess.Popen([os.path.join(work, "b", "tie-gpu"), "-m", file, "-c", "auto", "--exact", *table, "--slots", "1", "--worker"],
                                 env=dict(env, SPARK_FREE=repr(free / gib)), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            def frame():
                h = p.stdout.read(8)
                if len(h) < 8:
                    return None, b""
                n, _, kind, _ = struct.unpack("<IBBH", h)
                return kind, p.stdout.read(n)
            kind, ready = frame()
            context, end = struct.unpack_from("<I", ready, 8)[0] if kind == W.T_READY else 0, None
            if context:
                p.stdin.write(W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens([7] * (min(context, 65536) - 1))], max_tokens=1)))
                if layer:                               # (and one with passes over several tokens: end is this one's)
                    p.stdin.flush()
                    while end not in (W.T_DONE, W.T_ERROR, None) or end is None and p.poll() is None:
                        end = frame()[0]
                    p.stdin.write(W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens([7, 5])], max_tokens=min(40, context - 2))))
                    end = None
                p.stdin.flush()
                while end not in (W.T_DONE, W.T_ERROR, None) or end is None and p.poll() is None:
                    end = frame()[0]
            said, rc = p.communicate()[1].decode(errors="replace"), p.returncode
            taken = 0
            if os.path.exists(env["SPARK_TAKEN"]):
                with open(env["SPARK_TAKEN"]) as f:
                    taken = int(f.read())
            seen.append((free, context, taken, rc))
            if context and (rc or end != W.T_DONE or taken > free - 8 * gib or not 64 <= context <= 262144):
                wrong.append((seen[-1], end, said[-300:]))
            if not context and (rc != 78 or taken > max(0, free - 8 * gib) or "memory" not in said):
                wrong.append((seen[-1], said[-300:]))
        contexts = [c for _, c, *_ in seen]
        print("\n".join("      %7.3f GiB free: %6d positions, %9.3f MiB taken, status %d" % (f / gib, c, t / (1 << 20), rc) for f, c, t, rc in seen), flush=True)
        check("%s: the context goes down with what is free, and a start without room says so" % name,
              not wrong and contexts == sorted(contexts, reverse=True) and contexts[0] and not contexts[-1], wrong[:3])


def guess_files():
    """Files with the model's own guessing layer (nextn_predict_layers 1): name -> how to make it.  often: its guesses are often right, and often not; the others'
    layers know nothing: dense and a mixture, plain, and ud: in the types of Unsloth's files (Q8_0, Q6_K, two gates in BF16)"""
    sys.path[:0] = [os.path.join(ROOT, p) for p in ("tests/exact/gpu", "tests/exact", "tests/exact/ref", "aarch64/tests", "scripts")]
    import models_test
    import test_draft
    M = models_test
    return {"often": lambda: M.qwen35(shape=(256, 512, 4, 16, 4, 256), interval=4, lin_heads=32, key_heads=16, rot=64, near=0.02, mtypes=M.K4, head=M.Q6K, mtp=1), "dense": lambda: test_draft.gguf35(False, False, True), "dense-ud": lambda: test_draft.gguf35(False, True, True),
            "moe": lambda: test_draft.gguf35(True, False, True), "moe-ud": lambda: test_draft.gguf35(True, True, True),
            "qwen4": lambda: test_draft.gguf(wide=True)}


def guesses(a, work):
    """The model's own guessing layer changes no answer (gpu/metal/draft.s, gpu/arm64/draft_nv.inc): the same requests one behind the other to tie-nv's worker,
    with 1, 2 and 3 guesses of the layer's a pass, with three of the text's, with as many as the rule wants, and without: every frame is the same, tokens, their probabilities' bits, why it ended.
    Greedy, drawn, with a bias, an answer that ends in the middle of a pass"""
    sys.path.insert(0, os.path.join(ROOT, "aarch64", "tests"))
    import worker_test as W
    env = dict(os.environ, SPARK_BUILD=os.path.join(work, "b"), SPARK_GPU="made-up" if a.made_up else "emulated", SPARK_LAST_FIRST="1" if a.last_first else "", **ASKED)
    subprocess.run([sys.executable, os.path.join(HERE, "spark.py"), "--build"], check=True, env=env, stdout=subprocess.DEVNULL)
    ids = lambda k, n: [40 + (k * i + 3 * i * i) % 400 for i in range(n)]
    asks = [W.generate_payload([W.seg_tokens(p)], max_tokens=n, **kw) for p, n, kw in (
        (ids(7, 9), 7, dict(top_n=20)), (ids(5, 1), 4, dict(temp=0.9, seed=7, top_n=3)), (ids(11, 40), 3, dict(top_n=2, bias=[(42, 6.0), (7, -4.0)])), (ids(7, 9), 6, dict(top_n=20)),
        ([40, 80, 126], 8, dict(top_n=20)))][-1 if a.right else 0:]              # (the last: with the kernels "often" guesses four of six right there, three a pass)
    ctx = 512
    if a.made_up and not a.right:                                   # A pass ends where its positions do: the context's end (Qwen4's: as many positions as its
        ctx = 1056                                                  # attention reads without the indexer, 1,024 here), and where fast mode records a token
        asks += [W.generate_payload([W.seg_tokens(ids(3, n))], max_tokens=20, top_n=2) for n in range(1008, 1024)]          # otherwise.  From each place before
    if a.picks:                                                     # (one token: the layer has seen every position there is)
        asks = [W.generate_payload([W.seg_tokens([40])], max_tokens=8, top_n=2)]
        env["SPARK_PICKS"] = os.path.join(work, "picks")
    for name, make in guess_files().items():
        if a.only not in (None, name):
            continue
        file = os.path.join(work, name + ".gguf")
        made = make()
        blob, table = made if isinstance(made, tuple) else (made, b"")
        ple = ["--ple", file + ".ple"] if table else []             # (Qwen4's n-gram table)
        for path, b in ((file, blob), (file + ".ple", table)):
            with open(path, "wb") as f:
                f.write(b)
        longer(file, ctx)
        for mode in a.modes.split():
            want = None
            for guess in ["off"] * (not a.touch) + a.guess.split(","):              # (--touch: what the launches touch alone; the bytes are the other runs')
                env["SPARK_TOUCH"] = os.path.join(work, "touch") if a.touch and guess != "off" else ""
                t0, how = time.time(), ["--guess", *guess.replace("+", " --guess-layer ").split()]
                with open(os.path.join(work, "said"), "w+b") as said:
                    p = subprocess.Popen([os.path.join(work, "b", "tie-gpu"), "-m", file, *ple, "-c", str(ctx), mode, *how, "--slots", "1", "--worker"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=said)

                    def frame():
                        h = p.stdout.read(8)
                        if len(h) < 8:
                            return None, b""
                        n, _, kind, _ = struct.unpack("<IBBH", h)
                        return kind, p.stdout.read(n)
                    got, gone = [], frame()[0] is None
                    for payload in asks if not gone else ():
                        try:
                            p.stdin.write(W.frame(W.T_GENERATE, payload))
                            p.stdin.flush()
                        except BrokenPipeError:
                            break
                        out = []
                        while not out or out[-1][0] not in (W.T_DONE, W.T_ERROR, None):
                            out.append(frame())
                        got.append(out[:-1] + [(out[-1][0], out[-1][1][:16] + out[-1][1][32:])])
                    try:
                        p.stdin.close()
                    except BrokenPipeError:
                        pass
                    rc = p.wait()
                    said.seek(0)
                    text = said.read().decode(errors="replace")
                made = [int(x) for l in text.splitlines() if "guess-ahead: " in l for x in re.findall(r"\d+", l.split("guess-ahead: ")[1])][:5] or [0] * 5
                want = want or got
                ok = rc == 0 and len(got) == len(asks) and all(x[-1][0] == W.T_DONE for x in got) and got == want and (made[1] > 0) == (guess != "off")
                ok = ok and (made[3] > 0 or a.made_up or a.picks or name != "often" or not guess.startswith("auto+"))
                check("%s, %s, %s guesses: %d frames, %d guesses, %d of them right; the layer's: %d, %d right; %.0f s" % (
                    name, mode, guess, sum(map(len, got)), made[1], made[0], made[4], made[3], time.time() - t0), ok,
                      (rc, [next(((i, u[0], u[1][:40].hex(), v[0], v[1][:40].hex()) for i, (u, v) in enumerate(zip(x, y)) if u != v), (len(x), len(y))) for x, y in zip(want, got) if x != y], text[-300:]))
                if a.picks and guess != "off" and ok and mode == "--exact":        # (in fast mode the layer reads an output that is rounded otherwise)
                    picked(file, name, mode, [struct.unpack_from("<I", b)[0] for k, b in got[0] if k == W.T_TOKEN], env["SPARK_PICKS"])


def picked(file, name, mode, wrote, picks):
    """What the layer picked, one guess a pass, against the reference's own layer (tests/exact/ref): a layer that is computed wrong changes no answer, its guesses
    are only never right"""
    from test_draft import R
    with open(picks, "rb") as f:
        got = [t for n, t in struct.iter_unpack("<II", f.read()) if n == 98304]         # (the vocabulary's first rows: the program's dshort)
    if R.LIB is None:
        R.load(build_dir=os.path.join(os.path.dirname(file), "lib"))
    m, own, want, k = R.Model(file), [], [], 2                     # (the first token behind a prompt comes by a plain step, which the layer never sees)
    m.draft_block()
    m.start()
    m.step(40)
    ids, last = [40], m.last
    picks_at = {}
    for t in wrote:                                     # behind each token: what the layer says of the next one
        if len(ids) > 1:
            picks_at[len(ids)] = int(np.argmax(m.draft(last, t, len(ids) - 2, own)[:98304]))
        m.step(t)
        ids, last = ids + [t], m.last
    while len(want) < len(got) and k < len(wrote):
        want.append(picks_at[k])
        k += 1 + (picks_at[k] == wrote[k])
    check("%s, %s: the layer's %d picks are the reference's" % (name, mode, len(got)), got and got == want, (got, want, wrote))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("launches", "shape", "whole", "worker", "room", "fast", "keep", "left", "lost", "sums", "kept", "turned", "guesses", "tried"))
    ap.add_argument("--guess", default="auto+1,auto+2,auto+3,3+3,auto", help="guesses: N of the text's own (as many as the rule wants), + where it has none N of the layer's")
    ap.add_argument("--modes", default="--exact --fast", help="guesses: these")
    ap.add_argument("--picks", action="store_true", help="guesses: one short request, and what the layer picks is the reference's (with the kernels, auto+1)")
    ap.add_argument("--right", action="store_true", help="guesses: the request alone whose guesses are often right")
    ap.add_argument("--touch", action="store_true", help="guesses: no two launches of a pass that can run at the same time touch what one of them writes")
    ap.add_argument("--made-up", action="store_true", help="guesses: a GPU that computes nothing (spark.py)")
    ap.add_argument("--trace", type=os.path.abspath)
    ap.add_argument("--cpu", type=os.path.abspath)
    ap.add_argument("--only", help="this file alone")
    ap.add_argument("--prompt", type=int, help="whole and fast: each file once, with so many tokens to read and one to write; whole with --how, too")
    ap.add_argument("--how", default="51", help="fast: tie-nv's HOW (59: the x86-64 engine's launches)")
    ap.add_argument("--more", type=int, default=0, help="whole and fast: bits of HOW besides")
    ap.add_argument("--last-first", action="store_true", help="of two branches side by side, the one that was started last goes on first")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="arm64-") as work:
        globals()[a.what](a, work)
    print("engine_test: " + ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
