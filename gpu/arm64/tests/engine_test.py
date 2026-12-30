#!/usr/bin/env python3
"""engine_test.py -- tie-nv (gpu/arm64) without a GPU, against a model of
NVIDIA's driver and of a DGX Spark's GPU (gpu/spark/tests/model.py).

    engine_test.py launches [--trace ENGINE]   every launch is the x86-64 engine's
                                               (and a mixture that no Spark has run is refused)
    engine_test.py shape [--trace ENGINE]      the same for files of Qwen3-4B's, Qwen3.5-4B's, gpt-oss-20b's,
                                               Qwen3.6-35B-A3B's, Nemotron 3.5 Lightning's, Nemotron 3 Nano 4B's,
                                               Gemma 4 26B-A4B's and Qwen4-35B-A3B's shape
    engine_test.py whole [--cpu ENGINE]        small models from file to tokens, the kernels
                                               on the SASS emulator: the CPU engine's scores
    engine_test.py fast [--cpu ENGINE]         the same in fast mode: scores near exact mode's
    engine_test.py keep                        the experts' converted rows kept beside the model: the same scores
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [os.path.join(ROOT, *p.split("/")) for p in ("gpu/spark", "gpu/spark/tests", "gpu/arm64", "tests/exact")]
import gen_steps    # noqa: E402
import model    # noqa: E402
import tape     # noqa: E402
sys.path.append(os.path.join(ROOT, "00-engine", "tools", "trace"))
import synth_gguf   # noqa: E402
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


def fields(q, places):
    return sum((1 << w) - 1 << b for b, w in places)


class Gpu(model.Model):
    """The GPU that runs chains of launches: each is kept, and computed if there is something that can"""
    DROPS, CHAINS = (0x1011, 0x10), True

    def __init__(self, image, work=None, lose=(), **kw):
        super().__init__([], mem=40 << 30, free_kib=100 << 20, **kw)
        self.lose = lose                            # launches whose time the program never sees
        self.image, self.work, self.list, self.base = image, work, [], None
        self.last_first, self.forks = False, 0      # of two branches, the one that was started last goes on first; how often there were two

    def launch(self, va):
        ready, waits, told = [va], {}, False        # started launches; how many a launch still waits for
        while ready:
            if told:
                raise Wrong("launch %d comes after the last word" % len(self.list))
            va = ready.pop(-1 if self.last_first else 0)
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
            if self.work:
                self.work(self, l)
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


def build(folder):
    env = dict(os.environ, TOOL=TOOL, BUILD_DIR=folder, SYS="gpu/spark/tests/sys_model.s")
    p = subprocess.run(["sh", os.path.join(ROOT, "gpu", "arm64", "build.sh")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode:
        sys.exit("engine_test.py: not built:\n" + p.stdout.decode())
    with open(os.path.join(folder, "src", "kernels120.bin"), "rb") as f:
        return os.path.join(folder, "tie-nv"), f.read()


ASKED = {"TIE_EXACT": "t", "TIE_FAST": "t"}     # what a mixture wants that this chip hasn't run (main.s, allowed)


def engine(program, gpu, file, ids, n, context, folder, timeout=600, times=1, more=(), asked=ASKED):
    """-> status, what it said, the scores"""
    p, s = os.path.join(folder, "ids"), os.path.join(folder, "scores")
    with open(p, "w") as f:
        f.write((" ".join(map(str, [n] + ids)) + "\n") * times)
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
            j = trace.where(a)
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
        ("Gemma-4", 1, 3, 4096), ("Gemma-4", 7, 2, 4096), ("Gemma-4", 12, 2, 4096), ("Gemma-4", 40, 2, 1000), ("Gemma-4", 600, 2, 4096))                               # file, prompt, tokens written, context


def tracer(a, work, data):
    if a.trace:
        return a.trace
    exe = os.path.join(work, "trace120")
    if not os.path.exists(os.path.join(ROOT, "build", "gpu", "ops_sm120", "tieops")):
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


def one(name, program, image, trace, file, n, steps, context, work, kind, how=EXACT):
    new, long = how in (NEW, LONG), how == LONG
    ids = [(i * 79 + 13) % 1000 for i in range(n)]
    keep, tape.Trace = tape.Trace, kind
    try:
        if long:
            os.environ["TIE_CHUNK"] = "2048"
        t = tape.traced(trace, file, work, ids, steps, context, new or name.startswith("gpt-oss"), how == FAST)
    finally:
        tape.Trace = keep
        os.environ.pop("TIE_CHUNK", None)
    gpu = Gpu(image)
    rc, out, _ = engine(program, gpu, file, ids, steps, context, work, more=() if new and name.startswith(("Q", "mixed")) and "3.6" not in name and "Qwen4" not in name else how)
    here = {kernel_names()[l["at"]] for l in gpu.list}
    if how == FAST:
        if rc == 0 and not name.startswith("gpt-oss") and any(k.startswith("k_x_") and not k.startswith("k_x_argmax") for k in here):
            return check("%s, %d tokens read, fast mode: no kernels of exact mode's" % (name, n), False, sorted(here))
    elif rc == 0 and ("k_x_attn_p" in here) != (new and any(k == "k_x_attn_p" for k in (t.kernel(x[1])[3] for x in t.steps if x[0] == "L"))):
        return check("%s, %d tokens read: %s kernels under test" % (name, n, "the" if new else "no"), False, sorted(here))
    r = same(t, gpu, name.startswith("Qwen4"), 2048 if long else 512) if rc == 0 and not gpu.wrong else (gpu.wrong, out)
    ok = isinstance(r, tuple) and isinstance(r[0], int)
    check("%s, %d tokens read, %d written, context %d%s%s" % (name, n, steps, context, ", chunks of 2,048" if long else ", the kernels under test" if new else ", fast mode" if how == FAST else "", ": %d launches%s as the x86-64 engine's" % (
        r[0], " and %d bytes of weights" % r[1] if r[1] else "") if ok else ""), ok, r)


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
                                ("Gemma-4", "gemma4", ())):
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
    # a mixture starts only when it's asked for in its mode
    for name in ("gpt-oss", "Qwen3.6", "Qwen4", "Lightning", "Nano-4B", "Gemma-4"):
        if a.only and name != a.only:
            continue
        file, off = os.path.join(work, name + ".gguf"), {"TIE_EXACT": "1", "TIE_FAST": "1"}
        for mode, how, asked in (("exact", EXACT, off), ("exact", EXACT, dict(off, TIE_FAST="t")), ("fast", FAST, off), ("fast", FAST, dict(off, TIE_EXACT="t"))):
            gpu = Gpu(image)
            rc, out, _ = engine(program, gpu, file, [5], 1, 512, work, more=how, asked=asked)
            check("%s, %s mode with %s: refused, nothing launched" % (name, mode, " and ".join("%s=%s" % x for x in asked.items())),
                  rc == 1 and not gpu.list and "no GPU of this kind has run this model yet" in out, (rc, len(gpu.list), out[-300:]))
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
    proofs = gen.proofs(version)[1]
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
        name = self.names[l["at"]]
        at = {"k_x_cstate35": (0x170, 0x190, 12), "k_x_delta35": (0x188, 0x19C, 128 * 128 * 4)}.get(name)
        if at:                                      # state, its rows (a value head's: 128 x 128), a row's bytes
            va, n = struct.unpack_from("<Q", l["const"], at[0])[0], struct.unpack_from("<I", l["const"], at[1])[0] * at[2]
            if struct.unpack_from("<I", l["const"], 0x1A0)[0] == 3:             # a prompt
                self.found.append(not any(m.rd(va, n)))
            m.wr(va, b"\1" * n)


def generator():
    """gpu/arm64/gen.py (there is another gen.py beside the model)"""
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


def emulator():
    """-> work() for Gpu: the sm_86 form of each kernel, by name, on the SASS emulator.  A matrix's groups are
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
            self.m = m

        def read(self, va, n):
            return bytes(self.m.rd(va, n))

        def write(self, va, data):
            self.m.wr(va, data)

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
        n = os.cpu_count() if name.startswith(("k_x_mv_", "k_x_mm_", "k_x_cv_", "k_x_gr_", "k_x_ge_", "k_x_gs_", "k_fx_", "k_x_ip_", "k_matvec_", "k_gemm_", "k_kq", "q35_k_gem", "q35_k_matvec_", "k_att", "q35_k_delta_chunk_")) and len(ctas) > 16 else 1

        def some(c):
            k.launch("e", grid, l["block"][0], bytes(l["const"][0x160:0x300]), Mem(m), shmem=max(l["shared"], 0x400), ctas=c, audit=False)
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
        print("  %3d %-16s %s x %d  %.1f s" % (m.launches, name, "x".join(map(str, grid)), l["block"][0], time.time() - t0), flush=True)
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
                                               ("Qwen3.5", "qwen35", (), 9, 3), ("gpt-oss", "gptoss", (), 9, 3), ("gpt-oss", "gptoss", (), 40, 2),
                                               ("gpt-oss-e", "gptoss-e", (), 21, 3), ("gpt-oss-q8", "gptoss-q8", (), 9, 3), ("Qwen3.6", "qwen35moe", (), 9, 3), ("Qwen3.6", "qwen35moe", (), 40, 2),
                                               ("Qwen3.6-Q4_K_M", "qwen35moe-q4", (), 33, 2),
                                               ("Qwen4", "qwen4", (), 9, 3), ("Qwen4", "qwen4", (), 33, 2),
                                               ("Lightning", "nemotronmoe", (), 9, 3), ("Lightning", "nemotronmoe", (), 40, 2),
                                               ("Lightning-ahead", "nemotronmoe", (), 40, 2),       # (its experts' rows fetched ahead: HOW_AHEAD)
                                               ("Nano-4B", "nemotronh", (), 9, 3), ("Nano-4B", "nemotronh", (), 40, 2),
                                               ("Gemma-4", "gemma4", (), 9, 3), ("Gemma-4", "gemma4", (), 40, 2))):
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
        if a.more & TILES and prompt >= 16:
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
            if k == 0 or types or family != "qwen3":     # (the others read one kind of rows for both)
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
TILES = 262144                          # HOW_TILES: a prompt's router, alpha, beta and 8-bit rows


def newer(name, gpu, fast):
    """The programs that a written token's matrices and router run on with Qwen's mixtures (the gate's is for rows of 2,048 values: shape), and two
    branches a layer side by side (with --last-first the second goes first)"""
    if not name.startswith(("Qwen3.6", "Qwen4")):
        return
    n = {l.get("name") for l in gpu.list}
    want = {"k_x_rdots_1"} | ({"k_fx_ge_iq4xs" if fast else "k_x_ge_iq4xs"} if name == "Qwen4" else {"k_x_ge_q4kg"}) | ({"k_x_ge_q80"} if name != "Qwen3.6-Q4_K_M" else set())    # (its other matrices aren't in Q8_0)
    check("%s: a written token on its newer programs, %d times two branches side by side" % (name, gpu.forks), want <= n and gpu.forks, (sorted(want - n), sorted(n)))


def tiled(name, gpu):
    """HOW_TILES: a chunk's router, its F32 alpha and beta and its 8-bit rows on the kernels that read a row once, and none on the older ones"""
    n = {l.get("name") for l in gpu.list}
    want, old = {"k_x_rdots_c", "k_x_quant_l"}, {"k_x_rdots", "k_x_quant", "k_x_dot_f32f", "k_x_dot_f32g"}
    check("%s: a prompt's router, alpha, beta and 8-bit rows on the newer programs" % name, want <= n, (sorted(want - n), sorted(n & old)))


KEPT = {"k_x_cvf_q5kg", "k_x_cvf_q6kg", "k_x_cvg_iq4xs"}


def keep(a, work):
    """The experts' converted rows kept beside the model (HOW_KEEP): a prompt read twice gives the scores it
    gives without them, bit by bit, both times (Qwen4 in exact mode alone: its small file takes long); each matrix is converted once, whole; without the memory for them nothing is kept"""
    program, image = build(os.path.join(work, "b"))
    for name, family, prompt, modes in (("Qwen3.6", "qwen35moe", 40, 2), ("Qwen4", "qwen4", 33, 1)):
        if a.only and name != a.only:
            continue
        file = os.path.join(work, "model.gguf")
        tape.model(family, file, ())
        ids = [(i * 79 + 13) % 1000 for i in range(prompt)]
        for mode, how in (("exact", 35), ("fast", 51))[:modes]:
            got = {}
            for what, more, free, times in (("as it was", 0, 100, 1), ("kept", 4096, 100, 2), ("no memory for them", 4096, 16, 1)):
                gpu = Gpu(image, emulator() if free > 16 else None)
                if free <= 16:
                    gpu.free_kib = free << 20
                rc, out, scores = engine(program, gpu, file, ids, 1, 1024, work, None, times=times, more=("-", str(how + more)))
                cv = [l for l in gpu.list if kernel_names()[l["at"]] in KEPT]
                got[what] = scores, sum(l["grid"][0] for l in cv), len(cv), out
                check("%s, %s mode, the experts' rows %s: the program ends well" % (name, mode, what), rc == 0 and not gpu.wrong, (rc, gpu.wrong, out[-400:]))
            was, kept, none = got["as it was"], got["kept"], got["no memory for them"]
            check("    the same scores, both times", was[0] and was[0] * 2 == kept[0], (len(was[0]), len(kept[0])))
            check("    converted once, not twice", kept[1] == was[1] > 0 and "kept beside the model" in kept[3], (was[1:3], kept[1:3], kept[3][-300:]))
            check("    without the memory for them: as it was", none[1:3] == was[1:3] and "kept beside the model" not in none[3], (was[1:3], none[1:3]))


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
                                               ("gpt-oss", "gptoss", (), 9, 3), ("gpt-oss", "gptoss", (), 40, 2), ("gpt-oss", "gptoss", (), 130, 1), ("gpt-oss-e", "gptoss-e", (), 21, 3),
                                               ("gpt-oss-q8", "gptoss-q8", (), 9, 3), ("gpt-oss-q8", "gptoss-q8", (), 130, 1), ("Qwen3.6", "qwen35moe", (), 9, 3),
                                               ("Qwen3.6", "qwen35moe", (), 41, 2), ("Qwen3.6-Q4_K_M", "qwen35moe-q4", (), 33, 3), ("Qwen3.6", "qwen35moe", (), 130, 1), ("Qwen3.6-Q4_K_M", "qwen35moe-q4", (), 130, 1),
                                               ("Qwen4", "qwen4", (), 9, 3), ("Qwen4", "qwen4", (), 41, 2),
                                               ("Lightning", "nemotronmoe", (), 9, 3), ("Lightning", "nemotronmoe", (), 41, 2),
                                               ("Nano-4B", "nemotronh", (), 9, 3), ("Nano-4B", "nemotronh", (), 41, 2),
                                               ("Gemma-4", "gemma4", (), 9, 3), ("Gemma-4", "gemma4", (), 41, 2), ("Gemma-4", "gemma4", (), 130, 1))):
        file = os.path.join(work, "model.gguf")
        tape.model(family, file, types)
        if a.prompt:
            longer(file, 4096)
            if family == "qwen4":
                wider(file, 2048)
        table = ["--ple", file + ".ple"] if family == "qwen4" else []
        cpu_engine = a.cpu + ("-qwen35" if family.startswith(("qwen35", "qwen4")) and not NATIVE else "")
        ids = [(i * 79 + 13) % 1000 for i in range(prompt)]
        gpu = Gpu(image, emulator())
        gpu.last_first = a.last_first
        rc, out, scores = engine(program, gpu, file, ids, steps, 4096, work, None, more=("-", str(int(a.how) + a.more)))
        if steps > 1 and not int(a.how) & BEFORE:
            newer(name, gpu, True)
        if a.more & TILES and prompt >= 16:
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
            off = max(abs(u - v) for u, v in zip(p, q)) / (max(p) - min(p))
            check("%s from k_f16p's rows: %d numbers, %.1e of their spread from %s's" % (dense, tokens * rows, off, name), off < 1e-3 and max(p) > min(p))
            continue
        check("%s with x and y in each other's place: the same %d numbers" % (name, tokens * rows), got[0] == got[1] and len(set(got[0][::4])) > 9 and
              all(any(got[0][(t * rows + r) * 4:][:4]) for t in range(0, tokens, 7) for r in range(0, rows, 9)))
    deltas(xemu, o, rnd)


def deltas(xemu, o, rnd):
    """A prompt's delta rule 32 tokens at a time (fast.s, delta_wy) against a token at a time: outputs and states"""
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
        off = [max(abs(a - b) for a, b in zip(*x)) / max(map(abs, x[0])) for x in zip(*got)]
        check("the delta rule for 32 tokens at a time, %d tokens: the state %.1e and the outputs %.1e off a token's at a time" % (tokens, *off), max(off) < 5e-3 and any(got[1][1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("launches", "shape", "whole", "fast", "keep", "turned"))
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
