#!/usr/bin/env python3
"""tape.py -- writes tapes/NAME.xz: what the engine starts on the GPU for a
small model in exact mode, launch by launch, with the right bytes after each.
steps.py plays one on a DGX Spark.

    python3 gpu/spark/tape.py [--cpu ENGINE] qwen3|qwen35|qwen3-new     (half an hour)
    python3 gpu/spark/tape.py --check      are the tapes' kernels today's?

The model is made here: Qwen3's (Qwen3.5's) graph in a Q4_K_M file's types,
with weights that pack well: each type's blocks are 64 random ones in random
order; Qwen3's is wide enough to take the matrices' kernels through all their loops.
qwen3-new: with the kernels under test (new120_rows.inc: attention that reads a prompt's
keys once), and a last prompt longer than one of its chunks, for a small model of one
layer.  The Blackwell build of the x86-64
engine (scripts/gpu/ops_sm120.sh) and the sm_86 one (ops.sh) run it against
the tracing driver (scripts/gpu/trace), which records what they would start:
the same launches, with the same arguments, or this stops.  The sm_86 kernels
then run on the repository's emulator (scripts/gpu/xemu), whose arithmetic is
IEEE's, and what they write is what the Spark's GPU has to write: the kernels'
source is one.  --cpu: the scores are compared with the CPU engine's too
(build/asm-llm, or build/asm-llm-qwen35 for qwen35).

A tape, after xz (little-endian; every record starts on 8 bytes):
  "TIETAPE1", records, the memory's address and size, launches, 0, 0, 0  8 x 8
  record: kind (4), a number (4), address, bytes, another number         32
    1  these bytes go there                    (the bytes follow)
    2  a launch: a name (32), its descriptor in version 3 (256)
    3  these bytes there must now have this sum
    4  a new part begins: its name (64); the memory is zero again

Needs x86-64 Linux with nasm, ld, make, python3 and numpy.
"""
import argparse
import atexit
import lzma
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("aarch64/tests", "tests/exact/gpu", "scripts/gpu/xemu", "gpu/spark/tests"):
    sys.path.insert(0, os.path.join(ROOT, *p.split("/")))
import gen_fam_gguf as fam     # noqa: E402
import gen_gguf as g           # noqa: E402
import replay                  # noqa: E402
import xemu                    # noqa: E402

ORDER = np.random.default_rng(5)
HEAD_CTAS = 64                  # the scores' matrix has a row for each of 151,936 tokens: only the first are computed
ROWS = 1024                     # and of the embedding, where the GPU makes its rows: the prompt's tokens are below
# type: bytes of a block, where its 16-bit scales are, and their exponents
KINDS = {g.T_Q4_K: (144, ((0, 2), (2, 5))), g.T_Q5_K: (176, ((0, 1), (2, 5))), g.T_Q6_K: (210, ((208, 0),)),
         g.T_Q8_0: (34, ((0, 4),))}
VALUES = {g.T_Q4_K: 256, g.T_Q5_K: 256, g.T_Q6_K: 256, g.T_Q8_0: 32}


def blocks(kind, n):
    """N blocks of a type, each one of 64: tapes are kept in the repository"""
    size, scales = KINDS[kind]
    r = np.random.default_rng(kind)
    pool = r.integers(0, 256, (64, size), dtype=np.uint8)
    pool[pool == 0x80] = 0                      # no -128: quantizers do not write it
    for at, e in scales:
        pool[:, at + 1] = pool[:, at + 1] & 3 | e << 2
    return pool[ORDER.integers(0, 64, n)].tobytes()


def sum64(b):
    """steps.s's sum: over 8 bytes at a time"""
    b = bytes(b) + bytes(-len(b) % 8)
    h = 0xCBF29CE484222325
    for w in struct.unpack("<%dQ" % (len(b) // 8), b):
        h = (h ^ w) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 29
    return h


class Coarse:
    """gen_gguf's random numbers, floats on a grid of 1/256: they take little room"""

    def __init__(self, seed):
        self.r = np.random.default_rng(seed)

    def uniform(self, a, b, n):
        return np.round(self.r.uniform(a, b, n) * 256) / 256

    def __getattr__(self, k):
        return getattr(self.r, k)


def model(name, path, other=()):
    """Writes the file.  other: {part of a tensor's name: type} in place of a Q4_K_M file's (qwen3).  gptoss: MXFP4 experts in
    layers with a window and without; -e: an odd scale here and there, groups of four, 32 experts; -q8: Q8_0 experts"""
    if name.startswith("qwen4"):                # the golden suite's, in the types of Unsloth's UD-IQ4_XS; its n-gram table: PATH.ple
        case = {"qwen4": "qwen4-ud"}.get(name, name)
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable, os.path.join(ROOT, "tests", "exact", "models_test.py"), "--lib-dir", d, "--save", d, "--only", case],
                           check=True, stdout=subprocess.DEVNULL)
            for end in ("", ".ple"):
                shutil.copyfile(os.path.join(d, case + ".gguf" + end), path + end)
        return os.path.getsize(path)
    if name.startswith("qwen35moe"):            # alpha and beta in f32; -f4: in Q8_0, and the real files' 256 experts, eight a
        q4, q5, q6 = g.T_Q4_K, g.T_Q5_K, g.T_Q6_K       # token; -q4: the other matrices as in a Q4_K_M file, not Q8_0
        types = {"attn_qkv.weight": q5, "attn_gate.weight": q4, "ssm_out.weight": q5, "attn_q.weight": q4, "attn_k.weight": q4, "attn_v.weight": q6,
                 "attn_output.weight": q4, "ffn_gate_shexp.weight": q4, "ffn_up_shexp.weight": q4, "ffn_down_shexp.weight": q6, "token_embd.weight": q4}
        blob = fam.build_moe(np.random.default_rng(7), False, name.endswith("-f4"), types if name.endswith("-q4") else (),
                             **{"ab": g.T_F32} if name == "qwen35moe" else {})
        with open(path, "wb") as f:
            f.write(blob)
        return len(blob)
    if name.startswith("nemotron"):             # small files of the shapes of Nemotron 3.5 Lightning (Q4_0 experts), Nemotron 3 Nano 4B
        rng = np.random.default_rng(7)
        blob = fam.build_nemotron_moe(rng, True) if name == "nemotronmoe" else fam.build_nemotron(rng)
        with open(path, "wb") as f:
            f.write(blob)
        return len(blob)
    if name in ("gemma4", "gemma4-q4"):         # Gemma 4 26B-A4B in the types of Unsloth's UD-Q4_K_M; -q4: in a Q4_K_M file's
        blob = fam.build_gemma_ud(np.random.default_rng(134)) if name == "gemma4" else fam.build_gemma_q4km(np.random.default_rng(135))
        with open(path, "wb") as f:
            f.write(blob)
        return len(blob)
    if name.startswith("gptoss"):
        blob = fam.build_gptoss(np.random.default_rng(7), name == "gptoss-e", name == "gptoss-q8")
        with open(path, "wb") as f:
            f.write(blob)
        return len(blob)
    def maker(kind):
        return lambda rng, rows, cols: blocks(kind, rows * cols // VALUES[kind])
    keep = dict(g.MAKE), g.q6k_tensor
    for k in KINDS:
        g.MAKE[k] = maker(k)
    g.q6k_tensor = g.MAKE[g.T_Q6_K]
    kv = g.kv
    g.kv = lambda key, t, v: kv(key, t, 4096 if key.endswith(".context_length") else v)
    if name.startswith("qwen3-") or name == "qwen3":
        with open(os.path.join(g.HERE, "qwen3_chat_template.jinja"), "rb") as f:
            tpl = f.read()
        types = {p: g.T_Q4_K for p in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                       "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")}
        types.update({"token_embd.weight": g.T_Q6_K, "blk.0.attn_v.weight": g.T_Q6_K, "blk.0.ffn_down.weight": g.T_Q6_K})
        types.update(other)                     # (of the parts that fit a name, the last counts)
        shape = {"qwen3-long": (256, 256, 1, 4, 1, 128)}.get(name, (512, 1280, 2, 4, 1, 128))
        blob, _ = g.build(Coarse(3), tpl, shape=shape, mtypes=types)
    else:
        # (-q8: every matrix in Q8_0, the embedding too)
        blob = fam.build_q35(Coarse(3), width=1024 if name == "qwen35-1024" else 0, q8=name == "qwen35-q8")
    g.MAKE.update(keep[0])
    g.q6k_tensor, g.kv = keep[1], kv
    with open(path, "wb") as f:
        f.write(blob)
    return len(blob)


# ------------------------------------------------------------------- traces --
class Trace:
    """What an engine asked the tracing driver for, in order"""

    def __init__(self, engine, file):
        syms = [(int(p[0], 16), p[2]) for p in (l.split() for l in subprocess.run(
            ["nm", engine], stdout=subprocess.PIPE, check=True).stdout.decode().splitlines()) if len(p) == 3]
        self.at = dict((n, a) for a, n in syms)
        self.syms = sorted(syms)
        self.images = [(self.at[a], self.at[b] - self.at[a]) for a, b in replay.IMAGES.items() if a in self.at]
        self.allocs, self.steps = [], []
        with open(file, "rb") as f:
            b = f.read()
        p = 0
        while p < len(b):
            t = chr(b[p])
            if t == "L":
                q, c = b[p + 16:p + 272], b[p + 272:p + 1040]
                self.steps.append((t, q, c))
                p += 1040
                continue
            x, y, _ = struct.unpack_from("<QQQ", b, p + 8)
            p += 32
            if t == "A":
                self.allocs.append((x, y))
            elif t in "DH":
                self.steps.append((t, x, b[p:p + y]))
                p += y + 7 & ~7
            elif t == "S":
                p += 4 * x
            elif t != "W":
                raise SystemExit("tape.py: a record %r" % t)

    def where(self, va):
        for i, (a, n) in enumerate(self.allocs):
            if a <= va < a + n:
                return i, va - a

    def kernel(self, q):
        """(allocation, offset, bytes, name) of the kernel that a descriptor starts"""
        i, off = self.where(struct.unpack_from("<I", q, 192)[0] | (struct.unpack_from("<I", q, 196)[0] & 0x1FFFF) << 32)
        n = self.allocs[i][1]
        base, _ = replay.image_in(n, self.images)
        # to the next kernel: nm also lists NASM's local labels (k_x_norm_q.yq_lp, ..@1617.ss16), and those are inside one
        end = next(a for a, s in self.syms if a > base + off and "." not in s)
        # (a kernel may share its address with its image's label)
        names = [s for a, s in self.syms if a == base + off and "." not in s and not s.endswith("_start")]
        return i, off, end - base - off, names[0]


def traced(engine, model_file, work, ids, steps, max_seq=4096, new=False, fast=False):
    """new: with the kernels under test; fast: fast mode"""
    d = tempfile.mkdtemp(dir=work)
    with open(os.path.join(d, "ids"), "w") as f:
        f.write(",".join(map(str, ids)))
    p = subprocess.run([engine, model_file, "ids", "ids", str(steps)], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       env=dict(os.environ, **{"TIE_PLE_PATH": model_file + ".ple"} if os.path.exists(model_file + ".ple") else {}, TIE_EXACT="0" if fast else "t" if new else "1", TIE_MAX_SEQ=str(max_seq), **{"TIE_FAST": "t"} if fast and new else {}))
    if p.returncode:
        raise SystemExit("tape.py: %s: %s" % (engine, p.stdout.decode()[-600:]))
    t = Trace(engine, os.path.join(d, "trace.bin"))
    os.remove(os.path.join(d, "trace.bin"))
    return t


class Watched(replay.DevMemory):
    """Remembers which bytes from the host a kernel reads, and what a launch writes"""

    def __init__(self, allocs):
        super().__init__()
        self.ranges = list(allocs)
        self.owner = {}                 # allocation -> for each byte the host write it is from, 0: none or a kernel's
        self.host = [None]              # (address, bytes, needed)
        self.out = []
        self.quiet = False

    def own(self, va):
        a, n = next(r for r in self.ranges if r[0] <= va < r[0] + r[1])
        if a not in self.owner:
            self.owner[a] = np.zeros(n, np.int32)
        return self.owner[a], va - a

    def give(self, va, data):
        """the host writes"""
        self.quiet = True
        super().write(va, data)
        self.quiet = False
        o, at = self.own(va)
        o[at:at + len(data)] = len(self.host)
        self.host.append((va, data, np.zeros(len(data), bool)))
        return len(self.host) - 1

    def read(self, va, n):
        o, at = self.own(va)
        w = o[at:at + n]
        if w.any():
            for e in np.unique(w[w > 0]):
                b, _, need = self.host[e]
                need[va - b + np.nonzero(w == e)[0]] = True
        return super().read(va, n)

    def write(self, va, data):
        super().write(va, data)
        if not self.quiet:
            o, at = self.own(va)
            o[at:at + len(data)] = 0
            self.out.append((va, len(data)))


def merged(ranges, gap):
    out = []
    for a, n in sorted(ranges):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], a + n)
        else:
            out.append([a, a + n])
    return [(a, b - a) for a, b in out]


# -------------------------------------------------------------------- a part --
def part(tape, title, t86, t120, scores):
    """One run of the engine -> records on the tape; the scores each argmax reads go to `scores`"""
    a86, a120 = t86.allocs, t120.allocs
    s120s = [x for x in t120.steps if x[0] == "L"]
    if len(a86) != len(a120) or len(s120s) != sum(x[0] == "L" for x in t86.steps):
        raise SystemExit("tape.py: the two builds ask for different things")
    images = {t86.kernel(s[1])[0] for s in t86.steps if s[0] == "L"}
    def over(va):
        i, off = t86.where(va)
        if a86[i][1] != a120[i][1]:             # the code, and the launch descriptors' buffer: no kernel's data
            raise SystemExit("tape.py: buffer %d: %d and %d bytes" % (i, a86[i][1], a120[i][1]))
        return a120[i][0] + off
    mem = Watched(a86)
    seen, kern, body = {}, {}, []
    codes = {}
    n = li = 0
    heads = [k for k, s in enumerate(x for x in t86.steps if x[0] == "L") if replay.is_argmax(t86.kernel(s[1])[3])]
    for s in t86.steps:
        if s[0] != "L":
            va, data = s[1], s[2]
            i = t86.where(va)[0]
            if i in images:
                continue
            if s[0] == "D":
                body.append(("host", mem.give(va, data)))
                continue
            old = seen.get(va)          # memory the CPU sees: all of it at each start; what the host changed counts
            seen[va] = data
            x, y = np.frombuffer(data, np.uint8), np.frombuffer(old or bytes(len(data)), np.uint8)
            for a, m in merged([(int(k), 1) for k in np.nonzero(x != y)[0]], 8):
                body.append(("host", mem.give(va + a, data[a:a + m])))
            continue
        q, c, s120 = s[1], s[2], s120s[n]
        i, off, size, name = t86.kernel(q)
        j, off120, size120, name120 = t120.kernel(s120[1])
        if name != name120 or q[48:60] != s120[1][48:60] or q[68:80] != s120[1][68:80]:
            raise SystemExit("tape.py: launch %d: %s and %s differ" % (n, name, name120))
        for k in range(0x160, 0x300, 4):
            x, y = c[k:k + 4], s120[2][k:k + 4]
            if x != y:
                x, y = (struct.unpack_from("<Q", z, k & ~7)[0] for z in (c, s120[2]))
                if t86.where(x) is None or over(x) != y:
                    raise SystemExit("tape.py: launch %d, %s: argument 0x%x" % (n, name, k))
        q3 = bytearray(s120[1])
        grid = [struct.unpack_from("<I", q, 48)[0], struct.unpack_from("<H", q, 52)[0], struct.unpack_from("<H", q, 56)[0]]
        block, smem = struct.unpack_from("<H", q, 74)[0], struct.unpack_from("<I", q, 68)[0] & 0x3FFFF
        if li + 1 in heads and grid[0] > HEAD_CTAS:
            grid[0] = HEAD_CTAS
            struct.pack_into("<I", q3, 48, HEAD_CTAS)
        elif name.startswith(("k_x_cv_", "k_x_ip_")) and grid[0] > 65535:       # the embedding's rows, made at load
            grid[0] = ROWS
            struct.pack_into("<I", q3, 48, ROWS)
        if replay.is_argmax(name):
            lva, m = struct.unpack_from("<Q", c, 0x160)[0], struct.unpack_from("<I", c, 0x170)[0]
            mem.quiet = True
            scores.append(np.frombuffer(replay.DevMemory.read(mem, lva, 4 * m), np.float32).copy())
            mem.quiet = False
        if i not in kern:
            base = replay.image_in(a86[i][1], t86.images)
            d = next(x for x in t86.steps if x[0] == "D" and x[1] == a86[i][0])
            kern[i] = xemu.Kernels(d[2][:base[1]], {})
        mem.out = []
        kern[i].syms = {"e": off}
        t = time.time()
        kern[i].launch("e", grid, block, bytes(c[0x160:0x300]), mem, shmem=max(smem, 0x400), audit=False)
        code = a120[j][0] + off120
        if code not in codes:
            d = next(x for x in t120.steps if x[0] == "D" and x[1] <= code < x[1] + len(x[2]))
            codes[code] = d[2][code - d[1]:code - d[1] + size120]
        cva = struct.unpack_from("<I", q3, 128)[0] | (struct.unpack_from("<I", q3, 132)[0] & 0x1FFFF) << 32
        body.append(("launch", name, bytes(q3), cva, bytes(s120[2])))
        for a, m in merged(mem.out, 256):
            mem.quiet = True
            body.append(("check", over(a), m, sum64(replay.DevMemory.read(mem, a, m))))
            mem.quiet = False
        n += 1
        li += 1
        print("  %3d %-16s %s x %d  %.1f s" % (n, name, "x".join(map(str, grid)), block, time.time() - t), flush=True)

    # now it is known what was read: the records
    tape.rec(4, 0, 0, 0, 0, title.encode().ljust(64, b"\0"))
    for a, code in sorted(codes.items()):
        tape.rec(1, 0, a, len(code), 0, code)
    last = {}
    for b in body:
        if b[0] == "host":
            va, data, need = mem.host[b[1]]
            for at, m in merged([(int(k), 1) for k in np.nonzero(need)[0]], 64) if need.any() else []:
                tape.rec(1, 0, over(va) + at, m, 0, data[at:at + m])
        elif b[0] == "launch":
            _, name, q3, cva, c = b
            if last.get(cva) != c:
                tape.rec(1, 0, cva, len(c), 0, c)
                last[cva] = c
            tape.rec(2, 0, 0, 288, 0, name.encode().ljust(32, b"\0") + q3)
            tape.launches += 1
        else:
            tape.rec(3, 0, *b[1:], b"")
    tape.lo = min([tape.lo] + [a for a, _ in a120])
    tape.hi = max([tape.hi] + [a + m for a, m in a120])


class Tape:
    def __init__(self):
        self.b, self.n, self.launches, self.lo, self.hi = [], 0, 0, 1 << 60, 0

    def rec(self, kind, x, a, n, y, data):
        self.b.append(struct.pack("<IIQQQ", kind, x, a, n, y) + data + bytes(-len(data) % 8))
        self.n += 1

    def bytes(self):
        lo, hi = self.lo & ~0x1FFFFF, self.hi + 0x1FFFFF & ~0x1FFFFF
        return b"TIETAPE1" + struct.pack("<7Q", self.n, lo, hi - lo, self.launches, 0, 0, 0) + b"".join(self.b)


def check():
    """Every kernel on the tapes is, byte for byte, in the pack as it is now, and whole"""
    import spark_model as spark                 # tests/spark_model.py
    d = tempfile.mkdtemp()
    atexit.register(shutil.rmtree, d, True)
    o = os.path.join(d, "ops_pack.o")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gpu", "kq_macros.py"), os.path.join(ROOT, "00-engine", "kernels", "sm86", "dense"),
                    os.path.join(d, "kq_macros.inc")], check=True)
    inc = ["-I" + d + "/"] + ["-I" + os.path.join(ROOT, *p.split("/")) + "/" for p in (
        "gpu/bm/runtime/ops", "gpu/bm/kernels/sm86", "00-engine/kernels/sm86/dense", "00-engine/kernels/sm86/qwen35-moe",
        "gpu/upstream/shared")]
    subprocess.run(["nasm", "-f", "elf64", "-DSASS_SM120", *inc, "-o", o, os.path.join(ROOT, "gpu", "bm", "kernels", "sm86", "ops_pack.asm")],
                   check=True)
    with open(o, "rb") as f:
        pack = f.read()
    bad = 0
    for path in sorted(os.listdir(os.path.join(HERE, "tapes"))):
        with lzma.open(os.path.join(HERE, "tapes", path)) as f:
            raw = f.read()
        try:
            launches = spark.Player(raw).launches   # (it stops at a kernel that is not whole, or not the pack's)
        except spark.Wrong as e:
            print("tapes/%s: %s" % (path, e))
            bad += 1
            continue
        old = sorted({l["name"] for l in launches if l["code"] not in pack})
        print("tapes/%s: %d launches of %d kernels, %s" % (path, len(launches), len({l["name"] for l in launches}),
              "NOT today's: %s; make it again" % " ".join(old) if old else "all today's"))
        bad += len(old)
    return 1 if bad else 0


def main():
    if sys.argv[1:] == ["--check"]:
        return check()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=("qwen3", "qwen35", "qwen3-new"))
    ap.add_argument("--cpu", type=os.path.abspath)
    ap.add_argument("--out", default=os.path.join(HERE, "tapes"))
    ap.add_argument("--prompts", help="1,33; and for qwen3-new 520")
    a = ap.parse_args()
    work = tempfile.mkdtemp(prefix="tape-")
    atexit.register(shutil.rmtree, work, True)
    engine = {}
    for v, build, link in (("86", "ops.sh", "link.sh"), ("120", "ops_sm120.sh", "link120.sh")):
        engine[v] = os.path.join(work, "trace" + v)
        if not os.path.exists(os.path.join(ROOT, "build", "gpu", {"86": "ops", "120": "ops_sm120"}[v], "tieops")):
            subprocess.run(["sh", os.path.join(ROOT, "scripts", "gpu", build)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["sh", os.path.join(ROOT, "scripts", "gpu", "trace", link), "ops", engine[v]], check=True,
                       env=dict(os.environ, TRACE_DATA="1", TRACE_SMS="80" if v == "86" else "48"), stdout=subprocess.DEVNULL)
    file = os.path.join(work, a.name + ".gguf")
    print("%s: a file of %d bytes" % (a.name, model(a.name, file)))
    tape, bad = Tape(), 0
    for n in map(int, (a.prompts or ("1,33,520" if a.name == "qwen3-new" else "1,33")).split(",")):
        if n > 512 and a.name == "qwen3-new":
            print("a smaller file, of %d bytes" % model("qwen3-long", file))
        ids = [(i * 79 + 13) % 1000 for i in range(n)]
        print("a prompt of %d, then a token" % n)
        t = {v: traced(engine[v], file, work, ids, 2, new=a.name.endswith("-new")) for v in engine}
        scores = []
        part(tape, "%s, %d token%s read, 1 written" % ({"qwen3": "Qwen3", "qwen35": "Qwen3.5"}[a.name.split("-")[0]], n, "s"[:n > 1]),
             t["86"], t["120"], scores)
        # (a Qwen3 file's Q6_K matrices read a prompt and a written token by different rows on the CPU too, docs/EXACT.md:
        # there only the prompt's scores can be asked for)
        for k, s in enumerate(scores[:1 if a.name.startswith("qwen35") is False else None] if a.cpu else []):
            out = os.path.join(work, "cpu.f32")
            subprocess.run([a.cpu, "-m", file, "-c", "4096", "--tokens", ",".join(map(str, ids + [0] * k)), "-n", "1", "--exact",
                            "--dump-logits", out], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            c = np.fromfile(out, np.uint32)
            m = int(np.nonzero(s.view(np.uint32))[0][-1]) + 1
            same = (c[:m] == s.view(np.uint32)[:m]).all()
            print("  scores after %d: the first %d are %sthe CPU engine's" % (n + k, m, "" if same else "NOT "))
            bad += not same
    raw = tape.bytes()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, a.name + ".xz")
    with open(path, "wb") as f:
        f.write(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME))
    print("%s: %d launches, %d records, %d bytes, %d packed" % (path, tape.launches, tape.n, len(raw), os.path.getsize(path)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
