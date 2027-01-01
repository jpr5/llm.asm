#!/usr/bin/env python3
"""test_rows.py TIEOPS MODEL [--pack NAME] [--only TEXT] [--rows LIST] [--first N] [--shard N/M] [--jobs N] [-v] -- does each row of a kernel pack's
table let through only what its kernel can do?  No GPU (make test-gpu-rows).

A row's condition says which widths, types and numbers of tokens its kernel gets.  Here the engine's own functions are asked, one row after the
other, with calls that no model file has to exist for: which sizes does the condition take, from the least on; and for these the launches that the
engine makes of the call run on the emulator, each tensor in a region of its own.  What has to hold needs no second program that
knows the right result:
  outside   no byte is read or written outside the regions, and no launch has an empty grid
  rows      another input row changes its own output row and no other one (a kernel that reads 512 values of a row of 256 reads the next one's)
  whole     the first and the last value of an input row, of a row of the matrix, of a norm's weights, of a cache's position and of a position's
            angles change the result (a kernel that stops short leaves them out), and so does a flag that the condition lets through both ways
  written   every value of the result is written, nothing behind it, and none goes by what the scratch held before

TIEOPS is linked against the tracing NVRM at an address of its own (IMAGE_BASE=0x40000000 scripts/gpu/trace/link.sh ops), AMD's without a driver, Blackwell's by
link120.sh (build/gpu/ops/tieops, or CODE, has its kernels' sm_86 form, which runs here);
it runs in this process (inproc.py), on MODEL, a small file.  A row that isn't made here is named with the reason: rows with a state (convolutions, the
delta rule, Mamba's) get theirs from whole files, test_widths.py.  Exit status 1: a row does what it shouldn't."""
import argparse
import os
import re
import sys
import tempfile
import traceback
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts", "gpu", "xemu")]
PACK = sys.argv[sys.argv.index("--pack") + 1] if "--pack" in sys.argv else "sm86"
AMD = PACK.startswith("gfx")
if PACK == "sm70":
    os.environ["XEMU_ARCH"] = PACK
import inproc  # noqa: E402
import xemu  # noqa: E402

OPS = os.path.join(ROOT, "gpu", "bm", "runtime", "ops")


def defines(*files):
    """the %defines of these files whose value is a number"""
    out = {}
    for f in files:
        for line in open(os.path.join(OPS, f), encoding="utf-8"):
            m = re.match(r"%define\s+(\w+)\s+([^;]+)", line)
            if m and m[1] not in out:
                try:
                    out[m[1]] = int(eval(m[2].strip(), {"__builtins__": {}}, out))
                except Exception:                               # (no number: an address, a macro)
                    pass
    return out


D = defines("ops.inc")
OP = {v: k[3:] for k, v in D.items() if k.startswith("OP_") and k != "OP_COUNT"}
WT = {v: k[3:] for k, v in D.items() if k.startswith("WT_")}
FMT = {v: k[4:] for k, v in D.items() if k.startswith("FMT_") and isinstance(v, int)}
WT_NONE = D["WT_NONE"] & 0xffffffff
SLOT_BYTES = 2048 if PACK == "sm120" else 1024            # (Blackwell's has the form its channel takes behind the one that is read here)
BASE = 0x200000000000                                           # where the regions begin
GAP = 1 << 20                                                   # nothing lies between two of them


class Out(Exception):
    pass


class Regions(xemu.Memory):
    """the emulator's memory: regions, each of the size that was asked for"""
    bulk_read = False

    def __init__(self):
        super().__init__()
        self.r, self.at, self.log = [], BASE, None

    def add(self, name, data):
        va = self.at
        self.r.append((va, va + len(data), name))
        self.at = (va + len(data) + GAP) & ~(GAP - 1)
        self.poke(va, data)
        return va

    def map(self, name, va, data):
        """a region at an address that the engine chose"""
        self.r = sorted([x for x in self.r if x[2] != name] + [(va, va + len(data), name)])
        self.poke(va, data)

    def peek(self, va, n):                                      # (the test's own reads and writes: anywhere)
        return xemu.Memory.read(self, va, n)

    def poke(self, va, data):
        xemu.Memory.write(self, va, data)

    def inside(self, va, n, how):
        va = np.atleast_1d(np.asarray(va, np.int64))
        a = np.array([x[0] for x in self.r], np.int64)
        e = np.array([x[1] for x in self.r], np.int64)
        i = np.searchsorted(a, va, "right") - 1
        bad = (i < 0) | (va + n > e[np.maximum(i, 0)])
        if bad.any():
            v = int(va[bad][0])
            j = max(int(np.searchsorted(a, v, "right")) - 1, 0)
            raise Out("%s %d bytes at %s + %d, which has %d" % (how, n, self.r[j][2], v - self.r[j][0], self.r[j][1] - self.r[j][0]))

    def size(self, va):
        return next(e - a for a, e, _ in self.r if a == va)

    def read(self, va, n):
        self.inside(va, n, "reads")
        return super().read(va, n)

    def write(self, va, data):
        self.inside(va, len(data), "writes")
        super().write(va, data)

    def gather(self, va, n):
        self.inside(va, n, "reads")
        return super().gather(va, n)

    def scatter(self, va, n, val):
        self.inside(va, n, "writes")
        return super().scatter(va, n, val)


def amd():
    """(the emulator, its memory, the pack's code): RDNA3's kernels, on kcase.py's emulator"""
    sys.path[:0] = [os.path.join(ROOT, "gpu", "bm", "kernels", g, "tests") for g in {"gfx11", PACK}]
    if PACK != "gfx11":
        __import__({"gfx10": "isarec10", "gfx12": "isarec12"}[PACK]).install()
    import emu
    import kcase

    class Flat(emu.Memory):
        """the same regions, in the one array that this emulator has"""
        size = Regions.size

        def __init__(self):
            super().__init__(BASE, 8 << 30)                     # (zeros that nobody touches take no memory)
            self.r = []

        def add(self, name, data):
            va = self.alloc(len(data), GAP)
            self.top += GAP
            self.r.append((va, va + len(data), name))
            self.poke(va, data)
            return va

        def check(self, addrs, n, store=False):
            Regions.inside(self, np.unique(np.asarray(addrs)), n, "writes" if store else "reads")

        def peek(self, va, n):
            return self.read(va, n).tobytes()

        def poke(self, va, data):
            self.write(va, np.frombuffer(bytes(data), np.uint8))
    return emu, Flat, kcase.image()


class Runtime:
    """the engine with a small file loaded, asked row by row"""

    def __init__(self, path, model, mode):
        self.e = e = inproc.Engine(path)
        with open("ids", "w") as f:
            f.write("300,301,302")
        self.status = e.run([path] + ["null"] * AMD + [model, "ids", "ids", "1"], {"TIE_FAST" if mode == "fast" else "TIE_EXACT": "t", "TIE_MAX_SEQ": "256", "PATH": "/bin"})
        self.table, self.end = e.sym["pack_table"], e.sym["pack_table_end"]
        self.n = (self.end - self.table) // D["PE_SIZE"]
        self.graph = e.room + 4096                              # (memory of the program's own stack, which nothing uses any more)
        self.opa = e.room + 8192
        self.opa2 = e.room + 12288
        self.acts, self.act_size = e.sym["g_acts"], 16 + D["OPA_SIZE"]
        self.ctx = e.sym["ops_ctx"]
        self.kernels = {}
        if PACK == "sm120":
            import replay
            self.sm86 = replay.code_of(os.environ.get("CODE") or os.path.join(ROOT, "build", "gpu", "ops", "tieops"))
        self.new = Regions
        if AMD:
            self.emu, self.new, (self.code, self.recs, self.syms) = amd()
            a, b = e.get("pack_images", "2Q")
            self.image = a
            e.put("g_img_va", "Q", 1 << 46)                     # (the null GPU's memory begins at 0, which a kernel's address can't be)
            assert e.bytes(a, b - a)[:len(self.code)] == self.code, "the pack's code isn't what its kernels assemble to"
        self.family = e.get(self.ctx + D["OC_FAM"], "I")

    def row(self, i):
        at = self.table + i * D["PE_SIZE"]
        r = {k: self.e.get(at + D["PE_" + k], "Q" if k in ("KERNEL", "ARGS", "SHAPE", "PRED") else "I") for k in
             ("OP", "WT", "IN_FMT", "OUT_FMT", "MODE", "COND", "KERNEL", "REGS", "SMEM", "BLOCK", "SLOTS", "ARGS", "PRED", "FUSE", "LAYOUT", "BCLASS", "FAM")}
        r["at"], r["name"], r["i"] = at, self.e.names.get(r["KERNEL"], hex(r["KERNEL"])), i
        return r

    def call(self, to=None, **f):
        """an OPA with these fields (OPA_ left out; NAME+8: eight bytes behind it; (type, value) where it isn't a u32)"""
        to = to or self.opa
        self.e.put(to, "%ds" % D["OPA_SIZE"], bytes(D["OPA_SIZE"]))
        for k in ("IN", "IN2", "OUT"):
            self.e.put(to + D["OPA_" + k], "I", D["NO_ACT"])
        self.e.put(to + D["OPA_A3"], "5I", *[D["NO_ACT"]] * 5)
        for k, v in f.items():
            t, v = v if isinstance(v, tuple) else ("I", v)
            k, _, more = ("A3+%d" % (4 * int(k[1]) - 12) if re.match("A[4-7]$", k) else k).partition("+")
            self.e.put(to + (D["OPA_" + k] if "OPA_" + k in D else D[k]) + int(more or 0), t, v)

    def suit(self, row):
        """the mode and the family that the row is for: a file of that family needn't be there"""
        bits, self.modes = row["MODE"] & 0xff | row["MODE"] & D["PM_R8"], []
        for one, test in ((D["PM_EXACT"], D["PM_XTEST"]), (D["PM_FAST"], D["PM_FTEST"])):
            if bits & (one | test):                             # (with the rows that no card has run, and without)
                rest = bits & ~(D["PM_EXACT"] | D["PM_XTEST"] | D["PM_FAST"] | D["PM_FTEST"])
                self.modes += [one | rest | test] + ([one | rest] if bits & ~test else [])
        if row["MODE"] & D["PM_R8"]:                            # (beside fast mode's bit, which the rows leave out)
            self.modes = [D["PM_FAST"] | D["PM_R8"] | D["PM_FTEST"], D["PM_FAST"] | D["PM_R8"]] + self.modes
        elif PACK == "sm120":                                   # (some of fast mode's rows ask for that bit themselves)
            self.modes += [m | D["PM_R8"] for m in self.modes if m & D["PM_FAST"]]
        self.e.put("ops_mode", "I", self.modes[0])
        self.e.put(self.ctx + D["OC_FAM"], "I", row["FAM"] or self.family)
        if "hl_join" in self.e.sym:
            self.e.put("hl_join", "Q", 1 << 46)
        self.places = [k for k in PLACES if k in self.e.sym]    # (what the pack takes at a model's load, as far as it needs it)
        for k in self.places:
            self.e.put(k, "Q", 1 << 46)

    def file(self, arch, lanes):
        """some conditions ask for the file's architecture, or whether requests share a pass"""
        self.e.put("g_arch_buf", "32s", arch.encode())
        if "hl_lanes" in self.e.sym:
            self.e.put("hl_lanes", "I", lanes)

    def reaches(self, row, B, fmt, kv=0):
        """a mode in which the engine gives the call to this row and to none before it, else 0 (kv: bytes a value of the call's caches)"""
        for mode in self.modes:
            if kv and (kv == 4) != bool(mode & (D["PM_EXACT"] | D["PM_XTEST"])):    # (fast mode has them in 16 bits)
                continue
            self.e.put("ops_mode", "I", mode)
            if self.takes(row, B):
                at = self.e.call("select", self.opa, fmt, row["FUSE"], self.opa2 if row["FUSE"] else 0)
                if at == row["at"]:
                    return mode
                if at:
                    self.first.add(self.e.names.get(self.e.get(at + D["PE_KERNEL"], "Q"), "?"))
        return 0

    def takes(self, row, B):
        """does the row's condition let the call through?"""
        self.e.put(self.ctx + D["OC_B"], "I", B)
        self.e.put(self.ctx + D["OC_START"], "I", START)
        self.e.put(self.opa + D["OPA_ROWS"], "I", B)
        self.e.put(self.opa2 + D["OPA_ROWS"], "I", B)
        if not self.e.call("row_base_match", self.opa, row["at"]) & 0xffffffff:
            return False
        if not row["PRED"]:
            return True
        return bool(self.e.call(row["PRED"], self.opa, self.ctx, self.opa2 if row["FUSE"] else 0) & 0xffffffff)

    def hold(self, n, va, norm):
        """the first activation becomes the result of a norm that isn't recorded yet, of what stands at va"""
        own = self.e.bytes(self.opa, D["OPA_SIZE"])
        K = self.e.get(self.opa + D["OPA_K"], "I")
        self.call(OP=D["OP_NORM"], WT=D["WT_NONE"], IN=n, OUT=0, K=K, M=K, NRA_W=("Q", norm), NRA_EPS=("f", 1e-5), ROWS=self.e.get(self.ctx + D["OC_B"], "I"))
        call = self.e.bytes(self.opa, D["OPA_SIZE"])
        self.e.put(self.opa, "%ds" % D["OPA_SIZE"], own)
        self.e.put(self.acts + n * self.act_size, "QII", va, 1, 0)
        self.e.put("g_nacts", "I", n + 1)
        self.e.put(self.acts, "QII", va, 0, 1)
        self.e.put(self.acts + 16, "%ds" % D["OPA_SIZE"], call)

    def launches(self, row, B, acts, norm=0):
        """the launches that the engine records for the call: [(kernel, grid, threads, constants, shared bytes)]"""
        for i, va in enumerate(acts):
            self.e.put(self.acts + i * self.act_size, "QII", va, 1, 0)
        self.e.put("g_nacts", "I", len(acts))
        self.e.put(self.ctx + D["OC_B"], "I", B)
        self.e.put(self.opa + D["OPA_ROWS"], "I", B)
        self.e.put(self.opa2 + D["OPA_ROWS"], "I", B)
        self.e.call("ops_begin", self.graph, int(B > 1), 1)
        first = self.e.get("g_cur_next", "I")
        if self.e.call("ready_inputs", self.opa, row["at"]):        # (the form that the row reads, by the engine's own rows)
            err = self.e.get("ops_err", "I")
            if not norm:
                raise Out("the engine can't make its input: error %#x" % err)
            self.hold(len(acts), acts[0], norm)                 # (one that nothing but a norm writes)
            if self.e.call("ready_inputs", self.opa, row["at"]):
                raise Skip("no row of this family writes the form that it reads, %s" % FMT.get(row["IN_FMT"], row["IN_FMT"]))
        self.e.put(self.ctx + D["OC_B"], "I", B)
        if self.e.call("emit", row["at"], self.opa, self.opa2 if row["FUSE"] else 0):
            raise Out("the engine can't record it: error %#x" % self.e.get("ops_err", "I"))
        out, last = [], self.e.get("g_cur_next", "I")
        self.slots = self.e.get("g_pool", "Q") + first * SLOT_BYTES, self.e.bytes(self.e.sym["g_host"] + first * SLOT_BYTES, (last - first) * SLOT_BYTES)
        for s in range(first, last):
            at = self.e.sym["g_host"] + s * SLOT_BYTES
            q = self.e.get(at, "64I")
            out.append((q, self.e.bytes(at + 256, 768) if AMD else self.e.bytes(at + 256 + 0x160, 0x300 - 0x160)))
        return out

    def grid(self, q):
        return q[4:7] if AMD else (q[12], q[13] & 0xffff, q[14] & 0xffff)

    def run(self, q, consts, mem):
        """one launch on the emulator"""
        if AMD:
            kd = q[14] | q[15] << 32
            at = kd - self.image
            args = mem.add("the arguments", consts)
            emu = self.emu.Emu(self.code, self.recs, self.syms, mem=mem)
            return emu.launch_raw(at + int.from_bytes(self.code[at + 16:at + 24], "little"), args, q[4:7], q[7], q[8], q[10])
        k, off, _ = self.kernel(q)
        k.syms = {"e": off}
        k.launch("e", self.grid(q), (q[18] >> 16) & 0xffff, consts, mem, shmem=q[17] & 0x3ffff, audit=False)

    def named(self, q):
        return self.e.names.get(q[14] | q[15] << 32, "?") if AMD else self.kernel(q)[2]

    def kernel(self, q):
        """a launch's program -> (Kernels, its name)"""
        va = q[48] | (q[49] & 0x1ffff) << 32
        images, k = self.e.sym["pack_images"], 0
        while images + 16 * k < self.e.sym["pack_images_end"]:
            a, b = self.e.get(images + 16 * k, "QQ")
            dev = self.e.get(self.e.sym["g_img_va"] + 8 * k, "Q")
            if dev and dev <= va < dev + b - a:
                if PACK == "sm120":                             # (no emulator reads Blackwell's own code: the kernel's sm_86 form, by its name)
                    name = self.e.names.get(a + va - dev, "%#x" % (a + va - dev))
                    try:
                        return self.sm86(name) + (name,)
                    except SystemExit:
                        raise Skip("no sm_86 form of %s" % name) from None
                if k not in self.kernels:
                    self.kernels[k] = xemu.Kernels(self.e.bytes(a, b - a), {})
                return self.kernels[k], va - dev, self.e.names.get(a + va - dev, "%#x" % (a + va - dev))
            k += 1
        raise Out("a program address in no image: %#x" % va)


class Skip(Exception):
    pass


ROOMS = [k for k in ("OC_XATT", "OC_Q81", "OC_Q81_DS", "OC_F16P", "OC_Q8B", "OC_Q8B_SC", "OC_Q8B_SS", "OC_FX", "OC_SCRATCH", "OC_Q8X", "OC_Q8X_SC", "OC_Q8X_SS", "OC_KQ_FX",
                     "OC_Q8E", "OC_Q8E_XS", "OC_Q8E_XSUM") if k in D]
PLACES = ["xm_" + k for k in ("gr xs xsum cnt tile rtile placed places list tiles ntiles logits cv xt q8").split()] + [
    "moe_" + k for k in ("logits sids sprob stok sslot sprob2 cnt off mslots").split()]
#   mixed   (column, n) as row; this column's value counts             source, copy  a matrix as the file has it, and in the row's layout
#   expert  (rows, columns) of all experts' rows
FILES = [("llama", 0), ("llama", 4), ("qwen35", 0), ("qwen35", 4), ("qwen35moe", 0), ("qwen3moe", 0), ("qwen4exp", 0), ("gpt-oss", 0), ("gemma4", 0), ("gemma4", 4),
         ("nemotron_h", 0), ("nemotron_h_moe", 0), ("muse-glimmer", 0), ("inkling2", 0), ("granitehybrid", 0)]
CHUNK, TOKENS, START, CTX = 256, 64, 5, 512
KS = (32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 384, 448, 512, 576, 640, 768, 1024, 1088, 1280, 1536, 2048, 3136, 4096)
MS = (4, 8, 16, 32, 48, 64, 68, 96, 128, 132, 192, 256, 320, 512, 768, 1024, 2048, 4096)
BS = (1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 128, 129)
EMPTY = np.float32(12345.5)                                     # what a result's memory holds before


def finite(rng, n):
    """n bytes that are small finite numbers however they are read: two and four at a time, and as 4- and 8-bit codes"""
    return rng.integers(0x2c, 0x3b, n, np.uint8).tobytes()


def scaled(rng, n):
    """... where a byte is a power of two behind 127 (MXFP4)"""
    return rng.integers(0x78, 0x80, n, np.uint8).tobytes()


def f32(rng, *shape):
    v = rng.standard_normal(shape).astype(np.float32)
    return np.where(np.abs(v) < 0.01, np.float32(0.01), v)


def width_of(rt, wt, lay, K):
    """bytes of a matrix's row of K values on the card"""
    if lay == D["LAY_Q8ROWS"]:
        return None if K % 32 else (K + K // 16 + 15) // 16 * 16
    if lay == D["LAY_Q5ROWS"]:
        return None if K % 32 else (K // 32 * 22 + 63) // 64 * 64
    if lay == D["LAY_Q8PLANAR"]:                                # (whatever the file had: Q8_0's)
        wt = D["WT_Q8_0"]
    if lay == D["LAY_GGUF"]:                                    # as the file has it
        n = rt.e.call("row_bytes", wt, K)
        if n:
            return n
    at = rt.e.sym["pack_layouts"]
    while at < rt.e.sym["pack_layouts_end"]:
        t, block, _, dev, align, other = rt.e.get(at, "6I")
        if t == wt and other in (0, t):                          # (else it is rewritten into another type, whose rows the call names)
            return None if K % block else (K // block * dev + align - 1) // align * align
        at += 32
    n = rt.e.call("row_bytes", wt, K)                           # as the file has it
    if n:
        return n
    if K % 256 == 0:
        raise Skip("no length of a row of its type %s" % WT.get(wt, wt))
    return None


# ---- what each op reads and writes ----
# An operand: (the call's field, what it is, its values).  An activation is a field IN, IN2, OUT, A3 .. A7:
#   row     f32 [B][n], row b of the result goes by row b of it        past   the same, and later rows of the result may go by it as well
#   last    f32 [B][n], of which the last row alone is read; (n, all): its first n values            ids    the tokens
#   out     f32 [B][n], written    one   f32 [1][n], written           add    f32 [B][n], read and written
#   part    (n, all) as out, of rows that far apart: what is between them stays
#   room    f32 [B][n], a scratch: nobody reads what nobody wrote
# and a weight, whose address is in the field:
#   vec     f32 [n]: its first and its last value count                mat    [n][K] in the row's type and layout: each row counts
#   state   f32 [n], read and written          small   as vec, small values
# is, in: no memory of its own: field n's activation itself, or field n[0]'s from its column n[1] on
ACT = {"IN": 0, "IN2": 1, "OUT": 2, "A3": 3, "A4": 4, "A5": 5, "A6": 6, "A7": 7}
ACT.update({"2OUT": 8, "2IN2": 9, "2A3": 10})
#   raw     [CHUNK][n] f32 of memory that a pair keeps its result in, in a form of its own
#   mix     as mat, but each row counts for the whole of its results (experts); any: which rows count isn't asked
#   loose   as vec, whether its values count isn't asked           routes the experts of each row and their weights
#   cache   (heads, width, bytes a value, "r": read, "w": this call's rows are written, "rw")
#           with a true value behind it: a position's heads beside each other, else a head's positions
#   table   (count, n, first) [CTX][n] f32, a row a position of which the first values count (cosines or sines), the first token's is row first;
#           Qwen3.5's has both in one row, and a row a token of the run
# A name with a 2 before it is the second call's, for a row that takes two calls at once.


class Op:
    """axes: {letter: values}; call(p) -> (operands, fields)"""

    def __init__(self, call, only=lambda p: True, **axes):
        self.call, self.only, self.axes = call, only, axes

    def all(self, bs):
        out = [{}]
        for k, vs in list(self.axes.items()) + [("B", bs)]:
            out = [dict(p, **{k: v}) for p in out for v in vs]
        return [p for p in out if self.only(p)]


EPS = 1e-5
OPS_OF = {
    "EMBED": Op(lambda p: ([("W", "mat", TOKENS), ("", "ids", 0), ("OUT", "out", p["K"])], dict(M=TOKENS)), K=KS),
    "NORM": Op(lambda p: ([("IN", "last" if p["f"] else "row", p["K"]), ("OUT", "one" if p["f"] else "out", p["K"]), ("NRA_W", "vec", p["K"])],
                          dict(NRA_EPS=EPS, NRA_FLAGS=p["f"])), K=KS, f=(0, D["NRF_LAST"])),
    # l: the result's rows are farther apart than they are long
    "MATMUL": Op(lambda p: ([("IN", "row", p["K"]), ("W", "mat", p["M"]), ("OUT", "part", (p["M"], p["M"] + 64)) if p["l"] else ("OUT", "add" if p["a"] else "out", p["M"])],
                            dict(ADD=p["a"], LDY=(p["M"] + 64) * p["l"])), only=lambda p: not (p["a"] and p["l"]), K=KS, M=MS, a=(0, 1), l=(0, 1)),
    # o: 0 three activations, 1 the gate's memory for the result, 2 gate and up in one row
    "SWIGLU": Op(lambda p: ([[("IN", "row", p["K"]), ("IN2", "row", p["K"]), ("OUT", "out", p["K"])], [("IN", "add", p["K"]), ("IN2", "row", p["K"]), ("OUT", "is", "IN")],
                             [("IN", "row", 2 * p["K"]), ("IN2", "in", ("IN", p["K"])), ("OUT", "out", p["K"])]][p["o"]],
                            dict(M=p["K"], LDY=2 * p["K"] if p["o"] == 2 else 0)), K=KS, o=(0, 1, 2)),
    # d: for a test's copy of a row
    "LAST_ROW": Op(lambda p: ([("IN", "last", p["K"]), ("OUT", "one", p["K"])], dict(AUX=p["d"])), only=lambda p: p["B"] == 1 or not p["d"], K=KS, d=(0, 1)),
    "SCALE": Op(lambda p: ([("IN", "row", p["K"]), ("OUT", "out", p["K"])], dict(SCA_C=1.7)), K=KS),
    "RELU2": Op(lambda p: ([("IN", "row", p["K"]), ("OUT", "out", p["K"])], {}), K=KS),
    "ADDTO": Op(lambda p: ([("IN", "row", p["K"]), ("OUT", "add", p["K"])], {}), K=KS),
    "COPY": Op(lambda p: ([("IN", "last", p["K"]), ("OUT", "one", p["K"])], {}), only=lambda p: p["B"] == 1, K=KS),
    "ADD_BIAS": Op(lambda p: ([("IN", "row", p["K"]), ("OUT", "add" if p["a"] else "out", p["K"]), ("W", "vec", p["K"])], dict(ADD=p["a"], M=p["K"])), K=KS, a=(0, 1)),
    "SGATE": Op(lambda p: ([[("IN", "row", p["K"]), ("IN2", "row", p["K"]), ("OUT", "out", p["K"])], [("IN", "add", p["K"]), ("IN2", "row", p["K"]), ("OUT", "is", "IN")]][p["o"]],
                           dict(M=p["K"])), K=KS, o=(0, 1)),
    "GATED_NORM": Op(lambda p: ([("IN", "row", p["K"]), ("IN2", "row", p["K"]), ("OUT", "out", p["K"]), ("W", "vec", p["h"])],
                                dict(M=p["K"], GNA_EPS=EPS, GNA_HDIM=p["h"], GNA_FLAGS=p["f"])), only=lambda p: p["K"] % p["h"] == 0, K=KS, h=(16, 32, 64, 128, 256), f=(0, 1)),
    "GATE_ADD": Op(lambda p: ([("IN", "row", p["K"]), ("IN2", "row", p["K"]), ("OUT", "add", p["K"]), ("W", "small", p["K"])] + [("A3", "row", p["K"])] * p["r"], {}), K=KS, r=(0, 1)),
    "NORM_ADD": Op(lambda p: ([("IN", "row", p["K"]), ("OUT", "add", p["K"]), ("NRA_W", "vec", p["K"])] + [("NAA_SCALE", "vec", 1)] * p["s"], dict(NRA_EPS=EPS)), K=KS, s=(0, 1)),
    "NORM_MUL": Op(lambda p: ([("IN", "row", p["K"]), ("OUT", "out", p["K"])] + [("NRA_W", "vec", p["K"])] * p["w"], dict(NRA_EPS=EPS, NMA_C=1.7)), K=KS, w=(0, 1)),
    "HC_PRE": Op(lambda p: ([("IN", "last" if p["f"] else "row", 4 * p["K"]), ("OUT", "one" if p["f"] else "out", 4 * p["K"]), ("W", "vec", 4 * p["K"])],
                            dict(M=4 * p["K"], HCA_HC=4, HCA_EPS=EPS, HCA_FLAGS=p["f"])), K=KS, f=(0, 1)),
    "HC_ACT": Op(lambda p: ([("IN", "row", p["K"]), ("OUT", "out", p["K"])], dict(HCA_HC=4, M=p["K"])), K=KS),
    "HC_MIX": Op(lambda p: ([("IN", "row", 4 * p["K"]), ("IN2", "row", 4 * p["K"]), ("OUT", "out", p["K"])], dict(HCA_HC=4)), K=KS),
    "HC_ADD": Op(lambda p: ([("IN", "row", p["K"])] + ([("OUT", "out", 4 * p["K"])] if p["f"] else [("IN2", "row", 4), ("OUT", "add", 4 * p["K"])]),
                            dict(HCA_HC=4, HCA_FLAGS=p["f"])), K=KS, f=(0, 1)),
    "HC_CAT": Op(lambda p: ([("IN", "row", p["K"]), ("IN2", "row", 4 * p["K"]), ("OUT", "out", 8 * p["K"])], dict(HCA_HC=4)), K=KS),
    "PLE_IN": Op(lambda p: ([("IN", "row", p["K"]), ("IN2", "row", p["K"]), ("OUT", "out", p["K"]), ("PIA_W", "vec", p["n"])],
                            dict(PIA_EPS=EPS, PIA_C=1.3, PIA_C2=0.7, PIA_N=p["n"])), only=lambda p: p["K"] % p["n"] == 0, K=KS, n=(32, 64, 128, 256)),
    "PLE_GATE": Op(lambda p: ([("IN", "row", p["K"]), ("IN2", "row", p["K"]), ("OUT", "out", p["K"])], dict(M=p["K"], PGA_LDX=p["K"])), K=KS),
    # n: 1 up's rows behind gate's
    "FFN_GLU": Op(lambda p: ([("IN", "row", p["K"]), ("OUT", "out", p["M"]), ("A3", "room", 2 * p["M"])] +
                             ([("W+W1", "mat", p["M"])] if p["n"] else [("W", "mat", p["M"]), ("W1", "mat", p["M"])]), {}), K=KS, M=MS, n=(0, 1)),
}
OPS_OF["QUANT"] = Op(lambda p: ([("IN", "row", p["K"])], {}), K=KS)
# u: the row's last values are no token's (UNUSED ids): the largest of all isn't a choice there
OPS_OF["ARGMAX"] = Op(lambda p: ([("IN", "last", (p["K"] - 7 * p["u"], p["K"]))], dict(M=p["K"] - 7 * p["u"])), only=lambda p: p["B"] == 1, K=KS, u=(0, 1))
OPS_OF["MOE_ROUTE"] = Op(lambda p: ([("IN", "row", p["K"]), ("W", "mix" if p["u"] == p["M"] else "any", p["M"]), ("OUT", "out", 2 * p["u"])] + [("MOA_BIAS", "loose", p["M"])] * p["b"],
                                    dict(MOA_USED=p["u"], MOA_FLAGS=p["f"], MOA_SCALE=1.5)), only=lambda p: p["u"] <= p["M"], K=KS, M=(8, 16, 24, 32, 64, 128, 256), u=(2, 4, 8, 32),
                         b=(0, 1), f=(0, 1, 3, 11))
NMIX = dict(NRA_EPS=EPS, NXA_C=1.3)
OPS_OF["NORM_MIX"] = Op(lambda p: ([("IN", "row", p["K"])] + [("IN2", "row", p["K"]), ("NXA_W2", "vec", p["K"]), ("NXA_WF", "vec", p["K"])] * p["y"] +
                                   [("A3", "add", p["K"]), ("NXA_W1", "vec", p["K"]), ("NXA_S", "vec", 1), ("OUT", "out", p["K"]), ("NRA_W", "vec", p["K"])] +
                                   [("A4", "out", p["K"]), ("NXA_WR", "vec", p["K"]), ("A5", "out", p["K"]), ("NXA_WE", "vec", p["K"])] * p["m"], NMIX), K=KS + (2816, 3840, 5376), y=(0, 1), m=(0, 1))
TWO = {                                                         # rows that take two calls at once
    ("NORM_MIX", "NORM"): Op(lambda p: ([("IN", "row", p["K"])] + [("IN2", "row", p["K"]), ("NXA_W2", "vec", p["K"]), ("NXA_WF", "vec", p["K"])] * p["y"] +
                                        [("A3", "add", p["K"]), ("NXA_W1", "vec", p["K"]), ("NXA_S", "vec", 1), ("2IN", "is", "A3"), ("2OUT", "out", p["K"]), ("2NRA_W", "vec", p["K"])],
                                        dict(NMIX, **{"2NRA_EPS": EPS})), K=KS + (2816, 3840, 5376), y=(0, 1)),
    ("MATMUL", "SWIGLU"): Op(lambda p: ([("IN", "row", p["K"]), ("W", "mat", 2 * p["M"]), ("OUT", "raw", 2 * p["M"]), ("2IN", "is", "OUT"), ("2OUT", "is", "OUT"), ("2IN2", "in", ("OUT", p["M"]))],
                                        {"M": 2 * p["M"], "LDY": 2 * p["M"], "2M": p["M"], "2K": p["M"], "2LDY": 2 * p["M"]}), K=KS, M=MS),
    ("MATMUL", "MATMUL"): Op(lambda p: ([("IN", "row", p["K"]), ("W+2W", "mat", p["M"]), ("OUT", "room" if p["s"] else "out", p["M"]), ("2OUT", "room" if p["s"] else "out", p["M"]), ("2IN", "is", "IN")] +
                                         [("A3", "raw", 2 * p["M"])] * p["s"],
                                        {}), K=KS, M=MS, s=(0, 1)),
    ("FFN_GLU", "MATMUL"): Op(lambda p: ([("IN", "row", p["K"]), ("OUT", "room", p["M"]), ("A3", "raw", 2 * p["M"]), ("W+W1", "mat", p["M"]), ("2IN", "is", "OUT"), ("2W", "mat", (p["K"], p["M"])),
                                          ("2OUT", "out", p["K"])], {"2K": p["M"], "2M": p["K"]}), K=KS, M=MS),
}
TWO["MATMUL", "GEGLU"] = TWO["MATMUL", "SWIGLU"]


def attn(p, rope, att):
    """ROPE_KV and ATTENTION of the dense families' form: a row q | k | v, the caches"""
    nh, nkv, hd, fl = p["n"], p["n"] // p["g"], p["K"], p["f"]
    kv = p["v"]
    mode = "rw" if rope and att else "w" if rope else "r"
    width = (nh + 2 * nkv) * hd
    if AMD:                                                     # (its RoPE writes the q rows one after the other)
        ops = [("IN", "row", width), ("OUT", "out", nh * hd)] if rope else [("IN", "row", nh * hd)]
    else:
        ops = [("IN", "past", width) if rope and att else ("IN", "row", (nh * hd, width)) if att else ("IN", "add", width)]
    ops += [("ATA_KCACHE", "cache", (nkv, hd, kv, mode)), ("ATA_VCACHE", "cache", (nkv, hd, kv, mode))]
    f = dict(ATA_NH=nh, ATA_NKV=nkv, ATA_HDIM=hd, ATA_KVSTRIDE=CTX * hd * kv, ATA_SCALE=hd ** -0.5, ATA_EPS=EPS, ATA_FLAGS=fl, ATA_MAXSEQ=CTX, ATA_WINDOW=0, ATA_ROT=p["r"])
    if rope:
        ops += [("ATA_COS", "table", ((p["r"] or hd) // 2, hd // 2, START)), ("ATA_SIN", "table", ((p["r"] or hd) // 2, hd // 2, START))]
        what = "vec" if fl & D["ATF_QKNORM"] else "loose"       # (the programs name some memory there in any case)
        ops += [("ATA_QNORM", what, hd), ("ATA_KNORM", what, hd)]
        if fl & D["ATF_BIAS"]:
            if p["s"]:                                          # (one after the other, as the engine lays them)
                ops += [("ATA_BIAS", "vec", (nh + 2 * nkv) * hd), ("ATA_BIAS+8", "at", ("ATA_BIAS", 4 * nh * hd)), ("ATA_BIAS+16", "at", ("ATA_BIAS", 4 * (nh + nkv) * hd))]
            else:
                ops += [("ATA_BIAS", "vec", nh * hd), ("ATA_BIAS+8", "vec", nkv * hd), ("ATA_BIAS+16", "vec", nkv * hd)]
    if rope and att:
        ops += [("2IN", "is", "IN"), ("2OUT", "out", nh * hd), ("OUT", "is", "IN")]
        f.update({"2" + k: v for k, v in f.items()}, **{"2K": nh * hd, "2M": nh * hd})
        ops += [("2" + a[0], "same", a[0]) for a in ops if a[0].startswith("ATA_")]
    elif rope:
        ops += [("OUT", "is", "IN")] * (not AMD)
    else:
        ops += [("OUT", "out", nh * hd)]
        f["K"] = nh * hd
    return ops, f


def gated(p, rope):
    """Qwen3.5's: q and its gate beside each other a head, k and v apart; the attention's result times the gate"""
    nh, nkv, hd = p["n"], p["n"] // p["g"], p["K"]
    kv = p["v"]
    f = dict(ATA_NH=nh, ATA_NKV=nkv, ATA_HDIM=hd, ATA_KVSTRIDE=CTX * hd * kv, ATA_EPS=EPS, ATA_FLAGS=p["f"], ATA_MAXSEQ=CTX, ATA_ROT=p["r"], K=0)
    how = (nkv, hd, kv, "w" if rope else "r", kv == 2)          # (fast mode's: the heads of a position beside each other)
    cache = [("ATA_KCACHE", "cache", how), ("ATA_VCACHE", "cache", how)]
    if rope:
        return ([("IN", "mixed", (hd - 1, 2 * nh * hd)), ("IN2", "row", nkv * hd), ("A3", "row", nkv * hd), ("OUT", "out", nh * hd)] + cache +
                [("ATA_COS", "table", (p["r"], p["r"], 0)), ("ATA_SIN", "same", "ATA_COS"), ("ATA_QNORM", "vec", hd), ("ATA_KNORM", "vec", hd)], f)
    return [("IN", "row", nh * hd), ("IN2", "mixed", (2 * nh * hd - 1, 2 * nh * hd)), ("A3", "room", nh * 4 * 32 * (hd + 8)), ("OUT", "out", nh * hd)] + cache, f


HEADS = dict(only=lambda p: p["n"] % p["g"] == 0 and p["r"] < p["K"] and (p["f"] & 4 or not p["s"]), K=(32, 64, 128, 256, 512), n=(1, 2, 4, 8, 16), g=(1, 2, 4, 8, 16), f=(2, 3, 6, 34, 35, 66, 67), r=(0, 32, 64, 96), s=(0, 1), v=(2, 4))
OPS_OF["ROPE_KV"] = Op(lambda p: attn(p, 1, 0), **HEADS)
OPS_OF["ATTENTION"] = Op(lambda p: attn(p, 0, 1), **HEADS)
GATED = dict(only=lambda p: p["n"] % p["g"] == 0 and p["r"] <= p["K"], K=(128, 256), n=(1, 2, 4, 8, 16), g=(1, 2, 4, 8), r=(64, 128, 256), v=(2, 4))
MORE = {"ROPE_KV": Op(lambda p: gated(p, 1), f=(27,), **GATED), "ATTENTION": Op(lambda p: gated(p, 0), f=(26,), **GATED)}       # (another form of a call)


def experts(p):
    """MOE_GLU in the forms that the programs have: w 0 Qwen's, 1 Gemma 4's, 2 gpt-oss's, 3 Nemotron's, 4 Inkling's"""
    K, M, E, u, w = p["K"], p["M"], p["e"], p["u"], p["w"]
    ops = [("IN", "row", K), ("IN2", "routes", (2 * u, E)), ("OUT", "add" if p["a"] else "out", K), ("A4", "room", u * K), ("W2", "down" if p["d"] else "expert", (E * K, M))]
    f = dict(MOA_USED=u, MOA_NEXP=E, MOA_ACT=(0, 2, 1, 3, 4)[w], MOA_FLAGS=4 if w in (1, 4) else 0, MOA_SUM=int(w == 1), ADD=p["a"], MOA_BETA=1.5, MOA_BETA2=1.2)
    ops += [("W", "expert", (2 * E * M if w in (1, 4) else E * M, K))]
    ops += [("W1", "expert", (E * M, K))] * (w in (0, 2)) + [("A3", "room", 2 * u * M), ("A5", "room", 2 * u + 4)] * (w == 0)
    ops += [("MOA_DS", "loose", E)] * (w == 1) + [("MOA_BG", "loose", E * M), ("MOA_BU", "loose", E * M), ("MOA_BD", "loose", E * K)] * (w == 2) + [("MOA_GS", "loose", E)] * (w == 4)
    return ops, f


OPS_OF["MOE_GLU"] = Op(experts, only=lambda p: p["u"] <= p["e"] and (not p["d"] or p["w"] == 0),     # d: ffn_down's experts in Q4_K, whatever the others are in
                        K=(64, 128, 256, 512, 768, 1024, 2048), M=(32, 64, 128, 192, 256, 512), e=(8, 16), u=(2, 4, 8), w=(0, 1, 2, 3, 4), a=(0, 1), d=(0, 1))
# a matrix that the GPU puts into another form at a model's load: W the copy, W1 the file's rows
WEIGHTS = Op(lambda p: ([("W1", "source", p["M"]), ("W", "copy", p["M"])], {}), only=lambda p: p["B"] == 1, K=KS, M=(1,) + MS)
TWO["ROPE_KV", "ATTENTION"] = Op(lambda p: attn(p, 1, 1), **HEADS)
SMALL = {"FFN_GLU": 0.001, "MOE_GLU": 0.0001, "GEGLU": 0.3, "SGATE": 0.3, "GATE_ADD": 0.3, "MOE_ROUTE": 0.02}             # (an input's size, where a function is flat for large ones)
OPS_OF["GEGLU"] = OPS_OF["SWIGLU"]
OPS_OF["SOFTCAP"] = OPS_OF["SCALE"]


def size_of(row, p):
    """how large an input's values are (Nemotron's experts square them: of the least ones nothing would be left)"""
    return 0.02 if OP.get(row["OP"]) == "MOE_GLU" and p.get("w") == 3 else SMALL.get(OP.get(row["OP"]), 1)


def put_call(rt, row, op, p, at):
    """the call of these sizes in the engine's memory; at(operand's number, its bytes) -> its address"""
    lay = row["LAYOUT"] if row["LAYOUT"] != D["LAY_ANY"] else D["LAY_PACK"]
    ops, fields = op.call(p)
    none = ("is", "in", "same", "at")
    ops = [x for x in ops if x[1] not in none] + [x for x in ops if x[1] in none]
    f = dict(OP=row["OP"], WT=row["WT"], WLAY=lay, K=p["K"], M=p.get("M", 0), LDY=0)
    g = dict(OP=row["FUSE"], WT=row["WT"] if row["FUSE"] == D["OP_MATMUL"] else D["WT_NONE"], WLAY=lay, K=p["K"], M=p.get("M", 0), LDY=0)

    def to(name, v):
        (g if name[0] == "2" else f)[name.lstrip("2")] = v
    acts, strides, vas = [0] * 12, {}, {}
    for i, (name, what, n) in enumerate(ops):
        if what == "is":                                        # (the very activation of another field)
            to(name, ACT[n])
        elif what == "same":                                    # (the very memory of another field)
            to(name, ("Q", vas[n]))
        elif what == "at":                                      # (a part of another field's memory)
            vas[name] = vas[n[0]] + n[1]
            to(name, ("Q", vas[name]))
        elif what == "in":                                      # (columns of another field's rows)
            to(name, ACT[name])
            acts[ACT[name]] = acts[ACT[n[0]]] + 4 * n[1]
        elif name in ACT:
            acts[ACT[name]] = at(i, ((n[0] if what == "routes" else n[1]) if isinstance(n, tuple) else n) * 4)
            to(name, ACT[name])
        elif what in ("source", "copy"):
            ws = width_of(rt, row["WT"], D["LAY_PACK"] if row["FAM"] == D["FAM_QWEN3"] else D["LAY_GGUF"], p["K"]) if what == "source" else width_of(rt, row["WT"], lay, p["K"])
            if ws is None:
                return None
            strides[i] = n, ws
            to(name, ("Q", at(i, n * ws)))
            to("WSTRIDE" if what == "source" else "LDY", ws)
        elif what in ("mat", "mix", "any", "expert", "down"):
            n, cols = n if isinstance(n, tuple) else (n, p["K"])
            wt = D["WT_Q4_K"] if what == "down" else row["WT"]
            ws = width_of(rt, wt, lay, cols)
            if ws is None:
                return None
            strides[i] = n, ws
            first, _, second = name.partition("+")
            va = at(i, (2 if second else 1) * n * ws)
            to(first, ("Q", va))
            if first in ("W", "2W"):
                to(first + "STRIDE", ws)
            else:
                to("WT" + first[1:], wt), to("M" + first[1:], n)
            if second == "2W":                                  # (two of one size, the second behind the first)
                g.update(W=("Q", va + n * ws), WSTRIDE=ws)
            elif second:
                f.update(W1=("Q", va + n * ws), WT1=row["WT"], M1=n)
        elif name:
            if what == "cache":
                n = n[0] * CTX * n[1] * n[2] // 4
            elif what == "table":
                n = CTX * n[1]
            vas[name] = at(i, n * 4)
            to(name, ("Q", vas[name]))
    for k, v in fields.items():
        to(k, ("f", v) if isinstance(v, float) else v)
    ok = lambda k: "OPA_" + k in D or re.match("A[4-7]$", k) or k.partition("+")[0] in D  # noqa: E731
    rt.call(**{k: v for k, v in f.items() if ok(k)})
    rt.call(rt.opa2, **{k: v for k, v in g.items() if ok(k)})
    rt.e.put(rt.ctx + D["OC_DIM"], "I", p["K"])
    rt.e.put(rt.ctx + D["OC_START"], "I", START)
    rt.e.put(rt.ctx + D["OC_INV_DIM"], "f", 1.0 / p["K"])
    rt.e.put(rt.ctx + D["OC_INV_HDIM"], "f", 1.0 / p["K"])
    return ops, acts, strides


def forms(row):
    """the forms that the row writes, the least first (a pair: its second call)"""
    f = row["OUT_FMT"] >> 8 if row["FUSE"] and row["OUT_FMT"] >> 8 else row["OUT_FMT"] & 0xff
    return [1 << i for i in range(8) if f >> i & 1] or [0]


def shapes_of(rt, row, op):
    """what the row's condition takes, the least first"""
    for file in FILES:
        out = []
        rt.file(*file)
        for p in op.all([b for b in BS if row["BCLASS"] & (1 if b == 1 else 2)]):
            if put_call(rt, row, op, p, lambda i, n: (i + 1) << 40):
                for fmt in forms(row):
                    mode = rt.reaches(row, p["B"], 0 if row["FUSE"] else fmt, p.get("v", 0))
                    if mode:
                        out.append(dict(p, mode=mode, fmt=fmt))
                        break
        if out:
            return out
    return []


def pick(op, shapes):
    """of what a condition takes: the least width with each number of tokens, the next widths and the largest, the least and the next M;
    each of these for each of the call's variants (small letters)"""
    groups = []
    small = [k for k in op.axes if k.islower()]
    vs = sorted({tuple(p[k] for k in small) for p in shapes})
    if len(vs) > 10:                                            # (heads: the least, the greatest and some between them)
        vs = [vs[i * (len(vs) - 1) // 9] for i in range(10)]
    for v in vs:
        out = []
        groups.append(out)
        of = [p for p in shapes if tuple(p[k] for k in small) == v]
        ks = sorted({p["K"] for p in of})
        for i, K in enumerate(ks[:3] + ks[3:][-1:]):
            for j, M in enumerate(sorted({p.get("M", 0) for p in of if p["K"] == K})[:2]):
                here = [p for p in of if (p["K"], p.get("M", 0)) == (K, M)]
                out += here if i == j == 0 else here[:1] + here[1:][len(here) // 2:len(here) // 2 + 1]
    groups = [g[:1] + g[1:][-1:] + g[1:-1] for g in groups]     # (first the least and the greatest of each variant)
    return [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]


class Done:
    """a call after its launches: the regions and what is in them"""


def run(rt, row, op, p, junk, change=None, seed=None):
    """the launches of one call on the emulator"""
    B, rng, noise = p["B"], np.random.default_rng(zlib.crc32(repr(sorted((seed or p).items())).encode())), np.random.default_rng(junk)
    mem, d = rt.new(), Done()
    d.at = {}
    kinds = [x[1:] for x in op.call(p)[0] if x[1] not in ("is", "in", "same", "at")]

    def at(i, n):
        what, size = kinds[i]
        if what in ("row", "past", "last"):
            data = f32(rng, B, n // 4) * np.float32(size_of(row, p))
            # (of what is below 0 nothing is left, and a random matrix's rows are all of one sign)
            data = (np.abs(data) if row["OP"] == D["OP_RELU2"] or OP.get(row["OP"]) == "MOE_GLU" and p["w"] == 3 else data).tobytes()
        elif what == "mixed":
            data = f32(rng, B, n // 4).tobytes()
        elif what == "routes":                                  # (each expert has a token)
            u, E = size[0] // 2, size[1]
            d.routes = np.array([[(b * u + j) % E for j in rng.permutation(u)] for b in range(B)], np.uint32)
            data = np.concatenate([d.routes, (np.abs(f32(rng, B, u)) + np.float32(0.1)).view(np.uint32)], 1).tobytes()
        elif what == "copy":
            data = np.full(n // 4 + 1, EMPTY, np.float32).tobytes()[:n]
        elif what == "add":
            data = f32(rng, B, n // 4).tobytes()
        elif what in ("out", "one", "part"):
            data = np.full((1 if what == "one" else B) * n // 4, EMPTY, np.float32).tobytes()
        elif what == "room":
            data = finite(noise, CHUNK * n)
        elif what == "raw":
            data = finite(noise, CHUNK * n)
        elif what in ("mat", "mix", "any", "expert", "down", "source"):
            data = f32(rng, n // 4).tobytes() if WT.get(row["WT"]) == "F32" else (scaled if WT.get(row["WT"]) == "MXFP4" else finite)(rng, n)
        elif what == "table":
            data = np.cos(rng.standard_normal(n // 4)).astype(np.float32).tobytes()
        elif what == "cache":                                   # (what no token wrote yet is junk)
            v = f32(rng, size[0], CTX, size[1])
            v = v.astype(np.float16) if size[2] == 2 else v
            v[:, START + (0 if "w" in size[3] else B):] = np.frombuffer(finite(noise, v[:, 0].nbytes * CTX), v.dtype).reshape(v.shape)[:, START + (0 if "w" in size[3] else B):]
            data = (v.transpose(1, 0, 2) if size[4:] == (True,) else v).tobytes()
        else:
            data = (f32(rng, n // 4) * np.float32(0.02 if what == "small" else 1)).tobytes()
        d.at[i] = mem.add("operand %d (%s)" % (i, what), data)
        return d.at[i]
    d.ops, acts, d.mats = put_call(rt, row, op, p, at)
    d.mem = mem
    d.norm = mem.add("a norm's weights", f32(rng, p["K"]).tobytes())
    d.ids = mem.add("the tokens", (np.arange(CHUNK, dtype=np.uint32) * 7 % TOKENS).tobytes())
    rt.e.put(rt.ctx + D["OC_IDS"], "Q", d.ids)
    state = np.zeros(1024, np.uint32)
    d.state = mem.add("the state block", state.tobytes())
    rt.e.put(rt.ctx + D["OC_STATE"], "Q", d.state)
    own = rt.graph + 2048                                       # (the engine fills it in its own memory: it is copied to where the kernels read it)
    rt.e.put(own, "256s", bytes(256))
    fam = rt.e.get(rt.ctx + D["OC_FAM"], "I")
    rt.e.call("pack_state", own, 7, START, B, fam)
    if fam != D.get("FAM_QWEN35", 3):
        rt.e.call("pack_state", own + D["HEAD_STATE"], 7, START + B - 1, 1, fam)
    mem.poke(d.state, rt.e.bytes(own, 256))
    if change:
        change(d)
    d.rooms, d.before = [], {i: mem.peek(d.at[i], mem.size(d.at[i])) for i, x in enumerate(d.ops) if x[1] == "cache"}
    for k in rt.places:
        n = CHUNK * max(p["K"], 256) * (32 if k == "xm_gr" else 8) + 65536
        rt.e.put(k, "Q", mem.add("the scratch " + k, finite(noise, n)))
    for k in ROOMS:                                             # (the runtime's own scratch: nobody reads what nobody wrote there)
        n = max(CHUNK * max(p["K"], 256) * 4 + 65536, D["KQ_FX_BYTES"] if k in ("OC_FX", "OC_KQ_FX") else 0)
        d.rooms.append((mem.add("the scratch " + k[3:], finite(noise, n)), n))
        rt.e.put(rt.ctx + D[k], "Q", d.rooms[-1][0])
    if "hl_join" in rt.e.sym:                                   # (where the halves of a long text's attention meet: nobody has arrived)
        rt.e.put("hl_join", "Q", mem.add("the join of long texts", bytes(1 << 22)))
    if "r8_alt" in rt.e.sym:                                    # (Blackwell's second set of 8-bit rows: an FFN's product goes from one into the other)
        for i in range(3):
            n = CHUNK * max(p["K"], 256) * 4 + 65536
            d.rooms.append((mem.add("the second set of 8-bit rows", finite(noise, n)), n))
            rt.e.put(rt.e.sym["r8_alt"] + 8 * i, "Q", d.rooms[-1][0])
    for k, v in (("OC_MAX_CHUNK", CHUNK), ("OC_CHUNK", B), ("OC_START", START)):
        rt.e.put(rt.ctx + D[k], "I", v)
    if "moe_own" in rt.e.sym:                                   # (nobody's routes are in the scratch)
        rt.e.put("moe_own", "I", 0xffffffff)
    d.fmt = p["fmt"]
    rt.e.put("ops_mode", "I", p["mode"])
    d.names = []
    launches = rt.launches(row, B, acts, d.norm)
    if not AMD:                                                 # (a kernel may read a table that stands in its own launch's constants)
        mem.map("the launches' constants", *rt.slots)
    for q, consts in launches:
        name, grid = rt.named(q), rt.grid(q)
        d.names.append("%s %dx%dx%d" % ((name,) + tuple(grid)))
        if not all(grid):
            raise Out("%s with an empty grid %s" % (name, grid))
        try:
            rt.run(q, consts, mem)
        except Out as err:
            raise Out("%s %s" % (name, err)) from None
        except RuntimeError as err:
            c = err
            while c is not None and not isinstance(c, Out):
                c = c.__cause__ or c.__context__
            if c is None:
                raise
            raise Out("%s %s" % (name, c)) from None
    ys, d.empty = [], None
    for i, (name, what, n) in enumerate(d.ops):
        if what in ("out", "one", "add", "part"):
            rows = 1 if what == "one" else B
            n, step = n if what == "part" else (n, n)
            y = np.frombuffer(mem.peek(d.at[i], rows * step * 4), np.uint32).reshape(rows, step)
            if (y[:, n:] != EMPTY.view(np.uint32)).any():
                raise Out("the result's rows of %d values are written past their end" % n)
            y = y[:, :n]
            ys.append(y)
            if what != "add" and (y == EMPTY.view(np.uint32)).any():
                d.empty = (name,) + tuple(np.argwhere(y == EMPTY.view(np.uint32))[0])
        elif what == "copy":                                    # (a row a row)
            ys.append(np.frombuffer(mem.peek(d.at[i], n * d.mats[i][1]), np.uint8).reshape(n, -1).astype(np.uint32))
        elif what == "cache" and "w" in n[3]:                   # (a row a position; no other position is written)
            old, new = (np.frombuffer(x, np.uint8).reshape(CTX, n[0], -1).transpose(1, 0, 2) if n[4:] == (True,) else np.frombuffer(x, np.uint8).reshape(n[0], CTX, -1) for x in (d.before[i], mem.peek(d.at[i], len(d.before[i]))))
            off = (old != new).any((0, 2))
            if off[:START].any() or off[START + B:].any():
                raise Out("the cache's row %d is written, not only %d to %d" % (np.argwhere(off)[0][0], START, START + B - 1))
            ys.append(new[:, START:START + B].transpose(1, 0, 2).reshape(B, -1).astype(np.uint32))
    raw = [(d.at[i], CHUNK * n * 4) for i, (_, what, n) in enumerate(d.ops) if what == "raw"]
    # (and what is in no other form: another result of the call, a pair's two results if not in one)
    more = [(d.at[i], mem.size(d.at[i])) for i, (name, what, _) in enumerate(d.ops) if what == "out" and name[0] == "A" or what == "room" and name.endswith("OUT") and d.fmt == D["FMT_F32"]]
    if not any(x[1] == "copy" for x in d.ops) and (d.fmt != D["FMT_F32"] or raw and len(ys) == 0 or not ys):  # (another form, in the runtime's scratch or the pair's own)
        d.y, d.how = np.frombuffer(b"".join(mem.peek(*r) for r in d.rooms + raw + more + [(d.state, 256)]), np.uint8).reshape(1, -1), "form"
    else:
        d.y, d.how = np.concatenate(ys, 1), "one" if len(ys[0]) < B else "copy" if any(x[1] == "copy" for x in d.ops) else "out"
        d.floats = not any(x[1] in ("cache", "copy") for x in d.ops) and OP.get(row["OP"]) != "MOE_ROUTE"
    return d


def bump(va, n, by=0x05):
    """a change of n bytes at va that keeps them small finite numbers"""
    def change(d):
        b = np.frombuffer(d.mem.peek(va(d), n(d)), np.uint8).copy()
        d.mem.poke(va(d), (b ^ by if by else b * 0 + 0x3f).tobytes())        # (0: numbers larger than any there)
    return change


def moved_bytes(rt, row, op, p, y, va, n):
    """moved, for bytes: a small change of a code may round away"""
    for by in (0x05, 0x93, 0, 0x30, 0x4a, 0x6c):
        off = run(rt, row, op, p, 1, bump(va, lambda d: n, by)).y != y
        if off.any():
            break
    return off


def bump_f32(i, at, size=1, to=None):
    """another value of operand i, whose values are of this size"""
    def change(d):
        if to is not None:
            return d.mem.poke(d.at[i] + at, np.float32(to * size).tobytes())
        v = np.frombuffer(d.mem.peek(d.at[i] + at, 4), np.float32)[0]
        d.mem.poke(d.at[i] + at, np.float32(3 * v + np.sign(v) * 2 * size).tobytes())
    return change


def moved(rt, row, op, p, y, i, at):
    """where the result changes with a value of operand i: what is flat, or rounds away, for one other value isn't for all"""
    for to in (None, 25, -25, 0.5):
        off = run(rt, row, op, p, 1, bump_f32(i, at, size_of(row, p), to)).y != y
        if off.any():
            break
    return off


def check(rt, row, op, p):
    """what is wrong with one shape: ([text], the launches)"""
    bad, B = [], p["B"]
    d = run(rt, row, op, p, 1)
    y = d.y
    if d.how != "form":
        if d.empty:
            bad.append("written: value %d of row %d of %s isn't" % (d.empty[2], d.empty[1], d.empty[0]))
        if d.floats and not np.isfinite(y.view(np.float32)).all():
            bad.append("the result isn't finite")
        z = run(rt, row, op, p, 2).y
        if (z != y).any():
            r, c = np.argwhere(z != y)[0]
            bad.append("reads what nobody wrote: value %d of row %d goes by the scratch's junk" % (c, r))
    for flag in ("ATF_VNORM", "ATF_PAIRS", "ATF_QKNORM") if OP.get(row["OP"]) == "ROPE_KV" else ():
        if p["f"] & D[flag] and d.how != "form":                # (a kernel that doesn't know a flag must not get the call)
            other = dict(p, f=p["f"] & ~D[flag])
            if put_call(rt, row, op, other, lambda i, n: (i + 1) << 40) and rt.takes(row, B):
                z = run(rt, row, op, other, 1, seed=p).y
                if z.shape == y.shape and (z == y).all():
                    bad.append("whole: %s changes nothing" % flag)
    for i, (name, what, n) in enumerate(d.ops):
        n, step = n if isinstance(n, tuple) and what in ("row", "past", "last") else (n, n)     # (the columns that count, and all)
        if what in ("row", "last", "past", "add"):
            for r in sorted({0, B - 1, B // 2}):
                for c, k in (("first", 0), ("last", n - 1))[:1 if n == 1 else 2]:
                    off = moved(rt, row, op, p, y, i, (r * step + k) * 4).any(1)
                    text = "the %s value of %s's row %d" % (c, name, r)
                    if d.how == "form":
                        if not off[0] and (what != "last" or r == B - 1):       # (whether a kernel makes the other rows' form too is its own affair)
                            bad.append("whole: %s changes nothing" % text)
                        continue
                    if what == "last":
                        if off[0] != (r == B - 1):
                            bad.append("%s: %s changes %s" % (("rows", text, "the result") if off[0] else ("whole", text, "nothing")))
                        continue
                    others = off[np.arange(B) != r] if what != "past" else off[:r]
                    if others.any():
                        bad.append("rows: %s changes row %d" % (text, np.argwhere(off & (np.arange(B) != r))[0][0]))
                    if not off[r]:
                        bad.append("whole: %s changes nothing" % text)
            for k in sorted({n, step - 1}) if what == "last" and n < step else ():
                if moved(rt, row, op, p, y, i, ((B - 1) * step + k) * 4).any():
                    bad.append("rows: value %d of %s changes the result, which goes by the first %d" % (k, name, n))
            if row["OP"] == D["OP_ARGMAX"]:                     # (of two largest values the first counts, wherever the threads and groups are cut; the state block has the answer)
                two = lambda *ks: run(rt, row, op, p, 1, lambda d: [d.mem.poke(d.at[i] + 4 * k, np.float32(50).tobytes()) for k in ks]).y[:, -256:]  # noqa: E731
                for a, b in sorted({(0, 1), (0, n - 1), (n - 2, n - 1), (n // 2 - 1, n // 2), (3, n - 5)} | {(1, 1 + k) for k in (8, 32, 64, 256, 512, 2048) if 1 + k < n}):
                    if (two(a, b) != two(a)).any() or (two(b) == two(a)).all():
                        bad.append("of two largest values, %d and %d, the first isn't chosen" % (a, b))
        elif what == "mixed":
            for r in sorted({0, B - 1}):
                off = moved(rt, row, op, p, y, i, (r * n[1] + n[0]) * 4).any(1)
                if d.how != "form" and (off.sum() != 1 or not off[r]):
                    bad.append("rows: value %d of %s's row %d changes rows %s" % (n[0], name, r, np.argwhere(off).ravel().tolist()[:4]))
        elif what == "source":
            ws = d.mats[i][1]
            for r in sorted({0, n - 1}):
                for c, k in (("first", 0), ("last", rt.e.call("row_bytes", row["WT"], p["K"]) - 4)):
                    off = moved_bytes(rt, row, op, p, y, lambda d: d.at[i] + r * ws + k, 4).any(1)
                    if off.sum() != 1 or not off[r]:
                        bad.append("%s: the %s bytes of the file's row %d changes the copy's rows %s" % ("rows" if off.any() else "whole", c, r, np.argwhere(off).ravel().tolist()[:4]))
        elif what in ("expert", "down") and d.how != "form":
            rows, ws = d.mats[i]
            E = p["e"]
            each = rows // E
            for r in sorted({0, each - 1}):
                e = d.routes[0, 0]
                off = moved_bytes(rt, row, op, p, y, lambda d: d.at[i] + (e * each + r) * ws, ws).any(1)
                want = (d.routes == e).any(1)
                if (off & ~want).any() or not off[want].any():
                    bad.append("%s: row %d of %s's expert %d changes tokens %s, not %s" % ("rows" if off.any() else "whole", r, name, e, np.argwhere(off).ravel().tolist()[:4],
                                                                                         np.argwhere(want).ravel().tolist()[:4]))
        elif what == "table":                                   # (the first token goes by its own row, all of it)
            for c, k, want in (("last value of the first token's row", n[2] * n[1] + n[0] - 1, True), ("row behind it", (n[2] + 1) * n[1], False)):
                off = moved(rt, row, op, p, y, i, k * 4).any(1)
                if d.how != "form" and off[0] != want or want and not off.any():
                    bad.append("%s: the %s of %s changes %s" % ("rows" if off[0] else "whole", c, name, "it" if off[0] else "nothing"))
        elif what in ("vec", "small"):
            for c, k in (("first", 0), ("last", n - 1))[:1 if n == 1 else 2]:
                if not moved(rt, row, op, p, y, i, k * 4).any():
                    bad.append("whole: the %s value of %s changes nothing" % (c, name))
        elif what == "cache" and "r" in n[3]:
            for at in sorted({0, START - 1} | ({START + B - 1} if n[3] == "r" else set())):
                k = ((at * n[0] + n[0] - 1 if n[4:] == (True,) else (n[0] - 1) * CTX + at) * n[1] + n[1] - 1) * n[2]
                off = moved_bytes(rt, row, op, p, y, lambda d: d.at[i] + k + n[2] - 1, 1).any(1)
                if d.how == "form":
                    off = off[:1]
                elif off[:max(at - START, 0)].any():
                    bad.append("rows: the cache's position %d changes an earlier token's row" % at)
                if not off[-1]:
                    bad.append("whole: the last value of %s's position %d changes nothing" % (name, at))
        elif what in ("mat", "mix") and d.how != "form":
            n, ws = d.mats[i]
            for r in sorted({0, n - 1}) if row["OP"] != D["OP_EMBED"] else (7,):
                off = moved_bytes(rt, row, op, p, y, lambda d: d.at[i] + r * ws, ws)
                if not off.any():
                    bad.append("whole: %s's row %d changes nothing" % (name, r))
                elif what == "mat" and not row["FUSE"] and row["OP"] != D["OP_EMBED"] and off.any(0)[np.arange(n) != r].any():
                    bad.append("rows: %s's row %d changes column %d" % (name, r, np.argwhere(off.any(0) & (np.arange(n) != r))[0][0]))
        elif what == "ids" and B > 1:
            off = moved_bytes(rt, row, op, p, y, lambda d: d.ids + 4 * (B - 1), 1).any(1)
            if not off[-1] or off[:-1].any():
                bad.append("rows: the last token changes %s" % (np.argwhere(off).ravel().tolist() or "nothing"))
    return bad, d.names


def one_row(rt, i, a):
    """(what to say, how much is wrong)"""
    global START, CTX
    row, said = rt.row(i), []
    where = "%3d %-10s %-34s" % (i, OP.get(row["OP"], row["OP"]), row["name"])
    op = TWO.get((OP.get(row["OP"]), OP.get(row["FUSE"]))) if row["FUSE"] else OPS_OF.get(OP.get(row["OP"]))
    if row["OP"] == D["OP_QUANT"] and row["WT"] != WT_NONE:
        op = WEIGHTS
    if op is None:
        return ["--    %s not made here: no sizes for %s" % (where, "the pair with %s" % OP.get(row["FUSE"]) if row["FUSE"] else "its op")], 0
    rt.suit(row)
    rt.first = set()
    try:
        shapes = shapes_of(rt, row, op)
        if not shapes and not row["FUSE"] and OP.get(row["OP"]) in MORE:
            op = MORE[OP[row["OP"]]]
            shapes = shapes_of(rt, row, op)
        if not shapes and OP.get(row["OP"]) in ("ROPE_KV", "ATTENTION"):        # (rows for tokens far into a text; this process has this row alone)
            START, CTX = 520, 1024
            for o in [op] + [MORE[OP[row["OP"]]]] * (not row["FUSE"]):
                shapes = shapes or shapes_of(rt, row, o)
                op = o if shapes else op
    except Skip as err:
        return ["--    %s not made here: %s" % (where, err)], 0
    if not shapes and rt.first:
        return ["--    %s never gets a call of the sizes tried: %s before it" % (where, ", ".join(sorted(rt.first)[:4]))], 0
    if not shapes:
        return ["--    %s takes none of the sizes tried (%s, mode %#x, family %d, tokens %d)" % (where, rt.e.names.get(row["PRED"], "no condition"), row["MODE"], row["FAM"], row["BCLASS"])], 0
    todo, red = (shapes if a.all else pick(op, shapes))[:a.first or None], 0
    for p in todo:
        try:
            bad, names = check(rt, row, op, p)
        except Skip as err:
            return ["--    %s not made here: %s" % (where, err)], 0
        except Out as err:
            bad, names = ["outside: %s" % err], []
        except Exception:
            bad, names = [traceback.format_exc()[-1500:] if a.v else traceback.format_exc().strip().split("\n")[-1][:200]], []
        red += len(bad)
        if bad or a.v:
            said.append("%s  %s %s%s%s" % ("FAIL" if bad else "ok  ", where, " ".join("%s=%d" % x for x in p.items()), ": " if bad else "  ", "; ".join(bad[:4]) if bad else ", ".join(names)))
    said.append("%s  %s %d of %d sizes, K from %d" % ("RED " if red else "ok  ", where, len(todo), len(shapes), min(p["K"] for p in shapes)))
    return said, red


def main():
    inproc.settle()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tieops", type=os.path.abspath)
    ap.add_argument("model", type=os.path.abspath)
    ap.add_argument("--pack", default="sm86", choices=("sm86", "sm70", "sm120", "gfx11", "gfx10", "gfx12"),
                    help="TIEOPS is linked as ops or ops70, by link120.sh, or ops_gfx11.sh's tieops-null")
    ap.add_argument("--mode", default="exact")
    ap.add_argument("--only", default="", help="rows with this in the op's or the kernel's name")
    ap.add_argument("--rows", default="", help="FROM-TO,NUMBER ..")
    ap.add_argument("--shard", default="0/1", help="N/M: each Mth row, from the Nth on")
    ap.add_argument("--first", type=int, default=0, help="sizes a row at most")
    ap.add_argument("--all", action="store_true", help="every size that the condition takes")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    os.chdir(tempfile.mkdtemp())
    rt = Runtime(a.tieops, a.model, a.mode)
    print("the engine ended with %d; %d rows, mode %#x, family %d" % (rt.status, rt.n, rt.e.get("ops_mode", "I"), rt.e.get(rt.ctx + D["OC_FAM"], "I")), flush=True)
    todo = [i for i in range(rt.n) if not a.rows or any(int(r.split("-")[0]) <= i <= int(r.split("-")[-1]) for r in a.rows.split(","))]
    n, m = map(int, a.shard.split("/"))
    todo = [i for i in todo if i % m == n and a.only in rt.row(i)["name"] + " " + OP.get(rt.row(i)["OP"], "")]
    going, count = {}, dict(wrong=0, ok=0, red=0, unmade=0)
    while todo or going:                                        # (a process a row: what one leaves in the engine's memory, or its end, is its own)
        while todo and len(going) < a.jobs:
            i, f = todo.pop(0), tempfile.TemporaryFile("w+")
            pid = os.fork()
            if not pid:
                said, red = one_row(rt, i, a)
                f.write("%d\n%s\n" % (red, "\n".join(said)))
                f.flush()
                os._exit(0)
            going[pid] = i, f
        pid, status = os.wait()
        i, f = going.pop(pid)
        f.seek(0)
        red, _, said = f.read().partition("\n")
        if status or not red:
            red, said = "1", "FAIL  %3d %s: the engine's own code ended with %#x\n" % (i, rt.row(i)["name"], status)
        print(said, end="", flush=True)
        count["wrong"] += int(red)
        count["red" if int(red) else "unmade" if said.startswith("--") else "ok"] += 1
    print("test_rows: %(wrong)d wrong; %(ok)d rows right, %(red)d red, %(unmade)d not made" % count)
    return bool(count["wrong"])


if __name__ == "__main__":
    sys.exit(main())
