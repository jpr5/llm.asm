"""xemu.py -- run sm86 kernels written with the SASS macros on the CPU, with
IEEE-exact arithmetic and a scoreboard / latency audit.

Functional model: each warp keeps a PC per lane and runs the lanes at the
lowest PC together; BAR.SYNC waits for every live warp.  CTAs run a batch at a
time: warp i of every CTA in the batch is one wide warp here, and the batch
splits where its CTAs part ways (a branch, an exit or a guard that is on in
one and off in another), so every CTA has the audit it would have alone.  An
atomic runs the rest of its batch one CTA after another.  XEMU_BATCH: the most
CTAs in a batch (1: one at a time).
Arithmetic: FADD/FMUL in float32 (IEEE, round to nearest even, subnormals
kept), FFMA correctly rounded (one rounding), I2F/F2I/IDP4A/IMMA exact.
MUFU results are the correctly rounded value moved by a pseudo-random
0..2 ulp (the hardware's are approximations; an exact sequence must not
depend on them), with subnormal inputs flushed as the hardware's MUFU does.

Audit (Hazard raised at the first violation): every instruction issues
`stall` cycles after the one before; a fixed-latency result read sooner than
LAT cycles after its producer, a variable-latency result read or overwritten
before a wait on its write scoreboard, a variable-latency op without a write
scoreboard, a memory op's source register overwritten before its rd
scoreboard (XEMU_MEM_WINDOW: N cycles), a wait on a scoreboard set less than 2 cycles
before, and a predicate read too soon all fail.

XEMU_SCHED=sm120: with Blackwell's distances as well (00-engine/PORTING_SM120.md, 3.2): a
fixed-latency result is read by a tensor instruction 7 cycles after its producer or later, and
one of the float pipe by an integer or conversion instruction after 5.  For kernels
assembled with SM120's schedule in SM86's encoding (sm120()).
"""
import os
import re
import struct
import subprocess
import tempfile

import numpy as np

import cover
from sassdec import MacroTable, ctrl_fields

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DENSE = os.path.join(ROOT, "00-engine", "kernels", "sm86", "dense")
Q35 = os.path.join(ROOT, "00-engine", "kernels", "sm86", "qwen35-moe")
# with upstream qwen35-moe's forms (its and the multi-arch engine's kernels:
# sass_qwen35_ext.inc; the GGUF-block IMMA GEMMs' HMMA.1684.TF32 and IMMA.16816)
MACRO_FILES = [os.path.join(DENSE, "sass_sm86.inc"), os.path.join(DENSE, "q4k", "sass_q4k_ext.inc"),
               os.path.join(ROOT, "gpu", "bm", "kernels", "sm86", "exact_ext.inc"),
               os.path.join(ROOT, "gpu", "bm", "kernels", "sm86", "iq4.inc"),
               os.path.join(Q35, "sass_qwen35_ext.inc"), os.path.join(DENSE, "q4k", "kernels_kq_imma_sm86.inc")]
INC_DIRS = [DENSE + "/", os.path.join(DENSE, "q4k") + "/", os.path.join(ROOT, "gpu", "bm", "kernels", "sm86") + "/",
            os.path.join(ROOT, "gpu", "bm", "runtime", "ops") + "/"]
# XEMU_ARCH=sm70: Volta (GV100) code, decoded through the Volta macros
# (kernels/sm70/dense sass_sm70.inc, the kernel files' own one-instruction
# macros, the sm70 pack's exact ones): the same functional model and audit,
# with the Volta-only forms below (HMMA.884, F2F.F16.F32, SEL with an
# immediate); the load / store forms are the generic ones by size.
ARCH = os.environ.get("XEMU_ARCH", "sm86")
if ARCH == "sm70":
    V70 = os.path.join(ROOT, "00-engine", "kernels", "sm70", "dense")
    MACRO_FILES = [os.path.join(V70, f) for f in (
        "sass_sm70.inc", "kernels_sm70.asm", "kernels_prefill_sm70.asm", "q4k/kernels_q4k_sm70.asm",
        "q4k/kernels_q4k_dp4a_sm70.asm", "q4k/kernels_gqa_hmma_sm70.asm", "q4k/kernels_q4k_prefill_sm70.asm")] + [
        os.path.join(DENSE, "matvec_128.inc")]
    X70 = os.path.join(ROOT, "gpu", "bm", "kernels", "sm70", "exact_ext.inc")
    if os.path.exists(X70):
        MACRO_FILES.append(X70)
    INC_DIRS = [V70 + "/", DENSE + "/", os.path.join(ROOT, "gpu", "bm", "kernels", "sm70") + "/",
                os.path.join(ROOT, "gpu", "bm", "runtime", "ops") + "/"]

# XEMU_ARCH=sm90: an SM90 build's own bytes (Hopper: scripts/gpu/ops_sm90.sh), each word put back into the
# form that the tables here know (sm90.py)
if ARCH == "sm90":
    import sm90
    MACRO_FILES.append(os.path.join(HERE, "sm90.inc"))

PARAM_BASE = 0x160
WARP = 32
BATCH = int(os.environ.get("XEMU_BATCH", 64))
U32 = np.uint32
MASK32 = 0xFFFFFFFF
LAT = int(os.environ.get("XEMU_LAT", 4))                 # fixed-latency results: cycles before a dependent may issue (ALU, FMA)
LAT_SLOW = {"S_IMAD_WIDE_U32_I": 5, "S_IMAD_WIDE_U32_R": 5, "S_I2F_S32": 5, "S_IDP4A_S8": 5}
# sm86 runs INT32 at half rate (one of the two FP32 datapaths): a dependent of
# an integer-pipe result waits 6 cycles (upstream's stall for such chains);
# MOV too (an A10G read a pointer's high half 4 cycles after its MOV from
# c[0x0]: the old value); XEMU_INT_LAT overrides
INT_LAT = int(os.environ.get("XEMU_INT_LAT", 6))
INT_OPS = ("S_IMAD", "S_IADD3", "S_ISUB", "S_LOP3", "S_SHF", "S_SHL", "S_IMIN", "S_IMAX", "S_SEL_R", "S_PRMT",
           "S_I2F", "S_IDP4A", "S_POPC", "S_FLO", "S_F16_TO_F32", "S_F32_TO_F16", "S_MOV")
LAT_TC = 24             # IMMA / HMMA results
LAT_PRED_BR = 13        # predicate -> branch / exit / memory guard / barrier
LAT_PRED = 13           # predicate -> ALU guard or select (an A10G guarded an
                        # IADD3 with the old P2 6 cycles after FSETP wrote it)
# A memory op's source registers are read when its pipe serves it, which
# under load can be any time later (the exact quant's lane 0 overwrote its
# code store's address 21 cycles after the STG): an overwrite must wait on
# the op's rd (or wr) scoreboard, as ptxas has it.
# XEMU_MEM_WINDOW=N instead allows an overwrite N cycles after the op.
MEM_READ_WINDOW = int(os.environ.get("XEMU_MEM_WINDOW", 1 << 40))


SM120 = os.environ.get("XEMU_SCHED") == "sm120"
SM90 = os.environ.get("XEMU_ARCH") == "sm90"
LAT_F64_SM90 = 10           # what ptxas puts at the most between a DMUL, DADD or DFMA and what reads it (8 to another of them)
FLOAT = ("S_FFMA", "S_FMUL", "S_FADD", "S_FSUB", "S_HFMA2", "S_HADD2", "S_HMUL2")


class Hazard(Exception):
    pass


def sm120():
    """source lines after which SM86's macros have SM120's schedule: the barriers, waits and
    stalls that only an SM120 build has (sass_sm86.inc: RB120, WB120, PAD120, SASS_STALL)"""
    return """%undef RB120
%undef WB120
%undef PAD120
%undef SASS_STALL
%define RB120(bar)  (bar)
%define WB120(mask) (mask)
%define PAD120(st, n) ((st) + (n))
%define SASS_STALL(st, wr, rd) ((st) + ((((st) & 15) < 2) && ((((wr) & 7) != 7) || (((rd) & 7) != 7))) * (2 - ((st) & 15)))
%define RUB 0
"""


COLLECT = bool(os.environ.get("XEMU_COLLECT"))   # report every hazard instead of stopping at the first
HAZARDS = {}


def f32(u):
    return np.asarray(u, U32).view(np.float32)


def u32(f):
    return np.asarray(f, np.float32).view(U32)


def fma32(a, b, c):
    """Correctly rounded float32 fma of float32 arrays (one rounding): the
    product is exact in float64; the sum is made round-to-odd in float64 by
    the TwoSum error, then rounded once to float32 (53 >= 24 + 2)."""
    with np.errstate(all="ignore"):
        a64, b64, c64 = (np.asarray(x, np.float32).astype(np.float64) for x in (a, b, c))
        p = a64 * b64
        s = p + c64
        bp = s - c64
        e = (p - bp) + (c64 - (s - bp))
        fin = np.isfinite(s) & np.isfinite(p) & np.isfinite(c64)
        sb = s.view(np.uint64)
        need = fin & (e != 0) & ((sb & np.uint64(1)) == 0)
        toward = np.where(e > 0, np.inf, -np.inf)
        s2 = np.where(need, np.nextafter(s, toward), s)
        return s2.astype(np.float32)


class Memory:
    """Pages of 64 KB, each mapped by its first write, in chunks of 16 MB"""
    PAGE = 1 << 16
    CHUNK = 24
    bulk_read = True        # (a subclass whose read watches each access leaves it out: gather then calls read)

    def __init__(self):
        self.pages = {}
        self.chunks = {}
        self.top = 0x7F0000000000

    def alloc(self, nbytes, align=256):
        self.top = (self.top + align - 1) & ~(align - 1)
        va = self.top
        self.top += max(nbytes, 1) + 4096
        return va

    def _page(self, p):
        pg = self.pages.get(p)
        if pg is None:
            c, o = divmod(p * self.PAGE, 1 << self.CHUNK)
            ch = self.chunks.get(c)
            if ch is None:
                b = np.zeros(1 << self.CHUNK, np.uint8)
                ch = self.chunks[c] = {1: b, 2: b.view(np.uint16), 4: b.view(U32), "mem": memoryview(b),
                                       "map": np.zeros((1 << self.CHUNK) // self.PAGE, bool)}
            ch["map"][o // self.PAGE] = True
            pg = self.pages[p] = ch["mem"][o:o + self.PAGE]
        return pg

    def write(self, va, data):
        data = bytes(data)
        i = 0
        while i < len(data):
            p, o = divmod(va + i, self.PAGE)
            n = min(len(data) - i, self.PAGE - o)
            self._page(p)[o:o + n] = data[i:i + n]
            i += n

    def read(self, va, n):
        out = bytearray()
        while n:
            p, o = divmod(va, self.PAGE)
            k = min(n, self.PAGE - o)
            pg = self.pages.get(p)
            if pg is None:
                raise MemoryError("read of unmapped VA %#x" % va)
            out += pg[o:o + k]
            va += k
            n -= k
        return bytes(out)

    def _bulk(self, fn):
        """whether the class that has the last word on fn lets it be done in bulk"""
        for c in type(self).__mro__:
            if fn in c.__dict__:
                return c is Memory or c.__dict__.get("bulk_" + fn, False)

    def _parts(self, va):
        """(chunk, lanes, offsets) of an array of addresses"""
        c = va >> self.CHUNK
        off = va & ((1 << self.CHUNK) - 1)
        if (c == c[0]).all():
            return [(int(c[0]), slice(None), off)]
        return [(int(x), sel, off[sel]) for x in np.unique(c) for sel in [np.nonzero(c == x)[0]]]

    def gather(self, va, n):
        """n bytes (aligned) at each address: (n / 4, len(va)) words, or one row of 1- or 2-byte values"""
        u, k = min(n, 4), max(n // 4, 1)
        out = np.empty((k, len(va)), U32)
        if not self._bulk("read"):
            for i, x in enumerate(va):
                out[:, i] = np.frombuffer(self.read(int(x), n), "<u%d" % u)
            return out
        for c, sel, off in self._parts(va):
            ch = self.chunks.get(c)
            if ch is None or not ch["map"][off >> 16].all():
                for x in np.unique(va[sel] >> 16):          # the page's first use: read maps it or raises
                    if int(x) not in self.pages:
                        self.read(int(va[sel][va[sel] >> 16 == x][0]), n)
                ch = self.chunks[c]
            i = off >> (u >> 1)
            for j in range(k):
                out[j, sel] = ch[u][i + j]
        return out

    def scatter(self, va, n, val):
        """the reverse; of two lanes at one address the last one's value stays"""
        u, k = min(n, 4), max(n // 4, 1)
        if not self._bulk("write"):
            for i, x in enumerate(va):
                self.write(int(x), val[:, i].astype("<u%d" % u).tobytes())
            return
        for c, sel, off in self._parts(va):
            ch = self.chunks.get(c)
            if ch is None or not ch["map"][off >> 16].all():
                for x in np.unique(va[sel] >> 16):
                    self._page(int(x))
                ch = self.chunks[c]
            i = off >> (u >> 1)
            for j in range(k):
                ch[u][i + j] = val[j, sel]

    def put(self, arr):
        """Allocate and fill: -> VA."""
        b = np.ascontiguousarray(arr).tobytes()
        va = self.alloc(len(b))
        self.write(va, b)
        return va

    def zeros(self, nbytes, fill=0):
        va = self.alloc(nbytes)
        self.write(va, bytes([fill]) * nbytes)
        return va

    def get(self, va, dtype, count):
        dt = np.dtype(dtype)
        return np.frombuffer(self.read(va, dt.itemsize * count), dt).copy()


def assemble(src_text, defines=(), extra_inc=()):
    """NASM source (the kernel includes) -> (code bytes, {label: offset})."""
    with tempfile.TemporaryDirectory() as d:
        asm = os.path.join(d, "k.asm")
        mp = os.path.join(d, "k.map")
        with open(asm, "w") as f:
            f.write("bits 64\n")
            for name, val in defines:
                f.write("%%define %s %s\n" % (name, val))
            f.write('%include "sass_sm86.inc"\n%include "q4k/sass_q4k_ext.inc"\n')
            f.write("[map symbols %s]\n" % mp)
            f.write(src_text)
        cmd = ["nasm", "-f", "bin", "-o", os.path.join(d, "k.bin")]
        for i in list(INC_DIRS) + list(extra_inc):
            cmd.append("-I" + i)
        cmd.append(asm)
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError("nasm: " + p.stderr[:4000])
        code = open(os.path.join(d, "k.bin"), "rb").read()
        syms = {}
        for line in open(mp):
            m = re.match(r"\s*([0-9A-F]+)\s+([0-9A-F]+)\s+(\S+)\s*$", line)
            if m:
                syms[m[3]] = int(m[1], 16)
        return code, syms


class Kernels:
    def __init__(self, code, syms, macro_files=None):
        if ARCH == "sm90":
            code = sm90.image(code)
        self.table = MacroTable(macro_files or MACRO_FILES)
        self.code = {i.pc: i for i in self.table.decode_image(code)}
        self.syms = syms
        bad = [i for i in self.code.values() if i.name == "?"]
        self.unknown = {i.pc for i in bad}
        self.image, self.cover = code, cover.on(code)
        self.meta = {}

    def launch(self, name, grid, block, params, mem, shmem=0x400, regs=255, ctas=None, audit=True):
        gx, gy, gz = (tuple(grid) + (1, 1))[:3]
        bx = block if isinstance(block, int) else block[0]
        cbuf = bytearray(0x1000)
        cbuf[PARAM_BASE:PARAM_BASE + len(params)] = params
        entry = self.syms[name]
        order = ctas if ctas is not None else [(x, y, z) for z in range(gz) for y in range(gy) for x in range(gx)]
        stats = {"insns": 0, "cycles": 0}
        n = max(1, min(BATCH, 4096 // max(bx // WARP, 1)))
        for i in range(0, len(order), n):
            todo = [Cta(self, entry, order[i:i + n], bx, bytes(cbuf), mem, shmem, regs, audit)]
            while todo:
                c = todo.pop()
                parts = c.run()
                if parts:                   # its CTAs parted ways
                    todo.extend(reversed(parts))
                    continue
                stats["insns"] += c.steps * c.n
                stats["cycles"] = max(stats["cycles"], c.max_cycle())
        if self.cover:
            self.cover.said(entry)
        return stats


class Params:
    """A constant bank from 0x160: put(u64 / u32 / f32) at offsets."""

    def __init__(self):
        self.b = bytearray(0x400)

    def q(self, off, v):
        struct.pack_into("<Q", self.b, off - PARAM_BASE, v & ((1 << 64) - 1))
        return self

    def d(self, off, v):
        struct.pack_into("<I", self.b, off - PARAM_BASE, v & MASK32)
        return self

    def f(self, off, v):
        struct.pack_into("<f", self.b, off - PARAM_BASE, v)
        return self

    def bytes(self):
        return bytes(self.b)


class Warp:
    """Warp wid of n CTAs: lane 32 c + t is lane t of the c-th"""

    def __init__(self, wid, nthreads, regs, n=1):
        self.wid = wid
        lanes = WARP * n
        self.r = np.zeros((256, lanes), U32)
        self.p = np.zeros((8, lanes), bool)
        self.p[7] = True
        self.pc = np.zeros(lanes, np.int64)
        self.live = np.tile(np.arange(WARP) < nthreads, n)
        self.at_bar = np.zeros(lanes, bool)
        self.at = None          # the PC of every runnable lane, where they share one (pc is then out of date)
        # audit state
        self.cycle = 0
        self.ready = {}         # reg -> cycle its fixed-latency value is ready
        self.made = {}          # reg -> cycle it was made, by the float pipe? (XEMU_SCHED=sm120)
        self.pend = {}          # reg -> write scoreboard of its pending variable-latency value
        self.rdpend = {}        # reg -> (rd scoreboard or None, until cycle) of a memory op reading it
        self.pready = {}        # pred -> cycle ready
        self.sb_set = {}        # scoreboard -> cycle it was last set
        self.regs = regs

    def part(self, lanes, nregs):
        """the same warp of some of the CTAs"""
        w = Warp.__new__(Warp)
        w.wid, w.at, w.cycle, w.regs = self.wid, self.at, self.cycle, self.regs
        w.r = np.zeros((256, len(lanes)), U32)
        w.r[:nregs] = self.r[:nregs, lanes]
        w.p, w.pc, w.live, w.at_bar = self.p[:, lanes], self.pc[lanes], self.live[lanes], self.at_bar[lanes]
        for d in ("ready", "made", "pend", "rdpend", "pready", "sb_set"):
            setattr(w, d, dict(getattr(self, d)))
        return w


class Split(Exception):
    """a batch's CTAs part ways: the lanes of each part"""


VAR_PREFIX = ("S_S2R", "S_LDC_C0", "S_LDG", "S_LDS", "S_LDSM", "S_SHFL", "S_MUFU", "S_F2I", "S_ATOMG", "S_POPC",
              # binary64 (exact_ext.inc): treated as variable latency, a scoreboard each
              "S_DMUL", "S_DADD", "S_DFMA", "S_FRND_F64", "S_F2F_F32_F64", "S_F2F_F64_F32")
MEM_PREFIX = ("S_LDG", "S_STG", "S_LDS", "S_STS", "S_LDSM", "S_ATOMG", "S_SHFL")
BR_GUARD = ("S_BRA", "S_EXIT", "S_BAR_SYNC")


def _rz(r):
    return r == 255


# A CTA's registers, predicates and shared memory start as noise (a GPU's start as
# the slot's last CTA left them); XEMU_POISON=0: as zeros
POISON = os.environ.get("XEMU_POISON", "1") != "0"
POISON_RNG = np.random.default_rng(99)


def noise(n):
    """n words: random bits, one in eight an infinity or a NaN (0 times it is not 0)"""
    w = np.frombuffer(POISON_RNG.bytes(4 * n), np.uint32).copy()
    w[(w & 7) == 7] |= 0x7F800000
    return w


class Meta:
    """What step and the audit need of an instruction, worked out once"""

    def __init__(self, cta, ins):
        n = ins.name
        self.stall, self.yld, self.wr, self.rd, wait = ctrl_fields(ins.ctrl)
        self.wait = [s for s in range(6) if wait >> s & 1]
        dst, src, self.pd, self.ps = cta.regs_of(ins)
        self.dst, self.src = cta.expand(dst), cta.expand(src)
        self.bad = None
        if self.stall > 11 and self.yld:
            # ptxas never emits it: a no-yield stall above 11 (an A10G ran
            # such code wrong); CTRL_YLD / CTRL_WAIT_YLD for long stalls
            self.bad = "stall %d without yield" % self.stall
        else:
            # a 2- or 4-register operand (64/128-bit memory ops, IMMA/HMMA
            # fragments, LDSM) starts at a multiple of its size: an A10G stopped
            # the warp with "Misaligned Register" on an IMMA A at R174
            for r, k in dst + src:
                if r is not None and not _rz(r) and k > 1 and r % k:
                    self.bad = "R%d: a %d-register operand must start at a multiple of %d" % (r, k, k)
                    break
        self.var = n.startswith(VAR_PREFIX)
        f64 = SM90 and n.startswith(("S_DMUL", "S_DADD", "S_DFMA"))
        if f64:                                     # Hopper: a pipe of fixed length, no scoreboard
            self.var = False
            if self.wr != 7:
                self.bad = "a scoreboard on %s, which sets none on Hopper" % n
        self.lat = LAT_F64_SM90 if f64 else LAT_TC if "MMA" in n else INT_LAT if n.startswith(INT_OPS) else LAT_SLOW.get(n, LAT)
        self.mem = n.startswith(MEM_PREFIX) or "MMA" in n
        self.guard = LAT_PRED_BR if (n in BR_GUARD or n.startswith(MEM_PREFIX)) else LAT_PRED
        self.reads = [r for r in self.src if r not in self.dst]
        self.sbs = frozenset(x for x in (self.rd, self.wr if self.var else 7) if x != 7)
        self.window = 8 if "MMA" in n else MEM_READ_WINDOW
        self.kind = KIND.get(n, "")
        self.full = n.startswith(("S_IMMA", "S_HMMA", "S_LDSM"))
        self.one = n.startswith("S_ATOMG")          # CTA after CTA
        self.fn = None if self.kind else cta.fn_of(n)
        # SM120: how much later than LAT it reads a fixed-latency result of the float pipe, or of another
        self.later = (0, 0)
        if SM120 and "MMA" in n:
            self.later = (7 - LAT, 7 - LAT)
        elif SM120 and not self.var and not self.mem and not n.startswith(FLOAT + ("S_IMAD",)):
            self.later = (5 - LAT, 0)
        self.float = n.startswith(FLOAT)


KIND = {"S_NOP": "nop", "S_CCTL_IVALL": "nop", "S_MEMBAR_ALL_GPU": "nop", "S_ERRBAR": "nop", "S_CGAERRBAR": "nop",
        "S_EXIT": "exit", "S_BRA": "bra", "S_BAR_SYNC": "bar"}


class Cta:
    """A batch of CTAs (ctaids) that have run the same way so far"""

    def __init__(self, k, entry, ctaids, block, cbuf, mem, shmem, regs, audit):
        self.k, self.cbuf, self.mem = k, cbuf, mem
        self.block = block
        self.audit = audit
        self.ids = [tuple(c) for c in ctaids]
        self.n = len(self.ids)
        self.sms = {c: i for i, c in enumerate(self.ids)}       # those that run at once: a SM each
        self.shmem = shmem
        self.sm = np.zeros((self.n, (shmem + 15) & ~15), np.uint8)
        nw = (block + WARP - 1) // WARP
        self.warps = [Warp(w, min(WARP, block - w * WARP), regs, self.n) for w in range(nw)]
        for wp in self.warps:
            wp.at = entry
        if POISON:                          # what an earlier CTA left in the slot
            for wp in self.warps:
                wp.r[:255] = noise(255 * WARP * self.n).reshape(WARP * self.n, 255).T
                wp.p[:7] = POISON_RNG.integers(0, 2, wp.p[:7].shape).astype(bool)
            self.sm[:] = noise(self.sm.size // 4).view(np.uint8).reshape(self.sm.shape)
        self.steps = 0
        self.top = 256 if POISON else 0     # registers below it may be in use
        self.rngs = {}
        self._lanes()

    def _lanes(self):
        """what follows from the CTAs in the batch"""
        self.L = WARP * self.n
        self.Z = np.zeros(self.L, U32)
        self.ZD = np.zeros(self.L, np.uint64)
        self.ids_np = np.repeat(np.array(self.ids, np.int64).reshape(self.n, 3), WARP, axis=0).T.astype(U32)
        self.tid = np.tile(np.arange(WARP, dtype=U32), self.n)
        self.sm = np.ascontiguousarray(self.sm)
        self.sm1 = self.sm.reshape(-1)
        self.sm2, self.sm4 = self.sm1.view(np.uint16), self.sm1.view(U32)
        self.sm_at = np.repeat(np.arange(self.n, dtype=np.int64) * self.sm.shape[1], WARP)

    def part(self, which):
        c = Cta.__new__(type(self))
        c.k, c.cbuf, c.mem, c.block, c.audit = self.k, self.cbuf, self.mem, self.block, self.audit
        c.shmem, c.steps, c.top = self.shmem, self.steps, self.top
        c.ids = [self.ids[i] for i in which]
        c.sms = self.sms
        c.n = len(c.ids)
        c.rngs = {x: self.rngs[x] for x in c.ids if x in self.rngs}
        c.sm = self.sm[which]
        lanes = (np.asarray(which)[:, None] * WARP + np.arange(WARP)).reshape(-1)
        c.warps = [w.part(lanes, c.top) for w in self.warps]
        c._lanes()
        return c

    def ulps(self):
        """MUFU's 0..2 ulp, -2 .. 2 for each lane: a generator for each CTA, by its place in the grid"""
        out = []
        for x in self.ids:
            r = self.rngs.get(x)
            if r is None:
                r = self.rngs[x] = np.random.default_rng(12345 + 7 * x[0] + 131 * x[1] + 8191 * x[2])
            out.append(r.integers(-2, 3, WARP))
        return np.concatenate(out).astype(np.int32)

    def max_cycle(self):
        return max(w.cycle for w in self.warps)

    # ------------------------------------------------------------------ run
    def run(self):
        """To the end: None; or the parts to go on with where the CTAs part ways."""
        try:
            while True:
                progressed = False
                for w in self.warps:
                    while self.step(w):
                        progressed = True
                alive = [w for w in self.warps if w.live.any()]
                if not alive:
                    return None
                if all((w.at_bar | ~w.live).all() for w in alive):
                    cyc = max(w.cycle for w in alive)
                    for w in alive:
                        w.at_bar[:] = False
                        w.pc[w.live] += 16
                        w.at = None
                        w.cycle = cyc
                    continue
                if not progressed:
                    raise RuntimeError("CTA %s deadlock" % (self.ids[0],))
        except Split as e:
            return [self.part(x) for x in e.args[0]]

    def _split(self, *masks):
        """The CTAs of a batch that differ in whether any lane is in each mask go on apart."""
        if self.n == 1:
            return
        key = 0
        for i, m in enumerate(masks):
            key = key + (m.reshape(self.n, WARP).any(1).astype(np.int64) << i)
        if (key != key[0]).any():
            raise Split([np.nonzero(key == x)[0] for x in sorted(set(key.tolist()), key=key.tolist().index)])

    def step(self, w):
        runnable = w.live & ~w.at_bar
        if w.at is not None:
            pc, mask = w.at, runnable
            if not mask.any():
                return False
        else:
            if not runnable.any():
                return False
            pc = int(w.pc[runnable].min())
            mask = runnable & (w.pc == pc)
            if (mask == runnable).all():
                w.at = pc
        ins = self.k.code.get(pc)
        if ins is None or ins.name == "?":
            raise RuntimeError("CTA %s: no known instruction at %#x" % (self.ids[0], pc))
        m = self.k.meta.get(pc)
        if m is None:
            m = self.k.meta[pc] = Meta(self, ins)
        g = mask
        live_guard = True
        if ins.pred != 7:
            g = mask & (~w.p[ins.pred & 7] if ins.pred & 8 else w.p[ins.pred])
            if m.kind in ("bra", "exit", "bar"):
                self._split(g, mask & ~g)
            else:
                self._split(g)
            # an instruction its guard turns off in every lane writes nothing:
            # its registers take no part in the audit (role-split warps)
            live_guard = bool(g.any())
        if m.one and self.n > 1:
            raise Split([[i] for i in range(self.n)])
        self.steps += 1
        if self.k.cover and live_guard:
            self.k.cover.ran.add(pc)
        if self.steps > 200_000_000:
            raise RuntimeError("step limit")
        if m.dst and m.dst[-1] >= self.top:
            self.top = m.dst[-1] + 1
        try:
            if self.audit:
                try:
                    self.audit_pre(w, ins, m, live_guard)
                except Hazard as e:
                    if not COLLECT:
                        raise
                    HAZARDS.setdefault((pc, str(e)), "%s at %#x (%s): %s" % (self.sym_of(pc), pc, ins.name, e))
            r = self.exec(w, ins, m, g, mask, live_guard)
            if self.audit and live_guard:
                self.audit_post(w, m)
            elif self.audit:
                w.cycle += max(m.stall, 1)
        except Hazard as e:
            raise Hazard("%s at %#x (%s %s): %s" % (self.sym_of(pc), pc, ins.name, ins.args, e)) from None
        except Exception as e:
            raise RuntimeError("%s at %#x (%s %s): %r" % (self.sym_of(pc), pc, ins.name, ins.args, e)) from e
        nxt = pc + 16
        if not r:
            if w.at is not None:
                w.at = nxt
            else:
                w.pc[mask] = nxt
            return True
        off = mask & ~g
        if w.at is not None:            # the lanes part: a PC each from here
            w.pc[mask] = pc
            w.at = None
        if r == "bra":
            tgt = self.k.code.get(ins.target)
            if (self.audit and live_guard and off.any()
                    and not (tgt is not None and tgt.name == "S_EXIT" and tgt.pred == 7)):
                # hand-written SASS has no BSSY/BSYNC: a branch must be uniform
                # over the lanes that reach it (lanes may only leave by EXIT)
                raise Hazard("%s at %#x: divergent branch" % (self.sym_of(pc), pc))
            w.pc[g] = ins.target
        elif r == "bar":
            w.at_bar |= g
        else:
            w.live &= ~g
        w.pc[off] = nxt
        return True

    def sym_of(self, pc):
        best = None
        for n, o in self.k.syms.items():
            if o <= pc and (best is None or o > best[1]):
                best = (n, o)
        return "%s+%#x" % (best[0], pc - best[1]) if best else "?"

    # ------------------------------------------------------------ operand table
    # name -> (dests [(arg, nregs)], sources [(arg, nregs)], pred dest arg, pred source arg)
    def regs_of(self, ins):
        n, a = ins.name, ins.args
        W = {"S8": 1, "U8": 1, "U16": 1}

        def width(name):
            if "_128" in name:
                return 4
            if "_64" in name:
                return 2
            return 1
        if n in ("S_S2R", "S_MOV_C0", "S_LDC_C0", "S_MOV_I"):
            return [(a[1], 1)], [], None, None
        if n == "S_MOV_R":
            return [(a[1], 1)], [(a[2], 1)], None, None
        if n in ("S_SEL_R", "S_FSEL_R"):
            return [(a[1], 1)], [(a[2], 1), (a[3], 1)], None, a[4]
        if n in ("S_IADD3_R", "S_IMAD_R", "S_IDP4A_S8", "S_FFMA_R", "S_FFMA_NEGA_R", "S_FFMA_NEGC_R",
                 "S_LOP3_3R", "S_I2IP_S8_S32_SAT", "S_PRMT_R"):
            return [(a[1], 1)], [(a[2], 1), (a[3], 1), (a[4], 1)], None, None
        if n == "S_SHF_L_U32_R":
            return [(a[1], 1)], [(a[2], 1), (a[3], 1)], None, None
        if n in ("S_IADD3_I", "S_IMAD_I", "S_FFMA_I", "S_LOP3_3I", "S_PRMT_I", "S_SHF_R_U32_2R"):
            return [(a[1], 1)], [(a[2], 1), (a[4], 1)], None, None
        if n in ("S_ISUB_R", "S_LOP3_R", "S_FADD_R", "S_FSUB_R", "S_FMUL_R", "S_FMAX_R", "S_FMIN_R",
                 "S_FMAX_ABS_R", "S_F32_TO_F16_PACK", "S_HADD2_R", "S_HMUL2_R", "S_IMIN_U32_R", "S_IMAX_S32_R",
                 "S_SHF_R_U32_R"):
            return [(a[1], 1)], [(a[2], 1), (a[3], 1)], None, None
        if n in ("S_SHF_R_U32_I", "S_LOP3_I", "S_FADD_I", "S_FMUL_I", "S_IMIN_S32_I", "S_IMAX_S32_I",
                 "S_I2F_S32", "S_F2I_S32_RN", "S_F16_TO_F32_H0", "S_F16_TO_F32_H1"):
            return [(a[1], 1)], [(a[2], 1)], None, None
        if n == "S_IMAD_WIDE_U32_I":
            return [(a[1], 2)], [(a[2], 1), (a[4], 2)], None, None
        if n == "S_IMAD_WIDE_U32_R":
            return [(a[1], 2)], [(a[2], 1), (a[3], 1), (a[4], 2)], None, None
        if n in ("S_IMMA_16832_S8", "S_HMMA_16816_F32"):
            return [(a[1], 4)], [(a[2], 4), (a[3], 2), (a[4], 4)], None, None
        if n in ("S_IMMA_16816_S8", "S_HMMA_1684_TF32"):
            return [(a[1], 4)], [(a[2], 2), (a[3], 1), (a[4], 4)], None, None
        if n in ("S_HFMA2_R", "S_HFMA2_NEGC_R"):
            return [(a[1], 1)], [(a[2], 1), (a[3], 1), (a[4], 1)], None, None
        if n == "S_VOTE_ANY":
            return [(a[1], 1)], [], a[2], a[3]
        if n == "S_POPC":
            return [(a[1], 1)], [(a[2], 1)], None, None
        if n.startswith("S_ISETP") or n == "S_FSETP_R":
            if n.endswith("_I"):
                return [], [(a[3], 1)], a[2], None
            return [], [(a[3], 1), (a[4], 1)], a[2], None
        if n == "S_MUFU":
            return [(a[2], 1)], [(a[3], 1)], None, None
        if n.startswith("S_SHFL"):
            return [(a[1], 1)], [(a[2], 1)], None, None
        if n.startswith("S_LDG"):
            return [(a[1], width(n))], [(a[2], 2)], None, None
        if n.startswith("S_STG"):
            return [], [(a[1], 2), (a[3], width(n))], None, None
        if n.startswith("S_LDSM"):
            return [(a[1], 4 if n.endswith("_4") else 2)], [(a[2], 1)], None, None
        if n.startswith("S_LDS"):
            return [(a[1], width(n))], [(a[2], 1)], None, None
        if n.startswith("S_STS"):
            return [], [(a[1], 1), (a[3], width(n))], None, None
        if n in ("S_DMUL", "S_DADD"):
            return [(a[1], 2)], [(a[2], 2), (a[3], 2)], None, None
        if n == "S_DFMA":
            return [(a[1], 2)], [(a[2], 2), (a[3], 2), (a[4], 2)], None, None
        if n == "S_FRND_F64":
            return [(a[1], 2)], [(a[2], 2)], None, None
        if n == "S_F2F_F32_F64":
            return [(a[1], 1)], [(a[2], 2)], None, None
        if n == "S_F2F_F64_F32":
            return [(a[1], 2)], [(a[2], 1)], None, None
        if n.startswith("S_ATOMG"):
            return [(a[1], 1)], [(a[2], 2), (a[3], 1)], None, None
        return [], [], None, None

    @staticmethod
    def expand(lst):
        out = []
        for r, k in lst:
            if r is None or _rz(r):
                continue
            out.extend(range(r, r + k))
        return out

    def audit_pre(self, w, ins, m, live=True):
        if m.bad:
            raise Hazard(m.bad)
        cyc = w.cycle
        for s in m.wait:
            if cyc - w.sb_set.get(s, -9) < 2:
                raise Hazard("waits on scoreboard %d set %d cycle(s) before" % (s, cyc - w.sb_set[s]))
            if w.pend:
                for r in [r for r, sb in w.pend.items() if sb == s]:
                    del w.pend[r]
            if w.rdpend:
                for r in [r for r, (sb, _) in w.rdpend.items() if sb is not None and s in sb]:
                    del w.rdpend[r]
        if not live:
            return
        if ins.pred != 7:
            p = ins.pred & 7
            if p in w.pready and cyc - w.pready[p] < m.guard:
                raise Hazard("guard P%d set %d cycles before (needs %d)" % (p, cyc - w.pready[p], m.guard))
        if m.ps is not None and (m.ps & 7) != 7:
            p = m.ps & 7
            if p in w.pready and cyc - w.pready[p] < LAT_PRED:
                raise Hazard("predicate P%d read %d cycles after it was set" % (p, cyc - w.pready[p]))
        for r in m.src:
            if r in w.pend:
                raise Hazard("R%d read before a wait on scoreboard %d" % (r, w.pend[r]))
            if w.ready.get(r, -99) > cyc:
                raise Hazard("R%d read %d cycle(s) early" % (r, w.ready[r] - cyc))
            if SM120 and r in w.made:
                at, by_float = w.made[r]
                if cyc < at + LAT + m.later[not by_float]:
                    raise Hazard("SM120: R%d read %d cycle(s) early" % (r, at + LAT + m.later[not by_float] - cyc))
        for r in m.dst:
            if r in w.pend:
                raise Hazard("R%d overwritten before a wait on scoreboard %d" % (r, w.pend[r]))
            if r in w.rdpend:
                sb, until = w.rdpend[r]
                if sb is not None or cyc < until:
                    raise Hazard("R%d overwritten while a memory op may still read it (sb %s)" % (r, sorted(sb) if sb else None))

    def audit_post(self, w, m):
        cyc = w.cycle
        if m.var and m.dst and m.wr == 7:
            raise Hazard("variable-latency result without a write scoreboard")
        if m.wr != 7:
            w.sb_set[m.wr] = cyc
        if m.rd != 7:
            w.sb_set[m.rd] = cyc
        for r in m.dst:
            w.rdpend.pop(r, None)
            if m.var:
                w.pend[r] = m.wr
                w.ready.pop(r, None)
                w.made.pop(r, None)
            else:
                w.ready[r] = cyc + m.lat
                if SM120:
                    if m.lat == LAT_TC:
                        w.made.pop(r, None)
                    else:
                        w.made[r] = cyc, m.float
        if m.pd is not None and m.pd != 7:
            w.pready[m.pd] = cyc
        if m.mem:
            for r in m.reads:
                w.rdpend[r] = (m.sbs, None) if m.sbs else (None, cyc + m.window)
        w.cycle = cyc + max(m.stall, 1)

    # ------------------------------------------------------------ execution
    # (R, F, R64 and D may be the registers themselves: an op makes its result
    # before it sets a register, and changes none in place)
    def R(self, w, r):
        return self.Z if r is None or r == 255 else w.r[r]

    def F(self, w, r):
        return self.R(w, r).view(np.float32)

    def setr(self, w, r, val, g):
        if r is None or r == 255:
            return
        val = np.asarray(val)
        if val.dtype != U32:
            val = val.astype(np.int64).astype(np.uint64).astype(U32)
        np.copyto(w.r[r], val, where=g)

    def setf(self, w, r, val, g):
        self.setr(w, r, u32(np.asarray(val, np.float32)), g)

    def setp(self, w, p, val, g):
        if p != 7:
            np.copyto(w.p[p], val, where=g)

    def R64(self, w, r):
        if r == 255:
            return self.ZD
        return w.r[r] | (w.r[r + 1].astype(np.uint64) << np.uint64(32))

    def fn_of(self, n):
        """the function that runs S_... (load and store forms by their size)"""
        fn = getattr(type(self), "x" + n, None)
        if fn is not None:
            return fn
        nb = self._nb(n)
        if n.startswith("S_LDG"):
            return lambda s, w, a, g: s._ldg(w, a, g, nb, "_S8" in n)
        if n.startswith("S_STG"):
            return lambda s, w, a, g: s._stg(w, a, g, nb)
        if n.startswith("S_LDS") and not n.startswith("S_LDSM"):
            return lambda s, w, a, g: s._lds(w, a, g, nb)
        if n.startswith("S_STS"):
            return lambda s, w, a, g: s._sts(w, a, g, nb)
        return None

    def exec(self, w, ins, m, g, mask, live_guard):
        if m.kind:
            if m.kind == "bar" and ins.pred != 7 and not (g == mask).all():
                raise RuntimeError("predicated BAR")
            return "" if m.kind == "nop" else m.kind
        if not live_guard and not m.full:
            return ""
        if m.fn is None:
            raise NotImplementedError(ins.name)
        m.fn(self, w, ins.args, g)
        return ""

    def _all(self, w, g, what):
        if (w.live & ~g).any():
            raise RuntimeError("%s needs the full warp" % what)

    # integer
    def xS_S2R(self, w, a, g):
        sr = a[2]
        lane = self.tid
        if sr == 0x21:
            v = lane + U32(w.wid * WARP)
        elif sr == 0x00:
            v = lane
        elif sr in (0x25, 0x26, 0x27):
            v = self.ids_np[sr - 0x25]
        elif sr in (0x22, 0x23):
            v = self.Z
        elif sr == 0x03:                    # SR_VIRTID: the SM in bits 16 .. 24
            v = np.repeat(np.array([self.sms[c] << 16 | w.wid << 8 for c in self.ids], U32), WARP)
        else:
            raise NotImplementedError("S2R %#x" % sr)
        self.setr(w, a[1], v, g)

    def xS_MOV_C0(self, w, a, g):
        self.setr(w, a[1], U32(struct.unpack_from("<I", self.cbuf, a[2])[0]), g)

    xS_LDC_C0 = xS_MOV_C0

    def xS_MOV_I(self, w, a, g):
        self.setr(w, a[1], U32(a[2]), g)

    def xS_MOV_R(self, w, a, g):
        self.setr(w, a[1], self.R(w, a[2]), g)

    def _p(self, w, ps):
        v = w.p[ps & 7]
        return ~v if ps & 8 else v

    def xS_SEL_R(self, w, a, g):
        self.setr(w, a[1], np.where(self._p(w, a[4]), self.R(w, a[2]), self.R(w, a[3])), g)

    xS_FSEL_R = xS_SEL_R

    def xS_IADD3_R(self, w, a, g):
        self.setr(w, a[1], self.R(w, a[2]) + self.R(w, a[3]) + self.R(w, a[4]), g)

    def xS_IADD3_I(self, w, a, g):
        self.setr(w, a[1], self.R(w, a[2]) + U32(a[3] & MASK32) + self.R(w, a[4]), g)

    def xS_ISUB_R(self, w, a, g):
        self.setr(w, a[1], self.R(w, a[2]) - self.R(w, a[3]), g)

    def xS_IMAD_R(self, w, a, g):
        self.setr(w, a[1], self.R(w, a[2]) * self.R(w, a[3]) + self.R(w, a[4]), g)

    def xS_IMAD_I(self, w, a, g):
        self.setr(w, a[1], self.R(w, a[2]) * U32(a[3] & MASK32) + self.R(w, a[4]), g)

    def _wide(self, w, d, x, g):
        if d == 255:
            return
        self.setr(w, d, x.astype(U32), g)
        self.setr(w, d + 1, (x >> np.uint64(32)).astype(U32), g)

    def xS_IMAD_WIDE_U32_I(self, w, a, g):
        x = self.R(w, a[2]).astype(np.uint64) * np.uint64(a[3]) + self.R64(w, a[4])
        self._wide(w, a[1], x, g)

    def xS_IMAD_WIDE_U32_R(self, w, a, g):
        x = self.R(w, a[2]).astype(np.uint64) * self.R(w, a[3]).astype(np.uint64) + self.R64(w, a[4])
        self._wide(w, a[1], x, g)

    def xS_SHF_R_U32_I(self, w, a, g):
        self.setr(w, a[1], self.R(w, a[2]) >> U32(a[3] & 31), g)

    def xS_SHF_L_U32_R(self, w, a, g):
        sh = self.R(w, a[3])
        if (sh[g] > 31).any():
            raise RuntimeError("SHF.L.U32 by %d" % int(sh.max()))
        self.setr(w, a[1], self.R(w, a[2]) << sh, g)

    # ---- binary64 (exact_ext.inc)
    def D(self, w, r):
        return self.R64(w, r).view(np.float64)

    def setd(self, w, r, v, g):
        self._wide(w, r, np.asarray(v, np.float64).view(np.uint64), g)

    def xS_DMUL(self, w, a, g):
        with np.errstate(all="ignore"):
            self.setd(w, a[1], self.D(w, a[2]) * self.D(w, a[3]), g)

    def xS_DADD(self, w, a, g):
        with np.errstate(all="ignore"):
            self.setd(w, a[1], self.D(w, a[2]) + self.D(w, a[3]), g)

    def xS_DFMA(self, w, a, g):
        from fractions import Fraction
        x, y, z = self.D(w, a[2]), self.D(w, a[3]), self.D(w, a[4])
        out = np.zeros(self.L, np.float64)
        with np.errstate(all="ignore"):
            for i in np.nonzero(g)[0]:
                if np.isfinite(x[i]) and np.isfinite(y[i]) and np.isfinite(z[i]):
                    v = Fraction(float(x[i])) * Fraction(float(y[i])) + Fraction(float(z[i]))
                    try:
                        out[i] = float(v) if v != 0 else (x[i] * y[i] + z[i])
                    except OverflowError:   # (a lane of poison, for one)
                        out[i] = np.inf if v > 0 else -np.inf
                else:
                    out[i] = x[i] * y[i] + z[i]
        self.setd(w, a[1], out, g)

    def xS_FRND_F64(self, w, a, g):
        self.setd(w, a[1], np.rint(self.D(w, a[2])), g)

    def xS_F2F_F32_F64(self, w, a, g):
        with np.errstate(all="ignore"):
            self.setr(w, a[1], self.D(w, a[2]).astype(np.float32).view(U32), g)

    def xS_F2F_F64_F32(self, w, a, g):
        self.setd(w, a[1], self.F(w, a[2]).astype(np.float64), g)

    def xS_SHF_R_U32_R(self, w, a, g):  # SHF.R.U32.HI Rd, RZ, Rshift, Ra: Ra >> Rshift
        sh = self.R(w, a[3])
        if (sh[g] > 31).any():
            raise RuntimeError("SHF.R.U32.HI by %d" % int(sh[g].max()))
        self.setr(w, a[1], self.R(w, a[2]) >> (sh & U32(31)), g)

    def xS_IMIN_U32_R(self, w, a, g):
        self.setr(w, a[1], np.minimum(self.R(w, a[2]), self.R(w, a[3])), g)

    def xS_IMAX_S32_R(self, w, a, g):
        self.setr(w, a[1], np.maximum(self.R(w, a[2]).view(np.int32), self.R(w, a[3]).view(np.int32)).view(U32), g)

    def xS_SHF_R_U32_2R(self, w, a, g):
        x = self.R(w, a[2]) | (self.R(w, a[4]).astype(np.uint64) << np.uint64(32))
        self.setr(w, a[1], ((x >> np.uint64(a[3] & 31)) & np.uint64(MASK32)).astype(U32), g)

    LOP = {0xC0: lambda a, b, c: a & b, 0xFC: lambda a, b, c: a | b, 0x3C: lambda a, b, c: a ^ b,
           0x30: lambda a, b, c: a & ~b, 0x0C: lambda a, b, c: ~a & b,
           0x80: lambda a, b, c: a & b & c, 0xFE: lambda a, b, c: a | b | c, 0x96: lambda a, b, c: a ^ b ^ c,
           0xEA: lambda a, b, c: (a & b) | c, 0xF8: lambda a, b, c: a | (b & c), 0xCA: lambda a, b, c: (a & b) | (~a & c)}

    def _lop(self, av, bv, cv, lut):
        fn = self.LOP.get(lut)
        if fn is not None:
            return fn(av, bv, cv)
        res = np.zeros(self.L, U32)
        for i in range(8):
            if lut >> i & 1:
                res |= (av if i & 4 else ~av) & (bv if i & 2 else ~bv) & (cv if i & 1 else ~cv)
        return res

    def xS_LOP3_I(self, w, a, g):
        self.setr(w, a[1], self._lop(self.R(w, a[2]), U32(a[3]), U32(0), a[4]), g)

    def xS_LOP3_R(self, w, a, g):
        self.setr(w, a[1], self._lop(self.R(w, a[2]), self.R(w, a[3]), U32(0), a[4]), g)

    def xS_LOP3_3I(self, w, a, g):
        self.setr(w, a[1], self._lop(self.R(w, a[2]), U32(a[3]), self.R(w, a[4]), a[5]), g)

    def xS_LOP3_3R(self, w, a, g):
        self.setr(w, a[1], self._lop(self.R(w, a[2]), self.R(w, a[3]), self.R(w, a[4]), a[5]), g)

    def xS_PRMT_I(self, w, a, g):
        lo, hi, sel = self.R(w, a[2]), self.R(w, a[4]), a[3]
        res = np.zeros(self.L, U32)
        for i in range(4):
            s = (sel >> (4 * i)) & 15
            x = (hi if s & 4 else lo) >> U32((s & 3) * 8) & U32(0xFF)
            if s & 8:
                x = (x >> U32(7)) * U32(0xFF)
            res |= x << U32(8 * i)
        self.setr(w, a[1], res, g)

    def xS_PRMT_R(self, w, a, g):
        x = self.R(w, a[2]) | (self.R(w, a[4]).astype(np.uint64) << np.uint64(32))
        sel, res = self.R(w, a[3]).astype(np.uint64), np.zeros_like(x)
        for i in range(4):
            s = (sel >> np.uint64(4 * i)) & np.uint64(15)
            byte = (x >> ((s & np.uint64(7)) * np.uint64(8))) & np.uint64(0xFF)
            fill = np.where(byte & np.uint64(0x80), np.uint64(0xFF), np.uint64(0))
            res |= np.where(s & np.uint64(8), fill, byte) << np.uint64(8 * i)
        self.setr(w, a[1], res.astype(U32), g)

    def xS_IDP4A_S8(self, w, a, g):
        av = self.R(w, a[2]).view(np.int8).reshape(-1, 4).astype(np.int32)
        bv = self.R(w, a[3]).view(np.int8).reshape(-1, 4).astype(np.int32)
        self.setr(w, a[1], (av * bv).sum(1, dtype=np.int32).view(U32) + self.R(w, a[4]), g)

    def xS_IMIN_S32_I(self, w, a, g):
        v = np.minimum(self.R(w, a[2]).view(np.int32).astype(np.int64), np.int64(np.int32(np.uint32(a[3]))))
        self.setr(w, a[1], v & MASK32, g)

    def xS_IMAX_S32_I(self, w, a, g):
        v = np.maximum(self.R(w, a[2]).view(np.int32).astype(np.int64), np.int64(np.int32(np.uint32(a[3]))))
        self.setr(w, a[1], v & MASK32, g)

    CMP = {1: np.less, 2: np.equal, 3: np.less_equal, 4: np.greater, 5: np.not_equal, 6: np.greater_equal}

    def _isetp(self, w, a, g, b, signed):
        x = self.R(w, a[3])
        if signed:
            x, b = x.view(np.int32), b.view(np.int32)
        self.setp(w, a[2], self.CMP[a[1]](x, b), g)

    def xS_ISETP_U32_R(self, w, a, g):
        self._isetp(w, a, g, self.R(w, a[4]), False)

    def xS_ISETP_U32_I(self, w, a, g):
        self._isetp(w, a, g, U32(a[4]), False)

    def xS_ISETP_S32_R(self, w, a, g):
        self._isetp(w, a, g, self.R(w, a[4]), True)

    def xS_ISETP_S32_I(self, w, a, g):
        self._isetp(w, a, g, U32(a[4]), True)

    # float
    def xS_I2F_S32(self, w, a, g):
        self.setf(w, a[1], self.R(w, a[2]).view(np.int32).astype(np.float32), g)

    def xS_F2I_S32_RN(self, w, a, g):
        x = self.F(w, a[2]).astype(np.float64)
        with np.errstate(invalid="ignore"):
            v = np.rint(np.nan_to_num(x, nan=0.0))
        v = np.clip(v, -2.0 ** 31, 2.0 ** 31 - 1)
        self.setr(w, a[1], v.astype(np.int64) & MASK32, g)

    def xS_F16_TO_F32_H0(self, w, a, g):
        self.setf(w, a[1], (self.R(w, a[2]) & U32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32), g)

    def xS_F16_TO_F32_H1(self, w, a, g):
        self.setf(w, a[1], (self.R(w, a[2]) >> U32(16)).astype(np.uint16).view(np.float16).astype(np.float32), g)

    def xS_F32_TO_F16_PACK(self, w, a, g):
        hi = self.F(w, a[2]).astype(np.float16).view(np.uint16).astype(U32)
        lo = self.F(w, a[3]).astype(np.float16).view(np.uint16).astype(U32)
        self.setr(w, a[1], lo | (hi << U32(16)), g)

    def xS_FADD_R(self, w, a, g):
        with np.errstate(all="ignore"):
            self.setf(w, a[1], self.F(w, a[2]) + self.F(w, a[3]), g)

    def xS_FSUB_R(self, w, a, g):
        with np.errstate(all="ignore"):
            self.setf(w, a[1], self.F(w, a[2]) - self.F(w, a[3]), g)

    def xS_FADD_I(self, w, a, g):
        with np.errstate(all="ignore"):
            self.setf(w, a[1], self.F(w, a[2]) + U32(a[3]).view(np.float32), g)

    def xS_FMUL_R(self, w, a, g):
        with np.errstate(all="ignore"):
            self.setf(w, a[1], self.F(w, a[2]) * self.F(w, a[3]), g)

    def xS_FMUL_I(self, w, a, g):
        with np.errstate(all="ignore"):
            self.setf(w, a[1], self.F(w, a[2]) * U32(a[3]).view(np.float32), g)

    def xS_FFMA_R(self, w, a, g):
        self.setf(w, a[1], fma32(self.F(w, a[2]), self.F(w, a[3]), self.F(w, a[4])), g)

    def xS_FFMA_I(self, w, a, g):
        self.setf(w, a[1], fma32(self.F(w, a[2]), U32(a[3]).view(np.float32), self.F(w, a[4])), g)

    def xS_FFMA_NEGA_R(self, w, a, g):
        self.setf(w, a[1], fma32(-self.F(w, a[2]), self.F(w, a[3]), self.F(w, a[4])), g)

    def xS_FFMA_NEGC_R(self, w, a, g):
        self.setf(w, a[1], fma32(self.F(w, a[2]), self.F(w, a[3]), -self.F(w, a[4])), g)

    def _fmnmx(self, x, y, is_max):
        with np.errstate(all="ignore"):
            r = np.fmax(x, y) if is_max else np.fmin(x, y)
        return r

    def xS_FMAX_R(self, w, a, g):
        self.setf(w, a[1], self._fmnmx(self.F(w, a[2]), self.F(w, a[3]), True), g)

    def xS_FMIN_R(self, w, a, g):
        self.setf(w, a[1], self._fmnmx(self.F(w, a[2]), self.F(w, a[3]), False), g)

    def xS_FMAX_ABS_R(self, w, a, g):
        self.setf(w, a[1], self._fmnmx(self.F(w, a[2]), np.abs(self.F(w, a[3])), True), g)

    def xS_FSETP_R(self, w, a, g):
        with np.errstate(all="ignore"):
            r = self.CMP[a[1]](self.F(w, a[3]), self.F(w, a[4]))
        if a[1] == 5:                   # ordered NE: false when either is NaN
            r &= ~(np.isnan(self.F(w, a[3])) | np.isnan(self.F(w, a[4])))
        self.setp(w, a[2], r, g)

    def xS_MUFU(self, w, a, g):
        x = self.F(w, a[3]).astype(np.float64)
        sub = (np.abs(x) < 2.0 ** -126) & (x != 0)
        x = np.where(sub, np.copysign(0.0, x), x)
        with np.errstate(all="ignore"):
            op = a[1]
            if op == 4:
                y = 1.0 / x
            elif op == 5:
                y = 1.0 / np.sqrt(x)
            elif op == 2:
                y = np.exp2(x)
            elif op == 3:
                y = np.log2(x)
            elif op == 0:
                y = np.cos(x)
            else:
                y = np.sin(x)
        y = y.astype(np.float32)
        k = self.ulps()
        fin = np.isfinite(y) & (y != 0)
        k = np.maximum(k, -(y.view(np.int32) & 0x7fffffff))     # (the smallest results: not past zero)
        yb = y.view(np.int32) + np.where(fin, k, 0)
        self.setr(w, a[2], yb.view(U32), g)

    # shuffles
    def xS_SHFL_BFLY(self, w, a, g):
        v = self.R(w, a[2]).reshape(self.n, WARP)
        self.setr(w, a[1], v[:, np.arange(WARP) ^ (a[3] & 31)].reshape(-1), g)

    def xS_SHFL_IDX(self, w, a, g):
        v = self.R(w, a[2]).reshape(self.n, WARP)
        self.setr(w, a[1], np.repeat(v[:, a[3] & 31], WARP), g)

    # memory
    @staticmethod
    def _nb(n):
        if "_128" in n:
            return 16
        if "_64" in n:
            return 8
        if "_U16" in n:
            return 2
        if "_S8" in n or "_U8" in n:
            return 1
        return 4

    def _lanes_at(self, w, r, off, g, n, wide, what):
        """(the lanes on, their addresses): None for every lane"""
        if wide:
            va = self.R64(w, r).astype(np.int64) + (off if off < (1 << 23) else off - (1 << 24))
        else:
            va = (self.R(w, r).astype(np.int64) + off) & 0xFFFFFF
        on = None
        if not g.all():
            on = np.nonzero(g)[0]
            va = va[on]
        bad = va & (n - 1) != 0
        if not wide:
            bad |= va + n > self.shmem
        if bad.any():
            raise RuntimeError("%s %#x" % (what, va[bad][0]))
        return on, va

    def _put(self, w, d, on, val, n, signed):
        """val[i] into Rd+i of the lanes"""
        if d == 255:
            return
        if signed:
            val = val.astype(np.uint8 if n == 1 else np.uint16).view(np.int8 if n == 1 else np.int16).astype(np.int32).view(U32)
        if on is None:
            w.r[d:d + len(val)] = val
        else:
            w.r[d:d + len(val), on] = val

    def _take(self, w, s, on, n):
        k = max(n // 4, 1)
        if s == 255:
            return np.zeros((k, self.L if on is None else len(on)), U32)
        v = w.r[s:s + k]
        if n < 4:
            v = v & U32((1 << (8 * n)) - 1)
        return v if on is None else v[:, on]

    def _ldg(self, w, a, g, n, signed):
        on, va = self._lanes_at(w, a[2], a[3], g, n, True, "misaligned load")
        self._put(w, a[1], on, self.mem.gather(va, n), n, signed)       # (into RZ too: a card faults on its address all the same)

    def _stg(self, w, a, g, n):
        on, va = self._lanes_at(w, a[1], a[2], g, n, True, "misaligned store")
        self.mem.scatter(va, n, self._take(w, a[3], on, n))

    def _sm(self, sa, on, n):
        """(shared memory in units of up to 4 bytes, each lane's index in it)"""
        i = sa + (self.sm_at if on is None else self.sm_at[on])
        return (self.sm4, i >> 2) if n >= 4 else (self.sm2, i >> 1) if n == 2 else (self.sm1, i)

    def _lds(self, w, a, g, n):
        on, sa = self._lanes_at(w, a[2], a[3], g, n, False, "bad LDS")
        m, i = self._sm(sa, on, n)
        if a[1] != 255:
            self._put(w, a[1], on, np.stack([m[i + j] for j in range(max(n // 4, 1))]).astype(U32), n, False)

    def _sts(self, w, a, g, n):
        on, sa = self._lanes_at(w, a[1], a[2], g, n, False, "bad STS")
        m, i = self._sm(sa, on, n)
        for j, v in enumerate(self._take(w, a[3], on, n)):
            m[i + j] = v

    def xS_ATOMG_E_INC_STRONG_GPU(self, w, a, g):
        self.mem.atomic = True                  # (replay.py --jobs: this launch's CTAs need one memory)
        base = self.R64(w, a[2])
        b = self.R(w, a[3])
        for lane in np.nonzero(g)[0]:
            va = int(base[lane])
            old = struct.unpack("<I", self.mem.read(va, 4))[0]
            new = 0 if old >= int(b[lane]) else old + 1
            self.mem.write(va, struct.pack("<I", new))
            if not _rz(a[1]):
                w.r[a[1], lane] = old

    xS_ATOMG_INC_GPU = xS_ATOMG_E_INC_STRONG_GPU

    # The tensor core's fragments, for lane 4 q + t of each CTA (q 0..7, t 0..3):
    # C and D hold rows q and q + 8, columns 2 t and 2 t + 1.
    def _acc(self, w, rc):
        """the accumulator's bits, (CTAs, 16, 8)"""
        if rc == 255:
            return np.zeros((self.n, 16, 8), U32)
        v = w.r[rc:rc + 4].reshape(4, self.n, 8, 4)
        return np.concatenate([np.stack([v[0], v[1]], -1).reshape(self.n, 8, 8),
                               np.stack([v[2], v[3]], -1).reshape(self.n, 8, 8)], 1)

    def _acc_put(self, w, d, v):
        v = v.reshape(self.n, 2, 8, 4, 2)
        for i in range(4):
            w.r[d + i] = v[:, i >> 1, :, :, i & 1].reshape(-1)

    def xS_IMMA_16832_S8(self, w, a, g):
        self._all(w, g, "IMMA")
        d, ra, rb, rc = a[1], a[2], a[3], a[4]
        b = lambda r: w.r[r].view(np.int8).reshape(self.n, 8, 16)
        A = np.empty((self.n, 16, 32), np.float32)
        B = np.empty((self.n, 8, 32), np.float32)
        A[:, :8, :16], A[:, 8:, :16], A[:, :8, 16:], A[:, 8:, 16:] = b(ra), b(ra + 1), b(ra + 2), b(ra + 3)
        B[:, :, :16], B[:, :, 16:] = b(rb), b(rb + 1)
        # (32 products of two int8: exact in binary32)
        D = np.matmul(A, B.transpose(0, 2, 1)).astype(np.int32).view(U32) + self._acc(w, rc)
        self._acc_put(w, d, D)

    # ------------------------------------------------------------ more ops (upstream's kernels)
    def _f16s(self, w, r):
        return w.r[r].view(np.float16).astype(np.float64)

    def xS_IMMA_16816_S8(self, w, a, g):
        self._all(w, g, "IMMA")
        d, ra, rb, rc = a[1], a[2], a[3], a[4]
        b = lambda r: w.r[r].view(np.int8).reshape(self.n, 8, 16).astype(np.float32)
        A = np.concatenate([b(ra), b(ra + 1)], 1)
        D = np.matmul(A, b(rb).transpose(0, 2, 1)).astype(np.int32).view(U32) + self._acc(w, rc)
        self._acc_put(w, d, D)

    def xS_HMMA_16816_F32(self, w, a, g):
        self._all(w, g, "HMMA")
        d, ra, rb, rc = a[1], a[2], a[3], a[4]
        b = lambda r: self._f16s(w, r).reshape(self.n, 8, 8)
        A = np.empty((self.n, 16, 16))
        A[:, :8, :8], A[:, 8:, :8], A[:, :8, 8:], A[:, 8:, 8:] = b(ra), b(ra + 1), b(ra + 2), b(ra + 3)
        B = np.ascontiguousarray(np.concatenate([b(rb), b(rb + 1)], 2).transpose(0, 2, 1))
        self._acc_put(w, d, u32((A @ B + f32(self._acc(w, rc))).astype(np.float32)))

    # Volta HMMA.884.F32.F32.STEPs (mma.m8n8k4, f32 accumulators): each
    # quad pair (lanes 4q..4q+3 and 16+4q..16+4q+3; logical thread t, lane
    # 4q + t % 4 + 16 (t / 4)) computes its own 8 x 8 x 4 product from its
    # own lanes' fragments. A row-major: thread t holds A[t][0..3] (Ra.lo,
    # Ra.hi, Ra+1.lo, Ra+1.hi). B: RC (B column-major) thread t holds
    # B[0..3][t]; RR (B row-major) B[t % 4][4 (t / 4) + 0..3]. Thread t's
    # eight accumulators v (bits v0..v2) are C[m][n], m = t0 + 2 v1 + 4 t2,
    # n = v0 + 2 t1 + 4 v2 (t0..t2 the bits of t): CUTLASS's SM70_8x4_Row /
    # SM70_8x4_Col / SM70_8x8_32b. STEP s computes accumulators 2s and 2s+1
    # into Rd, Rd+1 from Rc, Rc+1 (the instruction's registers are already
    # that pair's): the products are exact, the sum rounded once to f32.
    def _hmma884(self, w, a, g, brow):
        self._all(w, g, "HMMA")
        s, d, ra, rb, rc = a[1], a[2], a[3], a[4], a[5]
        lane = np.array([[4 * q + t % 4 + 16 * (t // 4) for t in range(8)] for q in range(4)])
        four = lambda r: np.concatenate([self._f16s(w, r + i).reshape(self.n, WARP, 2)[:, lane] for i in (0, 1)], -1)
        A, b = np.ascontiguousarray(four(ra)), four(rb)             # (CTAs, quad pair, t, 4)
        if brow:
            B = np.ascontiguousarray(np.concatenate([b[:, :, :4], b[:, :, 4:]], -1))
        else:
            B = np.ascontiguousarray(b.transpose(0, 1, 3, 2))
        P = A @ B
        t = np.arange(8)
        for j in range(2):
            v = 2 * s + j
            m = (t & 1) + 2 * ((v >> 1) & 1) + 4 * (t >> 2)
            n = (v & 1) + 2 * ((t >> 1) & 1) + 4 * (v >> 2)
            c = 0.0 if rc == 255 else f32(w.r[rc + j]).reshape(self.n, WARP)[:, lane].astype(np.float64)
            w.r[d + j].reshape(self.n, WARP)[:, lane] = u32((P[:, :, m, n] + c).astype(np.float32))

    def xS_HMMA_884_F32_RC(self, w, a, g):
        self._hmma884(w, a, g, False)

    def xS_HMMA_884_F32_RR(self, w, a, g):
        self._hmma884(w, a, g, True)

    def xS_F2F_F16_F32(self, w, a, g):
        h = self.F(w, a[2]).astype(np.float16).view(np.uint16).astype(U32)
        self.setr(w, a[1], h, g)

    def xS_SEL_I(self, w, a, g):
        imm = U32(a[3] & MASK32)
        self.setr(w, a[1], np.where(self._p(w, a[4]), self.R(w, a[2]), imm), g)

    def xS_HMMA_1684_TF32(self, w, a, g):
        self._all(w, g, "HMMA")
        d, ra, rb, rc = a[1], a[2], a[3], a[4]
        tf = lambda r: f32(w.r[r] & U32(0xFFFFE000)).reshape(self.n, 8, 4).astype(np.float64)
        A = np.concatenate([tf(ra), tf(ra + 1)], 1)
        B = np.ascontiguousarray(tf(rb).transpose(0, 2, 1))
        self._acc_put(w, d, u32((A @ B + f32(self._acc(w, rc))).astype(np.float32)))

    def _ldsm(self, w, a, g, cnt, trans):
        self._all(w, g, "LDSM")
        addr = ((self.R(w, a[2]).astype(np.int64) + a[3]) & 0xFFFFFF).reshape(self.n, WARP)
        lane = np.arange(WARP)

        def get(sa, m, n):
            if (sa + n > self.shmem).any():
                raise RuntimeError("bad LDSM %#x" % sa.max())
            sa = sa.reshape(-1) + self.sm_at
            if (sa % n).any():          # (a word off its alignment, byte by byte)
                return sum(self.sm1[sa + i].astype(U32) << U32(8 * i) for i in range(n))
            return m[sa // n].astype(U32)
        for i in range(cnt):
            if trans:
                r0, col = 8 * i + 2 * (lane & 3), 2 * (lane >> 2)
                v = get(addr[:, r0] + col, self.sm2, 2) | get(addr[:, r0 + 1] + col, self.sm2, 2) << U32(16)
            else:
                v = get(addr[:, 8 * i + (lane >> 2)] + 4 * (lane & 3), self.sm4, 4)
            w.r[a[1] + i] = v

    def xS_LDSM_16_M88_2(self, w, a, g):
        self._ldsm(w, a, g, 2, False)

    def xS_LDSM_16_M88_4(self, w, a, g):
        self._ldsm(w, a, g, 4, False)

    def xS_LDSM_16_MT88_2(self, w, a, g):
        self._ldsm(w, a, g, 2, True)

    def xS_LDSM_16_MT88_4(self, w, a, g):
        self._ldsm(w, a, g, 4, True)

    def xS_I2IP_S8_S32_SAT(self, w, a, g):
        sat = lambda v: np.clip(v.view(np.int32).astype(np.int64), -128, 127) & 0xFF
        b1, b0, old = self.R(w, a[2]), self.R(w, a[3]), self.R(w, a[4])
        res = sat(b0) | (sat(b1) << 8) | ((old.astype(np.int64) & 0xFFFF) << 16)
        self.setr(w, a[1], res & MASK32, g)

    def _h2(self, v):
        return ((v & U32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32),
                (v >> U32(16)).astype(np.uint16).view(np.float16).astype(np.float32))

    def _pk(self, lo, hi):
        return (np.asarray(lo, np.float32).astype(np.float16).view(np.uint16).astype(U32) |
                (np.asarray(hi, np.float32).astype(np.float16).view(np.uint16).astype(U32) << U32(16)))

    def xS_HADD2_R(self, w, a, g):
        x, y = self._h2(self.R(w, a[2])), self._h2(self.R(w, a[3]))
        self.setr(w, a[1], self._pk(x[0] + y[0], x[1] + y[1]), g)

    def xS_HMUL2_R(self, w, a, g):
        x, y = self._h2(self.R(w, a[2])), self._h2(self.R(w, a[3]))
        self.setr(w, a[1], self._pk(x[0] * y[0], x[1] * y[1]), g)

    def xS_HFMA2_R(self, w, a, g):
        x, y, z = self._h2(self.R(w, a[2])), self._h2(self.R(w, a[3])), self._h2(self.R(w, a[4]))
        self.setr(w, a[1], self._pk(x[0] * y[0] + z[0], x[1] * y[1] + z[1]), g)

    def xS_HFMA2_NEGC_R(self, w, a, g):
        x, y, z = self._h2(self.R(w, a[2])), self._h2(self.R(w, a[3])), self._h2(self.R(w, a[4]))
        self.setr(w, a[1], self._pk(x[0] * y[0] - z[0], x[1] * y[1] - z[1]), g)

    def xS_VOTE_ANY(self, w, a, g):
        ps = (self._p(w, a[3]) & g).reshape(self.n, WARP)
        ballot = np.repeat((ps * (U32(1) << np.arange(WARP, dtype=U32))).sum(1, dtype=U32), WARP)
        self.setr(w, a[1], ballot, g)
        self.setp(w, a[2], ballot != 0, g)

    def xS_POPC(self, w, a, g):
        v = self.R(w, a[2])
        self.setr(w, a[1], np.unpackbits(v.view(np.uint8)).reshape(-1, 32).sum(1, dtype=U32), g)

    def xS_LDG_E_STRONG_GPU(self, w, a, g):
        self._ldg(w, a, g, 4, False)
