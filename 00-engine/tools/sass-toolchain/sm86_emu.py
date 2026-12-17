"""sm86_emu.py - run SM86 kernels written with the NASM SASS macros on the CPU,
with IEEE-exact arithmetic and a scoreboard / latency audit of every
instruction they execute.

The instructions are decoded back to the macros that wrote them
(sm86_macros.py), so the emulator runs the bytes that go to the GPU, read
through the macros' encodings, and needs neither a GPU nor nvdisasm.
qwen35-moe/tests/sass_emu.py is the functional emulator over the codec's
instruction text; this one adds the timing model and the audit, which follow
the path a kernel actually takes for given arguments (the static checks in
sass.py verify and dense/audit_sass.py follow every path).

Functional model: one CTA at a time; each warp keeps a PC per lane and runs
the lanes at the lowest PC together; BAR.SYNC waits for every live warp.
FADD/FMUL are float32 (IEEE, round to nearest even, subnormals kept), FFMA is
correctly rounded (one rounding), I2F/F2I/IDP4A/IMMA are exact, MUFU is the
correctly rounded value (the hardware's MUFU approximates it), with subnormal
inputs flushed as the hardware's MUFU does.

Audit: every instruction issues `stall` cycles after the one before. These
are hazards (Hazard is raised at the first, or every one is collected):
  - a fixed-latency result read sooner than its latency after its producer:
    LAT (4) cycles, LAT_SLOW (5) for IMAD.WIDE, I2F and IDP4A, MOV_C0_LAT (6)
    for a MOV from c[0x0] (an A10G read a pointer's high half 4 cycles after
    its MOV from c[0x0] and got the old value), INT_LAT for every
    integer-pipe op when set (6 models SM86's half-rate INT32 datapath; not
    the default). An IMMA/HMMA result read sooner than LAT_TC (24, the
    estimate sass.py verify uses too) is an advisory, not a hazard
  - a predicate read by a guard or a select sooner than 13 cycles after it
    was set (an A10G guarded an IADD3 with the old P2 6 cycles after the FSETP)
  - a stall above 11 without the yield form (ptxas never emits one; an A10G
    ran such code wrong)
  - a variable-latency result read or overwritten before a wait on its write
    scoreboard, or a variable-latency op without a write scoreboard
  - a memory op's source register overwritten before a wait on the op's read
    (or write) scoreboard or a BAR.SYNC: the pipe reads its sources when it
    serves the op, which under load can be any time later (a store's address
    overwritten 21 cycles after its STG broke a kernel on an A10G).
    MEM_READ_WINDOW = N instead allows the overwrite N cycles after the op
  - a wait on a scoreboard set less than 2 cycles before (it may not be set
    yet when the wait is checked; #500)
  - a 2- or 4-register operand that does not start at a multiple of its size
  - a branch that is not uniform over the lanes reaching it (hand-written
    SASS has no BSSY/BSYNC), unless the diverging lanes go to an EXIT

    k = Kernels.from_object("build/kernels_sm86.o")
    mem = Memory(); x = mem.put(np.arange(256, dtype=np.float32))
    k.launch("k_name", grid=(x, y, z), block=256, params=Params().q(0x160, x).bytes(), mem=mem)
"""
import bisect
import os
import re
import struct
import subprocess
import tempfile

import numpy as np

from sm86_macros import MacroTable, ctrl_fields, load_object

HERE = os.path.dirname(os.path.abspath(__file__))
DENSE = os.path.normpath(os.path.join(HERE, "..", "..", "kernels", "sm86", "dense"))
MACRO_FILES = [os.path.join(DENSE, "sass_sm86.inc"), os.path.join(DENSE, "q4k", "sass_q4k_ext.inc")]
# and the macros the kernel files define: every instruction of the dense
# pack (dense/build/kernels_sm86.o) decodes with these
DENSE_MACRO_FILES = MACRO_FILES + [os.path.join(DENSE, "q4k", "kernels_kq_imma_sm86.inc"),
                                   os.path.join(DENSE, "kernels_prefill_sm86.asm"),
                                   os.path.join(DENSE, "kernels_sm86.asm"),
                                   os.path.join(DENSE, "..", "qwen35-moe", "sass_qwen35_ext.inc")]
INC_DIRS = [DENSE + "/", os.path.join(DENSE, "q4k") + "/"]

PARAM_BASE = 0x160
WARP = 32
U32 = np.uint32
MASK32 = 0xFFFFFFFF
LAT = 4                 # fixed-latency results: cycles before a dependent may issue (ALU, FMA)
LAT_SLOW = {"S_IMAD_WIDE_U32_I": 5, "S_IMAD_WIDE_U32_R": 5, "S_I2F_S32": 5, "S_IDP4A_S8": 5}
MOV_C0_LAT = 6          # MOV from c[0x0]
INT_LAT = None          # every integer-pipe op (INT_OPS), when set
INT_OPS = ("S_IMAD", "S_IADD3", "S_ISUB", "S_LOP3", "S_SHF", "S_SHL", "S_IMIN", "S_IMAX", "S_SEL_R", "S_PRMT",
           "S_I2F", "S_IDP4A", "S_POPC", "S_FLO", "S_F16_TO_F32", "S_F32_TO_F16", "S_MOV")
LAT_TC = 24             # IMMA / HMMA results
LAT_PRED_BR = 13        # predicate -> branch / exit / memory guard / barrier
LAT_PRED = 13           # predicate -> ALU guard or select
MEM_READ_WINDOW = None  # None: a memory op's sources wait for its scoreboard; N: N cycles


def latency(n):
    """Cycles before a dependent of this fixed-latency instruction may issue."""
    if "MMA" in n:
        return LAT_TC
    lat = LAT_SLOW.get(n, LAT)
    if n == "S_MOV_C0":
        lat = max(lat, MOV_C0_LAT)
    if INT_LAT is not None and n.startswith(INT_OPS):
        lat = max(lat, INT_LAT)
    return lat


class Hazard(Exception):
    pass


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
    PAGE = 1 << 16

    def __init__(self):
        self.pages = {}
        self.top = 0x7F0000000000

    def alloc(self, nbytes, align=256):
        self.top = (self.top + align - 1) & ~(align - 1)
        va = self.top
        self.top += max(nbytes, 1) + 4096
        return va

    def _page(self, p):
        pg = self.pages.get(p)
        if pg is None:
            pg = self.pages[p] = bytearray(self.PAGE)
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
        with open(os.path.join(d, "k.bin"), "rb") as fh:
            code = fh.read()
        syms = {}
        with open(mp) as fh:
            lines = fh.read().splitlines()
        for line in lines:
            m = re.match(r"\s*([0-9A-F]+)\s+([0-9A-F]+)\s+(\S+)\s*$", line)
            if m:
                syms[m[3]] = int(m[1], 16)
        return code, syms


class Kernels:
    """collect=True records every hazard in .hazards ({(pc, text): line})
    instead of raising at the first; .advisories collects the advisories
    either way."""

    def __init__(self, code, syms, macro_files=None, collect=False):
        self.table = MacroTable(macro_files or MACRO_FILES)
        self.code = {i.pc: i for i in self.table.decode_image(code)}
        self.syms = syms
        self.rsyms = sorted((o, n) for n, o in syms.items())
        bad = [i for i in self.code.values() if i.name == "?"]
        self.unknown = {i.pc for i in bad}
        self.collect = collect
        self.hazards = {}
        self.advisories = {}

    @classmethod
    def from_object(cls, path, macro_files=None, collect=False):
        """The .rodata kernels of a NASM elf64 object."""
        code, syms = load_object(path)
        return cls(code, syms, macro_files, collect)

    def launch(self, name, grid, block, params, mem, shmem=0x400, regs=255, ctas=None, audit=True):
        gx, gy, gz = (tuple(grid) + (1, 1))[:3]
        bx = block if isinstance(block, int) else block[0]
        cbuf = bytearray(0x1000)
        cbuf[PARAM_BASE:PARAM_BASE + len(params)] = params
        entry = self.syms[name]
        order = ctas if ctas is not None else [(x, y, z) for z in range(gz) for y in range(gy) for x in range(gx)]
        stats = {"insns": 0, "cycles": 0}
        for cta in order:
            c = Cta(self, entry, cta, bx, bytes(cbuf), mem, shmem, regs, audit)
            c.run()
            stats["insns"] += c.steps
            stats["cycles"] = max(stats["cycles"], c.max_cycle())
        return stats

    def sym_of(self, pc):
        """KERNEL+OFFSET of an image offset (the nearest symbol at or before it
        that is not a macro-local label), and the nearest label if another."""
        i = bisect.bisect_right(self.rsyms, (pc, "\uffff")) - 1
        if i < 0:
            return "?"
        near = self.rsyms[i]
        while i >= 0 and self.rsyms[i][1].startswith(".."):
            i -= 1
        if i < 0:
            return "%s+%#x" % (near[1], pc - near[0])
        o, n = self.rsyms[i]
        out = "%s+%#x" % (n, pc - o)
        return out if near[1] == n else "%s (%s+%#x)" % (out, near[1], pc - near[0])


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
    def __init__(self, wid, nthreads, regs):
        self.wid = wid
        self.r = np.zeros((256, WARP), U32)
        self.p = np.zeros((8, WARP), bool)
        self.p[7] = True
        self.pc = np.zeros(WARP, np.int64)
        self.live = np.zeros(WARP, bool)
        self.live[:nthreads] = True
        self.at_bar = np.zeros(WARP, bool)
        # audit state
        self.cycle = 0
        self.ready = {}         # reg -> [(cycle its fixed-latency value is ready, producer, lanes)]
        self.pend = {}          # reg -> [(write scoreboard of a pending variable-latency value, lanes)]
        self.rdpend = {}        # reg -> [(scoreboards or None, until cycle, lanes)] of memory ops reading it
        self.pready = {}        # pred -> cycle ready
        self.sb_set = {}        # scoreboard -> cycle it was last set
        self.origin = {}        # ("r"|"p"|"sb"|"rd", n) -> (pc, name) of what set it, for the messages
        self.regs = regs


VAR_PREFIX = ("S_S2R", "S_LDG", "S_LDS", "S_LDSM", "S_SHFL", "S_MUFU", "S_F2I", "S_ATOMG", "S_POPC")
MEM_PREFIX = ("S_LDG", "S_STG", "S_LDS", "S_STS", "S_LDSM", "S_ATOMG", "S_SHFL")
BR_GUARD = ("S_BRA", "S_EXIT", "S_BAR_SYNC")


def _rz(r):
    return r == 255


class Cta:
    def __init__(self, k, entry, ctaid, block, cbuf, mem, shmem, regs, audit):
        self.k, self.ctaid, self.cbuf, self.mem = k, ctaid, cbuf, mem
        self.smem = bytearray(shmem)
        self.block = block
        self.audit = audit
        nw = (block + WARP - 1) // WARP
        self.warps = []
        for w in range(nw):
            wp = Warp(w, min(WARP, block - w * WARP), regs)
            wp.pc[:] = entry
            self.warps.append(wp)
        self.steps = 0

    def max_cycle(self):
        return max(w.cycle for w in self.warps)

    # ------------------------------------------------------------------ run
    def run(self):
        while True:
            progressed = False
            for w in self.warps:
                while self.step(w):
                    progressed = True
            alive = [w for w in self.warps if w.live.any()]
            if not alive:
                return
            if all((w.at_bar | ~w.live).all() for w in alive):
                cyc = max(w.cycle for w in alive)
                for w in alive:
                    w.at_bar[:] = False
                    w.pc[w.live] += 16
                    w.cycle = cyc
                    # the barrier completes once every warp's earlier memory
                    # ops are performed (their sources read)
                    w.rdpend.clear()
                continue
            if not progressed:
                raise RuntimeError("CTA %s deadlock" % (self.ctaid,))

    def step(self, w):
        runnable = w.live & ~w.at_bar
        if not runnable.any():
            return False
        pc = int(w.pc[runnable].min())
        mask = runnable & (w.pc == pc)
        ins = self.k.code.get(pc)
        if ins is None or ins.name == "?":
            raise RuntimeError("CTA %s: no known instruction at %#x" % (self.ctaid, pc))
        self.steps += 1
        if self.steps > 200_000_000:
            raise RuntimeError("step limit")
        g = mask.copy()
        if ins.pred != 7:
            pv = w.p[ins.pred & 7].copy()
            if ins.pred & 8:
                pv = ~pv
            g &= pv
        # an instruction its guard turns off in every lane writes nothing:
        # its registers take no part in the audit (role-split warps)
        lanes = int(np.packbits(g, bitorder="little").view(np.uint32)[0]) if self.audit else 0
        try:
            if self.audit:
                try:
                    self.audit_pre(w, ins, lanes)
                except Hazard as e:
                    if not self.k.collect:
                        raise
                    self.k.hazards.setdefault((pc, str(e)), "%s at %#x (%s): %s" % (self.sym_of(pc), pc, ins.name, e))
            r = self.exec(w, ins, g, mask)
            if self.audit and lanes:
                self.audit_post(w, ins, lanes)
            elif self.audit:
                w.cycle += max(ctrl_fields(ins.ctrl)[0], 1)
        except Hazard as e:
            raise Hazard("%s at %#x (%s %s): %s" % (self.sym_of(pc), pc, ins.name, ins.args, e)) from None
        except Exception as e:
            raise RuntimeError("%s at %#x (%s %s): %r" % (self.sym_of(pc), pc, ins.name, ins.args, e)) from e
        nxt = pc + 16
        if r == "bar":
            w.at_bar |= g
            w.pc[mask & ~g] = nxt
            return True
        if isinstance(r, tuple) and r[0] == "bra":
            tgt = self.k.code.get(r[1])
            if (self.audit and g.any() and not (g == mask).all()
                    and not (tgt is not None and tgt.name == "S_EXIT" and tgt.pred == 7)):
                # hand-written SASS has no BSSY/BSYNC: a branch must be uniform
                # over the lanes that reach it (lanes may only leave by EXIT)
                raise Hazard("%s at %#x: divergent branch" % (self.sym_of(pc), pc))
            w.pc[g] = r[1]
            w.pc[mask & ~g] = nxt
            return True
        if r == "exit":
            w.live &= ~g
            w.pc[mask & ~g] = nxt
            return True
        w.pc[mask] = nxt
        return True

    def sym_of(self, pc):
        return self.k.sym_of(pc)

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
        if n in ("S_S2R", "S_MOV_C0", "S_MOV_I"):
            return [(a[1], 1)], [], None, None
        if n == "S_MOV_R":
            return [(a[1], 1)], [(a[2], 1)], None, None
        if n in ("S_SEL_R", "S_FSEL_R"):
            return [(a[1], 1)], [(a[2], 1), (a[3], 1)], None, a[4]
        if n in ("S_IADD3_R", "S_IMAD_R", "S_IDP4A_S8", "S_FFMA_R", "S_FFMA_NEGA_R", "S_FFMA_NEGC_R",
                 "S_LOP3_3R", "S_I2IP_S8_S32_SAT"):
            return [(a[1], 1)], [(a[2], 1), (a[3], 1), (a[4], 1)], None, None
        if n == "S_SHF_L_U32_R":
            return [(a[1], 1)], [(a[2], 1), (a[3], 1)], None, None
        if n in ("S_IADD3_I", "S_IMAD_I", "S_FFMA_I", "S_LOP3_3I", "S_PRMT_I", "S_SHF_R_U32_2R"):
            return [(a[1], 1)], [(a[2], 1), (a[4], 1)], None, None
        if n in ("S_ISUB_R", "S_LOP3_R", "S_FADD_R", "S_FSUB_R", "S_FMUL_R", "S_FMAX_R", "S_FMIN_R",
                 "S_FMAX_ABS_R", "S_F32_TO_F16_PACK", "S_HADD2_R", "S_HMUL2_R"):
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
        if n == "S_ATOMG_E_INC_STRONG_GPU":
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

    # Pending state is kept per register with the lanes it covers (an int
    # mask): a write under a guard disjoint from a pending load's (the lanes a
    # @P0 LDG skipped, zeroed under @!P0) is no hazard.
    #   w.ready[r]  [(cycle, producer, lanes)]  fixed-latency results not ready yet
    #   w.pend[r]   [(scoreboard, lanes)]  variable-latency results not waited on
    #   w.rdpend[r] [(scoreboards or None, until cycle, lanes)]  memory ops that may still read r:
    #               until a wait on one of their scoreboards, MEM_READ_WINDOW cycles, or a BAR.SYNC
    def audit_pre(self, w, ins, lanes):
        """Every hazard of this instruction, raised as one. Advisories (an
        IMMA/HMMA result read inside LAT_TC, an estimate) go to
        Kernels.advisories instead."""
        found, notes = [], []
        self.check_pre(w, ins, lanes, found, notes)
        for m in dict.fromkeys(notes):
            self.k.advisories.setdefault((ins.pc, m), "%s at %#x (%s): %s" % (self.sym_of(ins.pc), ins.pc, ins.name, m))
        if found:
            raise Hazard("; ".join(dict.fromkeys(found)))

    def check_pre(self, w, ins, lanes, found, notes):
        stall, yld, wr, rd, wait = ctrl_fields(ins.ctrl)
        if stall > 11 and yld:
            # the encoded bit is no-yield: CTRL_YLD / CTRL_WAIT_YLD for long stalls
            found.append("stall %d without yield" % stall)
        # a 2- or 4-register operand (64/128-bit memory ops, IMMA/HMMA
        # fragments, LDSM) starts at a multiple of its size (the GPU stops the
        # warp with "Misaligned Register")
        dsts, srcs, pd, ps = self.regs_of(ins)
        for r, k in dsts + srcs:
            if r is not None and not _rz(r) and k > 1 and r % k:
                found.append("R%d: a %d-register operand must start at a multiple of %d" % (r, k, k))
        for s in range(6):
            if wait >> s & 1:
                if s in w.sb_set and w.cycle - w.sb_set[s] < 2:
                    found.append("waits on scoreboard %d set %d cycle(s) before%s"
                                 % (s, w.cycle - w.sb_set[s], self.by(w, "sb", s)))
                for d in (w.pend, w.rdpend):
                    for r in list(d):
                        d[r] = [e for e in d[r] if e[0] is None or (s != e[0] if d is w.pend else s not in e[0])]
                        if not d[r]:
                            del d[r]
        if not lanes:
            return
        n = ins.name
        if ins.pred != 7:
            p = ins.pred & 7
            need = LAT_PRED_BR if (n in BR_GUARD or n.startswith(MEM_PREFIX)) else LAT_PRED
            if p in w.pready and w.cycle - w.pready[p] < need:
                found.append("guard P%d set %d cycles before (needs %d)%s"
                             % (p, w.cycle - w.pready[p], need, self.by(w, "p", p)))
        if ps is not None and (ps & 7) != 7:
            p = ps & 7
            if p in w.pready and w.cycle - w.pready[p] < LAT_PRED:
                found.append("predicate P%d read %d cycles after it was set%s"
                             % (p, w.cycle - w.pready[p], self.by(w, "p", p)))
        for r in self.expand(srcs):
            for sb, ln in w.pend.get(r, ()):
                if ln & lanes:
                    found.append("R%d read before a wait on scoreboard %d%s" % (r, sb, self.by(w, "r", r)))
            for cyc, src, ln in w.ready.get(r, ()):
                if cyc > w.cycle and ln & lanes:
                    (notes if "MMA" in src else found).append(
                        "R%d read %d cycle(s) early%s" % (r, cyc - w.cycle, self.by(w, "r", r)))
        for r in self.expand(dsts):
            for sb, ln in w.pend.get(r, ()):
                if ln & lanes:
                    found.append("R%d overwritten before a wait on scoreboard %d%s" % (r, sb, self.by(w, "r", r)))
            for sb, until, ln in w.rdpend.get(r, ()):
                if ln & lanes and w.cycle < until:
                    found.append("R%d overwritten while a memory op may still read it (%s)%s"
                                 % (r, "scoreboard %s" % ",".join(map(str, sorted(sb))) if sb else "no scoreboard",
                                    self.by(w, "rd", r)))

    @staticmethod
    def by(w, kind, n):
        o = w.origin.get((kind, n))
        return " (%s at %#x)" % (o[1], o[0]) if o else ""

    def audit_post(self, w, ins, lanes):
        stall, yld, wr, rd, wait = ctrl_fields(ins.ctrl)
        n = ins.name
        dsts, srcs, pd, ps = self.regs_of(ins)
        dl = self.expand(dsts)
        var = n.startswith(VAR_PREFIX)
        if var and dl and wr == 7:
            raise Hazard("variable-latency result without a write scoreboard")
        here = (ins.pc, n)
        if wr != 7:
            w.sb_set[wr] = w.cycle
            w.origin[("sb", wr)] = here
        if rd != 7:
            w.sb_set[rd] = w.cycle
            w.origin[("sb", rd)] = here
        keep = ~lanes
        for r in dl:
            # this write replaces what was pending in its lanes
            for d in (w.pend, w.ready, w.rdpend):
                if r in d:
                    d[r] = [e[:-1] + (e[-1] & keep,) for e in d[r] if e[-1] & keep]
            w.origin[("r", r)] = here
            if var:
                w.pend.setdefault(r, []).append((wr, lanes))
            else:
                w.ready.setdefault(r, []).append((w.cycle + latency(n), n, lanes))
        if pd is not None and pd != 7:
            w.pready[pd] = w.cycle
            w.origin[("p", pd)] = here
        if n.startswith(MEM_PREFIX) or "MMA" in n:
            sbs = frozenset(x for x in (rd, wr if var else 7) if x != 7) or None
            window = 8 if "MMA" in n else MEM_READ_WINDOW if MEM_READ_WINDOW is not None else 1 << 40
            for r in self.expand(srcs):
                if r in dl:
                    continue
                w.origin[("rd", r)] = here
                w.rdpend.setdefault(r, []).append((sbs, w.cycle + window, lanes))
        w.cycle += max(stall, 1)
        if self.steps % 4096 == 0:
            self.prune(w)

    @staticmethod
    def prune(w):
        """Drop expired fixed-latency and window entries."""
        for r in list(w.ready):
            w.ready[r] = [e for e in w.ready[r] if e[0] > w.cycle]
            if not w.ready[r]:
                del w.ready[r]
        for r in list(w.rdpend):
            w.rdpend[r] = [e for e in w.rdpend[r] if e[1] > w.cycle]
            if not w.rdpend[r]:
                del w.rdpend[r]

    # ------------------------------------------------------------ execution
    def R(self, w, r):
        if r is None or _rz(r):
            return np.zeros(WARP, U32)
        return w.r[r].copy()

    def F(self, w, r):
        return f32(self.R(w, r))

    def setr(self, w, r, val, g):
        if r is None or _rz(r):
            return
        w.r[r] = np.where(g, np.asarray(val).astype(np.int64).astype(np.uint64).astype(U32)
                          if np.asarray(val).dtype != U32 else val, w.r[r])

    def setf(self, w, r, val, g):
        self.setr(w, r, u32(np.asarray(val, np.float32)), g)

    def R64(self, w, r):
        if _rz(r):
            return np.zeros(WARP, np.uint64)
        return w.r[r].astype(np.uint64) | (w.r[r + 1].astype(np.uint64) << np.uint64(32))

    def exec(self, w, ins, g, mask):
        n, a = ins.name, ins.args
        if n in ("S_NOP", "S_CCTL_IVALL", "S_MEMBAR_ALL_GPU", "S_ERRBAR", "S_CGAERRBAR"):
            return None
        if n == "S_EXIT":
            return "exit"
        if n == "S_BRA":
            return ("bra", ins.target)
        if n == "S_BAR_SYNC":
            if not (g == mask).all():
                raise RuntimeError("predicated BAR")
            return "bar"
        if not g.any() and not n.startswith(("S_IMMA", "S_HMMA", "S_LDSM")):
            return None
        fn = getattr(self, "x" + n, None)
        if fn is None:
            raise NotImplementedError(n)
        fn(w, a, g)
        return None

    # integer
    def xS_S2R(self, w, a, g):
        sr = a[2]
        lane = np.arange(WARP, dtype=U32)
        if sr == 0x21:
            v = lane + U32(w.wid * WARP)
        elif sr == 0x00:
            v = lane
        elif sr in (0x25, 0x26, 0x27):
            v = np.full(WARP, self.ctaid[sr - 0x25], U32)
        elif sr in (0x22, 0x23):
            v = np.zeros(WARP, U32)
        else:
            raise NotImplementedError("S2R %#x" % sr)
        self.setr(w, a[1], v, g)

    def xS_MOV_C0(self, w, a, g):
        self.setr(w, a[1], np.full(WARP, struct.unpack_from("<I", self.cbuf, a[2])[0], U32), g)

    def xS_MOV_I(self, w, a, g):
        self.setr(w, a[1], np.full(WARP, a[2], U32), g)

    def xS_MOV_R(self, w, a, g):
        self.setr(w, a[1], self.R(w, a[2]), g)

    def _p(self, w, ps):
        v = w.p[ps & 7].copy()
        return ~v if ps & 8 else v

    def xS_SEL_R(self, w, a, g):
        self.setr(w, a[1], np.where(self._p(w, a[4]), self.R(w, a[2]), self.R(w, a[3])), g)

    xS_FSEL_R = xS_SEL_R

    def xS_IADD3_R(self, w, a, g):
        v = self.R(w, a[2]).astype(np.uint64) + self.R(w, a[3]) + self.R(w, a[4])
        self.setr(w, a[1], (v & np.uint64(MASK32)).astype(U32), g)

    def xS_IADD3_I(self, w, a, g):
        v = self.R(w, a[2]).astype(np.uint64) + np.uint64(a[3]) + self.R(w, a[4])
        self.setr(w, a[1], (v & np.uint64(MASK32)).astype(U32), g)

    def xS_ISUB_R(self, w, a, g):
        v = self.R(w, a[2]).astype(np.int64) - self.R(w, a[3]).astype(np.int64)
        self.setr(w, a[1], (v & MASK32).astype(U32), g)

    def xS_IMAD_R(self, w, a, g):
        v = self.R(w, a[2]).astype(np.uint64) * self.R(w, a[3]).astype(np.uint64) + self.R(w, a[4])
        self.setr(w, a[1], (v & np.uint64(MASK32)).astype(U32), g)

    def xS_IMAD_I(self, w, a, g):
        v = self.R(w, a[2]).astype(np.uint64) * np.uint64(a[3]) + self.R(w, a[4])
        self.setr(w, a[1], (v & np.uint64(MASK32)).astype(U32), g)

    def _wide(self, w, d, x, g):
        self.setr(w, d, (x & np.uint64(MASK32)).astype(U32), g)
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
        if (sh > 31).any():
            raise RuntimeError("SHF.L.U32 by %d" % int(sh.max()))
        self.setr(w, a[1], self.R(w, a[2]) << sh, g)

    def xS_SHF_R_U32_2R(self, w, a, g):
        x = self.R(w, a[2]).astype(np.uint64) | (self.R(w, a[4]).astype(np.uint64) << np.uint64(32))
        self.setr(w, a[1], ((x >> np.uint64(a[3] & 31)) & np.uint64(MASK32)).astype(U32), g)

    @staticmethod
    def _lop(av, bv, cv, lut):
        res = np.zeros(WARP, U32)
        for i in range(8):
            if lut >> i & 1:
                res |= (av if i & 4 else ~av) & (bv if i & 2 else ~bv) & (cv if i & 1 else ~cv)
        return res

    def xS_LOP3_I(self, w, a, g):
        self.setr(w, a[1], self._lop(self.R(w, a[2]), np.full(WARP, a[3], U32), np.zeros(WARP, U32), a[4]), g)

    def xS_LOP3_R(self, w, a, g):
        self.setr(w, a[1], self._lop(self.R(w, a[2]), self.R(w, a[3]), np.zeros(WARP, U32), a[4]), g)

    def xS_LOP3_3I(self, w, a, g):
        self.setr(w, a[1], self._lop(self.R(w, a[2]), np.full(WARP, a[3], U32), self.R(w, a[4]), a[5]), g)

    def xS_LOP3_3R(self, w, a, g):
        self.setr(w, a[1], self._lop(self.R(w, a[2]), self.R(w, a[3]), self.R(w, a[4]), a[5]), g)

    def xS_PRMT_I(self, w, a, g):
        x = self.R(w, a[2]).astype(np.uint64) | (self.R(w, a[4]).astype(np.uint64) << np.uint64(32))
        sel = a[3]
        res = np.zeros(WARP, np.uint64)
        for i in range(4):
            s = (sel >> (4 * i)) & 15
            byte = (x >> np.uint64((s & 7) * 8)) & np.uint64(0xFF)
            if s & 8:
                byte = np.where(byte & np.uint64(0x80), np.uint64(0xFF), np.uint64(0))
            res |= byte << np.uint64(8 * i)
        self.setr(w, a[1], res.astype(U32), g)

    def xS_IDP4A_S8(self, w, a, g):
        av = self.R(w, a[2]).view(np.int8).reshape(WARP, 4).astype(np.int64)
        bv = self.R(w, a[3]).view(np.int8).reshape(WARP, 4).astype(np.int64)
        c = self.R(w, a[4]).view(np.int32).astype(np.int64)
        self.setr(w, a[1], ((av * bv).sum(1) + c) & MASK32, g)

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
            x, b = x.view(np.int32), np.asarray(b, U32).view(np.int32)
        r = self.CMP[a[1]](x, b)
        if a[2] != 7:
            w.p[a[2]] = np.where(g, r, w.p[a[2]])

    def xS_ISETP_U32_R(self, w, a, g):
        self._isetp(w, a, g, self.R(w, a[4]), False)

    def xS_ISETP_U32_I(self, w, a, g):
        self._isetp(w, a, g, np.full(WARP, a[4], U32), False)

    def xS_ISETP_S32_R(self, w, a, g):
        self._isetp(w, a, g, self.R(w, a[4]), True)

    def xS_ISETP_S32_I(self, w, a, g):
        self._isetp(w, a, g, np.full(WARP, a[4], U32), True)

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
            self.setf(w, a[1], self.F(w, a[2]) + f32(np.full(WARP, a[3], U32)), g)

    def xS_FMUL_R(self, w, a, g):
        with np.errstate(all="ignore"):
            self.setf(w, a[1], self.F(w, a[2]) * self.F(w, a[3]), g)

    def xS_FMUL_I(self, w, a, g):
        with np.errstate(all="ignore"):
            self.setf(w, a[1], self.F(w, a[2]) * f32(np.full(WARP, a[3], U32)), g)

    def xS_FFMA_R(self, w, a, g):
        self.setf(w, a[1], fma32(self.F(w, a[2]), self.F(w, a[3]), self.F(w, a[4])), g)

    def xS_FFMA_I(self, w, a, g):
        self.setf(w, a[1], fma32(self.F(w, a[2]), f32(np.full(WARP, a[3], U32)), self.F(w, a[4])), g)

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
        if a[2] != 7:
            w.p[a[2]] = np.where(g, r, w.p[a[2]])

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
        self.setf(w, a[2], y.astype(np.float32), g)

    # shuffles
    def xS_SHFL_BFLY(self, w, a, g):
        v = self.R(w, a[2])
        src = np.arange(WARP) ^ (a[3] & 31)
        self.setr(w, a[1], v[src], g)

    def xS_SHFL_IDX(self, w, a, g):
        v = self.R(w, a[2])
        self.setr(w, a[1], v[np.full(WARP, a[3] & 31)], g)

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

    def _ld_lane(self, w, d, lane, raw, n, signed):
        if n >= 4:
            for i in range(n // 4):
                w.r[d + i, lane] = struct.unpack_from("<I", raw, 4 * i)[0]
        else:
            w.r[d, lane] = int.from_bytes(raw, "little", signed=signed) & MASK32

    def _ldg(self, w, a, g, n, signed):
        base = self.R64(w, a[2])
        off = a[3] if a[3] < (1 << 23) else a[3] - (1 << 24)
        for lane in np.nonzero(g)[0]:
            va = int(base[lane]) + off
            if va % n:
                raise RuntimeError("misaligned load %#x" % va)
            if not _rz(a[1]):
                self._ld_lane(w, a[1], lane, self.mem.read(va, n), n, signed)

    def _stg(self, w, a, g, n):
        base = self.R64(w, a[1])
        off = a[2] if a[2] < (1 << 23) else a[2] - (1 << 24)
        for lane in np.nonzero(g)[0]:
            va = int(base[lane]) + off
            if va % n:
                raise RuntimeError("misaligned store %#x" % va)
            self.mem.write(va, self._st_bytes(w, a[3], lane, n))

    def _st_bytes(self, w, s, lane, n):
        if _rz(s):
            return bytes(n)
        if n >= 4:
            return b"".join(struct.pack("<I", int(w.r[s + i, lane])) for i in range(n // 4))
        return int(w.r[s, lane] & ((1 << (8 * n)) - 1)).to_bytes(n, "little")

    def _lds(self, w, a, g, n):
        base = self.R(w, a[2])
        for lane in np.nonzero(g)[0]:
            sa = (int(base[lane]) + a[3]) & 0xFFFFFF
            if sa % n or sa + n > len(self.smem):
                raise RuntimeError("bad LDS %#x" % sa)
            if not _rz(a[1]):
                self._ld_lane(w, a[1], lane, bytes(self.smem[sa:sa + n]), n, False)

    def _sts(self, w, a, g, n):
        base = self.R(w, a[1])
        for lane in np.nonzero(g)[0]:
            sa = (int(base[lane]) + a[2]) & 0xFFFFFF
            if sa % n or sa + n > len(self.smem):
                raise RuntimeError("bad STS %#x" % sa)
            self.smem[sa:sa + n] = self._st_bytes(w, a[3], lane, n)

    def __getattr__(self, name):
        if name.startswith("xS_LDG"):
            n = self._nb(name)
            return lambda w, a, g: self._ldg(w, a, g, n, "_S8" in name)
        if name.startswith("xS_STG"):
            n = self._nb(name)
            return lambda w, a, g: self._stg(w, a, g, n)
        if name.startswith("xS_LDS") and not name.startswith("xS_LDSM"):
            n = self._nb(name)
            return lambda w, a, g: self._lds(w, a, g, n)
        if name.startswith("xS_STS"):
            n = self._nb(name)
            return lambda w, a, g: self._sts(w, a, g, n)
        raise AttributeError(name)

    def xS_ATOMG_E_INC_STRONG_GPU(self, w, a, g):
        base = self.R64(w, a[2])
        b = self.R(w, a[3])
        for lane in np.nonzero(g)[0]:
            va = int(base[lane])
            old = struct.unpack("<I", self.mem.read(va, 4))[0]
            new = 0 if old >= int(b[lane]) else old + 1
            self.mem.write(va, struct.pack("<I", new))
            if not _rz(a[1]):
                w.r[a[1], lane] = old

    def xS_IMMA_16832_S8(self, w, a, g):
        if not g[w.live].all():
            raise RuntimeError("IMMA needs the full warp")
        d, ra, rb, rc = a[1], a[2], a[3], a[4]
        A = np.zeros((16, 32), np.int64)
        B = np.zeros((32, 8), np.int64)
        C = np.zeros((16, 8), np.int64)

        def b4(v):
            return list(np.array([int(v)], U32).view(np.int8).astype(np.int64))
        for lane in range(WARP):
            gq, t = lane >> 2, lane & 3
            for i, (r, cc) in enumerate([(gq, 4 * t), (gq + 8, 4 * t), (gq, 4 * t + 16), (gq + 8, 4 * t + 16)]):
                A[r, cc:cc + 4] = b4(w.r[ra + i, lane])
            for i, k in enumerate([4 * t, 4 * t + 16]):
                B[k:k + 4, gq] = b4(w.r[rb + i, lane])
            if not _rz(rc):
                for i, (r, cc) in enumerate([(gq, 2 * t), (gq, 2 * t + 1), (gq + 8, 2 * t), (gq + 8, 2 * t + 1)]):
                    C[r, cc] = int(np.array([w.r[rc + i, lane]], U32).view(np.int32)[0])
        D = A @ B + C
        for lane in range(WARP):
            gq, t = lane >> 2, lane & 3
            for i, (r, cc) in enumerate([(gq, 2 * t), (gq, 2 * t + 1), (gq + 8, 2 * t), (gq + 8, 2 * t + 1)]):
                w.r[d + i, lane] = int(D[r, cc]) & MASK32

    # ------------------------------------------------------------ half precision, tensor cores, LDSM
    @staticmethod
    def _f16pair(v):
        v = np.uint32(v)
        return (np.array([v & 0xFFFF], np.uint16).view(np.float16)[0].astype(np.float64),
                np.array([v >> 16], np.uint16).view(np.float16)[0].astype(np.float64))

    def xS_IMMA_16816_S8(self, w, a, g):
        if not g[w.live].all():
            raise RuntimeError("IMMA needs the full warp")
        d, ra, rb, rc = a[1], a[2], a[3], a[4]
        A = np.zeros((16, 16), np.int64)
        B = np.zeros((16, 8), np.int64)
        C = np.zeros((16, 8), np.int64)
        b4 = lambda v: np.array([int(v)], U32).view(np.int8).astype(np.int64)
        for lane in range(WARP):
            gq, t = lane >> 2, lane & 3
            A[gq, 4 * t:4 * t + 4] = b4(w.r[ra, lane])
            A[gq + 8, 4 * t:4 * t + 4] = b4(w.r[ra + 1, lane])
            B[4 * t:4 * t + 4, gq] = b4(w.r[rb, lane])
            if not _rz(rc):
                for i, (r, cc) in enumerate([(gq, 2 * t), (gq, 2 * t + 1), (gq + 8, 2 * t), (gq + 8, 2 * t + 1)]):
                    C[r, cc] = int(np.array([w.r[rc + i, lane]], U32).view(np.int32)[0])
        D = A @ B + C
        for lane in range(WARP):
            gq, t = lane >> 2, lane & 3
            for i, (r, cc) in enumerate([(gq, 2 * t), (gq, 2 * t + 1), (gq + 8, 2 * t), (gq + 8, 2 * t + 1)]):
                w.r[d + i, lane] = int(D[r, cc]) & MASK32

    def xS_HMMA_16816_F32(self, w, a, g):
        if not g[w.live].all():
            raise RuntimeError("HMMA needs the full warp")
        d, ra, rb, rc = a[1], a[2], a[3], a[4]
        A = np.zeros((16, 16))
        B = np.zeros((16, 8))
        C = np.zeros((16, 8))
        for lane in range(WARP):
            gq, t = lane >> 2, lane & 3
            for i, (r, cc) in enumerate([(gq, 2 * t), (gq + 8, 2 * t), (gq, 2 * t + 8), (gq + 8, 2 * t + 8)]):
                A[r, cc], A[r, cc + 1] = self._f16pair(w.r[ra + i, lane])
            for i, k in enumerate([2 * t, 2 * t + 8]):
                B[k, gq], B[k + 1, gq] = self._f16pair(w.r[rb + i, lane])
            if not _rz(rc):
                for i, (r, cc) in enumerate([(gq, 2 * t), (gq, 2 * t + 1), (gq + 8, 2 * t), (gq + 8, 2 * t + 1)]):
                    C[r, cc] = f32(np.array([w.r[rc + i, lane]], U32))[0]
        D = (A @ B + C).astype(np.float32)
        for lane in range(WARP):
            gq, t = lane >> 2, lane & 3
            for i, (r, cc) in enumerate([(gq, 2 * t), (gq, 2 * t + 1), (gq + 8, 2 * t), (gq + 8, 2 * t + 1)]):
                w.r[d + i, lane] = u32(np.array([D[r, cc]], np.float32))[0]

    def xS_HMMA_1684_TF32(self, w, a, g):
        if not g[w.live].all():
            raise RuntimeError("HMMA needs the full warp")
        d, ra, rb, rc = a[1], a[2], a[3], a[4]
        A = np.zeros((16, 4))
        B = np.zeros((4, 8))
        C = np.zeros((16, 8))
        tf = lambda v: f32(np.array([int(v) & 0xFFFFE000], U32))[0]
        for lane in range(WARP):
            gq, t = lane >> 2, lane & 3
            A[gq, t] = tf(w.r[ra, lane])
            A[gq + 8, t] = tf(w.r[ra + 1, lane])
            B[t, gq] = tf(w.r[rb, lane])
            for i, (r, cc) in enumerate([(gq, 2 * t), (gq, 2 * t + 1), (gq + 8, 2 * t), (gq + 8, 2 * t + 1)]):
                C[r, cc] = f32(np.array([w.r[rc + i, lane]], U32))[0]
        D = (A @ B + C).astype(np.float32)
        for lane in range(WARP):
            gq, t = lane >> 2, lane & 3
            for i, (r, cc) in enumerate([(gq, 2 * t), (gq, 2 * t + 1), (gq + 8, 2 * t), (gq + 8, 2 * t + 1)]):
                w.r[d + i, lane] = u32(np.array([D[r, cc]], np.float32))[0]

    def _ldsm(self, w, a, g, cnt, trans):
        if not g[w.live].all():
            raise RuntimeError("LDSM needs the full warp")
        base = self.R(w, a[2])
        addr = (base.astype(np.int64) + a[3]) & 0xFFFFFF
        d = a[1]
        for i in range(cnt):
            for lane in range(WARP):
                if trans:
                    r0, col = 2 * (lane & 3), lane >> 2
                    lo = struct.unpack_from("<H", self.smem, int(addr[8 * i + r0]) + 2 * col)[0]
                    hi = struct.unpack_from("<H", self.smem, int(addr[8 * i + r0 + 1]) + 2 * col)[0]
                    w.r[d + i, lane] = lo | (hi << 16)
                else:
                    sa = int(addr[8 * i + (lane >> 2)]) + 4 * (lane & 3)
                    w.r[d + i, lane] = struct.unpack_from("<I", self.smem, sa)[0]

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
        ps = self._p(w, a[3]) & g
        ballot = 0
        for lane in np.nonzero(ps)[0]:
            ballot |= 1 << int(lane)
        self.setr(w, a[1], np.full(WARP, ballot, U32), g)
        if a[2] != 7:
            w.p[a[2]] = np.where(g, ballot != 0, w.p[a[2]])

    def xS_POPC(self, w, a, g):
        v = self.R(w, a[2])
        self.setr(w, a[1], np.array([bin(int(x)).count("1") for x in v], U32), g)

    def xS_LDG_E_STRONG_GPU(self, w, a, g):
        self._ldg(w, a, g, 4, False)
