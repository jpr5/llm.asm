"""A wave32 RDNA3 emulator for the gfx11 kernels' instruction records, for
the CPU-side tests (no RDNA3 emulator exists to borrow).

It runs what isarec.assemble returns: the kernel's records (instruction,
typed operands) at their code offsets, against a flat memory, with the
semantics below written from the RDNA3 ISA guide. Its value is twofold:
the kernels' arithmetic is checked byte for byte against the contract's
reference (tests/exact/ref) without a GPU, and it audits what a GPU would
punish silently:

- a VGPR or SGPR read (or overwritten) while a load into it is still in
  flight, i.e. before the s_waitcnt that retires it (vmcnt: global loads in
  order; lgkmcnt: LDS in order, scalar loads out of order);
- a wave reading LDS another wave writes without an s_barrier between
  (waves run in a chosen order between barriers; tests run both orders);
- a VALU reading the result of a transcendental (v_rcp, v_sqrt, v_exp, ...)
  with fewer than six VALU between and no s_waitcnt_depctr (gfx11 only:
  LLVM's VALUTransUseHazard);
- an access outside the buffers the test allocated.

What it does not model: timing, caches, the hardware's own approximations
(v_rcp_f32, v_sqrt_f32, v_exp_f32 and friends are computed correctly
rounded, or off by one ulp with Emu(perturb=True) to check that a
sequence's result does not depend on them), and gfx11's instruction
hazards that need s_nop or s_delay_alu (none of the kernels rely on any).
"""
import os
import struct
import sys

import numpy as np

import fp
import isarec

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "scripts", "gpu", "xemu"))
import cover  # noqa: E402

MASK32 = 0xffffffff
TRANS = ("v_rcp_", "v_rsq_", "v_sqrt_", "v_exp_", "v_log_")


class EmuError(Exception):
    pass


class Memory:
    """a flat GPU address space of buffers"""

    def __init__(self, base=0x100000000, size=256 << 20):
        self.base = base
        self.buf = np.zeros(size, dtype=np.uint8)
        self.top = 0
        self.regions = []

    def alloc(self, nbytes, align=256, fill=None):
        self.top = (self.top + align - 1) & ~(align - 1)
        a = self.base + self.top
        self.top += max(int(nbytes), 1)
        if self.top > len(self.buf):
            raise EmuError("emulator memory full")
        self.regions.append((a, a + int(nbytes)))
        if fill is not None:
            self.buf[a - self.base:a - self.base + int(nbytes)] = fill
        return a

    def put(self, data, align=256):
        data = np.ascontiguousarray(data).view(np.uint8).ravel()
        a = self.alloc(len(data), align)
        self.write(a, data)
        return a

    def check(self, addrs, n, store=False):
        lo = addrs.min()
        hi = addrs.max() + n
        for a, b in self.regions:
            if lo >= a and hi <= b:
                return
        # per-lane check
        for x in np.unique(addrs):
            if not any(x >= a and x + n <= b for a, b in self.regions):
                raise EmuError("access outside the buffers at %#x (+%d)" % (int(x), n))

    def read(self, addr, n):
        o = int(addr) - self.base
        return self.buf[o:o + n].copy()

    def write(self, addr, data):
        o = int(addr) - self.base
        d = np.ascontiguousarray(data).view(np.uint8).ravel()
        self.buf[o:o + len(d)] = d

    def get(self, addr, dtype, count):
        dt = np.dtype(dtype)
        return self.read(addr, dt.itemsize * count).view(dt)


def sext(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


# A group's registers and LDS start as noise (a GPU's start as the slot's last wave
# left them), as the SASS emulator's do (scripts/gpu/xemu/xemu.py); XEMU_POISON=0: as zeros
POISON = os.environ.get("XEMU_POISON", "1") != "0"
RNG = np.random.default_rng(99)


def noise(n):
    """n words: random bits, one in eight an infinity or a NaN (0 times it is not 0)"""
    w = np.frombuffer(RNG.bytes(4 * n), np.uint32).copy()
    w[(w & 7) == 7] |= 0x7F800000
    return w


class Wave:
    def __init__(self, wid, nlanes, vgprs=256):
        self.wid = wid
        self.v = np.zeros((vgprs, 32), dtype=np.uint32)     # (as many as the descriptor asks for: a card takes v0 for one behind them)
        self.s = np.zeros(128, dtype=np.uint64)       # 32-bit values in u64
        self.scc = 0
        if POISON:
            self.v[:] = noise(256 * 32).reshape(256, 32)[:vgprs]
            self.s[:108] = noise(108)                 # s0 .. s105, vcc
        self.exec_valid = (1 << nlanes) - 1
        self.s[126] = self.exec_valid
        self.pc = 0                                   # record index
        self.done = False
        self.pend_v = {}                              # vgpr -> pending (counter, seq)
        self.pend_s = {}
        self.vm_q = []                                # in-order queue of (seq, writes)
        self.lgkm_q = []                              # (seq, kind 'lds'|'smem', writes)
        self.seq = 0
        self.valu = 0                                 # VALU instructions so far
        self.trans = {}                               # vgpr -> the transcendental that wrote it


class Emu:
    trans_use = True                                  # gfx11's hazard (gfx10, gfx12: False)

    def __init__(self, code, recs, syms, mem=None, perturb=False, order=1):
        self.code = code
        self.recs = recs
        self.syms = syms
        self.mem = mem or Memory()
        self.perturb = perturb
        self.order = order
        self.by_pc = {r.pc: i for i, r in enumerate(recs)}
        self.counts = {}
        self.cover = cover.on(code)

    # ------------------------------------------------------------ launch
    def launch(self, kd_name, kernarg, grid, block, lds=0):
        kd = self.syms[kd_name]
        kdb = self.code[kd:kd + 64]
        entry = kd + struct.unpack_from("<q", kdb, 16)[0]
        lds_fixed = struct.unpack_from("<I", kdb, 0)[0]
        rsrc2 = struct.unpack_from("<I", kdb, 52)[0]
        user = (rsrc2 >> 1) & 0x1f
        tg = [(rsrc2 >> 7) & 1, (rsrc2 >> 8) & 1, (rsrc2 >> 9) & 1]
        if entry not in self.by_pc:
            raise EmuError("no instruction at the kernel entry")
        # the encoder's kernarg area: 768 bytes a launch (aql.asm slots)
        kb = np.zeros(768, dtype=np.uint8)
        kb[:len(kernarg)] = np.frombuffer(bytes(kernarg), dtype=np.uint8)
        karg = self.mem.put(kb, 256)
        gx, gy, gz = (list(grid) + [1, 1])[:3]
        bx = block
        for z in range(gz):
            for y in range(gy):
                for x in range(gx):
                    self.run_group(entry, karg, user, tg, (x, y, z), bx, max(lds, lds_fixed))

    def launch_raw(self, entry_off, karg, grid, block, lds, rsrc2):
        """a launch as a PM4 dispatch gives it: code offset in the image,
        the kernarg address (already in memory), grid, block, LDS, rsrc2"""
        user = (rsrc2 >> 1) & 0x1f
        tg = [(rsrc2 >> 7) & 1, (rsrc2 >> 8) & 1, (rsrc2 >> 9) & 1]
        if entry_off not in self.by_pc:
            raise EmuError("no instruction at code offset %#x" % entry_off)
        gx, gy, gz = grid
        for z in range(gz):
            for y in range(gy):
                for x in range(gx):
                    self.run_group(entry_off, karg, user, tg, (x, y, z), block, lds)

    def run_group(self, entry, karg, user, tg, gid, block, lds):
        self.lds = np.zeros(max(lds, 4) + 64, dtype=np.uint8)
        if POISON:
            self.lds[:] = noise(len(self.lds) // 4 + 1).view(np.uint8)[:len(self.lds)]
        self.lds_limit = lds
        self.lds_writer = {}                          # dword -> (wave, epoch)
        self.epoch = 0
        nw = (block + 31) // 32
        waves = []
        kd = entry - 256                              # (isa.inc's KD: the code is 256 bytes behind its descriptor)
        if kd < 0 or struct.unpack_from("<q", self.code, kd + 16)[0] != 256:
            raise EmuError("no descriptor in front of the code at %#x" % entry)
        vgprs = 8 * ((struct.unpack_from("<I", self.code, kd + 48)[0] & 63) + 1)
        for w in range(nw):
            n = min(32, block - 32 * w)
            wv = Wave(w, n, vgprs)
            wv.s[0] = karg & MASK32
            wv.s[1] = karg >> 32
            r = user
            for d in range(3):
                if tg[d]:
                    wv.s[r] = gid[d]
                    r += 1
            wv.v[0, :] = np.arange(32, dtype=np.uint32) + 32 * w
            wv.pc = self.by_pc[entry]
            waves.append(wv)
        while True:
            order = waves if self.order > 0 else list(reversed(waves))
            for wv in order:
                try:
                    self.run_wave(wv)
                except IndexError as ex:
                    raise EmuError("a register behind the %d vector registers that the descriptor asks for, near %#x: %s" % (vgprs, self.recs[wv.pc].pc, ex))
            live = [wv for wv in waves if not wv.done]
            if not live:
                break
            # every live wave is at a barrier
            self.epoch += 1
            for wv in live:
                wv.at_barrier = False
        if self.cover:
            self.cover.said(entry, 4)

    def run_wave(self, wv):
        steps = 0
        while not wv.done:
            r = self.recs[wv.pc]
            steps += 1
            if steps > 50_000_000:
                raise EmuError("runaway wave")
            nxt = wv.pc + 1
            name = r.name
            if self.cover and (not name.startswith(("v_", "global_", "ds_")) or int(wv.s[126]) & wv.exec_valid):
                self.cover.ran.add(r.pc)
            if name == "s_barrier":
                self.flush(wv, all_=True)
                wv.pc = nxt
                return
            jump = self.exec(wv, r)
            if wv.done:
                self.flush(wv, all_=True)
                return
            wv.pc = jump if jump is not None else nxt

    # ------------------------------------------------------------ operands
    def lanes(self, wv):
        ex = int(wv.s[126]) & wv.exec_valid
        return np.array([(ex >> i) & 1 for i in range(32)], dtype=bool)

    def need(self, wv, regs, sregs=()):
        for g in regs:
            if g in wv.pend_v:
                raise EmuError("@%04x %s: v%d read before its load retired (s_waitcnt)" % (
                    self.cur.pc, isarec.render(self.cur), g))
            if g in wv.trans and wv.valu - wv.trans[g] <= 6 and self.cur.name.startswith("v_"):
                raise EmuError("@%04x %s: v%d read too soon after the transcendental that wrote it "
                               "(s_waitcnt_depctr)" % (self.cur.pc, isarec.render(self.cur), g))
        for g in sregs:
            if g in wv.pend_s:
                raise EmuError("@%04x %s: s%d read before its load retired (s_waitcnt)" % (
                    self.cur.pc, isarec.render(self.cur), g))

    def vread(self, wv, it, w=None):
        w = w or max(it.width, 1)
        if it.kind == 1 or (it.kind == 3 and (it.value & 0x1ff) >= 256 and not (it.value >> 32) & 1):
            n = (it.value & 0x1ff) - 256
            self.need(wv, range(n, n + w))
            return [wv.v[n + i].copy() for i in range(w)]
        return [np.full(32, x, dtype=np.uint32) for x in self.sread(wv, it, w)]

    def sread(self, wv, it, w=None):
        """a scalar or inline or literal operand: w 32-bit values"""
        w = w or max(it.width, 1)
        v = it.value
        if (v >> 32) & 1:
            lit = v & MASK32
            return [lit] + [0] * (w - 1) if w > 1 else [lit]
        v &= 0x1ff
        if v <= 105:
            self.need(wv, (), range(v, v + w))
            return [int(wv.s[v + i]) & MASK32 for i in range(w)]
        if v in (106, 107, 124, 125, 126, 127):
            if v == 124:
                return [0] * w
            return [int(wv.s[v + i]) & MASK32 for i in range(w)]
        if v == 253:
            return [wv.scc]
        if 128 <= v <= 192:
            return [v - 128] + [0] * (w - 1)
        if 193 <= v <= 208:
            x = (192 - v) & ((1 << (32 * w)) - 1)
            return [(x >> (32 * i)) & MASK32 for i in range(w)]
        fl = {240: 0.5, 241: -0.5, 242: 1.0, 243: -1.0, 244: 2.0, 245: -2.0, 246: 4.0, 247: -4.0,
              248: 0.15915494309189535}
        if v in fl:
            return [int(fp.bits(np.float32(fl[v])))] + [0] * (w - 1)
        raise EmuError("source operand %d" % v)

    def src(self, wv, it, w=None):
        """a source as 32 lanes of u32 (w == 1) or a list of them"""
        vals = self.vread(wv, it, w)
        return vals[0] if (w or max(it.width, 1)) == 1 else vals

    def fsrc(self, wv, it):
        x = fp.flt(self.src(wv, it, 1)).copy()
        if it.mods & 2:
            x = np.abs(x)
        if it.mods & 1:
            x = -x
        return x.astype(np.float32)

    def vwrite(self, wv, n, val, mask):
        if n in wv.pend_v:
            raise EmuError("@%04x %s: v%d written while a load into it is in flight" % (
                self.cur.pc, isarec.render(self.cur), n))
        wv.trans.pop(n, None)
        wv.v[n] = np.where(mask, np.asarray(val, dtype=np.uint32), wv.v[n])

    def swrite(self, wv, n, val):
        if n == 124:
            return
        if n in wv.pend_s:
            raise EmuError("@%04x: s%d written while a load into it is in flight" % (self.cur.pc, n))
        wv.s[n] = int(val) & MASK32

    # ------------------------------------------------------------ waits
    def flush(self, wv, vm=0, lgkm=0, all_=False):
        if all_:
            vm, lgkm = 0, 0
        while len(wv.vm_q) > vm:
            self.retire(wv, wv.vm_q.pop(0))
        lds = [e for e in wv.lgkm_q if e[1] == "lds"]
        smem = [e for e in wv.lgkm_q if e[1] == "smem"]
        if lgkm == 0:
            for e in wv.lgkm_q:
                self.retire(wv, e)
            wv.lgkm_q = []
        else:
            # LDS in order; scalar loads only at lgkmcnt(0)
            keep = len(wv.lgkm_q) - lgkm
            if keep > 0 and smem:
                pass
            while len(wv.lgkm_q) > lgkm and wv.lgkm_q[0][1] == "lds":
                self.retire(wv, wv.lgkm_q.pop(0))

    def retire(self, wv, e):
        writes = e[-1]
        for kind, n, val in writes:
            if kind == "v":
                wv.pend_v.pop(n, None)
                wv.v[n] = val
            else:
                wv.pend_s.pop(n, None)
                wv.s[n] = val

    # ------------------------------------------------------------ memory
    def gaddr(self, wv, r):
        it = r.items
        # load: vdst, vaddr, [saddr] ; store: vaddr, vdata, [saddr]
        return it

    def exec(self, wv, r):
        self.cur = r
        name = r.name
        self.counts[name] = self.counts.get(name, 0) + 1
        for suf in ("_e32", "_e64"):
            if name.endswith(suf):
                name = name[:-4]
                break
        h = getattr(self, "i_" + name, None)
        if h is None:
            if name.endswith("_dpp"):
                return self.dpp(wv, r, name[:-4].replace("_e64", ""))
            raise EmuError("@%04x: no emulation of %s" % (r.pc, r.name))
        if name.startswith("v_"):
            wv.valu += 1
            if self.trans_use and name.startswith(TRANS):
                h(wv, r)
                n = self.dst(r)
                wv.trans.update((n + i, wv.valu) for i in range(max(r.items[0].width, 1)))
                return None
        elif name.startswith(("global_", "ds_")):
            wv.trans.clear()                          # these wait for every VALU result
        return h(wv, r)

    # ================================================================= SOPP
    def i_s_endpgm(self, wv, r):
        wv.done = True

    def i_s_nop(self, wv, r):
        pass

    i_s_sleep = i_s_nop

    def i_s_waitcnt_depctr(self, wv, r):
        left = (r.items[0].value >> 12) & 0xf         # va_vdst: VALU results still to come
        wv.trans = {n: t for n, t in wv.trans.items() if wv.valu - t < left}

    # the clock probe's counters (k_clk.inc): no timing here, so a 100 MHz
    # reference that advances one tick an instruction and a shader cycle
    # count 25 a tick (a 2.5 GHz shader clock), 20 bits
    def i_s_getreg_b32(self, wv, r):
        if r.items[1].value != (29 | (19 << 11)):
            raise EmuError("@%04x: s_getreg_b32 of an unmodelled register" % r.pc)
        n = sum(self.counts.values())
        self.sd(wv, r.items[0], [(25 * n) & 0xfffff])

    def i_s_sendmsg_rtn_b64(self, wv, r):
        if r.items[1].value != 0x83:
            raise EmuError("@%04x: s_sendmsg_rtn_b64 of an unmodelled message" % r.pc)
        n = sum(self.counts.values())
        self.sd(wv, r.items[0], [n & MASK32, n >> 32])

    def i_s_waitcnt(self, wv, r):
        v = r.items[0].value
        self.flush(wv, vm=(v >> 10) & 0x3f, lgkm=(v >> 4) & 0x3f)

    def br(self, r):
        t = r.items[0].value
        if t not in self.by_pc:
            raise EmuError("branch to %#x: no instruction" % t)
        return self.by_pc[t]

    def i_s_branch(self, wv, r):
        return self.br(r)

    def i_s_cbranch_scc0(self, wv, r):
        return self.br(r) if not wv.scc else None

    def i_s_cbranch_scc1(self, wv, r):
        return self.br(r) if wv.scc else None

    def i_s_cbranch_vccz(self, wv, r):
        return self.br(r) if (int(wv.s[106]) & wv.exec_valid) == 0 else None

    def i_s_cbranch_vccnz(self, wv, r):
        return self.br(r) if (int(wv.s[106]) & wv.exec_valid) != 0 else None

    def i_s_cbranch_execz(self, wv, r):
        return self.br(r) if (int(wv.s[126]) & wv.exec_valid) == 0 else None

    def i_s_cbranch_execnz(self, wv, r):
        return self.br(r) if (int(wv.s[126]) & wv.exec_valid) != 0 else None

    # ================================================================= SALU
    def sd(self, wv, it, vals):
        for i, x in enumerate(vals):
            self.swrite(wv, it.value + i, x)

    def i_s_mov_b32(self, wv, r):
        self.sd(wv, r.items[0], self.sread(wv, r.items[1], 1))

    def i_s_mov_b64(self, wv, r):
        self.sd(wv, r.items[0], self.sread(wv, r.items[1], 2))

    def i_s_movk_i32(self, wv, r):
        self.sd(wv, r.items[0], [sext(r.items[1].value, 16) & MASK32])

    def i_s_not_b32(self, wv, r):
        x = (~self.sread(wv, r.items[1], 1)[0]) & MASK32
        wv.scc = int(x != 0)
        self.sd(wv, r.items[0], [x])

    def i_s_and_saveexec_b32(self, wv, r):
        s0 = self.sread(wv, r.items[1], 1)[0]
        old = int(wv.s[126]) & MASK32
        self.sd(wv, r.items[0], [old])
        new = s0 & old
        wv.s[126] = new
        wv.scc = int(new != 0)

    def sop2(self, wv, r, f, scc=None, w=1):
        a = self.sread(wv, r.items[1], r.items[1].width or 1)
        b = self.sread(wv, r.items[2], r.items[2].width or 1)
        va = a[0] | ((a[1] << 32) if len(a) > 1 else 0)
        vb = b[0] | ((b[1] << 32) if len(b) > 1 else 0)
        res = f(va, vb)
        dw = r.items[0].width or 1
        mask = (1 << (32 * dw)) - 1
        if scc is not None:
            wv.scc = int(scc(va, vb, res))
        res &= mask
        self.sd(wv, r.items[0], [(res >> (32 * i)) & MASK32 for i in range(dw)])

    def i_s_add_u32(self, wv, r):
        self.sop2(wv, r, lambda a, b: a + b, lambda a, b, x: x >> 32)

    def i_s_addc_u32(self, wv, r):
        c = wv.scc
        self.sop2(wv, r, lambda a, b: a + b + c, lambda a, b, x: x >> 32)

    def i_s_sub_u32(self, wv, r):
        self.sop2(wv, r, lambda a, b: a - b, lambda a, b, x: b > a)

    def i_s_subb_u32(self, wv, r):
        c = wv.scc
        self.sop2(wv, r, lambda a, b: a - b - c, lambda a, b, x: b + c > a)

    def i_s_add_i32(self, wv, r):
        self.sop2(wv, r, lambda a, b: sext(a, 32) + sext(b, 32))

    def i_s_sub_i32(self, wv, r):
        self.sop2(wv, r, lambda a, b: sext(a, 32) - sext(b, 32))

    def i_s_lshl_b32(self, wv, r):
        self.sop2(wv, r, lambda a, b: a << (b & 31), lambda a, b, x: (x & MASK32) != 0)

    def i_s_lshl_b64(self, wv, r):
        self.sop2(wv, r, lambda a, b: a << (b & 63), lambda a, b, x: (x & ((1 << 64) - 1)) != 0)

    def i_s_lshr_b32(self, wv, r):
        self.sop2(wv, r, lambda a, b: a >> (b & 31), lambda a, b, x: x != 0)

    def i_s_lshr_b64(self, wv, r):
        self.sop2(wv, r, lambda a, b: a >> (b & 63), lambda a, b, x: x != 0)

    def i_s_ashr_i32(self, wv, r):
        self.sop2(wv, r, lambda a, b: sext(a, 32) >> (b & 31), lambda a, b, x: (x & MASK32) != 0)

    def i_s_lshl2_add_u32(self, wv, r):
        self.sop2(wv, r, lambda a, b: (a << 2) + b)

    def i_s_lshl3_add_u32(self, wv, r):
        self.sop2(wv, r, lambda a, b: (a << 3) + b)

    def i_s_lshl4_add_u32(self, wv, r):
        self.sop2(wv, r, lambda a, b: (a << 4) + b)

    def i_s_and_b32(self, wv, r):
        self.sop2(wv, r, lambda a, b: a & b, lambda a, b, x: x != 0)

    def i_s_and_b64(self, wv, r):
        self.sop2(wv, r, lambda a, b: a & b, lambda a, b, x: x != 0)

    def i_s_or_b32(self, wv, r):
        self.sop2(wv, r, lambda a, b: a | b, lambda a, b, x: x != 0)

    def i_s_xor_b32(self, wv, r):
        self.sop2(wv, r, lambda a, b: a ^ b, lambda a, b, x: x != 0)

    def i_s_min_u32(self, wv, r):
        self.sop2(wv, r, lambda a, b: min(a, b), lambda a, b, x: a < b)

    def i_s_max_u32(self, wv, r):
        self.sop2(wv, r, lambda a, b: max(a, b), lambda a, b, x: a > b)

    def i_s_min_i32(self, wv, r):
        self.sop2(wv, r, lambda a, b: min(sext(a, 32), sext(b, 32)), lambda a, b, x: sext(a, 32) < sext(b, 32))

    def i_s_max_i32(self, wv, r):
        self.sop2(wv, r, lambda a, b: max(sext(a, 32), sext(b, 32)), lambda a, b, x: sext(a, 32) > sext(b, 32))

    def i_s_mul_i32(self, wv, r):
        self.sop2(wv, r, lambda a, b: sext(a, 32) * sext(b, 32))

    def i_s_mul_hi_u32(self, wv, r):
        self.sop2(wv, r, lambda a, b: (a * b) >> 32)

    def i_s_bfe_u32(self, wv, r):
        self.sop2(wv, r, lambda a, b: (a >> (b & 31)) & ((1 << ((b >> 16) & 0x7f)) - 1), lambda a, b, x: x != 0)

    def i_s_cselect_b32(self, wv, r):
        c = wv.scc
        self.sop2(wv, r, lambda a, b: a if c else b)

    def i_s_cselect_b64(self, wv, r):
        c = wv.scc
        self.sop2(wv, r, lambda a, b: a if c else b)

    def sopc(self, wv, r, f, signed_=False):
        w = r.items[0].width or 1
        a = self.sread(wv, r.items[0], w)
        b = self.sread(wv, r.items[1], w)
        va = a[0] | ((a[1] << 32) if w > 1 else 0)
        vb = b[0] | ((b[1] << 32) if w > 1 else 0)
        if signed_:
            va, vb = sext(va, 32), sext(vb, 32)
        wv.scc = int(f(va, vb))

    def i_s_cmp_eq_u32(self, wv, r):
        self.sopc(wv, r, lambda a, b: a == b)

    def i_s_cmp_lg_u32(self, wv, r):
        self.sopc(wv, r, lambda a, b: a != b)

    def i_s_cmp_lt_u32(self, wv, r):
        self.sopc(wv, r, lambda a, b: a < b)

    def i_s_cmp_le_u32(self, wv, r):
        self.sopc(wv, r, lambda a, b: a <= b)

    def i_s_cmp_gt_u32(self, wv, r):
        self.sopc(wv, r, lambda a, b: a > b)

    def i_s_cmp_ge_u32(self, wv, r):
        self.sopc(wv, r, lambda a, b: a >= b)

    def i_s_cmp_eq_i32(self, wv, r):
        self.sopc(wv, r, lambda a, b: a == b, True)

    def i_s_cmp_lg_i32(self, wv, r):
        self.sopc(wv, r, lambda a, b: a != b, True)

    def i_s_cmp_lt_i32(self, wv, r):
        self.sopc(wv, r, lambda a, b: a < b, True)

    def i_s_cmp_le_i32(self, wv, r):
        self.sopc(wv, r, lambda a, b: a <= b, True)

    def i_s_cmp_gt_i32(self, wv, r):
        self.sopc(wv, r, lambda a, b: a > b, True)

    def i_s_cmp_ge_i32(self, wv, r):
        self.sopc(wv, r, lambda a, b: a >= b, True)

    def i_s_cmp_eq_u64(self, wv, r):
        self.sopc(wv, r, lambda a, b: a == b)

    def i_s_cmp_lg_u64(self, wv, r):
        self.sopc(wv, r, lambda a, b: a != b)

    def i_s_bitcmp1_b32(self, wv, r):
        self.sopc(wv, r, lambda a, b: (a >> (b & 31)) & 1)

    def i_s_bitcmp0_b32(self, wv, r):
        self.sopc(wv, r, lambda a, b: not ((a >> (b & 31)) & 1))

    # ================================================================= SMEM
    def smem(self, wv, r, n):
        dst, base, off = r.items[0], r.items[1], r.items[2]
        b = self.sread(wv, base, 2)
        addr = ((b[0] | (b[1] << 32)) + sext(off.value, 21)) & ~3
        self.mem.check(np.array([addr]), 4 * n)
        vals = self.mem.get(addr, np.uint32, n)
        writes = []
        for i in range(n):
            g = dst.value + i
            if g in wv.pend_s:
                raise EmuError("@%04x: s%d loaded twice in flight" % (r.pc, g))
            wv.pend_s[g] = True
            writes.append(("s", g, int(vals[i])))
        wv.lgkm_q.append((wv.seq, "smem", writes))
        wv.seq += 1

    def i_s_load_b32(self, wv, r):
        self.smem(wv, r, 1)

    def i_s_load_b64(self, wv, r):
        self.smem(wv, r, 2)

    def i_s_load_b128(self, wv, r):
        self.smem(wv, r, 4)

    def i_s_load_b256(self, wv, r):
        self.smem(wv, r, 8)

    def i_s_load_b512(self, wv, r):
        self.smem(wv, r, 16)

    # ================================================================= VALU
    def dst(self, r):
        return r.items[0].value - 256

    def vout(self, wv, r, val, i=0):
        m = self.lanes(wv)
        self.vwrite(wv, self.dst(r) + i, val, m)

    def i_v_nop(self, wv, r):
        pass

    def i_v_dual(self, wv, r):
        """VOPD: both halves read their sources, then both write"""
        halves, cur = [], None
        for it in r.items:
            if it.kind == 5:
                cur = ["v_" + it.text, []]
                halves.append(cur)
            else:
                cur[1].append(it)
        writes = []
        save = self.vout

        def cap(wv_, r_, val, i=0):
            writes.append((self.dst(r_) + i, np.asarray(val, dtype=np.uint32).copy()))
        self.vout = cap
        try:
            for name, items in halves:
                h = getattr(self, "i_" + name)
                h(wv, isarec.Insn(r.pc, name, items))
        finally:
            self.vout = save
        m = self.lanes(wv)
        for n, val in writes:
            self.vwrite(wv, n, val, m)

    def i_v_mov_b32(self, wv, r):
        self.vout(wv, r, self.src(wv, r.items[1], 1))

    def i_v_readfirstlane_b32(self, wv, r):
        x = self.src(wv, r.items[1], 1)
        m = self.lanes(wv)
        i = int(np.argmax(m)) if m.any() else 0
        self.swrite(wv, r.items[0].value, int(x[i]))

    def i_v_readlane_b32(self, wv, r):
        x = self.src(wv, r.items[1], 1)
        ln = self.sread(wv, r.items[2], 1)[0] & 31
        self.swrite(wv, r.items[0].value, int(x[ln]))

    def i_v_writelane_b32(self, wv, r):
        x = self.sread(wv, r.items[1], 1)[0]
        ln = self.sread(wv, r.items[2], 1)[0] & 31
        n = self.dst(r)
        self.need(wv, [n])
        wv.v[n, ln] = x

    def fop(self, wv, r, f, n=2):
        args = [self.fsrc(wv, r.items[1 + i]) for i in range(n)]
        with np.errstate(all="ignore"):
            res = np.asarray(f(*args), dtype=np.float32)
        self.vout(wv, r, fp.bits(res))

    def iop(self, wv, r, f, n=2, signed_=False):
        args = [self.src(wv, r.items[1 + i], 1).astype(np.int64) for i in range(n)]
        if signed_:
            args = [np.where(a >= 2 ** 31, a - 2 ** 32, a) for a in args]
        res = f(*args)
        self.vout(wv, r, (np.asarray(res, dtype=np.int64) & MASK32).astype(np.uint32))

    def i_v_add_f32(self, wv, r):
        self.fop(wv, r, lambda a, b: a + b)

    def i_v_sub_f32(self, wv, r):
        self.fop(wv, r, lambda a, b: a - b)

    def i_v_subrev_f32(self, wv, r):
        self.fop(wv, r, lambda a, b: b - a)

    def i_v_mul_f32(self, wv, r):
        self.fop(wv, r, lambda a, b: a * b)

    def i_v_max_f32(self, wv, r):
        # IEEE mode maxNum: a NaN operand gives the other
        self.fop(wv, r, lambda a, b: np.fmax(a, b))

    def i_v_min_f32(self, wv, r):
        self.fop(wv, r, lambda a, b: np.fmin(a, b))

    def i_v_fmac_f32(self, wv, r):
        a, b = self.fsrc(wv, r.items[1]), self.fsrc(wv, r.items[2])
        n = self.dst(r)
        self.need(wv, [n])
        c = fp.flt(wv.v[n])
        self.vout(wv, r, fp.bits(fp.fma32(a, b, c)))

    def i_v_fmamk_f32(self, wv, r):
        a = self.fsrc(wv, r.items[1])
        k = fp.flt(np.uint32(r.items[2].value & MASK32))
        b = self.fsrc(wv, r.items[3])
        self.vout(wv, r, fp.bits(fp.fma32(a, k, b)))

    def i_v_fmaak_f32(self, wv, r):
        a = self.fsrc(wv, r.items[1])
        b = self.fsrc(wv, r.items[2])
        k = fp.flt(np.uint32(r.items[3].value & MASK32))
        self.vout(wv, r, fp.bits(fp.fma32(a, b, k)))

    def i_v_fma_f32(self, wv, r):
        a, b, c = (self.fsrc(wv, r.items[i]) for i in (1, 2, 3))
        self.vout(wv, r, fp.bits(fp.fma32(a, b, c)))

    def i_v_med3_f32(self, wv, r):
        self.fop(wv, r, lambda a, b, c: np.median(np.stack([a, b, c]), axis=0), 3)

    def i_v_max3_f32(self, wv, r):
        self.fop(wv, r, lambda a, b, c: np.fmax(np.fmax(a, b), c), 3)

    def i_v_min3_f32(self, wv, r):
        self.fop(wv, r, lambda a, b, c: np.fmin(np.fmin(a, b), c), 3)

    def approx(self, x, exact):
        """a hardware approximation: correctly rounded, or one ulp off"""
        if not self.perturb:
            return exact
        b = fp.bits(exact).astype(np.int64)
        d = np.random.default_rng(len(self.counts)).integers(-1, 2, size=b.shape)
        fin = np.isfinite(exact) & (exact != 0)
        return fp.flt(np.where(fin, b + d, b).astype(np.uint32))

    def i_v_rcp_f32(self, wv, r):
        x = self.fsrc(wv, r.items[1])
        with np.errstate(all="ignore"):
            self.vout(wv, r, fp.bits(self.approx(x, fp.div32(np.float32(1), x))))

    def i_v_rsq_f32(self, wv, r):
        x = self.fsrc(wv, r.items[1])
        with np.errstate(all="ignore"):
            e = (1.0 / np.sqrt(x.astype(np.float64))).astype(np.float32)
        self.vout(wv, r, fp.bits(self.approx(x, e)))

    def i_v_sqrt_f32(self, wv, r):
        x = self.fsrc(wv, r.items[1])
        self.vout(wv, r, fp.bits(self.approx(x, fp.sqrt32(x))))

    def i_v_exp_f32(self, wv, r):
        x = self.fsrc(wv, r.items[1])
        with np.errstate(all="ignore"):
            e = np.exp2(x.astype(np.float64)).astype(np.float32)
        self.vout(wv, r, fp.bits(self.approx(x, e)))

    def i_v_log_f32(self, wv, r):
        x = self.fsrc(wv, r.items[1])
        with np.errstate(all="ignore"):
            e = np.log2(x.astype(np.float64)).astype(np.float32)
        self.vout(wv, r, fp.bits(self.approx(x, e)))

    def i_v_rndne_f32(self, wv, r):
        self.fop(wv, r, lambda a: np.rint(a), 1)

    def i_v_floor_f32(self, wv, r):
        self.fop(wv, r, lambda a: np.floor(a), 1)

    def i_v_trunc_f32(self, wv, r):
        self.fop(wv, r, lambda a: np.trunc(a), 1)

    def i_v_ceil_f32(self, wv, r):
        self.fop(wv, r, lambda a: np.ceil(a), 1)

    def i_v_fract_f32(self, wv, r):
        self.fop(wv, r, lambda a: a - np.floor(a), 1)

    def i_v_ldexp_f32(self, wv, r):
        a = self.fsrc(wv, r.items[1])
        e = self.src(wv, r.items[2], 1).astype(np.int64)
        e = np.where(e >= 2 ** 31, e - 2 ** 32, e)
        with np.errstate(all="ignore"):
            res = np.ldexp(a.astype(np.float64), np.clip(e, -400, 400)).astype(np.float32)
        self.vout(wv, r, fp.bits(res))

    def i_v_cvt_f32_i32(self, wv, r):
        x = self.src(wv, r.items[1], 1).view(np.int32)
        self.vout(wv, r, fp.bits(x.astype(np.float32)))

    def i_v_cvt_f32_u32(self, wv, r):
        x = self.src(wv, r.items[1], 1)
        self.vout(wv, r, fp.bits(x.astype(np.float32)))

    def i_v_cvt_i32_f32(self, wv, r):
        x = self.fsrc(wv, r.items[1]).astype(np.float64)
        y = np.where(np.isnan(x), 0, np.clip(np.trunc(x), -2 ** 31, 2 ** 31 - 1))
        self.vout(wv, r, (y.astype(np.int64) & MASK32).astype(np.uint32))

    def i_v_cvt_u32_f32(self, wv, r):
        x = self.fsrc(wv, r.items[1]).astype(np.float64)
        y = np.where(np.isnan(x), 0, np.clip(np.trunc(x), 0, 2 ** 32 - 1))
        self.vout(wv, r, y.astype(np.uint64).astype(np.uint32))

    def i_v_cvt_f32_f16(self, wv, r):
        x = self.src(wv, r.items[1], 1)
        h = (x & 0xffff).astype(np.uint16)
        f = fp.f16_to_f32(h)
        if r.items[1].mods & 2:
            f = np.abs(f)
        if r.items[1].mods & 1:
            f = -f
        self.vout(wv, r, fp.bits(f))

    def i_v_cvt_f16_f32(self, wv, r):
        x = self.fsrc(wv, r.items[1])
        n = self.dst(r)
        self.need(wv, [n])
        old = wv.v[n]
        self.vout(wv, r, (old & 0xffff0000) | fp.f32_to_f16_bits(x).astype(np.uint32))

    def i_v_cvt_pk_rtz_f16_f32(self, wv, r):
        a, b = self.fsrc(wv, r.items[1]), self.fsrc(wv, r.items[2])

        def rtz(x):
            h = x.astype(np.float16)
            back = h.astype(np.float32)
            over = np.abs(back) > np.abs(x)
            hb = h.view(np.uint16).astype(np.int32)
            hb = np.where(over & np.isfinite(x), hb - 1, hb)
            return (hb & 0xffff).astype(np.uint32)
        self.vout(wv, r, rtz(a) | (rtz(b) << 16))

    def i_v_pack_b32_f16(self, wv, r):
        a, b = self.src(wv, r.items[1], 1), self.src(wv, r.items[2], 1)
        self.vout(wv, r, (a & 0xffff) | ((b & 0xffff) << 16))

    def ubyte(self, wv, r, k):
        x = self.src(wv, r.items[1], 1)
        self.vout(wv, r, fp.bits(((x >> (8 * k)) & 0xff).astype(np.float32)))

    def i_v_cvt_f32_ubyte0(self, wv, r):
        self.ubyte(wv, r, 0)

    def i_v_cvt_f32_ubyte1(self, wv, r):
        self.ubyte(wv, r, 1)

    def i_v_cvt_f32_ubyte2(self, wv, r):
        self.ubyte(wv, r, 2)

    def i_v_cvt_f32_ubyte3(self, wv, r):
        self.ubyte(wv, r, 3)

    def i_v_frexp_exp_i32_f32(self, wv, r):
        x = self.fsrc(wv, r.items[1])
        _, e = np.frexp(x)
        self.vout(wv, r, (np.where(np.isfinite(x), e, 0).astype(np.int64) & MASK32).astype(np.uint32))

    def i_v_frexp_mant_f32(self, wv, r):
        x = self.fsrc(wv, r.items[1])
        m, _ = np.frexp(x)
        self.vout(wv, r, fp.bits(np.where(np.isfinite(x), m, x).astype(np.float32)))

    def i_v_not_b32(self, wv, r):
        self.vout(wv, r, ~self.src(wv, r.items[1], 1))

    def i_v_bfrev_b32(self, wv, r):
        x = self.src(wv, r.items[1], 1)
        self.vout(wv, r, np.array([int("{:032b}".format(int(v))[::-1], 2) for v in x], dtype=np.uint32))

    def i_v_and_b32(self, wv, r):
        self.iop(wv, r, lambda a, b: a & b)

    def i_v_or_b32(self, wv, r):
        self.iop(wv, r, lambda a, b: a | b)

    def i_v_xor_b32(self, wv, r):
        self.iop(wv, r, lambda a, b: a ^ b)

    def i_v_lshlrev_b32(self, wv, r):
        self.iop(wv, r, lambda a, b: b << (a & 31))

    def i_v_lshrrev_b32(self, wv, r):
        self.iop(wv, r, lambda a, b: b >> (a & 31))

    def i_v_ashrrev_i32(self, wv, r):
        a = self.src(wv, r.items[1], 1).astype(np.int64)
        b = self.src(wv, r.items[2], 1).view(np.int32).astype(np.int64)
        self.vout(wv, r, ((b >> (a & 31)) & MASK32).astype(np.uint32))

    def i_v_add_nc_u32(self, wv, r):
        self.iop(wv, r, lambda a, b: a + b)

    def i_v_sub_nc_u32(self, wv, r):
        self.iop(wv, r, lambda a, b: a - b)

    def i_v_subrev_nc_u32(self, wv, r):
        self.iop(wv, r, lambda a, b: b - a)

    def i_v_mul_u32_u24(self, wv, r):
        self.iop(wv, r, lambda a, b: (a & 0xffffff) * (b & 0xffffff))

    def i_v_mul_i32_i24(self, wv, r):
        def s24(x):
            x = x & 0xffffff
            return np.where(x >= 2 ** 23, x - 2 ** 24, x)
        self.iop(wv, r, lambda a, b: s24(a) * s24(b))

    def i_v_mad_u32_u24(self, wv, r):
        self.iop(wv, r, lambda a, b, c: (a & 0xffffff) * (b & 0xffffff) + c, 3)

    def i_v_mad_i32_i24(self, wv, r):
        def s24(x):
            x = x & 0xffffff
            return np.where(x >= 2 ** 23, x - 2 ** 24, x)
        self.iop(wv, r, lambda a, b, c: s24(a) * s24(b) + c, 3)

    def i_v_mul_lo_u32(self, wv, r):
        a = self.src(wv, r.items[1], 1).astype(np.uint64)
        b = self.src(wv, r.items[2], 1).astype(np.uint64)
        self.vout(wv, r, ((a * b) & np.uint64(MASK32)).astype(np.uint32))

    def i_v_mul_hi_u32(self, wv, r):
        a = [int(x) for x in self.src(wv, r.items[1], 1)]
        b = [int(x) for x in self.src(wv, r.items[2], 1)]
        self.vout(wv, r, np.array([(x * y) >> 32 for x, y in zip(a, b)], dtype=np.uint32))

    def i_v_min_i32(self, wv, r):
        self.iop(wv, r, np.minimum, signed_=True)

    def i_v_max_i32(self, wv, r):
        self.iop(wv, r, np.maximum, signed_=True)

    def i_v_min_u32(self, wv, r):
        self.iop(wv, r, np.minimum)

    def i_v_max_u32(self, wv, r):
        self.iop(wv, r, np.maximum)

    def i_v_med3_i32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: np.median(np.stack([a, b, c]), axis=0).astype(np.int64), 3, True)

    def i_v_max3_i32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: np.maximum(np.maximum(a, b), c), 3, True)

    def i_v_min3_i32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: np.minimum(np.minimum(a, b), c), 3, True)

    def i_v_bfe_u32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: (a >> (b & 31)) & ((1 << (c & 31)) - 1), 3)

    def i_v_bfe_i32(self, wv, r):
        a = self.src(wv, r.items[1], 1).astype(np.int64)
        b = self.src(wv, r.items[2], 1).astype(np.int64) & 31
        c = self.src(wv, r.items[3], 1).astype(np.int64) & 31
        x = (a >> b) & ((1 << c) - 1)
        x = np.where((c > 0) & ((x >> np.maximum(c - 1, 0)) & 1 == 1), x - (1 << c), x)
        self.vout(wv, r, (x & MASK32).astype(np.uint32))

    def i_v_bfi_b32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: (a & b) | (~a & c), 3)

    def i_v_alignbit_b32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: ((a << 32) | b) >> (c & 31), 3)

    def i_v_alignbyte_b32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: ((a << 32) | b) >> (8 * (c & 3)), 3)

    def i_v_lshl_add_u32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: (a << (b & 31)) + c, 3)

    def i_v_add_lshl_u32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: ((a + b) & MASK32) << (c & 31), 3)

    def i_v_lshl_or_b32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: (a << (b & 31)) | c, 3)

    def i_v_and_or_b32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: (a & b) | c, 3)

    def i_v_or3_b32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: a | b | c, 3)

    def i_v_xor3_b32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: a ^ b ^ c, 3)

    def i_v_add3_u32(self, wv, r):
        self.iop(wv, r, lambda a, b, c: a + b + c, 3)

    def i_v_perm_b32(self, wv, r):
        a = self.src(wv, r.items[1], 1).astype(np.uint64)
        b = self.src(wv, r.items[2], 1).astype(np.uint64)
        sel = self.src(wv, r.items[3], 1)
        x = (a << np.uint64(32)) | b
        out = np.zeros(32, dtype=np.uint32)
        for byte in range(4):
            s = ((sel >> (8 * byte)) & 0xff).astype(np.int64)
            v = np.zeros(32, dtype=np.int64)
            lo = s < 8
            v = np.where(lo, (x >> (8 * np.minimum(s, 7)).astype(np.uint64)).astype(np.int64) & 0xff, v)
            v = np.where(s == 12, 0, v)
            v = np.where(s >= 13, 0xff, v)
            # 8..11: sign replicate
            for q, bit in ((8, 15), (9, 31), (10, 47), (11, 63)):
                v = np.where(s == q, np.where((x >> np.uint64(bit)) & np.uint64(1), 0xff, 0).astype(np.int64), v)
            out |= (v.astype(np.uint32) << (8 * byte))
        self.vout(wv, r, out)

    def i_v_mbcnt_lo_u32_b32(self, wv, r):
        m = self.src(wv, r.items[1], 1)
        c = self.src(wv, r.items[2], 1)
        lanes = np.arange(32, dtype=np.uint32)
        cnt = np.array([bin(int(mm) & ((1 << int(l)) - 1)).count("1") for mm, l in zip(m, lanes)], dtype=np.uint32)
        self.vout(wv, r, cnt + c)

    def i_v_bcnt_u32_b32(self, wv, r):
        a = self.src(wv, r.items[1], 1)
        b = self.src(wv, r.items[2], 1)
        self.vout(wv, r, np.array([bin(int(x)).count("1") for x in a], dtype=np.uint32) + b)

    def i_v_lshlrev_b64(self, wv, r):
        s = self.src(wv, r.items[1], 1).astype(np.uint64)
        lo, hi = self.vread(wv, r.items[2], 2)
        x = lo.astype(np.uint64) | (hi.astype(np.uint64) << np.uint64(32))
        x = x << (s & np.uint64(63))
        self.vout(wv, r, (x & np.uint64(MASK32)).astype(np.uint32), 0)
        self.vout(wv, r, (x >> np.uint64(32)).astype(np.uint32), 1)

    def mask_of(self, bools):
        b = 0
        for i, x in enumerate(bools):
            if x:
                b |= 1 << i
        return b

    def i_v_cndmask_b32(self, wv, r):
        a = self.src(wv, r.items[1], 1)
        b = self.src(wv, r.items[2], 1)
        if r.name.endswith("_e64"):
            m = self.sread(wv, r.items[3], 1)[0]
        else:
            m = int(wv.s[106])
        sel = np.array([(m >> i) & 1 for i in range(32)], dtype=bool)
        if r.items[1].mods or r.items[2].mods:
            a = fp.bits(self.fsrc(wv, r.items[1]))
            b = fp.bits(self.fsrc(wv, r.items[2]))
        self.vout(wv, r, np.where(sel, b, a))

    def carry(self, wv, out_reg, bools):
        m = self.lanes(wv)
        old = int(wv.s[out_reg]) if out_reg != 124 else 0
        new = 0
        for i in range(32):
            bit = (bools[i] if m[i] else 0)
            if m[i]:
                new |= int(bit) << i
            else:
                new |= old & (1 << i)
        if out_reg != 124:
            wv.s[out_reg] = new

    def i_v_add_co_u32(self, wv, r):
        a = self.src(wv, r.items[2], 1).astype(np.uint64)
        b = self.src(wv, r.items[3], 1).astype(np.uint64)
        x = a + b
        self.vout(wv, r, (x & np.uint64(MASK32)).astype(np.uint32))
        self.carry(wv, r.items[1].value, (x >> np.uint64(32)) != 0)

    def i_v_sub_co_u32(self, wv, r):
        a = self.src(wv, r.items[2], 1).astype(np.int64)
        b = self.src(wv, r.items[3], 1).astype(np.int64)
        x = a - b
        self.vout(wv, r, (x & MASK32).astype(np.uint32))
        self.carry(wv, r.items[1].value, x < 0)

    def i_v_add_co_ci_u32(self, wv, r):
        if r.name.endswith("_e64"):
            a = self.src(wv, r.items[2], 1).astype(np.uint64)
            b = self.src(wv, r.items[3], 1).astype(np.uint64)
            ci = self.sread(wv, r.items[4], 1)[0]
            co = r.items[1].value
        else:
            a = self.src(wv, r.items[2], 1).astype(np.uint64)
            b = self.src(wv, r.items[3], 1).astype(np.uint64)
            ci = int(wv.s[106])
            co = 106
        c = np.array([(ci >> i) & 1 for i in range(32)], dtype=np.uint64)
        x = a + b + c
        self.vout(wv, r, (x & np.uint64(MASK32)).astype(np.uint32))
        self.carry(wv, co, (x >> np.uint64(32)) != 0)

    def i_v_mad_u64_u32(self, wv, r):
        a = self.src(wv, r.items[2], 1)
        b = self.src(wv, r.items[3], 1)
        clo, chi = self.vread(wv, r.items[4], 2)
        x = [int(p) * int(q) + (int(l) | (int(h) << 32)) for p, q, l, h in zip(a, b, clo, chi)]
        x = [v & ((1 << 64) - 1) for v in x]
        self.vout(wv, r, np.array([v & MASK32 for v in x], dtype=np.uint32), 0)
        self.vout(wv, r, np.array([v >> 32 for v in x], dtype=np.uint32), 1)
        self.carry(wv, r.items[1].value, np.zeros(32, dtype=bool))

    # --------------------------------------------------- division, scaling
    def i_v_div_scale_f32(self, wv, r):
        """the RDNA3 ISA guide's V_DIV_SCALE_F32. Which way the quotient was
        scaled (the denominator up: the result is small by 2^64; the
        numerator up: large by 2^64) is kept per lane for v_div_fmas_f32,
        whose scale the guide gives for the denominator's case; the model
        keeps the sequence's result correctly rounded in both"""
        s0, s1, s2 = (self.fsrc(wv, r.items[i]) for i in (2, 3, 4))
        d = s0.astype(np.float64).copy()
        vcc = np.zeros(32, dtype=bool)
        if not hasattr(wv, "div_dir"):
            wv.div_dir = np.zeros(32, dtype=np.int64)
        tiny = 2.0 ** -126
        with np.errstate(all="ignore"):
            e1 = np.frexp(s1)[1]
            e2 = np.frexp(s2)[1]
            for i in range(32):
                a0, a1, a2 = float(s0[i]), float(s1[i]), float(s2[i])
                if a2 == 0 or a1 == 0 or not np.isfinite(a1) or not np.isfinite(a2):
                    d[i] = np.nan if (a2 == 0 or a1 == 0) else d[i]
                    continue
                if e2[i] - e1[i] >= 96:
                    vcc[i] = True
                    wv.div_dir[i] = 64
                    if a0 == a1:
                        d[i] = a0 * 2.0 ** 64
                elif abs(a1) < tiny:
                    d[i] = a0 * 2.0 ** 64
                elif abs(1.0 / a1) < tiny and abs(a2 / a1) < tiny:
                    vcc[i] = True
                    wv.div_dir[i] = 64
                    if a0 == a1:
                        d[i] = a0 * 2.0 ** 64
                elif abs(1.0 / a1) < tiny:
                    d[i] = a0 * 2.0 ** -64
                elif abs(a2 / a1) < tiny:
                    vcc[i] = True
                    wv.div_dir[i] = -64
                    if a0 == a2:
                        d[i] = a0 * 2.0 ** 64
                elif e2[i] - 1 <= -127 + 23:
                    d[i] = a0 * 2.0 ** 64
        self.vout(wv, r, fp.bits(d.astype(np.float32)))
        self.carry(wv, r.items[1].value, vcc)

    def i_v_div_fmas_f32(self, wv, r):
        from fractions import Fraction
        a, b, c = (self.fsrc(wv, r.items[i]) for i in (1, 2, 3))
        vcc = int(wv.s[106])
        res = fp.fma32(a, b, c)
        for i in range(32):
            if (vcc >> i) & 1:
                ex = Fraction(float(a[i])) * Fraction(float(b[i])) + Fraction(float(c[i]))
                ex *= Fraction(2) ** int(getattr(wv, "div_dir", np.zeros(32, dtype=np.int64))[i] or 64)
                res[i] = self.round_f32(ex)
        self.vout(wv, r, fp.bits(res))

    @staticmethod
    def round_f32(fr):
        """a Fraction rounded to binary32, nearest even (overflow: inf)"""
        from fractions import Fraction
        if fr == 0:
            return np.float32(0)
        sign = -1 if fr < 0 else 1
        fr = abs(fr)
        e = fr.numerator.bit_length() - fr.denominator.bit_length()
        if Fraction(2) ** e > fr:
            e -= 1
        e = max(e, -126)
        ulp = Fraction(2) ** (e - 23)
        q = fr / ulp
        n = q.numerator // q.denominator
        rem = q - n
        if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n % 2):
            n += 1
        v = n * ulp
        if v >= Fraction(2) ** 128:
            return np.float32(sign * np.inf)
        return np.float32(sign * float(v))

    @staticmethod
    def round_tiny(fr):
        """a Fraction rounded to binary32 (denormal range), nearest even"""
        from fractions import Fraction
        q = fr / Fraction(1, 2 ** 149)
        n = int(q)
        rem = q - n
        if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n % 2):
            n += 1
        return np.float32(n * 2.0 ** -149)

    def i_v_div_fixup_f32(self, wv, r):
        q, den, num = (self.fsrc(wv, r.items[i]) for i in (1, 2, 3))
        with np.errstate(all="ignore"):
            sign = np.signbit(den) ^ np.signbit(num)
            res = np.where(sign, -np.abs(q), np.abs(q)).astype(np.float32)
            nan = np.isnan(den) | np.isnan(num) | ((den == 0) & (num == 0)) | (np.isinf(den) & np.isinf(num))
            inf = ((den == 0) | np.isinf(num)) & ~nan
            zero = (np.isinf(den) | (num == 0)) & ~nan & ~inf
            res = np.where(inf, np.where(sign, -np.inf, np.inf), res)
            res = np.where(zero, np.where(sign, -0.0, 0.0), res)
            res = np.where(nan, np.float32(np.nan), res).astype(np.float32)
        self.vout(wv, r, fp.bits(res))

    # -------------------------------------------------------- binary64
    def dsrc(self, wv, it):
        """a source as 32 lanes of binary64: a register pair, an inline constant (a float's is the binary64 one), a literal: the high word"""
        v = it.value
        if it.kind == 3 and (v >> 32) & 1:
            lo, hi = np.zeros(32, dtype=np.uint32), np.full(32, v & MASK32, dtype=np.uint32)
        elif it.kind == 3 and 240 <= (v & 0x1ff) <= 247:
            x = np.full(32, {0: 0.5, 1: 1.0, 2: 2.0, 3: 4.0}[(v - 240) >> 1] * (-1 if v & 1 else 1), dtype=np.float64)
            lo, hi = self.pair(x)
        else:
            lo, hi = self.vread(wv, it, 2)
        x = (lo.astype(np.uint64) | (hi.astype(np.uint64) << np.uint64(32))).view(np.float64).copy()
        if it.mods & 2:
            x = np.abs(x)
        return -x if it.mods & 1 else x

    @staticmethod
    def pair(x):
        b = np.asarray(x, dtype=np.float64).view(np.uint64)
        return (b & np.uint64(MASK32)).astype(np.uint32), (b >> np.uint64(32)).astype(np.uint32)

    def dout(self, wv, r, x):
        lo, hi = self.pair(x)
        self.vout(wv, r, lo, 0)
        self.vout(wv, r, hi, 1)

    def i_v_add_f64(self, wv, r):
        with np.errstate(all="ignore"):
            self.dout(wv, r, self.dsrc(wv, r.items[1]) + self.dsrc(wv, r.items[2]))

    def i_v_mul_f64(self, wv, r):
        with np.errstate(all="ignore"):
            self.dout(wv, r, self.dsrc(wv, r.items[1]) * self.dsrc(wv, r.items[2]))

    def i_v_fma_f64(self, wv, r):
        self.dout(wv, r, fp.fma64(*(self.dsrc(wv, r.items[i]) for i in (1, 2, 3))))

    def i_v_rndne_f64(self, wv, r):
        with np.errstate(all="ignore"):
            self.dout(wv, r, np.rint(self.dsrc(wv, r.items[1])))

    def i_v_rcp_f64(self, wv, r):
        """an approximation, about 2^-24 off at most (the ISA guide's 2^29 ulp): with perturb, a random part of that"""
        x = self.dsrc(wv, r.items[1])
        with np.errstate(all="ignore"):
            e = 1.0 / x
            if self.perturb:
                e = e * (1.0 + np.random.default_rng(len(self.counts)).uniform(-1, 1, 32) * 2.0 ** -24)
        self.dout(wv, r, e)

    def i_v_ldexp_f64(self, wv, r):
        x, e = self.dsrc(wv, r.items[1]), self.src(wv, r.items[2], 1).view(np.int32)
        with np.errstate(all="ignore"):
            self.dout(wv, r, np.ldexp(x, np.clip(e, -4000, 4000)))

    def i_v_cvt_f64_f32(self, wv, r):
        with np.errstate(all="ignore"):
            self.dout(wv, r, self.fsrc(wv, r.items[1]).astype(np.float64))

    def i_v_cvt_f32_f64(self, wv, r):
        with np.errstate(all="ignore"):
            self.vout(wv, r, fp.bits(self.dsrc(wv, r.items[1]).astype(np.float32)))

    def i_v_cvt_f64_i32(self, wv, r):
        self.dout(wv, r, self.src(wv, r.items[1], 1).view(np.int32).astype(np.float64))

    def i_v_cvt_i32_f64(self, wv, r):
        x = self.dsrc(wv, r.items[1])
        with np.errstate(all="ignore"):
            y = np.where(np.isnan(x), 0, np.clip(np.trunc(x), -2 ** 31, 2 ** 31 - 1))
        self.vout(wv, r, (y.astype(np.int64) & MASK32).astype(np.uint32))

    # ------------------------------------------------------------- VOPC
    def cmp(self, wv, r, name):
        e64 = r.name.endswith("_e64")
        it = r.items
        if name.startswith("v_cmpx_"):
            a, b = it[0], it[1]
            out = 126
            op = name[7:]
        elif e64:
            out, a, b = it[0].value, it[1], it[2]
            op = name[6:]
        else:
            out, a, b = 106, it[1], it[2]
            op = name[6:]
        c, t = op.rsplit("_", 1)
        if t in ("f32", "f64"):
            if c == "class":
                x = self.fsrc(wv, a)
                m = self.src(wv, b, 1)
                res = np.zeros(32, dtype=bool)
                xb = fp.bits(x)
                cls = np.where(np.isnan(x), np.where((xb >> 22) & 1, 1, 0),
                       np.where(np.isinf(x), np.where(x < 0, 2, 9),
                       np.where(x == 0, np.where(np.signbit(x), 5, 6),
                       np.where(np.abs(x) < 2.0 ** -126, np.where(x < 0, 4, 7),
                                np.where(x < 0, 3, 8)))))
                res = ((m >> cls.astype(np.uint32)) & 1) == 1
            else:
                x, y = (self.fsrc if t == "f32" else self.dsrc)(wv, a), (self.fsrc if t == "f32" else self.dsrc)(wv, b)
                with np.errstate(all="ignore"):
                    res = {"lt": x < y, "eq": x == y, "le": x <= y, "gt": x > y, "lg": (x < y) | (x > y),
                           "ge": x >= y, "o": ~(np.isnan(x) | np.isnan(y)), "u": np.isnan(x) | np.isnan(y),
                           "nge": ~(x >= y), "nlg": ~((x < y) | (x > y)), "ngt": ~(x > y), "nle": ~(x <= y),
                           "neq": ~(x == y), "nlt": ~(x < y)}[c]
        else:
            x = self.src(wv, a, 1).astype(np.int64)
            y = self.src(wv, b, 1).astype(np.int64)
            if t == "i32":
                x = np.where(x >= 2 ** 31, x - 2 ** 32, x)
                y = np.where(y >= 2 ** 31, y - 2 ** 32, y)
            res = {"lt": x < y, "eq": x == y, "le": x <= y, "gt": x > y, "ne": x != y, "ge": x >= y}[c]
        if out == 126:
            m = self.lanes(wv)
            wv.s[126] = self.mask_of(res & m)
        else:
            self.carry(wv, out, res)

    def __getattr__(self, name):
        if name.startswith("i_v_cmp"):
            return lambda wv, r: self.cmp(wv, r, name[2:])
        raise AttributeError(name)

    # ------------------------------------------------------------- cross-lane
    def dpp_src(self, wv, x, ctrl, flags, old):
        """the DPP-permuted values of x (32 lanes) and the lanes that write"""
        lanes = np.arange(32)
        row = lanes // 16
        li = lanes % 16
        if ctrl < 0x100:
            q = [(ctrl >> (2 * i)) & 3 for i in range(4)]
            srcl = (lanes & ~3) + np.array([q[l & 3] for l in lanes])
        else:
            base, n = ctrl & 0x1f0, ctrl & 0xf
            if base == 0x100:                              # row_shl: lane reads lane + n
                s = li + n
                srcl = np.where(s < 16, row * 16 + s, -1)
            elif base == 0x110:
                s = li - n
                srcl = np.where(s >= 0, row * 16 + s, -1)
            elif base == 0x120:
                srcl = row * 16 + (li - n) % 16
            elif ctrl == 0x140:
                srcl = row * 16 + (15 - li)
            elif ctrl == 0x141:
                srcl = row * 16 + (li & 8) + (7 - (li & 7))
            elif base == 0x150:
                srcl = row * 16 + n
            elif base == 0x160:
                srcl = row * 16 + (li ^ n)
            else:
                raise EmuError("DPP control %#x" % ctrl)
        act = self.lanes(wv)
        valid = srcl >= 0
        src_act = np.array([act[s] if s >= 0 else False for s in srcl])
        if not (flags & 2):
            valid = valid & src_act
        val = np.array([x[s] if s >= 0 else 0 for s in srcl], dtype=np.uint32)
        if flags & 1:
            val = np.where(valid, val, 0)
            write = np.ones(32, dtype=bool)
        else:
            write = valid
        return val, write

    def dpp(self, wv, r, base):
        it = r.items
        ctrl_it = [x for x in it if x.kind == 9][0]
        ops = [x for x in it if x.kind != 9]
        n0 = ops[1].value - 256
        self.need(wv, [n0])
        n = self.dst(r)
        self.need(wv, [n])
        val, write = self.dpp_src(wv, wv.v[n0], ctrl_it.value, ctrl_it.mods, wv.v[n])
        saved = wv.v[n0].copy()
        # run the base op with src0 replaced by the permuted values
        tmp, own = min(len(wv.v), 255), len(wv.v)     # (a register behind the kernel's own; one that has all gets it back)
        kept = wv.v[255].copy() if own > 255 else None
        wv.v = np.vstack([wv.v[:tmp], val[None, :]])
        from copy import copy
        r2 = copy(r)
        it2 = list(ops)
        x0 = isarec.Item(1, 1, ops[1].mods, 256 + tmp)
        it2[1] = x0
        r2.items = it2
        r2.name = base
        before = wv.v[n].copy()
        h = getattr(self, "i_" + base)
        h(wv, r2)
        wv.v = wv.v[:tmp] if kept is None else np.vstack([wv.v[:tmp], (wv.v[255] if n == 255 else kept)[None, :]])
        wv.v[n] = np.where(write, wv.v[n], before)
        wv.v[n0] = saved if n0 != n else wv.v[n0]

    def permlane(self, wv, r, cross):
        n = self.dst(r)
        x = self.src(wv, r.items[1], 1)
        lo = self.sread(wv, r.items[2], 1)[0]
        hi = self.sread(wv, r.items[3], 1)[0]
        sel = (lo | (hi << 32))
        out = np.zeros(32, dtype=np.uint32)
        for l in range(32):
            rw = l // 16
            s = (sel >> (4 * (l % 16))) & 15
            srow = (1 - rw) if cross else rw
            out[l] = x[srow * 16 + s]
        self.vout(wv, r, out)

    def i_v_permlane16_b32(self, wv, r):
        self.permlane(wv, r, False)

    def i_v_permlanex16_b32(self, wv, r):
        self.permlane(wv, r, True)

    # ------------------------------------------------------------- VOP3P
    def i_v_dot4_i32_iu8(self, wv, r):
        a = self.src(wv, r.items[1], 1)
        b = self.src(wv, r.items[2], 1)
        c = self.src(wv, r.items[3], 1).view(np.int32).astype(np.int64)
        neg = r.items[4].value
        acc = c.copy()
        for k in range(4):
            x = ((a >> (8 * k)) & 0xff).astype(np.int64)
            y = ((b >> (8 * k)) & 0xff).astype(np.int64)
            if neg & 1:
                x = np.where(x >= 128, x - 256, x)
            if neg & 2:
                y = np.where(y >= 128, y - 256, y)
            acc += x * y
        self.vout(wv, r, (acc & MASK32).astype(np.uint32))

    def i_v_dot4_u32_u8(self, wv, r):
        a = self.src(wv, r.items[1], 1).astype(np.int64)
        b = self.src(wv, r.items[2], 1).astype(np.int64)
        acc = self.src(wv, r.items[3], 1).astype(np.int64)
        for k in range(4):
            acc += ((a >> (8 * k)) & 0xff) * ((b >> (8 * k)) & 0xff)
        self.vout(wv, r, (acc & MASK32).astype(np.uint32))

    def i_v_wmma_i32_16x16x16_iu8(self, wv, r):
        """D = A B + C: A [16 m][16 k] (lane m, its 4 VGPRs' bytes k), B
        [16 k][16 n] (lane n, its bytes k), lanes 16-31 the same; C, D: VGPR
        i, lane l = (m = 2 i + l / 16, n = l % 16). neg_lo bit 0 / 1: A / B
        signed"""
        if not self.lanes(wv).all():
            raise EmuError("@%04x: WMMA needs all 32 lanes" % r.pc)
        A = np.stack(self.vread(wv, r.items[1], 4))          # [4 vgprs][32 lanes]
        B = np.stack(self.vread(wv, r.items[2], 4))
        C = np.stack(self.vread(wv, r.items[3], 8)).view(np.int32).astype(np.int64)
        neg = r.items[4].value
        if not (np.array_equal(A[:, :16], A[:, 16:]) and np.array_equal(B[:, :16], B[:, 16:])):
            raise EmuError("@%04x: WMMA A/B not replicated across the half-waves" % r.pc)
        Am = np.ascontiguousarray(A[:, :16].T).view(np.int8 if neg & 1 else np.uint8).astype(np.int64)   # [m][k]
        Bm = np.ascontiguousarray(B[:, :16].T).view(np.int8 if neg & 2 else np.uint8).astype(np.int64)   # [n][k]
        D = Am @ Bm.T                                        # [m][n]
        lanes = np.arange(32)
        for i in range(8):
            out = C[i] + D[2 * i + (lanes >> 4), lanes & 15]
            self.vout(wv, r, (out & MASK32).astype(np.uint32), i)

    def i_v_wmma_f32_16x16x16_f16(self, wv, r):
        A = np.stack(self.vread(wv, r.items[1], 8))
        B = np.stack(self.vread(wv, r.items[2], 8))
        C = fp.flt(np.stack(self.vread(wv, r.items[3], 8))).astype(np.float64)

        def mat(X):
            m = np.zeros((16, 16))
            for ln in range(16):
                for j in range(8):
                    for h in range(2):
                        m[ln, 2 * j + h] = float(fp.f16_to_f32(np.uint16((int(X[j, ln]) >> (16 * h)) & 0xffff)))
            return m
        D = mat(A) @ mat(B).T
        for i in range(8):
            out = np.array([C[i, ln] + D[2 * i + (ln >> 4), ln & 15] for ln in range(32)], dtype=np.float32)
            self.vout(wv, r, fp.bits(out), i)

    # ================================================================= LDS
    def lds_addr(self, wv, it, off):
        a = self.src(wv, it, 1).astype(np.int64) + off
        return a

    def lds_check(self, a, n, m):
        lim = self.lds_limit
        if (a[m] + n > lim).any() or (a[m] < 0).any():
            raise EmuError("@%04x: LDS access past the group's %d bytes" % (self.cur.pc, lim))

    def lds_mark(self, wv, a, n, m, write):
        for x in a[m]:
            for d in range(int(x) // 4, (int(x) + n + 3) // 4):
                if write:
                    self.lds_writer[d] = (wv.wid, self.epoch)
                else:
                    w = self.lds_writer.get(d)
                    if w and w[0] != wv.wid and w[1] == self.epoch:
                        raise EmuError("@%04x: LDS read of a word wave %d wrote without a barrier between" % (
                            self.cur.pc, w[0]))

    def ds_load(self, wv, r, n, signed_=False, nbytes=None):
        dst, addr = r.items[0], r.items[1]
        off = r.items[2].value if len(r.items) > 2 else 0
        a = self.lds_addr(wv, addr, off)
        m = self.lanes(wv)
        nb = nbytes or 4 * n
        self.lds_check(a, nb, m)
        self.lds_mark(wv, a, nb, m, False)
        writes = []
        g0 = dst.value - 256
        for i in range(n):
            val = wv.v[g0 + i].copy()
            for ln in range(32):
                if m[ln]:
                    o = int(a[ln]) + 4 * i
                    if nbytes:
                        raw = int.from_bytes(bytes(self.lds[o:o + nbytes]), "little")
                        if signed_ and raw >> (8 * nbytes - 1):
                            raw -= 1 << (8 * nbytes)
                        val[ln] = raw & MASK32
                    else:
                        val[ln] = int(self.lds[o:o + 4].view(np.uint32)[0])
            self.pend(wv, g0 + i)
            writes.append(("v", g0 + i, val))
        wv.lgkm_q.append((wv.seq, "lds", writes))
        wv.seq += 1

    def pend(self, wv, g):
        if g in wv.pend_v:
            raise EmuError("@%04x: v%d loaded again while in flight" % (self.cur.pc, g))
        wv.pend_v[g] = True

    def ds_store(self, wv, r, n, nbytes=None, op=None):
        addr, data = r.items[0], r.items[1]
        off = r.items[2].value if len(r.items) > 2 else 0
        a = self.lds_addr(wv, addr, off)
        m = self.lanes(wv)
        nb = nbytes or 4 * n
        self.lds_check(a, nb, m)
        self.lds_mark(wv, a, nb, m, True)
        vals = self.vread(wv, data, n)
        for ln in range(32):
            if m[ln]:
                o = int(a[ln])
                for i in range(n):
                    v = int(vals[i][ln])
                    if op == "add":
                        old = int(self.lds[o:o + 4].view(np.uint32)[0])
                        v = (old + v) & MASK32
                    elif op == "addf":
                        old = self.lds[o:o + 4].view(np.float32)[0]
                        v = int(fp.bits(np.float32(old + fp.flt(np.uint32(v)))))
                    b = v.to_bytes(4, "little")[:nbytes] if nbytes else v.to_bytes(4, "little")
                    self.lds[o + 4 * i:o + 4 * i + len(b)] = np.frombuffer(b, dtype=np.uint8)

    def i_ds_load_b32(self, wv, r):
        self.ds_load(wv, r, 1)

    def i_ds_load_b64(self, wv, r):
        self.ds_load(wv, r, 2)

    def i_ds_load_b128(self, wv, r):
        self.ds_load(wv, r, 4)

    def i_ds_load_u8(self, wv, r):
        self.ds_load(wv, r, 1, False, 1)

    def i_ds_load_i8(self, wv, r):
        self.ds_load(wv, r, 1, True, 1)

    def i_ds_load_u16(self, wv, r):
        self.ds_load(wv, r, 1, False, 2)

    def i_ds_store_b32(self, wv, r):
        self.ds_store(wv, r, 1)

    def i_ds_store_b64(self, wv, r):
        self.ds_store(wv, r, 2)

    def i_ds_store_b128(self, wv, r):
        self.ds_store(wv, r, 4)

    def i_ds_store_b8(self, wv, r):
        self.ds_store(wv, r, 1, 1)

    def i_ds_store_b16(self, wv, r):
        self.ds_store(wv, r, 1, 2)

    def i_ds_add_u32(self, wv, r):
        self.ds_store(wv, r, 1, op="add")

    def i_ds_add_rtn_u32(self, wv, r):
        """the word before the addition, a lane after the other (a GPU's order is open: the reversed run takes them backwards)"""
        dst, addr, data = r.items[0], r.items[1], r.items[2]
        a, m = self.lds_addr(wv, addr, r.items[3].value), self.lanes(wv)
        self.lds_check(a, 4, m)
        x, g = self.vread(wv, data, 1)[0], dst.value - 256
        val = wv.v[g].copy()
        for ln in range(32)[::self.order]:
            if m[ln]:
                o = int(a[ln])
                val[ln] = int(self.lds[o:o + 4].view(np.uint32)[0])
                self.lds[o:o + 4] = np.array([(int(val[ln]) + int(x[ln])) & MASK32], np.uint32).view(np.uint8)
        self.pend(wv, g)
        wv.lgkm_q.append((wv.seq, "lds", [("v", g, val)]))
        wv.seq += 1

    def i_ds_add_f32(self, wv, r):
        self.ds_store(wv, r, 1, op="addf")

    def ds_offs(self, r):
        o0 = [x.value for x in r.items if x.kind == 10]
        o1 = [x.value for x in r.items if x.kind == 11]
        return 4 * (o0[0] if o0 else 0), 4 * (o1[0] if o1 else 0)

    def i_ds_store_2addr_b32(self, wv, r):
        addr, d0, d1 = r.items[0], r.items[1], r.items[2]
        o0, o1 = self.ds_offs(r)
        m = self.lanes(wv)
        for off, d in ((o0, d0), (o1, d1)):
            a = self.lds_addr(wv, addr, off)
            self.lds_check(a, 4, m)
            self.lds_mark(wv, a, 4, m, True)
            val = self.src(wv, d, 1)
            for ln in np.nonzero(m)[0]:
                o = int(a[ln])
                self.lds[o:o + 4] = np.frombuffer(int(val[ln]).to_bytes(4, "little"), dtype=np.uint8)

    def i_ds_load_2addr_b32(self, wv, r):
        dst, addr = r.items[0], r.items[1]
        o0, o1 = self.ds_offs(r)
        m = self.lanes(wv)
        g0 = dst.value - 256
        writes = []
        for i, off in enumerate((o0, o1)):
            a = self.lds_addr(wv, addr, off)
            self.lds_check(a, 4, m)
            self.lds_mark(wv, a, 4, m, False)
            val = wv.v[g0 + i].copy()
            for ln in np.nonzero(m)[0]:
                o = int(a[ln])
                val[ln] = int(self.lds[o:o + 4].view(np.uint32)[0])
            self.pend(wv, g0 + i)
            writes.append(("v", g0 + i, val))
        wv.lgkm_q.append((wv.seq, "lds", writes))
        wv.seq += 1

    def i_ds_bpermute_b32(self, wv, r):
        a = self.src(wv, r.items[1], 1).astype(np.int64)
        x = self.src(wv, r.items[2], 1)
        m = self.lanes(wv)
        idx = ((a + r.items[3].value) >> 2) & 31
        val = np.array([x[i] if m[i] else 0 for i in idx], dtype=np.uint32)
        g = r.items[0].value - 256
        self.pend(wv, g)
        wv.lgkm_q.append((wv.seq, "lds", [("v", g, np.where(m, val, wv.v[g]))]))
        wv.seq += 1

    # ================================================================= GLOBAL
    def g_addrs(self, wv, vaddr_it, saddr_it, off):
        if saddr_it is None:
            lo, hi = self.vread(wv, vaddr_it, 2)
            a = lo.astype(np.uint64) | (hi.astype(np.uint64) << np.uint64(32))
        else:
            s = self.sread(wv, saddr_it, 2)
            base = s[0] | (s[1] << 32)
            a = np.uint64(base) + self.src(wv, vaddr_it, 1).astype(np.uint64)
        return (a.astype(np.int64) + sext(off, 13)).astype(np.int64)

    def g_parse(self, r, load):
        it = list(r.items)
        off = 0
        glc = False
        rest = []
        for x in it:
            if x.kind == 6:
                off = x.value
            elif x.kind == 5:
                glc = glc or x.text == "glc"
            else:
                rest.append(x)
        if load:
            dst, vaddr = rest[0], rest[1]
            saddr = rest[2] if len(rest) > 2 else None
            return dst, vaddr, saddr, off
        vaddr, data = rest[0], rest[1]
        saddr = rest[2] if len(rest) > 2 else None
        return vaddr, data, saddr, off

    def gload(self, wv, r, n, nbytes=None, signed_=False):
        dst, vaddr, saddr, off = self.g_parse(r, True)
        a = self.g_addrs(wv, vaddr, saddr, off)
        m = self.lanes(wv)
        nb = nbytes or 4 * n
        if m.any():
            self.mem.check(a[m], nb)
        g0 = dst.value - 256
        writes = []
        for i in range(n):
            val = wv.v[g0 + i].copy()
            for ln in np.nonzero(m)[0]:
                o = int(a[ln]) - self.mem.base + 4 * i
                if nbytes:
                    raw = int.from_bytes(bytes(self.mem.buf[o:o + nbytes]), "little")
                    if signed_ and raw >> (8 * nbytes - 1):
                        raw -= 1 << (8 * nbytes)
                    val[ln] = raw & MASK32
                else:
                    val[ln] = int(self.mem.buf[o:o + 4].view(np.uint32)[0])
            self.pend(wv, g0 + i)
            writes.append(("v", g0 + i, val))
        wv.vm_q.append((wv.seq, writes))
        wv.seq += 1

    def gstore(self, wv, r, n, nbytes=None, atomic=None):
        vaddr, data, saddr, off = self.g_parse(r, False)
        a = self.g_addrs(wv, vaddr, saddr, off)
        m = self.lanes(wv)
        nb = nbytes or 4 * n
        if m.any():
            self.mem.check(a[m], nb, True)
        vals = self.vread(wv, data, n)
        for ln in np.nonzero(m)[0]:
            o = int(a[ln]) - self.mem.base
            for i in range(n):
                v = int(vals[i][ln])
                if atomic == "add":
                    old = int(self.mem.buf[o:o + 4].view(np.uint32)[0])
                    v = (old + v) & MASK32
                b = v.to_bytes(4, "little")[:nbytes] if nbytes else v.to_bytes(4, "little")
                self.mem.buf[o + 4 * i:o + 4 * i + len(b)] = np.frombuffer(b, dtype=np.uint8)

    def i_global_load_b32(self, wv, r):
        self.gload(wv, r, 1)

    def i_global_load_b64(self, wv, r):
        self.gload(wv, r, 2)

    def i_global_load_b96(self, wv, r):
        self.gload(wv, r, 3)

    def i_global_load_b128(self, wv, r):
        self.gload(wv, r, 4)

    def i_global_load_u8(self, wv, r):
        self.gload(wv, r, 1, 1)

    def i_global_load_i8(self, wv, r):
        self.gload(wv, r, 1, 1, True)

    def i_global_load_u16(self, wv, r):
        self.gload(wv, r, 1, 2)

    def i_global_load_i16(self, wv, r):
        self.gload(wv, r, 1, 2, True)

    def i_global_store_b32(self, wv, r):
        self.gstore(wv, r, 1)

    def i_global_store_b64(self, wv, r):
        self.gstore(wv, r, 2)

    def i_global_store_b96(self, wv, r):
        self.gstore(wv, r, 3)

    def i_global_store_b128(self, wv, r):
        self.gstore(wv, r, 4)

    def i_global_store_b8(self, wv, r):
        self.gstore(wv, r, 1, 1)

    def i_global_store_b16(self, wv, r):
        self.gstore(wv, r, 1, 2)

    def i_global_atomic_add_u32(self, wv, r):
        self.gstore(wv, r, 1, atomic="add")


def load(path, **kw):
    code, (recs, syms) = isarec.assemble(path, **kw)
    return code, recs, syms
