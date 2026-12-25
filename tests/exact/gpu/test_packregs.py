#!/usr/bin/env python3
"""test_packregs.py [TIEOPS ...] -- every row of each NVIDIA pack as it was built, and of the ARM64 engine's
(gpu/arm64/rows120.s), and every launch that a row's writer adds (QNEW): does a card start it, and has it the registers
its kernel names?  An emulator shows neither: a card stops such a launch with Xid 13.

The launch: an SM has 65,536 registers for the threads of a group, a thread's in eights.  A Blackwell card adds two of
its own to what a launch asks for: with 512 threads an RTX PRO 4500 started 126 registers and not 127 (gpt-oss's
attention for a written token asked for 128).

The kernel: up to Ada the two top registers of what a launch asks for are the card's, so the highest that a kernel may
name is count - 3 (test_xregs.py); Blackwell's two come on top, and k_h_attn_1bw has run there with R125 of 126.

TIEOPS: build/gpu/ops/tieops, build/gpu/ops_sm120/tieops and build/gpu/ops_sm70/tieops (scripts/gpu/ops*.sh) if none is
given.  The kernels are read in their sm86 form, a V100's (sm70) in theirs, by a run of this file for that pack alone."""
import glob
import os
import re
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
SM86 = os.path.join(ROOT, "build", "gpu", "ops", "tieops")
PE_SIZE, PE_KERNEL, PE_REGS = 96, 24, 32        # ops.inc


class Program:
    """a built tieops: its symbols, and bytes by address"""

    def __init__(self, path):
        self.b = open(path, "rb").read()
        self.syms = {}
        for line in subprocess.run(["nm", path], capture_output=True, text=True, check=True).stdout.split("\n"):
            p = line.split()
            if len(p) == 3:
                self.syms[p[2]] = int(p[0], 16)
        off, = struct.unpack_from("<Q", self.b, 32)
        size, n = struct.unpack_from("<HH", self.b, 54)
        self.segs = [struct.unpack_from("<6Q", self.b, off + i * size + 8)[:5] for i in range(n)
                     if struct.unpack_from("<I", self.b, off + i * size)[0] == 1]        # PT_LOAD: offset, va, pa, bytes, memory
        self.starts = sorted({a for s, a in self.syms.items() if "." not in s})

    def at(self, va):
        return next(o + va - v for o, v, _, n, _ in self.segs if v <= va < v + n)

    def name(self):
        o = self.at(self.syms["pack_name"])
        return self.b[o:self.b.index(b"\0", o)].decode()

    def rows(self):
        """(the kernel's names, registers, threads) of each row"""
        names = {}
        for s, a in self.syms.items():
            names.setdefault(a, []).append(s)
        for r in range(self.at(self.syms["pack_table"]), self.at(self.syms["pack_table_end"]), PE_SIZE):
            k, regs, _, threads = struct.unpack_from("<Q3I", self.b, r + PE_KERNEL)
            yield names.get(k, []), regs, threads

    def body(self, sym):
        a = self.syms[sym]
        b = min([x for x in self.starts if x > a] + [a + (1 << 20)])
        o = self.at(a)
        return self.b[o:o + b - a]


class Arm:
    """the ARM64 engine's kernels (pack120.xz), as Program's symbols and bodies"""

    def __init__(self):
        sys.path.insert(0, os.path.join(ROOT, "gpu", "arm64"))
        import gen
        with tempfile.TemporaryDirectory() as d:
            gen.unpack(d)
            self.image = open(os.path.join(d, "kernels120.bin"), "rb").read()
        self.syms = {k: int(a, 0) for k, a in re.findall(r"\bKO_(\w+), (0x\w+|\d+)", open(os.path.join(ROOT, "gpu", "arm64", "kernels120.inc")).read())}

    def body(self, sym):
        a = self.syms[sym]
        return self.image[a:min([x for x in self.syms.values() if x > a] + [len(self.image)])]


def highest(xemu, table, code):
    """-> (the highest register that the code names, its instructions that no macro of ours fits)"""
    top, odd = -1, 0
    for pc in range(0, len(code) - 15, 16):
        w = int.from_bytes(code[pc:pc + 16], "little")
        if not w or code[pc:pc + 16] == b"\x90" * 16:          # (what fills up to the next kernel)
            continue
        ins = table.decode(w, pc)
        if ins.name == "?":
            odd += 1
            continue
        try:
            d, s, _, _ = xemu.Cta.regs_of(None, ins)
        except Exception:
            odd += 1
            continue
        top = max([top] + list(xemu.Cta.expand(d + s)))
    return top, odd


def fits(pack, regs, threads):
    own = 2 if pack.startswith("sm12") else 0
    return ((regs + own + 7) & ~7) * threads <= 65536


def spare(pack):                        # the registers at the top of a launch's that its kernel may not name
    return 0 if pack.startswith("sm12") else 2


def launches():
    """the launches that rows' writers add: (file and line, kernel, registers, threads)"""
    d = os.path.join(ROOT, "gpu", "bm", "kernels", "sm86")
    defs = dict(re.findall(r"^%define (\w+)\s+(\w+)", open(os.path.join(d, "tie_rows.inc")).read(), re.M))
    for path in sorted(glob.glob(os.path.join(d, "*.inc")) + [os.path.join(d, "ops_pack.asm")]):
        for i, line in enumerate(open(path), 1):
            m = re.match(r"(?:\.?\w+:)?\s*QNEW\s+(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)", line)
            if m:
                k, regs, _, threads = (defs.get(x, x) for x in m.groups())
                if regs.isdigit() and threads.isdigit():
                    yield "%s:%d" % (os.path.basename(path), i), k, int(regs), int(threads)
                else:
                    yield "%s:%d" % (os.path.basename(path), i), k, None, None


def end(bad, checked, odd, tops, unread):
    if "-v" in os.environ.get("PACKREGS", ""):
        for n, x in sorted(odd.items()):
            print("  %s: %d instructions not read" % (n, x))
    print("packregs: %d launches, %d kernels read; not read: %s" % (checked, len(tops), ", ".join(sorted(unread)) or "none"))
    bad += len(unread)
    print("packregs:", "FAIL" if bad else "ok")
    return 1 if bad else 0


def main():
    paths = sys.argv[1:] or [SM86] + [os.path.join(ROOT, "build", "gpu", x, "tieops") for x in ("ops_sm120", "ops_sm70")]
    volta = [x for x in paths if Program(x).name() == "sm70"]
    alone = os.environ.get("XEMU_ARCH") == "sm70"
    bad = checked = 0
    if volta and not alone:
        bad += subprocess.run([sys.executable, os.path.abspath(__file__)] + volta, env=dict(os.environ, XEMU_ARCH="sm70")).returncode != 0
        paths = [x for x in paths if x not in volta]
    import xemu
    import sassdec
    table = sassdec.MacroTable(xemu.MACRO_FILES)
    ref = Program(volta[0] if alone else SM86)
    odd, unread, tops = {}, set(), {}

    def top(names, own):
        for n in names:
            if n in tops:
                return tops[n]
        for q in (ref, own):                # (a kernel that one pack alone has: in its own form)
            for n in names:
                if q and n in q.syms:
                    tops[n], x = highest(xemu, table, q.body(n))
                    if x:
                        odd[n] = x
                    return tops[n]
        return None

    def look(pack, what, names, regs, threads, own=None):
        nonlocal bad, checked
        checked += 1
        if not fits(pack, regs, threads):
            print("FAIL %s, %s: %d threads of %d registers: a card doesn't start it" % (pack, what, threads, regs))
            bad += 1
        t = top(names, own)
        if t is None:
            unread.add(what)
        elif t > regs - 1 - spare(pack):
            print("FAIL %s, %s: asks for %d registers, names R%d" % (pack, what, regs, t))
            bad += 1

    bw = None
    for path in paths:
        p = Program(path)
        bw = p if p.name() == "sm120" else bw
        pack, n = p.name(), 0
        for names, regs, threads in p.rows():
            if not names or any(x.startswith("pack_absent") for x in names):
                continue
            n += 1
            what = next((x for x in names if x.startswith(("k_", "q35_k", "ma_k"))), names[0])
            look(pack, what, names, regs, threads, p)
        print("%s: %d rows" % (pack, n))
        bad += not n
    n = 0
    for where, k, regs, threads in () if alone else launches():
        n += 1
        if regs is None:
            print("FAIL %s: %s's numbers can't be read" % (where, k))
            bad += 1
            continue
        for pack in ("sm86", "sm120"):
            look(pack, "%s (%s)" % (k, where), [k], regs, threads, bw)
    if alone:
        return end(bad, checked, odd, tops, unread)
    print("%d launches that rows' writers add" % n)
    arm = re.findall(r"\.quad\s+KO_(\w+)\s*\n\s*\.word\s+(\d+), \w+, (\d+),", open(os.path.join(ROOT, "gpu", "arm64", "rows120.s")).read())
    own = Arm()
    for k, regs, threads in arm:
        look("sm120, the ARM64 engine", k, [k, "q35_" + k], int(regs), int(threads), own)
    inc = open(os.path.join(ROOT, "gpu", "arm64", "kernels120.inc")).read()
    regs, threads = (dict(re.findall(r"\b%s_(\w+), (\d+)" % x, inc)) for x in ("KR", "KB"))     # what its writers start themselves
    for k in regs:
        look("sm120, the ARM64 engine's own launch", k, [k, "q35_" + k], int(regs[k]), int(threads[k]), own)
    print("the ARM64 engine: %d rows, %d kernels that its writers start" % (len(arm), len(regs)))
    bad += not arm or not regs
    return end(bad, checked, odd, tops, unread)


if __name__ == "__main__":
    sys.exit(main())
