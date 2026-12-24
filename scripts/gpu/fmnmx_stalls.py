#!/usr/bin/env python3
"""fmnmx_stalls.py OBJ... -- six cycles between an FMNMX (FMAX / FMIN) and the
first instruction that reads its result, in upstream's sm86 kernel objects.

Upstream's kernels read some of these results 5 cycles after the FMNMX.  Where
TIE's own kernels read them 4 to 5 cycles after, an AD104 got what the register
held before (kq128.inc): the GPU doesn't wait, so the value is just wrong.
ops.sh and bm.sh run this over the objects they build, before linking:
the instruction in front of each early reader gets the missing cycles of stall
(its control word's bits 105..108), nothing else changes, and no code moves.
Every path is walked, fall-through and branch targets, as in
tests/exact/gpu/test_fmnmx_imm.py, which holds the linked kernels to it.

  fmnmx_stalls.py OBJ...     rewrites the objects, one line for each
Exit status 1 if an object has none of the kernels or a site cannot be
stalled that way."""
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "00-engine", "tools", "sass-toolchain"))
sys.path.insert(0, os.path.join(HERE, "xemu"))
import elfimg  # noqa: E402
from codec import decode  # noqa: E402
from hazards import operands  # noqa: E402

NEED = 6                        # cycles from an FMNMX to a read of its result
MAX_STALL = 11                  # above it the control word wants the yield form


def code_of(data, syms):
    """-> {pc: instruction}, [(offset, kernel)] of an image"""
    starts = sorted((a, n) for n, a in syms.items() if n.startswith("k_") and "." not in n)
    code = {}
    if starts:
        for pc in range(starts[0][0], len(data) - 15, 16):
            try:
                code[pc] = decode(int.from_bytes(data[pc:pc + 16], "little"), pc, "SM86")
            except ValueError:
                pass                    # tables and padding: no path goes through them
    return code, starts


def early(code):
    """-> [(FMNMX's pc, reader's pc, pc of the instruction issued before it, cycles)]"""
    found = set()
    for pc, ins in code.items():
        if ins.form.name != "FMNMX" or ins.guard == 15:
            continue
        w = operands(ins).writes
        todo = [(pc + 16, pc, max(ins.control.stall, 1))]
        seen = set()
        while todo:
            at, before, dist = todo.pop()
            i = code.get(at)
            if i is None or dist >= NEED or (at, dist) in seen:
                continue
            seen.add((at, dist))
            e = operands(i)
            if e.reads & w and i.guard != 15:
                found.add((pc, at, before, dist))
            if e.writes & w and i.guard == 7:
                continue                # written again in every lane
            nxt = dist + max(i.control.stall, 1)
            if i.form.name == "BRA" and i.guard != 15:
                todo.append((i.branch_target(), at, nxt))
            if i.form.name in ("BRA", "EXIT") and i.guard == 7:
                continue
            todo.append((at + 16, at, nxt))
    return sorted(found)


def rodata_at(b):
    """The file offset of .rodata, the section elfimg.load reads"""
    shoff, = struct.unpack_from("<Q", b, 0x28)
    entsize, num, strndx = struct.unpack_from("<HHH", b, 0x3a)
    names, = struct.unpack_from("<Q", b, shoff + strndx * entsize + 0x18)
    for i in range(num):
        h = shoff + i * entsize
        n = names + struct.unpack_from("<I", b, h)[0]
        if b[n:b.index(b"\0", n)] == b".rodata":
            return struct.unpack_from("<Q", b, h + 0x18)[0]
    raise SystemExit("fmnmx_stalls: no .rodata")


def fix(path):
    n = 0
    while True:
        data, syms = elfimg.load(path)
        code, starts = code_of(data, syms)
        if not starts:
            raise SystemExit("fmnmx_stalls: %s has no kernels" % path)
        sites = early(code)
        if not sites:
            return n
        more = {}
        for _, at, before, dist in sites:
            more[before] = max(more.get(before, 0), NEED - dist)
        with open(path, "r+b") as f:
            base = rodata_at(f.read())
            for pc, d in more.items():
                stall = max(code[pc].control.stall, 1) + d
                if stall > MAX_STALL:
                    raise SystemExit("fmnmx_stalls: %s: no room for %d more cycles at %#x" % (path, d, pc))
                w = int.from_bytes(data[pc:pc + 16], "little")
                w = w & ~(15 << 105) | stall << 105
                f.seek(base + pc)
                f.write(w.to_bytes(16, "little"))
        n += len(more)


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: fmnmx_stalls.py OBJ...")
    for path in sys.argv[1:]:
        print("fmnmx_stalls: %s: %d stalls raised" % (os.path.basename(path), fix(path)))


if __name__ == "__main__":
    main()
