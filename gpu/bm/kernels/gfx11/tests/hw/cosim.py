#!/usr/bin/env python3
"""Run a program linked with emuamd.o (tests/hw/fakeamd.asm with -DCOSIM) on
the emulated GPU: the program's allocations and submits come through the
FIFO ./g11.req; each submit's IB is decoded as the CP would read it, its
launches run on the emulator against the arena as the program left it, and
the arena goes back on ./g11.rsp before the program's submit returns. So
tieops' whole hardware path (the PM4 encoder, the pack's rows and argument
writers, the kernels) runs a model off a GPU, and its TIE_DUMP_LOGITS can
be compared with the CPU engine's --dump-logits.

  cosim.py [-v] [--max-groups N] [--dump DIR] -- PROGRAM ARGS...

Runs in the current directory (the FIFOs are made there). -v: each launch.
--max-groups N: a launch with more workgroups runs only its first N (the LM
head over a large vocabulary: its first rows; default: all). --dump DIR:
after each launch of the program (not the load's), the memory each of its
kernel arguments points into (DIR/s<submit>_l<launch>_<kernel>_a<offset>.bin,
64 KiB at most), for comparing with a reference's steps (fwd_ref.py --dump).
"""
import os
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import emu  # noqa: E402
import kcase  # noqa: E402
from replay import ARENA, decode  # noqa: E402


def readn(f, n):
    b = bytearray()
    while len(b) < n:
        c = f.read(n - len(b))
        if not c:
            return None
        b += c
    return bytes(b)


def fences(ib):
    """the IB's RELEASE_MEM writes (64-bit data): (address, value), in order"""
    out = []
    i = 0
    while i < len(ib):
        h = int(ib[i])
        n = ((h >> 16) & 0x3fff) + 1
        if (h >> 8) & 0xff == 0x49 and int(ib[i + 2]) >> 29 == 2:
            out.append((int(ib[i + 3]) | (int(ib[i + 4]) << 32), int(ib[i + 5]) | (int(ib[i + 6]) << 32)))
        i += 1 + n
    return out


def main():
    args = sys.argv[1:]
    verbose = False
    max_groups = None
    dump_dir = None
    while args and args[0] != "--":
        a = args.pop(0)
        if a == "-v":
            verbose = True
        elif a == "--max-groups":
            max_groups = int(args.pop(0))
        elif a == "--dump":
            dump_dir = args.pop(0)
            os.makedirs(dump_dir, exist_ok=True)
        else:
            raise SystemExit(__doc__)
    if not args:
        raise SystemExit(__doc__)
    cmd = args[1:]
    code, recs, syms = kcase.image()
    names = {}
    for name, off in syms.items():
        names[off] = name
    for p in ("g11.req", "g11.rsp"):
        if os.path.exists(p):
            os.unlink(p)
        os.mkfifo(p)
    proc = subprocess.Popen(cmd)
    req = open("g11.req", "rb")
    rsp = open("g11.rsp", "wb")
    allocs = []
    image_va = None
    nsub = nlaunch = 0
    t0 = time.time()
    try:
        while True:
            h = readn(req, 32)
            if h is None:
                break
            kind, a, b, c = struct.unpack("<QQQQ", h)
            if kind == ord("A"):
                allocs.append((a, b))
                if image_va is None and c == 0 and len(code) + 4096 <= b <= len(code) + 4096 + 256:
                    image_va = a
                continue
            if kind != ord("S"):
                raise SystemExit("cosim: bad record %#x" % kind)
            ib = np.frombuffer(readn(req, 4 * b), dtype=np.uint32)
            arena = readn(req, c)
            mem = emu.Memory(base=ARENA, size=c + (1 << 20))
            mem.buf[:c] = np.frombuffer(arena, dtype=np.uint8)
            mem.regions = [(x, x + n) for x, n in allocs]
            e = emu.Emu(code, recs, syms, mem=mem)
            if image_va is None:
                raise SystemExit("cosim: no code image allocation seen")
            for pgm, karg, grid, blk, lds, rsrc2 in decode(ib):
                off = pgm - image_va
                g = grid
                if max_groups and grid[0] * grid[1] * grid[2] > max_groups:
                    g = (max_groups, 1, 1) if grid[1] == 1 and grid[2] == 1 else grid
                t1 = time.time()
                try:
                    e.launch_raw(off, karg, g, blk, lds, rsrc2)
                except emu.EmuError as ex:
                    ka = mem.read(karg, 72).view(np.uint32)
                    raise SystemExit("cosim: submit %d %s grid %s: %s\n  kernel arguments %s\n  allocations %s" % (
                        nsub, names.get(off, hex(off)), grid, ex, " ".join("%08x" % v for v in ka),
                        " ".join("%x+%x" % (x, n) for x, n in allocs)))
                nlaunch += 1
                if dump_dir and nsub > 0:
                    # every kernel argument that points into an allocation: the
                    # bytes from there (64 KiB at most), after the launch
                    ka = mem.read(karg, 72).view("<u8")
                    for j, p in enumerate(ka):
                        p = int(p)
                        for x, n in allocs:
                            if x <= p < x + n:
                                k = min(x + n - p, 65536)
                                mem.read(p, k).tofile(os.path.join(dump_dir, "s%d_l%03d_%s_a%d.bin" % (
                                    nsub, nlaunch, names.get(off, hex(off)), 8 * j)))
                                break
                if verbose:
                    print("cosim: submit %d %-16s grid %s block %d lds %d  %.2fs" % (
                        nsub, names.get(off, hex(off)), grid, blk, lds, time.time() - t1), file=sys.stderr)
            for a, v in fences(ib):            # the end-of-pipe fence, after the launches
                mem.buf[a - ARENA:a - ARENA + 8] = np.frombuffer(struct.pack("<Q", v), dtype=np.uint8)
            rsp.write(mem.buf[:c].tobytes())
            rsp.flush()
            nsub += 1
    finally:
        req.close()
        try:
            rsp.close()
        except BrokenPipeError:
            pass
        rc = proc.wait()
        for p in ("g11.req", "g11.rsp"):
            if os.path.exists(p):
                os.unlink(p)
    print("cosim: %d submits, %d launches, %.1fs; the program's exit status %d" % (
        nsub, nlaunch, time.time() - t0, rc), file=sys.stderr)
    sys.exit(rc)


if __name__ == "__main__":
    main()
