#!/usr/bin/env python3
"""Run a g11run trace (g11run linked with fakeamd.o: tests/hw/fakeamd.asm) on
the emulator and check every case's expected bytes: the hardware path on a
CPU, from the case files through the runner, the PM4 encoder's indirect
buffers (decoded here as the CP would read them) and the kernel arguments
it wrote, to the kernels.

  replay.py TRACE CASEDIR
"""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import emu  # noqa: E402
import kcase  # noqa: E402

ARENA = 0x4000000000
SH_BASE = 0x2c00
R = {"PGM_LO": 0x2e0c, "PGM_HI": 0x2e0d, "RSRC1": 0x2e12, "RSRC2": 0x2e13, "RSRC3": 0x2e28,
     "NUM_X": 0x2e07, "UD0": 0x2e40, "UD1": 0x2e41}


def read_trace(path):
    data = open(path, "rb").read()
    i = 0
    recs = []
    while i < len(data):
        kind, a, b, c = struct.unpack_from("<QQQQ", data, i)
        i += 32
        if kind == ord("A"):
            recs.append(("A", a, b, c))
        elif kind == ord("S"):
            ib = np.frombuffer(data, dtype=np.uint32, count=b, offset=i).copy()
            i += 4 * b
            arena = np.frombuffer(data, dtype=np.uint8, count=c, offset=i).copy()
            i += c
            recs.append(("S", a, ib, arena))
        else:
            raise SystemExit("replay: bad record at %d" % (i - 32))
    return recs


def decode(ib):
    """the IB's launches: (code VA, kernarg VA, grid, block, LDS, rsrc2)"""
    regs = {}
    out = []
    i = 0
    while i < len(ib):
        h = int(ib[i])
        if (h >> 30) != 3:
            raise SystemExit("replay: not a type-3 packet at dword %d: %08x" % (i, h))
        n = ((h >> 16) & 0x3fff) + 1
        op = (h >> 8) & 0xff
        body = ib[i + 1:i + 1 + n]
        if op == 0x76:                              # SET_SH_REG
            r0 = SH_BASE + int(body[0])
            for k, v in enumerate(body[1:]):
                regs[r0 + k] = int(v)
        elif op == 0x15:                            # DISPATCH_DIRECT
            pgm = (regs[R["PGM_LO"]] | (regs[R["PGM_HI"]] << 32)) << 8
            karg = regs[R["UD0"]] | (regs[R["UD1"]] << 32)
            rsrc2 = regs[R["RSRC2"]]
            lds = ((rsrc2 >> 15) & 0x1ff) * 512
            out.append((pgm, karg, (int(body[0]), int(body[1]), int(body[2])), regs[R["NUM_X"]], lds, rsrc2))
        elif op not in (0x46, 0x58, 0x49, 0x10):
            raise SystemExit("replay: unexpected packet %#x" % op)
        i += 1 + n
    return out


def parse_case(path):
    d = open(path, "rb").read()
    magic, nl, nb, nlen, _ = struct.unpack_from("<8sIIII", d, 0)
    assert magic == b"G11CASE2"
    name = d[24:24 + nlen].decode()
    p = (24 + nlen + 7) & ~7
    for _ in range(nl):
        kd, gx, gy, gz, blk, lds, kb, nr = struct.unpack_from("<8I", d, p)
        p += 32
        p = (p + kb + 7) & ~7
        p = (p + 8 * nr + 7) & ~7
    bufs = []
    for _ in range(nb):
        flags, fill, n = struct.unpack_from("<IIQ", d, p)
        p += 16
        if flags & 1:
            p = (p + n + 7) & ~7
        exp = None
        if flags & 2:
            exp = np.frombuffer(d, dtype=np.uint8, count=n, offset=p).copy()
            p = (p + n + 7) & ~7
        bufs.append((n, exp))
    return name, bufs


def main():
    trace, cdir = sys.argv[1], sys.argv[2]
    names = [l.strip() for l in open(os.path.join(cdir, "cases.txt")) if l.strip()]
    code, recs, syms = kcase.image()
    allocs = []
    pending = []
    case_i = 0
    fails = 0
    image_va = None
    for r in read_trace(trace):
        if r[0] == "A":
            allocs.append((r[1], r[2]))
            pending.append((r[1], r[2]))
            # the code image: enc_upload_code's VRAM, its bytes and 4 KiB
            if image_va is None and r[3] == 0 and len(code) + 4096 <= r[2] <= len(code) + 4096 + 256:
                image_va = r[1]
            continue
        _, ibva, ib, arena = r
        if case_i >= len(names):
            break
        name, cbufs = parse_case(os.path.join(cdir, names[case_i]))
        bufaddrs = [a for a, n in pending[-len(cbufs):]] if cbufs else []
        pending = []
        mem = emu.Memory(base=ARENA, size=len(arena) + (1 << 20))
        mem.buf[:len(arena)] = arena
        mem.regions = [(a, a + n) for a, n in allocs]
        e = emu.Emu(code, recs, syms, mem=mem)
        try:
            for pgm, karg, grid, blk, lds, rsrc2 in decode(ib):
                e.launch_raw(pgm - image_va, karg, grid, blk, lds, rsrc2)
            bad = []
            for (n, exp), a in zip(cbufs, bufaddrs):
                if exp is None:
                    continue
                got = mem.read(a, n)
                if not np.array_equal(got, exp):
                    k = int(np.nonzero(got != exp)[0][0])
                    bad.append("byte %d of a %d-byte buffer" % (k, n))
        except Exception as ex:        # noqa: BLE001
            bad = ["%s: %s" % (type(ex).__name__, ex)]
        if bad:
            fails += 1
            print("[FAIL] %s: %s" % (name, "; ".join(bad)))
        else:
            print("[PASS] %s (the IB: %d dwords, %d launches)" % (name, len(ib), len(decode(ib))))
        case_i += 1
    print("replay: %d cases, %d failed" % (case_i, fails))
    sys.exit(1 if fails or case_i != len(names) else 0)


if __name__ == "__main__":
    main()
