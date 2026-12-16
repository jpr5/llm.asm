#!/usr/bin/env python3
"""replay.py ENGINE TRACE [options] -- run a GPU engine's launches on the SASS
emulator: TRACE is ./trace.bin of ENGINE linked against the tracing NVRM with
TRACE_DATA=1 (scripts/gpu/trace/link.sh), which holds every byte copied to
the GPU, the CPU-visible allocations at each submit and each launch's QMD and
constant bank. Launches run in order on xemu's memory (host writes applied
as the trace has them); no GPU needed. For checking a model's exact logits
against the CPU engine on a small file.

  --stop-at-argmax N  stop before the Nth argmax launch (default 1: the
                      prompt's head) and write the logits it would read
  --logits FILE       where (float32)
  --max-ctas N        run only the first N CTAs of a larger grid (the LM
                      head over a large vocabulary: its first rows)
  --audit             the scoreboard / latency audit on the pack's kernels
                      (upstream's run without it)
  --skip K1,K2        do not run launches of these kernels (name prefixes)
  -v                  each launch
"""
import bisect
import os
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xemu  # noqa: E402

IMAGES = {"sass_kernels_start": "sass_kernels_end", "pack_code_start": "pack_code_end",
          "q35_sass_begin": "q35_sass_end"}


class DevMemory(xemu.Memory):
    """Device memory: allocations read as zeros until written (the tracing
    NVRM's arena is zeroed pages); anything else is an error."""

    def __init__(self):
        super().__init__()
        self.ranges = []

    def read(self, va, n):
        for a, size in self.ranges:
            if a <= va and va + n <= a + size:
                p0, p1 = va // self.PAGE, (va + n - 1) // self.PAGE
                for pg in range(p0, p1 + 1):
                    self._page(pg)
                break
        return super().read(va, n)


def opt(name, default, conv=int):
    return conv(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def main():
    engine, trace = sys.argv[1], sys.argv[2]
    stop_n = opt("--stop-at-argmax", 1)
    out = opt("--logits", None, str)
    max_ctas = opt("--max-ctas", 0)
    audit = "--audit" in sys.argv
    verbose = "-v" in sys.argv
    skip = opt("--skip", "", str).split(",") if "--skip" in sys.argv else []
    syms = []
    for line in subprocess.run(["nm", engine], capture_output=True, text=True).stdout.split("\n"):
        p = line.split()
        if len(p) == 3:
            syms.append((int(p[0], 16), p[2]))
    symd = dict((n, a) for a, n in syms)
    syms.sort()
    sa = [a for a, _ in syms]
    b = open(trace, "rb").read()
    mem = DevMemory()
    allocs = []
    kern_cache = {}
    nargmax = 0
    p = 0
    t0 = time.time()
    nl = 0

    def alloc_of(v):
        starts = [a for a, _ in allocs]
        i = bisect.bisect_right(starts, v) - 1
        if i >= 0 and v < allocs[i][0] + allocs[i][1]:
            return allocs[i]
        return None

    def kernels_at(pa):
        al = alloc_of(pa)
        if al is None:
            raise SystemExit("program address %#x in no allocation" % pa)
        if al[0] not in kern_cache:
            best = None
            for st, en in IMAGES.items():
                if st in symd:
                    size = symd[en] - symd[st]
                    if al[1] >= size and al[1] - size < 0x100000 and (best is None or size > best[1]):
                        best = (st, size)
            code = mem.read(al[0], best[1])
            kern_cache[al[0]] = (xemu.Kernels(code, {}), best[0])
        k, img = kern_cache[al[0]]
        off = pa - al[0]
        a = symd[img] + off
        j = bisect.bisect_right(sa, a) - 1
        name = syms[j][1] if syms[j][0] == a else "%s+%x" % (syms[j][1], a - syms[j][0])
        return k, off, name

    while p < len(b):
        t = chr(b[p])
        if t in "ADSWH":
            x, y, z = struct.unpack_from("<QQQ", b, p + 8)
            p += 32
            if t == "A":
                allocs.append((x, y))
                allocs.sort()
                mem.ranges.append((x, y))
            elif t in "DH":
                mem.write(x, b[p:p + y])
                p += (y + 7) & ~7
            elif t == "S":
                p += 4 * x
        elif t == "L":
            q = struct.unpack_from("<64I", b, p + 16)
            cb = b[p + 16 + 256:p + 16 + 1024]
            p += 16 + 1024
            pa = q[48] | ((q[49] & 0x1ffff) << 32)
            k, off, name = kernels_at(pa)
            if name.startswith("k_argmax_p1"):
                nargmax += 1
                if nargmax == stop_n:
                    lva, m = struct.unpack_from("<Q", cb, 0x160)[0], struct.unpack_from("<I", cb, 0x170)[0]
                    lg = mem.get(lva, np.float32, m)
                    print("replay: %d launches in %.0f s; logits at %#x, %d values" % (nl, time.time() - t0, lva, m))
                    if out:
                        lg.tofile(out)
                    return 0
            if any(name.startswith(x) for x in skip):
                if verbose:
                    print("      skip %s" % name, flush=True)
                continue
            grid = (q[12], q[13] & 0xffff, q[14] & 0xffff)
            block = (q[18] >> 16) & 0xffff
            smem = q[17] & 0x3ffff
            order = [(x, y, z) for z in range(grid[2]) for y in range(grid[1]) for x in range(grid[0])]
            if max_ctas and len(order) > max_ctas:
                order = order[:max_ctas]
            k.syms = {"e": off}
            st = time.time()
            k.launch("e", grid, block, bytes(cb[0x160:0x300]), mem, shmem=max(smem, 0x400),
                     ctas=order, audit=audit and name.startswith("k_x_"))
            nl += 1
            if verbose:
                print("%5d %-24s g%s b%d %.1fs" % (nl, name, grid, block, time.time() - st), flush=True)
        else:
            raise SystemExit("bad record %r at %d" % (t, p))
    print("replay: %d launches, no argmax %d" % (nl, stop_n))
    return 1


if __name__ == "__main__":
    sys.exit(main())
