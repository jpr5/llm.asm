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
  --logits FILE       where (float32); each earlier argmax's to FILE.1, FILE.2, ..
  --max-ctas N        run only the first N CTAs of a larger grid (the LM
                      head over a large vocabulary: its first rows); each
                      launch cut so is named on a line of its own
  --head-ctas N       the same for the launch before each argmax (the LM
                      head) alone
  --ids FILE          the prompt's ids: a vocabulary's rows made at load
                      (k_x_cv_*kg, k_x_ip_q80 on more than 65535 rows: the embedding, a
                      CTA a row and super-block) for these ids and the rows
                      the head's CTAs read alone (16 a CTA of Q4_K, 4 of
                      Q8_0); named on a line of its own
  --made FILE         rows made at load (k_x_cv_*kg, k_x_ip_q80) kept from one replay to
                      the next, by kernel and source bytes: each different row
                      is run once
  --audit             the scoreboard / latency audit on the pack's kernels
                      (upstream's run without it)
  --skip K1,K2        do not run launches of these kernels (name prefixes)
  -v                  each launch
"""
import bisect
import os
import pickle
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xemu  # noqa: E402

IMAGES = {"sass_kernels_start": "sass_kernels_end", "pack_code_start": "pack_code_end",
          "q35_sass_begin": "q35_sass_end", "ma_sass_kernels_start": "ma_sass_kernels_end",
          "ma_k_gemv_f32_4w": "ma_sass_moe_end", "kq128_start": "kq128_end"}

CODE_ROOM = 16384 + 4096        # what the encoder leaves behind each (gpu/bm/runtime/ops/encoders/qmd3.asm)


def image_in(size, images):
    """the one of images, [(what, bytes)], that an allocation of that size holds: the encoder's own size for it, in
    whole pages; else (another engine's allocation) the image that fills it best; None if none fits"""
    own = [m for m in images if (m[1] + CODE_ROOM + 4095) & -4096 == size]
    return own[0] if own else min((m for m in images if 0 <= size - m[1] < 0x100000), key=lambda m: size - m[1], default=None)


def is_argmax(name):
    """the first launch of an argmax (the dense image's, exact mode's, upstream qwen35's)"""
    return name.startswith(("k_argmax_p1", "k_x_argmax_p1", "q35_k_argmax_fast_p1"))


class DevMemory(xemu.Memory):
    """Device memory: allocations read as zeros until written (the tracing
    NVRM's arena is zeroed pages); anything else is an error."""
    bulk_read = True            # (an address's first use maps its page: xemu.Memory.gather)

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
    head_ctas = opt("--head-ctas", 0)
    ids = opt("--ids", None, str)
    ids = set(int(x) for x in open(ids).read().split(",")) if ids and head_ctas else None
    madef = opt("--made", None, str)
    made = pickle.load(open(madef, "rb")) if madef and os.path.exists(madef) else {}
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

    def image_of(al):
        return image_in(al[1], [(st, symd[en] - symd[st]) for st, en in IMAGES.items() if st in symd])

    def name_at(pa):
        al = alloc_of(pa)
        if al is None:
            raise SystemExit("program address %#x in no allocation" % pa)
        a = symd[image_of(al)[0]] + pa - al[0]
        j = bisect.bisect_right(sa, a) - 1
        return al, syms[j][1] if syms[j][0] == a else "%s+%x" % (syms[j][1], a - syms[j][0])

    def kernels_at(pa):
        al, name = name_at(pa)
        if al[0] not in kern_cache:
            img, size = image_of(al)
            kern_cache[al[0]] = (xemu.Kernels(mem.read(al[0], size), {}), img)
        return kern_cache[al[0]][0], pa - al[0], name

    # --head-ctas: the launch before each argmax to the stop's (the LM head; a
    # logit scale or soft cap between them, granite's and gemma4's, is passed over), found by a
    # first walk over the trace (allocations and launches only)
    heads = set()
    if head_ctas:
        q = n = li = 0
        last = -1
        while q < len(b):
            t = chr(b[q])
            if t in "ADSWH":
                x, y, z = struct.unpack_from("<QQQ", b, q + 8)
                q += 32
                if t == "A":
                    allocs.append((x, y))
                    allocs.sort()
                elif t in "DH":
                    q += (y + 7) & ~7
                elif t == "S":
                    q += 4 * x
            elif t == "L":
                d = struct.unpack_from("<64I", b, q + 16)
                q += 16 + 1024
                nm = name_at(d[48] | ((d[49] & 0x1ffff) << 32))[1]
                if is_argmax(nm):
                    n += 1
                    heads.add(last)
                    if n == stop_n:
                        break
                elif not nm.startswith(("k_x_scale", "k_x_softcap")):
                    last = li
                li += 1
            else:
                raise SystemExit("bad record %r at %d" % (t, q))
        del allocs[:]
    li = -1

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
            li += 1
            pa = q[48] | ((q[49] & 0x1ffff) << 32)
            k, off, name = kernels_at(pa)
            if is_argmax(name):
                nargmax += 1
                if out or nargmax == stop_n:
                    lva, m = struct.unpack_from("<Q", cb, 0x160)[0], struct.unpack_from("<I", cb, 0x170)[0]
                    lg = mem.get(lva, np.float32, m)
                    if out and nargmax < stop_n:
                        lg.tofile("%s.%d" % (out, nargmax))
                if nargmax == stop_n:
                    print("replay: %d launches in %.0f s; logits at %#x, %d values" % (nl, time.time() - t0, lva, m))
                    if out:
                        lg.tofile(out)
                    if madef:
                        pickle.dump(made, open(madef, "wb"))
                    return 0
            if any(name.startswith(x) for x in skip):
                if verbose:
                    print("      skip %s" % name, flush=True)
                continue
            # the QMD version the GPU takes (xemu reads only the words it needs:
            # a v03_00 byte in a Volta trace runs here and nowhere else)
            if xemu.ARCH == "sm70" and (q[18] & 0xff) != 0x22:
                raise SystemExit("replay: launch %d %s: QMD version %#x, not v02_02's 0x22"
                                 % (nl + 1, name, q[18] & 0xff))
            grid = (q[12], q[13] & 0xffff, q[14] & 0xffff)
            rows = range(grid[0])
            cv = name.startswith("k_x_cv_") and name.endswith(("kg", "bf16"))
            ip = name == "k_x_ip_q80"       # (made where they are)
            if ids is not None and (cv or ip) and grid[0] > 65535:
                rows = sorted(ids | set(range((16 if name == "k_x_cv_q4kg" else 4) * head_ctas)))
                print("replay: (launch %d %s: the ids' and the head's %d of %d rows)" % (nl + 1, name, len(rows), grid[0]),
                      flush=True)
            keys = {}
            if (cv or ip) and madef:        # rows an earlier replay made: their bytes
                d, w, _, ws, ds = struct.unpack_from("<QQIII", cb, 0x160)
                if ip:
                    d, _, ws = struct.unpack_from("<QII", cb, 0x160)
                    w, ds = d, ws
                for x in rows:
                    key = (name, ds, bytes(mem.get(w + x * ws, np.uint8, ws)))
                    if key in made:
                        mem.write(d + x * ds, made[key])
                    else:
                        keys[x] = key
                rows = list(keys)
            block = (q[18] >> 16) & 0xffff
            smem = q[17] & 0x3ffff
            order = [(x, y, z) for z in range(grid[2]) for y in range(grid[1]) for x in rows]
            cut = head_ctas if li in heads else max_ctas
            if cut and len(order) > cut:
                print("replay: launch %d %s: the first %d of %d CTAs" % (nl + 1, name, cut, len(order)),
                      flush=True)
                order = order[:cut]
            k.syms = {"e": off}
            st = time.time()
            k.launch("e", grid, block, bytes(cb[0x160:0x300]), mem, shmem=max(smem, 0x400),
                     ctas=order, audit=audit and name.startswith(("k_x_", "k_h_")))
            for x, key in keys.items():
                made[key] = bytes(mem.get(d + x * ds, np.uint8, ds))
            nl += 1
            if verbose:
                print("%5d %-24s g%s b%d %.1fs" % (nl, name, grid, block, time.time() - st), flush=True)
        else:
            raise SystemExit("bad record %r at %d" % (t, p))
    print("replay: %d launches, no argmax %d" % (nl, stop_n))
    return 1


if __name__ == "__main__":
    sys.exit(main())
