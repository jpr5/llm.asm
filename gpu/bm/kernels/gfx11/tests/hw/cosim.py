#!/usr/bin/env python3
"""Run a program linked with emuamd.o (tests/hw/fakeamd.asm with -DCOSIM) on
the emulated GPU: the program's allocations and submits come through the
FIFO ./g11.req; each submit's IB is decoded as the CP would read it, its
launches run on the emulator against the arena as the program left it, and
the arena goes back on ./g11.rsp before the program's submit returns. So
tieops' whole hardware path (the PM4 encoder, the pack's rows and argument
writers, the kernels) runs a model off a GPU, and its TIE_DUMP_LOGITS can
be compared with the CPU engine's --dump-logits.

  cosim.py [-v] [--max-groups N] [--head-rows N] [--dump DIR] [--logits DIR] [--choose T] [--edges FILE] [--from N] [--short N] -- PROGRAM ARGS...

Runs in the current directory (the FIFOs are made there). -v: each launch.
--max-groups N: a product for one token with more workgroups runs only its first N (the LM
head over a large vocabulary: its first rows, and an argmax
takes the others for 0; default: all), and of a head's rows made at load only
those are made (--head-rows: so many, and as many logits are right): a tied
one's prompt has to be of tokens below that. --dump DIR:
after each launch of the program (not the load's), the memory each of its
kernel arguments points into (DIR/s<submit>_l<launch>_<kernel>_a<offset>.bin,
64 KiB at most), for comparing with a reference's steps (fwd_ref.py --dump).
--logits DIR: DIR/N.f32, the first numbers that the Nth argmax reads (32 for each of
--max-groups' groups, 4,096 without it).
--choose T: every argmax chooses T, whatever it read: so a layer that guesses is always right, but where TIE_DRAFT_MISS changes it.

--edges FILE: where launches read and write, not what they compute (edges.py is the same for
NVIDIA's kernels): of a launch the groups at the corners of its grid run, and a few between them, whose
addresses have to lie between the corners' (or all of it runs).  What is chosen is always token 1000.  The program ends with status 1 if
  - a byte outside every allocation is touched, counted in the bytes that were asked for (always, not only with --edges;
    fakeamd.asm leaves a page between allocations)
  - of launches without a barrier between them one writes what another one reads or writes
  - a launch writes into the kernels' code
FILE gets {"kernels": {name: [launches, groups run, bytes to the end of an allocation at the nearest]}, "written": {address:
[bytes asked for, bytes up to the last one written, by whom, the same after the first argmax]}, "pairs": n}.
--from N: the first N passes of the model aren't looked at (a long prompt's, which are alike).
--short N: each allocation counts as N bytes shorter, which has to be found (the check's own test).
"""
import json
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


def flushes(ib):
    """for each launch of the IB, how many barriers stand before it"""
    out, n, i = [], 0, 0
    while i < len(ib):
        op = (int(ib[i]) >> 8) & 0xff
        if op == 0x46 and int(ib[i + 1]) & 0x3f == 7:                    # CS_PARTIAL_FLUSH
            n += 1
        elif op == 0x15:
            out.append(n)
        i += 2 + ((int(ib[i]) >> 16) & 0x3fff)
    return out


class Watched(emu.Memory):
    """the memory, and which bytes of it a launch touches: self.log gets (addresses, bytes, is it a store)"""

    def check(self, addrs, n, store=False):
        super().check(addrs, n)
        self.log.append((np.array(addrs, np.int64), n, store))


class Edges:
    """--edges"""

    def __init__(self, image, image_bytes):
        self.kernels, self.written, self.pairs, self.found = {}, {}, 0, []
        self.image, self.beside, self.at = (image, image + image_bytes), [], None
        self.rng = np.random.default_rng(1)

    @staticmethod
    def spans(log, mem, store):
        """[first, end) of what was touched, for each allocation"""
        out = {}
        for a, n, st in log:
            if st != store:
                continue
            i = np.searchsorted(mem.first, a, "right")
            for k in np.unique(i):
                v = a[i == k]
                lo, hi = out.get(int(k), (1 << 62, 0))
                out[int(k)] = min(lo, int(v.min())), max(hi, int(v.max()) + n)
        return out

    @staticmethod
    def words(log, store):
        w = [np.unique(np.concatenate([(a + k) >> 2 for k in range(0, n, 4)] + [(a + n - 1) >> 2])) for a, n, st in log if st == store]
        return np.unique(np.concatenate(w)) if w else np.zeros(0, np.int64)

    def launch(self, name, group, grid, mem, barrier, after_argmax):
        """group(id) runs one group; the launch's corners, and what they say about the rest"""
        gx, gy, gz = grid
        n = gx * gy * gz
        at = lambda i: (i % gx, i // gx % gy, i // gx // gy)
        corner = {(x, y, z) for x in (0, gx - 1) for y in (0, gy - 1) for z in (0, gz - 1)}
        mem.log = []
        done = set()

        def run(ids):
            for g in ids:
                if g not in done:
                    done.add(g)
                    group(g)
        whole = n <= 8
        run([at(i) for i in range(n)] if whole else sorted(corner))
        if not whole:
            have = [self.spans(mem.log, mem, st) for st in (False, True)]
            k = len(mem.log)
            run([at(int(i)) for i in self.rng.integers(0, n, 2)])
            for st in (False, True):
                for a, (lo, hi) in self.spans(mem.log[k:], mem, st).items():
                    h = have[st].get(a)
                    whole |= h is None or lo < h[0] or hi > h[1]
            if whole:
                run(at(i) for i in range(n))
        s = self.kernels.setdefault(name, [0, 0, 1 << 62])
        s[0] += 1
        s[1] += len(done)
        reads, writes = (self.spans(mem.log, mem, st) for st in (False, True))
        for sp in (reads, writes):
            for a, (lo, hi) in sp.items():
                s[2] = min(s[2], mem.regions[a - 1][1] - hi)
        for a, (lo, hi) in writes.items():
            x, e = mem.regions[a - 1]
            w = self.written.setdefault(x, [e - x, 0, "", 0])
            if hi - x > w[1]:
                w[1:3] = hi - x, name
            if after_argmax:
                w[3] = max(w[3], hi - x)
            if lo < self.image[1] and hi > self.image[0]:
                self.found.append("%s writes into the kernels' code" % name)

        def all_words(st):
            exact = mem.log
            mem.log = []
            for i in range(n):
                group(at(i))
            out = self.words(mem.log, False), self.words(mem.log, True)
            mem.log = exact
            one[4] = out
            return out[st]
        one = [name, reads, writes, all_words, None]
        if barrier != self.at:
            self.at, self.beside = barrier, []
        for other in self.beside:
            self.pairs += 1
            for mine, theirs, i, j, what in ((writes, other[2], 1, 1, "writes what %s writes"), (reads, other[2], 0, 1, "reads what %s writes"),
                                             (writes, other[1], 1, 0, "writes what %s reads")):
                if any(a in theirs and lo < theirs[a][1] and theirs[a][0] < hi for a, (lo, hi) in mine.items()):
                    both = [o[4][st] if o[4] else o[3](st) for o, st in ((one, i), (other, j))]
                    w = np.intersect1d(*both, assume_unique=True)
                    if len(w):
                        self.found.append("%s %s without a barrier between them, %d words from %#x on" % (name, what % other[0], len(w), int(w[0]) << 2))
        self.beside.append(one)


def main():
    args = sys.argv[1:]
    verbose = False
    max_groups = head_rows = choose = None
    dump_dir = logits = edges_file = edges = None
    short = argmax = skip = cut = 0
    while args and args[0] != "--":
        a = args.pop(0)
        if a == "-v":
            verbose = True
        elif a == "--max-groups":
            max_groups = int(args.pop(0))
        elif a == "--head-rows":
            head_rows = int(args.pop(0))
        elif a == "--choose":
            choose = int(args.pop(0))
        elif a == "--dump":
            dump_dir = args.pop(0)
            os.makedirs(dump_dir, exist_ok=True)
        elif a == "--logits":
            logits = args.pop(0)
            os.makedirs(logits, exist_ok=True)
        elif a == "--edges":
            edges_file = os.path.abspath(args.pop(0))
        elif a == "--from":
            skip = int(args.pop(0))
        elif a == "--short":
            short = int(args.pop(0))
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
    # (a program that ends before gpu_init, with a file that it refuses, opens neither)
    req = os.open("g11.req", os.O_RDONLY | os.O_NONBLOCK)
    rsp = None
    while rsp is None:
        try:
            rsp = os.open("g11.rsp", os.O_WRONLY | os.O_NONBLOCK)
        except OSError:
            if proc.poll() is not None:
                print("cosim: 0 submits, 0 launches; the program's exit status %d" % proc.returncode, file=sys.stderr)
                for p in ("g11.req", "g11.rsp"):
                    os.unlink(p)
                sys.exit(proc.returncode if proc.returncode >= 0 else 128 - proc.returncode)
            time.sleep(0.01)
    os.set_blocking(req, True)
    os.set_blocking(rsp, True)
    req, rsp = os.fdopen(req, "rb"), os.fdopen(rsp, "wb")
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
            mem = (Watched if edges_file else emu.Memory)(base=ARENA, size=c + (1 << 20))
            mem.buf[:c] = np.frombuffer(arena, dtype=np.uint8)
            mem.regions = [(x, x + max(n - short * (x != image_va), 0)) for x, n in allocs]
            mem.log, mem.first = [], np.array([x for x, _ in allocs], np.int64)
            e = emu.Emu(code, recs, syms, mem=mem)
            if image_va is None:
                raise SystemExit("cosim: no code image allocation seen")
            if edges_file and edges is None:
                edges = Edges(image_va, len(code))
            passes = edges and any(names.get(x[0] - image_va, "").startswith("k_rope") for x in decode(ib))
            skip -= bool(passes)
            for (pgm, karg, grid, blk, lds, rsrc2), barrier in zip(decode(ib), flushes(ib)):
                off = pgm - image_va
                name = names.get(off, hex(off))
                if passes and skip >= 0:
                    if name.startswith("k_fin"):                 # (the runtime waits for the word that this one writes: runtime/ops/pass.inc)
                        e.launch_raw(off, karg, grid, blk, lds, rsrc2)
                    continue
                if name.startswith("k_argmax1"):
                    if cut:                                      # the head's other rows
                        x, rows = int(mem.read(karg, 8).view("<u8")[0]), int(mem.read(karg + 16, 4).view("<u4")[0])
                        mem.write(x + 4 * cut, np.zeros(max(rows - cut, 0), np.float32))
                    if logits:
                        x = int(mem.read(karg, 8).view("<u8")[0])
                        end = next(e for b, e in mem.regions if b <= x < e)
                        mem.read(x, min(4 * 32 * (max_groups or 128), end - x)).tofile(os.path.join(logits, "%d.f32" % argmax))
                    argmax += 1
                g = grid
                if max_groups and grid[0] * grid[1] * grid[2] > max_groups and name.startswith("k_mv"):
                    g = (max_groups, 1, 1) if grid[1] == 1 and grid[2] == 1 else grid
                    cut = 32 * max_groups if g is not grid else 0
                if max_groups and name.startswith("k_embed") and grid[1] > 4096 and int(mem.read(karg + 36, 4).view("<u4")[0]) == 2:
                    g = grid[0], head_rows or 32 * max_groups, 1              # a head's Q8_0 rows made at load: those that its first groups read
                t1 = time.time()
                try:
                    if edges:
                        user, tg = (rsrc2 >> 1) & 0x1f, [(rsrc2 >> k) & 1 for k in (7, 8, 9)]
                        edges.launch(name, lambda at: e.run_group(off, karg, user, tg, at, blk, lds), grid, mem, (nsub, barrier), argmax > 0)
                    else:
                        e.launch_raw(off, karg, g, blk, lds, rsrc2)
                except emu.EmuError as ex:
                    ka = mem.read(karg, 72).view(np.uint32)
                    raise SystemExit("cosim: submit %d %s grid %s: %s\n  kernel arguments %s\n  allocations %s" % (
                        nsub, names.get(off, hex(off)), grid, ex, " ".join("%08x" % v for v in ka),
                        " ".join("%x+%x" % (x, n) for x, n in allocs)))
                nlaunch += 1
                if (edges or choose is not None) and name.startswith("k_argmax2"):
                    mem.write(mem.read(karg + 8, 8).view("<u8")[0], np.array([1000 if edges else choose], np.uint32))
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
    rc = rc if rc >= 0 else 128 - rc
    if edges:
        with open(edges_file, "w") as f:
            json.dump({"kernels": edges.kernels, "written": edges.written, "pairs": edges.pairs}, f)
        for x in sorted(set(edges.found)):
            print("cosim: " + x, file=sys.stderr)
        rc = rc or int(bool(edges.found))
    sys.exit(rc)


if __name__ == "__main__":
    main()
