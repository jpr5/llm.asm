#!/usr/bin/env python3
"""test_moe_ahead.py -- upstream's prompt GEMMs over Qwen3.5's and Qwen3's experts on the SASS emulator, as they are and as
scripts/gpu/moe_ahead.py makes them: the same bytes whichever later workgroup's rows they fetch, and no load outside an
array.  Descriptors with several tiles an expert, void ones at the end, and the grid's last workgroups.

Needs nasm, make, python3 with numpy. Exit status 1 when a case fails."""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import xtest
import xemu
import elfimg

F = np.float32
SCRIPTS = os.path.join(xtest.ROOT, "scripts", "gpu")


class Watched(xemu.Memory):
    """a read that is not in one of the arrays stops the run"""
    bulk_read = False

    def __init__(self):
        super().__init__()
        self.arrays, self.bytes = [], 0

    def alloc(self, nbytes, align=256):
        va = super().alloc(nbytes, align)
        self.arrays.append((va, va + nbytes))
        return va

    def read(self, va, n):
        if not any(a <= va and va + n <= b for a, b in self.arrays):
            raise MemoryError("a read of %d bytes at %#x, in no array" % (n, va))
        self.bytes += n
        return super().read(va, n)


def build(ahead):
    with tempfile.TemporaryDirectory() as tmp:
        sm86 = os.path.join(tmp, "00-engine", "kernels", "sm86")
        shutil.copytree(os.path.join(xtest.ROOT, "00-engine", "kernels", "sm86"), sm86, ignore=shutil.ignore_patterns("build"))
        q35 = os.path.join(sm86, "qwen35-moe")
        if ahead:
            subprocess.run([sys.executable, os.path.join(SCRIPTS, "moe_ahead.py"), q35], check=True)
        subprocess.run(["make", "-s", "-C", q35, "build/kernels.o"], check=True)
        return xemu.Kernels(*elfimg.load(os.path.join(q35, "build", "kernels.o")))


def build_ma(ahead):
    """Qwen3's (multi-arch), with moe_ahead.py's loads or without"""
    with tempfile.TemporaryDirectory() as tmp:
        sm86 = os.path.join(tmp, "00-engine", "kernels", "sm86")
        shutil.copytree(os.path.join(xtest.ROOT, "00-engine", "kernels", "sm86"), sm86, ignore=shutil.ignore_patterns("build"))
        ma = os.path.join(sm86, "multi-arch")
        if ahead:
            subprocess.run([sys.executable, os.path.join(SCRIPTS, "moe_ahead.py"), ma], check=True)
        subprocess.run(["make", "-s", "-C", ma, "build/kernels_moe.o"], check=True)
        return xemu.Kernels(*elfimg.load(os.path.join(ma, "build", "kernels_moe.o")))


def run_ma(k, name, mode, seed, M, K, counts, later, memory):
    """mode 0 gate, 1 up (silu(gate) up in place), 2 down with the route's weight; -> Y's bytes, the bytes loaded, the experts' tiles"""
    rng, E, B = np.random.default_rng(seed), len(counts), 40
    mem = memory()
    q6 = "q6k" in name
    block = 210 if q6 else 144
    w = rng.integers(0, 256, (E * M, K // 256, block), dtype=np.uint8)
    head = (rng.uniform(0.5, 1.5, (E * M, K // 256, 2)) / 4096).astype(np.float16)
    w[:, :, (208 if q6 else 0):(210 if q6 else 4)] = head[:, :, :1 if q6 else 2].copy().view(np.uint8).reshape(E * M, K // 256, -1)
    slots = B * 8
    lists = np.zeros((E, 512), np.uint32)
    free = rng.permutation(slots)
    at = 0
    for e, c in enumerate(counts):
        lists[e, :c] = free[at:at + c]
        at += c
    X = mem.put(rng.standard_normal((slots if mode == 2 else B, K)).astype(F))
    Y = mem.put(np.concatenate([np.full(slots * M, 7.5, F).view(np.uint8), np.full(64, 0xA5, np.uint8)]))
    gate = mem.put(rng.standard_normal((slots, M) if mode < 2 else slots).astype(F))
    p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(w)).q(0x170, X).q(0x178, gate).q(0x180, mem.put(np.array(counts, np.uint32)))
         .q(0x190, mem.put(lists)).d(0x198, M).d(0x19c, K).d(0x1a0, K // 256 * block).d(0x1a4, mode))
    nx, nz = M // 64, (max(counts) + 63) // 64
    if later is not None:
        p.d(0x1a8, later % nx).d(0x1ac, later // nx).d(0x1b0, E).d(0x1b4, nx)
    k.launch(name, (nx, E, nz), 128, p.bytes(), mem, shmem=0x4000, regs=128, audit=False)
    return mem.get(Y, np.uint8, slots * M * 4 + 64), getattr(mem, "bytes", 0)


def lists_by_expert(k):
    """k_grouped_q6k with an expert's slots at its offset in the list, and X's rows in that order (moe_args.inc q_mg6_lists):
    the bytes of the form with 512 slots an expert; more than 512 slots of one too"""
    ok = True
    for M, K, counts, later in ((128, 768, [3, 0, 70, 20], None), (64, 2048, [9, 65], 1), (64, 256, [0, 130, 1], 2), (64, 256, [20, 600, 0, 3], 1)):
        rng, E = np.random.default_rng(5), len(counts)
        slots = sum(counts) + 7
        w = rng.integers(0, 256, (E * M, K // 256, 210), dtype=np.uint8)
        w[:, :, 208:210] = (rng.uniform(0.5, 1.5, (E * M, K // 256, 1)) / 4096).astype(np.float16).view(np.uint8).reshape(E * M, K // 256, 2)
        order, off = rng.permutation(slots), np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32)
        x, prob = rng.standard_normal((slots, K)).astype(F), rng.uniform(0.1, 1, slots).astype(F)
        out = []
        for compact in (False, True):
            got = np.full((slots, M), 7.5, F)
            # (the older form: 512 slots of an expert at a time, each with a table of its own)
            for piece in range(1 if compact else (max(counts) + 511) // 512):
                mem = Watched()
                Y = mem.put(got)
                n = [min(max(c - 512 * piece, 0), 512) for c in counts]
                lists = np.zeros((E, 512), np.uint32)
                for e in range(E):
                    lists[e, :n[e]] = order[off[e] + 512 * piece:][:n[e]]
                p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(w)).q(0x170, mem.put(x[order] if compact else x)).q(0x178, mem.put(prob))
                     .q(0x180, mem.put(np.array(counts if compact else n, np.uint32))).q(0x188, mem.put(off) if compact else 0)
                     .q(0x190, mem.put(order.astype(np.uint32) if compact else lists)).d(0x198, M).d(0x19c, K).d(0x1a0, K // 256 * 210).d(0x1a4, 2))
                if later is not None:
                    p.d(0x1a8, 0).d(0x1ac, later).d(0x1b0, E).d(0x1b4, M // 64)
                k.launch("k_grouped_q6k", (M // 64, E, (max(counts) + 63) // 64), 128, p.bytes(), mem, shmem=0x4000, regs=128, audit=False)
                got = mem.get(Y, F, slots * M).reshape(slots, M)
            out.append(got)
        same = out[0].tobytes() == out[1].tobytes() and np.isfinite(out[0]).all() and (out[0] != 7.5).any(axis=1).sum() == sum(counts)
        ok &= bool(same)
        print("%s k_grouped_q6k M=%d K=%d, lists by expert, %s tokens: %s" % ("PASS" if same else "FAIL", M, K, counts, "the same bytes" if same else "other bytes"), flush=True)
    return ok


def qwen3():
    old, new = build_ma(False), build_ma(True)
    ok = lists_by_expert(new)
    for name, mode, M, K, counts in (("k_grouped_q4k", 0, 128, 512, [3, 0, 70, 20]), ("k_grouped_q4k", 1, 192, 2048, [17, 40]), ("k_grouped_q4k", 2, 128, 256, [5, 1, 0]),
                                     ("k_grouped_q6k", 2, 128, 768, [3, 0, 70, 20]), ("k_grouped_q6k", 2, 64, 2048, [9, 65])):
        want, _ = run_ma(old, name, mode, 3, M, K, counts, None, xemu.Memory)
        if not np.isfinite(want[:-64].view(F)).all() or not (want[-64:] == 0xA5).all() or not (want[:-64].view(F) != 7.5).any():
            print("FAIL %s: the case itself" % name)
            ok = False
        nx = M // 64
        for later in (None, 0, 1, 2, 5, 100):
            got, loaded = run_ma(new, name, mode, 3, M, K, counts, later, Watched)
            base = loaded if later is None else base
            # the bytes that come early: a word of each 32 of 64 rows, once for each later workgroup of an expert with tokens
            here = [(i, i + (later if later is not None else 1 << 30)) for i in range(nx * len(counts)) if counts[i // nx]]
            there = [j for _, j in here if j < nx * len(counts)]        # (its expert is there: a lane reads the count of its tokens)
            n = sum(counts[j // nx] > 0 for j in there)
            early = n * 64 * (K // 256 * (210 if "q6k" in name else 144)) // 32 * 4 + 512 * len(there)
            same = bool((got == want).all()) and loaded - base == early
            ok &= same
            print("%s %s M=%d K=%d, %d experts, %s: %s" % ("PASS" if same else "FAIL", name, M, K, len(counts), "nothing ahead" if later is None else "the rows of the CTA %d later" % later,
                                                          "the same bytes" if (got == want).all() else "%d bytes differ" % (got != want).sum()) + ("" if same else ", %d bytes early, not %d" % (loaded - base, early)), flush=True)
    return ok


def rows(rng, n, K, block):
    """random K-quant rows: scales of one size, so that no product leaves FP16's range"""
    w = rng.integers(0, 256, (n, K // 256, block), dtype=np.uint8)
    w[:, :, :4] = np.frombuffer((rng.uniform(0.5, 1.5, (n, K // 256, 2)) / 4096).astype(np.float16).tobytes(), np.uint8).reshape(n, K // 256, 4)
    return w.reshape(n, -1)


def run(k, name, seed, M, K, counts, later, memory):
    gu, block = "down" not in name and name != "k_moe_grouped_q5k_hmma", 176 if "q5k" in name else 144
    rng, E, slots = np.random.default_rng(seed), len(counts), sum(counts)
    mem = memory()
    stride = K // 256 * block
    W, W1 = (mem.put(rows(rng, E * M, K, block)) for _ in range(2))
    B = 24
    X = mem.put(rng.standard_normal((B if gu else slots, K)).astype(F))
    off = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32)
    desc = [(e, t, c, off[e]) for e, c in enumerate(counts) for t in range(0, c, 64)]
    ny = slots // 64 + E
    table = np.zeros((512 + 4 * ny), np.uint32)
    table[:E + 1] = off
    table[512:512 + 4 * len(desc)] = np.array(desc, np.uint32).ravel()
    p = (xemu.Params().q(0x168, W).q(0x170, X).q(0x180, mem.put(np.array(counts, np.uint32))).q(0x188, mem.put(table))
         .d(0x198, M).d(0x19c, K).d(0x1a0, stride))
    Y = mem.zeros(slots * M * 4 + 64, 0xA5)
    p.q(0x160, Y)
    if gu:
        p.q(0x178, W1).q(0x190, mem.put(rng.integers(0, B, slots).astype(np.uint32)))
    else:
        p.q(0x178, mem.put(rng.permutation(slots).astype(np.uint32))).q(0x190, mem.put(rng.uniform(0.1, 1, slots).astype(F)))
    nx = M // 64
    if later is not None:
        p.d(0x1a8, later % nx).d(0x1ac, later // nx).d(0x1b0, ny).d(0x1b4, nx)
    k.launch(name, (nx, ny, 1), 256 if gu else 128, p.bytes(), mem, shmem=0x8000 if gu else 0x4000, regs=128, audit=False)
    loaded = getattr(mem, "bytes", 0)
    return mem.get(Y, np.uint8, slots * M * 4 + 64), loaded, nx * ny


def nx_void(counts, M):
    """the grid's last workgroups, which have no descriptor"""
    return (sum(counts) // 64 + len(counts) - sum((c + 63) // 64 for c in counts)) * (M // 64)


def main():
    ok = True
    old, new = build(False), build(True)
    xemu.Cta.ulps = lambda self: np.zeros(self.L, np.int32)     # the emulator's MUFU without its noise: the same values twice
    for name in ("k_moe_grouped_q4k_hmma", "k_moe_grouped_q5k_gu_hmma", "k_moe_grouped_q5k_hmma", "k_moe_grouped_q4k_down_hmma"):
        for i, (M, K, counts) in enumerate([(128, 256, [3, 0, 70, 20]), (64, 512, [17, 40, 1]), (192, 768, [5, 129])]):
            want, _, places = run(old, name, i, M, K, counts, None, xemu.Memory)
            if not np.isfinite(want[:-64].view(F)).all() or not (want[-64:] == 0xA5).all():
                print("FAIL %s: the case itself" % name)
                ok = False
            for later in (None, 0, 1, 2, 5, 100):
                got, loaded, _ = run(new, name, i, M, K, counts, later, Watched)
                base = loaded if later is None else base
                same = bool((got == want).all()) and (loaded > base) == (later is not None and later < places - nx_void(counts, M))
                ok &= same
                print("%s %s M=%d K=%d, %d experts, %s: %s" % ("PASS" if same else "FAIL", name, M, K, len(counts), "nothing ahead" if later is None else
                                                              "the rows of the CTA %d later" % later, "the same bytes" if same else "%d bytes differ" % (got != want).sum()), flush=True)
    ok &= qwen3()
    print("moe_ahead: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
