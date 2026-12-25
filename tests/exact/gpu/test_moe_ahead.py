#!/usr/bin/env python3
"""test_moe_ahead.py -- upstream's prompt GEMMs over Qwen3.5's experts on the SASS emulator, as they are and as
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
    print("moe_ahead: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
