#!/usr/bin/env python3
"""test_row_ahead.py -- upstream's one-token kernels over a mixture's experts (gate and up, down in Q6_K) on the SASS
emulator beside scripts/gpu/row_ahead.py's second form of them, which loads its rows whole before it computes: the same
bytes, no load outside an array, and every 32 bytes of each row (of its first 2,048) asked for.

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
from test_moe_ahead import Watched

F = np.float32


def build(tree, obj):
    with tempfile.TemporaryDirectory() as tmp:
        sm86 = os.path.join(tmp, "00-engine", "kernels", "sm86")
        shutil.copytree(os.path.join(xtest.ROOT, "00-engine", "kernels", "sm86"), sm86, ignore=shutil.ignore_patterns("build"))
        d = os.path.join(sm86, tree)
        subprocess.run([sys.executable, os.path.join(xtest.ROOT, "scripts", "gpu", "row_ahead.py"), d], check=True)
        subprocess.run(["make", "-s", "-C", d, "build/" + obj], check=True)
        return xemu.Kernels(*elfimg.load(os.path.join(d, "build", obj)))


def rows(rng, n, K, block):
    w = rng.integers(0, 256, (n, K // 256, block), dtype=np.uint8)
    head = (rng.uniform(0.5, 1.5, (n, K // 256, 2)) / 4096).astype(np.float16)
    if block == 210:
        w[:, :, 208:210] = head[:, :, :1].copy().view(np.uint8)
    else:
        w[:, :, :4] = head.view(np.uint8).reshape(n, K // 256, 4)
    return w.reshape(n, -1)


class Case:
    def __init__(self, name, M, K, E, used):
        self.name, self.M, self.K, self.E, self.used = name, M, K, E, used
        rng = np.random.default_rng(M + K + used)
        self.block = 210 if "q6k" in name else 144
        self.w = [rows(rng, E * M, K, self.block) for _ in range(2 if "gate" in name else 1)]
        self.ids = rng.permutation(E)[:used].astype(np.uint32)
        self.prob = rng.uniform(0.1, 1, used).astype(F)
        self.x = rng.standard_normal((used, K)).astype(F)
        self.q = rng.integers(-127, 128, (1, K), dtype=np.int8)
        self.ds = np.zeros((K // 32, 2), F)
        self.ds[:, 0] = rng.uniform(0.001, 0.01, K // 32)
        self.ds[:, 1] = self.ds[:, 0] * self.q.reshape(-1, 32).sum(1)

    def run(self, k, second):
        mem, M, K, used = Watched(), self.M, self.K, self.used
        stride = K // 256 * self.block
        W = [mem.put(w) for w in self.w]
        ids, prob = mem.put(self.ids), mem.put(self.prob)
        n = used * M
        Y = mem.zeros(n * 4 + 64, 0xA5)
        p = xemu.Params()
        if "gate" in self.name:
            p.q(0x160, Y).q(0x168, W[0]).q(0x170, mem.put(self.q)).d(0x178, M).d(0x17c, K).d(0x180, stride).q(0x188, W[1]).q(0x190, mem.put(self.ds)).q(0x198, ids)
            grid = ((M + 3) // 4, used, 1)
        else:
            p.q(0x160, W[0]).q(0x168, mem.put(self.x)).q(0x170, Y).d(0x178, M).d(0x17c, K).d(0x180, stride).d(0x184, used).q(0x188, ids).q(0x190, prob)
            grid = ((M + 3) // 4, used, 1)
        k.launch(self.name + ("_a" if second else ""), grid, 128, p.bytes(), mem, regs=64, audit=False)
        return mem.get(Y, np.uint8, n * 4 + 64), mem.bytes, len(W) * M * used, stride


def main():
    ok = True
    xemu.Cta.ulps = lambda self: np.zeros(self.L, np.int32)     # the emulator's MUFU without its noise: the same values twice
    q35, ma = build("qwen35-moe", "kernels.o"), build("multi-arch", "kernels_moe.o")
    for k, name, M, K, E, used in ((q35, "k_moe_gate_up_dp4a", 22, 2048, 5, 3), (q35, "k_moe_gate_up_dp4a", 8, 1024, 2, 2),
                                   (ma, "k_moe_down_q6k", 9, 768, 9, 8), (ma, "k_moe_down_q6k", 6, 2048, 3, 2), (ma, "k_moe_down_q6k", 5, 256, 4, 3)):
        c = Case(name, M, K, E, used)
        want, plain, n, stride = c.run(k, False)
        got, loaded, _, _ = c.run(k, True)
        early = n * min((stride + 31) // 32, 64) * (2 if "q6k" in name else 4)
        extra = loaded - plain
        sane = np.isfinite(want[:-64].view(F)).all() and (want[-64:] == 0xA5).all() and np.abs(want[:-64].view(F)).max() > 0
        same = bool(sane and (got == want).all() and extra == early)
        ok &= same
        print("%s %s M=%d K=%d, %d of %d experts: %s, %d bytes early of %d" % ("PASS" if same else "FAIL", name, M, K, used, E,
              "the same bytes" if (got == want).all() else "%d bytes differ" % (got != want).sum(), extra, early), flush=True)
    print("row_ahead: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
