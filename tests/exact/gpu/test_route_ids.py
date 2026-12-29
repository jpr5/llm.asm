#!/usr/bin/env python3
"""test_route_ids.py [--plain] -- upstream's router of a mixture's experts as the builds stage it (scripts/gpu/route_ids.py),
on the SASS emulator: whatever a token's logits are, infinities and NaNs too, its experts are ones that the model has, each
at most once, and all of its slots are written; a token whose logits are finite gets the same bytes as from upstream's kernel.
--plain: upstream's kernel in the staged one's place, which fails.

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

F, INF, NAN = np.float32, np.inf, np.nan
SM86 = os.path.join("00-engine", "kernels", "sm86")


def build(tree, obj, staged):
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(os.path.join(xtest.ROOT, SM86), os.path.join(tmp, SM86), ignore=shutil.ignore_patterns("build"))
        if staged:
            subprocess.run([sys.executable, os.path.join(xtest.ROOT, "scripts", "gpu", "route_ids.py"), os.path.join(tmp, "00-engine")], check=True)
        d = os.path.join(tmp, SM86, tree)
        subprocess.run(["make", "-s", "-C", d, "build/" + obj], check=True)
        return xemu.Kernels(*elfimg.load(os.path.join(d, "build", obj)))


def routes(k, logits, used):
    mem = xemu.Memory()
    B, E = logits.shape
    ids, prob = mem.put(np.full(B * used + 16, 0xA5A5A5A5, np.uint32)), mem.put(np.full(B * used + 16, 0xA5A5A5A5, np.uint32))
    p = xemu.Params()
    p.q(0x160, mem.put(logits)).q(0x168, ids).q(0x170, prob).d(0x178, E).d(0x17c, used).f(0x180, 1.0)
    k.launch("k_moe_router_topk_256", (B, 1, 1), 256, p.bytes(), mem, shmem=0x400, regs=32, audit=False)
    return mem.get(ids, np.uint32, B * used + 16), mem.get(prob, np.uint32, B * used + 16)


def want(x, used):
    """the largest logits, the lower expert first among equals, a NaN last"""
    return sorted(range(len(x)), key=lambda e: (np.isnan(x[e]), -x[e] if x[e] == x[e] else 0, e))[:used]


def tokens(rng, E, used):
    """-> (what, a token's logits, whether they are enough finite ones)"""
    def some(fill, keep):
        x = rng.standard_normal(E).astype(F)
        x[rng.permutation(E)[:E - keep]] = fill
        return x
    yield "finite", rng.standard_normal(E).astype(F), True
    yield "equal", np.zeros(E, F), True
    yield "far apart", (rng.standard_normal(E) * 1e30).astype(F), True
    yield "NaN", np.full(E, NAN, F), False
    yield "-inf", np.full(E, -INF, F), False
    yield "inf", np.full(E, INF, F), False
    yield "one inf", np.where(np.arange(E) == E // 2, INF, rng.standard_normal(E)).astype(F), False
    if used > 1:
        yield "NaN but too few", some(NAN, used - 1), False
        yield "-inf but too few", some(-INF, used - 1), False
    if E > used:
        yield "NaN but enough", some(NAN, used), True
        yield "-inf but enough", some(-INF, used), True


def main():
    ok, plain = True, "--plain" in sys.argv
    xemu.Cta.ulps = lambda self: np.zeros(self.L, np.int32)     # the same MUFU values twice
    for tree, obj in (("qwen35-moe", "kernels.o"), ("multi-arch", "kernels_moe.o")):
        theirs = build(tree, obj, False)
        ours = theirs if plain else build(tree, obj, True)
        for E, used in ((8, 2), (8, 8), (60, 4), (128, 8), (256, 8), (256, 16)):
            t = list(tokens(np.random.default_rng(E + used), E, used))
            logits = np.stack([x for _, x, _ in t])
            ids, prob = routes(ours, logits, used)
            was = routes(theirs, logits, used)
            for i, (what, _, fine) in enumerate(t):
                s = slice(i * used, (i + 1) * used)
                w = prob[s].view(F)
                good = (ids[s] < E).all() and len(set(ids[s])) == used
                good &= (np.isfinite(w).all() and (list(ids[s]) == want(logits[i], used)) and (not np.isfinite(logits[i]).all() or (ids[s] == was[0][s]).all() and (prob[s] == was[1][s]).all())) if fine else np.isnan(w).all()
                ok &= bool(good)
                if not good or what == "finite":
                    print("%s %s, %d of %d experts, logits %s: experts %s, weights %s" % ("PASS" if good else "FAIL", tree, used, E, what, ids[s][:8], w[:4]), flush=True)
            ok &= bool((ids[-16:] == 0xA5A5A5A5).all() and (prob[-16:] == 0xA5A5A5A5).all())
    print("route_ids: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
