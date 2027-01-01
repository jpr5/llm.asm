#!/usr/bin/env python3
"""test_xmath.py -- the exact-math macros (XDIV, XSQRT, XEXP) on the
emulator against IEEE float32 (division, square root) and the contract's exp;
and the prompt products' division of whole numbers.
Inputs: random magnitudes over the whole range, subnormals, ties of the
rounding, powers of two and the operands the exact rows divide by."""
import os
import re
import sys

import numpy as np

import xtest
import xemu

N_RAND = int(sys.argv[1]) if len(sys.argv) > 1 else 2048


def run(k, name, a, b=None):
    mem = xemu.Memory()
    n = len(a)
    A = mem.put(np.asarray(a, np.float32))
    B = mem.put(np.asarray(b if b is not None else a, np.float32))
    Y = mem.zeros(4 * n)
    p = xemu.Params().q(0x160, Y).q(0x168, A).q(0x170, B).d(0x178, n)
    k.launch(name, ((n + 31) // 32, 1, 1), 32, p.bytes(), mem)
    return mem.get(Y, np.float32, n)


def rand_f32(rng, n, lo=-149, hi=127):
    e = rng.integers(lo, hi, n)
    m = rng.random(n) + 1.0
    return (m * np.exp2(e.astype(np.float64))).astype(np.float32) * np.where(rng.random(n) < 0.5, -1, 1).astype(np.float32)


def whole(rng):
    """the products' division of whole numbers (kq128.inc KH_DIVU, upstream's KQ_DIVU): a < 2^25, a / b < 2^22; the first guess is one off for some, both ways"""
    ok = True
    b = np.concatenate([np.exp2(rng.random(6000) * 14 + 3).astype(np.int64), np.arange(1, 2049)])
    a = np.minimum((rng.random(len(b)) * (1 << 22)).astype(np.int64) * b, (1 << 25) - 1 - rng.integers(0, 4096, len(b)))
    a[1::3] = a[1::3] // b[1::3] * b[1::3]                      # no rest, and the most there can be
    a[2::3] = np.maximum(a[2::3] // b[2::3] * b[2::3] - 1, 0)
    for path, name in (("gpu/bm/kernels/sm86/kq128.inc", "KH_DIVU"), ("00-engine/kernels/sm86/dense/q4k/kernels_kq_imma_sm86.inc", "KQ_DIVU")):
        with open(os.path.join(xtest.ROOT, path)) as f:
            text = re.search(r"^%%macro %s .*?^%%endmacro\n" % name, f.read(), re.M | re.S)[0]
        k = xtest.kernels(text + "%%define DIVU %s\n" % name + '%include "xt_kernels.inc"\n')
        mem, n = xemu.Memory(), len(a)
        Y = mem.zeros(4 * n)
        k.launch("k_xt_divu", ((n + 31) // 32, 1, 1), 32, xemu.Params().q(0x160, Y).q(0x168, mem.put(a.astype(np.uint32))).q(0x170, mem.put(b.astype(np.uint32))).d(0x178, n).bytes(), mem)
        got = mem.get(Y, np.uint32, n)
        good = bool((got == a // b).all())
        print("%s %s: %d of %d quotients" % ("PASS" if good else "FAIL", name, (got == a // b).sum(), n))
        ok &= good
    return ok


def main():
    k = xtest.kernels('%include "xt_kernels.inc"\n')
    rng = np.random.default_rng(7)
    ok = True
    # division: random over the range, subnormal numerators and denominators,
    # the exact rows' divisors (127 / m, x / (1 + e), ss / n, 1 / rms, w / L)
    a = np.concatenate([rand_f32(rng, N_RAND), rand_f32(rng, 256, -149, -120), np.float32([0.0, -0.0, 1.0, 127.0, 3.0, 1e-45, 2e-45, 3e-45]),
                        (rng.random(256) * 2 - 1).astype(np.float32) * np.float32(1e-38)])
    b = np.concatenate([np.abs(rand_f32(rng, N_RAND)), np.abs(rand_f32(rng, 256, -149, -100)), np.float32([1.0, 1.0, 3.0, 2.0, 3.0, 2.0, 2.0, 2.0]),
                        (rng.random(256) + 1).astype(np.float32)])
    with np.errstate(all="ignore"):
        want = (a / b).astype(np.float32)
    ok &= xtest.report("XDIV random/subnormal", run(k, "k_xt_div", a, b), want)
    # 127 / m and fl(1/x) over every binade
    m = np.abs(rand_f32(rng, 1024)).astype(np.float32)
    with np.errstate(all="ignore"):
        ok &= xtest.report("XDIV 127/m", run(k, "k_xt_div", np.full(len(m), 127, np.float32), m), (np.float32(127) / m))
        x = (rng.random(1024) * 2048 - 1024).astype(np.float32)
        e = (rng.random(1024)).astype(np.float32) + np.float32(1)
        ok &= xtest.report("XDIV swiglu x/(1+e)", run(k, "k_xt_div", x, e), x / e)
        # results near the overflow threshold and deep in the subnormals
        big = np.float32([3e38, 3.4e38, 1e38, 2e38] * 8)
        sm = np.float32([0.5, 0.9, 0.3, 0.6] * 8)
        ok &= xtest.report("XDIV overflow", run(k, "k_xt_div", big, sm), big / sm)
        tiny = np.float32(np.arange(1, 65) * 1e-45)
        ok &= xtest.report("XDIV tiny/3", run(k, "k_xt_div", tiny, np.full(64, 3, np.float32)), tiny / np.float32(3))
        ok &= xtest.report("XDIV tiny/2 (ties)", run(k, "k_xt_div", tiny, np.full(64, 2, np.float32)), tiny / np.float32(2))
    # square root: positive normals and subnormals
    s = np.concatenate([np.abs(rand_f32(rng, N_RAND)), np.abs(rand_f32(rng, 256, -149, -126)), np.float32([1, 2, 4, 9, 1e-6, 2.5e-6])])
    s = s[s > 0]
    ok &= xtest.report("XSQRT", run(k, "k_xt_sqrt", s), np.sqrt(s))
    # exp: the contract's fast_expf
    L = xtest.ref()
    xs = np.concatenate([(rng.random(N_RAND) * 200 - 100).astype(np.float32), np.uint32([0xC2317216, 0xC2317217, 0xC2317218]).view(np.float32), np.float32([-44, -45, -87.3365447504, 88.3762626647949, 0, -0.0, 1e-30, -1e-30, 88.5, -90, np.inf, -np.inf, np.nan]),
                         rand_f32(rng, 256, -60, 7)])
    want = np.array([L.ref_expf(float(v)) for v in xs], np.float32)
    ok &= xtest.report("XEXP", run(k, "k_xt_exp", xs), want)
    ok &= whole(rng)
    print("xmath:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
