#!/usr/bin/env python3
"""test_xelem.py [quant | silu | gelu | scale] ... -- exact mode's quantizer and gates with a block of 32 values a lane
(gpu/bm/kernels/sm86/exact_elem.inc) on the SASS emulator, byte for byte: against the contract's reference
(exact_ref.c), and on blocks with infinities, NaNs and other values that take the older steps against the older kernels
(k_x_quant, k_x_swiglu, k_x_geglu).  scale: the steps of fl(127 / m) for every mantissa of m, in binary32 on the CPU."""
import ctypes
import os
import subprocess
import sys

import numpy as np

import xtest
import xemu

F = np.float32
SRC = '%include "exact_kernels.inc"\n%include "exact_gemm.inc"\n%include "exact_attn.inc"\n%include "exact_cv.inc"\n%include "exact_moe.inc"\n%include "exact_q35.inc"\n%include "gemma_kernels.inc"\n%include "exact_elem.inc"\n'
_k = None


def kern():
    global _k
    _k = _k or xtest.kernels(SRC)
    return _k


def values(rng, n, odd):
    """n floats in blocks of 32: wide, narrow, tiny, zeros; odd: some infinities, NaNs, huge and tiny ones too"""
    x = (rng.standard_normal(n) * np.exp2(rng.integers(-6, 7, n // 32).repeat(32))).astype(F)
    b = x.reshape(-1, 32)
    if odd == 2:                        # a divisor 1 + exp(-u) of 0x3fffffff in each eight: silu's u, and gelu's
        b[:, ::8], b[:, 1::8] = F(1.2e-7), F(-7.5e-8)
        return x
    for i in range(len(b)):
        w = rng.integers(0, 10)
        if w == 0:
            b[i] = 0
        elif w == 1:
            b[i] *= F(2.0 ** -70)
        elif w == 2:
            b[i, rng.integers(0, 32, 9)] = F(-0.0)
        elif w == 3:
            b[i] = np.exp2(rng.integers(-3, 4, 32)).astype(F) * rng.choice([-1, 1], 32)
        elif w == 4:
            b[i] *= F(40)
        elif w == 5 and odd:
            b[i, rng.integers(0, 32, 3)] = np.array([np.inf, -np.inf, np.nan], F)
        elif w == 6 and odd:
            b[i, rng.integers(0, 32, 4)] = np.array([3e38, -3e38, 1e-42, 2.0 ** -100], F)
        elif w == 7 and odd:
            b[i, rng.integers(0, 32)] = np.uint32(0x3fffffff + (int(rng.integers(0, 20)) << 23)).view(F) * F(1)
        elif w == 8 and odd:
            b[i, rng.integers(0, 32)] = np.array([0xffc00000], np.uint32).view(F)[0]
    return x


def run(name, old, mem, X, B, K, ldx, up):
    ldb = (B + 31) & -32
    Q, S, U = mem.zeros(B * K + 64, 0xA5), mem.zeros(K // 32 * ldb * 4, 0xA5), mem.zeros(K // 32 * ldb * 4, 0xA5)
    p = xemu.Params().q(0x160, X).q(0x168, Q).q(0x170, S).q(0x178, U).d(0x180, K).d(0x184, ldx)
    if up is None:
        p.d(0x188, ldb)
    else:
        p.q(0x188, 0).d(0x190, up).d(0x194, ldb)
    if old:
        kern().launch(old, ((K // 32 + 7) // 8, B, 1), 256, p.bytes(), mem)
    else:
        n = B * K // 32
        p.d(0x1a0, n).d(0x1a4, -(-(1 << 32) // (K // 32)))
        kern().launch(name, ((n + 127) // 128, 1, 1), 128, p.bytes(), mem)
    if not (mem.get(Q + B * K, np.uint8, 64) == 0xA5).all():
        raise SystemExit("FAIL %s: a code past the last row" % (old or name))
    return [mem.get(Q, np.int8, B * K).reshape(B, K)] + [mem.get(a, F, K // 32 * ldb).reshape(K // 32, ldb).T.copy() for a in (S, U)]


def cases(rng, name, old, ref, shapes):
    L, ok = xtest.ref(), True
    gate = ref is not None
    for B, K, pad, odd in shapes:
        ldx = K * (1 + gate) + pad
        x = values(rng, B * ldx, odd).reshape(B, ldx)
        mem = xemu.Memory()
        X = mem.put(x)
        got = run(name, None, mem, X, B, K, ldx, K + pad // 2 if gate else None)
        tag = "%s B=%d K=%d%s" % (name, B, K, ", odd values" if odd else "")
        if odd:                         # the older kernel, bit for bit, what lies past the rows too
            want = run(name, old, mem, X, B, K, ldx, K + pad // 2 if gate else None)
        else:
            want = [g.copy() for g in got]
            for b in range(B):
                v = np.ascontiguousarray(x[b, :K]).copy()
                if gate:
                    ref(xtest.ptr(v), xtest.ptr(np.ascontiguousarray(x[b, K + pad // 2:2 * K + pad // 2])), K)
                q, s, u = np.zeros(K, np.int8), np.zeros(K // 32, F), np.zeros(K // 32, F)
                L.ref_quant_q8(xtest.ptr(v), K, xtest.ptr(q), xtest.ptr(s), xtest.ptr(u))
                want[0][b], want[1][b], want[2][b] = q, s, u
        for w, g, h in zip(("codes", "xs", "xsum"), got, want):
            ok &= xtest.report("%s, %s" % (tag, w), g.astype(F).ravel() if w == "codes" else g.ravel(), h.astype(F).ravel() if w == "codes" else h.ravel())
    return ok


SHAPES = [(1, 64, 0, 0), (3, 96, 32, 0), (5, 512, 64, 0), (2, 2112, 0, 0), (33, 256, 0, 0), (4, 512, 0, 1), (3, 2048, 64, 1), (17, 96, 0, 1), (2, 128, 0, 2)]


def t_quant(rng):
    return cases(rng, "k_x_quant_l", "k_x_quant", None, SHAPES)


def t_silu(rng):
    return cases(rng, "k_x_swiglu_l", "k_x_swiglu", xtest.ref().ref_silu_mul, SHAPES)


def t_gelu(rng):
    f = xtest.ref().ref_gelu_mul
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    return cases(rng, "k_x_geglu_l", "k_x_geglu", f, SHAPES)


SCALE = r"""
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
static float f(uint32_t b) { float x; memcpy(&x, &b, 4); return x; }
static uint32_t u(float x) { uint32_t b; memcpy(&b, &x, 4); return b; }
int main(void) {
    uint32_t bad = 0;
    for (uint32_t m = 0; m < 0x7fffff; m++) {
        float b = f(0x3f800000 | m), r = f(0x7ef311c7 - u(b)), q;
        for (int i = 0; i < 4; i++) { float e = fmaf(-b, r, 1.0f); r = fmaf(r, e, r); }
        q = 127.0f * r;
        for (int i = 0; i < 2; i++) { float e = fmaf(-q, b, 127.0f); q = fmaf(e, r, q); }
        if (q != 127.0f / b) bad++;
        for (uint32_t x = 63; x < 255; x += 191) {      /* the least exponent and the largest */
            uint32_t mm = x << 23 | m;
            if (u(127.0f / f(mm)) != u(q) - (mm & 0x7f800000) + 0x3f800000) bad++;
        }
    }
    printf("%u\n", bad);
    return bad != 0;
}
"""


def t_scale(rng):
    d = xtest.BUILD
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "xelem_scale.c"), "w").write(SCALE)
    subprocess.run(["cc", "-O2", "-ffp-contract=off", os.path.join(d, "xelem_scale.c"), "-o", os.path.join(d, "xelem_scale"), "-lm"], check=True)
    n = subprocess.run([os.path.join(d, "xelem_scale")], stdout=subprocess.PIPE).stdout.decode().strip()
    print("%s fl(127 / m): %s of 2^23 - 1 mantissas are another float" % ("PASS" if n == "0" else "FAIL", n))
    return n == "0"


GROUPS = {"scale": t_scale, "quant": t_quant, "silu": t_silu, "gelu": t_gelu}


def main():
    ok = True
    for g in sys.argv[1:] or GROUPS:
        ok &= GROUPS[g](np.random.default_rng(41))
    print("xelem:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
