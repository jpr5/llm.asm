#!/usr/bin/env python3
"""Fast Q4_K prompt kernel of the x86 engine (q4kf, build/test_q4kf), byte for byte.

For random Q4_K rows (asm layout), token counts, q4kf token counts nf and
row splits, the driver runs the batched call with q4kf on: tokens below nf
through q4kf (one activation scale per 256 values, of it 1 to 8 eighths for
each 32; integer sums, as aarch64/q4kb.inc), the rest through the exact kernel. Tokens below nf must
equal this script's reference of that arithmetic (the float steps rounded
exactly as the kernel's: products and fused operations in exact rationals,
one rounding each); the rest must equal the exact 1-token kernel's bytes.

--bench prints the fastest call of the exact batched kernel and of q4kf.
--need-vnni fails when the CPU has no VNNI kernel (for hardware runs).
"""
import argparse
import os
import struct
import subprocess
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_q4kv import make_rows  # noqa: E402
from test_q8b import make_x  # noqa: E402

F32 = np.float32
INV127 = np.frombuffer(struct.pack("<I", 0x3C010204), F32)[0]


def run(binp, M, K, n, nf, split, reps, x, w):
    inp = struct.pack("<6Q", M, K, n, nf, split, reps) + x.tobytes() + w
    r = subprocess.run([binp], input=inp, capture_output=True, check=True)
    o = r.stdout
    on = struct.unpack_from("<Q", o, 0)[0]
    sz = 4 * n * M
    a = np.frombuffer(o[8:8 + sz], F32).reshape(n, M)
    c = np.frombuffer(o[8 + sz:8 + 2 * sz], F32).reshape(n, M)
    tm = struct.unpack_from("<2Q", o, 8 + 2 * sz) if reps else None
    return on, a, c, tm


def f32_round(q):
    """Fraction -> nearest float32 (ties to even), as a numpy float32."""
    if q == 0:
        return F32(0.0)
    neg = q < 0
    q = -q if neg else q
    e = q.numerator.bit_length() - q.denominator.bit_length()
    if Fraction(2) ** e > q:
        e -= 1
    e = max(e, -126)
    scale = Fraction(2) ** (e - 23)
    m = q / scale
    fl = m.numerator // m.denominator
    rem = m - fl
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2 == 1):
        fl += 1
    v = Fraction(fl) * scale
    if v >= Fraction(2) ** 128:
        r = F32(np.inf)
    else:
        r = F32(float(v))
    return -r if neg else r


def fma32(a, b, c):
    a, b, c = F32(a), F32(b), F32(c)
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)):
        return F32(np.float64(a) * np.float64(b) + np.float64(c))
    return f32_round(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))


def quant256(xt):
    """q4kf_quant: codes (int, in steps), xs per super-block, S per sub-block.  Each 32 values' scale is 1 to 8 eighths
    of their 256 values'."""
    b = xt.reshape(-1, 256).astype(F32)
    m = np.abs(b).max(axis=1)
    idv = np.where(m > 0, F32(127) / np.where(m > 0, m, F32(1)), F32(0)).astype(F32)
    mj = np.abs(b).reshape(-1, 8, 32).max(axis=2)
    r = 1 + sum(((mj * F32(8)).astype(F32) > (m * F32(i)).astype(F32)[:, None]).astype(np.int64) for i in range(1, 8))
    f = np.repeat((idv[:, None] * (F32(8) / r.astype(F32)).astype(F32)).astype(F32), 32, axis=1)
    c = np.clip(np.rint((b * f).astype(F32)), -127, 127).astype(np.int64) * np.repeat(r, 32, axis=1)
    xs = ((m * INV127).astype(F32) * F32(0.125)).astype(F32)
    S = c.reshape(-1, 8, 32).sum(axis=2)
    return c.reshape(-1), xs, S


def quant_amx(xt):
    """what AMX reads: v (15 bits) in steps, 16 of them, (S + 8) >> 4 per sub-block"""
    b = xt.reshape(-1, 256).astype(F32)
    m = np.abs(b).max(axis=1)
    f = (np.where(m > 0, F32(127) / np.where(m > 0, m, F32(1)), F32(0)).astype(F32) * F32(128)).astype(F32)
    v = np.clip(np.rint((b * f[:, None]).astype(F32)), -16256, 16256).astype(np.int64)
    return v.reshape(-1), ((m * INV127).astype(F32) * F32(0.125)).astype(F32), (v.reshape(-1, 8, 32).sum(axis=2) + 8) >> 4


def decode_rows(w, M, K):
    nsb = K // 256
    st = K // 2 + K // 16
    codes = np.zeros((M, K), np.int64)
    sc = np.zeros((M, nsb, 8), np.int64)
    mn = np.zeros((M, nsb, 8), np.int64)
    d = np.zeros((M, nsb), F32)
    dm = np.zeros((M, nsb), F32)
    for r in range(M):
        row = w[r * st:(r + 1) * st]
        pk = np.frombuffer(row[:K // 2], np.uint8).reshape(nsb, 4, 32)
        cr = np.zeros((nsb, 8, 32), np.int64)
        cr[:, 0::2, :] = pk & 15
        cr[:, 1::2, :] = pk >> 4
        codes[r] = cr.reshape(-1)
        for s in range(nsb):
            h = row[K // 2 + 16 * s:K // 2 + 16 * s + 16]
            d[r, s], dm[r, s] = np.frombuffer(h[:4], np.float16).astype(F32)
            lo = np.frombuffer(h[4:12], np.uint8).astype(np.int64)
            hb = struct.unpack_from("<I", h, 12)[0]
            for j in range(8):
                sc[r, s, j] = (lo[j] & 15) | (((hb >> (2 * j)) & 3) << 4)
                mn[r, s, j] = (lo[j] >> 4) | (((hb >> (16 + 2 * j)) & 3) << 4)
    return codes, sc, mn, d, dm


def ref_q4kf(x, w, M, K, nf, amx=False):
    codes, sc, mn, d, dm = decode_rows(w, M, K)
    nsb = K // 256
    if amx:                                      # sc_j * code to 8 bits, in the codes' place
        codes = (codes * np.repeat(sc, 32, axis=2).reshape(M, K) * 34 + 64) >> 7
        sc = np.ones_like(sc)
        d = (d * F32(4 / 17)).astype(F32)
    out = np.zeros((nf, M), F32)
    for t in range(nf):
        c, xs, S = (quant_amx if amx else quant256)(x[t])
        prod = (codes * c[None, :]).reshape(M, nsb, 8, 32).sum(axis=3)   # T_j
        I = (prod * sc).sum(axis=2)                                       # (M, nsb)
        Mn = (mn * S[None, :, :]).sum(axis=2)
        for r in range(M):
            acc = F32(0)
            for s in range(nsb):
                acc = fma32(F32(I[r, s]), F32(d[r, s] * xs[s]), acc)
                acc = fma32(-F32(Mn[r, s]), F32(dm[r, s] * xs[s]), acc)
            out[t, r] = acc
    return out


def same(p, q):
    pu, qu = p.view(np.uint32), q.view(np.uint32)
    return (pu == qu) | (np.isnan(p) & np.isnan(q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/test_q4kf")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cases", type=int, default=24)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--uneven", action="store_true", help="--bench where halves of 256 values differ much, which AMX sums apart")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--need-vnni", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    if args.bench:
        print("Q4_K shape (rows x K), tokens: exact batched ms / q4kf ms, VNNI kernels, default (AMX where present) and AVX2 (q4kf2) (fastest of --reps calls, one thread)")
        for M, K in ((2048, 1024), (1024, 3072), (2048, 2048)):
            for n in (128, 64, 48, 32, 16):
                if n * M > (1 << 18):
                    continue
                x = make_x(rng, n, K)
                if args.uneven:
                    x *= np.repeat(rng.choice(np.array([1, .2], F32), (n, K // 128)), 128, axis=1)
                w = make_rows(rng, M, K)
                on, a, c, tm = run(args.bin, M, K, n, n, M // 2, args.reps, x, w)
                on2, a2, _, tm2 = run(args.bin, M, K, n, n | (1 << 32), M // 2, args.reps, x, w)
                _, a3, _, tm3 = run(args.bin, M, K, n, n | (2 << 32), M // 2, args.reps, x, w)
                same = a.tobytes() == a3.tobytes() and (on2 == 3 or a.tobytes() == a2.tobytes())
                print(f"{M:5d} x {K:5d}, {n:3d}: VNNI {tm[0]/1e6:8.3f} / {tm[1]/1e6:8.3f}  "
                      f"default {tm2[0]/1e6:8.3f} / {tm2[1]/1e6:8.3f}  "
                      f"AVX2 {tm3[0]/1e6:8.3f} / {tm3[1]/1e6:8.3f}  on={on} same={same}")
        return 0

    shapes = [(1, 256), (7, 256), (33, 512), (17, 1024), (5, 1280), (9, 3072), (3, 16384), (6, 768)]
    fails = 0
    on_seen = None
    for i in range(args.cases):
        M, K = shapes[i % len(shapes)]
        n = int(rng.choice([1, 2, 3, 5, 15, 16, 17, 31, 33, 40]))
        nf = int(rng.choice([n, n, n - 1, max(0, n - 3), 0]))
        nf = max(0, min(nf, n))
        split = int(rng.integers(0, M + 1))
        x = make_x(rng, n, K, zero_tok=(i % 5 == 0), big=(i % 11 == 7))
        if i % 7 == 3:
            x[:, :256] = 0                       # an all-zero super-block
        if i % 3:                                # blocks of one size, or halves, that differ: scales of their own
            g = 32 if i % 3 == 1 else 128
            x *= np.repeat(rng.choice(np.array([1, 1, .4, .2, .1, .01], F32), (n, K // g)), g, axis=1)
        w = make_rows(rng, M, K)
        for amx in (0, 1 << 32, 2 << 32):
            bad = check(args, M, K, n, nf, split, x, w, amx)
            if bad is None:
                print("q4kf not available on this CPU (no AVX-512 VNNI kernels): nothing checked")
                return 1 if args.need_vnni else 0
            on_seen = True
            if bad:
                fails += 1
                print(f"FAIL M={M} K={K} n={n} nf={nf} split={split} mode={amx >> 32}: " + "; ".join(bad))
    print(f"test_q4kf: {args.cases} cases x 3 (VNNI, default kernels, AVX2), {fails} failures; on={'yes' if on_seen else 'no'}")
    return 1 if fails else 0


def check(args, M, K, n, nf, split, x, w, amx):
    on, a, c, _ = run(args.bin, M, K, n, nf | amx, split, 0, x, w)
    if not on:
        return None
    bad = []
    if nf:
        r = ref_q4kf(x, w, M, K, nf, bool(on & 2))
        ok = same(a[:nf], r)
        if not ok.all():
            t, rr = map(int, np.argwhere(~ok)[0])
            bad.append(f"q4kf token {t} row {rr}: {a[t, rr]!r} != ref {r[t, rr]!r}")
    if nf < n:
        ok = same(a[nf:], c[nf:])
        if not ok.all():
            t, rr = map(int, np.argwhere(~ok)[0])
            bad.append(f"exact token {t + nf} row {rr}: {a[t + nf, rr]!r} != 1-token {c[t + nf, rr]!r}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
