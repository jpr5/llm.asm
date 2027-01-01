#!/usr/bin/env python3
"""test_kq128.py -- the sm89 rows' 128 x 128 prompt GEMMs (gpu/bm/kernels/sm86/
kq128.inc) on the emulator, under the scoreboard / latency audit (the dense
kernels' rules: audit_dense.py), against upstream's 64 x 128 kernels
(00-engine/kernels/sm86/dense/q4k/kernels_kq_imma_sm86.inc, run without the
audit: they are the reference here) on the same rows:

  static           every fixed-latency result and predicate against its first
                   reader on every path of the image (audit_exact.py's pass, integer
                   results 6 cycles), stalls, alignment, scoreboard waits
  whole tiles      k_kq4_imma_128 / k_kq6_imma_128 = the 64 x 128 kernel, bit for bit; the
                   kq4g and kq6g ones, on the GGUF's blocks, = the same on the same weights' rows
  operand reuse    every mark is on an operand the very next instruction reads again
  stream-K         + k_kq_fixup_128: the same values to rounding, whatever order
                   the CTAs run in, down to ranges of one step
  64 x 128         as the build makes it (scripts/gpu/kq_tail.py): upstream's bytes in
                   longer ranges, right in ranges of one step
  SwiGLU           k_kq4_glu_128 / k_kq6_glu_128 = the 64 x 128 GEMM over gate|up,
                   then k_swiglu_quant_q8_xs_batch: the down GEMM's int8 rows,
                   scales and XS, bit for bit (MUFU exact here, as both read it)

  Q5_K             k_kq5g_imma_128 on the GGUF's blocks: the sums computed here
  Q6_K, one scale  k_kq6r_imma_128 (kq6r.inc): the sums of the weights that it makes, and how far those are off

  one token        k_mv_q4k_c4 on rows of fewer than 4,096 columns (kq128_args.inc p_c4) = k_mv_q4k_v4, which reads
                   the same scales from the longer groups

  test_kq128.py      (needs nasm, python3 with numpy)
  XEMU_SCHED=sm120   the same kernels with the barriers, waits and stalls of a Blackwell build,
                     under its distances (xemu.py), a store's and a load's registers read at any later time
Exit status 1 on any hazard or difference."""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "scripts", "gpu", "xemu"), os.path.join(ROOT, "scripts", "gpu")]
SM120 = os.environ.get("XEMU_SCHED") == "sm120"
if not SM120:
    os.environ.setdefault("XEMU_MEM_WINDOW", "20")  # upstream's kernels' window (audit_dense.py)
import kq_tail  # noqa: E402
import xemu  # noqa: E402

D = os.path.join(ROOT, "00-engine", "kernels", "sm86", "dense")
KQ = os.path.join(D, "q4k", "kernels_kq_imma_sm86.inc")
K128 = os.path.join(ROOT, "gpu", "bm", "kernels", "sm86", "kq128.inc")
MACROS = xemu.MACRO_FILES + [KQ, K128]


def mufu_exact(self, w, a, g):
    """MUFU without the emulator's 0..2 ulp noise: both sides read the same values."""
    x = self.F(w, a[3]).astype(np.float64)
    x = np.where((np.abs(x) < 2.0 ** -126) & (x != 0), np.copysign(0.0, x), x)
    with np.errstate(all="ignore"):
        y = {4: lambda v: 1.0 / v, 5: lambda v: 1.0 / np.sqrt(v), 2: np.exp2}[a[1]](x)
    self.setr(w, a[2], y.astype(np.float32).view(np.uint32), g)


xemu.Cta.xS_MUFU = mufu_exact


def kernels(src):
    code, syms = xemu.assemble(src, [("F32_ZERO", "0")])
    return xemu.Kernels(code, syms, MACROS)


def f16(a):
    return np.asarray(a, np.float16).view(np.uint16)


def rows_q4k(M, K, rng):
    nb = K // 256
    out = np.zeros((M, nb * 176), np.uint8)
    out[:, :K // 2] = rng.integers(0, 256, (M, K // 2))
    g = np.zeros((M, K // 64, 8), np.uint8)
    g[:, :, 0:2] = f16(rng.random((M, K // 64)) * 0.01 + 0.001).view(np.uint8).reshape(M, K // 64, 2)
    g[:, :, 2:4] = f16(rng.random((M, K // 64)) * 0.01).view(np.uint8).reshape(M, K // 64, 2)
    g[:, :, 4:8] = rng.integers(0, 64, (M, K // 64, 4))
    out[:, K // 2:K // 2 + K // 8] = g.reshape(M, -1)
    return out, nb * 176


def rows_q4kg(M, K, rng):
    """rows_q4k's weights as the GGUF's blocks: {d, dmin, scales[12], codes[128]}; one d and dmin a block"""
    nb = K // 256
    p, _ = rows_q4k(M, K, rng)
    g = p[:, K // 2:K // 2 + K // 8].reshape(M, nb, 4, 8)
    g[:, :, 1:, :4] = g[:, :, :1, :4]
    s, m = (g[:, :, :, a:a + 2].reshape(M, nb, 8).astype(np.uint8) for a in (4, 6))
    b = np.zeros((M, nb, 144), np.uint8)
    b[:, :, :4] = g[:, :, 0, :4]
    b[:, :, 4:8] = s[:, :, :4] | (s[:, :, 4:] >> 4) << 6
    b[:, :, 8:12] = m[:, :, :4] | (m[:, :, 4:] >> 4) << 6
    b[:, :, 12:16] = s[:, :, 4:] & 15 | (m[:, :, 4:] & 15) << 4
    b[:, :, 16:] = p[:, :K // 2].reshape(M, nb, 128)
    return p, b.reshape(M, -1), nb * 144


def rows_q6k(M, K, rng):
    nb = K // 256
    stride = (210 * nb + 31) // 32 * 32
    out = np.zeros((M, stride), np.uint8)
    out[:, :192 * nb] = rng.integers(0, 256, (M, 192 * nb))
    out[:, 192 * nb:208 * nb] = rng.integers(-128, 128, (M, 16 * nb)).astype(np.int8).view(np.uint8)
    out[:, 208 * nb:210 * nb] = f16(rng.random((M, nb)) * 0.01 + 0.001).view(np.uint8).reshape(M, 2 * nb)
    return out, stride


def rows_q6kg(M, K, rng):
    """rows_q6k's weights as the GGUF's blocks: {ql[128], qh[64], scales[16], d}, a row of 210 bytes a block"""
    nb = K // 256
    p, _ = rows_q6k(M, K, rng)
    b = np.zeros((M, nb, 210), np.uint8)
    b[:, :, :192] = p[:, :192 * nb].reshape(M, nb, 192)
    b[:, :, 192:208] = p[:, 192 * nb:208 * nb].reshape(M, nb, 16)
    b[:, :, 208:] = p[:, 208 * nb:210 * nb].reshape(M, nb, 2)
    return p, b.reshape(M, -1), nb * 210


def rows_q5kg(M, K, rng):
    """the GGUF's Q5_K blocks: {d, dmin, scales[12], high[32], codes[128]}; -> the rows, a row's bytes, and what they
    are: the codes, and d, dmin, scale and minimum of each 32"""
    nb = K // 256
    q = rng.integers(0, 32, (M, nb, 256)).astype(np.uint8)
    d, dm = (np.float32(np.float16(rng.random((M, nb)) * 0.01 + a)) for a in (0.001, 0))
    s, m = (rng.integers(0, 64, (M, nb, 8)).astype(np.uint8) for _ in "sm")
    b = np.zeros((M, nb, 176), np.uint8)
    b[:, :, 0:2], b[:, :, 2:4] = (f16(x).view(np.uint8).reshape(M, nb, 2) for x in (d, dm))
    b[:, :, 4:8] = s[:, :, :4] | (s[:, :, 4:] >> 4) << 6
    b[:, :, 8:12] = m[:, :, :4] | (m[:, :, 4:] >> 4) << 6
    b[:, :, 12:16] = s[:, :, 4:] & 15 | (m[:, :, 4:] & 15) << 4
    for g in range(4):
        lo, hi = q[:, :, 64 * g:64 * g + 32], q[:, :, 64 * g + 32:64 * g + 64]
        b[:, :, 16:48] |= (lo >> 4) << 2 * g | (hi >> 4) << 2 * g + 1
        b[:, :, 48 + 32 * g:80 + 32 * g] = lo & 15 | (hi & 15) << 4
    return b.reshape(M, -1), nb * 176, (q, d, dm, s, m)


def q5(new, M, K, B, n):
    """k_kq5g_imma_128 in n ranges (0: whole tiles) -> its outputs, and what they are in binary64"""
    rng, mem = np.random.default_rng(11), xemu.Memory()
    r = rng.bit_generator.state
    _, _, Xq, XS, st, T = setup(mem, "q4k", M, K, B, rng)
    rng.bit_generator.state = r
    W, stride, (q, d, dm, s, m) = rows_q5kg(M, K, rng)
    mem.top = ((mem.top >> 32) + 1 << 32) - 768             # (K = 512: a word of row 2 is where the addresses' low word is 0, so what lies before it borrows)
    y = gemm128(new, mem, "q5kg", M, K, B, mem.put(W), stride, Xq, XS, st, n, "fwd")
    x = mem.get(Xq, np.int8, T * K).reshape(T, K // 32, 32)[:B].astype(np.int64)
    xs = mem.get(XS, np.float32, K // 16 * T).reshape(K // 64, T, 4)[:, :B].astype(np.float64)
    sx, ss = (xs[:, :, a:a + 2].transpose(1, 0, 2).reshape(B, K // 32) for a in (0, 2))
    dots = np.einsum("mki,bki->bmk", q.reshape(M, K // 32, 32).astype(np.int64), x)
    a = (d[:, :, None].astype(np.float64) * s).reshape(M, -1)
    c = (dm[:, :, None].astype(np.float64) * m).reshape(M, -1)
    return y, (np.einsum("bmk,bk,mk->bm", dots, sx, a) - np.einsum("bk,mk->bm", ss, c)).reshape(-1)


def setup(mem, wt, M, K, B, rng):
    T = (B + 127) // 128 * 128
    if wt in ("q4kg", "q6kg"):                                    # two forms of the same weights: W, and the stride, are pairs
        r = rng.bit_generator.state
        W, G, gs = (rows_q4kg if wt == "q4kg" else rows_q6kg)(M, K, rng)
        rng.bit_generator.state = r
        a = setup(mem, wt[:3], M, K, B, rng)
        mem.write(a[0], W.tobytes())
        return ((a[0], mem.put(G)), (a[1], gs)) + a[2:]
    W, stride = (rows_q4k if wt == "q4k" else rows_q6k)(M, K, rng)
    Wv = mem.put(W)
    Xq = mem.put(rng.integers(-127, 128, T * K).astype(np.int8))
    xs = np.zeros((K // 64, T, 4), np.float32)
    xs[:, :, 0:2] = rng.random((K // 64, T, 2)) * 0.01
    xs[:, :, 2:4] = rng.standard_normal((K // 64, T, 2)) * 0.1
    XS = mem.put(xs)
    st = np.zeros(16, np.uint32)
    st[4] = B
    return Wv, stride, Xq, XS, mem.put(st), T


def order(grid, how):
    cs = [(x, y, 0) for y in range(grid[1]) for x in range(grid[0])]
    return list(reversed(cs)) if how == "rev" else cs


KERNELS = {"q4k": ("k_gemm_kq4_imma_64x128", "k_kq4_imma_128", "k_kq4_glu_128", 0xD000),
           "q4kg": ("k_gemm_kq4_imma_64x128", "k_kq4g_imma_128", "k_kq4g_glu_128", 0xD000),
           "q5kg": (None, "k_kq5g_imma_128", None, 0xD000),
           "q6kg": ("k_gemm_kq6_imma_64x128", "k_kq6g_imma_128", None, 0xD400),
           "q6k": ("k_gemm_kq6_imma_64x128", "k_kq6_imma_128", "k_kq6_glu_128", 0xD400)}


def pick(v, i):
    return v[i] if isinstance(v, tuple) else v


def gemm64(k, mem, wt, M, K, B, W, stride, Xq, XS, st):
    W, stride = pick(W, 0), pick(stride, 0)
    Y = mem.zeros(B * M * 4)
    FX = mem.zeros(128 * 64 * 4)
    p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, 0).q(0x180, st).d(0x188, M).d(0x18c, K)
         .d(0x190, stride).d(0x194, 0).q(0x198, XS).d(0x1a0, 0).d(0x1a4, M // 64).q(0x1a8, FX))
    k.launch(KERNELS[wt][0], ((B + 127) // 128, M // 64, 1),
             256, p.bytes(), mem, shmem=0x7C00, audit=False)
    return Y


def gemm128(k, mem, wt, M, K, B, W, stride, Xq, XS, st, n, how, fixup=None, to=None):
    """to: what the sums are added to (whole tiles)"""
    W, stride = pick(W, 1), pick(stride, 1)
    Y = mem.zeros(B * M * 4) if to is None else mem.put(to)
    FX = mem.zeros(max(n, 1) * 128 * 128 * 4)
    p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, 0).q(0x180, st).d(0x188, M).d(0x18c, K)
         .d(0x190, stride).d(0x194, int(to is not None)).q(0x198, XS).d(0x1a0, n).d(0x1a4, M // 128).q(0x1a8, FX)
         .d(0x1b0, 128).d(0x1b4, 0))
    grid = (n, 1, 1) if n else ((B + 127) // 128, M // 128, 1)
    k.launch(KERNELS[wt][1], grid, 256, p.bytes(), mem, shmem=KERNELS[wt][3], ctas=order(grid, how))
    if n:
        q = (xemu.Params().q(0x160, Y).q(0x168, FX).q(0x170, st).d(0x178, M).d(0x17c, K // 64)
             .d(0x180, M // 128).d(0x184, n))
        k.launch(fixup or {"q6kg": "k_kq_fixup_128e", "q4kg": "k_kq_fixup_128w", "q5kg": "k_kq_fixup_128w"}.get(wt, "k_kq_fixup_128"), (n, 1, 1), 512, q.bytes(), mem, shmem=0x400, ctas=order((n, 1), how))
    return mem.get(Y, np.float32, B * M)


def ranges64(k, wt, M, K, B, n):
    """the 64 x 128 kernel in n ranges, and its fixup"""
    mem = xemu.Memory()
    W, stride, Xq, XS, st, T = setup(mem, wt, M, K, B, np.random.default_rng(7))
    Y, FX = mem.zeros(B * M * 4), mem.zeros(max(n, 1) * 128 * 64 * 4)
    p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, 0).q(0x180, st).d(0x188, M).d(0x18c, K)
         .d(0x190, stride).d(0x194, 0).q(0x198, XS).d(0x1a0, n).d(0x1a4, M // 64).q(0x1a8, FX))
    k.launch(KERNELS[wt][0], (n, 1, 1) if n else (T // 128, M // 64, 1), 256, p.bytes(), mem, shmem=0x7C00, audit=False)
    if n:
        q = xemu.Params().q(0x160, Y).q(0x168, FX).q(0x170, st).d(0x178, M).d(0x17c, K // 64).d(0x180, M // 64).d(0x184, n)
        k.launch("k_kq_fixup", (n, 1, 1), 256, q.bytes(), mem, shmem=0x400, audit=False)
    return mem.get(Y, np.float32, B * M)


def tail(up):
    """upstream's 64 x 128 kernels as the build makes them (scripts/gpu/kq_tail.py): the same bytes in longer ranges,
    and right in ranges of one step, whatever shared memory held"""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "kq_tail.inc")
        with open(path, "w") as f:
            f.write(kq_tail.fixed(open(KQ).read()))
        new = kernels('%%macro S_PAD_256 0\nalign 256\n%%endmacro\n%%include "%s"\n' % path)
    ok = True
    for wt in ("q4k", "q6k"):
        for M, K, B, steps in ((64, 512, 128, 8), (64, 1280, 100, 20), (128, 256, 30, 8)):
            whole = ranges64(new, wt, M, K, B, 0)
            ok &= report("%s 64 x 128, M=%d K=%d B=%d, one step a range" % (wt, M, K, B), ranges64(new, wt, M, K, B, steps), whole, exact=False)
            for n in (0, 3):
                ok &= report("%s 64 x 128, M=%d K=%d B=%d, %d ranges: upstream's" % (wt, M, K, B, n),
                             ranges64(new, wt, M, K, B, n), ranges64(up, wt, M, K, B, n))
    return ok


def report(name, got, want, exact=True):
    conv = lambda v: np.frombuffer(bytes(v), np.uint8) if isinstance(v, (bytes, bytearray)) else np.asarray(v)
    g, w = conv(got), conv(want)
    if exact:
        bad = np.nonzero(g.view(np.uint8) != w.view(np.uint8))[0]
        ok = len(bad) == 0
        print("%s %-44s %s" % ("PASS" if ok else "FAIL", name, "bit for bit" if ok else "%d bytes differ" % len(bad)))
    else:
        err = np.max(np.abs(g - w)) / np.max(np.abs(w))
        ok = bool(err < 1e-5)
        print("%s %-44s max difference %.2e of the largest value" % ("PASS" if ok else "FAIL", name, err))
    return ok


def vec(rng):
    """one token: Q4_K rows of 512 to 3,840 columns, where the compact headers' sums are the long groups', and OUT's added; Q6_K rows
    with an even and an odd number of super-blocks (p_w6) against binary64, with the padding of the rows set"""
    f = os.path.join(D, "q4k", "kernels_q4k_vec_sm86.inc")
    code, syms = xemu.assemble('%%macro S_Q4K_PAD_256 0\nalign 256\n%%endmacro\n%%include "%s"\n' % f, [("F32_ZERO", "0")] + [("F32_%sMAGIC_B%d" % (n, i), hex(v)) for n, h in (("", 0), ("NEG_", 1 << 31)) for i, v in ((0, 0x4b000000 | h), (1, 0x47000000 | h))])
    k, ok = xemu.Kernels(code, syms, xemu.MACRO_FILES + [f]), True
    for K in (512, 1024, 2048, 2304, 2560, 3072, 3584, 3840, 5120):
        mem, M, nb = xemu.Memory(), 3, K // 256
        W, G, _ = rows_q4kg(M, K, rng)
        W[:, nb * 160:] = G.reshape(M, nb, 144)[:, :, :16].reshape(M, -1)
        w, x, ds = mem.put(W), mem.put(rng.integers(-127, 128, K).astype(np.int8)), mem.put((rng.standard_normal(K // 4) * 0.01).astype(np.float32))
        out, add = {}, rng.standard_normal(M).astype(np.float32)
        for n in ("v4", "c4"):
            y = mem.put(add)
            p = xemu.Params().q(0x160, y).q(0x168, w).q(0x170, x).d(0x178, M).d(0x17c, K).d(0x180, nb * 176).d(0x184, K % 1024 != 0).q(0x188, ds)
            k.launch("k_mv_q4k_" + n, (M, 1, 1), 128, p.bytes(), mem, shmem=0x400, audit=False)      # (upstream's kernels)
            out[n] = mem.get(y, np.float32, M).copy()
        ok &= report("one token, K=%d" % K, out["c4"], out["v4"])
    for K in (256, 768, 1024, 1280, 2048, 11008):
        mem, M, nb = xemu.Memory(), 3, K // 256
        W, stride = rows_q6k(M, K, rng)
        x, ds, add = rng.integers(-127, 128, K).astype(np.int8), (rng.standard_normal(K // 16) * 0.01).astype(np.float32), rng.standard_normal(M).astype(np.float32)
        b = W[:, :192 * nb].reshape(M, nb, 192).astype(np.int64)
        l, h = b[:, :, :128].reshape(M, nb, 2, 2, 32), b[:, :, 128:].reshape(M, nb, 2, 32)
        q = np.stack([(l[:, :, :, i & 1] >> 4 * (i >> 1) & 15) + ((h >> 2 * i & 3) << 4) - 32 for i in range(4)], 3).reshape(M, K // 16, 16)
        sc = W[:, 192 * nb:208 * nb].view(np.int8).astype(np.float64) * np.repeat(W[:, 208 * nb:210 * nb].copy().view(np.float16).astype(np.float64), 16, 1)
        want = np.einsum("mk,mk,k->m", (q * x.reshape(-1, 16)).sum(2), sc, np.repeat(ds.reshape(-1, 2)[:, 0].astype(np.float64), 2)) + add
        y, dev = mem.put(add), x.reshape(-1, 2, 8, 4).transpose(0, 2, 1, 3).copy()       # (the words of 32 values and of the next 32 in turns)
        W[:, 210 * nb:] = 0xff
        p = xemu.Params().q(0x160, y).q(0x168, mem.put(W)).q(0x170, mem.put(dev)).d(0x178, M).d(0x17c, K).d(0x180, stride).d(0x184, 1).q(0x188, mem.put(ds))
        k.launch("k_mv_q6k_w4", (M, 1, 1), 128, p.bytes(), mem, shmem=0x400, audit=False)
        ok &= report("one token, Q6_K, K=%d" % K, mem.get(y, np.float32, M).astype(np.float64), want, exact=False)
    return ok


def static():
    """audit_exact.py's static pass over the kq128 image -> 0 or the faults found"""
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(ROOT, "00-engine", "tools", "sass-toolchain"))
    import sm86_emu as emu
    import audit_exact
    emu.INT_LAT = 6
    # FMNMX too: an L4 read the old value of an FMAX / FMIN result 4-5 cycles
    # after it (the SwiGLU epilogue's clamp and 32-block amax; upstream keeps
    # every FMNMX result 6 cycles from its reader)
    emu.INT_OPS = tuple(emu.INT_OPS) + ("S_FMAX", "S_FMIN")
    code, syms = xemu.assemble('%include "kq128.inc"\n')
    k = emu.Kernels(code, syms, emu.MACRO_FILES + [KQ, K128], collect=True)
    bad = sorted(set(audit_exact.static(k) + audit_exact.static_ctrl(k)))
    for _, line in bad:
        print("STATIC", line)
    print("%s static: %d instructions, %d faults" % ("PASS" if not bad else "FAIL", len(k.code), len(bad)))
    return not bad


def reuse():
    """an operand marked for reuse (hi bits 58..60: slots a, b, c) is slot b of a product or a sum,
    read again by the very next instruction, and not written by the first"""
    code, syms = xemu.assemble('%include "kq128.inc"\n')
    k = xemu.Kernels(code, syms, MACROS)
    w = np.frombuffer(code[:len(code) // 16 * 16], np.uint64).reshape(-1, 2)
    targets = {i.target for i in k.code.values() if i.name == "S_BRA"}
    bad = marks = 0
    for i, (lo, hi) in enumerate(w):
        a = k.code.get(i * 16)
        if a is None or a.name == "?" or not int(hi) >> 58 & 7:
            continue
        marks += 1
        b, rb = k.code.get(i * 16 + 16), int(lo) >> 32 & 255
        good = (int(hi) >> 58 & 7 == 2 and a.name in ("S_FMUL_R", "S_FFMA_R", "S_IMAD_R") and b is not None
                and b.name == a.name and i * 16 + 16 not in targets and int(w[i + 1][0]) >> 32 & 255 == rb
                and int(lo) >> 16 & 255 != rb)
        bad += not good
        if not good:
            print("REUSE %#x %s" % (i * 16, a.name))
    print("%s operand reuse: %d marks, %d wrong" % ("PASS" if marks and not bad else "FAIL", marks, bad))
    return bool(marks) and not bad


def q80(new, rng):
    """the pack's Q8_0 rows (K int8, K / 32 fp16) on FMT_Q8's (int8, f32 scales): binary64's products, however the steps are split;
    and the same with gelu(gate) up in the epilogue"""
    ok = True

    def launch(mem, name, M, K, B, W, stride, Xq, SC, st, n, Y, more):
        FX = mem.zeros(max(n, 1) * 128 * 128 * 4)
        p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, SC).q(0x180, st).d(0x188, M).d(0x18c, K).d(0x190, stride)
             .d(0x1a0, n).d(0x1a4, M // 128).q(0x1a8, FX).d(0x1b0, 128).d(0x1b4, 0))
        for off, v, wide in more:
            p = p.q(off, v) if wide else p.d(off, v)
        new.launch(name, (n, 1, 1) if n else ((B + 127) // 128, M // 128, 1), 256, p.bytes(), mem, shmem=0xD000)
        if n:
            q = xemu.Params().q(0x160, Y).q(0x168, FX).q(0x170, st).d(0x178, M).d(0x17c, K // 64).d(0x180, M // 128).d(0x184, n)
            new.launch("k_kq_fixup_128", (n, 1, 1), 512, q.bytes(), mem, shmem=0x400)

    for M, K, B, n in [(256, 704, 100, 0), (128, 2112, 257, 0), (128, 64, 3, 0), (256, 832, 130, 5), (128, 576, 128, 4), (256, 512, 90, 0), (512, 256, 20, 3), (640, 256, 20, 2), (640, 512, 20, 3)]:
        mem, T = xemu.Memory(), (B + 127) // 128 * 128
        w = rng.integers(-128, 128, (M, K)).astype(np.int8)
        sw = (rng.random((M, K // 32)) * 0.01).astype(np.float16)
        stride = (K + K // 16 + 15) // 16 * 16
        W = np.zeros((M, stride), np.uint8)
        W[:, :K], W[:, K:K + K // 16] = w.view(np.uint8), sw.view(np.uint8).reshape(M, -1)
        x = rng.integers(-127, 128, (T, K)).astype(np.int8)
        sx = (rng.random((T, K // 32)) * 0.01).astype(np.float32)
        t = np.einsum("mbi,tbi->tmb", w.reshape(M, -1, 32).astype(np.float64), x[:B].reshape(B, -1, 32).astype(np.float64), optimize=True)
        want = (t * sw.astype(np.float64)[None] * sx[:B, None].astype(np.float64)).sum(2)
        st = np.zeros(16, np.uint32)
        st[4] = B
        a = (mem.put(W), stride, mem.put(x), mem.put(sx), mem.put(st), n)
        Y = mem.zeros(B * M * 4 + 256, 0xA5)
        launch(mem, "k_k80_imma_128", M, K, B, *a, Y, [])
        ok &= report("q80 M=%d K=%d B=%d%s" % (M, K, B, " in %d ranges" % n if n else ""), mem.get(Y, np.float32, B * M), want.ravel(), exact=False)
        ok &= report("q80 ..: nothing past the rows", mem.read(Y + B * M * 4, 256), b"\xa5" * 256)
        if n:
            continue
        ff = M // 2
        q8, sc, xs = mem.zeros(T * ff), mem.zeros(T * ff // 8), mem.zeros(ff // 64 * T * 16)
        launch(mem, "k_k80_gelu_128", M, K, B, *a, q8, [(0x178, sc, 1), (0x188, ff, 0), (0x1a4, ff // 64, 0), (0x1b0, 64, 0), (0x1b4, ff - 64, 0), (0x1b8, xs, 1),
                                                       (0x1c0, a[3], 1)])
        ok &= gelu_rows("q80 M=%d K=%d B=%d" % (M, K, B), mem, q8, sc, xs, T, B, ff, want)
    return ok


def half(new):
    """k_kq4_imma_128h, k_kq6_imma_128h and their fixup (Blackwell's build): 128 k + 64 rows give what whole tiles give
    with the last 64 rows there twice, and nothing past them is read or written"""
    ok = True
    for wt, name, sh in (("q4k", "k_kq4_imma_128h", 0xD000), ("q6k", "k_kq6_imma_128h", 0xD400)):
        for M, K, B, n in ((64, 512, 100, 0), (192, 768, 200, 0), (192, 512, 300, 5), (64, 512, 128, 4), (320, 256, 40, 7), (64, 512, 128, 3), (64, 512, 128, 7), (64, 1280, 128, 3), (64, 1280, 128, 7), (576, 512, 20, 2), (576, 512, 20, 3)):
            mem, M2, ys = xemu.Memory(), M + 64, []
            W, stride, Xq, XS, st, T = setup(mem, wt, M, K, B, np.random.default_rng(21))
            w = mem.get(W, np.uint8, M * stride).reshape(M, stride)
            W2 = mem.put(np.concatenate([w, w[-64:]]))
            want = gemm128(new, mem, wt, M2, K, B, W2, stride, Xq, XS, st, 0, "fwd").reshape(B, M2)[:, :M]
            for how in ("fwd", "rev") if n else ("fwd",):
                Y, FX = mem.zeros(B * M * 4 + 1024, 0xA5), mem.zeros(max(n, 1) * 128 * 128 * 4)
                p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, 0).q(0x180, st).d(0x188, M).d(0x18c, K)
                     .d(0x190, stride).d(0x194, 0).q(0x198, XS).d(0x1a0, n).d(0x1a4, M2 // 128).q(0x1a8, FX)
                     .d(0x1b0, 128).d(0x1b4, 0).d(0x1c0, M))
                grid = (n, 1, 1) if n else (T // 128, M2 // 128, 1)
                new.launch(name, grid, 256, p.bytes(), mem, shmem=sh, ctas=order(grid, how))
                if n:
                    q = (xemu.Params().q(0x160, Y).q(0x168, FX).q(0x170, st).d(0x178, M).d(0x17c, K // 64)
                         .d(0x180, M2 // 128).d(0x184, n).d(0x188, M))
                    new.launch("k_kq_fixup_128h", (n, 1, 1), 512, q.bytes(), mem, shmem=0x400, ctas=order((n, 1), how))
                ys.append(mem.get(Y, np.float32, B * M))
                what = "%s M=%d K=%d B=%d, %s" % (name, M, K, B, "%d ranges" % n if n else "whole tiles")
                ok &= report(what, ys[-1], want.ravel(), exact=not n)
                ok &= report("%s ..: nothing past the rows" % name, mem.read(Y + B * M * 4, 1024), b"\xa5" * 1024)
                if not n:
                    to = np.random.default_rng(22).standard_normal(B * M).astype(np.float32)
                    mem.write(Y, to.tobytes())
                    new.launch(name, grid, 256, p.d(0x194, 1).bytes(), mem, shmem=sh)
                    ok &= report("%s ..: added" % name, mem.get(Y, np.float32, B * M), (to + ys[-1]).astype(np.float32), exact=False)
            if n:
                ok &= report("%s ..: CTA order" % name, ys[1], ys[0])
    return ok


def q6r(new):
    """k_kq6r_imma_128: Q6_K rows with each 32's two scales made one, a weight at most half a quarter of the larger one off"""
    ok = True
    for M, K, B, n, seed in ((256, 512, 100, 0, 1), (128, 768, 257, 0, 2), (256, 512, 300, 5, 3), (128, 512, 128, 3, 4), (128, 512, 128, 8, 5), (128, 256, 3, 4, 6), (512, 512, 20, 3, 7), (640, 512, 20, 2, 8), (640, 512, 20, 3, 9)):
        rng, mem = np.random.default_rng(seed), xemu.Memory()
        W, stride, Xq, XS, st, T = setup(mem, "q6k", M, K, B, rng)
        nb = K // 256
        w = mem.get(W, np.uint8, M * stride).reshape(M, stride).copy()
        s = w[:, 192 * nb:208 * nb].view(np.int8).reshape(M, -1, 2)
        s[: M // 4] = rng.integers(-3, 4, s[: M // 4].shape)                    # small ones, equal ones, zeros, opposite ones
        s[M // 4: M // 2, :, 1] = np.where(s[M // 4: M // 2, :, 0] == -128, 127, -s[M // 4: M // 2, :, 0])
        mem.write(W, w.tobytes())
        lo, hi = w[:, :192 * nb].reshape(M, nb, 192)[:, :, :128].reshape(M, nb, 2, 2, 32), w[:, :192 * nb].reshape(M, nb, 192)[:, :, 128:].reshape(M, nb, 2, 32)
        q = np.zeros((M, nb, 2, 2, 2, 32), np.int64)                            # half, step, first or second 32, weight
        for t in range(2):
            for h in range(2):
                q[:, :, :, t, h] = (lo[:, :, :, h] >> 4 * t & 15) | (hi >> 2 * (2 * t + h) & 3).astype(np.int64) << 4
        q = q.reshape(M, K // 32, 2, 16) - 32
        d = np.repeat(w[:, 208 * nb:210 * nb].copy().view(np.float16).astype(np.float64), 8, 1)
        S = np.where(np.abs(s[:, :, 0].astype(int)) >= np.abs(s[:, :, 1].astype(int)), s[:, :, 0], s[:, :, 1]).astype(np.float64)
        f, S4 = np.float32, np.where(S == 0, 1, S).astype(np.float32)               # 1 / S as the kernel has it: two steps from 12% off
        r = (0x7EF311C7 - S4.view(np.uint32).astype(np.int64) & 0xFFFFFFFF).astype(np.uint32).view(f)
        for _ in range(2):
            e = f(1 - S4.astype(np.float64) * r)
            r = f(r + r.astype(np.float64) * e)
        m = np.maximum(np.rint(f(f(s.astype(f) * r[:, :, None]) * f(1024))), -1016).astype(np.int64)
        a = (q * m[..., None] + 128) >> 8
        assert a.min() >= -128 and a.max() <= 127
        real, mine = q * (s * d[:, :, None])[..., None], a * (S * d / 4)[:, :, None, None]
        off = np.abs(mine - real).max((2, 3)) / np.maximum(np.abs(S) * d, 1e-30)
        x = mem.get(Xq, np.int8, T * K).reshape(T, K // 32, 32)[:B].astype(np.float64)
        sx = mem.get(XS, np.float32, K // 16 * T).reshape(K // 64, T, 4)[:, :B, :2].transpose(1, 0, 2).reshape(B, K // 32).astype(np.float64)
        want = np.einsum("mki,bki,bk->bm", mine.reshape(M, K // 32, 32), x, sx, optimize=True)
        KERNELS["q6r"] = (None, "k_kq6r_imma_128", None, 0xD000)
        y = gemm128(new, mem, "q6r", M, K, B, W, stride, Xq, XS, st, n, "fwd")
        ok &= report("q6r M=%d K=%d B=%d, %s" % (M, K, B, "%d ranges" % n if n else "whole tiles"), y, want.ravel(), exact=False)
        if not n:
            to = rng.standard_normal(B * M).astype(np.float32)
            ok &= report("q6r .., added", gemm128(new, mem, "q6r", M, K, B, W, stride, Xq, XS, st, 0, "fwd", to=to), (to + y).astype(np.float32), exact=False)
        if n:                                                   # (q_kh_sk's: the L4's split of an uneven last wave)
            ok &= report("q6r .., k_kq_fixup_128w's sums", gemm128(new, mem, "q6r", M, K, B, W, stride, Xq, XS, st, n, "fwd", "k_kq_fixup_128w"), y)
        good = off.max() < 0.26
        ok &= bool(good)
        print("%s ..: a weight at most %.3f of its 32's larger scale off" % ("PASS" if good else "FAIL", off.max()))
    return ok


def gelu_rows(name, mem, q8b, scb, xsb, T, B, ff, y):
    """gate|up rows y with gelu(gate) up as int8 rows near binary64's, the sums the rows' own"""
    g = y[:, :ff].astype(np.float64)
    y = g / (1 + np.exp(-np.clip(g * (g * g * 0.07135481627159595 + 1.5957691216057308), -600, 600))) * y[:, ff:]
    q = mem.get(q8b, np.int8, T * ff).reshape(T, -1, 32)
    sc = mem.get(scb, np.float32, T * ff // 32).reshape(T, -1)
    xq = mem.get(xsb, np.float32, ff // 16 * T).reshape(ff // 64, T, 4).transpose(1, 0, 2)
    e = np.abs(q[:B] * sc[:B, :, None].astype(np.float64) - y.reshape(B, -1, 32)).max(2)
    good = bool((e <= sc[:B] * 0.501 + 1e-9).all() and not q[B:].any() and not sc[B:].any())
    good &= bool((xq[:, :, :2].reshape(T, -1) == sc).all() and (xq[:, :, 2:].reshape(T, -1) == sc * q.sum(2).astype(np.float32)).all())
    print("%s %s gate|up with gelu: int8 rows, scales, XS" % ("PASS" if good else "FAIL", name))
    return good


def main():
    ok = SM120 or static() & reuse()
    ref = kernels('%macro S_PAD_256 0\nalign 256\n%endmacro\n%include "kernels_kq_imma_sm86.inc"\n')
    new = kernels((xemu.sm120() + "%define KH_HALVES\n" if SM120 else "") + '%include "kq128.inc"\n')
    ok &= SM120 or tail(ref)
    try:
        if not SM120 and "q80" in os.environ.get("KQ128_TYPES", "q80"):
            ok &= q80(new, np.random.default_rng(8))
        if not SM120 and "q6r" in os.environ.get("KQ128_TYPES", "q6r"):
            ok &= q6r(new)
        if SM120 and "half" in os.environ.get("KQ128_TYPES", "half"):
            ok &= half(new)
        for wt in os.environ.get("KQ128_TYPES", "q80 q4k q4kg q5kg q6k q6kg").replace("q80", "").replace("q6r", "").replace("half", "").split():
            if wt == "q5kg":
                for M, K, B, n in ((256, 512, 100, 0), (128, 2560, 200, 0), (256, 512, 300, 5), (128, 512, 128, 3), (128, 512, 128, 8), (512, 256, 20, 3), (640, 256, 20, 2), (640, 512, 20, 3)):
                    ok &= report("q5kg M=%d K=%d B=%d, %s" % (M, K, B, "%d ranges" % n if n else "whole tiles"), *q5(new, M, K, B, n), exact=False)
                continue
            # whole tiles, against the 64 x 128 kernel
            for M, K, B in [(256, 512, 100), (128, 768, 200)] + [(128, 4096, 257)] * (wt[:3] == "q4k") + [(256, 2560, 60), (128, 256, 3), (128, 768, 3), (128, 1024, 3), (128, 1280, 3)] * (wt == "q6kg"):
                mem = xemu.Memory()
                a = setup(mem, wt, M, K, B, np.random.default_rng(3))
                want = mem.get(gemm64(ref, mem, wt, M, K, B, *a[:5]), np.float32, B * M)
                got = gemm128(new, mem, wt, M, K, B, *a[:5], 0, "fwd")
                ok &= report("%s M=%d K=%d B=%d whole tiles" % (wt, M, K, B), got, want)
            # stream-K and the fixup
            M, K, B, n = 256, 512, 300, 5
            mem = xemu.Memory()
            a = setup(mem, wt, M, K, B, np.random.default_rng(4))
            whole = gemm128(new, mem, wt, M, K, B, *a[:5], 0, "fwd")
            f = gemm128(new, mem, wt, M, K, B, *a[:5], n, "fwd")
            r = gemm128(new, mem, wt, M, K, B, *a[:5], n, "rev")
            if wt in ("q4k", "q6k"):                                # (q_kh_sk)
                ok &= report("%s stream-K: k_kq_fixup_128w's sums" % wt, gemm128(new, mem, wt, M, K, B, *a[:5], n, "fwd", "k_kq_fixup_128w"), f)
            ok &= report("%s M=%d K=%d B=%d stream-K %d CTAs" % (wt, M, K, B, n), f, whole, exact=False)
            ok &= report("%s stream-K: CTA order" % wt, r, f)
            # ranges of one, two and three steps (the loop ends in either half)
            for n, K in ((3, 512), (4, 512)) if wt == "q6kg" else ((3, 512), (4, 512), (8, 512), (5, 512), (7, 512), (3, 1280), (7, 1280), (10, 512)):     # (the GGUF's Q6_K: two steps or more)
                M, B = 128, 128
                mem = xemu.Memory()
                a = setup(mem, wt, M, K, B, np.random.default_rng(6))
                whole = gemm128(new, mem, wt, M, K, B, *a[:5], 0, "fwd")
                ok &= report("%s K=%d one tile in %d ranges" % (wt, K, n), gemm128(new, mem, wt, M, K, B, *a[:5], n, "fwd"),
                             whole, exact=False)
            if wt == "q6kg":                                        # (it has no gate|up)
                for M, K, B, n in ((128, 1280, 20, 4), (512, 512, 20, 3), (640, 512, 20, 2), (640, 512, 20, 3), (640, 256, 20, 3)):
                    mem = xemu.Memory()
                    a = setup(mem, wt, M, K, B, np.random.default_rng(8))
                    whole = gemm128(new, mem, wt, M, K, B, *a[:5], 0, "fwd")
                    ok &= report("%s M=%d K=%d in %d ranges" % (wt, M, K, n), gemm128(new, mem, wt, M, K, B, *a[:5], n, "fwd"), whole, exact=False)
                continue
            # a range that has the end of one tile and all of the next
            for M, K, B, n in ((512, 512, 20, 3), (640, 512, 20, 2), (640, 512, 20, 3)):
                mem = xemu.Memory()
                a = setup(mem, wt, M, K, B, np.random.default_rng(8))
                whole = gemm128(new, mem, wt, M, K, B, *a[:5], 0, "fwd")
                ok &= report("%s M=%d K=%d B=%d stream-K %d CTAs" % (wt, M, K, B, n), gemm128(new, mem, wt, M, K, B, *a[:5], n, "fwd"), whole, exact=False)
            # gate|up with SwiGLU
            ff, K, B = 128, 512, 100
            mem = xemu.Memory()
            Wv, stride, Xq, XS, st, T = setup(mem, wt, 2 * ff, K, B, np.random.default_rng(5))
            Y = gemm64(ref, mem, wt, 2 * ff, K, B, Wv, stride, Xq, XS, st)
            q8, sc, xs = mem.zeros(T * ff), mem.zeros(T * ff // 8), mem.zeros(ff // 64 * T * 16)
            p = xemu.Params().q(0x160, q8).q(0x168, sc).q(0x170, Y).q(0x178, st).d(0x180, ff).q(0x188, xs)
            ref.launch("k_swiglu_quant_q8_xs_batch", (T, 1, 1), 256, p.bytes(), mem, audit=False)
            q8b, scb, xsb = mem.zeros(T * ff), mem.zeros(T * ff // 8), mem.zeros(ff // 64 * T * 16)
            p = (xemu.Params().q(0x160, q8b).q(0x168, pick(Wv, 1)).q(0x170, Xq).q(0x178, scb).q(0x180, st).d(0x188, ff)
                 .d(0x18c, K).d(0x190, pick(stride, 1)).q(0x198, XS).d(0x1a0, 0).d(0x1a4, ff // 64).d(0x1b0, 64)
                 .d(0x1b4, ff - 64).q(0x1b8, xsb))
            new.launch(KERNELS[wt][2], (T // 128, ff // 64, 1), 256, p.bytes(), mem, shmem=KERNELS[wt][3])
            ok &= report("%s gate|up SwiGLU: int8 rows" % wt, mem.read(q8b, T * ff), mem.read(q8, T * ff))
            ok &= report("%s gate|up SwiGLU: scales" % wt, mem.read(scb, T * ff // 8), mem.read(sc, T * ff // 8))
            ok &= report("%s gate|up SwiGLU: XS" % wt, mem.read(xsb, ff // 4 * T), mem.read(xs, ff // 4 * T))
            if wt.endswith("g"):
                continue
            # ... with gelu: its rows near binary64's, the sums the rows' own
            new.launch(KERNELS[wt][2].replace("glu", "gelu"), (T // 128, ff // 64, 1), 256, p.bytes(), mem, shmem=KERNELS[wt][3])
            ok &= gelu_rows(wt, mem, q8b, scb, xsb, T, B, ff, mem.get(Y, np.float32, 2 * B * ff).reshape(B, 2 * ff).astype(np.float64))
        ok &= SM120 or vec(np.random.default_rng(9))
    except xemu.Hazard as e:
        print("HAZARD", e)
        ok = False
    for kk, v in sorted(xemu.HAZARDS.items()):
        print("HAZARD", v)
        ok = False
    print("test_kq128:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
