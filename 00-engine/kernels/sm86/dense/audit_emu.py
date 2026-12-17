#!/usr/bin/env python3
"""Run the dense prompt kernels on the SM86 emulator (tools/sass-toolchain/
sm86_emu.py): the scoreboard / latency audit over every instruction they
execute, and the same output bytes whatever order their CTAs run in.

    python3 -B audit_emu.py build/kernels_sm86.o [--strict-mem] [--int-lat N]

Kernels and shapes: the Q4_K and Q6_K IMMA prompt GEMMs (64x128 tiles, with
and without stream-K and its fixup), RMSNorm + Q8 quantization and the
block sums, Q/K norm + RoPE + the FP16 KV store, causal attention (the FP32
kernel up to 32 rows, HMMA above), SwiGLU + quantization; several chunk sizes
and a nonzero start position. Each runs with its CTAs in launch order and in
reverse.

A memory op's source registers may be overwritten 20 cycles after the op
without a wait on its scoreboard (these kernels' convention); --strict-mem
requires the wait. --int-lat N gives every integer-pipe result N cycles.
Every hazard and advisory is listed once per site. Exit status 1 if the CTA
order changes a result or a kernel has more hazard sites than KNOWN lists
(with --strict-mem or --int-lat: any hazard).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools", "sass-toolchain"))
import sm86_emu as emu  # noqa: E402


def bpad(B):
    return (B + 127) // 128 * 128 if B > 64 else (64 if B > 32 else (B + 15) // 16 * 16)


def reverse(order, gx, gy):
    if order != "rev":
        return None
    return list(reversed([(x, y, 0) for y in range(gy) for x in range(gx)]))


def gemm(k, wt, M, K, B, n_ctas, order, rng):
    """k_gemm_kq{4,6}_imma_64x128 (+ k_kq_fixup with stream-K): -> output bytes"""
    mem = emu.Memory()
    stride = K // 256 * (176 if wt == "q4k" else 224)
    W = mem.put(rng.integers(0, 256, M * stride).astype(np.uint8))
    T = (B + 127) // 128 * 128
    Xq = mem.put(rng.integers(-127, 128, T * K).astype(np.int8))
    XS = mem.put((rng.random(K // 64 * T * 4) * 0.01).astype(np.float32))
    FX = mem.zeros(max(n_ctas, 1) * 128 * 64 * 4)
    Y = mem.zeros(B * M * 4)
    st = np.zeros(16, np.uint32)
    st[4], st[6] = B, bpad(B)
    ST = mem.put(st)
    p = (emu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, 0).q(0x180, ST).d(0x188, M).d(0x18c, K)
         .d(0x190, stride).d(0x194, 0).q(0x198, XS).d(0x1a0, n_ctas).d(0x1a4, M // 64).q(0x1a8, FX))
    grid = (n_ctas, 1, 1) if n_ctas else ((B + 127) // 128, M // 64, 1)
    k.launch("k_gemm_kq4_imma_64x128" if wt == "q4k" else "k_gemm_kq6_imma_64x128", grid, 256, p.bytes(), mem,
             shmem=0x7C00, ctas=reverse(order, grid[0], grid[1]))
    if n_ctas:
        q = (emu.Params().q(0x160, Y).q(0x168, FX).q(0x170, ST).d(0x178, M).d(0x17c, K // 64)
             .d(0x180, M // 64).d(0x184, n_ctas))
        k.launch("k_kq_fixup", (n_ctas, 1, 1), 256, q.bytes(), mem, shmem=0x400, ctas=reverse(order, n_ctas, 1))
    return {"gemm": mem.read(Y, B * M * 4)}


def chunk(k, B, start, order, rng):
    """One layer's other prompt kernels on small shapes: -> {name: output bytes}"""
    mem = emu.Memory()
    dim, nh, nkv, hd, ff, maxseq = 256, 4, 2, 128, 512, 1024
    qkvd = (nh + 2 * nkv) * hd
    Bp = bpad(B)
    st = np.zeros(16, np.uint32)
    st[1], st[4], st[5], st[6] = start, B, start, Bp
    ST = mem.put(st)
    X = mem.put(rng.standard_normal((Bp, dim)).astype(np.float32))
    G = mem.put((rng.random(dim) + 0.5).astype(np.float32))
    wide = max(dim, ff, nh * hd)
    Q8, SC, SS = mem.zeros(Bp * wide), mem.zeros(Bp * wide // 32 * 4), mem.zeros(Bp * wide // 4)
    out = {}
    p = (emu.Params().q(0x160, Q8).q(0x168, SC).q(0x170, X).q(0x178, G).q(0x180, ST).d(0x188, dim)
         .f(0x18c, 1e-6).f(0x190, 1.0 / dim))
    k.launch("k_rmsnorm_quant_q8_batch", (Bp, 1, 1), 256, p.bytes(), mem, ctas=reverse(order, Bp, 1))
    p = emu.Params().q(0x160, SS).q(0x168, Q8).q(0x170, SC).d(0x178, dim // 32).q(0x180, ST)
    k.launch("k_q8_sums_batch", (Bp, 1, 1), 256, p.bytes(), mem, ctas=reverse(order, Bp, 1))
    out["rmsnorm_quant + q8_sums"] = mem.read(Q8, Bp * dim) + mem.read(SC, Bp * dim // 8) + mem.read(SS, Bp * dim // 4)
    QKV = mem.put(rng.standard_normal((Bp, qkvd)).astype(np.float32))
    QN = mem.put((rng.random(hd) + 0.5).astype(np.float32))
    KN = mem.put((rng.random(hd) + 0.5).astype(np.float32))
    KC, VC = mem.zeros(nkv * maxseq * hd * 2), mem.zeros(nkv * maxseq * hd * 2)
    ang = np.arange(maxseq)[:, None] * (10000.0 ** (-np.arange(hd // 2) / (hd // 2)))[None, :]
    COS, SIN = mem.put(np.cos(ang).astype(np.float32)), mem.put(np.sin(ang).astype(np.float32))
    p = (emu.Params().q(0x160, QKV).q(0x168, QN).q(0x170, KN).q(0x178, KC).q(0x180, VC).q(0x188, COS)
         .q(0x190, SIN).q(0x198, ST).d(0x1a0, qkvd).d(0x1a4, nh).d(0x1a8, nkv).d(0x1ac, maxseq * hd * 2)
         .f(0x1b0, 1e-6).f(0x1b4, 1.0 / hd).d(0x1b8, 1))
    k.launch("k_qk_norm_rope_kv_batch_f16", (nh + nkv, B, 1), 32, p.bytes(), mem, ctas=reverse(order, nh + nkv, B))
    out["qk_norm_rope_kv"] = mem.read(QKV, Bp * qkvd * 4) + mem.read(KC, nkv * maxseq * hd * 2) + \
        mem.read(VC, nkv * maxseq * hd * 2)
    pair = 2
    p = (emu.Params().q(0x160, Q8).q(0x168, SC).q(0x170, QKV).q(0x178, KC).q(0x180, VC).q(0x188, ST)
         .d(0x190, qkvd).d(0x194, nh * hd).d(0x198, maxseq * hd * 2).d(0x19c, (65536 + 1) // 2)
         .f(0x1a0, hd ** -0.5).d(0x1a4, pair))
    if B > 32:
        name, grid, block = "k_causal_gqa_hmma_batch_f16", (nh // pair, (B + 15) // 16), 64
    else:
        name, grid, block = "k_causal_gqa_batch_f16", (nh // pair, (B + 3) // 4), 256
    k.launch(name, grid, block, p.bytes(), mem, shmem=0x4000, ctas=reverse(order, *grid))
    out[name[2:]] = mem.read(Q8, B * nh * hd) + mem.read(SC, B * nh * hd // 8)
    GU = mem.put(rng.standard_normal((Bp, 2 * ff)).astype(np.float32))
    p = emu.Params().q(0x160, Q8).q(0x168, SC).q(0x170, GU).q(0x178, ST).d(0x180, ff)
    k.launch("k_swiglu_quant_q8_batch", (Bp, 1, 1), 256, p.bytes(), mem, ctas=reverse(order, Bp, 1))
    out["swiglu_quant"] = mem.read(Q8, B * ff) + mem.read(SC, B * ff // 8)
    return out


CASES = [("chunk B=%d start=%d" % (B, s), lambda k, o, B=B, s=s: chunk(k, B, s, o, np.random.default_rng(9)))
         for B, s in [(19, 0), (48, 0), (40, 100)]]
CASES += [("%s M=%d K=%d B=%d stream-K CTAs=%d" % (wt, M, K, B, n),
           lambda k, o, wt=wt, M=M, K=K, B=B, n=n: gemm(k, wt, M, K, B, n, o, np.random.default_rng(5)))
          for wt in ("q4k", "q6k") for M, K, B, n in [(128, 512, 100, 0), (128, 512, 100, 3), (192, 768, 200, 5)]]


# Hazard sites the audit finds in these kernels today (default settings),
# per kernel: a kernel with more fails the audit, one with fewer is reported
# so its entry can come down.
KNOWN = {
    # kernels_prefill_sm86.asm: S_MUFU at hmma_softmax waits on SB4, which the
    # S_MUFU before it sets with stall 1 (#500)
    "k_causal_gqa_hmma_batch_f16": 1,
    # MOV from c[0x0] read 5 cycles later (needs 6): R13 by the batch_B LDG
    "k_q8_sums_batch": 1,                   # q4k/kernels_kq_imma_sm86.inc
    "k_rmsnorm_quant_q8_batch": 1,          # kernels_prefill_sm86.asm
    "k_swiglu_quant_q8_batch": 1,           # kernels_prefill_sm86.asm (R11)
    # kernels_prefill_sm86.asm: the norm weight pointer (R12 at 5 cycles, R13
    # at 4 after its @P0 MOV from c[0x0]); kv_head_stride (R12 at 5) in .qkr_kv
    "k_qk_norm_rope_kv_batch_f16": 2,
}


def kernel_of(line):
    return line.split("+", 1)[0].split(".", 1)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("object")
    ap.add_argument("--strict-mem", action="store_true", help="no 20-cycle window for memory-op sources")
    ap.add_argument("--int-lat", type=int, help="latency of every integer-pipe result")
    a = ap.parse_args()
    emu.MEM_READ_WINDOW = None if a.strict_mem else 20
    emu.INT_LAT = a.int_lat
    k = emu.Kernels.from_object(a.object, emu.DENSE_MACRO_FILES, collect=True)
    ok = True
    for name, run in CASES:
        res = [run(k, order) for order in ("fwd", "rev")]
        for part in res[0]:
            same = res[0][part] == res[1][part]
            print("%s %s, %s: CTA order %s" % ("PASS" if same else "FAIL", name, part,
                                               "does not change the output" if same else "CHANGES THE OUTPUT"))
            ok &= same
    for line in sorted(k.advisories.values()):
        print("advisory", line)
    sites = {}
    for (pc, _), line in sorted(k.hazards.items()):
        print("HAZARD", line)
        sites.setdefault(kernel_of(line), set()).add(pc)
    print("%d hazard sites, %d advisory sites (memory-op source window: %s, integer latency: %s)"
          % (sum(map(len, sites.values())), len({pc for pc, _ in k.advisories}),
             "none" if a.strict_mem else "20 cycles", a.int_lat or "per op"))
    if a.strict_mem or a.int_lat:
        return 0 if ok and not sites else 1
    for name in sorted(set(sites) | set(KNOWN)):
        n, known = len(sites.get(name, ())), KNOWN.get(name, 0)
        if n > known:
            print("FAIL %s: %d hazard sites, %d known" % (name, n, known))
            ok = False
        elif n < known:
            print("note %s: %d hazard sites, %d known: lower its KNOWN entry" % (name, n, known))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
