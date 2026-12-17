#!/usr/bin/env python3
"""audit_dense.py -- upstream's dense prompt kernels (the sm86 pack's fast rows
for Qwen3 chunks) on the emulator: the scoreboard / latency audit over every
instruction they run, and the same results whatever order the CTAs run in.

  audit_dense.py OBJ   (OBJ: build/gpu/ops-src/00-engine/kernels/sm86/dense/build/kernels_sm86.o,
                        made by scripts/gpu/ops.sh)"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
# upstream's kernels let a memory op's sources be overwritten 20 cycles after
# it without a scoreboard; audited with that window (the exact rows: none)
os.environ.setdefault("XEMU_MEM_WINDOW", "20")
import elfimg  # noqa: E402
import xemu  # noqa: E402

D = os.path.join(ROOT, "00-engine", "kernels", "sm86", "dense")
MACROS = [os.path.join(D, "sass_sm86.inc"), os.path.join(D, "q4k", "sass_q4k_ext.inc"),
          os.path.join(D, "q4k", "kernels_kq_imma_sm86.inc"), os.path.join(D, "kernels_prefill_sm86.asm"),
          os.path.join(D, "kernels_sm86.asm"), os.path.join(ROOT, "00-engine", "kernels", "sm86", "qwen35-moe", "sass_qwen35_ext.inc")]


def state_block(mem, B):
    st = np.zeros(16, np.uint32)
    st[4] = B
    st[6] = (B + 127) // 128 * 128 if B > 64 else (64 if B > 32 else (B + 15) // 16 * 16)
    return mem.put(st)


def gemm(k, wt, M, K, B, n_ctas, order, rng):
    mem = xemu.Memory()
    nb = K // 256
    stride = nb * (176 if wt == "q4k" else 224)
    W = mem.put(rng.integers(0, 256, M * stride).astype(np.uint8))
    T = (B + 127) // 128 * 128
    Xq = mem.put(rng.integers(-127, 128, T * K).astype(np.int8))
    XS = mem.put((rng.random(K // 64 * T * 4) * 0.01).astype(np.float32))
    FX = mem.zeros(max(n_ctas, 1) * 128 * 64 * 4)
    Y = mem.zeros(B * M * 4)
    st = state_block(mem, B)
    p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, 0).q(0x180, st).d(0x188, M).d(0x18c, K)
         .d(0x190, stride).d(0x194, 0).q(0x198, XS).d(0x1a0, n_ctas).d(0x1a4, M // 64).q(0x1a8, FX))
    name = "k_gemm_kq4_imma_64x128" if wt == "q4k" else "k_gemm_kq6_imma_64x128"
    if n_ctas:
        grid = (n_ctas, 1, 1)
    else:
        grid = ((B + 127) // 128, M // 64, 1)
    ctas = None
    if order == "rev":
        ctas = list(reversed([(x, y, 0) for y in range(grid[1]) for x in range(grid[0])]))
    k.launch(name, grid, 256, p.bytes(), mem, shmem=0x7C00, ctas=ctas)
    if n_ctas:
        q = (xemu.Params().q(0x160, Y).q(0x168, FX).q(0x170, st).d(0x178, M).d(0x17c, K // 64)
             .d(0x180, M // 64).d(0x184, n_ctas))
        fctas = None if order != "rev" else list(reversed([(x, 0, 0) for x in range(n_ctas)]))
        k.launch("k_kq_fixup", (n_ctas, 1, 1), 256, q.bytes(), mem, shmem=0x400, ctas=fctas)
    return mem.get(Y, np.float32, B * M)


def bpad(B):
    return (B + 127) // 128 * 128 if B > 64 else (64 if B > 32 else (B + 15) // 16 * 16)


def chunk_kernels(k, B, order, rng, start=0):
    """One layer's non-GEMM prompt kernels of the dense family on small shapes:
    -> every output buffer's bytes"""
    mem = xemu.Memory()
    dim, nh, nkv, hd, ff, maxseq = 256, 4, 2, 128, 512, 1024
    qkvd = (nh + 2 * nkv) * hd
    Bp = bpad(B)
    st = np.zeros(16, np.uint32)
    st[1], st[4], st[5], st[6] = start, B, start, Bp
    ST = mem.put(st)
    X = mem.put(rng.standard_normal((Bp, dim)).astype(np.float32))
    G = mem.put((rng.random(dim) + 0.5).astype(np.float32))
    Q8 = mem.zeros(Bp * max(dim, ff, nh * hd))
    SC = mem.zeros(Bp * max(dim, ff, nh * hd) // 32 * 4)
    SS = mem.zeros(Bp * max(dim, ff, nh * hd) // 4)
    rev = lambda gx, gy: list(reversed([(x, y, 0) for y in range(gy) for x in range(gx)])) if order == "rev" else None
    outs = {}
    p = (xemu.Params().q(0x160, Q8).q(0x168, SC).q(0x170, X).q(0x178, G).q(0x180, ST).d(0x188, dim)
         .f(0x18c, 1e-6).f(0x190, 1.0 / dim))
    k.launch("k_rmsnorm_quant_q8_batch", (Bp, 1, 1), 256, p.bytes(), mem, ctas=rev(Bp, 1))
    p = xemu.Params().q(0x160, SS).q(0x168, Q8).q(0x170, SC).d(0x178, dim // 32).q(0x180, ST)
    k.launch("k_q8_sums_batch", (Bp, 1, 1), 256, p.bytes(), mem, ctas=rev(Bp, 1))
    outs["norm_q8"] = mem.read(Q8, Bp * dim) + mem.read(SC, Bp * dim // 8) + mem.read(SS, Bp * dim // 4)
    # q/k norm, RoPE, KV store (FP16 cache)
    QKV = mem.put(rng.standard_normal((Bp, qkvd)).astype(np.float32))
    QN = mem.put((rng.random(hd) + 0.5).astype(np.float32))
    KN = mem.put((rng.random(hd) + 0.5).astype(np.float32))
    KC = mem.zeros(nkv * maxseq * hd * 2)
    VC = mem.zeros(nkv * maxseq * hd * 2)
    ang = np.arange(maxseq)[:, None] * (10000.0 ** (-np.arange(hd // 2) / (hd // 2)))[None, :]
    COS = mem.put(np.cos(ang).astype(np.float32))
    SIN = mem.put(np.sin(ang).astype(np.float32))
    p = (xemu.Params().q(0x160, QKV).q(0x168, QN).q(0x170, KN).q(0x178, KC).q(0x180, VC).q(0x188, COS).q(0x190, SIN)
         .q(0x198, ST).d(0x1a0, qkvd).d(0x1a4, nh).d(0x1a8, nkv).d(0x1ac, maxseq * hd * 2).f(0x1b0, 1e-6)
         .f(0x1b4, 1.0 / hd).d(0x1b8, 1))
    k.launch("k_qk_norm_rope_kv_batch_f16", (nh + nkv, B, 1), 32, p.bytes(), mem, ctas=rev(nh + nkv, B))
    outs["rope"] = mem.read(QKV, Bp * qkvd * 4) + mem.read(KC, nkv * maxseq * hd * 2) + mem.read(VC, nkv * maxseq * hd * 2)
    # attention into Q8 (the wo GEMM's input): the FP32 kernel up to 32 rows, HMMA above
    pair = 2
    p = (xemu.Params().q(0x160, Q8).q(0x168, SC).q(0x170, QKV).q(0x178, KC).q(0x180, VC).q(0x188, ST).d(0x190, qkvd)
         .d(0x194, nh * hd).d(0x198, maxseq * hd * 2).d(0x19c, (65536 + 1) // 2).f(0x1a0, hd ** -0.5).d(0x1a4, pair))
    if B > 32:
        k.launch("k_causal_gqa_hmma_batch_f16", (nh // pair, (B + 15) // 16, 1), 64, p.bytes(), mem, shmem=0x4000,
                 ctas=rev(nh // pair, (B + 15) // 16))
    else:
        k.launch("k_causal_gqa_batch_f16", (nh // pair, (B + 3) // 4, 1), 256, p.bytes(), mem, shmem=0x4000,
                 ctas=rev(nh // pair, (B + 3) // 4))
    outs["attn"] = mem.read(Q8, B * nh * hd) + mem.read(SC, B * nh * hd // 8)
    # SwiGLU of gate|up rows into Q8
    GU = mem.put(rng.standard_normal((Bp, 2 * ff)).astype(np.float32))
    p = xemu.Params().q(0x160, Q8).q(0x168, SC).q(0x170, GU).q(0x178, ST).d(0x180, ff)
    k.launch("k_swiglu_quant_q8_batch", (Bp, 1, 1), 256, p.bytes(), mem, ctas=rev(Bp, 1))
    outs["swiglu"] = mem.read(Q8, B * ff) + mem.read(SC, B * ff // 8)
    return outs


def main():
    obj = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "gpu", "ops-src", "00-engine", "kernels",
                                                              "sm86", "dense", "build", "kernels_sm86.o")
    code, syms = elfimg.load(obj)
    k = xemu.Kernels(code, syms, MACROS)
    ok = True
    for B, start in [(19, 0), (48, 0), (40, 100)]:
        res = []
        for order in ("fwd", "rev"):
            try:
                res.append(chunk_kernels(k, B, order, np.random.default_rng(9), start))
            except xemu.Hazard as e:
                print("HAZARD chunk B=%d: %s" % (B, e))
                ok = False
                break
        if len(res) == 2:
            for name in res[0]:
                same = res[0][name] == res[1][name]
                print("%s %s B=%d start=%d: CTA order %s" % ("PASS" if same else "FAIL", name, B, start,
                                                            "does not matter" if same else "CHANGES THE RESULT"))
                ok &= same
    if os.environ.get("AUDIT_CHUNK_ONLY"):
        for kk, v in sorted(xemu.HAZARDS.items()):
            print(v)
        return 0 if ok else 1
    for wt in ("q4k", "q6k"):
        for M, K, B, n in [(128, 512, 100, 0), (128, 512, 100, 3), (192, 768, 200, 5)]:
            res = []
            for order in ("fwd", "rev"):
                rng = np.random.default_rng(5)
                try:
                    res.append(gemm(k, wt, M, K, B, n, order, rng))
                except xemu.Hazard as e:
                    print("HAZARD %s M=%d K=%d B=%d ctas=%d: %s" % (wt, M, K, B, n, e))
                    ok = False
                    break
            if len(res) == 2:
                same = (res[0].view(np.uint32) == res[1].view(np.uint32)).all()
                print("%s %s M=%d K=%d B=%d ctas=%d: audit clean, CTA order %s" % ("PASS" if same else "FAIL", wt, M, K, B, n,
                                                                                    "does not matter" if same else "CHANGES THE RESULT"))
                ok &= bool(same)
    for kk, v in sorted(xemu.HAZARDS.items()):
        print(v)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
