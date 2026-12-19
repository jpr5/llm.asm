"""xlayout.py -- weight rows in the forms the tests need: random GGUF blocks,
the contract reference's row formats (exact_ref.h REF_*), and the sm86 pack's
device layouts (gpu/bm/kernels/sm86/ops_pack.asm cv_q4k / cv_q6k; the exact rows' Q8_0)."""
import numpy as np

REF_Q8_0, REF_Q4_0, REF_Q4_K, REF_Q6_K = 0, 1, 2, 3


def f16_bits(rng, n, extreme=True):
    """fp16 scales: mostly ordinary, with 65504, subnormal, zero and negative ones."""
    v = (rng.random(n) * 0.05 + 0.001).astype(np.float16).view(np.uint16)
    if extreme and n >= 8:
        v[rng.integers(0, n, max(1, n // 16))] = 0x7bff          # 65504
        v[rng.integers(0, n, max(1, n // 16))] = 0x0003          # subnormal
        v[rng.integers(0, n, max(1, n // 32))] = 0x0000
        v[rng.integers(0, n, max(1, n // 16))] |= 0x8000         # negative
    return v


def q4k_gguf(rng, M, K, extreme=True):
    """[M, K/256 * 144] GGUF Q4_K rows."""
    nb = K // 256
    b = rng.integers(0, 256, (M, nb, 144)).astype(np.uint8)
    b[:, :, 0:2] = f16_bits(rng, M * nb, extreme).reshape(M, nb, 1).view(np.uint8).reshape(M, nb, 2)
    b[:, :, 2:4] = f16_bits(rng, M * nb, extreme).reshape(M, nb, 1).view(np.uint8).reshape(M, nb, 2)
    return b.reshape(M, nb * 144)


def q5k_gguf(rng, M, K, extreme=True):
    """[M, K/256 * 176] GGUF Q5_K rows."""
    nb = K // 256
    b = rng.integers(0, 256, (M, nb, 176)).astype(np.uint8)
    b[:, :, 0:2] = f16_bits(rng, M * nb, extreme).reshape(M, nb, 1).view(np.uint8).reshape(M, nb, 2)
    b[:, :, 2:4] = f16_bits(rng, M * nb, extreme).reshape(M, nb, 1).view(np.uint8).reshape(M, nb, 2)
    return b.reshape(M, nb * 176)


def k4_scales(s12):
    s12 = s12.astype(np.uint32)
    sc = np.empty(s12.shape[:-1] + (8,), np.uint32)
    mn = np.empty_like(sc)
    sc[..., :4] = s12[..., 0:4] & 63
    mn[..., :4] = s12[..., 4:8] & 63
    sc[..., 4:] = (s12[..., 8:12] & 15) | ((s12[..., 0:4] >> 6) << 4)
    mn[..., 4:] = (s12[..., 8:12] >> 4) | ((s12[..., 4:8] >> 6) << 4)
    return sc, mn


def q4k_ref_rows(g, K):
    """GGUF Q4_K rows -> exact_ref's REF_Q4_K rows (codes, then 16-byte headers)."""
    M, nb = g.shape[0], K // 256
    b = g.reshape(M, nb, 144)
    sc, mn = k4_scales(b[:, :, 4:16])
    h = np.zeros((M, nb, 16), np.uint8)
    h[:, :, 0:4] = b[:, :, 0:4]
    h[:, :, 4:12] = ((sc & 15) | ((mn & 15) << 4)).astype(np.uint8)
    sh = np.arange(8, dtype=np.uint32) * 2
    hb = (((sc >> 4) << sh) | ((mn >> 4) << (sh + 16))).sum(axis=-1).astype("<u4")
    h[:, :, 12:16] = hb[..., None].view(np.uint8).reshape(M, nb, 4)
    return np.concatenate([b[:, :, 16:].reshape(M, nb * 128), h.reshape(M, nb * 16)], axis=1)


def q4k_dev_rows(g, K):
    """GGUF Q4_K rows -> the pack's device rows (cv_q4k): nibbles | groups | headers,
    stride K/256 * 176."""
    M, nb = g.shape[0], K // 256
    b = g.reshape(M, nb, 144)
    sc, mn = k4_scales(b[:, :, 4:16])
    grp = np.zeros((M, nb, 4, 8), np.uint8)
    grp[:, :, :, 0:4] = b[:, :, None, 0:4]
    grp[:, :, :, 4] = sc[:, :, 0::2]
    grp[:, :, :, 5] = sc[:, :, 1::2]
    grp[:, :, :, 6] = mn[:, :, 0::2]
    grp[:, :, :, 7] = mn[:, :, 1::2]
    return np.concatenate([b[:, :, 16:].reshape(M, nb * 128), grp.reshape(M, nb * 32), b[:, :, 0:16].reshape(M, nb * 16)], axis=1)


def q6k_gguf(rng, M, K):
    nb = K // 256
    b = rng.integers(0, 256, (M, nb, 210)).astype(np.uint8)
    sc = b[:, :, 192:208].view(np.int8)
    sc[:, :, 0] = -128
    sc[:, :, 1] = 127
    b[:, :, 208:210] = f16_bits(rng, M * nb).reshape(M, nb, 1).view(np.uint8).reshape(M, nb, 2)
    return b.reshape(M, nb * 210)


def q6k_dev_rows(g, K):
    """GGUF Q6_K rows -> the pack's device rows (cv_q6k): ql|qh | scales | d, padded to 32."""
    M, nb = g.shape[0], K // 256
    b = g.reshape(M, nb, 210)
    row = np.concatenate([b[:, :, 0:192].reshape(M, nb * 192), b[:, :, 192:208].reshape(M, nb * 16),
                          b[:, :, 208:210].reshape(M, nb * 2)], axis=1)
    pad = (-row.shape[1]) % 32
    return np.concatenate([row, np.zeros((M, pad), np.uint8)], axis=1)


def q8_rows(rng, M, K):
    """REF_Q8_0 rows (also the exact rows' device form): K int8 (-128 included), K/32 fp16."""
    c = rng.integers(-128, 128, (M, K)).astype(np.int8).view(np.uint8)
    s = f16_bits(rng, M * K // 32).reshape(M, K // 32).view(np.uint8).reshape(M, K // 16)
    return np.concatenate([c, s], axis=1)
