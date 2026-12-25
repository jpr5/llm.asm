#!/usr/bin/env python3
"""test_q5conv.py -- the host's conversions of Q5_0, Q5_1, Q6_K, Q5_K and BF16 rows to Q8_0 rows, and of Q5_1 rows to fast mode's order, as a GPU's weights load
(gpu/bm/kernels/sm86/q5_conv.inc) against the loaders' reference (scripts/gguf_to_asmbin.py), byte for byte: random
blocks, scales down to fp16's subnormals and to 0, whole ranges of d and m. x86-64; needs nasm, cc, python3 with numpy."""
import ctypes
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import gguf_to_asmbin as g2a  # noqa: E402

SRC = """bits 64
default rel
section .text
%include "q5_conv.inc"
; (dst, src, cols, function, rows, source bytes a row, device bytes a row)
global rows
rows:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov rbp,rsi
    mov r12,rdx
    mov r13,rcx
    mov r14,r8
    mov r15,r9
.l: mov rdi,rbx
    mov rsi,rbp
    mov rdx,r12
    lea rax,[rel fns]
    movsxd rcx,dword [rax+r13*4]
    add rax,rcx
    call rax
    add rbp,r15
    add rbx,[rsp+56]
    dec r14
    jnz .l
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
fns: dd cv_q50 - fns, cv_q51 - fns, cv_q6k80 - fns, cv_q5k80 - fns, cv_q51r - fns, cv_bf16q - fns
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def q51r(blk):
    """Q5_1 blocks [rows][blocks][24] in the order of cv_q51r: 48 bytes for two of them"""
    M, n, _ = blk.shape
    b = blk.reshape(M, n // 2, 2, 24)
    lo, bits = np.concatenate([b[..., 8:] & 15, b[..., 8:] >> 4], -1), np.unpackbits(b[..., 4:8], axis=-1, bitorder="little")
    i, w = np.arange(32), np.zeros((M, n // 2, 2), np.uint32)
    for t in range(2):
        for k in i:
            w[..., k >> 4] |= bits[..., t, k].astype(np.uint32) << np.uint32(8 * (k & 3) + ((k >> 2) & 3) + 4 * t)
    dm = b[..., :4].copy()
    dm[..., 3] ^= 0x80
    return np.concatenate([lo[..., 0, :] | lo[..., 1, :] << 4, w.view(np.uint8), dm.reshape(M, n // 2, 8)], -1).reshape(M, n * 24)


def main():
    rng, ok = np.random.default_rng(5), True
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "t.asm"), "w") as f:
            f.write(SRC)
        subprocess.run(["nasm", "-f", "elf64", "-I" + os.path.join(ROOT, "gpu/bm/kernels/sm86/"), "-o", d + "/t.o", d + "/t.asm"], check=True)
        subprocess.run(["cc", "-shared", "-o", d + "/t.so", d + "/t.o"], check=True)
        L = ctypes.CDLL(d + "/t.so")
        L.rows.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_uint64] * 5
        L.rows.restype = None
        for K, M in ((704, 4000), (2112, 1000), (32, 20000), (2880, 300)):
            n = K // 32
            for one, name, size in ((0, "Q5_0", 22), (1, "Q5_1", 24)):
                blk = rng.integers(0, 256, (M, n, size), np.uint8)
                e = rng.integers(-26, 4, (M, n))        # the scales' exponents: some end as 0
                for at in range(2 if one else 1):
                    v = (rng.uniform(1, 2, (M, n)) * np.exp2(e - 4 + 3 * at) * rng.choice([-1, 1], (M, n))).astype("<f2")
                    blk[:, :, 2 * at:2 * at + 2] = v[..., None].view(np.uint8)
                blk[::7, 0, :4 if one else 2] = 0
                src = np.ascontiguousarray(blk).reshape(M, -1)
                out = np.full((M, n * 34 + 16), 0xA5, np.uint8)
                t = time.time()
                L.rows(out.ctypes.data, src.ctypes.data, K, one, M, n * size, n * 34 + 16)
                t = time.time() - t
                want = g2a.f32_q8_rows(g2a.float_rows(blk, g2a.T_Q5_1)) if one else g2a.q5_0_rows(blk)
                good = (out[:, :n * 34] == want).all() and (out[:, n * 34:] == 0xA5).all()
                ok &= bool(good)
                print("%s %s K=%d, %d rows (%.1f ns a weight)" % ("PASS" if good else "FAIL", name, K, M, t * 1e9 / (K * M)))
        for K, M in ((704, 4000), (64, 20000)):
            n = K // 32
            blk = rng.integers(0, 256, (M, n, 24), np.uint8)
            src, out = np.ascontiguousarray(blk).reshape(M, -1), np.full((M, n * 24 + 16), 0xA5, np.uint8)
            t = time.time()
            L.rows(out.ctypes.data, src.ctypes.data, K, 4, M, n * 24, n * 24 + 16)
            t = time.time() - t
            good = (out[:, :n * 24] == q51r(blk)).all() and (out[:, n * 24:] == 0xA5).all()
            ok &= bool(good)
            print("%s Q5_1, fast mode's rows K=%d, %d rows (%.1f ns a weight)" % ("PASS" if good else "FAIL", K, M, t * 1e9 / (K * M)))
        for K, M in ((256, 6000), (2816, 700)):
            n = K // 256
            for fn, name, size in ((2, "Q6_K", 210), (3, "Q5_K", 176)):
                blk = rng.integers(0, 256, (M, n, size), np.uint8)
                e = rng.integers(-26, 0, (M, n))
                for at in ((208,) if fn == 2 else (0, 2)):
                    v = (rng.uniform(1, 2, (M, n)) * np.exp2(e + (2 if at == 2 else -3))).astype("<f2")
                    blk[:, :, at:at + 2] = v[..., None].view(np.uint8)
                if fn == 2:
                    blk[::5, 0, 192:200] = 0            # scales of 0: weights of 0
                    blk[1::5, 0, 192:208] = 0x80        # -128
                src = np.ascontiguousarray(blk).reshape(M, -1)
                out = np.full((M, K // 32 * 34 + 16), 0xA5, np.uint8)
                t = time.time()
                L.rows(out.ctypes.data, src.ctypes.data, K, fn, M, n * size, K // 32 * 34 + 16)
                t = time.time() - t
                want = g2a.q6k_rows(blk) if fn == 2 else g2a.f32_q8_rows(g2a.float_rows(blk, g2a.T_Q5_K))
                good = (out[:, :K // 32 * 34] == want).all() and (out[:, K // 32 * 34:] == 0xA5).all()
                ok &= bool(good)
                print("%s %s K=%d, %d rows (%.1f ns a weight)" % ("PASS" if good else "FAIL", name, K, M, t * 1e9 / (K * M)))
        for K, M in ((256, 3000), (1536, 900)):
            n = K // 32
            w = (rng.standard_normal((M, K)) * np.repeat(np.exp2(rng.integers(-34, 8, (M, n)).astype(np.float64)), 32, 1)).astype("<f4")
            w[::9, :32] = 0
            src = np.ascontiguousarray((w.view("<u4") >> 16).astype("<u2"))
            out = np.full((M, n * 34 + 16), 0xA5, np.uint8)
            L.rows(out.ctypes.data, src.ctypes.data, K, 5, M, K * 2, n * 34 + 16)
            want = g2a.f32_q8_rows((src.astype("<u4") << 16).view("<f4").reshape(M, K))
            good = (out[:, :n * 34] == want).all() and (out[:, n * 34:] == 0xA5).all()
            ok &= bool(good)
            print("%s BF16 K=%d, %d rows" % ("PASS" if good else "FAIL", K, M))
    print("q5conv:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
