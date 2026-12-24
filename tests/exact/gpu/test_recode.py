#!/usr/bin/env python3
"""test_recode.py -- GGUF types that the op runtime rewrites as Q6_K blocks while it uploads them (gpu/bm/runtime/ops/
recode.inc): random Q3_K and IQ3_S blocks through its converters, and every weight of the result equal to the weight that the
CPU engines' reference decoder (scripts/gguf_to_asmbin.py) reads from the block.  Needs nasm, ld, python3 with numpy."""
import ctypes
import os
import subprocess
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import gguf_to_asmbin as G  # noqa: E402

OPS = os.path.join(ROOT, "gpu", "bm", "runtime", "ops")
SRC = """bits 64
default rel
%include "ops.inc"
section .text
%include "recode.inc"
global t_recode:function
t_recode:                               ; (type, device row, file row, columns) -> 1: rewritten, 0: not one of these
    push rbx
    mov rbx,rcx
    push rsi
    push rdx
    call recode_of
    pop rsi
    pop rdi
    mov rdx,rbx
    pop rbx
    test rax,rax
    jz .r
    sub rsp,8
    call [rax+PL_CONVERT]
    add rsp,8
    mov eax,1
.r: ret
"""


def main():
    with tempfile.TemporaryDirectory() as d:
        asm, obj, so = (os.path.join(d, "t." + x) for x in ("asm", "o", "so"))
        open(asm, "w").write(SRC)
        subprocess.run(["nasm", "-Werror", "-f", "elf64", "-I" + OPS + "/", "-o", obj, asm], check=True)
        subprocess.run(["ld", "-shared", "-z", "noexecstack", "-o", so, obj], check=True, capture_output=True)
        f = ctypes.CDLL(so).t_recode
        f.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        r, ok = np.random.default_rng(3), True
        for t, name, at in ((G.T_Q3_K, "Q3_K", 108), (G.T_IQ3_S, "IQ3_S", 0)):
            n, blocks = 200, 5
            b = r.integers(0, 256, (n, blocks, 110), dtype=np.uint8)
            b[:, :, at:at + 2] = r.uniform(-0.01, 0.01, (n, blocks)).astype("<f2").view(np.uint8).reshape(n, blocks, 2)
            out = np.full((n, blocks * 210 + 16), 0xA5, np.uint8)
            for i in range(n):
                row = b[i].copy()
                ok &= f(t, out[i].ctypes.data, row.ctypes.data, 256 * blocks) == 1
            ok &= bool((out[:, blocks * 210:] == 0xA5).all())
            six = out[:, :blocks * 210].reshape(n, blocks, 210)
            v, d6 = G.q6k_ints(six)
            got = v.reshape(n, blocks, 256) * d6.view(np.float16).astype(np.float64)[:, :, None]
            if t == G.T_Q3_K:
                w, d3 = G.q3k_ints(b)
                want = w.reshape(n, blocks, 256) * d3.view(np.float16).astype(np.float64)[:, :, None]
            else:
                want = G.float_rows(b.reshape(n, -1), t).reshape(n, blocks, 256).astype(np.float64)
            same = bool((got == want).all()) and np.unique(want).size > 1000
            ok &= same
            print("%s %s as Q6_K: %d weights, %s" % ("PASS" if same else "FAIL", name, want.size, "each the same" if same else "not the same"))
        ok &= f(G.T_Q4_K, out.ctypes.data, out.ctypes.data, 256) == 0
    sys.exit(0 if ok else 1)


main()
