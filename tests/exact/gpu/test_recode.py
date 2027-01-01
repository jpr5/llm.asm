#!/usr/bin/env python3
"""test_recode.py -- the stand-in types of gpu/bm/runtime/ops/recode.inc: a matrix whose type its place in a graph program doesn't
take is rewritten, row by row, as one that it takes.  Needs nasm, ld, python3 with numpy.

  - Q3_K and IQ3_S as Q6_K (fast mode): random blocks, and every weight of the result equal to the weight that the CPU engines'
    reference decoder (scripts/gguf_to_asmbin.py) reads from the block;
  - which type is chosen: every type of the loaders, both modes, for the sets of types that the programs' places take;
  - the rewritten row of each choice: a GGUF row with the values that the reference makes (exact mode's contract; the rows of
    shared/gguf_rows.inc have a test of their own, tests/gguf_rows_test.py)."""
import ctypes
import os
import subprocess
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "aarch64", "tests")]
import gguf_quant_test as Q  # noqa: E402
import gguf_to_asmbin as G  # noqa: E402

OPS = os.path.join(ROOT, "gpu", "bm", "runtime", "ops")
SRC = """bits 64
default rel
%include "ops.inc"
section .bss
ops_mode: resd 1
alignb 8
g_arch: resq 1
global g_data:data
g_data: resq 1
section .text
t_find: ret                             ; (lone_half's; not run here)
%include "recode.inc"
global t_recode:function, t_stand:function, t_row:function
t_stand:                                ; (record, the types that its place takes, exact mode) -> 1: it has a stand-in or needs none
    mov eax,PM_FAST
    mov ecx,PM_EXACT
    test edx,edx
    cmovnz eax,ecx
    mov [rel ops_mode],eax
    mov eax,esi
    sub rsp,8
    call stand_in
    add rsp,8
    ret
t_row:                                  ; (record, a row of the file) -> the row in the stand-in type
    push rbx
    mov rbx,rdi
    call rc_one
    mov rax,rsi
    pop rbx
    ret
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


def bits(*names):
    n = {"mxfp4": 31, "nvfp4": 5}       # (type_ok's)
    return sum(1 << n.get(x, getattr(G, "T_" + x.upper(), None)) if x not in n else 1 << n[x] for x in names)


# the sets of types that places take (families/*.asm), and what each mode makes of a type that isn't in them
PLACES = {"a matrix": bits("q4_k", "q5_k", "q6_k", "q8_0"), "8 bits alone": bits("q8_0"), "no 8 bits": bits("q4_k", "q5_k", "q6_k"),
          "a small gate": bits("f32", "q8_0", "q4_k", "q5_k", "q6_k"), "f32 alone": bits("f32"), "f16 alone": bits("f16")}


def chosen(t, place, exact):
    """what shared/stand_in.inc says, in words of our own"""
    takes = PLACES[place]
    if not exact and t in (G.T_Q3_K, G.T_IQ3_S) and takes >> G.T_Q6_K & 1:
        return G.T_Q6_K
    if takes >> G.T_F32 & 1:
        return G.T_F32
    if t == G.T_BF16 and takes >> G.T_F16 & 1:
        return None if exact else G.T_F16                               # (exact mode: f16_holds, below)
    return G.T_Q8_0 if takes >> G.T_Q8_0 & 1 else None


def stand_ins(lib):
    """every choice, and its row"""
    lib.t_row.restype = ctypes.c_void_p
    lib.t_row.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.t_stand.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    ok, rng, K = True, np.random.default_rng(7), Q.K
    data = ctypes.c_void_p.in_dll(lib, "g_data")
    small = np.full(K * Q.ROWS, 0x3380, "<u2")          # the tensor that f16_holds looks at: 2^-24 * 1.0 as BF16 is held, + 0x40 is not
    small[-1] += 0x40
    data.value = small.ctypes.data
    for place, mask in PLACES.items():
        for exact in (0, 1):
            wrong = []
            for t in sorted(G.BLOCK):
                if t < 31 and mask >> t & 1:
                    continue
                rec = np.zeros(28, np.uint32)           # TR_*: type at 12, columns at 16, rows at 24, the file's stride at 56, SRCT at 108
                rec[3], rec[4], rec[6] = t, K, Q.ROWS
                want = chosen(t, place, exact)
                got = lib.t_stand(rec.ctypes.data, mask, exact)
                if got != (want is not None) or got and (rec[3] != want or rec[27] != (t | 0x100)):
                    wrong.append("%s: %s" % (G.TYPE_NAMES[t], G.TYPE_NAMES.get(int(rec[3])) if got else "refused"))
                    continue
                if not got:
                    continue
                blk = Q.blocks(rng, t)
                size, n = G.BLOCK[want]
                f = Q.decoded(blk, t).astype(np.float32)
                q = G.ROWS[t](blk.reshape(Q.ROWS, -1, G.BLOCK[t][0])) if t in G.ROWS and t != G.T_Q4_K else G.f32_q8_rows(G.float_rows(blk, t))
                for i in range(Q.ROWS):
                    row = blk[i].copy()
                    out = np.frombuffer(ctypes.string_at(lib.t_row(rec.ctypes.data, row.ctypes.data), K // n * size), np.uint8)
                    if want == G.T_F32:
                        same = out.tobytes() == f[i].tobytes()
                    elif want == G.T_F16:
                        same = out.tobytes() == f[i].astype("<f2").tobytes()
                    elif want == G.T_Q8_0:
                        b = out.reshape(-1, 34)
                        same = np.concatenate([b[:, 2:].ravel(), b[:, :2].ravel()]).tobytes() == q[i].tobytes()
                    else:
                        v, d = G.q6k_ints(out.reshape(1, -1, 210))
                        w = v.reshape(-1, 256) * d.view(np.float16).astype(np.float64).reshape(-1, 1)
                        same = bool((w.ravel() == Q.decoded(blk, t)[i].astype(np.float64)).all())
                    if not same:
                        wrong.append("%s as %s: other values" % (G.TYPE_NAMES[t], G.TYPE_NAMES[want]))
                        break
            ok &= not wrong
            print("%s stand-ins of %s, %s mode%s" % ("FAIL" if wrong else "PASS", place, "exact" if exact else "fast", ": " + "; ".join(wrong[:6]) if wrong else ""))
    # BF16 as F16 in exact mode: the tensor whose every value F16 holds, not one with a value that it rounds or that is too large
    for what, x, want in (("values that F16 holds", [0.5, -1.25, 0.0, 2.0 ** -14, -(2.0 ** -20), 65280.0], 1),
                          ("one that it rounds", [0.5, 2.0 ** -24 * 1.5, 1.0, 1.0, 1.0, 1.0], 0), ("one too large", [0.5, 1.0, 1.0, 1.0, 1.0, 65536.0], 0)):
        v = (np.array(x, "<f4").view("<u4") >> 16).astype("<u2")
        rec = np.zeros(28, np.uint32)
        rec[3], rec[4], rec[6] = G.T_BF16, 3, 2
        data.value = v.ctypes.data
        got = lib.t_stand(rec.ctypes.data, PLACES["f16 alone"], 1)
        good = got == want and (not got or rec[3] == G.T_F16)
        ok &= good
        print("%s BF16 as F16 in exact mode: %s: %s" % ("PASS" if good else "FAIL", what, "taken" if got else "refused"))
    return ok


def main():
    with tempfile.TemporaryDirectory() as d:
        asm, obj, so = (os.path.join(d, "t." + x) for x in ("asm", "o", "so"))
        open(asm, "w").write(SRC)
        subprocess.run(["nasm", "-Werror", "-f", "elf64", "-I" + OPS + "/", "-I" + os.path.join(ROOT, "shared") + "/", "-o", obj, asm], check=True)
        subprocess.run(["ld", "-shared", "-z", "noexecstack", "-o", so, obj], check=True, capture_output=True)
        lib = ctypes.CDLL(so)
        f = lib.t_recode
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
        ok &= stand_ins(lib)
    sys.exit(0 if ok else 1)


main()
