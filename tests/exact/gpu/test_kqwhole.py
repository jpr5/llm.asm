#!/usr/bin/env python3
"""test_kqwhole.py -- p_kh_whole (gpu/bm/kernels/sm86/kq128_args.inc), which
gives a dense prompt product to the 128 x 128 tiles, against q_kq
(ops_pack.asm), which launches the 64 x 128 ones, both run as they are on
this machine (x86-64). A whole tile's values are the same to the bit on both
(test_kq128.py), a product split between CTAs is not: so for every number of
rows, tokens and SMs p_kh_whole must say yes just where q_kq launches whole
tiles, and never to a product that adds to its output. The whole tiles of 128
rows, one on an SM, must also take no more waves than q_kq's, two on an SM.
Needs nasm; exit status 1 on a failure."""
import ctypes
import mmap
import os
import re
import subprocess
import sys
import tempfile

TOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
SM86 = os.path.join(TOP, "gpu/bm/kernels/sm86")
OPA_M, OPA_K, OPA_ROWS, OPA_WT, OPA_ADD, OC_SMS, OC_FX, WT_Q4_K = 0, 4, 8, 12, 16, 0, 8, 1


def cut(src, start, end):
    a = src.index(start)
    return src[a:src.index(end, a)]


def build():
    pack = open(os.path.join(SM86, "ops_pack.asm")).read()
    args = open(os.path.join(SM86, "kq128_args.inc")).read()
    choice = cut(pack[pack.index("\nq_kq:\n"):], "    mov eax,[rbx+OPA_M]\n    mov ecx,[r15+28]\n", ".grid:\n")
    # upstream's table entry: the tile's shifts at +28, +32, the CTAs an SM at +64
    src = open(os.path.join(TOP, "00-engine/kernels/sm86/dense/kernels_sm86.asm")).read()
    per_sm = int(re.search(r"^%define SM86_SK_PER_SM (\d+)", src, re.M).group(1))
    m, n = re.search(r"dq k_gemm_kq4_imma_64x128\n\s+dd \w+, \w+, \w+, (\d+), (\d+),", src).groups()
    asm = """BITS 64
%%define OPA_M %d
%%define OPA_K %d
%%define OPA_ROWS %d
%%define OPA_WT %d
%%define OPA_ADD %d
%%define OC_SMS %d
%%define OC_FX %d
%%define WT_Q4_K %d
%%define KQ_KSH 6
%%define KQ_FEW %s
%%define QA(x) (x)
; choose(OPA, context, scratch) -> bit 0 p_kh_whole, bit 1 q_kq launches whole tiles
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov rbx,rdi
    mov r12,rsi
    mov rbp,rdx
    mov eax,[r12+OC_SMS]
    mov [rel ops_ctx+OC_SMS],eax
    call p_kh_whole
    mov r13d,eax
    lea r15,[rel entry]
    mov rdi,rbp
    call q_choice
    xor eax,eax
    test r14d,r14d
    sete al
    lea eax,[r13+rax*2]
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
p_kh:
    mov eax,1
    ret
kq_entry:
    lea r11,[rel entry]
    ret
q_choice:
%s.grid:
    ret
%s
%s
align 8
entry:  times 28 db 0
        dd %s, %s
        times 28 db 0
        dd %d, 0
ops_ctx: times 64 db 0
""" % (OPA_M, OPA_K, OPA_ROWS, OPA_WT, OPA_ADD, OC_SMS, OC_FX, WT_Q4_K,
       re.search(r"^%define KQ_FEW +(\d+)", open(os.path.join(SM86, "tie_rows.inc")).read(), re.M).group(1), choice,
       cut(args, "p_kh_whole:\n", "; p_kh_dn:"), re.search(r"^kq_ctas:\n.*?^\.r: ret\n", pack, re.S | re.M).group(0),
       m, n, per_sm)
    with tempfile.TemporaryDirectory() as d:
        open(d + "/a.asm", "w").write(asm)
        subprocess.check_call(["nasm", "-f", "bin", "-o", d + "/a.bin", d + "/a.asm"])
        code = open(d + "/a.bin", "rb").read()
    mem = mmap.mmap(-1, (len(code) + 4095) // 4096 * 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    mem.write(code)
    return ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
        ctypes.addressof(ctypes.c_char.from_buffer(mem))), mem, per_sm


def main():
    choose, _, per_sm = build()
    opa, ctx, buf = (ctypes.c_uint32 * 64)(), (ctypes.c_uint32 * 64)(), (ctypes.c_uint32 * 512)()
    n = bad = whole = 0

    def one(M, B, sms, K=4096, add=0):
        opa[OPA_M // 4], opa[OPA_K // 4], opa[OPA_ROWS // 4], opa[OPA_WT // 4], opa[OPA_ADD // 4] = M, K, B, WT_Q4_K, add
        ctx[OC_SMS // 4] = sms
        r = choose(opa, ctx, buf)
        return r & 1, r >> 1
    for sms in range(0, 193):                       # 0: not known (80)
        for m in list(range(1, 81)) + [112, 148, 224, 296, 1000]:
            for B in (2, 128, 129, 257, 384, 385, 512):
                M, n = 128 * m, n + 1
                mine, theirs = one(M, B, sms)
                s = sms or 80
                waves = -(-m * -(-B // 128) // s) <= -(-(2 * m * -(-B // 128)) // (per_sm * s))
                whole += mine
                if mine != theirs or (mine and per_sm * s <= 256 and not waves):
                    bad += 1
                    if bad < 10:
                        print("FAIL M=%d B=%d SMs=%d: p_kh_whole %d, q_kq whole %d" % (M, B, sms, mine, theirs))
    # few steps a tile (kq_ctas may turn a split launch into whole tiles): never yes where q_kq splits
    for K in range(256, 2305, 256):
        for m in range(1, 41):
            for B in (2, 129, 512):
                for sms in (20, 58, 80, 142):
                    mine, theirs = one(128 * m, B, sms, K)
                    n += 1
                    if mine > theirs:
                        bad += 1
                        print("FAIL M=%d K=%d B=%d SMs=%d: taken, and q_kq splits it" % (128 * m, K, B, sms))
    if one(4096, 512, 58, add=1)[0]:
        bad += 1
        print("FAIL a product that adds to its output is taken")
    if not 0 < whole < n:
        bad += 1
        print("FAIL the test saw one answer only")
    print("test_kqwhole: %d shapes, %d of them whole: %s" % (n, whole, "%d failures" % bad if bad else "ok"))
    return 1 if bad else 0


sys.exit(main())
