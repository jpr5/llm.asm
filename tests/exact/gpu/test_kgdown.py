#!/usr/bin/env python3
"""test_kgdown.py -- the kernel that q_kg_glu (gpu/bm/kernels/sm86/kq128_args.inc) launches for the down product behind a Qwen3.5
layer's gate and up, run as it is on this machine (x86-64): one that reads the matrix's own type, whatever p_kg and p_kg_whole answer,
so for every GPU and every number of tokens.  p_kg_glu's types are the ones asked for.  Files of Q4_K_S have Q5_K there in their
first layers.  Needs nasm; exit status 1 on a failure."""
import ctypes
import mmap
import os
import re
import subprocess
import sys
import tempfile

SM86 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "gpu/bm/kernels/sm86")
TYPES = {"WT_Q4_K": "kq4g", "WT_Q5_K": "kq5g", "WT_Q6_K": "kq6g"}
WRITERS = ("q_kg", "q_kg_whole", "q35_kq")


def cut(src, start, end):
    a = src.index(start)
    return src[a:src.index(end, a)]


def build(args):
    down = cut(args[args.index("\nq_kg_glu:\n"):], "    ; the down GEMM, its input the scratch's rows\n", ".out:\n")
    names = sorted(set(re.findall(r"rel ((?:q35_)?k_\w+)\]", down)))
    asm = """BITS 64
%%define OPA_WT 0
%%define OC_Q8X 0
%%define OC_Q8X_SC 8
%%define OC_Q8X_SS 16
%s
; pick(OPA, context, what p_kg says, what p_kg_whole says, a launch's room) -> eax the kernel, bits 8 on the writer
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov rbp,rsp
    mov rbx,rdi
    mov r12,rsi
    mov [rel says],edx
    mov [rel says+4],ecx
    mov [rel room],r8
%s.out:
    mov eax,[rel got]
    mov rsp,rbp
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
p_kg:
    mov eax,[rel says]
    ret
p_kg_whole:
    mov eax,[rel says+4]
    ret
q_new:
    lea rax,[rel kernels]
    sub rsi,rax
    mov [rel got],esi
    mov rax,[rel room]
    ret
%s
align 8
room:   dq 0
says:   dd 0, 0
got:    dd 0
kernels:
%s
""" % ("\n".join("%%define %s %d" % (t, i) for i, t in enumerate(TYPES)), down,
       "\n".join("%s:\n    or dword [rel got],%d\n    ret" % (w, (i + 1) << 8) for i, w in enumerate(WRITERS)),
       "\n".join("%s: db 0" % n for n in names))
    with tempfile.TemporaryDirectory() as d:
        open(d + "/a.asm", "w").write(asm)
        subprocess.check_call(["nasm", "-f", "bin", "-o", d + "/a.bin", d + "/a.asm"])
        code = open(d + "/a.bin", "rb").read()
    mem = mmap.mmap(-1, (len(code) + 4095) // 4096 * 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    mem.write(code)
    return ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p)(
        ctypes.addressof(ctypes.c_char.from_buffer(mem))), mem, names


def main():
    args = open(os.path.join(SM86, "kq128_args.inc")).read()
    takes = set(re.findall(r"cmp ecx,(WT_\w+)", cut(args, "\np_kg_glu:\n", "\n.r: ret\n")))
    bad = 0 if takes == set(TYPES) else 1
    if bad:
        print("FAIL p_kg_glu takes a down of %s; this test knows %s" % (sorted(takes), sorted(TYPES)))
    pick, _, names = build(args)
    opa, ctx, room = (ctypes.c_uint32 * 16)(), (ctypes.c_uint64 * 8)(), (ctypes.c_uint8 * 1024)()
    for i, (t, k) in enumerate(TYPES.items()):
        for split in (0, 1):
            for whole in (0, 1):
                opa[0] = i
                r = pick(opa, ctx, split, whole, room)
                name, writer = names[r & 255], WRITERS[(r >> 8) - 1]
                # q_kg and q_kg_whole write for the tiles of 128 rows, q35_kq for those of 64
                ok = k in name and (writer == "q35_kq") == name.endswith("64x128")
                bad += not ok
                print("%s a %s down, p_kg %d, p_kg_whole %d: %s by %s" % ("PASS" if ok else "FAIL", t[3:], split, whole, name, writer))
    print("test_kgdown: %s" % ("%d failures" % bad if bad else "ok"))
    return 1 if bad else 0


sys.exit(main())
