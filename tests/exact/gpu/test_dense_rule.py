#!/usr/bin/env python3
"""test_dense_rule.py -- how a dense model's prompt is cut up for the GPU in fast mode (gpu/bm/runtime/ops/dense.inc), run as
it is on this machine (x86-64): the chunk's tokens and whether the last wave of tiles is split, by the program, the width and
the SMs.  Needs nasm; exit status 1 on a failure."""
import ctypes
import mmap
import os
import re
import subprocess
import sys
import tempfile

TOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
OPS = os.path.join(TOP, "gpu/bm/runtime/ops")

ASM = """BITS 64
%define PM_EXACT {PM_EXACT}
%define PM_XTEST {PM_XTEST}
%define PM_FTEST {PM_FTEST}
%define MAX_CHUNK {MAX_CHUNK}
%define BIG_CHUNK {BIG_CHUNK}
section .text
; (rdi = the name, esi = the width or -1, edx = SMs, ecx = ops_mode) -> the chunk | (the split | the wide attention << 1) << 32
    push rbx
    mov [rel width],esi
    mov [rel gpu_sm_count],edx
    mov [rel ops_mode],ecx
    mov rcx,rdi
    call dn_chunks
    mov ebx,[rel g_dn_big]
    mov eax,[rel g_dn_wide]
    add eax,eax
    or eax,[rel g_dn_split]
    cmp ebx,edx
    je .same
    mov eax,99
.same:
    shl rax,32
    or rax,rbx
    pop rbx
    ret
meta_value:
    mov eax,[rel width]
    test eax,eax
    stc
    js .r
    clc
.r: ret
section .data
s_k_dim: db 0
align 4
width: dd 0
gpu_sm_count: dd 0
ops_mode: dd 0
g_dn_big: dd 0
g_dn_split: dd 0
g_dn_wide: dd 0
%include "dense.inc"
"""


def build():
    inc = open(os.path.join(OPS, "ops.inc")).read()
    num = {n: re.search(r"^%%define %s +(\w+)" % n, inc, re.M).group(1) for n in ("PM_EXACT", "PM_XTEST", "PM_FTEST", "MAX_CHUNK", "BIG_CHUNK")}
    with tempfile.TemporaryDirectory() as d:
        src = ASM
        for n, v in num.items():
            src = src.replace("{%s}" % n, v)
        with open(d + "/a.asm", "w") as f:
            f.write(src)
        with open(d + "/dense.inc", "w") as f:
            f.write(re.sub(r"^global .*$", "", open(os.path.join(OPS, "dense.inc")).read(), flags=re.M))
        subprocess.check_call(["nasm", "-f", "bin", "-I" + d + "/", "-o", d + "/a.bin", d + "/a.asm"])
        code = open(d + "/a.bin", "rb").read()
    m = mmap.mmap(-1, 16384, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    m.write(code)
    f = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint)(ctypes.addressof(ctypes.c_char.from_buffer(m)))
    return f, m, {k: int(v, 0) for k, v in num.items()}


def main():
    f, _, num = build()
    exact, xtest, ftest = num["PM_EXACT"], num["PM_XTEST"], num["PM_FTEST"]
    bad = 0
    for name, width, sms, mode, chunk, split in [
            # the L4's, as measured
            ("llama", 4096, 58, 1, 2048, 1), ("granite", 4096, 58, 1, 2048, 1), ("qwen3", 4096, 58, 1, 2048, 1), ("qwen3", 2560, 58, 1, 2048, 1),
            ("qwen2", 3584, 58, 1, 2048, 1), ("qwen35", 2560, 58, 1, 2048, 1), ("qwen35", 5120, 58, 1, 1024, 1), ("gemma4", 3840, 58, 1, 0, 3),
            # the A10G's and the L40S's
            ("llama", 4096, 80, 1, 2048, 1), ("qwen35", 5120, 80, 1, 1024, 1), ("qwen3", 5120, 80, 1, 2048, 1), ("gemma4", 3840, 80, 1, 0, 3), ("qwen3", 2560, 142, 1, 2048, 1), ("qwen35", 5120, 142, 1, 2048, 1), ("gemma4", 5376, 142, 1, 0, 3), ("gemma4", 3840, 142, 1, 0, 2),
            ("llama", 8192, 80, 1, 1024, 1), ("llama", 8192, 142, 1, 2048, 1), ("llama", 4096, 80, exact, 0, 0),
            # a model that no list has: by its width
            ("phi3", 3072, 58, 1, 2048, 1), ("llama", 8192, 58, 1, 1024, 1), ("llama", 9344, 58, 1, 0, 1), ("llama", 512, 58, 1, 2048, 1),
            # another program, whose name starts the same
            ("qwen3moe", 2048, 58, 1, 0, 0), ("qwen35moe", 2048, 58, 1, 0, 0), ("granitehybrid", 2048, 58, 1, 0, 0), ("llama4", 4096, 58, 1, 0, 0), ("qwen", 4096, 58, 1, 0, 0),
            # a GPU that hasn't run by the rule, and the same under test
            ("llama", 4096, 60, 1, 0, 0), ("llama", 4096, 60, 1 | ftest, 2048, 1), ("qwen35", 5120, 128, 1 | ftest, 2048, 1),
            # exact mode, no width in the file, no GPU
            ("llama", 4096, 58, exact, 0, 0), ("llama", 4096, 58, exact | xtest, 0, 0), ("llama", -1, 58, 1, 0, 0), ("llama", 4096, 0, 1 | ftest, 0, 0)]:
        v = f(name.encode(), width, sms, mode)
        got = (v & 0xffffffff, v >> 32)
        if got != (chunk, split):
            bad += 1
        print("%s %-14s width %5d, %3d SMs, mode %#x: chunk %d, split %d%s" % ("ok  " if got == (chunk, split) else "FAIL", name, width, sms, mode, *got,
                                                                           "" if got == (chunk, split) else ", not %d, %d" % (chunk, split)))
    print("test_dense_rule:", "%d FAILED" % bad if bad else "ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
