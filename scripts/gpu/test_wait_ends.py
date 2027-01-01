#!/usr/bin/env python3
"""test_wait_ends.py [--plain] -- a copy that the GPU never finishes ends the engine, in each build of the driver's code.

Upstream's nvrm.asm is staged as ops.sh and ops_sm120.sh stage it, for Ampere and Ada, Blackwell and Hopper, and linked to a
few lines that give it a card made of plain memory: its queues take what is written, and nothing ever answers.  A copy then has to end
the process with status 5 and a line, soon after the limit (1 second here).  With a card that has answered already the copy
comes back, and rbx, rdx, rdi and rsi are as before a wait.
A slow card isn't a silent one: a model goes over in pieces of 16 MiB at most, each read from the disk before its copy starts,
and each copy's clock starts with its own wait.  So five copies of 0.6 seconds each, 3 seconds in all, come back.
--plain: without wait_ends.py, which fails: the copy waits for ever.

Needs nasm, make, GNU ld and an x86-64 Linux.  Exit status 1 when a case fails."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DENSE = "00-engine/kernels/sm86/dense"
BUILDS = {"sm86": ([], ""), "sm120": ([["nvrm_sm120.py", "bar1"]], "-DSASS_SM120"), "sm90": ([["nvrm_sm120.py", "bar1"], ["nvrm_sm90.py"]], "-DSASS_SM120")}
CARD = """
bits 64
default rel
extern g_gpu, gpu_dma_copy, gpu_wait_u64
%ifdef LIMIT
extern gpu_wait_limit
%endif
section .bss
alignb 4096
ring:   resb 3 << 20                    ; GPU_GPFIFO_VA
page:   resb 0x10000                    ; the doorbell's
push_:  resb 0x10000                    ; GPU_INIT_PB_VA, the semaphore at +0x8000
copied: resb 4096
copy:   resb 4096
stack:  resb 4096
section .rodata
pause_: dq 0,600000000
section .text
global _start
_start:
%ifdef LIMIT
    mov qword [gpu_wait_limit],1
%endif
    lea rcx,[g_gpu]
    lea rax,[ring]
    mov [rcx+96],rax
    lea rax,[page]
    mov [rcx+88],rax
    lea rax,[push_]
    mov [rcx+152],rax
    cmp qword [rsp],2                   ; an argument: a card that has answered; two: a slow one
    jb .copy
    ja .slow
    mov qword [push_+0x8000],1000
    mov rbx,0x1111
    mov rdx,0x2222
    lea rdi,[push_+0x8000]
    mov rsi,1000
    call gpu_wait_u64
    cmp rbx,0x1111
    jne .bad
    cmp rdx,0x2222
    jne .bad
    lea rax,[push_+0x8000]
    cmp rdi,rax
    jne .bad
    cmp rsi,1000
    jne .bad
.copy:
    lea rdi,[copy]
    lea rsi,[copied]
    mov edx,4096
    call gpu_dma_copy
    xor edi,edi
    jmp .end
.slow:
    mov edi,0x10900                     ; CLONE_VM | CLONE_SIGHAND | CLONE_THREAD
    lea rsi,[stack+4096]
    mov eax,56
    syscall
    test eax,eax
    js .bad
    jz .card
    mov ebx,5
.piece:
    lea rdi,[copy]
    lea rsi,[copied]
    mov edx,4096
    call gpu_dma_copy
    dec ebx
    jnz .piece
    xor edi,edi
    jmp .end
.card:                                  ; the next copy is done every 0.6 seconds
    lea rdi,[pause_]
    xor esi,esi
    mov eax,35
    syscall
    lock inc qword [push_+0x8000]
    jmp .card
.bad:
    mov edi,3
.end:
    mov eax,231
    syscall
"""


def run(*a, **k):
    subprocess.run([str(x) for x in a], check=True, **k)


def build(tmp, name, plain):
    d = os.path.join(tmp, name)
    os.makedirs(d + "/00-engine/kernels/sm86")
    shutil.copytree(os.path.join(ROOT, DENSE), os.path.join(d, DENSE), ignore=shutil.ignore_patterns("build"))
    os.makedirs(d + "/00-engine/runtime/http-server")
    shutil.copytree(os.path.join(ROOT, "gpu/upstream/shared"), d + "/shared")
    dense, (edits, defines) = os.path.join(d, DENSE), BUILDS[name]
    for e in edits + ([] if plain else [["wait_ends.py"]]):
        run(sys.executable, os.path.join(ROOT, "scripts/gpu", e[0]), dense + "/nvrm.asm", *e[1:])
    run("make", "-s", "-C", dense, *(["SASS_DEFINES=" + defines] if defines else []), "build/nvrm.o")
    with open(d + "/card.asm", "w") as f:
        f.write(CARD)
    run("nasm", "-f", "elf64", *([] if plain else ["-DLIMIT"]), "-o", d + "/card.o", d + "/card.asm")
    run("ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", d + "/card", d + "/card.o", dense + "/build/nvrm.o")
    return d + "/card"


def staged():
    """Both build scripts edit nvrm.asm before they assemble it"""
    for name in ("ops.sh", "ops_sm120.sh"):
        with open(os.path.join(ROOT, "scripts/gpu", name)) as f:
            s = re.sub(r"(?m)^\s*#.*", "", f.read())
        a, b = s.find('wait_ends.py" "$dense/nvrm.asm"'), s.find('make -s -C "$dense"')
        yield name, 0 <= a < b


def main():
    plain, ok = "--plain" in sys.argv, True
    for name, good in staged():
        ok &= good
        print("%s %s ends the waits of the driver's code before it is built" % ("PASS" if good else "FAIL", name))
    with tempfile.TemporaryDirectory() as tmp:
        for name in BUILDS:
            card = build(tmp, name, plain)
            r = subprocess.run([card, "answered"], capture_output=True, text=True, timeout=20)
            good = r.returncode == 0
            print("%s %s, a card that has answered: status %d" % ("PASS" if good else "FAIL", name, r.returncode))
            ok &= good
            t = time.time()
            r = subprocess.run([card, "a", "slow"], capture_output=True, text=True, timeout=20)
            took = time.time() - t
            good = r.returncode == 0 and took > 2.5
            print("%s %s, five copies of 0.6 s with a limit of 1 s: status %d after %.1f s" % ("PASS" if good else "FAIL", name, r.returncode, took))
            ok &= good
            t = time.time()
            try:
                r = subprocess.run([card], capture_output=True, text=True, timeout=10)
                good = r.returncode == 5 and "did not end" in r.stderr
                said = "status %d after %.1f s, %r" % (r.returncode, time.time() - t, r.stderr)
            except subprocess.TimeoutExpired:
                good, said = False, "still waiting after 10 s"
            print("%s %s, a card that never answers: %s" % ("PASS" if good else "FAIL", name, said), flush=True)
            ok &= good
    print("wait_ends: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
