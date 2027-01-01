#!/usr/bin/env python3
"""place_test.py [--also N]: from where a prompt goes on behind what is kept of the last one is one rule for all engines (kp_place, kp_ends).
This machine's code of it, the source that the CPU engine and the GPU engine (x86-64) or the CPU engine and Macs (ARM64) are assembled from,
against tests/keep/places.txt, and against the tests' own copy (aarch64/tests/keep_test.py) on N prompts more, made by chance.  Needs nasm and
ld, or as and ld (a Mac: clang)."""
import argparse
import ctypes
import os
import platform
import random
import subprocess
import sys
import tempfile

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(TOP, "aarch64", "tests"))
import keep_test  # noqa: E402

EOM, NONE = 7, (1 << 64) - 1
X86 = """bits 64
default rel
%macro KP_NOTE 0-1+
%endmacro
%macro KP_RULE 2
%xdefine %1 %2
%endmacro
%include "keep_rules.inc"
global place:function, last:function
section .text
; place(same, ids, new, step, eom, end, answer)
place:
    mov r10, rcx
    xchg r8, r9
    mov rcx, r8
    mov r8, [rsp + 8]
    jmp kp_place
; last(ids, new, eom)
last:
    mov r9, rdx
    mov rdx, rsi
    mov rsi, rdi
    jmp kp_ends
%include "keep_same.inc"
"""
ARM = """.macro KP_NOTE text:vararg
.endm
.macro KP_RULE name, value
        .equ \\name, \\value
.endm
        .include "keep_rules.inc"
        .text
        .global place, last, _place, _last
place:
_place: b       kp_place
last:
_last:  mov     x4, x2
        mov     x2, x1
        mov     x1, x0
        b       kp_ends
        .include "keep_place.inc"
"""


def code(d):
    """this machine's rule, as a library -> place, last"""
    src, obj, lib = os.path.join(d, "rule.asm"), os.path.join(d, "rule.o"), os.path.join(d, "rule.so")
    arm = platform.machine() in ("aarch64", "arm64")
    with open(src, "w") as f:
        f.write(ARM if arm else X86)
    inc = ["-I", os.path.join(TOP, "shared"), "-I", os.path.join(TOP, "aarch64")]
    if platform.system() == "Darwin":
        text = "\n".join(line for f in ("keep_rules.inc", "keep_place.inc") for line in open(os.path.join(TOP, "aarch64" if "place" in f else "shared", f)).read().split("\n")
                         if not line.strip().startswith((".type", ".size")))
        with open(src + ".s", "w") as f:
            f.write(ARM.replace('        .include "keep_rules.inc"\n', text[:text.index("// ====")]).replace('        .include "keep_place.inc"\n', text[text.index("// ===="):]))
        subprocess.run(["clang", "-dynamiclib", "-o", lib, src + ".s"], check=True)
    else:
        subprocess.run((["as"] if arm else ["nasm", "-Werror", "-f", "elf64"]) + [x + "/" if x[0] == "/" else x for x in inc] + ["-o", obj, src], check=True)
        subprocess.run(["ld", "-shared", "-z", "noexecstack", "-o", lib, obj], check=True)
    so = ctypes.CDLL(lib)
    u64, ids = ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)
    so.place.argtypes, so.place.restype = [u64, ids, u64, u64, u64, u64, u64], u64
    so.last.argtypes, so.last.restype = [ids, u64, u64], u64
    return so.place, so.last


def prompt(new, ends):
    ids = [1000 + i for i in range(new)]
    for e in ends:
        if e <= new:
            ids[e - 1] = EOM
    return ids


def rule(same, ids, step, key, end, answer):
    """the tests' own copy"""
    keep_test.STEP[0] = step
    if key and 0 < answer <= same:
        return answer
    return keep_test.mark(ids, same, EOM, end if key else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--also", type=int, default=20000)
    a = ap.parse_args()
    cases = []
    with open(os.path.join(TOP, "tests", "keep", "places.txt")) as f:
        for line in f:
            if line.strip() and line[0] != "#":
                *w, ends, place, last = line.split()
                cases.append((*map(int, w), [int(x) for x in ends.split(",") if x != "-"], int(place), int(last)))
    rnd, listed = random.Random(4), len(cases)
    for _ in range(a.also):
        new = rnd.choice((rnd.randrange(1, 60), rnd.randrange(1, 1400)))
        ends = sorted(rnd.sample(range(1, new + 1), min(new, rnd.choice((0, 1, 2, 5, 40)))))
        same = rnd.randrange(new)
        cases.append((same, new, rnd.choice((128, 128, 512, 64, 1)), rnd.randrange(2), rnd.choice([0, rnd.randrange(new + 9)] + ends), rnd.choice((0, 0, rnd.randrange(1, new + 9))), ends, None, None))
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        place, last = code(d)
        for i, (same, new, step, key, end, answer, ends, want, behind) in enumerate(cases):
            ids = prompt(new, ends)
            mine, own = rule(same, ids, step, key, end, answer), keep_test.message_end(ids, EOM)
            words = (ctypes.c_uint32 * new)(*ids)
            got = place(same, words, new, step, EOM if key else NONE, end, answer), last(words, new, EOM)
            if not got == (mine, own) == ((mine, own) if want is None else (want, behind)):
                bad += 1
                if bad < 9:
                    print("FAIL %r: the code says %r, the tests' copy %r%s" % ((same, new, step, key, end, answer, ends), got, (mine, own), "" if want is None else ", places.txt %r" % ((want, behind),)))
    print("place_test: %d cases of places.txt and %d by chance: %s" % (listed, a.also, "%d failed" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
