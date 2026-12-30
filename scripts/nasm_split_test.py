#!/usr/bin/env python3
"""nasm_split_test.py [OBJECT WHOLE]... -- scripts/nasm_split.py: a small program does the same with a section for each
function, the linker then drops what nobody calls, a cut function ends in tie_absent, and a wrong cut is an error.
With pairs of objects: the code of the first is the second's, instruction for instruction (addresses and nops apart)."""
import os
import platform
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = """bits 64
default rel
struc rec
.a: resq 1
.b: resd 1
endstruc
%macro LEAVE 0
    add rsp,8
    ret
%endmacro
global _start, tie_absent
section .data
tab: dq one, two
section .text
_start:
    mov ebx,[tab_n]
    lea rax,[tab]
    call [rax+rbx*8]
    call falls
    mov edi,eax
    mov eax,60
    syscall
align 16
one:                                    ; reached through the table
    mov eax,1
    jmp .x
.x: ret
two: mov eax,2
    LEAVE
section .rodata
tab_n: dd 0
section .text
falls:                                  ; runs on into the next one
    add eax,rec.b
runs_on:
    add eax,rec_size
    jz never
    ret
never:                                  ; called by nobody once falls has no zero
    mov eax,99
    call deep
    ret
deep:
    ret
alone:
    call deep
    ret
tie_absent:
    mov edi,77
    mov eax,60
    syscall
"""


def code(path):
    """an object's instructions, without addresses"""
    res = []
    for line in subprocess.run(["objdump", "-d", "--no-show-raw-insn", path], capture_output=True, text=True, check=True).stdout.split("\n"):
        m = re.match(r"\s+[0-9a-f]+:\t(\S.*)", line)
        if m:
            t = re.sub(r"\b[0-9a-f]+ <[^>]*>", "T", re.sub(r"\s+#.*", "", m[1]).strip())
            t = re.sub(r"-?0x[0-9a-f]+\(%rip\)", "R", t)
            if not t.startswith(("nop", "xchg   %ax,%ax", "cs nop", "data16")):
                res.append(t)
    return res


@unittest.skipUnless(platform.system() == "Linux" and platform.machine() == "x86_64", "it links and runs x86-64 programs")
class Split(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.src = self.path("a.asm")
        with open(self.src, "w") as f:
            f.write(SRC)

    def path(self, n):
        return os.path.join(self.t.name, n)

    def build(self, name, how, *ld):
        subprocess.run(how + ["nasm", "-Werror", "-f", "elf64", "-o", self.path(name + ".o"), self.src], check=True)
        subprocess.run(["ld", "-static", "-o", self.path(name), *ld, self.path(name + ".o")], check=True)
        syms = subprocess.run(["nm", self.path(name)], capture_output=True, text=True, check=True).stdout.split()
        return subprocess.run([self.path(name)]).returncode, set(syms[2::3])

    def split(self, *cut):
        with open(self.path("cut"), "w") as f:
            f.writelines("%s  a test\n" % c for c in cut)
        return [sys.executable, os.path.join(HERE, "nasm_split.py"), "--cut", self.path("cut")]

    def test_same(self):
        rc, syms = self.build("whole", [])
        self.assertEqual((rc, syms), self.build("parts", self.split()))
        self.assertEqual(code(self.path("whole")), code(self.path("parts")))

    def test_collected(self):
        rc, whole = self.build("whole", [])
        got, syms = self.build("less", self.split(), "--gc-sections")
        self.assertEqual(got, rc)
        self.assertEqual(whole - syms, {"alone", "tie_absent"})

    def test_cut(self):
        rc, _ = self.build("whole", [])
        got, syms = self.build("less", self.split("never"), "--gc-sections")
        self.assertEqual(got, rc)                       # not reached, so nothing changes
        self.assertNotIn("deep", syms)                  # what it alone called went with it
        got, _ = self.build("bad", self.split("falls"), "--gc-sections")
        self.assertEqual(got, 77)                       # reached: the program says so and stops

    def test_wrong(self):
        for name, why in ("runs_on", "runs into it"), ("nobody", "has no function"):
            r = subprocess.run(self.split(name) + ["nasm", "-f", "elf64", "-o", self.path("x.o"), self.src], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(why, r.stderr)


if __name__ == "__main__":
    pairs = sys.argv[1:]
    for i in range(0, len(pairs), 2):
        a, b = code(pairs[i]), code(pairs[i + 1])
        if a != b:
            sys.exit("nasm_split_test: %s does not have the code of %s" % (pairs[i], pairs[i + 1]))
        print("%s: %d instructions, the same" % (pairs[i], len(a)))
    unittest.main(argv=sys.argv[:1])
