#!/usr/bin/env python3
"""gen_sm120.py -- writes sm120.s, the parts of the DGX Spark's programs that come
from the repository's x86-64 sources: kernels as bytes (NASM's output, sm_120)
and the table that turns a launch descriptor of version 3 into one of version 5.
A Spark has no NASM, so the file is checked in.

    python3 gpu/spark/gen_sm120.py            writes it (needs nasm)
    python3 gpu/spark/gen_sm120.py --check    says whether it is what the sources give
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DENSE = os.path.join(ROOT, "00-engine", "kernels", "sm86", "dense")
OUT = os.path.join(HERE, "sm120.s")

KERNELS = [     # name, what NASM assembles, a line about it
    ("k_hello", '%include "sass_sm86.inc"\n%include "hello_kernel.inc"\n',
     "hello_kernel.inc: out[thread] = thread * 3 + add; constants 0x160: out (8 bytes), add (4)"),
    ("k_copy16", lambda: '%include "sass_sm86.inc"\n' + pack("moe_kernels.inc", "k_copy16"),
     "the pack's (moe_kernels.inc): 16 bytes a thread; constants 0x160: from (8 bytes), to (8), how many 16 bytes (4)"),
]


def pack(file, name):
    """The source of one of the pack's kernels, the last in its file or one before another"""
    with open(os.path.join(ROOT, "gpu", "bm", "kernels", "sm86", file)) as f:
        t = f.read()
    t = t[t.index("\n%s:\n" % name) + 1:]
    return t[:t.index("S_END_KERNEL") + len("S_END_KERNEL")] + "\n"


def nasm(source):
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "k.asm"), os.path.join(d, "k.bin")
        with open(a, "w") as f:
            f.write("bits 64\n" + source)
        subprocess.run([os.environ.get("NASM", "nasm"), "-f", "bin", "-DSASS_SM120", "-I" + DENSE + "/", "-o", b, a], check=True)
        with open(b, "rb") as f:
            return f.read()


def rows():
    with open(os.path.join(DENSE, "qmd_v5_table.inc")) as f:
        t = f.read()
    got = re.findall(r"^\s*dw\s+(\d+),\s*(\d+)\s*\n\s*db\s+(\d+),\s*(\d+)\s*;\s*(.*)$", t, re.M)
    if len(got) != int(re.search(r"QMD5_ROWS\s+(\d+)", t).group(1)):
        sys.exit("gen_sm120.py: qmd_v5_table.inc has another form")
    return got


def text():
    o = ["// sm120.s -- written by gen_sm120.py; do not edit.  Kernels for sm_120 as bytes, and",
         "// the launch descriptor's fields, from 00-engine/kernels/sm86/dense.",
         '        .section .rodata', '']
    for name, src, about in KERNELS:
        b = nasm(src() if callable(src) else src)
        if len(b) % 16:
            sys.exit("gen_sm120.py: %s is not whole instructions" % name)
        o += ["// " + about, "        .balign 256", "        .globl  %s, %s_end" % (name, name), name + ":"]
        for i in range(0, len(b), 16):
            o.append("        .quad   0x%016x, 0x%016x" % (int.from_bytes(b[i:i + 8], "little"), int.from_bytes(b[i + 8:i + 16], "little")))
        o += [name + "_end:", ""]
    o += ["// from bit (v03_00), to bit (v05_00); width, shift", "        .balign 8", "        .globl  qmd5_rows, qmd5_rows_end", "qmd5_rows:"]
    for a, b, w, s, what in rows():
        o.append("        .hword  %s, %s\n        .byte   %s, %s        // %s" % (a, b, w, s, what))
    o += ["qmd5_rows_end:", '        .section .note.GNU-stack, "", %progbits', ""]
    return "\n".join(o)


if __name__ == "__main__":
    new = text()
    if sys.argv[1:] == ["--check"]:
        with open(OUT) as f:
            same = f.read() == new
        print("gpu/spark/sm120.s: " + ("what the sources give" if same else "NOT what the sources give: python3 gpu/spark/gen_sm120.py"))
        sys.exit(not same)
    with open(OUT, "w") as f:
        f.write(new)
