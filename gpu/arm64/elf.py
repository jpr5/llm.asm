#!/usr/bin/env python3
"""elf.py OUTDIR FILE... -- Metal's ARM64 sources (Apple's assembler syntax,
Mach-O) for GNU as and ELF, so that the ARM64 engine for NVIDIA GPUs has the
program runner and the GGUF reader of gpu/metal and no second copy.  The way
back from scripts/metal/macho.py, mechanical and line by line:

  SYM@PAGE                          -> SYM
  SYM@PAGEOFF                       -> :lo12:SYM
  .section __TEXT,... / __DATA,__const  -> .section .rodata
  .section __DATA,__data            -> .data
  .section __DATA,__bss             -> .bss
  .zerofill __DATA,__bss,S,N,A      -> S, N bytes of .bss on 2^A
  .private_extern SYM               dropped (one program, no other sees its symbols)

Nothing else changes.
"""
import os
import re
import sys


def convert(text):
    out = []
    for line in text.split("\n"):
        code, sep, comment = line.partition("//")
        m = re.match(r"\s*\.zerofill\s+__DATA,__bss,(\w+),(.+),(\d+)\s*$", code)
        if m:
            code = "        .pushsection .bss\n        .p2align %s\n%s: .skip %s\n        .popsection " % (m.group(3), m.group(1), m.group(2))
        else:
            code = re.sub(r"(\\?\w+(?:\\\(\))?)@PAGEOFF", r":lo12:\1", code)
            code = re.sub(r"(\\?\w+(?:\\\(\))?)@PAGE\b", r"\1", code)
            code = re.sub(r"\.section\s+(__TEXT,\w+|__DATA,__const)", ".section .rodata", code)
            code = re.sub(r"\.section\s+__DATA,__data", ".data", code)
            code = re.sub(r"\.section\s+__DATA,__bss", ".bss", code)
            code = re.sub(r"\.private_extern\s+\w+", "", code)
        out.append(code + sep + comment)
    return "\n".join(out)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    os.makedirs(sys.argv[1], exist_ok=True)
    for f in sys.argv[2:]:
        with open(f) as fh:
            t = fh.read()
        with open(os.path.join(sys.argv[1], os.path.basename(f)), "w") as fh:
            fh.write(convert(t))


if __name__ == "__main__":
    main()
