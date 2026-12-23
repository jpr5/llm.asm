#!/usr/bin/env python3
"""check_split_locks.py ELF... : no locked x86 instruction may straddle a cache line.

A LOCK prefix, and xchg with memory (always locked), on an operand that lies
across two cache lines stops every core's memory traffic for
microseconds. Linux detects it on recent Intel servers and makes the thread
sleep 10 ms each time; in an Intel TDX guest the instruction traps for ever.

Two parts, both must pass:

1. In each linked x86-64 ELF: the operand of every such instruction that names
   a variable (RIP-relative) is at a multiple of its size, so it lies within
   one line. The link decides that, hence the check of the linked file.
2. In the sources (shared/, 01-qwen3-inference/, x86/baremetal/): an operand
   behind a register cannot be read off the file, so each such line, or the
   one above it, says why it is aligned, in a comment with "aligned:".

OBJDUMP: an objdump that reads x86-64 ELF files (default: objdump)."""

import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = ("shared", "01-qwen3-inference", "x86/baremetal")
SKIP = ("arm64",)
SIZE = {"byte": 1, "word": 2, "dword": 4, "qword": 8, "xmmword": 16}
SRC = re.compile(r"^\s*(?:\.?\w+:)?\s*(lock\s+\w+|xchg)\s+([^;]*)(;.*)?$", re.I)


def locked(path):
    """(address, instruction, operand address or None, size) of each locked memory access."""
    out = subprocess.run([os.environ.get("OBJDUMP", "objdump"), "-d", "--x86-asm-syntax=intel", path],
                         capture_output=True, text=True)
    if out.returncode:  # GNU
        out = subprocess.run([os.environ.get("OBJDUMP", "objdump"), "-d", "-M", "intel", path],
                             capture_output=True, text=True, check=True)
    n, rows, prefix = 0, [], ""
    for line in out.stdout.splitlines():
        m = re.match(r"\s*([0-9a-f]+):\s+(?:[0-9a-f]{2}\s)+\s*(.*)", line)
        if not m:
            continue
        n += 1
        ins = prefix + re.sub(r"\s+", " ", m.group(2).strip())
        prefix = "lock " if ins == "lock" else ""  # LLVM puts the prefix on a line of its own
        if "[" not in ins or not re.match(r"(lock\b|xchg\b)", ins):
            continue
        s = re.search(r"\b(byte|word|dword|qword|xmmword) ptr", ins, re.I)
        size = SIZE[s.group(1).lower()] if s else 8
        at = None
        if re.search(r"\[rip\b", ins):
            t = re.search(r"#\s*(?:0x)?([0-9a-f]+)", ins)
            if not t:
                raise SystemExit("%s: no address in %r" % (path, line))
            at = int(t.group(1), 16)
        rows.append((m.group(1), ins, at, size))
    if n < 1000:
        raise SystemExit("%s: %d instructions read: is it an x86-64 ELF file, and does OBJDUMP read those?" % (path, n))
    if not any(r[2] is not None for r in rows):
        raise SystemExit("%s: no locked instruction on a variable found: OBJDUMP's output was not understood" % path)
    return rows


def main():
    bad = 0
    for path in sys.argv[1:]:
        rows = locked(path)
        named = [r for r in rows if r[2] is not None]
        for a, ins, at, size in named:
            if at % size:
                bad += 1
                where = "across two cache lines" if at % 64 + size > 64 else "in one line by luck: another link can move it"
                print("FAIL %s: %s: %s: %d bytes at %#x, %s" % (path, a, ins, size, at, where))
        print("%s: %d locked instructions, %d on variables" % (path, len(rows), len(named)))
    seen = 0
    for top in SOURCES:
        for d, _, files in os.walk(os.path.join(REPO, top)):
            if any(s in d.split(os.sep) for s in SKIP):
                continue
            for f in sorted(files):
                if not f.endswith((".asm", ".inc")):
                    continue
                p = os.path.join(d, f)
                before = ""
                for i, line in enumerate(open(p, encoding="utf-8", errors="replace"), 1):
                    m = SRC.match(line)
                    if m and "[" in m.group(2) and not re.search(r"\[\s*rel\b", m.group(2), re.I):
                        seen += 1
                        if "aligned:" not in line and not ("aligned:" in before and before.lstrip().startswith(";")):
                            bad += 1
                            print("FAIL %s:%d: %s: say why the operand is aligned (; aligned: ...)"
                                  % (os.path.relpath(p, REPO), i, line.split(";")[0].strip()))
                    before = line
    print("sources: %d locked instructions behind a register" % seen)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
