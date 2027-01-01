#!/usr/bin/env python3
"""zones.py OUT FILE.s ... -- copies of the engine's sources with a zone behind each array and variable of its own memory (.zerofill, and
NAME: .skip N after a .bss), for build.sh guard and trace: gpu/metal/tests/guard.c fills the zones at the start and looks at them at every
launch and at the end. A write past the end of one goes there and not into the next one."""
import os
import re
import sys

ZONE = 4096
FILL = re.compile(r"^(\s*)\.zerofill\s+__DATA\s*,\s*__bss\s*,\s*([\w.$]+)\s*,\s*(.+?)\s*,\s*(\d+)\s*(//.*)?$")
SKIP = re.compile(r"^([A-Za-z_][\w.$]*):\s+\.skip\s+(.+?)\s*(//.*)?$")
BSS = re.compile(r"^\s*(\.bss|\.section\s+(\.bss|__DATA\s*,\s*__bss)|BSS)\b")
SECTION = re.compile(r"^\s*(\.text|\.data|\.section|\.const|\.cstring|TEXT|DATA|RODATA)\b")


def zoned(text):
    """(the source with zones, [(name, size)])"""
    out, have, bss = [], [], False
    for line in text.split("\n"):
        if BSS.match(line):
            bss = True
        elif SECTION.match(line):
            bss = False
        m, k = FILL.match(line), SKIP.match(line) if bss else None
        if m:
            have.append((m[2], m[3]))
            line = "%s.zerofill __DATA,__bss,%s,((%s) + %d),%s" % (m[1], m[2], m[3], ZONE, m[4])
        elif k:
            have.append((k[1], k[2]))
            line = "%s:\n        .skip ((%s) + %d)" % (k[1], k[2], ZONE)
        out.append(line)
    if have:
        out.append("        .section __DATA,__zones,regular,no_dead_strip\n        .p2align 3")
        for i, (name, size) in enumerate(have):
            out.append(".ifdef %s\n        .quad %s\n        .quad (%s)\n        .quad 777%df\n.endif" % (name, name, size, i))     # (not of a module that is left out)
        out.append("        .section __TEXT,__cstring,cstring_literals")
        for i, (name, _) in enumerate(have):
            out.append("777%d:   .asciz \"%s\"" % (i, name))
    return "\n".join(out) + "\n", have


def main():
    out, n = sys.argv[1], 0
    os.makedirs(out, exist_ok=True)
    for path in sys.argv[2:]:
        with open(path) as f:
            text, have = zoned(f.read())
        with open(os.path.join(out, os.path.basename(path)), "w") as f:
            f.write(text)
        n += len(have)
    if not n:
        sys.exit("zones.py: no array found")


if __name__ == "__main__":
    main()
