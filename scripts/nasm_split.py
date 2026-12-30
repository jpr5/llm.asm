#!/usr/bin/env python3
"""nasm with a section for each function, so that the linker can leave out what an image never calls.

  nasm_split.py [--cut FILE] [--keep OUT.i] nasm ARGS...    nasm ARGS as they are: one source, -o OBJECT

scripts/asm_split.py does the same for the GNU assembler.  nasm writes the source out with its macros and %ifs done
(-E); in that text a new section starts at a label of .text, where the instruction before it never goes on to the next
one (ret, jmp, iretq, ud2): then nothing falls from one section into another, and the linker keeps their order.
Data stays as it is, since code may count on what lies beside what.  Without --gc-sections the linked code does the same;
a jump to another function's label can be four bytes longer.

--cut FILE: functions that this image can't reach, one a line, "symbol  why".  A call to one ends in tie_absent, which
stops the program and says so; its own code has no caller then, and the linker drops it with all that only it calls.
A name that the source doesn't have is an error, and so is one that the code before it runs into.
"""
import os
import re
import subprocess
import sys
import tempfile

LABEL = re.compile(r"\s*([A-Za-z_?$][\w$#@~?]*|\.[\w$#@~.?]+|\.\.@[\w$#@~.?]+)\s*:(?!:)\s*(.*)$")
SECTION = re.compile(r"\s*\[(?:section\s+([^\s\]]+)|absolute\b)[^\]]*\]", re.I)     # (absolute: a struc's)
ENDS = {"ret", "retn", "retq", "retf", "jmp", "iretq", "ud2", "sysretq"}
PREFIX = {"rep", "bnd", "notrack"}
DATA = re.compile(r"(?:[A-Za-z_.?$][\w$#@~.?]*\s+)?(?:d[bwdqtoyz]|res[bwdqtoyz]|incbin)\b", re.I)
ALIGN = re.compile(r"\s*(?:\[sectalign\b|times\s+\(+\d+\)\s*-\s*\(\(\$-\$\$\)\s*%)", re.I)
NAMES = re.compile(r"\s*\[?\s*(?:global|extern|default|bits|common|static|cpu|float|warning|required)\b", re.I)


def cuts(path):
    res = {}
    with open(path) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                w = line.split(None, 1)
                res[w[0]] = w[1].strip() if len(w) > 1 else ""
    return res


def split(lines, cut=(), src="-"):
    """-> the text with its sections, and the names of cut that it has"""
    res, aligns, found = [], [], set()
    now, text, ends = ".text", True, True       # the section of .text that goes on; whether we are in it; whether it is over
    seen, known = {}, set()
    for n, line in enumerate(lines, 1):
        s = line.strip()
        if not s or s[0] in ";%":
            res.append(line)
            continue
        m = SECTION.match(line)
        if m:
            text = m.group(1) == ".text"
            res.append("[section %s]\n" % now if text and now in known else line)
            continue
        if not text or NAMES.match(line):
            res.append(line)
            continue
        if ALIGN.match(line):                   # it belongs to the label behind it
            (aligns if ends else res).append(line)
            continue
        m = LABEL.match(line)
        rest = m.group(2) if m else s
        name = m.group(1) if m and m.group(1)[0] != "." else None
        gone = name in cut
        if name and (ends or gone):
            if gone:
                if not ends:
                    sys.exit("nasm_split: %s: %s can't be cut: the code before it runs into it" % (src, name))
                found.add(name)
                res.append("[section .text.%s.cut progbits alloc exec nowrite align=1]\n%s:\n jmp tie_absent\n" % (name, name))
            seen[name] = seen.get(name, -1) + 1
            now = ".text.%s%s" % (name, ".%d" % seen[name] if seen[name] else "")
            known.add(now)
            res.append("[section %s progbits alloc exec nowrite align=1]\n" % now)
            res += aligns
            aligns = []
            if not gone:
                res.append(line)
            elif rest:
                res.append(" %s\n" % rest)
        else:
            res += aligns
            aligns = []
            res.append(line)
        if m:
            ends = False
        if rest:
            w = rest.split()
            if w[0].lower() in PREFIX and len(w) > 1:
                w = w[1:]
            ends = w[0].lower() in ENDS and not DATA.match(rest)
    res += aligns
    if found and "tie_absent" not in seen:
        res.insert(0, "[extern tie_absent]\n")
    return res, found


def main(args):
    cut, keep = {}, None
    while args and args[0].startswith("--"):
        if args[0] == "--cut":
            cut = cuts(args[1])
        elif args[0] == "--keep":
            keep = args[1]
        else:
            sys.exit(__doc__)
        args = args[2:]
    try:
        o = args.index("-o")
        out = args[o + 1]
    except (ValueError, IndexError):
        sys.exit("nasm_split: nasm's -o OBJECT is missing")
    rest = args[1:o] + args[o + 2:]
    src = [a for a in rest if a.endswith((".asm", ".i", ".s")) and not a.startswith("-") and os.path.isfile(a)]
    if len(src) != 1:
        sys.exit("nasm_split: one source at a time: " + " ".join(args))
    with tempfile.TemporaryDirectory() as d:
        i, j = os.path.join(d, "whole.i"), keep or os.path.join(d, "split.i")
        r = subprocess.run([args[0], "-E"] + rest + ["-o", i]).returncode
        if r:
            return r
        with open(i, encoding="utf-8", errors="surrogateescape") as f:
            text, found = split(f, cut, src[0])
        for name in cut:
            if name not in found:
                sys.exit("nasm_split: %s has no function %s to cut" % (src[0], name))
        with open(j, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.writelines(text)
        return subprocess.run([args[0]] + [j if a == src[0] else a for a in rest] + ["-o", out]).returncode


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
