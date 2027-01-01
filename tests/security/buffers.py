#!/usr/bin/env python3
"""buffers.py [--list] [--self-test] -- every buffer that a GPU engine writes, NVIDIA's, AMD's or the Mac's, has a line that says whose it is and what keeps a write inside.

  card_memory.txt   each place in the op runtime's sources that asks for card memory (a call of fam_alloc), and in the ARM64 engine's (ALLOC, ALLOC2):
                    by its label; in tie-metal's (ops_alloc) by metal: and the variable or field that keeps the place
  host_memory.txt   each array of the engines' own memory (.bss: resb and the like, .skip, .zerofill)

A new buffer without a line stops the build, and so does a line whose buffer is gone.  What the lines say is held by tests on the SASS emulator:
scripts/gpu/test_left.py (what is scratch is written over before each pass) and scripts/gpu/test_edges.py (each launch stays inside, at every
context), scripts/gpu/test_amd_left.py for the V710, and on a Mac gpu/metal/tests/shapes_test.py and after_test.py.  --list: the places, as the sources have them.  Python's standard library only."""
import fnmatch
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(os.path.dirname(HERE))
RUNTIME = ["gpu/bm/runtime/ops/prog.asm", "gpu/bm/runtime/ops/*.inc", "gpu/bm/runtime/ops/encoders/qmd3*", "gpu/bm/kernels/sm86/*", "gpu/bm/kernels/gfx1[012]/ops_pack.asm"]
METAL = ["gpu/metal/*.s"]
HOST = ["gpu/bm/*.asm", "gpu/bm/*.inc", "gpu/bm/linux/*", "gpu/bm/runtime/ops/*.asm", "gpu/bm/runtime/ops/*.inc", "gpu/bm/runtime/ops/encoders/qmd3*", "gpu/bm/kernels/sm86/*", "gpu/vfio/*.asm",
        "gpu/arm64/*.s", "gpu/arm64/*.inc", "gpu/spark/nvrm.s", "gpu/spark/say.s", "gpu/spark/start.s",
        "gpu/bm/runtime/ops/encoders/pm4*", "gpu/bm/kernels/gfx1[012]/ops_pack.asm", "gpu/bm/amd/*.asm", "gpu/vfio/amd/*.asm", "gpu/vfio/amd/*.inc"] + METAL
KINDS = {"card": {"code", "weights", "table", "host", "state", "copy", "scratch", "join"}, "host": {"load", "call", "pass", "place", "request"}}
LABEL = re.compile(r"^\s*(\.?[A-Za-z_][\w.$]*):")
ALLOC = re.compile(r"^\s*(?:\.?[\w$]+:)?\s*(?:call|jmp)\s+fam_alloc\b")
NASM = re.compile(r"^\s*(\.?[A-Za-z_][\w.]*):?\s+res[bwdqo]\s+([^;]+?)\s*(?:;.*)?$")
ZEROS = re.compile(r"^\s*(\.?[A-Za-z_][\w.]*):?\s+times\s+([^;]+?)\s+d[bwdq]\s+0\s*(?:;.*)?$")        # one in .data, in front of the others (rules/jumps.py)
FILL = re.compile(r"^\s*\.zerofill\s+__DATA\s*,\s*__bss\s*,\s*([\w.$]+)\s*,\s*(.+?)\s*,\s*\d+\s*(?://.*)?$")
MAC_ALLOC = re.compile(r"^\s*bl\s+ops_alloc\b")
KEPT = re.compile(r"^\s*(?:\d+:)?\s*(?:(?:adrp|LADR)\s+\w+,\s*(\w+)|str\s+x\w+,\s*\[x\w+,\s*#((?:AR|OC)_\w+)\])")
FIELD = re.compile(r"^RQ_(?:FIELD|FRONT|WORKER) (\w+), (\w+)$")      # a field of a request's record (gpu/bm/reader_rules.inc); 1, 2, 4 or 8 bytes are a variable
GAS = re.compile(r"^\s*([A-Za-z_][\w.]*):\s+\.(?:skip|space)\s+([^/]+?)\s*(?://.*)?$")


def read(patterns, tree=None):
    if tree is not None:
        return {f: t for f, t in tree.items() if any(fnmatch.fnmatch(f, p) for p in patterns)}
    out = {}
    for p in patterns:
        for f in sorted(glob.glob(os.path.join(TOP, p))):
            if os.path.isfile(f) and f.endswith((".asm", ".inc", ".s")):
                with open(f, errors="replace") as g:
                    out[os.path.relpath(f, TOP)] = g.read()
    return out


def card(tree=None):
    """{site: [where]}: a call of fam_alloc by the label before it, a local one with its function's name, as nm has it"""
    out = {}
    for f, text in read(RUNTIME, tree).items():
        whole = local = ""
        for n, line in enumerate(text.split("\n"), 1):
            m = LABEL.match(line)
            if m:
                whole, local = (whole, whole + m[1]) if m[1][0] == "." else (m[1], m[1])
            if ALLOC.match(line):
                out.setdefault(local, []).append("%s:%d" % (f, n))
    for f, text in read(METAL, tree).items():
        lines = text.split("\n")
        for n, line in enumerate(lines, 1):
            if MAC_ALLOC.match(line):
                kept = next((m[1] or m[2] for m in map(KEPT.match, lines[n:n + 14]) if m), "")
                out.setdefault("metal:" + (kept or "line %d" % n), []).append("%s:%d" % (f, n))
    return out


def host(tree=None):
    """{(file, name): where} of the arrays: one item is a variable, and no array"""
    out = {}
    for f, text in read(HOST, tree).items():
        for n, line in enumerate(text.split("\n"), 1):
            gas = f.startswith(("gpu/arm64/", "gpu/spark/", "gpu/metal/"))
            m = (GAS if gas else NASM).match(line) or (FILL if gas else ZEROS).match(line)
            if m and m[2].strip() not in ("1",) + (("4", "8") if gas else ()):
                out[f, m[1]] = "%s:%d" % (f, n)
            m = FIELD.match(line)
            if m and m[2] not in ("1", "2", "4", "8"):
                out[f, m[1]] = "%s:%d" % (f, n)
    return out


def table(name, kind, fields):
    """the lines of a list: [(number, fields)], and what is wrong with them"""
    out, bad = [], []
    with open(os.path.join(HERE, name)) as f:
        for n, line in enumerate(f, 1):
            if not line.strip() or line.startswith("#"):
                continue
            p = [x.strip() for x in line.split("|")]
            where = p[1 if kind == "card" else 2] if len(p) == fields else None
            if len(p) != fields or not all(p) or where not in KINDS[kind]:
                bad.append("%s:%d: %d fields, none empty, one of them %s" % (name, n, fields, ", ".join(sorted(KINDS[kind]))))
            else:
                out.append((n, p))
    return out, bad


def check(tree=None, cards=None, hosts=None):
    """what is wrong, a line each"""
    lines, bad = table("card_memory.txt", "card", 5)
    known = {p[0]: n for n, p in cards or lines}
    sites = card(tree)
    bad += ["%s: card memory without a line in card_memory.txt: %s" % (w[0], s) for s, w in sorted(sites.items()) if s not in known]
    bad += ["card_memory.txt:%d: nothing asks for memory at %s any more" % (n, s) for s, n in sorted(known.items()) if s not in sites and tree is None]
    lines, more = table("host_memory.txt", "host", 4)
    bad += more
    arrays, used = host(tree), set()
    for (f, name), where in sorted(arrays.items()):
        hit = [n for n, p in hosts or lines if p[0] == f and any(fnmatch.fnmatchcase(name, x) for x in p[1].split())]
        used |= {(n, x) for n, p in hosts or lines if p[0] == f for x in p[1].split() if fnmatch.fnmatchcase(name, x)}
        if not hit:
            bad.append("%s: an array without a line in host_memory.txt: %s" % (where, name))
        elif len(hit) > 1:
            bad.append("host_memory.txt:%d: %s of %s has a line before" % (hit[1], name, f))
    if tree is None:
        bad += ["host_memory.txt:%d: %s has no array %s any more" % (n, p[0], x) for n, p in lines for x in p[1].split() if (n, x) not in used]
    return bad


def self_test():
    """a buffer put into the sources, of each kind and in each engine, is found; a variable and a comment aren't buffers"""
    wrong = []
    for what, f, text, want in (("card memory in a new function", "gpu/bm/runtime/ops/new.inc", "new_alloc:\n    mov edi,4096\n    call fam_alloc\n", 1),
                                ("card memory behind a local label", "gpu/bm/kernels/sm86/new_args.inc", "a_new:\n.mem:\n    jmp fam_alloc ; all\n", 1),
                                ("an array of the host's", "gpu/bm/new.inc", "section .bss\ng_last: resb 4096 ; the last request's\n", 1),
                                ("one of them in .data", "gpu/bm/new.inc", "g_env: times QE_SIZE db 0 ; the host's\n", 1),
                                ("one without a colon", "gpu/vfio/new.asm", "g_last resq MAX_SLOTS\n", 1),
                                ("one of the ARM64 engine's", "gpu/arm64/new.s", "g_last:  .skip 64 * 8   // ids\n", 1),
                                ("an array of tie-metal's", "gpu/metal/new.s", "        .zerofill __DATA,__bss,g_last,(MAX * 8),3    // ids\n", 1),
                                ("GPU memory of tie-metal's", "gpu/metal/new.s", "        bl      ops_alloc\n        LADR    x1, g_new\n", 1),
                                ("an array of the V710's driver", "gpu/vfio/amd/new.inc", "g_last: resb 64\n", 1),
                                ("a variable of tie-metal's", "gpu/metal/new.s", "        .zerofill __DATA,__bss,g_one,8,3\n", 0),
                                ("an array in a request's record", "gpu/bm/new.inc", "RQ_FIELD g_last, 64\n", 1),
                                ("a variable in one", "gpu/bm/new.inc", "RQ_FIELD g_one, 8\n", 0),
                                ("a variable", "gpu/bm/new.inc", "g_one: resq 1\n; call fam_alloc\n", 0)):
        got = check({f: text})
        if (len(got) > 0) != bool(want):
            wrong.append("%s: %s" % (what, got or "not found"))
    return wrong


def main():
    if "--list" in sys.argv:
        for s, w in sorted(card().items()):
            print("card  %-28s %s" % (s, " ".join(w)))
        for (f, n), w in sorted(host().items()):
            print("host  %-28s %s" % (n, w))
        return 0
    bad = check()
    if "--self-test" in sys.argv:
        bad += ["the check's own test: " + x for x in self_test()]
    for x in bad:
        print("buffers: " + x)
    print("buffers: %d places that ask for card memory, %d arrays of the host's%s" % (len(card()), len(host()), ": ok" if not bad else "; %d WRONG" % len(bad)))
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
