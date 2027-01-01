#!/usr/bin/env python3
"""net_fuzz.py -- the places in the images' code that a jump leads to, for net_fuzz.c, and what of them a run has reached.

  net_fuzz.py blocks PROGRAM MAP OBJDUMP > FILE     MAP: the linker's (-Map), for which part of the program is the images'
  net_fuzz.py reached PROGRAM MAP REACHED           by object; REACHED: DIR/reached of net_fuzz
"""
import bisect
import collections
import re
import subprocess
import sys


def parts(map_file):
    """[(from, to, object)] of the .text of the images' objects, which the Makefile names net_fuzz.NAME.o"""
    out, t = [], open(map_file, errors="replace").read()
    for m in re.finditer(r"^ \.text\S*\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+\S*net_fuzz\.(\w+)\.o$", t, re.M):
        a, n = int(m[1], 16), int(m[2], 16)
        if n:
            out.append((a, a + n, m[3]))
    return sorted(out)


def blocks(program, map_file, objdump):
    where = parts(map_file)
    if not where:
        sys.exit("no object of the images in " + map_file)
    starts = [a for a, _, _ in where]

    def ours(a):
        k = bisect.bisect_right(starts, a) - 1
        return k >= 0 and a < where[k][1]
    begins, leads, after = set(), set(), False
    lines = subprocess.run([objdump, "-d", "--no-show-raw-insn", "-j", ".text", program], capture_output=True, text=True, check=True).stdout.split("\n")
    for line in lines:
        m = re.match(r"\s*([0-9a-f]+):\s+(\S+)\s*(.*)", line)
        if not m:
            continue
        a, op, args = int(m[1], 16), m[2], m[3]
        if op.startswith(".") or op in ("(bad)", "udf"):    # (data)
            after = False
            continue
        begins.add(a)
        if after:
            leads.add(a)
        jump = re.match(r"(j\w+|call|b|bl|b\.\w+|cbn?z|tbn?z)$", op)
        after = bool(jump) and op not in ("jmp", "b")
        to = re.search(r"\b(?:0x)?([0-9a-f]{5,})\b(?: <[^>]*>)?$", args)
        if jump and to:
            leads.add(int(to[1], 16))
    return sorted(a for a in leads & begins if ours(a))


def main():
    if sys.argv[1] == "blocks":
        print("\n".join("%x" % a for a in blocks(*sys.argv[2:5])))
        return
    where, n = parts(sys.argv[3]), collections.Counter()
    missed = collections.defaultdict(list)
    for line in open(sys.argv[4]):
        a, hit = line.split()
        a = int(a, 16)
        o = next(x[2] for x in where if x[0] <= a < x[1])
        n[o, "all"] += 1
        n[o, "hit"] += hit == "1"
        if hit != "1":
            missed[o].append(a)
    names, lines = [], subprocess.run(["nm", "-n", sys.argv[2]], capture_output=True, text=True, check=True).stdout.split("\n")
    for x in lines:
        x = x.split()
        if len(x) == 3 and x[1] in "tT" and not x[2].startswith("$"):
            names.append((int(x[0], 16), x[2]))
    for _, _, o in where:
        print("%-10s %5d of %5d places" % (o, n[o, "hit"], n[o, "all"]))
        by = collections.Counter(names[bisect.bisect_right(names, (a, "~")) - 1][1].split(".")[0] for a in missed[o])
        print("           not reached: " + ", ".join("%s %d" % x for x in by.most_common(14)))


if __name__ == "__main__":
    main()
