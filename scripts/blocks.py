#!/usr/bin/env python3
"""blocks.py -- which pieces of a program ran: the places for scripts/guard_run.c's -c, and what it says of them.

A piece is an instruction that something jumps to, or that comes behind a jump or a call, or a name: whoever came to each of them has been in
every branch.  Only the code whose names stand in the source files given counts.  As a program:

  blocks.py PROGRAM OUT SOURCE..      writes the places to OUT
  blocks.py PROGRAM OUT --hit [N]     after a run: how many of each name's pieces ran, those with the most that didn't first (N names)"""
import bisect
import os
import re
import subprocess
import sys

TOOL = os.environ.get("TOOL", "")
NAME = re.compile(r"^\s*([A-Za-z_][\w.$]*):", re.M)


def names_in(sources):
    out = set()
    for s in sources:
        with open(s, errors="replace") as f:
            out |= set(NAME.findall(f.read()))
    return out


def names_of(program):
    """[(address, name)] of a program's code, names without a dot"""
    s = [x.split() for x in subprocess.run([TOOL + "nm", program], capture_output=True, text=True, check=True).stdout.split("\n")]
    return sorted((int(x[0], 16), x[2]) for x in s if len(x) == 3 and x[1] in "tT" and "." not in x[2])


def places(program, sources):
    """the addresses at which the pieces of the sources' code begin"""
    want, names = names_in(sources), names_of(program)
    d = subprocess.run([TOOL + "objdump", "-d", "--no-show-raw-insn", program], capture_output=True, text=True, check=True).stdout
    code, targets, behind = [], set(), False
    for line in d.split("\n"):
        m = re.match(r"^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$", line)
        if not m:
            continue
        a, op, rest = int(m[1], 16), m[2], m[3]
        code.append(a)
        if behind:
            targets.add(a)
        jump = op.startswith(("j", "call", "ret", "loop")) or op in ("b", "bl", "blr", "br", "cbz", "cbnz", "tbz", "tbnz") or op.startswith("b.")
        behind = jump
        t = re.search(r"(?:^|\s|,)(?:0x)?([0-9a-f]+)\s+<", rest) if jump else None
        if t:
            targets.add(int(t[1], 16))
    code, at = set(code), [a for a, _ in names]
    targets |= {a for a, n in names if n in want}
    out = []
    for a in sorted(targets & code):
        i = bisect.bisect_right(at, a) - 1
        if i >= 0 and any(n in want for x, n in names[max(i - 3, 0):i + 1] if x == at[i]):
            out.append(a)
    return out


def write(program, out, sources):
    p = places(program, sources)
    with open(out, "w") as f:
        f.write("".join("%x\n" % a for a in p))
    return len(p)


def ran(program, out, hits=None):
    """({name: [pieces, those that ran]}); hits: addresses, else what OUT.hit has"""
    with open(out) as f:
        p = [int(x, 16) for x in f]
    if hits is None:
        with open(out + ".hit") as f:
            hits = {int(x, 16) for x in f}
    names, r = names_of(program), {}
    at = [a for a, _ in names]
    for a in p:
        x = r.setdefault(names[bisect.bisect_right(at, a) - 1][1], [0, 0])
        x[0] += 1
        x[1] += a in hits
    return r


def main():
    a = sys.argv[1:]
    if len(a) < 3:
        sys.exit(__doc__)
    if a[2] != "--hit":
        print("%d places" % write(a[0], a[1], a[2:]))
        return
    r = ran(a[0], a[1])
    print("%d of %d pieces ran" % (sum(x[1] for x in r.values()), sum(x[0] for x in r.values())))
    for n, x in sorted(r.items(), key=lambda y: y[1][1] - y[1][0])[:int(a[3]) if len(a) > 3 else 20]:
        if x[0] > x[1]:
            print("  %-28s %d of %d" % (n, x[1], x[0]))


if __name__ == "__main__":
    main()
