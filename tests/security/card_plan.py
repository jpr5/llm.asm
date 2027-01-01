#!/usr/bin/env python3
"""card_plan.py [--list] [--self-test] -- who has which part of the card's memory and of its address space, in the no-OS NVIDIA drivers.

card_plan.txt has the drivers' fixed places: a line each, by the drivers' own names, so a number that changes there changes here.
  space NAME SIZE                  a space, and where it ends
  SPACE | what | start | bytes     a part of it.  No two parts of one space may meet, and none may pass its end
  = DRIVER | what | a | b          two numbers that have to be the same
  maps DRIVER FILE                 each piece of the computer's memory that FILE maps for the card (address, buffer, pages) is as large as the
                                   buffer, and is one of the driver's parts
  names FILE PREFIX ...            every %define of FILE that starts so has to be in some line: a new place doesn't stay unseen
What is given out while the driver runs (the card's memory by regions, the pool of the computer's) isn't here: gpu/bm/tests/lying_card.py
has that.  Python's standard library only."""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(os.path.dirname(HERE))
UP = "00-engine/baremetal/"
SOURCES = {"ga10x": [UP + "state.inc", UP + "drivers/nvidia_ga10x/ga10x_m2.inc", "gpu/bm/nvidia/gsp.inc"],
           "gb20x": [UP + "drivers/nvidia_gb20x/bmb_m2.inc", UP + "drivers/nvidia_gb20x/gb20x_eh.inc", "gpu/bm/gb20x/cc/gb20x_cc_defs.inc", "gpu/bm/gb20x/cc/gb20x_cc.inc",
                     "gpu/bm/gb20x/cc/gb20x_cc_work.inc"]}
DEFINE = re.compile(r"^\s*%define\s+([A-Za-z_]\w*)\s+([^;]+?)\s*(?:;.*)?$", re.M)
BUFFER = re.compile(r"^\s*([A-Za-z_]\w*):\s+res([bwdq])\s+([^;]+?)\s*(?:;.*)?$", re.M)
MAPS = re.compile(r"mov rdi,(\w+)\s*\n\s*lea rsi,\[(\w+)\][^\n]*\n\s*mov edx,(\d+)")
NAME = re.compile(r"\b[A-Za-z_]\w*\b")


def text(name, tree):
    if name in tree:
        return tree[name]
    with open(os.path.join(TOP, name), errors="replace") as f:
        return f.read()


class Numbers:
    """what the names of a driver's sources stand for; a buffer's name is its size in bytes"""

    def __init__(self, files, tree):
        self.of, self.unit = {}, {"b": 1, "w": 2, "d": 4, "q": 8}
        for f in files:
            t = text(f, tree)
            for m in DEFINE.finditer(t):
                self.of.setdefault(m[1], m[2])
            for m in BUFFER.finditer(t):
                self.of.setdefault(m[1], "(%s)*%d" % (m[3], self.unit[m[2]]))

    def value(self, e, deep=0):
        if deep > 20:
            raise ValueError("%s goes round in a circle" % e)

        def one(m):
            if m[0] not in self.of:
                raise ValueError("no number has the name %s" % m[0])
            return "(%d)" % self.value(self.of[m[0]], deep + 1)

        e = re.sub(r"0x[0-9a-fA-F]+", lambda m: str(int(m[0], 16)), e)
        e = NAME.sub(one, e)
        if not re.fullmatch(r"[\d\s()+*<>&|~/-]+", e):
            raise ValueError("not a number: %r" % e)
        return eval(e.replace("//", "/").replace("/", "//"), {"__builtins__": {}})      # digits and signs alone


def check(tree=None, show=False):
    """-> what is wrong"""
    tree, wrong, spaces, parts, used = tree or {}, [], {}, {}, set()
    num = {d: Numbers(f, tree) for d, f in SOURCES.items()}
    lines = [(n, l.strip()) for n, l in enumerate(text("tests/security/card_plan.txt", tree).split("\n"), 1) if l.strip() and l.strip()[0] != "#"]
    names, maps = [], []
    for n, line in lines:
        where = "card_plan.txt:%d" % n
        try:
            if line.startswith("names "):
                names.append((where, line.split()[1:]))
                continue
            if line.startswith("maps "):
                maps.append((where, *line.split()[1:]))
                continue
            if line.startswith("space "):
                _, name, size = line.split(None, 2)
                spaces[name] = num[name.split(".")[0]].value(size)
                parts[name] = []
                used |= set(NAME.findall(size))
                continue
            space, what, a, b = (x.strip() for x in line.split("|"))
            used |= set(NAME.findall(a + " " + b))
            if space[0] == "=":
                d = num[space[1:].strip()]
                if d.value(a) != d.value(b):
                    wrong.append("%s: %s: %s is %#x, %s is %#x" % (where, what, a, d.value(a), b, d.value(b)))
                continue
            d = num[space.split(".")[0]]
            parts[space].append((d.value(a), d.value(b), what, where))
        except (ValueError, KeyError) as e:
            wrong.append("%s: %s" % (where, e))
    for space, ps in parts.items():
        end, before = 0, "the start"
        for a, size, what, where in sorted(ps):
            if show:
                print("%-12s %#14x %#12x  %s" % (space, a, size, what))
            if size <= 0:
                wrong.append("%s: %s has %d bytes" % (where, what, size))
            if a < end:
                wrong.append("%s: %s: %s begins at %#x, and %s ends at %#x" % (where, space, what, a, before, end))
            if a + size > end:
                end, before = a + size, what
        if end > spaces[space]:
            wrong.append("%s: %s ends at %#x, behind the space's end, %#x" % (space, before, end, spaces[space]))
    for where, driver, name in maps:
        found = MAPS.findall(text(name, tree))
        if len(found) != text(name, tree).count("mov ecx,2\n    mov r8d,1\n    call m2_map_pages_4k"):
            wrong.append("%s: %s maps memory in a way that this program doesn't read" % (where, name))
        for at, buffer, pages in found:
            size = 4096 * int(pages)
            if num[driver].value(buffer) != size:
                wrong.append("%s: %#x bytes are mapped of %s, which has %#x" % (name, size, buffer, num[driver].value(buffer)))
            if not any((num[driver].value(at), size) == p[:2] for s, ps in parts.items() if s.split(".")[0] == driver for p in ps):
                wrong.append("%s: %#x bytes at %s aren't a part in card_plan.txt" % (name, size, at))
    for where, (name, *prefixes) in names:
        have = [m[1] for m in DEFINE.finditer(text(name, tree)) if m[1].startswith(tuple(prefixes))]
        if not have:
            wrong.append("%s: %s has no such name" % (where, name))
        wrong += ["%s: %s isn't in card_plan.txt: whose is that place?" % (name, x) for x in have if x not in used]
    return wrong


# a mistake each, in the sources or in the lines: what check() has to say something about
CC, M2 = "gpu/bm/gb20x/cc/gb20x_cc.inc", UP + "drivers/nvidia_ga10x/ga10x_m2.inc"
MISTAKES = [("two places of the copy channel meet", CC, "%define S_TAKEN (CC_AREA+0x4b00)", "%define S_TAKEN (CC_AREA+0x4a90)"),
            ("the launch channel's queue lies on the other's pushbuffers", CC, "%define P_NEXT 0x6000", "%define P_NEXT 0x5000"),
            ("the staging's tags pass its end", "gpu/bm/gb20x/cc/gb20x_cc_defs.inc", "%define W_PIECES 8 ", "%define W_PIECES 2000 "),
            ("a place that nobody has written down", CC, "%define S_USERD ", "%define S_NEW (CC_AREA+0x4c00)\n%define S_USERD "),
            ("the card's memory begins on the test page", "gpu/bm/nvidia/gsp.inc", "%define VRAM_VA_BASE    0x0000002100000000", "%define VRAM_VA_BASE    0x0000002000100000"),
            ("the pushbuffer's pages lie on the descriptors'", M2, "%define M2_VA_PB                        0x0000001000020000", "%define M2_VA_PB                        0x0000001000028000"),
            ("more is mapped than the buffer has", UP + "state.inc", "m2_lmem_buf:    resb 65536", "m2_lmem_buf:    resb 32768"),
            ("and more than was written down", M2, "lea rsi,[m2_pb_buf]\n    mov edx,16 ", "lea rsi,[m2_pb_buf]\n    mov edx,17 "),
            ("the engine's pushbuffers reach the counts behind them", UP + "drivers/nvidia_gb20x/gb20x_eh.inc", "%define EH_SLOTS 32", "%define EH_SLOTS 64")]


def main():
    args = sys.argv[1:]
    if args not in ([], ["--list"], ["--self-test"]):
        sys.exit(__doc__)
    wrong = check(show=args == ["--list"])
    for w in wrong:
        print(w)
    if args == ["--self-test"]:
        for what, name, a, b in MISTAKES:
            t = text(name, {})
            if t.count(a) != 1:
                sys.exit("card_plan.py: %s changed: %r" % (name, a))
            found = check({name: t.replace(a, b)})
            print("%-60s %s" % (what, "seen: " + found[0] if found else "NOT SEEN"))
            if not found:
                wrong.append(what)
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
