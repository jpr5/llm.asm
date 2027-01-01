#!/usr/bin/env python3
"""No system call before there is a system: python3 early_calls.py OBJDUMP image.elf ..
(a GPU image has no system call at all, and that is said)

The no-OS images read their model file while the firmware still runs the machine (engine_load).  The engine's
Linux calls (svc, syscall) are answered by linux_abi only after that, and before it the firmware stops the machine
at one.  So from engine_load no way may lead to a function that makes one: what the loader wants to know of the
system it asks through a function that the platform gave it, or didn't (loader.s: ld_enough, ld_room).

It follows calls, jumps, what runs on into the next label, and every function whose address is taken on the way.
Functions out of tables of addresses in the data aren't followed: rules/jumps.txt has those by name.
"""
import bisect
import re
import subprocess
import sys

ROOT = "engine_load"
LABEL = re.compile(r"^([0-9a-f]+) <(.+)>:$")
LINE = re.compile(r"^ *([0-9a-f]+):\t([a-z][a-z0-9.]*)(?:[ \t]+(.*))?$")
# FUNCTION: (what it leads to that isn't followed, "" for a call of its own; why that way isn't taken so early)
KNOWN = {
    "q8_rt_init": ({"", "sys_openat_ro", "sys_close"}, "ARM64: the CPU's name is read from a file only where the caller gives none; engine_load gives la_midr's"),
    "q4_kernel_set": ({"q8i_scratch"}, "ARM64: for the kernels' own test programs (q8_test_mode), which are no image"),
    "q8_kernel_set": ({"q8i_scratch"}, "the same"),
    "mode_settle.two": ({"write_cstr", "sys_exit_group"}, "x86-64: the second call of two that differ; engine_load's is the first"),
}
ENDS = {"ret", "b", "br", "jmp", "ud2", "hlt", "eret", "retq", "jmpq"}


def graph(dump):
    """[(address, name)], {label's number: numbers it leads to}, {number: address of its first system call}"""
    labels, code = [], []
    for line in dump:
        m = LABEL.match(line)
        if m:
            labels.append((int(m[1], 16), m[2]))
            code.append([])
            continue
        m = LINE.match(line)
        if m and labels:
            code[-1].append((int(m[1], 16), m[2], m[3] or ""))
    starts, to, calls = [a for a, _ in labels], {}, {}

    def at(address):
        i = bisect.bisect_right(starts, address) - 1
        return i if i >= 0 and code[i] and address <= code[i][-1][0] else None

    for i, lines in enumerate(code):
        out, page = set(), {}
        for a, op, args in lines:
            if op in ("svc", "syscall"):
                calls.setdefault(i, a)
            words = args.split("//")[0].split(",")
            goal = None
            if op == "adrp":
                page[words[0].strip()] = int(words[1].split()[0], 16)
            elif op == "add" and len(words) == 3 and words[1].strip() in page and words[2].strip().startswith("#"):
                goal = page[words[1].strip()] + int(words[2].strip()[1:], 16)
            elif op.startswith("lea"):
                m = re.search(r"# (?:0x)?([0-9a-f]+)", args)
                goal = int(m[1], 16) if m else None
            else:
                m = re.search(r"(?:^|[ ,])(?:0x)?([0-9a-f]+) <", args)
                goal = int(m[1], 16) if m else None
            if goal is not None and at(goal) is not None:
                out.add(at(goal))
        if lines and lines[-1][1] not in ENDS and i + 1 < len(code):
            out.add(i + 1)
        to[i] = out - {i}
    return labels, to, calls


def look(name, dump, left):
    labels, to, calls = graph(dump)
    names = {n: i for i, (_, n) in enumerate(labels)}
    if ROOT not in names:
        print("FAIL %s: no %s in it: an image without symbols, or another program" % (name, ROOT))
        return 1
    if not calls:
        print("ok   %s: no system call in %d labels" % (name, len(labels)))
        return 0
    came, todo, bad = {names[ROOT]: None}, [names[ROOT]], 0
    while todo:
        i = todo.pop(0)
        label = re.sub("^m[fx]_", "", labels[i][1])
        known = KNOWN.get(label, (set(), ""))[0]
        if i in calls and "" not in known:
            way, k = [], i
            while k is not None:
                way.append(labels[k][1])
                k = came[k]
            print("FAIL %s: a system call before the engine's calls are answered: %s" % (name, " < ".join(way)))
            bad += 1
            continue
        if known:                               # (one name for several: a build with two modes has each kernel's file twice, one with one mode has less of it)
            left.setdefault(label, set(known)).difference_update({labels[k][1] for k in to[i]} | ({""} if i in calls else set()))
        for k in sorted(to[i]):
            if k not in came and labels[k][1] not in known:
                came[k] = i
                todo.append(k)
    print("%s %s: %d of %d labels run before the firmware is left, %d faults" % ("FAIL" if bad else "ok  ", name, len(came), len(labels), bad))
    return bad


def main():
    bad, left = 0, {}
    for elf in sys.argv[2:]:
        bad += look(elf, subprocess.run([sys.argv[1], "-d", "--no-show-raw-insn", elf], check=True, capture_output=True, text=True).stdout.split("\n"), left)
    for label, gone in left.items():
        if gone:
            print("FAIL %s leads to %s in none of them: its line in KNOWN is out of date" % (label, ", ".join(sorted(g or "a call of its own" for g in gone))))
            bad += 1
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
