#!/usr/bin/env python3
"""start_order.py [--objdump CMD] ENGINE=ELF .. [programs=] [--show] -- nothing is asked of a part of an engine before the start has come to it.

An engine starts by one step after another: the options, the processor, the threads, the model, the driver, the kept prompts.  A step that reads what a later
one sets gets the zero that stands there until then, and goes on: a table without entries, no threads, a driver that nobody opened.  From the linked program
itself (with its symbols), for each root of START below: which variables each call in it reads and sets, with all that it calls in turn, in the order of the
code.  Red is a variable that is read in one step and first set in a later one.  KNOWN has those that are right so, with the reason.

What it doesn't see: calls through a register, a value that is right in one order of two branches alone, and a variable whose address is taken (that counts
as set).  objdump's text of x86-64 and ARM64, so that one program reads every engine's."""
import argparse
import bisect
import glob
import os
import re
import subprocess
import sys
import tempfile

# ENGINE: where it begins, the functions that belong to its start as if they stood there, and what it calls when it's over
START = {
    "ops": ("ops_entry", (), None),
    "x86-64": ("_start", ("worker_main",), "w_send|w_send_tx"),
    "arm64": ("_start", ("worker_main",), "w_send|w_send_tx"),
    "spark": ("_start", ("needs", "ways", "ready", "served", "worker_main"), "w_send|w_send_tx"),
    "nvidia": ("_start", ("lv_entry", "lv_main"), "send_ready"),
    "amd": ("_start", ("lv_entry", "lv_main"), "send_ready"),
    "mac": ("_main", ("worker_main",), "w_send"),
}
# ENGINE, ENGINE | VARIABLE, or STEP > FUNCTION, .. | why it may be read before it's set
KNOWN = """
arm64 | tp_init > tp_work | the threads' own loop stands in tp_init: it works once a job has been counted up, which tp_run does behind the job's fields
x86-64 | km_n | 0 and 1 are one cache for each slot (jbe), and until km_init has made more a slot has its own alone
spark | ops_many | 0 says that a chunk isn't one of a single row, which is right while the kernels are looked up (ops_as_chunk sets it for a prompt)
spark | g_mem_how | what gpu_open takes for itself is asked of the driver in its ordinary way, 0; the engine's way comes behind it
ops | pick_program > eval, eval_scalars > eval, check_file > eval, plan_tensors > place, size_context > eval | an expression of a graph program; which words it may have where is WORDS, below
ops | steer_ask > ops_row_in | is there a kernel for it: no activation is asked for, so there is none to look up
ops | tok_init > tok_q35_read | how many tokens the head writes: 0 until then, and not compared (tokenizer_init .size_ok)
mac | g_plepath | set from the environment where no option has set it
"""
# The graph programs' expressions (gpu/bm/runtime/ops/opg.inc), as tests/opdump.py writes them: the words that stand for something the start finds out, and
# the lines that have been read by then.  The first word of a line: what it may ask for; every other line is read when all is known
WORDS = r"\b(L|B|V|WTS|MAXSEQ|EXACT|CHUNK|DRAFT|STEER|SERVES)\b"
BY_THEN = {"requires": (), "u32": ("EXACT",), "f32": ("EXACT",), "check": ("EXACT",), "tensor": ("EXACT",), "ltensor": ("EXACT", "L"),
           "context": ("EXACT", "L", "WTS", "MAXSEQ", "DRAFT", "STEER", "SERVES")}
OPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gpu", "bm", "runtime", "ops")
LABEL = re.compile(r"^([0-9a-f]+) <(.+)>:$")
LINE = re.compile(r"^ *([0-9a-f]+):\s*\t([a-z][a-z0-9.]*)(?:[ \t]+(.*))?$")
ENDS = {"call", "bl", "ret", "jmp", "b", "br", "ud2", "udf", "hlt", "brk", "int3"}
PADDING = {"nop", "nopw", "nopl", "cs", "data16", "xchg"}
ONLY_READ = {"cmp", "test", "bt", "ucomiss", "comiss", "ucomisd", "comisd", "vucomiss", "vcomiss", "vptest", "ptest", "push", "jmp", "call"}


class Program:
    def __init__(self, objdump, elf):
        run = lambda *a: subprocess.run(list(a), check=True, capture_output=True, text=True).stdout.split("\n")
        self.data, self.where, self.code, self.after, self.sums, last = [], {}, {}, {}, {}, None
        for line in run(re.sub("objdump$", "nm", objdump), "-n", elf):
            p = line.split()
            if len(p) == 3 and p[1] in "bB":
                self.data.append((int(p[0], 16), p[2]))
        if not self.data:
            sys.exit("FAIL %s: a program without symbols" % elf)
        self.starts, at = [a for a, _ in self.data], None
        with open(elf, "rb") as f:
            intel = ["-M", "intel"] if f.read(20)[18:] == b"\x3e\0" else []       # (e_machine: x86-64)
        for line in run(objdump, "-d", "--no-show-raw-insn", *intel, elf):
            m = LABEL.match(line)
            if m:
                if "." not in m[2] or at is None:       # (f.x is a place in f)
                    at = m[2]
                    while at in self.code:              # two files have a function of that name
                        at += "'"
                    self.after[last], self.code[at] = at, []
                    last = at
                self.where[int(m[1], 16)] = at
                continue
            m = LINE.match(line)
            if m and at:
                self.code[at].append((int(m[1], 16), m[2], m[3] or ""))

    def variable(self, address):
        i = bisect.bisect_right(self.starts, address) - 1
        return self.data[i][1] if i >= 0 else None

    def events(self, f):
        """(address, kind, name) of each call "c", read "r" and set "w" in a function, in the order of its code"""
        page = {}
        for a, op, args in self.code[f]:
            if op == "call" or op[0] == "j" or op in ("bl", "b", "cbz", "cbnz", "tbz", "tbnz") or op.startswith("b."):
                m = re.search(r"(?:^|, )(?:0x)?([0-9a-f]+) <", args)
                g = self.where.get(int(m[1], 16)) if m else None
                if g and g != f:
                    yield a, "c", g
                if m:
                    continue
            m = re.search(r"# (?:0x)?([0-9a-f]+)", args)
            if "rip" in args and m:
                g = self.variable(int(m[1], 16))
                if g:
                    goal = args.split(",")[0]
                    if op == "lea":
                        yield a, "w", g
                    elif "[" not in goal or op in ONLY_READ:
                        yield a, "r", g
                    else:
                        if not re.match(r"v?mov|set|vextract|v?p?extr", op):
                            yield a, "r", g
                        yield a, "w", g
                continue
            w = [x.strip() for x in args.split("//")[0].split(",")]
            if op == "adrp":
                page[w[0]] = int(w[1].split()[0], 16)
                continue
            m = re.search(r"\[(x\d+)(?:, #(0x[0-9a-f]+|\d+))?\]", args)
            if op == "add" and len(w) == 3 and w[1] in page and w[2].startswith("#"):
                g = self.variable(page[w[1]] + int(w[2][1:], 0))
                if g:
                    yield a, "w", g
            elif m and m[1] in page:
                g = self.variable(page[m[1]] + int(m[2] or "0", 0))
                if g:
                    yield a, "w" if op.startswith("st") else "r", g
            if w and w[0].replace("w", "x", 1) in page and not op.startswith(("st", "cmp", "cbz", "cbnz", "tb")):
                page.pop(w[0].replace("w", "x", 1), None)

        code = [x for x in self.code[f] if x[1] not in PADDING]
        if code and code[-1][1] not in ENDS and self.after.get(f):          # it runs on into the next one (behind a call it doesn't: that one ends the program)
            yield code[-1][0], "c", self.after[f]

    def sums_of(self, f):
        """what a function and all that it calls read before they set it, with the way to the place, and what they set"""
        if f not in self.sums:
            self.sums[f] = ({}, set())                  # (a function that calls itself: nothing more)
            reads, sets = {}, set()
            for a, kind, g in self.events(f):
                if kind == "c":
                    r, s = self.sums_of(g)
                    for x, way in r.items():
                        if x not in sets:
                            reads.setdefault(x, (g,) + way)
                    sets |= s
                elif kind == "r" and g not in sets:
                    reads.setdefault(g, ("%x" % a,))
                elif kind == "w":
                    sets.add(g)
            self.sums[f] = reads, sets
        return self.sums[f]

    def steps(self, root, inside, end):
        """the events of the start: a root's, and in the place of a call to a function of `inside` that one's own"""
        for a, kind, g in self.events(root):
            if kind == "c" and end and re.fullmatch(end, g):
                yield a, "end", g
                return
            if kind == "c" and g in inside:
                for x in self.steps(g, inside, end):
                    yield x
                    if x[1] == "end":
                        return
            else:
                yield a, kind, g

    def early(self, root, inside, end):
        """[(variable, the step that reads it, the way there, the step that sets it)], and how many steps there are"""
        read, was_set, out, n = {}, set(), [], 0
        for a, kind, g in self.steps(root, inside, end):
            if kind == "end":
                break
            step = g if kind == "c" else "%x" % a
            n += kind == "c"
            r, s = self.sums_of(g) if kind == "c" else ({g: ()}, ()) if kind == "r" else ({}, (g,))
            for x in s:
                if x not in was_set:
                    out += [(x, *y, step) for y in read.get(x, ())]
                was_set.add(x)
            for x, way in r.items():
                if x not in was_set:
                    read.setdefault(x, []).append((step, way))
        return out, n


def programs():
    """a word in a graph program's expression that is read before the start knows it"""
    bad, seen = 0, set()
    with tempfile.TemporaryDirectory() as d:
        for src in sorted(glob.glob(OPS + "/families/*.asm")):
            name = os.path.basename(src)[:-4]
            with open(src) as f:
                if '%include "opg.inc"' not in f.read():
                    continue
            subprocess.run(["nasm", "-f", "bin", "-I" + OPS + "/", "-I" + OPS + "/families/", "-o", d + "/p", src], check=True)
            for line in subprocess.run([sys.executable, "-B", OPS + "/tests/opdump.py", d + "/p"], check=True, capture_output=True, text=True).stdout.split("\n"):
                first, _, rest = line.strip().partition(" ")
                if first not in BY_THEN:
                    continue
                seen.add(first)
                for word in sorted(set(re.findall(WORDS, re.sub('"[^"]*"', "", rest))) - set(BY_THEN[first])):
                    print("FAIL %s: %s is asked for before the start knows it: %s" % (name, word, line.strip()[:160])); bad += 1
    print("%s the graph programs' expressions" % ("FAIL" if bad else "ok  "))
    if seen != set(BY_THEN):
        print("FAIL no program has a line %s" % ", ".join(sorted(set(BY_THEN) - seen))); bad += 1
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--objdump", default="objdump"); ap.add_argument("--show", action="store_true"); ap.add_argument("engines", nargs="+")
    a = ap.parse_args()
    sys.setrecursionlimit(100000)
    known = [[x.split(", ") for x in line.split(" | ")[:2]] for line in KNOWN.strip().split("\n") if line and not line.startswith("#")]
    bad, seen = 0, {}
    for it in a.engines:
        engine, elf = it.split("=", 1)
        if engine == "programs":
            bad += programs()
            continue
        p, used = Program(a.objdump, elf), seen.setdefault(engine, set())
        for root in [START[engine][0]]:
            if root not in p.code:
                print("FAIL %s: no %s in it" % (engine, root)); bad += 1
                continue
            found, steps = p.early(*START[engine])
            names = [{x[0], " > ".join((x[1],) + x[2][:1])} for x in found]
            wrong = [x for x, a in zip(found, names) if not any(engine in e and a & set(n) for e, n in known)]
            used |= set().union(*names)
            for x, reader, way, setter in wrong if not a.show else found:
                print("%s %s: %s is read in %s (%s), and first set in %s, a later step" % ("FAIL" if (x, reader, way, setter) in wrong else "ok  ", engine, x, reader, " > ".join(way), setter))
            bad += len(wrong)
            print("%s %s, %s: %d steps, %d variables" % ("FAIL" if wrong or steps < 10 else "ok  ", engine, root, steps, len(p.data)))
            bad += steps < 10
    for engine, used in seen.items():
        for n in sorted({n for e, names in known if engine in e for n in names} - used):
            print("FAIL %s: %s is known as read early, and isn't any more" % (engine, n)); bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
