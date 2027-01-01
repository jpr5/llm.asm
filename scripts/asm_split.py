#!/usr/bin/env python3
"""The GNU assembler with a section for each function, so that the linker can leave out what an image never calls.

  asm_split.py [--cut FILE] AS ARGS...    AS ARGS as they are, on copies of the source and what it includes

C compilers call it -ffunction-sections.  In the copies a new section starts at a label, where the instruction
before it never goes on to the next one (ret, b, br, eret): then nothing falls from one section into another, and
the linker keeps their order.  Everything else stays word for word.  Without --gc-sections the linked code is the same.

--cut FILE: functions that this image can't reach, one a line, "symbol  why" (FILE.s:.Lname: a piece of one).  A call to one ends in tie_absent
(it stops the machine and says so); its own code has no caller then, and the linker drops it with all that only it calls.
"""
import os
import re
import subprocess
import sys
import tempfile

LABEL = re.compile(r"\s*([A-Za-z_.$\\][\w.$\\@()]*|\d+):(?!=)")
ENDS = {"ret", "b", "br", "eret"}
NORETURN = {"sys_exit_group", "plat_exit", "plat_fatal", "plat_no_mem"}        # bl to one of these is an end, too
ALIGN = (".balign", ".align", ".p2align")
QUIET = {".size", ".type", ".global", ".globl", ".local", ".hidden", ".equ", ".set", ".ltorg", ".pool", ".arch", ".arch_extension", ".purgem", ".weak",
         ".unreq", ".error", ".warning"}


def plain(line, inside):
    """a line without its comments, and whether a /* goes on"""
    out = ""
    i = 0
    while i < len(line):
        if inside:
            j = line.find("*/", i)
            if j < 0:
                return out, True
            i, inside = j + 2, False
        elif line.startswith("/*", i):
            i, inside = i + 2, True
        elif line.startswith("//", i):
            break
        elif line[i] == '"':
            j = i + 1
            while j < len(line) and line[j] != '"':
                j += 2 if line[j] == "\\" else 1
            out += line[i:j + 1]
            i = j + 1
        else:
            out += line[i]
            i += 1
    return ("" if out.lstrip().startswith("#") else out), inside


class Split:
    def __init__(self, dirs, cut):
        self.dirs, self.cut, self.tag = dirs, cut, ""
        self.macros, self.functions, self.quiet, self.n, self.found = {}, set(), set(), 0, set()     # quiet: macros that write nothing
        self.text, self.ends, self.name, self.ifs, self.aligns = True, True, ".text", [], []
        self.stack, self.dead = [], False       # dead: this section began with a function that is cut

    def last(self, op, word, arg):
        return op in ENDS or op == "bl" and arg.split()[0] in NORETURN or self.macros.get(word, False)

    def find(self, name):
        for d in [""] + self.dirs:
            if os.path.isfile(os.path.join(d, name)):
                return os.path.join(d, name)
        return None

    def section(self, label, aligns=True):
        self.n += 1
        self.name = ".text.%s" % (re.sub(r"[^\w.]", "_", label) if not label.startswith("\\") else "m") + ".%d%s" % (self.n, self.tag)
        return '\t.section %s,"ax",%%progbits\n' % self.name + ("".join(self.aligns) if aligns else "")

    def file(self, path):
        """the copy of one source; includes are put in where they stand, since they share the state"""
        res = []
        inside = False
        macro = None                            # [name, first is a label, last statement ends]
        rept = []
        with open(path, encoding="utf-8", errors="surrogateescape") as f:
            lines = f.readlines()
        res.append('# 1 "%s"\n' % path)
        for no, line in enumerate(lines, 1):
            code, inside = plain(line.rstrip("\n"), inside)
            rest, labels = code, []
            while True:
                m = LABEL.match(rest)
                if not m:
                    break
                labels.append(m.group(1))
                rest = rest[m.end():]
            words = rest.split(None, 1)
            op = words[0].lower() if words else ""
            arg = words[1] if len(words) > 1 else ""
            if arg.startswith(".req"):          # a register's other name
                op = ".set"
            if macro is not None:                       # its body stays as it is
                if macro[1] is None and (labels or op and op != ".endm" and op not in QUIET and op not in ALIGN):
                    macro[1] = bool(labels) and "\\" in labels[0]
                if op == ".macro":
                    macro[3] += 1
                elif op == ".endm":
                    macro[3] -= 1
                    if macro[3] == 0:
                        self.macros[macro[0]] = macro[2] and macro[4] == 0
                        if macro[1]:                    # it writes a function of its own
                            self.functions.add(macro[0])
                        elif macro[1] is None:
                            self.quiet.add(macro[0])
                        macro = None
                elif labels:
                    macro[2] = False
                    if words:
                        macro[2] = self.last(op, words[0], arg)
                elif op.startswith((".if", ".rept", ".irp")):
                    macro[4] += 1                       # (not followed: what comes after it has to end by itself)
                elif op in (".endif", ".endr"):
                    macro[4] -= 1
                    macro[2] = False
                elif op and op not in QUIET:
                    macro[2] = self.last(op, words[0], arg)
                res.append(line)
                continue
            if op == ".macro":
                macro = [arg.split()[0].rstrip(","), None, False, 1, 0]
                res.append(line)
                continue
            if op in (".rept", ".irp", ".irpc"):
                rept.append(self.ends)
            elif op == ".endr":
                self.ends = rept.pop() and self.ends    # (it can be there no times at all)
            if op == ".include":
                p = self.find(arg.strip().strip('"'))
                if p is None:
                    res.append(line)
                    continue
                res += self.file(p)
                res.append('# %d "%s"\n' % (no + 1, path))
                continue
            if op.startswith(".if"):
                self.ifs.append([self.ends, True, False])
            elif op in (".else", ".elseif"):
                t = self.ifs[-1]
                t[1] = t[1] and self.ends
                t[2] = t[2] or op == ".else"
                self.ends = t[0]
            elif op == ".endif":
                t = self.ifs.pop()
                self.ends = self.ends and t[1] and (t[2] or t[0])
            named = [x for x in labels if not x.isdigit()]
            if self.text and named and not rept:
                here = os.path.basename(path) + ":"
                gone = [x for x in named if x in self.cut or here + x in self.cut]
                if self.ends or gone:
                    if gone and not self.ends and not self.dead:
                        sys.exit("%s:%d: %s can't be cut: the code before it runs into it" % (path, no, gone[0]))
                    if gone:
                        x = gone[0]
                        self.found.add(x if x in self.cut else here + x)
                        res.append(self.section(x + ".cut", False) + "%s:\tb\ttie_absent\n" % x)
                        line = re.sub(r"^\s*" + re.escape(x) + ":", "", line)
                    self.dead = bool(gone)
                    res.append(self.section(named[0]) + '# %d "%s"\n' % (no, path))
                    self.aligns = []
                    self.ends = False
            if words and words[0] in self.functions and self.text and self.ends and not labels and not rept:
                self.dead = False
                res.append(self.section(re.split(r"[\s,]", arg)[0]) + '# %d "%s"\n' % (no, path))
                self.aligns = []
            if self.aligns and op not in ALIGN and (labels or op and op not in QUIET):
                res += self.aligns                      # no section starts here: they belong where they were
                self.aligns = []
            if labels and self.text:
                self.ends = False
            if op in (".text", ".data", ".bss", ".section", ".pushsection", ".popsection", ".previous"):
                if op == ".pushsection":
                    self.stack.append(self.text)
                elif op == ".popsection":
                    self.text = self.stack.pop()
                if op in (".text", ".data", ".bss", ".section"):
                    was = self.text
                    self.text = op == ".text" or (op == ".section" and arg.startswith(".text") and "." not in arg.split(",")[0].strip()[5:])
                    if self.text and not was:
                        res.append('\t.section %s,"ax",%%progbits\n' % self.name)
                        continue
                    if self.text:
                        res.append("\n")
                        continue
            elif op == ".size" and re.search(r"\.\s*-", arg):
                res.append("\n")                        # the section says how long it is
                continue
            elif op in ALIGN:
                if self.text and self.ends:
                    self.aligns.append(line)            # it is the next function's
                    res.append("\n")
                    continue
            elif self.text and op and not op.startswith((".if", ".else", ".endif")) and op not in QUIET and op != ".endr" and words[0] not in self.quiet:
                self.ends = self.last(op, words[0], arg)
            res.append(line)
        return res


def cuts(path):
    res = {}
    with open(path) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                w = line.split(None, 1)
                res[w[0]] = w[1].strip() if len(w) > 1 else ""
    return res


def main(args):
    cut, args_cut = {}, ""
    if args[0] == "--cut":
        args_cut = args[1]
        cut, args = cuts(args_cut), args[2:]
    src = [a for a in args if a.endswith((".s", ".S")) and os.path.isfile(a)]
    if len(src) != 1:
        sys.exit("asm_split.py: one source at a time: " + " ".join(args))
    dirs = [a[2:] for a in args if a.startswith("-I") and len(a) > 2]
    s = Split(dirs, cut)
    out = os.path.basename(args[args.index("-o") + 1]).split(".")[0] if "-o" in args else ""
    if out != os.path.basename(src[0]).split(".")[0]:
        s.tag = "." + out                       # one source, several objects (matmul's mx and mf): told apart by name
    text = "".join(s.file(src[0]))
    if s.found:                                 # so that a name that no source has can be noticed
        with open(args_cut + ".found", "a") as f:
            f.write("".join(x + "\n" for x in sorted(s.found)))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, os.path.basename(src[0]))
        with open(p, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.write(text)
        if os.environ.get("ASM_SPLIT_KEEP"):
            os.makedirs(os.environ["ASM_SPLIT_KEEP"], exist_ok=True)
            with open(os.path.join(os.environ["ASM_SPLIT_KEEP"], src[0].replace("/", "_")), "w", encoding="utf-8", errors="surrogateescape") as f:
                f.write(text)
        return subprocess.run([p if a == src[0] else a for a in args]).returncode


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
