#!/usr/bin/env python3
"""stallfix.py HAZARDS: raise the stall counts the audit asks for in the exact
kernels' sources (gpu/bm/kernels/sm86/exact_*.inc). HAZARDS holds the audit's
lines ("KERNEL[.label]+OFF at ADDR (NAME): Rn read D cycle(s) early"): the
instruction before each such read gets D more cycles of stall (every source
line that emits it: a macro's line for all its uses). A tool for the kernels'
authors; the audit is the check."""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
P = os.path.join(ROOT, "gpu", "bm", "kernels", "sm86")
D = os.path.join(ROOT, "00-engine", "kernels", "sm86", "dense")
FILES = ["exact_kernels.inc", "exact_gemm.inc", "exact_attn.inc", "exact_cv.inc", "exact_math.inc"]


def listing():
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "k.asm"), "w") as f:
        f.write('bits 64\n%include "sass_sm86.inc"\n%include "q4k/sass_q4k_ext.inc"\n')
        for x in FILES[:4]:
            f.write('%%include "%s"\n' % x)
    subprocess.run(["nasm", "-f", "bin", "-I" + D + "/", "-I" + D + "/q4k/", "-I" + P + "/", "-l", d + "/k.lst",
                    "-o", d + "/k.bin", d + "/k.asm"], check=True)
    labels, src_at = {}, {}
    glob = None
    last_src = None
    for line in open(d + "/k.lst", errors="replace"):
        m = re.match(r"\s*\d+\s+([0-9A-F]{8})?\s*([0-9A-F]+)?\s*(<\d+>)?\s?(.*)$", line.rstrip("\n"))
        if not m:
            continue
        off, data, _, text = m.groups()
        t = text.strip()
        lm = re.match(r"^([.A-Za-z_][\w.]*):", t)
        if lm and off is None:
            name = lm.group(1)
            if not name.startswith("."):
                glob = name
            pending_label = name if not name.startswith(".") else glob + name
            labels.setdefault("__pending__", []).append(pending_label)
            continue
        if off is not None and data and t.startswith("dq"):
            o = int(off, 16)
            for lab in labels.pop("__pending__", []):
                labels[lab] = o
            if o % 16 == 0:
                src_at[o] = last_src
            continue
        if re.match(r"^(S_|X)[A-Z0-9_]+\s", t) and not re.search(r"%[0-9]", t):
            last_src = t.split(";")[0].rstrip()
    return labels, src_at


def bump(text, d):
    def add(m):
        return "%s%d)" % (m.group(1), min(15, int(m.group(2)) + d))
    def yld(t):
        # a stall above 11 only with yield (what ptxas emits)
        m = re.search(r"CTRL_(ALU|WAIT)\((?:[^()]*?,\s*)?(\d+)\)", t)
        if m and int(m.group(2)) > 11:
            t = t.replace("CTRL_ALU(", "CTRL_YLD(").replace("CTRL_WAIT(", "CTRL_WAIT_YLD(")
        return t
    for pat in (r"(CTRL_ALU\()(\d+)\)", r"(CTRL_YLD\()(\d+)\)", r"(CTRL_(?:WR|RD|WAIT|WR_WAIT|RD_WAIT|WAIT_YLD)\([^()]*?,\s*)(\d+)\)"):
        if re.search(pat, text):
            return yld(re.sub(pat, add, text, count=1))
    if re.search(r",\s*XC\b", text):
        return yld(re.sub(r",\s*XC\b", ", CTRL_ALU(%d)" % min(15, 6 + d), text, count=1))
    return None


def main():
    labels, src_at = listing()
    want = {}
    for line in open(sys.argv[1]):
        m = re.match(r"(\S+?)\+0x([0-9a-f]+) at \S+ \((\S+)\): R\d+ read (\d+) cycle", line)
        if m:
            d = int(m.group(4))
        else:
            # a predicate: "predicate Pn read X cycles after it was set" (13)
            # or "guard Pn set X cycles before (needs N)"
            m = re.match(r"(\S+?)\+0x([0-9a-f]+) at \S+ \((\S+)\): (?:predicate P\d read (\d+) cycles after"
                         r"|guard P\d set (\d+) cycles before \(needs (\d+)\))", line)
            if not m:
                continue
            d = 13 - int(m.group(4)) if m.group(4) else int(m.group(6)) - int(m.group(5))
        lab, off = m.group(1), int(m.group(2), 16)
        if lab not in labels:
            print("no label", lab)
            continue
        a = labels[lab] + off - 16
        s = src_at.get(a)
        if s is None:
            print("no source for", lab, hex(off))
            continue
        if s.startswith("S_BRA") or s.startswith("S_EXIT"):
            print("before a branch target:", line.strip())
            continue
        want[s] = max(want.get(s, 0), d)
    lines = {f: open(os.path.join(P, f)).read().split("\n") for f in FILES}
    for s, d in want.items():
        rx = re.compile(r"^\s*" + r"\s*".join(re.escape(x) for x in s.split()) + r"(\s*(;.*)?)$")
        hit = 0
        for f in FILES:
            for i, ln in enumerate(lines[f]):
                m = rx.match(ln)
                if m:
                    code = ln[:len(ln) - len(m.group(1))]
                    new = bump(code, d)
                    if new:
                        lines[f][i] = new + m.group(1)
                        hit += 1
        print("%s %-70s +%d" % ("ok " if hit else "?? ", s, d))
    for f in FILES:
        open(os.path.join(P, f), "w").write("\n".join(lines[f]))


if __name__ == "__main__":
    main()
