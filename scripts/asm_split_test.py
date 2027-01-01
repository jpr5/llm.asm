#!/usr/bin/env python3
"""asm_split.py against the assembler alone: the same instructions in the same order, on every source of the ARM64
images; and what --cut does and refuses.  Needs an ARM64 assembler and objdump (AS, OBJDUMP).

  python3 scripts/asm_split_test.py
"""
import glob
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AS = os.environ.get("AS", "as")
OBJDUMP = os.environ.get("OBJDUMP", "objdump")
NM = os.environ.get("NM", "nm")
SPLIT = [sys.executable, os.path.join(ROOT, "scripts/asm_split.py")]
FLAGS = ["-march=armv8.2-a+dotprod+lse", "-Iaarch64/baremetal/platform", "-Iaarch64", "-Ishared"]


def code(obj):
    """an object's instructions without addresses and names, in the order of its sections; padding left out"""
    t = subprocess.run([OBJDUMP, "-d", "--no-show-raw-insn", obj], stdout=subprocess.PIPE, text=True, check=True).stdout
    res = []
    for l in t.split("\n"):
        m = re.match(r"\s*[0-9a-f]+:\t(.*)$", l)
        if m:
            i = re.sub(r"\s*(//.*|<.*)$", "", m.group(1))
            i = re.sub(r"^((?:b|bl|b\.\w+|cbn?z|tbn?z|adrp?|ldr\s+\w+,)\s.*?)(?:0x)?[0-9a-f]+$", r"\1", i)
            if not i.startswith(("nop", "udf", ".")):    # (constants of ldr =N stand behind each section)
                res.append(i.strip())
    return res


def main():
    os.chdir(ROOT)
    bad = n = 0
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "exact_version.inc"), "w") as f:
            f.write('        .ascii  "0"\n')
        a, b = os.path.join(d, "a.o"), os.path.join(d, "b.o")
        os.chdir(ROOT)
        sources = sorted(glob.glob("aarch64/*.s") + glob.glob("aarch64/baremetal/platform/*.s") + glob.glob("aarch64/baremetal/engine/*.s"))
        parts = {m for s in sources for m in re.findall(r'^\s*\.include\s+"([^"]+)"', open(s, encoding="utf-8").read(), re.M)}
        sources = [s for s in sources if os.path.basename(s) not in parts]        # (one that another source includes isn't assembled by itself)
        if len(sources) < 20:
            sys.exit("asm_split_test: only %d sources found" % len(sources))
        for s in sources:
            more = FLAGS + ["-I" + d] + (["--defsym", "BM_TLS=1"] if s.endswith("/tls.s") else [])
            for sym in ([[]] if not s.endswith("/matmul.s") else [["--defsym", "A64_EXACT=1", "--defsym", "A64_DUAL=1"],
                        ["--defsym", "A64_EXACT=0", "--defsym", "Q8_RTSEL=1", "--defsym", "A64_DUAL=1"]]):
                subprocess.run([AS] + more + sym + [s, "-o", a], check=True)
                subprocess.run(SPLIT + [AS] + more + sym + [s, "-o", b], check=True)
                x, y = code(a), code(b)
                n += len(x)
                if x != y:
                    bad += 1
                    i = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
                    print("FAIL %s: %d instructions, split %d; first difference at %d: %s | %s" % (s, len(x), len(y), i, x[i:i + 1], y[i:i + 1]))
        # --cut
        src, cut = os.path.join(d, "t.s"), os.path.join(d, "cut")
        with open(src, "w") as f:
            f.write("        .text\n        .macro NUM n, v\n        .equ \\n, \\v\n        .endm\n        NUM ONE, 1\n        .if 0\n        .error \"no\"\n        .endif\none:    mov x0, #1\n        ret\ntwo:    mov x0, #2\nthree:  mov x0, #3\n        ret\n"
                    "        .global four\nfour:   bl two\n        bl one\n        ret\n")
        for names, ok in (("one", True), ("two", True), ("three", False), ("two\nthree", True)):
            with open(cut, "w") as f:
                f.write(names + "\n")
            r = subprocess.run(SPLIT + ["--cut", cut, AS, src, "-o", b], stderr=subprocess.PIPE, text=True)
            t = subprocess.run([NM, b], stdout=subprocess.PIPE, text=True).stdout if r.returncode == 0 else ""
            if (r.returncode == 0) != ok or ok and "U tie_absent" not in t or not ok and "can't be cut" not in r.stderr:
                bad += 1
                print("FAIL --cut %s: %d %s" % (names.split(), r.returncode, r.stderr.strip()))
    print("%d instructions compared; %s" % (n, "%d FAILED" % bad if bad else "all ok"))
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
