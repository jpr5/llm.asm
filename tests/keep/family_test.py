#!/usr/bin/env python3
"""family_test.py: what may be done with a family of models is one list for both CPU engines (shared/family_rules.inc), and a family that
has no line in it can do nothing: one request at a time, nothing kept of its prompts, no rows copied.  This machine's fm_can and
one_at_a_time, cut out of the engine's source, with every number that a loader may give a family, and more.  And each family that the loaders
know has a line.  Needs nasm and ld, or as and ld (a Mac: clang)."""
import ctypes
import os
import platform
import re
import subprocess
import sys
import tempfile

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
text = lambda *p: open(os.path.join(TOP, *p)).read()


def main():
    rules = text("shared", "family_rules.inc")
    n = {k: int(v) for k, v in re.findall(r"^KP_RULE (\w+), +(\d+)$", rules, re.M)}
    order = ["COMMON", "GEMMA", "GPTOSS", "INKLING", "DEEPSEEK"]
    arm, mac = platform.machine() in ("aarch64", "arm64"), platform.system() == "Darwin"
    asm, src = ("aarch64", "transformer.s") if arm else ("shared", "transformer.asm"), ""
    code = text(*asm)
    # what the loaders of both CPUs write into g_gm_on
    known = {int(x) for f in ("gguf.asm", "gguf_ds.inc") for x in re.findall(r"mov +qword \[rel g_gm_on\], (\d+)", text("shared", f))}
    bad = []
    if len(known) < 4 or max(known) >= n["FM_N"] or n["FM_N"] != len(order):
        bad.append("the loaders know the families %s, family_rules.inc has numbers up to %d" % (sorted(known), n["FM_N"] - 1))
    if arm:
        part = code[code.index("        .global fm_can\n"):code.index("        .size one_at_a_time")]
        table = re.search(r"^fm_tab:.*$", code, re.M)[0]
        addr = (".macro ADDR r, s\n adrp \\r, \\s@PAGE\n add \\r, \\r, \\s@PAGEOFF\n.endm\n" if mac else ".macro ADDR r, s\n adrp \\r, \\s\n add \\r, \\r, :lo12:\\s\n.endm\n")
        nums = "".join(".equ %s, %d\n" % x for x in n.items())
        pub = "".join(".global %s\n%s: b %s\n" % (("_" if mac else "") + "t_" + f, ("_" if mac else "") + "t_" + f, f) for f in ("fm_can", "one_at_a_time"))
        src = addr + nums + ".text\n.balign 4\n" + pub + part + table + "\n.data\n.balign 8\n" + "".join(".global %s\n%s: .quad 0\n" % (("_" + v,) * 2 if mac else (v, v)) for v in ()) \
            + "g_gm_on: .quad 0\ng_q4_on: .quad 0\n.text\n.balign 4\n" + "".join(".global %s\n%s: ADDR x9, %s\n str x0, [x9]\n ret\n" % (p + "set_" + v, p + "set_" + v, "g_" + v) for p in ["_" if mac else ""] for v in ("gm_on", "q4_on"))
        src = "\n".join(x for x in src.split("\n") if not mac or not x.strip().startswith((".type", ".size")))
    else:
        part = code[code.index("global fm_can\nfm_can:\n"):code.index("; kv_fits(rbx = context")]
        src = "bits 64\ndefault rel\n%define Q35B 0\n%define PREFILL_BATCHED 1\n" + "".join("%%define %s %d\n" % x for x in n.items()) + "section .text\n" + part.replace("global fm_can", "global fm_can:function").replace(
            "global one_at_a_time", "global one_at_a_time:function") + "global set_gm_on:function\nset_gm_on: mov [rel g_gm_on], rdi\n ret\nsection .data\ng_gm_on: dq 0\n"
    with tempfile.TemporaryDirectory() as d:
        s, o, lib = (os.path.join(d, x) for x in ("f.s", "f.o", "f.so"))
        with open(s, "w") as f:
            f.write(src)
        if mac:
            subprocess.run(["clang", "-dynamiclib", "-o", lib, s], check=True)
        else:
            subprocess.run((["as"] if arm else ["nasm", "-Werror", "-f", "elf64"]) + ["-o", o, s], check=True)
            subprocess.run(["ld", "-shared", "-z", "noexecstack", "-o", lib, o], check=True)
        so = ctypes.CDLL(lib)
        can, one = (so.t_fm_can, so.t_one_at_a_time) if arm else (so.fm_can, so.one_at_a_time)
        so.set_gm_on.argtypes = [ctypes.c_uint64]
        for number in list(range(40)) + [255, 256, 1 << 32, (1 << 64) - 1]:
            want = n["FAM_" + order[number]] if number < len(order) else 0
            so.set_gm_on(number)
            got = can() & 0xffffffff, one() & 0xffffffff
            if got != (want, int(not want & n["FM_SEVERAL"])):
                bad.append("family %d: fm_can %d, not %d; one at a time %d" % (number, got[0], want, got[1]))
        so.set_gm_on(0)
        if arm:
            so.set_q4_on(1)
            if can() != n["FAM_QWEN4"] or one() != 1:
                bad.append("Qwen4: fm_can %d" % can())
    for x in bad:
        print("FAIL", x)
    print("family_test: %s" % ("%d wrong" % len(bad) if bad else "ok, %d families, and none without a line can do anything" % n["FM_N"]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
