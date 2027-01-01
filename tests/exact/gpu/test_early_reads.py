#!/usr/bin/env python3
"""test_early_reads.py -- no instruction of a kernel that TIE ships for NVIDIA cards reads a register or a predicate before it is there: sm86
(Ampere, Ada), sm120 (Blackwell, and the DGX Spark, whose engine has these kernels), sm90 (Hopper) and sm70 (Volta), as they are built, ours and
upstream's.

scripts/gpu/early_reads.py says why, and mends upstream's objects at the build.  Here:

  before     upstream's sum over the experts' outputs, as it comes, reads its loop's predicate 8 cycles after the comparison: found
  mended     the mending changes nothing but stalls, upwards, and the yield form that goes with one above 11
  linked     no such place is left in the objects that are linked, nor in the pack's own kernels, on any way through the code
  decoder    every instruction is one that the search can read: its operands' places are those of its opcode
  planted    a stall of one of our own kernels taken away, for a register and for a predicate, on each kind of card: found

  test_early_reads.py [ISA ..]   after scripts/gpu/ops.sh, ops_sm120.sh, ops_sm90.sh and ops_sm70.sh (make test-gpu-early-reads)
Exit status 1 if one of them doesn't hold."""
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import test_fmnmx_imm  # noqa: E402,F401  (the paths of the tools)
import early_reads as E  # noqa: E402
import elfimg  # noqa: E402

GPU = os.path.join(ROOT, "build", "gpu")
SM86 = ("sm86/dense/build/kernels_sm86.o", "sm86/qwen35-moe/build/kernels.o", "sm86/multi-arch/build/kernels_sm86.o", "sm86/multi-arch/build/kernels_moe.o")
BUILDS = {"sm86": ("ops", SM86), "sm120": ("ops_sm120", SM86[:2]), "sm90": ("ops_sm90", SM86[:2]), "sm70": ("ops_sm70", ("sm70/dense/build/kernels_sm70.o",))}
# (multi-arch: SM86 code in every build, refused on the other two)
bad = []


def check(name, ok, info=""):
    print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "  " + info if info else ""), flush=True)
    if not ok:
        bad.append(name)


def line(code, starts, k, v):
    return "%s reads %s of %s %d cycles after it, needs %d" % (E.names(starts, k[1]), "a predicate" if k[2] else "a register", E.names(starts, k[0]), v[0], v[1])


def mended(path):
    """what fix() changed in the object: [] or what it may not change"""
    was = path + ".was"
    shutil.copy(path, was)
    n = E.fix(path)
    a, b = open(was, "rb").read(), open(path, "rb").read()
    (data, _), wrong = elfimg.load(was), []
    base = E.rodata_at(a)
    if len(a) != len(b) or a[:base] != b[:base] or a[base + len(data):] != b[base + len(data):]:
        wrong.append("changed outside the kernels")
    for pc in range(0, len(data) - 15, 16):
        x, y = (int.from_bytes(f[base + pc:base + pc + 16], "little") for f in (a, b))
        if x != y and ((x ^ y) & ~(31 << 105) or not x >> 105 & 15 < y >> 105 & 15 or y >> 105 & 15 > 11 and y >> 109 & 1):
            wrong.append("%#x" % pc)
    return n, wrong


def planted(code, starts, arch):
    """{predicate?: found} with one stall of the pack's own kernels taken away: the first place where that makes a reader early"""
    out = {}
    for pred in (True, False):
        for a, name in starts:
            if not name.startswith("k_x_") or pred in out:
                continue
            ends = [x for x, _ in starts if x > a]
            mine = [pc for pc in code if a <= pc < (ends[0] if ends else 1 << 40)]
            here = {pc: code[pc] for pc in mine}
            for pc in mine:
                c = here[pc].control
                if c.stall < 4:
                    continue
                here[pc].control = replace(c, stall=1)
                got = E.early(here, starts, arch)
                here[pc].control = c
                if any(k[2] == pred for k in got):
                    out[pred] = "%s without the stall of %s" % (next(line(code, starts, k, v) for k, v in got.items() if k[2] == pred), E.names(starts, pc))
                    break
    return out


def main():
    isas = sys.argv[1:] or list(BUILDS)
    if "sm86" in isas:
        with tempfile.TemporaryDirectory() as tmp:
            sm86 = os.path.join(tmp, "sm86")
            shutil.copytree(os.path.join(ROOT, "00-engine", "kernels", "sm86"), sm86, ignore=shutil.ignore_patterns("build"))
            subprocess.run(["make", "-s", "-C", sm86 + "/multi-arch", "build/kernels_moe.o"], check=True)
            path = sm86 + "/multi-arch/build/kernels_moe.o"
            _, code, starts = E.load(path, "sm86")
            before = E.early(code, starts, "sm86")
            check("upstream's sum over the experts: its loop's branch reads the predicate 8 cycles after the comparison",
                  any(k[2] and v[0] == 8 and E.names(starts, k[1]).startswith("k_moe_scatter_add+") and code[k[1]].name == "BRA" for k, v in before.items()))
            n, wrong = mended(path)
            _, code, starts = E.load(path, "sm86")
            check("mended: %d stalls raised, nothing else" % n, n and not wrong and not E.early(code, starts, "sm86"), " ".join(wrong[:3]))

    for isa in isas:
        build, objs = BUILDS[isa]
        arch = "sm120" if isa == "sm90" else isa
        for obj in [os.path.join(build + "-src", "00-engine", "kernels", o) for o in objs] + [os.path.join(build, "ops_pack.o")]:
            _, code, starts = E.load(os.path.join(GPU, obj), arch)
            left = E.early(code, starts, arch)
            check("%-5s %s: %d kernels, %d instructions" % (isa, "ours" if obj.endswith("ops_pack.o") else obj.split("kernels/", 1)[1].replace("build/", ""), len(starts), len(code)),
                  code and not left, "; ".join(line(code, starts, k, v) for k, v in sorted(left.items())[:3]))
        got = planted(code, starts, arch)
        check("%-5s a stall of ours taken away: found for a predicate and for a register" % isa, len(got) == 2, "; ".join(got.values()))
    print("test_early_reads: %s" % ("%d FAILED" % len(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
