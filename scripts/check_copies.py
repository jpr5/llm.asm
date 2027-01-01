#!/usr/bin/env python3
"""check_copies.py [--self-test] -- numbers that a tool or a test has a copy of are still the source's.

A copy that the source left behind makes a test look at the wrong place: it goes red for nothing, or stays green for
nothing.  A new copy is a line here; better is a tool that reads the source itself, as gpu/vfio/state_test.py does.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPS, EQU = "gpu/bm/runtime/ops/", r"\.equ\s+%s,\s*(\w+)"
DEF = r"^%%define\s+%s\s+(\w+)"
# the copy's file, its names, the source, what finds a number there (%s: the name), the names there
COPIES = [
    ("gpu/vfio/fail_test.py", "OP_QUANT PE_BCLASS PB_MANY PE_SIZE", OPS + "ops.inc", DEF, None),
    ("tests/exact/gpu/test_packregs.py", "PE_SIZE PE_KERNEL PE_REGS", OPS + "ops.inc", DEF, None),
    ("scripts/gpu/cut.py", "NONE ANY", OPS + "ops.inc", DEF, "WT_NONE WT_ANY"),
    ("gpu/vfio/state_test.py", "BLOCK IDS", OPS + "prog.asm", r"^alloc_forms:(?:.*\n)+?.*?%s,?(\w+)", r"mov\s+edi lea\s+rcx,\[rax\+"),
    ("scripts/gpu/xemu/replay.py", "STATE_BLOCK", OPS + "prog.asm", r"^alloc_forms:(?:.*\n)+?.*?%s,(\w+)", r"mov\s+edi"),
    ("scripts/gpu/xemu/replay.py", "CODE_ROOM", OPS + "encoders/qmd3.asm", r"^%%define\s+%s\s+\(PF_BATCH \+ (\w+)\)", None),
    ("gpu/spark/pace.py", "RECORD", "gpu/arm64/enc.s", EQU, "PR_SIZE"),
    ("gpu/spark/ask.py", "LONG KEEP FEW", "gpu/spark/spark.inc", EQU, "HOW_LONG HOW_KEEP HOW_FEW"),
    ("aarch64/tests/rt_sel.py", "NUMA_MIN_THREADS", "aarch64/q8sel.inc", EQU, "Q8_NUMA_MIN_THREADS"),
    ("gpu/bm/model_ops.inc", "LO_SIZE", "00-engine/baremetal/hal/llm_ops.inc", DEF, "LLM_OPS_TABLE_SIZE"),
    ("gpu/bm/engine.asm", "LI_SIZE", "00-engine/baremetal/hal/llm_ops.inc", DEF, "LLM_INFO_SIZE"),
    ("server/internal/gpucc/worker/block.go", "Align StateMax", "gpu/bm/cc/state.inc", DEF, "CC_ALIGN CC_TURN_MAX"),
]
MORE = {"CODE_ROOM": 16384}             # (what the source adds to the number: PF_BATCH)


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


def copy_of(text, name):
    """NAME's value in a Python file, NAME = 1, or A, NAME = 1, 2, in one of Go's, const NAME = 1, and in one of NASM's: %define NAME 1"""
    for m in re.finditer(r"^(?:const )?([A-Z][\w, ]*?)\s*=\s*([^#\n]+)", text, re.M):
        names = [n.strip() for n in m.group(1).split(",")]
        if name in names:
            v = [sum(int(n, 0) for n in x.split("+")) for x in m.group(2).split(",")]
            return v[names.index(name)]
    m = re.search(DEF % name, text, re.M)
    return int(m.group(1), 0) if m else None


def wrong(texts=read):
    out = []
    for path, names, source, how, there in COPIES:
        for name, at in zip(names.split(), (there or names).split()):
            mine = copy_of(texts(path), name)
            m = re.search(how % at, texts(source), re.M)
            its = int(m.group(1), 0) + MORE.get(name, 0) if m else None
            if mine is None or mine != its:
                out.append("%s: %s is %s, %s has %s" % (path, name, mine, source, its))
    return out


def self_test():
    """each copy taken away: has to be found"""
    bad = 0
    for path, names, *_ in COPIES:
        for name in names.split():
            def texts(p, path=path, name=name):
                t = read(p)
                return t + "\n" if p != path else re.sub(r"^((?:const |%%define )?(?:[A-Z]\w*, )*)%s\b(.*?=| +\d)" % name, r"\1X\2", t, count=1, flags=re.M)
            if not any(name in w for w in wrong(texts)):
                print("not found: %s in %s" % (name, path))
                bad = 1
    return bad


if __name__ == "__main__":
    if "--self-test" in sys.argv[1:] and self_test():
        sys.exit(1)
    bad = wrong()
    print("\n".join(bad) or "check_copies: %d numbers, as the source has them" % sum(len(c[1].split()) for c in COPIES))
    sys.exit(1 if bad else 0)
