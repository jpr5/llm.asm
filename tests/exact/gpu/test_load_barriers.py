#!/usr/bin/env python3
"""test_load_barriers.py -- no kernel of the NVIDIA packs writes a register that a load or a store before it may still
have to read, without a wait for it.  sm86, sm120 (whose kernels the ARM64 engine has too) and sm70, as they are built.

scripts/gpu/load_barriers.py says why, and mends upstream's objects at the build.  Here:

  before     upstream's one-token attention, as it comes, has the place that stopped an L4 (Xid 31): the load of the position,
             whose address registers get a norm's address.  So the search finds it
  addresses  what that place makes of Qwen3-4B's numbers are the four addresses that two L4s stopped at
  upstream's no such place is left in the objects that are linked, on any way through the code
  ours       nor in the pack's own kernels, on any way that agrees with itself: a load that runs where a predicate is true isn't
             followed by a branch that is taken where it's false, nor by a loop's end that its counter rules out.  What a
             kernel is promised of its constant bank is in GIVEN, and what the search can't see for itself in BY_HAND.  (Their bytes
             stay: gpu/chips.tsv has the cards that ran them)
  changes    the mending changes nothing but scoreboards, waits and a stall below 2, takes none away, and moves no code
  decoder    on sm86 the search reads each instruction's registers as the tool chain's own decoder does
  planted    the wait taken out of one of our own kernels: found

  test_load_barriers.py          after scripts/gpu/ops.sh, ops_sm120.sh and ops_sm70.sh (make test-gpu-load-barriers)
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
import elfimg  # noqa: E402
import fmnmx_stalls  # noqa: E402
import load_barriers as L  # noqa: E402
from hazards import operands  # noqa: E402

GPU = os.path.join(ROOT, "build", "gpu")
# the kernels whose way through the code is followed with its facts: ours.  All others: every way
OWN = ("k_x_", "k_h_", "k_g_", "k_gm_t")
UPSTREAM = (("sm86", "ops", "sm86/dense/build/kernels_sm86.o", ""), ("sm86", "ops", "sm86/qwen35-moe/build/kernels.o", "q35_"),
            ("sm86", "ops", "sm86/multi-arch/build/kernels_sm86.o", "ma_"), ("sm86", "ops", "sm86/multi-arch/build/kernels_moe.o", "ma_"),
            ("sm120", "ops_sm120", "sm86/dense/build/kernels_sm86.o", ""), ("sm120", "ops_sm120", "sm86/qwen35-moe/build/kernels.o", "q35_"),
            ("sm70", "ops_sm70", "sm70/dense/build/kernels_sm70.o", ""))    # (multi-arch: SM86 code in every build, refused on sm120)
# {kernel: {offset in the constant bank: (least, most)}}
GIVEN = {"k_x_mm_q4k": {0x18c: (256, 1 << 24)}}                 # K: whole super-blocks
# kernels with loads that the search takes for unwaited at their end, and why they aren't: {kernel: (loads, why)}
_ROWS = "R198, the end of the rows to load, is no more than R4, the end of the rows to add: a load that runs has its step, which waits"
_PIECE = "R2, the chunks, is R23 rounded up to an even number: weights are asked for with R2 above 3, and then two more chunks come, whose start waits"
BY_HAND = {"k_h_attn_l": (8, _ROWS), "k_h_attn_l_h64": (8, _ROWS), "k_x_gf_q4k": (3, _PIECE), "k_x_gf8_q4k": (3, _PIECE)}
bad = []


def check(name, ok, info=""):
    print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "  " + info if info else ""), flush=True)
    if not ok:
        bad.append(name)


def line(code, starts, p):
    return "%s %s: %s written at %s" % (L.names(starts, p[0]), L.LATE[code[p[0]].op], L.regs(p[2]), L.names(starts, p[1]))


def addresses():
    """Qwen3-4B Q4_K_M, a context of 2,048 for each of 8 requests: where nvrm.asm's allocator puts them"""
    cos, state = 0x2143600000, 0x1002600000
    norm, second = 0x202ab2ee00, {5: 0x3faa0000, 14: 0x3fae0000, 19: 0x3f9f0000}       # layer 5's k_norm; a layer's second weight there
    # both registers new: the position is that weight's bits, and a row of the cosines has 256 bytes
    late = sorted(cos + (bits * 256 & 0xffffffff) & -4096 for bits in second.values())
    # one new: the weight's low word under the state block's high one
    torn = (state >> 32 << 32 | norm & 0xffffffff) & -4096
    return late == [0x21e2600000, 0x21ed600000, 0x21f1600000] and torn == 0x102ab2e000


def mended(path):
    """what fix() changed in the object: [] or what it may not change"""
    was = path + ".was"
    shutil.copy(path, was)
    kept, _ = L.fix(path)
    a, b = open(was, "rb").read(), open(path, "rb").read()
    (data, _), wrong = elfimg.load(was), []
    base = L.rodata_at(a)
    if len(a) != len(b) or a[:base] != b[:base] or a[base + len(data):] != b[base + len(data):]:
        wrong.append("changed outside the kernels")
    for pc in range(0, len(data) - 15, 16):
        x, y = (int.from_bytes(f[base + pc:base + pc + 16], "little") for f in (a, b))
        rd, wait, stall = ((x >> s & m, y >> s & m) for s, m in ((113, 7), (116, 63), (105, 15)))
        if x != y and ((x ^ y) & ~(7 << 113 | 63 << 116 | 15 << 105) or rd[0] not in (7, rd[1]) or wait[0] & ~wait[1] or stall[0] != stall[1] and not stall[0] < stall[1] == 2):
            wrong.append("%#x" % pc)
    return kept, wrong


def main():
    with tempfile.TemporaryDirectory() as tmp:
        sm86 = os.path.join(tmp, "sm86")
        shutil.copytree(os.path.join(ROOT, "00-engine", "kernels", "sm86"), sm86, ignore=shutil.ignore_patterns("build"))
        subprocess.run(["make", "-s", "-C", sm86 + "/dense", "build/kernels_sm86.o"], check=True)
        path = sm86 + "/dense/build/kernels_sm86.o"
        code, starts = L.code_of(*elfimg.load(path))
        before = L.places(code)
        check("upstream's attention: the position's load, its address written before a wait",
              any(line(code, starts, p).startswith("k_fused_qk_rope_gqa_f16+") and L.LATE[code[p[0]].op] == "LDG" and p[2] >> 10 & 1 for p in before),
              "%d places in the dense kernels" % len(before))
        check("the addresses that two L4s stopped at", addresses())
        kept, wrong = mended(path)
        check("mended: %d places, scoreboards and waits alone" % kept, kept and not wrong, " ".join(wrong[:3]))

    for isa, build, obj, prefix in UPSTREAM:
        path = os.path.join(GPU, build + "-src", "00-engine", "kernels", obj)
        code, starts = L.code_of(*elfimg.load(path), isa)
        left = L.places(code)
        check("%-5s %s: %d kernels" % (isa, obj.replace("build/", ""), len(starts)), starts and not left, "; ".join(line(code, starts, p) for p in left[:3]))
    for isa, build in (("sm86", "ops"), ("sm120", "ops_sm120"), ("sm70", "ops_sm70")):
        path = os.path.join(GPU, build, "ops_pack.o")
        data, syms = elfimg.load(path)
        code, starts = L.code_of(data, syms, isa)
        ours = L.wanted(starts, OWN)
        left = L.places(code, ours)
        check("%-5s the pack's kernels of upstream's macros" % isa, not left, "; ".join(line(code, starts, p) for p in left[:3]))
        left, seen = [], {}
        for p in L.real_places(code, starts, lambda pc: not ours(pc), GIVEN):
            name = L.names(starts, p[0]).split("+")[0]
            seen[name] = seen.get(name, 0) + 1
            if name not in BY_HAND or seen[name] > BY_HAND[name][0]:
                left.append(p)
        n = sum(name.startswith(OWN) for _, name in starts)
        check("%-5s the pack's own: %d kernels" % (isa, n), n and not left, "; ".join(line(code, starts, p) for p in left[:3]) or "(%d places by hand)" % sum(seen.values()) * bool(seen))
        if isa != "sm86":
            continue
        got, _ = fmnmx_stalls.code_of(data, syms)
        other = [pc for pc, i in got.items() if (operands(i).writes & (1 << 256) - 1) & ~code[pc].writes or code[pc].op in L.LATE and
                 operands(i).reads & (1 << 256) - 1 != code[pc].late or i.form.name == "BRA" and i.branch_target() != code[pc].target]
        check("the registers of %d instructions, as the tool chain has them" % len(got), got and not other, " ".join(L.names(starts, pc) for pc in other[:3]))
        # the exact Q4_K product: the wait for its chunk's weights (scoreboard 2) gone everywhere
        k = dict((name, a) for a, name in starts)["k_x_gl_q4k"]
        end = min(a for a, _ in starts if a > k)
        for pc in range(k, end, 16):
            if pc in code:
                code[pc].control = replace(code[pc].control, wait=code[pc].control.wait & ~4)
        check("k_x_gl_q4k without its waits for scoreboard 2: found", L.real_places(code, starts, lambda pc: k <= pc < end, GIVEN))
    print("test_load_barriers: %s" % ("%d FAILED" % len(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
