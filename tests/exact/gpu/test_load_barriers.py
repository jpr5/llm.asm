#!/usr/bin/env python3
"""test_load_barriers.py -- no instruction of the sm86 pack's kernels writes a register that a load or a store before
it may still have to read, without a wait for it.

scripts/gpu/load_barriers.py says why and mends upstream's objects at the build.  Here the objects are built as
scripts/gpu/ops.sh builds them, and:

  before     upstream's one-token attention has the place that stopped an L4 (Xid 31): the load of the position, whose
             address registers get a norm's address.  So the search finds it
  addresses  what that place makes of Qwen3-4B's numbers are the four addresses that two L4s stopped at
  after      no such place is left in upstream's kernels, nor in the pack's that are made of upstream's macros
             (the pack's own k_x_, k_h_, k_g_ and k_gm_t kernels: audit_exact.py runs them)
  changes    nothing but scoreboards, waits and a stall below 2 changed, none taken away, and no code moved
  same       scripts/gpu/ops.sh and bm.sh run it

  test_load_barriers.py          (needs nasm, make, awk, python3)
Exit status 1 if one of them doesn't hold."""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import test_fmnmx_imm as F  # noqa: E402  (its build, and the paths of the tools)
import elfimg  # noqa: E402
import load_barriers as L  # noqa: E402

OWN = ("k_x_", "k_h_", "k_g_", "k_gm_t")
bad = []


def check(name, ok, info=""):
    print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "  " + info if info else ""), flush=True)
    if not ok:
        bad.append(name)


def sites(path, but=()):
    code, starts = L.code_of(*elfimg.load(path))
    return [(L.names(starts, pc), code[pc].form.name, L.regs(hit), L.names(starts, end)) for pc, end, hit, _, _ in L.places(code, None, L.wanted(starts, but))]


def addresses():
    """Qwen3-4B Q4_K_M, a context of 2,048 for each of 8 requests: where nvrm.asm's allocator puts them"""
    cos, state = 0x2143600000, 0x1002600000
    k_norm = {5: (0x202ab2ee00, 0x3faa0000), 14: (None, 0x3fae0000), 19: (None, 0x3f9f0000)}      # a layer's address, and its second weight
    page = lambda a: a & -4096
    # both registers new: the position is that weight's bits, and a row of the cosines has 256 bytes
    late = sorted(page(cos + (bits * 256 & 0xffffffff)) for _, bits in k_norm.values())
    # one new: the weight's low word under the state block's high one
    torn = page(state >> 32 << 32 | k_norm[5][0] & 0xffffffff)
    return late == [0x21e2600000, 0x21ed600000, 0x21f1600000] and torn == 0x102ab2e000


def main():
    with tempfile.TemporaryDirectory() as tmp:
        objs, pack = F.build(tmp)
        dense = objs[0][0]
        before = sites(dense)
        check("upstream's attention: the position's load, its address written before a wait",
              any(a.startswith("k_fused_qk_rope_gqa_f16+") and n.startswith("LDG") and "R10" in r for a, n, r, _ in before), "%d places in the dense kernels" % len(before))
        check("the addresses that two L4s stopped at", addresses())
        for path, but in [(o, ()) for o, _ in objs] + [(pack, OWN)]:
            name = os.path.relpath(path, tmp).replace("00-engine/kernels/sm86/", "").replace("build/", "")
            shutil.copy(path, path + ".was")
            kept, late = L.fix(path, but)
            left = sites(path, but)
            check("%s: %d places kept, none left" % (name, kept), kept > 0 and not left, " ".join(left[0]) if left else "")
            a, b = open(path + ".was", "rb").read(), open(path, "rb").read()
            (data, syms), wrong, n = elfimg.load(path + ".was"), [], 0
            base = L.rodata_at(a)
            if len(a) != len(b) or a[:base] != b[:base] or a[base + len(data):] != b[base + len(data):]:
                wrong.append("changed outside the kernels")
            for pc in range(0, len(data) - 15, 16):
                x, y = (int.from_bytes(f[base + pc:base + pc + 16], "little") for f in (a, b))
                if x == y:
                    continue
                n += 1
                rd, wait, stall = ((x >> s & m, y >> s & m) for s, m in ((113, 7), (116, 63), (105, 15)))
                if (x ^ y) & ~(7 << 113 | 63 << 116 | 15 << 105) or rd[0] not in (7, rd[1]) or wait[0] & ~wait[1] or stall[0] != stall[1] and not stall[0] < stall[1] == 2:
                    wrong.append("%#x" % pc)
            check("%s: %d instructions changed, scoreboards and waits alone" % (name, n), not wrong, " ".join(wrong[:3]))
    for sh, want in (("ops.sh", 2), ("bm.sh", 1)):
        with open(os.path.join(ROOT, "scripts", "gpu", sh)) as f:
            check("%s runs it" % sh, sum("load_barriers.py\"" in line and not line.startswith("#") for line in f) == want)
    print("test_load_barriers: %s" % ("%d FAILED" % len(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
