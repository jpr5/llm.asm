#!/usr/bin/env python3
"""ways.py -- which instructions of the packs' kernels a run on the emulators has reached.

A kernel that uses a register, a predicate or a place in shared memory for two things at a time gives wrong numbers on the way
through its code where both are needed.  The emulators' tests hold a kernel's numbers against the reference's, so such a place is
found where a test takes that way, and nowhere else.  This says which ways no test takes.

DIR is what the tests' runs have written with KERNEL_COVER=DIR (cover.py).  A run counts for a kernel of the pack if all that it has
run stands there, at the same places behind the entry: so what a test assembles itself counts for the pack, and what Blackwell's
kernels do in the sm_86 form that the emulator has of them counts for them.  (An NVIDIA card's schedule isn't compared.)

  ways.py DIR ISA=OBJ..      ISA: sm70, sm86, sm120 (behind sm86), OBJ: a pack's ops_pack.o; or gfx10, gfx11, gfx12 alone.  Of each kernel the
                              instructions that no run has reached, by their first and last; the sum at the end
                              OBJ@BY,BY..: of an object of upstream's the kernels alone that these objects name (upstream's have
                              more than a pack launches; the build puts q35_ or ma_ in front of some)
  --kernels                   one line for each kernel, without the places

ways.txt has the ways that can't be taken, and why: `isa, isa | kernel, kernel | how many instructions at the most | why`.  These aren't
listed.  Exit status 1 if there are others.  A line that a run has more of than it says, or none, is named, too."""
import difflib
import glob
import importlib
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def reasons(text):
    """ways.txt -> {(isa, kernel): (how many instructions, why, the line's number)}"""
    out = {}
    for n, line in enumerate(text.split("\n"), 1):
        if line.strip() and not line.startswith("#"):
            isas, kernels, most, why = (x.strip() for x in line.split("|"))
            for isa in isas.split(","):
                for k in kernels.split(","):
                    if (isa.strip(), k.strip()) in out:
                        raise SystemExit("ways.txt:%d: %s of %s is there twice" % (n, k.strip(), isa.strip()))
                    out[isa.strip(), k.strip()] = int(most), why, n
    return out


def runs(left, all_):
    """[(first, last)] of the places in left that follow each other in all_"""
    out, on = [], False
    for x in sorted(all_):
        if x in left:
            out[-1:] = [(out[-1][0], x)] if on else out[-1:] + [(x, x)]
        on = x in left
    return out


def reached(folder):
    """what each kernel of each run has run: [{place behind the entry: the instruction's bytes}], each once"""
    out = {}
    for p in glob.glob(os.path.join(folder, "*.txt")):
        runs = {}
        for line in open(p):
            k, at, word = line.split()
            runs.setdefault(k, {})[int(at, 16)] = bare(bytes.fromhex(word))
        for r in runs.values():
            out[hash(frozenset(r.items()))] = r
    return list(out.values())


def bare(word):
    """an instruction of an NVIDIA card without its schedule, which each card has its own of, and a branch without its way of writing where to"""
    if len(word) < 16:
        return word
    w = int.from_bytes(word, "little")
    return w & 0xffff if w & 0xfff == 0x947 else w & ~(((1 << 21) - 1) << 105)


def ran_in(got, code):
    """the places of a kernel, {place: bare instruction}, that these runs have reached"""
    out = set()
    for r in got:
        if all(code.get(at) == w for at, w in r.items()):
            out.update(r)
    return out


def forms():
    """the sm_86 form of the kernels that Blackwell's pack alone has, as the emulator's launches take them (replay.py)
    -> [(bytes, names, places)] as nvidia gives them"""
    import replay
    import xemu
    out = []
    for make in (replay.exact_prompt, replay.fast_experts, replay.one_token, replay.half_tiles):
        k = make()
        out.append(nvidia("sm86", "", bytes(k.image), k.syms))
    out.append(nvidia("sm86", "", *replay.delta_chunks()))
    for name in "k_att128", "k_att128f", "k_att256":
        out.append(nvidia("sm86", "", replay.attention(name), {name: 0}))
    out.append(nvidia("sm86", "", *xemu.assemble('%macro S_PAD_256 0\nalign 256\n%endmacro\n%include "kernels_kq_imma_sm86.inc"\n', [("F32_ZERO", "0")])))   # (k_quant_q8_xs_batch)
    with open(os.path.join(ROOT, "gpu", "arm64", "f16p.asm")) as f:
        out.append(nvidia("sm86", "", xemu.assemble(f.read().replace('%include "sass_sm86.inc"\n', ""))[0], {"k_f16p": 0}))
    return out


def steps(data, a, pcs):
    """the instructions of a kernel in their order, for a comparison of Blackwell's pack with the sm_86 form: without what only one of them
    waits with, and of each what it does, its guard and its first two registers: [(place, (..))]"""
    same = {0xb82: 0x624, 0x248: 0x217, 0x848: 0x817, 0x9a8: 0x3a8}     # LDC for a MOV of the constant bank; other numbers for a minimum, an atomic
    out = []
    for pc in sorted(pcs):
        w = int.from_bytes(bytes(data[pc:pc + 16]), "little")
        op = w & 0xfff
        if op not in (0x918, 0x98f, 0x5ab):
            op = same.get(op, op)
            out.append((pc - a, (op, w >> 12 & 15) + ((w >> 16 & 255, w >> 24 & 255) if op not in (0x947, 0x624) else (w >> 16 & 255,) if op == 0x624 else ())))
    return out


def macros():
    """the steps of the macros whose own test takes all their ways, tests/exact/gpu/test_xmath.py, each as [(operation, guard)].  They write
    every register that they are given for themselves on every way, so what a kernel can lose to one it loses on the usual way too"""
    import load_barriers as L
    import xemu
    out, dirs = {}, [os.path.join(ROOT, "gpu", "bm", "kernels", "sm86") + "/"]
    stand_in = tempfile.TemporaryDirectory()
    if xemu.ARCH == "sm70":             # (assemble names Ampere's instructions: here Volta's stand under that name)
        os.mkdir(os.path.join(stand_in.name, "q4k"))
        for f, text in (("sass_sm86.inc", '%include "sass_sm70.inc"\n'), ("q4k/sass_q4k_ext.inc", "")):
            with open(os.path.join(stand_in.name, f), "w") as g:
                g.write(text)
        xemu.INC_DIRS.insert(0, stand_in.name + "/")
    with open(dirs[0] + "kq128.inc") as f:              # (the products' division of whole numbers; upstream's KQ_DIVU has the same steps)
        whole = re.search(r"^%macro KH_DIVU .*?^%endmacro\n", f.read(), re.M | re.S)[0]
    for name, text, call, regs in (("XDIV", '%include "exact_math.inc"\n', "XDIV 60, 61, 62, 40", 16), ("XSQRT", '%include "exact_math.inc"\n', "XSQRT 60, 61, 40", 16),
                                   ("KH_DIVU", whole, "KH_DIVU 40, 41, 60, 61, 42", 3)):
        code, _ = xemu.assemble("%sk_x:\n    %s\n" % (text, call), extra_inc=dirs)
        out[name] = [x[:2] for _, x in steps(code, 0, range(0, len(code) - 15, 16))]
        # is that so?  Each of the registers from 40 on is written where no guard stands
        own = 0
        for i in range(0, len(code) - 15, 16):
            ins = L.Ins(int.from_bytes(code[i:i + 16], "little"), i, "sm86")
            own |= ins.writes if ins.guard == 7 else 0
        left = [40 + i for i in range(regs) if not own >> 40 + i & 1]
        if left:
            raise SystemExit("ways: %s leaves the registers %s as they were on some way: its ways count in each kernel" % (name, left))
    return out


def in_macros(mine, known):
    """the places of a kernel's steps that stand under a guard in one of these macros"""
    out, ops = set(), [x[:2] for _, x in mine]
    for m in known.values():
        i = 0
        while i <= len(ops) - len(m):
            if ops[i] == m[0] and ops[i:i + len(m)] == m:
                out.update(at for at, x in mine[i:i + len(m)] if x[1] != 7)
                i += len(m)
            else:
                i += 1
    return out


def nvidia(isa, path, data=None, syms=None):
    """-> the pack's bytes, {kernel's entry: name}, {entry: the places of its instructions}"""
    import elfimg
    import load_barriers as L
    if data is None:
        data, syms = elfimg.load(path)
    code, starts = L.code_of(data, syms, isa)
    at = sorted({a for a, _ in starts})
    return data, {a: n for a, n in reversed(starts)}, {a: follow(a, b, lambda pc: L.after(code, pc) if pc in code else None) for a, b in zip(at, at[1:] + [len(data)])}


def amd(isa):
    """the same of an AMD pack's image, from its sources"""
    tests = os.path.join(ROOT, "gpu", "bm", "kernels")
    sys.path[:0] = [os.path.join(tests, isa, "tests"), os.path.join(tests, "gfx11", "tests")]
    import kcase
    if isa != "gfx11":
        importlib.import_module("isarec" + isa[3:]).install()
    code, recs, syms = kcase.image()
    by, following = {r.pc: r for r in recs}, {a.pc: b.pc for a, b in zip(recs, recs[1:])}

    def after(pc):
        r = by[pc]
        out = [r.items[0].value] if r.name.startswith(("s_branch", "s_cbranch")) else []
        return out + ([following[pc]] if r.name not in ("s_branch", "s_endpgm") else [])
    names = {a + 256: n[:-3] for n, a in syms.items() if n.endswith("_kd")}      # (a kernel's descriptor, 256 bytes in front of its code)
    at = sorted(names)
    return code, names, {a: follow(a, b, after) for a, b in zip(at, at[1:] + [len(code)])}


def acts(data, at, isa):
    """can this instruction change anything?  Not under the guard that is never true, and not as a branch to the one behind it"""
    import load_barriers as L
    i = L.Ins(int.from_bytes(bytes(data[at:at + 16]), "little"), at, isa)
    return i.guard != 15 and not (i.op == 0x947 and i.target == at + 16)


def follow(a, b, after):
    """what the entry leads to: padding, and what no branch goes to, is no code"""
    pcs, todo = set(), [a]
    while todo:
        pc = todo.pop()
        if pc not in pcs and a <= pc < b:
            on = after(pc)
            if on is not None:
                pcs.add(pc)
                todo += on
    return pcs


def main():
    names = [a for a in sys.argv[1:] if a == "--kernels"]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2 or not os.path.isdir(args[0]):
        sys.exit(__doc__.split("\n\n")[-1])
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [here, os.path.dirname(here)]
    packs = [a.partition("=")[::2] for a in args[1:]]
    alone = [a for a in args[1:] if a.startswith(("gfx", "sm70"))]
    if alone and len(packs) > 1:        # (a process for each: the AMD packs' tools take one image, and the V100's kernels have macros of their own)
        rest = [a for a in args[1:] if a not in alone]
        sys.exit(max(subprocess.call([sys.executable, __file__, args[0]] + p + names) for p in [rest] * bool(rest) + [[a] for a in alone]))
    if alone and packs[0][0] == "sm70":
        os.environ["XEMU_ARCH"] = "sm70"
    got = reached(args[0])
    with open(os.path.join(here, "ways.txt")) as f:
        known = reasons(f.read())
    faults = 0
    shared = {} if packs[0][0].startswith("gfx") else macros()
    by_name = {}                        # {name: [(steps, the places reached)]} of the sm_86 forms
    for isa, path in packs:
        path, _, by = path.partition("@")
        data, name, places = amd(isa) if isa.startswith("gfx") else nvidia(isa, path)
        if by:
            text = subprocess.run(["nm"] + by.split(","), capture_output=True, text=True, check=True).stdout
            asked = {x[1] for x in map(str.split, text.split("\n")) if len(x) == 2 and x[0] == "U"}
            places = {a: pcs for a, pcs in places.items() if {p + name[a] for p in ("", "q35_", "ma_")} & asked}
            if not places:
                sys.exit("ways: %s names no kernel of %s" % (by, path))
        size = 4 if isa.startswith("gfx") else 16
        if isa == "sm120":
            for d, n, pl in forms():
                for a, pcs in pl.items():
                    ran = ran_in(got, {pc - a: bare(bytes(d[pc:pc + 16])) for pc in pcs})
                    by_name.setdefault(n[a], []).append((steps(d, a, pcs), ran))
        whole = never = some = can_not = 0
        for a, pcs in sorted(places.items()):
            if isa == "sm120":
                mine, ran, alike = steps(data, a, pcs), set(), False
                for his, r in by_name.get(name[a], ()):
                    x, y = [x for _, x in his], [y for _, y in mine]
                    # (an sm_86 form may have more: rows that an A10G asks for ahead)
                    pairs = [(0, 0, len(x))] if x == y else difflib.SequenceMatcher(None, x, y, False).get_matching_blocks() if len(x) < 1000 else ()
                    if sum(n for _, _, n in pairs) == len(y):
                        alike = True
                        ran |= {mine[j + k][0] for i, j, n in pairs for k in range(n) if his[i + k][0] in r}
                pcs = {a + m for m, _ in mine}
                if not alike:
                    print("%s %s: no sm_86 form with the same steps" % (isa, name[a]))
            else:
                ran = ran_in(got, {pc - a: bare(bytes(data[pc:pc + size])) for pc in pcs})
                if isa == "sm86":
                    by_name.setdefault(name[a], []).append((steps(data, a, pcs), ran))
            left = sorted(pc - a for pc in pcs if pc - a not in ran)
            whole += len(pcs)
            if size == 16 and len(left) < len(pcs):     # a lane that leaves needs no register any more: an exit that none took is no way
                out = {x for x in left if data[a + x] | data[a + x + 1] << 8 & 0xf00 == 0x94d or not acts(data, a + x, isa)}
                can_not += len(out)
                left = [x for x in left if x not in out]
            if left and shared and len(left) < len(pcs):        # (one that never ran has no usual way)
                inside = in_macros(steps(data, a, pcs), shared)
                can_not += sum(x in inside for x in left)
                left = [x for x in left if x not in inside]
            most, _, line = known.get((isa, name[a]), (0, "", 0))
            if line and not left:
                print("ways.txt:%d: every way of %s %s is taken" % (line, isa, name[a]))
                faults += 1
            elif line and len(left) <= most:
                can_not += len(left)
                continue
            elif line:
                print("ways.txt:%d: %s %s has %d instructions that no run has reached, not %d" % (line, isa, name[a], len(left), most))
            never += len(left)
            some += bool(left)
            if left and len(left) == len(pcs):
                print("%s %s: never run, %d instructions" % (isa, name[a], len(pcs)))
            elif left:
                print("%s %s: %d of %d%s" % (isa, name[a], len(left), len(pcs), "" if names else ": " + " ".join(
                    "%#x" % x if x == y else "%#x-%#x" % (x, y) for x, y in runs(set(left), {p - a for p in pcs}))))
        faults += some
        print("%s: %d kernels, %d with places that no run has reached: %d of %d instructions (and %d with a reason: exits, macros(), ways.txt)" % (
            isa, len(places), some, never, whole, can_not))
    sys.exit(faults > 0)


if __name__ == "__main__":
    main()
