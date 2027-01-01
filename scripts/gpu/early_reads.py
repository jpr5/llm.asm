#!/usr/bin/env python3
"""early_reads.py OBJ... -- no instruction reads a register or a predicate before it is there, in every sm86 kernel of the objects.

An instruction of fixed latency (integers, floats, comparisons) sets no scoreboard, and the GPU doesn't wait for it: the ones behind it
have to be issued late enough, by the stalls in the control words.  Too early they get what the register or the predicate held before, and
nothing says so.  A predicate takes longest, 13 cycles to a guard or a select.  A loop whose branch reads it sooner goes by the comparison of
the round before, so it can run once too often and read behind its buffer: that was in upstream's k_moe_scatter_add, whose
comparison stood 8 cycles before the branch.  Mostly a wait for a load between the two hid it; when the row was in the cache already, nothing did.

Every path is walked, fall-through and branch targets.  Behind a wait for a scoreboard that was set after the producer, by an instruction whose
result comes from memory or another unit, both are there: such a wait takes longer.  A wait for one that was set before it says nothing.

  early_reads.py OBJ...         rewrites the objects: the instruction before an early reader gets the missing cycles of stall (its control word's
                                bits 105..108, and the yield form above 11, bit 109), nothing else changes, and no code moves
  early_reads.py --list OBJ...  the places, and changes nothing; exit status 1 if there are any
  --but k_x_,k_h_               not in the kernels whose names start so
  --isa sm70, sm120             another pack's objects (sm86).  Hopper's have Blackwell's stalls, which test_sm90.py holds them to
Exit status 1 as well if an object has none of the kernels, or an instruction that nobody can read."""
import bisect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fmnmx_stalls import rodata_at  # noqa: E402  (and the tools' paths)
import load_barriers  # noqa: E402
import elfimg  # noqa: E402
import isa as forms  # noqa: E402
from codec import Control, Instruction, decode  # noqa: E402
from hazards import operands  # noqa: E402

PRED = 256                      # operands(): the predicates' bits begin here
REGS = (1 << PRED) - 1
GUARD, OTHER, WIDE, BANK, MINMAX = 13, 4, 5, 6, 6
MIXED, TENSOR = 5, 7            # Blackwell (upstream's check_sm120.py): from or to the integer unit, and to a matrix instruction; else 4
FMA = ("FFMA", "FMUL", "FADD", "IMAD", "HFMA2", "HADD2", "HMUL2")
BINARY64 = ("DMUL", "DADD", "DFMA")
MOST = max(GUARD, BANK, TENSOR)
SLOW = ("LSU", "SFU", "XU", "OTHER_VARIABLE")   # their results come with a scoreboard, long after 13 cycles
PAD = b"\x90" * 16
# Guards of which a lane has one at most, by kernel: what one of the two wrote the other doesn't read
ONE_OF = {"k_gemm_imma_": (2, 3),       # a row's half of 16 columns, by a bit of the lane's number (upstream's check_sm120.py has them, too)
          "k_gemm_kq": (0, 1),          # the sign that a rounded number is moved by: above, below or neither (kq_macros.py)
          "k_kq_fixup": (0, 1)}
MORE = {"k_gemm_kq4_imma_64x128": (2, 3)}


def need_of(ins, reader, arch):
    """cycles from an instruction of fixed latency to a reader of its registers"""
    n, m = ins.name, reader.name
    if n.startswith(BINARY64):
        return 8 if m.startswith(BINARY64) else 10
    if arch == "sm120":
        if m.startswith(("HMMA", "IMMA")):
            return TENSOR
        if not n.startswith(FMA) or reader.pipe != "ALU" and n.startswith("IMAD.WIDE"):
            return MIXED
        return OTHER if reader.pipe != "ALU" or m.startswith(FMA) else MIXED
    if n == "FMNMX":
        return MINMAX
    if n.startswith(("IMAD.WIDE", "IDP4A", "I2F")):
        return WIDE
    return BANK if ins.op in (0xb82, 0xa02, 0x624) else OTHER


class Ins:
    """an instruction: its name, its guard, its control word, what it reads and writes (operands()' bits), its unit, where it branches to"""
    __slots__ = ("name", "op", "guard", "control", "reads", "writes", "pipe", "target")

    def __init__(self, w, pc, arch):
        self.op, self.guard, self.control = w & 0xfff, w >> 12 & 15, Control.decode(w)
        try:
            if arch == "sm120":
                raise ValueError
            i = decode(w, pc, arch.upper())
        except ValueError:                      # a form that upstream's tools don't have: the operands stand where the opcode's others have them
            i = near(w, pc)
        e = operands(i)
        self.name, self.reads, self.writes, self.pipe = i.form.name, e.reads, e.writes, e.pipe
        if self.op == 0xb82:                    # (a constant by the load unit, with a scoreboard)
            self.pipe = "LSU"
        if self.name.startswith(BINARY64) and self.control.wr == 7:
            self.pipe = "ALU"                   # (Hopper's have a fixed length, and no scoreboard)
        if self.op == 0x97e:
            self.writes = load_barriers.Ins(w, pc, arch).writes
        self.target = load_barriers.Ins(w, pc, arch).target if self.op == 0x947 else None


# Opcodes that upstream's tools don't know, most of them Blackwell's: the name, and which of D, A and B are registers
MORE_OPS = {0x248: ("VIMNMX", "DAB"), 0x848: ("VIMNMX", "DA"), 0x430: ("HADD2", "DA"), 0x5ab: ("ERRBAR", ""), 0x82d: ("WARPSYNC", ""), 0x82e: ("BMOV", ""), 0x882: ("UMOV", ""),
            0x97e: ("LDG.E.256", "DA"), 0x9a8: ("ATOMG.E", "DAB"), 0xb82: ("LDC", "DA")}


def near(w, pc):
    """the instruction as the form of its opcode that has the most fields in common; a load's or a store's width by its bits"""
    all_ = forms.OPCODES.get(w & 0xfff)
    if not all_ and w & 0xfff in MORE_OPS:
        name, keys = MORE_OPS[w & 0xfff]
        return Instruction(pc, Named(name), {k: (w & forms.FIELDS[k].mask) >> forms.FIELDS[k].pos for k in keys}, w >> 12 & 15, Control.decode(w))
    if not all_:
        raise ValueError(w & 0xfff)
    form = min(all_, key=lambda f: bin((w ^ f.base) & f.fixed & ~forms.SCHEDULE).count("1"))
    name = form.name
    if w & 0xfff in (0x381, 0x981, 0x386, 0x986, 0x984, 0x988, 0x388):
        name = "%s.%s" % (name.split(".")[0] + ".E", {5: "64", 6: "128"}.get(w >> 73 & 7, "32"))
    keys = {k: (w & forms.FIELDS[k].mask) >> forms.FIELDS[k].pos for k in form.keys}
    return Instruction(pc, Named(name), keys, w >> 12 & 15, Control.decode(w))


class Named:
    def __init__(self, name):
        self.name = name


def code_of(data, syms, arch):
    """-> {pc: instruction}, [(offset, kernel)], [pc that nobody can read]"""
    starts = sorted((a, n) for n, a in syms.items() if n.startswith(("k_", "ma_k_", "q35_k_")) and "." not in n)
    code, odd = {}, []
    for pc in range(starts[0][0], len(data) - 15, 16) if starts else ():
        b = data[pc:pc + 16]
        if b == PAD or not any(b):
            continue
        try:
            code[pc] = Ins(int.from_bytes(b, "little"), pc, arch)
        except ValueError:
            odd.append(pc)
    return code, starts, odd


def apart(name, a, b):
    """never both in a lane"""
    if a == b ^ 8 and a & 7 != 7:
        return True
    return any({a, b} == set(p) for k, p in list(ONE_OF.items()) + list(MORE.items()) if name.split("k_", 1)[-1].startswith(k[2:]))


def early(code, starts, arch, look=lambda pc: True):
    """-> {(producer's pc, reader's pc, a predicate?): (cycles, cycles needed, pc of the instruction issued before the reader)}"""
    firsts = [a for a, _ in starts]
    found = {}
    for pc, ins in code.items():
        if ins.pipe != "ALU" or not ins.writes or ins.guard == 15 or not look(pc):
            continue
        kernel = starts[bisect.bisect_right(firsts, pc) - 1][1]
        todo = [(pc + 16, pc, max(ins.control.stall, 1), ins.writes, 0)]
        best = {}
        while todo:
            at, before, dist, live, slow = todo.pop()
            i = code.get(at)
            if i is None or dist >= MOST or not live:
                continue
            if i.control.wait & slow:
                continue                        # (it waited for something that takes longer)
            key = at, live, slow
            if best.get(key, MOST) <= dist:
                continue
            best[key] = dist
            hit = i.reads & live if i.guard != 15 else 0
            if hit & REGS and dist < need_of(ins, i, arch) and not apart(kernel, ins.guard, i.guard):    # (else the lanes that wrote it aren't those that read it)
                note(found, (pc, at, False), dist, need_of(ins, i, arch), before)
            if hit >> PRED:
                guard = i.guard & 7 != 7 and hit >> PRED + (i.guard & 7) & 1
                n = GUARD if guard or arch != "sm120" else MIXED
                if dist < n:
                    note(found, (pc, at, True), dist, n, before)
            if i.guard == 7:
                live &= ~i.writes               # written again in every lane
            if i.pipe in SLOW and i.control.wr < 6:
                slow |= 1 << i.control.wr
            nxt = dist + max(i.control.stall, 1)
            if i.target is not None and i.guard != 15:
                todo.append((i.target, at, nxt, live, slow))
            if i.op in (0x947, 0x94d) and i.guard == 7:
                continue
            todo.append((at + 16, at, nxt, live, slow))
    return found


def note(found, key, dist, need, before):
    if key not in found or found[key][0] > dist:
        found[key] = dist, need, before


def wanted(starts, but):
    at = [a for a, _ in starts]
    return lambda pc: not starts[bisect.bisect_right(at, pc) - 1][1].startswith(but) if but else True


def names(starts, pc):
    i = bisect.bisect_right([a for a, _ in starts], pc) - 1
    return "%s+%#x" % (starts[i][1], pc - starts[i][0])


def load(path, arch):
    data, syms = elfimg.load(path)
    code, starts, odd = code_of(data, syms, arch)
    if not starts:
        raise SystemExit("early_reads: %s has no kernels" % path)
    if odd:
        raise SystemExit("early_reads: %s: nobody can read the instruction at %s" % (path, ", ".join(names(starts, x) for x in odd[:8])))
    return data, code, starts


def fix(path, but=(), arch="sm86"):
    n = 0
    while True:
        data, code, starts = load(path, arch)
        more = {}
        for _, (dist, need, before) in early(code, starts, arch, wanted(starts, but)).items():
            more[before] = max(more.get(before, 0), need - dist)
        if not more:
            return n
        with open(path, "r+b") as f:
            base = rodata_at(f.read())
            for pc, d in more.items():
                stall = max(code[pc].control.stall, 1) + d
                if stall > 15:
                    raise SystemExit("early_reads: %s: no room for %d more cycles at %s" % (path, d, names(starts, pc)))
                w = int.from_bytes(data[pc:pc + 16], "little") & ~(15 << 105) | stall << 105
                if stall > 11:
                    w &= ~(1 << 109)            # (the yield form: YLD's bit is 0)
                f.seek(base + pc)
                f.write(w.to_bytes(16, "little"))
        n += len(more)


def main():
    args, but, arch = sys.argv[1:], (), "sm86"
    show = "--list" in args
    args = [a for a in args if a != "--list"]
    if "--but" in args:
        i = args.index("--but")
        but = tuple(args[i + 1].split(","))
        del args[i:i + 2]
    if "--isa" in args:
        i = args.index("--isa")
        arch = args[i + 1]
        del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    bad = 0
    for path in args:
        if not show:
            print("early_reads: %s: %d stalls raised" % (os.path.basename(path), fix(path, but, arch)))
            continue
        _, code, starts = load(path, arch)
        got = early(code, starts, arch, wanted(starts, but))
        for (pc, at, pred), (dist, need, _) in sorted(got.items()):
            print("%s %s reads %s of %s %d cycles after it, needs %d (%s, %s)" % (os.path.basename(path), names(starts, at), "a predicate" if pred else "a register", names(starts, pc),
                                                                                 dist, need, code[pc].name, code[at].name))
        print("early_reads: %s: %d instructions, %d places" % (os.path.basename(path), len(code), len(got)))
        bad += len(got)
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
