#!/usr/bin/env python3
"""load_barriers.py OBJ... -- no register that a load or a store still has to
read is written again, in upstream's sm86 kernel objects.

A load reads its address registers, and a store its data's, when the load unit
takes it, not when it is issued.  With other launches beside it that can be a
hundred cycles later.  An instruction that writes such a register has to wait for
it: for the load's read scoreboard, or for its result.  Upstream's sources mark
these places (RB120, WB120 in sass_sm86.inc), but only a Blackwell build gets the
scoreboard.  On an L4 the one-token attention k_fused_qk_rope_gqa_f16 of 8
requests side by side read its position through a pointer that was already the
next one, a norm's: the weight's bits as a position, a RoPE table's address
gigabytes too far, and Xid 31.  Where such an address is mapped
nothing stops: the token is just wrong.

ops.sh and bm.sh run this over the objects they build, before linking: the
load gets a read scoreboard that nothing else uses up to the write, and the
write waits for it (its control word's bits 113..115 and 116..121).  Where no
scoreboard is free, the write waits for the load's result.  Nothing else changes,
and no code moves.  Every path is walked, fall-through and branch targets, as
in tests/exact/gpu/test_load_barriers.py, which holds the linked kernels to it.

  load_barriers.py OBJ...         rewrites the objects, one line for each
  load_barriers.py --list OBJ...  the places, and changes nothing
  --but k_x_,k_h_                 not in the kernels whose names start so (TIE's own set their scoreboards
                                  themselves: the emulator's audit runs them, tests/exact/gpu/audit_exact.py)
Exit status 1 if an object has none of the kernels or a place cannot be
kept that way."""
import bisect
import os
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fmnmx_stalls import code_of, operands, rodata_at  # noqa: E402
import elfimg  # noqa: E402

LATE = ("LDG.", "LDS", "STG.", "STS", "ATOMG.", "SHFL.")        # they read their registers when their unit takes them
REGS = (1 << 256) - 1
NONE = 7


def after(code, pc):
    """what may run next"""
    i = code[pc]
    out = []
    if i.form.name == "BRA" and i.guard != 15:
        out.append(i.branch_target())
    if i.form.name not in ("BRA", "EXIT") or i.guard != 7:
        out.append(pc + 16)
    return [x for x in out if x in code]


def wanted(starts, but):
    """is a kernel's code to be looked at?"""
    at = [a for a, _ in starts]
    return lambda pc: not starts[bisect.bisect_right(at, pc) - 1][1].startswith(but) if but else True


def places(code, eff=None, look=lambda pc: True):
    """-> [(load's pc, the write's, registers, cycles between them at least, pcs on the way)]"""
    eff = eff if eff is not None else {pc: operands(i) for pc, i in code.items()}
    out = []
    for pc, i in sorted(code.items()):
        src = eff[pc].reads & REGS
        if not i.form.name.startswith(LATE) or i.guard == 15 or not src or not look(pc):
            continue
        held = sum(1 << s for s in (i.control.rd, i.control.wr) if s != NONE)
        best, back = {pc: 0}, {}
        todo = [pc]
        found = {}
        while todo:                             # (the shortest way to each place)
            todo.sort(key=lambda p: -best[p])
            at = todo.pop()
            d = best[at] + max(code[at].control.stall, 1)
            for n in after(code, at):
                e = code[n]
                if n in best and best[n] <= d or e.control.wait & held:
                    continue
                hit = eff[n].writes & src if e.guard != 15 else 0
                if hit:
                    if n not in found or found[n][1] > d:
                        found[n] = hit, d
                        back[n] = at
                    if e.guard == 7:
                        continue                # (written in every lane: what comes after is no worse)
                best[n] = d
                back[n] = at
                todo.append(n)
        for n, (hit, d) in sorted(found.items()):
            out.append((pc, n, hit, d, between(code, pc, n, held)))
    return out


def between(code, pc, end, held):
    """every pc on a way from pc to end on which nothing waits for held"""
    fwd, todo = set(), after(code, pc)
    while todo:
        at = todo.pop()
        if at in fwd or at == end or code[at].control.wait & held:
            continue
        fwd.add(at)
        todo += after(code, at)
    return fwd


def names(starts, pc):
    a, n = max(x for x in starts if x[0] <= pc)
    return "%s+%#x" % (n, pc - a)


def regs(bits):
    return ",".join("R%d" % r for r in range(256) if bits >> r & 1)


def keep(code, eff, pc, ends, ways):
    """the load at pc gets its registers read before each of ends writes them -> its result does it, not a scoreboard of its own"""
    own = code[pc].control
    stall, rd, late = own.stall, own.rd, False
    if rd == NONE:
        used = {own.wr}
        for at in ways:
            c = code[at].control
            used |= {c.wr, c.rd} | {s for s in range(6) if c.wait >> s & 1}
        used |= {x for at in ends for x in (code[at].control.wr, code[at].control.rd)}
        free = [s for s in range(6) if s not in used]
        # (none: the load's result; a store has none, so any: the write waits for whatever else has it too)
        late = not free and own.wr != NONE
        if not late:
            rd = free[0] if free else 0
    sb = own.wr if late else rd
    for at in ends:
        c = code[at].control
        code[at].control = replace(c, wait=c.wait | 1 << sb)
        if at == pc + 16 and stall < 2:         # (a scoreboard is set a cycle after its instruction)
            stall = 2
    code[pc].control = replace(code[pc].control, rd=rd, stall=stall)
    return late


def fix(path, but=()):
    """-> places kept, those by the load's own result"""
    data, syms = elfimg.load(path)
    code, starts = code_of(data, syms)
    if not starts:
        raise SystemExit("load_barriers: %s has no kernels" % path)
    eff = {pc: operands(i) for pc, i in code.items()}
    old = {pc: i.control for pc, i in code.items()}
    kept = late = 0
    while True:                                 # (one round, and one that finds nothing)
        todo = {}
        for pc, end, _, _, ways in places(code, eff, wanted(starts, but)):
            todo.setdefault(pc, ([], set()))[0].append(end)
            todo[pc][1].update(ways)
        if not todo:
            break
        for pc, (ends, ways) in todo.items():
            kept += len(ends)
            late += len(ends) * keep(code, eff, pc, ends, ways)
    with open(path, "r+b") as f:
        base = rodata_at(f.read())
        for pc, c in old.items():
            if code[pc].control != c:
                f.seek(base + pc)
                f.write((int.from_bytes(data[pc:pc + 16], "little") & (1 << 105) - 1 | code[pc].control.word()).to_bytes(16, "little"))
    return kept, late


def main():
    args, but = sys.argv[1:], ()
    show = "--list" in args
    args = [a for a in args if a != "--list"]
    if "--but" in args:
        i = args.index("--but")
        but = tuple(args[i + 1].split(","))
        del args[i:i + 2]
    if not args:
        sys.exit("usage: load_barriers.py [--list] [--but PREFIX,..] OBJ...")
    for path in args:
        if show:
            code, starts = code_of(*elfimg.load(path))
            for pc, end, hit, d, _ in places(code, None, wanted(starts, but)):
                print("%s %s %s: %s written at %s, %d cycles after it or more" % (os.path.basename(path), names(starts, pc), code[pc].form.name, regs(hit), names(starts, end), d))
        else:
            print("load_barriers: %s: %d places kept, %d of them by the load's result" % ((os.path.basename(path),) + fix(path, but)))


if __name__ == "__main__":
    main()
