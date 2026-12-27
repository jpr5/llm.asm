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
  --isa sm70, sm120               another pack's objects (sm86)
  --but k_x_,k_h_                 not in the kernels whose names start so (TIE's own set their scoreboards
                                  themselves, and their bytes are the ones that cards ran: test_load_barriers.py)
Exit status 1 if an object has none of the kernels or a place cannot be
kept that way."""
import bisect
import os
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fmnmx_stalls import rodata_at  # noqa: E402  (and the tools' paths)
import elfimg  # noqa: E402
from codec import Control  # noqa: E402

NONE, RZ, PAD = 7, 255, b"\x90" * 16
# By the opcode, an instruction word's low 12 bits, which sm70, sm86 and sm120 share: how many registers it writes from
# bits 16..23 on.  One that isn't here ends the search: a new instruction has to be looked at first
WRITES = {op: 1 for op in (
    0x207, 0x807, 0x208, 0x209, 0x210, 0x212, 0x216, 0x217, 0x219, 0x220, 0x221, 0x223, 0x224, 0x226, 0x230, 0x231, 0x232, 0x239, 0x23e, 0x245, 0x248, 0x304, 0x305, 0x308,
    0x309, 0x3a8, 0x421, 0x424, 0x430, 0x589, 0x624, 0x803, 0x806, 0x810, 0x812, 0x816, 0x817, 0x819, 0x820, 0x823, 0x824, 0x848, 0x919, 0x9a8, 0xb82, 0xf89)}
WRITES.update({op: 2 for op in (0x225, 0x825, 0x228, 0x229, 0x22b, 0x236, 0x310, 0x312, 0x313, 0x805)})       # WIDE, binary64, HMMA.884
WRITES.update({op: 4 for op in (0x237, 0x23c, 0x83b, 0x97e)})                                   # IMMA, HMMA, LDSM, a load of 32 bytes
WRITES.update({op: 0 for op in (0x20b, 0x20c, 0x80c, 0x386, 0x986, 0x388, 0x988, 0x5ab, 0x804, 0x82d, 0x82e, 0x882, 0x918, 0x947, 0x948, 0x94d, 0x98f, 0x992, 0x9ab, 0xb1d)})
LDG, LDS, STG, STS, ATOMG = (0x381, 0x981), (0x984,), (0x386, 0x986), (0x388, 0x988), (0x3a8, 0x9a8)
LATE = {0x381: "LDG", 0x981: "LDG", 0x97e: "LDG.256", 0x984: "LDS", 0x83b: "LDSM", 0x386: "STG", 0x986: "STG", 0x388: "STS", 0x988: "STS", 0x3a8: "ATOMG", 0x9a8: "ATOMG",
        0x589: "SHFL", 0xf89: "SHFL"}

# those with a predicate among their results: comparisons, VOTE, and the carries of additions, LOP3, IMAD, SHFL, atomics, minima
SETS = {0x20b, 0x20c, 0x80c, 0x806, 0x210, 0x810, 0x212, 0x812, 0x224, 0x824, 0x225, 0x825, 0x217, 0x817, 0x248, 0x848, 0x589, 0xf89, 0x3a8, 0x9a8}
TWO = {0x20b, 0x20c, 0x80c, 0x210, 0x810}       # ... and a second one


def span(r, n):
    return ((1 << n) - 1) << r if r != RZ else 0


class Ins:
    """an instruction: what it writes; what it reads late, when its unit takes it; its guard, its control word"""
    __slots__ = ("op", "guard", "control", "writes", "late", "target", "sets", "test", "adds", "made")

    def __init__(self, w, pc, isa):
        op = self.op = w & 0xfff
        if op not in WRITES:
            raise SystemExit("load_barriers: an instruction that it doesn't know, %#x, at %#x" % (op, pc))
        d, a, b = w >> 16 & 255, w >> 24 & 255, w >> 32 & 255
        size = {5: 2, 6: 4}.get(w >> 73 & 7, 1)
        self.guard, self.control = w >> 12 & 15, Control.decode(w)
        self.writes = span(d, size if op in LDG + LDS else WRITES[op]) if WRITES.get(op) or op in LDG + LDS else 0
        if op == 0x97e:
            self.writes |= span(w >> 64 & 255, 4)
        self.late = 0
        if op in LATE:
            self.late = span(a, 2 if op in LDG + STG + ATOMG + (0x97e,) else 1)
            if op in STG + STS + ATOMG:
                self.late |= span(b, size if op not in ATOMG else 1)
        # the predicates it may set (R2P: any); a comparison of a register with a number, an addition to one
        self.sets = 127 if op == 0x804 else (1 << (w >> 81 & 7) | (1 << (w >> 84 & 7) if op in TWO else 0)) & 127 if op in SETS else 0
        self.test = self.adds = None
        imm = w >> 32 & 0xffffffff
        if op == 0x80c and w >> 64 & 0x3f18d00 == 0x3f00000 and w >> 76 & 7:
            signed = w >> 73 & 1
            self.test = (w >> 81 & 7, a, signed, w >> 76 & 7, imm - (1 << 32) if signed and imm >> 31 else imm)
        if op == 0x810 and w >> 64 & 0x7ffffff == 0x7ffe0ff and self.guard == 7 and d == a:
            self.adds = (d, imm - (1 << 32) if imm >> 31 else imm)
        # what else says how large a register is: ("number", lo, hi) | ("sum", register, number) | ("either", two registers) | ..
        self.made = None
        c, top = w >> 64 & 255, w >> 72 & 255
        if self.guard == 7 and d != RZ:
            if op == 0x424:
                self.made = "number", imm, imm
            elif op == 0x812 and top == 0xc0 and c == RZ:       # & a number
                self.made = "number", 0, imm
            elif op == 0x819 and a == RZ and w >> 73 & 7 == 3 and w >> 80 & 1:  # >> a number, unsigned
                self.made = "shift", b, w >> 32 & 31
            elif op == 0x810 and w >> 64 & 0x7ffffff == 0x7ffe0ff and d != a:
                self.made = "sum", a, imm - (1 << 32) if imm >> 31 else imm
            elif op == 0x210 and w >> 64 & 0x7ffffff == 0x7ffe0ff and b == RZ and w >> 40 & 0xffffff == 0:
                self.made = "sum", a, 0
            elif op == 0x207:
                self.made = "either", a, b
            elif op == 0x210 and w >> 64 & 0x7ffffff == 0x7ffe0ff and w >> 40 & 0xffffff == 0:
                self.made = "times", a, 1, b                    # (a register times a number and another one)
            elif op == 0x824 and imm < 1 << 31:
                self.made = "times", a, imm, c
            elif op in (0x624, 0xb82) and a == RZ:
                self.made = "bank", (w >> 40 & 0x3fff) * 4
        if op == 0x20c and w >> 64 & 0x3f18d00 == 0x3f00000 and w >> 76 & 7:
            self.test = (w >> 81 & 7, a, w >> 73 & 1, w >> 76 & 7, ("R", b))
        self.target = None
        if op == 0x947:
            if isa == "sm120":
                rel, top = (w >> 16 & 255) << 2 | (w >> 34 & 0x3fffffff) << 10 | (w >> 64 & 0x3ffff) << 40, 58
            else:
                rel, top = w >> 32 & 0xffffffff | (w >> 64 & 0x3ffff) << 32, 50
            self.target = pc + 16 + (rel - (1 << top) if rel >> top - 1 else rel)


WRITES.update({op: 0 for op in LDG + LDS})      # (by its size)


def code_of(data, syms, isa="sm86"):
    """-> {pc: instruction}, [(offset, kernel)] of an image"""
    starts = sorted((a, n) for n, a in syms.items() if n.startswith("k_") and "." not in n)
    code = {}
    for pc in range(starts[0][0], len(data) - 15, 16) if starts else ():
        b = data[pc:pc + 16]
        if b != PAD and any(b):                 # (nasm's and the kernels' own padding)
            code[pc] = Ins(int.from_bytes(b, "little"), pc, isa)
    return code, starts


def after(code, pc):
    """what may run next"""
    i = code[pc]
    out = []
    if i.op == 0x947 and i.guard != 15:
        out.append(i.target)
    if i.op not in (0x947, 0x94d) or i.guard != 7:
        out.append(pc + 16)
    return [x for x in out if x in code]


def wanted(starts, but):
    """is a kernel's code to be looked at?"""
    at = [a for a, _ in starts]
    return lambda pc: not starts[bisect.bisect_right(at, pc) - 1][1].startswith(but) if but else True


def places(code, look=lambda pc: True):
    """-> [(load's pc, the write's, registers, cycles between them at least, pcs on the way)]"""
    out = []
    for pc, i in sorted(code.items()):
        src = i.late
        if i.guard == 15 or not src or not look(pc):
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
                hit = e.writes & src if e.guard != 15 else 0
                if hit and i.guard != 7 and e.guard == i.guard ^ 8 and n == pc + 16:
                    hit = 0                     # (the lanes that the load left out)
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


# ---- the same with what a path knows: a load runs where its guard is true, and a loop is left where its counter says so, so many
# ways through a kernel are none.  Facts: a predicate's value; the comparison that made it; a register's bounds
WHOLE = ((0, (1 << 32) - 1), (-(1 << 31), (1 << 31) - 1))       # unsigned, signed


class Facts:
    __slots__ = ("known", "made", "bounds", "sums")
    given = {}                                  # what a kernel is promised of its constant bank: {offset: (least, most)}

    def __init__(self, known=(), made=(), bounds=(), sums=()):
        # sums: a register that is another one and a number
        self.known, self.made, self.bounds, self.sums = dict(known), dict(made), dict(bounds), dict(sums)

    def copy(self):
        return Facts(self.known, self.made, self.bounds, self.sums)

    def key(self):
        return frozenset(self.known.items()), frozenset(self.made.items()), frozenset(self.bounds.items()), frozenset(self.sums.items())

    def range(self, r, s):
        """register r's bounds, signed or not"""
        if r == RZ:
            return 0, 0
        lo, hi = self.bounds.get((r, s), WHOLE[s])
        a, b = self.bounds.get((r, 1 - s), WHOLE[1 - s])        # (the same number where neither sign bit is set)
        return (max(lo, a), min(hi, b)) if a >= 0 and b < 1 << 31 else (lo, hi)

    def narrow(self, r, s, lo, hi):
        """r is within these too -> False: it can't be"""
        if r == RZ:
            return lo <= 0 <= hi
        a, b = self.range(r, s)
        lo, hi = max(lo, a), min(hi, b)
        if lo > hi:
            return False
        if (lo, hi) != (a, b):
            self.bounds[r, s] = lo, hi
            for x, (y, n) in list(self.sums.items()):
                y, n = (y, -n) if x == r else (x, n) if y == r else (None, 0)
                if y is not None:
                    a, b = self.range(y, s)                     # (y = r + n, where that can't have gone round)
                    if WHOLE[s][0] <= a - n and b - n <= WHOLE[s][1] and not self.narrow(y, s, lo + n, hi + n):
                        return False
        return True

    def assume(self, p, value):
        """predicate p is so -> False: it can't be"""
        if p & 8:
            p, value = p & 7, not value
        if p == 7:
            return value
        if self.known.get(p, value) != value:
            return False
        self.known[p] = value
        if p in self.made:
            r, s, how, n = self.made[p]
            how = how if value else 7 - how                     # LT 1 GE 6, EQ 2 NE 5, LE 3 GT 4
            low, high = self.range(r, s)
            a, b = self.range(n[1], s) if type(n) is tuple else (n, n)
            lo, hi = {1: (low, b - 1), 2: (a, b), 3: (low, b), 4: (a + 1, high), 5: (low + (low == a == b), high - (high == a == b)), 6: (a, high)}[how]
            if lo > hi or not self.narrow(r, s, lo, hi):
                return False
            if type(n) is tuple:
                low, high = self.range(r, s)
                lo, hi = {1: (low + 1, b), 2: (low, high), 3: (low, b), 4: (a, high - 1), 5: (a, b), 6: (a, high)}[how]
                if lo > hi or not self.narrow(n[1], s, lo, hi):
                    return False
        return True

    def step(self, i):
        """after instruction i, a branch or an exit aside"""
        gone = lambda r: i.writes >> r & 1
        if i.adds:
            r, n = i.adds
            for s in (0, 1):
                b = self.range(r, s)
                self.bounds.pop((r, s), None)
                fits = WHOLE[s][0] <= b[0] + n and b[1] + n <= WHOLE[s][1]
                if fits:
                    self.bounds[r, s] = b[0] + n, b[1] + n
                for p, (q, t, how, m) in list(self.made.items()):
                    if t == s and type(m) is tuple and r in (q, m[1]) or t == s and q == r and not fits:
                        del self.made[p]
                    elif t == s and q == r:
                        self.made[p] = q, t, how, m + n
            self.sums = {x: (y, m - n) if y == r else (y, m + n) if x == r else (y, m) for x, (y, m) in self.sums.items()}
        elif i.writes and i.guard != 15:
            d, new = i.writes.bit_length() - 1, {}
            if i.made:
                for s in (0, 1):
                    if i.made[0] == "number":
                        lo, hi = i.made[1:]
                        lo, hi = (lo - (1 << 32), hi - (1 << 32)) if s and lo >> 31 else (lo, hi) if not s or hi < 1 << 31 else WHOLE[s]
                    elif i.made[0] == "bank":
                        lo, hi = self.given.get(i.made[1], WHOLE[s])
                    elif i.made[0] == "shift":
                        lo, hi = (x >> i.made[2] for x in self.range(i.made[1], 0))
                    elif i.made[0] == "times":
                        x, y = self.range(i.made[1], s), self.range(i.made[3], s)
                        lo, hi = x[0] * i.made[2] + y[0], x[1] * i.made[2] + y[1]
                    elif i.made[0] == "sum":
                        lo, hi = (x + i.made[2] for x in self.range(i.made[1], s))
                    else:
                        x, y = self.range(i.made[1], s), self.range(i.made[2], s)
                        lo, hi = min(x[0], y[0]), max(x[1], y[1])
                    if WHOLE[s][0] <= lo and hi <= WHOLE[s][1] and (lo, hi) != WHOLE[s]:
                        new[d, s] = lo, hi
            self.bounds = {k: b for k, b in self.bounds.items() if not gone(k[0])}
            self.made = {p: m for p, m in self.made.items() if not gone(m[0]) and not (type(m[3]) is tuple and m[3][1] != RZ and gone(m[3][1]))}
            self.sums = {x: y for x, y in self.sums.items() if not gone(x) and not gone(y[0])}
            self.bounds.update(new)
            if i.made and i.made[0] == "sum" and i.made[1] != RZ:
                self.sums[d] = i.made[1:]
        if i.sets and i.guard != 15:
            for p in range(7):
                if i.sets >> p & 1:
                    self.known.pop(p, None)
                    self.made.pop(p, None)
            if i.test and i.guard == 7 and i.test[0] != 7:
                p, r, s, how, n = i.test
                lo, hi = self.range(r, s)
                a, b = self.range(n[1], s) if type(n) is tuple else (n, n)
                yes, no = {1: (hi < a, lo >= b), 2: (lo == hi == a == b, hi < a or lo > b), 3: (hi <= a, lo > b), 4: (lo > b, hi <= a),
                           5: (hi < a or lo > b, lo == hi == a == b), 6: (lo >= b, hi < a)}[how]
                if yes or no:
                    self.known[p] = yes
                self.made[p] = r, s, how, n

    def meet(self, other):
        """what both know"""
        k = {p: v for p, v in self.known.items() if other.known.get(p) == v}
        m = {p: v for p, v in self.made.items() if other.made.get(p) == v}
        b = {x: (min(v[0], other.bounds[x][0]), max(v[1], other.bounds[x][1])) for x, v in self.bounds.items() if x in other.bounds}
        return Facts(k, m, b, {x: y for x, y in self.sums.items() if other.sums.get(x) == y})


def ways(code, pc, facts):
    """[(what may run after pc, the facts there)]"""
    i = code[pc]
    out = []
    if i.op == 0x947 and i.guard != 15:
        f = facts.copy()
        if f.assume(i.guard, True):
            out.append((i.target, f))
    if i.op in (0x947, 0x94d):
        if i.guard != 7:
            f = facts.copy()
            if f.assume(i.guard ^ 8, True):
                out.append((pc + 16, f))
    else:
        f = facts.copy()
        f.step(i)
        out.append((pc + 16, f))
    return [(n, f) for n, f in out if n in code]


def known_at(code, start):
    """{pc: Facts} of a kernel, on every way to it from its start"""
    at, seen, todo = {start: Facts()}, {}, [start]
    while todo:
        pc = todo.pop()
        for n, f in ways(code, pc, at[pc]):
            if n in at:
                m = at[n].meet(f)
                if m.key() == at[n].key():
                    continue
                seen[n] = seen.get(n, 0) + 1
                if seen[n] > 8:                 # (a counter that goes on and on)
                    was = at[n].bounds                  # (the end that moves is given up)
                    m.bounds = {k: (b[0] if b[0] == was[k][0] else WHOLE[k[1]][0], b[1] if b[1] == was[k][1] else WHOLE[k[1]][1]) for k, b in m.bounds.items() if k in was}
                f = m
            at[n] = f
            todo.append(n)
    return at


def real_places(code, starts, look=lambda pc: True, given={}, most=200000):
    """places(), without those that no way with facts that agree gets to.  given: {kernel: {offset in its constant bank: (least, most)}}"""
    out, facts, of = [], {}, wanted_start(starts)
    for pc, end, hit, d, w in places(code, look):
        out.append((of(pc), pc, end, hit, d, w))
    left = {}
    for k, pc, *_ in out:
        left.setdefault((k, pc), None)
    for k, pc in left:
        Facts.given = given.get(dict(starts)[k], {})
        if k not in facts:
            facts[k] = known_at(code, k)
        left[k, pc] = reached(code, pc, facts[k].get(pc), most)
    return [(pc, end, hit, d, w) for k, pc, end, hit, d, w in out if left[k, pc] is None or end in left[k, pc]]


def reached(code, pc, facts, most):
    """the writes that a register of the load at pc is still to be read before; None: too many ways to tell"""
    i, found, seen = code[pc], set(), set()
    if facts is None:                           # (no way gets to the load)
        return found
    f = facts.copy()
    if not f.assume(i.guard, True):
        return found
    held = sum(1 << s for s in (i.control.rd, i.control.wr) if s != NONE)
    todo = ways(code, pc, f)
    while todo:
        at, f = todo.pop()
        e = code[at]
        if e.control.wait & held or (at, f.key()) in seen:
            continue
        seen.add((at, f.key()))
        if len(seen) > most:
            return None
        if e.writes & i.late and e.guard != 15 and f.copy().assume(e.guard, True):
            found.add(at)
            if e.guard == 7:
                continue
        todo += ways(code, at, f)
    return found


def wanted_start(starts):
    at = [a for a, _ in starts]
    return lambda pc: at[bisect.bisect_right(at, pc) - 1]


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


def keep(code, pc, ends, ways):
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


def fix(path, but=(), isa="sm86"):
    """-> places kept, those by the load's own result"""
    data, syms = elfimg.load(path)
    code, starts = code_of(data, syms, isa)
    if not starts:
        raise SystemExit("load_barriers: %s has no kernels" % path)
    old = {pc: i.control for pc, i in code.items()}
    kept = late = 0
    while True:                                 # (one round, and one that finds nothing)
        todo = {}
        for pc, end, _, _, ways in places(code, wanted(starts, but)):
            todo.setdefault(pc, ([], set()))[0].append(end)
            todo[pc][1].update(ways)
        if not todo:
            break
        for pc, (ends, ways) in todo.items():
            kept += len(ends)
            late += len(ends) * keep(code, pc, ends, ways)
    with open(path, "r+b") as f:
        base = rodata_at(f.read())
        for pc, c in old.items():
            if code[pc].control != c:
                f.seek(base + pc)
                f.write((int.from_bytes(data[pc:pc + 16], "little") & (1 << 105) - 1 | code[pc].control.word()).to_bytes(16, "little"))
    return kept, late


def main():
    args, but, isa = sys.argv[1:], (), "sm86"
    show = "--list" in args
    args = [a for a in args if a != "--list"]
    for name in ("--but", "--isa"):
        if name in args:
            i = args.index(name)
            but, isa = (tuple(args[i + 1].split(",")), isa) if name == "--but" else (but, args[i + 1])
            del args[i:i + 2]
    if not args:
        sys.exit("usage: load_barriers.py [--list] [--isa sm70|sm86|sm120] [--but PREFIX,..] OBJ...")
    for path in args:
        if show:
            code, starts = code_of(*elfimg.load(path), isa)
            for pc, end, hit, d, _ in places(code, wanted(starts, but)):
                print("%s %s %s: %s written at %s, %d cycles after it or more" % (os.path.basename(path), names(starts, pc), LATE[code[pc].op], regs(hit), names(starts, end), d))
        else:
            print("load_barriers: %s: %d places kept, %d of them by the load's result" % ((os.path.basename(path),) + fix(path, but, isa)))


if __name__ == "__main__":
    main()
