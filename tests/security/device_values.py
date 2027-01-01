#!/usr/bin/env python3
"""device_values.py OBJECT ROOTS [--of PART] [--loads]

What a device or its firmware says, on its way through a driver written in assembly.  A value that was read from a register or from
memory that the device writes must not become an address, a length or the number of a loop's turns before it was held against something.

  OBJECT   an object or program for x86-64, with its symbols (binutils' objdump and nm read it)
  ROOTS    a file; its first word says what a line is:
             ptr NAME ...     variables with the address of registers or shared memory
             area NAME ...    memory of the image that the device may write
             reads NAME ...   functions whose answer (rax) is the device's
             skip NAME ...    functions that aren't looked at, each with a reason in a comment
             allow FUNCTION KIND N  # why it's safe    found places that were read by somebody; one that is no longer found is an error, too
  --of     only the functions that are in this object, which OBJECT was linked from
  --loads  every read of the areas instead: function, address, the instruction

Kinds: address (part of a memory operand), length (rep's count), turns (a loop counts up to it, or down from it), divisor.

How: each function's instructions are walked along their jumps; registers, saved registers, variables, arguments and answers carry
where a value came from.  A comparison with anything but 0 or -1 counts as holding it against something, and so do a mask below 65536 and a subtraction
whose borrow is looked at.
It is a rule for finding places to read, not a proof: a comparison may be the wrong one, and memory reached through other pointers isn't seen.
"""
import collections
import re
import subprocess
import sys

R64 = "rax rcx rdx rbx rsp rbp rsi rdi r8 r9 r10 r11 r12 r13 r14 r15".split()
REG = {}
for i, r in enumerate(R64):
    if i < 8:
        b = r[1:]
        REG.update({r: r, "e" + b: r, b: r})
        for x in ((b[0] + "l", b[0] + "h") if b[1] == "x" else (b + "l",)):
            REG[x] = r
    else:
        REG.update({r: r, r + "d": r, r + "w": r, r + "b": r})
SAVED = {"rbx", "rbp", "r12", "r13", "r14", "r15", "rsp"}
READS = {"cmp", "test", "bt", "push", "call", "jmp", "nop", "nopw", "nopl", "prefetchnta", "prefetcht0"}
MOVES = {"mov", "movzx", "movsx", "movsxd", "movabs", "lea", "movnti", "movbe", "bsr", "bsf", "popcnt", "lzcnt", "tzcnt"}
ARITH = set("add sub or xor imul shl shr sar rol ror adc sbb neg not bswap inc dec shld shrd and bts btr xadd".split())
JUMP = re.compile(r"j[a-z]+$")
NONE = frozenset()
D = frozenset({("D",)})


class Ins:
    __slots__ = ("at", "op", "a", "to", "ref", "text")

    def __init__(self, at, text):
        self.at, self.text = at, text
        text, _, note = text.partition("#")
        m = re.search(r"<([^>]+)>", note)
        self.ref = m[1] if m else None
        self.op, _, rest = text.strip().partition(" ")
        rest = rest.strip()
        while self.op in ("lock", "notrack", "bnd", "data16", "cs", "ds"):
            self.op, _, rest = rest.partition(" ")
            rest = rest.strip()
        if self.op in ("rep", "repz", "repnz"):
            self.op += " " + rest.split(" ")[0]
            rest = rest.partition(" ")[2].strip()
        m = re.match(r"([0-9a-f]+) <([^>]+)>$", rest)
        self.to = (int(m[1], 16), m[2]) if m else None
        self.a = [] if m or not rest else [x.strip() for x in re.split(r",(?![^\[]*\])", rest)]


def functions(obj):
    """{name: [Ins]}: from one symbol without a point to the next"""
    text = subprocess.run(["objdump", "-d", "-z", "-M", "intel", "--no-show-raw-insn", "-w", obj], capture_output=True, text=True, check=True).stdout
    out, now = collections.OrderedDict(), None
    for l in text.splitlines():
        m = re.match(r"([0-9a-f]+) <([^>]+)>:$", l)
        if m:
            if "." not in m[2][1:] or now is None:
                now = out.setdefault(m[2], [])
            continue
        m = re.match(r"\s*([0-9a-f]+):\s+(\S.*)$", l)
        if m and now is not None and "(bad)" not in m[2]:
            now.append(Ins(int(m[1], 16), m[2]))
    return out


def operand(x, ins):
    """a memory operand's registers and its variable: (regs, symbol or None, text), or None"""
    m = re.search(r"\[([^\]]*)\]", x)
    if m:
        regs = [REG[r] for r in re.findall(r"[a-z][a-z0-9]*", m[1]) if r in REG]
        return regs, ins.ref if "rip" in m[1] else None, m[1]
    return ([], ins.ref, x) if re.search(r"\bds:0x[0-9a-f]+$", x) else None


def number(x):
    try:
        return int(x, 0)
    except ValueError:
        return None


def values(ts):
    return frozenset(t for t in ts if t[0] == "V")


def base(sym):
    return sym.split("+")[0] if sym else None


class Scan:
    def __init__(self, funcs, roots):
        self.f = funcs
        self.ptr, self.area, self.reads, self.skip = (roots[k] for k in ("ptr", "area", "reads", "skip"))
        self.args = collections.defaultdict(lambda: collections.defaultdict(frozenset))     # function -> register -> tags
        self.rets, self.vars = collections.defaultdict(frozenset), collections.defaultdict(frozenset)
        self.found, self.loads, self.busy = {}, {}, True
        self.spans, self.counts = {}, {}
        self.kills = {}                                     # function -> what it, or one that it calls, writes and doesn't put back
        calls = {}
        for name, code in funcs.items():
            pushed = {REG[i.a[0]] for i in code if i.op == "push" and i.a and i.a[0] in REG} & {REG[i.a[0]] for i in code if i.op == "pop" and i.a and i.a[0] in REG}
            k = {REG[i.a[0]] for i in code if i.a and i.a[0] in REG and i.op not in READS and not i.op.startswith("j")} - pushed
            k |= {"rcx", "rdi", "rsi"} - pushed if any(i.op.startswith("rep") or i.op[:-1] in ("movs", "stos", "lods") for i in code) else set()
            k |= {"rdx"} - pushed if any(i.op in ("mul", "div", "idiv", "rdtsc") for i in code) else set()
            self.kills[name] = k | {"rax"}
            calls[name] = ({self.name_of(i.to[1]) for i in code if i.to and (i.op == "call" or JUMP.match(i.op))} - {name}, pushed)
        more = True
        while more:
            more = False
            for name, (to, pushed) in calls.items():
                k = set().union(*[self.kills.get(t, set(R64) - SAVED) for t in to]) - pushed - self.kills[name]
                if k:
                    self.kills[name] |= k
                    more = True

    def name_of(self, target):
        t = target.split("+")[0]
        return t if t in self.f else t.split(".")[0]

    def grow(self, table, key, tags):
        if tags - table[key]:
            table[key] = table[key] | tags
            self.busy = True

    def run(self):
        for _ in range(12):
            self.busy, self.found, self.loads = False, {}, {}
            for name in self.f:
                if name not in self.skip:
                    self.walk(name)
            if not self.busy:
                break
        return self.found

    def loops(self, name, code):
        """from where a jump leads back to, to that jump; self.counts: the registers that go up or down by one"""
        if name not in self.spans:
            self.spans[name] = [(i.to[0], i.at) for i in code if i.to and JUMP.match(i.op) and code[0].at <= i.to[0] <= i.at]
            self.counts[name] = {REG[i.a[0]] for i in code if i.op in ("inc", "dec") and i.a[0] in REG}
        return self.spans[name]

    def walk(self, name):
        code = self.f[name]
        where = {ins.at: k for k, ins in enumerate(code)}
        states, todo, turns = {0: ({r: t for r, t in self.args[name].items() if t}, ())}, [0], 0
        while todo and turns < 60000:
            turns += 1
            k = todo.pop()
            if k >= len(code):
                continue
            ins, nexts = code[k], []
            s = dict(states[k][0])
            stack = self.step(name, code, k, ins, s, states[k][1])
            if JUMP.match(ins.op) or ins.op == "loop":
                if ins.to and ins.to[0] in where:
                    nexts.append(where[ins.to[0]])
                elif ins.to:                                # a jump into another function is its call
                    self.leave(name, s, self.rets[self.call(ins.to[1], s, name)])
            if ins.op == "ret":
                self.leave(name, s, NONE)
            if ins.op not in ("jmp", "ret", "ud2", "hlt"):
                nexts.append(k + 1)
            for n in nexts:
                old = states.get(n)
                if old is None:
                    states[n] = (s, stack)
                    todo.append(n)
                    continue
                new = {r: old[0].get(r, NONE) | s.get(r, NONE) for r in set(old[0]) | set(s)}
                if any(new[r] != old[0].get(r, NONE) for r in new):
                    states[n] = (new, old[1])
                    todo.append(n)

    def leave(self, name, s, more):
        self.grow(self.rets, name, s.get("rax", NONE) | more)

    def call(self, target, s, name):
        t = self.name_of(target)
        if t in self.f and t != name:
            for r, tags in s.items():
                if r in R64 and tags:
                    self.grow(self.args[t], r, tags)
        return t

    def hit(self, name, ins, kind, tags):
        v = values(tags)
        if v:
            self.found.setdefault((name, kind), {})[ins.at] = (ins.text, sorted({t[1] for t in v}))

    def load(self, name, ins, s, x):
        """what a memory operand gives"""
        regs, sym, text = operand(x, ins)
        b = base(sym)
        if any(("D",) in s.get(r, NONE) for r in regs) or b in self.area:
            self.loads.setdefault(name, set()).add((ins.at, ins.text))
            return frozenset({("V", "%s+%x" % (name, ins.at - self.f[name][0].at))})
        if b in self.ptr:
            return D
        if sym:
            return s["." + sym] if "." + sym in s else self.vars[sym]
        return s.get("[" + text, NONE) if regs in (["rsp"], ["rbp"]) else NONE

    def step(self, name, code, k, ins, s, stack):
        op, a = ins.op, ins.a
        nxt = code[k + 1] if k + 1 < len(code) else None
        turn = any(a <= ins.at <= b for a, b in self.loops(name, code))
        back = nxt is not None and nxt.to and JUMP.match(nxt.op) and nxt.op != "jmp" and code[0].at <= nxt.to[0] <= ins.at

        def get(r):
            return s.get(r, NONE)

        def of(x):
            return get(REG[x]) if x in REG else self.load(name, ins, s, x) if operand(x, ins) else NONE

        if op not in ("lea", "nop", "nopw", "nopl", "prefetchnta", "prefetcht0"):
            for x in a:
                for r in (operand(x, ins) or ((),))[0]:
                    self.hit(name, ins, "address", get(r))
        if op.startswith("rep"):
            self.hit(name, ins, "length", get("rcx"))
            s["rcx"] = NONE
        elif op == "push":
            return ((of(a[0]) if a else NONE),) + stack[:40]
        elif op == "pop":
            if a and a[0] in REG:
                s[REG[a[0]]] = stack[0] if stack else NONE
            return stack[1:]
        elif op == "call":
            t = self.call(ins.to[1], s, name) if ins.to else None
            for r in list(s):
                if r in (self.kills[t] if t in self.kills else set(R64) - SAVED):
                    del s[r]
            s["rax"] = frozenset({("V", "%s+%x" % (name, ins.at - code[0].at))}) if t in self.reads else self.rets[t] if t else NONE
        elif op in ("div", "idiv") and a:
            self.hit(name, ins, "divisor", of(a[0]))
            s["rax"] = s["rdx"] = values(get("rax") | get("rdx"))
        elif op in ("cmp", "test", "bt") and len(a) == 2:
            t = [of(x) for x in a]
            n = number(a[1])
            zero = op == "test" and a[0] == a[1] or op == "cmp" and n in (0, -1, 0xffffffff, 0xffffffffffffffff)
            if op == "cmp" and n is None and turn and nxt.op not in ("je", "jne") and any(x in REG and REG[x] in self.counts[name] for x in a):
                self.hit(name, ins, "turns", t[0] | t[1])
            if not zero:
                gone = values(t[0] | t[1])
                for r in list(s):
                    s[r] = s[r] - gone
                for x in a:                                 # (a variable that was held against something, for the rest of the function)
                    o = operand(x, ins)
                    if o and o[1]:
                        s["." + o[1]] = NONE
        elif op in MOVES and len(a) == 2:
            o = operand(a[1], ins)
            if op == "lea":
                t = D if o and o[1] and base(o[1]) in self.area else frozenset().union(*[get(r) for r in o[0]]) if o else NONE
            else:
                t = of(a[1])
                if t is NONE and ins.ref and base(ins.ref) in self.area and not o:
                    t = D
            if a[0] in REG:
                s[REG[a[0]]] = t
            else:
                o = operand(a[0], ins)
                if o and o[1]:
                    s["." + o[1]] = t
                    self.grow(self.vars, o[1], t)
                elif o and o[0] in (["rsp"], ["rbp"]):
                    s["[" + o[2]] = t
        elif op.startswith("cmov") and len(a) == 2:         # (the smaller of two: compared before, so nothing is left of the first)
            s[REG[a[0]]] = get(REG[a[0]]) | of(a[1])
        elif op == "xchg" and len(a) == 2 and a[0] in REG and a[1] in REG:
            x, y = REG[a[0]], REG[a[1]]
            s[x], s[y] = get(y), get(x)
        elif op in ARITH and a and a[0] in REG:
            d = REG[a[0]]
            if turn and (op == "dec" or op == "sub" and number(a[1]) is not None and back):
                self.hit(name, ins, "turns", get(d))
            t, n = get(d), number(a[1]) if len(a) > 1 else None
            if op == "xor" and len(a) == 2 and a[0] == a[1]:
                t = NONE
            elif op == "and" and n is not None and 0 <= n < 65536:
                t = t - values(t)
            elif len(a) == 3 and op == "imul":
                t = of(a[1])
            elif op == "sub" and nxt is not None and nxt.op in ("jb", "jae", "ja", "jbe"):
                gone = values(t | of(a[1]))
                for r in list(s):
                    s[r] = s[r] - gone
                t = t - gone
            elif len(a) > 1:
                more = of(a[1])
                t = values(t | more) if op == "sub" and D <= t and D <= more else t | more
            s[d] = t
        elif op in ("rdtsc", "cpuid", "syscall"):
            s["rax"] = s["rdx"] = NONE
        elif a and a[0] in REG and not op.startswith("set"):
            s[REG[a[0]]] = NONE
        return stack


def read_roots(path):
    roots, allow = {k: set() for k in ("ptr", "area", "reads", "skip")}, {}
    with open(path, encoding="utf-8") as f:
        for n, l in enumerate(f, 1):
            w = l.split("#")[0].split()
            if w[:1] == ["allow"]:
                allow[(w[1], w[2])] = int(w[3])
                continue
            if w and w[0] not in roots:
                sys.exit("%s:%d: %r?" % (path, n, w[0]))
            if w:
                roots[w[0]].update(w[1:])
    return roots, allow


def main():
    a, of = sys.argv[1:], None
    if "--of" in a:
        k = a.index("--of")
        of = a[k + 1]
        del a[k:k + 2]
    obj, path = [x for x in a if not x.startswith("--")]
    funcs, (roots, allow) = functions(obj), read_roots(path)
    if of:                                                  # (calls out of the driver give nothing back, and get nothing)
        mine = set(subprocess.run(["nm", of], capture_output=True, text=True, check=True).stdout.split())
        funcs = collections.OrderedDict((n, f) for n, f in funcs.items() if n in mine)
    names = set(subprocess.run(["nm", obj], capture_output=True, text=True, check=True).stdout.split())
    scan = Scan(funcs, roots)
    found, bad = scan.run(), 0
    if "--loads" in a:
        for f, ls in scan.loads.items():
            for at, text in sorted(ls):
                print("%-34s %6x  %s" % (f, at - funcs[f][0].at, re.sub(r"\s+", " ", text)))
        return 0
    for (f, kind), places in sorted(found.items()):
        if allow.get((f, kind), 0) != len(places):
            bad += 1
            print("%s  %s: %d, %d allowed" % (f, kind, len(places), allow.get((f, kind), 0)))
            for at, (text, src) in sorted(places.items()):
                print("    %5x  %-60s from %s" % (at - funcs[f][0].at, re.sub(r"\s+", " ", text)[:60], " ".join(src[:3])))
    for key in sorted(set(allow) - set(found)):
        bad += 1
        print("%s  %s: allowed, and no longer there" % key)
    for r in sorted(x for k in roots for x in roots[k] if x not in names):
        bad += 1
        print("%s: named in %s, and not in the program" % (r, path))
    if not scan.loads:
        bad += 1
        print("nothing is read from a device: the wrong names?")
    print("device_values: %d functions, %d reads of a device, %d places, %d to look at" % (len(funcs), sum(map(len, scan.loads.values())), sum(map(len, found.values())), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
