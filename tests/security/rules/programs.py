"""the engines' source as programs: functions with their macros written out, who calls whom, which registers a call leaves changed.
No rule by itself: two_uses.py asks it"""
import collections
import functools
import re

from base import matching

# a program's files, and whether it's ARM64.  Kernels are written by their own generators, and nothing calls them
PROGRAMS = {
    "x86-64": (r"^(?:01-qwen3-inference/main\.asm|shared/[^/]*\.(?:asm|inc))$", False),
    "ARM64": (r"^aarch64/[^/]*\.(?:s|inc)$", True),
    "GPU": (r"^gpu/(?:bm|vfio|amd|hopper)/(?!(?:.*/)?(?:kernels|tests|hook)/).*\.(?:asm|inc)$", False),
    "GPU on ARM64": (r"^gpu/(?:arm64|spark)/(?!sm\d)[^/]*\.(?:s|inc)$", True),
    "Mac": (r"^gpu/metal/[^/]*\.(?:s|inc)$", True),
}
X86 = {"rbx": "rbx", "ebx": "rbx", "bx": "rbx", "bl": "rbx", "bh": "rbx", "rbp": "rbp", "ebp": "rbp", "bp": "rbp", "bpl": "rbp"}
for _n in range(12, 16):
    X86.update({"r%d%s" % (_n, _w): "r%d" % _n for _w in ("", "d", "w", "b")})
READS_FIRST = re.compile(r"(cmp|test|push|pop|call|jmp|j[a-z]+|bt|out|v?u?comis[sd]|prefetch\w*|clflush\w*|wbnoinvd|invlpg|verw|ptest|int|lock|rep\w*)$")
A64_STORES = re.compile(r"(st\w*|cmp|cmn|tst|ccmp|ccmn|cb\w*|tb\w*|b|b\.\w+|bl|br|blr|ret|prfm|dmb|dsb|isb|msr|svc|hvc|smc|dc|ic|tlbi|fcmp|[A-Z][A-Z0-9_]*)$")
A64_LOADS = re.compile(r"(LDG|LDQ|ADRL|ADRS)$")             # macros whose first argument is their result
ENDS = ("plat_exit", "plat_fatal", "plat_no_mem", "power_off")             # nothing comes back from these
SAVES_ALL = re.compile(r"\b(SAVE|ENTER|FMT_ENTER|ENTER_|SAVE_ARGS|IN)\b")


def ours(name, arm):
    """the register of a caller's that this names, or None"""
    if not arm:
        return X86.get(name)
    m = re.fullmatch(r"[xw](\d+)", name)
    return "x" + m[1] if m and 19 <= int(m[1]) <= 28 else None


def written(code, arm):
    """the callee-saved registers that a line writes"""
    word, _, rest = code.partition(" ")
    args = [a.strip() for a in rest.split(",")]
    if arm:
        if A64_STORES.match(word) and not A64_LOADS.match(word):
            return []
        many = args[:2] if word.startswith("ldp") or word == "ldxp" else args[:1]
    elif word == "cpuid":
        return ["rbx"]
    elif READS_FIRST.match(word):
        return []
    else:
        many = args[:2 if word == "xchg" else 1]
    return [r for r in (ours(a, arm) for a in many) if r]


def saved(code, arm):
    """the registers that a line saves, None for all"""
    if SAVES_ALL.match(code):
        return None
    if arm:
        return [r for r in (ours(a.strip(), True) for a in code.split("[")[0].split(None, 1)[-1].split(",")) if r] if re.match(r"(stp|str)\b.*\[sp", code) else []
    m = re.match(r"push\s+(\w+)|mov\s+(?:qword\s+)?\[rsp[^\]]*\],\s*(\w+)", code)
    return [r for r in [m and ours(m[1] or m[2], False)] if r]


def called_by(code, arm):
    """the function that a line calls, or goes on in"""
    m = re.match(r"(?:bl|b)\s+([A-Za-z_]\w*)$" if arm else r"(?:call|jmp)\s+([A-Za-z_]\w*)$", code)
    return m and m[1] not in ENDS and m[1] or None


LEAVES = re.compile(r"(gg_fail\w*|fail_path|jg_unwind|die\w*|sp_lost|fatal\w*|usage\w*)$")     # they go on somewhere else, on another stack or none
RETURN = r"(ret|RET\w*|\w*LEAVE\w*|leave|iretq|eret|br|EPILOG\w*)\b(?!\.)"
ONLY_WRITES = re.compile(r"(mov\w*|lea|set\w+|v?p?mov\w+|popcnt|lzcnt|tzcnt|bsf|bsr|pext|pdep|andn|bzhi|shlx|shrx|sarx|rorx|rdtsc|v?cvt\w+)$")
TAKES = re.compile(r"(lea\b|ADRL?\w*\b|LADR\b|ADDR\b|adrp?\b|la\b|ST[GQR]\w*\b|stg\b|v?mov\w*\s+(\w+\s+)?\[|(add|sub|inc|dec|or|and|xor)\s+(\w+\s+)?\[)")
NAME = re.compile(r"\b[A-Za-z_]\w+\b")


def parse(text, arm):
    """[(line, label or None, code)] of .text, and the macros {name: (parameters, [code])}"""
    out, macros, macro, section = [], {}, None, ".text"
    for number, line in enumerate(text.split("\n"), 1):
        code = line.split("//" if arm else ";")[0].strip()
        if not code:
            continue
        m = re.match(r"\.macro\s+(\w+)\s*,?\s*(.*)" if arm else r"%i?macro\s+(\w+)\s*(.*)", code)
        if m:
            macro = [re.split(r"[=:]", p)[0] for p in re.split(r"[,\s]+", m[2]) if p], []
            macros.setdefault(m[1], macro)
        elif re.match(r"(\.endm|%endmacro)\b", code):
            macro = None
        elif macro:
            macro[1].append(code)
        elif re.match(r"\[?(?:\.section\s+|section\s+)?\.(?:text|data|bss|rodata)\b(?!:)", code):
            section = re.search(r"\.(text|data|bss|rodata)\b", code)[0]
        elif section == ".text":
            for one in code.split(" ; ") if arm else [code]:
                m = re.match(r"([A-Za-z_.$][\w.$]*|\d+):\s*(.*)", one)
                if m:
                    out.append((number, m[1], ""))
                    one = m[2]
                if one and not re.match(r"%|\[?section\b|align|\.\w+(\s|$)|times\b|d[bwdq]\s|global|extern|default", one):
                    out.append((number, None, one))
    return out, macros


def written_out(code, macros, arm, depth=0):
    """a line, or the lines of the macro that it is"""
    word, _, rest = code.partition(" ")
    if word not in macros or depth > 5:
        yield code
        return
    names, body = macros[word]
    args = [a.strip() for a in rest.split(",")] if rest.strip() else []
    for line in body:
        if arm:
            for name, arg in zip(names, args):
                line = re.sub(r"\\%s\b(\\\(\))?" % re.escape(name), lambda _: arg, line)
        else:
            line = re.sub(r"%(\d)", lambda m: args[int(m[1]) - 1] if 0 < int(m[1]) <= len(args) else "", line)
        line = re.sub(r"^[\w.%$\\@]+:\s*", "", line)
        if line:
            yield from written_out(line, macros, arm, depth + 1)


def registers(code, arm):
    if arm:
        return {"x" + n for n in re.findall(r"\b[xw](\d+)\b", code) if 19 <= int(n) <= 28}
    return {X86[w] for w in re.findall(r"\b[a-z][a-z0-9]{1,3}\b", code) if w in X86}


def reads_writes(code, arm):
    """the callee-saved registers that a line needs, and those that it sets"""
    word, _, rest = code.partition(" ")
    if word == "pop" or arm and word in ("ldp", "ldr") and re.search(r"\[sp", rest):
        return set(), registers(rest, arm)
    sets, (first, _, others) = set(written(code, arm)), rest.partition(",")
    if not sets:
        return registers(rest, arm), sets
    if word == "cpuid":
        return set(), sets
    if arm:
        if word in ("ldp", "ldxp", "ldpsw"):
            return registers(rest.split(",", 2)[-1], arm), sets
        return registers(others, arm) | (sets if word in ("movk", "bfi", "bfxil") else set()), sets
    if word in ("xor", "sub") and first.strip() == others.strip():
        return set(), sets
    needs = registers(others, arm)
    return needs if ONLY_WRITES.match(word) or word == "imul" and rest.count(",") == 2 else needs | sets, sets


class Program:
    def __init__(self, files, arm):
        self.arm, self.functions, self.buffers = arm, {}, set()
        macros, parsed = {}, {}
        for path, text in files:
            parsed[path], own = parse(text, arm)
            for name, macro in own.items():
                macros.setdefault(name, macro)
            self.find_buffers(text)
        for path, lines in parsed.items():
            now = None
            for number, label, code in lines:
                if label and not label.startswith((".", "L")) and not label.isdigit():
                    was, now = now, (path, label)
                    self.functions.setdefault(now, [])
                    if was and self.functions[was] and not re.match(RETURN + r"|(jmp|b|ud2|brk)\b(?!\.)", self.functions[was][-1][1]):
                        self.functions[was].append((number, ("b " if arm else "jmp ") + label))     # it goes on into the next one
                elif now and label:
                    self.functions[now].append((number, "LABEL"))
                elif now:
                    self.functions[now] += [(number, c) for c in written_out(code, macros, arm)]
        self.where = collections.defaultdict(list)
        for path, name in self.functions:
            self.where[name].append(path)
        self.find_ends()
        self.find_lost()
        self.needed, self.again = list(self.find_needed()), list(self.find_again())

    def find_buffers(self, text):
        """the names of the places of 16 bytes and more"""
        name = None
        for line in text.split("\n"):
            code = line.split("//" if self.arm else ";")[0]
            m = re.match(r"\s*\.(?:zerofill\s+\w+,\s*\w+,|l?comm)\s*(\w+),\s*([^,]*)", code)
            if m and (not m[2].strip().isdigit() or int(m[2]) >= 16):
                self.buffers.add(m[1])
            m = re.match(r"([A-Za-z_]\w*):?\s*(.*)", code)
            if m:
                name, code = m[1], m[2]
            m = re.match(r"\s*(\.skip|\.space|\.zero|resb|resd|resq|reso)\s+([^,]*)", code)
            if m and name and (not m[2].strip().isdigit() or int(m[2]) * {"resd": 4, "resq": 8, "reso": 16}.get(m[1], 1) >= 16):
                self.buffers.add(name)

    def find(self, path, name):
        if (path, name) in self.functions:
            return path, name
        return (self.where[name][0], name) if name and len(self.where.get(name, [])) == 1 else None

    def find_ends(self):
        """the functions that nothing comes back from: no return is in them, and what they go on in is such a function or the middle of one"""
        self.ends, again = {k for k in self.functions if LEAVES.match(k[1])}, True
        while again:
            again = False
            for key, lines in self.functions.items():
                if key in self.ends or not lines or any(re.match(RETURN + r"|jmp\s+(\[|r)", c) for _, c in lines):
                    continue
                to = [re.match(r"(?:j\w+|b(?:\.\w+)?|cbn?z\s.*,|tbn?z\s.*,)\s+([\w.$]+)$", c) for _, c in lines]
                to = [m[1] for m in to if m and not re.match(r"[.L\d]", m[1])]
                if all("." in name or self.find(key[0], name) in self.ends | {key} for name in to):
                    self.ends.add(key)
                    again = True

    def find_lost(self):
        """lose[function][register]: the line that changes it for the caller, there or in what is called there.  A stretch that ends in one
        of the functions that nothing comes back from changes nothing for anybody"""
        self.lose, away = {k: {} for k in self.functions}, {}
        for key, lines in self.functions.items():
            skip, on = away.setdefault(key, set()), False
            for i in range(len(lines) - 1, -1, -1):
                code = lines[i][1]
                m = re.match(r"(?:jmp|b|call|bl)\s+([\w.$]+)$", code)
                if m and self.find(key[0], m[1]) in self.ends or re.match(r"mov\s+(rsp,\s*\[|sp,\s*x\d)", code):      # (another place's stack)
                    on = True
                elif code == "LABEL" or re.match(RETURN + r"|(jmp|b)\b(?!\.)", code):
                    on = False
                if on:
                    skip.add(i)
        again = True
        while again:
            again = False
            for key, lines in self.functions.items():
                kept, mine = set(), self.lose[key]
                for i, (number, code) in enumerate(lines):
                    kept |= set(saved(code, self.arm) or [])
                    if i in away[key]:
                        continue
                    to = self.find(key[0], called_by(code, self.arm))
                    for r in written(code, self.arm) + (list(self.lose[to]) if to and to not in self.ends else []):
                        if r not in kept and r not in mine:
                            mine[r], again = number, True

    def find_needed(self):
        """(caller, the function called, register): the first thing that the caller does with it behind the call is to read it"""
        for key, lines in self.functions.items():
            for i, (_, code) in enumerate(lines):
                to = self.find(key[0], called_by(code, self.arm)) if re.match(r"(call|bl)\s", code) else None
                for r in self.lose[to] if to and to not in self.ends else []:
                    for _, after in lines[i + 1:]:
                        if re.match(RETURN + r"|(jmp|b)\s", after):
                            break
                        needs, sets = reads_writes(after, self.arm)
                        if r in needs and r not in (saved(after, self.arm) or []):
                            yield key, to, r
                            break
                        if r in sets:
                            break

    def find_again(self):
        """(function, line, buffer, the function called in between that may have filled it too)"""
        fills, calls = {}, {}
        for key, lines in self.functions.items():
            fills[key] = {x for _, c in lines if TAKES.match(c) for x in NAME.findall(c) if x in self.buffers}
            calls[key] = {self.find(key[0], called_by(c, self.arm)) for _, c in lines} - {None}
        more = True
        while more:
            more = False
            for key, mine in fills.items():
                n = len(mine)
                for other in calls[key]:
                    mine |= fills[other]
                more |= len(mine) != n
        for key, lines in self.functions.items():
            mine, gone = set(), {}
            for number, code in lines:
                for x in NAME.findall(code):
                    if x in self.buffers:
                        if x in gone:
                            yield key, number, x, gone.pop(x)
                        mine.add(x)
                other = self.find(key[0], called_by(code, self.arm))
                if other and other != key:
                    for x in mine & fills[other]:
                        gone.setdefault(x, other[1])


@functools.lru_cache(maxsize=len(PROGRAMS))
def program(files, arm):
    return Program(files, arm)


def program_of(path, text):
    """the program that a file belongs to, with this text of it"""
    pattern, arm = next(v for v in PROGRAMS.values() if re.search(v[0], path))
    return program(matching(pattern, {path: text}), arm)
