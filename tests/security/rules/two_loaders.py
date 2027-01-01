"""The kind one-way-lacks-a-step, for the two CPU engines' readers of GGUF files (shared/gguf.asm, aarch64/gguf.s): a comparison of a number of the
file that ends in a refusal stands in the other one, too, with the same limit and the same line, or two_loaders.txt says why not.

Both sources are followed line by line: which register has which number of the file, and what was worked out of it.  A comparison is written as
LINE:NUMBER>LIMIT, with the refusal's name for LINE and the keys' names for the numbers, so it is the same text for both CPUs:
gg_e_gmmoe:gm.11>256, gg_e_q4shape:(q4k.LR&31)!=0.  What can't be followed (a loop's register, a function's answer) is only counted, LINE:?, and
what it is about stands in the reason.  A limit is a file's to test as well: tests/exact/widths_test.py, limits()."""
import collections
import re

from base import TREE, planted, rule

X86, A64 = "shared/gguf.asm", "aarch64/gguf.s"
PARTS = {X86: {"gguf_ds.inc": "shared/gguf_ds.inc"}, A64: {"gguf_ds.inc": "aarch64/gguf_ds.inc"}}
NUMBERS = {X86: ("shared/model_rules.inc", "shared/ds_rules.inc", "shared/constants.inc", X86), A64: ("shared/model_rules.inc", "shared/ds_rules.inc", "aarch64/constants.inc", A64)}
VAL = ("architecture", "block_count", "context_length", "embedding_length", "feed_forward_length", "head_count", "head_count_kv", "key_length", "eps", "freq_base")
Q35 = ("ssm.conv_kernel", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size", "full_attention_interval", "rope.dimension_count")
HEADER = {"DIM": VAL[3], "HIDDEN": VAL[4], "HIDDEN_DIM": VAL[4], "LAYERS": VAL[1], "N_LAYERS": VAL[1], "HEADS": VAL[5], "N_HEADS": VAL[5], "KV_HEADS": VAL[6], "N_KV_HEADS": VAL[6],
          "HEAD_DIM": VAL[7], "VOCAB": "tokens", "VOCAB_SIZE": "tokens", "MAX_SEQ": VAL[2]}
STATE = {"BLOCKS": VAL[1], "CTX_LEN": VAL[2], "EMB": VAL[3], "FF": VAL[4], "HEADS": VAL[5], "HEADS_KV": VAL[6], "KEY_LEN": VAL[7], "EPS": VAL[8], "THETA": VAL[9], "CONV_K": Q35[0], "STATE": Q35[1],
         "GROUPS": Q35[2], "RANK": Q35[3], "INNER": Q35[4], "INTERVAL": Q35[5], "ROT": Q35[6], "TOK_N": "tokens", "NMDRAFTS": "ghx.5"}
# (the same number under each CPU's own name for its place)
ALIAS = {"mg_off.1": "mg_n", "ys": "yarn.1", "yoctx": "yarn.2", "p3.0": Q35[6], "gm_nff": "len(feed_forward_length)", "gm_nkvh": "len(head_count_kv)"}
LISTS = ("go", "gm", "ik", "ghx", "moev", "p3", "yarn")
SAYS = {"gg_fail_meta": "gg_e_meta", "gg_fail_key": "gg_fail_key", "me_lin": "gg_e_lin", "me_range": "gg_e_range"}
IF86 = {"a": ">", "ae": ">=", "nb": ">=", "nc": ">=", "b": "<", "c": "<", "be": "<=", "e": "=", "z": "=", "ne": "!=", "nz": "!=", "g": ">", "l": "<", "ge": ">=", "le": "<="}
IF64 = {"hi": ">", "hs": ">=", "cs": ">=", "lo": "<", "cc": "<", "ls": "<=", "eq": "=", "ne": "!=", "gt": ">", "lt": "<", "ge": ">=", "le": "<="}
WRAPS = "past_64_bits"
NOT = {">": "<=", ">=": "<", "<": ">=", "<=": ">", "=": "!=", "!=": "="}


def named(paths):
    """the numbers that have names: {name: text}"""
    out = {}
    for path in paths:
        for m in re.finditer(r"^\s*(?:%define|\.equ|\.set|MR_LIMIT)\s+(\w+)[ \t,]+([^;\n]+?)[ \t]*(?:;.*|//.*)?$", TREE.get(path, ""), re.M):
            out.setdefault(m[1], m[2])
    return out


def joined(a, op, b):
    if isinstance(a, int) and isinstance(b, int):
        return {"+": a + b, "-": a - b, "*": a * b}[op]
    if op in "+-" and b == 0 or op == "*" and b == 1:
        return a
    a, b = (b, a) if op in "+*" and str(a) > str(b) else (a, b)
    return "(%s%s%s)" % (a, op, b)


def bits(op, a, b):
    if op == "<<" and isinstance(b, int):
        return joined(a, "*", 1 << b)
    return "(%s%s%s)" % (*(sorted((str(a), str(b))) if op == " or " else (a, op, b))[:1], op, (sorted((str(a), str(b)))[1] if op == " or " else b))


def refused(a, cond, b):
    """the text for: refused where a cond b"""
    if b == WRAPS:
        return "%s_%s" % (a, WRAPS) if cond in ("<", ">=") else "%s%s0" % (a, cond)
    m = re.fullmatch(r"\((.*)>>(\d+)\)", str(a))
    if m and b == 0 and cond == "!=":
        a, cond, b = m[1], ">", (1 << int(m[2])) - 1
    m = re.fullmatch(r"\((.*)-(\d+)\)", str(a))
    if m and isinstance(b, int) and cond in (">", ">="):
        return "%s_outside_%d..%d" % (m[1], int(m[2]), b + int(m[2]) - (cond == ">="))
    if isinstance(b, int) and cond in (">=", "<="):
        cond, b = (">", b - 1) if cond == ">=" else ("<", b + 1)
    if cond == "<" and b == 1:
        cond, b = "=", 0
    if not isinstance(b, int) and cond in ("<", "<="):
        a, b, cond = b, a, ">" + cond[1:]
    if cond in ("=", "!=") and (isinstance(a, int) or not isinstance(b, int) and str(a) > str(b)):
        a, b = b, a
    return "%s%s%s" % (a, cond, b)


def meet(ways):
    """the registers where several ways come together: a number of the file goes before a constant that stands for it"""
    out = {}
    for r in {r for w in ways for r in w}:
        said = {w.get(r, "?") for w in ways}
        said = {v for v in said if not isinstance(v, int)} or said
        out[r] = said.pop() if len(said) == 1 else "?"
    return out


class Reader:
    def __init__(self, path):
        self.x86, self.names, self.reg, self.known = path == X86, named(NUMBERS[path]), {}, {}
        text = TREE.get(path, "")
        for name, other in PARTS[path].items():     # (each part of it where it is read first)
            part = TREE.get(other, "")
            for n, half in enumerate(re.split(r"^(?:%else|\.else)\b.*$", part, maxsplit=1, flags=re.M)):
                text = re.sub(r"^\s*(?:%%include|\.include)\s+\"%s\".*$" % re.escape(name), lambda m, h=half: h.replace("\n", "\r"), text, count=1, flags=re.M)
        self.lines, self.at, self.digits, func = [], {}, collections.defaultdict(list), ""
        for n, line in enumerate(text.split("\n"), 1):
            for code in line.split("\r"):
                code = code.split(";" if self.x86 else "//")[0].strip()
                m = re.match(r"((?:\.L)?[\w.%$]+):\s*(.*)$", code)
                if m:
                    func = m[1] if self.x86 and m[1][0] != "." else func
                    if m[1].isdigit():
                        self.digits[m[1]].append(len(self.lines))
                    else:
                        self.at[func + m[1] if self.x86 and m[1][0] == "." else m[1]] = len(self.lines)
                    self.lines.append((n, m[1], ""))
                    code = m[2]
                if code:
                    self.lines.append((n, "", re.sub(r"\s+", " ", code)))

    def number(self, text, deep=0):
        text = text.strip().lstrip("#").strip()
        if text not in self.known:
            t = re.sub(r"[A-Za-z_]\w*", lambda m: "(%s)" % self.number(self.names[m[0]], deep + 1) if m[0] in self.names and deep < 8 else m[0], re.sub(r"0x[0-9A-Fa-f]+", lambda m: str(int(m[0], 16)), text))
            self.known[text] = int(eval(t.replace("/", "//"), {"__builtins__": {}})) if re.fullmatch(r"[\d\s()+*/<>&|~-]+", t) and re.search(r"\d", t) and not re.search(r"\d\s*\(|\)\s*[\d(]|[-+*/<>&|~]\s*\)?$", t) else None
        return self.known[text]

    def full(self, r):
        if not self.x86:
            return "x" + r[1:]
        return "r" + r[1:] if re.fullmatch(r"e..", r) else {"al": "rax", "cl": "rcx", "dl": "rdx"}.get(r) or re.sub(r"(r\d+)[dwb]$", r"\1", r)

    def is_reg(self, r):
        return bool(re.fullmatch(r"[er][a-ds][xpi]|r\d+[dwb]?|[acd]l" if self.x86 else r"[xw]\d+", r))

    def entry(self, base, i):
        """the name of a number in a list, or of a number by itself"""
        lists = {"val": VAL, "u32": VAL, "q35": Q35}
        if base in lists:
            return lists[base][i] if isinstance(i, int) and 0 <= i < len(lists[base]) else "%s.n" % base.replace("u32", "val")
        if base in ("tok_n", "hdr", "gg"):
            return "tokens" if base == "tok_n" else "?"
        return base if i == 0 and base not in LISTS else "%s.%s" % (base, i if isinstance(i, int) else "n")

    def place(self, text):
        """the name of what stands at an address"""
        text = text.strip()
        m = re.fullmatch(r"DSK\((\w+)\)", text)
        if m:
            return "dsk." + m[1]
        name = self.where(text)
        return ALIAS.get(name, name)

    def where(self, text):
        base, _, off = re.sub(r"^rel ", "", text).partition(" + " if self.x86 else ",")
        base, off = base.strip(), re.sub(r"^#|^\((.*)\)$", r"\1", re.sub(r"^#", "", off.strip())) or "0"
        for shape, name in (r"(?:GH|CTX)_(\w+)", lambda m: HEADER.get(m[1], "header." + m[1])), (r"Q4K_(\w+) ?\* ?8", lambda m: "q4k." + m[1]), (r"8 \* DSK_(\w+)", lambda m: "dsk." + m[1]):
            m = re.fullmatch(shape, off)
            if m:
                return name(m)
        m = re.search(r"\bQ4K_(VOC|OFF)\*8", off)
        if m:
            return "q4k." + m[1]
        if not self.x86:
            m = re.fullmatch(r"GG_(\w+?)(?: ?\+ ?(\S.*))?", off)
            if m:
                i = self.number(m[2] or "0")
                return STATE.get(m[1]) or self.entry(m[1].lower(), i // 8 if i is not None else None)
        base = re.sub(r"^gg?_", "", base) if self.x86 and not self.is_reg(base) else str(self.reg.get(self.full(base), "?"))
        if base[:1] == "?" or base[:1] != "&" and (not self.x86 or self.is_reg(base)):
            return "?"
        i = self.number(off)
        return self.entry(base.lstrip("&"), i // 8 if i is not None else None)

    def value(self, text):
        text = re.sub(r"^(?:qword|dword|word|byte) ", "", text.strip())
        if self.is_reg(text):
            return self.reg.get(self.full(text), "?")
        m = re.search(r"\[([^]]*)\]", text)
        if m:
            return self.place(m[1])
        n = self.number(text)
        if text[:1] == "\\":                         # (a macro's argument)
            return "?"
        return n if n is not None else re.sub(r"GG_TYPE_", "GT_", text.lstrip("#"))

    def target(self, i, name, func):
        m = re.fullmatch(r"(\d+)([fb])", name)
        if m and not self.x86:
            to = [j for j in self.digits[m[1]] if (j > i) == (m[2] == "f")]
            return (to[0] if m[2] == "f" else to[-1]) if to else None
        return self.at.get(func + name if self.x86 and name[0] == "." else name)

    def refusal(self, i, func):
        """the line that the program ends with from here on, if it does nothing else before"""
        for _ in range(12):
            if i is None or i >= len(self.lines):
                return None
            code = self.lines[i][2]
            m = re.match(r"FAIL (\w+)", code)
            if m:
                return SAYS.get(m[1], m[1])
            m = re.fullmatch(r"(?:jmp|b) (\S+)", code)
            if m:
                if m[1] in SAYS:
                    return SAYS[m[1]]
                i = self.target(i, m[1], func)
                continue
            if code and not re.search(r"\bKEY_|gg_kidx|KIDX|gg_badval|BADVAL|gg_ds\b|GG_DS\b|^[%.]|gg_moe\b|GG_MOE\b|^(?:bsf|rbit|clz|cb?n?z x9, 1f)", code):
                return None
            i += 1
        return None

    def step86(self, op, a):
        """one instruction: what it leaves in registers -> (left, right) if the flags compare something, () if they don't, None: as before"""
        d = self.full(a[0]) if a and self.is_reg(a[0]) else None
        if op in ("mov", "movzx", "movsxd") and d:
            self.reg[d] = self.value(a[1])
        elif op == "lea" and d:
            m, n = re.fullmatch(r"\[rel (\w+)\]", a[1]), re.fullmatch(r"\[(\w+) ([-+]) (\w+)(?:\*(\d))?\]", a[1])
            self.reg[d] = "&" + re.sub(r"^gg?_", "", m[1]) if m else joined(self.value(n[1]), n[2], joined(self.value(n[3]), "*", int(n[4] or 1))) if n else "?"
        elif op in ("sub", "add") and d:
            was, by = self.reg.get(d, "?"), self.value(a[1])
            self.reg[d] = joined(was, "-" if op == "sub" else "+", by)
            return (was, by) if op == "sub" else (self.reg[d], WRAPS)
        elif op == "imul" and d:
            self.reg[d] = joined(self.value(a[-2]), "*", self.value(a[-1]))
        elif op in ("dec", "inc") and d:
            self.reg[d] = joined(self.reg.get(d, "?"), "-" if op == "dec" else "+", 1)
        elif op == "xor" and a[0] == a[1] and d:
            self.reg[d] = 0
        elif op in ("shl", "shr", "or", "and") and d:
            b, was = self.value(a[1]), self.reg.get(d, "?")
            self.reg[d] = bits({"shr": ">>", "shl": "<<", "or": " or ", "and": "&"}[op], was, b)
            return self.reg[d], 0
        elif op == "div":
            n, by = self.reg.get("rax", "?"), self.value(a[0])
            self.reg["rax"], self.reg["rdx"] = "(%s/%s)" % (n, by), "(%s%%%s)" % (n, by)
        elif op == "mul":
            self.reg["rax"] = joined(self.reg.get("rax", "?"), "*", self.value(a[0]))
            return ()
        elif op == "cmp":
            return self.value(a[0]), self.value(a[1])
        elif op == "test":
            return self.value(a[0]) if a[0] == a[1] else "(%s&%s)" % (self.value(a[0]), self.value(a[1])), 0
        elif op == "call":
            self.reg = {r: v for r, v in self.reg.items() if r in ("rbx", "rbp", "r12", "r13", "r14", "r15")}
            return ()
        elif d and op not in ("push", "bt", "bts") and not op.startswith("cmov"):
            self.reg.pop(d, None)
        elif d and op.startswith("cmov"):
            self.reg.pop(d, None)
        return () if op in ("bt", "bts", "repe") else None

    def step64(self, op, a):
        d = self.full(a[0]) if a and self.is_reg(a[0]) else None
        shifted = lambda k: joined(self.value(a[k]), "*", 1 << (self.number(a[k + 1][3:]) or 0)) if len(a) > k + 1 and a[k + 1].startswith("lsl") else self.value(a[k])
        if op in ("ldr", "ldrb", "ldrh") and d:
            self.reg[d] = self.value(", ".join(a[1:]))
        elif op == "ldp" and d and self.is_reg(a[1]):
            m = re.fullmatch(r"\[(\w+)(?:, #(.+))?\]", ", ".join(a[2:]))
            self.reg[d], self.reg[self.full(a[1])] = (self.place("%s, #%s" % (m[1], m[2] or 0)), self.place("%s, #%s + 8" % (m[1], m[2] or 0))) if m else ("?", "?")
        elif op == "DSK" and d:
            self.reg[d] = "dsk." + a[1]
        elif op in ("mov", "movz") and d:
            self.reg[d] = self.value(a[1])
        elif op == "movk" and d and isinstance(self.reg.get(d), int):
            self.reg[d] |= (self.number(a[1]) or 0) << (self.number(a[2][3:]) or 0 if len(a) > 2 else 0)
        elif op == "ADDR" and d:
            self.reg[d] = "&" + re.sub(r"^gg?_", "", a[1])
        elif op in ("add", "adds", "sub", "subs", "mul") and d and len(a) > 2:
            m = re.fullmatch(r"#GG_(\w+)", a[2])
            self.reg[d] = "&" + m[1].lower() if m and op == "add" else joined(self.value(a[1]), {"a": "+", "s": "-", "m": "*"}[op[0]], shifted(2))
            return None if op[-1] != "s" else (self.reg[d], WRAPS) if op == "adds" else (self.value(a[1]), shifted(2)) if self.full(a[1]) != d else (self.reg[d], 0)
        elif op in ("lsl", "lsr", "and", "orr") and d:
            x, y = self.value(a[1]), self.value(a[2])
            self.reg[d] = bits({"lsr": ">>", "lsl": "<<", "orr": " or ", "and": "&"}[op], x, y)
        elif op == "madd" and d:
            self.reg[d] = joined(joined(self.value(a[1]), "*", self.value(a[2])), "+", self.value(a[3]))
        elif op == "udiv" and d:
            self.reg[d] = "(%s/%s)" % (self.value(a[1]), self.value(a[2]))
        elif op == "msub" and d:
            q, by, n = (self.value(x) for x in a[1:4])
            by = q if str(by) == "(%s/%s)" % (n, q) else by
            self.reg[d] = "(%s%%%s)" % (n, by)
        elif op == "cmp":
            return self.value(a[0]), shifted(1)
        elif op == "tst":
            return "(%s&%s)" % (self.value(a[0]), self.value(a[1])), 0
        elif op == "bl":
            self.reg = {r: v for r, v in self.reg.items() if int(r[1:]) >= 19}
            return ()
        elif op in ("ccmp", "tbz", "tbnz"):
            return ()
        elif d and op not in ("str", "strb", "stp", "cbz", "cbnz"):
            self.reg.pop(d, None)
        return None

    def all(self):
        """[(line, the refusal's name:what is refused)]"""
        out, flags, func, come, ends = [], None, "", collections.defaultdict(list), False
        for i, (n, label, code) in enumerate(self.lines):
            if label:
                if (label[0] != ".") if self.x86 else not re.match(r"\d|\.L", label):
                    self.reg, flags, func = {}, None, label
                elif come[i]:                       # what each way that leads here has in the registers
                    self.reg = meet(come[i] + [self.reg] * (not ends))
                ends = False
                continue
            ends = ends and not code
            op, _, rest = code.partition(" ")
            a = [x.strip() for x in re.split(r",(?![^\[(]*[\])])", rest)] if rest else []
            cond = to = None
            if self.x86 and re.fullmatch(r"j[a-z]+", op) and op != "jmp":
                cond, to, seen = IF86.get(op[1:]), a[0], flags
            elif op in ("cbz", "cbnz"):
                cond, to, seen = "=" if op == "cbz" else "!=", a[1], (self.value(a[0]), 0)
            elif not self.x86 and op.startswith("b."):
                cond, to, seen = IF64.get(op[2:]), a[0], flags
            if op in ("jmp", "b", "ret", "FAIL"):
                j = self.target(i, a[0], func) if a and op != "FAIL" else None
                if j is not None:
                    come[j].append(dict(self.reg))
                ends = True
                continue
            if to is None:
                new = (self.step86 if self.x86 else self.step64)(op, a)
                flags = flags if new is None else new or None
                continue
            j = self.target(i, to, func)
            if j is not None:
                come[j].append(dict(self.reg))
            line = SAYS.get(to) or j is not None and self.refusal(j, func)
            if not line:
                line, cond = self.refusal(i + 1, func), NOT.get(cond)
            if line:
                known = [v if "?" not in str(v) else "?" for v in seen or "??"]
                what = refused(known[0], cond, known[1]) if seen and cond and known != ["?", "?"] else "?"
                out.append((n, "%s:%s" % (line, re.sub(r"[, |]", lambda m: "_" if m[0] == " " else "", what))))
        return out


SEEN = {}


def both(path):
    """what one of the two has and the other one hasn't: [(line, name)]"""
    key = tuple(hash(TREE.get(p, "")) for p in (X86, A64, *PARTS[X86].values(), *PARTS[A64].values(), *NUMBERS[X86], *NUMBERS[A64]))
    if SEEN.get("key") != key:
        SEEN.clear()
        SEEN.update({p: Reader(p).all() for p in (X86, A64)}, key=key)
    here, other = (collections.Counter(name for _, name in SEEN[p]) for p in (path, A64 if path == X86 else X86))
    return [(n, name) for n, name in SEEN[path] if name not in other or "?" in name and here[name] != other[name]]


@rule("one-way-lacks-a-step", "does the other CPU's loader refuse the same numbers of a file?", r"^(shared/gguf\.asm|aarch64/gguf\.s)$", exact=True)
def two_loaders(path, text):
    yield from both(path)


planted("two-loaders", X86, ["f:\n    mov rax, [rel gg_gm + 11*8]\n    cmp rax, 256\n    ja .no\n    ret\n.no:\n    FAIL gg_e_gmmoe\n",
        "f:\n    mov ecx, [rel gg_go + 8]\n    test ecx, 31\n    jz .ok\n    FAIL gg_e_gomoe\n.ok:\n    ret\n"], "f:\n    mov rax, [rel gg_gm + 11*8]\n    cmp rax, 256\n    ja .no\n    ret\n.no:\n    ret\n")
