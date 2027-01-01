"""a macro that writes a register which its caller still needs"""
import functools
import re

import base
from base import matching, planted, rule


REGISTER = re.compile(r"\b[wx](\d+)\b")
STORES = re.compile(r"(str|stp|stur|stlr|st1|cmp|cmn|tst|ccmp|cb|tb|b\b|b\.|bl|br|ret|prfm|dmb|msr|svc|\.)")


@functools.lru_cache(maxsize=None)
def hidden_scratch(files):
    """{macro with its result in an argument: the other registers that it writes}, of these files' texts"""
    out = {}
    for text in files:
        for m in re.finditer(r"^\.macro\s+(\w+)[ \t]*(.*?)\n(.*?)^\.endm", text, re.M | re.S):
            if not re.search(r"^\s*(ldp\s+\w+\s*,|[a-z]\w*)\s+\\\w+", re.sub(r"(?m)^\s*(st|cmp|cmn|tst|ccmp|cb|tb|b|bl|prfm|msr)\w*\b.*$", "", m.group(3)), re.M):
                continue                                    # its results are the registers that it names itself: those are no secret
            for line in m.group(3).split("\n"):
                code = re.split(r"//", line)[0].strip()
                if not code or STORES.match(code) or not re.match(r"[a-z]", code):
                    continue
                first = re.match(r"\w+\s+(\w+)", code)
                pair = re.match(r"ldp\s+\w+\s*,\s*(\w+)", code)
                for reg in [first and first.group(1), pair and pair.group(1)]:
                    if reg and REGISTER.fullmatch(reg):
                        out.setdefault(m.group(1), set()).add(int(reg[1:]))
    return out


@rule("overwritten-while-needed", "a macro that uses a register nobody sees isn't called while that register holds something that is read afterwards", r"^(aarch64|gpu/metal|gpu/arm64)/.*\.(s|inc)$")
def macro_overwrites(path, text):
    folder = path.split("/")[0] + "/"
    hidden = hidden_scratch(tuple(t for _, t in matching(r"^%s.*\.(s|inc)$" % folder) if ".macro" in t))
    text = re.sub(r"^\.macro.*?^\.endm", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.M | re.S)
    held, lost = set(), {}                                  # registers with a value of this stretch; {register: the macro's line}
    for number, line in enumerate(text.split("\n"), 1):
        code = re.split(r"//", line)[0].strip()
        if not code or code.startswith("."):
            if code.startswith((".L", ".if", ".else", ".endif")):
                held, lost = set(), {}
            continue
        if re.match(r"[\w$.]+:", code):
            held, lost = set(), {}
            code = code.split(":", 1)[1].strip()
            if not code:
                continue
        name = code.split()[0]
        regs = [int(r) for r in REGISTER.findall(code)]
        if name in hidden:
            for r in hidden[name]:
                if r in held and r not in regs:
                    lost[r] = (number, line.strip())
            held.update(r for r in regs[:1])
            lost.pop(regs[0], None) if regs else None
            continue
        if not re.match(r"[a-z]", name):
            held, lost = set(), {}
            continue
        reads = regs if STORES.match(name) or name in ("movk", "bfi", "bfxil") else regs[2 if name.startswith("ldp") else 1:]
        for r in reads:
            if r in lost:
                yield lost.pop(r)
        if name in ("bl", "blr", "b", "br", "ret"):
            held, lost = set(), {}
        elif not STORES.match(name):
            for r in regs[:2 if name.startswith("ldp") else 1]:
                held.add(r)
                lost.pop(r, None)


planted("macro-overwrites", "aarch64/x.s", [".macro LDQ reg, sym\n        adrp    x9, \\sym\n        ldr     \\reg, [x9]\n.endm\n        ldp     w9, w10, [x20, #16]\n        LDQ     x12, g_a\n        cbz     w9, 1f\n",
        ".macro SUM reg\n        ldp     x10, x11, [x3]\n        add     \\reg, x10, x11\n.endm\n        ldr     x11, [x20]\n        SUM     x4\n        add     x5, x4, x11\n"],
        ".macro LDQ reg, sym\n        adrp    x9, \\sym\n        ldr     \\reg, [x9]\n.endm\n        mov     x9, x1\n        add     x2, x9, #1\n        LDQ     x12, g_a\n        mov     x9, #1\n        add     x1, x9, x12\n")
base.IN_THE_TREE.append(("macro-overwrites", "aarch64/steerload.inc", "        ldp     w9, w10, [x20, #16]             // records, flags\n", "        LDQ     x12, g_gm_on\n"))
