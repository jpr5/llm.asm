"""Every loop that runs once before it looks at its count, where the count comes from outside, with what holds it above zero.

With a count of 0 such a loop goes round 2^32 or 2^64 times, over whatever lies behind its list.  Looked at is all assembly but the tests.
A count isn't given that is compared or tested before the loop, that is a constant or a sum with one, or that is one of the model's numbers in
MODEL: both loaders refuse each of them as 0, and tests/readers gives them each as 0 to every reader.  A count is followed back through copies
and through the function's own memory."""
import re

from base import asm, planted, rule
from divisor import register

MODEL = re.compile(r"\bCTX_(?:DIM|N_LAYERS|N_HEADS|N_KV_HEADS|HEAD_DIM|SAMPLE_N)\b")
CONST = re.compile(r"=?#?\(?-?(?:0x)?\d|=?#?\(?[A-Z][A-Z\d_]*\b(?!\[)")
BACK = re.compile(r"(?:jnz|jne|jg|ja|loop|b\.ne|b\.hi|b\.gt|cbnz)\s+(?:(\w+),\s*)?([.\w$%]+)$")
DOWN = re.compile(r"(?:dec\s+(.*)|sub\s+([^,]+),\s*(?:1|\w+)|subs\s+(\w+),\s*\w+,\s*#?\w+)$")
LOOKS = "test cmp tst cbz cbnz or and ands subs tbnz tbz".split()
OWN = re.compile(r"\[(?:rsp|rbp|sp|x29)\b[^\]]*\]$")
SIZE = re.compile(r"^(?:qword|dword|word|byte)\s+")
AWAY = re.compile(r"(?:jmp|ret|b)\b(?!\.)")


def words(code):
    m = re.match(r"(\S+)\s+(.*)$", code)
    return (m[1], [SIZE.sub("", x.strip()) for x in re.split(r",\s*(?![^\[]*\])", m[2])]) if m else (code, [])


def held(lines, i, top, function, reg):
    """from the loop's top back: is its count compared, or a constant?"""
    code_at = lambda k: lines[k][3] if k < len(lines) else ""
    for j in range(i - 1, -1, -1):
        number, inside, _, code = lines[j]
        if number >= top:
            continue
        op, args = words(code)
        if inside != function:
            return False
        if op == "str" and len(args) == 2 and args[1] == reg:
            reg = register(args[0])
            continue
        if op == "stp" and len(args) == 3 and args[2] == reg:
            reg = register(args[0])
            continue
        if not args or register(args[0]) != reg or op in ("str", "stp", "push", "call", "bl"):
            continue
        if op in ("dec", "subs", "sub") and BACK.match(code_at(j + 1)) and AWAY.match(code_at(j + 2)):
            continue                                # (another way's loop, which leads elsewhere)
        if op in LOOKS or op == "inc" or op == "add" and re.match(r"#?\d+$", args[-1]):
            return True
        if op in ("mov", "movz", "mov32", "ldr") and len(args) > 1 and (CONST.match(args[1]) and register(args[1]) == args[1] or MODEL.search(args[1])):
            return True
        if op not in ("mov", "ldr", "movzx") and re.match(r"(jz|je|jle|jna|jbe|js|b\.eq|b\.ls|b\.le)\s", code_at(j + 1)):
            return True
        if op == "mov" and len(args) == 2 and re.fullmatch(r"r?\w{2,4}", args[1]):
            reg = register(args[1])
            continue
        if op in ("mov", "ldr") and len(args) == 2 and OWN.match(args[1]):
            reg = args[1]
            continue
        return False
    return False


@rule("zero or nothing", "what holds this loop's count above zero?", r"^(?!00-engine/|tests/|.*/tests/).*\.(asm|inc|s)$", exact=True)
def count_of_none(path, text):
    lines, where = asm(path, text), {}
    for i, l in enumerate(text.split("\n"), 1):
        m = re.match(r"\s*([.\w$%]+):", l)
        if m:
            where.setdefault(m[1], []).append(i)
    for i, (number, function, _, code) in enumerate(lines):
        m = BACK.match(code)
        if not m:
            continue
        local = re.fullmatch(r"(\d+)b", m[2])
        tops = [x for x in where.get(local[1] if local else m[2], []) if x < number]
        before = lines[i - 1][3] if i else ""
        if not tops:
            continue
        if code.startswith("loop"):
            reg = "cx"
        elif m[1]:
            reg = register(m[1]) if re.match(r"sub\s+%s\b.*#1$" % re.escape(m[1]), before) else None
        else:
            d = DOWN.match(before)
            reg = register(SIZE.sub("", next(x for x in d.groups() if x))) if d else None
        inside = [words(x[3]) for x in lines[:i] if x[0] >= tops[-1]]
        looked = any(x[0] in ("test", "cbz") and x[1] and register(x[1][0]) == reg for x in inside)
        if reg and not looked and not held(lines, i, tops[-1], function, reg):
            yield number, function


planted("count-of-none", "shared/guess.asm", ["f:\n    mov     ecx, [rel g_n]\n.l: add     rsi, 8\n    dec     ecx\n    jnz     .l\n", "f:\n.l: inc     rsi\n    loop    .l\n",
                                              "f:\n    shr     rcx, 6\n.l: add     rsi, 64\n    dec     rcx\n    jnz     .l\n", "f:\n    mov     [rsp + 8], rdx\n.l: dec     qword [rsp + 8]\n    jnz     .l\n",
                                              "f:\n        ldr     w11, [x9]\n1:      add     x9, x9, #8\n        subs    x11, x11, #1\n        b.ne    1b\n"],
        "f:\n    mov     ecx, [rel g_n]\n    test    ecx, ecx\n    jz      .r\n.l: dec     ecx\n    jnz     .l\n    mov     ecx, 16\n.c: loop    .c\n    shr     rcx, 6\n    jz      .r\n.m: dec     rcx\n    jnz     .m\n"
        "    sub     rsi, r8\n    jle     .r\n    mov     [rsp + 8], rsi\n.o: dec     qword [rsp + 8]\n    jnz     .o\n.r: ret\n"
        "g:\n        ldr     w11, [x9]\n        cbz     w11, 2f\n1:      add     x9, x9, #8\n        subs    x11, x11, #1\n        b.ne    1b\n2:      cbz     x3, 3f\n        subs    x3, x3, #1\n        b.ne    2b\n3:      ret\n")
