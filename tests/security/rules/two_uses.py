"""one place with two uses: a register that is the caller's, a buffer that a function called meanwhile fills too, what lies below the stack's
end, and the parts of the address space.  In the images without an operating system a function saves each register that it writes; in the
engines, with their thousands of functions, it's enough that nobody needs what a call has changed (programs.py reads them, macros too)"""
import functools
import re

import base
from base import asm, matching, planted, rule
from programs import PROGRAMS, called_by, program_of, saved, written


FILES = r"^(x86|aarch64)/baremetal/(platform|engine)/[^/]*\.(asm|s|inc)$"


@functools.lru_cache(maxsize=1)
def functions(files):
    """{cpu: {file: {function: [(line, code)]}}}, and the functions that are called or seen from other files"""
    out, called = {True: {}, False: {}}, {True: set(), False: set()}
    for path, text in files:
        arm = path.startswith("aarch64/")
        here = out[arm].setdefault(path, {})
        for number, name, section, code in asm(path, text):
            if re.match(r"\.?global\s", code):
                called[arm].update(x.strip() for x in code.split(None, 1)[1].split(","))
            if section != ".text" or re.match(r"%i?macro|\.macro", code):
                continue
            here.setdefault(name, []).append((number, code))
            m = re.match(r"(?:call|bl)\s+([A-Za-z_]\w*)$", code)
            if m:
                called[arm].add(m[1])
    return out, called


@functools.lru_cache(maxsize=1)
def lost(files):
    """{(file, function): {register: line}} of the registers that each writes without having saved them, by itself or in a function that it
    calls after it or goes on in"""
    out, _ = functions(files)
    lose = {}
    for arm, by_file in out.items():
        where = {}
        for path, here in by_file.items():
            for name in here:
                where.setdefault(name, []).append(path)
        again = True
        while again:
            again = False
            for path, here in by_file.items():
                for name, lines in here.items():
                    kept, mine = set(), lose.setdefault((path, name), {})
                    for number, code in lines:
                        s = saved(code, arm)
                        if s is None:
                            break
                        kept |= set(s)
                        to = called_by(code, arm)
                        at = path if to in here else where.get(to, [None])[0] if len(where.get(to, [])) == 1 else None
                        for r in written(code, arm) + (list(lose.get((at, to), {})) if to and at else []):
                            if r not in kept and r not in mine:
                                mine[r], again = number, True
    return lose


@rule("one-place-two-uses", "a function of the no-OS images writes no register of its caller's without having saved it, nor does one that it calls", FILES, exact=True)
def callers_register(path, text):
    files = matching(FILES, {path: text})
    _, called = functions(files)
    for (at, name), registers in lost(files).items():
        if at == path and name in called[path.startswith("aarch64/")]:
            for register, number in registers.items():
                yield number, "%s:%s" % (name, register)


planted("callers-register", "x86/baremetal/platform/x.asm", ["section .text\nglobal f\nf:\n    mov     rbx, rdi\n    ret\n", "section .text\nglobal f\nf:\n    push    r12\n    cpuid\n    pop     r12\n    ret\n",
        "section .text\nglobal f\nf:\n    push    r12\n    call    g\n    pop     r12\n    ret\ng:\n    push    rbx\n    mov     r13d, 1\n    pop     rbx\n    ret\n"],
        "section .text\nglobal f\nf:\n    push    rbx\n    mov     rbx, rdi\n    cpuid\n    cmp     r12, rbx\n    call    g\n    pop     rbx\n    ret\ng:\n    mov     eax, 1\n    ret\n")


# ---- a buffer that a function has filled, or had filled, and looks into again after a call of one that fills it too ----
@functools.lru_cache(maxsize=1)
def buffers(files):
    """{cpu: names of the .bss and .data places of 16 bytes and more}"""
    out = {True: set(), False: set()}
    for path, text in files:
        arm = path.startswith("aarch64/")
        for _, name, section, code in asm(path, text):
            m = re.match(r"(?:\.skip|resb)\s+(.*)|(resq|resd)\s+(.*)", code)
            if section == ".bss" and m:
                size = (m[1] or m[3]).split("//")[0].strip()
                if not size.isdigit() or int(size) * {"resq": 8, "resd": 4}.get(m[2], 1) >= 16:
                    out[arm].add(name)
    return out


@functools.lru_cache(maxsize=1)
def fills(files):
    """{(cpu, function): the buffers whose address it takes, or that it stores to}, with those of the functions that it calls"""
    out, _ = functions(files)
    big, fill, to = buffers(files), {}, {}
    for arm, by_file in out.items():
        for path, here in by_file.items():
            for name, lines in here.items():
                mine, calls = fill.setdefault((arm, name), set()), to.setdefault((arm, name), set())
                for _, code in lines:
                    if code.startswith(("lea", "ADRL")) or re.match(r"(STG|mov\w*\s+(\w+\s+)?\[)", code):
                        mine.update(x for x in re.findall(r"\b[A-Za-z_]\w+\b", code) if x in big[arm])
                    other = called_by(code, arm)
                    if other:
                        calls.add((arm, other))
    again = True
    while again:
        again = False
        for key, mine in fill.items():
            n = len(mine)
            for other in to[key]:
                mine |= fill.get(other, set())
            again |= len(mine) != n
    return fill


@rule("one-place-two-uses", "a function of the no-OS images doesn't look into a buffer again once a function that it called may have filled it", FILES, exact=True)
def buffer_filled_twice(path, text):
    files, arm = matching(FILES, {path: text}), path.startswith("aarch64/")
    out, _ = functions(files)
    big, fill = buffers(files)[arm], fills(files)
    for name, lines in out[arm].get(path, {}).items():
        mine, gone = set(), {}
        for number, code in lines:
            names = [x for x in re.findall(r"\b[A-Za-z_]\w+\b", code) if x in big]
            for x in names:
                if x in gone:
                    yield number, "%s:%s:%s" % (name, x, gone.pop(x))
                mine.add(x)
            other = called_by(code, arm)
            if other and other != name:
                for x in mine & fill.get((arm, other), set()):
                    gone.setdefault(x, other)


planted("buffer-filled-twice", "x86/baremetal/platform/x.asm", ["section .text\nf:\n    lea     rdi, [rel g_line]\n    call    g\n    lea     rsi, [rel g_line]\n    ret\ng:\n    mov     dword [rel g_line], 1\n    ret\nsection .bss\ng_line: resb 64\n",
        "section .text\nf:\n    mov     [rel g_line], rax\n    call    h\n    mov     rax, [rel g_line]\n    ret\nh:\n    call    g\n    ret\ng:\n    lea     rdi, [rel g_line]\n    ret\nsection .bss\ng_line: resq 4\n"],
        "section .text\nf:\n    lea     rdi, [rel g_line]\n    call    g\n    ret\ng:\n    mov     rax, [rel g_line]\n    mov     [rel g_other], rax\n    ret\nsection .bss\ng_line: resb 64\ng_other: resq 1\n")


# ---- the same in the engines: only where somebody relies on it ----
ENGINES = "|".join("(?:%s)" % p for p, _ in PROGRAMS.values())


@rule("one-place-two-uses", "no function of an engine needs a register behind a call that has changed it", ENGINES, exact=True)
def needed_after_call(path, text):
    p = program_of(path, text)
    for to, register, *_ in sorted({(to, register) for _, to, register in p.needed}):
        if to[0] == path:
            yield p.lose[to][register], "%s:%s" % (to[1], register)


planted("needed-after-call", "shared/x.asm", ["section .text\nf:\n    push    rbx\n    mov     rbx, rdi\n    call    g\n    mov     rax, [rbx]\n    pop     rbx\n    ret\ng:\n    mov     rbx, rsi\n    ret\n",
        "%macro COUNT 1\n    mov     %1, 1\n%endmacro\nsection .text\nf:\n    push    r12\n    lea     r12, [rdi + 8]\n    call    h\n    add     r12, rax\n    pop     r12\n    ret\nh:\n    call    g\n    ret\ng:\n    COUNT   r12d\n    ret\n"],
        "section .text\nf:\n    push    rbx\n    mov     rbx, rdi\n    call    g\n    mov     rax, [rbx]\n    pop     rbx\n    ret\ng:\n    push    rbx\n    mov     rbx, rsi\n    test    rbx, rbx\n    jz      .bad\n    pop     rbx\n    ret\n"
        ".bad:\n    mov     r12d, 1\n    jmp     h\nh:\n    mov     edi, 1\n    jmp     h\n")
base.IN_THE_TREE.append(("needed-after-call", "shared/gguf.asm", "\nld_read:\n", "    mov     r13, rdi\n"))
base.IN_THE_TREE.append(("needed-after-call", "aarch64/loader.s", "\nld_read:\n", "        mov     x21, x0\n"))


@rule("one-place-two-uses", "a function of an engine doesn't look into a buffer again once a function that it called may have filled it", ENGINES, exact=True)
def buffer_read_again(path, text):
    for function, number, buffer, other in program_of(path, text).again:
        if function[0] == path:
            yield number, "%s:%s:%s" % (function[1], buffer, other)


planted("buffer-read-again", "aarch64/x.s", ["        .text\nf:\n        ADDR    x0, g_line\n        bl      g\n        ADDR    x1, g_line\n        ret\ng:\n        ADDR    x9, g_line\n        str     w0, [x9]\n        ret\n        .bss\ng_line: .skip 64\n",
        "        .text\nf:\n        STQ     x0, g_line\n        bl      h\n        LDQ     x0, g_line\n        ret\nh:\n        bl      g\n        ret\ng:\n        STQ     x1, g_line\n        ret\n        .bss\ng_line:\n        .skip   32\n"],
        "        .text\nf:\n        ADDR    x0, g_line\n        bl      g\n        ret\ng:\n        LDQ     x0, g_line\n        STQ     x0, g_other\n        ret\n        .bss\ng_line: .skip 64\ng_other: .skip 8\n")


@rule("one-place-two-uses", "nothing lies below the stack's end: the next call, push or interrupt writes there", FILES + "|" + ENGINES, exact=True)
def below_the_stack(path, text):
    for number, function, _, code in asm(path, text):
        if re.search(r"\[sp,\s*#?-[^\]]*\](?!!)|\[rsp\s*-", code) and not code.startswith("lea"):
            yield number, function


planted("below-the-stack", "shared/x.asm", ["f:\n    mov     [rsp - 8], rax\n    call    g\n    mov     rax, [rsp - 8]\n    ret\n", "f:\n    movups  xmm0, [rsp-16]\n    ret\n"],
        "f:\n    sub     rsp, 8\n    mov     [rsp], rax\n    lea     rsp, [rsp - 8]\n    ret\n")


# ---- the parts of the address space ----
WINDOW = re.compile(r"%define\s+(\w+)\s+\((\d+) \* VA_ROOM\)")


@rule("one-place-two-uses", "the parts of the address space that the no-OS images give out are in one table, each with one use, and nobody makes an address of his own", FILES + "|" + ENGINES, exact=True)
def address_parts(path, text):
    seen = {0}
    comment = "//" if path.endswith(".s") or path.startswith(("aarch64/", "gpu/arm64/", "gpu/metal/", "gpu/spark/")) else ";"
    for number, code in base.lines(text, r".", comment):
        code = code.split(comment)[0]
        m = WINDOW.search(code)
        if m:
            if int(m[2]) in seen or int(m[2]) > 3:
                yield number, m[1]
            seen.add(int(m[2]))
        for m in re.finditer(r"\b1\s*<<\s*(\d+)|\b0x([0-9a-fA-F]+)\b", code):
            if 39 <= (int(m[1]) if m[1] else int(m[2], 16).bit_length() - 1) <= 47:
                yield number, code.split()[1] if code.startswith("%define") else m[0]


planted("address-parts", "x86/baremetal/platform/x.inc", ["%define A_VA (1 * VA_ROOM)\n%define B_VA (1 * VA_ROOM)\n", "%define A_VA (4 * VA_ROOM)\n", "%define A_VA (0 * VA_ROOM)\n", "%define A_VA (1 << 46)\n",
        "    mov     rax, 0x400000000000\n"], "%define A_VA (1 * VA_ROOM)\n%define B_VA (2 * VA_ROOM)\n    mov rax, 1 << 30\n    mov rax, 0x000FFFFFFFFFF000\n")
base.IN_THE_TREE.append(("address-parts", "x86/baremetal/platform/pager.asm", "%define PG_CHUNK        (1 << PG_SHIFT)\n", "%define PG_BASE         (1 << 46)\n"))
