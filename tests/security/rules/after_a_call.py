"""A scratch register is read behind a call through a pointer, and nobody has written it since the call.

Behind `call [rsi+GF_X]`, `call rax` or `blr x8` stands a function that another file chose: one family of cards keeps rsi, the next one doesn't.  The
callers' registers hold what the called one left there, so what is needed behind the call is pushed, or made anew.  (An engine asked its family for the
free memory and then for the card, both by rsi: on every family without a system call in the first it ran, and in the container it jumped away.)
Looked at is the way that falls through behind each such call, to the next call or the function's end.  The result (rax and rdx, x0 and x1) isn't asked for.
A call whose function promises to keep a register has its reason in after_a_call.txt."""
import re

from base import asm, planted, rule

FAR = 60            # lines on
X86 = {n: r for r, names in {"rcx": "rcx ecx cx cl ch", "rsi": "rsi esi si sil", "rdi": "rdi edi di dil", **{"r%d" % n: "r{0} r{0}d r{0}w r{0}b".format(n) for n in (8, 9, 10, 11)}}.items() for n in names.split()}
ARM = {"%s%d" % (c, n): "x%d" % n for n in range(2, 18) for c in "xw"}
WORD = {names: re.compile(r"(?<![\w.])(?:%s)(?!\w)" % "|".join(sorted(which, key=len, reverse=True))) for names, which in (("x86", X86), ("arm", ARM))}
CALL = {"x86": re.compile(r"call\s+(?:qword\s*)?(?:\[.*\]|r(?:[abcd]x|[sd]i|bp|\d+))$"), "arm": re.compile(r"blr\s+x\d+$")}
SET = {"x86": re.compile(r"(?:mov(?!s[bwdq]?$)\w*|lea|pop|set\w+)$"), "arm": re.compile(r"(?!(?:st|cb|tb|b|cmp|cmn|tst|ccmp|movk|bfi|bfxil|prfm|msr|ret)(?:$|[a-z.]))\w+$")}
WHOLE = {"x86": re.compile(r"(?:[re]\w\w|r\d+d?)$"), "arm": re.compile(r"[xw]\d+$")}


def left(arch, code):
    """-> what the line reads and what it writes whole, of the registers that a call may change"""
    names, word = (X86, WORD["x86"]) if arch == "x86" else (ARM, WORD["arm"])
    op, _, rest = code.partition(" ")
    args = [a.strip() for a in re.split(r",(?![^\[]*\])", rest)]
    if arch == "x86" and op in ("xor", "sub") and len(args) == 2 and args[0] == args[1]:
        return set(), {names.get(args[0])}
    if arch == "x86" and op == "push":
        return set(), set()                         # (kept for whoever put it there)
    if arch == "arm" and re.match(r"(?:ldadd|ldset|ldclr|ldeor|swp)", op) and len(args) == 3:        # (the second one is what it writes)
        return {names[w] for a in (args[0], args[2]) for w in word.findall(a)}, {names.get(args[1])}
    new = 2 if arch == "arm" and op.startswith("ldp") else 1
    if SET[arch].match(op) or arch == "x86" and op == "imul" and len(args) == 3:
        write = {names[a] for a in args[:new] if a in names and WHOLE[arch].match(a)}
        return {names[w] for a in args[new:] + [a for a in args[:new] if a not in names] for w in word.findall(a)}, write
    return {names[w] for w in word.findall(rest)}, set()


@rule("one-place-two-uses", "who keeps this register while a function behind a pointer runs?", r"^(?!.*/tests?/)(?:aarch64|x86|shared|gpu|01-qwen3-inference)/(?!upstream/).*\.(?:asm|inc|s)$", exact=True)
def after_a_call(path, text):
    code = asm(path, text)
    arch = "arm" if path.endswith(".s") or path.startswith(("aarch64/", "gpu/arm64/")) else "x86"
    for i, (_, function, _, c) in enumerate(code):
        if not CALL[arch].match(c):
            continue
        loose = set((X86 if arch == "x86" else ARM).values())
        for number, inside, _, c in code[i + 1:i + FAR]:
            op = c.partition(" ")[0]
            if re.match(r"%\s*(?:else|elif)|\.else", c):
                break                               # (another build's lines)
            if not c or c[0] in "%.#":
                continue
            if inside != function or op in ("ret", "jmp", "b", "br", "syscall", "svc", "iretq"):
                break
            read, write = left(arch, c)
            if read & loose:
                yield number, function
                break
            loose -= write
            if op in ("call", "bl", "blr"):
                break


planted("after-a-call", "gpu/bm/x.asm", ["f:\n    push rdi\n    call [rsi+GF_VRAM_FREE]\n    pop rdi\n    mov [rdi+QE_VRAM_FREE],rax\n    push rdi\n    call [rsi+GF_CARD]\n    pop rdi\n    ret\n",
        "f:\n    call rax\n    add ecx,1\n    ret\n", "f:\n    call [rel p_gpu]\n    mov [rdi],eax\n    ret\n", "f:\n    call r14\n    test eax,eax\n    jz .r\n    mov cl,[r8]\n.r: ret\n"],
        "f:\n    push rdi\n    call [rsi+GF_VRAM_FREE]\n    pop rdi\n    lea rsi,[rel GPU_FAMILY]\n    call [rsi+GF_CARD]\n    mov [rbx],rax\n    xor ecx,ecx\n    add ecx,1\n    ret\ng:\n    call local\n    mov [rdi],eax\n    ret\n")
