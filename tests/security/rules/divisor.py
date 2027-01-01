"""Every division whose divisor comes from outside of the function, with what holds it above zero.

On x86-64 a division by 0 ends the program or the machine, on ARM64 it gives 0 and nobody hears of it: a clock that stands still, a list without an
end.  Looked at is what reads numbers of others: the no-OS platforms and drivers, the runtimes' front ends, grammars, guesses, threads.  A number of
a model file is changed to 0 for every reader by tests/readers, key by key, and the kernels go by numbers that these readers let through.
A division by a constant, or by a register that the same function compares or tests before it, isn't given."""
import re

from base import asm, planted, rule

FILES = r"^(?!.*/tests/)(?:(aarch64|x86)/baremetal/|gpu/bm/(?!kernels/)|gpu/vfio/|shared/(net/|usb/|pci/|tls/|jgram|guess|keep|threads|parts|chat|numa)|aarch64/(jgram|guess|keep_many|keep|threads|main)\b|gpu/(metal|arm64)/(main|gguf|prog))"
FAR = 60            # lines back


def register(x):
    """one name for a register's parts"""
    x = x.strip()
    for form, name in (r"[re]?([abcd])[xlh]$", "%sx"), (r"[re]?(si|di|bp)l?$", "%s"), (r"(r\d+)[dwb]?$", "%s"), (r"[wx](\d+)$", "x%s"):
        m = re.match(form, x)
        if m:
            return name % m[1]
    return x


def held(before, function, divisor):
    """is the divisor a constant, or compared, in the lines before it?  The nearest one that names it says"""
    r = register(divisor)
    for _, inside, _, code in reversed(before[-FAR:]):
        m = re.match(r"(\S+)\s+(.*)$", code)
        if inside != function or not m:
            continue
        op, args = m[1], [re.sub(r"^(?:qword|dword|word|byte)\s+", "", x.strip()) for x in re.split(r",\s*(?![^\[]*\])", m[2])]
        if register(args[0]) != r:
            continue
        if op in ("test", "cmp", "tst", "cbz", "cbnz"):
            return True
        if op in ("mov", "movz", "movk", "ldr", "mov32") and len(args) > 1:
            return bool(re.match(r"=?#?\(?(?:0x)?\d|=?#?\(?[A-Z][A-Z\d_]*\b(?!\[)", args[1])) and register(args[1]) == args[1]
        if op not in ("push", "str", "stp"):
            return False
    return False


@rule("zero or nothing", "what holds this divisor above zero?", FILES + r".*\.(asm|inc|s)$", exact=True)
def divisor(path, text):
    lines = asm(path, text)
    for i, (number, function, _, code) in enumerate(lines):
        m = re.match(r"(?:i?div|[us]div)\s+(.*)$", code)
        if m and not held(lines[:i], function, re.sub(r"^(?:qword|dword|word|byte)\s+", "", m[1].split(",")[-1].strip())):
            yield number, function


planted("divisor", "shared/guess.asm", ["f:\n    mov     rcx, [rel g_n]\n    div     rcx\n", "f:\n    div     dword [rel g_n]\n", "f:\n    test    ecx, ecx\n    jz      .r\ng:\n    div     rcx\n"],
        "f:\n    mov     ecx, 10\n    div     rcx\n    test    r8, r8\n    jz      .r\n    div     r8d\n")
