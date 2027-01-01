"""Every call in assembly of a function that says whether it worked, where nobody looks at what it said.

A function says so in the comment over it, or beside its label: `name(..) -> rax 0 | -1`, `-> eax 1 | 0`, `-> x0 = 0, or -1 ..`.  Behind the call the
answer's register has to be read, or handed on (ret, or a jump), before something else is written there or called.  Where it's right that nobody
looks, the reason says who hears of the failure all the same: a word that stays set, the machine's restart, or nobody, because nothing hangs on it.
A place is CALLER.CALLED.  Those of the GPU engines that record and run graphs are gpu-results' (gpu_ways.py)."""
import functools
import re

import base
from base import TREE, planted, rule
from gpu_ways import TELLS

FILES = r"^(?!.*(^|/)(tests?|testdata)(/|\.))(?!.*_test\.asm$)(gpu/(bm|vfio|arm64|metal)|shared|aarch64|x86/baremetal|01-qwen3-inference)/.*\.(asm|inc|s)$"
WORD = r"(?:rax|eax|x0|w0)"
SAYS = re.compile(r"^->\s*" + WORD + r"\s*(?:=\s*)?:?\s*(?:0\s*(?:\||,?\s*or\b)|1\b[^.;()|]{0,24}\|\s*(?:0|-1)\b|-1[^.;()]{0,24}\bor\s+0\b|1\s+while\b|0\s+\w+,\s*1\b)")
FAR = 14            # lines on


def arm(path):
    return path.endswith(".s") or path.startswith(("aarch64/", "gpu/arm64/", "gpu/metal/"))


def home(path):
    """the files that call one another"""
    return re.match(r"gpu/\w+|x86/baremetal|aarch64/baremetal|shared|01-qwen3-inference|\w+", path)[0].replace("01-qwen3-inference", "shared")


@functools.lru_cache(maxsize=None)
def functions(path, text):
    """{function: does it say whether it worked} of one file"""
    rows, out = text.split("\n"), {}
    for i, row in enumerate(rows):
        m = re.match(r"\s*([A-Za-z_]\w*):(.*)$", row)
        if not m:
            continue
        beside = re.search(r"(?:;|//)\s*(->.*)", m[2])
        said = beside[1] if beside else ""
        if not beside:
            j = i
            while j and i - j < 30 and re.match(r"\s*(;|//|\*|%ifn?def|%endif|%macro|global|extern|align|\.(global|type|p2align|align|balign))", rows[j - 1]):
                j -= 1
            above = " ".join(re.sub(r"^\s*(;|//)\s?", "", r) for r in rows[j:i])
            k = re.search(r"\b" + m[1] + r"\s*\([^)]*\)[^>]{0,120}?(->.*)", above)
            said = k[1] if k else ""
        out[m[1]] = bool(SAYS.match(re.sub(r"\s+", " ", said)))
    return out


@functools.lru_cache(maxsize=None)
def looked_at(path):
    return re.search(FILES, path) and (home(path), arm(path))


MERGED = {}         # (the files that call one another, as they are): the functions of them all that say so


def others(path):
    """the functions that say whether they worked, of all files that `path` may call"""
    files = [(p, t) for p, t in TREE.items() if looked_at(p) == looked_at(path)]
    key = tuple((p, hash(t)) for p, t in files)
    if key not in MERGED:
        MERGED[key] = {name for p, t in files for name, does in functions(p, t).items() if does}
    return MERGED[key]


def near(rows, at, label, way):
    """the line behind the label that a jump from line `at` goes to; None: it isn't in this function"""
    for step in {"b": (-1,), "f": (1,)}.get(way, (-1, 1)):
        i = at - 1
        while 0 <= i < len(rows) and abs(i - at) < 400:
            if re.match(r"\s*" + re.escape(label) + ":", rows[i]):
                return i
            if label[0] == "." and re.match(r"[A-Za-z_]\w*:", rows[i]):
                break
            i += step
    return None


def lost(rows, at, gas):
    """is the answer gone before anybody read it?  A jump inside of the function is followed"""
    register = re.compile(r"\b(x0|w0)\b" if gas else r"\b(rax|eax|ax|al)\b")
    left = FAR
    while left and at < len(rows):
        code = re.sub(r"^\s*[\w.$%]+:\s*", "", re.split("//" if gas else ";", rows[at])[0]).strip()
        at, left = at + 1, left - 1
        if not code or code[0] in "%.":
            continue
        op, _, args = code.partition(" ")
        if op in ("jmp", "b"):
            m = re.match(r"\s*(\.\w+|\d+)([bf]?)$", args)
            there = near(rows, at, m[1], m[2]) if m else None
            if there is None:
                return False
            at = there
            continue
        if op == "ret":
            return False
        if op in ("call", "bl"):
            return True
        if register.search(args):
            first, _, rest = args.partition(",")
            new = op in ("mov", "ldr", "ldrb", "ldrh", "adr", "adrp", "ldp", "movz", "LDG", "LDQ", "ADDR", "ADRL") if gas else op in ("mov", "lea", "movzx", "movsxd", "pop", "xor")
            return new and register.fullmatch(first.strip()) is not None and (op == "xor" or not register.search(rest))
    return True


@rule("failed-counts-as-done", "who looks at what this function said, or hears of its failure all the same?", FILES, exact=True)
def verdict(path, text):
    rows, gas, caller, own, far = text.split("\n"), arm(path), "", functions(path, text), others(path)
    for number, row in enumerate(rows, 1):
        m = re.match(r"\s*([A-Za-z_]\w*):", row)
        caller = m[1] if m else caller
        m = re.match(r"\s*(?:[\w.$%]+:\s*)?(?:call|bl)\s+([A-Za-z_]\w*)\s*$", re.split("//" if gas else ";", row)[0])
        if m and not (path.startswith("gpu/") and m[1] in TELLS) and own.get(m[1], m[1] in far) and lost(rows, number, gas):
            yield number, caller + "." + m[1]


base.IN_THE_TREE += [("verdict", "gpu/bm/runtime/ops/slots.inc", "sl_most:\n", "    call ops_want_f32\n    xor eax,eax\n"),
                     ("verdict", "aarch64/baremetal/platform/mmu.s", "plat_stack_free:\n", "        bl      pt_set\n        mov     x0, #0\n")]

MADE = "; made(rdi) -> rax 0 | -1: it\nmade:\n    ret\n"
planted("verdict", "gpu/bm/x.asm", [MADE + "f:\n    call made\n    lea rdi,[rel g]\n    call run\n", MADE + "f:\n    call made\n    mov eax,[rel n]\n    ret\n",
                                    "made:                   ; -> eax 1 | 0\n    ret\nf:\n    call made\n    xor eax,eax\n    ret\n"],
        MADE + "f:\n    call made\n    test rax,rax\n    jnz .bad\n    call made\n    ret\n    call other\n    call made\n    mov rbx,rax\n")
