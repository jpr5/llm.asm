"""In assembly: the firmware, the host, the TPM, a card or a disk is asked, and doesn't answer, or answers with an error.  Two searches in the images
without an operating system and in what drives a card through VFIO:

  silence            the error of a call jumps to the same label as a plain no (a compare of something else): from there on nobody knows any more
                     which of them it was.  Right where both end in a refusal, or where the reason says why the error may count as the no.  Or the
                     answer is compared as a size, without a sign: -1 is more than any
  firmware-unread    a call through a pointer (the firmware's functions) whose answer nobody looks at.  Those by name are rules/verdict.py's

A function is asked if the comment over it, or beside its label, says that it has an answer for errors: -1, a response code, "said", "cannot be" ..
A place is CALLER.CALLED; for a call through a pointer CALLED is the entry's name (BS_GET_MMAP).  What reads a client's request or LLM.CFG, or looks through our
own tables (keep), asks nobody."""
import functools
import re

import base
from base import TREE, planted, rule
from verdict import arm, home, near

CLIENTS = r"api|decide|msgs|rulevm|tools|vec|embed|fmt|http|cfg|unused|selftest|cvmprobe|keep"
PLATFORM = r"(x86|aarch64)/baremetal/platform/"
FILES = (r"^(?!.*(/tests?/|/net/|/upstream/|_test\.(asm|s)$|/test_))(gpu/|shared/|01-qwen3-inference/|aarch64/|x86/baremetal/)(?!baremetal/platform/(" + CLIENTS +
         r")\.)(?!platform/(" + CLIENTS + r")\.).*\.(asm|inc|s)$")
FIRMWARE = r"^(?!.*/tests?/)(gpu/(vfio|bm/(nvidia|gb20x)|amd)/(\w+/)?|" + PLATFORM + r"(?!(" + CLIENTS + r")\.))\w+\.(asm|inc|s)$"      # what calls functions that aren't ours
ERROR = re.compile(r"-1\b|response code|hypervisor status|R_FAIL|reason printed|\bsaid\b|EFI status|failed|not started|refused|cannot be|could not")
COMMENT = re.compile(r"\s*(;|//|\*|%ifn?def|%endif|global|align|\.(global|type|p2align|align|balign))")
LABEL = re.compile(r"([A-Za-z_]\w*):(.*)$")
JUMP = {False: re.compile(r"(j(?!mp\b)\w+)\s+(\.?\w+)$"), True: re.compile(r"(b\.\w+|cbn?z|tbn?z)\s+(?:.*,\s*)?(\.?\w+)$")}
CALL = {False: re.compile(r"call\s+(?:([A-Za-z_]\w*)$|(\[.*\])$)"), True: re.compile(r"(?:bl\s+([A-Za-z_]\w*)$|blr\s+(x\d+)$)")}
ANSWER = {False: re.compile(r"\b(rax|eax|ax|al)\b"), True: re.compile(r"\b(x0|w0)\b")}
NEW = {False: ("mov", "lea", "movzx", "movsxd", "pop", "xor"), True: ("mov", "movz", "ldr", "ldrb", "ldrh", "ldp", "adr", "adrp", "LDG", "LDQ", "ADRL")}
REFUSES = {False: re.compile(r"(mov|or)\s+[re]ax,\s*-1$|(jmp|call)\s+\w*(die|fatal|fail|lose|error)\w*$|FAIL\b"),
           True: re.compile(r"mov[n]?\s+[xw]0,\s*#-1$|bl?\s+\w*(die|fatal|fail|lose|error)\w*$|FAIL\b")}
FAR = 12            # lines on


def bare(row, gas):
    return re.sub(r"^\s*(?:[\w.%$]+:)?\s*", "", row.split("//" if gas else ";")[0]).strip()


@functools.lru_cache(maxsize=None)
def asked(path, text):
    """the functions of a file that have an answer for errors"""
    rows, out = text.split("\n"), set()
    for i, row in enumerate(rows):
        m = LABEL.match(row)
        if not m:
            continue
        j = i
        while j and i - j < 30 and COMMENT.match(rows[j - 1]):
            j -= 1
        said = re.search(r"->(.*)", " ".join(re.sub(r"^\s*(;|//)\s?", "", r) for r in rows[j:i]) + " " + m[2])
        if said and ERROR.search(re.split(r"Clobbers|\. [A-Z]", said[1])[0]):
            out.add(m[1])
    return out | {n for n in re.findall(r"\b(?:call|bl)\s+(sys_(?:open|fstat|read|mmap_file)\w*)", text)}


KIN = r"^(gpu|shared|01-qwen3-inference|aarch64|x86)/(?!.*(/tests?/|/net/)).*\.(asm|inc|s)$"
MERGED = {}         # (the files that call one another, as they are): what they ask


def all_asked(path):
    files = [(p, t) for p, t in TREE.items() if re.search(KIN, p) and (home(p), arm(p)) == (home(path), arm(path))]
    key = tuple((p, hash(t)) for p, t in files)
    if key not in MERGED:
        MERGED[key] = set().union(*(asked(p, t) for p, t in files))
    return MERGED[key]


def entry(rows, at, m, gas):
    """the name of a call through a pointer"""
    if not gas:
        return (re.findall(r"\b([A-Z]\w*_\w+)\b", m[2]) or re.findall(r"\+\s*(\w+)\]", m[2]) or ["pointer"])[-1]
    for row in reversed(rows[max(0, at - 6):at]):
        k = re.match(r"ldr\s+" + m[2] + r",\s*\[\w+(?:,\s*#(\w+))?\]", bare(row, gas))
        if k:
            return k[1] or "pointer"
    return "pointer"


def refuses(code, rows, a, b, to, gas, tells):
    """does the label end in an error of this function's own, or hand on the one that came?  Followed to its ret, by jumps inside of the function"""
    at = to if isinstance(to, int) else next((i for i in range(a, b) if re.match(r"\s*" + re.escape(to) + ":", rows[i])), None)
    for _ in range(3 * FAR):
        if at is None or at >= b:
            return False
        op, _, args = code[at].partition(" ")
        first, _, rest = args.partition(",")
        if op in ("ret", "LEAVE"):
            return tells                                    # nothing has been written over the error, and whoever called knows that there are some
        if REFUSES[gas].match(code[at]):
            return True
        if op in ("call", "bl", "blr") or op in NEW[gas] and ANSWER[gas].fullmatch(first.strip()):
            return False
        if op in ("jmp", "b"):
            m = re.match(r"\s*(\.\w+|\d+)([bf]?)$", args)
            at = near(rows, at + 1, m[1], m[2]) if m else None
            continue
        if JUMP[gas].match(code[at]):
            return False
        at += 1
    return False


@functools.lru_cache(maxsize=None)
def found(path, text, names):
    """([a call through a pointer that nobody looks at], [a call whose error goes where a no goes]), each as (line, place)"""
    rows, gas, unread, shared = text.split("\n"), arm(path), [], []
    code = [bare(r, gas) for r in rows]
    starts = [i for i, r in enumerate(rows) if LABEL.match(r)] + [len(rows)]
    for a, b in zip(starts, starts[1:]):
        name, calls, jumps, errors = LABEL.match(rows[a])[1], [], {}, {}
        for i in range(a, b):
            m = JUMP[gas].match(code[i])
            if m:
                to = m[2]
                if gas and to[0].isdigit():                 # 9f: the next label 9
                    way = 1 if to[-1] == "f" else -1
                    at = i + way
                    while a <= at < b and not re.match(r"\s*" + to[:-1] + ":", rows[at]):
                        at += way
                    to = at
                jumps[i] = to
            m = CALL[gas].match(code[i])
            if m and (m[2] or m[1] in names):
                calls.append((i, m[1] or entry(rows, i, m, gas), not m[1]))
        for i, called, pointer in calls:
            seen, no = 0, False
            for k in range(i + 1, min(b, i + 1 + 2 * FAR)):
                op, _, args = code[k].partition(" ")
                if not op or op[0] in "%.#":
                    continue
                seen += 1
                if op in ("ret", "jmp", "b", "LEAVE") or seen > FAR:
                    break
                if CALL[gas].match(code[k]):
                    if pointer:
                        unread.append((i + 1, name + "." + called))
                    break
                if not ANSWER[gas].search(args):
                    continue
                first, _, rest = args.partition(",")
                if op in NEW[gas] and ANSWER[gas].fullmatch(first.strip()) and (op == "xor" or not ANSWER[gas].search(rest)):
                    if pointer:
                        unread.append((i + 1, name + "." + called))
                    break
                if op in ("cmp", "sub", "cmn") and not re.search(r"^\s*#?(0|1|-1)\s*$", rest) and k + 1 < b and re.match(r"(je|jz|b\.eq)\b", code[k + 1]):
                    continue                                # one answer by its name: that is the no itself
                for j in range(k, min(k + 5, b)):
                    if op == "cmp" and re.match(r"(j(b|be|a|ae|c|nc)|b\.(lo|ls|hi|hs))\b", code[j]):
                        shared.append((i + 1, name + "." + called))         # -1 is the largest number of all
                        break
                    if j in jumps and re.match(r"tbz\s+\w+,\s*#63\b|(jns|jge)\b", code[j]):
                        break                               # the way on without an error; the error's is the next line
                    if j in jumps:
                        errors.setdefault(jumps[j], {})[j] = (i + 1, name + "." + called)
                        break
                break
        for to, mine in errors.items():
            if any(t == to and j not in mine for j, t in jumps.items()) and not refuses(code, rows, a, b, to, gas, name in names):
                shared += mine.values()
    return unread, sorted(shared)


@rule("silence-is-no", "is this error taken for a no, or for a yes?", FILES, exact=True)
def silence(path, text):
    yield from found(path, text, frozenset(all_asked(path)))[1]


@rule("failed-counts-as-done", "who hears it if the firmware says no?", FIRMWARE, exact=True)
def firmware_unread(path, text):
    yield from found(path, text, frozenset(all_asked(path)))[0]


base.IN_THE_TREE += [("silence", "x86/baremetal/platform/attest.asm", "\ntq_turn:\n", "    call    tpm_pcrs\n    test    rax, rax\n    jnz     .gone\n"),
                     ("silence", "aarch64/baremetal/platform/nitro.s", "\nattest_will:\n", "        bl      crb_open\n        cbnz    x0, 7f\n        cbz     x3, 7f\n7:      mov     x0, #0\n"),
                     ("firmware-unread", "aarch64/baremetal/platform/parts.s", "file_open:\n", "        ldr     x9, [x19, #F_GETPOS]\n        blr     x9\n        mov     x0, #0\n")]
ASKS = "; size(edi = index) -> rax = response code\nsize:\n    ret\n"
planted("silence", "x86/baremetal/platform/x.asm",
        [ASKS + "f:\n    call size\n    test rax,rax\n    jnz .none\n    cmp edx,9\n    ja .none\n    ret\n.none:\n    ret\n",
         "f:\n    call [r12 + BS_LOCATE_PROT]\n    test rax,rax\n    js .no\n    test rdi,rdi\n    jz .no\n.no:\n    ret\n",
         ASKS + "f:\n    call size\n    cmp rax,6\n    jb .none\n    ret\n.none:\n    ret\n",
         ASKS + "f:\n    test rdi,rdi\n    jz .r\n    call size\n    lea rdi,[rel s]\n    test rax,rax\n    jnz .r\n.r: ret\n"],
        ASKS + "f:\n    call size\n    cmp rax,NOT_THERE\n    je .none\n    test rax,rax\n    jnz .failed\n    cmp edx,9\n    ja .none\n    ret\n.none:\n    ret\n.failed:\n    ret\n")
planted("firmware-unread", "aarch64/baremetal/platform/x.s",
        ["f:\n        ldr     x9, [x19, #F_GETPOS]\n        blr     x9\n        ldr     x0, [x29, #96]\n        ret\n",
         "f:\n        ldr     x9, [x19, #F_SETPOS]\n        blr     x9\n        mov     x1, #1\n        bl      g\n"],
        "f:\n        ldr     x9, [x19, #F_SETPOS]\n        blr     x9\n        tbnz    x0, #63, 1f\n        ldr     x9, [x19, #F_GETPOS]\n        blr     x9\n1:      ret\n")
