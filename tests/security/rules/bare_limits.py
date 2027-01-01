"""The kind fixed-limit in the GPU engines, where the number has no name that says it is a limit: `cmp rsi,65536` and a jump.  (limits.py reads the
names with MAX, MOST, LIMIT, CAP and ROOM, and their numbers.)

Looked at is every comparison by size with a number from 256 on: written there, put into a register up to six lines before, or a constant whose
name limits.py doesn't know.  bare_limits.txt says what becomes of more than that.  A place is FUNCTION.NUMBER, so another number needs a new reason.
Left out, because the program itself shows what becomes of more:
  - a question of a table of kernels (a row's p_ function): the next row is asked, and without one the start ends with "no kernel for an op"
  - a loop's end: the jump goes back
  - a float's bits (1.0, infinity)
NVIDIA's engine and AMD's are gpu/bm with gpu/vfio and gpu/amd, the Spark's gpu/arm64 and gpu/spark, the Mac's gpu/metal."""
import functools
import re

import base
from base import TREE, planted, rule
from limits import NAME, value

FILES = r"^(?!.*/tests?/|.*_test\.|.*/tests\.inc$|gpu/upstream/|gpu/spark/hello)gpu/(?:vfio|metal|arm64|bm|amd|spark)/(?:\w+/)*\w+\.(?:inc|asm|s)$"
SIZED = re.compile(r"(?:j(?:a|ae|b|be|g|ge|l|le|c|nc)|cmov(?:a|ae|b|be|g|ge|l|le)|set(?:a|ae|b|be|g|ge|l|le)|b\.(?:hi|hs|lo|ls|gt|ge|lt|le|cs|cc)|cs(?:el|et|inc|etm)|cinc|ccmp|cmc)\b")
FLOATS = {0x3F800000, 0x7F000000, 0x7F800000, 0x42C80000, 0x7FFFFFFF, 0xFFFFFFFF, 113 << 23}
ROW = re.compile(r"\b(p_\w+)\b")


@functools.lru_cache(maxsize=None)
def of_file(path, text):
    """({a constant: its value}, the functions that a line of a table names)"""
    fixed, asked = {}, set()
    for line in text.split("\n"):
        m = re.match(r"\s*(?:%define\s+|\.equ\s+|\.set\s+)(\w+)[\s,]+([(\d][\w <*+()-]*)", line)
        if m and value(m[2]):
            fixed.setdefault(m[1], value(m[2]))
        if re.match(r"\s*(?:[A-Z][A-Z0-9_]*ROW\w*|ROW\w*|\.quad|dq)\s", line):
            asked |= set(ROW.findall(line))
    return fixed, asked


@functools.lru_cache(maxsize=4)
def of_all(files):
    fixed, asked = {}, set()
    for path, text in files:
        f, a = of_file(path, text)
        fixed.update(f)
        asked |= a
    return fixed, asked


@rule("fixed-limit", "what becomes of more than this number?", FILES, exact=True)
def bare_limits(path, text):
    fixed, asked = of_all(tuple(sorted((p, t) for p, t in TREE.items() if re.search(FILES, p))))
    gas = path.endswith(".s") or path.startswith(("gpu/arm64/", "gpu/metal/", "gpu/spark/"))
    said = text.split("\n")
    rows = [re.sub(r"^\s*[\w.%$]+:\s*", "", r.split("//" if gas else ";")[0]).strip() for r in said]
    name, held = "", {}
    for i, row in enumerate(rows):
        m = re.match(r"([A-Za-z_]\w*):", said[i])
        if m:
            name, held = m[1], {}
        m = re.match(r"(?:mov|movz|IMM)\s+(\w+),\s*#?(.+)$", row)
        if m:
            held[re.sub(r"^[xwre]", "", m[1])] = value(m[2]), i
        m = re.match(r"cmp\s+(.+),\s*#?(.+)$", row)
        if not m:
            continue
        what = m[2].strip()
        number = value(what)
        if not number and re.fullmatch(r"[A-Z]\w+", what):
            number = 0 if NAME.search(what) else fixed.get(what, 0)
        elif not number and re.fullmatch(r"[xwre]\w+", what):
            number, at = held.get(re.sub(r"^[xwre]", "", what), (0, 0))
            number = number if i - at <= 6 else 0
        after = [r for r in rows[i + 1:i + 5] if r]
        jump = next((r for r in after if SIZED.match(r)), None)
        if number < 256 or number in FLOATS or not jump or name in asked:
            continue
        to = re.match(r"(?:jb|jbe|jl|jle|b\.lo|b\.ls|b\.lt|b\.le)\s+(\.?\w+)$", jump)
        if to and (to[1][-1] == "b" and to[1][0].isdigit() or any(re.match(r"\s*" + re.escape(to[1]) + ":", r) for r in said[max(0, i - 60):i])):
            continue
        yield i + 1, "%s.%s" % (name, format(number, "d"))


ROWS = "EROW OP_X, p_x, k_x\n"
planted("bare-limits", "gpu/bm/runtime/ops/x.asm",
        ["f:\n    cmp rsi,65536\n    ja .none\n", "f:\n    mov ecx,4096\n    cmp rax,rcx\n    cmova rax,rcx\n", "%define LONGEST 8192\nf:\n    cmp rax,LONGEST\n    jae .no\n"],
        ROWS + "p_x:\n    cmp eax,4096\n    ja .r\ng:\n.l: inc ecx\n    cmp ecx,1024\n    jb .l\n    cmp eax,0x7f800000\n    jae .no\n    cmp eax,64\n    ja .no\n    cmp eax,512\n    je .no\n")
base.IN_THE_TREE += [("bare-limits", "gpu/bm/runtime/ops/prog.asm", "\nsize_context:\n", "    cmp rax,16384\n    ja .c2\n"),       # NVIDIA and AMD
                     ("bare-limits", "gpu/vfio/amd/load.inc", "\nmodel_load:\n", "    cmp rax,50000\n    ja .bad\n"),              # AMD's own
                     ("bare-limits", "gpu/arm64/prog_nv.inc", "\nalt_rows:\n", "        cmp     x9, #12288\n        b.hi    8f\n"),     # the Spark
                     ("bare-limits", "gpu/metal/worker.s", "\nw_generate:\n", "        mov     w9, #16384\n        cmp     w22, w9\n        b.hi    .Lg_e5max\n")]
