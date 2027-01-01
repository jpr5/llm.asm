"""A GPU engine's tables of tensor types: the loader's, the kernels' layouts, the conversions', the look's for numbers that aren't finite.  Each says how
many bytes so many weights of a type have.  If two of them differ, one part measures a row that another part walks.  All of them have the numbers
of shared/model_rules.inc (MR_TYPE), which the gate has held against the file; a row may count several blocks at once.

A table in which any type of a matrix is looked up has all of them (WHOLE): one that it lacks is measured by what lies behind the table.

A table is known by its label (TABLES).  Another label with rows of that form is a table that nobody holds against anything: it belongs into TABLES, too."""
import functools
import math
import re

import base
from base import TREE, number_of, planted, rule

RULES = "shared/model_rules.inc"
FILES = r"^gpu/(?!upstream/|.*/tests?/).*\.(asm|inc|s)$"
# a label: how many numbers a row has, where the weights are (None: the row has one block's bytes alone) and where the bytes
TABLES = {"pack_layouts": (6, 1, 2), "recodes": (6, 1, 2), "type_blocks": (3, 1, 2), "whole_types": (3, 1, 2), "fin_blocks": (4, None, 1)}
WHOLE = ("whole_types",)
DATA = re.compile(r"^(?:([A-Za-z_]\w*):)?\s*(?:dd|\.word|\.long)\s+(.+)$")
# the same as code: is it this type?  Then so many bytes
CODED = re.compile(r"^\s*cmp\s+\w+\s*,\s*#?(WT_\w+)[^\n]*\n\s*mov\s+\w+\s*,\s*#?(\d+)\b", re.M)
LABEL = re.compile(r"^([A-Za-z_]\w*):")


def types(text):
    """{a type's number: (weights, bytes) in lowest terms}, {its number: the weights and bytes of its block}"""
    rows = re.findall(r"^MR_(?:TYPE|SIZE) \w+, *(\d+), *(\d+), *(\d+)", text, re.M)
    return {int(n): (int(w) // math.gcd(int(w), int(b)), int(b) // math.gcd(int(w), int(b))) for n, w, b in rows}, {int(n): (int(w), int(b)) for n, w, b in rows}


def matrices(text):
    """the types that a matrix may have"""
    return {int(n) for n in re.findall(r"^MR_TYPE \w+, *(\d+), *\d+, *\d+, *1", text, re.M)}


def names():
    out = {}
    for path in ("gpu/bm/runtime/ops/ops.inc", "gpu/arm64/ops.inc"):
        out.update((n, int(v, 0)) for n, v in re.findall(r"^\s*(?:%define|\.equ)\s+(WT_\w+)\s*,?\s+(0x[0-9a-fA-F]+|\d+)", TREE.get(path, ""), re.M))
    return out


def numbers(text, known):
    """the numbers of a data line, None for what isn't one"""
    out = []
    for x in text.split(","):
        parts = [int(y, 0) if re.fullmatch(r"-?(?:0x[0-9a-fA-F]+|\d+)", y) else known.get(y) for y in (y.strip() for y in x.split("|"))]
        out.append(None if None in parts else functools.reduce(lambda a, b: a | b, parts))
    return out


def rows(path, text):
    """{label: [(line, its numbers)]} of the data in a file; a table goes on over other data (the converters' addresses) up to the next label"""
    gas, known, label, out = path.endswith(".s") or path.startswith("gpu/arm64/"), names(), "", {}
    for number, line in enumerate(text.split("\n"), 1):
        code = line.split("//" if gas else ";")[0].rstrip()
        m = LABEL.match(code)
        label = m[1] if m else label
        m = DATA.match(code)
        if m:
            out.setdefault(label, []).extend((number, x) for x in numbers(m[2], known))
    return out


@rule("two-readers", "a GPU engine's table of tensor types has the weights and bytes of shared/model_rules.inc, and is one that this rule knows", FILES)
def type_tables(path, text):
    if not re.search(r"\b(?:210|176|144|136|110)\b", text):
        return
    ratio, block = types(TREE.get(RULES, ""))
    known, sizes = names(), {b for w, b in block.values() if w == 256}
    for m in CODED.finditer(text):
        if int(m[2]) in sizes and block.get(known.get(m[1]), (0, 0))[1] != int(m[2]):
            yield number_of(text, m.start()), "code: %s has not %s bytes a block" % (m[1], m[2])
    for label, data in rows(path, text).items():
        if label in TABLES:
            step, weights, size = TABLES[label]
            lacks = matrices(TREE.get(RULES, "")) - {x[1] for x in data[::step]} if label in WHOLE else ()
            if lacks:
                yield data[0][0], "%s: lacks types that a matrix may have: %s" % (label, ", ".join(map(str, sorted(lacks))))
            for i in range(0, len(data) - step + 1, step):
                number, t = data[i]
                if t is None or t in (-1, 0xFFFFFFFF):
                    if t is None:
                        yield number, "%s: a type that has no number here" % label
                    continue
                t &= 0x7F if label == "pack_layouts" else -1     # (WT_EXPERTS: the same type, in a stack of experts)
                w, b = data[i + weights][1] if weights else block.get(t, (0, 0))[0], data[i + size][1]
                if t not in ratio or not w or not b or w * ratio[t][1] != b * ratio[t][0] or weights and b % (block[t][1] if block[t][0] <= w else 1):
                    yield number, "%s: type %s has not %s bytes for %s weights" % (label, t, b, w)
            continue
        found = [data[i][0] for i in range(len(data) - 2) if data[i][1] in block and block[data[i][1]] == (data[i + 1][1], data[i + 2][1]) and data[i + 1][1] > 1]
        if len(found) > 1:
            yield found[0], "%s: a table of types that this rule doesn't know" % label


ROWS = "MR_TYPE Q4_K,   12, 256, 144, 1\nMR_TYPE Q6_K,   14, 256, 210, 1\nMR_TYPE F16,    1,  32,  64,  1\nMR_TYPE Q4_0,   2,  32,  18,  1\n"
NAMES = "%define WT_Q4_K         12\n%define WT_NONE         0xffffffff\n"
planted("type-tables", "gpu/bm/new.asm", [
    {RULES: ROWS, "gpu/bm/new.asm": "type_blocks: dd 12, 256, 144,  14, 256, 208,  -1, 0, 0\n"},
    {RULES: ROWS, "gpu/bm/runtime/ops/ops.inc": NAMES, "gpu/bm/new.asm": "pack_layouts:\n    dd WT_Q4_K, 256, 176, 176, 16, 0\n    dq cv\n"},
    {RULES: ROWS, "gpu/bm/new.asm": "fin_blocks: dd 12, 176, 0, 2,  -1, 0, 0, 0\n"},
    {RULES: ROWS, "gpu/bm/new.asm": "type_blocks: dd 13, 256, 176,  -1, 0, 0\n"},
    {RULES: ROWS, "gpu/bm/runtime/ops/ops.inc": NAMES, "gpu/bm/new.asm": "f:\n    cmp eax, WT_Q4_K ; the file's\n    mov ecx, 210\n"},
    {RULES: ROWS, "gpu/bm/new.asm": "whole_types: dd 12, 256, 144,  14, 256, 210,  1, 1, 2,  -1, 0, 0\n"},
    {RULES: ROWS, "gpu/bm/new.asm": "my_types: dd 12, 256, 144,  14, 256, 210\n"}],
    {RULES: ROWS, "gpu/bm/runtime/ops/ops.inc": NAMES,
     "gpu/bm/new.asm": "type_blocks: dd 12, 256, 144,  1, 1, 2,  -1, 0, 0\npack_layouts:\n    dd WT_Q4_K, 256, 144, 176, 16, 0\n    dq cv\n    dd 2, 64, 36, 36, 16, 0\nfin_blocks: dd WT_Q4_K, 144, 0, 2, -1, 0, 0, 0\nx: dd 210, 1, 2\nf:\n    cmp eax, WT_Q4_K\n    mov ecx, 144\n"})
base.IN_THE_TREE += [("type-tables", "gpu/bm/runtime/ops/finite.inc", "\nfin_blocks:     dd ", "WT_Q5_K, 144, 0, 2,  "),
                     ("type-tables", "gpu/arm64/rows120.s", "\npack_layouts:\n", "        .word   14, 256, 208, 210, 32, 0\n        .quad   cv_q6k\n"),
                     ("type-tables", "gpu/bm/kernels/gfx11/ops_pack.asm", "\npack_layouts:\n", "    dd WT_Q6_K, 256, 176, 210, 256, 0\n    dq cv_q6k\n"),
                     ("type-tables", "gpu/bm/kernels/sm86/ops_pack.asm", "\npack_layouts:\n", "    dd WT_EXPERTS | WT_Q5_K, 256, 144, 272, 16, WT_Q8_0\n    dq cv_q5k80\n"),
                     ("type-tables", "gpu/arm64/moe.s", "\nrow_bytes:\n", "        cmp     w10, #WT_Q5_K\n        mov     w11, #144\n"),
                     ("type-tables", "gpu/metal/gguf.s", "\n        .word   12, 256, 144,  0, 1, 4,", "  14, 256, 176,")]
