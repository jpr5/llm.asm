"""A setting of the graph being recorded changes while a call is still held, and the call goes out under the new one.

The recorders of the GPU engines hold a call back to join it with the next (gpu/bm/runtime/ops/graph.asm, gpu/arm64/rec.s), and it chooses its
kernel when it goes out.  ops_many, whether a chunk's one row takes the rows for many, was set back while the last layer's calls were
held: a prompt that ended one token after a whole chunk found no kernel with one model, and another one with others.  So one
routine changes it, ops_as_chunk, and what is held goes out first there (ops_settle).  An engine that has the setting has the routine"""
import re

import base
from base import asm, planted, rule

WRITES = re.compile(r"(?:mov|or|and|xor|inc|dec|add)\s+(?:dword\s+)?\[(?:rel\s+)?ops_many\]|(?:STRG|SETG|STRW|SETW|stg|str|stp)\s.*\bops_many\b")
HOLDS = re.compile(r"^ops_many:|^\s*ops_many\s+(?:res|d)[bwdq]\b", re.M)
ROUTINE = re.compile(r"^ops_as_chunk:(?:(?!^[A-Za-z_]\w*:).*\n)*?\s+(?:call|bl)\s+ops_settle\b", re.M)


@rule("one-way-lacks-a-step", "who changes a setting of the graph while calls are held?", r"^gpu/.*\.(asm|inc|s)$")
def settings(path, text):
    for number, function, _, code in asm(path, text):
        if WRITES.match(code) and function not in ("ops_as_chunk", "ops_as_before", "ops_drop"):
            yield number, "%s writes ops_many itself: ops_as_chunk does it, behind what is held" % function
    m = HOLDS.search(text)
    if m and not ROUTINE.search(text):
        yield text.count("\n", 0, m.start()) + 1, "an engine with ops_many and without an ops_as_chunk that calls ops_settle first"


planted("settings", "gpu/new/rec.s", ["ops_many: .skip 4\n", "f:\n    STRG    w9, ops_many\n", "f:\n    mov dword [rel ops_many],0\n",
        "ops_as_chunk:\n    STRG w9, ops_many\nops_many: .skip 4\n"], "ops_as_chunk:\n    str w0, [sp]\n    bl ops_settle\n    STRG w9, ops_many\nops_many: .skip 4\nf:\n    cmp dword [rel ops_many],0\n")
base.IN_THE_TREE.append(("settings", "gpu/bm/runtime/ops/prog.asm", "    xor eax,eax                         ; (the head's one row; what the last layer still holds goes out before)\n    call ops_as_chunk\n",
                         "    mov dword [rel ops_many],0\n"))
