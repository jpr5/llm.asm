"""a number that a dispatch asks for twice: two branches had both taken it"""
import re

import base
from base import planted, rule


@rule("two-meanings", "a dispatch asks for each number once: a second branch for a number that is taken is never reached", r"\.(asm|inc|s)$")
def number_taken(path, text):
    taken, at = {}, None                                    # register: {number: its first line}; the cmp before
    for number, line in enumerate(text.split("\n"), 1):
        code = re.split(r";|//", line)[0].strip()
        if not code:
            continue
        m = re.match(r"cmp\s+(\w+|\[[^\]]*\]|(?:byte|word|dword|qword)\s*\[[^\]]*\])\s*,\s*#?('?\w+'?)$", code)
        if m and re.match(r"'|\d|[A-Z]", m.group(2)):
            try:
                at = (m.group(1), int(m.group(2), 0), number, line.strip())
            except ValueError:
                at = (m.group(1), m.group(2), number, line.strip())
            continue
        if at and re.match(r"(je|jz|b\.eq|beq)\s", code):
            seen = taken.setdefault(at[0], {})
            if at[1] in seen:
                yield at[2], at[3]
            seen[at[1]] = at[2]
        elif not re.match(r"(j[a-z]+|b\.\w+|b(ne|hs|lo|hi|ls))\s", code) or re.match(r"jmp\s", code):
            taken = {}
        at = None


planted("number-taken", "gpu/x.s", ["        cmp     w0, #42\n        b.eq    1f\n        cmp     w0, #0x2a              // the other one's\n        b.eq    2f\n",
        "    cmp al, 7\n    je .a\n    cmp al, 9\n    ja .b\n    cmp al, 7\n    je .c\n"],
        "        cmp     w0, #1\n        b.eq    1f\n        cmp     w1, #1\n        b.eq    2f\n        ldrb    w0, [x1]\n        cmp     w0, #1\n        b.eq    3f\n")
base.IN_THE_TREE.append(("number-taken", "gpu/metal/prog.s", "        cmp     w0, #0x28\n        b.eq    .Lserves\n", "        cmp     w0, #0x27\n        b.eq    .Lwts\n"))
