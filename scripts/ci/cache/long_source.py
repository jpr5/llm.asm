#!/usr/bin/env python3
"""long_source.py > FILE.i -- a long source as nasm -E gives it, for test_nasm_cache.sh: data with made-up sums of constants,
those that scripts/ci/cache/nasm works out itself and those that it has to leave to nasm, with x86 code and jumps between them"""
import random

r = random.Random(1)
print("bits 64\nsection .rodata\n%line 1+1 some.inc\nlab:")
OPS = ["(({a}) & {b}) << {s}", "({a} | (({b}) & 15) << {s})", "({a} ^ {b}) + {s}", "({a} * {b}) - {s}", "~{a} & {b}", "{a} / {s} + {b}",
       "-{a} + {b}", "-{a} / {s}", "({a} - {b}) / {s}", "({a} < {b}) + {s}", "(({a}) & {b} && ({a}) < {s})", "{a} % {s}", "'ab' + {s}", "$ - $$ + {s}", "lab + {s}",
       "{a} >> {s}, {b}, ({a} | {b})", "0b101 + {s}", "0{s}h", "1_000 + {s}", "{a}, {b}", "{a} >> 70", "({a} << 60) + {b}", "(({a} << 45) * {b}) / {s}", "(({a} * {b} * {b}) >> {s}) + {s}", "({a}) << (({s}))", "{a} << {s} + 40"]
n = i = 0
while n < 1 << 20:
    i += 1
    o = r.choice(OPS)
    word = "dq" if "lab" in o or "$" in o or "60" in o or "-" in o or "~" in o or "*" in o or "<<" in o else r.choice(("dq", "dq", "dd"))
    line = "%s %s" % (word, o.format(a=hex(r.randrange(1 << 24)), b=hex(r.randrange(1, 1 << 24)), s=r.randrange(1, 30)))
    line = (" times 2 " if r.random() < .3 else " ") + line + " " * 60
    if r.random() < .01:
        line = "l%d:\nsection .text\n jmp m%d\n jz m%d\n times %d nop\nm%d:\nsection .rodata\n" % (i, i, i, r.randrange(200), i) + line
    print(line)
    n += len(line) + 1
