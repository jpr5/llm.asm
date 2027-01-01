"""The kind two-places-one-number in the images without an operating system: their code is there twice, once for each CPU (x86/baremetal/platform/tcp.asm,
aarch64/baremetal/platform/tcp.s), with every limit, size and time in both.  One that differs, or that only one of the two has, is a request that
one image takes and the other one refuses, unless image_numbers.txt says why it isn't.  What a request may ask for is held against the server's
numbers besides, by asking (server/limits_asm_test.go)."""
import re

import base
from base import TREE, planted, rule
from limits import value

SAYS = re.compile(r"(?:^|_)(?:MAX|MOST|LEAST|MIN|CAP|ROOM|KEPT|SIZE|SPARE|BURST|EVERY|WAIT|WAITERS|TRIES|ROUNDS|TIMEOUT|LIMIT|WINDOWS|NS|MS|S)(?:_|$)")
SET = re.compile(r"^[ \t]*(?:%define[ \t]+|\.equ[ \t]+|\.set[ \t]+)(\w+)[ \t,]+([^;/\n]+)", re.M)


def numbers(text):
    """{a name that says that it is a limit: the values that it has}"""
    out = {}
    for name, what in SET.findall(text):
        if SAYS.search(name) and value(what.strip()):
            out.setdefault(name, set()).add(value(what.strip()))
    return out


@rule("two-places-one-number", "why does the image for one CPU have another number here than the one for the other?", r"^x86/baremetal/platform/\w+\.(asm|inc)$", exact=True)
def image_numbers(path, text):
    twin = re.sub(r"^x86/", "aarch64/", path)
    there = TREE.get(re.sub(r"\.asm$", ".s", twin))
    if there is None:
        if any(p.startswith("aarch64/baremetal/platform/") for p in TREE):      # (a device that one kind of machine alone has)
            return
        there = ""                      # (the planted ones below, which stand alone)
    a, b = numbers(text), numbers(there)
    for name in sorted(a.keys() | b.keys()):
        if a.get(name) != b.get(name):
            at = re.search(r"\b%s\b" % name, text)
            yield text.count("\n", 0, at.start()) + 1 if at else 1, name


planted("image-numbers", "x86/baremetal/platform/tcp.asm", ["%define HDR_MAX 16384\n", "%define WAIT_NS 5 * 1000000000\n"], "%define J_OUT 40\n%define HDR_MAX SOMETHING\n")
base.IN_THE_TREE += [("image-numbers", "x86/baremetal/platform/http.asm", "%define HDR_MAX         16384\n", "%define HDR_MAX 32768\n"),
                     ("image-numbers", "x86/baremetal/platform/vec.asm", None, "%define VIN_MAX 4096\n")]
