#!/usr/bin/env python3
"""case_test.py G11RUN -- case files whose numbers don't fit them: the runner (g11run linked with fakeamd.o or nullamd.o) and
the scripts' reader (casefile.py) refuse each, and take the good ones around it."""
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import casefile  # noqa: E402
import kcase  # noqa: E402

NO = "a case file this runner cannot read"
RUN = os.path.abspath(sys.argv[1])
code, _, syms = kcase.image()
kd = min(syms, key=syms.get)
c = kcase.Case("t", kd, (1, 1, 1), 32)
c.buf("in", np.arange(16, dtype=np.uint32)).buf("out", nbytes=64, expect=np.zeros(16, np.uint32)).arg("buf", "in").arg("buf", "out").arg("u32", 7)
good = c.serialize()
LAUNCH = 32                                             # (the head's 24 bytes, the name, up to a multiple of 8)
KARG, RELOC = LAUNCH + 32, LAUNCH + 32 + 24             # 20 bytes of arguments; two relocations
BUF = RELOC + 16


def put(fmt, *at):
    b = bytearray(good)
    for place, v in at:
        struct.pack_into("<" + fmt, b, place, v)
    return bytes(b)


assert struct.unpack_from("<II", good, LAUNCH + 24) == (20, 2) and struct.unpack_from("<IIQ", good, BUF) == (1, 0, 64)
full = kcase.Case("t", kd, (1, 1, 1), 32).buf("b", nbytes=64)
for _ in range(96):
    full.arg("buf", "b")
over = kcase.Case("t", kd, (1, 1, 1), 32).buf("b", nbytes=64)
for _ in range(97):
    over.arg("buf", "b")
many = kcase.Case("t", kd, (1, 1, 1), 32)
for i in range(33):
    many.buf("b%d" % i, nbytes=64)
last = kcase.Case("t", kd, (1, 1, 1), 32).buf("in", np.arange(16, dtype=np.uint32)).serialize()
none = struct.pack("<8sIIII", b"G11CASE2", 0, 0, 0, 0)
BEFORE = {"none of the numbers, behind a file of no launches": none}
# (what, the file, whether the reader of the scripts has to refuse it, too)
BAD = [("no G11CASE2", b"X" + good[1:], True), ("23 bytes", good[:23], True), ("empty", b"", True),
       ("a name past the end", put("I", (16, 0xFFFFFFFF)), True), ("a launch more", put("I", (8, 2)), True), ("4 billion launches", put("I", (8, 0xFFFFFFFF)), True),
       ("a buffer more", put("I", (12, 3)), True), ("33 buffers", put("I", (12, 33)), True), ("no buffers, and relocations to them", put("I", (12, 0)), True),
       ("a descriptor past the image", put("I", (LAUNCH, (len(code) + 4095) & -4096)), False), ("a descriptor far out", put("I", (LAUNCH, 0xFFFFFFC0)), False),
       ("a descriptor at an odd place", put("I", (LAUNCH, syms[kd] + 4)), False),
       ("arguments past the end", put("I", (LAUNCH + 24, 0xFFFFFFF0)), True), ("arguments past a slot", over.serialize(), False),
       ("4 billion relocations", put("I", (LAUNCH + 28, 0xFFFFFFFF)), True), ("a relocation past the arguments", put("I", (RELOC, 16)), True),
       ("a relocation far out", put("I", (RELOC, 0xFFFFFFF8)), True), ("a relocation to a buffer that isn't there", put("I", (RELOC + 4, 2)), True),
       ("... to one far out", put("I", (RELOC + 4, 0x7FFFFFF)), True),
       ("a buffer's bytes past the end", put("Q", (BUF + 8, 1 << 20)), True), ("... past 2^64", put("Q", (BUF + 8, (1 << 64) - 8)), True), ("... at 2^64", put("Q", (BUF + 8, (1 << 64) - 1)), True),
       ("none of the numbers, behind a file of no launches", none[:8], True), ("the last buffer's bytes cut", last[:-8], True),
       ("4 billion relocations of zeros", put("I", (LAUNCH + 28, 0xFFFFFFFF))[:RELOC] + b"\0" * 4096, True),
       ("33 buffers, all there", many.serialize(), False), ("the last bytes gone", good[:-1], True)]
BAD += [("only its first %d bytes" % n, good[:n], True) for n in range(8, len(good), 8)]
wrong = []
for what, b, scripts in [("good", good, None), ("arguments that fill a slot", full.serialize(), None)] + BAD:
    try:
        casefile.read(b)
        read = True
    except (ValueError, struct.error):
        read = False
    if read is (scripts is True):
        wrong.append("%s: casefile.py %s it" % (what, "takes" if read else "refuses"))
with tempfile.TemporaryDirectory() as d:
    names = []
    # (the good one before each: the runner reads them all to one place, and what a short file lacks is there from it)
    for i, b in enumerate([good, full.serialize()] + [x for what, b, _ in BAD for x in (BEFORE.get(what, good), b)] + [good]):
        names.append("%03d.case" % i)
        with open(os.path.join(d, names[-1]), "wb") as f:
            f.write(b)
    names.append("n" * 20000000)                         # (more than all of the runner's own memory)
    with open(os.path.join(d, "image.bin"), "wb") as f:
        f.write(code)
    with open(os.path.join(d, "cases.txt"), "w") as f:
        f.write("\n".join(names) + "\n")
    r = subprocess.run([RUN, d, "0", "dump"], cwd=d, capture_output=True, text=True, errors="replace", timeout=300)
    said = dict((x.rsplit(" ", 1)[-1], x) for x in r.stdout.split("\n") if NO in x)
    for i, (what, _, _) in enumerate(BAD):
        if names[2 * i + 3] not in said:
            wrong.append("%s: the runner took it" % what)
    for n in names[:-1:2] + names[1:2]:
        if n in said:
            wrong.append("a good file refused: " + said[n])
    if r.returncode < 0 or "g11run: " not in r.stdout:
        wrong.append("the runner ended with status %d" % r.returncode)
    if "cannot read " + names[-1] not in r.stdout:
        wrong.append("a name of 20 million letters wasn't refused")
for x in wrong:
    print("FAIL " + x)
print("case_test: %d files, %s" % (2 * len(BAD) + 3, "%d wrong" % len(wrong) if wrong else "ok"))
sys.exit(bool(wrong))
