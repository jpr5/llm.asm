#!/usr/bin/env python3
"""test_ways.py -- ways.py counts a run for the kernel that it ran in, and for no other one, and says what nobody has reached"""
import os
import sys
import tempfile

import cover
import ways

bad = 0


def check(name, ok):
    global bad
    print("%s  %s" % ("ok  " if ok else "FAIL", name))
    bad += not ok


def code(*ops):
    """a kernel of these instructions: what each does, and its schedule, which doesn't count"""
    return b"".join((op | i << 32 | (i + salt) << 105).to_bytes(16, "little") for i, (op, salt) in enumerate(ops))


one, two = code((0x210, 1), (0x981, 1), (0x223, 1), (0x94d, 1)), code((0x210, 1), (0x981, 1), (0x221, 1), (0x94d, 1))
with tempfile.TemporaryDirectory() as d:
    os.environ["KERNEL_COVER"] = d
    c = cover.on(one + two)
    c.ran.update((0, 16, 32))
    c.said(0)
    c.ran.update((64, 96))
    c.said(64)
    c.said(64)
    got = ways.reached(d)
del os.environ["KERNEL_COVER"]
check("nothing is written if nobody asks", cover.on(one) is None)
check("two runs, each once", len(got) == 2)
kernels = [{at: ways.bare(k[at:at + 16]) for at in range(0, 64, 16)} for k in (one, two, code((0x210, 5), (0x981, 6), (0x223, 7), (0x94d, 8)))]
check("each kernel has what its own run has reached", [ways.ran_in(got, k) for k in kernels[:2]] == [{0, 16, 32}, {0, 32}])
check("another schedule is the same kernel", ways.ran_in(got, kernels[2]) == {0, 16, 32})
check("what is left, by first and last", ways.runs({16, 32, 64}, {0, 16, 32, 48, 64}) == [(16, 32), (64, 64)])
nop = (0x918).to_bytes(16, "little")
check("Blackwell's steps are the sm_86 form's, waits aside", [s for _, s in ways.steps(one, 0, range(0, 64, 16))] == [
    s for _, s in ways.steps(one[:16] + nop + one[16:], 0, range(0, 80, 16))])
check("a reason for each of its kernels", ways.reasons("# x\na, b | k, l | 3 | why\n") == {(i, k): (3, "why", 2) for i in "ab" for k in "kl"})
try:
    ways.reasons("a | k | 3 | why\na | k | 4 | why\n")
    check("two reasons for one kernel are refused", False)
except SystemExit as e:
    check("two reasons for one kernel are refused", "ways.txt:2" in str(e))
with open(os.path.join(os.path.dirname(os.path.abspath(ways.__file__)), "ways.txt")) as f:
    check("ways.txt can be read", ways.reasons(f.read()))
print("test_ways: %s" % ("%d FAILED" % bad if bad else "ok"))
sys.exit(bad > 0)
