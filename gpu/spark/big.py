#!/usr/bin/env python3
"""big.py -- can a DGX Spark's GPU read all of a large buffer?

    python3 gpu/spark/big.py

No model file is needed.  It asks for a buffer of 5 GiB and one of 13 GiB exactly
as the engine asks for a model's weights, writes a number every 64 KiB, has the GPU
copy all of both, and checks every number.  Since December 28, 2026 such a buffer is
several of the driver's, of 2 GiB at most, at addresses without a gap (nvrm.s, "Large
buffers").  Before that it was one, and a Spark stopped with Xid 31 in the first model
that needed more than 4 GiB.

--old: one buffer of 5 GiB, as it was before.  This is expected to end with an Xid,
so the job never does it by itself.

It also says whether the GPU's memory accesses go through an IOMMU, if the system
shows that without root: the explanation in nvrm.s needs one that translates.

It needs no root, installs nothing, changes no setting and uses no network.  It takes
18 GiB of memory and does not start with less than 28 free, and is over within 2
minutes.  Nothing is tried again.  The log goes to ~/tie-spark/logs; the summary holds
nothing private.

Exit status: 0 every number is right, 1 not, 2 this can't run here.
"""
import os
import sys

import ask
import job
import look
from look import say

LIMIT = 100                     # seconds for the program (it ends itself after 90)
SIZES, OLD = (5 << 10, 13 << 10), (5 << 10,)            # MiB


def iommu():
    """How the system maps the GPU's memory accesses -> the kernel's word for it, or None"""
    for d in look.find("/sys/bus/pci/devices/*"):
        if (look.read(d + "/vendor") or "").strip() == "0x10de" and (look.read(d + "/class") or "").startswith("0x03"):
            return (look.read(d + "/iommu_group/type") or "").strip() or None
    return None


def play(folder, a):
    sizes = OLD if a.old else SIZES
    need, free = sum(sizes) / 1024 + 10, ask.available()
    say("memory", "%.0f GiB available; this takes %d and wants %.0f free" % (free, sum(sizes) // 1024, need))
    if free < need:
        return 3
    kind = iommu()
    say("iommu", "%s" % {None: "not shown", "identity": "identity: addresses go through as they are"}.get(kind, "%s: it translates the GPU's addresses" % kind))
    program = job.built("big", folder)
    if not program:
        return 1
    say("the way", "one request for each buffer, as before December 28: an Xid is expected" if a.old else "in pieces of 2 GiB at most, as the engine's")
    lines = []
    status = job.attempt([program, str(LIMIT - 10), str(int(a.old)), *map(str, sizes)], LIMIT, lines)
    if status == 0:
        for l in lines:
            if l.startswith(("a buffer", "  read")):
                say(l)
        if sum(l.startswith("  read by the GPU: ") for l in lines) != len(sizes):
            say("the program ended well without a word on each buffer")
            return 1
    return status


def options(ap):
    ap.add_argument("--old", action="store_true", help="a buffer of 5 GiB in one piece: expected to end with an Xid")


JOB = ("TIE on a DGX Spark: large buffers, read whole by the GPU", "big",
       "Has a DGX Spark's GPU read buffers of 5 and 13 GiB, and checks what it read.", play,
       {0: "RIGHT: the GPU reads all of a large buffer", 2: "WRONG NUMBERS: the GPU read other places than it was told", 3: "NOT RUN: too little free memory"},
       None, options)

if __name__ == "__main__":
    sys.exit(job.main(*JOB))
