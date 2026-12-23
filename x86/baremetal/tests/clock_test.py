#!/usr/bin/env python3
"""clock_test.py --bin clock_drv [--run "qemu-x86_64"] -- which figure for the
TSC's frequency the platform uses (platform/clock_pick.asm), on the figures
real machines and an emulator printed, no hardware."""
import argparse
import shlex
import struct
import subprocess
import sys

SRC = ["none", "cpuid", "hv", "hpet", "pmtimer", "pit", "stall"]
CASES = [       # name, figures in kHz, the source used, the claim passed over
    ("Google c3-standard-4: leaf 0x15 is not the TSC's rate", {"cpuid": 1900000, "pmtimer": 2699993, "pit": 2700056, "stall": 2700462}, "pmtimer", "cpuid"),
    ("the same without trace=1", {"cpuid": 1900000, "pmtimer": 2699993, "stall": 2700462}, "pmtimer", "cpuid"),
    ("Google n2-standard-2: no claim", {"pmtimer": 2800035, "stall": 2800300}, "pmtimer", None),
    ("AWS c7i: hv, and it holds", {"hv": 2400000, "hpet": 2399992, "pmtimer": 2400094, "pit": 2399997, "stall": 2400121}, "hv", None),
    ("Azure D2ls_v7", {"hv": 2600000, "pmtimer": 2600034, "stall": 2600204}, "hv", None),
    ("an emulator, one reference held up", {"cpuid": 2100000, "hpet": 4382906, "stall": 2100470}, "cpuid", None),
    ("an emulator, Stall() held up", {"cpuid": 2100000, "hpet": 2101046, "stall": 3050470}, "cpuid", None),
    ("a claim and no reference", {"cpuid": 1900000, "stall": 2700462}, "cpuid", None),
    ("a claim and no Stall() figure", {"hv": 1900000, "hpet": 2700000}, "hv", None),
    ("a wrong hv figure", {"hv": 1000000, "hpet": 2700000, "stall": 2700100}, "hpet", "hv"),
    ("a wrong cpuid figure, too high", {"cpuid": 3800000, "pit": 2700000, "stall": 2699000}, "pit", "cpuid"),
    ("1.5 % off holds", {"cpuid": 2740000, "hpet": 2700000, "stall": 2700100}, "cpuid", None),
    ("1.6 % off does not", {"cpuid": 2743000, "hpet": 2700000, "stall": 2700100}, "hpet", "cpuid"),
    ("only Stall()", {"stall": 2100000}, "stall", None),
    ("nothing", {}, "none", None),
]
ap = argparse.ArgumentParser()
ap.add_argument("--bin", required=True)
ap.add_argument("--run", default="")
a = ap.parse_args()
data = b"".join(struct.pack("<7Q", *[c[1].get(s, 0) for s in SRC]) for c in CASES)
out = subprocess.run(shlex.split(a.run) + [a.bin], input=data, stdout=subprocess.PIPE, check=True).stdout
if len(out) != 8 * len(CASES):
    sys.exit("clock_test: %d bytes for %d cases" % (len(out), len(CASES)))
bad = 0
for i, (name, _, want, over) in enumerate(CASES):
    got, passed = struct.unpack_from("<2I", out, 8 * i)
    ok = (SRC[got], passed) == (want, SRC.index(over) if over else 0)
    bad += not ok
    print("%s %s: %s%s" % ("ok  " if ok else "FAIL", name, SRC[got], ", not %s" % SRC[passed] if passed else ""))
print("%d cases, %d failed" % (len(CASES), bad))
sys.exit(1 if bad else 0)
