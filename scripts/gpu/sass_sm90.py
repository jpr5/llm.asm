#!/usr/bin/env python3
"""sass_sm90.py DENSE_DIR QWEN35_DIR: Blackwell's instruction forms as Hopper (SM90) has them

Edits a build tree's copies of upstream's macro files (kernels/sm86/dense/sass_sm86.inc and
kernels/sm86/qwen35-moe/sass_qwen35_ext.inc), never the files in 00-engine. The build is the
SM120 one (-DSASS_SM120), whose branches, constant loads, VIMNMX and I2IP Hopper shares; what is
left (docs/GPU-OPS.md, "The SM90 build (Hopper)"):

  URZ           uniform register 63, not 255: Hopper has 63 of them
  cache hints   Blackwell's descriptors for the L2 cache (UR4, UR8), .EF, .EL and .LTC256B: plain
                loads and stores instead, which carry no hint. No meaning of a program changes

  ATOMG.E.INC   the uniform register sits elsewhere, as ptxas -arch=sm_90 writes it

and the 256-bit load, which Hopper has not, must be left out by the build (-DNO_D6_L2_PIN). Stops
when upstream's lines are not the ones it knows.
"""
import re
import sys


def edit(text, name, want):
    done = {}

    def sub(what, pattern, by):
        nonlocal text
        text, done[what] = re.subn(pattern, by, text)

    sub("URZ", r"%define S_URZ 0xff\b", "%define S_URZ 0x3f")
    sub("descriptor", r"\((?:8|4) << 32\)", "(S_URZ << 32)")
    sub("policy", r"(S_(?:LDG|STG)_POL 0x[0-9a-f]+), (?:8|4),", r"\1, S_URZ,")
    sub("hint", r"0x000000000c[02]([e0]1[1359bd])[03]0\b", r"0x000000000c1\g<1>00")
    sub("set-up", r"(%macro S_INIT_L2_POLICIES 0\n)(?: +S_UMOV_I .*\n){4}", r"\1")
    sub("atomic", r"dq \(0x80000000000009a8 \|(.*\n +dq \()0x00000000099ef100 \|", r"dq (0x00000000000009a8 |\g<1>0x00000000099ee1c0 |")
    if done != want:
        sys.exit("sass_sm90.py: upstream's %s changed: %s, not %s" % (name, done, want))
    return text


FILES = (("sass_sm86.inc", {"URZ": 1, "descriptor": 7, "policy": 15, "hint": 16, "set-up": 1, "atomic": 1}),
         ("sass_qwen35_ext.inc", {"URZ": 0, "descriptor": 1, "policy": 0, "hint": 1, "set-up": 0, "atomic": 0}))

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    for d, (name, want) in zip(sys.argv[1:], FILES):
        with open("%s/%s" % (d, name)) as f:
            text = edit(f.read(), name, want)
        with open("%s/%s" % (d, name), "w") as f:
            f.write(text)
