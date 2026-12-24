#!/usr/bin/env python3
"""bmb_gb20x.py DRIVER_DIR [--sim-96g]: upstream's no-OS Blackwell driver for cards of more than 47 GB

Edits a build tree's copy of 00-engine/baremetal/drivers/nvidia_gb20x, never the
files in 00-engine. The driver keeps its page tables in a window of GPU memory:
the arena's, then one 4 KB table for every 512 MB of memory it maps for the
engine. Upstream's bound for the window is what the largest arena needs, 133
pages, which leaves room for about 47 GB beside the usual arena: enough for the
32 GB of an RTX 5090, not for the 96 GB of an RTX PRO 6000, where the engine's
start then fails ("why 5"). The bound is the end of the space instead, the
context buffers behind the window (1 MiB, 256 pages). No address changes.

  --sim-96g  the simulated card has an RTX PRO 6000's memory regions, for the
             test (scripts/gpu/test_gb20x.sh)
"""
import os
import sys

TWIN = "%define M2_TWIN (A_PT + (M2_MAX >> 21) * 0x1000) ; largest table window: 127 page tables\n"
WIDE = "%define M2_TWIN (A_CTX - F_PT)            ; the table window's bound: the context buffers\n"
# the regions as GSP-RM gave them on an RTX PRO 6000 Blackwell Server Edition
SIM = (("    dq 0x0,0x7bfffffff,0x0 ", "    dq 0x0,0x17d393ffff,0x0 "),
       ("    dq 0x7c0000000,0x7ffffffff,0x0 ", "    dq 0x17d6780000,0x17e5efffff,0x0 "),
       ("    dq 0x800000000 ", "    dq 0x17e5f00000 "))


def edit(path, pairs):
    with open(path) as f:
        text = f.read()
    for old, new in pairs:
        if text.count(old) != 1:
            sys.exit("bmb_gb20x.py: upstream's %s changed, %d places like:\n%s" % (os.path.basename(path), text.count(old), old))
        text = text.replace(old, new)
    with open(path, "w") as f:
        f.write(text)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--sim-96g"]):
        sys.exit(__doc__)
    edit(os.path.join(sys.argv[1], "bmb_m2.inc"), [(TWIN, WIDE)])
    if sys.argv[2:]:
        edit(os.path.join(sys.argv[1], "bmb_sim_data.inc"), SIM)
