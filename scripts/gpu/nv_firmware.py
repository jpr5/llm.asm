#!/usr/bin/env python3
"""nv_firmware.py BAREMETAL_DIR [GSP_BIN]: the release of gpu/firmware.pins for Ampere's and Ada's no-OS driver

Edits a build tree's copy of 00-engine/baremetal, never the files in 00-engine.  Upstream's driver has its firmware's name and the
number of its pages written into it.  NVIDIA's open kernel module says what else changes with a release: from 610.43.02 to 610.57.04
nothing that the driver uses (the messages, their layouts, the heap, the booter).  With GSP_BIN, that file has to be this one."""
import os
import struct
import sys

from bmb_gb20x import RELEASES, edit

NOW = RELEASES["610"]
PAGES = NOW["fwimage"] // 4096


def apply(tree):
    name = NOW["name"]
    assert len(name) == 9 and PAGES * 4096 == NOW["fwimage"] and (PAGES + 511) // 512 == 41, "another shape: radix3.asm and its 43 pages of tables"
    d = os.path.join(tree, "drivers", "nvidia_ga10x")
    edit(os.path.join(d, "radix3.asm"), [("    mov rax,'610.43.0'\n", "    mov rax,'%s'\n" % name[:8]), ("    cmp word [r12+rbx+8],'2'\n", "    cmp word [r12+rbx+8],'%s'\n" % name[8])])
    edit(os.path.join(d, "ga10x_m1.inc"), [("ebx,20563\n", "ebx,%d\n" % PAGES, 2), ("    mov r8d,20563\n", "    mov r8d,%d\n" % PAGES)])
    edit(os.path.join(tree, "state.inc"), [("fw_frames: resq 20563\n", "fw_frames: resq %d\n" % PAGES)])


def look(path):
    with open(path, "rb") as f:
        b = f.read()
    at, n, names = struct.unpack_from("<Q", b, 40)[0], struct.unpack_from("<H", b, 60)[0], struct.unpack_from("<H", b, 62)[0]
    s = [struct.unpack_from("<IIQQQQ", b, at + 64 * i) for i in range(n)]
    got = {b[s[names][4] + x[0]:].split(b"\0")[0]: b[x[4]:x[4] + x[5]] for x in s}
    if len(b) != NOW["gsp"][0] or len(got[b".fwimage"]) != NOW["fwimage"] or got[b".fwversion"] != NOW["name"].encode() + b"\0":
        sys.exit("nv_firmware.py: %s is not the firmware of %s: %d bytes, .fwimage %d, %r" % (path, NOW["name"], len(b), len(got[b".fwimage"]), got[b".fwversion"]))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    apply(sys.argv[1])
    if len(sys.argv) == 3:
        look(sys.argv[2])
