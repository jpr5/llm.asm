#!/usr/bin/env python3
"""code_room.py DIR -- room behind the kernels of upstream's Qwen3.5 engine.
DIR: 00-engine in a staging tree (bm.sh, build.sh), of which two files are
rewritten in place.

A launch says how much of its kernel the GPU fetches ahead, and that goes past
the end of the last kernels.  Where nothing is mapped there, the GPU stops
(Xid 31).  This engine asks for up to 12 KiB and leaves 4 KiB; now it leaves
the 16 KiB and a page of the op runtime (encoders/qmd3.asm, CODE_ROOM).  Its
dense engine has 16 KiB.  Exit status 1 if a file has not the one place."""
import os
import sys

ROOM = 16384 + 4096
PLACES = (("kernels/sm86/qwen35-moe/host_device.asm", "    sub edi,sass_begin\n    add edi,4096\n", "    sub edi,sass_begin\n    add edi,%d\n"),
          ("baremetal/m5/m5_device.asm", "    lea rdi,[r14+4096]\n", "    lea rdi,[r14+%d]\n"))


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: code_room.py DIR")
    for name, old, new in PLACES:
        path = os.path.join(sys.argv[1], *name.split("/"))
        with open(path) as f:
            s = f.read()
        if s.count(old) != 1:
            sys.exit("code_room: %s: %d places, not one" % (name, s.count(old)))
        with open(path, "w") as f:
            f.write(s.replace(old, new % ROOM))


if __name__ == "__main__":
    main()
