#!/usr/bin/env python3
"""longer.py N FILE.gguf ... -- the test files say N positions (their own context_length, where it's less): the generators write 512 or
so, and no engine gives a file more than it says."""
import re
import struct
import sys


def longer(path, n):
    with open(path, "r+b") as f:
        head = f.read(1 << 20)
        for m in re.finditer(rb"[a-z0-9_-]+\.context_length\x04\x00\x00\x00", head):    # (a u32; not rope.scaling's original one)
            if struct.unpack_from("<I", head, m.end())[0] < n:
                f.seek(m.end())
                f.write(struct.pack("<I", n))


if __name__ == "__main__":
    for p in sys.argv[2:]:
        longer(p, int(sys.argv[1]))
