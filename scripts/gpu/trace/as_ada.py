#!/usr/bin/env python3
"""as_ada.py PROGRAM OUT -- a copy of an engine linked by link.sh whose pack takes the GPU for an Ada one (L4,
L40S), not a GA10x (A10G): the pack's kh_isa word (kernels/sm86/kq128_args.inc) set to 2."""
import os
import struct
import subprocess
import sys


def as_ada(prog, out):
    r = subprocess.run(["nm", prog], capture_output=True, text=True, check=True).stdout
    va = dict((n, int(a, 16)) for a, _, n in (x.split() for x in r.splitlines() if len(x.split()) == 3))["kh_isa"]
    b = bytearray(open(prog, "rb").read())
    off, n = struct.unpack_from("<Q", b, 32)[0], struct.unpack_from("<H", b, 56)[0]
    for i in range(n):
        t, _, o, v, _, fs = struct.unpack_from("<IIQQQQ", b, off + 56 * i)
        if t == 1 and v <= va < v + fs:
            struct.pack_into("<I", b, o + va - v, 2)
    with open(out + ".new", "wb") as f:
        f.write(b)
    os.chmod(out + ".new", 0o755)
    os.replace(out + ".new", out)


if __name__ == "__main__":
    as_ada(*sys.argv[1:3])
