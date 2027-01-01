#!/usr/bin/env python3
"""plant.py kernel TIEOPS OUT KERNEL OLD NEW ..   TIEOPS with a kernel that is wrong: OLD, a float (or its bits, 0x..) among the immediate
                                                  operands of its instructions (their second word), becomes NEW; more pairs may follow
   plant.py constant ENGINE OUT OBJECT NAME NEW  a CPU engine (stripped) with another float at NAME, a constant of OBJECT, one of the
                                                  objects that it was linked from
   plant.py list TIEOPS KERNEL ..                a kernel's operands that look like floats
For tests that have to find it (scripts/gpu/test_fast_planted.sh)."""
import collections
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts", "gpu"))
import cut  # noqa: E402


def bits(x):
    return struct.pack("<I", int(x, 16)) if x.startswith("0x") else struct.pack("<f", float(x))


def span(e, kernel):
    """where a kernel's code lies in the file: up to the next function (labels inside have a dot)"""
    at = {n: (v, s) for n, v, s, _, _ in e.syms if n and "." not in n}
    v, s = at.get(kernel) or at["q35_" + kernel]
    end = min((x for x, t in at.values() if t == s and x > v), default=v + 65536)
    sec = e.secs[s]
    return tuple(sec[4] + x - sec[3] for x in (v, end))


def write(out, b):
    with open(out, "wb") as f:
        f.write(b)
    os.chmod(out, 0o755)


def main():
    what, path, *rest = sys.argv[1:]
    e = cut.Elf(path) if what != "constant" else None
    with open(path, "rb") as f:
        b = bytearray(f.read())
    if what == "list":
        for k in rest:
            a, z = span(e, k)
            n = collections.Counter(struct.unpack_from("<I", b, i + 4)[0] for i in range(a, z, 16))
            print(k, " ".join("%s=0x%08x*%d" % ("%g" % struct.unpack("<f", struct.pack("<I", x))[0], x, c) for x, c in sorted(n.items()) if 0x38 <= x >> 24 & 0x7f <= 0x4c))
    elif what == "kernel":
        out, kernel, *pairs = rest
        for old, new in zip(pairs[::2], pairs[1::2]):
            hit = [i for i in range(*span(e, kernel), 16) if b[i + 4:i + 8] == bits(old)]
            if not hit:
                sys.exit("plant: %s has no operand %s" % (kernel, old))
            for i in hit:
                b[i + 4:i + 8] = bits(new)
        write(out, b)
    else:
        out, obj, name, new = rest
        o = cut.Elf(obj)
        v, s = next((v, s) for n, v, s, _, _ in o.syms if n == name)
        data = o.bytes(s)
        near = max(0, v - 32)
        text = data[near:v + 36]
        i = b.find(text)
        if i < 0 or b.find(text, i + 1) >= 0:
            sys.exit("plant: %s and what stands around it isn't in %s once" % (name, path))
        b[i + v - near:i + v - near + 4] = bits(new)
        write(out, b)


if __name__ == "__main__":
    main()
