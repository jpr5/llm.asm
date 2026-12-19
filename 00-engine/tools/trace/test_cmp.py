#!/usr/bin/env python3
"""cmp.py's own check, on a recorded trace: the trace against a copy of itself
gives no differences, and the copy with one launch's buffer pointer swapped
for another buffer both traces use gives exactly one.

usage: test_cmp.py BIN TRACE
"""
import os
import struct
import subprocess
import sys
import tempfile

import cmp


def launches(trace):
    """Each launch's parameter dwords' file offset, first submit left out (as
    cmp.py does without --all)."""
    b = open(trace, "rb").read()
    p, subs = 0, []
    while p < len(b):
        t = chr(b[p])
        if t in "ADSWH":
            x = struct.unpack_from("<Q", b, p + 8)[0]
            p += 32
            if t == "S":
                subs.append([])
                p += 4 * x
        elif t == "L":
            subs[-1].append(p + 272 + 0x160)
            p += 1040
        else:
            sys.exit("test_cmp.py: bad record %r at %d" % (t, p))
    return b, [o for s in subs[1:] for o in s]


def run(*args):
    r = subprocess.run([sys.executable, "-B", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmp.py")] + list(args),
                       capture_output=True, text=True)
    return r.returncode, r.stdout


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__.split("\n\n")[1])
    binary, trace = sys.argv[1:]
    _, alloc_of, _, weights, _, _ = cmp.load(binary, trace, False)
    b, offs = launches(trace)

    # The pointers (non-weight buffers) each launch passes, at even dwords.
    def ptrs(o):
        out = []
        for i in range(0, 64, 2):
            v = struct.unpack_from("<Q", b, o + 4 * i)[0]
            a = alloc_of(v) if v > 0x100000 else None
            if a is not None and a != weights:
                out.append((i, v))
        return out

    # A launch in the second half whose pointer at some slot can be swapped
    # for another pointer already passed by an earlier launch.
    seen, target = set(), None
    for li, o in enumerate(offs):
        ps = ptrs(o)
        if li >= len(offs) // 2:
            for i, v in ps:
                if v in seen:
                    other = sorted(w for w in seen if w != v and w not in {x for _, x in ps})
                    if other:
                        target = (li, o, i, v, other[0])
                        break
        if target:
            break
        seen.update(v for _, v in ps)
    if not target:
        sys.exit("test_cmp.py: no launch with a pointer to swap in %s" % trace)
    li, o, i, v, w = target

    with tempfile.TemporaryDirectory() as d:
        same = os.path.join(d, "same.bin")
        swapped = os.path.join(d, "swapped.bin")
        open(same, "wb").write(b)
        open(swapped, "wb").write(b[:o + 4 * i] + struct.pack("<Q", w) + b[o + 4 * i + 8:])
        rc0, out0 = run(binary, trace, binary, same)
        rc1, out1 = run(binary, trace, binary, swapped)
    ok = rc0 == 0 and "launch differences: 0" in out0 and rc1 == 1 and "launch differences: 1" in out1
    print("test_cmp: copy: %s; launch %d p@%x %x -> %x: %s"
          % (out0.strip().splitlines()[-1], li, i * 4, v, w, out1.strip().splitlines()[-1]))
    if not ok:
        print(out0 + out1)
        sys.exit("test_cmp: FAIL")
    print("test_cmp: pass")


if __name__ == "__main__":
    main()
