#!/usr/bin/env python3
"""cmp_test.py: cmp.py sees one changed argument between two traces, however small, and a pointer to another place.  Made-up traces: no engine, no GPU."""
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE, ONE, TWO, SIZE = 0x4000000000, 0x4000200000, 0x4000400000, 0x10000


def trace(path, launches):
    """launches: each one's arguments, {dword: value}; "at": where in the code its kernel is"""
    def record(kind, *n):
        return kind.encode().ljust(8, b"\0") + struct.pack("<3Q", *(list(n) + [0] * (3 - len(n))))
    out = [record("A", a, SIZE) for a in (CODE, ONE, TWO)] + [record("D", CODE, 256), record("S", 0), record("S", 0)]
    for args in launches:
        d, c = [0] * 64, [0] * 192
        d[48], d[49] = CODE + args.get("at", 0) & 0xffffffff, CODE >> 32
        for i, v in args.items():
            if i != "at":
                c[0x160 // 4 + i] = v
        out.append(b"L".ljust(16, b"\0") + struct.pack("<64I", *d) + struct.pack("<192I", *c))
    with open(path, "wb") as f:
        f.write(b"".join(out))


def main():
    def at(a):
        return {0: a & 0xffffffff, 1: a >> 32}
    usual = [{**at(ONE), 10: 5, 11: 0x01000007, "at": 0x80 * (i == 0)} for i in range(3)]       # (the first is another kernel's)
    # what the second trace has | what cmp.py says of it, by its options: 0 the same, 1 not
    cases = (("the same launches", usual, {"": 0, "--same": 0, "--alike": 0}),
             ("an argument that is 0 in the last launch alone", usual[:2] + [{**usual[2], 10: 0}], {"": 1, "--same": 1, "--alike": 1}),
             ("an argument that no launch of the kernel writes any more", usual[:1] + [{**x, 10: 0} for x in usual[1:]], {"": 0, "--same": 1, "--alike": 1}),
             ("an argument's highest byte", usual[:2] + [{**usual[2], 11: 7}], {"": 1, "--same": 1, "--alike": 1}),
             ("all pointers into another allocation", [{**x, **at(TWO)} for x in usual], {"": 0, "--same": 0, "--alike": 1}),
             ("a launch less", usual[:2], {"": 1, "--same": 1, "--alike": 1}))
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        names, a, b = (os.path.join(d, x) for x in ("names.syms", "a", "b"))
        with open(names, "w") as f:
            f.write("0000000000001000 T sass_begin\n0000000000001000 T k_test\n0000000000001080 T k_other\n0000000000001100 T sass_end\n")
        trace(a, usual)
        for what, launches, wants in cases:
            trace(b, launches)
            for how, want in wants.items():
                r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "cmp.py"), names, a, names, b] + how.split(), capture_output=True, text=True)
                ok = r.returncode == want and "Traceback" not in r.stderr
                bad += not ok
                print("%s %s%s%s" % ("ok  " if ok else "FAIL", what, ", " + how if how else "", "" if ok else ": status %d, %s" % (r.returncode, (r.stdout + r.stderr)[-300:])))
    print("cmp_test: %s" % ("%d WRONG" % bad if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
