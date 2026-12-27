#!/usr/bin/env python3
"""test_memo.py ENGINE TRACE [N] -- replay.py takes an earlier result only for the same launches: a tracing engine (scripts/gpu/
trace/link.sh ops) and its trace.bin (TRACE_DATA=1), changed here byte by byte.  A changed kernel that the trace launches,
its data, a constant, a launch's shape, another order of launches: another key.  A kernel that it doesn't launch, and all of
the memory moved to other addresses: the same one."""
import os
import struct
import sys
import tempfile

import replay

engine, trace = open(sys.argv[1], "rb").read(), open(sys.argv[2], "rb").read()
N = int(sys.argv[3]) if len(sys.argv) > 3 else 2
sys.argv = sys.argv[:1]
bad = 0


def name(e, t):
    with tempfile.TemporaryDirectory() as d:
        for n, b in (("e", e), ("t", t)):
            with open(os.path.join(d, n), "wb") as f:
                f.write(b)
        os.chmod(os.path.join(d, "e"), 0o755)
        what, used = replay.identity(os.path.join(d, "e"), os.path.join(d, "t"), N, None)
        return repr(what) if what else None, used


def check(what, e, t, same):
    global bad
    k, _ = name(e, t)
    ok = k is not None and (k == key) == same
    bad += not ok
    print("%s %s: %s" % ("ok  " if ok else "FAIL", what, "no key" if k is None else "the same key" if k == key else "another key"))


def flip(b, at, by=1):
    return b[:at] + bytes([b[at] ^ by]) + b[at + 1:]


def recs(t):
    p = 0
    while p < len(t):
        k = chr(t[p])
        x, y, z = struct.unpack_from("<QQQ", t, p + 8)
        n = 16 + 1024 if k == "L" else 32 + ((y + 7) & ~7 if k in "DH" else 4 * x if k == "S" else 0)
        yield p, k, x, y, z, n
        p += n


key, used = name(engine, trace)
assert key, used
print("%d kernels in use" % len(used))
check("nothing changed", engine, trace, True)
with tempfile.NamedTemporaryFile() as f:
    f.write(engine)
    f.flush()
    mine, images = replay.kernels_of(f.name)
R = list(recs(trace))


def in_both(st, off):
    """a byte of an image, in the engine and in the bytes that the trace uploads"""
    img = images[st]
    a, b = engine.index(img) + off, trace.index(img) + off
    return flip(engine, a, 0x10), flip(trace, b, 0x10)


for which, same in (("a kernel that is launched", False), ("one that isn't", True)):
    n = sorted(k for k in mine if (k in used) != same and len(mine[k][2]) > 64)[3]
    st, off, code = mine[n]
    check("%s (%s)" % (which, n), *in_both(st, off + len(code) // 2 & ~15), same)
D = [r for r in R if r[1] == "D" and not any(trace[r[0] + 32:r[0] + 32 + len(i)] == i for i in images.values())]
check("a byte of the model", engine, flip(trace, D[len(D) // 2][0] + 32), False)
H = [r for r in R if r[1] == "H"]
check("a byte that the CPU has in its own memory", engine, flip(trace, H[0][0] + 32), False)
L = [r for r in R if r[1] == "L"]
check("a constant of a launch", engine, flip(trace, L[5][0] + 16 + 256 + 0x160 + 0x20), False)
check("a launch's grid", engine, flip(trace, L[5][0] + 16 + 12 * 4), False)
a, b = L[5], L[6]
assert trace[a[0]:a[0] + a[5]] != trace[b[0]:b[0] + b[5]]
if a[0] + a[5] == b[0]:
    check("two launches the other way round", engine, trace[:a[0]] + trace[b[0]:b[0] + b[5]] + trace[a[0]:a[0] + a[5]] + trace[b[0] + b[5]:], False)
# all allocations 64 KB further up: in the records, the constants and the programs' addresses
A = sorted((x, y) for _, k, x, y, _, _ in R if k == "A")
UP = 1 << 16


def inside(v):
    return any(x <= v < x + y for x, y in A)


t = bytearray(trace)
for p, k, x, y, z, n in R:
    if k in "ADH":
        struct.pack_into("<Q", t, p + 8, x + UP)
    elif k == "L":
        lo, hi = struct.unpack_from("<2I", t, p + 16 + 48 * 4)
        v = (lo | (hi & 0x1ffff) << 32) + UP
        struct.pack_into("<2I", t, p + 16 + 48 * 4, v & 0xffffffff, hi & ~0x1ffff | v >> 32)
        i = p + 16 + 256 + 0x160
        while i < p + 16 + 256 + 0x2fc:
            v = struct.unpack_from("<Q", t, i)[0]
            if v >> 32 and inside(v):
                struct.pack_into("<Q", t, i, v + UP)
                i += 4
            i += 4
check("the whole memory at other addresses", engine, bytes(t), True)
k, why = name(engine, trace[:L[3][0]])
print("%s a trace that ends early: %s" % ("ok  " if k is None else "FAIL", why))
bad += k is not None
assert replay.stays_inside(used)
print("test_memo:", "FAIL" if bad else "ok")
sys.exit(bad != 0)
