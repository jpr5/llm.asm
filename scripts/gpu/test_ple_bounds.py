#!/usr/bin/env python3
"""test_ple_bounds.py PROGRAM -- see test_ple_bounds.sh.  Every file ends at the end of a page, and nothing is mapped
behind it: a read past the end is a signal, and a file that isn't whole has to be refused."""
import os
import struct
import subprocess
import sys
import tempfile

PAGE = 4096
S = lambda b: struct.pack("<Q", len(b)) + b
KEYS = [(b"general.alignment", struct.pack("<II", 4, 64)), (b"x.count", struct.pack("<II", 4, 7)), (b"general.name", struct.pack("<I", 8) + S(b"ple")),
        (b"x.list", struct.pack("<IIQ", 9, 8, 2) + S(b"a") + S(b"bc")), (b"x.numbers", struct.pack("<IIQ3I", 9, 4, 3, 1, 2, 3))]


def tensor(name=b"per_layer_token_embd.weight", dims=(128, 100), kind=20, off=0, nd=None):
    return S(name) + struct.pack("<I", len(dims) if nd is None else nd) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", kind, off)


def build(keys=KEYS, tensors=(tensor(),), align=64, nk=None, nt=None, rows=100, cut=None):
    b = b"GGUF" + struct.pack("<IQQ", 3, len(tensors) if nt is None else nt, len(keys) if nk is None else nk)
    b += b"".join(S(k) + v for k, v in keys) + b"".join(tensors)
    if cut is not None:                                 # the header ends the file, CUT bytes short of its own end
        b = b[:len(b) - cut]
        return at_page_end(b)
    b += b"\0" * (-len(b) % align)
    return b + bytes(72 * rows)


def at_page_end(b):
    """B with one more key in front, whose name is as long as it takes for the file to end with a page"""
    name = b"p" * (-(len(b) + 16) % PAGE)
    return b[:16] + struct.pack("<Q", struct.unpack_from("<Q", b, 16)[0] + 1) + S(name) + struct.pack("<II", 4, 0) + b[24:]


def cases():
    whole = build()
    yield "a whole file", whole, True
    yield "the table alone, no keys", build(keys=[], align=32), True
    yield "another tensor before it", build(tensors=(tensor(b"other", (4,), 0, 7200), tensor())), True
    for c in (1, 8, 12, 20, 44, 60, 100, 150):
        yield "a header that ends %d bytes early" % c, build(cut=c), False
    yield "a header with nothing behind it", build(cut=0), False
    yield "more keys than there are", build(nk=1 << 40), False
    yield "more tensors than there are", build(nt=1 << 40), False
    for n in (1 << 20, 1 << 40, (1 << 64) - 1, (1 << 64) - 64):
        long = struct.pack("<Q", n)
        yield "a key of %d bytes" % n, build(keys=[(b"k", struct.pack("<II", 4, 1))]).replace(S(b"k"), long + b"k"), False
        yield "a text of %d bytes" % n, whole.replace(S(b"ple"), long + b"ple"), False
        yield "a list of %d texts" % n, whole.replace(struct.pack("<IIQ", 9, 8, 2), struct.pack("<IIQ", 9, 8, n)), False
        yield "a list of %d numbers" % n, whole.replace(struct.pack("<IIQ", 9, 4, 3), struct.pack("<IIQ", 9, 4, n)), False
        yield "a table of %d rows" % n, build(tensors=(tensor(dims=(128, n)),)), False
        yield "a table at %d" % n, build(tensors=(tensor(off=n),)), False
        yield "rows of %d" % n, build(tensors=(tensor(dims=(n, 100)),)), False
    for t in (9, 13, 255, 1 << 31):
        yield "a value of type %d" % t, whole.replace(b"x.count" + struct.pack("<I", 4), b"x.count" + struct.pack("<I", t)), False
        yield "a list of type %d" % t, whole.replace(struct.pack("<IIQ", 9, 4, 3), struct.pack("<IIQ", 9, t, 3)), False
    for a in (0, 3, 96, 1 << 31):
        yield "an alignment of %d" % a, whole.replace(struct.pack("<II", 4, 64), struct.pack("<II", 4, a)), False
    for nd in (0, 5, 1 << 20, (1 << 32) - 1):
        yield "a tensor of %d dimensions" % nd, build(tensors=(tensor(nd=nd),)), False
    yield "a table of no rows", build(tensors=(tensor(dims=(128, 0)),)), False
    yield "a table a row longer than the file", build(tensors=(tensor(dims=(128, 101)),)), False
    yield "rows of 64", build(tensors=(tensor(dims=(64, 100)),)), False
    yield "a table of another type", build(tensors=(tensor(kind=8),)), False
    yield "no table", build(tensors=(tensor(b"other"),)), False


def main():
    bad = n = 0
    with tempfile.TemporaryDirectory() as td:
        for what, b, good in cases():
            p = os.path.join(td, "f")
            with open(p, "wb") as f:
                f.write(b)
            rc = subprocess.run([sys.argv[1], p], timeout=20).returncode
            ok = rc == (0 if good else 2)
            n, bad = n + 1, bad + (not ok)
            if not ok:
                print("FAIL %s: %s" % (what, "a signal (%d)" % -rc if rc < 0 else "taken" if rc == 0 else "refused"))
    print("test_ple_bounds: %d files, %d wrong" % (n, bad))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
