#!/usr/bin/env python3
"""kernel_test.py -- the two routines of steering by themselves, called from here (make test-steer-kernel).

  kernel_test.py --lib build/steer/kernel.so --tie build/tie [--seconds 20]

  1. steer_vec gives, to the bit, what docs/EXACT.md ("Steering") says in words: that text as numpy code stands below
  2. on files that weightless' own exporter wrote, it gives what weightless' own code gives for the same vectors, number
     by number (tests/steer/weightless, written by theirs.py), within the rounding of 32-bit floats
  3. on files with everything that version 4 has, and with vectors to add, it gives what second.py gives: the file read and
     computed once more from the format's description, in binary64 (weightless has no code for either)
  4. steer_check: plans with anything changed in them, at the end of the memory that may be read. It says what the rules
     say, written down here a second time, and it reads and writes nowhere else

python3 and numpy; the library is tests/steer/kernel.asm or kernel.s."""
import argparse
import ctypes
import json
import mmap
import os
import random
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F = np.float32
RELU, READS, ADD = 1, 2, 4
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(info)[:500]), flush=True)


# ---- the arithmetic, from docs/EXACT.md
def coefficient(h, a, b, r, flags):
    a, b = F(a), F(b)
    if flags & ADD:
        return -a
    s = np.zeros(32, F)
    for i in range(0, len(h), 32):
        s = s + r[i:i + 32] * h[i:i + 32]
    v = (s[0:8] + s[8:16]) + (s[16:24] + s[24:32])
    u = v[:4] + v[4:]
    t = (u[0] + u[1]) + (u[2] + u[3])
    t = t - b
    if flags & RELU:
        t = t if t > 0 else F(0)
    return a * t


def exact(h, rows, flags):
    """rows: [(alpha, bias, read, write)]"""
    h = h.astype(F)
    c = [coefficient(h, a, b, r, flags) for a, b, r, _ in rows]
    for x, (_, _, _, w) in zip(c, rows):
        h = h - x * w
    return h


def folded(x, rows, flags):
    """the same for four copies of a stream, [4][width]: read from their mean, taken from each"""
    m = (((x[0] + x[1]) + x[2]) + x[3]) * F(0.25)
    out = x.copy()
    for a, b, r, w in rows:
        one = coefficient(m, a, b, r, flags)
        for i in range(4):
            out[i] = out[i] - one * w
    return out


def plan(width, layers, flags=0, place=0):
    """layers: {layer: [(alpha, bias, read, write)]} as a plan"""
    rows = [(l, len(rs) - i, r) for l, rs in sorted(layers.items()) for i, r in enumerate(rs)]
    b = b"TIESTEER" + struct.pack("<IIII", 1, width, len(rows), flags | place << 8) + bytes(40)
    b += b"".join(struct.pack("<IIffQQ", l, n, r[0], r[1], 0, 0) for l, n, r in rows)
    b += bytes(-len(b) % 64)
    b += b"".join(r[3].astype("<f4").tobytes() for _, _, r in rows)
    return b + (b"".join(r[2].astype("<f4").tobytes() for _, _, r in rows) if flags & READS else b"")


class Kernel:
    ROOM = 1 << 22

    def __init__(self, lib):
        self.lib = ctypes.CDLL(lib)
        self.lib.k_check.restype = ctypes.c_uint32
        self.lib.k_check.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
        self.lib.k_vec.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self.lib.k_fold.argtypes = self.lib.k_vec.argtypes
        self.lib.k_list.restype = ctypes.c_uint32
        self.lib.k_list.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        # room for a plan, and a page behind it that nobody may touch
        page = mmap.PAGESIZE
        self.map = mmap.mmap(-1, self.ROOM + page)
        self.at = ctypes.addressof(ctypes.c_char.from_buffer(self.map))
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        assert libc.mprotect(self.at + self.ROOM, page, 0) == 0
        self.table = (ctypes.c_uint64 * (4 * 256 + 2))()

    def check(self, b, width, layers, table=True):
        """-> its verdict, and the plan as it is afterwards"""
        n = len(b) + -len(b) % 4  # (whole words, the end at the end of the room)
        self.start = self.at + self.ROOM - n
        ctypes.memmove(self.start, b, len(b))
        ctypes.memset(self.table, 0, ctypes.sizeof(self.table))
        self.table[0] = self.table[4 * 256 + 1] = 0x1122334455667788
        r = self.lib.k_check(self.start, len(b), width, layers, ctypes.addressof(self.table) + 8 if table else None)
        assert self.table[0] == self.table[4 * 256 + 1] == 0x1122334455667788, "it wrote beside the table"
        return r, ctypes.string_at(self.start, len(b))

    def list(self, b):
        """-> steer_list's plans, as (offset, bytes)"""
        self.start = self.at + self.ROOM - (len(b) + -len(b) % 4)
        ctypes.memmove(self.start, b, len(b))
        out = (ctypes.c_uint64 * 34)(*[0x1122334455667788] * 34)
        n = self.lib.k_list(self.start, len(b), ctypes.addressof(out) + 8)
        assert n <= 16 and all(out[i] == 0x1122334455667788 for i in [0, *range(33 if n == 16 else 1 + 2 * max(n, 16), 34)]), "it wrote beside the list"
        return [(out[1 + 2 * i] - self.start, out[2 + 2 * i]) for i in range(n)]

    def vec(self, h, place, layer, fold=False):
        """a layer's steering, by the plan that was checked last; fold: of a token's four copies, [4][width]"""
        flags = struct.unpack_from("<I", ctypes.string_at(self.start, 24), 20)[0]
        rec = self.table[1 + 256 * place + layer]
        assert rec, "the layer isn't in the table"
        for i in range(ctypes.c_uint32.from_address(rec + 4).value):  # as steerload.inc does it
            ctypes.c_uint32.from_address(rec + 32 * i).value = flags & (RELU | ADD)
        x = np.zeros(h.size + 16, F)
        x[8:-8], x[:8], x[-8:] = h.reshape(-1), 7, 7
        (self.lib.k_fold if fold else self.lib.k_vec)(x[8:].ctypes.data, rec, h.shape[-1])
        assert (x[:8] == 7).all() and (x[-8:] == 7).all(), "it wrote beside the vector"
        return x[8:-8].reshape(h.shape).copy()


def arithmetic(k):
    rng = np.random.default_rng(3)
    for width in (32, 64, 96, 1024, 2048, 4096):
        wrong = folds = 0
        for trial in range(200):
            n, flags = int(rng.integers(1, 33 if width < 1024 else 5)), int(rng.choice([0, RELU, READS, RELU | READS, ADD]))
            size = 10.0 ** rng.integers(-3, 4)
            rows = [(F(rng.standard_normal() * 2), F(rng.standard_normal() * size * rng.integers(0, 2)), *(rng.standard_normal((2, width)).astype(F) / F(width ** 0.5))) for _ in range(n)]
            if not flags & READS:
                rows = [(a, b, w, w) for a, b, _, w in rows]
            h = (rng.standard_normal(width) * size).astype(F)
            if trial % 20 == 0:
                h[int(rng.integers(width))] = rng.choice([1e30, -1e-42, 0.0])
            place, layer = int(rng.integers(0, 3)), int(rng.integers(0, 256))
            r, _ = k.check(plan(width, {layer: rows}, flags, place), width, 256)
            with np.errstate(all="ignore"):
                wrong += r != 0 or k.vec(h, place, layer).tobytes() != exact(h, rows, flags).tobytes()
                x = np.stack([h, *(rng.standard_normal((3, width)) * size).astype(F)])
                folds += k.vec(x, place, layer, fold=True).tobytes() != folded(x, rows, flags).tobytes()
        check("width %d: the same for four copies of a stream" % width, folds == 0, "%d differ" % folds)
        check("width %d: 200 times what docs/EXACT.md says, to the bit" % width, wrong == 0, "%d differ" % wrong)


def theirs(k, tie):
    d = os.path.join(HERE, "weightless")
    for c in json.load(open(os.path.join(d, "cases.json"))):
        data = np.load(os.path.join(d, "expected.npz"))
        with tempfile.TemporaryDirectory() as t:
            r = subprocess.run([tie, "steer", os.path.join(d, c["file"]), "--plan", t + "/p"] + (["--alpha=" + c["alpha"]] if c.get("alpha") else []), capture_output=True, text=True)
            if r.returncode:
                check("%s: read" % c["file"], False, r.stderr)
                continue
            p = open(t + "/p", "rb").read()
        width = struct.unpack_from("<I", p, 12)[0]
        ok = k.check(p, width, 64)[0] == 0
        worst = 0.0
        for l in c["layers"] if ok else []:
            h, want = data["h"], data["%s/%d" % (c["name"], l)]
            for x, y in zip(h, want):
                if c["place"] == 3:     # (their numbers are the mean's: that of four equal copies, which stay equal)
                    x = np.stack([x] * 4)
                worst = float(np.maximum(worst, np.abs(k.vec(x, c["place"], l, fold=c["place"] == 3) - y).max() / np.abs(x).max()))     # (max() loses a NaN)
        check("%s: weightless' own numbers for the layers %s, off by %.1e of the largest" % (c["name"], c["layers"], worst), ok and worst < c["within"], worst)


def again(k, tie):
    sys.path[:0] = [HERE]
    import second
    import steer_test as st
    width, rng = 256, np.random.default_rng(21)
    h = (rng.standard_normal((8, width)) * np.array([1, 1, 10, 100, 1000, 0.01, 1, 1])[:, None]).astype(F)
    shapes = [dict(add=True, alpha=0.5), dict(add=True, alpha=-3), dict(add=True, scales=True), dict(add=True, place="ffn"), dict(add=True, place="att", scales=True)]
    for relu in (False, True):
        for probes in (False, True):
            for biases in (False, True):
                shapes += [dict(relu=relu, probes=probes, biases=biases, taus=taus, rank=rank, scales=rank > 1, alpha=1.35, place=place)
                           for taus in ((False, True, "layers") if relu else (False,)) for rank, place in ((1, "out"), (3, "out"), (2, "ffn"), (4, "att"))]
    worst, wrong = {"add": 0.0, "project": 0.0}, []
    with tempfile.TemporaryDirectory() as t:
        for i, shape in enumerate(shapes):
            f = t + "/s.gguf"
            s = st.Steer("s", ([0] if shape.get("place", "out") == "out" else []) + [1, 7, 30], width, **shape)
            s.write(f)
            alpha = float(rng.choice([-2.5, 0.25, 1.0, 4.0])) if i % 3 == 0 else None
            r = subprocess.run([tie, "steer", f, "--plan", t + "/p"] + (["--alpha=%r" % alpha] if alpha is not None else []), capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            assert k.check(open(t + "/p", "rb").read(), width, 36)[0] == 0, shape
            for l in s.rows:
                want = second.steered(f, l, h, alpha)
                got = np.stack([k.vec(x, {"out": 0, "ffn": 1, "att": 2}[shape.get("place", "out")], l) for x in h])
                size = np.maximum(np.abs(h).max(axis=1), np.abs(want).max(axis=1))
                off = float((np.abs(got - want).max(axis=1) / size).max())
                kind = "add" if shape.get("add") else "project"
                worst[kind] = float(np.maximum(worst[kind], off))
                if not off <= 2e-6 or (want == h).all() and not shape.get("relu"):
                    wrong.append((off, l, shape))
    check("%d files of version 4 and to add, read and computed a second time in binary64: off by at most %.1e (project) and %.1e (add) of the largest"
          % (len(shapes), worst["project"], worst["add"]), not wrong, wrong[:2])


def listed(b):
    """what steer_list has to say: the rules of shared/steer_rules.inc once more"""
    if len(b) < 64 or b[:8] != b"TIESTSET":
        return []
    version, n = struct.unpack_from("<II", b, 8)
    first = (16 + 8 * n + 63) & ~63
    if version != 1 or not 1 <= n <= 16 or first > len(b) or any(b[16 + 8 * n:first]):
        return []
    out = []
    for size in struct.unpack_from("<%dQ" % n, b, 16):
        out.append((first, size))
        first += size
        if not size or size % 64 or first > len(b):
            return []
    return out if first == len(b) else []


def lists(k):
    rng, wrong, taken = np.random.default_rng(8), [], 0
    for i in range(20000):
        n = int(rng.integers(1, 17))
        sizes = [64 * int(rng.integers(1, 9)) for _ in range(n)]
        b = bytearray(b"TIESTSET" + struct.pack("<II%dQ" % n, 1, n, *sizes))
        b += bytes(-len(b) % 64) + rng.bytes(sum(sizes))
        if i % 4:
            for _ in range(int(rng.integers(1, 3))):
                at, kind = int(rng.integers(0, min(len(b), 160))), int(rng.integers(0, 5))
                if kind == 0:
                    b[at] = int(rng.integers(0, 256))
                elif kind == 1:
                    b[at & ~7:(at & ~7) + 8] = struct.pack("<Q", [0, 64, 65, 128, 2**32, 2**63, 2**64 - 64][int(rng.integers(0, 7))])
                elif kind == 2:
                    b = b[:int(rng.integers(0, len(b) + 1))]
                elif kind == 3:
                    b += bytes(64)
                else:
                    b[12:16] = struct.pack("<I", int(rng.integers(0, 20)))
                if len(b) < 16:
                    break
        want, got = listed(bytes(b)), k.list(bytes(b))
        taken += bool(want)
        if want != got:
            wrong.append((want, got))
    check("20000 lists of plans, most of them changed: %d are whole, and the engine says the same of each" % taken, not wrong and 5000 < taken < 15000, wrong[:2])


def verdict(b, width, layers):
    """what steer_check has to say: the rules of shared/steercheck.inc once more"""
    if len(b) < 64 or b[:8] != b"TIESTEER":
        return 1
    version, w, n, flags = struct.unpack_from("<IIII", b, 8)
    if version != 1 or any(b[24:64]) or flags & ~0xF07 or flags & 0xC00 and flags & 0x300 or flags & 7 > 4:
        return 1
    if w != width:
        return 2
    data = (64 + 32 * n + 63) & ~63
    if n > 4095 or len(b) != data + n * w * 4 * (2 if flags & READS else 1) or any(b[64 + 32 * n:data]):
        return 1
    if (np.frombuffer(b, "<u4", offset=data) & 0x7f800000 == 0x7f800000).any():
        return 1
    before, left = -1, 1
    for i in range(n):
        l, k, a, c, r, wr = struct.unpack_from("<IIIIQQ", b, 64 + 32 * i)
        if r | wr or any(x & 0x7f800000 == 0x7f800000 for x in (a, c)):
            return 1
        if left > 1:
            left -= 1
            if l != before or k != left:
                return 1
        elif l <= before:
            return 1
        elif l >= layers:
            return 3
        elif not 1 <= k <= 32:
            return 1
        else:
            before, left = l, k
    return 0 if left == 1 else 1


def broken(k, seconds):
    rng = random.Random(5)
    nrng = np.random.default_rng(5)
    odd = [0, 1, 2, 3, 4, 7, 0x401, 0x500, 0x802, 0xC00, 0xF00, 0x1000, 31, 32, 33, 63, 64, 255, 256, 257, 4095, 4096, 1 << 16, 1 << 27, 1 << 31, (1 << 32) - 1, 0x7f800000, 0x7fc00000, 0xff800000, 0x3f800000]
    count, taken, wrong, end = [0] * 4, 0, [], time.time() + seconds
    while time.time() < end and not wrong:
        width, layers = rng.choice([32, 64, 96]), rng.choice([1, 2, 7, 64, 256])
        flags = rng.choice([0, RELU, READS, RELU | READS, ADD])
        rows = {l: [(nrng.standard_normal(), nrng.standard_normal(), *nrng.standard_normal((2, width)))] * rng.choice([1, 1, 2, 3, 32]) for l in rng.sample(range(layers), rng.randint(0, min(layers, 4)))}
        place = rng.choice([0, 1, 2, 4, 8, 12])  # (4 and more: the stream after a layer, of a model with several copies)
        b = bytearray(plan(width, rows, flags, place))
        for _ in range(rng.choice([0, 1, 1, 1, 2, 3])):
            what = rng.randrange(8)
            head = min(len(b) // 4, 16 + 8 * sum(map(len, rows.values())))
            if what < 4 and head:
                struct.pack_into("<I", b, 4 * rng.randrange(head), rng.choice(odd))
            elif what == 4 and b:
                b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
            elif what == 5:
                del b[rng.randrange(len(b) + 1):]
            elif what == 6:
                b += bytes(rng.choice([1, 4, 32, 64, 4 * width]))
            elif len(b) >= 4:
                struct.pack_into("<I", b, 4 * rng.randrange(len(b) // 4), rng.choice(odd))
        b, table = bytes(b), rng.random() < 0.8
        want = verdict(b, width, layers)
        got, after = k.check(b, width, layers, table)
        count[want] += 1
        taken += 1
        if got != want or not table and after != b:
            wrong.append((want, got, width, layers, b[:200].hex()))
        elif got == 0 and table and rows:  # and every address that it filled in lies in the plan
            n = struct.unpack_from("<I", b, 16)[0]
            for i in range(n):
                r, w = struct.unpack_from("<QQ", after, 64 + 32 * i + 16)
                if not all(k.start <= x <= k.start + len(b) - 4 * width for x in (r, w)):
                    wrong.append(("an address", i, r - k.start, w - k.start, b[:200].hex()))
    check("%d plans, most with something wrong: %d taken, %d no plan, %d for another width, %d with another layer, all as the rules say" % (taken, *count), not wrong and all(count), wrong[:1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--tie", required=True)
    ap.add_argument("--seconds", type=float, default=20)
    a = ap.parse_args()
    k = Kernel(os.path.abspath(a.lib))
    arithmetic(k)
    theirs(k, a.tie)
    again(k, a.tie)
    lists(k)
    broken(k, a.seconds)
    print("kernel_test: %s" % ("FAIL, %d" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
