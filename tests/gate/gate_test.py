#!/usr/bin/env python3
"""The gate for model files (shared/model_gate.asm, aarch64/model_gate.s) against the one here, which is written from
shared/model_rules.inc's rows and GGUF's description alone.

    gate_test.py --drv NAME=PROGRAM [--drv ..] [--every N] [FILE.gguf ..]
    gate_test.py --bad FOLDER      for a machine that has to start for each: a file for each reason, and gate.json with its line

Small headers with every kind of value and of type, and each FILE's own, are changed one place at a time: every number of the
header to each of the values that a check could miss, the header cut at every byte, bytes at random with a fixed seed, and the
pairs that contradict each other (a name twice, data over other data).  Each program has to say the same reason, the same place,
the same line and give the same records as the reference.  Every reason of the rows has to have been given, and none to the keys
of the real files (tests/real-headers.json.xz)."""
import argparse
import itertools
import json
import lzma
import os
import random
import re
import shlex
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RULES = open(os.path.join(ROOT, "shared/model_rules.inc")).read()
WHY = {name: (int(n), text) for name, n, text in re.findall(r'^MR_GATE (\w+), *(\d+), *"([^"]*)"', RULES, re.M)}
TYPES = {int(n): (1, int(b) // int(w)) if int(b) % int(w) == 0 else (int(w), int(b))
         for n, w, b in re.findall(r"^MR_(?:TYPE|SIZE) \w+, *(\d+), *(\d+), *(\d+)", RULES, re.M)}
LIMIT = {k: int(v, 0) for k, v in re.findall(r"^MR_LIMIT (\w+), *(\w+)", RULES, re.M)}
KIND = {k: (int(one, 0), int(each, 0)) for k, one, each in re.findall(r"^MR_KT (\w+), *(\w+), *(\w+)", RULES, re.M)}
RANGE = {n.encode(): (*KIND[k], int(low, 0), int(high, 0)) for n, k, low, high in re.findall(r'^MR_RANGE "([^"]*)", *(\w+), *(\w+), *(\w+)', RULES, re.M)}
WIDTH = (1, 1, 2, 2, 4, 4, 4, 1, None, None, 8, 8, 8)
TOP = 1 << 64


class No(Exception):
    pass


def fnv(b):
    h = 0xCBF29CE484222325
    for x in b:
        h = (h ^ x) * 0x100000001B3 % TOP
    return h


class Reader:
    """The reference: a file's bytes, and what the gate says of them."""

    def __init__(self, head, size, least, room):
        self.head, self.size, self.least, self.room, self.at = head, size, least, room, 0
        self.name, self.data, self.align, self.arch, self.marks = (0, 0, 0), None, None, 0, []

    def no(self, why):
        raise No(why)

    def left(self, n):
        if n > self.size - self.at:
            self.no("SHORT")

    def take(self, n):
        self.left(n)
        b = self.head[self.at:self.at + n]
        self.at += n
        return b + bytes(n - len(b))

    def num(self, n):
        self.marks.append((self.at, n))
        return int.from_bytes(self.take(n), "little")

    def length(self):
        n = self.num(8)
        if n > LIMIT["GG_MAX_STR"]:
            self.no("LONG")
        self.left(n)
        return n

    def called(self, what):
        self.name = (0, 0, 0)
        n = self.length()
        self.name = (self.at, n, what)
        return self.take(n)

    def values(self, t, n):
        if t > 12:
            self.no("VALUE")
        if t == 8:
            first = self.at
            for _ in range(n):
                skip = self.length()
                self.at += skip
                if self.at - first >= 1 << 32:      # (no file here is so long: tests/exact, test-long-texts)
                    self.no("LONG")
        else:
            self.left(n * WIDTH[t])
            self.at += n * WIDTH[t]

    def fits(self, name, t, each, at):
        """a key's value by its row: t its type, each a list's entries' (or None), at the place of one value"""
        one, many, low, high = RANGE.get(name.partition(b".")[2], (None,) * 4)
        if one is None:
            return
        if not (one >> t & 1 if each is None else many >> each & 1):
            self.no("KEYTYPE")
        if each is None and t != 8:
            v = int.from_bytes(self.head[at:at + WIDTH[t]], "little")
            if t == 6 and v >> 23 & 255 == 255 or not low <= v <= high:
                self.no("RANGE")
            what = name.partition(b".")[2]
            if what == b"block_count":              # the fewest layers, the most of them for drafts: whatever family's
                self.blocks = min(self.blocks, v)
            elif what == b"nextn_predict_layers":
                self.drafts = max(self.drafts, v)

    def read(self):
        if self.size < 4 or self.num(4) != 0x46554747:
            self.no("MAGIC")
        if self.num(4) != 3:
            self.no("VERSION")
        tensors, keys = self.num(8), self.num(8)
        if tensors > min(self.room, LIMIT["GATE_MAX_TENSORS"]) or keys > LIMIT["GATE_MAX_KEYS"]:
            self.no("MANY")
        self.align = max(self.least, 32)
        seen = set()
        self.blocks, self.drafts = 1 << 32, 0
        for _ in range(keys):
            name = self.called(1)
            if name in seen:
                self.no("KEY2")
            seen.add(name)
            if name == b"general.architecture":
                self.arch = self.name[0] - 8
            t = self.num(4)
            if name == b"general.alignment":
                a = self.num(4) if t == 4 else 0
                if a == 0 or a & (a - 1):
                    self.no("ALIGN")
                self.align = max(self.least, a)
            elif t == 9:
                t = self.num(4)
                if t == 9:
                    self.no("VALUE")
                self.values(t, self.num(8))
                self.fits(name, 9, t, 0)
            else:
                at = self.at
                self.values(t, 1)
                self.fits(name, t, None, at)
        if self.drafts >= self.blocks:              # no layer is left
            self.name = (0, 0, 0)
            self.no("LAYERS")
        out, seen = [], set()
        for _ in range(tensors):
            name = self.called(2)
            nd = self.num(4)
            if not 1 <= nd <= 4:
                self.no("DIMS")
            d = []
            for _ in range(nd):
                d.append(self.num(8))
                if not d[-1]:
                    self.no("EMPTY")
            t = self.num(4)
            if t not in TYPES:
                self.no("TYPE")
            weights, size = TYPES[t]
            if d[0] % weights:
                self.no("BLOCKS")
            count = 1
            for x in d:
                count *= x
            if count >= TOP or count // weights * size >= TOP:
                self.no("WRAP")
            if name in seen:
                self.no("TWICE")
            seen.add(name)
            out.append([fnv(name), *self.name[:2], t, nd, *(d + [1, 1, 1])[:4], self.num(8), count // weights * size])
        self.name = (0, 0, 0)
        self.data = (self.at + self.align - 1) // self.align * self.align
        if not out:
            return out
        if self.data > self.size:
            self.no("OUTSIDE")
        for i, r in enumerate(out):
            self.name = (r[1], r[2], 2)
            r[9] += self.data
            if r[9] % 16:
                self.no("PLACE")
            if r[9] + r[10] > self.size:
                self.no("OUTSIDE")
            if any(r[9] < o[9] + o[10] and o[9] < r[9] + r[10] for o in out[:i]):
                self.no("OVER")
        self.name = (0, 0, 0)
        return out


def reference(job):
    """-> what gate_drv.c writes: (reason, place, line, records), and the reader"""
    r = Reader(*job)
    try:
        out = r.read()
    except No as why:
        n, text = WHY[why.args[0]]
        at, length, what = r.name
        line = "error: model file"
        if what:
            shown = r.head[at:at + min(length, 64)]
            shown += bytes(min(length, 64) - len(shown))
            line += ", %s %s" % (("", "key", "tensor")[what], "".join(chr(c) if 0x21 <= c <= 0x7E else "?" for c in shown))
        return (n, r.name, line + ": " + text + "\n", b""), r
    recs = b"".join(struct.pack("<QQIIIIQQQQQQ", x[0], x[1], x[2], x[3], x[4], 0, *x[5:]) for x in out)
    return (0, (len(out), r.data, r.align, r.arch), "", recs), r


# ---- files ----
def text(b):
    return struct.pack("<Q", len(b)) + b


def key(name, t, value):
    return text(name) + struct.pack("<I", t) + value


def tensor(name, dims, t, at):
    return text(name) + struct.pack("<I%dQIQ" % len(dims), len(dims), *dims, t, at)


def header(keys, tensors):
    return b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(keys)) + b"".join(keys) + b"".join(tensors)


def small(align=32, extra=0):
    """a value of every type, a list of every type, a tensor of every type and of one to four dimensions"""
    keys = [key(b"general.architecture", 8, text(b"qwen3"))]
    keys += [key(b"v.%d" % t, t, bytes(range(1, WIDTH[t] + 1))) for t in range(13) if WIDTH[t]]
    keys += [key(b"l.%d" % t, 9, struct.pack("<IQ", t, 3) + bytes(3 * WIDTH[t])) for t in range(13) if WIDTH[t]]
    keys += [key(b"l.s", 9, struct.pack("<IQ", 8, 3) + text(b"") + text(b"ab") + text(b"\x00\x1b[2J")),
             key(b"l.none", 9, struct.pack("<IQ", 8, 0)), key(b"", 8, text(b""))]
    if align != 32:
        keys.insert(5, key(b"general.alignment", 4, struct.pack("<I", align)))
    tensors, at, step = [], 0, max(align, 16)
    for i, (t, (w, b)) in enumerate(sorted(TYPES.items())):
        dims = [w * (1 + i % 3), 3, 2, 5][:1 + i % 4]
        size = dims[0] // w * b
        for d in dims[1:]:
            size *= d
        tensors.append((b"blk.%d.t\xc3\xa4" % i, dims, t, at))
        at = (at + size + step - 1) // step * step
    n = len(header(keys, [tensor(*t) for t in tensors]))
    data = (n + align - 1) // align * align
    skew = -data % 16                               # (an alignment under 16: the places make up for it)
    return header(keys, [tensor(*t[:3], t[3] + skew) for t in tensors]), data + skew + at + extra


def of_file(path):
    size, n = os.path.getsize(path), 1 << 16
    while True:                                     # only as much as the header has
        with open(path, "rb") as f:
            head = f.read(n)
        r = reference((head, size, 0, LIMIT["GATE_MAX_TENSORS"]))[1]
        if r.at <= n or n >= size:
            return head[:r.at], size
        n *= 2


NUMBERS = {4: [0, 1, 2, 3, 4, 5, 8, 9, 12, 13, 16, 31, 33, 36, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF],
           8: [0, 1, 2, 3, 15, 16, 255, 256, 1 << 20, (1 << 20) + 1, 1 << 31, 1 << 32, (1 << 32) + 1, 1 << 58, (1 << 60) + 16, 1 << 61, 1 << 62, 1 << 63,
               (1 << 63) + 32, TOP - 256, TOP - 32, TOP - 16, TOP - 1]}


def changed(head, size, every, rng):
    """(head, size, least, room) of each changed file"""
    room = LIMIT["GATE_MAX_TENSORS"]
    (why, place, _, recs), r = reference((head, size, 0, room))
    n = 0 if why else place[0]
    for least in (0, 1, 8, 16, 32, 64, 4096, 0x4000):
        yield head, size, least, room
    for k in (0, 1, n - 1, n, n + 1):
        yield head, size, 0, max(k, 0)
    marks = r.marks if len(r.marks) < 4000 else r.marks[:60] + rng.sample(r.marks, 1500) + r.marks[-600:]
    for at, w in marks:
        old = int.from_bytes(head[at:at + w], "little")
        for v in sorted({*NUMBERS[w], *((old + d) % (1 << 8 * w) for d in (-32, -16, -8, -1, 1, 8, 16, 32)), old * 2 % (1 << 8 * w), old // 2} - {old}):
            if every == 1 or rng.randrange(every) == 0:
                yield head[:at] + v.to_bytes(w, "little") + head[at + w:], size, 0, room
    cuts = range(len(head) + 1) if len(head) < 6000 else rng.sample(range(len(head) + 1), 3000 // every)
    for cut in cuts:                                # the file ends here
        yield head[:cut], cut, 0, room
    for back in (1, 2, 15, 16, 31, 32, 33, 64, size - len(head)):
        if 0 <= back <= size:
            yield head[:size - back], size - back, 0, room
    ends = [struct.unpack_from("<QQIIIIQQQQQQ", recs, 80 * i) for i in range(len(recs) // 80)]
    pick = range(1, len(ends)) if len(ends) < 60 else rng.sample(range(1, len(ends)), 60)
    for j in pick:                                  # the second's name is the first's; its data lies over the first's by a little and by all
        i = rng.randrange(j)
        for a, b in ((ends[i], ends[j]), (ends[j - 1], ends[j]), (ends[j], ends[i])):
            if a[2] == b[2]:
                yield head[:b[1]] + head[a[1]:a[1] + a[2]] + head[b[1] + b[2]:], size, 0, room
            place = b[1] + b[2] + 4 + 8 * b[4] + 4
            first, last = a[10], a[10] + a[11]
            for to in (first, first - 16, first + 16, last - 16, (last - 1) // 16 * 16, last, first - b[11]):
                yield head[:place] + struct.pack("<Q", (to - r.data) % TOP) + head[place + 8:], size, 0, room
    for _ in range(4000 // every):
        b = bytearray(head)
        for _ in range(rng.choice((1, 1, 2, 5))):
            b[rng.randrange(len(b))] = rng.choice((0, 1, 0x7F, 0x80, 0xFF, rng.randrange(256)))
        yield bytes(b), size, 0, room


def by_hand():
    """what a change of one place doesn't make"""
    room, a = LIMIT["GATE_MAX_TENSORS"], tensor(b"a", [32], 0, 0)

    def pad(h, n=4096):
        return h, len(h) + n, 0, room
    yield from ((b"", 0, 0, room), (b"GGU", 3, 0, room), (b"GGUF", 4, 0, room), (b"ASML", 4, 0, room))
    yield header([], []), 24, 0, room                                       # nothing in it
    yield header([], []), 24, 0, 0
    yield header([], [a]), len(header([], [a])), 0, room                    # its data's place is behind the end
    yield pad(header([key(b"a", 0, b"1"), key(b"b", 0, b"1"), key(b"a", 0, b"1")], []))
    yield pad(header([], [a, tensor(b"b", [1], 0, 128), tensor(b"a", [1], 0, 256)]))
    yield pad(header([], [tensor(b"", [1], 0, 0), tensor(b"", [1], 0, 32)]))
    yield pad(header([key(b"", 0, b"1"), key(b"", 0, b"1")], []))
    x, y = key(b"general.architecture", 8, text(b"llama")), key(b"general.architecturf", 4, b"1234")       # where it stands, and one that is almost it
    for keys in ([x], [y, x], [x, y], [y], [key(b"a", 0, b"1"), y, key(b"b", 8, text(b"general.architecture")), x]):
        yield pad(header(keys, [a]))
    for n in (1, 64, 65, 4095, 4096, 4097, 8192, 1 << 20, (1 << 20) + 1):   # names in pieces: the last byte tells them apart
        x, y = b"n" * n, b"n" * (n - 1) + b"m"
        yield pad(header([key(x, 0, b"1"), key(y, 0, b"1")], [tensor(x, [1], 0, 0), tensor(y, [1], 0, 32)]))
        yield pad(header([key(x, 0, b"1"), key(x, 0, b"1")], []))
        yield pad(header([], [tensor(x, [1], 0, 0), tensor(x, [1], 0, 32)]))
        yield pad(header([key(b"t", 8, text(x)), key(b"u", 9, struct.pack("<IQ", 8, 2) + text(x) + text(y))], []))
    for t in range(16):                                                     # general.alignment as every type, and each number
        yield pad(header([key(b"general.alignment", t, struct.pack("<Q", 64))], []))
        yield pad(header([key(b"l", 9, struct.pack("<I", t))], []), 0)      # a list that ends behind its type
    for v in (0, 1, 2, 3, 8, 16, 24, 32, 48, 64, 4096, 1 << 31, (1 << 31) + 1, 0xFFFFFFFF):
        for least in (0, 16, 64, 0x4000):
            h = header([key(b"general.alignment", 4, struct.pack("<I", v))], [a, tensor(b"b", [4], 0, 128)])
            yield h, len(h) + 0x9000, least, room
            yield h, 1 << 33, least, room
    for name, (one, many, low, high) in RANGE.items():                      # each row's key with a value of every type, a list of every type, and each number at its ends
        for full in (b"qwen3." + name, b"x." + name, name, b"." + name, b"a.b." + name, b"qwen3." + name + b"x", b"qwen3." + name[:-1]):
            for t in range(13) if full[:6] == b"qwen3." else (0, 4, 8):
                v = struct.pack("<Q", 1 if t != 6 else 0x3F800000)[:WIDTH[t]] if WIDTH[t] else text(b"yarn")
                if t != 9:
                    yield pad(header([key(full, t, v)], [a]))
                    for n in (0, 1, 3):
                        yield pad(header([key(full, 9, struct.pack("<IQ", t, n) + v * n)], [a]))
        for t in (4, 5, 6, 7, 10):
            for v in {0, 1, 2, low, low - 1, low + 1, high, high - 1, high + 1, 255, 256, 1 << 31, 0x7F800000, 0x7FC00000, 0x7F7FFFFF, 0x80000000, 0xFF800000, 0xBF800000, 0xFFFFFFFF, (1 << 32) + low, (1 << 32) + 1}:
                if 0 <= v < 1 << 8 * WIDTH[t]:
                    yield pad(header([key(b"qwen3." + name, t, v.to_bytes(WIDTH[t], "little"))], [a]))
    for n, m in itertools.product((None, 1, 2, 3, 254, 255), (None, 0, 1, 2, 3, 254, 255)):      # layers, and those of them for drafts: in both orders, of another family, twice
        put = lambda k, v, t=4: [] if v is None else [key(k, t, struct.pack("<I", v))]
        for t in (4, 5):
            yield pad(header(put(b"qwen35.block_count", n) + put(b"qwen35.nextn_predict_layers", m, t), [a]))
            yield pad(header(put(b"qwen35.nextn_predict_layers", m, t) + put(b"qwen35.block_count", n), [a]))
        for other in (1, 255):
            yield pad(header(put(b"qwen35.block_count", n) + put(b"x.block_count", other) + put(b"qwen35.nextn_predict_layers", m), [a]))
            yield pad(header(put(b"qwen35.nextn_predict_layers", m) + put(b"x.nextn_predict_layers", other) + put(b"qwen35.block_count", n), [a]))
    for n in (LIMIT["GATE_MAX_KEYS"], LIMIT["GATE_MAX_KEYS"] + 1):
        yield pad(header([key(b"k%d" % i, 0, b"1") for i in range(n)], []))
    for n in (300, room + 1):
        h = header([], [tensor(b"t%d" % i, [4], 0, 16 * i) for i in range(n)])
        yield h, len(h) + 16 * n + 32, 0, room + 5
    for t, (w, b) in sorted(TYPES.items()):                                 # products and bytes at the edge of 64 bits
        for d in ([w * ((TOP - 1) // b)], [w * ((TOP - 1) // b + 1)], [w, TOP // b], [w, (TOP - 1) // b], [w, 1 << 32, 1 << 32], [w * (1 << 16), 1 << 16, 1 << 16, 1 << 16],
                  [w, 1, 1, TOP - 1], [w, 3, TOP // 3 + 1], [w * 2 + 1], [w - 1 or 1, 2], [w, 0], [w, 1, 0], [w, 1, 1, 0]):
            if all(x < TOP for x in d):
                yield pad(header([], [tensor(b"x", d, t, 0)]))
    for at in (TOP - 16, TOP - 64, TOP - 8, 1 << 63, 8, 24, 17):
        yield pad(header([], [tensor(b"x", [4], 0, at)]))


LISTS = {"tokenizer.ggml.tokens": 8, "tokenizer.ggml.merges": 8, "tokenizer.ggml.token_type": 5, "tokenizer.ggml.scores": 6}      # what the record leaves out


def real():
    """a header for each file of tests/real-headers.json.xz, with the file's own keys, and one with what Phi-4's says: none may be refused"""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from test_real_headers import RECORD, value
    with lzma.open(RECORD) as f:
        files = [(m["file"], [(k, t, [LISTS[k], []] if v is None else v) for k, t, v in (x[:3] for x in m["keys"])]) for m in json.load(f)]
    files.append(("Phi-4", [("phi3.attention.sliding_window", 4, 0)]))
    for name, keys in files:
        h = header([key(k.encode(), t, value(t, v)) for k, t, v in keys], [tensor(b"a", [32], 0, 0)])
        yield name, (h, len(h) + 4096, 0, LIMIT["GATE_MAX_TENSORS"])


def bad(folder):
    """a small file refused for each reason that a file can have, and the lines, as bm_test.py load --bad reads them"""
    out = {}
    put = lambda k, v: key(b"qwen3." + k, 4, struct.pack("<I", v))
    rows = [header(keys, [tensor(b"a", [32], 0, 0)]) for keys in ([put(b"block_count", 0)], [put(b"block_count", 2), put(b"nextn_predict_layers", 2)])]     # what no small change gives
    for h, n, *_ in itertools.chain(changed(*small(64), 1, random.Random(26)), ((h, len(h) + 4096) for h in rows)):
        why, _, line, _ = reference((h, n, 0, LIMIT["GATE_MAX_TENSORS"]))[0]
        name = next((k for k, (number, _) in WHY.items() if number == why), None)
        if name and name not in out and n < 1 << 24:
            out[name] = line.rstrip("\n")
            with open(os.path.join(folder, "gate-%s.gguf" % name.lower()), "wb") as f:
                f.write(h)
                f.truncate(n)
    lacks = set(WHY) - set(out) - {"READ"}
    if lacks:
        sys.exit("gate_test.py: no file for %s" % ", ".join(sorted(lacks)))
    with open(os.path.join(folder, "gate.json"), "w") as f:
        json.dump({"bad": {"gate-%s.gguf" % k.lower(): v for k, v in out.items() if k != "MAGIC"}}, f, indent=1)     # (that one is of another kind)
    print("gate: a file for each of %d reasons in %s" % (len(out), folder))


def run(cmd, jobs):
    """the program on all jobs -> its answers, in reference()'s form, and how it ended if not well"""
    p = subprocess.run(cmd, input=b"".join(struct.pack("<4Q", size, len(head), least, room) + head for head, size, least, room in jobs), capture_output=True)
    out, at, said = p.stdout, 0, []
    while at + 72 <= len(out):
        why, n, data, align, name, length, what, arch, line = struct.unpack_from("<9Q", out, at)
        at += 72 + line
        recs = b"" if why else out[at:at + 80 * n]
        said.append((why, (name, length, what) if why else (n, data, align, arch), out[at - line:at].decode("latin-1"), recs))
        at += len(recs)
    if p.returncode or len(said) != len(jobs):
        return said, "ended with %d after %d of %d files: %s" % (p.returncode, len(said), len(jobs), p.stderr.decode(errors="replace").strip()[-200:])
    return said, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drv", action="append", default=[], metavar="NAME=PROGRAM")
    ap.add_argument("--every", type=int, default=1, help="of a FILE's changes only one in N")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--bad", metavar="FOLDER")
    a = ap.parse_args()
    if a.bad:
        os.makedirs(a.bad, exist_ok=True)
        return bad(a.bad)
    if not a.drv:
        ap.error("give a program: --drv")
    drivers = [(n, shlex.split(c)) for n, c in (d.split("=", 1) for d in a.drv)]
    rng, wrong, looked, given = random.Random(26), 0, 0, {}
    sources = [("by hand", by_hand())]
    for al, extra in ((32, 0), (16, 7), (1, 0), (4096, 0)):
        head, size = small(al, extra)
        if reference((head, size, 0, LIMIT["GATE_MAX_TENSORS"]))[0][0]:
            wrong += 1
            print("FAIL  the small file of alignment %d isn't whole itself" % al)
        sources.append(("small, alignment %d" % al, changed(head, size, 1 if al == 32 else 4, rng)))
    sources += [(os.path.basename(f), changed(*of_file(f), a.every, rng)) for f in a.files]
    headers = list(real())
    for name, job in headers:
        said = reference(job)[0]
        if said[0]:
            wrong += 1
            print("FAIL  %s's keys are refused by the rows: %s" % (name, said[2].strip()))
    sources.append(("the real files' keys", (job for _, job in headers)))
    for what, jobs in sources:
        jobs = list(jobs)
        for lo in range(0, len(jobs), 2000):
            part = jobs[lo:lo + 2000]
            want = [reference(j)[0] for j in part]
            looked += len(part)
            for w in want:
                given[w[0]] = given.get(w[0], 0) + 1
            for name, cmd in drivers:
                got, ended = run(cmd, part)
                if ended:
                    wrong += 1
                    print("FAIL  %s, %s, from file %d: %s" % (name, what, lo, ended))
                for i, (w, g) in enumerate(zip(want, got)):
                    if w != g:
                        wrong += 1
                        if wrong <= 20:
                            print("FAIL  %s, %s, file %d: %s, and it's %s%s" % (name, what, lo + i, (*g[:2], g[2][:200]), w[:3], "" if g[3] == w[3] else " (other records)"))
    for why, (n, _) in WHY.items():
        if not given.get(n) and why != "READ":      # (need() has every byte here)
            wrong += 1
            print("FAIL  no file was refused with %s" % why)
    print("gate: %s; %d files, %d of them whole, %d wrong" % (" ".join(n for n, _ in drivers), looked, given.get(0, 0), wrong))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
