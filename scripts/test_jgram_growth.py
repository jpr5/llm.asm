#!/usr/bin/env python3
"""test_jgram_growth.py --bin PROGRAM [--run CMD] [--only WORD] [--show]
How the grammar's work grows with what was sent: schemas, functions, patterns and answers of a shape, each at a quarter, half and
all of the largest size, through the test program (scripts/test_jgram.py's).  Its own processor time is counted, not the clock's, so
that a busy machine changes little.  Red where four times the text takes far more than four times the time (a square takes
sixteen), or where the largest takes longer than an engine may keep its other requests waiting.
make test-jgram-x86 and -a64 run it.  Another shape: a function in COMPILED, REFUSED, TOOLS or ANSWERS."""
import argparse
import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jgram_ref as R                                   # noqa: E402
import test_jgram as T                                  # noqa: E402

FULL = 131072 - 64          # MAX_SCHEMA, and room for a shape's last piece
LONG = 0.5                  # seconds of processor time that the largest may take
STEEP = 9.0                 # what four times the size may take at most, times what one took: 4 is even, 16 a square
SMALL = 0.02                # below that nothing is compared: a square that ends there keeps nobody waiting (and errors inside each other are one, up to MAX_AGAIN)


def many(size, start, end, piece, sep=b","):
    """start piece(0) , piece(1) .. end, as many as fit"""
    out, n, i = [start], len(start) + len(end), 0
    while True:
        p = piece(i)
        if n + len(p) + 1 > size:
            break
        out += [sep, p] if i else [p]
        n += len(p) + 1
        i += 1
    return b"".join(out) + end


def inside(size, start, core, end, most=28):
    """start start .. core .. end end: as deep as a schema may be, and the core as large as the size leaves"""
    return start * most + core(size - most * (len(start) + len(end))) + end * most


def of(size, most):
    """as many of `most` as the size is of the largest"""
    return max(size * most // FULL, 1)


def listed(start, end, count, piece, sep=b","):
    return start + sep.join(piece(i) for i in range(count)) + end


W = b"a" * 100
COMPILED = {                # shapes that compile, each up to one of the compiler's limits
    "names in a value that nobody reads": lambda s: many(s, b'{"default":{', b"}}", lambda i: b'"k%d":0' % i),
    "names alike for long, in a value that nobody reads": lambda s: many(s, b'{"default":{', b"}}", lambda i: b'"%s%d":0' % (W, i)),
    "values of enum": lambda s: listed(b'{"enum":[', b"]}", of(s, 1024), lambda i: b'"%s%04d"' % (W, i)),
    "values of enum, the last first": lambda s: listed(b'{"enum":[', b"]}", of(s, 1024), lambda i: b'"%s%04d"' % (W, 9999 - i)),
    "values of enum, each the start of the next": lambda s: listed(b'{"enum":[', b"]}", of(s, 500), lambda i: b'"%s"' % (b"a" * i)),
    "values of enum, all one": lambda s: listed(b'{"enum":[', b"]}", of(s, 1024), lambda i: b'"%s"' % W),
    "values of enum, numbers": lambda s: listed(b'{"enum":[', b"]}", of(s, 1024), lambda i: b"%d.%d5" % (10 ** 9 + i, i)),
    "values of enum that a pattern judges": lambda s: listed(b'{"type":"string","pattern":"^(a|aa|aaa)*[0-9]+$","enum":[', b"]}", of(s, 1024), lambda i: b'"%s%04d"' % (W, i)),
    "one long value": lambda s: b'{"const":"%s"}' % (b"a" * (s - 20)),
    "one long value, escaped": lambda s: b'{"const":"%s"}' % (b"\\u0061" * ((s - 20) // 6)),
    "one long name": lambda s: b'{"type":"object","properties":{"%s":{}}}' % (b"a" * (s - 60)),
    "one long number": lambda s: b'{"const":%s}' % (b"1" * (s - 20)),
    "a long description": lambda s: b'{"description":"%s","type":"string"}' % (b"a" * (s - 60)),
    "white space": lambda s: b'{%s"type":"string"}' % (b" " * (s - 60)),
    "required, one name again and again": lambda s: many(s, b'{"type":"object","properties":{"a":{}},"required":[', b"]}", lambda i: b'"a"'),
    "required, the last first": lambda s: listed(b'{"type":"object","properties":{', b"}," + many(s // 2, b'"required":[', b"]}", lambda i: b'"%s%d"' % (W, 163 - i % 64)), 64, lambda i: b'"%s%d":{}' % (W, 100 + i)),
    "objects of 64 long names": lambda s: listed(b'{"type":"object","properties":{', b"}}", 64, lambda i: b'"%s%d":{}' % (b"n" * (s // 64 - 20), i)),
    "objects in objects": lambda s: listed(b'{"type":"object","properties":{', b"}}", of(s, 64), lambda i: b'"o%d":%s' % (i, listed(
        b'{"type":"object","properties":{', b"}}", 60, lambda j: b'"p%d":{"type":"integer"}' % j))),
    "branches of every type": lambda s: b'{"anyOf":[%s,%s,{"type":"array","items":{"$ref":"#/$defs/a"}},{"type":"integer"},{"type":"null"}],"$defs":{"a":%s}}' % (
        listed(b'{"type":"object","properties":{', b"}}", of(s, 64), lambda j: b'"%s%d":{"type":"integer"}' % (W, j)), *2 * [listed(b'{"enum":[', b"]}", of(s, 400), lambda i: b'"%s%d"' % (W, i))]),
    "definitions, one after the other": lambda s: listed(b'{"$ref":"#/$defs/d0","$defs":{', b',"z":{}}}', of(s, 28), lambda i: b'"d%d":{"type":"object","properties":{"%s":{"$ref":"#/$defs/%s"}}}' % (
        i, b"p" * 4000, b"d%d" % (i + 1) if i + 1 < of(s, 28) else b"z")),
    "definitions with long names": lambda s: listed(b'{"$ref":"#/$defs/%s0","$defs":{' % (b"d" * 500), b"}}", of(s, 120), lambda i: b'"%s%d":{"type":"object","properties":{"a":{"$ref":"#/$defs/%s%d"}}}' % (
        b"d" * 500, i, b"d" * 500, (i + 1) % 25)),
    "references to one definition": lambda s: listed(b'{"$defs":{"%s":{"type":"object","properties":{"x":{"type":"string"}}}},"type":"object","properties":{' % (b"a" * 1500), b"}}", of(s, 64),
                                                     lambda i: b'"p%d":{"$ref":"#/$defs/%s"}' % (i, b"a" * 1500)),
    "a definition with an escaped name": lambda s: b'{"$ref":"#/$defs/%s","$defs":{"%s":{"type":"null"}}}' % (b"%61" * (s // 5), b"a" * (s // 5)),
    "schemas inside each other": lambda s: inside(s, b'{"type":"array","items":', lambda r: listed(b'{"enum":[', b"]}", of(s, 1000), lambda i: b'"%s%d"' % (W, i)), b"}", 25),
    "schemas inside each other, the words behind them": lambda s: inside(s, b'{"items":', lambda r: listed(b'{"enum":[', b"]}", of(s, 1000), lambda i: b'"%s%d"' % (W, i)), b',"type":"array"}', 25),
    "patterns": lambda s: listed(b'{"type":"object","properties":{', b"}}", of(s, 64), lambda i: b'"p%d":{"type":"string","pattern":"^((a|b){1,2}[c-f]*(gh|i?){0,3}){0,3}$"}' % i),
    "one long class": lambda s: b'{"type":"string","pattern":"^[%s]$"}' % (b"ab" * ((s - 60) // 2)),
    "groups of nothing": lambda s: b'{"type":"string","pattern":"^%sa$"}' % (b"()" * ((s - 60) // 2)),
}
REFUSED = {                 # and shapes that are read to the end, or nearly, and refused
    "unknown words": lambda s: many(s, b"{", b"}", lambda i: b'"x%d":1' % i),
    "unknown words, alike for long": lambda s: many(s, b"{", b"}", lambda i: b'"%s%d":1' % (W, i)),
    "unknown words, escaped": lambda s: many(s, b"{", b"}", lambda i: b'"\\u0061%d":1' % i),
    "names in const": lambda s: many(s, b'{"const":{', b"}}", lambda i: b'"k%d":0' % i),
    "values of enum, too many": lambda s: many(s, b'{"enum":[', b"]}", lambda i: b'"v%d"' % i),
    "values of enum that the type refuses": lambda s: listed(b'{"type":"string","enum":[', b"]}", of(s, 1024), lambda i: b"%d" % (10 ** 90 + i)),
    "required, unknown": lambda s: many(s, b'{"type":"object","properties":{"a":{}},"required":["a",', b"]}", lambda i: b'"r%d"' % i),
    "types": lambda s: many(s, b'{"type":[', b"]}", lambda i: b'"string"'),
    "one long pattern": lambda s: b'{"type":"string","pattern":"^%s$"}' % (b"a" * (s - 60)),
    "one long choice": lambda s: b'{"type":"string","pattern":"^(%s)$"}' % (b"a|" * ((s - 60) // 2)),
    "groups inside each other, copied": lambda s: listed(b'{"type":"object","properties":{', b"}}", of(s, 64), lambda i: b'"p%d":{"type":"string","pattern":"^%sa%s$"}' % (i, b"(" * 12, b"?){0,2}" * 12)),
}


def functions(count, name, schema, form):
    return form([(name(i), schema(i), 0) for i in range(count)], "auto", True, False)


EVERY = {f.__name__ if hasattr(f, "__name__") else " ".join([f.func.__name__, *map(str, f.keywords.values())]): f for f in T.FORMS}
TOOLS = {"functions, %s" % n[5:]: (lambda s, f=f: functions(of(s, 100), lambda i: b"%s%d" % (b"f" * 50, 199 - i), lambda i: listed(
    b'{"type":"object","properties":{', b"}}", 20, lambda j: b'"p%d":{"type":"string"}' % (50 - j)), f)) for n, f in EVERY.items()}
TOOLS.update({"64 properties of functions, %s" % n[5:]: (lambda s, f=f: functions(8, lambda i: b"f%d" % i, lambda i: listed(
    b'{"type":"object","properties":{', b"}}", of(s, 64), lambda j: b'"p%s%d":{"type":["string","null"],"enum":["a%s%d",null]}' % (b"n" * 80, 99 - j, W, j)), f)) for n, f in EVERY.items()})
TOOLS["errors that give way"] = lambda s: functions(4, lambda i: b"f%d" % i, lambda i: listed(b'{"type":"object","properties":{', b"}}", of(s, 64), lambda j: b'"%s%d":{"minLength":-1}' % (b"q" * 400, j)), R.form_json)
TOOLS["errors inside each other"] = lambda s: functions(4, lambda i: b"f%d" % i, lambda i: inside(s // 4 - 60, b'{"type":["array","string"],"minLength":-1,"items":', lambda r: listed(
    b'{"type":"object","required":7,"properties":{', b"}}", of(s, 64), lambda j: b'"%s%d":{}' % (b"q" * 1500, j)), b"}", 25), R.form_json)

ANY = b'{"type":"object"}'
ANSWERS = {                 # a schema, and an answer to it as long as wanted
    "a text": (b'{"type":"string"}', lambda s: b'"%s"' % (b"a" * s)),
    "a text of escapes": (b'{"type":"string"}', lambda s: b'"%s"' % (b"\\u00e9" * (s // 6))),
    "a text with a limit": (b'{"type":"string","maxLength":%d}' % (1 << 20), lambda s: b'"%s"' % (b"a" * s)),
    "a text with a pattern": (b'{"type":"string","pattern":"^(a|b|ab|ba|aab)*(a|ab)*$"}', lambda s: b'"%s"' % (b"ab" * (s // 2))),
    "any object, many names": (ANY, lambda s: many(s, b"{", b"}", lambda i: b'"k%d":[1,{"a":null}]' % i)),
    "any object, white space": (ANY, lambda s: many(s, b"{", b"}", lambda i: b'"k%d": 1' % i, b", ")),
    "a list of values of enum": (b'{"type":"array","items":{"enum":[%s]}}' % b",".join(b'"%s%d"' % (W, i) for i in range(1000)), lambda s: many(s, b"[", b"]", lambda i: b'"%s%d"' % (W, i % 1000))),
    "a list of objects of 64 properties": (b'{"type":"array","items":{"type":"object","properties":{%s}}}' % b",".join(b'"%s%d":{"type":"integer"}' % (W, i) for i in range(64)),
                                           lambda s: many(s, b"[", b"]", lambda i: b'{"%s%d":1,"%s%d":2}' % (W, i % 63, W, 63))),
    "a list of numbers": (b'{"type":"array","items":{"type":"number","minimum":-1000000}}', lambda s: many(s, b"[", b"]", lambda i: b"%d.25" % i)),
}


class Other(Exception):
    """a shape that isn't taken as it says, so its times say nothing"""


class Program(T.Bin):
    def busy(self):
        """nanoseconds of processor time that it has had"""
        with open("/proc/%d/schedstat" % self.p.pid) as f:
            return int(f.read().split()[0])

    def took(self, what):
        """-> the least of three, in seconds (a busy machine's caches), and what it answered"""
        best = None
        for _ in range(3):
            t = self.busy()
            said = what()
            t = (self.busy() - t) / 1e9
            best = t if best is None else min(best, t)
            if best < SMALL / 20:
                break
        return best, said


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--show", action="store_true", help="each shape's times, not only the slowest")
    a = ap.parse_args()
    if not os.path.exists("/proc/self/schedstat"):
        sys.exit("test_jgram_growth.py: this needs Linux, which says how long a program has run (/proc/PID/schedstat)")
    b = Program(a.run.split() + [a.bin])
    voc, extra = T.tools_vocab(T.synth_vocab(random.Random(1))[0])
    if b.vocab(voc, extra):
        sys.exit("test_jgram_growth.py: the vocabulary is refused")
    bad, rows = 0, []

    def judge(name, what):
        """what(size) -> seconds, words"""
        nonlocal bad
        if a.only not in name:
            return
        try:
            times = [what(FULL // d) for d in (4, 2, 1)]
        except Other as e:
            print("FAIL %-62s %s" % (name, e))
            bad += 1
            return
        (t1, _), (_, _), (t4, said) = times
        steep = t4 / max(t1, SMALL / 4) if t4 > SMALL else 0
        wrong = t4 > LONG or steep > STEEP
        bad += wrong
        rows.append((t4, name))
        if wrong or a.show:
            print("%s %-62s %s ms%s  %s" % ("FAIL" if wrong else "ok  ", name, " ".join("%8.2f" % (t * 1e3) for t, _ in times), ", %.1f times" % steep if steep else "", said), flush=True)

    def compiled(kind, make, taken=True):
        def go(size):
            text = make(size)
            t, said = b.took(lambda: b.compile(kind, text))
            if (said is None) != taken:
                raise Other("%d bytes: %s" % (len(text), said or "compiled"))
            mask = 0.0
            if said is None:                            # (and the first answer's mask, which looks at every way to begin)
                b.reset()
                mask = min(struct.unpack("<Q", b.req(b"T", struct.pack("<I", 3)))[0] for _ in range(3)) / 1e9
            return max(t, mask), "%d bytes: %s" % (len(text), said or "compiled, a mask in %.2f ms" % (mask * 1e3))
        return go

    for name, make in COMPILED.items():
        judge(name, compiled(2, make))
    for name, make in REFUSED.items():
        judge(name + " (refused)", compiled(2, make, False))
    for name, make in TOOLS.items():
        judge(name, compiled(3, make))
    for name, (schema, make) in ANSWERS.items():
        said = b.compile(2, schema)
        if said is not None:
            print("FAIL the answers' schema, %s: %s" % (name, said))
            bad += 1
            continue

        def read(size):
            text = make(size)

            def go():
                b.reset()
                return b.feed(text)
            t, (got, _, _) = b.took(go)
            if got != len(text):
                raise Other("the answer ends at %d of %d bytes" % (got, len(text)))
            return t, "%d bytes read" % got
        judge("answer: " + name, read)
    b.close()
    if not rows:
        sys.exit("test_jgram_growth.py: no shape has %r in its name" % a.only)
    rows.sort(reverse=True)
    print("%d shapes, the slowest %.1f ms (%s): %s" % (len(rows), rows[0][0] * 1e3, rows[0][1], "%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
