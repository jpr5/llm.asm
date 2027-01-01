#!/usr/bin/env python3
"""test_driver_input.py [NAME=PROGRAM ...] [--run "qemu-aarch64"] -- the test programs in assembly take no case that is larger than
their room for it.

They get their cases from scripts, and those make them of a model's vocabulary or of numbers from a command line. Each program gets
cases that say too much or end too early: it has to end with the status for that (test_in.inc), not with a fault and not as if
nothing were wrong. What they do with good cases, their own tests show. Without a program it only looks that every test program
that reads its stdin is in the lists here (make test-driver-input-x86, test-driver-input-a64)."""
import argparse
import glob
import os
import re
import shlex
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LARGE, SHORT = 3, 4         # test_in.inc
u16, u32, u64 = (lambda *v: struct.pack("<%dH" % len(v), *v)), (lambda *v: struct.pack("<%dI" % len(v), *v)), (lambda *v: struct.pack("<%dQ" % len(v), *v))


def frame(op, payload, said=None):
    return op + u32(len(payload) if said is None else said) + payload


def words(n, ask, *tokens, more=b""):
    return frame(b"V", u32(n, ask, 0, 0, 0, 0, 0, 0) + b"".join(u16(len(t)) + t for t in tokens) + more)


ROOM = 8 << 20
GRAMMAR = [
    ("nothing at all", b"", 0), ("half a head", b"V\1\0", SHORT), ("half a request", frame(b"F", b"ab", 9), SHORT),
    ("a request larger than the room", frame(b"F", bytes(ROOM + 1)), LARGE), ("the largest number", frame(b"F", bytes(64), 0xffffffff), LARGE),
    ("a vocabulary without its head", frame(b"V", bytes(31)), LARGE), ("a schema without its kind", frame(b"C", bytes(3)), LARGE), ("a token without its number", frame(b"K", b""), LARGE),
    ("more tokens than a mask has room for", words(524225, 0, *[b""] * 524225), LARGE), ("more tokens than the largest vocabulary", words(0xffffffff, 0), LARGE),
    ("more to be answered than there are", words(2, 3, b"a", b"b"), LARGE), ("fewer tokens than it says", words(3, 3, b"a", b"b"), LARGE),
    ("a token longer than the request", frame(b"V", u32(1, 1, 0, 0, 0, 0, 0, 0) + u16(65535) + b"a"), LARGE), ("half a length at the end", words(2, 2, b"a", more=b"\1"), LARGE),
    ("more behind the last token", words(1, 1, b"a", more=b"abc"), LARGE),
]


def matrix(widest, batch, head, room=1 << 25, row=lambda k: k // 2 + k // 16):
    """the drivers of the kernels for several tokens: M, K, n and what is behind them (head)"""
    def ask(m, k, n=1, split=0, data=b"", **more):
        return u64(*head(m, k, n, split, **more)) + data
    out = 1 << 18
    rows = room // row(widest) + 1
    return [
        ("half a head", ask(1, 32)[:20], SHORT), ("no numbers", ask(1, 32), SHORT), ("no matrix", ask(1, 32, data=bytes(4 * 32)), SHORT),
        ("rows wider than the room", ask(1, widest + 32, data=bytes(4 * (widest + 32))), LARGE), ("no width", ask(1, 0), LARGE), ("a width in half a block", ask(1, 33), LARGE),
        ("no token", ask(1, 32, n=0), LARGE), ("a token too many", ask(1, 32, n=batch + 1), LARGE), ("more results than the room", ask(out // 2 + 1, 32, n=2), LARGE),
        ("a product that wraps", ask(1 << 63, 32, n=2), LARGE), ("a width that wraps", ask(1, 1 << 62), LARGE), ("a split behind the end", ask(1, 32, split=2), LARGE),
        ("a matrix larger than the room", ask(rows, widest, data=bytes(4 * widest)), LARGE),
    ]


def simple(m, k, split=0, kind=1, data=b""):
    return u64(m, k, split, kind) + data


Q4 = [
    ("half a head", bytes(31), SHORT), ("no numbers", simple(1, 32), SHORT), ("no matrix", simple(1, 32, data=bytes(128)), SHORT),
    ("rows wider than the room", simple(1, 16384 + 32, data=bytes(4 * 16416)), LARGE), ("no width", simple(1, 0), LARGE), ("a width in half a block", simple(1, 33), LARGE),
    ("more rows than results", simple(65537, 32), LARGE), ("more numbers than the room", simple(65536, 96), LARGE), ("a split behind the end", simple(1, 32, 2), LARGE),
    ("a width that wraps", simple(1, 1 << 62), LARGE), ("rows that wrap", simple(1 << 59, 32), LARGE),
]
GUESS = [
    ("nothing at all", b"", 0), ("half a request", bytes(23), SHORT), ("one request too many", u32(0, 16, 1, 64, 1, 0, 7), LARGE), ("the largest request", u32(1, 0xffffffff, 1, 0, 0, 0), LARGE),
    ("more ids than the room", u32(0, 0, 65537, 64, 1, 0) + bytes(4 * 65537), LARGE), ("a number of ids that wraps", u32(0, 0, 0x40000001, 64, 1, 0, 7), LARGE),
    ("fewer ids than it says", u32(0, 0, 10, 64, 1, 0) + bytes(20), SHORT),
]


def talk(messages, texts=b"", kind=0, count=None, size=None):
    """chat_drv's case: kind, flags, how many messages, ids and date, {role, bytes} of each, the texts"""
    body = u64(kind, 0, len(messages) if count is None else count) + bytes(56) + b"".join(u64(*m) for m in messages) + texts
    return u64(len(body) if size is None else size) + body


CHAT = [
    ("nothing at all", b"", 0), ("half a length", bytes(5), SHORT), ("half a case", talk([(1, 2)], b"ab", size=200), SHORT), ("a case larger than the room", talk([], bytes(4 << 20)), LARGE),
    ("a case without its head", u64(79) + bytes(79), LARGE), ("the largest case", talk([], size=(1 << 64) - 1), LARGE), ("a message too many", talk([(1, 0)] * 4097), LARGE),
    ("fewer messages than it says", talk([(1, 0)], count=2), LARGE), ("a text longer than the case", talk([(1, 9)], b"ab"), LARGE), ("a text that wraps", talk([(1, 1), (1, (1 << 64) - 1)], b"ab"), LARGE),
    ("a reply of no token", talk([], kind=256), LARGE),
]
HASH = [("nothing at all", b"", 0), ("fewer bytes than it says", u32(100, 0, 0) + bytes(99), LARGE), ("the largest length", u32(0xffffffff, 7, 0) + bytes(9), LARGE)]
TEXT = [("nothing at all", b"", 0), ("a token longer than the rest", u32(0, 1, 5) + b"abcd", LARGE), ("fewer tokens than it says", u32(0, 2, 1) + b"a", LARGE),
        ("half a length", u32(1, 2, 1) + b"a" + b"\1\0", LARGE), ("the largest length", u32(1, 1, 0xffffffff) + b"a", LARGE)]

VECTORS = [
    ("nothing at all", b"", SHORT), ("half a head", bytes(23), SHORT), ("no matrix", u64(256, 1, 1), SHORT), ("vectors that end early", u64(256, 1, 1) + bytes(144 + 1023), SHORT),
    ("no width", u64(0, 1, 1), LARGE), ("a width in half a block", u64(128, 1, 1) + bytes(4096), LARGE), ("rows wider than a model's", u64(32768 + 256, 1, 1), LARGE), ("a width that wraps", u64(1 << 62, 1, 1), LARGE),
    ("no vector", u64(256, 1, 0) + bytes(4096), LARGE), ("a vector too many", u64(256, 1, 129) + bytes(1 << 20), LARGE), ("more results than the room", u64(256, 2049, 128) + bytes(7 << 20), LARGE),
    ("a matrix larger than its copy", u64(32768, 228, 1) + bytes(7 << 20), LARGE), ("rows that wrap", u64(256, 1 << 60, 16), LARGE),
]

# name: (its sources, its cases)
TABLE = {
    "jgram": (("01-qwen3-inference/test_jgram.asm", "aarch64/tests/jgram_test.s"), GRAMMAR),
    "q4": (("01-qwen3-inference/test_q4.asm",), Q4),
    "q4kf": (("01-qwen3-inference/test_q4kf.asm",), matrix(16384, 128, lambda m, k, n, split, nf=0: (m, k, n, nf, split, 0)) + [("more fast tokens than tokens", u64(1, 32, 1, 2, 0, 0), LARGE)]),
    "q8f": (("01-qwen3-inference/test_q8f.asm",), matrix(16384, 128, lambda m, k, n, split: (m, k, n, 1, split, 0, 0), row=lambda k: k + k // 16)),
    "q8b": (("01-qwen3-inference/test_q8b.asm",), matrix(32768, 128, lambda m, k, n, split: (m, k, n, 1, split, 0), row=lambda k: k + k // 16)),
    "guess": (("01-qwen3-inference/test_guess.asm", "aarch64/tests/guess_test.s"), GUESS),
    "chat": (("x86/baremetal/tests/chat_drv.asm", "aarch64/baremetal/tests/chat_drv.s"), CHAT),
    "sha256": (("x86/baremetal/tests/sha256_drv.asm", "aarch64/baremetal/tests/sha256_drv.s"), HASH),
    "text": (("x86/baremetal/tests/text_drv.asm", "aarch64/baremetal/tests/text_drv.s"), TEXT),
    **{"q4" + n: (("aarch64/tests/kt_q4%s.s" % n, "aarch64/tests/kt_q4k_in.inc"), VECTORS) for n in ("kb", "kp", "kpm", "kq")},
}
# those that take no length from their input
OTHERS = {
    "01-qwen3-inference/test_math.asm": "one block of a fixed size",
    "aarch64/test_math.s": "one block of a fixed size",
    "aarch64/tests/kt_x86.asm": "reads up to the room's end and refuses more; the numbers in its records are taken as they are, and only gen_golden.py writes those, from shapes of its own",
    "aarch64/tests/kt_a64.s": "the same",
    "tests/exact/drv/kx_x86.asm": "the same, with tests/exact's own vectors",
    "tests/exact/drv/kx_a64.s": "the same",
    "x86/baremetal/tests/fmt_drv.asm": "whole records of nine bytes, up to the room's end",
    "aarch64/baremetal/tests/fmt_drv.s": "the same",
    "x86/baremetal/tests/clock_drv.asm": "whole records of 56 bytes, up to the room's end",
    "x86/baremetal/tests/hv_mock.asm": "answers of 24 bytes",
    "aarch64/baremetal/tests/hv_mock.s": "the same",
    "aarch64/baremetal/tests/power_scan.s": "one table, up to the room's end; what the table says is what is tested",
    "aarch64/baremetal/tests/pci_scan.s": "puts bytes at the addresses that pci_test.py chose and mapped for them",
}
FOLDERS = ("01-qwen3-inference/test_*.asm", "x86/baremetal/tests/*.asm", "tests/exact/drv/*.asm", "tests/exact/drv/*.s", "aarch64/test_*.s", "aarch64/tests/*.asm", "aarch64/tests/*.s", "aarch64/baremetal/tests/*.s")
READS = re.compile(r"SYS_read\b|\bSYS_READ\b|call\s+test_in\b|bl\s+test_in\b|\bx8, #63\b|xor\s+eax, eax\b(?:.*\n){1,8}?\s+syscall", re.M)


def listed():
    """the test programs that read their stdin, and are in no list or in one that is out of date"""
    bad, known = [], {s for sources, _ in TABLE.values() for s in sources}
    for pattern in FOLDERS:
        found = sorted(glob.glob(os.path.join(ROOT, pattern)))
        bad += [] if found else ["no file is %s" % pattern]
        for path in found:
            name = os.path.relpath(path, ROOT)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            if READS.search(text) and name not in known and name not in OTHERS:
                bad.append("%s reads its input: test_in.inc, and a line in TABLE here" % name)
            if name in known and "test_in.inc" not in text and not name.endswith(".inc"):
                bad.append("%s doesn't use test_in.inc" % name)
    return bad + ["%s isn't there" % n for n in sorted(known | set(OTHERS)) if not os.path.exists(os.path.join(ROOT, n))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("programs", nargs="*", metavar="NAME=PROGRAM")
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    bad = listed()
    for b in bad:
        print("FAIL  " + b)
    n = 0
    for one in a.programs:
        name, _, program = one.partition("=")
        for what, data, want in TABLE[name][1]:
            got = subprocess.run(shlex.split(a.run) + [program], input=data, stdout=subprocess.DEVNULL, timeout=120).returncode
            n += 1
            if got != want:
                bad.append(what)
                print("FAIL  %s: %s: status %d, not %d" % (name, what, got, want))
    print("test_driver_input: %s" % ("%d FAILED" % len(bad) if bad else "ok, %d cases of %d programs" % (n, len(a.programs))))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
