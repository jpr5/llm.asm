#!/usr/bin/env python3
"""sha256_test.py -- platform/sha256.s and sha256.asm against the official
vectors and hashlib.

  sha256_test.py --bin build/x86/bm/sha256_drv [--run "qemu-x86_64 -cpu max"] [--need-hw]

The FIPS 180-4 example messages (NIST), one million 'a's, every length from
0 to 300, and random lengths up to 100,000 bytes in random pieces: each with
the plain instructions and with the CPU's SHA instructions where it has them
(--need-hw: fail when it has none).
"""
import argparse
import hashlib
import random
import shlex
import struct
import subprocess
import sys

NIST = [
    (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
    (b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
     "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
    (b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
     "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"),
    (b"a" * 1000000, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--need-hw", action="store_true")
    a = ap.parse_args()
    rng = random.Random(1)
    cases = [(m, 0, h) for m, h in NIST] + [(m, s, h) for m, h in NIST[1:] for s in (1, 7, 64)]
    cases += [(rng.randbytes(n), 0, None) for n in range(301)]
    cases += [(rng.randbytes(rng.randrange(100000)), rng.choice((0, 1, 4, 63, 64, 65, 1000, 8192)), None) for _ in range(60)]
    data, want = b"", []
    for mode in (0, 1):                     # what the CPU has, then plain
        for m, step, h in cases:
            data += struct.pack("<III", len(m), step, mode) + m
            want.append(bytes.fromhex(h) if h else hashlib.sha256(m).digest())
    out = subprocess.run(shlex.split(a.run) + [a.bin], input=data, stdout=subprocess.PIPE, check=True).stdout
    got = [out[i:i + 36] for i in range(0, len(out), 36)]
    bad = [i for i in range(len(want)) if i >= len(got) or got[i][:32] != want[i]]
    hw = struct.unpack("<I", got[0][32:])[0] == 2
    print("%d messages (%d official), twice: %d wrong; the CPU's SHA instructions: %s"
          % (len(cases), len(NIST), len(bad), "used" if hw else "none here"))
    plain = all(struct.unpack("<I", g[32:])[0] == 1 for g in got[len(cases):])
    return 1 if bad or len(got) != len(want) or not plain or (a.need_hw and not hw) else 0


if __name__ == "__main__":
    sys.exit(main())
