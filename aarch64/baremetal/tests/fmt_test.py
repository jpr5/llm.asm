#!/usr/bin/env python3
"""fmt_test.py -- the bare-metal images' number formatting and exp
(platform/fmt.s, x86/baremetal/platform/fmt.asm) against the Go server's own
(server/fmtref_test.go, the same strconv and encoding/json calls and
exactExp): float32 embedding values ('g', shortest), JSON float64 values and
exp bits, on edge cases and random values, line for line.

    fmt_test.py --bin DRIVER [--run "qemu-aarch64 -cpu max"] [--n N] [--seed S]
"""
import argparse
import os
import random
import shlex
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def f32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f64(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def cases(n, seed):
    rng = random.Random(seed)
    out = []
    # float32: edges, every power of two and of ten, neighbours, then random
    e32 = [0, 0x80000000, 1, 2, 0x007fffff, 0x00800000, 0x7f7fffff, 0x3f800000, 0xbf800000,
           0x7f800000, 0xff800000, 0x7fc00000, f32(0.1), f32(1e-4), f32(1e-5), f32(9.999999e-5),
           f32(1e6), f32(999999.94), f32(1e21), f32(1e-45), f32(3.4028235e38), f32(16777216.0)]
    for e in range(-149, 128):
        b = f32(2.0 ** e) if e >= -126 else 1 << (e + 149)
        e32 += [b, b + 1, b - 1 if b else 0]
    for k in range(-45, 39):
        b = f32(float("1e%d" % k))
        e32 += [b, b + 1, max(b - 1, 0)]
    out += [(0, b & 0xffffffff) for b in e32]
    out += [(0, rng.getrandbits(32)) for _ in range(n)]
    out += [(0, f32(rng.uniform(-1, 1))) for _ in range(n)]
    out += [(0, f32(rng.gauss(0, 0.05))) for _ in range(n)]
    # float64
    e64 = [0, 1 << 63, 1, 0x000fffffffffffff, 0x0010000000000000, 0x7fefffffffffffff, f64(1.0), f64(0.5),
           f64(1e-6), f64(9.99999999999e-7), f64(1e21), f64(9.999999999999999e20), f64(5e-324),
           f64(0.1), f64(1 / 3), f64(2 / 3), 0x7ff0000000000000, 0xfff0000000000000, 0x7ff8000000000000]
    for e in range(-1074, 1024, 3):
        b = f64(2.0 ** e) if e >= -1022 else 1 << (e + 1074)
        e64 += [b, b + 1, max(b - 1, 0)]
    for k in range(-323, 309, 2):
        b = f64(float("1e%d" % k))
        e64 += [b, b + 1, max(b - 1, 0)]
    out += [(1, b) for b in e64]
    out += [(1, rng.getrandbits(64)) for _ in range(n)]
    out += [(1, f64(1 / (1 + 2.718281828459045 ** rng.uniform(-40, 40)))) for _ in range(n)]
    out += [(1, f64(rng.random())) for _ in range(n)]
    # exp
    ex = [0.0, -0.0, 1.0, -1.0, 7.09782712893383973096e+02, 7.0978271289338399e+02, -7.45133219101941108420e+02,
          -7.4513321910194122e+02, 2.0 ** -28, -(2.0 ** -28), 2.0 ** -29, 1e-300, 708.0, -708.0, -720.0, -740.0]
    out += [(2, f64(x)) for x in ex] + [(2, 0x7ff8000000000000), (2, 0x7ff0000000000000), (2, 0xfff0000000000000)]
    out += [(2, f64(rng.uniform(-60, 60))) for _ in range(n)]
    out += [(2, f64(rng.uniform(-750, 712))) for _ in range(n)]
    out += [(2, f64(rng.uniform(-1, 1) * 2.0 ** rng.randint(-40, 3))) for _ in range(n)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--go", default="go")
    a = ap.parse_args()
    cs = cases(a.n, a.seed)
    data = b"".join(struct.pack("<BQ", op, v & 0xffffffffffffffff) for op, v in cs)
    with tempfile.TemporaryDirectory() as tmp:
        inp, ref = os.path.join(tmp, "in.bin"), os.path.join(tmp, "ref.txt")
        open(inp, "wb").write(data)
        env = dict(os.environ, FMT_REF_IN=inp, FMT_REF_OUT=ref)
        r = subprocess.run([a.go, "test", "-count=1", "-run", "^TestFmtRef$", "."], cwd=os.path.join(ROOT, "server"),
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            sys.exit("the Go reference failed:\n" + r.stdout.decode(errors="replace")[-2000:])
        want = open(ref, "rb").read().split(b"\n")
        got = []
        step = 9 * 1000000                       # the driver's buffer: 2,000,000 records
        for i in range(0, len(data), step):
            out = subprocess.run(shlex.split(a.run) + [a.bin], input=data[i:i + step], stdout=subprocess.PIPE,
                                 check=True).stdout
            got += out.split(b"\n")[:-1]
        got.append(b"")
    names = {0: "float32 'g'", 1: "JSON float64", 2: "exp bits"}
    bad = 0
    for (op, v), w, g in zip(cs, want, got):
        if w != g:
            bad += 1
            if bad <= 20:
                print("FAIL %s of %#x: want %s, got %s" % (names[op], v, w.decode(), g.decode()))
    if len(got) != len(want):
        print("FAIL %d lines from the driver, %d from the reference" % (len(got), len(want)))
        bad += 1
    for op in names:
        print("%s: %d values" % (names[op], sum(1 for c in cs if c[0] == op)))
    print("fmt: %s" % ("all equal" if not bad else "%d differ" % bad))
    sys.exit(1 if bad else 0)


main()
