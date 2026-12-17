#!/usr/bin/env python3
"""prof.py -- the report of a tieops launch profile (TIE_PROF=PATH).

  prof.py TIEOPS PROFILE [--skip N] [--top N] [--runs]

TIEOPS is the binary that wrote PROFILE (its symbols name the kernels).
PROFILE holds one 16-byte record per launch (gpu/bm/runtime/ops/encoders/qmd3.asm): u32
kernel address, u16 op, u8 graph (kind | dynamic << 1), u8 first launch of
a segment, u32 ns, u32 graph run. A launch's time runs from the end of the
launch before it in its graph (or the start of its segment) to its end: the
GPU's semaphore timestamps, so it includes the launch's own start-up.

Report, per graph class (prompt chunk, decode step, other): the runs, the
mean time per run, then per kernel and per op the launches per run, the
time per run and its share. --skip N drops each class's first N runs (a
warm-up); --runs lists every run's total.
"""
import collections
import struct
import sys

OPS = ["-", "embed", "norm", "matmul", "rope_kv", "attention", "swiglu", "argmax", "last_row", "quant",
       "conv_l2", "delta", "gated_norm", "ffn_glu"]
CLASS = {0: "decode step", 1: "persistent batch", 2: "one-row graph", 3: "prompt chunk"}


def elf_symbols(path):
    """{address: name} of an ELF64's function and object symbols (and NOTYPE labels)."""
    d = open(path, "rb").read()
    assert d[:4] == b"\x7fELF" and d[4] == 2, "an ELF64 binary"
    shoff, = struct.unpack_from("<Q", d, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", d, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize) for i in range(shnum)]
    out = {}
    for s in secs:
        if s[1] != 2:                   # SHT_SYMTAB
            continue
        off, size, link, ent = s[4], s[5], s[6], s[9]
        stroff = secs[link][4]
        for k in range(size // ent):
            name, info, other, shndx, value, sz = struct.unpack_from("<IBBHQQ", d, off + k * ent)
            if not name or shndx == 0 or (info & 15) not in (0, 1, 2):
                continue
            e = d.index(b"\0", stroff + name)
            nm = d[stroff + name:e].decode()
            if nm.startswith(".") or "." in nm:
                continue
            out.setdefault(value & 0xFFFFFFFF, nm)
    return out


def main():
    a = sys.argv[1:]
    skip, top, runs = 0, 40, False
    if "--skip" in a:
        i = a.index("--skip"); skip = int(a[i + 1]); del a[i:i + 2]
    if "--top" in a:
        i = a.index("--top"); top = int(a[i + 1]); del a[i:i + 2]
    if "--runs" in a:
        a.remove("--runs"); runs = True
    if len(a) != 2:
        print(__doc__)
        return 2
    syms = elf_symbols(a[0])
    raw = open(a[1], "rb").read()
    recs = [struct.unpack_from("<IHBBII", raw, i) for i in range(0, len(raw) - 15, 16)]
    by = collections.defaultdict(list)          # class -> [(run, recs)]
    cur = None
    for k, op, g, seg, ns, run in recs:
        if cur is None or cur[0] != run:
            cur = (run, [])
            by[g].append(cur)
        cur[1].append((k, op, seg, ns))
    for g in sorted(by, key=lambda c: (c != 3, c != 0, c)):
        rl = by[g][skip:]
        if not rl:
            continue
        n = len(rl)
        tot = [sum(r[3] for r in recs) for _, recs in rl]
        allt = sum(tot)
        print("== %s: %d runs (after %d skipped), %d launches per run, %.1f us per run (min %.1f, max %.1f)" %
              (CLASS.get(g, g), n, skip, round(sum(len(r) for _, r in rl) / n), allt / n / 1e3,
               min(tot) / 1e3, max(tot) / 1e3))
        bad = sum(1 for _, r in rl for x in r if x[3] in (0, 0xFFFFFFFF))
        if bad:
            print("   (%d launches without a usable time: 0 or past 4.29 s)" % bad)
        if runs:
            print("   runs (us):", " ".join("%.1f" % (t / 1e3) for t in tot))
        kt = collections.defaultdict(lambda: [0, 0, None])
        ot = collections.defaultdict(lambda: [0, 0])
        for _, recs_ in rl:
            for k, op, seg, ns in recs_:
                e = kt[k]; e[0] += 1; e[1] += ns; e[2] = op
                o = ot[op]; o[0] += 1; o[1] += ns
        print("   %-34s %-10s %8s %11s %9s %6s" % ("kernel", "op", "launches", "us/run", "us/launch", "share"))
        for k, (cnt, ns, op) in sorted(kt.items(), key=lambda kv: -kv[1][1])[:top]:
            print("   %-34s %-10s %8.1f %11.1f %9.2f %5.1f%%" % (syms.get(k, "0x%x" % k)[:34], OPS[op] if op < len(OPS) else op,
                                                            cnt / n, ns / n / 1e3, ns / cnt / 1e3, 100.0 * ns / allt))
        print("   %-34s %8s %11s %6s" % ("op", "launches", "us/run", "share"))
        for op, (cnt, ns) in sorted(ot.items(), key=lambda kv: -kv[1][1]):
            print("   %-34s %8.1f %11.1f %5.1f%%" % (OPS[op] if op < len(OPS) else op, cnt / n, ns / n / 1e3, 100.0 * ns / allt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
