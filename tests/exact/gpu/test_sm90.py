#!/usr/bin/env python3
"""test_sm90.py -- Hopper's build (scripts/gpu/ops_sm90.sh) against Blackwell's (ops_sm120.sh), without a GPU:

  kernels      the dense and the pack's own images: kernel by kernel, the same instructions in the same order with the same stalls,
               scoreboards and waits.  Three forms differ: a load or a store names uniform register 63 where Blackwell's
               names 255, ATOMG.E.INC has another field, and DMUL, DADD and DFMA have a stall and no scoreboard.  What the checks of Blackwell's kernels
               say (audit_sm120.py, test_load_barriers.py) then holds for these
  forms        every word of these and of the Qwen3.5 kernels is one that Hopper has (scripts/gpu/xemu/sm90.py)
  descriptors  a small model's launches as the encoder wrote them: each QMD v04_00's fields, at the bits of
               NVIDIA's clcbc0qmd.h, are those of the v03_00 one it was made from

Needs both builds, nasm, GNU ld, python3 with numpy; x86-64 Linux.  make test-gpu-hopper"""
import bisect
import os
import re
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
import elfimg  # noqa: E402
import sm90  # noqa: E402

GPU = os.path.join(ROOT, "build", "gpu")
DENSE = os.path.join("00-engine", "kernels", "sm86", "dense", "build", "kernels_sm86.o")
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)


def words(path):
    """[(offset, word)] from the first kernel on, but what fills up between two"""
    code, syms = elfimg.load(path)
    first = min(a for s, a in syms.items() if s.split("_k_")[0] in ("q35", "ma") or s.startswith("k_") and a % 256 == 0)
    return [(o, int.from_bytes(code[o:o + 16], "little")) for o in range(first, len(code) - 15, 16)
            if code[o:o + 16] not in (b"\x90" * 16, bytes(16))]


def by_kernel(path):
    """{kernel: its words}: a build may lack one, and then everything behind it lies elsewhere"""
    _, syms = elfimg.load(path)
    at = sorted((a, s) for s, a in syms.items() if re.fullmatch(r"(?:q35_|ma_)?k_\w+", s))
    out, starts = {}, [a for a, _ in at]
    for o, w in words(path):
        out.setdefault(at[bisect.bisect_right(starts, o) - 1][1], []).append(w)
    return out


def as120(w):
    """an SM90 word in Blackwell's form"""
    op = w & 0xfff
    if op == 0x981:
        return w | 0xc0 << 32
    if op == 0x986:
        return w | 0xc0 << 64
    if op == 0x9a8:
        return w & ~(0xfffffff << 64) | (0x99ef1ff << 64) | 1 << 63
    return w


CTRL_AT, F64 = 64 + 41, (0x228, 0x229, 0x22b)      # DMUL, DADD, DFMA


def same(a, b):
    """an SM90 word is Blackwell's, but that binary64 has no scoreboard on Hopper and what comes next waits 10 cycles"""
    if a & 0xfff in F64:
        rest = ~(0x7ff << CTRL_AT)                 # stall, yield, both scoreboards
        return a & rest == b & rest and a >> CTRL_AT & 0x7ff == 0x7fa
    return as120(a) == b


def kernels():
    for name, path in (("upstream's dense kernels", os.path.join("ops_%s-src", DENSE)), ("the pack's own", os.path.join("ops_%s", "ops_pack.o"))):
        a, b = (by_kernel(os.path.join(GPU, path % isa)) for isa in ("sm90", "sm120"))
        off = [k for k in a if len(a[k]) != len(b.get(k, ())) or not all(map(same, a[k], b[k]))]
        check("%s: Blackwell's, instruction by instruction" % name, len(a) > 9 and not off, "%d kernels, %d instructions, %d in another form%s" % (
            len(a), sum(map(len, a.values())), sum(x != y for k in a if k not in off for x, y in zip(a[k], b[k])), "; others: " + " ".join(off[:4]) if off else ""))
        slots = set()                              # (the files whose rows ops_pack.asm has with OPS_SLOTS or OPS_MTP alone, and every kernel in them is Blackwell's, too)
        for rows in ("slots120_rows.inc", "fast35n_rows.inc", "draft_rows.inc"):
            with open(os.path.join(ROOT, "gpu", "bm", "kernels", "sm86", rows)) as f:
                slots |= set(re.findall(r"\bk_\w+", f.read()))
        lacks = set(b) - set(a)
        check("%s: what Hopper lacks is Blackwell's for several requests and for drafts" % name, lacks <= slots, "%d kernels%s" % (len(lacks), ", and " + " ".join(sorted(lacks - slots)[:6]) if lacks - slots else ""))
        a = words(os.path.join(GPU, path % "sm90"))
        odd = strange(a)
        check("%s: forms that Hopper has" % name, not odd, " ".join(odd[:4]))
    a = words(os.path.join(GPU, "ops_sm90", "q35_kernels.o"))
    odd = strange(a)
    check("the Qwen3.5 kernels: forms that Hopper has", a and not odd, "%d instructions %s" % (len(a), " ".join(odd[:4])))


def strange(ws):
    out = []
    for o, w in ws:
        try:
            sm90.word(w)
        except sm90.NotSM90 as e:
            out.append("%#x: %s" % (o, e))
    return out


# (what, first bit in QMD v03_00, first bit in v04_00, width in v04_00, shift)
FIELDS = (("grid x", 384, 1024, 32, 0), ("grid y", 416, 1056, 16, 0), ("grid z", 448, 1088, 16, 0),
          ("threads x", 592, 1152, 16, 0), ("threads y", 608, 1168, 16, 0), ("threads z", 624, 1184, 16, 0),
          ("program", 1536, 1216, 49, 0), ("shared memory", 544, 584, 18, 0), ("bank 0", 1024, 1536, 43, 6), ("SASS version", 1656, 536, 8, 0),
          ("next launch: is there one", 512, 368, 1, 0), ("release: enabled", 823, 320, 1, 0), ("release: where", 768, 640, 40, 0))


def descriptors(td):
    gguf = os.path.join(ROOT, "build", "gguf", "synth-g4-mix.gguf")
    if not os.path.exists(gguf):
        subprocess.run([sys.executable, os.path.join(ROOT, "aarch64", "tests", "gen_gguf.py"), "--out", os.path.dirname(gguf)], check=True, stdout=subprocess.DEVNULL)
    tie = os.path.join(td, "tieops")
    subprocess.run(["sh", os.path.join(ROOT, "scripts", "gpu", "trace", "link120.sh"), "ops90", tie], check=True, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, TRACE_DATA="1", TRACE_SHADOW="1", TRACE_SMS="132"))
    with open(os.path.join(td, "ids"), "w") as f:
        f.write(",".join(str(300 + 71 * i) for i in range(9)))
    for mode in ("0", "1"):
        subprocess.run([tie, gguf, "ids", "ids", "2"], cwd=td, check=True, capture_output=True, env=dict(os.environ, TIE_MAX_SEQ="512", TIE_EXACT=mode))
        b = open(os.path.join(td, "trace.bin"), "rb").read()
        mem, n, wrong, p = {}, 0, [], 0

        def at(va, size):
            base = max((x for x in mem if x <= va), default=None)
            if base is None or va + size > base + len(mem[base]):
                return None
            return mem[base][va - base:va - base + size]
        while p < len(b):
            t = chr(b[p])
            if t in "ADSWH":
                x, y = struct.unpack_from("<QQ", b, p + 8)
                p += 32
                if t in "DH":
                    if t == "H":
                        mem[x] = b[p:p + y]
                    p += (y + 7) & ~7
                elif t == "S":
                    p += 4 * x
                continue
            va, = struct.unpack_from("<Q", b, p + 8)
            v3 = int.from_bytes(b[p + 16:p + 272], "little")
            p += 16 + 1024
            raw = at(va + 1024, 384)
            if raw is None:
                wrong.append("%d: no descriptor" % n)
                n += 1
                continue
            v4 = int.from_bytes(raw, "little")

            def f(v, lo, w):
                return v >> lo & (1 << w) - 1
            for what, s, d, w, sh in FIELDS:
                if f(v3, s, w + sh) >> sh != f(v4, d, w):
                    wrong.append("%d: %s" % (n, what))
            if f(v4, 580, 4) != 4 or f(v4, 576, 4) or f(v4, 23, 3) != 2:
                wrong.append("%d: the version, or the kind" % n)
            regs = f(v3, 648, 9)
            if f(v4, 1200, 9) != regs + 2:
                wrong.append("%d: registers" % n)
            if f(v4, 368, 1) and f(v4, 448, 32) != f(v3, 480, 32) + 4:
                wrong.append("%d: where the next launch is" % n)
            n += 1
        check("%s mode: each launch's QMD v04_00" % ("exact" if mode == "1" else "fast"), n and not wrong, "%d launches %s" % (n, "; ".join(wrong[:4])))


def main():
    kernels()
    with tempfile.TemporaryDirectory() as td:
        descriptors(td)
    print("test_sm90: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
