#!/usr/bin/env python3
"""test_kqctas.py -- kq_ctas (gpu/bm/kernels/sm86/ops_pack.asm), the CTA count
of the Q4_K prompt GEMMs' stream-K part, run as it is on this machine
(x86-64): no CTA's work may start with a step whose pair it does not take,
because the kernels' minimum term then multiplies shared memory nobody wrote
by 0, and a NaN there makes the tile NaN. For every number of tiles, steps a
tile and CTAs the writers can ask for: no such CTA, at most as many CTAs as
asked, and at least one or whole tiles (0). With more tiles than CTAs, every CTA
has a step of the split tiles (and a tile of KQ_FEW values or fewer isn't split at all): the fixup adds the partial tiles of those without
one too, an earlier launch's bytes. Also: every writer that picks a
stream-K count (it caps it at one CTA a step) calls kq_ctas.
Needs nasm; exit status 1 on a failure."""
import ctypes
import mmap
import os
import re
import subprocess
import sys
import tempfile

TOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
SM86 = os.path.join(TOP, "gpu/bm/kernels/sm86")


def few():
    """values of a tile that is never split (KQ_FEW)"""
    return int(re.search(r"^%define KQ_FEW +(\d+)", open(os.path.join(SM86, "tie_rows.inc")).read(), re.M).group(1))


def build():
    src = open(os.path.join(SM86, "ops_pack.asm")).read()
    body = re.search(r"^kq_ctas:\n.*?^\.r: ret\n", src, re.S | re.M).group(0)
    asm = ("BITS 64\n%%define OPA_WT 0\n%%define OPA_K 4\n%%define WT_Q4_K 1\n%%define KQ_FEW %d\n" % few() +
           "push rbx\npush r14\nmov rbx,rdi\nmov r14d,edx\ncall kq_ctas\nmov eax,r14d\npop r14\npop rbx\nret\n" + body)
    with tempfile.TemporaryDirectory() as d:
        open(d + "/a.asm", "w").write(asm)
        subprocess.check_call(["nasm", "-f", "bin", "-o", d + "/a.bin", d + "/a.asm"])
        code = open(d + "/a.bin", "rb").read()
    m = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    m.write(code)
    f = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32)(
        ctypes.addressof(ctypes.c_char.from_buffer(m)))
    return f, m


def lone(t, s, n):
    """a CTA of n whose first piece is one step (stream-K: t < n, no whole tiles before it)"""
    if n <= t:
        return False
    for c in range(n):
        a, b = c * t * s // n, (c + 1) * t * s // n
        if b > a and (b - a == 1 or a % s == s - 1):
            return True
    return False


def idle(t, s, n):
    """more tiles than CTAs, and a CTA without a step of the split ones"""
    return 0 < n < t and 0 < t % n * s < n


def main():
    bad = 0
    for path in ("ops_pack.asm", "kq128_args.inc", "qwen35_args.inc", "qwen4_args.inc"):
        src = open(os.path.join(SM86, path)).read()
        for m in re.finditer(r"cmova r14d,eax\n", src):
            if "call kq_ctas" not in src[m.end():m.end() + 200]:
                print("FAIL %s:%d: a stream-K count without kq_ctas" % (path, src[:m.end()].count("\n")))
                bad += 1
    f, keep = build()
    n, few_k = 0, few()
    for steps in (4, 8, 12, 16, 24, 32, 36, 40, 48, 64, 96, 128, 144):
        opa = (ctypes.c_uint32 * 2)(1, steps * 64)
        for tiles in range(1, 300):
            for ask in (24, 46, 58, 60, 72, 80, 116, 120, 128, 142, 160, 192, 256):
                ask = min(ask, tiles * steps)
                got = f(ctypes.addressof(opa), tiles, ask)
                n += 1
                kept = ask < tiles and not idle(tiles, steps, ask) and steps * 64 > few_k
                if got > ask or steps * 64 <= few_k and got or lone(tiles, steps, got) or idle(tiles, steps, got) or kept and got != ask:
                    print("FAIL %d tiles of %d steps, %d CTAs asked: %d" % (tiles, steps, ask, got))
                    bad += 1
                opa[0] = 2                              # Q6_K: no lone steps, the rest the same
                got = f(ctypes.addressof(opa), tiles, ask)
                opa[0] = 1
                if got > ask or idle(tiles, steps, got) or got != (0 if steps * 64 <= few_k or idle(tiles, steps, ask) else ask):
                    print("FAIL Q6_K, %d tiles of %d steps, %d CTAs asked: %d" % (tiles, steps, ask, got))
                    bad += 1
    print("test_kqctas: %d counts: %s" % (n, "%d FAIL" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
