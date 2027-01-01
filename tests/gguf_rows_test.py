#!/usr/bin/env python3
"""gguf_rows_test.py -- shared/gguf_rows.inc by itself, as the GPU engines include it (x86-64, nasm, ld)

Random rows of every type that a matrix may have, through gg_row_f32 and gg_row_q8: the bytes of scripts/gguf_to_asmbin.py, which
exact mode's contract goes by. gg_row_bytes against the same script's block sizes. Types and lengths that don't fit are refused.
A zone behind each buffer stays as it was."""
import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "aarch64", "tests")]
import gguf_quant_test as Q  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402

ZONE = 64
bad = 0


def check(what, ok):
    global bad
    bad += not ok
    print("%s  %s" % ("ok  " if ok else "FAIL", what))


def main():
    with tempfile.TemporaryDirectory() as d:
        src, obj, lib = d + "/r.asm", d + "/r.o", d + "/r.so"
        with open(src, "w") as f:
            f.write("default rel\nbits 64\nglobal gg_row_f32, gg_row_q8, gg_row_bytes\nsection .text\n%include \"gguf_rows.inc\"\nsection .note.GNU-stack noalloc noexec nowrite progbits\n")
        subprocess.run(["nasm", "-felf64", "-I", os.path.join(ROOT, "shared") + "/", "-o", obj, src], check=True)
        subprocess.run(["ld", "-shared", "-Bsymbolic", "-o", lib, obj], check=True)
        L = ctypes.CDLL(lib)
    L.gg_row_bytes.restype = ctypes.c_uint64
    L.gg_row_bytes.argtypes = [ctypes.c_uint32, ctypes.c_uint64]
    L.gg_row_f32.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
    L.gg_row_q8.argtypes = L.gg_row_f32.argtypes + [ctypes.c_void_p]
    at = lambda a, i=0: a.ctypes.data + i       # noqa: E731
    rng, K = np.random.default_rng(5), Q.K
    check("the types are the script's, no more and no fewer", {t for t in range(256) if L.gg_row_bytes(t, 256)} == set(ga.BLOCK))
    for t in sorted(ga.BLOCK):
        name, (size, n) = ga.TYPE_NAMES[t], ga.BLOCK[t]
        blk = Q.blocks(rng, t)
        want_f = Q.decoded(blk, t).astype(np.float32)
        want_q = ga.ROWS[t](blk.reshape(Q.ROWS, -1, size)) if t in ga.ROWS and t != ga.T_Q4_K else ga.f32_q8_rows(ga.float_rows(blk, t))
        ok_f = ok_q = same = True
        for i in range(Q.ROWS):
            row = np.concatenate([blk[i], np.zeros(ZONE, np.uint8)])
            f = np.full(K * 4 + ZONE, 0xA5, np.uint8)
            q = np.full(K + K // 16 + ZONE, 0xA5, np.uint8)
            x = np.full(K * 4 + K // 128 + ZONE, 0xA5, np.uint8)
            ok_f &= L.gg_row_f32(t, at(row), K, at(f)) == 0 and f[:K * 4].tobytes() == want_f[i].tobytes()
            ok_q &= L.gg_row_q8(t, at(row), K, at(q), at(x)) == 0 and q[:K + K // 16].tobytes() == want_q[i].tobytes()
            same &= all((b[-ZONE:] == 0xA5).all() for b in (f, q, x))
        check("%-7s float32 weights" % name, ok_f)
        check("%-7s Q8_0 row" % name, ok_q)
        check("%-7s nothing behind the buffers" % name, same)
        lengths = [L.gg_row_bytes(t, k) == (k // n * size if k % n == 0 else 0) for k in (n, 32, 64, 96, 128, 256, 1000, 32768)]
        check("%-7s bytes of a row" % name, all(lengths))
    none = np.zeros(4096, np.uint8)
    refused = [L.gg_row_bytes(t, 256) == 0 and L.gg_row_f32(t, at(none), 256, at(none)) == -1 and L.gg_row_q8(t, at(none), 256, at(none), at(none, 1024)) == -1
               for t in range(256) if t not in ga.BLOCK]
    check("every other type number is refused", all(refused))
    check("rows that aren't whole blocks are refused", L.gg_row_q8(ga.T_Q4_K, at(none), 288, at(none), at(none)) == -1 and
          L.gg_row_q8(ga.T_F32, at(none), 40, at(none), at(none)) == -1 and L.gg_row_f32(ga.T_Q1_0, at(none), 64, at(none)) == -1)
    print("gguf_rows_test: %d failure(s)" % bad)
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
