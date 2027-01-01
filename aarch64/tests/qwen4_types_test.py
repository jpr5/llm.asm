#!/usr/bin/env python3
"""qwen4_types_test.py --bin "ENGINE [ARGS]" [--bin ...] -- Qwen4 (qwen4exp) files as people make them: the n-gram table in any type,
ple_conv1d and the experts' router in F16, BF16 or F32, and the table in the model's own file.

The same numbers in another type give the same logits, byte for byte: a table of each type against one of float32 with the values that
scripts/gguf_to_asmbin.py reads from it, and the convolution's weights, which are the same in all three types, against F16.  A table
in the model's own file is found without --ple, and a file without one says so.  Needs numpy."""
import argparse
import hashlib
import os
import shlex
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import gen_gguf as G  # noqa: E402
import gen_qwen4_gguf as Q  # noqa: E402
import gguf_to_asmbin as A  # noqa: E402
import nemotron_test as N  # noqa: E402

NAME = "per_layer_token_embd.weight"
MAKE = {**G.MAKE, A.T_Q5_0: N.q5_0_tensor, A.T_Q5_1: N.q5_1_tensor, A.T_IQ4_NL: Q.iq4nl_tensor}
#            type       heads for an n-gram (dim 256, two sizes of n-gram: rows of 128, 64 or 32 numbers)
TABLES = ((A.T_Q4_0, 4), (A.T_Q4_1, 4), (A.T_Q5_0, 4), (A.T_Q5_1, 4), (A.T_IQ4_NL, 4), (A.T_Q8_0, 4), (A.T_MXFP4, 4), (A.T_F16, 4), (A.T_BF16, 4),
          (A.T_NVFP4, 2), (A.T_Q2_0, 2), (A.T_Q1_0, 1))
IDS = ",".join(str((i * 7919 + 13) % 3000 + 5) for i in range(40))


def values(blob, t, rows, width):
    """a table's numbers as float32, by the loaders' reference"""
    b = np.frombuffer(blob, np.uint8).reshape(rows, -1)
    if t in A.ROWS and t != A.T_MXFP4:
        return A.dequant(A.ROWS[t](b.reshape(rows, -1, A.BLOCK[t][0])), 0, width)
    return A.float_rows(b, t)


def conv(t, n):
    """n numbers that F16 and BF16 both have"""
    w = (np.random.default_rng(3).integers(-77, 78, n) / 128).astype(np.float32)
    return (w.view(np.uint32) >> 16).astype("<u2").tobytes() if t == A.T_BF16 else w.astype("<f2" if t == A.T_F16 else "<f4").tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", action="append", required=True)
    a = ap.parse_args()
    bad = 0
    template = open(os.path.join(HERE, "qwen4_chat_template.jinja"), "rb").read()
    vocab = G.vocabulary(np.random.default_rng(13), q35=True)
    made = Q.gguf

    def model(per, conv_type=A.T_F16, table=None, gates=None):
        """a model file; its convolution's weights in conv_type; table: (type, rows, width, bytes) in the file, too; gates: (type, more
        dimensions) of the experts' router and of the shared expert's gate"""
        def gguf(keys, nkeys, tens, rng, fill):
            tens = [(n, conv_type if n.endswith("ple_conv1d.weight") else t, d) for n, t, d in tens] + ([(NAME, table[0], [table[2], table[1]])] if table else [])
            gate = lambda n: gates and "ffn_gate_inp" in n                                   # noqa: E731
            tens = [(n, gates[0], d + gates[1]) if gate(n) else (n, t, d) for n, t, d in tens]
            own = lambda n, t, d: conv(t, int(np.prod(d))) if n.endswith("ple_conv1d.weight") or gate(n) else table[3] if n == NAME else fill(n, t, d)
            return made(keys, nkeys, tens, rng, own)
        Q.gguf = gguf
        blob, rows, width = Q.build(np.random.default_rng(14), template, vocab, per=per)
        Q.gguf = made
        return blob, rows, width
    with tempfile.TemporaryDirectory(prefix="qwen4-types-") as d:
        def put(name, blob):
            with open(os.path.join(d, name), "wb") as f:
                f.write(blob)
            return os.path.join(d, name)

        def table(name, t, rows, width, blob):
            return put(name, made(G.s(b"split.no") + b"\x02\0\0\0\x01\0", 1, [(NAME, t, [width, rows])], None, lambda *_: blob))

        def logits(engine, path, ple, mode="--exact"):
            out = os.path.join(d, "out")
            r = subprocess.run(engine + ["-m", path] + (["--ple", ple] if ple else []) + ["-c", "256", "-t", "3", "--tokens", IDS, "-n", "1", mode, "--dump-logits", out],
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
            if r.returncode or not os.path.exists(out):
                return "status %d: %s" % (r.returncode, r.stderr.decode(errors="replace").strip().split("\n")[-1][-200:])
            with open(out, "rb") as f:
                x = f.read()
            os.remove(out)
            return hashlib.md5(x).hexdigest()

        def check(what, got, want):
            nonlocal bad
            ok = got == want and not got.startswith("status")
            bad += not ok
            print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else ": %s, and not %s" % (got, want)), flush=True)
        models = {}
        for per in (4, 2, 1):
            blob, rows, width = model(per)
            models[per] = put("m%d.gguf" % per, blob), rows, width
        path, rows, width = models[4]
        rng = np.random.default_rng(7)
        q40 = MAKE[A.T_Q4_0](rng, rows, width)
        first = table("q40", A.T_Q4_0, rows, width, q40)
        own = put("own.gguf", model(4, table=(A.T_Q4_0, rows, width, q40))[0])
        convs = [(A.TYPE_NAMES[t], put("conv%d.gguf" % t, model(4, t)[0])) for t in (A.T_BF16, A.T_F32)]
        gates = [(w, put("gates%d.gguf" % i, model(4, gates=g)[0])) for i, (w, g) in enumerate((
            ("F32", (A.T_F32, [])), ("BF16", (A.T_BF16, [])), ("F16", (A.T_F16, [])), ("F32, with dimensions of 1 behind", (A.T_F32, [1, 1]))))]
        for b in a.bin:
            engine = shlex.split(b)
            print("== " + b)
            for t, per in TABLES:
                p, r, w = models[per]
                x = MAKE[t](np.random.default_rng(100 + t), r, w)
                f = values(x, t, r, w).astype("<f4")
                for mode in ("--exact", "--fast"):
                    check("a table in %s, %s mode" % (A.TYPE_NAMES[t], mode[2:]), logits(engine, p, table("t", t, r, w, x), mode), logits(engine, p, table("f", 0, r, w, f.tobytes()), mode))
            want = logits(engine, path, first)
            for name, c in convs:
                check("ple_conv1d in %s" % name, logits(engine, c, first), want)
            for name, c in gates[1:]:
                check("the router and the shared expert's gate in %s" % name, logits(engine, c, first), logits(engine, gates[0][1], first))
            check("the table in the model's own file", logits(engine, own, None), want)
            got = logits(engine, path, None)
            ok = "needs its PLE table" in got
            bad += not ok
            print("%s no table anywhere: %s" % ("ok  " if ok else "FAIL", got))
            for what, other in (("a table in both files", first), ("the model's own file named as the table's", own)):
                got = logits(engine, own, other)
                ok = got.startswith("status") and "leave --ple out" in got
                bad += not ok
                print("%s %s: %s" % ("ok  " if ok else "FAIL", what, got))
            got = logits(engine, path, table("wide", 12, rows, 256, bytes(rows * 144)))
            ok = got.startswith("status") and "of this model's shape" in got
            bad += not ok
            print("%s a table of another width: %s" % ("ok  " if ok else "FAIL", got))
    print("qwen4_types_test: %d failure(s)" % bad)
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
