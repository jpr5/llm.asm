#!/usr/bin/env python3
"""deepseek_finite_test.py -- a weight of a DeepSeek V4.1 file that isn't a finite number ends the answer (docs/EXACT.md).

  deepseek_finite_test.py --bin CMD [--jobs N]

One small file, damaged in one tensor at a time: an infinity or a NaN in all of its weights (or their scales), or in one. The
engine has to end with the error, or refuse the file, with the prompt in a chunk and one token at a time. finite_test.py asks
the same of the other families' gates. MAY has what may answer all the same, each with its reason.
"""
import argparse
import os
import shlex
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "ref"), HERE, os.path.join(HERE, "../../aarch64/tests"), os.path.join(HERE, "../../scripts")]
import models_test as M  # noqa: E402
import steps_test as S  # noqa: E402

MXFP4 = M.gen_deepseek_gguf.T_MXFP4
# a type's block, and what is in front of it that scales it (F32, BF16: the weight itself), as an infinity and as a NaN
BLOCK = {M.F32T: (4, struct.pack("<f", np.inf), struct.pack("<f", np.nan)), M.BF16T: (2, b"\x80\x7f", b"\xc0\x7f"),
         M.Q8: (34, b"\0\x7c", b"\0\x7e"), MXFP4: (17, b"\xff", b"\xff")}
PROMPT = [40 + (7 * i + 3 * i * i) % 800 for i in range(60)]


def may(kind, t, where, what):
    """Why this file may give an answer, or None."""
    if kind == "exp_probs_b_vl.bias":
        return "the engines don't read it: it is for images"
    if kind == "token_embd.weight" and where == "one":
        return "the row of a token that isn't there"
    if t == M.BF16T and where == "one" and what == "nan" and os.uname().machine == "x86_64":
        return "x86-64's loader loses it beside sound weights (docs/SECURITY.md: whatever the model)"
    if kind == "output_norm.weight" and where == "one" and what == "nan":
        return "lost where the output matrix's input is rounded to 8 bits (the same)"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count()))
    a = ap.parse_args()
    cmd, fails, asked = shlex.split(a.bin), 0, 0
    with tempfile.TemporaryDirectory(prefix="deepseek-finite-") as tmp:
        blob, ple = M.deepseek()
        with open(os.path.join(tmp, "ple"), "wb") as f:
            f.write(ple)
        head, tens = S.parse(blob)

        def ends(name, data):
            """Whether the engine ends without an answer: "" or what it does instead."""
            path = os.path.join(tmp, name)
            with open(path, "wb") as f:
                f.write(data)
            try:
                for more in ([], ["--no-batch"]):
                    r = subprocess.run(cmd + ["-m", path, "--ple", os.path.join(tmp, "ple"), "--exact", "-c", "256", "-t", "2", "-n", "4", "--tokens", ",".join(map(str, PROMPT))] + more,
                                       stdin=subprocess.DEVNULL, capture_output=True)
                    if r.returncode not in (1, 2) or b"not finite" not in r.stderr:
                        return " ".join(more + (["exit %d" % r.returncode, repr(r.stderr[-120:])] if r.returncode else ["an answer"]))
                return ""
            finally:
                os.unlink(path)

        def one(job):
            i, where, k = job
            name, dims, t, data = tens[i]
            size, *values = BLOCK[t]
            b, v = bytearray(data), values[k]
            for at in range(0, len(b) if where == "all" else size, size):
                b[at:at + len(v)] = v
            return job, ends("%d%s%d" % job, S.emit(head, tens[:i] + [[name, dims, t, bytes(b)]] + tens[i + 1:]))
        if ends("sound", blob) != "an answer":
            print("FAIL the sound file: " + (ends("sound", blob) or "no answer"))
            return 1
        jobs = []
        for i, (name, _, t, _) in enumerate(tens):
            kind = name.split(".", 2)[2] if name.startswith("blk.") else name
            jobs += [(i, where, k) for where in ("all", "one") for k in (0, 1) if not may(kind, t, where, ("inf", "nan")[k])]
        with ThreadPoolExecutor(a.jobs) as ex:
            for (i, where, k), bad in ex.map(one, jobs):
                asked += 1
                if bad:
                    fails += 1
                    print("FAIL %s, %s %s: %s" % (tens[i][0], where, ("inf", "nan")[k], bad))
    print("deepseek_finite_test: %d of %d damaged files give an answer" % (fails, asked))
    return fails != 0


if __name__ == "__main__":
    sys.exit(main())
