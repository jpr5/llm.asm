#!/usr/bin/env python3
"""test_ple_width.py ENGINE -- upstream's Qwen3.5 engine on the tracing driver (trace/link.sh qwen35) and two small Qwen4
models with random weights: one as wide as the rows of its table together, which it has to run, and a narrower one, which
it has to refuse (ple_bounds.py).  numpy."""
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path[:0] = [os.path.join(ROOT, "aarch64", "tests"), os.path.join(ROOT, "tests", "exact")]
import gen_gguf as G            # noqa: E402
import gen_qwen4_gguf as Q      # noqa: E402

bad = 0
with open(os.path.join(ROOT, "aarch64", "tests", "qwen4_chat_template.jinja"), "rb") as f:
    template = f.read()
vocab = G.vocabulary(np.random.default_rng(11), q35=True)
with tempfile.TemporaryDirectory(prefix="ple-width-") as td:
    at = lambda name: os.path.join(td, name)
    with open(at("ids"), "wb") as f:
        f.write(struct.pack("<600I", *(1000 + i % 900 for i in range(600))))        # more than a prompt chunk
    for dim, takes in ((2048, True), (512, False)):
        blob, rows, _ = Q.build(np.random.default_rng(13), template, vocab, dim=dim, head_dim=256, rot=64, per=8,
                                mtypes={"ple_key.weight": Q.T_BF16, "ple_value.weight": Q.T_BF16})
        with open(at("m.gguf"), "wb") as f:
            f.write(blob)
        with open(at("m.ple"), "wb") as f:
            f.write(Q.build_ple(np.random.default_rng(20), rows, 128, Q.T_IQ4_NL))
        p = subprocess.run([os.path.abspath(sys.argv[1]), "-m", "m.gguf", "--ple-gguf", "m.ple", "--gpu", "0", "--max-seq", "4096",
                            "--input-ids", "ids", "-n", "2", "--raw"], cwd=td, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        ok = p.returncode == (0 if takes else 1)
        bad += not ok
        print("%s  a model %d wide: %s" % ("ok  " if ok else "FAIL", dim, "status %d, %s" % (p.returncode, p.stdout[-200:].decode("latin1").strip())))
sys.exit(bad != 0)
