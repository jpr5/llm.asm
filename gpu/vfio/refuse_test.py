#!/usr/bin/env python3
"""refuse_test.py --server SERVER --gpu TIE_GPU [--moe MOE.gguf]

A model the GPU engine cannot run here is a stop that can be seen, without a GPU (TIE_GPU: scripts/gpu/vfio.sh
null; one 1 GiB hugepage and root). Per case the engine alone, then the Go server in front of it:

  refused   the engine exits 78 and its last line says why; the server exits 1, without starting the engine
            again, and its last line has the engine's
  other     any other failure (a model file that is not there): another status, and the server goes on trying

The models are small ones with random weights, written here: 64-wide heads, an architecture without a graph
program, tensor types the kernels do not read; with --moe a mixture of experts asked for exact mode.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tests", "exact", "gpu"), os.path.join(ROOT, "aarch64", "tests")]
import gen_fam_gguf  # noqa: E402

REFUSED = 78


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True, type=os.path.abspath)
    ap.add_argument("--gpu", required=True, type=os.path.abspath)
    ap.add_argument("--moe", type=os.path.abspath)
    a = ap.parse_args()
    bad = 0

    def check(what, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)

    with tempfile.TemporaryDirectory() as td:
        def model(name, **kw):
            p = os.path.join(td, name)
            with open(p, "wb") as f:
                f.write(gen_fam_gguf.build(np.random.default_rng(7), **kw))
            return p
        h64 = model("heads64.gguf", arch="llama", heads=8, kv_heads=2, hd=64)
        good = model("heads128.gguf", arch="llama", heads=4, kv_heads=1)
        b = open(good, "rb").read()
        arch = os.path.join(td, "arch.gguf")
        with open(arch, "wb") as f:                     # (the same length: every offset stays)
            f.write(b.replace(b"llama", b"lxama"))
        cases = [("64-wide heads, fast", h64, "--fast", "128 values wide"), ("64-wide heads, exact", h64, "--exact", "128 values wide"),
                 ("an unknown architecture", arch, "--fast", "could not be read")]
        if a.moe:
            cases.append(("experts, exact", a.moe, "--exact", "exact mode was asked for"))
        for name, path, mode, why in cases:
            r = subprocess.run([a.gpu, "-m", path, "-c", "auto", "-t", "1", mode, "--worker"], stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=120)
            last = r.stderr.rstrip("\n").split("\n")[-1]
            check("%s: the engine exits %d" % (name, REFUSED), r.returncode == REFUSED and why in last, "%d: %s" % (r.returncode, last))
            env = dict(os.environ, LISTEN="127.0.0.1:0", MODEL_PATH=path, ENGINE_PATH=a.gpu, ENGINE_ARGS=mode, CTX_LEN="auto",
                       SLOTS="1", WORKERS="1")
            r = subprocess.run([a.server], env=env, capture_output=True, text=True, timeout=120)
            end = r.stderr.rstrip("\n").split("\n")[-1]
            check("%s: the server exits 1 with the reason" % name, r.returncode == 1 and why in end and "restarting" not in r.stderr,
                  "%d: %s" % (r.returncode, end))
        env = dict(os.environ, LISTEN="127.0.0.1:0", MODEL_PATH=os.path.join(td, "none.gguf"), ENGINE_PATH=a.gpu, ENGINE_ARGS="--fast",
                   CTX_LEN="auto", SLOTS="1", WORKERS="1")
        with open(os.path.join(td, "log"), "w+") as log:
            p = subprocess.Popen([a.server], env=env, stdout=log, stderr=log)
            time.sleep(3)
            up = p.poll() is None
            p.terminate()
            p.wait(30)
            log.seek(0)
            n = log.read().count("restarting engine")
        check("no model file: the server goes on trying", up and n >= 2, "%d restarts in 3 s" % n)
    print("refuse_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
