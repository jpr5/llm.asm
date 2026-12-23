#!/usr/bin/env python3
"""refuse_test.py --server SERVER --gpu TIE_GPU [--moe MOE.gguf]

A model the GPU engine cannot run here is a stop that can be seen, without a GPU (TIE_GPU: scripts/gpu/vfio.sh
null; one 1 GiB hugepage and root). Per case the engine alone, then the Go server in front of it:

  refused   the engine exits 78 and its last line says why; the server exits 1, without starting the engine
            again, and its last line has the engine's
  switch    TIE_EXACT=1 is the switch to exact mode in the GPU container (ENGINE_DEFAULT_MODE=fast, as its image has it):
            alone, beside ENGINE_ARGS=--exact, and for the engine by itself; beside --fast it is a stop
  other     any other failure (a model file that is not there): another status, and the server goes on trying

The models are small ones with random weights, written here: 96-wide heads, a file cut short, an architecture
without a graph program, tensor types the kernels do not read; with --moe a mixture of experts asked for exact mode.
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
        h96 = model("heads96.gguf", arch="llama", heads=8, kv_heads=2, hd=96)
        good = model("heads128.gguf", arch="llama", heads=4, kv_heads=1)
        b = open(good, "rb").read()
        arch = os.path.join(td, "arch.gguf")
        with open(arch, "wb") as f:                     # (the same length: every offset stays)
            f.write(b.replace(b"llama", b"lxama"))
        cases = [("96-wide heads, fast", h96, "--fast", "attention heads"), ("96-wide heads, exact", h96, "--exact", "attention heads"),
                 ("an unknown architecture", arch, "--fast", "could not be read")]
        for what, n in (("in its last tensor", len(b) - 4096), ("half way", len(b) // 2)):
            for mode in ("--fast", "--exact"):
                p = os.path.join(td, "cut%d.gguf" % n)
                with open(p, "wb") as f:
                    f.write(b[:n])
                cases.append(("a file cut short %s, %s" % (what, mode[2:]), p, mode, "cut short"))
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
        def mode(env, argv):
            with open(os.path.join(td, "log"), "w+") as log:
                p = subprocess.Popen(argv, env=dict(os.environ, **env), stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
                for _ in range(300):
                    t = open(log.name, errors="replace").read()
                    if p.poll() is not None or "engine ready" in t or "tie-gpu: READY" in t:
                        break
                    time.sleep(0.1)
                p.stdin.close()
                if p.poll() is None and argv[0] == a.server:
                    p.terminate()
                rc = p.wait(30)
                t = open(log.name, errors="replace").read()
            return rc, "exact" if "exact mode (the CPU engines' bytes)" in t else "fast" if ", fast mode" in t else "none", t

        image = dict(LISTEN="127.0.0.1:0", MODEL_PATH=good, ENGINE_PATH=a.gpu, ENGINE_DEFAULT_MODE="fast", CTX_LEN="auto", SLOTS="1", WORKERS="1")
        for name, env, want in (("nothing", {}, "fast"), ("TIE_EXACT=1", dict(TIE_EXACT="1"), "exact"), ("ENGINE_ARGS=--exact", dict(ENGINE_ARGS="--exact"), "exact"),
                                ("both", dict(TIE_EXACT="1", ENGINE_ARGS="--exact"), "exact"), ("ENGINE_ARGS=--fast", dict(ENGINE_ARGS="--fast"), "fast")):
            rc, got, t = mode(dict(image, **env), [a.server])
            check("the image with %s: %s mode" % (name, want), rc == 0 and got == want and 'msg="prompt mode" mode=%s ' % want in t, got)
        rc, got, t = mode(dict(image, TIE_EXACT="1", ENGINE_ARGS="--fast"), [a.server])
        check("the image with TIE_EXACT=1 and ENGINE_ARGS=--fast: a stop", rc == 1 and got == "none" and "leave one of them out" in t.rstrip().split("\n")[-1], str(rc))
        rc, got, t = mode(dict(TIE_EXACT="1"), [a.gpu, "-m", good, "-c", "auto", "-t", "1", "--worker"])
        check("tie-gpu alone with TIE_EXACT=1: exact mode", rc == 0 and got == "exact", got)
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
