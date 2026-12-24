#!/usr/bin/env python3
"""gemma_gpu_test.py [--server SERVER]

Gemma 4 on the GPU container's engine, without a GPU: build/tie-gpu86, tie-gpu of scripts/gpu/vfio.sh nvidia-linux
linked against the tracing NVRM (scripts/gpu/trace/link.sh gpu86), as on an A10G. The prompts' ids are
front_test.py's to check. Here:

  launches  a prompt's launches are tieops' (scripts/gpu/trace/link.sh ops, build/tieops86), one by one, with their
            arguments, in fast mode with TIE_FAST=t (rows that no card has run): what tests/exact/gpu checks of
            tieops holds for the server's engine
  refused   what the program does not serve does not start, in either mode: exit 78 with the reason on the last
            line, and (--server) the Go server stops with it. The same files without TIE_FAST=t, and gpt-oss's,
            until a card has run their rows; per-layer embeddings and shared KV layers (E2B, E4B); and any Gemma 4
            on a V100 or a Blackwell card (build/tie-gpu70, build/tie-gpu120), whose packs have none of its kernels

make test-gpu-gemma builds what it needs. Small files with random weights (tests/exact/gpu/gen_fam_gguf.py,
aarch64/tests/gemma_test.py). Needs python3 with numpy.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
B = os.path.join(ROOT, "build")
sys.path[:0] = [os.path.join(ROOT, x) for x in ("gpu/vfio", "tests/exact/gpu", "aarch64/tests")]
import volta_test as v  # noqa: E402
import gemma_test as gt  # noqa: E402

GPU = os.path.join(B, "tie-gpu86")
v.OPS, v.ELF = os.path.join(B, "tieops86"), os.path.join(B, "gpu", "ops", "tops.elf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", type=os.path.abspath)
    a = ap.parse_args()
    bad = 0

    def check(what, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)

    with tempfile.TemporaryDirectory() as td:
        files = ["synth-gm-g16.gguf", "synth-gm-g8.gguf", "synth-gm-a4b.gguf"]
        for name in files:
            subprocess.run([sys.executable, os.path.join(ROOT, "tests", "exact", "gpu", "gen_fam_gguf.py"), "--out", td, "--only", name],
                           check=True, stdout=subprocess.DEVNULL)
        os.environ["TIE_FAST"] = "t"            # rows that no card has run
        for name in files:
            path = os.path.join(td, name)
            for mode in ("--fast",):
                for n in (1, 3, 9, 70):
                    d = os.path.join(td, "%s%s%d" % (name, mode, n))
                    os.mkdir(d)
                    ids = [(i * 71) % 700 + 300 for i in range(n)]
                    rc, types, log = v.run(GPU, path, mode, ids, d)
                    what = "%s, %s mode, %d tokens" % (name, mode[2:], n)
                    if rc or types[:1] != [v.READY] or types[-1:] != [v.DONE]:
                        check(what, False, "%d: %s" % (rc, log[-300:]))
                        continue
                    mine, trace = os.path.join(d, "trace.bin"), os.path.join(d, "gpu.bin")
                    os.rename(mine, trace)
                    with open(os.path.join(d, "ids"), "w") as f:
                        f.write(",".join(map(str, ids)))
                    r = subprocess.run([v.OPS, path, "ids", os.path.join(d, "ids"), "1"], cwd=d, capture_output=True, text=True, errors="replace",
                                       env=dict(os.environ, TIE_MAX_SEQ="2048", TIE_EXACT="1" if mode == "--exact" else "0", TIE_FAST="t"))
                    check(what, *(v.compare(trace, mine) if r.returncode == 0 else (False, r.stderr[-300:])))

        del os.environ["TIE_FAST"]              # from here on as a user starts it

        def save(name, **kw):
            p = os.path.join(td, name)
            with open(p, "wb") as f:
                f.write(gt.build(np.random.default_rng(3), **kw))
            return p
        subprocess.run([sys.executable, os.path.join(ROOT, "tests", "exact", "gpu", "gen_fam_gguf.py"), "--out", td, "--only", "synth-gptoss.gguf"],
                       check=True, stdout=subprocess.DEVNULL)
        no, untested = "no graph program serves this model", "fast mode is switched off for this model"
        exact = "exact mode was asked for"
        cases = [("per-layer embeddings, shared KV layers", save("e2b.gguf", pattern=(1, 0, 1, 1, 0, 1, 1, 0), kvs=1, no_v_global=False,
                                                                 hidden=[256] * 5 + [512] * 3, ple=64, shared=3), "tie-gpu86", no, exact),
                 ("the 12B's shapes", os.path.join(td, files[0]), "tie-gpu86", untested, exact),
                 ("the 31B's shapes", os.path.join(td, files[1]), "tie-gpu86", untested, exact),
                 ("the 26B-A4B's shapes", os.path.join(td, files[2]), "tie-gpu86", untested, exact),
                 ("gpt-oss's shapes", os.path.join(td, "synth-gptoss.gguf"), "tie-gpu86", "gpt-oss has not run on this kind of GPU", exact),
                 ("the 12B's heads on a V100", os.path.join(td, files[0]), "tie-gpu70", "no kernel for one of its operations", exact),
                 ("the 12B's heads on a Blackwell card", os.path.join(td, files[0]), "tie-gpu120", "none for its attention heads", exact)]
        for name, path, prog, fast, exact in cases:
            prog = os.path.join(B, prog)
            for mode, why in (("--fast", fast), ("--exact", exact)):
                what = "%s, %s mode" % (name, mode[2:])
                r = subprocess.run([prog, "-m", path, "-c", "auto", "-t", "1", mode, "--worker"], cwd=td, stdin=subprocess.DEVNULL,
                                   capture_output=True, text=True, errors="replace", timeout=120)
                last = r.stderr.rstrip("\n").split("\n")[-1]
                check("%s: does not start" % what, r.returncode == v.REFUSED and why in last, "%d: %s" % (r.returncode, last[:200]))
                if a.server:
                    env = dict(os.environ, LISTEN="127.0.0.1:0", NO_API_KEY="1", MODEL_PATH=path, ENGINE_PATH=prog, ENGINE_ARGS=mode, CTX_LEN="auto", SLOTS="1", WORKERS="1")
                    r = subprocess.run([a.server], env=env, cwd=td, capture_output=True, text=True, errors="replace", timeout=120)
                    check("%s: the server stops" % what, r.returncode == 1 and "restarting" not in r.stderr, "%d" % r.returncode)
    print("gemma_gpu_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
