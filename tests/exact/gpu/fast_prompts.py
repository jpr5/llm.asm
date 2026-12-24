#!/usr/bin/env python3
"""fast_prompts.py TIEOPS CPU MODEL.gguf IDS+N ... [--rows R] [--tol T]

Fast mode's logits of whole prompts and generated tokens against the CPU engine's exact ones, without a GPU: TIEOPS is
tieops linked against the tracing NVRM with TRACE_DATA=1 (scripts/gpu/trace/link.sh ops), its launches run on the SASS
emulator (scripts/gpu/xemu/replay.py). IDS+N: a file with the prompt's ids, and N generated tokens after it (+0: none);
a generated token is the emulated head's argmax over its first R rows (default 64), and the CPU engine then reads it
as one more prompt token. Fast mode keeps no contract: the two agree within T of the logits' spread (default 0.02),
with the same first token.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tieops", type=os.path.abspath)
    ap.add_argument("cpu", type=os.path.abspath)
    ap.add_argument("model", type=os.path.abspath)
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--tol", type=float, default=0.02)
    a = ap.parse_args()
    bad = 0
    for case in a.cases:
        path, _, steps = case.partition("+")
        steps = int(steps or 0)
        ids = [int(x) for x in open(path).read().split(",")]
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "ids"), "w") as f:
                f.write(",".join(map(str, ids)))
            env = dict(os.environ, TIE_MAX_SEQ="1024", TIE_EXACT="0")
            subprocess.run([a.tieops, a.model, "ids", "ids", str(steps + 1)], cwd=d, env=env, check=True, capture_output=True)
            # one CTA a row or more: the rows compared are those of the first CTAs, whatever each has
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gpu", "xemu", "replay.py"), a.tieops, "trace.bin", "--ids", "ids",
                            "--head-ctas", str(a.rows), "--stop-at-argmax", str(steps + 1), "--logits", "gpu"], cwd=d, check=True, stdout=subprocess.DEVNULL)
            for k in range(steps + 1):
                g = np.fromfile(os.path.join(d, "gpu" if k == steps else "gpu.%d" % (k + 1)), np.float32)
                subprocess.run([a.cpu, "-m", a.model, "-c", "1024", "--tokens", ",".join(map(str, ids)), "-n", "1", "--exact",
                                "--dump-logits", "cpu", "-t", "2"], cwd=d, check=True, capture_output=True)
                c = np.fromfile(os.path.join(d, "cpu"), np.float32)
                x, y = g[:a.rows], c[:a.rows]
                e = float(np.abs(x - y).max() / (c.max() - c.min()))
                ok = bool(np.isfinite(x).all() and x.any() and e <= a.tol and x.argmax() == y.argmax())
                bad += not ok
                print("%s  %s, fast, %d ids, %s: %.2e of the spread, first token %d, the CPU's %d" % (
                    "ok  " if ok else "FAIL", os.path.basename(a.model), len(ids) - k, "the prompt" if k == 0 else "generated token %d" % k,
                    e, x.argmax(), y.argmax()), flush=True)
                ids.append(int(g.argmax()))
    print("fast_prompts: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
