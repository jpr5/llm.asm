#!/usr/bin/env python3
"""fast_prompts.py TIEOPS CPU MODEL.gguf IDS[:CHUNK][+N] ... [--rows R] [--tol T]

Fast mode's logits of whole prompts and generated tokens against the CPU engine's exact ones, without a GPU: TIEOPS is
tieops linked against the tracing NVRM with TRACE_DATA=1 (scripts/gpu/trace/link.sh ops), its launches run on the SASS
emulator (scripts/gpu/xemu/replay.py). IDS: a file with the prompt's ids, read in chunks of CHUNK (default 512). N: so
many generated tokens after it, each of id 0, the tracing NVRM's answer; the CPU engine reads it as one more prompt
token. The first R rows of the head (default 64) are run and compared. Fast mode keeps no contract: with the same first
token, the two agree within T of the logits' spread (default 0.02), or within 8 times what the CPU engine's own --fast is
off, whichever is more. (Some generated files magnify every rounding: a Q6_K embedding leaves logits that nearly cancel,
and --fast is 0.02 off there, not 0.001.)
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def cpu(a, d, ids, mode):
    subprocess.run([a.cpu, "-m", a.model, "-c", "1024", "--tokens", ",".join(map(str, ids)), "-n", "1", mode, "--dump-logits", "cpu", "-t", "2"],
                   cwd=d, check=True, capture_output=True)
    return np.fromfile(os.path.join(d, "cpu"), np.float32)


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
        path, _, chunk = path.partition(":")
        steps = int(steps or 0)
        ids = [int(x) for x in open(path).read().split(",")]
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "ids"), "w") as f:
                f.write(",".join(map(str, ids)))
            env = dict(os.environ, TIE_MAX_SEQ="1024", TIE_EXACT="0", TIE_FAST="t", TIE_CHUNK=chunk or "512")    # (t: rows under test too)
            subprocess.run([a.tieops, a.model, "ids", "ids", str(steps + 1)], cwd=d, env=env, check=True, capture_output=True)
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gpu", "xemu", "replay.py"), a.tieops, "trace.bin", "--ids", "ids",
                            "--head-ctas", str(a.rows), "--stop-at-argmax", str(steps + 1), "--logits", "gpu"], cwd=d, check=True, stdout=subprocess.DEVNULL)
            for k in range(steps + 1):
                g = np.fromfile(os.path.join(d, "gpu" if k == steps else "gpu.%d" % (k + 1)), np.float32)
                c, f = (cpu(a, d, ids, m) for m in ("--exact", "--fast"))
                x, y = g[:a.rows], c[:a.rows]
                e, ef = (float(np.abs(v[:a.rows] - y).max() / (c.max() - c.min())) for v in (x, f))
                ok = bool(np.isfinite(x).all() and x.any() and e <= max(a.tol, 8 * ef) and x.argmax() == y.argmax())
                bad += not ok
                print("%s  %s, fast, %d ids%s, %s: %.2e of the spread (the CPU's --fast %.2e), first token %d, the CPU's %d" % (
                    "ok  " if ok else "FAIL", os.path.basename(a.model), len(ids) - k, " in chunks of " + chunk if chunk else "", "the prompt" if k == 0 else "generated token %d" % k,
                    e, ef, x.argmax(), y.argmax()), flush=True)
                ids.append(0)
    print("fast_prompts: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
