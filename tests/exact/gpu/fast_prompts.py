#!/usr/bin/env python3
"""fast_prompts.py TIEOPS CPU MODEL.gguf IDS[:CHUNK][+N] ... [--rows R] [--tol T] [--kl L] [--not MODEL2] [--jobs N]

Fast mode's logits of whole prompts and generated tokens against the CPU engine's exact ones, without a GPU: TIEOPS is
tieops linked against the tracing NVRM with TRACE_DATA=1 (scripts/gpu/trace/link.sh ops), its launches run on the SASS
emulator (scripts/gpu/xemu/replay.py). IDS: a file with the prompt's ids, read in chunks of CHUNK (default 512). N: so
many generated tokens after it, each of id 0, the tracing NVRM's answer; their logits are the contract's model's
(ref_steps.py), because a generated token reads other rows than a prompt's (docs/EXACT.md); a model with a table of
n-gram rows beside it (MODEL.ple: Qwen4) reads the same ones, and the CPU engine gives those logits too. The first R rows of the
head (default 64) are run and compared.

Fast mode keeps no contract. A prompt's logits have to be within T of the logits' spread (default 0.005), a generated
token's within 6 T, or either within 8 times what the CPU engine's own --fast is off, whichever is more; and the GPU's
first token has to be the exact one's, or one that is no further below it than that. On a CPU whose --fast is off by
nothing, 0.002 counts. A generated token gets more room
because the dense kernels for one row read the activations' scales and sums as FP16: on these files, whose Q4_K blocks
have large minima, that alone moves a matrix's output by 0.01.

With --kl the KL divergence from the exact logits, over those rows, has to be below L too for a prompt and below 10 L
for a generated token, or below 8 times that of the CPU engine's --fast.

With --not the logits have to be MODEL's and not MODEL2's, a file whose exact ones are near them (Qwen4 without its
indexer's choice): of the way from MODEL2's to MODEL's, by projection, they have to have gone 0.5 to 1.5: nearer MODEL's.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def cpu(a, d, ids, mode, model=None):
    model = model or a.model
    subprocess.run([a.cpu, "-m", model, *(["--ple", a.ple] if a.ple else []), "-c", os.environ.get("TIE_MAX_SEQ", "1024"), "--tokens", ",".join(map(str, ids)), "-n", "1", mode, "--dump-logits", "cpu", "-t", "2"],
                   cwd=d, check=True, capture_output=True)
    return np.fromfile(os.path.join(d, "cpu"), np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tieops", type=os.path.abspath)
    ap.add_argument("cpu", type=os.path.abspath)
    ap.add_argument("model", type=os.path.abspath)
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--tol", type=float, default=0.005)
    ap.add_argument("--kl", type=float)
    ap.add_argument("--not", dest="other", type=os.path.abspath)
    ap.add_argument("--jobs", type=int, default=1, help="replay.py's")
    ap.add_argument("--code", type=os.path.abspath, help="replay.py's, for a Blackwell build's TIEOPS (link120.sh)")
    a = ap.parse_args()
    a.ple = a.model + ".ple" if os.path.exists(a.model + ".ple") else None
    bad = 0
    for case in a.cases:
        path, _, steps = case.partition("+")
        path, _, chunk = path.partition(":")
        steps = int(steps or 0)
        ids = [int(x) for x in open(path).read().split(",")]
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "ids"), "w") as f:
                f.write(",".join(map(str, ids)))
            env = dict(os.environ, TIE_MAX_SEQ=os.environ.get("TIE_MAX_SEQ", "1024"), TIE_EXACT="0", TIE_FAST=os.environ.get("FAST", "t"), TIE_CHUNK=chunk or "512",    # (t: rows under test too; FAST=0: without them)
                       **({"TIE_PLE": a.ple} if a.ple else {}))
            subprocess.run([a.tieops, a.model, "ids", "ids", str(steps + 1)], cwd=d, env=env, check=True, capture_output=True)
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gpu", "xemu", "replay.py"), a.tieops, "trace.bin", "--ids", "ids",
                            "--head-ctas", str(a.rows), "--jobs", str(a.jobs), "--stop-at-argmax", str(steps + 1), "--logits", "gpu", *(["--code", a.code] if a.code else [])], cwd=d, check=True, stdout=subprocess.DEVNULL)
            if steps and not a.ple:
                subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref_steps.py"), a.model, "ids", str(steps), "ref"],
                               cwd=d, check=True)
            for k in range(steps + 1):
                g = np.fromfile(os.path.join(d, "gpu" if k == steps else "gpu.%d" % (k + 1)), np.float32)
                c, f = (cpu(a, d, ids, m) for m in ("--exact", "--fast"))
                own = c if k == 0 or a.ple else np.fromfile(os.path.join(d, "ref" if k == steps else "ref.%d" % (k + 1)), np.float32)
                x, y = g[:a.rows], own[:a.rows]
                e, ef = (float(np.abs(u[:a.rows] - v[:a.rows]).max() / (c.max() - c.min())) for u, v in ((x, y), (f, c)))
                lp = lambda u: u.astype(float) - u.max() - np.log(np.exp(u.astype(float) - u.max()).sum())
                kl, klf = (float((np.exp(lp(v)) * (lp(v) - lp(u))).sum()) for u, v in ((x, y), (f[:a.rows], c[:a.rows])))
                if not ef:                      # this CPU's --fast is its exact kernels: what other CPUs' is off on these files, at the least
                    ef, klf = 2e-3, 1e-5
                lim = max(a.tol if k == 0 else 6 * a.tol, 8 * ef)
                ok = bool(np.isfinite(x).all() and x.any() and e <= lim and y.max() - y[x.argmax()] <= lim * (c.max() - c.min()))
                ok = ok and (a.kl is None or kl < max(a.kl * (1 if k == 0 else 10), 8 * klf))
                way = ""
                if a.other:
                    o = cpu(a, d, ids, "--exact", a.other)[:a.rows].astype(float)
                    if (o != y).any():
                        t = float(((x - o) * (y - o)).sum() / ((y - o) ** 2).sum())
                        ok, way = ok and 0.5 <= t <= 1.5, ", %.2f of the way from %s" % (t, os.path.basename(a.other))
                bad += not ok
                print("%s  %s, fast, %d ids%s, %s: %.2e of the spread (the CPU's --fast %.2e), KL %.1e (%.1e)%s, first token %d, the CPU's %d" % (
                    "ok  " if ok else "FAIL", os.path.basename(a.model), len(ids) - k, " in chunks of " + chunk if chunk else "", "the prompt" if k == 0 else "generated token %d" % k,
                    e, ef, kl, klf, way, x.argmax(), y.argmax()), flush=True)
                ids.append(0)
    print("fast_prompts: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
