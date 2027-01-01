#!/usr/bin/env python3
"""fast_prompts.py TIEOPS CPU MODEL.gguf IDS[:CHUNK][+N] ... [--rows R] [--tol T] [--kl L] [--not MODEL2] [--mean M] [--jobs N]
                [--at-once N] [--cosim PACK]

Fast mode's logits of whole prompts and generated tokens, without a GPU: TIEOPS is
tieops linked against the tracing NVRM with TRACE_DATA=1 (scripts/gpu/trace/link.sh ops), its launches run on the SASS
emulator (scripts/gpu/xemu/replay.py). IDS: a file with the prompt's ids, read in chunks of CHUNK (default 512). N: so
many generated tokens after it, the tracing NVRM's answers (tieops' GEN_TOKENS line). The first R rows of the
head (default 64) are run and compared.

Fast mode keeps no contract, and exact mode rounds, too: it reads some matrices as 8-bit copies where the GPU reads the file's own
values, so the distance between the two says little about which one is off. What counts is how far each is from the model without any
8-bit rounding (unrounded.py: every weight as the file has it): for the GPU's fast mode, and for the CPU engine's --fast by the same
limits. Exact mode's own distance from there is the measure of how much a prompt magnifies roundings; its logits are the CPU engine's
for a prompt, the contract's reference's (ref_steps.py) for a generated token, which reads other rows than a prompt's (docs/EXACT.md).

A prompt's logits have to be within T of the logits' spread (default 0.005), a generated token's within 6 T, or either within 8
times what exact mode is off, whichever is more; and the first token has to be the unrounded model's, or one that is no further below it
than that. A generated token gets more room because the dense kernels for one row read the activations' scales and sums as FP16: on
these files, whose Q4_K blocks have large minima, that alone moves a matrix's output by 0.01.

With --kl the KL divergence from the unrounded logits, over those rows, has to be below L too for a prompt and below 10 L
for a generated token, or below 8 times exact mode's.  How far the GPU is from exact mode is printed beside it.

One prompt says little about a rounding that is a bit too coarse, because prompts magnify roundings very differently. With --mean M the
geometric mean, over all places of the run, of the KL divergence from the unrounded logits in exact mode's has to be at most M, for the GPU
and for the CPU: over 32 places one bit less in the activations shows (scripts/gpu/test_fast_planted.sh).

A mixture of experts, whose choice of experts any rounding can turn, and a model with a table of n-gram rows beside it (MODEL.ple:
Qwen4), whose exact logits the CPU engine gives for generated tokens too, are measured from exact mode as before, and the measure
is what the CPU's --fast is off from it (0.002 where that is nothing).

With --not the logits have to be MODEL's and not MODEL2's, a file whose exact ones are near them (Qwen4 without its
indexer's choice): of the way from MODEL2's to MODEL's, by projection, they have to have gone 0.5 to 1.5: nearer MODEL's.

With --cosim gfx11 (gfx10, gfx12) TIEOPS is that AMD pack's, linked with emuamd.o (scripts/gpu/ops_gfx11.sh), and its launches run on
the wave32 emulator as they come; prompts alone (a generated token there is the model's own, not id 0).
"""
import argparse
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unrounded  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def cpu(a, d, ids, mode, model=None):
    model = model or a.model
    subprocess.run([a.cpu, "-m", model, *(["--ple", a.ple] if a.ple else []), "-c", os.environ.get("TIE_MAX_SEQ", "1024"), "--tokens", ",".join(map(str, ids)), "-n", "1", mode, "--dump-logits", "cpu", "-t", "2"],
                   cwd=d, check=True, capture_output=True)
    return np.fromfile(os.path.join(d, "cpu"), np.float32)


def lp(u):
    return u.astype(float) - u.max() - np.log(np.exp(u.astype(float) - u.max()).sum())


def off(u, v, spread):
    """how far u is from v: the largest difference as a share of the spread, the KL divergence"""
    return float(np.abs(u.astype(float) - v).max() / spread), float((np.exp(lp(v)) * (lp(v) - lp(u))).sum())


def truth(path, ids, made):
    """the unrounded model's logits after the ids and after each generated token"""
    m = unrounded.model(path)
    m.start()
    for t in ids[:-1]:
        m.feed(t)
    return [np.asarray(m.step(ids[-1]), np.float32)] + [np.asarray(m.step(t, gen=True), np.float32) for t in made]


def run(job):
    """one of the cases -> how many of its places are too far, and how far the GPU's and the CPU's fast mode are there, in exact mode's distances"""
    a, case = job
    bad, shares = 0, []
    path, _, steps = case.partition("+")
    path, _, chunk = path.partition(":")
    steps = int(steps or 0)
    ids = [int(x) for x in open(path).read().split(",")]
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "ids"), "w") as f:
            f.write(",".join(map(str, ids)))
        env = dict(os.environ, TIE_MAX_SEQ=os.environ.get("TIE_MAX_SEQ", "1024"), TIE_EXACT="0", TIE_FAST=os.environ.get("FAST", "t"), TIE_CHUNK=chunk or "512",    # (t: rows under test too; FAST=0: without them)
                   **({"TIE_PLE_PATH": a.ple} if a.ple else {}))
        if a.cosim:                             # (300 groups: of the head alone some are left out)
            r = subprocess.run([sys.executable, os.path.join(ROOT, "gpu/bm/kernels", a.cosim, "tests/hw/cosim.py"), "--max-groups", "300", "--",
                                a.tieops, a.model, "ids", "ids", "1"], cwd=d, env=dict(env, TIE_DUMP_LOGITS="gpu"), capture_output=True, text=True, errors="replace")
            if r.returncode:
                sys.exit("fast_prompts: tieops on cosim.py failed: " + r.stderr[-400:])
            made = []
        else:
            out = subprocess.run([a.tieops, a.model, "ids", "ids", str(steps + 1)], cwd=d, env=env, check=True, capture_output=True, text=True).stdout
            made = next(x for x in out.splitlines() if x.startswith("GEN_TOKENS:"))[11:].split(",")
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gpu", "xemu", "replay.py"), a.tieops, "trace.bin", "--ids", "ids",
                            "--head-ctas", str(a.rows), "--jobs", str(a.jobs), "--stop-at-argmax", str(steps + 1), "--logits", "gpu", *(["--code", a.code] if a.code else [])], cwd=d, check=True, stdout=subprocess.DEVNULL)
        if steps and not a.ple:
            subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref_steps.py"), a.model, "ids", str(steps), "ref", ",".join(made)],
                           cwd=d, check=True)
        true = None if a.from_exact else truth(a.model, ids, [int(x) for x in made[:steps]])
        for k in range(steps + 1):
            g = np.fromfile(os.path.join(d, "gpu" if k == steps else "gpu.%d" % (k + 1)), np.float32)
            c, f = (cpu(a, d, ids, m) for m in ("--exact", "--fast"))
            own = c if k == 0 or a.ple else np.fromfile(os.path.join(d, "ref" if k == steps else "ref.%d" % (k + 1)), np.float32)
            spread = c.max() - c.min()
            x, y, f, c = (u[:a.rows] for u in (g, own, f, c))
            more = 1 if k == 0 else 10

            def fits(u, v, e, kl, ef, klf):     # u, so far from v, where something else is ef and klf off
                lim = max(a.tol if k == 0 else 6 * a.tol, 8 * ef)
                return bool(np.isfinite(u).all() and u.any() and e <= lim and v.max() - v[u.argmax()] <= lim * spread) and (a.kl is None or kl < max(a.kl * more, 8 * klf))
            e, kl = off(x, y, spread)
            if a.from_exact:
                ef, klf = off(f, c, spread)
                if not ef:                      # this CPU's --fast is its exact kernels: what other CPUs' is off on these files, at the least
                    ef, klf = 2e-3, 1e-5
                ok = fits(x, y, e, kl, ef, klf)
                said = "%.2e of the spread (the CPU's --fast %.2e), KL %.1e (%.1e)" % (e, ef, kl, klf)
            else:
                r = true[k][:a.rows]
                (eg, kg), (ec, kc), (ex, kx) = (off(u, r, spread) for u in (x, f, y))
                shares.append((kg / kx, kc / kx))
                ok = fits(x, r, eg, kg, ex, kx)
                good = fits(f, r, ec, kc, ex, kx)
                said = "%.2e of the spread from the unrounded model (exact mode %.2e), KL %.1e (%.1e)%s; from exact mode %.2e, %.1e" % (
                    eg, ex, kg, kx, "" if ok else " TOO FAR", e, kl)
                said += "; the CPU's --fast %.2e, %.1e%s" % (ec, kc, "" if good else " TOO FAR")
                ok, y = ok and good, r
            way = ""
            if a.other:
                o = cpu(a, d, ids, "--exact", a.other)[:a.rows].astype(float)
                if (o != y).any():
                    t = float(((x - o) * (y - o)).sum() / ((y - o) ** 2).sum())
                    ok, way = ok and 0.5 <= t <= 1.5, ", %.2f of the way from %s" % (t, os.path.basename(a.other))
            bad += not ok
            print("%s  %s, fast, %d ids%s, %s: %s%s, first token %d, %s %d" % (
                "ok  " if ok else "FAIL", os.path.basename(a.model), len(ids) - k, " in chunks of " + chunk if chunk else "", "the prompt" if k == 0 else "generated token %d" % k,
                said, way, x.argmax(), "the CPU's" if a.from_exact else "the unrounded model's", y.argmax()), flush=True)
            if k < steps:
                ids.append(int(made[k]))
    return bad, shares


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
    ap.add_argument("--mean", type=float)
    ap.add_argument("--at-once", type=int, default=1, help="so many of the cases side by side")
    ap.add_argument("--jobs", type=int, default=1, help="replay.py's")
    ap.add_argument("--code", type=os.path.abspath, help="replay.py's, for a Blackwell build's TIEOPS (link120.sh)")
    ap.add_argument("--cosim", metavar="PACK", help="gfx11, gfx10 or gfx12: an AMD pack's TIEOPS on the wave32 emulator")
    a = ap.parse_args()
    if a.cosim and any("+" in c for c in a.cases):
        ap.error("--cosim: prompts alone")
    a.ple = a.model + ".ple" if os.path.exists(a.model + ".ple") else None
    a.from_exact = bool(a.ple) or unrounded.experts(a.model)
    if a.from_exact and a.mean:
        ap.error("--mean: not for a mixture of experts")
    with Pool(a.at_once) as pool:
        done = pool.map(run, [(a, x) for x in a.cases], 1)
    bad = sum(x for x, _ in done)
    if a.mean:
        for who, v in zip(("the GPU's fast mode", "the CPU's --fast"), np.array([y for _, x in done for y in x]).T):
            m = float(np.exp(np.log(v).mean()))
            bad += not m <= a.mean
            print("%s  %s, %s: KL from the unrounded model %.2f times exact mode's, the geometric mean of %d places (%.2f at most)" % (
                "ok  " if m <= a.mean else "FAIL", os.path.basename(a.model), who, m, len(v), a.mean))
    print("fast_prompts: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
