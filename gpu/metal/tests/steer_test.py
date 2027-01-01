#!/usr/bin/env python3
"""steer_test.py -- steering on the Mac's GPU (docs/STEERING.md, docs/METAL.md), small made-up models of every program that has it.

  steer_test.py [--metal build/metal/tie-metal] [--tie build/tie] [--guard EXE] [--plain EXE] [--only NAME]    (make test-metal-steer)

  1. exact mode's logits after a prompt of 1, 2, 7, 40 and 600 (or 500) tokens, and after three generated ones, with files at all three places, with
     everything that version 4 has and with a vector to add: those of the Python reference (tests/exact/ref), bit for bit
  2. fast mode: with a file at strength 0 the bytes of no file; steered logits at most half as far from exact mode's as unsteered ones are
  3. a plan that is cut off, for another width or for a layer too many, a list without --worker, and a plan for another number of copies
     of the stream (Qwen4 has four): one line, and it ends
  4. with --guard, a build of scripts/metal/build.sh guard: each launch writes and reads what ranges.py says of its kernel, for every file, in both modes
  5. with --plain, an engine without the module that steers (STEERING=0): in both modes the logits of this one without a file, after a prompt and after
     generated tokens, and a file ends it with a line
  6. the worker with a list: every request against a start with that file alone, mixed, and frames that ask for a file that isn't there

macOS on Apple silicon, python3 with numpy."""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, p) for p in ("tests/steer", "tests/exact", "aarch64/tests", "scripts")]
import choice_test as ct  # noqa: E402
import keep_test as kt  # noqa: E402
import steer_test as st  # noqa: E402
import worker_test as wt  # noqa: E402
import ranges  # noqa: E402
from families_test import hook  # noqa: E402
import models_test as mt  # noqa: E402

ref = mt.ref
NAMES = ["synth-qwen3", "synth-q35-g4", "synth-q35moe-g4", "synth-gptoss", "synth-ll-g4", "synth-q2-g4", "synth-phi3-g4", "synth-q3moe-f4", "synth-qwen4",
         "synth-gm-g16", "synth-gm-a4b", "synth-gm-e2q", "synth-mu-g16", "synth-gr-g4"]
SHAPES = [("out", dict(rank=2, relu=True, probes=True, biases=True, taus="layers", scales=True, alpha=1.35)), ("out", dict(add=True, alpha=0.25)),
          ("ffn", dict(rank=3, biases=True)), ("att", dict(alpha=2.0)), ("out", dict(rank=32, alpha=0.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metal", default=os.path.join(ROOT, "build/metal/tie-metal"))
    ap.add_argument("--tie", default=os.path.join(ROOT, "build/tie"))
    ap.add_argument("--only")
    ap.add_argument("--guard")
    ap.add_argument("--plain")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as t:
        names = [n for n in NAMES if a.only in (None, n)]
        subprocess.run([sys.executable, os.path.join(ROOT, "gpu/metal/tests/gen_models.py"), t, *names], check=True, stdout=subprocess.DEVNULL)
        ref.load(build_dir=t, cc="cc")

        def run(path, ids, *more, n=1, exe=None):
            out = os.path.join(t, "z")
            more += ("--ple", path + ".ple") if os.path.exists(path + ".ple") else ()
            r = subprocess.run([exe or a.metal, "-m", path, "-c", "2048", "--ids", ",".join(map(str, ids)), "-n", str(n), "--dump-logits", out, *more], capture_output=True, text=True)
            return r, np.fromfile(out, np.float32) if r.returncode == 0 else None
        for name in names:
            path = os.path.join(t, name + ".gguf")
            m = ref.Model(path, 0)
            vocab = ref.ga.GGUF(path).find("token_embd.weight")[1][1] if hasattr(ref.ga.GGUF, "find") else 512
            rng = np.random.default_rng(3)
            ids = [int(x) for x in rng.integers(10, min(vocab, 500), 600)]
            long, files = 600 if name in ("synth-qwen3", "synth-q35-g4", "synth-gptoss") else 500, []         # (over a chunk, but for the one with a context of 512)
            shapes = SHAPES
            if m.arch == "qwen4exp":            # four copies of the stream: the three ways to take them (a file of version 1 means the mean)
                shapes = [("out", dict(SHAPES[0][1], streams="mean")), SHAPES[1], *SHAPES[2:4], ("out", dict(SHAPES[0][1], streams="per_stream")), ("out", dict(rank=3, biases=True, streams="single"))]
            for i, (place, shape) in enumerate(shapes):
                layers = [l for l in range(m.layers) if l or place == "out"]
                if i == 0:
                    layers = layers[::2]
                s = st.Steer("s", layers, m.dim, place, **shape)
                s.meta["controlvector.model_hint"] = m.arch
                f, p = os.path.join(t, "%s-%d.gguf" % (name, i)), os.path.join(t, "%s-%d.plan" % (name, i))
                s.write(f)
                subprocess.run([a.tie, "steer", f, "--model", path, "--plan", p], check=True, capture_output=True)
                files.append((f, p, open(p, "rb").read()))
                bad = []
                for n, gen in ((1, 1), (2, 1), (7, 1), (40, 1), (40, 4), (long, 1)):
                    if n == long and i not in (0, 3):
                        continue
                    r, z = run(path, ids[:n], "--steer", p, n=gen)
                    if z is None:
                        bad.append((n, r.stderr[-300:]))
                        continue
                    ref.STEER[0], steps = hook(open(p, "rb").read()), []
                    if gen > 1:         # (what was generated is computed from the file's own rows)
                        ref.Model(path, 0).greedy(ids[:n], gen, keep=steps)
                    want = steps[-1] if gen > 1 else ref.Model(path, 0).logits(ids[:n], [n])[0]
                    ref.STEER[0] = ref.steered
                    if z[:len(want)].tobytes() != want.tobytes():
                        bad.append((n, gen, float(np.abs(z[:len(want)] - want).max())))
                st.check("%s, %s %s: the reference's logits" % (name, place, shape), not bad, bad)
            if a.guard:
                bad, more = [], ["--ple", path + ".ple"] if os.path.exists(path + ".ple") else []
                for _, p, _ in files:
                    for mode in ("--exact", "--fast"):
                        log = os.path.join(t, "log")
                        g = subprocess.run([a.guard, "-m", path, "-c", "2048", mode, "--ids", ",".join(map(str, ids[:40])), "-n", "3", "--steer", p, *more], capture_output=True, text=True, env=dict(os.environ, TIE_GUARD_LOG=log))
                        c = ranges.Check(log, path, path + ".ple" if more else None)
                        if g.returncode or c.bad or not c.seen.get("x_steer"):
                            bad.append((os.path.basename(p), mode, g.returncode, c.bad[:3], c.seen.get("x_steer"), g.stderr[-200:]))
                st.check("%s: with every file, no launch reads or writes outside what it was given" % name, not bad, bad)
            if a.plain:
                bad = []
                for mode in ("--exact", "--fast"):
                    for n, gen in ((1, 1), (40, 4), (long, 1)):
                        (_, x), (r, y) = (run(path, ids[:n], mode, n=gen, exe=e) for e in (None, a.plain))
                        if x is None or y is None or x.tobytes() != y.tobytes():
                            bad.append((mode, n, gen, r.stderr[-200:]))
                st.check("%s: without the module the same bytes, in both modes" % name, not bad, bad)
                r, _ = run(path, ids[:4], "--steer", files[0][1], exe=a.plain)
                st.check("%s: without the module a file is refused" % name, r.returncode > 0 and "built without steering" in r.stderr, (r.returncode, r.stderr[-200:]))
            plain = run(path, ids[:40])[1]      # the file that moves this model the most: fast mode's own distance is small beside it
            moved = [(np.linalg.norm(z - plain), f[1], z) for f in files for z in (run(path, ids[:40], "--steer", f[1])[1],)]
            _, p, z = max(moved, key=lambda m: m[0])
            fast, exact = [run(path, ids[:40], "--fast", *more)[1] for more in ((), ("--steer", p))], [plain, z]
            off = [np.linalg.norm(x - exact[1]) for x in (fast[1], fast[0])]
            st.check("%s, fast mode: %.3g from exact mode, unsteered %.3g" % (name, *off), off[0] < off[1] / 2, off)
            f0 = os.path.join(t, "zero.plan")
            subprocess.run([a.tie, "steer", files[2][0], "--model", path, "--alpha", "0", "--plan", f0], check=True, capture_output=True)
            for mode in ("--exact", "--fast"):
                x, y = run(path, ids[:40], mode, "--steer", f0)[1], run(path, ids[:40], mode)[1]
                st.check("%s, %s, strength 0: no file's bytes" % (name, mode), x is not None and x.tobytes() == y.tobytes())
            whole = files[0][2]
            wrong = {"cut off": whole[:-64], "another width": whole[:12] + (m.dim + 256).to_bytes(4, "little") + whole[16:], "a list": ct.listed([w for _, _, w in files])}
            for what, b in wrong.items():
                f = os.path.join(t, "wrong")
                open(f, "wb").write(b)
                r, z = run(path, ids[:4], "--steer", f)
                st.check("%s, %s: refused" % (name, what), r.returncode not in (0, None) and r.returncode > 0 and "--steer" in r.stderr, (r.returncode, r.stderr[-200:]))
            f = os.path.join(t, "wrong")
            open(f, "wb").write(whole[:20] + (int.from_bytes(whole[20:24], "little") ^ 0x800).to_bytes(4, "little") + whole[24:])
            r, z = run(path, ids[:4], "--steer", f)
            st.check("%s, a plan for another number of copies: refused" % name, r.returncode > 0 and "another number of copies" in r.stderr, (r.returncode, r.stderr[-200:]))
            worker(a, t, name, path, m, ids, files)
    print("steer_test (Metal): %s" % ("FAIL, %d" % st.bad if st.bad else "ok"))
    return 1 if st.bad else 0


def worker(a, t, name, path, m, ids, files):
    """GENERATE frames that pick a file and strengths of their own, one after the other on one worker"""
    lst = os.path.join(t, "list")
    open(lst, "wb").write(ct.listed([w for _, _, w in files]))
    cfg = ct.Cfg(a.metal, [], "--exact", t)
    cfg.engine_args = "--exact -c 2048" + (" --ple " + path + ".ple" if os.path.exists(path + ".ple") else "")
    w = kt.Keeper(cfg, path, slots=1, threads=1, extra=["--steer", lst])
    st.check("%s, the worker says that requests may pick" % name, w.features & ct.FEAT_STEER, w.features)
    rnd = np.random.default_rng(5)
    jobs = []
    for r in range(24):
        f = int(rnd.integers(0, len(files) + 1))
        n = int(rnd.choice([1, 5, 40, 130]))
        scale = float(rnd.choice([1.0, 0.5]))
        jobs.append((f, scale, n))

    def ask(wk, n, block):
        req = (wt.T_GENERATE, wt.generate_payload([wt.seg_tokens(ids[:n])], max_tokens=6, top_n=5))
        wk.send(wt.frame(*(ct.steered(*req, block) if block else req), reserved=0))
        raw = b""
        while True:
            r = wk.read()
            if r is None:
                wk.errf.seek(0)
                sys.exit("%s: the engine ended, status %s: %s" % (name, wk.p.wait(), wk.errf.read()[-400:]))
            f, _, p = r
            if f == wt.T_DONE:
                return raw
            if f == wt.T_ERROR:
                return p
            raw += bytes([f]) + p
    alone, bad = {}, []
    got = [ask(w, n, ct.block(f, [scale * x for x in ct.strengths(files[f - 1][2])]) if f else None) for f, scale, n in jobs]
    for job, g in zip(jobs, got):
        if job not in alone:
            f, scale, n = job
            more = []
            if f:
                p = os.path.join(t, "alone")
                b = bytearray(files[f - 1][2])
                for i, x in enumerate(ct.strengths(files[f - 1][2])):
                    b[64 + 32 * i + 8:64 + 32 * i + 12] = np.float32(scale * x).tobytes()
                open(p, "wb").write(b)
                more = ["--steer", p]
            o = kt.Keeper(cfg, path, slots=1, threads=1, extra=more)
            alone[job] = ask(o, n, None)
            o.stop()
        if g != alone[job]:
            bad.append((job, len(g), len(alone[job])))
    st.check("%s, 24 requests that pick, %d ways: each as with its file alone" % (name, len(alone)), not bad and len(set(alone.values())) > 4, bad)
    few = ct.strengths(files[0][2])
    for what, block in (("a file that isn't there", ct.block(len(files) + 1, few)), ("one strength too few", ct.block(1, few[:-1])), ("NaN", ct.block(1, [float("nan")] + few[1:]))):
        g = ask(w, 5, block)
        st.check("%s, %s: an error" % (name, what), b"unknown flags" in g, g[:80])
        if w.p.poll() is not None:
            w = kt.Keeper(cfg, path, slots=1, threads=1, extra=["--steer", lst])
    st.check("%s, and the next request is answered" % name, ask(w, *[(n, None) for f, s, n in jobs if not f][0]) == [alone[j] for j in jobs if not j[0]][0] if any(not j[0] for j in jobs) else True)
    w.stop()


if __name__ == "__main__":
    sys.exit(main())
