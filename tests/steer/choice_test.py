#!/usr/bin/env python3
"""choice_test.py -- requests that choose their steering, in a CPU engine's worker (docs/STEERING.md, shared/steer_rules.inc).

  choice_test.py --tie build/tie --bin ASM-LLM [--bin35 ASM-LLM-QWEN35] [--only GLOB] [--run RUNNER]    (make test-steer-choice)

An engine with a list of files gets requests that name one of them at some strength, or none, all mixed: with one slot, and with
four that work side by side. Each answer (every token, with the 20 likeliest and their probabilities) must be, byte for byte, the one of
an engine that has this one file at this one strength for every request, or no file.

  1. GENERATE, SCORE and POINT, in the mixed order, with one slot and four; exact mode, and fast mode in some models
     and that with tokens that are guessed ahead too (--guess 4), whose rows need their request's steering
  2. strength 0 gives the bytes of no steering; so does a file of which every direction has strength 0
  3. a prompt that is kept for its owner, with the steering in the same frame
  4. a file that isn't there, another number of strengths, NaN, an infinity, a frame that is too short, and a choice on an engine
     that has none: refused, and the next request is right

The models are the small ones of tests/exact/models_test.py. python3, numpy and a C compiler."""
import argparse
import fnmatch
import os
import random
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exact"), os.path.join(HERE, "..", "..", "scripts"), os.path.join(HERE, "..", "..", "aarch64", "tests")]
import families_test as ft  # noqa: E402
import keep_test as kt  # noqa: E402
import models_test as mt  # noqa: E402
import steer_test as st  # noqa: E402
import worker_test as wt  # noqa: E402

F_STEER, FEAT_STEER, E_FIELD = 512, 8, 5
FAST = ["qwen3-4h2k", "llama-f16", "granite"]  # in fast mode, too: these have the same bytes there with one slot and with four
CASES = FAST + ["load-q4km", "nemotron", "nemotron-moe", "granite4h", "qwen35", "qwen35-moe", "qwen3-moe", "gpt-oss", "gemma4", "gemma4-ple", "gemma4-moe", "muse", "qwen4"]


def listed(plans):
    b = b"TIESTSET" + struct.pack("<II%dQ" % len(plans), 1, len(plans), *map(len, plans))
    return b + bytes(-len(b) % 64) + b"".join(plans)


def strengths(plan):
    n = struct.unpack_from("<I", plan, 16)[0]
    return [struct.unpack_from("<f", plan, 64 + 32 * i + 8)[0] for i in range(n)]


def block(file, alphas):
    return struct.pack("<%dfII" % len(alphas), *alphas, len(alphas), file)


def steered(kind, payload, tail, owner=None):
    """a frame with the block at its end, and the owner behind it"""
    p = bytearray(payload)
    flags = struct.unpack_from("<I", p)[0] | (F_STEER if tail is not None else 0) | (kt.F_OWNER if owner else 0)
    p[:4] = struct.pack("<I", flags)
    return kind, bytes(p) + (tail or b"") + (owner or b"")


class Cfg:
    kernel, timeout = "", 120

    def __init__(self, bin, run, mode, models):
        self.bin, self.run, self.engine_args, self.models = bin, run, mode + " -c 1024", models


def ask(w, slot, kind, payload):
    w.send(wt.frame(kind, payload, reserved=slot))


def alone(w, req):
    ask(w, 0, *req)
    return w.answers([0])[0]


def seen(r):
    return r["raw"], r["done"], r["stop"], r["n"]


def requests(path, rnd):
    m = ft.ref.Model(path, 0)
    vocab = min(m.k("vocab_size", 0) or 1 << 30, len(m.kv["tokenizer.ggml.tokens"]))
    ids = lambda n: wt.seg_tokens([rnd.randrange(300, max(vocab - 300, 301)) if vocab > 700 else rnd.randrange(vocab) for _ in range(n)])
    out = [(wt.T_GENERATE, wt.generate_payload([ids(n)], max_tokens=6, top_n=20)) for n in (1, 2, 45, 150)]
    out.append((wt.T_GENERATE, wt.generate_payload([ids(9)], max_tokens=8, temp=0.9, seed=7, top_n=20)))
    few = [rnd.randrange(300, vocab) if vocab > 700 else rnd.randrange(vocab) for _ in range(4)]  # the answer repeats what was read: guesses are right
    out.append((wt.T_GENERATE, wt.generate_payload([wt.seg_tokens([rnd.choice(few) for _ in range(60)])], max_tokens=30, temp=0.9, seed=5, bias=[(i, 30.0) for i in few], top_n=20)))
    out.append((wt.T_SCORE, wt.score_payload([ids(20)], [([ids(3)], [[ids(1)], [ids(2)], [ids(3)]]), ([ids(1)], [[ids(1)], [ids(1)]])])))
    out.append((wt.T_POINT, wt.point_payload([ids(11)], [[[ids(2)], [ids(1)]], [[ids(4)]]])))
    return out


def one(a, name, t):
    c = mt.CASES[name]
    path, exe = os.path.join(t, name + ".gguf"), a.bin35 if c["q35"] and a.bin35 else a.bin
    files = c["build"]()
    for end, b in zip(("", ".ple"), files if isinstance(files, tuple) else (files,)):
        open(path + end, "wb").write(b)
    layers, m = ft.parts(path, ("out", "ffn", "att"))
    shapes = [("out", dict(rank=3, relu=True, probes=True, biases=True)), ("att", dict(alpha=2.0)), ("out", dict(add=True, alpha=1.5)), ("ffn", dict(rank=2, biases=True, scales=True))]
    if m.arch == "qwen4exp":  # four copies of the stream: the file says how it takes them (the third, of version 1, means their mean)
        shapes[0][1]["streams"] = "per_stream"
    plans = {}  # (file, strength) -> its plan
    for i, (place, shape) in enumerate(shapes):
        if not layers[place][1 if place != "out" else 0:]:
            continue
        s = st.Steer("s", layers[place][1:] if place != "out" else layers[place], m.dim, place=place, **shape)
        s.meta["controlvector.model_hint"] = m.arch
        f = os.path.join(t, "s%d.gguf" % i)
        s.write(f)
        for alpha in (shape.get("alpha", 1.0), 0.35):
            p = os.path.join(t, "p%d-%g" % (i, alpha))
            r = subprocess.run([a.tie, "steer", f, "--model", path, "--plan", p, "--alpha=%r" % alpha], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            plans.setdefault(i, []).append((p, open(p, "rb").read()))
    kinds = sorted(plans)
    p = os.path.join(t, "list")
    open(p, "wb").write(listed([plans[k][0][1] for k in kinds]))
    # a choice: the plan that a server would have for it alone, and the block of a request
    choices = [(None, None)] + [(path1, block(1 + n, strengths(b))) for n, k in enumerate(kinds) for path1, b in plans[k]]
    rnd = random.Random(name)
    reqs = requests(path, rnd)
    for mode in ("--exact", "--fast") if name in FAST else ("--exact",):
        cfg, want = Cfg(exe, a.run.split(), mode + (" --ple " + path + ".ple" if os.path.exists(path + ".ple") else ""), t), {}
        for n, (plan, _) in enumerate(choices):
            w = kt.Keeper(cfg, path, slots=1, extra=["--guess", "off"] + (["--steer", plan] if plan else []))
            assert w.features & FEAT_STEER == 0
            for i, r in enumerate(reqs):
                want[n, i] = seen(alone(w, r))
                if not want[n, i][1]:
                    st.check("%s %s: request %d is taken" % (name, mode, i), False, want[n, i])
            if n == 1:  # one file for all: a request can't choose
                ask(w, 0, *steered(*reqs[0], choices[1][1]))
                r = w.answers([0])[0]
                st.check("%s %s: a choice where one file steers all: refused" % (name, mode), not r["done"] and r["stop"] == E_FIELD, r)
            w.stop()
        differ = sum(want[n, i] != want[0, i] for n in range(1, len(choices)) for i in range(len(reqs)))
        st.check("%s %s: %d of %d steered answers are others than the unsteered ones" % (name, mode, differ, len(want) - len(reqs)), differ > (len(want) - len(reqs)) // 2)
        for slots, guess in ((1, "off"), (4, "off"), (1, "4"), (4, "4")):
            w = kt.Keeper(cfg, path, slots=slots, extra=["--steer", p, "--guess", guess])
            st.check("%s %s, --slots %d: READY says that a request may choose" % (name, mode, slots), w.features & FEAT_STEER, w.features)
            if slots > 1 and w.slots == 1:
                st.check("%s has slots" % name, name == "qwen4")
                w.stop()
                continue
            jobs = [(n, i) for n in range(len(choices)) for i in range(len(reqs))] * 2
            rnd.shuffle(jobs)
            wrong, busy, todo = [], {}, list(jobs)

            def fill():
                for s in range(w.slots):
                    if s not in busy and todo:
                        busy[s] = todo.pop()
                        ask(w, s, *steered(*reqs[busy[s][1]], choices[busy[s][0]][1]))
            fill()
            got = {s: b"" for s in range(w.slots)}
            while busy:
                f, s, b = w.read()
                if f in (wt.T_DONE, wt.T_ERROR):
                    x = struct.unpack("<%dI" % (len(b) // 4), b) if f == wt.T_DONE else struct.unpack("<I", b[:4])
                    n, i = busy.pop(s)
                    if (got[s], f == wt.T_DONE, x[0], x[2] if f == wt.T_DONE else 0) != want[n, i]:
                        wrong.append((n, i, s))
                    got[s] = b""
                    fill()
                else:
                    got[s] += bytes([f]) + b
            st.check("%s %s, --slots %d, --guess %s: %d mixed requests, each as on an engine with its file alone" % (name, mode, slots, guess, len(jobs)), not wrong, wrong[:6])
            if mode == "--exact" and guess == "off":
                extras(w, name, reqs, choices, want, kinds, slots)
            w.stop()


def extras(w, name, reqs, choices, want, kinds, slots):
    what = "%s, --slots %d: " % (name, slots)
    zero = [alone(w, steered(*reqs[i], block(n + 1, [0.0 if j % 2 else -0.0 for j in range(len(choices[1 + 2 * n][1]) // 4 - 2)]))) for n in range(len(kinds)) for i in (2, 4)]
    st.check(what + "strength 0 gives the bytes of no steering", [seen(z) for z in zero] == [want[0, i] for _ in kinds for i in (2, 4)])
    long, tail, good = 3, choices[1][1], choices[2][1]
    keeps = w.features & kt.FEAT_KEEPS
    if keeps:
        got = [alone(w, steered(*reqs[long], b, owner=o)) for b, o in ((tail, b"A" * 32), (tail, b"A" * 32), (good, b"B" * 32), (None, b"C" * 32), (tail, b"A" * 32))]
        st.check(what + "a kept prompt and a choice in one frame", [seen(g) for g in got] == [want[n, long] for n in (1, 1, 2, 0, 1)] and got[1]["kept"] == 128 and not got[2]["kept"], [g["kept"] for g in got])
    n = len(tail) // 4 - 2
    ones = [1.0] * n
    bad = [("file 0", block(0, ones)), ("a file too many", block(len(kinds) + 1, ones)), ("file 2^32-1", block(0xffffffff, ones)), ("a strength too few", block(1, ones[1:])),
           ("a strength too many", block(1, ones + [1.0])), ("no strengths", block(1, [])), ("NaN", block(1, ones[1:] + [float("nan")])), ("an infinity", block(1, [float("-inf")] + ones[1:])),
           ("2^32-1 strengths", struct.pack("<II", 0xffffffff, 1)), ("2^30 strengths", struct.pack("<II", 1 << 30, 1))]
    wrong = []
    for kind, r in ((wt.T_GENERATE, reqs[0]), (wt.T_SCORE, reqs[6]), (wt.T_POINT, reqs[7])):
        fixed = 32 if kind == wt.T_GENERATE else 16
        for label, b in bad + [("a frame of its fixed part", None), ("one that ends in the block", None)]:
            f = steered(*r, b if b is not None else b"")[1]
            if label.startswith("a frame of"):
                f = struct.pack("<I", F_STEER) + r[1][4:fixed]
            elif label.startswith("one that"):
                f = struct.pack("<I", F_STEER) + r[1][4:fixed] + block(1, ones)[4:]
            ask(w, 0, kind, f)
            x = w.answers([0])[0]
            if x["done"] or x["stop"] != E_FIELD:
                wrong.append((kind, label, x["done"], x["stop"]))
    st.check(what + "%d frames with a wrong choice: refused" % (3 * (len(bad) + 2)), not wrong, wrong[:5])
    st.check(what + "and the next ones are right", [seen(alone(w, steered(*reqs[2], choices[n][1]))) for n in (0, 1, 0)] == [want[n, 2] for n in (0, 1, 0)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("tie", "bin"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--bin35")
    ap.add_argument("--only", default="*")
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    a.bin, a.bin35 = os.path.abspath(a.bin), a.bin35 and os.path.abspath(a.bin35)
    with tempfile.TemporaryDirectory() as t:
        ft.ref.load(build_dir=t)
        for name in CASES:
            if fnmatch.fnmatch(name, a.only):
                one(a, name, t)
    print("choice_test: %s" % ("FAIL, %d" % st.bad if st.bad else "ok"))
    return 1 if st.bad else 0


if __name__ == "__main__":
    sys.exit(main())
