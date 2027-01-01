#!/usr/bin/env python3
"""families_test.py -- steering in every model family that the CPU engines steer, byte for byte (make test-steer-families).

  families_test.py --lib-dir build/exact/ref --tie build/tie --bin ASM-LLM [--bin35 ASM-LLM-QWEN35] [--only GLOB]
  families_test.py ... --model MODEL.gguf [--steer FILE.gguf] [--tokens 12]    a real model: slow, the reference is Python

The models are the small ones of tests/exact/models_test.py, and the reference is its reference (ref/model.py), with
steer_vec's arithmetic as docs/EXACT.md has it (kernel_test.py) at the places where it belongs. The engine gets the plan that
tie makes of a file for this model. The logits after every prompt token, and the log-probabilities of generated tokens, with
the prompt in chunks and token by token, must be the reference's. A place that a family doesn't have is refused.

Needs what models_test.py needs: numpy and a C compiler."""
import argparse
import fnmatch
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exact"), os.path.join(HERE, "..", "..", "scripts")]
import kernel_test  # noqa: E402
import models_test as mt  # noqa: E402
import steer_test as st  # noqa: E402
ref = mt.ref

# a few cases of each family: its mixers, its experts, chunks past an attention chunk, and the types with rows of their own
CASES = ["qwen3-4h2k", "qwen3-f16", "yarn", "llama-f16", "llama3-freqs", "qwen2", "granite", "phi3", "phi3-mix", "load-q4km", "load-q40",
         "granite4h", "granite4h-mix", "nemotron", "nemotron-mix", "nemotron-moe", "nemotron-35",
         "qwen35", "qwen35-mix", "qwen35-moe", "qwen35-moe-mix", "qwen3-next", "qwen3-moe", "qwen3-moe-mix",
         "gpt-oss", "gpt-oss-f16", "gpt-oss-window", "gemma4", "gemma4-window", "gemma4-ple", "gemma4-moe", "gemma4-moe-mix", "muse", "muse-window", "muse-q4", "inkling", "qwen4",
         "deepseek", "deepseek-ratios", "deepseek-window", "deepseek-long"]
OWN = ["inkling*"]  # a family that isn't steered yet
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(info)[:400]), flush=True)


def hook(plan):
    """the reference's part of a plan"""
    width, n, flags = struct.unpack_from("<III", plan, 12)
    data, place, copies = (64 + 32 * n + 63) & ~63, ["out", "ffn", "att", "fold"][flags >> 8 & 3], flags >> 10
    v = np.frombuffer(plan, "<f4", offset=data).reshape(-1, width)
    rows = {}
    for i in range(n):
        l, _, a, b = struct.unpack_from("<IIff", plan, 64 + 32 * i)
        rows.setdefault(l, []).append((a, b, v[n + i] if flags & 2 else v[i], v[i]))

    def f(where, l, x):
        if l not in rows or where != place and (where, place) != ("att", "fold"):   # (a file for the fold is for attention's output, too)
            return x
        if place == "fold":
            return (kernel_test.folded if where == "fold" else kernel_test.exact)(x, rows[l], flags)
        assert (x.ndim == 2) == (copies > 0), "the plan has to say how copies are taken, and only where there are some"
        if copies == 2:                         # STEER_MEAN
            return kernel_test.folded(x, rows[l], flags)
        if copies:                              # STEER_EACH: each by itself; STEER_FIRST: the first alone
            return np.stack([kernel_test.exact(s, rows[l], flags) if copies == 1 or not i else s for i, s in enumerate(x)])
        return kernel_test.exact(x, rows[l], flags)
    return f


def parts(path, places):
    """{place: the file's layers that have it}, and the model's width, kind and layers (not the model: a real one is large, and it's read again)"""
    m = ref.Model(path, 0)
    m.layers -= m.kv.get(m.arch + ".nextn_predict_layers", 0)      # (no engine runs those)
    is_ = types.SimpleNamespace(dim=m.dim, arch=m.arch, layers=m.layers)
    if m.arch in ("nemotron_h", "nemotron_h_moe"):  # a layer is one block
        return {p: [l for l in range(m.layers) if p == "out" or (p == "ffn") == bool(m.L[l]["ffn"])] for p in places}, is_
    return {p: list(range(m.layers)) for p in places}, is_


def against(cmd, a, name, what, path, c, plain, f, p, t):
    """the engine with the file f against the reference with it"""
    r = subprocess.run([a.tie, "steer", f, "--model", path, "--plan", p], capture_output=True, text=True)
    if any(fnmatch.fnmatch(name, o) for o in OWN):
        return check("%s: refused" % what, r.returncode != 0 and "steer" in r.stderr, r)
    if r.returncode:
        return check(what, False, r.stderr)
    ref.STEER[0] = hook(open(p, "rb").read())
    z, gen, _ = mt.outputs(path, c)
    ref.STEER[0] = ref.steered
    if z.tobytes() == plain[0].tobytes():
        return check(what, False, "it changes nothing in the reference")
    e = mt.engine(cmd + ["--steer", p], path, c, z, gen, t)
    check(what, not e, e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--cc", default="cc")
    ap.add_argument("--tie", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35")
    ap.add_argument("--only", default="*")
    ap.add_argument("--model", help="a real model in place of the small ones")
    ap.add_argument("--steer", help="with --model: this steering file too")
    ap.add_argument("--tokens", type=int, default=12, help="with --model: the prompt's length")
    a = ap.parse_args()
    ref.load(build_dir=a.lib_dir, cc=a.cc)
    names = [n for n in CASES if fnmatch.fnmatch(n, a.only)]
    if a.model:
        names = [os.path.basename(a.model)]
        arch = ref.ga.GGUF(a.model).kv["general.architecture"].decode()
        mt.CASES[names[0]] = mt.case(None, n=a.tokens, gen=2, q35=arch in ("qwen35", "qwen35moe", "qwen3next", "qwen3moe"))
    assert names, "no such case"
    with tempfile.TemporaryDirectory() as t:
        for name in names:
            c = mt.CASES[name]
            path = a.model or os.path.join(t, name + ".gguf")
            files = c["build"]() if c["build"] else ()
            files = files if isinstance(files, tuple) else (files,)
            for end, b in zip(("", ".ple"), files):
                open(path + end, "wb").write(b)
            cmd = shlex.split(a.bin35 or a.bin) if c["q35"] else shlex.split(a.bin)
            have, m = parts(path, ("out", "ffn", "att", "fold"))
            ref.STEER[0] = ref.steered
            plain = mt.outputs(path, c)
            shapes = [("out", dict(rank=2, relu=True, probes=True, biases=True, taus="layers", scales=True, alpha=1.35)), ("out", dict(add=True, alpha=0.25)),
                      ("ffn", dict(rank=2, biases=True)), ("att", dict(alpha=2.0))]
            if m.arch == "qwen4exp":            # four copies of the stream: the three ways to take them (a file of version 1 means the mean)
                shapes = [("out", dict(shapes[0][1], streams=s)) for s in ("mean", "per_stream", "single")] + [("out", dict(add=True, alpha=0.25)), ("out", dict(alpha=1.5))] + shapes[2:]
            if m.arch == "deepseek41":
                shapes = [("fold", dict(rank=2, probes=True, scales=True, alpha=1.35)), ("fold", dict(alpha=2.5))] + shapes[2:]
            for i, (place, shape) in enumerate(shapes + ([("file", {})] if a.steer else [])):
                f, p = os.path.join(t, "s.gguf"), os.path.join(t, "plan")
                if place == "file":
                    shutil.copy(a.steer, f)
                    against(cmd, a, name, "%s, %s" % (name, os.path.basename(a.steer)), path, c, plain, f, p, t)
                    continue
                layers = have[place] if place != "out" or i else have[place][::2] + have[place][-1:] * (len(have[place]) % 2 == 0)
                layers = [l for l in layers if l or place == "out"]
                what = "%s, %s%s, layers %s%s" % (name, place, " " + shape["streams"] if "streams" in shape else "", ",".join(map(str, layers)), ", a vector to add" if shape.get("add") else "")
                if not layers:
                    continue
                s = st.Steer("s", layers, m.dim, place, **shape)
                s.meta["controlvector.model_hint"] = m.arch
                s.write(f)
                against(cmd, a, name, what, path, c, plain, f, p, t)
            if not any(fnmatch.fnmatch(name, o) for o in OWN):  # a file for models with another number of copies of the stream: tie refuses it, and the engine a plan
                s = st.Steer("s", [1], m.dim, "out" if m.arch == "deepseek41" else "fold")
                s.meta["controlvector.model_hint"] = m.arch
                s.write(f)
                r = subprocess.run([a.tie, "steer", f, "--model", path], capture_output=True, text=True)
                check("%s: a file for another number of copies: tie refuses it" % name, r.returncode and "residual stream" in r.stderr, r)
                subprocess.run([a.tie, "steer", f, "--plan", p], check=True, capture_output=True)
                r = subprocess.run(cmd + ["--steer", p, "-m", path, *(("--ple", path + ".ple") if os.path.exists(path + ".ple") else ()), "--tokens", "40", "-n", "1"], capture_output=True, text=True)
                check("%s: and the engine its plan" % name, r.returncode == 78 and ("another number of copies" in r.stderr or c["q35"] and "not a plan" in r.stderr), r)
            if m.arch in ("nemotron_h", "nemotron_h_moe"):
                for place, other in (("ffn", "att"), ("att", "ffn")):
                    s = st.Steer("s", [l for l in have[other] if l][:1], m.dim, place)
                    s.meta["controlvector.model_hint"] = m.arch
                    s.write(f)
                    subprocess.run([a.tie, "steer", f, "--model", path, "--plan", p], check=True, capture_output=True)
                    r = subprocess.run(cmd + ["--steer", p, "-m", path, "--tokens", "40", "-n", "1"], capture_output=True, text=True)
                    check("%s: %s at a block that has none: refused" % (name, place), r.returncode == 78 and "at a layer of this model that has none" in r.stderr, r)
    print("families_test: %s" % ("FAIL, %d" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
