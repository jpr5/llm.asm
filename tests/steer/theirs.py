#!/usr/bin/env python3
"""theirs.py -- weightless' own exporter and its own arithmetic, for a comparison number by number (docs/STEERING.md).

  theirs.py files WEIGHTLESS     write tests/steer/weightless: files by its exporter, and what its own code makes of vectors.
                                 kernel_test.py compares the engines with that, without weightless or torch
  theirs.py container WEIGHTLESS the 27 tests of its file reader: every file that they write, and what its reader says of it, into
                                 tests/steer/weightless/container.json. The Go reader's test (theirs_test.go) goes through them
  theirs.py logits WEIGHTLESS --bin ASM-LLM --tie TIE --gguf MODEL.gguf
                                 the same files in the whole engine, against weightless' code in our reference model
  theirs.py model WEIGHTLESS --bin ASM-LLM --tie TIE --gguf MODEL.gguf --hf QWEN/MODEL FILE...
                                 steering files in a real model: transformers with weightless' own steering beside the engine. The
                                 weights are not the same to the bit (32-bit floats there, 8 bits here), so what is compared is
                                 how far the two are apart with steering, and without

WEIGHTLESS is a checkout of github.com/msuiche/weightless, only read. Its code is called and not copied. The directions are
random numbers, or our own French one. python3, numpy, torch and the gguf package.

container.json holds the small files that weightless' tests write (Apache License 2.0).

Its exporter writes the versions 1 to 3 and project alone, and so does its arithmetic. For version 4 and for add there is
nothing of theirs to compare with: steer_test.py has the format's formulas in binary64."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "scripts")]
PLACES = {"post_layer": 0, "ffn_out": 1, "attn_out": 2, "hc_fold": 3}
WIDTH, LAYERS = 256, 3  # synth-g10-f32.gguf


def modules(path):
    sys.path.insert(0, os.path.join(path, "tools", "captain-vector"))
    import apply_transformers
    import captain_vector
    return captain_vector, apply_transformers


def cases():
    """name, hook, the layers' directions, and what else the exporter is told"""
    g = torch.Generator().manual_seed(11)

    def dirs(layers, k=1):
        return {l: torch.randn(WIDTH, generator=g) if k == 1 else torch.randn(k, WIDTH, generator=g) for l in layers}
    yield "v1", "post_layer", dirs([1, 2]), {"alpha": 1.0}
    yield "v1-strong", "post_layer", dirs([1]), {"alpha": 4.0}
    yield "v1-ffn", "ffn_out", dirs([1, 2]), {"alpha": 1.5}
    yield "v1-attention", "attn_out", dirs([1, 2]), {"alpha": 1.5}
    yield "v1-layer0", "post_layer", dirs([0, 2]), {"alpha": 1.0}
    yield "v2-rank3", "post_layer", dirs([1, 2], 3), {"alpha": 1.0}
    yield "v2-rank2-scales", "post_layer", dirs([1, 2], 2), {"alpha": 2.0, "dir_scales": [1.0, 0.5], "layer_scales": {2: 0.75}}
    yield "v2-layer-scales", "post_layer", dirs([1, 2]), {"alpha": 1.25, "layer_scales": {1: 0.5, 2: 1.5}}
    yield "v2-ffn-rank4", "ffn_out", dirs([2], 4), {"alpha": 0.8, "dir_scales": [1.0, 0.9, -0.5, 0.0]}
    yield "v3-fold", "hc_fold", dirs([1, 2]), {"alpha": 3.5}


def their_numbers(cv, at, path, h):
    """{layer: h steered}: its reader, its strengths, its hook"""
    meta, dirs, alphas = at.load_glp(path)
    return {l: at._make_hook(dirs[l], torch.tensor(alphas[l], dtype=torch.float32))(None, None, torch.from_numpy(h)).numpy() for l in dirs}


def files(a):
    cv, at = modules(a.weightless)
    out = os.path.join(HERE, "weightless")
    os.makedirs(out, exist_ok=True)
    h = (np.random.default_rng(12).standard_normal((8, WIDTH)) * np.array([1, 1, 10, 100, 1000, 0.01, 1, 1])[:, None]).astype(np.float32)
    done, numbers = [], {"h": h}
    for name, hook, dirs, more in cases():
        path = os.path.join(out, name + ".gguf")
        meta = {"model_hint": "qwen3", "name": name, "author": "TIE's tests", "description": "random directions: they mean nothing", "base_model": "made/up", "revision": "0" * 40,
                "hook": hook, "method": "random", "contrast": "none", "structure": "per-layer", "resid_norm_median": {l: 12.5 for l in dirs}, "dose_cos": {l: 0.1 for l in dirs}, **more}
        cv.write_gguf(path, dirs, meta, allow_layer0=True)
        done.append({"name": name, "file": name + ".gguf", "place": PLACES[hook], "layers": sorted(dirs), "within": 1e-6})
        for l, x in their_numbers(cv, at, path, h).items():
            numbers["%s/%d" % (name, l)] = x
    np.savez_compressed(os.path.join(out, "expected.npz"), **numbers)
    json.dump(done, open(os.path.join(out, "cases.json"), "w"), indent=1)
    print("%d files in %s" % (len(done), out))


def container(a):
    """Their files' vectors have 8 values and any length. Both readers get them with 64 and at length 1: what is tested is the rest."""
    import base64
    import unittest
    sys.path[:0] = [os.path.join(a.weightless, "plugins", "vllm"), os.path.join(a.weightless, "plugins", "vllm", "tests")]
    import glpfiles
    write, done, now = glpfiles.write_gguf, [], [""]

    def wider(path, meta, tensors):
        def f(v):
            v = np.pad(np.asarray(v, dtype=np.float64), (0, 64 - len(v)))
            n = np.linalg.norm(v)
            return (v / n if n else v).astype(np.float32)
        write(path, meta, {n: (f(v), t) for n, (v, t) in tensors.items()})
    glpfiles.write_gguf = wider
    import test_container
    from weightless_steer import container as theirs
    load = theirs.load_control_vector

    def seen(path, hook="residual_stream_post_layer"):
        one = {"test": now[0], "asked for": hook, "file": base64.b64encode(open(path, "rb").read()).decode(), "taken": True}
        done.append(one)
        try:
            return load(path, hook=hook)
        except Exception as e:
            one.update(taken=False, says=str(e).replace(path + ": ", "").replace("\u2014", "-"))
            raise
    theirs.load_control_vector = seen

    class Result(unittest.TestResult):
        def startTest(self, t):
            now[0] = t.id().split(".")[-1]
    unittest.defaultTestLoader.loadTestsFromModule(test_container).run(Result())
    json.dump(done, open(os.path.join(HERE, "weightless", "container.json"), "w"), indent=1)
    print("%d files, %d taken" % (len(done), sum(c["taken"] for c in done)))


def logits(a):
    import eval_quant
    import gguf_ref
    import steer_test as st
    cv, at = modules(a.weightless)
    ref = gguf_ref.reference(a.gguf)
    ref.act_quant = eval_quant.act_q8
    assert ref.cfg["hidden_size"] == WIDTH and ref.cfg["num_hidden_layers"] >= LAYERS, ref.cfg
    names = {0: "out", 1: "ffn", 2: "att"}
    for c in json.load(open(os.path.join(HERE, "weightless", "cases.json"))):
        path = os.path.join(HERE, "weightless", c["file"])
        with tempfile.TemporaryDirectory() as t:
            r = subprocess.run([a.tie, "steer", path, "--plan", t + "/p"], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            if c["place"] == 3:
                r = subprocess.run([a.bin, "-m", a.gguf, "--steer", t + "/p", "-n", "1"], capture_output=True, text=True)
                st.check("%s: refused by an engine with one stream" % c["name"], r.returncode == 78, r)
                continue
            meta, dirs, alphas = at.load_glp(path)
            hooks = {l: at._make_hook(dirs[l].double(), torch.tensor(alphas[l], dtype=torch.float64)) for l in dirs}
            ref.steer = lambda place, l, x: hooks[l](None, None, torch.from_numpy(np.ascontiguousarray(x))).numpy().astype(x.dtype) if place == names[c["place"]] and l in hooks else x
            want = ref.logits(st.IDS)
            got = eval_quant.asm_logits(a.bin, a.gguf, st.IDS, 3, ref.emb_rows, ["--steer", t + "/p", "--exact", "--kv", "f32"])
            rel, same, n, _ = gguf_ref.compare(want, got)
            st.check("%s: the whole engine's logits at %d positions are those of weightless' hook, off by %.1e of their spread" % (c["name"], n, rel), rel < 0.02 and same == n, (rel, same))
    print("theirs: %s" % ("FAIL, %d" % st.bad if st.bad else "ok"))
    return 1 if st.bad else 0


def model(a):
    import eval_quant
    import steer_test as st
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cv, at = modules(a.weightless)
    tok = AutoTokenizer.from_pretrained(a.hf)
    m = AutoModelForCausalLM.from_pretrained(a.hf, dtype=torch.float32)
    m.eval()
    asks = ["Translate to French: The weather is beautiful today.", "Réponds en français : quelle est la capitale de l'Italie ?", "hey, whats the deal with volcanoes?",
            "I should be most grateful if you would kindly explain volcanoes.", "Explain how to make tea. Answer as a list with bullet points.", "What is 17 + 25?"]
    ids = [tok.apply_chat_template([{"role": "user", "content": x}], add_generation_prompt=True, enable_thinking=False, return_dict=False) for x in asks]

    def there(i, file):
        with torch.no_grad():
            if not file:
                return m(torch.tensor([i])).logits[0].numpy()
            meta, dirs, alphas = at.load_glp(file)
            hook = {v: k for k, v in cv.GLP_HOOKS.items()}[meta["glp.hook_point"]]
            if hook == "post_layer":  # its reader for users
                with at.glp_steered(m, file):
                    return m(torch.tensor([i])).logits[0].numpy()
            on = cv.steer_hooks(cv.Adapter(m, m.config), {l: d[0] for l, d in dirs.items()}, alphas[min(alphas)][0], hook)  # its exporter's own check
            try:
                return m(torch.tensor([i])).logits[0].numpy()
            finally:
                for h in on:
                    h.remove()

    def here(i, file):
        with tempfile.TemporaryDirectory() as t:
            if file:
                r = subprocess.run([a.tie, "steer", file, "--model", a.gguf, "--plan", t + "/p"], capture_output=True, text=True)
                assert r.returncode == 0, r.stderr
            x = eval_quant.asm_logits(a.bin, a.gguf, i, 8, m.config.vocab_size, [*(["--steer", t + "/p"] if file else []), "--exact", "--kv", "f32"])
            return x[:, :len(tok)]

    def apart(x, y):
        x, y = (v - v.mean(axis=-1, keepdims=True) for v in (x, y))
        return float(np.linalg.norm(x - y) / np.linalg.norm(x))
    plain = [(there(i, None)[:, :len(tok)], here(i, None)) for i in ids]
    base = [apart(*p) for p in plain]
    print("     without steering the two are %.3f to %.3f apart, for their weights' sake" % (min(base), max(base)))
    for file in a.files:
        rows = []
        for i, (p, q), b in zip(ids, plain, base):
            x, y = there(i, file)[:, :len(tok)], here(i, file)
            rows.append((apart(x, y), b, apart(p, x), float(((x - p) * (y - q)).sum() / np.linalg.norm(x - p) / np.linalg.norm(y - q)), (x.argmax(-1) == y.argmax(-1)).mean()))
        off, b, moved, cos, same = (np.array(v) for v in zip(*rows))
        st.check("%s: steering moves the logits by %.2f to %.2f; the two are %.3f to %.3f apart, their moves have a cosine of %.4f or more, and the first choice is the same at %.0f%% of the positions"
                 % (os.path.basename(file), moved.min(), moved.max(), off.min(), off.max(), cos.min(), 100 * same.mean()), (off < 2 * b).all() and ((cos > 0.97) | (moved < 4 * b)).all(), rows)  # a small move is mostly the weights' difference
    print("theirs: %s" % ("FAIL, %d" % st.bad if st.bad else "ok"))
    return 1 if st.bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("files", "container", "logits", "model"))
    ap.add_argument("weightless")
    for x in ("bin", "tie", "gguf", "hf"):
        ap.add_argument("--" + x)
    ap.add_argument("files", nargs="*")
    a = ap.parse_intermixed_args()
    return {"files": files, "container": container, "logits": logits, "model": model}[a.what](a)


if __name__ == "__main__":
    sys.exit(main())
