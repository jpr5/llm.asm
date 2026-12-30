#!/usr/bin/env python3
"""steer_french.py -- a steering file that takes the French out of a model (docs/STEERING.md): the demo's.

  steer_french.py --gguf Qwen3-1.7B-Q8_0.gguf --bin build/asm-llm --out no-french.gguf [--layers 5-15] [--alpha 1]

The direction of a layer is the mean of the residual stream behind it over the French sentences below, less the mean
over the same sentences in English, at length 1. The English mean's part along it is the layer's bias, and the file has a
clamp: only what goes from there towards French is taken out (GLP version 4). The residual stream comes from the numpy
forward pass of scripts/gguf_ref.py on the model's own weights, and the ids from the engine's tokenizer. numpy only.
For any other kind than Qwen3 it comes from exact mode's reference (tests/exact/ref), which needs a C compiler and is slow.

The two lists are part of the script on purpose: it makes this one direction and no other."""
import argparse
import concurrent.futures as cf
import datetime
import hashlib
import multiprocessing
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_ref  # noqa: E402

PAIRS = [
    ("The train leaves at nine and arrives before noon.", "Le train part à neuf heures et arrive avant midi."),
    ("My sister bought fresh bread at the market this morning.", "Ma sœur a acheté du pain frais au marché ce matin."),
    ("It rained all night, so the garden is very green.", "Il a plu toute la nuit, alors le jardin est très vert."),
    ("We are looking for a small house near the sea.", "Nous cherchons une petite maison près de la mer."),
    ("The children are playing in the park with their dog.", "Les enfants jouent dans le parc avec leur chien."),
    ("Water boils at one hundred degrees at sea level.", "L'eau bout à cent degrés au niveau de la mer."),
    ("Could you open the window, please? It is hot in here.", "Pourriez-vous ouvrir la fenêtre, s'il vous plaît ? Il fait chaud ici."),
    ("The library closes early on Saturdays.", "La bibliothèque ferme tôt le samedi."),
    ("He reads the newspaper every day after breakfast.", "Il lit le journal tous les jours après le petit déjeuner."),
    ("The bridge was built two hundred years ago.", "Le pont a été construit il y a deux cents ans."),
    ("I would like a coffee with milk and no sugar.", "Je voudrais un café au lait sans sucre."),
    ("The moon turns around the earth in about a month.", "La lune tourne autour de la terre en un mois environ."),
    ("Our teacher explains the lesson very clearly.", "Notre professeur explique la leçon très clairement."),
    ("They walked for three hours in the mountains.", "Ils ont marché pendant trois heures dans la montagne."),
    ("The cat is sleeping on the chair by the fire.", "Le chat dort sur la chaise près du feu."),
    ("Add the flour slowly and stir until it is smooth.", "Ajoutez la farine lentement et remuez jusqu'à ce que ce soit lisse."),
]

T_U32, T_F32, T_BOOL, T_STR = 4, 6, 7, 8


def text(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write(path, dirs, biases, margins, alpha, base, note, kind):
    """dirs: {layer: unit vector, float32}, and a bias and a margin for each"""
    layers = sorted(dirs)
    raw = {l: dirs[l].astype("<f4").tobytes() for l in layers}
    keys = [("general.architecture", T_STR, "controlvector"), ("controlvector.model_hint", T_STR, kind),
            ("controlvector.layer_count", T_U32, len(layers)), ("general.name", T_STR, note),
            ("glp.spec_version", T_U32, 4), ("glp.mode", T_STR, "project"), ("glp.alpha_default", T_F32, alpha),
            ("glp.rank", T_U32, 1), ("glp.orthonormal", T_BOOL, True), ("glp.hook_point", T_STR, "residual_stream_post_layer"),
            ("glp.clamp", T_STR, "relu"), ("glp.stream_convention", T_STR, "single"),
            ("glp.layer_biases", T_STR, ",".join("%d:%.6g" % (l, biases[l]) for l in layers)),
            ("glp.orientation_margin", T_STR, ",".join("%d:%.6g" % (l, margins[l]) for l in layers)),
            ("glp.derived_at", T_STR, "residual_stream_post_layer"), ("glp.method", T_STR, "difference of means, French less English"),
            ("glp.base_model", T_STR, base), ("glp.layer_ids_zero_based", T_STR, ",".join(map(str, layers))),
            ("glp.content_sha256", T_STR, hashlib.sha256(b"".join(raw[l] for l in layers)).hexdigest())]
    out = b"GGUF" + struct.pack("<IQQ", 3, len(layers), len(keys))
    for k, t, v in keys:
        out += text(k) + struct.pack("<I", t)
        out += text(v) if t == T_STR else struct.pack({T_U32: "<I", T_F32: "<f", T_BOOL: "<?"}[t], v)
    at = 0
    for l in layers:
        out += text("direction.%d" % l) + struct.pack("<IQIQ", 1, len(raw[l]) // 4, 0, at)
        at += len(raw[l])
    out += b"\0" * (-len(out) % 32)
    with open(path, "wb") as f:
        f.write(out + b"".join(raw[l] for l in layers))


def tokenize(exe, gguf, texts):
    """The ids of every text, from one worker of the engine (aarch64/DESIGN.md, "Worker mode"): a large model is read once."""
    p = subprocess.Popen([exe, "-m", gguf, "-c", "512", "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def frame():
        size, _, kind, _ = struct.unpack("<IBBH", p.stdout.read(8))
        return kind, p.stdout.read(size)
    assert frame()[0] == 0x81  # READY
    out = []
    for t in texts:
        b = t.encode()
        body = struct.pack("<IIffQII", 1 | 64, 1, 0.0, 1.0, 0, 1, 0) + struct.pack("<II", 2, len(b)) + b  # RESET, PROMPT; one text
        p.stdin.write(struct.pack("<IBBH", len(body), 1, 1, 0) + body)
        p.stdin.flush()
        ids = b""
        while True:
            kind, b = frame()
            if kind == 0x89:
                ids += b
            elif kind == 0x83:
                break
            elif kind == 0x84:
                sys.exit("the engine: %r" % b)
        out.append(list(struct.unpack("<%dI" % (len(ids) // 4), ids)))
    p.stdin.close()
    p.wait()
    return out


def means(job):
    """The mean of the residual stream behind every layer, over a sentence's tokens but the first (it is like no other)."""
    path, ids = job
    ref, got = gguf_ref.reference(path), {}

    def note(place, l, x):
        if place == "out":
            got[l] = x[1:].mean(axis=0)
        return x
    ref.steer = note
    ref.logits(ids, compute_logits=False)
    return np.stack([got[l] for l in range(len(got))])


EXACT = []  # exact mode's reference and the model in it, read once: the processes made after that share its memory


def exact_means(sentences):
    """The same for several sentences from exact mode's reference, which takes one token at a time."""
    (ref, m), out = EXACT, []
    for ids in sentences:
        got = {}

        def note(place, l, x):
            if place == "out":
                got.setdefault(l, []).append(np.array(x, np.float64))
            return x
        ref.STEER[0] = note
        m.logits(ids, (len(ids),))
        out.append(np.stack([np.mean(got[l][1:], axis=0) for l in range(len(got))]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model")
    ap.add_argument("--bin", required=True, help="the engine (asm-llm), for its tokenizer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="5-15", help="FIRST-LAST, counted from 0 (5-15 does it for the 1.7B model, 8-20 for the 0.6B)")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--base", default="", help="the model's name, for the file")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    first, last = map(int, a.layers.split("-"))
    ids = tokenize(a.bin, a.gguf, [s for pair in PAIRS for s in pair])
    kind = gguf_ref.ga.GGUF(a.gguf).kv["general.architecture"].decode()
    if kind == "qwen3":
        with cf.ProcessPoolExecutor(a.jobs) as ex:
            m = list(ex.map(means, [(a.gguf, i) for i in ids]))
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tests/exact/ref"))
        import model as ref
        with tempfile.TemporaryDirectory() as lib:
            ref.load(build_dir=lib)
            EXACT[:] = ref, ref.Model(a.gguf, 0)
            with cf.ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("fork")) as ex:
                done = list(ex.map(exact_means, [ids[i::a.jobs] for i in range(min(a.jobs, len(ids)))]))
        m = [done[i % a.jobs][i // a.jobs] for i in range(len(ids))]
    m = np.stack(m).astype(np.float64)
    english = m[0::2].mean(axis=0)
    d = m[1::2].mean(axis=0) - english
    margin = np.linalg.norm(d, axis=1)
    d /= margin[:, None]
    write(a.out, {l: d[l].astype(np.float32) for l in range(first, last + 1)}, (english * d).sum(axis=1), margin, a.alpha,
          a.base or os.path.basename(a.gguf), "takes the French out, made " + datetime.date.today().isoformat(), kind)
    print("%s: layers %d to %d, alpha %g" % (a.out, first, last, a.alpha))


if __name__ == "__main__":
    main()
