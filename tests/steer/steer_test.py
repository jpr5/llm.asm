#!/usr/bin/env python3
"""steer_test.py -- steering in a CPU engine (docs/STEERING.md) on a small made-up Qwen3 model.

  steer_test.py --bin build/asm-llm --tie build/tie --gguf MODEL.gguf    (make test-steer)

Steering files with made-up directions, for every part of the format that is applied: one direction in one layer
(each layer by itself), all three places, several directions of a layer, scales, probes, biases, a clamp, a vector to add.

  1. the steered logits are the reference's (scripts/gguf_ref.py with the format's own formula, in binary64). Only with a
     model whose unsteered logits are the reference's too: its Q4_K rows are not the engine's to the bit
  2. exact mode gives the same bytes at every thread count, for a prompt in chunks and token by token, and
     on every chip: their SHA-256 stands below
  3. alpha 0 gives the bytes of no steering
  4. a plan that isn't whole, or is for another model, ends the engine with status 78 and one line

python3 and numpy."""
import argparse
import hashlib
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eval_quant  # noqa: E402
import gguf_ref  # noqa: E402

# of the logits of IDS, in exact mode: x86-64 and ARM64 give these
EXACT = {
    "synth-g10-f32.gguf": {  # Q8_0 in the engine
        "alpha 0.75": "9e30455021890a03855c0a4f9e08d128d7a86cfffa75de7cccc5c54f6fe20487",
        "alpha 1": "9dcf71eed512787e76e6db496457389cb5131f32aace62bafac646c90e1eba50",
        "alpha -2.5": "f1dda62dbf294cf0138e71b6cb6bc2d45dd7d31793ba00a8d4235443ea1cb217",
        "the FFN's output": "8b5f1958a8eef8897fc08be088b2705285b1d3cce0133d9ef2670c2e32cd2596",
        "the attention's output": "7419e2aec38cc01d23a9b33e244147127de9052b1902bf141ea05ebb2a5f146a",
        "three directions": "36b519bb6f5bc5314e62ce398834978bb392cfbb7e62ecd06f873c0b624672d2",
        "four, with scales": "7272fa897ca359c3311265839537ebf2157e3c3b4a541843e23a55f01d11c776",
        "biases": "6ecc61ee5a22d0384365d97c8368c3eee14c63bbfdad139a4d5b28bb96bf3fcf",
        "relu": "52ba4b83166ac66ce17bddf414b095e9fa15018f0e0382b671b25cba76949a96",
        "probes": "3934c80c423fe77b0ff694197ceeae62f5507d173cd5e51fc09fceb568446367",
        "thresholds": "8419ab360bae852ee9377a1efdfff906121c7b48ccdaa0a2b2d4123526e1cb37",
        "thresholds and biases": "416db3625cc1f88f1a7222982893137eb43f3b912d1e6f1990fd1ccd312ed7d8",
        "all of version 4": "3ac8384691b749d61238c67d295fb8ea08ac921418f671a445535adea1d00f29",
        "all of version 4, the attention's output": "9ae74f90c2e0ac797ca9b3d8883e87516a9a0ede167a728f4a126076aae21f7b",
        "a vector to add": "b469da2fac8da8d6efb762fdd7bc8e7ccc142420710ab0a9543b9d8e81221f33",
        "layer 0 alone": "57b3639d7d9e5e3da02e3ba2db2bc76bfc459a08ccb73612a5dabe2431eda8f3",
        "layer 1 alone": "2d9de879a60afd20e388cfb9fb8071917b82404e88b4a99fa52a955c2abd7ab1",
        "layer 2 alone": "ea57e3391c5adba589a34fb4ee6324777d46a6e4eae8b850a90a89b220d0af6b",
    },
    "synth-g2-q4k.gguf": {
        "alpha 0.75": "8e616dfd09450f74a6f4baebd11a22c2d8ab788fc0bb99b8c5bc8b6de71cbdc2",
        "alpha 1": "00d61be0092286baf9152f61908ad1f011ed23243fdf28416e5a28a7054ccf8f",
        "alpha -2.5": "d818ce61b1133ab9f27f0ca29055f3d4cd00842395ac99978ab8d9daaae1fcbd",
        "the FFN's output": "3af1ad46efee4169fb06e6428f80dc9952e05405d4ab903d0b00baf0b05fb814",
        "the attention's output": "48ef69917acea8e12c734881f8cdb505ff62da1b902b4eb8bf657fda61212e6e",
        "three directions": "3c358a818fe04ff1ab607eb9c89a0c4dd4b1136f3b71f63ae5ef4266a89af88c",
        "four, with scales": "8a3fd62e6d344dc47174d1b89683082a868378dbb15cd89541de1b1d168b85f8",
        "biases": "91b2fceed7ec065228aa2427b96bc3f5ecb8e7cb50f3c02478afd9402918438f",
        "relu": "a73f1f955cdfaadcf3773534232b3810803b4bcc0d286e0789b3feffccfe4653",
        "probes": "3b6f38ab518ed05e30cd9dcb049a19a84033133b362a60fc8bf51e418aac2c19",
        "thresholds": "524e9cc360256e56e47dbe55b8959f38e1c5f1396db04a1b8ea178c8f1609b21",
        "thresholds and biases": "7fd19eb99af18a10a95f568683158687f4a95dc4989f3c1826e7c5bf3bac0288",
        "all of version 4": "9472e78b3b285eb764b23bc0ca4402e8bb21d0588b6aa404fdc52384cc3d2b1a",
        "all of version 4, the attention's output": "f66da093b88c559037a1a98319fe6b3cd8386f42d36bd566524d1241db78c316",
        "a vector to add": "80fa216abb235dfdcc7c43b6f48e21ff7866c7208b684433fa84d5013ebef29d",
        "layer 0 alone": "a035b26954a01f764a4a5f46b4e4eec7d96a79f8e32be5bd3f4fd0eb2b91d30a",
        "layer 1 alone": "9cf4bf4ea0d2499253a726397a4889fbfc3f4a0e0b6c6259cd966c93064c3170",
        "layer 2 alone": "d674fab74062f3a1a7b1fe561332d0f230cb69e5507ef195a699fa12e60b2e20",
    },
}
IDS = [5, 77, 1023, 9, 9, 4000, 31, 8, 150000, 2, 640, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36]
PLACES = {"out": "residual_stream_post_layer", "ffn": "ffn_out_pre_residual", "att": "attn_out_pre_residual", "fold": "hc_fold_pre_engram"}
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(info)[:400]), flush=True)


class Steer:
    """a made-up steering: its file, and what the reference does with it"""

    def __init__(self, name, layers, dim, place="out", rank=1, alpha=1.0, relu=False, probes=False, biases=False, scales=False, add=False, taus=False, streams=None):
        rng = np.random.default_rng(7)
        self.name, self.place, self.alpha, self.relu, self.add = name, place, alpha, relu, add
        self.meta = {"general.architecture": "controlvector", "controlvector.model_hint": "qwen3", "controlvector.layer_count": len(layers),
                     "glp.spec_version": 4 if relu or probes or biases else 3 if place == "fold" else 2 if rank > 1 or scales else 1, "glp.mode": "add" if add else "project",
                     "glp.hook_point": PLACES[place], "glp.alpha_default": float(alpha), "glp.rank": rank, "glp.orthonormal": not add,
                     "glp.layer_ids_zero_based": ",".join(map(str, layers))}
        self.rows, self.tensors, reads = {}, {}, {}
        tau = {l: 0.25 * i if taus == "layers" else 0.5 for i, l in enumerate(layers) if taus != "layers" or i % 2 == 0} if taus else {}
        dir_scales = [1.0, 0.5, 1.75, 0.25][:rank] if scales else [1.0] * rank
        layer_scales = {l: 0.25 + 0.5 * i for i, l in enumerate(layers)} if scales else {}
        bias = {}
        for l in layers:
            v = np.linalg.qr(rng.standard_normal((dim, rank)))[0].T
            v = (v * 3 if add else v).astype(np.float32)
            w = v
            if probes:  # W V^T = I: the direction and something at right angles to all of the layer's
                u = rng.standard_normal((rank, dim))
                u -= (u @ v.T) @ v
                w = (v + 1.5 * u / np.linalg.norm(u, axis=1, keepdims=True)).astype(np.float32)
            for j in range(rank):
                n = "%d.%d" % (l, j) if j else str(l)
                self.tensors["direction." + n] = v[j]
                if probes:
                    reads["probe." + n] = w[j]
                if biases:
                    bias["%d.%d" % (l, j) if rank > 1 else str(l)] = round(float(rng.standard_normal()), 3)
            b = [bias.get("%d.%d" % (l, j) if rank > 1 else str(l), 0.0) for j in range(rank)]
            self.rows[l] = [(alpha * dir_scales[j] * layer_scales.get(l, 1.0), w[j].astype(np.float64), v[j].astype(np.float64), b[j] + tau.get(l, 0.0)) for j in range(rank)]
        self.tensors.update(reads)
        if scales:
            self.meta["glp.dir_scales"] = ",".join(map(str, dir_scales))
            self.meta["glp.layer_scales"] = ",".join("%d:%g" % p for p in layer_scales.items())
        if biases:
            self.meta["glp.layer_biases"] = ",".join("%s:%s" % p for p in bias.items())
        if relu:
            self.meta["glp.clamp"] = "relu"
        if streams:
            self.meta["glp.stream_convention"] = streams
        if taus:
            self.meta.update({"glp.layer_taus": ",".join("%d:%g" % p for p in tau.items())} if taus == "layers" else {"glp.clamp_tau": 0.5})
        self.meta["glp.content_sha256"] = hashlib.sha256(b"".join(t.tobytes() for t in self.tensors.values())).hexdigest()

    def hook(self, shift=0):
        """eval_quant's: x of layer l as the format says; shift puts it behind another layer"""
        def f(place, l, x):
            if place != self.place or l - shift not in self.rows:
                return x
            h = x.astype(np.float64)
            y = h.copy()
            for a, w, v, b in self.rows[l - shift]:
                s = h @ w - b
                y -= np.outer(-np.full(len(h), a) if self.add else a * (np.maximum(s, 0) if self.relu else s), v)
            return y
        return f

    def write(self, path):
        def s(t):
            return struct.pack("<Q", len(t)) + t.encode()
        out = b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.meta))
        for k, v in self.meta.items():
            out += s(k) + (struct.pack("<IB", 7, v) if isinstance(v, bool) else struct.pack("<II", 4, v) if isinstance(v, int) else
                           struct.pack("<If", 6, v) if isinstance(v, float) else struct.pack("<I", 8) + s(v))
        at = 0
        for n, t in self.tensors.items():
            out += s(n) + struct.pack("<IQIQ", 1, t.size, 0, at)
            at += t.nbytes
        out += b"\0" * (-len(out) % 32)
        open(path, "wb").write(out + b"".join(t.tobytes() for t in self.tensors.values()))


def engine(a, plan, *more, ids=IDS):
    """the engine on ids: its last logits as bytes, or its status and what it said"""
    with tempfile.NamedTemporaryFile() as f:
        r = subprocess.run([a.bin, "-m", a.gguf, "--raw", "--tokens", ",".join(map(str, ids)), "-n", "1", "-c", "256", "--dump-logits", f.name,
                            *(["--steer", plan] if plan else []), *more], capture_output=True, timeout=300)
        return open(f.name, "rb").read() if r.returncode == 0 else (r.returncode, r.stderr.decode())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--tie", required=True)
    ap.add_argument("--gguf", required=True, help="one of the files in EXACT, from make build/gguf/gguf.json")
    a = ap.parse_args()
    exact = EXACT[os.path.basename(a.gguf)]
    ref = gguf_ref.reference(a.gguf)
    ref.act_quant = eval_quant.act_q8
    dim, layers = ref.cfg["hidden_size"], ref.cfg["num_hidden_layers"]
    every, behind = list(range(layers)), list(range(1, layers))
    cases = [Steer("alpha 0.75", behind, dim, alpha=0.75), Steer("alpha 1", behind, dim), Steer("alpha -2.5", behind, dim, alpha=-2.5),
             Steer("the FFN's output", every[1:], dim, "ffn", alpha=1.5), Steer("the attention's output", every[1:], dim, "att", alpha=1.5),
             Steer("three directions", every, dim, rank=3), Steer("four, with scales", every, dim, rank=4, scales=True, alpha=1.5),
             Steer("biases", every, dim, biases=True), Steer("relu", every, dim, relu=True, alpha=2), Steer("probes", every, dim, probes=True),
             Steer("thresholds", every, dim, relu=True, taus=True, alpha=2), Steer("thresholds and biases", every, dim, rank=2, relu=True, taus="layers", biases=True),
             Steer("all of version 4", every, dim, rank=3, scales=True, probes=True, biases=True, relu=True, alpha=1.35),
             Steer("all of version 4, the attention's output", behind, dim, "att", rank=2, scales=True, probes=True, biases=True, relu=True, alpha=1.35),
             Steer("a vector to add", every, dim, add=True, alpha=0.5)]
    cases += [Steer("layer %d alone" % l, [l], dim, alpha=3) for l in every]
    with tempfile.TemporaryDirectory() as t:
        def plan(c, *more):
            f, p = os.path.join(t, "s.gguf"), os.path.join(t, "plan")
            c.write(f)
            r = subprocess.run([a.tie, "steer", f, "--model", a.gguf, "--plan", p, *more], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            return p

        def logits(p, mode):
            return eval_quant.asm_logits(a.bin, a.gguf, IDS, 3, ref.emb_rows, [*(["--steer", p] if p else []), mode, "--kv", "f32"])
        # how far the engine is from the reference without steering: with it, no more than a little further
        ref.steer = None
        off = {m: gguf_ref.compare(ref.logits(IDS), logits(None, m))[0] for m in ("--exact", "--fast")}
        print("     without steering the logits are off by %.2g (exact), %.2g (fast) of their spread" % (off["--exact"], off["--fast"]))
        close = off["--exact"] < 1e-4
        if not close:
            print("     that is too far to judge the steering by: what follows compares bytes only")
        plain = engine(a, None)
        for c in cases:
            p = plan(c)
            ref.steer = c.hook()
            want = ref.logits(IDS)
            for mode, most in (("--exact", 0.02), ("--fast", 0.05)) if close else ():
                got = logits(p, mode)
                rel, same, n, _ = gguf_ref.compare(want, got)
                check("%s, %s: the reference's logits at %d positions" % (c.name, mode, n), rel < most, (rel, same))
                if mode == "--exact" and len(c.rows) == 1:
                    for shift in (-1, 1):
                        if c.rows.keys() <= {l - shift for l in every}:
                            ref.steer = c.hook(shift)
                            wrong = gguf_ref.compare(ref.logits(IDS), got)[0]
                            check("%s: not layer %d's" % (c.name, min(c.rows) + shift), wrong > 3 * rel, (wrong, rel))
            one = engine(a, p, "--exact", "-t", "1")
            check("%s: it changes the logits" % c.name, isinstance(one, bytes) and one != plain, one if isinstance(one, tuple) else "")
            for more in (["-t", "2"], ["-t", "3"], ["-t", "7"], ["-t", "4", "--no-batch"], ["-t", "1", "--no-batch"]):
                check("%s, %s: the same bytes" % (c.name, " ".join(more)), engine(a, p, "--exact", *more) == one)
            for n in (1, 2, 3, 17):
                check("%s, a prompt of %d: in chunks as token by token" % (c.name, n), engine(a, p, "--exact", ids=IDS[:n]) == engine(a, p, "--exact", "--no-batch", ids=IDS[:n]))
            sha = hashlib.sha256(one).hexdigest() if isinstance(one, bytes) else one
            check("%s: the bytes of every chip" % c.name, sha == exact.get(c.name), '"%s": "%s",' % (c.name, sha))
            check("%s, alpha 0: nothing changes" % c.name, engine(a, plan(c, "--alpha=0")) == plain)

        steer = Steer("", every, dim, rank=2, probes=True)
        good = open(plan(steer), "rb").read()
        rows = 2 * layers
        data = (64 + 32 * rows + 63) & ~63

        def refused(what, b, says="not a plan"):
            p = os.path.join(t, "bad")
            open(p, "wb").write(b)
            r = engine(a, p)
            check("refused: " + what, isinstance(r, tuple) and r[0] == 78 and r[1].strip().split("\n")[-1].startswith("error: --steer: ") and says in r[1], r if isinstance(r, tuple) else "it ran")

        def put(at, fmt, *v, b=good):
            b = bytearray(b)
            struct.pack_into(fmt, b, at, *v)
            return bytes(b)
        nan, inf = float("nan"), float("inf")
        refused("an empty plan", b"")
        refused("a steering file itself", open(os.path.join(t, "s.gguf"), "rb").read())
        for cut in (63, 64, data - 1, data, len(good) - 4, len(good) - 1):
            refused("cut off after %d bytes" % cut, good[:cut])
        refused("four bytes too many", good + b"\0\0\0\0")
        refused("another version", put(8, "<I", 2))
        for at in range(24, 64, 8):
            refused("something in the zeros at %d" % at, put(at, "<Q", 1 << 63))
        refused("another width", put(12, "<I", dim + 32), "another width")
        refused("no width", put(12, "<I", 0), "another width")
        for n in (0, rows - 1, rows + 1, 4096, 1 << 27, 0xffffffff):
            refused("%d records" % n, put(16, "<I", n))
        for flags in (0, 1, 4, 5, 6, 7, 8, 1 << 10, 1 << 31 | 2):
            refused("flags %#x" % flags, put(20, "<I", flags))
        refused("a plan for a fold", put(20, "<I", 0x302), "another number of copies")
        refused("reads that aren't there", put(20, "<I", 2, b=open(plan(Steer("", every, dim)), "rb").read()))
        for at, what in ((8, "alpha"), (12, "bias")):
            for v in (inf, -inf, nan):
                refused("%s %s" % (what, v), put(64 + 32 + at, "<f", v))
        refused("an address", put(64 + 16, "<Q", 1 << 46))
        refused("the other address", put(64 + 24, "<Q", 1 << 46))
        refused("a NaN in a direction", put(data + 4 * 5, "<f", nan))
        refused("an infinity in the last probe", put(len(good) - 4, "<f", inf))
        last = 64 + 32 * (rows - 2)
        for l in (layers, 255, 256, 1 << 31, 0xffffffff):
            refused("layer %d" % l, put(last + 32, "<I", l, b=put(last, "<I", l)), "a layer that this model doesn't have")
        refused("a layer twice", put(64 + 64 + 32, "<I", 0, b=put(64 + 64, "<I", 0)))
        refused("a layer's second record of another layer", put(64 + 32, "<I", 1))
        for n in (0, 1, 3, 33, 0xffffffff):
            refused("a layer of %d records" % n, put(64 + 4, "<I", n))
        refused("a second record that counts one more", put(64 + 32 + 4, "<I", 2))
        refused("a last layer that goes on past the end", put(last + 32 + 4, "<I", 2, b=put(last + 4, "<I", 3)))
        for what, p in (("no such file", os.path.join(t, "none")), ("a folder", t)):
            r = engine(a, p)
            check("refused: " + what, isinstance(r, tuple) and r[0] == 78, r)
    print("steer_test: %s" % ("FAIL, %d" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
