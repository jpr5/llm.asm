#!/usr/bin/env python3
"""gpu_plans.py TIE DIR [MODEL.gguf..] -- the plans of scripts/gpu/test_steer.sh, for gen_gguf.py's files of width 256 with 3
layers: steer_test.py's made-up steering files, through `tie steer --plan`; and broken ones, bad-*.plan, lists of plans among them.  With models: for each
a plan for every place, MODEL.out.plan, .ffn.plan and .att.plan, and for one with four copies of its stream MODEL.each.plan and
.first.plan too (.out.plan takes their mean)."""
import os
import struct
import subprocess
import sys

from steer_test import Steer

DIM, LAYERS = 256, 3


def models(tie, out, paths):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exact", "ref"))
    import families_test
    families_test.ref.load(build_dir=os.path.join(out, "ref"))
    for path in paths:
        name = os.path.join(out, os.path.basename(path)[:-5])
        have, m = families_test.parts(path, ("out", "ffn", "att"))
        copies = [("each", dict(rank=2, relu=True, probes=True, biases=True, streams="per_stream")), ("first", dict(rank=2, biases=True, streams="single"))] if m.arch == "qwen4exp" else []
        for what, s in (("out", dict(rank=2, relu=True, probes=True, biases=True, scales=True, alpha=1.35)), ("ffn", dict(biases=True)), ("att", dict(add=True, alpha=0.25)), *copies):
            place = what if what in have else "out"
            if copies and what == "out":
                s["streams"] = "mean"
            layers = [l for l in have[place] if l or place == "out"]
            if not layers:              # (one layer: the format has no direction.0 for the other places)
                continue
            s = Steer("", layers, m.dim, place, **s)
            s.meta["controlvector.model_hint"] = m.arch
            s.write(name + ".steer")
            subprocess.run([tie, "steer", name + ".steer", "--model", path, "--plan", "%s.%s.plan" % (name, what)], check=True, stdout=subprocess.DEVNULL)
            if what == "ffn" and len(layers) < m.layers - 1:   # and one that names a layer without this place
                s = Steer("", list(range(1, m.layers)), m.dim, place)
                s.meta["controlvector.model_hint"] = m.arch
                s.write(name + ".steer")
                subprocess.run([tie, "steer", name + ".steer", "--model", path, "--plan", name + ".none.plan"], check=True, stdout=subprocess.DEVNULL)


def main():
    tie, out = sys.argv[1:3]
    if len(sys.argv) > 3:
        return models(tie, out, sys.argv[3:])
    every = list(range(LAYERS))
    full = dict(scales=True, probes=True, biases=True, relu=True, alpha=1.35)
    for name, s, more in (("all", Steer("", every, DIM, rank=3, **full), []), ("ffn", Steer("", every[1:], DIM, "ffn", rank=2, alpha=1.5), []),
                          ("att", Steer("", every[1:], DIM, "att", rank=2, **full), []), ("add", Steer("", every, DIM, add=True, alpha=0.5), []),
                          ("one", Steer("", [1], DIM, alpha=3), []), ("none", Steer("", every, DIM), ["--alpha=0"])):
        f = os.path.join(out, name + ".gguf")
        s.write(f)
        subprocess.run([tie, "steer", f, "--plan", os.path.join(out, name + ".plan"), *more], check=True, stdout=subprocess.DEVNULL)
    good = open(os.path.join(out, "all.plan"), "rb").read()

    def put(at, fmt, *v):
        b = bytearray(good)
        struct.pack_into(fmt, b, at, *v)
        return bytes(b)
    last = 64 + 32 * 6                  # the last layer's first of three records
    late = bytearray(good)
    for i in range(3):
        struct.pack_into("<I", late, last + 32 * i, LAYERS)
    for name, b in (("empty", b""), ("cut", good[:-4]), ("long", good + bytes(4)), ("magic", put(0, "<I", 0)), ("nan", put(len(good) - 8, "<f", float("nan"))),
                    ("records", put(16, "<I", 8)), ("place", put(20, "<I", 0x303)), ("width", put(12, "<I", DIM * 2)), ("layer", bytes(late))):
        with open(os.path.join(out, "bad-%s.plan" % name), "wb") as f:
            f.write(b)

    def many(plans, n=None, lengths=None, version=1, gap=0):
        h = struct.pack("<8sII", b"TIESTSET", version, len(plans) if n is None else n) + b"".join(struct.pack("<Q", x) for x in lengths or map(len, plans))
        return h + bytes([gap]) * (-len(h) % 64) + b"".join(plans)
    two, size = [good, good], len(good)
    for name, b in (("list", many(two)), ("bad-list-cut", many(two)[:-64]), ("bad-list-long", many(two) + bytes(64)), ("bad-list-none", many([])), ("bad-list-17", many([good] * 17)),
                    ("bad-list-count", many(two, 3)), ("bad-list-huge", many(two, 1 << 31)), ("bad-list-version", many(two, version=2)), ("bad-list-gap", many(two, gap=1)),
                    ("bad-list-odd", many(two, lengths=[size - 4, size + 4])), ("bad-list-over", many(two, lengths=[size, (1 << 64) - 64])),
                    ("bad-list-second", many([good, put(16, "<I", 8)])), ("bad-width-list", many([good, put(12, "<I", DIM * 2)])), ("bad-layer-list", many([good, bytes(late)]))):
        with open(os.path.join(out, name + ".plan"), "wb") as f:
            f.write(b)


if __name__ == "__main__":
    main()
