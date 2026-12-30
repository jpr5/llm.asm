"""second.py -- a steering file read and computed a second time, from the format's description alone, in binary64.

Nothing here comes from server/internal/steer, the engines or steer_test.py: the file's bytes go in, and what a layer's
residual stream has to become comes out. It checks nothing, because it only gets good files. numpy only."""
import struct

import numpy as np

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read(path):
    """-> metadata, {tensor: vector}"""
    b = open(path, "rb").read()
    at = 4

    def get(fmt):
        nonlocal at
        v = struct.unpack_from("<" + fmt, b, at)
        at += struct.calcsize("<" + fmt)
        return v[0]

    def text():
        nonlocal at
        n = get("Q")
        at += n
        return b[at - n:at].decode()
    assert b[:4] == b"GGUF" and get("I") == 3
    tensors, keys = get("Q"), get("Q")
    meta = {}
    for _ in range(keys):
        k, t = text(), get("I")
        one = lambda t: text() if t == 8 else get(SCALARS[t])
        meta[k] = one(t) if t != 9 else [one(t) for t in [get("I")] for _ in range(get("Q"))]
    infos = [(text(), get("I"), get("Q"), get("I"), get("Q")) for _ in range(tensors)]
    align = meta.get("general.alignment", 32)
    base = (at + align - 1) // align * align
    assert all(dims == 1 and typ == 0 for _, dims, _, typ, _ in infos)
    return meta, {n: np.frombuffer(b, "<f4", w, base + o).astype(np.float64) for n, _, w, _, o in infos}


def pairs(s):
    return {k: float(v) for k, v in (p.split(":") for p in s.split(","))} if s else {}


def steered(path, layer, h, alpha=None):
    """h [tokens, width] after the file's work at this layer:

        h - sum_j alpha dir_scale_j layer_scale_L  phi(w_j . h - b_Lj)  v_j,   phi(x) = max(x - tau_L, 0) with relu, else x
        h + alpha dir_scale layer_scale v                                       with glp.mode add"""
    meta, t = read(path)
    h = np.asarray(h, dtype=np.float64)
    a = meta.get("glp.alpha_default", 1.0) if alpha is None else alpha
    scale = pairs(meta.get("glp.layer_scales")).get(str(layer), 1.0)
    dirs = [float(x) for x in meta["glp.dir_scales"].split(",")] if "glp.dir_scales" in meta else [1.0] * meta.get("glp.rank", 1)
    bias, taus = pairs(meta.get("glp.layer_biases")), pairs(meta.get("glp.layer_taus"))
    tau = taus.get(str(layer), 0.0) if taus else float(meta.get("glp.clamp_tau", 0.0))
    out = h.copy()
    for j, d in enumerate(dirs):
        n = "%d.%d" % (layer, j) if j else str(layer)
        v = t.get("direction." + n)
        if v is None:
            assert j == 0  # a layer that the file doesn't have
            return out
        if meta["glp.mode"] == "add":
            out += a * d * scale * v
            continue
        w = t.get("probe." + n, v)
        x = h @ w - bias.get("%d.%d" % (layer, j) if len(dirs) > 1 else str(layer), 0.0)
        if meta.get("glp.clamp", "none") == "relu":
            x = np.maximum(x - tau, 0.0)
        out -= np.outer(a * d * scale * x, v)
    return out
