#!/usr/bin/env python3
"""ranges.py [--ple FILE] MODEL.gguf LOG -- every launch of tie-metal against the memory that it was given.

LOG is what a build of scripts/metal/build.sh guard or trace writes (TIE_GUARD_LOG, gpu/metal/tests/guard.c): the
arena's buffers, and each launch with its arguments. SPEC below says of every kernel what it writes and what it reads,
out of those arguments. Each of these stretches lies
  - in one buffer of the arena, or in one tensor of the file, to its last byte;
  - and, where it goes by rows, inside its row: what lies beside it is another matrix's or another request's;
  - and, where it's a tensor, of the type that the kernel reads: its name says it (_q4k), or an argument does, or it's f32.
In a log of the guard build the bytes that changed are held against the same words: what a kernel wrote and SPEC doesn't
say fails. A kernel of mtl.s without a line in SPEC fails too.

Prints for every buffer the most of it that was written, and by what. python3 alone."""
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
METAL = os.path.join(HERE, "..")
BLOCK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
         20: (32, 18), 21: (256, 110), 23: (256, 136), 30: (1, 2), 39: (32, 17)}


def text(name):
    with open(os.path.join(METAL, name), encoding="utf-8") as f:
        return f.read()


def kernels():
    """their names, by number (.else: a build without a module, whose names stand in for its own)"""
    return re.findall(r'"(\w+)"', re.sub(r"\n\.else.*?\n\.endif", "", text("mtl.s").split("kernel_names:")[1].split(".section")[0], flags=re.S))


def structs():
    """{name: {field: (offset, struct letter)}}, as the Metal compiler lays them out"""
    out = {}
    for src in ["kernels.metal", "kernels_exact.metal"] + sorted(x for x in os.listdir(METAL) if x.endswith(".h")):
        s = re.sub(r"//[^\n]*", "", text(src))
        for name, body in re.findall(r"^struct (\w+) \{(.*?)\};", s, re.M | re.S):
            fields, at, most = {}, 0, 4
            for kind, names in re.findall(r"(ulong|uint|float|int|MoeIn|MvArgs)\s+([\w,\s]+);", body):
                for n in [x.strip() for x in names.split(",")]:
                    if kind in ("MoeIn", "MvArgs"):             # (a GEMV's own come first, by their own names)
                        inner, size = out[kind]
                        at = (at + 7) & ~7
                        fields.update({(n + "." if kind == "MoeIn" else "") + k: (at + o, c) for k, (o, c) in inner.items()})
                        at, most = at + size, 8
                        continue
                    size = 8 if kind == "ulong" else 4
                    at = (at + size - 1) & ~(size - 1)
                    fields[n] = (at, {"ulong": "Q", "uint": "I", "float": "f", "int": "i"}[kind])
                    at, most = at + size, max(most, size)
            out[name] = (fields, (at + most - 1) & ~(most - 1))
    return out


# ---- what a kernel writes (W) and reads (R): (field, bytes a row, rows, bytes from row to row, bytes before the first) -------
def W(p, n, rows=1, step=0, at=0, two=(1, 0)):
    return ("w", p, n, rows, step, at, two)


def R(p, n, rows=1, step=0, at=0, two=(1, 0)):
    return ("r", p, n, rows, step, at, two)


def q8e(k):
    """a FMT_Q8E row: the codes, a scale and a sum for every 32"""
    return k + k // 32 * 8


def up(n, m):
    return (n + m - 1) // m * m


def rows3(a, b="b1", c="b2"):
    """a stacked call's matrices"""
    out = [R("w", a["ldw"], min(a["M"], a["b1"]), a["ldw"])]
    out += [R("w1", a["ldw"], a["b2"] - a["b1"], a["ldw"])] if a["b2"] > a["b1"] else []
    return out + ([R("w2", a["ldw"], a["M"] - a["b2"], a["ldw"])] if a["M"] > a["b2"] else [])


def given(a, rows):
    """a MoeIn"""
    k, ld = a["in.K"], a["in.ld"]
    if a["in.mode"] == 2:
        return [R("in.x", 4 * k), R("in.nw", 4 * k), R("in.ssq", 4 * a["in.nss"])]
    e = 2 if a["in.mode"] == 1 else 4
    return [R("in.x", e * k, rows, e * ld)]


def embed(a, g):
    ld = 4 * a.get("ldy", a["dim"])
    return [W("y", 4 * a["dim"], g[0], ld), R("ids", 4 * g[0]), R("w", a["ldw"])] + ([W("ssq", 32)] if a.get("ssq") else [])


def norm(a, g):
    e, f, n = 2 if a["flags"] & 1 else 4, a["flags"], 4 * a["n"]
    row = dict(rows=g[0], step=4 * a["ldx"], at=4 * a["row0"] * a["ldx"])
    return [W("y", e * a["n"], g[0], e * a["ldy"]), R("w", n), (W if f & 2 and not f & 4 else R)("x", n, **row)] + ([R("t", n, **row)] if f & 2 else [])


def mv(e):
    return lambda a, g: [W("y", 4 * a["M"]), R("x", e * a["K"])] + rows3(a) + ([W("ssq", up(a["M"], 4))] if a["flags"] & 8 else [])


def mvn(e, n):
    """the same for n tokens"""
    return lambda a, g: [W("y", 4 * a["M"], n, a["dy"]), R("x", e * a["K"], n, a["dx"])] + rows3(a) + ([W("ssq", up(a["M"], 4), n, a["ds"])] if a["flags"] & 8 else [])


def mm(e):
    return lambda a, g: [W("y", 4 * a["M"], a["B"], 4 * a["ldy"]), R("x", e * up(a["K"], 64), a["B"], e * a["ldx"])] + rows3(a)


def xmv(a, g):
    return [W("y", 4 * a["M"], a["B"], 4 * a["ldy"]), R("x", q8e(a["K"]), a["B"], a["ldx"])] + rows3(a)


def cache(e, hd, w, sp="sp", b="B", upto=None):
    """K and V of the run's positions, a stretch a head; upto: read from position 0"""
    def f(a, g):
        n = a[b] if b in a else 1
        if upto:
            return [R(p, e * hd * up(a[sp] + n, upto), a["nkv"], e * hd * a["ctx"]) for p in ("kc", "vc")]
        return [w(p, e * hd * n, a["nkv"], e * hd * a["ctx"], e * hd * a[sp]) for p in ("kc", "vc")]
    return f


def rope(e, hd, bias=False):
    """q | k | v rows, q back in place in e bytes"""
    def f(a, g):
        ld = 4 * a["ld"]
        out = [W("qkv", e * hd * a["nh"], a["B"], ld), R("qkv", 4 * hd * (a["nh"] + 2 * a["nkv"]), a["B"], ld)] + cache(e, hd, W)(a, g)
        out += [R("cs", 4 * hd * a["ctx"])] if "cs" in a else []
        return out + ([R("bq", 4 * hd * a["nh"]), R("bk", 4 * hd * a["nkv"]), R("bv", 4 * hd * a["nkv"])] if bias else [R("qn", 4 * hd), R("kn", 4 * hd)])
    return f


def fa(hd):
    return lambda a, g: [W("o", 4 * hd * a["nh"], a["B"], 4 * a["ldo"]), R("q", 2 * hd * a["nh"], up(a["B"], 32), 2 * a["ldq"])] + cache(2, hd, R, upto=64)(a, g)


def oattn(a, g):
    return [R("q", 128 * a["nh"]), R("snk", 4 * a["nh"]), W("o", 128 * a["nh"]) if a["nchunks"] == 1 else W("part", 4 * 68 * a["nh"] * a["nchunks"])] + cache(2, 64, R, upto=1)(a, g)


def xattn(hd):
    return lambda a, g: [W("o", q8e(hd * a["nh"]), g[1], a["ldo"]), R("q", 4 * hd * a["nh"], g[1], 4 * a["ldq"])] + cache(4, hd, R, upto=1)(dict(a, B=g[1]), g)


def swiglu(out):
    return lambda a, g: [W("h", out(a["n"]), g[0], a["ldh"] * (1 if out is q8e else 2)), R("g", 4 * a["n"], g[0], 4 * a["ldg"]), R("u", 4 * a["n"], g[0], 4 * a["ldg"])]


def route(a, g, rows=None):
    n = rows or g[0]
    return [W("rt", 8 * a["used"], n, 4 * a["ldrt"]), R("wr", 4 * a["in.K"] * a["E"])] + given(a, n) + ([W("xh", 2 * a["in.K"])] if a["xh"] else []) + (
        [R("br", 4 * a["E"])] if a["br"] else [])


def experts(a, out, unsorted=True):
    b = a["B"]
    return out + [R("rt", 8 * a["used"], b, 4 * a["ldrt"])]


def moe_map(a, g):
    return experts(a, [W("mp", 4 * (1 + 3 * a["tmax"] + 2 * a["B"] * a["used"]))])


def hc(what):
    def f(a, g):
        b, k, n = g[0] if what in ("pre", "act") else g[1], a["K"], a["hc"]
        if what == "pre":
            return [W("y", 4 * n * k, b, 4 * a["ldy"]), R("x", 4 * n * k, b, 4 * a["ldx"], 4 * a["row0"] * a["ldx"]), R("w", 4 * n * k)]
        if what == "act":
            return [W("y", 4 * a["M"], b, 4 * a["ldy"]), R("x", 4 * a["M"], b, 4 * a["ldx"])]
        if what == "mix":
            e = 2 if a["flags"] & 2 else 4
            return [W("y", e * k, b, e * a["ldy"]), R("x", 4 * n * k, b, 4 * a["ldx"]), R("z", 4 * n * k, b, 4 * a["ldz"])]
        return [W("y", 4 * n * k, b, 4 * a["ldy"]), R("x", 4 * k, b, 4 * a["ldx"])] + ([] if a["flags"] & 1 else [R("z", 4 * n, b, 4 * a["ldz"], 4 * a["M"])])
    return f


def ple_rows(a, g):
    n = (a["n"] - 1) * a["per"]
    return [W("y", 4 * n * a["pd"], g[0], 4 * a["ldy"]), R("ids", 4 * g[0]), R("st", 12), R("mul", 8 * a["n"]), R("off", 8 * n), R("voc", 8 * n), R("w", a["ldw"])]


def ple_gate(a, g):
    b, n = a["B"], 4 * a["hc"] * a["K"]
    return [W("nrm", n, b, 4 * a["ldn"]), W("gate", 4 * a["hc"], b, 4 * a["ldg"]), R("pk", n, b, 4 * a["ldk"]), R("pv", 4 * a["K"], b, 4 * a["ldv"]),
            R("res", n, b, 4 * a["ldr"]), R("nk", n), R("nq", n), R("nc", n)]


def ple_conv(a, g):
    b, n = a["B"], 4 * a["hc"] * a["K"]
    return [W("res", n, b, 4 * a["ldr"]), W("hist", (a["kern"] - 1) * a["n"] * n), R("nrm", n, b, 4 * a["ldn"]), R("cw", a["kern"] * n // 2)]


def qsa_prep(e):
    def f(a, g):
        b, hd = a["B"], a["hd"]
        return [W("raw", e * hd * b, at=e * hd * a["sp"]), W("q", 4 * a["nh"] * hd, b, 4 * a["ldq"]), R("k", 4 * hd, b, 4 * a["ldk"]), R("qn", 4 * hd), R("kn", 4 * hd)] + (
            [W("pool", e * hd * a["nblk"], at=e * hd * a["j0"])] if a["nblk"] else []) + ([R("cs", 4 * a["rot"] * a["tctx"])] if "cs" in a else [])
    return f


def qsa_score(e):
    def f(a, g):
        n = (a["sp"] + a["B"]) // a["kp"]
        return [W("sc", 4 * n, a["B"], 4 * a["ldsc"]), R("pool", e * a["hd"] * n)] if n else []
    return f


def conv35(a, g):
    b, kd, v = a["B"], 4 * a["kd"], 4 * (a["C"] - 2 * a["kd"])
    return [W("q", kd, b, 4 * a["ldq"]), W("k", kd, b, 4 * a["ldk"]), W("v", v, b, 4 * a["ldv"]), R("st", 12 * a["C"]), W("to", 12 * a["C"]), R("x", 4 * a["C"], b, 4 * a["ldx"]), R("w", 16 * a["C"])]


def delta(a, g):
    b, h, k = a["B"], a["H"], 512 * a["nqk"]
    o = [W("og", 512 * h), R("z", 512 * h), R("nw", 512)] if a.get("og") else [W("o", 512 * h, b, 4 * a["ldo"])]     # (GATED_NORM of it instead)
    return o + [R("st", 4 * 128 * 128 * h), W("to", 4 * 128 * 128 * h), R("q", k, b, 4 * a["ldq"]), R("k", k, b, 4 * a["ldk"]), R("v", 512 * h, b, 4 * a["ldv"]),
            R("al", 4 * h, b, 4 * a["lda"]), R("be", 4 * h, b, 4 * a["ldb"]), R("alog", 4 * h), R("dtb", 4 * h)]


def gnorm35(a, g):
    k = 128 * a["H"]
    return [W("y", q8e(k) if a["flags"] & 2 else 4 * k, a["B"], 4 * a["ldy"]), R("x", 4 * k, a["B"], 4 * a["ldx"]), R("z", 4 * k, a["B"], 4 * a["ldz"]), R("w", 512)]


def ssm_conv(a, g):
    b, c = a["B"], 4 * a["C"]
    return [W("y", c, b, 4 * a["ldy"]), R("x", c, b, 4 * a["ldx"]), R("w", 4 * c), R("bias", c), R("st", 3 * c)]


def ssm_scan(steps):
    def f(a, g):
        b, h = a["B"], 4 * a["H"]
        return [W("y", h * a["P"], b, 4 * a["ldy"]), W("to", h * a["N"] * up(a["P"], 32)), R("st", h * a["N"] * up(a["P"], 32)), R("d", h),
                R("x", h * a["P"] + 8 * a["G"] * a["N"], b, 4 * a["ldx"])] + (
            [R("s", 2 * h, b, 4 * a["lds"])] if steps else [R("z", h, b, 4 * a["ldz"]), R("a", h), R("bias", h)])
    return f


def ssm_norm(out):
    def f(a, g):
        b, k = a["B"], a["G"] * a["n"]
        return [W("o", out(k), b, 4 * a["ldo"]), R("z", 4 * k, b, 4 * a["ldz"]), R("y", 4 * k, b, 4 * a["ldy"]), R("w", 4 * k)]
    return f


def rope35(e):
    return lambda a, g: [W("q", 1024 * a["nh"], a["B"], 4 * a["ldq"]), R("qg", 2048 * a["nh"], a["B"], 4 * a["ldqg"]), R("k", 1024 * a["nkv"], a["B"], 4 * a["ldk"]),
                         R("v", 1024 * a["nkv"], a["B"], 4 * a["ldv"]), R("qn", 1024), R("kn", 1024)] + cache(e, 256, W)(a, g) + (
        [R("cs", 4 * a["rot"] * a["ctx"])] if a["cs"] else [])


def attn35(e):
    return lambda a, g: [W("o", q8e(256 * a["nh"]) if a["flags"] & 1 else 1024 * a["nh"], a["B"], 4 * a["ldo"]), R("q", 1024 * a["nh"], a["B"], 4 * a["ldq"]),
                         R("g", 2048 * a["nh"], a["B"], 4 * a["ldg"])] + cache(e, 256, R, upto=1)(a, g) + ([R("sel", 4, a["B"], 4 * a["ldsel"])] if a["sel"] else [])


def xm(what):
    def f(a, g):
        b, m, k, n = a["B"], a["M"], a["K"], a["used"]
        gu = 4 if a["act"] == 3 else 8          # (an expert without a gate)
        rt = R("rt", 8 * n, b, 4 * a["ldrt"])
        if what == "gu":
            return [W("ed", gu * n * m, b, 4 * a["lded"]), R("x", q8e(k), b, a["ldx"]), rt]
        if what == "h":
            return [W("eh", n * q8e(m), b, 4 * a["ldeh"]), R("ed", gu * n * m, b, 4 * a["lded"]), rt]
        if what == "down":
            return [W("ed", 4 * n * k, b, 4 * a["lded"]), R("eh", n * q8e(m), b, 4 * a["ldeh"]), rt]
        return [W("y", 4 * k, b, 4 * a["ldy"]), R("ed", 4 * n * k, b, 4 * a["lded"]), rt]
    return f


def bias(a, g):
    b, k = a["B"], 4 * a["K"]
    return [W("y", k, b, 4 * a["ldy"]), R("x", k, b, 4 * a["ldx"]), R("w", k)] + ([W("ssq", 32 * g[0])] if "ssq" in a else [])


def gate(a, g):
    """y += gate x + r"""
    b, k = a["B"], 4 * a["K"]
    x, ld = ("s", "lds") if "lds" in a else ("x", "ldx")
    norm = [W("xn", k // 2), R("nw", k)] if a.get("xn") else []                 # (NORM of it too)
    return norm + ([W("ssq", 32)] if a.get("ssq") else []) + [W("y", k, b, 4 * a["ldy"]), R(x, k, b, 4 * a[ld]), R("w", k)] + ([R("r", k, b, 4 * a["ldr"])] if a["r"] else []) + (given(a, b) if "in.K" in a else [])


# fam.h, fam_exact.h: heads of any width d, a cache that may be a ring, q alone (8), a gate behind each head of q (16)
def fm_gate(a, d, b):
    """a gate's rows of their own (32)"""
    return [R("g", 4 * d * a["nh"], b, 4 * a["ldg"])] if a["flags"] & 32 else []


def ring(e, d, w, a, b):
    """K and V of b positions from sp on, a stretch a head; all of the ring where they go round it"""
    size, at = min(a["mask"] + 1, a["rows"]), a["sp"] & a["mask"]
    at, b = (0, size) if at + b > size else (at, b)
    return [w(p, e * d * b, a["nkv"], e * d * a["rows"], e * d * at) for p in ("kc", "vc")]


def fm_in(a, d, b):
    q = 4 * d * a["nh"] * (2 if a["flags"] & 16 else 1)
    alone = a["flags"] & 8
    out = [R("qkv", q if alone or "k" in a else 4 * d * (a["nh"] + (1 if a["flags"] & 4 else 2) * a["nkv"]), b, 4 * a["ld"])]
    out += [R(p, 4 * d * a["nkv"], b, 4 * a["ld" + p]) for p in "kv"] if "k" in a and not alone else []
    out += [R("cs", 4 * a["rot"] * a["tab"])] if a["cs"] else []
    return out + [R(p, 4 * d * (a["nh"] if p == "bq" else a["nkv"])) for p in ("bq", "bk", "bv") if a[p]] + [R(p, 4 * d) for p in ("qn", "kn") if a[p]]


def fm_rope(d, exact):
    def f(a, g):
        q = [W("qkv", 4 * d * a["nh"], g[0], 4 * a["ld"])] if exact else [W("q", 4 * d * (a["nh"] - 1) + 2 * d, g[0], 4 * a["ldq"])]
        return q + fm_in(a, d, g[0]) + ([] if a["flags"] & 8 else ring(4 if exact else 2, d, W, a, g[0]))
    return f


def fm_part(a, d):
    return 4 * (d + 4) * a["nh"] * a["nchunks"]


def fm_attn(d):
    """one token: it writes its own row of the caches, but for a layer that reads another's (flag 8), and reads all of them up to there"""
    return lambda a, g: [W("o", 4 * d * a["nh"]) if a["nchunks"] == 1 else W("part", fm_part(a, d))] + fm_gate(a, d, 1) + fm_in(a, d, 1) + (
        [] if a["flags"] & 8 else ring(2, d, W, a, 1)) + ring(2, d, R, dict(a, sp=0), a["sp"] + 1)


def fm_fa(d):
    return lambda a, g: [W("o", 4 * d * a["nh"], a["B"], 4 * a["ldo"]), R("q", 4 * d * (a["nh"] - 1) + 2 * d, up(a["B"], 32), 4 * a["ldq"])] + fm_gate(a, d, a["B"]) + ring(2, d, R, dict(a, sp=0), up(a["sp"] + a["B"], 64))


def conv_half(a, g):
    """kd_conv: q's and k's heads as half rows, one after the other"""
    b, h = a["B"], 256 * a["nqk"]
    return [W("q", h, 2 * b, 2 * a["ldq"]), W("v", 4 * (a["C"] - h), b, 4 * a["ldv"]), R("x", 4 * a["C"], b, 4 * a["ldx"]), R("w", 16 * a["C"]), R("st", 12 * a["C"])]


def delta_half(a, g):
    b, h = a["B"], a["H"]
    return [W("o", 512 * h, b, 4 * a["ldo"]), W("st", 4 * 128 * 128 * h), R("q", 256 * a["nqk"], 2 * b, 2 * a["ldq"]), R("v", 512 * h, b, 4 * a["ldv"]),
            R("al", 4 * h, b, 4 * a["lda"]), R("be", 4 * h, b, 4 * a["ldb"]), R("alog", 4 * h), R("dtb", 4 * h)]


# rows.h, rows_exact.h
def row(*reads, out=lambda k: 4 * k, squares=0):
    """y from x, both a.B rows of a.K values; reads: a second row of K values (x2), weights (w: K, wn: n of them), a scale (s)"""
    def f(a, g):
        b, k = a["B"], 4 * a["K"]
        more = {"y": R("y", k, b, 4 * a["ldy"]), "x2": R("x2", k, b, 4 * a["ldx2"]), "w": R("w", k), "wn": R("w", 4 * a["n"]), "s": R("s", 4)}
        return [W("y", out(a["K"]), b, 4 * a["ldy"]), R("x", k, b, 4 * a["ldx"])] + [more[n] for n in reads if n not in "ws" or a[n]] + (
            [W("ssq", 32 * (g[0] if squares > 1 else 1))] if squares and a["ssq"] else [])
    return f



def glu1(a, g):
    k = a["ldw"] * a["M"]
    return [W("y", 2 * a["M"]), R("x", 2 * a["K"]), R("w", k), R("w1", k)]


def glun(n):
    return lambda a, g: [W("y", 2 * a["M"], n, a["dy"]), R("x", 2 * a["K"], n, a["dx"])] + glu1(a, g)[2:]


def norm_mix(a, g):
    """x from y (and y2), then its norms, half rows but the router's"""
    b, k = a["B"], 4 * a["K"]
    out = [W("x", k, b, 4 * a["ldx"]), R("x", k, b, 4 * a["ldx"]), R("y", k, b, 4 * a["ldy"]), R("w1", k)]
    out += [R("y2", k, b, 4 * a["ldy2"]), R("w2", k), R("wf", k)] if a["y2"] else []
    out += [W(x, k // n, b, 4 // n * a["ld" + x]) for x, n in (("xn", 2), ("xr", 1), ("xe", 2)) if a[x]]
    out += [R(w, k) for x, w in (("xn", "wn"), ("xr", "wr"), ("xe", "we")) if a[x]]
    return out + ([R("s", 4)] if a["s"] else []) + ([W("ssq", 32)] if a["ssq"] else [])


def steer(a, g):
    """y from x, or added to y; x owes t (8), and gets it where y isn't x's; a row of four copies when the plan says how they're taken"""
    f, rows = a["flags"], g[1]
    k = 4 * a["K"]
    row = k * (4 if f & 0xc00 in (0x400, 0x800) else 1)     # (0xc00: the first copy alone)
    out = [W("y", row, rows, 4 * a["ldy"]), R("x", row, rows, 4 * a["ldx"]), R("w", k * a["n"]), R("c", 8 * a["n"])]
    out += [R("r", k * a["n"])] if not f & 4 else []
    out += [R("t", k, rows, 4 * a["ldt"])] if f & 8 else []
    out += [W("x", k, rows, 4 * a["ldx"])] if f & 24 == 24 else []
    return out + ([R("s", 4)] if a["s"] else [])


SPEC = {}


def spec(names, struct_, f):
    for n in names.split():
        assert n not in SPEC, n
        SPEC[n] = (struct_, f)


spec("k_embed", "EmbArgs", embed)
spec("kx_embed", "XeArgs", embed)
spec("k_norm", "NormArgs", norm)
for t in ("q4k", "q5k", "q6k", "q80", "rest"):
    spec("k_mv_" + t, "MvArgs", mv(4))
    spec("k_mv_%s_h" % t, "MvArgs", mv(2))
    for n in (2, 4):
        spec("k_mv_%s_n%d" % (t, n), "MvnArgs", mvn(4, n))
        spec("k_mv_%s_h_n%d" % (t, n), "MvnArgs", mvn(2, n))
        spec("k_glu_%s_n%d" % (t, n), "MvnArgs", glun(n))
    spec("k_moe_mgu_" + t, "MoeXArgs", lambda a, g: experts(a, [W("h", 2 * a["B"] * a["used"] * a["M"]), R("ed", 2 * (a["B"] * a["used"] - 1) * a["in.K"] + 2 * up(a["in.K"], 64))]))
    spec("k_moe_mdown_" + t, "MoeXArgs", lambda a, g: experts(a, [W("ed", 4 * a["B"] * a["used"] * a["in.K"]), R("h", 2 * (a["B"] * a["used"] - 1) * a["M"] + 2 * up(a["M"], 64))]))
SPEC["k_moe_mgu_mx"], SPEC["k_moe_mdown_mx"] = SPEC["k_moe_mgu_q4k"], SPEC["k_moe_mdown_q4k"]
spec("k_mv_bf16", "MvArgs", mv(4))
for n in (2, 4):
    spec("k_mv_bf16_n%d" % n, "MvnArgs", mvn(4, n))
spec("k_mv_q50", "MvArgs", mv(4))
spec("k_mv_q50_h", "MvArgs", mv(2))
spec("k_mm_q4k k_mm_q5k k_mm_q6k k_mm_q80 k_mm_bf16 k_mm_rest k_mm_f32", "MmArgs", mm(2))
spec("k_mmf_q4k k_mmf_q5k k_mmf_q6k k_mmf_q80 k_mmf_bf16 k_mmf_rest k_mmf_f32", "MmArgs", mm(4))
spec("kx_rope", "XrArgs", rope(4, 128))
spec("ko_rope", "OrArgs", rope(2, 64, True))
spec("xo_rope", "XorArgs", rope(4, 64, True))
spec("ko_fa", "OaArgs", fa(64))
spec("ko_attn", "OaArgs", oattn)
spec("ko_attn_red", "OaArgs", lambda a, g: [W("o", 128 * a["nh"]), R("part", 4 * 68 * a["nh"] * a["nchunks"])])
spec("kx_attn kx_attn1 kx_attn2", "XaArgs", xattn(128))
spec("xo_attn", "XoaArgs", xattn(64))
spec("k_swiglu", "SwiArgs", swiglu(lambda n: 2 * n))
spec("kx_swiglu", "XsArgs", swiglu(q8e))
spec("k_argmax1", "Am1Args", lambda a, g: [W("part", 8 * g[0]), R("x", 4 * a["n"])])
spec("k_argmax", "ArgmaxArgs", lambda a, g: [W("tok", 16), W("outs", 4, at=4 * a["step"]), R("x", 8 * a["n"])])
spec("k_lastrow", "LastArgs", lambda a, g: [W("y", 4 * a["n"]), W("ssq", 32), R("x", 4 * a["n"], at=4 * a["row"] * a["n"])] + (
    [R("t", 4 * a["n"], at=4 * a["row"] * a["n"])] if a["add"] else []))
spec("k_finite", "FinArgs", lambda a, g: [W("s", 8), R("x", 4 * a["n"], g[0], 4 * a["ldx"])] + ([R("t", 4 * a["n"], g[0], 4 * a["ldt"])] if a["add"] else []))
spec("kx_norm_q", "XnArgs", lambda a, g: [W("y", q8e(a["n"]), g[0], a["ldy"]), R("x", 4 * a["n"], g[0], 4 * a["ldx"]), R("w", 4 * a["n"])])
spec("kx_quant", "XqArgs", lambda a, g: [W("y", q8e(a["K"]), a["B"], a["ldy"]), R("x", 4 * a["K"], a["B"], 4 * a["ldx"])])
spec("kx_mv_q4k kx_mv_q6k kx_mv_q80 kx_mm_q4k kx_mm_q6k kx_mm_q80 kx_g_q4k kx_g_q6k kx_t_q4k kx_t_q6k kx_t_q80", "XmvArgs", xmv)
spec("x35_conv", "X35cArgs", conv35)
spec("x35_l2", "X35cArgs", lambda a, g: [W("q", 512 * a["nqk"], a["B"], 4 * a["ldq"]), W("k", 512 * a["nqk"], a["B"], 4 * a["ldk"])])
spec("x35_delta", "X35dArgs", delta)
spec("x35_dngate", "X35dArgs", lambda a, g: [W("al", 4 * a["H"], a["B"], 4 * a["lda"]), W("be", 4 * a["H"], a["B"], 4 * a["ldb"])])
spec("x35_gnorm", "X35gArgs", gnorm35)
spec("kd_gnorm", "DgnArgs", gnorm35)
spec("kd_conv1", "DlcArgs", conv35)
spec("kd_delta1", "DldArgs", delta)
spec("x35_rope_h", "X35rArgs", rope35(2))
spec("x35_rope_f", "X35rArgs", rope35(4))
spec("x35_attn_h", "X35aArgs", attn35(2))
spec("x35_attn_f", "X35aArgs", attn35(4))
spec("x35_ab", "X35bArgs", lambda a, g: [W("y", 4 * a["M"], a["B"], 4 * a["ldy"]), R("x", 4 * a["K"], a["B"], 4 * a["ldx"]), R("w", a["ldw"], a["M"], a["ldw"])] + (
    [R("g", 4 * a["K"])] if a["g"] else []))
spec("k_moe_route", "MoeRArgs", route)
spec("k_moe_route_l", "MoeRArgs", lambda a, g: ([W("xh", 2 * a["in.K"])] if a["xh"] else []) + [W("lg", 4 * a["E"]), R("wr", 4 * a["in.K"] * a["E"])] + given(a, 1) + ([R("br", 4 * a["E"])] if a["br"] else []))
spec("k_moe_route_k", "MoeRArgs", lambda a, g: [W("rt", 8 * a["used"]), R("lg", 4 * a["E"])])
spec("k_moe_route_t", "MoeRArgs", lambda a, g: route(dict(a, xh=0), g, a["B"]))
spec("k_moe_gu ke_gu_mx", "MoeGArgs", lambda a, g: experts(a, [W("h", 4 * a["used"] * a["M"], a["B"], 4 * a["ldh"])] + given(a, a["B"])))
spec("k_moe_down ke_down_mx ke_down_q50 ke_down_q51", "MoeGArgs", lambda a, g: experts(a, [W("y", 4 * a["in.K"], a["B"], 4 * a["ldy"]), R("h", 4 * a["used"] * a["M"], a["B"], 4 * a["ldh"])] + (
    [W("ssq", 4 * g[0])] if a["ssq"] else [])))
spec("k_moe_map ke_map", "MoeXArgs", moe_map)
for t in ("q4k", "q5k", "q6k", "q80", "rest"):
    SPEC["ke_gu_" + t], SPEC["ke_down_" + t] = SPEC["ke_gu_mx"], SPEC["ke_down_mx"]
spec("ke_topk", "MoeRArgs", lambda a, g: [W("rt", 8 * a["used"], a["B"], 4 * a["ldrt"]), R("lg", 4 * a["E"], a["B"], 4 * a["E"])] + ([R("br", 4 * a["E"])] if a["br"] else []))
spec("k_mf32", "Mf32Args", lambda a, g: [W("y", 4 * a["M"], g[1], 4 * a["ldy"]), R("w", 4 * a["in.K"], a["M"], 4 * a["in.K"])] + given(a, g[1]))
spec("kd_conv", "DlcArgs", conv_half)
spec("kd_conv_st", "DlcArgs", lambda a, g: [W("st", 12 * a["C"]), R("x", 4 * a["C"], 3, 4 * a["ldx"], 4 * (a["B"] - 3) * a["ldx"])])
spec("kd_delta", "DldArgs", delta_half)
for d in (32, 64, 128, 256, 512):
    spec("kf_rope%d" % d, "FmArgs", fm_rope(d, False))
    spec("kf_fa%d" % d, "FmArgs", fm_fa(d))
    for many, most in (("", 512), ("x2", 512), ("x4", 256), ("x5", 128)):
        if d <= most:
            spec("kf_attn%d%s" % (d, many), "FmArgs", fm_attn(d))
    spec("kf_red%d" % d, "FmArgs", lambda a, g, d=d: [W("o", 4 * d * a["nh"]), R("part", fm_part(a, d))] + fm_gate(a, d, 1))
    spec("xf_rope%d" % d, "XfmArgs", fm_rope(d, True))
    spec("xf_attn%d" % d, "XfmArgs", lambda a, g, d=d: [W("o", q8e(d * a["nh"]), g[1], 4 * a["ldo"]), R("qkv", 4 * d * a["nh"], g[1], 4 * a["ld"])] + fm_gate(a, d, g[1]) + ring(4, d, R, dict(a, sp=0), a["sp"] + g[1]))
for x, kind in (("kr_", "RowArgs"), ("xr_", "XrowArgs")):
    spec(x + "scale", kind, row(squares=2))
    spec(x + "softcap", kind, row())
    spec(x + "norm_add", kind, row("y", "w", "s", squares=1))
    spec(x + "norm_mul", kind, row("w", squares=1))
    spec(x + "ple_in", kind, row("x2", "wn"))
spec("kr_ple_gate", "RowArgs", row("x2"))
spec("k_glu_q4k k_glu_q5k k_glu_q6k k_glu_q80 k_glu_rest", "MvArgs", glu1)
spec("kr_norm_mix", "RowMixArgs", norm_mix)
spec("xr_ple_gate", "XrowArgs", row("x2", out=q8e))
spec("kr_swiglu1 kr_geglu1", "SwiArgs", lambda a, g: [W("h", 4 * a["n"]), R("g", 4 * a["n"]), R("u", 4 * a["n"])])
spec("kr_geglu", "SwiArgs", swiglu(lambda n: 2 * n))
spec("xr_geglu", "XsArgs", swiglu(q8e))
spec("k_moe_gath", "MoeXArgs", lambda a, g: [W("ed", 2 * a["B"] * a["used"] * a["in.K"] + 128), W("h", 128, at=2 * a["B"] * a["used"] * a["M"])] + given(a, a["B"]))
spec("k_moe_comb", "MoeXArgs", lambda a, g: experts(a, [W("y", 4 * a["in.K"], a["B"], 4 * a["ldy"]), R("ed", 4 * a["B"] * a["used"] * a["in.K"])] + ([R("ds", 4 * a["E"])] if a["ds"] else [])))
spec("k_gate_add", "GateArgs", gate)
spec("xg_add", "XgaArgs", gate)
spec("k_hc_cat", "HcArgs", lambda a, g: [W("y", 8 * a["K"], a["hc"], 8 * a["K"]), R("x", 4 * a["K"]), R("z", 4 * a["K"], a["hc"], 4 * a["K"])])
for k in ("pre", "act", "mix", "add"):
    spec("k_hc_" + k, "HcArgs", hc(k))
    spec("xh_" + k, "XhArgs", hc(k))
spec("k_ple_rows", "PleArgs", ple_rows)
spec("xp_rows", "XplArgs", ple_rows)
spec("k_ple_tok", "PleArgs", lambda a, g: [W("st", 12), R("ids", 4 * a["B"])])
spec("k_ple_gate", "PmArgs", ple_gate)
spec("xp_gate", "XpmArgs", ple_gate)
spec("k_ple_conv", "PmArgs", ple_conv)
spec("xp_conv", "XpmArgs", ple_conv)
spec("k_qsa_prep", "QsaArgs", qsa_prep(2))
spec("xq_prep", "XqsArgs", qsa_prep(4))
spec("k_qsa_score", "QsaArgs", qsa_score(2))
spec("xq_score", "XqsArgs", qsa_score(4))
spec("k_qsa_sel", "QsaArgs", lambda a, g: [W("sel", 4 * (1 + a["top"] // a["kp"]), a["B"], 4 * a["ldsel"])])
spec("xm_route", "XmrArgs", lambda a, g: [W("rt", 8 * a["used"], a["B"], 4 * a["ldrt"]), R("x", 4 * a["K"], a["B"], 4 * a["ldx"]), R("wr", 4 * a["K"] * a["E"])] + (
    [R("g", 4 * a["K"])] if a["g"] else []) + ([R("br", 4 * a["E"])] if a["br"] else []))
for k in ("gu", "h", "down", "comb"):
    spec("xm_" + k, "XmeArgs", xm(k))
spec("ks_conv", "SscArgs", lambda a, g: ssm_conv(a, g) + ([W("to", 12 * a["C"])] if a["B"] == 1 else []))
spec("ks_conv_st", "SscArgs", lambda a, g: [W("to", 12 * a["C"]), R("st", 12 * a["C"]), R("x", 4 * a["C"], a["B"], 4 * a["ldx"])])
spec("ks_scan ks_scan1 ks_scanb", "SshArgs", ssm_scan(False))
spec("ks_norm", "SsnArgs", ssm_norm(lambda n: 2 * n))
spec("xs_conv", "XscArgs", lambda a, g: ssm_conv(a, g) + [W("to", 12 * a["C"])])
spec("xs_dt", "XshArgs", lambda a, g: [W("s", 8 * a["H"], a["B"], 4 * a["lds"]), R("z", 4 * a["H"], a["B"], 4 * a["ldz"]), R("a", 4 * a["H"]), R("bias", 4 * a["H"])])
spec("xs_scan", "XshArgs", ssm_scan(True))
spec("xs_norm", "XsnArgs", ssm_norm(q8e))
spec("kr_relu2", "RowArgs", row())
spec("xr_addto", "XrowArgs", row())
spec("xr_relu2", "XsArgs", lambda a, g: [W("h", q8e(a["n"]), g[0], a["ldh"]), R("g", 4 * a["n"], g[0], 4 * a["ldg"])])
spec("xo_bias", "XobArgs", bias)
spec("x_steer", "XstArgs", steer)
spec("ko_bias", "ObArgs", bias)


# ---- the file's own stretches --------------------------------------------------------------------------------------------
def tensors(path, base=0):
    """[(first byte, one past the last, name, type)]: the tensors, and the arrays of numbers among the keys (type None)"""
    out = []
    with open(path, "rb") as f:
        def num(c):
            return struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]
        magic, version, nt, nk = struct.unpack("<IIQQ", f.read(24))
        size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        align = 32
        for _ in range(nk):
            key = f.read(num("Q")).decode(errors="replace")
            t = num("I")
            if t == 8:
                f.seek(num("Q"), 1)
            elif t == 9:
                e, n = num("I"), num("Q")
                if e == 8:
                    for _ in range(n):
                        f.seek(num("Q"), 1)
                else:
                    out.append((base + f.tell(), base + f.tell() + n * size[e], key, None))
                    f.seek(n * size[e], 1)
            else:
                b = f.read(size[t])
                if key == "general.alignment":
                    align = struct.unpack("<I", b)[0]
        infos = []
        for _ in range(nt):
            name = f.read(num("Q")).decode(errors="replace")
            dims = [num("Q") for _ in range(num("I"))]
            infos.append((name, dims, num("I"), num("Q")))
        data = up(f.tell(), align)
    for name, dims, t, off in infos:
        n = 1
        for d in dims:
            n *= d
        if t in BLOCK:
            per, size_ = BLOCK[t]
            out.append((base + data + off, base + data + off + n // per * size_, name, t))
    return out


def records(log):
    """(type, bytes) of a log, or of its bytes"""
    b, i = log if isinstance(log, bytes) else open(log, "rb").read(), 0
    while i + 8 <= len(b):
        t, n = struct.unpack_from("<II", b, i)
        yield chr(t), b[i + 8:i + 8 + n]
        i += 8 + n


class Check:
    """a log, read; .bad: what is wrong; .most: {buffer: (bytes written, kernel)}; .seen: the kernels that ran"""

    def __init__(self, log, model, ple=None):
        self.names, self.structs = kernels(), structs()
        self.bad, self.bufs, self.most, self.seen, self.launches, self.changed = [], [], {}, {}, 0, 0
        size = os.path.getsize(model)
        self.file = tensors(model) + (tensors(ple, up(size, 16384)) if ple else [])
        last = None
        for t, b in records(log):
            if t == "A":
                off, n, kind = struct.unpack("<3Q", b)
                self.bufs.append((off, off + n))
            elif t == "M":
                off, n, kind = struct.unpack_from("<3Q", b)
                self.file.append((off, off + n, "a rewritten matrix", kind))
            elif t == "D":
                last = self.launch(b)
            elif t == "W" and last:
                i, lo, hi, named = struct.unpack("<4Q", b)
                self.changed += 1
                off = self.bufs[i][0]
                mine = [(s, e) for s, e, n in last[1] if n == i]
                if not mine or off + lo < min(s for s, e in mine) or off + hi > max(e for s, e in mine):
                    self.say("%s wrote bytes %d to %d of buffer %d, and SPEC says %s" % (last[0], lo, hi, i, [(s - off, e - off) for s, e in mine]))
            elif t == "B":
                self.say("the guard found a write outside")

    def say(self, s):
        if len(self.bad) < 20 and s not in self.bad:
            self.bad.append(s)

    def launch(self, b):
        kernel, gx, gy, tpt, tgm, n = struct.unpack_from("<6I", b)
        self.launches += 1
        name = self.names[kernel]
        self.seen[name] = self.seen.get(name, 0) + 1
        if name not in SPEC:
            self.say("%s: no line in SPEC" % name)
            return name, []
        kind, f = SPEC[name]
        fields, size = self.structs[kind]
        if size > n:
            self.say("%s: %d bytes of arguments, %s has %d" % (name, n, kind, size))
        a = {k: struct.unpack_from("<" + c, b, 24 + o)[0] for k, (o, c) in fields.items() if o + (8 if c == "Q" else 4) <= n}
        wrote, reads = [], as_types(name, a)
        for what, field, width, rows, step, at, _ in f(a, (gx, gy, tpt)):
            if width <= 0 or rows <= 0:
                continue
            p = a[field]
            i = next((i for i, (s, e) in enumerate(self.bufs) if s <= p < e), None)
            if i is not None:
                s, e = self.bufs[i]
                where = "buffer %d (%d bytes)" % (i, e - s)
            else:
                s, e, where = max(((s, e, "%s (%d bytes)" % (n, e - s)) for s, e, n, _ in self.file if s <= p < e), key=lambda x: x[1], default=(0, 0, "nothing"))
                kinds = {t for s_, e_, _, t in self.file if s_ <= p < e_}
                if kinds and None not in kinds and reads.get(field, 0) not in kinds:
                    self.say("%s reads %s as type %d, and %s has type %s" % (name, field, reads.get(field, 0), where, sorted(kinds)))
                if what == "w":
                    e, where = 0, "the model file"
            end = p + at + (rows - 1) * step + width
            if end > e:
                self.say("%s %s %s: %d rows of %d bytes, %d apart, from byte %d: %d bytes past the end of %s" % (
                    name, "writes" if what == "w" else "reads", field, rows, width, step, p + at - s, end - e, where))
            first = at if field in ("kc", "vc") else p + at - s     # (a layer's caches start anywhere in their buffer)
            if rows > 1 and i is not None and first % step + width > step:
                self.say("%s %s %s: %d bytes from column byte %d of rows of %d" % (name, "writes" if what == "w" else "reads", field, width, first % step, step))
            if what == "w" and i is not None:
                wrote.append((p + at, end, i))
                if end - s > self.most.get(i, (0, ""))[0]:
                    self.most[i] = (end - s, name)
        return name, wrote


NAMED = {"q4k": 12, "q5k": 13, "q6k": 14, "q80": 8, "bf16": 30, "mx": 39, "q50": 6, "q51": 7}     # (what stands in a kernel's name: the type that it was made for)
FLAGGED = {2: 14, 4: 12, 8: 13, 16: 30}         # XmvArgs.flags: rows that are read as their Q8_0 rows; 32: of the type that stands above them
FIXED = {"k_ple_rows": 20, "xp_rows": 20, "k_ple_conv": 1, "xp_conv": 1}


def as_types(name, a):
    """{an argument with a matrix: the type that this kernel takes it for}; one that isn't there is f32"""
    t = next((NAMED[x] for x in name.split("_") if x in NAMED), None)
    if "sgu" in a or "tgu" in a:
        return {"wg": a["tgu"] if t is None else t, "wu": a["tgu"] if t is None else t, "wd": a["td"] if t is None else t}
    if "tg" in a:
        return {"wg": a["tg"], "wu": a["tu"], "wd": a["td"]}
    if t is None:
        t = FIXED.get(name, a.get("wt", a.get("type", 0)))
        if (name, t) == ("kx_embed", 0x100 | NAMED["q4k"]):         # (its rows' own numbers, not those of the Q8_0 rows that it makes of others)
            t = NAMED["q4k"]
    elif name.startswith("kx_"):
        t = a["flags"] >> 8 & 255 if a["flags"] & 32 else next((FLAGGED[f] for f in FLAGGED if a["flags"] & f), t)
    return {"w": t, "w1": t, "w2": t, "cw": t}


def unknown():
    """kernels that the engine has and SPEC doesn't, and the other way round"""
    k = set(kernels())
    return sorted(k ^ set(SPEC))


def main():
    a = sys.argv[1:]
    ple = None
    if a[:1] == ["--ple"]:
        ple, a = a[1], a[2:]
    if len(a) != 2:
        sys.exit(__doc__)
    c = Check(a[1], a[0], ple)
    for i, (s, e) in enumerate(c.bufs):
        most, by = c.most.get(i, (0, "none"))
        print("buffer %2d: %10d bytes, the most written %10d by %s" % (i, e - s, most, by))
    c.bad += ["%s: in mtl.s or in SPEC, not in both" % n for n in unknown()]
    print("\n".join(["FAIL " + x for x in c.bad] or ["ok   %d launches of %d kernels, %d buffers changed as said" % (c.launches, len(c.seen), c.changed)]))
    return 1 if c.bad else 0


if __name__ == "__main__":
    sys.exit(main())
