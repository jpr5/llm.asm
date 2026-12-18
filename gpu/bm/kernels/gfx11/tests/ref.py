"""The exact contract's reference (tests/exact/ref/exact_ref.c), built as a
shared library and called through ctypes: the bytes every gfx11 exact
kernel must give. Built on first use under build/gfx11/ with the flags
docs/EXACT.md names (-ffp-contract=off; explicit fma)."""
import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
SRC = os.path.join(TOP, "tests", "exact", "ref", "exact_ref.c")
OUT = os.path.join(TOP, "build", "gfx11")
LIB = os.path.join(OUT, "libexactref.so")

REF_Q8_0, REF_Q4_0, REF_Q4_K, REF_Q6_K = 0, 1, 2, 3

_lib = None


def lib():
    global _lib
    if _lib is None:
        os.makedirs(OUT, exist_ok=True)
        if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
            cc = os.environ.get("CC", "cc")
            subprocess.run([cc, "-O2", "-ffp-contract=off", "-fPIC", "-shared", "-o", LIB, SRC, "-lm"],
                           check=True)
        _lib = ctypes.CDLL(LIB)
        f = ctypes.c_float
        p = ctypes.c_void_p
        sz = ctypes.c_size_t
        _lib.ref_quant_q8.argtypes = [p, sz, p, p, p]
        _lib.ref_row_dot.argtypes = [ctypes.c_int, p, p, p, p, sz]
        _lib.ref_row_dot.restype = f
        _lib.ref_rmsnorm.argtypes = [p, p, p, sz, f]
        _lib.ref_rope_apply.argtypes = [p, p, p, sz, sz]
        _lib.ref_rope_freqs.argtypes = [p, sz, f]
        _lib.ref_rope_cs.argtypes = [p, p, p, sz, ctypes.c_uint64]
        _lib.ref_softmax_ml.argtypes = [p, sz, p]
        _lib.ref_silu_mul.argtypes = [p, p, sz]
        _lib.ref_vec_add.argtypes = [p, p, sz]
        _lib.ref_dot_f32.argtypes = [p, p, sz]
        _lib.ref_dot_f32.restype = f
        _lib.ref_argmax.argtypes = [p, sz]
        _lib.ref_argmax.restype = ctypes.c_uint64
        _lib.ref_attend_head.argtypes = [p, p, p, sz, sz, f, sz, p]
        _lib.ref_att_scale.argtypes = [sz]
        _lib.ref_att_scale.restype = f
        _lib.ref_expf.argtypes = [f]
        _lib.ref_expf.restype = f
        _lib.ref_dequant_row.argtypes = [ctypes.c_int, p, sz, p]
    return _lib


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def quant_q8(x):
    """x [K] f32 -> codes int8 [K], xs [K/32], xsum [K/32]"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    K = len(x)
    q = np.zeros(K, dtype=np.int8)
    xs = np.zeros(K // 32, dtype=np.float32)
    xsum = np.zeros(K // 32, dtype=np.float32)
    lib().ref_quant_q8(ptr(x), K, ptr(q), ptr(xs), ptr(xsum))
    return q, xs, xsum


def row_dot(wt, row, q, xs, xsum, K):
    row = np.ascontiguousarray(row, dtype=np.uint8)
    return np.float32(lib().ref_row_dot(wt, ptr(row), ptr(q), ptr(xs), ptr(xsum), K))


def rmsnorm(x, w, eps):
    x = np.ascontiguousarray(x, dtype=np.float32)
    w = np.ascontiguousarray(w, dtype=np.float32)
    out = np.zeros_like(x)
    lib().ref_rmsnorm(ptr(out), ptr(x), ptr(w), len(x), np.float32(eps))
    return out


def silu_mul(g, u):
    g = np.array(g, dtype=np.float32)
    u = np.ascontiguousarray(u, dtype=np.float32)
    lib().ref_silu_mul(ptr(g), ptr(u), len(g))
    return g


def argmax(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    return int(lib().ref_argmax(ptr(x), len(x)))


def expf(x):
    return np.array([lib().ref_expf(float(v)) for v in np.asarray(x, dtype=np.float32)], dtype=np.float32)


def rope_freqs(hd, theta):
    inv = np.zeros(hd // 2, dtype=np.float64)
    lib().ref_rope_freqs(ptr(inv), hd, np.float32(theta))
    return inv


def rope_cs(inv, pos):
    h = len(inv)
    c = np.zeros(h, dtype=np.float32)
    s = np.zeros(h, dtype=np.float32)
    lib().ref_rope_cs(ptr(c), ptr(s), ptr(inv), h, pos)
    return c, s


def rope_apply(vec, c, s, nh, hd):
    v = np.array(vec, dtype=np.float32)
    lib().ref_rope_apply(ptr(v), ptr(np.ascontiguousarray(c, dtype=np.float32)),
                         ptr(np.ascontiguousarray(s, dtype=np.float32)), nh, hd)
    return v


def attend_head(q, k, v, hd, chunk=512):
    q = np.ascontiguousarray(q, dtype=np.float32)
    k = np.ascontiguousarray(k, dtype=np.float32)
    v = np.ascontiguousarray(v, dtype=np.float32)
    n = k.shape[0]
    out = np.zeros(hd, dtype=np.float32)
    sc = lib().ref_att_scale(hd)
    lib().ref_attend_head(ptr(q), ptr(k), ptr(v), n, hd, np.float32(sc), chunk, ptr(out))
    return out


def att_scale(hd):
    return np.float32(lib().ref_att_scale(hd))


def dequant_row(wt, row, K):
    out = np.zeros(K, dtype=np.float32)
    lib().ref_dequant_row(wt, ptr(np.ascontiguousarray(row, dtype=np.uint8)), K, ptr(out))
    return out
