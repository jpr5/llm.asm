"""binary32 (and a little binary64) arithmetic the emulator and the references need, vectorized:
fused multiply-add with one rounding, correctly rounded division and
square root, and docs/EXACT.md's exp. numpy's float32 operations are IEEE
binary32 with round to nearest even and denormals kept, as FLOAT_MODE 0xF0.
"""
import ctypes

import numpy as np

_fma = ctypes.CDLL(None).fma
_fma.argtypes, _fma.restype = [ctypes.c_double] * 3, ctypes.c_double

f32 = np.float32
u32 = np.uint32


def bits(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def flt(b):
    return np.asarray(b, dtype=np.uint32).view(np.float32)


def fma32(a, b, c):
    """a * b + c rounded once to binary32 (round to nearest even): the exact
    product in binary64, the sum rounded to odd in binary64 (TwoSum), then
    to binary32 (53 >= 24 + 2 bits: the double rounding is exact)"""
    a = np.asarray(a, dtype=np.float32).astype(np.float64)
    b = np.asarray(b, dtype=np.float32).astype(np.float64)
    c = np.asarray(c, dtype=np.float32).astype(np.float64)
    a, b, c = np.broadcast_arrays(a, b, c)
    with np.errstate(all="ignore"):
        p = a * b
        s = p + c
        bb = s - p
        err = (p - (s - bb)) + (c - bb)
        fin = np.isfinite(s) & np.isfinite(err)
        even = (s.view(np.uint64) & 1) == 0
        bump = fin & (err != 0) & even
        s = np.where(bump, np.nextafter(s, np.where(err > 0, np.inf, -np.inf)), s)
        r = s.astype(np.float32)
    return r


def fma64(a, b, c):
    """a * b + c rounded once to binary64: the C library's fma, value by value"""
    a, b, c = np.broadcast_arrays(*(np.asarray(x, dtype=np.float64) for x in (a, b, c)))
    return np.array([_fma(x, y, z) for x, y, z in zip(a.ravel(), b.ravel(), c.ravel())], dtype=np.float64).reshape(a.shape)


def div32(a, b):
    """correctly rounded a / b"""
    with np.errstate(all="ignore"):
        return (np.asarray(a, dtype=np.float32) / np.asarray(b, dtype=np.float32)).astype(np.float32)


def sqrt32(a):
    with np.errstate(all="ignore"):
        return np.sqrt(np.asarray(a, dtype=np.float32)).astype(np.float32)


def rint32(x):
    return np.rint(np.asarray(x, dtype=np.float32)).astype(np.float32)


# docs/EXACT.md "exp (fast_expf)"
EXP_LO = np.uint32(0xC2317217).view(np.float32)      # the first float from ln(2^-64) up
EXP_HI = f32(88.3762626647949)
LOG2E = f32(1.4426950408889634)
LN2_HI = f32(0.693359375)
LN2_LO = f32(-0.000212194440)
C6, C5, C4, C3, C2 = (f32(0.0013888889225199819), f32(0.008333333767950535),
                      f32(0.0416666679084301), f32(0.1666666716337204), f32(0.5))


def exp_contract(x):
    x = np.asarray(x, dtype=np.float32)
    with np.errstate(all="ignore"):
        keep = x >= EXP_LO
        # min(max(x, lo), hi) with max(a, b) = a > b ? a : b
        t = np.where(x > EXP_LO, x, EXP_LO).astype(np.float32)
        t = np.where(t < EXP_HI, t, EXP_HI).astype(np.float32)
        k = rint32(t * LOG2E)
        r = fma32(-k, LN2_HI, t)
        r = fma32(-k, LN2_LO, r)
        p = np.full_like(t, C6)
        for c in (C5, C4, C3, C2, f32(1), f32(1)):
            p = fma32(p, r, c)
        pk = flt(((k.astype(np.int32) + 127) << 23).astype(np.uint32))
        y = (p * pk).astype(np.float32)
        return np.where(keep, y, f32(0)).astype(np.float32)


def f16_to_f32(h):
    return np.asarray(h, dtype=np.uint16).view(np.float16).astype(np.float32)


def f32_to_f16_bits(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16).view(np.uint16)
