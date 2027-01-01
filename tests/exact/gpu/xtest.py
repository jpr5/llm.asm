"""xtest.py -- shared setup for the emulated exact-row tests (tests/exact/gpu).

Builds kernel images with NASM through scripts/gpu/xemu, and loads the
contract's reference (tests/exact/ref/exact_ref.c) as a shared library.
"""
import ctypes
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
import xemu  # noqa: E402

BUILD = os.path.join(ROOT, "build", "xemu")


def kernels(src, defines=()):
    """(XEMU_SCHED=sm120: with the barriers, waits and stalls of a Blackwell build, under its distances)"""
    if os.environ.get("XEMU_SCHED") == "sm120":
        src = xemu.sm120() + src
    code, syms = xemu.assemble(src, defines, extra_inc=[HERE + "/"])
    return xemu.Kernels(code, syms)


_ref = None


PART = [0, 1, 0]             # which share of a group's cases this process runs, of how many; the cases so far


def other():
    """is the group's next case another process's?  A long group asks this in each case, behind its random numbers, so that every case has the
    same ones whoever runs it (SHARES in its module: into how many shares audit_exact.py cuts it)"""
    PART[2] += 1
    return (PART[2] - 1) % PART[1] != PART[0]


def ref():
    """exact_ref.c as a ctypes library (built once into build/xemu)."""
    global _ref
    if _ref is None:
        os.makedirs(BUILD, exist_ok=True)
        so = os.path.join(BUILD, "libexact_ref.so")
        src = os.path.join(ROOT, "tests", "exact", "ref", "exact_ref.c")
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            subprocess.run(["cc", "-O2", "-ffp-contract=off", "-shared", "-fPIC", src, "-o", so], check=True)
        L = ctypes.CDLL(so)
        f, p, sz, i = ctypes.c_float, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        L.ref_expf.restype, L.ref_expf.argtypes = f, [f]
        L.ref_quant_q8.argtypes = [p, sz, p, p, p]
        L.ref_row_dot.restype, L.ref_row_dot.argtypes = f, [i, p, p, p, p, sz]
        L.ref_rmsnorm.argtypes = [p, p, p, sz, f]
        L.ref_softmax_ml.argtypes = [p, sz, p]
        L.ref_silu_mul.argtypes = [p, p, sz]
        L.ref_dot_f32.restype, L.ref_dot_f32.argtypes = f, [p, p, sz]
        L.ref_rope_apply.argtypes = [p, p, p, sz, sz]
        L.ref_argmax.restype, L.ref_argmax.argtypes = ctypes.c_uint64, [p, sz]
        L.ref_attend_head.argtypes = [p, p, p, sz, sz, f, sz, p]
        L.ref_attend_cached.argtypes = [p, p, p, sz, sz, sz, f, sz, i, p, p]
        L.ref_oai_act.argtypes = [p, p, p, p, sz]
        L.ref_saxpy.argtypes = [p, p, sz, f]
        L.ref_att_scale.restype, L.ref_att_scale.argtypes = f, [sz]
        _ref = L
    return _ref


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def bits(a):
    return np.asarray(a, np.float32).view(np.uint32)


def report(name, got, want, show=5):
    g, w = bits(got), bits(want)
    if g.shape != w.shape or not w.size:                    # (numpy would compare a row with each row of a matrix)
        print("FAIL %-28s %s values against %s" % (name, g.shape, w.shape))
        return False
    bad = np.nonzero(g != w)[0]
    if len(bad) == 0:
        print("PASS %-28s %d values" % (name, len(w)))
        return True
    print("FAIL %-28s %d of %d differ" % (name, len(bad), len(w)))
    for k in bad[:show]:
        print("   #%d got %08x (%r) want %08x (%r)" % (k, g[k], float(np.float32(got[k]) if np.ndim(got) else got),
                                                   w[k], float(want[k])))
    return False
