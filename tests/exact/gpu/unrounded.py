"""unrounded.py -- a model's logits without any 8-bit rounding: every matrix with the values that the file has, products in binary64;
all else is the contract's reference (tests/exact/ref/model.py), a token after the other.  For small files.

model(PATH) -> it, as the reference's own class"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [os.path.join(TOP, x) for x in ("tests/exact/ref", "scripts", "aarch64/tests", "tests/exact")] + [HERE]
import gguf_to_asmbin as G  # noqa: E402
import model as contract  # noqa: E402
import retype as T  # noqa: E402
import steps_test as S  # noqa: E402


class Matrix:
    def __init__(self, w):
        self.w, (self.M, self.K), self.prompt = w, w.shape, (0, w)
        self.gen = self.prompt

    def __call__(self, x, gen=False, r0=0, r1=None):
        return (self.w[r0:r1] @ np.asarray(x, np.float64)).astype(np.float32)

    def row(self, r):
        return self.w[r].astype(np.float32)


def values(t, dims, data):
    K, M = dims[0], int(np.prod(dims[1:]))
    raw = np.frombuffer(data, np.uint8)
    if t in G.BLOCK:
        raw = raw[:M * K // G.BLOCK[t][1] * G.BLOCK[t][0]]
    w = G.float_rows(raw.reshape(M, -1), t) if t in (G.T_Q4_K, G.T_Q5_K) else T.decoded(raw, t, M, K)
    return Matrix(np.asarray(w, np.float64))


def experts(path):
    """is it a mixture of experts?"""
    return any(k.endswith(".expert_count") and v for k, v in G.GGUF(path).kv.items())


def model(path):
    """the reference (contract.Model) with such matrices, its cut ones too"""
    contract.load(build_dir=os.path.join(TOP, "build", "xemu", "ref"))
    with open(path, "rb") as f:
        tens = {x[0] if isinstance(x[0], str) else x[0].decode(): x for x in S.parse(f.read())[1]}
    was, cut = contract.Model.mat, contract.part

    def mat(self, name, keep=False, only=False, to_q8=False):
        _, dims, t, data = tens[name]
        if t in (39, 40):                       # (MXFP4, NVFP4: as the contract has them, only the inputs are rounded)
            return was(self, name, keep, only, to_q8)
        return values(t, dims, data)
    contract.part = lambda m, r0, r1: Matrix(m.w[r0:r1]) if isinstance(m, Matrix) else cut(m, r0, r1)
    contract.Model.mat = mat
    try:
        return contract.Model(path)
    finally:
        contract.Model.mat = was
