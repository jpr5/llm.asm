#!/usr/bin/env python3
"""gguf_to_asmbin.py -- the reference for what the engine's GGUF loader does.

  gguf_to_asmbin.py MODEL.gguf OUT.asmbin      write the .asmbin the loader's result amounts to
  gguf_to_asmbin.py MODEL.gguf OUT.asmbin --widen
                                               what the x86 engine's loader makes of it (below)
  gguf_to_asmbin.py MODEL.gguf --info          metadata keys, tensor types

Reads a Qwen3 or Qwen3.5 GGUF (container version 3; matrices of the types
below, F32 norm vectors) with its own parser (python3 + numpy, no gguf
package) and writes an .asmbin with the weights the engine runs for that
file and the tokenizer tables built from the file's tokens and merges the
way export_weights.py builds them from tokenizer.json. An engine reading
the GGUF must print the bytes it prints for this .asmbin; the tests compare
the two.

  Q8_0   the int8 values and fp16 block scales, moved from GGUF's 34-byte
         blocks to the .asmbin row layout: no arithmetic
  Q4_K   the same 4-bit codes, 6-bit scales and mins, d and dmin, repacked
         into the engine's Q4_K row: no arithmetic. Where the engine has
         no Q4_K form it becomes Q8_0 as Q5_K does: the embedding of a
         Qwen3.5 file (a Qwen3 file with one is refused), and ffn_gate or
         ffn_up of a Qwen3.5 layer whose partner has another type
  Q6_K, Q3_K
         a weight is d * v with an integer v: requantized to Q8_0 in
         integers by the rule of ints_q8_rows below (the engine has no
         kernel for them): this changes the weights slightly
  Q5_K, Q2_K
         a weight is d * sc * q - dmin * m: computed in float32 in that
         order (two products, their product with q, one subtraction), then
         quantized to Q8_0 as F32
  F32, F16, BF16
         quantized to Q8_0 by the rule of export_weights.py (f32_q8_rows):
         the bytes that script writes for the same weights

An .asmbin has one weight type per projection group for all layers, so a
file that mixes types from layer to layer (a Q4_K_M file) has no .asmbin
form: the script says so. With --widen it writes what the x86 engine's
loader (shared/gguf.asm) makes of such a file: a group that is Q4_K in
some layers only gets the Q8_0 slot in every layer, with Q4_K rows from the
slot's start in the layers where all its tensors are Q4_K and Q8_0 in the
others; a word at the start of each layer's last 64 bytes says which
(header flag 128). Neither has a Qwen3.5 file with Q4_K matrices (the
version 3 layout of Qwen3.5 holds Q8_0 only; both engines run such a file
from the GGUF, its Q4_K matrices as Q4_K). rows_for() still gives any tensor's engine rows,
and dequant() the float weights the engine computes with (scripts/gguf_ref.py).
"""
import math
import os
import re
import struct
import sys

import numpy as np

from atomic_output import atomic_output

MAGIC = b"ASML"
HT_BITS, FIB_MULT = 19, 0x9E3779B97F4A7C15
HT_SIZE, HT_MASK = 1 << HT_BITS, (1 << HT_BITS) - 1
MAX_ITEMS = 1 << 24                     # of an array in the metadata, and of tensors and keys: each becomes an object of Python's
MAX_SEQ_LEN = 4096                      # export_weights.py's default
T_F32, T_F16, T_Q8_0, T_Q2_K, T_Q3_K, T_Q4_K, T_Q5_K, T_Q6_K, T_BF16 = 0, 1, 8, 10, 11, 12, 13, 14, 30
T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_IQ4_NL, T_IQ4_XS, T_IQ3_S, T_MXFP4, T_NVFP4, T_Q1_0, T_Q2_0 = 2, 3, 6, 7, 20, 23, 21, 39, 40, 41, 42
T_IQ2_XXS, T_IQ2_XS, T_IQ3_XXS, T_IQ1_S, T_IQ2_S, T_IQ1_M = 16, 17, 18, 19, 22, 29
# bytes of a block in the file and weights in it
BLOCK = {T_F32: (4, 1), T_F16: (2, 1), T_BF16: (2, 1), T_Q8_0: (34, 32), T_Q2_K: (84, 256), T_Q3_K: (110, 256),
         T_Q4_K: (144, 256), T_Q5_K: (176, 256), T_Q6_K: (210, 256), T_Q4_0: (18, 32), T_Q4_1: (20, 32), T_Q5_0: (22, 32),
         T_Q5_1: (24, 32), T_IQ4_NL: (18, 32), T_IQ4_XS: (136, 256), T_IQ3_S: (110, 256),
         T_MXFP4: (17, 32), T_NVFP4: (36, 64), T_Q1_0: (18, 128), T_Q2_0: (18, 64), T_IQ2_XXS: (66, 256), T_IQ2_XS: (74, 256),
         T_IQ3_XXS: (98, 256), T_IQ1_S: (50, 256), T_IQ2_S: (82, 256), T_IQ1_M: (56, 256)}
IQ4_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
MX_VALUES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int8)     # (twice the format's)
SRC_ROW = {t: (lambda K, b=b, n=n: K // n * b) for t, (b, n) in BLOCK.items()}
TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
              20: "IQ4_NL", 21: "IQ3_S", 23: "IQ4_XS", 30: "BF16", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0",
              16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 22: "IQ2_S", 29: "IQ1_M"}
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
TOK_NORMAL, TOK_CONTROL, TOK_USER, TOK_UNUSED = 1, 3, 4, 5
# texts of the template tokens, in the order of the v3 header fields (the newline tokens in the BPE alphabet)
SPECIAL_TEXTS = (b"<|endoftext|>", b"<|im_start|>", b"<|im_end|>", b"<think>", b"</think>", b"user", b"assistant",
                 "\u010a".encode(), "\u010a\u010a".encode())


class GGUF:
    def __init__(self, path):
        self.m = np.memmap(path, dtype=np.uint8, mode="r")
        self.p = 0
        if bytes(self.m[:4]) != b"GGUF":
            raise SystemExit("not a GGUF file")
        self.p = 4
        self.version = self.u("<I")
        n_tensors, n_kv = self.u("<Q"), self.u("<Q")
        if max(n_tensors, n_kv) > MAX_ITEMS:
            raise SystemExit("%d tensors and %d keys: not a model file" % (n_tensors, n_kv))
        self.kv = {}
        for _ in range(n_kv):
            key = self.string().decode()
            if key in self.kv:
                raise SystemExit("the key %r is there twice" % key)
            self.kv[key] = self.value(self.u("<I"))
        self.tensors = {}
        for _ in range(n_tensors):
            name = self.string().decode()
            if name in self.tensors:
                raise SystemExit("the tensor %r is there twice" % name)
            rank = self.u("<I")
            if rank > 4:
                raise SystemExit("%s: %d dimensions" % (name, rank))
            dims = [self.u("<Q") for _ in range(rank)]
            self.tensors[name] = (dims, self.u("<I"), self.u("<Q"))
        align = self.kv.get("general.alignment", 32)
        if type(align) is not int or not 0 < align <= 1 << 20:
            raise SystemExit("general.alignment is %r" % (align,))
        self.data = (self.p + align - 1) // align * align
        for name, (dims, t, off) in self.tensors.items():                   # a slice past the end is a short one, not an error
            size, n = BLOCK.get(t, (0, 1))
            if self.data + off + math.prod(dims) // n * size > len(self.m):
                raise SystemExit("%s: the tensor lies outside the file" % name)
        spans = sorted((off, off + math.prod(dims) // BLOCK[t][1] * BLOCK[t][0], name) for name, (dims, t, off) in self.tensors.items() if t in BLOCK)
        for (_, end, one), (start, _, two) in zip(spans, spans[1:]):
            if start < end:
                raise SystemExit("the tensors %s and %s share bytes" % (one, two))

    def u(self, fmt):
        n = struct.calcsize(fmt)
        if self.p + n > len(self.m):
            raise SystemExit("the file ends inside its header")
        v = struct.unpack(fmt, bytes(self.m[self.p:self.p + n]))[0]
        self.p += n
        return v

    def string(self):
        n = self.u("<Q")
        s = bytes(self.m[self.p:self.p + n])
        if len(s) != n:
            raise SystemExit("the file ends inside its header")
        self.p += n
        return s

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.u("<I"), self.u("<Q")
            if n > MAX_ITEMS or et == 9:
                raise SystemExit("an array of %d items of type %d in the metadata" % (n, et))
            return [self.value(et) for _ in range(n)]
        if t not in SCALARS:
            raise SystemExit("a value of type %d in the metadata" % t)
        return self.u(SCALARS[t])

    def raw(self, name, nbytes):
        off = self.data + self.tensors[name][2]
        b = np.asarray(self.m[off:off + nbytes])
        if len(b) != nbytes:
            raise SystemExit("%s: the tensor lies outside the file" % name)
        return b


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def tokenizer_blob(g, vocab_size):
    tokens = g.kv["tokenizer.ggml.tokens"]
    types = g.kv["tokenizer.ggml.token_type"]
    merges = g.kv["tokenizer.ggml.merges"]
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}
    ids = {}
    for i, t in enumerate(tokens):
        ids.setdefault(t, i)
    byte_to_tok = np.array([ids[b2u[b].encode()] for b in range(256)], dtype=np.uint32)
    raw = []
    for i in range(vocab_size):
        if types[i] == TOK_NORMAL:      # byte-level BPE piece: one character per byte
            raw.append(bytes(u2b[ch] for ch in tokens[i].decode()))
        elif types[i] == TOK_UNUSED:    # padding entries of the converter: no text
            raw.append(b"")
        else:                           # control / user-defined: the text as it is
            raw.append(tokens[i])
    offs = np.zeros(vocab_size + 1, dtype=np.uint32)
    offs[1:] = np.cumsum([len(b) for b in raw])
    tok_bytes = b"".join(raw)
    ht = np.zeros(HT_SIZE, dtype=np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")]))
    ht["rank"] = 0xFFFFFFFF
    if len(merges) >= HT_SIZE:            # (the search below ends at an empty slot)
        raise SystemExit("%d merges, and the table has %d slots" % (len(merges), HT_SIZE))
    for rank, m in enumerate(merges):
        a, b = m.split(b" ")
        key = (ids[a] << 32) | ids[b]
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        while ht["rank"][slot] != 0xFFFFFFFF:
            slot = (slot + 1) & HT_MASK
        ht[slot] = (key, ids[a + b], rank)
    a64 = lambda n: (n + 63) & ~63
    o_b2t = 64
    o_offs = a64(o_b2t + 1024)
    o_bytes = a64(o_offs + offs.nbytes)
    o_ht = a64(o_bytes + len(tok_bytes))
    buf = bytearray(a64(o_ht + ht.nbytes))
    struct.pack_into("<QQQQ", buf, 0, o_b2t, o_offs, o_bytes, o_ht)
    buf[o_b2t:o_b2t + 1024] = byte_to_tok.tobytes()
    buf[o_offs:o_offs + offs.nbytes] = offs.tobytes()
    buf[o_bytes:o_bytes + len(tok_bytes)] = tok_bytes
    buf[o_ht:o_ht + ht.nbytes] = ht.tobytes()
    return bytes(buf)


def q8_rows(blk):
    """[n, K/32, 34] GGUF Q8_0 blocks -> rows: K int8, then K/32 fp16 scales."""
    n, nb, _ = blk.shape
    return np.concatenate([blk[:, :, 2:].reshape(n, nb * 32), blk[:, :, :2].reshape(n, nb * 2)], axis=1)


def q5_0_ints(blk):
    """[n, K/32, 22] GGUF Q5_0 blocks (fp16 d, u32 high bits, 16 bytes of low nibbles) -> int8 [n, K/32, 32]
    v = q - 16 (weight d * v) and the fp16 bits of d [n, K/32]."""
    n, nb, _ = blk.shape
    d = blk[:, :, 0:2]
    qh = blk[:, :, 2:6].copy().view("<u4")[..., 0].astype(np.uint32)
    qs = blk[:, :, 6:22].astype(np.uint32)
    hi = (qh[..., None] >> np.arange(32, dtype=np.uint32)) & 1
    q = np.concatenate([qs & 15, qs >> 4], axis=2) | (hi << 4)
    return (q.astype(np.int16) - 16).astype(np.int8), d


def q4_0_rows(blk):
    """[n, K/32, 18] GGUF Q4_0 blocks (fp16 d, 16 bytes of codes, low nibbles first; weight d * (c - 8)) ->
    Q8_0 rows with no arithmetic: q8 = c - 8, the block's own scale."""
    n, nb, _ = blk.shape
    v = (np.concatenate([blk[:, :, 2:] & 15, blk[:, :, 2:] >> 4], axis=2).astype(np.int16) - 8).astype(np.int8)
    return np.concatenate([v.reshape(n, nb * 32).view(np.uint8), blk[:, :, :2].reshape(n, nb * 2)], axis=1)


def few_ints(blk):
    """[n, blocks, 18] GGUF Q2_0 or Q1_0 blocks (an fp16 d, 16 bytes of codes) -> the codes' 128 bits, from the low end"""
    return np.unpackbits(blk[:, :, 2:], axis=2, bitorder="little").astype(np.int8)


def q2_0_rows(blk):
    """Weight d * (c - 1), c two bits -> Q8_0 rows with no arithmetic: q8 = c - 1, the block's own scale for each 32."""
    n, nb, _ = blk.shape
    b = few_ints(blk)
    v = b[:, :, 0::2] + 2 * b[:, :, 1::2] - 1
    return np.concatenate([v.reshape(n, nb * 64).astype(np.int8).view(np.uint8), blk[:, :, :2].repeat(2, axis=1).reshape(n, nb * 4)], axis=1)


def q1_0_rows(blk):
    """Weight d where the bit is set, else -d -> Q8_0 rows with no arithmetic: 1 or -1, the block's own scale for each 32."""
    n, nb, _ = blk.shape
    v = 2 * few_ints(blk) - 1
    return np.concatenate([v.reshape(n, nb * 128).astype(np.int8).view(np.uint8), blk[:, :, :2].repeat(4, axis=1).reshape(n, nb * 8)], axis=1)


def mxfp4_rows(blk):
    """[n, K/32, 17] GGUF MXFP4 blocks (a byte e, 16 bytes of codes; weight 2^(e - 128) * MX_VALUES[c]) -> Q8_0 rows with
    no arithmetic: q8 = the value, the scale an fp16; below the smallest one zeros, above the largest power an infinity."""
    n, nb, _ = blk.shape
    e = blk[:, :, 0].astype(np.int32)
    d = np.where(e > 143, 0x7C00, np.where(e > 113, (e - 113) << 10, np.where(e > 103, 1 << np.clip(e - 104, 0, 9), 0))).astype("<u2")
    v = MX_VALUES[np.concatenate([blk[:, :, 1:] & 15, blk[:, :, 1:] >> 4], axis=2)] * (e > 103)[..., None].astype(np.int8)
    return np.concatenate([v.reshape(n, nb * 32).view(np.uint8), d[..., None].view(np.uint8).reshape(n, nb * 2)], axis=1)


def q5_0_rows(blk):
    """-> Q8_0 rows with no arithmetic: q8 = q - 16 (it fits), the block's own scale."""
    n, nb, _ = blk.shape
    v, d = q5_0_ints(blk)
    return np.concatenate([v.reshape(n, nb * 32).view(np.uint8), d.reshape(n, nb * 2)], axis=1)


def q4k_fields(blk):
    """[n, K/256, 144] GGUF Q4_K super-blocks -> d, dmin (uint16 bits), sc, mn [.., 8] (6 bit), codes [.., 128]."""
    d = blk[:, :, 0:2].copy().view("<u2")[..., 0]
    dmin = blk[:, :, 2:4].copy().view("<u2")[..., 0]
    s12 = blk[:, :, 4:16].astype(np.uint32)
    sc = np.empty(blk.shape[:2] + (8,), dtype=np.uint32)
    mn = np.empty_like(sc)
    sc[..., :4] = s12[..., 0:4] & 63
    mn[..., :4] = s12[..., 4:8] & 63
    sc[..., 4:] = (s12[..., 8:12] & 15) | ((s12[..., 0:4] >> 6) << 4)
    mn[..., 4:] = (s12[..., 8:12] >> 4) | ((s12[..., 4:8] >> 6) << 4)
    return d, dmin, sc, mn, blk[:, :, 16:]


def q4k_rows(blk):
    """-> the engine's Q4_K rows: all code bytes, then per super-block {d, dmin, 8 x (sc | mn << 4) low bits, u32 high bits}."""
    n, nsb, _ = blk.shape
    d, dmin, sc, mn, codes = q4k_fields(blk)
    h = np.zeros((n, nsb, 16), dtype=np.uint8)
    h[:, :, 0:2] = d[..., None].astype("<u2").view(np.uint8).reshape(n, nsb, 2)
    h[:, :, 2:4] = dmin[..., None].astype("<u2").view(np.uint8).reshape(n, nsb, 2)
    h[:, :, 4:12] = ((sc & 15) | ((mn & 15) << 4)).astype(np.uint8)
    sh = np.arange(8, dtype=np.uint32) * 2
    hb = (((sc >> 4) << sh) | ((mn >> 4) << (sh + 16))).sum(axis=-1).astype("<u4")
    h[:, :, 12:16] = hb[..., None].view(np.uint8).reshape(n, nsb, 4)
    return np.concatenate([codes.reshape(n, nsb * 128), h.reshape(n, nsb * 16)], axis=1)


def q6k_ints(blk):
    """[n, K/256, 210] GGUF Q6_K super-blocks -> v [n, K] int32 and d [n, K/256] uint16 bits: w = d * v."""
    n, nsb, _ = blk.shape
    ql = blk[:, :, 0:128].reshape(n, nsb, 2, 64).astype(np.int32)
    qh = blk[:, :, 128:192].reshape(n, nsb, 2, 32).astype(np.int32)
    sc = blk[:, :, 192:208].view(np.int8).reshape(n, nsb, 2, 8).astype(np.int32)
    q = np.stack([(ql[..., :32] & 15) | ((qh & 3) << 4), (ql[..., 32:] & 15) | (((qh >> 2) & 3) << 4),
                  (ql[..., :32] >> 4) | (((qh >> 4) & 3) << 4), (ql[..., 32:] >> 4) | ((qh >> 6) << 4)], axis=3) - 32
    # strand s of a half covers weights 32 s .. 32 s + 31, sub-block scales 2 s (first 16) and 2 s + 1
    scale = sc.reshape(n, nsb, 2, 4, 2)[..., None].repeat(16, axis=-1).reshape(n, nsb, 2, 4, 32)
    v = (q * scale).reshape(n, nsb * 256)
    return v, blk[:, :, 208:210].copy().view("<u2")[..., 0]


def q3k_ints(blk):
    """[n, K/256, 110] GGUF Q3_K super-blocks -> v [n, K] int32 and d [n, K/256] uint16 bits: w = d * v.
    Sub-block s of 16 weights: scale (6 bits) - 32; chunk s // 8 of the 2-bit codes, bit pair (s // 2) % 4,
    half s % 2; a weight is its code, minus 4 unless bit s // 2 of its mask byte is set."""
    n, nsb, _ = blk.shape
    hm = blk[:, :, 0:32].astype(np.int32)
    qs = blk[:, :, 32:96].astype(np.int32)
    raw = blk[:, :, 96:108].astype(np.int32)
    sub = np.arange(16)
    sc = ((raw[:, :, sub % 8] >> (4 * (sub // 8))) & 15) | (((raw[:, :, 8 + sub % 4] >> (2 * (sub // 4))) & 3) << 4)
    v = np.empty((n, nsb, 16, 16), dtype=np.int32)
    for s_ in range(16):
        at = 32 * (s_ // 8) + 16 * (s_ % 2)
        code = (qs[:, :, at:at + 16] >> (2 * ((s_ // 2) % 4))) & 3
        high = (hm[:, :, 16 * (s_ % 2):16 * (s_ % 2) + 16] >> (s_ // 2)) & 1
        v[:, :, s_] = (code - 4 * (1 - high)) * (sc[:, :, s_, None] - 32)
    return v.reshape(n, nsb * 256), blk[:, :, 108:110].copy().view("<u2")[..., 0]


def k4_scales(s12):
    """The 12 bytes of 6-bit scales and mins of a Q4_K / Q5_K super-block -> sc, mn [.., 8] float32."""
    s12 = s12.astype(np.uint32)
    sc = np.empty(s12.shape[:-1] + (8,), dtype=np.uint32)
    mn = np.empty_like(sc)
    sc[..., :4] = s12[..., 0:4] & 63
    mn[..., :4] = s12[..., 4:8] & 63
    sc[..., 4:] = (s12[..., 8:12] & 15) | ((s12[..., 0:4] >> 6) << 4)
    mn[..., 4:] = (s12[..., 8:12] >> 4) | ((s12[..., 4:8] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)


def half(b):
    return b.copy().view("<f2").astype(np.float32)


def iq_grid(name):
    """a table of shared/iq_grids.inc: [rows, digits of a row]"""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared", "iq_grids.inc")) as f:
        part = f.read().split("IQ_TAB  %s\n" % name)[1].split("IQ_TAB")[0]
    rows = np.array([int(x, 16) for x in re.findall(r"0x([0-9a-f]{4})", part)], np.uint32)
    n = 4 if name == "IQ3_XXS" else 8
    return (rows[:, None] >> (16 // n * np.arange(n, dtype=np.uint32))) & (3 if n == 8 else 15)


def iq_rows(b, t):
    """[n, blocks, bytes] of IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS -> d, s [.., 32] and v [.., 32, 8]: a weight is
    (d * (2 s + 1) / 8) * v, no product of which is rounded. 32 rows of 8 weights (IQ3_XXS: 64 of 4)."""
    g = np.arange(32)
    bits = lambda x, at, n: (x.astype(np.uint32) >> np.asarray(at, np.uint32)) & np.uint32((1 << n) - 1)       # noqa: E731
    u = lambda lo, hi, f: b[:, :, lo:hi].copy().view(f)                                                         # noqa: E731
    d = half(b[:, :, 0:2])
    if t in (T_IQ1_S, T_IQ1_M):         # digits -1, 0, 1, all eight an eighth more, or less where the bit is set
        if t == T_IQ1_S:                # rows' low bytes; for four rows three more bits each, the scale, the bit
            h = u(34, 50, "<u2")[:, :, g // 4]
            i, s_, less = b[:, :, 2:34] | bits(h, 3 * (g % 4), 3) << 8, bits(h, 12, 3), bits(h, 15, 1)
        else:                           # low bytes; for each row three more bits and the bit; four times four scales of three bits
            sc = u(48, 56, "<u2")       # and a digit of d
            d = (bits(sc, 12, 4) << np.array([0, 4, 8, 12], np.uint32)).sum(axis=2).astype("<u2").view("<f2").astype(np.float32)[..., None]
            h = bits(b[:, :, 32:48][:, :, g // 2], 4 * (g % 2), 4)
            i, s_, less = b[:, :, 0:32] | (h & 7) << 8, bits(sc[:, :, g // 8], 3 * (g // 2 % 4), 3), h >> 3
        return d, s_, 8 * (iq_grid("IQ1")[i].astype(np.int32) - 1) + 1 - 2 * less[..., None].astype(np.int32)
    seven = lambda x: x | (np.bitwise_xor.reduce((x[..., None] >> np.arange(7, dtype=np.uint32)) & 1, axis=-1) << 7)       # noqa: E731
    if t == T_IQ2_XXS:                  # for four rows their numbers, then four times seven signs and the scale
        q = u(2, 66, "<u4")
        i, x = b[:, :, 2:66].reshape(b.shape[:2] + (8, 8))[..., :4].reshape(b.shape[:2] + (32,)), q[:, :, 2 * (g // 4) + 1]
        s_, neg = bits(x, 28, 4), seven(bits(x, 7 * (g % 4), 7))
    elif t == T_IQ3_XXS:                # numbers of rows of four, then as IQ2_XXS
        i, x = b[:, :, 2:66], u(66, 98, "<u4")[:, :, g // 4]
        s_, neg = bits(x, 28, 4), seven(bits(x, 7 * (g % 4), 7))
    elif t == T_IQ2_XS:                 # nine bits of number and seven signs; a scale for two rows
        x = u(2, 66, "<u2")
        i, neg, s_ = bits(x, 0, 9), seven(bits(x, 9, 7)), bits(b[:, :, 66:74][:, :, g // 4], 4 * (g // 2 % 2), 4)
    else:                               # IQ2_S: low bytes, signs, two more bits of each number, a scale for two rows
        i, neg = b[:, :, 2:34] | bits(b[:, :, 66:74][:, :, g // 4], 2 * (g % 4), 2) << 8, b[:, :, 34:66].astype(np.uint32)
        s_ = bits(b[:, :, 74:82][:, :, g // 4], 4 * (g // 2 % 2), 4)
    if t == T_IQ3_XXS:
        k = np.array([8, 24, 40, 56, 72, 88, 104, 124])[iq_grid("IQ3_XXS")[i]]
    else:
        k = np.array([8, 25, 43, 0])[iq_grid(TYPE_NAMES[t])[i]]
    k = k.reshape(b.shape[:2] + (32, 8)).astype(np.int32)
    return d, s_, np.where((neg[..., None] >> np.arange(8, dtype=np.uint32)) & 1, -k, k)


def float_rows(blk, t):
    """Blocks [n, row bytes] of a type the loader takes through float32 -> the weights [n, K] float32,
    by the loader's operations in the loader's order."""
    n = blk.shape[0]
    if t == T_F32:
        return blk.copy().view("<f4")
    if t == T_F16:
        return half(blk)
    if t == T_BF16:
        return (blk.copy().view("<u2").astype(np.uint32) << 16).view(np.float32)
    b = blk.reshape(n, -1, BLOCK[t][0])
    nsb = b.shape[1]
    if t == T_Q5_1:                     # q * d + m, q five bits (a product, then a sum)
        d, m = half(b[:, :, 0:2]), half(b[:, :, 2:4])
        qh = b[:, :, 4:8].copy().view("<u4")[..., 0].astype(np.uint32)
        qs = b[:, :, 8:24].astype(np.uint32)
        hi = (qh[..., None] >> np.arange(32, dtype=np.uint32)) & 1
        q = (np.concatenate([qs & 15, qs >> 4], axis=2) | (hi << 4)).astype(np.float32)
        return (q * d + m).astype(np.float32).reshape(n, nsb * 32)
    if t == T_MXFP4:                    # 2^(e - 128) * k
        e = b[:, :, 0].astype(np.uint32)
        d = np.where(e < 2, 0x200000 << np.minimum(e, 1), (e - np.uint32(1)) << np.uint32(23)).astype(np.uint32).view(np.float32)
        k = MX_VALUES[np.concatenate([b[:, :, 1:] & 15, b[:, :, 1:] >> 4], axis=2)].astype(np.float32)
        return (d[..., None] * k).astype(np.float32).reshape(n, -1)
    if t == T_NVFP4:                    # s * k, a scale s for 16 weights: half of an unsigned E4M3
        x = b[:, :, :4] & np.uint8(127)
        s_ = np.where(x > 7, ((x.astype(np.uint32) << np.uint32(20)) + np.uint32(0x3B800000)).view(np.float32), x * np.float32(2.0 ** -10))
        s_ = np.where(x == 127, np.float32(0), s_).astype(np.float32)
        q = b[:, :, 4:].reshape(n, nsb, 4, 8)
        return (s_[..., None] * MX_VALUES[np.concatenate([q & 15, q >> 4], axis=3)].astype(np.float32)).astype(np.float32).reshape(n, -1)
    if t == T_Q4_1:                     # q * d + m, q four bits, as Q5_1
        qs = b[:, :, 4:20]
        q = np.concatenate([qs & 15, qs >> 4], axis=2).astype(np.float32)
        return (q * half(b[:, :, 0:2]) + half(b[:, :, 2:4])).astype(np.float32).reshape(n, nsb * 32)
    if t in (T_IQ4_NL, T_IQ4_XS):       # d * k[q]; (d * (scale - 32)) * k[q]
        d, at = half(b[:, :, 0:2]), 2 if t == T_IQ4_NL else 8
        qs = b[:, :, at:].reshape(n, nsb, -1, 16)       # 16 low nibbles, then the 16 high ones
        k = IQ4_VALUES[np.concatenate([qs & 15, qs >> 4], axis=3)]
        if t == T_IQ4_XS:
            hi = b[:, :, 2:4].copy().view("<u2").astype(np.int32)
            lo = b[:, :, 4:8].copy().view("<u4").astype(np.int64)
            s_ = np.arange(8)
            d = d * ((((lo >> (4 * s_)) & 15) | (((hi >> (2 * s_)) & 3) << 4)) - 32).astype(np.float32)
        return (d[..., None] * k).astype(np.float32).reshape(n, -1)
    if t == T_IQ3_S:                    # (d * (2 sc + 1)) * +-(2 k + 1), k from the format's table of rows of four
        rows = np.array([int(x, 16) for x in re.findall(r"0x([0-9a-f]{4})", open(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "shared", "iq3s_grid.inc")).read())], np.uint32)
        i = b[:, :, 2:66].astype(np.uint32) | np.unpackbits(b[:, :, 66:74], axis=2, bitorder="little").astype(np.uint32) << 8
        k = ((rows[i][..., None] >> (4 * np.arange(4, dtype=np.uint32))) & 15).reshape(n, nsb, 8, 32)
        neg = np.unpackbits(b[:, :, 74:106], axis=2, bitorder="little").reshape(n, nsb, 8, 32)
        sc = np.stack([b[:, :, 106:110] & 15, b[:, :, 106:110] >> 4], axis=3).reshape(n, nsb, 8)
        d = half(b[:, :, 0:2]) * (2 * sc.astype(np.float32) + 1)
        return (d[..., None] * np.where(neg, -1, 1) * (2 * k.astype(np.float32) + 1)).astype(np.float32).reshape(n, -1)
    if t in (T_IQ1_S, T_IQ1_M, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ3_XXS):
        d, s_, v = iq_rows(b, t)
        dl = d * (2 * s_.astype(np.float32) + 1) * np.float32(0.125)
        return (dl[..., None] * v.astype(np.float32)).astype(np.float32).reshape(n, -1)
    if t in (T_Q4_K, T_Q5_K):
        d, dmin = half(b[:, :, 0:2]), half(b[:, :, 2:4])
        sc, mn = k4_scales(b[:, :, 4:16])
        qs = b[:, :, 16 + (32 if t == T_Q5_K else 0):].reshape(n, nsb, 4, 32)
        q = np.stack([qs & 15, qs >> 4], axis=3).reshape(n, nsb, 8, 32).astype(np.uint32)
        if t == T_Q5_K:
            qh = b[:, :, 16:48].astype(np.uint32)
            q |= ((qh[:, :, None, :] >> np.arange(8, dtype=np.uint32)[:, None]) & 1) << 4
        return ((d * sc)[..., None] * q.astype(np.float32) - (dmin * mn)[..., None]).reshape(n, nsb * 256)
    if t == T_Q2_K:
        sc = b[:, :, 0:16]
        d, dmin = half(b[:, :, 80:82]), half(b[:, :, 82:84])
        qs = b[:, :, 16:80].reshape(n, nsb, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 1, 4, 1)
        q = (qs & 3).reshape(n, nsb, 16, 16).astype(np.float32)
        dl = d * (sc & 15).astype(np.float32)
        ml = dmin * (sc >> 4).astype(np.float32)
        return (dl[..., None] * q - ml[..., None]).reshape(n, nsb * 256)
    raise SystemExit("type %s has no float form here" % TYPE_NAMES.get(t, t))


def f32_q8_rows(w):
    """float32 [n, K] -> Q8_0 rows, the rule of export_weights.py: per 32 weights scale = fp16(max |w| / 127)
    (float32 division), q = clip(rint(w * (1 / scale)), -127, 127) with the rounded scale; scale 0: zeros."""
    n, K = w.shape
    x = w.reshape(n, K // 32, 32)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        s16 = (np.abs(x).max(axis=2) / np.float32(127)).astype(np.float32).astype("<f2")
        s = s16.astype(np.float32)
        inv = np.where(s > 0, np.float32(1) / s, np.float32(0)).astype(np.float32)
        q = np.clip(np.rint(x * inv[..., None]), -127, 127).astype(np.int8)
    return np.concatenate([q.reshape(n, K).view(np.uint8), s16.view(np.uint8).reshape(n, K // 16)], axis=1)


def q6k_rows(blk):
    return ints_q8_rows(*q6k_ints(blk))


def q3k_rows(blk):
    return ints_q8_rows(*q3k_ints(blk))


def ints_q8_rows(v, dbits):
    """w = d * v -> Q8_0 rows. Per 32 weights, m = max |v|: q8 = sign(v) * ((2 |v| 127 + m) // (2 m)),
    scale = fp16(float32(d) * float32(m) / float32(127)); m = 0: zeros."""
    n, K = v.shape
    vb = v.reshape(n, K // 32, 32)
    m = np.abs(vb).max(axis=2)
    mm = np.maximum(m, 1)[..., None]
    q8 = (np.sign(vb) * ((2 * np.abs(vb) * 127 + mm) // (2 * mm))).astype(np.int8)
    d = dbits.astype("<u2").view("<f2").astype(np.float32).repeat(8, axis=1)
    sc = (d * m.astype(np.float32) / np.float32(127)).astype("<f2")
    sc[m == 0] = 0
    return np.concatenate([q8.reshape(n, K).view(np.uint8), sc.view(np.uint8).reshape(n, K // 16)], axis=1)


ROWS = {T_Q8_0: q8_rows, T_Q4_K: q4k_rows, T_Q6_K: q6k_rows, T_Q3_K: q3k_rows, T_Q4_0: q4_0_rows, T_Q5_0: q5_0_rows, T_MXFP4: mxfp4_rows,
        T_Q1_0: q1_0_rows, T_Q2_0: q2_0_rows}


def rows_for(g, name, M, K, r0=0, r1=None, q4k_to_q8=False):
    """Engine rows [r0, r1) of matrix `name` (M rows of K weights) and its engine type (0 Q8_0, 2 Q4_K).
    q4k_to_q8: Q4_K becomes Q8_0 through float32 (where the loader does that: a Qwen3.5 file, q | k | v
    of a layer where v's type differs)."""
    dims, t, _ = g.tensors[name]
    if t not in BLOCK or dims != [K, M] or K % BLOCK[t][1]:
        raise SystemExit("%s: type %s dims %r, want a matrix [%d, %d]" % (name, TYPE_NAMES.get(t, t), dims, K, M))
    rs = SRC_ROW[t](K)
    r1 = M if r1 is None else r1
    off = g.data + g.tensors[name][2] + r0 * rs
    blk = np.asarray(g.m[off:off + (r1 - r0) * rs]).reshape(r1 - r0, rs)
    if t in ROWS and not (t == T_Q4_K and q4k_to_q8):
        return ROWS[t](blk.reshape(r1 - r0, -1, BLOCK[t][0])), (2 if t == T_Q4_K else 0)
    return f32_q8_rows(float_rows(blk, t)), 0


def file_weights(g, name, M, K, r0=0, r1=None):
    """Rows [r0, r1) of matrix `name` as float32, the file's own values (before any requantization)."""
    dims, t, _ = g.tensors[name]
    rs = SRC_ROW[t](K)
    r1 = M if r1 is None else r1
    off = g.data + g.tensors[name][2] + r0 * rs
    blk = np.asarray(g.m[off:off + (r1 - r0) * rs]).reshape(r1 - r0, rs)
    if t == T_Q8_0:
        return dequant(q8_rows(blk.reshape(r1 - r0, -1, 34)), 0, K)
    if t == T_Q4_0:
        return dequant(q4_0_rows(blk.reshape(r1 - r0, -1, 18)), 0, K)
    if t == T_Q5_0:
        return dequant(q5_0_rows(blk.reshape(r1 - r0, -1, 22)), 0, K)
    if t in (T_Q1_0, T_Q2_0):
        return dequant(ROWS[t](blk.reshape(r1 - r0, -1, 18)), 0, K)
    if t in (T_Q6_K, T_Q3_K):
        v, d = (q6k_ints if t == T_Q6_K else q3k_ints)(blk.reshape(r1 - r0, -1, BLOCK[t][0]))
        return d.astype("<u2").view("<f2").astype(np.float32).repeat(256, axis=1) * v.astype(np.float32)
    return float_rows(blk, t)


def dequant(rows, wtype, K):
    """Engine rows -> float32 [n, K]: the weights the engine computes with."""
    n = rows.shape[0]
    if wtype == 0:
        q = rows[:, :K].view(np.int8).astype(np.float32).reshape(n, K // 32, 32)
        return (q * rows[:, K:].copy().view("<f2").astype(np.float32)[..., None]).reshape(n, K)
    nsb = K // 256
    packed = rows[:, :K // 2].reshape(n, K // 64, 32)
    q = np.stack([packed & 15, packed >> 4], axis=2).reshape(n, nsb, 8, 32).astype(np.float32)
    h = rows[:, K // 2:].reshape(n, nsb, 16)
    d = h[:, :, 0:2].copy().view("<f2").astype(np.float32)
    dm = h[:, :, 2:4].copy().view("<f2").astype(np.float32)
    b = h[:, :, 4:12].astype(np.uint32)
    hb = h[:, :, 12:16].copy().view("<u4").astype(np.uint32)
    sh = np.arange(8, dtype=np.uint32) * 2
    sc = (b & 15) | (((hb >> sh) & 3) << 4)
    mn = (b >> 4) | (((hb >> (sh + 16)) & 3) << 4)
    return (q * (d * sc)[..., None] - (dm * mn)[..., None]).reshape(n, K)


def f32_vec(g, name, n):
    dims, t, _ = g.tensors[name]
    if t != T_F32 or dims != [n]:
        raise SystemExit("%s: type %s dims %r, want F32 [%d]" % (name, TYPE_NAMES.get(t, t), dims, n))
    return g.raw(name, 4 * n).tobytes()


def whole(kv, *sizes):
    """The file's sizes are whole numbers above zero that a header can hold, and its vocabulary has a type for each token"""
    if not all(type(v) is int and 0 < v < 1 << 31 for v in sizes):
        raise SystemExit("a size in the metadata is zero, too large or no whole number: %r" % (sizes,))
    if len(kv["tokenizer.ggml.tokens"]) != len(kv["tokenizer.ggml.token_type"]):
        raise SystemExit("%d tokens and %d types of them" % (len(kv["tokenizer.ggml.tokens"]), len(kv["tokenizer.ggml.token_type"])))


def convert(g, out_path, widen=False):
    """widen: the rule of the x86 engine's loader (shared/gguf.asm). A projection group (q|k|v, o, gate|up,
    down) that is not Q4_K in every layer becomes Q8_0 in every layer, its Q4_K tensors through float32 as
    above, so every Qwen3 file of the types listed has an .asmbin form. Without it, such files are refused
    (the ARM64 engine runs them from the GGUF file). A Qwen3.5 file with Q4_K matrices is refused either way."""
    kv = g.kv
    if kv.get("general.architecture") == b"qwen35":
        return convert_q35(g, out_path, widen)
    if kv.get("general.architecture") != b"qwen3":
        raise SystemExit("not a qwen3 or qwen35 file")
    dim, hidden, n_layers = kv["qwen3.embedding_length"], kv["qwen3.feed_forward_length"], kv["qwen3.block_count"]
    n_heads, n_kv = kv["qwen3.attention.head_count"], kv["qwen3.attention.head_count_kv"]
    head_dim = kv["qwen3.attention.key_length"]
    vocab = len(kv["tokenizer.ggml.tokens"])
    untied = "output.weight" in g.tensors      # Qwen3-8B and larger: Q8_0 rows after the final norm
    if untied and g.tensors["output.weight"][1] == T_Q4_K:
        raise SystemExit("output.weight is Q4_K: not supported for the LM head")
    whole(kv, dim, hidden, n_layers, n_heads, n_kv, head_dim)
    mats = (("attn_q", n_heads * head_dim, dim), ("attn_k", n_kv * head_dim, dim), ("attn_v", n_kv * head_dim, dim),
            ("attn_output", dim, n_heads * head_dim), ("ffn_gate", hidden, dim), ("ffn_up", hidden, dim),
            ("ffn_down", dim, hidden))
    is_q4 = lambda l, name: g.tensors["blk.%d.%s.weight" % (l, name)][1] == T_Q4_K
    if widen:
        # the engine's rule: q with k and gate with up agree in each layer; then a group stays Q4_K
        # only where all its tensors are Q4_K in all layers
        for l in range(n_layers):
            if is_q4(l, "attn_q") != is_q4(l, "attn_k") or is_q4(l, "ffn_gate") != is_q4(l, "ffn_up"):
                raise SystemExit("attn_q / attn_k or ffn_gate / ffn_up differ in type in layer %d" % l)
        groups = ((0, 1, 2), (3,), (4, 5), (6,))
        lq = [sum(1 << j for j, grp in enumerate(groups) if all(is_q4(l, mats[i][0]) for i in grp))
              for l in range(n_layers)]
        q4_all = q4_any = 0
        if lq:
            q4_all = lq[0]
            for m in lq:
                q4_all &= m
                q4_any |= m
        pl = q4_any & ~q4_all
        q4 = []
        for j, grp in enumerate(groups):
            q4 += [bool(q4_all >> j & 1)] * len(grp)
        group_of = [j for j, grp in enumerate(groups) for _ in grp]
    else:
        pl, lq, group_of = 0, [], []
        # one engine type per projection for all layers, and per fused group, or there is no .asmbin
        q4 = []
        for name, _, _ in mats:
            ts = {is_q4(l, name) for l in range(n_layers)}
            if len(ts) != 1:
                raise SystemExit("%s is Q4_K in some layers only: this file has no .asmbin form" % name)
            q4.append(ts.pop())
        if len(set(q4[0:3])) != 1 or q4[4] != q4[5]:
            raise SystemExit("q / k / v or gate / up differ in type: this file has no .asmbin form")
    if g.tensors["token_embd.weight"][1] == T_Q4_K:
        raise SystemExit("token_embd.weight is Q4_K: not supported")
    q4_mask = sum(1 << i for i, b in enumerate(q4) if b)

    def matrix(f, name, M, K, q4k_to_q8=False):
        step = max(4, (1 << 24) // (K + K // 16) // 4 * 4)
        for r in range(0, M, step):
            f.write(rows_for(g, name, M, K, r, min(M, r + step), q4k_to_q8)[0].tobytes())

    with atomic_output(out_path) as f:
        def pad64():
            f.write(b"\0" * (-f.tell() % 64))
            return f.tell()
        f.write(b"\0" * 128)
        off_tok = pad64()
        f.write(tokenizer_blob(g, vocab))
        off_embed = pad64()
        matrix(f, "token_embd.weight", vocab, dim)
        off_layers = pad64()
        stride = 0
        for l in range(n_layers):
            start = pad64()
            b = "blk.%d." % l
            f.write(f32_vec(g, b + "attn_norm.weight", dim))
            f.write(f32_vec(g, b + "attn_q_norm.weight", head_dim))
            f.write(f32_vec(g, b + "attn_k_norm.weight", head_dim))
            f.write(f32_vec(g, b + "ffn_norm.weight", dim))
            rest = 0
            for i, (name, M, K) in enumerate(mats):
                pad64()
                if pl and pl >> group_of[i] & 1 and lq[l] >> group_of[i] & 1:
                    # the group's Q4_K rows one after another from the start of its Q8_0 slots
                    # (q|k|v and gate|up are one matmul), the rest of the slots after them
                    matrix(f, b + name + ".weight", M, K)
                    rest += M * (K // 2)
                else:
                    matrix(f, b + name + ".weight", M, K, not q4[i])
                if i in (2, 3, 5, 6):
                    f.write(b"\0" * rest)
                    rest = 0
            if pl:
                pad64()
                f.write(struct.pack("<I60s", lq[l] & pl, b"\0" * 60))
            stride = pad64() - start
        off_norm = pad64()
        f.write(f32_vec(g, "output_norm.weight", dim))
        size = pad64()
        off_lm = 0
        if untied:
            off_lm = size
            matrix(f, "output.weight", vocab, dim)
            size = pad64()
        f.seek(0)
        # tied (untied: no), QK-norm, fp16 scales, Q4 layers, Q4_K
        flags = (0 if untied else 1) | 2 | 4 | ((8 | 32) if q4_mask or pl else 0) | (128 if pl else 0)
        # 112..127: the Q4 mask at 112 (version 3); with an untied head its offset at 112 and the mask
        # at 120 (version 4)
        tail = (struct.pack("<QI4s", off_lm, q4_mask, b"\0" * 4) if untied
                else struct.pack("<I12s", q4_mask, b"\0" * 12))
        version = (4 if untied else 3) if q4_mask or pl else 2
        f.write(struct.pack("<4sIIIIIIIIIffIIIIQQQQQQ", MAGIC, version, dim, hidden, n_layers,
                            n_heads, n_kv, head_dim, vocab, min(MAX_SEQ_LEN, kv["qwen3.context_length"]),
                            kv["qwen3.attention.layer_norm_rms_epsilon"], kv["qwen3.rope.freq_base"],
                            151645, 151643, HT_MASK, flags, off_tok, off_embed, off_layers, stride, off_norm,
                            size) + tail)
    print("wrote %s (%d bytes)" % (out_path, size))


def specials(g):
    """Template ids of a Qwen3.5 file, in the order of the v3 header fields, then the sampling limit:
    the first token with each text; the limit is one past the last token that is not an UNUSED entry."""
    tokens, types = g.kv["tokenizer.ggml.tokens"], g.kv["tokenizer.ggml.token_type"]
    ids = []
    for text in SPECIAL_TEXTS:
        if text not in tokens:
            raise SystemExit("token %r is not in the vocabulary" % text)
        ids.append(tokens.index(text))
    return ids + [max(i for i, t in enumerate(types) if t != TOK_UNUSED) + 1]


def f32_matrix(g, name, M, K):
    """A small matrix the engine keeps in float32 (ssm_alpha, ssm_beta): the file's values, not requantized
    (F32 as it is, Q8_0 scale * value, Q6_K and Q3_K float32(d) * v, the others as float_rows)."""
    dims, t, _ = g.tensors[name]
    if t not in BLOCK or dims != [K, M] or K % BLOCK[t][1]:
        raise SystemExit("%s: type %s dims %r, want a matrix [%d, %d]" % (name, TYPE_NAMES.get(t, t), dims, K, M))
    return file_weights(g, name, M, K).astype("<f4").tobytes()


def template_flags(kv):
    """HDR_FLAG2_KEEP_THINK (32) and HDR_FLAG2_EFFORT (64) of a file whose chat template writes them
    (shared/model_rules.inc: the sets qwen35k and qwen35e)."""
    h = 0xcbf29ce484222325
    for c in kv["tokenizer.chat_template"]:
        h = (h ^ c) * 0x100000001b3 & 0xffffffffffffffff
    rules = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared", "model_rules.inc")).read()
    for name, flags in (("qwen35k", 32), ("qwen35e", 32 | 64)):
        if "MR_TPL %s, 0x%016x," % (name, h) in rules:
            return flags
    return 0


def convert_q35(g, out_path, widen=False):  # (widen: nothing to widen, every matrix is Q8_0 or refused)
    """Qwen3.5 (general.architecture qwen35) -> .asmbin v3 with a layer table (scripts/ASMBIN_V3.md)."""
    kv = g.kv
    dim, hidden, n_layers = kv["qwen35.embedding_length"], kv["qwen35.feed_forward_length"], kv["qwen35.block_count"]
    n_layers -= kv.get("qwen35.nextn_predict_layers", 0)        # the MTP blocks: not run
    n_heads, n_kv = kv["qwen35.attention.head_count"], kv["qwen35.attention.head_count_kv"]
    head_dim = kv["qwen35.attention.key_length"]
    interval = kv["qwen35.full_attention_interval"]
    lin_h, lin_d = kv["qwen35.ssm.group_count"], kv["qwen35.ssm.state_size"]
    n_lk, conv_k, val = kv["qwen35.ssm.time_step_rank"], kv["qwen35.ssm.conv_kernel"], kv["qwen35.ssm.inner_size"]
    whole(kv, dim, hidden, n_layers, n_heads, n_kv, head_dim, lin_h, lin_d, conv_k, interval)
    if val != lin_h * lin_d or n_lk != lin_h:
        raise SystemExit("unsupported Gated DeltaNet shape")
    conv = 2 * n_lk * lin_d + val
    vocab = len(kv["tokenizer.ggml.tokens"])
    qd, kvd = n_heads * head_dim, n_kv * head_dim
    ids = specials(g)

    with atomic_output(out_path) as f:
        def pad64():
            f.write(b"\0" * (-f.tell() % 64))
            return f.tell()

        def vec(name, n):
            off = pad64()
            f.write(f32_vec(g, name, n))
            return off

        def q8(parts):
            """parts: (tensor, rows of the tensor, K, row ranges or None) written back to back as one matrix.
            Q8_0 rows: the engine runs Q4_K matrices of a Qwen3.5 GGUF file as Q4_K, which this format
            (version 3, Qwen3.5 layout) cannot hold; only a Q4_K embedding becomes Q8_0 there as here."""
            off = pad64()
            for name, M, K, ranges in parts:
                if g.tensors[name][1] == T_Q4_K and name != "token_embd.weight":
                    raise SystemExit("%s is Q4_K: a Qwen3.5 file with Q4_K matrices has no .asmbin form "
                                     "(the engine runs it from the GGUF file; scripts/gguf_ref.py checks it)" % name)
                step = max(4, (1 << 24) // (K + K // 16) // 4 * 4)
                for a, b in (ranges or [(0, M)]):
                    for r in range(a, b, step):
                        f.write(rows_for(g, name, M, K, r, min(b, r + step), q4k_to_q8=True)[0].tobytes())
            return off

        f.write(b"\0" * 256)
        off_table = pad64()
        f.write(b"\0" * (136 * n_layers))
        off_tok = pad64()
        f.write(tokenizer_blob(g, vocab))
        off_embed = q8([("token_embd.weight", vocab, dim, None)])
        off_layers = pad64()
        descs, mask = [], 0
        for l in range(n_layers):
            lin = (l + 1) % interval != 0
            b = "blk.%d." % l
            s = [0] * 16
            s[0] = vec(b + "attn_norm.weight", dim)
            if not lin:
                s[6] = vec(b + "attn_q_norm.weight", head_dim)
                s[7] = vec(b + "attn_k_norm.weight", head_dim)
            else:
                mask |= 1 << l
                dims, t, _ = g.tensors[b + "ssm_conv1d.weight"]
                if t != T_F32 or dims != [conv_k, conv]:
                    raise SystemExit("%sssm_conv1d.weight: type %s dims %r" % (b, TYPE_NAMES.get(t, t), dims))
                s[6] = pad64()                  # the file has [channel][tap]; the engine reads [tap][channel]
                cw = np.frombuffer(g.raw(b + "ssm_conv1d.weight", 4 * conv * conv_k).tobytes(), dtype="<f4")
                f.write(np.ascontiguousarray(cw.reshape(conv, conv_k).T).tobytes())
                s[7] = vec(b + "ssm_a", lin_h)
                s[8] = vec(b + "ssm_dt.bias", lin_h)
                s[9] = vec(b + "ssm_norm.weight", lin_d)
                s[10] = pad64()
                f.write(f32_matrix(g, b + "ssm_beta.weight", lin_h, dim))
                s[11] = pad64()
                f.write(f32_matrix(g, b + "ssm_alpha.weight", lin_h, dim))
            s[1] = vec(b + "post_attention_norm.weight", dim)
            if not lin:
                # attn_q has, per head, head_dim rows of q then head_dim rows of the output gate
                q_rows = [(h * 2 * head_dim, h * 2 * head_dim + head_dim) for h in range(n_heads)]
                g_rows = [(h * 2 * head_dim + head_dim, (h + 1) * 2 * head_dim) for h in range(n_heads)]
                s[2] = q8([(b + "attn_q.weight", 2 * qd, dim, q_rows), (b + "attn_k.weight", kvd, dim, None),
                           (b + "attn_v.weight", kvd, dim, None), (b + "attn_q.weight", 2 * qd, dim, g_rows)])
                s[3] = q8([(b + "attn_output.weight", dim, qd, None)])
            else:
                s[2] = q8([(b + "attn_qkv.weight", conv, dim, None), (b + "attn_gate.weight", val, dim, None)])
                s[3] = q8([(b + "ssm_out.weight", dim, val, None)])
            s[4] = q8([(b + "ffn_gate.weight", hidden, dim, None), (b + "ffn_up.weight", hidden, dim, None)])
            s[5] = q8([(b + "ffn_down.weight", dim, hidden, None)])
            pad64()
            descs.append(struct.pack("<II16Q", 1 if lin else 0, 0, *s))
        off_norm = vec("output_norm.weight", dim)
        untied = "output.weight" in g.tensors
        off_lm = q8([("output.weight", vocab, dim, None)]) if untied else 0
        size = pad64()
        f.seek(off_table)
        f.write(b"".join(descs))
        f.seek(0)
        hdr = struct.pack("<4sIIIIIIIIIffIIIIQQQQQQ16s", MAGIC, 3, dim, hidden, n_layers, n_heads, n_kv, head_dim,
                          vocab, min(MAX_SEQ_LEN, kv["qwen35.context_length"]),
                          kv["qwen35.attention.layer_norm_rms_epsilon"], kv["qwen35.rope.freq_base"],
                          ids[2], ids[0], HT_MASK, (0 if untied else 1) | 2 | 4, off_tok, off_embed, off_layers, 0, off_norm, size,
                          struct.pack("<QQ", off_lm, 0))
        hdr += struct.pack("<QQIIIIIIII", off_table, mask, n_lk, lin_h, lin_d, lin_d, conv_k,
                           kv["qwen35.rope.dimension_count"], 1 | 2 | template_flags(kv), 0)   # output gate, norms hold 1 + w
        hdr += struct.pack("<10I", *ids)
        f.write(hdr + b"\0" * (256 - len(hdr)))
    print("wrote %s (%d bytes)" % (out_path, size))


def info(g):
    print("GGUF version %d, %d metadata keys, %d tensors, data at %d" % (g.version, len(g.kv), len(g.tensors), g.data))
    for k, v in g.kv.items():
        if isinstance(v, list):
            v = "[%d items]" % len(v)
        elif isinstance(v, bytes):
            v = repr(v[:60].decode(errors="replace")) + ("... (%d bytes)" % len(v) if len(v) > 60 else "")
        print("  %-45s %s" % (k, v))
    count = {}
    for name, (dims, t, _) in g.tensors.items():
        count[TYPE_NAMES.get(t, t)] = count.get(TYPE_NAMES.get(t, t), 0) + 1
    print("tensor types:", count)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--widen"]
    if len(args) != 2:
        raise SystemExit(__doc__)
    try:
        gg = GGUF(args[0])
        info(gg) if args[1] == "--info" else convert(gg, args[1], widen="--widen" in sys.argv[1:])
    except (LookupError, TypeError, ValueError, AttributeError, ArithmeticError, struct.error, MemoryError) as e:
        raise SystemExit("%s: not a model that can be converted: %s: %s" % (args[0], type(e).__name__, str(e)[:300]))      # (somebody else made the file)
