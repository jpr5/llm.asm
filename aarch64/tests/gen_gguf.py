#!/usr/bin/env python3
"""gen_gguf.py -- small Qwen3-shaped GGUF files for the loader tests.

  gen_gguf.py --out DIR [--seed N]
  gen_gguf.py --out DIR --tokenizer-from REAL.gguf [--name FILE]
                                                      the small model with a real file's vocabulary
                                                      (Qwen3.5-shaped if that file is a Qwen3.5 one;
                                                      SmolLM2- or Granite-shaped, with its template and
                                                      scales, for a smollm / refact file)

Writes DIR/synth-g1.gguf (random Q8_0 matrices and F32 norm vectors, dim 64,
2 layers; a made-up byte-level BPE vocabulary of 151936 entries with the Qwen
special tokens at their ids; the stock Qwen3 chat template from
qwen3_chat_template.jinja next to this script) and files derived from it
that the engine must refuse, each with the line it must print:

  bad-version.gguf      container version 2 (the line of any file that is no model)
  bad-arch.gguf         general.architecture "gemma" (no engine reads it)
  bad-template.gguf     another chat template
  bad-nokey.gguf        no qwen3.block_count
  bad-keytype.gguf      qwen3.embedding_length as a string
  bad-q4k.gguf          blk.1.ffn_up.weight declared Q4_K (rows of 64 weights: no whole super-blocks)
  bad-mixed.gguf        dim 256, attn_q Q4_K and attn_k Q6_K in layer 1
  bad-embq4.gguf        dim 256, the embedding Q4_K
  bad-missing.gguf      no blk.0.attn_v.weight
  bad-shape.gguf        blk.1.attn_q.weight with other dimensions
  bad-untied-q4k.gguf   an output.weight tensor of type Q4_K (dim 256)
  bad-outside.gguf      a tensor offset past the end of the file
  bad-cut-meta.gguf     the file ends inside the metadata
  bad-cut-data.gguf     the file ends inside the tensor data
  bad-merge.gguf        a merge of a token that does not exist
  bad-specials.gguf     "user" is not token 872

and three files of dim 256 with other tensor types: synth-g2-q4k.gguf (every
projection Q4_K), synth-g3-q6k.gguf (every matrix Q6_K), synth-g4-mix.gguf
(types changing from layer to layer, as in a Q4_K_M file).

Further files of dim 256 hold the types the loader turns into Q8_0 at load
(Q5_K, Q3_K, Q2_K, F32, F16, BF16, alone and mixed, shaped as Q5_K_M and
Q4_K_S files), and Qwen3.5-shaped files (synth-q*.gguf, bad35-*.gguf, with
qwen35_chat_template.jinja); the comments in main() list them.

synth-p1.gguf and synth-p35.gguf are synth-g1 and synth-q1 with a vocabulary
made for the pre-tokenizer test (PIECE_TEXTS below). synth-ta.gguf and
synth-tb.gguf are synth-g1 with the chat templates of Unsloth's Qwen3 GGUF
files (qwen3_chat_template_unsloth_a.jinja: Qwen3-1.7B; _b: Qwen3-0.6B),
synth-tc.gguf with the one of ggml-org's Qwen3-0.6B-GGUF files
(qwen3_chat_template_hf.jinja).

synth-sm1.gguf (llama, SmolLM2's pre-tokenizer and template) and
synth-gr1.gguf (granite, its scales, a vocabulary of 4099) are the small
models of the other families ("arch": arch_test.py --synth), with the
bad-sm-* and bad-gr-* files the ARM64 engine must refuse ("bad_arch":
pre-tokenizer, architecture, missing or mistyped scale, a zero scale, a llama
key in a granite file, RoPE scaling, Granite's template with a newline after
<|end_of_text|>; the x86 engine reads neither family).

Untied LM heads (output.weight, as Qwen3-8B and larger have): synth-u1-untied.gguf
(synth-g1 with a random Q8_0 head), synth-u2-same.gguf (the head is the embedding's
bytes: "untied_same", the output of synth-g1), synth-u3-q6k.gguf (dim 256, the types
of a Q4_K_M file, a Q6_K head). u1 and synth-w2 are in "conv" (their .asmbin carries
the head at header offset 112), u3 in "mixed"; the three are in "untied" too, for a
numpy forward pass that reads output.weight itself.
Matrix rows longer than 16384 values: synth-w1-wide.gguf (hidden 18944 as
Qwen2.5-7B, n_heads * head_dim 17408; ffn_down Q4_K, attn_output Q6_K) and
synth-w2-wide-untied.gguf (hidden 25600 as Qwen3-32B, ffn_down Q6_K, an untied
head). synth-q8-head.gguf, -q9-27b, -q10-9b: Qwen3.5 files with output.weight and an MTP block.

DIR/gguf.json lists them. The container is written by this script (python3 +
numpy), in the layout of GGUF version 3: header, key / value table, tensor
table, padding to 32 bytes, tensor data.
"""
import argparse
import json
import os
import re
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "..", "..", "shared", "gguf_what.inc")) as _f:
    WHAT = {int(n): t for n, t in re.findall(r'^WH_SAY (\d+), "([^"]+)"', _f.read(), re.M)}
VOCAB = 151936
T_F32, T_F16, T_Q4_0, T_Q8_0, T_Q2_K, T_Q3_K, T_Q4_K, T_Q5_K, T_Q6_K, T_BF16 = 0, 1, 2, 8, 10, 11, 12, 13, 14, 30
T_IQ3_S, T_Q4_1, T_MXFP4, T_NVFP4, T_Q1_0, T_Q2_0 = 21, 3, 39, 40, 41, 42
T_IQ2_XXS, T_IQ2_XS, T_IQ3_XXS, T_IQ1_S, T_IQ2_S, T_IQ1_M = 16, 17, 18, 19, 22, 29
T_IQ4_NL, T_IQ4_XS = 20, 23
U32, I32, F32, BOOL, STR, ARR = 4, 5, 6, 7, 8, 9
SPECIALS = {151643: b"<|endoftext|>", 151644: b"<|im_start|>", 151645: b"<|im_end|>"}
USER_DEF = {151667: b"<think>", 151668: b"</think>"}
# Qwen3.5: 248320 entries, the template tokens where Qwen3.5-2B has them, UNUSED entries from 248077 on
VOCAB35 = 248320
SPECIALS35 = {248044: b"<|endoftext|>", 248045: b"<|im_start|>", 248046: b"<|im_end|>", 248076: b"<|audio_pad|>"}
USER_DEF35 = {248068: b"<think>", 248069: b"</think>"}


def b2u():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c).encode() for b, c in zip(bs, cs)}


# Short texts for the pre-tokenizer test (pretok_test.py). The vocabulary of synth-p1.gguf and
# synth-p35.gguf has every substring of each as a token and every way of joining two neighbouring
# substrings as a merge, so whatever piece the pre-tokenizer cuts comes out as one token: the ids show
# the cuts themselves, where a real vocabulary shows only the cuts some merge would have crossed.
# Mostly combining marks (in no class for Qwen3, letters for Qwen3.5) after each kind of character.
PIECE_TEXTS = [
    "\u0301abc", " \u0301", "  \u0301", "\u0301\u0302", "\u0301 a", " \u0301a", "a \u0301b", "a\u0301b c",
    "1\u0301 2\u0308", "!\u0301?", ".\u0301a", "(\u0301a)", "-\u0301- \u0301", "\n\u0301x", "a\u0301\n\u0301\n",
    "\r\n\u0301 \u0301", "it'\u0301s", "it's\u0301", "'\u0301ll", "e\u0301 a\u0308e", "x\ufe0fy", "\u2603\ufe0f ok",
    "1\ufe0f\u20e3", "#\ufe0f\u20e3 ", "\u0915\u093f \u0967", "\u0928\u094d\u0926", "\u0e19\u0e49\u0e33", "\u0633\u0651\u064e ",
    "a\u200d\u0301", "\u00e9\u0301.", "it's", "a  b", "x\n\ny", "ab12", " !?a", "a.b,c", " \t x", "'ve'd",
]


def vocabulary(rng, q35=False, pieces=()):
    """tokens, types, merges: byte tokens at 1000 + b (newline at 198), words at fixed ids, merges from 2000.
    pieces: texts whose substrings all become tokens (ids from 10000 on) with all their merges."""
    enc = b2u()
    n, specials, user_def, user, assistant = (
        (VOCAB35, SPECIALS35, USER_DEF35, 846, 74455) if q35 else (VOCAB, SPECIALS, USER_DEF, 872, 77091))
    tokens = [b"[PAD%d]" % i for i in range(n)]
    types = [5] * n
    raw = {}

    def put(i, text, t=1):
        tokens[i] = b"".join(enc[b] for b in text) if t == 1 else text
        types[i] = t
        raw[i] = text
    for b in range(256):
        put(198 if b == 10 else 1000 + b, bytes([b]))
    for i, text in specials.items():
        put(i, text, 3)
    for i, text in user_def.items():
        put(i, text, 4)
    put(user, b"user")
    put(assistant, b"assistant")
    merges = []
    seen = {tokens[i] for i in raw}
    pool = [198 if b == 10 else 1000 + b for b in b" etaoinshrdlucmfwypvbgk,.\n"]

    def merge(a, b, new):
        text = raw[a] + raw[b]
        put(new, text)
        merges.append(tokens[a] + b" " + tokens[b])
        seen.add(tokens[new])
    merge(198, 198, 271)                # "\n\n"
    nxt = 2000
    while len(merges) < 3000:
        a, b = (pool[int(i)] for i in rng.integers(0, len(pool), 2))
        if b"".join(enc[c] for c in raw[a] + raw[b]) in seen or len(raw[a] + raw[b]) > 12:
            continue
        merge(a, b, nxt)
        pool.append(nxt)
        nxt += 1
    ids = {text: i for i, text in raw.items()}
    nxt = 10000
    for text in (t.encode() for t in pieces):
        for size in range(2, len(text) + 1):
            for at in range(len(text) - size + 1):
                sub = text[at:at + size]
                if sub not in ids:
                    ids[sub] = nxt
                    put(nxt, sub)
                    nxt += 1
                for cut in range(1, size):
                    m = tokens[ids[sub[:cut]]] + b" " + tokens[ids[sub[cut:]]]
                    if m not in seen:
                        seen.add(m)
                        merges.append(m)
    return tokens, types, merges


def q8_tensor(rng, M, K):
    q = rng.integers(-127, 128, (M, K // 32, 32), dtype=np.int8)
    d = (rng.uniform(0.5, 1.5, (M, K // 32, 1)) / (127 * np.sqrt(K))).astype(np.float16)
    return np.concatenate([d.view(np.uint8).reshape(M, K // 32, 2), q.view(np.uint8)], axis=2).tobytes()


def q4_0_tensor(rng, M, K):
    """Random Q4_0 blocks: w = d * (c - 8), c four bits (low nibbles first)."""
    n = K // 32
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (8 * np.sqrt(K))).astype(np.float16)
    body = rng.integers(0, 256, (M, n, 16), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(M, n, 2), body], axis=2).tobytes()


def q4k_tensor(rng, M, K):
    """Random Q4_K super-blocks: w = d * sc * q - dmin * m with sc, m up to 63 and q up to 15."""
    n = K // 256
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (63 * 8 * np.sqrt(K))).astype(np.float16)
    dmin = (d.astype(np.float32) * rng.uniform(4, 8, (M, n, 1))).astype(np.float16)
    rest = rng.integers(0, 256, (M, n, 140), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(M, n, 2), dmin.view(np.uint8).reshape(M, n, 2), rest],
                          axis=2).tobytes()


def q6k_tensor(rng, M, K):
    """Random Q6_K super-blocks: w = d * scale * (q - 32), scale an int8."""
    n = K // 256
    body = rng.integers(0, 256, (M, n, 208), dtype=np.uint8)
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (100 * 32 * np.sqrt(K))).astype(np.float16)
    return np.concatenate([body, d.view(np.uint8).reshape(M, n, 2)], axis=2).tobytes()


def q5k_tensor(rng, M, K):
    """Random Q5_K super-blocks: w = d * sc * q - dmin * m with sc, m up to 63 and q up to 31."""
    n = K // 256
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (63 * 16 * np.sqrt(K))).astype(np.float16)
    dmin = (d.astype(np.float32) * rng.uniform(8, 16, (M, n, 1))).astype(np.float16)
    rest = rng.integers(0, 256, (M, n, 172), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(M, n, 2), dmin.view(np.uint8).reshape(M, n, 2), rest],
                          axis=2).tobytes()


def q3k_tensor(rng, M, K):
    """Random Q3_K super-blocks: w = d * (scale - 32) * (q - 4 or q), scale 6 bits, q 2 bits."""
    n = K // 256
    body = rng.integers(0, 256, (M, n, 108), dtype=np.uint8)
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (16 * 2 * np.sqrt(K))).astype(np.float16)
    return np.concatenate([body, d.view(np.uint8).reshape(M, n, 2)], axis=2).tobytes()


def q2k_tensor(rng, M, K):
    """Random Q2_K super-blocks: w = d * sc * q - dmin * m with sc, m up to 15 and q up to 3."""
    n = K // 256
    body = rng.integers(0, 256, (M, n, 80), dtype=np.uint8)
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (15 * 2 * np.sqrt(K))).astype(np.float16)
    dmin = (d.astype(np.float32) * rng.uniform(1, 2, (M, n, 1))).astype(np.float16)
    return np.concatenate([body, d.view(np.uint8).reshape(M, n, 2), dmin.view(np.uint8).reshape(M, n, 2)],
                          axis=2).tobytes()


def iq3s_tensor(rng, M, K):
    """Random IQ3_S super-blocks: w = d * (2 sc + 1) * +-(2 k + 1), sc up to 15 and k up to 7."""
    n = K // 256
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (16 * 8 * np.sqrt(K))).astype(np.float16)
    return np.concatenate([d.view(np.uint8).reshape(M, n, 2), rng.integers(0, 256, (M, n, 108), dtype=np.uint8)],
                          axis=2).tobytes()


def q4_1_tensor(rng, M, K):
    """Random Q4_1 blocks: w = d * q + m, q four bits."""
    n = K // 32
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (8 * np.sqrt(K))).astype(np.float16)
    m = (d.astype(np.float32) * rng.uniform(-9, -6, (M, n, 1))).astype(np.float16)
    return np.concatenate([d.view(np.uint8).reshape(M, n, 2), m.view(np.uint8).reshape(M, n, 2),
                           rng.integers(0, 256, (M, n, 16), dtype=np.uint8)], axis=2).tobytes()


def few_bits_tensor(per):
    """Random Q1_0 (per 128) or Q2_0 (per 64) blocks: an fp16 d, 16 bytes of codes."""
    def make(rng, M, K):
        d = (rng.uniform(0.5, 1.5, (M, K // per, 1)) / np.sqrt(K)).astype(np.float16)
        return np.concatenate([d.view(np.uint8).reshape(M, K // per, 2), rng.integers(0, 256, (M, K // per, 16), dtype=np.uint8)], axis=2).tobytes()
    return make


def mxfp4_tensor(rng, M, K):
    """Random MXFP4 blocks: w = 2^(e - 128) * k, k up to 12."""
    e = 128 - 3 - int(np.log2(K) / 2)
    b = rng.integers(0, 256, (M, K // 32, 17), dtype=np.uint8)
    b[:, :, 0] = rng.integers(e - 1, e + 1, (M, K // 32))
    b[0, 0, 0] = 90                                 # no fp16 for this scale: weights of zero
    return b.tobytes()


def nvfp4_tensor(rng, M, K):
    """Random NVFP4 blocks: w = s * k for 16 weights each, s half of an unsigned E4M3."""
    e = 7 - 2 - int(np.log2(K) / 2)
    b = rng.integers(0, 256, (M, K // 64, 36), dtype=np.uint8)
    b[:, :, :4] = rng.integers(max(e, 0) * 8, max(e, 0) * 8 + 12, (M, K // 64, 4))
    return b.tobytes()


def iq4xs_tensor(rng, M, K):
    """Random IQ4_XS super-blocks: w = d * (l - 32) * table[q], l up to 63 and the table up to 127."""
    n = K // 256
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (16 * 64 * np.sqrt(K))).astype(np.float16)
    return np.concatenate([d.view(np.uint8).reshape(M, n, 2), rng.integers(0, 256, (M, n, 134), dtype=np.uint8)],
                          axis=2).tobytes()


def iq4nl_tensor(rng, M, K):
    """Random IQ4_NL blocks: w = d * table[q], the table up to 127."""
    n = K // 32
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (64 * np.sqrt(K))).astype(np.float16)
    return np.concatenate([d.view(np.uint8).reshape(M, n, 2), rng.integers(0, 256, (M, n, 16), dtype=np.uint8)],
                          axis=2).tobytes()


def float_tensor(dtype):
    """Normal weights of deviation 1 / sqrt(K), a few blocks of zeros and one very small block per tensor."""
    def make(rng, M, K):
        w = (rng.standard_normal((M, K)) / np.sqrt(K)).astype(np.float32)
        w[0, :32] = 0
        w[M - 1, K - 32:] *= np.float32(1e-9)       # its scale is below the smallest fp16
        if dtype == "bf16":                         # the high 16 bits of the float32
            return (w.view(np.uint32) >> 16).astype("<u2").tobytes()
        return w.astype(dtype).tobytes()
    return make


def iq_tensor(size, most):
    """Random blocks of an IQ type of `size` bytes, `most` its largest weight with d = 1."""
    def make(rng, M, K):
        n = K // 256
        d = (rng.uniform(0.5, 1.5, (M, n, 1)) * 4 / (most * np.sqrt(K))).astype(np.float16)
        b = rng.integers(0, 256, (M, n, size), dtype=np.uint8)
        if size == 56:                              # IQ1_M: four bits of d in each of the last halfwords
            x = b[:, :, 48:].copy().view("<u2") & 0xFFF | ((d.view("<u2") >> np.array([0, 4, 8, 12], np.uint16)) & 15) << 12
            b[:, :, 48:] = x.astype("<u2").view(np.uint8).reshape(M, n, 8)
        else:
            b[:, :, :2] = d.view(np.uint8).reshape(M, n, 2)
        return b.tobytes()
    return make


MAKE = {T_IQ4_NL: iq4nl_tensor, T_IQ4_XS: iq4xs_tensor, T_IQ1_S: iq_tensor(50, 17), T_IQ1_M: iq_tensor(56, 17), T_IQ2_XXS: iq_tensor(66, 167), T_IQ2_XS: iq_tensor(74, 167), T_IQ2_S: iq_tensor(82, 167),
        T_IQ3_XXS: iq_tensor(98, 480), T_IQ3_S: iq3s_tensor, T_Q4_1: q4_1_tensor, T_MXFP4: mxfp4_tensor, T_NVFP4: nvfp4_tensor, T_Q1_0: few_bits_tensor(128), T_Q2_0: few_bits_tensor(64), T_Q8_0: q8_tensor, T_Q4_0: q4_0_tensor, T_Q4_K: q4k_tensor, T_Q5_K: q5k_tensor, T_Q3_K: q3k_tensor, T_Q2_K: q2k_tensor,
        T_F32: float_tensor("<f4"), T_F16: float_tensor("<f2"), T_BF16: float_tensor("bf16")}


def s(b):
    return struct.pack("<Q", len(b)) + b


def kv(key, t, v):
    out = s(key.encode()) + struct.pack("<I", t)
    if t == STR:
        return out + s(v)
    if t == ARR:
        et, items = v
        out += struct.pack("<IQ", et, len(items))
        return out + (b"".join(s(x) for x in items) if et == STR else
                      np.asarray(items, dtype={BOOL: "?", F32: "<f4"}.get(et, "<i4")).tobytes())
    return out + struct.pack({U32: "<I", I32: "<i", F32: "<f", BOOL: "<?"}[t], v)


def build(rng, template, version=3, arch=b"qwen3", drop_key=None, key_as_string=None, retype=None,
          drop_tensor=None, reshape=None, extra_tensor=None, bad_offset=None, bad_merge=False, user_at=872,
          vocab=None, shape=(64, 96, 2, 2, 1, 32), mtypes=None, head=None, extra_keys=()):
    """extra_keys: (key, type, value) added after the others.
    mtypes: tensor name suffix (or whole name) -> GGUF type of that matrix; default Q8_0.
    head: an untied LM head (output.weight) after the other tensors: a GGUF type (random rows), or
    "copy" (the embedding's bytes and type). The other tensors are those of the file without it."""
    dim, hidden, layers, heads, kv_heads, head_dim = shape
    MAKE[T_Q6_K] = q6k_tensor
    tokens, types, merges = vocab or vocabulary(rng)
    if bad_merge:
        merges[5] = b"zz qq"
    if user_at != 872:
        tokens[user_at], types[user_at] = tokens[872], 1
        tokens[872], types[872] = b"[PAD872]", 5
    keys = [("general.architecture", STR, arch), ("general.type", STR, b"model"),
            ("general.name", STR, b"synthetic"), ("qwen3.block_count", U32, layers),
            ("qwen3.context_length", U32, 512), ("qwen3.embedding_length", U32, dim),
            ("qwen3.feed_forward_length", U32, hidden), ("qwen3.attention.head_count", U32, heads),
            ("qwen3.attention.head_count_kv", U32, kv_heads), ("qwen3.rope.freq_base", F32, 1000000.0),
            ("qwen3.attention.layer_norm_rms_epsilon", F32, 1e-6), ("qwen3.attention.key_length", U32, head_dim),
            ("qwen3.attention.value_length", U32, head_dim), ("tokenizer.ggml.model", STR, b"gpt2"),
            ("tokenizer.ggml.pre", STR, b"qwen2"), ("tokenizer.ggml.tokens", ARR, (STR, tokens)),
            ("tokenizer.ggml.token_type", ARR, (I32, types)), ("tokenizer.ggml.merges", ARR, (STR, merges)),
            ("tokenizer.ggml.eos_token_id", U32, 151645), ("tokenizer.ggml.padding_token_id", U32, 151643),
            ("tokenizer.ggml.bos_token_id", U32, 151643), ("tokenizer.ggml.add_bos_token", BOOL, False),
            ("tokenizer.chat_template", STR, template), ("general.quantization_version", U32, 2),
            ("general.file_type", U32, 7)]
    keys = [k for k in keys if k[0] != drop_key] + list(extra_keys)
    keys = [(k, STR, b"64") if k == key_as_string else (k, t, v) for k, t, v in keys]
    q, kvd = heads * head_dim, kv_heads * head_dim
    tens = [("output_norm.weight", T_F32, [dim]), ("token_embd.weight", T_Q8_0, [dim, VOCAB])]
    for l in range(layers):
        b = "blk.%d." % l
        tens += [(b + "attn_k.weight", T_Q8_0, [dim, kvd]), (b + "attn_k_norm.weight", T_F32, [head_dim]),
                 (b + "attn_norm.weight", T_F32, [dim]), (b + "attn_output.weight", T_Q8_0, [q, dim]),
                 (b + "attn_q.weight", T_Q8_0, [dim, q]), (b + "attn_q_norm.weight", T_F32, [head_dim]),
                 (b + "attn_v.weight", T_Q8_0, [dim, kvd]), (b + "ffn_down.weight", T_Q8_0, [hidden, dim]),
                 (b + "ffn_gate.weight", T_Q8_0, [dim, hidden]), (b + "ffn_norm.weight", T_F32, [dim]),
                 (b + "ffn_up.weight", T_Q8_0, [dim, hidden])]
    if extra_tensor:
        tens.append((extra_tensor, T_Q8_0, [dim, VOCAB]))
    if head is not None:
        tens.append(("output.weight", T_Q8_0 if head == "copy" else head, [dim, VOCAB]))
    tens = [t for t in tens if t[0] != drop_tensor]
    emb_data = None
    data = bytearray()
    infos = b""
    for name, t, dims in tens:
        data += b"\0" * (-len(data) % 32)
        off = len(data)
        if len(dims) == 1:
            data += rng.uniform(0.5, 1.5, dims[0]).astype(np.float32).tobytes()
        else:
            if name == "output.weight" and head == "copy":
                t, blob = emb_data
            else:
                for key, ty in (mtypes or {}).items():
                    if name == key or (not key.startswith("blk.") and name.endswith("." + key)):
                        t = ty
                blob = MAKE[t](rng, dims[1], dims[0])
            if name == "token_embd.weight":
                emb_data = (t, blob)
            data += blob
        if name == retype:
            t = T_Q4_K
        if name == reshape:
            dims = [dims[0], dims[1] - 32]          # (fewer rows: with more of them its data would lie over the next one's)
        if name == bad_offset:
            off = 1 << 40
        infos += s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
    head = b"GGUF" + struct.pack("<IQQ", version, len(tens), len(keys)) + b"".join(kv(*k) for k in keys) + infos
    return head + b"\0" * (-len(head) % 32) + bytes(data), len(head)


def build35(rng, template, drop_key=None, extra_key=None, drop_tensor=None, no_gate_rows=False, drop_token=None,
            interval=2, ab=T_Q8_0, shape=(64, 96, 4, 2, 1, 32), lin_heads=2, rot=16, vocab=None, mtypes=None,
            head=None, mtp=0, key_heads=None, near=None):
    """A Qwen3.5-shaped file: layer l is full attention with an output gate when l + 1 is a multiple of
    `interval`, else Gated DeltaNet (lin_heads value heads of 128 on key_heads key heads, as many by
    default). ab: type of ssm_alpha / ssm_beta; mtypes as in build(). head: an untied output.weight of that
    type; mtp: that many MTP blocks after the layers (nextn_predict_layers).  near: what the layers add to a token's embedding is
    made so small, and the MTP block goes by the token alone, so that it often guesses what the model says next, and not always."""
    dim, hidden, layers, heads, kv_heads, head_dim = shape
    MAKE[T_Q6_K] = q6k_tensor
    tokens, types, merges = vocab or vocabulary(rng, q35=True)
    if len(tokens) != VOCAB35:
        raise SystemExit("a Qwen3.5 test file needs a vocabulary of %d entries" % VOCAB35)
    if drop_token:
        i = tokens.index(drop_token)
        tokens[i], types[i] = b"[PAD%d]" % i, 5
    key_heads = key_heads or lin_heads
    val, conv = lin_heads * 128, (2 * key_heads + lin_heads) * 128
    keys = [("general.architecture", STR, b"qwen35"), ("general.type", STR, b"model"),
            ("general.name", STR, b"synthetic"), ("qwen35.block_count", U32, layers + mtp),
            ("qwen35.context_length", U32, 512), ("qwen35.embedding_length", U32, dim),
            ("qwen35.feed_forward_length", U32, hidden), ("qwen35.attention.head_count", U32, heads),
            ("qwen35.attention.head_count_kv", U32, kv_heads), ("qwen35.rope.freq_base", F32, 10000000.0),
            ("qwen35.attention.layer_norm_rms_epsilon", F32, 1e-6), ("qwen35.attention.key_length", U32, head_dim),
            ("qwen35.attention.value_length", U32, head_dim), ("qwen35.ssm.conv_kernel", U32, 4),
            ("qwen35.ssm.state_size", U32, 128), ("qwen35.ssm.group_count", U32, key_heads),
            ("qwen35.ssm.time_step_rank", U32, lin_heads), ("qwen35.ssm.inner_size", U32, val),
            ("qwen35.full_attention_interval", U32, interval), ("qwen35.rope.dimension_count", U32, rot),
            ("tokenizer.ggml.model", STR, b"gpt2"), ("tokenizer.ggml.pre", STR, b"qwen35"),
            ("tokenizer.ggml.tokens", ARR, (STR, tokens)), ("tokenizer.ggml.token_type", ARR, (I32, types)),
            ("tokenizer.ggml.merges", ARR, (STR, merges)), ("tokenizer.ggml.eos_token_id", U32, 248046),
            ("tokenizer.ggml.padding_token_id", U32, 248055), ("tokenizer.chat_template", STR, template),
            ("general.quantization_version", U32, 2), ("general.file_type", U32, 7)]
    if mtp:
        keys.append(("qwen35.nextn_predict_layers", U32, mtp))
    keys = [k for k in keys if k[0] != drop_key]
    if extra_key:
        keys.append(extra_key)
    q, kvd = heads * head_dim, kv_heads * head_dim
    tens = [("output_norm.weight", T_F32, [dim]), ("token_embd.weight", T_Q8_0, [dim, VOCAB35])]
    if head is not None:
        tens.append(("output.weight", head, [dim, VOCAB35]))
    for l in range(layers + mtp):
        b = "blk.%d." % l
        full = (l + 1) % max(interval, 1) == 0 or l >= layers
        if full:
            tens += [(b + "attn_k.weight", T_Q8_0, [dim, kvd]), (b + "attn_k_norm.weight", T_F32, [head_dim]),
                     (b + "attn_norm.weight", T_F32, [dim]), (b + "attn_output.weight", T_Q8_0, [q, dim]),
                     (b + "attn_q.weight", T_Q8_0, [dim, q if no_gate_rows else 2 * q]),
                     (b + "attn_q_norm.weight", T_F32, [head_dim]), (b + "attn_v.weight", T_Q8_0, [dim, kvd])]
        else:
            tens += [(b + "attn_gate.weight", T_Q8_0, [dim, val]), (b + "attn_norm.weight", T_F32, [dim]),
                     (b + "attn_qkv.weight", T_Q8_0, [dim, conv])]
        tens += [(b + "ffn_down.weight", T_Q8_0, [hidden, dim]), (b + "ffn_gate.weight", T_Q8_0, [dim, hidden]),
                 (b + "ffn_up.weight", T_Q8_0, [dim, hidden]), (b + "post_attention_norm.weight", T_F32, [dim])]
        if l >= layers:
            tens += [(b + "nextn.eh_proj.weight", T_Q8_0, [2 * dim, dim]), (b + "nextn.enorm.weight", T_F32, [dim]),
                     (b + "nextn.hnorm.weight", T_F32, [dim]), (b + "nextn.shared_head_norm.weight", T_F32, [dim])]
        if not full:
            tens += [(b + "ssm_a", T_F32, [lin_heads]), (b + "ssm_alpha.weight", ab, [dim, lin_heads]),
                     (b + "ssm_beta.weight", ab, [dim, lin_heads]), (b + "ssm_conv1d.weight", T_F32, [4, conv]),
                     (b + "ssm_dt.bias", T_F32, [lin_heads]), (b + "ssm_norm.weight", T_F32, [128]),
                     (b + "ssm_out.weight", T_Q8_0, [val, dim])]
    tens = [t for t in tens if t[0] != drop_tensor]
    data, onorm = bytearray(), None
    infos = b""
    for name, t, dims in tens:
        data += b"\0" * (-len(data) % 32)
        off = len(data)
        n = int(np.prod(dims))
        if name.endswith("ssm_a"):                  # -exp(A_log)
            data += (-rng.uniform(0.01, 0.8, n)).astype(np.float32).tobytes()
        elif name.endswith("ssm_dt.bias"):
            data += rng.uniform(-4, 4, n).astype(np.float32).tobytes()
        elif name.endswith("ssm_conv1d.weight"):
            data += rng.uniform(-0.6, 0.6, n).astype(np.float32).tobytes()
        elif near and "nextn." in name:
            if "eh_proj" in name:                   # the token's half as it is, nothing of the other
                rows = np.zeros((dims[1], dims[0] // 32, 34), np.uint8)
                rows[:, :, :2] = np.frombuffer(np.float16(1 / 127).tobytes(), np.uint8)
                rows[np.arange(dims[1]), np.arange(dims[1]) // 32, 2 + np.arange(dims[1]) % 32] = 127
                data += rows.tobytes()
            else:
                data += (onorm if "head_norm" in name else np.ones(n)).astype(np.float32).tobytes()
        elif len(dims) == 1:
            v = rng.uniform(0.5, 1.5, n).astype(np.float32)
            onorm = v if name == "output_norm.weight" else onorm
            data += v.tobytes()
        elif near and name.endswith(("attn_output.weight", "ffn_down.weight", "ssm_out.weight")):
            t = next((ty for key, ty in (mtypes or {}).items() if name.endswith("." + key)), T_Q8_0)
            size, at, end = {T_Q8_0: (34, 0, 2), T_Q4_K: (144, 0, 4), T_Q6_K: (210, 208, 210)}[t]    # a block's bytes, where its scales are
            rows = np.frombuffer(MAKE[t](rng, dims[1], dims[0]), np.uint8).reshape(-1, size).copy()
            rows[:, at:end] = (rows[:, at:end].copy().view(np.float16) * np.float16(near)).view(np.uint8)
            data += rows.tobytes()
        else:
            for key, ty in (mtypes or {}).items():
                if name == key or (not key.startswith("blk.") and name.endswith("." + key)):
                    t = ty
            data += MAKE[t](rng, dims[1], dims[0])
        infos += s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(keys)) + b"".join(kv(*k) for k in keys) + infos
    return head + b"\0" * (-len(head) % 32) + bytes(data)


# SmolLM2 (llama) and Granite (granite) shapes: the special tokens where the real files have them
ARCH_SPECIALS = {"llama": {0: b"<|endoftext|>", 1: b"<|im_start|>", 2: b"<|im_end|>"},
                 "granite": {0: b"<|end_of_text|>", -3: b"<|start_of_role|>", -2: b"<|end_of_role|>",
                             -1: b"<|tool_call|>"}}
ARCH_TEMPLATES = {"llama": "smollm2_chat_template.jinja", "granite": "granite31_chat_template.jinja"}
# Not Granite 3.1's scales (12, 0.22, 0.015625, 8): with these the small random model's attention and
# MLP outputs weigh as much as the embedding and its scores are not flat, so that the logits show the
# attention scale and the RMSNorm epsilon the engine used (gen_gguf.py's own check: arch_test.py --synth)
GRANITE_SCALES = {"embedding_scale": 2.0, "residual_scale": 0.5, "attention.scale": 3.0, "logit_scale": 6.0}


# Short texts that GPT-2's expression after the digit split (smollm, refact) cuts otherwise than
# Qwen's: in the vocabulary of synth-sm1 / synth-gr1 every substring of each is a token (as PIECE_TEXTS)
GPT2_PIECES = ["it'S ok", "they'LL", "a  1", "x  y", " !!x", "'Re 12", "b\t\tc", "q 7z"]


def arch_vocabulary(rng, arch, n, pieces=GPT2_PIECES):
    """n tokens, every one NORMAL but the family's special tokens: the 256 byte tokens, every substring
    of the pieces with every merge that makes it, then merges of a few frequent characters (up to 12
    bytes) until the vocabulary is full."""
    enc = b2u()
    special = {(i % n): t for i, t in ARCH_SPECIALS[arch].items()}
    tokens, types, merges, raw = [None] * n, [1] * n, [], {}
    for i, t in special.items():
        tokens[i], types[i] = t, 3
    free = (i for i in range(n) if i not in special)

    def put(text):
        i = next(free)
        tokens[i] = b"".join(enc[b] for b in text)
        raw[i] = text
        return i
    pool = [put(bytes([b])) for b in range(256)]
    ids = {raw[i]: i for i in pool}
    mseen = set()
    for text in (t.encode() for t in pieces):
        for size in range(2, len(text) + 1):
            for at in range(len(text) - size + 1):
                sub = text[at:at + size]
                if sub not in ids:
                    ids[sub] = put(sub)
                for cut in range(1, size):
                    m = tokens[ids[sub[:cut]]] + b" " + tokens[ids[sub[cut:]]]
                    if m not in mseen:
                        mseen.add(m)
                        merges.append(m)
    pool = [pool[b] for b in b" etaoinshrdlucmfwypvbgk,.\n\t0123'!?-LSRE"]
    seen = {tokens[i] for i in raw}
    while len(raw) < n - len(special):
        a, b = (pool[int(i)] for i in rng.integers(0, len(pool), 2))
        text = raw[a] + raw[b]
        if b"".join(enc[c] for c in text) in seen or len(text) > 12:
            continue
        merges.append(tokens[a] + b" " + tokens[b])
        i = put(text)
        seen.add(tokens[i])
        pool.append(i)
    return tokens, types, merges


# Llama 3.1's marks in a template of ours, whose words for functions aren't those that the rules for tools know
LLAMA31 = b"""{{- '<|start_header_id|>system<|end_header_id|>\\n\\nCutting Knowledge Date: December 2023\\n' }}
{{- '<|start_header_id|>user<|end_header_id|>\\n\\n' -}}
    {{- "Words of ours, " }}
    {{- 'and more.\\n' }}
{%- for t in tools %}{{- t }}{%- endfor %}"""


def build_llama31(rng):
    tokens, types, merges = arch_vocabulary(rng, "llama", 4096)
    names = [b"<|begin_of_text|>", b"<|end_of_text|>", b"<|start_header_id|>", b"<|end_header_id|>", b"<|eot_id|>"]
    return build_arch(rng, vocab=(list(tokens) + names, list(types) + [3] * len(names), merges), template=LLAMA31)


def build_arch(rng, arch=b"llama", vocab=None, n_vocab=None, template=None, pre=None, drop_key=None,
               extra_key=None, key_type=None, scales=None, shape=(64, 96, 2, 2, 2, 32), name=b"synthetic", eps=1e-5):
    """A SmolLM2-shaped (arch llama, pre smollm, ChatML) or Granite-shaped (granite, refact, its
    template, the four scales) file: no QK-Norm, tied embedding, random Q8_0 matrices. eps: the RMSNorm
    epsilon (gr1 has 0.2, of the order of the mean square of its residual stream, so that the logits
    show which epsilon the engine's norms used).
    key_type: (key, type, value) in place of that key."""
    dim, hidden, layers, heads, kv_heads, head_dim = shape
    fam = "granite" if arch.startswith(b"granite") else "llama"
    tokens, types, merges = vocab or arch_vocabulary(rng, fam, n_vocab or (4099 if fam == "granite" else 4096))
    if template is None:
        template = open(os.path.join(HERE, ARCH_TEMPLATES[fam]), "rb").read()
    a = arch.decode()
    keys = [("general.architecture", STR, arch), ("general.type", STR, b"model"), ("general.name", STR, name),
            (a + ".block_count", U32, layers), (a + ".context_length", U32, 512),
            (a + ".embedding_length", U32, dim), (a + ".feed_forward_length", U32, hidden),
            (a + ".attention.head_count", U32, heads), (a + ".attention.head_count_kv", U32, kv_heads),
            (a + ".rope.freq_base", F32, 130000.0 if fam == "llama" else 5000000.0),
            (a + ".attention.layer_norm_rms_epsilon", F32, eps), (a + ".vocab_size", U32, len(tokens)),
            (a + ".rope.dimension_count", U32, head_dim)]
    if fam == "granite":
        keys += [(a + "." + k, F32, v) for k, v in dict(GRANITE_SCALES, **(scales or {})).items()]
    specials = {t: i for i, t in enumerate(tokens) if types[i] == 3}
    eos = specials.get(b"<|im_end|>", specials.get(b"<|end_of_text|>", 0))
    keys += [("tokenizer.ggml.model", STR, b"gpt2"),
             ("tokenizer.ggml.pre", STR, pre or (b"smollm" if fam == "llama" else b"refact")),
             ("tokenizer.ggml.tokens", ARR, (STR, tokens)), ("tokenizer.ggml.token_type", ARR, (I32, types)),
             ("tokenizer.ggml.merges", ARR, (STR, merges)),
             ("tokenizer.ggml.bos_token_id", U32, specials.get(b"<|im_start|>", 0)),
             ("tokenizer.ggml.eos_token_id", U32, eos), ("tokenizer.ggml.padding_token_id", U32, eos),
             ("tokenizer.ggml.add_bos_token", BOOL, False), ("tokenizer.chat_template", STR, template),
             ("general.quantization_version", U32, 2), ("general.file_type", U32, 7)]
    keys = [k for k in keys if k[0] != drop_key]
    if key_type:
        keys = [key_type if k[0] == key_type[0] else k for k in keys]
    if extra_key:
        keys.append(extra_key)
    q, kvd = heads * head_dim, kv_heads * head_dim
    tens = [("output_norm.weight", T_F32, [dim]), ("token_embd.weight", T_Q8_0, [dim, len(tokens)])]
    for l in range(layers):
        b = "blk.%d." % l
        tens += [(b + "attn_k.weight", T_Q8_0, [dim, kvd]), (b + "attn_norm.weight", T_F32, [dim]),
                 (b + "attn_output.weight", T_Q8_0, [q, dim]), (b + "attn_q.weight", T_Q8_0, [dim, q]),
                 (b + "attn_v.weight", T_Q8_0, [dim, kvd]), (b + "ffn_down.weight", T_Q8_0, [hidden, dim]),
                 (b + "ffn_gate.weight", T_Q8_0, [dim, hidden]), (b + "ffn_norm.weight", T_F32, [dim]),
                 (b + "ffn_up.weight", T_Q8_0, [dim, hidden])]
    data = bytearray()
    infos = b""
    for tname, t, dims in tens:
        data += b"\0" * (-len(data) % 32)
        off = len(data)
        if len(dims) == 1:
            data += rng.uniform(0.5, 1.5, dims[0]).astype(np.float32).tobytes()
        else:
            data += q8_tensor(rng, dims[1], dims[0])
        infos += s(tname.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(keys)) + b"".join(kv(*k) for k in keys) + infos
    return head + b"\0" * (-len(head) % 32) + bytes(data)


# files that are no models, or not whole ones: build()'s arguments, and what every engine says of the file (shared/gguf_what.inc)
NOT_MODELS = {
    "bad-adapter": (dict(drop_key="general.type", extra_keys=[("general.type", STR, b"adapter")], drop_tensor="output_norm.weight"), WHAT[1]),
    "bad-mmproj": (dict(arch=b"clip"), WHAT[2]),
    "bad-imatrix": (dict(drop_key="general.type", extra_keys=[("general.type", STR, b"imatrix")], drop_tensor="output_norm.weight"), WHAT[3]),
    "bad-control": (dict(arch=b"controlvector"), WHAT[4]),
    "bad-draft": (dict(arch=b"dflash"), WHAT[5]),
    "bad-draft-layers": (dict(extra_keys=[("qwen3.nextn_predict_layers", U32, 2)], drop_tensor="output_norm.weight"), "gate:LAYERS"),
    "bad-part": (dict(extra_keys=[("split.tensors.count", I32, 1000)], drop_tensor="output_norm.weight"), WHAT[6]),
    "bad-arch": (dict(arch=b"gemma"), WHAT[7] + "gemma"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tokenizer-from", metavar="GGUF",
                    help="write only DIR/synth-realtok.gguf: the small model with this file's tokens and merges")
    ap.add_argument("--name", default="synth-realtok.gguf", help="the file --tokenizer-from writes")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    template = open(os.path.join(HERE, "qwen3_chat_template.jinja"), "rb").read()
    if a.tokenizer_from:
        import sys
        sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
        import gguf_to_asmbin
        k = gguf_to_asmbin.GGUF(a.tokenizer_from).kv
        vocab = (k["tokenizer.ggml.tokens"], k["tokenizer.ggml.token_type"], k["tokenizer.ggml.merges"])
        arch = k["general.architecture"]
        if arch in (b"llama", b"granite") and k.get("tokenizer.ggml.pre") in (b"smollm", b"refact"):
            # SmolLM2 / Granite: the real file's tokenizer, template, pre-tokenizer and scales
            gs = {n: k["granite." + n] for n in GRANITE_SCALES if "granite." + n in k}
            blob = build_arch(np.random.default_rng(a.seed), arch, vocab=vocab,
                              template=k["tokenizer.chat_template"], pre=k["tokenizer.ggml.pre"], scales=gs,
                              shape=(64, 96, 2, 2, 2 if arch == b"llama" else 1, 32),
                              name=b"small model with the tokenizer of " + k.get("general.name", b"?"))
        elif arch == b"qwen35":
            blob = build35(np.random.default_rng(a.seed),
                           open(os.path.join(HERE, "qwen35_chat_template.jinja"), "rb").read(), vocab=vocab)
        else:
            blob, _ = build(np.random.default_rng(a.seed), template, vocab=vocab)
        open(os.path.join(a.out, a.name), "wb").write(blob)
        print("wrote %s/%s (%d bytes)" % (a.out, a.name, len(blob)))
        return
    good, meta = build(np.random.default_rng(a.seed), template)
    T = "error: GGUF tensor "
    bad = {
        "bad-version": (dict(version=2), "gate:VERSION"),        # (gate:KIND: tests/gate/refusal.py)
        # what a file is that isn't a model, said in place of what is missing in it; a name that can't be shown
        "bad-arch-name": (dict(arch=b"gem\nma"), "error: not a Qwen3 or Qwen3.5 GGUF file (general.architecture is not qwen3 or qwen35)"),
        **NOT_MODELS,
        "bad-parts-all": (dict(extra_keys=[("split.tensors.count", I32, 5)], drop_tensor="output_norm.weight"), T + "output_norm.weight is missing"),
        "bad-template": (dict(template=template + b" "),
                         "error: the chat template in the GGUF file is not a known Qwen template: its form, if TIE has it, is --chat-form N (docs/USAGE.md)"),
        "bad-nokey": (dict(drop_key="qwen3.block_count"),
                      "error: GGUF metadata key qwen3.block_count is missing or has an unexpected type"),
        "bad-keytype": (dict(key_as_string="qwen3.embedding_length"), "gate:KEYTYPE"),
        "bad-q4k": (dict(retype="blk.1.ffn_up.weight"), "gate:BLOCKS"),
        "bad-missing": (dict(drop_tensor="blk.0.attn_v.weight"), T + "blk.0.attn_v.weight is missing"),
        "bad-shape": (dict(reshape="blk.1.attn_q.weight"),
                      T + "blk.1.attn_q.weight does not have the shape the model's dimensions give"),
        "bad-outside": (dict(bad_offset="blk.0.ffn_norm.weight"), "gate:OUTSIDE"),
        "bad-merge": (dict(bad_merge=True),
                      "error: GGUF tokenizer: a merge names a token that is not in the vocabulary"),
        "bad-specials": (dict(user_at=873),
                         "error: GGUF tokenizer: the Qwen special tokens are not at the ids the engine uses"),
    }
    files = {"good": ["synth-g1.gguf"], "mixed": [], "bad": {}}
    open(os.path.join(a.out, "synth-g1.gguf"), "wb").write(good)
    # Other tensor types, dim 256 (Q4_K and Q6_K rows are whole 256-weight super-blocks):
    #   g2  every projection Q4_K, embedding Q8_0          (an .asmbin v3 holds the same)
    #   g3  every matrix Q6_K, the embedding too            (requantized: an .asmbin v2)
    #   g4  the mix of a Q4_K_M file: embedding Q6_K; attn_v and ffn_down Q6_K in layer 0,
    #       Q4_K in layers 1 and 2; the rest Q4_K           (no .asmbin form: gguf_ref.py)
    #   g4-turns  the same with attn_v and ffn_down Q6_K in layer 2 too: Q6_K, Q4_K, Q6_K, as such a file has them
    big = (256, 512, 3, 2, 1, 128)
    proj = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight",
            "ffn_up.weight", "ffn_down.weight")
    for name, kind, types in (
            ("synth-g2-q4k.gguf", "good", {p: T_Q4_K for p in proj}),
            ("synth-g3-q6k.gguf", "good", dict({p: T_Q6_K for p in proj}, **{"token_embd.weight": T_Q6_K})),
            ("synth-g4-mix.gguf", "mixed", dict({p: T_Q4_K for p in proj}, **{
                "token_embd.weight": T_Q6_K, "blk.0.attn_v.weight": T_Q6_K, "blk.0.ffn_down.weight": T_Q6_K})),
            ("synth-g4-turns.gguf", "mixed", dict({p: T_Q4_K for p in proj}, **{
                "token_embd.weight": T_Q6_K, "blk.0.attn_v.weight": T_Q6_K, "blk.0.ffn_down.weight": T_Q6_K,
                "blk.2.attn_v.weight": T_Q6_K, "blk.2.ffn_down.weight": T_Q6_K}))):
        blob, _ = build(np.random.default_rng(a.seed + 1), template, shape=big, mtypes=types)
        open(os.path.join(a.out, name), "wb").write(blob)
        files[kind].append(name)
    # Types the loader turns into Q8_0 at load ("conv": compared with the .asmbin made of them on one
    # prompt; "mixed": against the numpy forward pass):
    #   g5  as a Q5_K_M file: projections Q5_K, attn_v and ffn_down Q6_K in layer 0, embedding Q6_K
    #   g6  as a Q4_K_S file: projections Q4_K, attn_v and ffn_down Q5_K in layer 0, embedding Q6_K
    #   g7  every matrix Q3_K     g8  every matrix Q2_K     g9  every matrix F16
    #   g10 projections F32       g11 projections BF16      g12 one type per projection, all nine
    #   g13 every matrix Q4_0 (moved: codes c - 8, the blocks' own scales)
    files["conv"] = []
    emb = "token_embd.weight"
    for name, kind, types in (
            ("synth-g5-q5km.gguf", "conv", dict({p: T_Q5_K for p in proj}, **{
                emb: T_Q6_K, "blk.0.attn_v.weight": T_Q6_K, "blk.0.ffn_down.weight": T_Q6_K})),
            ("synth-g6-q4ks.gguf", "mixed", dict({p: T_Q4_K for p in proj}, **{
                emb: T_Q6_K, "blk.0.attn_v.weight": T_Q5_K, "blk.0.ffn_down.weight": T_Q5_K})),
            ("synth-g7-q3k.gguf", "conv", dict({p: T_Q3_K for p in proj}, **{emb: T_Q3_K})),
            ("synth-g8-q2k.gguf", "conv", dict({p: T_Q2_K for p in proj}, **{emb: T_Q2_K})),
            ("synth-g9-f16.gguf", "conv", dict({p: T_F16 for p in proj}, **{emb: T_F16})),
            ("synth-g10-f32.gguf", "conv", {p: T_F32 for p in proj}),
            ("synth-g11-bf16.gguf", "conv", {p: T_BF16 for p in proj}),
            ("synth-g12-all.gguf", "conv", {
                "attn_q.weight": T_Q5_K, "attn_k.weight": T_Q2_K, "attn_v.weight": T_F16,
                "attn_output.weight": T_Q3_K, "ffn_gate.weight": T_BF16, "ffn_up.weight": T_Q6_K,
                "ffn_down.weight": T_F32, emb: T_Q5_K}),
            ("synth-g13-q40.gguf", "conv", dict({p: T_Q4_0 for p in proj}, **{emb: T_Q4_0})),
            ("synth-g14-fp4.gguf", "conv", dict({p: T_MXFP4 for p in proj}, **{emb: T_NVFP4, "ffn_down.weight": T_NVFP4, "attn_v.weight": T_Q4_1})),
            ("synth-g15-few.gguf", "conv", dict({p: T_Q2_0 for p in proj}, **{emb: T_Q2_0, "ffn_up.weight": T_Q1_0, "attn_output.weight": T_Q1_0})),
            ("synth-g16-iq.gguf", "conv", {"attn_q.weight": T_IQ1_S, "attn_k.weight": T_IQ1_M, "attn_v.weight": T_IQ2_XXS, "attn_output.weight": T_IQ2_XS,
                                           "ffn_gate.weight": T_IQ2_S, "ffn_up.weight": T_IQ3_XXS, "ffn_down.weight": T_IQ2_XXS, emb: T_IQ3_XXS})):
        blob, _ = build(np.random.default_rng(a.seed + 3), template, shape=big, mtypes=types)
        open(os.path.join(a.out, name), "wb").write(blob)
        files[kind].append(name)
    bad["bad-mixed"] = (dict(shape=big, mtypes=dict({p: T_Q4_K for p in proj}, **{"blk.1.attn_k.weight": T_Q6_K})),
                        "error: GGUF tensors that the engine runs as one matrix (attn_q with attn_k, ffn_gate "
                        "with ffn_up) have different types")
    bad["bad-scale"] = (dict(shape=big, mtypes={"ffn_up.weight": T_NVFP4}, extra_tensor="blk.1.ffn_up.scale"),
                        "error: GGUF file with a weight scale (a tensor NAME.scale, as NVFP4 files have) that the engine does not apply")
    bad["bad-embq4"] = (dict(shape=big, mtypes={"token_embd.weight": T_Q4_K}),
                        T + "token_embd.weight has type Q4_K, which is not supported for the embedding")
    bad["bad-untied-q4k"] = (dict(shape=big, head=T_Q4_K),
                             T + "output.weight has type Q4_K, which is not supported for the LM head")
    # Untied LM heads (output.weight): u1 a random Q8_0 head ("conv": against its .asmbin, whose
    # header carries the head), u3 a Q6_K head next to the types of a Q4_K_M file ("mixed"); both
    # also against the numpy forward pass ("untied"); u2 the embedding's bytes as the head, which must
    # give the output of synth-g1 (the same file without it)
    files["untied"], files["untied_same"] = [], {}
    for name, kind, kw, seed in (
            ("synth-u1-untied.gguf", "conv", dict(head=T_Q8_0), a.seed),
            ("synth-u3-q6k.gguf", "mixed", dict(head=T_Q6_K, shape=big, mtypes=dict({p: T_Q4_K for p in proj}, **{
                emb: T_Q6_K, "blk.0.attn_v.weight": T_Q6_K, "blk.0.ffn_down.weight": T_Q6_K})), a.seed + 5)):
        blob, _ = build(np.random.default_rng(seed), template, **kw)
        open(os.path.join(a.out, name), "wb").write(blob)
        files["untied"].append(name)
        files[kind].append(name)
    blob, _ = build(np.random.default_rng(a.seed), template, head="copy")
    open(os.path.join(a.out, "synth-u2-same.gguf"), "wb").write(blob)
    files["untied_same"]["synth-u2-same.gguf"] = "synth-g1.gguf"
    # Rows longer than 16384 values (dim 64, two layers): w1 hidden 18944 (Qwen2.5-7B) and 136 heads of
    # 128 (q_dim 17408), ffn_down Q4_K (run as Q4_K) and attn_output Q6_K (converted), tied ("good": the
    # .asmbin of it); w2 hidden 25600 (Qwen3-32B), ffn_down Q6_K, an untied head ("untied")
    blob, _ = build(np.random.default_rng(a.seed + 6), template, shape=(64, 18944, 2, 136, 8, 128),
                    mtypes={"ffn_down.weight": T_Q4_K, "attn_output.weight": T_Q6_K})
    open(os.path.join(a.out, "synth-w1-wide.gguf"), "wb").write(blob)
    files["good"].append("synth-w1-wide.gguf")
    files["wide"] = ["synth-w1-wide.gguf", "synth-w2-wide-untied.gguf"]
    blob, _ = build(np.random.default_rng(a.seed + 7), template, shape=(64, 25600, 2, 4, 2, 32),
                    mtypes={"ffn_down.weight": T_Q6_K}, head=T_Q8_0)
    open(os.path.join(a.out, "synth-w2-wide-untied.gguf"), "wb").write(blob)
    files["untied"].append("synth-w2-wide-untied.gguf")
    files["conv"].append("synth-w2-wide-untied.gguf")
    # YaRN (qwen3.rope.scaling.type yarn, factor, original_context_length): no .asmbin form, so
    # against the numpy forward pass ("yarn"); head_dim 128 and an original context of 4096 put
    # llama.cpp's ramp between pair 13 and pair 31 of 64
    Y = [("qwen3.rope.scaling.type", STR, b"yarn"), ("qwen3.rope.scaling.factor", F32, 4.0),
         ("qwen3.rope.scaling.original_context_length", U32, 4096)]
    blob, _ = build(np.random.default_rng(a.seed + 8), template, shape=big, extra_keys=Y)
    open(os.path.join(a.out, "synth-y1-yarn.gguf"), "wb").write(blob)
    files["yarn"] = ["synth-y1-yarn.gguf"]
    YE = "error: GGUF rope.scaling.type yarn needs a rope.scaling.factor above 1 and a rope.scaling.original_context_length"
    bad["bad-yarn-type"] = (dict(extra_keys=[("qwen3.rope.scaling.type", STR, b"linear")]),
                            "error: GGUF file asks for RoPE scaling (rope.scaling.type), which is not supported")
    bad["bad-yarn-factor"] = (dict(extra_keys=[Y[0], ("qwen3.rope.scaling.factor", F32, 1.0), Y[2]]), YE)
    bad["bad-yarn-octx"] = (dict(extra_keys=Y[:2]), YE)
    for name, (kw, line) in bad.items():
        tpl = kw.pop("template", template)
        blob, _ = build(np.random.default_rng(a.seed), tpl, **kw)
        open(os.path.join(a.out, name + ".gguf"), "wb").write(blob)
        files["bad"][name + ".gguf"] = line
    # Qwen3.5 (general.architecture qwen35): Gated DeltaNet layers 0 and 2, full attention with an output
    # gate in layers 1 and 3. q1 has ssm_alpha / ssm_beta as Q8_0 (a stock Q8_0 file), q2 as F32.
    template35 = open(os.path.join(HERE, "qwen35_chat_template.jinja"), "rb").read()
    K = "error: GGUF metadata key "
    for name, kw in (("synth-q1.gguf", {}), ("synth-q2-f32ab.gguf", dict(ab=T_F32))):
        open(os.path.join(a.out, name), "wb").write(build35(np.random.default_rng(a.seed + 2), template35, **kw))
        files["good"].append(name)
    # Qwen3.5 with other types, dim 256 (ssm_alpha / ssm_beta become floats of the file's values). Q4_K
    # matrices run as Q4_K, so a file with them has no .asmbin and goes to the "mixed35" list (the numpy
    # forward pass of gguf_ref.py); q4 has none and stays in "conv":
    #   q3  as a Q4_K_M file: Q4_K, attn_v / ffn_down / ssm_out of layers 0 and 1 and the embedding Q6_K
    #       (layer 1: q | k Q4_K, v Q8_0, the gate rows Q4_K: three matrices)
    #   q4  as a Q5_K_M file: Q5_K, the same tensors Q6_K, ssm_alpha / ssm_beta F16
    #   q5  one type per tensor kind: Q3_K, Q2_K, F16, BF16, F32, Q5_K, Q6_K, Q4_K (attn_qkv Q4_K beside
    #       an attn_gate that becomes Q8_0; a Q4_K embedding, which becomes Q8_0)
    #   q6  every projection Q4_K, the embedding Q8_0
    #   q7  the types llama.cpp gives a Qwen3.5 Q4_K_M file and more splits: attn_qkv Q5_K beside a Q4_K
    #       attn_gate, attn_k Q6_K between Q4_K attn_q and attn_v, ffn_gate and ffn_up of two types (the
    #       Q4_K one then becomes Q8_0), ssm_out and attn_output Q4_K and Q6_K by layer
    big35 = dict(shape=(256, 512, 4, 2, 1, 128), rot=32)
    proj35 = proj + ("attn_qkv.weight", "attn_gate.weight", "ssm_out.weight")
    more = {emb: T_Q6_K, "blk.0.ffn_down.weight": T_Q6_K, "blk.1.ffn_down.weight": T_Q6_K,
            "blk.1.attn_v.weight": T_Q6_K, "blk.0.ssm_out.weight": T_Q6_K}
    for name, kw in (
            ("synth-q3-q4km.gguf", dict(ab=T_Q4_K, mtypes=dict({p: T_Q4_K for p in proj35}, **more))),
            ("synth-q4-q5km.gguf", dict(ab=T_F16, mtypes=dict({p: T_Q5_K for p in proj35}, **more))),
            ("synth-q5-all.gguf", dict(ab=T_Q3_K, mtypes={
                "attn_q.weight": T_Q3_K, "attn_k.weight": T_Q2_K, "attn_v.weight": T_F16,
                "attn_output.weight": T_BF16, "ffn_gate.weight": T_F32, "ffn_up.weight": T_Q5_K,
                "ffn_down.weight": T_Q6_K, "attn_qkv.weight": T_Q4_K, "attn_gate.weight": T_Q2_K,
                "ssm_out.weight": T_Q3_K, "blk.2.ssm_alpha.weight": T_Q6_K, "blk.2.ssm_beta.weight": T_Q2_K,
                "blk.0.ssm_alpha.weight": T_BF16, "blk.0.ssm_beta.weight": T_Q5_K, emb: T_Q4_K})),
            ("synth-q6-q4k.gguf", dict(mtypes={p: T_Q4_K for p in proj35})),
            ("synth-q7-pieces.gguf", dict(ab=T_Q6_K, mtypes=dict({p: T_Q4_K for p in proj35}, **{
                emb: T_Q6_K, "attn_qkv.weight": T_Q5_K, "attn_k.weight": T_Q6_K,
                "blk.0.ffn_gate.weight": T_Q6_K, "blk.1.ffn_up.weight": T_Q5_K, "blk.2.ffn_down.weight": T_Q6_K,
                "blk.2.ssm_out.weight": T_Q6_K, "blk.3.attn_output.weight": T_Q6_K,
                "blk.2.attn_gate.weight": T_Q8_0, "blk.2.attn_qkv.weight": T_Q4_K})))):
        open(os.path.join(a.out, name), "wb").write(
            build35(np.random.default_rng(a.seed + 4), template35, **dict(big35, **kw)))
        q4k = any(t == T_Q4_K for n, t in kw["mtypes"].items() if n != emb)
        files.setdefault("mixed35", []).append(name) if q4k else files["conv"].append(name)
    # An untied head and an MTP block, as Qwen3.8-27B and Ornith 1.5 have, with their chat templates:
    #   q8   both, every matrix Q8_0 ("conv": the .asmbin has the head and no MTP block)
    #   q9   Qwen3.8-27B's head counts (24 on 4 KV heads, 48 value heads on 16 key heads), layer pattern
    #        (attention in every fourth) and a Q4_K_M file's types, the head Q6_K
    #   q11  IQ3_S matrices beside Q5_K ones, as Unsloth's files of Qwen3.8-27B have some
    #   q15  IQ types of 1 to 3 bits, as in UD-IQ1_S to UD-IQ3_XXS files
    #   q12  a Q4_0 file of Unsloth's: Q4_0 beside ffn_down in Q4_1, the embedding and the head Q6_K
    #   q13  MXFP4 and NVFP4 matrices, the embedding and ssm_alpha / ssm_beta too
    #   q14  Q2_0 and Q1_0 matrices
    #   q10  Ornith-1.5-9B's: 16 on 4, 32 value heads on 16
    #   q16  q10's shape, whose MTP block often guesses right (tests/guess/test_engine.py)
    tpl = {f: open(os.path.join(HERE, f + "_chat_template.jinja"), "rb").read() for f in ("qwen38", "ornith15")}
    q4km = dict({p: T_Q4_K for p in proj35}, **{emb: T_Q4_K, "attn_v.weight": T_Q6_K, "blk.0.ffn_down.weight": T_Q6_K,
                                                "blk.2.ffn_down.weight": T_Q6_K, "blk.1.attn_qkv.weight": T_Q6_K})
    for name, f, kind, seed, kw in (
            ("synth-q8-head.gguf", "qwen38", "conv", 7, dict(head=T_Q8_0, mtp=1)),
            ("synth-q11-iq3s.gguf", "qwen38", "conv", 7, dict(big35, ab=T_Q8_0, head=T_Q5_K, mtypes=dict(
                {p: T_Q5_K for p in proj35}, **{"attn_gate.weight": T_IQ3_S, "ffn_up.weight": T_IQ3_S,
                                                "blk.1.ffn_down.weight": T_IQ3_S, "blk.2.ffn_gate.weight": T_IQ3_S,
                                                "attn_q.weight": T_IQ3_S}))),
            ("synth-q12-q40.gguf", "qwen38", "mixed35", 7, dict(big35, ab=T_Q8_0, head=T_Q6_K, mtypes=dict(
                {p: T_Q4_0 for p in proj35}, **{emb: T_Q6_K, "ffn_down.weight": T_Q4_1, "blk.3.ffn_down.weight": T_Q8_0}))),
            ("synth-q13-fp4.gguf", "qwen38", "conv", 7, dict(big35, ab=T_MXFP4, head=T_NVFP4, mtypes=dict(
                {p: T_NVFP4 for p in proj35}, **{emb: T_MXFP4, "ffn_down.weight": T_MXFP4, "attn_qkv.weight": T_MXFP4}))),
            ("synth-q14-few.gguf", "qwen38", "conv", 7, dict(big35, ab=T_Q2_0, head=T_Q6_K, mtypes=dict(
                {p: T_Q2_0 for p in proj35}, **{emb: T_Q1_0, "ffn_down.weight": T_Q1_0, "blk.0.ssm_alpha.weight": T_Q1_0}))),
            ("synth-q15-iq.gguf", "qwen38", "conv", 7, dict(big35, ab=T_IQ1_M, head=T_IQ3_XXS, mtypes=dict(
                {p: T_IQ2_XS for p in proj35}, **{emb: T_IQ2_S, "ffn_down.weight": T_IQ2_XXS, "attn_gate.weight": T_IQ1_S, "ffn_up.weight": T_IQ3_XXS}))),
            ("synth-q9-27b.gguf", "qwen38", "mixed35", 8, dict(
                shape=(256, 512, 4, 24, 4, 256), interval=4, lin_heads=48, key_heads=16, rot=64, ab=T_Q8_0,
                mtypes=q4km, head=T_Q6_K, mtp=1)),
            ("synth-q10-9b.gguf", "ornith15", "mixed35", 7, dict(
                shape=(256, 512, 4, 16, 4, 256), interval=4, lin_heads=32, key_heads=16, rot=64, ab=T_Q4_K,
                mtypes=q4km, head=T_Q6_K, mtp=1)),
            ("synth-q16-layer.gguf", "ornith15", "layer35", 9, dict(
                shape=(256, 512, 4, 16, 4, 256), interval=4, lin_heads=32, key_heads=16, rot=64, near=0.02,
                mtypes={p: T_Q4_K for p in proj35 if "output" not in p and "_out" not in p and "down" not in p}, head=T_Q8_0, mtp=1))):
        open(os.path.join(a.out, name), "wb").write(build35(np.random.default_rng(a.seed + seed), tpl[f], **kw))
        files.setdefault(kind, []).append(name)
    bad35 = {
        "bad35-template": (dict(template=template), "error: the chat template in the GGUF file is not a known Qwen template: its form, if TIE has it, is --chat-form N (docs/USAGE.md)"),
        "bad35-nokey": (dict(drop_key="qwen35.block_count"), K + "qwen35.block_count is missing or has an unexpected type"),
        "bad35-nossm": (dict(drop_key="qwen35.ssm.state_size"),
                        K + "qwen35.ssm.state_size is missing or has an unexpected type"),
        "bad35-prefix": (dict(extra_key=("qwen3.block_count", U32, 4)),
                         "error: GGUF metadata is malformed, or the file ends inside it"),
        "bad35-interval": (dict(interval=0),
                           "error: unsupported Gated DeltaNet shape (needs 1 to 64 value heads, a whole number of "
                           "them per key head, head dim 128, conv kernel 4)"),
        "bad35-missing": (dict(drop_tensor="blk.0.ssm_conv1d.weight"), T + "blk.0.ssm_conv1d.weight is missing"),
        "bad35-nogate": (dict(no_gate_rows=True),
                         T + "blk.1.attn_q.weight does not have the shape the model's dimensions give"),
        "bad35-token": (dict(drop_token=b"<think>"),
                        "error: GGUF tokenizer: a token the Qwen chat template needs is not in the vocabulary"),
        "bad35-mtp": (dict(mtp=1, drop_key="qwen35.block_count", extra_key=("qwen35.block_count", U32, 1)), "gate:LAYERS"),
    }
    for name, (kw, line) in bad35.items():
        tpl = kw.pop("template", template35)
        open(os.path.join(a.out, name + ".gguf"), "wb").write(build35(np.random.default_rng(a.seed + 2), tpl, **kw))
        files["bad"][name + ".gguf"] = line
    # g1 with the two chat templates of Unsloth's Qwen3 files, the one of ggml-org's Qwen3-0.6B files and LM Studio's
    # (other text than Qwen's, the same output for what the engine renders): accepted, and the same bytes as g1
    files["template"] = []
    for n, f in (("a", "unsloth_a"), ("b", "unsloth_b"), ("c", "hf"), ("d", "lms")):
        tpl = open(os.path.join(HERE, "qwen3_chat_template_%s.jinja" % f), "rb").read()
        blob, _ = build(np.random.default_rng(a.seed), tpl)
        open(os.path.join(a.out, "synth-t%s.gguf" % n), "wb").write(blob)
        files["template"].append("synth-t%s.gguf" % n)
    # n1 with the template of Qwen3-4B-Instruct-2507: a form of its own, without thoughts (the chat tests')
    blob, _ = build(np.random.default_rng(a.seed), open(os.path.join(HERE, "qwen3n_chat_template.jinja"), "rb").read())
    open(os.path.join(a.out, "synth-q3n.gguf"), "wb").write(blob)
    # The pre-tokenizer test's files: g1 and q1 with the vocabulary of PIECE_TEXTS
    files["pretok"] = ["synth-p1.gguf", "synth-p35.gguf"]
    blob, _ = build(np.random.default_rng(a.seed), template,
                    vocab=vocabulary(np.random.default_rng(a.seed), pieces=PIECE_TEXTS))
    open(os.path.join(a.out, "synth-p1.gguf"), "wb").write(blob)
    open(os.path.join(a.out, "synth-p35.gguf"), "wb").write(build35(
        np.random.default_rng(a.seed + 2), template35,
        vocab=vocabulary(np.random.default_rng(a.seed + 2), q35=True, pieces=PIECE_TEXTS)))
    bad.update(bad35)
    # SmolLM2- and Granite-shaped files (arch_test.py --synth: the numpy reference of scripts/arch_ref.py):
    #   sm1  llama, pre smollm, SmolLM2's template, as many KV heads as heads, tied embedding
    #   gr1  granite, pre refact, Granite 3.1's template, the four scales, 2 heads on 1 KV head, tied
    #        embedding, a vocabulary of 4099 (no multiple of 4), RMSNorm epsilon 0.2
    files["arch"] = ["synth-sm1.gguf", "synth-gr1.gguf"]
    open(os.path.join(a.out, "synth-sm1.gguf"), "wb").write(build_arch(np.random.default_rng(a.seed + 5)))
    open(os.path.join(a.out, "synth-ll31.gguf"), "wb").write(build_llama31(np.random.default_rng(a.seed + 5)))
    open(os.path.join(a.out, "synth-gr1.gguf"), "wb").write(
        build_arch(np.random.default_rng(a.seed + 6), b"granite", shape=(64, 96, 4, 2, 1, 32), eps=0.2))
    #   gr30 the same with Granite 3.0's template (the chat tests' alone)
    open(os.path.join(a.out, "synth-gr30.gguf"), "wb").write(
        build_arch(np.random.default_rng(a.seed + 6), b"granite", shape=(64, 96, 4, 2, 1, 32), eps=0.2,
                   template=open(os.path.join(HERE, "granite30_chat_template.jinja"), "rb").read()))
    gtpl = open(os.path.join(HERE, ARCH_TEMPLATES["granite"]), "rb").read()
    bad_arch = {
        "bad-sm-pre": (dict(pre=b"starcoder"), "error: GGUF tokenizer.ggml.pre names a pre-tokenizer the engine "
                       "does not have (it has llama-bpe, qwen2, deepseek-r1-qwen, smollm, refact, gpt-4o, inkling2)"),
        "bad-gr-arch": (dict(arch=b"granitemoe"), WHAT[7] + "granitemoe"),
        "bad-gr-noscale": (dict(drop_key="granite.logit_scale"),
                           K + "granite.logit_scale is missing or has an unexpected type"),
        "bad-gr-scaletype": (dict(key_type=("granite.residual_scale", U32, 1)), "gate:KEYTYPE"),
        "bad-gr-scale0": (dict(scales={"residual_scale": 0.0}), "error: GGUF granite scales must be positive numbers"),
        "bad-gr-nokey": (dict(drop_key="granite.block_count"), K + "granite.block_count is missing or has an "
                         "unexpected type"),
        "bad-gr-prefix": (dict(extra_key=("llama.block_count", U32, 3)),
                          "error: GGUF metadata is malformed, or the file ends inside it"),
        "bad-gr-rope": (dict(extra_key=("granite.rope.scaling.type", STR, b"linear")),
                        "error: GGUF file asks for RoPE scaling (rope.scaling.type), which is not supported"),
        "bad-gr-template": (dict(template=gtpl.replace(b"<|end_of_text|> '", b"<|end_of_text|>\\n'")),
                            "error: the chat template in the GGUF file is none the engine knows (Llama 3, ChatML, "
                            "DeepSeek-R1, Mistral, Granite, Phi-4-mini, gpt-oss, Muse Glimmer, Inkling 2): its form, if TIE has it, is --chat-form N (docs/USAGE.md)"),
        "bad-gr-form": (dict(template=b"{#- TIE's form: 31 #}" + gtpl),
                            "error: the chat template in the GGUF file is none the engine knows (Llama 3, ChatML, "
                            "DeepSeek-R1, Mistral, Granite, Phi-4-mini, gpt-oss, Muse Glimmer, Inkling 2): its form, if TIE has it, is --chat-form N (docs/USAGE.md)"),
    }
    for name, (kw, line) in bad_arch.items():
        kw.setdefault("arch", b"llama" if name.startswith("bad-sm") else b"granite")
        open(os.path.join(a.out, name + ".gguf"), "wb").write(build_arch(np.random.default_rng(a.seed + 6), **kw))
        files.setdefault("bad_arch", {})[name + ".gguf"] = line
    bad.update(bad_arch)
    open(os.path.join(a.out, "bad-cut-meta.gguf"), "wb").write(good[:meta // 2])
    files["bad"]["bad-cut-meta.gguf"] = "gate:SHORT"
    open(os.path.join(a.out, "bad-cut-data.gguf"), "wb").write(good[:len(good) - 4096])
    files["bad"]["bad-cut-data.gguf"] = "gate:OUTSIDE"
    json.dump(files, open(os.path.join(a.out, "gguf.json"), "w"), indent=1)
    print("wrote %d files to %s (synth-g1.gguf: %d bytes)" % (2 + len(bad) + 25, a.out, len(good)))


if __name__ == "__main__":
    main()
