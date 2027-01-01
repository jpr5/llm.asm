#!/usr/bin/env python3
"""gen_qwen4_gguf.py -- small Qwen4-35B-A3B-shaped (qwen4exp) GGUF files and their PLE table.

  gen_qwen4_gguf.py --out DIR [--seed N]

The layout of the qwen4exp files (Unsloth's Qwen4-35B-A3B) at a
fraction of the width: hc parallel residual streams with a hyper-connection mixer before every
token mixer and MoE (hc_attn_* / hc_ffn_*: norm, down_inject, up) and one before the LM head
(output_hc_*, no output_norm); Gated DeltaNet layers with a merged [qkv | z] projection
(attn_qkv_gate) and a merged [beta | alpha] one (ssm_beta_alpha), llama.cpp's tiled value-head
order; full attention every `interval` layers with a gated q and a sparse-attention indexer
(indexer.q_proj / k_proj BF16, its norms; compress ratio 4); n-gram per-layer embeddings (PLE) at
layer 1 (ple_key, ple_value, three norms, ple_conv1d F16), whose table is a separate GGUF file
(per_layer_token_embd, IQ4_NL or Q8_0); a mixture of experts with a shared expert; one MTP block
(blk.L, nextn.*) that the engine does not run; the Qwen4 chat template.

Files (DIR/qwen4.json lists them):
  synth-q1.gguf         every matrix Q8_0 (ssm_beta_alpha Q8_0, indexer BF16)
  synth-q2-q4km.gguf    as the Q4_K_M file: Q4_K, with Q6_K for attn_qkv_gate, hc_ffn_down_inject,
                        ffn_down_exps / _shexp, attn_v and output
  synth-q3-udq4km.gguf  as Unsloth's UD-Q4_K_M first shard: Q8_0, with IQ4_XS, Q4_K, Q5_K and Q6_K
                        experts by layer, BF16 ple_key / ple_value, a Q5_K embedding, split.* keys
  synth-q4-udq4kxl.gguf the same with an IQ4_NL embedding and no IQ4_XS (UD-Q4_K_XL)
  synth-ple-iq4nl.gguf  the PLE table, IQ4_NL (as Unsloth's shard 2)
  synth-ple-q8.gguf     the same table as Q8_0
The indexer keeps top_k cells (16 here, so a 40-token prompt exercises the selection).
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_gguf as G  # noqa: E402

T_F32, T_F16, T_Q8_0, T_Q4_K, T_Q6_K, T_BF16 = G.T_F32, G.T_F16, G.T_Q8_0, G.T_Q4_K, G.T_Q6_K, G.T_BF16
T_Q5_K, T_IQ4_NL, T_IQ4_XS = G.T_Q5_K, 20, 23
U32, U64, F32, STR, ARR, I32, BOOL = G.U32, 10, G.F32, G.STR, G.ARR, G.I32, G.BOOL
MAKE = dict(G.MAKE)
MAKE[T_Q6_K] = G.q6k_tensor
P = "qwen4exp."
KVALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.int64)
MULTS = [23703573157769, 20109073645365, 8052911324071, 31415926535897]  # the real file's three, and one for n-grams of 4
MULTS += [27182818284591, 14142135623731, 17320508075689, 22360679774997]  # and longer ones
PRIMES = [1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097]
PRIMES += [n for n in range(1098, 1300) if all(n % d for d in range(2, 37))]


def iq4nl_tensor(rng, M, K):
    """Random IQ4_NL blocks of 32: an f16 d, then 16 bytes of 4-bit indexes into KVALUES (low nibbles: values 0..15)."""
    n = K // 32
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (127 * np.sqrt(K))).astype(np.float16)
    q = rng.integers(0, 256, (M, n, 16), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(M, n, 2), q], axis=2).tobytes()


def iq4xs_tensor(rng, M, K):
    """Random IQ4_XS super-blocks of 256: an f16 d, eight 6-bit scales (offset 32), 128 bytes of indexes as IQ4_NL's."""
    n = K // 256
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (32 * 127 * np.sqrt(K))).astype(np.float16)
    b = rng.integers(0, 256, (M, n, 134), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(M, n, 2), b], axis=2).tobytes()


MAKE[T_IQ4_NL], MAKE[T_IQ4_XS] = iq4nl_tensor, iq4xs_tensor


def kv64(key, v):
    return G.s(key.encode()) + struct.pack("<IQ", U64, v)


def arr(key, t, vals):
    fmt = {U32: "<I", U64: "<Q", BOOL: "<?"}[t]
    return G.s(key.encode()) + struct.pack("<IIQ", ARR, t, len(vals)) + b"".join(struct.pack(fmt, v) for v in vals)


def gguf(keys_blob, nkeys, tens, rng, fill):
    data, infos = bytearray(), b""
    for name, t, dims in tens:
        data += b"\0" * (-len(data) % 32)
        off = len(data)
        data += fill(name, t, dims)
        infos += G.s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(tens), nkeys) + keys_blob + infos
    return hdr + b"\0" * (-len(hdr) % 32) + bytes(data)


def build(rng, template, vocab, dim=256, layers=4, heads=4, kv_heads=2, head_dim=64, rot=32, hk=2, hv=4,
          E=16, used=4, F=256, Fs=256, interval=4, hc=4, lr=256, ih=2, top_k=16, per=4, ngram=3, mtypes=None, split=False, ratio=4, listed=True, parted=False, near=None):
    """near: as gen_gguf.py's: the layers add little to a token's embedding and the MTP block goes by the token alone, so that it is
    often right about what comes next, and not always."""
    tokens, types, merges = vocab
    val, kd = hv * 128, hk * 128
    conv = 2 * kd + val
    hcd = hc * dim
    n_ple = (ngram - 1) * per                        # n-gram sizes 2 to ngram
    ple_hd = dim // n_ple
    rec = [(l + 1) % interval != 0 for l in range(layers)] + [False]
    ratios = [0 if r else ratio for r in rec]
    offs, o = [], 0
    for h in range(n_ple):
        offs.append(o)
        o += PRIMES[h]
    keys = [("general.architecture", STR, b"qwen4exp"), ("general.type", STR, b"model"),
            ("general.name", STR, b"synthetic qwen4"), (P + "block_count", U32, layers + 1),
            (P + "context_length", U32, 1048576), (P + "embedding_length", U32, dim),
            (P + "attention.head_count", U32, heads), (P + "attention.head_count_kv", U32, kv_heads),
            (P + "rope.freq_base", F32, 10000000.0), (P + "attention.layer_norm_rms_epsilon", F32, 1e-6),
            (P + "expert_count", U32, E), (P + "expert_used_count", U32, used),
            (P + "attention.key_length", U32, head_dim), (P + "attention.value_length", U32, head_dim),
            (P + "expert_feed_forward_length", U32, F), (P + "expert_shared_feed_forward_length", U32, Fs),
            (P + "nextn_predict_layers", U32, 1),
            (P + "ssm.conv_kernel", U32, 4), (P + "ssm.state_size", U32, 128), (P + "ssm.group_count", U32, hk),
            (P + "ssm.time_step_rank", U32, hv), (P + "ssm.inner_size", U32, val),
            (P + "full_attention_interval", U32, interval), (P + "rope.dimension_count", U32, rot),
            (P + "hyper_connection.count", U32, hc), (P + "hyper_connection.low_rank", U32, lr),
            (P + "attention.indexer.head_count", U32, ih), (P + "attention.indexer.key_length", U32, 128),
            (P + "attention.indexer.top_k", U32, top_k),
            (P + "ple.ngram_size", U32, ngram), (P + "ple.heads_per_ngram", U32, per), (P + "ple.conv_kernel", U32, 4),
            (P + "ple.eos_token_id", U32, 248044), (P + "ple.image_token_id", U32, 248056),
            (P + "embedding_length_per_layer_input", U32, ple_hd),
            ("tokenizer.ggml.model", STR, b"gpt2"), ("tokenizer.ggml.pre", STR, b"qwen4"),
            ("tokenizer.ggml.tokens", ARR, (STR, tokens)), ("tokenizer.ggml.token_type", ARR, (I32, types)),
            ("tokenizer.ggml.merges", ARR, (STR, merges)), ("tokenizer.ggml.eos_token_id", U32, 248046),
            ("tokenizer.ggml.padding_token_id", U32, 248044), ("tokenizer.ggml.add_bos_token", BOOL, False),
            ("tokenizer.chat_template", STR, template),
            ("general.quantization_version", U32, 2), ("general.file_type", U32, 7)]
    blob = b"".join(G.kv(*k) for k in keys)
    blob += arr(P + "rope.dimension_sections", U32, [rot // 6 + (rot // 2 - 3 * (rot // 6)), rot // 6, rot // 6, 0])
    if listed:                                      # (Qwen3.8-Flash-Next's files have no such list)
        blob += arr(P + "attention.recurrent_layers", BOOL, rec)
    blob += arr(P + "attention.compress_ratios", U32, ratios)
    blob += arr(P + "ple.layers", U32, [1])
    blob += arr(P + "ple.layer_multipliers", U64, MULTS[:ngram])
    blob += arr(P + "ple.head_offsets", U64, offs)
    blob += arr(P + "ple.head_vocab_sizes", U64, PRIMES[:n_ple])
    nkeys = len(keys) + 6 + listed
    if split:                                       # the first file of two
        blob += G.s(b"split.no") + struct.pack("<IH", 2, 0) + G.s(b"split.count") + struct.pack("<IH", 2, 2)
        blob += G.s(b"split.tensors.count") + struct.pack("<Ii", 5, 0)
        nkeys += 3
    q, kvd = heads * head_dim, kv_heads * head_dim

    def hcmix(b, nm, inject=True):
        t = [(b + nm + "norm.weight", T_F32, [hcd]), (b + nm + "up.weight", T_Q8_0, [lr, hcd])]
        if inject and parted:                       # (Qwen3.8-Flash-Next's files: each matrix by itself, the small ones F32)
            return t + [(b + nm + "down.weight", T_Q8_0, [hcd, lr]), (b + nm + "inject.weight", T_F32, [hcd, hc])]
        t.append((b + nm + ("down_inject.weight" if inject else "down.weight"), T_Q8_0, [hcd, lr + hc if inject else lr]))
        return t

    tens = [("output.weight", T_Q8_0, [dim, G.VOCAB35]), ("token_embd.weight", T_Q8_0, [dim, G.VOCAB35])]
    tens += hcmix("", "output_hc_", inject=False)
    for l in range(layers + 1):
        b = "blk.%d." % l
        tens += hcmix(b, "hc_attn_") + hcmix(b, "hc_ffn_")
        if rec[l]:
            proj, coef = [("attn_qkv_gate.weight", T_Q8_0, [dim, conv + val])], [("ssm_beta_alpha.weight", T_Q8_0, [dim, 2 * hv])]
            if parted:
                proj, coef = [("attn_qkv.weight", T_Q8_0, [dim, conv]), ("attn_gate.weight", T_Q8_0, [dim, val])], [(x, T_F32, [dim, hv]) for x in ("ssm_alpha.weight", "ssm_beta.weight")]
            tens += [(b + x, t, d) for x, t, d in proj + [("ssm_a", T_F32, [hv])] + coef]
            tens += [(b + "ssm_conv1d.weight", T_F32, [4, conv]),
                     (b + "ssm_dt.bias", T_F32, [hv]), (b + "ssm_norm.weight", T_F32, [128]),
                     (b + "ssm_out.weight", T_Q8_0, [val, dim])]
        else:
            tens += [(b + "attn_k.weight", T_Q8_0, [dim, kvd]), (b + "attn_k_norm.weight", T_F32, [head_dim]),
                     (b + "attn_output.weight", T_Q8_0, [q, dim]), (b + "attn_q.weight", T_Q8_0, [dim, 2 * q]),
                     (b + "attn_q_norm.weight", T_F32, [head_dim]), (b + "attn_v.weight", T_Q8_0, [dim, kvd]),
                     (b + "indexer.k_norm.weight", T_F32, [128]), (b + "indexer.k_proj.weight", T_BF16, [dim, 128]),
                     (b + "indexer.q_norm.weight", T_F32, [128]), (b + "indexer.q_proj.weight", T_BF16, [dim, ih * 128])]
        if l == 1:
            tens += [(b + "ple_conv1d.weight", T_F16, [4, hcd]), (b + "ple_key.weight", T_Q8_0, [dim, hcd]),
                     (b + "ple_norm_conv.weight", T_F32, [hcd]), (b + "ple_norm_key.weight", T_F32, [hcd]),
                     (b + "ple_norm_query.weight", T_F32, [hcd]), (b + "ple_value.weight", T_Q8_0, [dim, dim])]
        tens += [(b + "ffn_down_exps.weight", T_Q8_0, [F, dim, E]), (b + "ffn_down_shexp.weight", T_Q8_0, [Fs, dim]),
                 (b + "ffn_gate_exps.weight", T_Q8_0, [dim, F, E]), (b + "ffn_gate_inp.weight", T_F32, [dim, E]),
                 (b + "ffn_gate_inp_shexp.weight", T_F32, [dim]), (b + "ffn_gate_shexp.weight", T_Q8_0, [dim, Fs]),
                 (b + "ffn_up_exps.weight", T_Q8_0, [dim, F, E]), (b + "ffn_up_shexp.weight", T_Q8_0, [dim, Fs])]
        if l == layers:
            tens += [(b + "nextn.eh_proj.weight", T_Q8_0, [2 * dim, dim]), (b + "nextn.enorm.weight", T_F32, [dim]),
                     (b + "nextn.hc_head_down.weight", T_Q8_0, [hcd, lr]), (b + "nextn.hc_head_norm.weight", T_F32, [hcd]),
                     (b + "nextn.hc_head_up.weight", T_Q8_0, [lr, hcd]), (b + "nextn.hnorm.weight", T_F32, [hcd])]
    retyped = []
    for name, t, dims in tens:
        for key, ty in (mtypes or {}).items():
            if len(dims) > 1 and t == T_Q8_0 and (name == key or name.endswith("." + key) or name.endswith(key)):
                t = ty
        retyped.append((name, t, dims))

    head = {}                                       # the mixer before the output matrix, for the block's too

    def fill(name, t, dims):
        if near and ".nextn.hc_head_" in name:
            return head[name.split("_")[-1]]
        data = made(name, t, dims)
        if name.startswith("output_hc_"):
            head[name.split("_")[-1]] = data
        if near and name.endswith(("attn_output.weight", "ssm_out.weight", "ffn_down_exps.weight", "ffn_down_shexp.weight", "ple_value.weight")):
            rows = np.frombuffer(data, np.uint8).reshape(-1, 34).copy()
            rows[:, :2] = (rows[:, :2].copy().view(np.float16) * np.float16(near)).view(np.uint8)
            data = rows.tobytes()
        if near and name.endswith("ple_norm_conv.weight"):
            data = (np.frombuffer(data, np.float32) * np.float32(near)).tobytes()
        return data

    def made(name, t, dims):
        n = int(np.prod(dims))
        if near and "nextn.eh_proj" in name:        # the token's half as it is, nothing of the other
            rows = np.zeros((dims[1], dims[0] // 32, 34), np.uint8)
            rows[:, :, :2] = np.frombuffer(np.float16(1 / 127).tobytes(), np.uint8)
            rows[np.arange(dims[1]), np.arange(dims[1]) // 32, 2 + np.arange(dims[1]) % 32] = 127
            return rows.tobytes()
        if near and "nextn." in name:
            return np.ones(n, np.float32).tobytes()
        if name.endswith("ssm_a"):
            return (-rng.uniform(0.01, 0.8, n)).astype(np.float32).tobytes()
        if name.endswith("ssm_dt.bias"):
            return rng.uniform(-4, 4, n).astype(np.float32).tobytes()
        if name.endswith("ssm_conv1d.weight"):
            return rng.uniform(-0.6, 0.6, n).astype(np.float32).tobytes()
        if name.endswith("ple_conv1d.weight"):
            return rng.uniform(-0.6, 0.6, n).astype(np.float16).tobytes()
        if name.endswith("ffn_gate_inp.weight"):
            return (rng.standard_normal((E, dim)) / np.sqrt(dim)).astype(np.float32).tobytes()
        if name.endswith("ffn_gate_inp_shexp.weight"):
            return (rng.standard_normal(dim) * 2 / np.sqrt(dim)).astype(np.float32).tobytes()
        if name.endswith(("ssm_alpha.weight", "ssm_beta.weight", "_inject.weight")) and t == T_F32:
            return (rng.standard_normal(n) / np.sqrt(dims[0])).astype(np.float32).tobytes()
        if len(dims) == 1:
            return rng.uniform(0.5, 1.5, n).astype(np.float32).tobytes()
        if t == T_BF16:
            w = (rng.standard_normal(n) / np.sqrt(dims[0])).astype(np.float32)
            return (w.view(np.uint32) >> 16).astype("<u2").tobytes()
        if len(dims) == 3:
            return b"".join(MAKE[t](rng, dims[1], dims[0]) for _ in range(dims[2]))
        return MAKE[t](rng, dims[1], dims[0])

    main = gguf(blob, nkeys, retyped, rng, fill)
    rows = sum(PRIMES[:n_ple])
    return main, rows, ple_hd


T_E4M3 = 43


def e4m3_tensor(rng, m, k):
    """Per 32 values a byte s (times 2^(s - 127)), then as many codes; 0x7F and 0xFF are no numbers."""
    b = rng.integers(0, 256, (m * k // 32, 33)).astype(np.uint8)
    b[(b & 127) == 127] ^= 1
    b[:, 0] = rng.integers(117, 122, len(b))
    return b.tobytes()


def build_ple(rng, rows, ple_hd, t):
    blob = G.s(b"split.no") + struct.pack("<IH", 2, 1) + G.s(b"split.count") + struct.pack("<IH", 2, 2)
    blob += G.s(b"split.tensors.count") + struct.pack("<Ii", 5, 1)
    fill = (lambda name, tt, dims: iq4nl_tensor(rng, dims[1], dims[0])) if t == T_IQ4_NL else \
        (lambda name, tt, dims: e4m3_tensor(rng, dims[1], dims[0])) if t == T_E4M3 else \
        (lambda name, tt, dims: G.q8_tensor(rng, dims[1], dims[0]))
    return gguf(blob, 3, [("per_layer_token_embd.weight", t, [ple_hd, rows])], rng, fill)


def joined(blob, table):
    """A model's file with its table of n-gram rows (a file of build_ple) among its tensors."""
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tests/exact"))
    import steps_test as S
    head, tens = S.parse(blob)
    return S.emit(head, tens + S.parse(table)[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--joined", action="store_true", help="also synth-q4-joined.gguf, which has the table inside, and synth-q4-layer.gguf, whose MTP block is often right, and synth-q4-odd.gguf, the same with three query heads for a key's")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tpl = open(os.path.join(HERE, "qwen4_chat_template.jinja"), "rb").read()
    vocab = G.vocabulary(np.random.default_rng(a.seed), q35=True)
    files = {"good": [], "ple": []}
    blob, rows, ple_hd = build(np.random.default_rng(a.seed), tpl, vocab)
    open(os.path.join(a.out, "synth-q1.gguf"), "wb").write(blob)
    files["good"].append("synth-q1.gguf")
    q4 = {k: T_Q4_K for k in ("attn_k.weight", "attn_output.weight", "attn_q.weight", "ffn_gate_exps.weight",
                               "ffn_up_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                               "hc_attn_down_inject.weight", "up.weight", "ssm_beta_alpha.weight", "ssm_out.weight",
                               "ple_key.weight", "ple_value.weight", "output_hc_down.weight", "token_embd.weight")}
    q4.update({k: T_Q6_K for k in ("attn_qkv_gate.weight", "hc_ffn_down_inject.weight", "ffn_down_exps.weight",
                                    "ffn_down_shexp.weight", "attn_v.weight", "output.weight")})
    blob, _, _ = build(np.random.default_rng(a.seed + 1), tpl, vocab, mtypes=q4)
    open(os.path.join(a.out, "synth-q2-q4km.gguf"), "wb").write(blob)
    files["good"].append("synth-q2-q4km.gguf")
    ud = {"ple_key.weight": T_BF16, "ple_value.weight": T_BF16, "token_embd.weight": T_Q5_K,
          "blk.0.ffn_gate_exps.weight": T_IQ4_XS, "blk.0.ffn_up_exps.weight": T_IQ4_XS, "blk.0.ffn_down_exps.weight": T_Q5_K,
          "blk.1.ffn_gate_exps.weight": T_Q4_K, "blk.1.ffn_up_exps.weight": T_Q4_K, "blk.1.ffn_down_exps.weight": T_Q5_K,
          "blk.2.ffn_gate_exps.weight": T_Q5_K, "blk.2.ffn_up_exps.weight": T_Q5_K, "blk.2.ffn_down_exps.weight": T_Q6_K,
          "blk.3.ffn_gate_exps.weight": T_IQ4_XS, "blk.3.ffn_up_exps.weight": T_IQ4_XS, "blk.3.ffn_down_exps.weight": T_Q5_K}
    xl = {k: T_Q5_K if t == T_IQ4_XS else t for k, t in ud.items()}
    xl["token_embd.weight"] = T_IQ4_NL
    for i, (nm, ty) in enumerate((("synth-q3-udq4km.gguf", ud), ("synth-q4-udq4kxl.gguf", xl))):
        blob, _, _ = build(np.random.default_rng(a.seed + 2 + i), tpl, vocab, mtypes=ty, split=True)
        open(os.path.join(a.out, nm), "wb").write(blob)
        files["good"].append(nm)
    for nm, t in (("synth-ple-iq4nl.gguf", T_IQ4_NL), ("synth-ple-q8.gguf", T_Q8_0)):
        open(os.path.join(a.out, nm), "wb").write(build_ple(np.random.default_rng(a.seed + 7), rows, ple_hd, t))
        files["ple"].append(nm)
    if a.joined:
        blob, rows, ple_hd = build(np.random.default_rng(a.seed), tpl, vocab)
        with open(os.path.join(a.out, "synth-q4-joined.gguf"), "wb") as f:
            f.write(joined(blob, build_ple(np.random.default_rng(a.seed + 7), rows, ple_hd, T_IQ4_NL)))
        blob, rows, ple_hd = build(np.random.default_rng(a.seed), tpl, vocab, near=0.02)
        with open(os.path.join(a.out, "synth-q4-layer.gguf"), "wb") as f:
            f.write(joined(blob, build_ple(np.random.default_rng(a.seed + 7), rows, ple_hd, T_IQ4_NL)))
        blob, rows, ple_hd = build(np.random.default_rng(a.seed), tpl, vocab, near=0.02, heads=3, kv_heads=1)
        with open(os.path.join(a.out, "synth-q4-odd.gguf"), "wb") as f:
            f.write(joined(blob, build_ple(np.random.default_rng(a.seed + 7), rows, ple_hd, T_IQ4_NL)))
    json.dump(files, open(os.path.join(a.out, "qwen4.json"), "w"), indent=1)
    print("wrote %d files to %s" % (len(files["good"]) + len(files["ple"]), a.out))


if __name__ == "__main__":
    main()
