#!/usr/bin/env python3
"""gen_deepseek_gguf.py -- small DeepSeek-V4.1-Flash-shaped (deepseek41) GGUF files and their n-gram table.

  gen_deepseek_gguf.py --out DIR [--seed N]

Names, keys and types as the GGUF files of DeepSeek-V4.1-Flash have them, at a fraction of the width: four residual
streams with their coefficients (hc_attn_*, hc_ffn_*), attention with a low-rank query and a grouped low-rank output,
one key / value row for all heads, a sliding window, layers that compress their rows (attn_compressor_*), an index
over those rows (indexer.*), two layers with n-gram rows (engram_*) from one table in a file of its own
(per_layer_token_embd), and experts beside a shared one. Every part of a layer is in the default shape:

  layer  0       window only
         1       window only, n-gram rows
         2, 3    compressed 2 to 1: 2 makes the rows and the index, 3 reads both
         4       makes its own again; n-gram rows
         5 - 7   compressed 1 to 1: 5 also chooses the candidate blocks, 6 reads, 7 chooses anew among the candidates

The window (10), the index's choice (8) and the candidates (3 blocks of 4) are small, so a prompt of 60 tokens goes
past each of them.
"""
import argparse
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_gguf as G  # noqa: E402
import gen_qwen4_gguf as Q  # noqa: E402
import gptoss_test as O  # noqa: E402

U32, U64, F32, STR, ARR, I32, BOOL = G.U32, 10, G.F32, G.STR, G.ARR, G.I32, G.BOOL
T_F32, T_BF16, T_Q8_0, T_MXFP4 = G.T_F32, G.T_BF16, G.T_Q8_0, O.T_MXFP4
P = "deepseek41."
MULTS = [76632096046245, 4839876093313, 35959672319349, 73987337458391, 67716810739261, 51510806800915, 30921347202721, 82619226485591]
SPECIALS = ["<｜begin▁of▁sentence｜>".encode(), "<｜end▁of▁sentence｜>".encode(), "<｜▁pad▁｜>".encode(),
            "<｜User｜>".encode(), "<｜Assistant｜>".encode(), b"<think>", b"</think>"]

# (the engines know a template by the tokens in it: this one is the DeepSeek-R1 kind)
TEMPLATE = "{{ messages }}<｜User｜><｜Assistant｜>".encode()
# the release's own format: its special tokens and a template that has their texts
CHAT = {k: v.encode() for k, v in dict(bos="<｜begin▁of▁sentence｜>", eos="<｜end▁of▁sentence｜>", pad="<｜▁pad▁｜>", user="<｜User｜>",
                                       asst="<｜Assistant｜>", system="<｜System｜>", think="<think>", ethink="</think>", dsml="｜DSML｜").items()}
CHAT_TEMPLATE = "{{ messages }}<｜System｜><｜User｜><｜Assistant｜><think><｜DSML｜ calls>".encode()


def primes(start, n):
    """The first n primes from start on: one size for each layer, n-gram length and head."""
    out, c = [], start
    while len(out) < n:
        if c > 1 and all(c % d for d in range(2, int(c ** 0.5) + 1)):
            out.append(c)
        c += 1
    return out


def shape(**kw):
    """The default shape, or one with other numbers."""
    z = dict(dim=128, heads=8, hd=64, rot=32, qr=64, groups=4, orank=32, window=10, ctx=4096, experts=12, used=3, ffn=96,
             ratios=(0, 0, 2, 2, 2, 1, 1, 1), kv_from=(2, 4, 5), index_from=(2, 4, 5, 7), cand_from=5, cand_blocks=3, cand_size=4,
             ih=4, ihd=64, topk=8, engram=(1, 4), ngram=4, per=2, ehd=64, buckets=300, factor=16.0, orig=64,
             small_vocab=700, scale=1.5, clamp=10.0, edge=False)
    assert not set(kw) - set(z), "no such number: %s" % (set(kw) - set(z))
    z.update(kw)
    return z


def build(rng, vocab=None, template=TEMPLATE, dense=T_BF16, drop_key=None, **kw):
    """The model's file."""
    z = shape(**kw)
    tokens, types, merges = vocab or O.vocabulary(rng, specials=SPECIALS, words=(b"user", b"assistant", b" the", b" model"))
    nv, L, dim = len(tokens), len(z["ratios"]), z["dim"]
    n_rows = (z["ngram"] - 1) * z["per"]
    sizes = primes(z["buckets"], n_rows * len(z["engram"]))
    offs = [sum(sizes[:i]) for i in range(len(sizes))]
    keys = [("general.architecture", STR, b"deepseek41"), ("general.name", STR, b"synthetic deepseek41"),
            (P + "block_count", U32, L), (P + "context_length", U32, z["ctx"]), (P + "embedding_length", U32, dim),
            (P + "attention.head_count", U32, z["heads"]), (P + "attention.head_count_kv", U32, 1),
            (P + "rope.scaling.type", STR, b"yarn"), (P + "rope.scaling.factor", F32, z["factor"]),
            (P + "rope.scaling.original_context_length", U32, z["orig"]), (P + "rope.scaling.yarn_beta_fast", F32, 32.0),
            (P + "rope.scaling.yarn_beta_slow", F32, 1.0), (P + "rope.freq_base", F32, 10000.0),
            (P + "attention.layer_norm_rms_epsilon", F32, 1e-20), (P + "expert_count", U32, z["experts"]),
            (P + "expert_used_count", U32, z["used"]), (P + "expert_gating_func", U32, 4),
            (P + "attention.key_length", U32, z["hd"]), (P + "attention.value_length", U32, z["hd"]),
            (P + "rope.dimension_count", U32, z["rot"]), (P + "attention.q_lora_rank", U32, z["qr"]),
            (P + "attention.sliding_window", U32, z["window"]), (P + "expert_feed_forward_length", U32, z["ffn"]),
            (P + "expert_shared_count", U32, 1), (P + "expert_weights_scale", F32, z["scale"]), (P + "expert_weights_norm", BOOL, True),
            (P + "attention.indexer.head_count", U32, z["ih"]), (P + "attention.indexer.key_length", U32, z["ihd"]),
            (P + "attention.indexer.top_k", U32, z["topk"]), (P + "attention.output_group_count", U32, z["groups"]),
            (P + "attention.output_lora_rank", U32, z["orank"]), (P + "attention.compress_rope_freq_base", F32, 160000.0),
            (P + "hyper_connection.count", U32, 4), (P + "hyper_connection.sinkhorn_iterations", U32, 20),
            (P + "hyper_connection.epsilon", F32, 1e-6), (P + "embedding_length_out", U32, 4 * dim),
            (P + "attention.indexer.candidate_source_layer", I32, z["cand_from"]),
            (P + "attention.indexer.candidate_top_k_blocks", U32, z["cand_blocks"]),
            (P + "attention.indexer.candidate_block_size", U32, z["cand_size"]),
            (P + "ple.ngram_size", U32, z["ngram"]), (P + "ple.heads_per_ngram", U32, z["per"]),
            (P + "embedding_length_per_layer_input", U32, z["ehd"]), (P + "engram.vocab_size", U32, z["buckets"]),
            (P + "engram.pad_token_id", U32, O.SPECIAL_AT + 2), (P + "engram.compressed_vocab_size", U32, z["small_vocab"]),
            ("tokenizer.ggml.model", STR, b"gpt2"), ("tokenizer.ggml.pre", STR, b"joyai-llm"),
            ("tokenizer.ggml.tokens", ARR, (STR, tokens)), ("tokenizer.ggml.token_type", ARR, (I32, types)),
            ("tokenizer.ggml.merges", ARR, (STR, merges)), ("tokenizer.ggml.bos_token_id", U32, O.SPECIAL_AT),
            ("tokenizer.ggml.eos_token_id", U32, O.SPECIAL_AT + 1), ("tokenizer.ggml.add_bos_token", BOOL, False),
            ("tokenizer.chat_template", STR, template), ("general.quantization_version", U32, 2), ("general.file_type", U32, 38)]
    lists = [(P + "attention.compress_ratios", I32, z["ratios"] + (0,)),        # (the file's has the drafter's layers too)
             (P + "attention.kv_source_layers", U32, z["kv_from"]), (P + "attention.indexer.source_layers", U32, z["index_from"]),
             (P + "swiglu_clamp_exp", F32, [z["clamp"]] * L), (P + "swiglu_clamp_shexp", F32, [z["clamp"]] * L),
             (P + "ple.layers", U32, z["engram"]), (P + "ple.layer_multipliers", U64, MULTS[:z["ngram"] * len(z["engram"])]),
             (P + "ple.head_offsets", U64, offs), (P + "ple.head_vocab_sizes", U64, sizes),
             (P + "engram.token_map", I32, [int(x) for x in rng.integers(0, z["small_vocab"], nv)])]
    keys, lists = [k for k in keys if k[0] != drop_key], [k for k in lists if k[0] != drop_key]
    pack = {U32: "<I", I32: "<i", U64: "<Q", F32: "<f"}
    blob = b"".join(G.kv(*k) for k in keys) + b"".join(
        G.s(k.encode()) + struct.pack("<IIQ", ARR, t, len(v)) + b"".join(struct.pack(pack[t], x) for x in v) for k, t, v in lists)

    q = z["heads"] * z["hd"]
    tens = [("token_embd.weight", dense, [dim, nv]), ("output.weight", dense, [dim, nv]), ("output_norm.weight", T_F32, [dim])]
    for l, ratio in enumerate(z["ratios"]):
        b, add = "blk.%d." % l, []
        add += [("attn_norm", T_F32, [dim]), ("attn_q_a", dense, [dim, z["qr"]]), ("attn_q_a_norm", T_F32, [z["qr"]]),
                ("attn_q_b", dense, [z["qr"], q]), ("attn_kv", dense, [dim, z["hd"]]), ("attn_kv_a_norm", T_F32, [z["hd"]]),
                ("attn_output_a", dense, [q // z["groups"], z["groups"] * z["orank"]]), ("attn_output_b", dense, [z["groups"] * z["orank"], dim]),
                ("attn_sinks", T_F32, [z["heads"]])]
        if l in z["kv_from"]:
            add += [("attn_compressor_kv", T_BF16, [dim, z["hd"]]), ("attn_compressor_norm", T_F32, [z["hd"]]),
                    ("indexer.attn_k", T_BF16, [z["hd"], z["ihd"]]), ("indexer.k_norm", T_F32, [z["ihd"]])]
            add += [("attn_compressor_gate", T_BF16, [dim, z["hd"]])] if ratio > 1 else []
        if l in z["index_from"]:
            add += [("indexer.attn_q_b", dense, [z["qr"], z["ih"] * z["ihd"]]), ("indexer.proj", T_BF16, [dim, z["ih"]])]
        if l in z["engram"]:
            add += [("engram_kv", dense, [n_rows * z["ehd"], 5 * dim]), ("engram_gate", T_F32, [dim, 4])]
        add += [("ffn_norm", T_F32, [dim]), ("ffn_gate_inp", T_F32, [dim, z["experts"]]),
                ("ffn_gate_exps", T_MXFP4, [dim, z["ffn"], z["experts"]]), ("ffn_up_exps", T_MXFP4, [dim, z["ffn"], z["experts"]]),
                ("ffn_down_exps", T_MXFP4, [z["ffn"], dim, z["experts"]]), ("ffn_gate_shexp", dense, [dim, z["ffn"]]),
                ("ffn_up_shexp", dense, [dim, z["ffn"]]), ("ffn_down_shexp", dense, [z["ffn"], dim])]
        for x in ("attn", "ffn"):
            add += [("hc_%s_fn" % x, T_F32, [4 * dim, 24]), ("hc_%s_base" % x, T_F32, [24]), ("hc_%s_scale" % x, T_F32, [3])]
        tens += [(b + n + ".weight", t, d) for n, t, d in add] + [(b + "exp_probs_b.bias", T_F32, [z["experts"]]), (b + "exp_probs_b_vl.bias", T_F32, [z["experts"]])]

    def fill(name, t, dims):
        n, floats = int(np.prod(dims)), lambda v: np.asarray(v, np.float32).tobytes()
        if t == T_MXFP4:
            return O.mxfp4_tensor(rng, dims[1] * dims[2], dims[0])
        if t == T_F32:
            if z["edge"] and "_scale" in name:      # exponentials to both ends
                return floats(rng.normal(0, 40.0, n))
            if z["edge"] and name.startswith("blk.%d.indexer.k_norm" % z["kv_from"][-2]):     # keys of nothing but zeros: equal scores
                return floats(rng.uniform(0.5e-21, 1.5e-21, n))
            if z["edge"] and any(x in name for x in ("attn_kv_a_norm", "compressor_norm", "indexer.k_norm")):
                # (blocks of 16 and 32 values below every limit of the small floats' scales)
                return floats(np.repeat(rng.choice([1, 0.02, 1e-3, 1e-6, 1e-21, 0], (n + 15) // 16), 16)[:n] * rng.uniform(0.5, 1.5, n))
            if z["edge"] and "engram_gate" in name:  # a stream whose product is 0
                return floats(np.repeat([1, 0, 1e-9, -1], dims[0]) * rng.uniform(0.5, 1.5, n))
            if "hc_" in name and "_fn" in name:
                return floats(rng.normal(0, 2.0 / np.sqrt(dims[0]), n))
            if "hc_" in name or "sinks" in name:
                return floats(rng.normal(0, 1.0, n))
            if "exp_probs" in name:
                return floats(rng.normal(0, 0.1, n))
            if "ffn_gate_inp" in name:
                return floats(rng.normal(0, 1.0 / np.sqrt(dims[0]), n))
            return floats(rng.uniform(0.5, 1.5, n))
        if t == T_BF16:
            gain = 2.0 if "compressor_gate" in name else 1.0
            return (rng.normal(0, gain / np.sqrt(dims[0]), n).astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
        return Q.MAKE[t](rng, dims[1], dims[0])

    return Q.gguf(blob, len(keys) + len(lists), tens, rng, fill), sum(sizes), z["ehd"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--joined", action="store_true", help="also synth-ds-joined.gguf, which has the table inside")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    blob, rows, width = build(np.random.default_rng(a.seed))
    for name, data in (("synth-ds.gguf", blob), ("synth-ds.gguf.ple", Q.build_ple(np.random.default_rng(a.seed + 1), rows, width, T_Q8_0))):
        with open(os.path.join(a.out, name), "wb") as f:
            f.write(data)
    if a.joined:        # one file with the table among its tensors, as llama-gguf-split --merge makes it
        vocab = O.vocabulary(np.random.default_rng(3), specials=list(CHAT.values()), words=(b"user", b" the", b"Reasoning"))
        blob, rows, width = build(np.random.default_rng(a.seed), vocab=vocab, template=CHAT_TEMPLATE, ctx=8192)
        with open(os.path.join(a.out, "synth-ds-joined.gguf"), "wb") as f:
            f.write(Q.joined(blob, Q.build_ple(np.random.default_rng(a.seed + 1), rows, width, T_Q8_0)))


if __name__ == "__main__":
    main()
