#!/usr/bin/env python3
"""gen_fam_gguf.py --out DIR -- small GGUF files of the dense families after
Qwen3 in a Q4_K_M file's types, shaped for the GPU op runtime's rows (head
dim 128, every row a multiple of 256), for the exact-mode prompt checks on
the SASS emulator and on a GPU (scripts/gpu/exact_prompts.sh) against the
CPU engine:

  synth-ll-g4.gguf    llama: 2 heads on 1 KV head (dim 256), tied Q6_K embedding,
                      rope_freqs.weight (Llama 3.1+ frequency scaling)
  synth-ll-g4u.gguf   llama: 4 heads on 1 KV head (dim 512), a Q4_K embedding and an
                      untied Q6_K output.weight (Mistral v0.3's Q4_K_M types)
  synth-q2-g4.gguf    qwen2: 4 heads on 2 KV heads (dim 512), q / k / v biases, tied
                      Q6_K embedding
  synth-gr-g4.gguf    granite: 4 heads on 1 KV head (dim 512), its four scales, tied Q6_K
                      embedding, a vocabulary of 4099 (refact, Granite 3.1's
                      template)
  synth-phi3-g4.gguf  phi3 (Phi-4-mini's types): 4 heads on 2 KV heads (dim 512), RoPE
                      on the first 96 dims, LongRoPE factors and attn_factor
                      (context 8192, 256 the original one), attn_qkv Q5_K,
                      attn_output and ffn_up (gate | up) Q4_K, ffn_down Q6_K in
                      layers 0 and 2 (Q4_K in 1), tied Q6_K embedding;
                      aarch64/tests/phi3_test.py's vocabulary and template

Each: head dim 128, FFN 512, 3 layers, attn_q, attn_k, attn_output, ffn_gate, ffn_up Q4_K; attn_v
and ffn_down Q6_K in layers 0 and 2, Q4_K in layer 1; the Qwen vocabulary
of aarch64/tests/gen_gguf.py (pre smollm and SmolLM2's template for llama,
qwen2 and the Qwen3 template for qwen2; granite: gen_gguf's Granite vocabulary).
"""
import argparse
import os
import struct
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "aarch64", "tests"))
import gen_gguf as g  # noqa: E402


def build(rng, arch, heads, kv_heads, untied=False, bias=False, ropef=False):
    hidden, layers, hd = 512, 3, 128
    dim = heads * hd                    # the CPU engines: q_dim = dim for these families
    a = arch
    eos, pad, bos = 151645, 151643, 151643
    if arch == "granite":
        tokens, types, merges = g.arch_vocabulary(rng, "granite", 4099)
        pre, tpl = b"refact", open(os.path.join(g.HERE, "granite31_chat_template.jinja"), "rb").read()
        eos = pad = bos = [i for i, t in enumerate(tokens) if t == b"<|end_of_text|>"][0]
    else:
        tokens, types, merges = g.vocabulary(rng)
    if arch == "llama":
        pre, tpl = b"smollm", open(os.path.join(g.HERE, "smollm2_chat_template.jinja"), "rb").read()
    elif arch == "qwen2":
        pre, tpl = b"qwen2", open(os.path.join(g.HERE, "qwen3_chat_template.jinja"), "rb").read()
    keys = [("general.architecture", g.STR, arch.encode()), ("general.type", g.STR, b"model"),
            ("general.name", g.STR, b"synthetic"), (a + ".block_count", g.U32, layers),
            (a + ".context_length", g.U32, 512), (a + ".embedding_length", g.U32, dim),
            (a + ".feed_forward_length", g.U32, hidden), (a + ".attention.head_count", g.U32, heads),
            (a + ".attention.head_count_kv", g.U32, kv_heads),
            (a + ".rope.freq_base", g.F32, {"llama": 500000.0, "qwen2": 1000000.0, "granite": 10000000.0}[arch]),
            (a + ".attention.layer_norm_rms_epsilon", g.F32, 1e-5 if arch == "llama" else 1e-6),
            (a + ".rope.dimension_count", g.U32, hd), (a + ".vocab_size", g.U32, len(tokens)),
            ("tokenizer.ggml.model", g.STR, b"gpt2"), ("tokenizer.ggml.pre", g.STR, pre),
            ("tokenizer.ggml.tokens", g.ARR, (g.STR, tokens)), ("tokenizer.ggml.token_type", g.ARR, (g.I32, types)),
            ("tokenizer.ggml.merges", g.ARR, (g.STR, merges)),
            ("tokenizer.ggml.eos_token_id", g.U32, eos), ("tokenizer.ggml.padding_token_id", g.U32, pad),
            ("tokenizer.ggml.bos_token_id", g.U32, bos), ("tokenizer.ggml.add_bos_token", g.BOOL, False),
            ("tokenizer.chat_template", g.STR, tpl), ("general.quantization_version", g.U32, 2),
            ("general.file_type", g.U32, 15)]
    if arch == "granite":
        keys += [(a + "." + k, g.F32, v) for k, v in g.GRANITE_SCALES.items()]
    q, kvd = heads * hd, kv_heads * hd
    emb_t = g.T_Q4_K if untied else g.T_Q6_K
    tens = [("output_norm.weight", g.T_F32, [dim]), ("token_embd.weight", emb_t, [dim, len(tokens)])]
    if ropef:
        tens.append(("rope_freqs.weight", g.T_F32, [hd // 2]))
    for l in range(layers):
        b = "blk.%d." % l
        six = g.T_Q6_K if l != 1 else g.T_Q4_K
        tens += [(b + "attn_k.weight", g.T_Q4_K, [dim, kvd]), (b + "attn_norm.weight", g.T_F32, [dim]),
                 (b + "attn_output.weight", g.T_Q4_K, [q, dim]), (b + "attn_q.weight", g.T_Q4_K, [dim, q]),
                 (b + "attn_v.weight", six, [dim, kvd]), (b + "ffn_down.weight", six, [hidden, dim]),
                 (b + "ffn_gate.weight", g.T_Q4_K, [dim, hidden]), (b + "ffn_norm.weight", g.T_F32, [dim]),
                 (b + "ffn_up.weight", g.T_Q4_K, [dim, hidden])]
        if bias:
            tens += [(b + "attn_q.bias", g.T_F32, [q]), (b + "attn_k.bias", g.T_F32, [kvd]),
                     (b + "attn_v.bias", g.T_F32, [kvd])]
    if untied:
        tens.append(("output.weight", g.T_Q6_K, [dim, len(tokens)]))
    g.MAKE[g.T_Q6_K] = g.q6k_tensor
    data = bytearray()
    infos = b""
    for name, t, dims in tens:
        data += b"\0" * (-len(data) % 32)
        off = len(data)
        if name == "rope_freqs.weight":
            # llama.cpp's llama3 factors: 1 for the high frequencies, the scale
            # factor for the low, a ramp between
            f = np.ones(hd // 2, np.float32)
            f[40:] = 8.0
            f[28:40] = np.linspace(1.5, 7.5, 12, dtype=np.float32)
            data += f.tobytes()
        elif len(dims) == 1:
            if name.endswith(".bias"):
                data += rng.normal(0, 0.5, dims[0]).astype(np.float32).tobytes()
            else:
                data += rng.uniform(0.5, 1.5, dims[0]).astype(np.float32).tobytes()
        else:
            data += g.MAKE[t](rng, dims[1], dims[0])
        infos += g.s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(keys)) + b"".join(g.kv(*k) for k in keys) + infos
    return head + b"\0" * (-len(head) % 32) + bytes(data)


def build_phi3(rng):
    import math
    import phi3_test as p3
    dim, hidden, layers, heads, kv_heads, hd, rot, ctx, orig = 512, 512, 3, 4, 2, 128, 96, 8192, 256
    tokens, types, merges = p3.vocabulary(rng)
    a = "phi3."
    keys = [("general.architecture", g.STR, b"phi3"), ("general.name", g.STR, b"synthetic phi3"),
            (a + "context_length", g.U32, ctx), (a + "embedding_length", g.U32, dim),
            (a + "feed_forward_length", g.U32, hidden), (a + "block_count", g.U32, layers),
            (a + "attention.head_count", g.U32, heads), (a + "attention.head_count_kv", g.U32, kv_heads),
            (a + "attention.layer_norm_rms_epsilon", g.F32, 1e-5), (a + "rope.freq_base", g.F32, 10000.0),
            (a + "attention.sliding_window", g.U32, 262144), (a + "rope.dimension_count", g.U32, rot),
            (a + "rope.scaling.original_context_length", g.U32, orig),
            (a + "rope.scaling.attn_factor", g.F32, math.sqrt(1 + math.log(ctx / orig) / math.log(orig))),
            ("tokenizer.ggml.model", g.STR, b"gpt2"), ("tokenizer.ggml.pre", g.STR, b"gpt-4o"),
            ("tokenizer.ggml.tokens", g.ARR, (g.STR, tokens)), ("tokenizer.ggml.token_type", g.ARR, (g.I32, types)),
            ("tokenizer.ggml.merges", g.ARR, (g.STR, merges)), ("tokenizer.ggml.bos_token_id", g.U32, p3.SPECIAL_AT),
            ("tokenizer.ggml.eos_token_id", g.U32, p3.SPECIAL_AT), ("tokenizer.ggml.add_bos_token", g.BOOL, False),
            ("tokenizer.chat_template", g.STR, p3.TEMPLATE), ("general.file_type", g.U32, 15)]
    q, kvd, half = heads * hd, kv_heads * hd, rot // 2
    tens = [("output_norm.weight", g.T_F32, [dim], None), ("token_embd.weight", g.T_Q6_K, [dim, len(tokens)], None),
            ("rope_factors_long.weight", g.T_F32, [half], rng.uniform(4.0, 40.0, half)),
            ("rope_factors_short.weight", g.T_F32, [half], rng.uniform(1.0, 3.0, half))]
    for l in range(layers):
        b = "blk.%d." % l
        six = g.T_Q6_K if l != 1 else g.T_Q4_K
        tens += [(b + "attn_norm.weight", g.T_F32, [dim], None), (b + "attn_output.weight", g.T_Q4_K, [q, dim], None),
                 (b + "attn_qkv.weight", g.T_Q5_K, [dim, q + 2 * kvd], None),
                 (b + "ffn_down.weight", six, [hidden, dim], None), (b + "ffn_norm.weight", g.T_F32, [dim], None),
                 (b + "ffn_up.weight", g.T_Q4_K, [dim, 2 * hidden], None)]
    g.MAKE[g.T_Q6_K] = g.q6k_tensor
    data, infos = bytearray(), b""
    for name, t, dims, vals in tens:
        data += b"\0" * (-len(data) % 32)
        off = len(data)
        if len(dims) == 1:
            v = rng.uniform(0.5, 1.5, dims[0]) if vals is None else vals
            data += np.asarray(v, np.float32).tobytes()
        else:
            data += g.MAKE[t](rng, dims[1], dims[0])
        infos += g.s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(keys)) + b"".join(g.kv(*k) for k in keys) + infos
    return head + b"\0" * (-len(head) % 32) + bytes(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, kw in (("synth-ll-g4.gguf", dict(arch="llama", heads=2, kv_heads=1, ropef=True)),
                     ("synth-ll-g4u.gguf", dict(arch="llama", heads=4, kv_heads=1, untied=True)),
                     ("synth-q2-g4.gguf", dict(arch="qwen2", heads=4, kv_heads=2, bias=True)),
                     ("synth-gr-g4.gguf", dict(arch="granite", heads=4, kv_heads=1))):
        blob = build(np.random.default_rng(a.seed + len(name)), **kw)
        open(os.path.join(a.out, name), "wb").write(blob)
        print("%s: %d bytes" % (name, len(blob)))
    name = "synth-phi3-g4.gguf"
    blob = build_phi3(np.random.default_rng(a.seed + len(name)))
    open(os.path.join(a.out, name), "wb").write(blob)
    print("%s: %d bytes" % (name, len(blob)))


if __name__ == "__main__":
    main()
