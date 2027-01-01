#!/usr/bin/env python3
"""gen_fam_gguf.py --out DIR -- small GGUF files of the dense families after
Qwen3 in a Q4_K_M file's types, shaped for the GPU op runtime's rows (head
dim 128 or 64, every row a multiple of 256, or of 128 in a Q8_0 file), for the exact-mode prompt checks on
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
  synth-ll-h64.gguf   llama, heads of 64 (Llama-3.2-1B): 4 heads on 1 KV head (dim 256), tied Q6_K
                      embedding, rope_freqs.weight; every other matrix Q4_K, so that prompts and
                      generated tokens read the same rows (docs/EXACT.md)
  synth-gr-h64.gguf   granite, heads of 64: 8 heads on 8 KV heads (dim 512; SmolLM2-1.7B's grouping);
                      the types of synth-ll-h64
  synth-q2-h64.gguf   qwen2, heads of 64, every matrix Q8_0 (Qwen2.5-0.5B's Q8_0 file): 6 heads on
                      2 KV heads (dim 384: rows that are no multiple of 256), an untied output.weight
  synth-phi3-g4.gguf  phi3 (Phi-4-mini's types): 4 heads on 2 KV heads (dim 512), RoPE
                      on the first 96 dims, LongRoPE factors and attn_factor
                      (context 8192, 256 the original one), attn_qkv Q5_K,
                      attn_output and ffn_up (gate | up) Q4_K, ffn_down Q6_K in
                      layers 0 and 2 (Q4_K in 1), tied Q6_K embedding;
                      aarch64/tests/phi3_test.py's vocabulary and template

  synth-q35-g4.gguf   qwen35 (Unsloth's Qwen3.5-4B types): dim and FFN 256, 3 layers, Gated DeltaNet (1 key
                      and 2 value heads) in 0 and 2, gated attention (4 heads of 256 on 1 KV
                      head) in 1; attn_qkv and ssm_out Q5_K, ssm_alpha and ssm_beta Q8_0,
                      ffn_down Q6_K (Q4_K in 2), attn_v and the tied embedding Q6_K
  synth-q35-q4s.gguf  (with --only) the same with an FFN of 1024 and ffn_down Q5_K in layers 0 and 1, as Q4_K_S files have it in some
  synth-q35-w512.gguf (with --only) synth-q35-g4 with rows of 512 values: its tied head is one that every kernel for the file's own Q6_K rows takes
  synth-q35-27b.gguf  qwen35 in the shape of Qwen3.8-27B (lmstudio-community's Q4_K_M types): synth-q35-g4's
                      sizes, but 12 heads on 2 KV heads (6 a KV head), 2 key and 6 value heads (no
                      power of two), ssm_alpha and ssm_beta F32 in 0 and Q4_K in 2, attn_qkv Q6_K in
                      0, the rest Q4_K, a Q4_K embedding, an untied Q6_K output.weight, and an MTP
                      block after the layers
  synth-q35-27w.gguf  (with --only) synth-q35-27b with Qwen3.8-27B's feed-forward width, 17,408
  synth-q3moe-g4.gguf  qwen3moe (Qwen's Qwen3-30B-A3B Q4_K_M types): dim 512, 2 layers, 8 heads of 128 on 1 KV
                      head, 8 experts of 256, 3 a token; the experts' down rows Q6_K in 0, Q4_K in 1,
                      attn_v Q6_K in 0, a Q4_K embedding, an untied Q6_K output.weight
  synth-gptoss.gguf    gpt-oss (OpenAI's gpt-oss-20b's types: Q8_0 attention, MXFP4 experts): dim 320, 3 layers, 8 heads
                       of 64 on 1 KV head, a window of 5 on layers 0 and 2, 8 experts of width 192, 4 a token
  synth-gptoss-e.gguf  the same with 32 experts, dim 192, 4 heads, a window of 3, subnormal scales and zero blocks
  synth-gptoss-q8.gguf  one layer of it with Q8_0 experts
  synth-q35moe-g4.gguf  qwen35moe (Unsloth's Qwen3.5-35B-A3B Q4_K_M types): dim 512, 2 layers, Gated DeltaNet (1
                      key and 2 value heads) in 0, gated attention (8 heads of 256 on 1 KV head) in 1;
                      16 experts of 256, 4 a token: gate and up Q4_K, down Q5_K (Q6_K in 1); the shared
                      expert, every projection and the embedding Q8_0, an untied Q6_K output.weight
  synth-q3moe-f4.gguf, synth-q35moe-f4.gguf  the two in shapes that fast mode takes too: rows of 1024, 8 of 128 or 256 experts
  synth-q35moe-f6.gguf  (with --only) the second of them with Q6_K down rows in layer 1, as the real files have in some
  synth-q35moe-g5.gguf  (with --only) synth-q35moe-g4 with the experts and the shared one all in Q5_K
  synth-q35moe-mtp.gguf  (with --only) g4's shape with the layer that guesses (nextn), whose gates are BF16; 7 of 10 experts a token
  synth-q36moe-f4.gguf  (with --only) the second with rows of 2048, 12 value heads, F32 ssm_alpha and ssm_beta
  synth-nm-g4.gguf    nemotron_h (the types of NVIDIA's Nemotron 3 Nano 4B Q4_K_M): dim 192 (3136's kind: a multiple of
                      128 and 64 more), blocks M F A M F; a mixer has 16 heads of 80, state 128, 8 groups (ssm_in's
                      4,624 rows no multiple of 64); attention 10 heads of 128 on 2 KV heads (5 each); FFN 512; the
                      matrices with rows of 192 Q5_0, the others Q4_K, an untied Q8_0 output.weight
  synth-nm-f4.gguf    the same types and mixer, rows of 1,088 values and an FFN of 4,096: tiles of 128 rows by 128 tokens in fast mode
  synth-nm-v8.gguf    (with --only) the same with attn_v in Q8_0: q, k and v are products of their own
  synth-nl-g4.gguf    nemotron_h_moe (Nemotron 3.5 Lightning 30B-A3B's Q4_0 file): dim 384, a mixer and an attention
                      layer (16 heads of 128 on 1 KV head), each with 16 experts of 192 (6 used) and a shared one of 384;
                      Q4_0 experts, the rest Q8_0
  synth-nl-g5.gguf    the same with Nemotron 3 Nano 30B-A3B's Q4_K_M types (Q5_0, Q5_1, Q8_0, Q4_K)
  synth-gh-g4.gguf    granitehybrid (IBM's Granite 4.0-H micro Q4_K_M): dim 256, 4 layers, Mamba-2 (8 heads of 64, state
                      128, one group) but for layer 2, attention (4 heads of 64 on 1 KV head); FFN 512; ssm_out and
                      the tied embedding Q6_K, the rest Q4_K
  synth-gh-g6.gguf    the same with heads of 128 (h-1b: 2 on 1 KV head), Q6_K attn_v and ffn_down, Q8_0 ssm_in

  synth-gm-g16.gguf   gemma4 (unsloth's gemma-4-12b Q4_K_M types): dim 256, FFN 512, 3 layers: two sliding-window ones
                      (window 6; 16 heads of 256 on 8 KV heads), one global (16 heads of 512 on 1 KV head, no
                      attn_v); attn_v and ffn_down Q6_K in layer 0, Q4_K in 1; ffn_down Q6_K in 2; every
                      other matrix and the tied embedding Q4_K; aarch64/tests/gemma_test.py's vocabulary
  synth-gm-g8.gguf    gemma4 (the 31B's grouping): 8 heads on 4 KV heads of 256, and on 1 KV head of 512; Q8_0 and
                      other types: attn_output, ffn_gate and ffn_up Q6_K in layer 0, attn_q, attn_k and attn_v Q6_K
                      in 0, attn_q and attn_k Q6_K in 2, a Q6_K embedding
  synth-gm-g8a.gguf, synth-gm-g8b.gguf   (with --only alone) for fast mode's logits: g8 with a Q4_K embedding, and g8
                      with every matrix but the Q6_K embedding Q4_K.  g8 itself magnifies roundings: the CPU
                      engine's --fast is 0.02 of the logits' spread off there.  These two have seeds of their
                      own, with which it's at most 0.003 off
  synth-gm-g8q.gguf   g8 with every matrix and the embedding Q8_0 (the 31B's Q8_0 file)
  synth-gm-a4b.gguf   gemma4 (26B-A4B): g16's attention on 8 and 2 KV heads; 16 experts of width 192, 8 used, beside a
                      dense feed-forward of 320 (the real 704 and 2112 are no multiples of 256 either); the down
                      matrices, dense and experts': Q5_1 and Q5_1 in layer 0, Q5_0 and Q8_0 in 1, Q8_0 and Q5_0
                      in 2; the experts' gate | up Q4_K, in layer 1 Q6_K
  synth-gm-e2q.gguf, synth-gm-e2b.gguf   gemma4 (E2B's and E4B's): per-layer inputs, 8 heads on 1 KV head, five layers of which
                      the last two read the caches of the two before them, with a wider FFN; every matrix Q8_0, or Q4_K but for the
                      down matrices and those of the per-layer inputs (their table Q4_K)
  synth-gm-e4b.gguf   (with --only) the same in the mixture of E4B's Q4_K_M file: attn_v and ffn_down Q6_K in the first layer
                      and in the last two, which have a k and a v that nobody reads
  synth-q3-tools.gguf  (with --only) qwen3 (every matrix Q8_0): dim 512, 2 layers, 4 heads of 128 on 2 KV heads, with <tool_call> and
                      the others in its vocabulary (gpu/vfio/choice_test.py)
  synth-q35-tools.gguf  (with --only) synth-q35-g4's shape, the same
  synth-q4-tools.gguf, synth-q4-tools.gguf.ple  (with --only) Qwen4, in the types of Unsloth's UD-IQ4_XS of Qwen4-35B-A3B, the same
  synth-ll-tools.gguf, synth-gr-tools.gguf  (with --only) synth-ll-g4 and synth-gr-g4 with a context that a conversation with tools fits in
  synth-gm-tools.gguf  (with --only) synth-gm-g16's shape, with Gemma 4's own tokens for calls: <|tool_call>, <|"|> and the others
  synth-nl-tools.gguf  (with --only) synth-nl-g4's shape, with Nemotron 3.5 Lightning's own template and <tool_call> and the others
  synth-gm-a4m.gguf   gemma4 (26B-A4B in a Q4_K_M file's types): Q4_K, the values and a layer's gate and up Q6_K
  synth-gm-a4q.gguf   gemma4 (26B-A4B in Unsloth's UD-Q4_K_M types): attention, dense feed-forward and embedding Q8_0,
                      the experts' gate | up Q4_K, their down matrices Q5_1 (Q8_0 in 2); the rest as a4b.
                      A seed with which the CPU engine's --fast is at most 0.02 off (g8q too)
  synth-gm-ag.gguf    (with --only) the same without a sliding layer: 16 heads of 512 on 2 KV heads in each

The others: head dim 128 (h64: 64), FFN 512, 3 layers, attn_q, attn_k, attn_output, ffn_gate, ffn_up Q4_K; attn_v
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


def build(rng, arch, heads, kv_heads, untied=False, bias=False, ropef=False, hd=128, q8=False, six=True, hidden=512, layers=3):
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
    q4 = g.T_Q8_0 if q8 else g.T_Q4_K
    emb_t = q4 if untied or q8 else g.T_Q6_K
    tens = [("output_norm.weight", g.T_F32, [dim]), ("token_embd.weight", emb_t, [dim, len(tokens)])]
    if ropef:
        tens.append(("rope_freqs.weight", g.T_F32, [hd // 2]))
    for l in range(layers):
        b = "blk.%d." % l
        vd = g.T_Q6_K if six and not q8 and l != 1 else q4
        tens += [(b + "attn_k.weight", q4, [dim, kvd]), (b + "attn_norm.weight", g.T_F32, [dim]),
                 (b + "attn_output.weight", q4, [q, dim]), (b + "attn_q.weight", q4, [dim, q]),
                 (b + "attn_v.weight", vd, [dim, kvd]), (b + "ffn_down.weight", vd, [hidden, dim]),
                 (b + "ffn_gate.weight", q4, [dim, hidden]), (b + "ffn_norm.weight", g.T_F32, [dim]),
                 (b + "ffn_up.weight", q4, [dim, hidden])]
        if bias:
            tens += [(b + "attn_q.bias", g.T_F32, [q]), (b + "attn_k.bias", g.T_F32, [kvd]),
                     (b + "attn_v.bias", g.T_F32, [kvd])]
    if untied:
        tens.append(("output.weight", q4 if q8 else g.T_Q6_K, [dim, len(tokens)]))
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
            a, b = hd * 7 // 32, hd * 5 // 16
            f[b:] = 8.0
            f[a:b] = np.linspace(1.5, 7.5, b - a, dtype=np.float32)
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


def build_phi3(rng, orig=256, shape=(512, 512, 3, 4, 2, 128, 96)):
    import math
    import phi3_test as p3
    (dim, hidden, layers, heads, kv_heads, hd, rot), ctx = shape, 8192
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


# synth-q35-ud: the matrices that Unsloth's Qwen3.8-27B-UD-Q4_K_M keeps in other types than a plain Q4_K_M, by layer
UD = {0: dict(ffn_gate="XS", ffn_up=g.T_Q4_K, ffn_down="NL", attn_qkv="XS", attn_gate="NL", ssm_out="XS", ssm_alpha=g.T_Q8_0, ssm_beta=g.T_Q8_0),
      1: dict(ffn_gate=g.T_Q5_K, ffn_up="XS", ffn_down=g.T_Q5_K, attn_q="XS", attn_k=g.T_Q8_0, attn_v=g.T_Q8_0, attn_output=g.T_Q3_K),
      2: dict(ffn_gate="NL", ffn_up=g.T_Q6_K, ffn_down="XS", attn_qkv="NL", attn_gate=g.T_Q5_K, ssm_out=g.T_IQ3_S, ssm_alpha=g.T_Q8_0, ssm_beta=g.T_Q8_0)}


def build_q35(rng, big=False, ud=False, small=False, ffn=256, q8=False, width=0):
    """build35's file (aarch64/tests/gen_gguf.py) with half as many key heads as value heads; big: synth-q35-27b; ud: synth-q35-ud; small: synth-q35-q4s; ffn: synth-q35-27w's 17,408;
    width: so many values a row, for the kernels that Qwen3.5-0.8B and 2B alone take."""
    dim, hidden, layers, heads, kv_heads, hd, hk, hv = (256, ffn, 3, 12, 2, 256, 2, 6) if big else (256, 256, 3, 4, 1, 256, 1, 2)
    blocks, dim = layers + big, width or dim
    if small:
        hidden = 1024
    tokens, types, merges = g.vocabulary(rng, q35=True)
    a = "qwen35."
    keys = [("general.architecture", g.STR, b"qwen35"), ("general.name", g.STR, b"synthetic"),
            (a + "block_count", g.U32, blocks), (a + "context_length", g.U32, 2048), (a + "embedding_length", g.U32, dim),
            (a + "feed_forward_length", g.U32, hidden), (a + "attention.head_count", g.U32, heads),
            (a + "attention.head_count_kv", g.U32, kv_heads), (a + "rope.freq_base", g.F32, 10000000.0),
            (a + "attention.layer_norm_rms_epsilon", g.F32, 1e-6), (a + "attention.key_length", g.U32, hd),
            (a + "attention.value_length", g.U32, hd), (a + "ssm.conv_kernel", g.U32, 4), (a + "ssm.state_size", g.U32, 128),
            (a + "ssm.group_count", g.U32, hk), (a + "ssm.time_step_rank", g.U32, hv), (a + "ssm.inner_size", g.U32, hv * 128),
            (a + "full_attention_interval", g.U32, 2), (a + "rope.dimension_count", g.U32, 64),
            ("tokenizer.ggml.model", g.STR, b"gpt2"), ("tokenizer.ggml.pre", g.STR, b"qwen35"),
            ("tokenizer.ggml.tokens", g.ARR, (g.STR, tokens)), ("tokenizer.ggml.token_type", g.ARR, (g.I32, types)),
            ("tokenizer.ggml.merges", g.ARR, (g.STR, merges)), ("tokenizer.ggml.eos_token_id", g.U32, 248046),
            ("tokenizer.ggml.padding_token_id", g.U32, 248055),
            ("tokenizer.chat_template", g.STR, open(os.path.join(g.HERE, "qwen35_chat_template.jinja"), "rb").read()),
            ("general.quantization_version", g.U32, 2), ("general.file_type", g.U32, 15)]
    if big:
        keys.append((a + "nextn_predict_layers", g.U32, 1))
    q, kvd, val, conv = heads * hd, kv_heads * hd, hv * 128, (2 * hk + hv) * 128
    F, Q4, Q5, Q6, Q8 = g.T_F32, g.T_Q4_K, g.T_Q5_K, g.T_Q6_K, g.T_Q8_0
    tens = [("output_norm.weight", F, [dim]), ("token_embd.weight", Q4 if big else Q6, [dim, len(tokens)])]
    if big:
        tens.append(("output.weight", Q6, [dim, len(tokens)]))
    for l in range(blocks):
        b = "blk.%d." % l
        six = Q5 if small and l != 2 else Q6 if l != 2 else Q4
        tens += [(b + "attn_norm.weight", F, [dim]), (b + "post_attention_norm.weight", F, [dim]),
                 (b + "ffn_down.weight", six, [hidden, dim]), (b + "ffn_gate.weight", Q4, [dim, hidden]),
                 (b + "ffn_up.weight", Q4, [dim, hidden])]
        if l % 2 == 1:
            tens += [(b + "attn_q.weight", Q4, [dim, 2 * q]), (b + "attn_k.weight", Q4, [dim, kvd]),
                     (b + "attn_v.weight", Q6, [dim, kvd]), (b + "attn_output.weight", Q4, [q, dim]),
                     (b + "attn_q_norm.weight", F, [hd]), (b + "attn_k_norm.weight", F, [hd])]
        else:
            ab, five = ((F if l == 0 else Q4), (Q6 if l == 0 else Q4)) if big else (Q8, Q5)
            tens += [(b + "attn_qkv.weight", five, [dim, conv]), (b + "attn_gate.weight", Q4, [dim, val]),
                     (b + "ssm_alpha.weight", ab, [dim, hv]), (b + "ssm_beta.weight", ab, [dim, hv]),
                     (b + "ssm_conv1d.weight", F, [4, conv]), (b + "ssm_a", F, [hv]), (b + "ssm_dt.bias", F, [hv]),
                     (b + "ssm_norm.weight", F, [128]), (b + "ssm_out.weight", Q4 if big else Q5, [val, dim])]
        if l == layers:                             # the MTP block's own
            tens += [(b + "nextn.eh_proj.weight", Q4, [2 * dim, dim])]
            tens += [(b + "nextn.%s.weight" % n, F, [dim]) for n in ("enorm", "hnorm", "shared_head_norm")]
    g.MAKE[Q6] = g.q6k_tensor
    if q8:                                      # (gpu/spark/tape.py's qwen35-q8)
        tens = [(name, t if t == F else Q8, dims) for name, t, dims in tens]
    if ud:
        import gen_qwen4_gguf as g4
        iq = {"XS": g4.T_IQ4_XS, "NL": g4.T_IQ4_NL}
        g.MAKE.update({g4.T_IQ4_XS: g4.iq4xs_tensor, g4.T_IQ4_NL: g4.iq4nl_tensor})
        for i, (name, t, dims) in enumerate(tens):
            p = name.split(".")
            u = UD.get(int(p[1]), {}).get(p[2], t) if p[0] == "blk" else t
            tens[i] = (name, iq.get(u, u), dims)
    data, infos = bytearray(), b""
    for name, t, dims in tens:
        data += b"\0" * (-len(data) % 32)
        off = len(data)
        n = int(np.prod(dims))
        lo, hi = ((-0.8, -0.01) if name.endswith("ssm_a") else (-4, 4) if name.endswith("ssm_dt.bias") else
                  (-0.6, 0.6) if name.endswith("ssm_conv1d.weight") else (0.5, 1.5))
        if t == F:
            data += rng.uniform(lo, hi, n).astype(np.float32).tobytes()
        else:
            data += g.MAKE[t](rng, dims[1], dims[0])
        infos += g.s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(keys)) + b"".join(g.kv(*k) for k in keys) + infos
    return head + b"\0" * (-len(head) % 32) + bytes(data)


def build_moe(rng, q3m, fast=False, other=(), **more):
    """aarch64/tests/gen_moe_gguf.py's files in the shapes the op runtime's rows take; fast: fast mode's too, which has
    them for the real files' counts of experts alone, 8 of 128 or 256, and rows of 1024."""
    import gen_moe_gguf as gm
    tpl = open(os.path.join(g.HERE, "qwen3_chat_template.jinja" if q3m else "qwen36_chat_template.jinja"), "rb").read()
    types = {"ffn_gate_exps.weight": g.T_Q4_K, "ffn_up_exps.weight": g.T_Q4_K, "token_embd.weight": g.T_Q4_K}
    if q3m:
        types.update({"attn_q.weight": g.T_Q4_K, "attn_k.weight": g.T_Q4_K, "attn_v.weight": g.T_Q4_K,
                      "attn_output.weight": g.T_Q4_K, "ffn_down_exps.weight": g.T_Q4_K,
                      "blk.0.ffn_down_exps.weight": g.T_Q6_K, "blk.0.attn_v.weight": g.T_Q6_K})
        return gm.build(rng, tpl, q3m=True, dim=1024 if fast else 512, layers=2, heads=8, kv_heads=1, head_dim=128, E=128 if fast else 8, used=8 if fast else 3,
                        F=256, head=g.T_Q6_K, mtypes=types, ctx=2048 if fast else 512)
    del types["token_embd.weight"]                      # (Q8_0)
    types.update({"ffn_down_exps.weight": g.T_Q5_K, "blk.1.ffn_down_exps.weight": g.T_Q6_K})
    if fast:
        types["blk.1.ffn_down_exps.weight"] = g.T_Q5_K
    types.update(other)
    return gm.build(rng, tpl, dim=1024 if fast else 512, layers=2, heads=8, kv_heads=1, head_dim=256, rot=64, hk=1, hv=2, E=256 if fast else 16, used=8 if fast else 4,
                    F=256, Fs=256, interval=2, head=g.T_Q6_K, mtypes=types, **more)


def build_moe_mtp(rng):
    """synth-q35moe-g4 with the layer that guesses behind its two, in the types of Unsloth's Qwen3.6-35B-A3B-MTP-GGUF: that
    layer's gates in BF16, its experts as the others', the rest Q8_0; 10 experts, 7 a token"""
    import gen_moe_gguf as gm
    tpl = open(os.path.join(g.HERE, "qwen36_chat_template.jinja"), "rb").read()
    types = {"ffn_gate_exps.weight": g.T_Q4_K, "ffn_up_exps.weight": g.T_Q4_K, "ffn_down_exps.weight": g.T_Q5_K,
             "blk.2.ffn_gate_inp.weight": g.T_BF16, "blk.2.ffn_gate_inp_shexp.weight": g.T_BF16}
    return gm.build(rng, tpl, dim=512, layers=2, heads=8, kv_heads=1, head_dim=256, rot=64, hk=1, hv=2, E=10, used=7, F=256, Fs=512, interval=2,
                    head=g.T_Q6_K, mtypes=types, mtp=1)


def build_moe36(rng):
    """Qwen3.6-35B-A3B's: rows of 2,048, F32 ssm_alpha and ssm_beta, and 14 tiles of 128 rows in attn_qkv."""
    import gen_moe_gguf as gm
    tpl = open(os.path.join(g.HERE, "qwen36_chat_template.jinja"), "rb").read()
    types = {"ffn_gate_exps.weight": g.T_Q4_K, "ffn_up_exps.weight": g.T_Q4_K, "ffn_down_exps.weight": g.T_Q5_K}
    return gm.build(rng, tpl, dim=2048, layers=2, heads=8, kv_heads=1, head_dim=256, rot=64, hk=1, hv=12, E=128, used=8, F=256, Fs=512, interval=2,
                    ab=g.T_F32, head=g.T_Q6_K, mtypes=types, by_name=True)


def build_nemotron(rng, v=None):
    """aarch64/tests/nemotron_test.py's file in the shapes of the 4B (and its types; v: attn_v's, where a file mixes them)."""
    import nemotron_test as nm
    q4, q5 = g.T_Q4_K, nm.T_Q5_0
    return nm.build(rng, nm.vocabulary(rng), dim=192, hidden=512, pattern="MFAMF", heads=10, kvh=2, hd=128, H=16, P=80, N=128, G=8,
                    types=dict({k: q5 for k in ("emb", "q", "k", "v", "in", "up")}, o=q4, out_proj=q4, down=q4, out=g.T_Q8_0, **({"v": v} if v else {})))


def build_nemotron_wide(rng):
    """The 4B's types and ssm_in (4,624 rows) with rows of 1,088 values: fast mode's 128 x 128 tiles."""
    import nemotron_test as nm
    q4, q5 = g.T_Q4_K, nm.T_Q5_0
    return nm.build(rng, nm.vocabulary(rng), dim=1088, hidden=4096, pattern="MFA", heads=8, kvh=2, hd=128, H=16, P=80, N=128, G=8,
                    types=dict({k: q5 for k in ("emb", "q", "k", "v", "in", "up")}, o=q4, out_proj=q4, down=q4, out=g.T_Q8_0))


def build_nemotron_moe(rng, q40, **kw):
    """The same in the shapes of the 30B-A3Bs: q40: Nemotron 3.5 Lightning's Q4_0 file (Q4_0 experts, every other
    matrix Q8_0), else Unsloth's 3 Nano Q4_K_M (Q5_0 rows of dim values but for the shared expert's Q5_1,
    Q4_K and Q8_0 the others). The real files have no expert_gating_func."""
    import nemotron_test as nm
    t = dict.fromkeys(("emb", "out", "in", "out_proj", "q", "k", "v", "o", "up_sh", "down_sh"), g.T_Q8_0) if q40 else dict(up_sh=nm.T_Q5_1, o=g.T_Q4_K, out_proj=g.T_Q4_K)
    return nm.build(rng, kw.pop("vocab", None) or nm.vocabulary(rng), moe=True, **kw, dim=384, pattern="MFAF", heads=16, kvh=1, hd=128, H=8, P=64, N=128, G=8, E=16, K=6,
                    F=192, Fsh=384, drop=("nemotron_h_moe.expert_gating_func",), types=dict(t, up_exps=g.T_Q4_0, down_exps=g.T_Q4_0) if q40 else t)


def build_graniteh(rng, heads, **types):
    """aarch64/tests/granite_test.py's file in the shapes of Granite 4.0-H."""
    import granite_test as gt
    t = dict({k: g.T_Q4_K for k in ("in", "q", "k", "v", "o", "gate", "up", "down")}, out_proj=g.T_Q6_K, emb=g.T_Q6_K)
    return gt.build(rng, dim=256, hidden=512, layers=4, attn=(2,), heads=heads, kvh=1, H=8, N=128,
                    vocab=g.arch_vocabulary(rng, "granite", 4099), types=dict(t, **types))


def build_gemma(rng, heads, types):
    import gemma_test as gt
    vocab, merges = gt.vocabulary()
    q4 = dict((k, g.T_Q4_K) for k in ("q", "k", "v", "o", "gate", "up", "down"))
    return gt.build(rng, dim=256, hidden=512, pattern=(1, 1, 0), heads=heads, kvs=heads // 2, hds=256, kvg=1, hdg=512,
                    window=6, softcap=30.0, vocab=vocab, merges=merges, types=dict(q4, **types))


def build_gemma_ple(rng, types):
    """E2B's and E4B's layers: per-layer inputs, one KV head, and at the end layers that read the caches of others"""
    import gemma_test as gt
    vocab, merges = gt.vocabulary()
    q8 = dict((k, g.T_Q8_0) for k in ("emb", "q", "k", "v", "o", "gate", "up", "down", "ple_emb", "ple_gate", "ple_out"))
    return gt.build(rng, dim=256, hidden=(512, 512, 512, 1024, 1024), pattern=(1, 1, 0, 1, 0), heads=8, kvs=1, hds=256, kvg=1, hdg=512, no_v_global=False,
                    window=6, softcap=30.0, vocab=vocab, merges=merges, types=dict(q8, **types), ple=256, shared=2)


def build_gemma_moe(rng):
    import gemma_test as gt
    import nemotron_test as nt
    gt.MORE_TYPES.update({nt.T_Q5_0: nt.q5_0_tensor, nt.T_Q5_1: nt.q5_1_tensor})
    vocab, merges = gt.vocabulary()
    types = dict((k, g.T_Q4_K) for k in ("emb", "q", "k", "v", "o", "gate", "up", "gu_exps"))
    for l, (d, e) in enumerate(((nt.T_Q5_1, nt.T_Q5_1), (nt.T_Q5_0, g.T_Q8_0), (g.T_Q8_0, nt.T_Q5_0))):
        types["blk.%d.ffn_down.weight" % l], types["blk.%d.ffn_down_exps.weight" % l] = d, e
    types["blk.1.ffn_gate_up_exps.weight"] = g.T_Q6_K
    return gt.build(rng, dim=256, hidden=320, pattern=(1, 1, 0), heads=16, kvs=8, hds=256, kvg=2, hdg=512, moe=(16, 8, 192),
                    window=6, softcap=30.0, vocab=vocab, merges=merges, types=types)


def build_gemma_q4km(rng):
    """26B-A4B as a Q4_K_M file has it: Q4_K, and Q6_K values; here a gate and up in Q6_K, too, of 320 rows, which no tile of 128 fits"""
    import gemma_test as gt
    vocab, merges = gt.vocabulary()
    types = dict(dict((k, g.T_Q4_K) for k in ("emb", "q", "k", "o", "gate", "up", "gu_exps")), v=g.T_Q6_K)
    types.update(("blk.2.ffn_%s.weight" % x, g.T_Q6_K) for x in ("gate", "up"))
    return gt.build(rng, dim=256, hidden=320, pattern=(1, 1, 0), heads=16, kvs=8, hds=256, kvg=2, hdg=512, moe=(16, 8, 192),
                    window=6, softcap=30.0, vocab=vocab, merges=merges, types=types)


def build_gemma_ud(rng, pattern=(1, 1, 0)):
    import gemma_test as gt
    import nemotron_test as nt
    gt.MORE_TYPES.update({nt.T_Q5_1: nt.q5_1_tensor})
    vocab, merges = gt.vocabulary()
    types = dict((k, g.T_Q8_0) for k in ("emb", "q", "k", "v", "o", "gate", "up", "down"))
    types["gu_exps"] = g.T_Q4_K
    for l, t in enumerate((nt.T_Q5_1, nt.T_Q5_1, g.T_Q8_0)):
        types["blk.%d.ffn_down_exps.weight" % l] = t
    return gt.build(rng, dim=256, hidden=320, pattern=pattern, heads=16, kvs=8, hds=256, kvg=2, hdg=512, moe=(16, 8, 192),
                    window=6, softcap=30.0, vocab=vocab, merges=merges, types=types)


def build_gptoss(rng, edge=False, q8=False):
    """aarch64/tests/gptoss_test.py's files in the shapes the op runtime's rows take: matrices of 64 k values, k odd
    and even, groups of 8 query heads; edge: subnormal scale bytes, blocks of zeros, groups of 4."""
    import gptoss_test as go
    if q8:                                              # the experts in Q8_0 rows, like the attention's
        class Q8:                                       # (a type of its own to go.build, written as Q8_0's number)
            __index__ = staticmethod(lambda: go.T_Q8_0)
        mx, go.mxfp4_tensor, go.T_MXFP4 = (go.mxfp4_tensor, go.T_MXFP4), lambda r, M, K, edge=False: go.q8_tensor(r, M, K), Q8()
        try:
            return go.build(rng, dim=192, heads=4, kvh=2, layers=1, experts=8, used=3, ffn=128, window=3)
        finally:
            go.mxfp4_tensor, go.T_MXFP4 = mx
    if edge:
        return go.build(rng, dim=192, heads=4, kvh=1, layers=2, experts=32, used=4, ffn=256, window=3, edge=True)
    return go.build(rng, dim=320, heads=8, kvh=1, layers=3, experts=8, used=4, ffn=192, window=5)


def build_muse(rng, heads, kvh, types):
    """aarch64/tests/muse_test.py's files with heads of 128: three layers with a window of 6, a full one without RoPE;
    a soft cap of 0.5, which the logits reach"""
    import muse_test as mt
    q4 = dict((k, g.T_Q4_K) for k in ("emb", "lm", "q", "k", "v", "agate", "o", "gate", "up", "down"))
    return mt.build(rng, mt.vocabulary(rng), dim=256, hidden=512, layers=4, heads=heads, kvh=kvh, hd=128, window=6, cap=0.5, types=dict(q4, **types))


def build_inkling(rng, z=False, every=False):
    """aarch64/tests/inkling_test.py's files with heads of 128, 24 on 8 KV heads: 6 stored layers in groups of 2, layers 2
    and 3 run three times; the last one's experts Q8_0. z: scale bytes of every exponent, blocks of zeros, four layers, 8 heads on 2.
    every: every expert is used, so that no rounding picks another one (fast mode's logits)"""
    import inkling_test as it
    kw = dict(dim=256, hd=128, block=2, experts=8, used=3, ffn=128, window=6, extent=12, floor=8, vocab=it.vocabulary(rng))
    if every:
        return it.build(rng, heads=24, kvh=8, layers=4, core=(2, 4), passes=3, q8_from=3, **dict(kw, used=8))
    if z:
        return it.build(rng, heads=8, kvh=2, layers=4, core=(2, 4), passes=2, q8_from=4, edge=True, first=(0x7F, 0xFF, 0x80, 0x9B), **kw)
    return it.build(rng, heads=24, kvh=8, layers=6, core=(2, 4), passes=3, q8_from=5, **kw)


def with_context(blob, arch, n=4096):
    """the file with a context that a conversation with tools fits in"""
    key = arch + b".context_length" + struct.pack("<I", g.U32)
    assert blob.count(key) == 1
    at = blob.index(key) + len(key)
    return blob[:at] + struct.pack("<I", n) + blob[at + 4:]


def build_q3_tools(rng):
    """aarch64/tests/gen_gguf.py's Qwen3 file in the shape of Qwen3-0.6B's heads, with the tokens that a conversation with tools has
    and a context that one fits in"""
    with open(os.path.join(ROOT, "aarch64", "tests", "qwen3_chat_template.jinja"), "rb") as f:
        template = f.read()
    tokens, types, merges = g.vocabulary(rng)
    for i, t in ((151657, b"<tool_call>"), (151658, b"</tool_call>"), (151665, b"<tool_response>"), (151666, b"</tool_response>")):
        tokens[i], types[i] = t, 4
    return with_context(g.build(rng, template, vocab=(tokens, types, merges), shape=(512, 1024, 2, 4, 2, 128))[0], b"qwen3")


def with_calls35(make):
    """a file of Qwen3.5's vocabulary, with <tool_call> and the others in it"""
    was = dict(g.USER_DEF35)
    g.USER_DEF35.update({248058: b"<tool_call>", 248059: b"</tool_call>", 248066: b"<tool_response>", 248067: b"</tool_response>"})
    try:
        return make()
    finally:
        g.USER_DEF35.clear()
        g.USER_DEF35.update(was)


def build_q4_tools(rng):
    """tests/exact/models_test.py's qwen4-ud with a longer window, the types of Qwen4-35B-A3B's UD-IQ4_XS, and its table of n-gram rows"""
    sys.path.insert(1, os.path.join(ROOT, "tests", "exact"))
    import models_test
    return with_calls35(lambda: models_test.qwen4_ud(2048))         # (the GPU packs take a context as long as that and no longer)


def build_gm_tools(rng):
    """build_gemma's file with <|tool_call> and the others in its vocabulary, of the real files' types"""
    import gemma_test as gt
    was, more = list(gt.SPECIALS), ["<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", '<|"|>']
    gt.SPECIALS += more
    gt.USER_DEFINED.update(more[2:])
    try:
        return build_gemma(rng, 16, dict(emb=g.T_Q4_K))
    finally:
        gt.SPECIALS[:] = was
        gt.USER_DEFINED.difference_update(more)


def build_nl_tools(rng):
    """build_nemotron_moe's file with the template of Nemotron 3.5 Lightning's and its tokens for calls"""
    import nemotron_test as nm
    with open(os.path.join(ROOT, "aarch64", "tests", "lightning_chat_template.jinja"), "rb") as f:
        template = f.read()
    tokens, types, merges = nm.vocabulary(rng)
    for i, t in ((14, b"<tool_call>"), (15, b"</tool_call>"), (16, b"<tool_response>"), (17, b"</tool_response>")):
        tokens.append(tokens[i])                    # (the token that was there goes to the end)
        types.append(types[i])
        tokens[i], types[i] = t, 4
    return build_nemotron_moe(rng, True, vocab=(tokens, types, merges), template=template, extra=[("tokenizer.ggml.add_bos_token", g.BOOL, False)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only", help="this file alone")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, kw in (("synth-ll-g4.gguf", dict(arch="llama", heads=2, kv_heads=1, ropef=True)),
                     ("synth-ll-g4u.gguf", dict(arch="llama", heads=4, kv_heads=1, untied=True)),
                     ("synth-ll-q8.gguf", dict(arch="llama", heads=2, kv_heads=1, ropef=True, q8=True)),
                     ("synth-q2-g4.gguf", dict(arch="qwen2", heads=4, kv_heads=2, bias=True)),
                     ("synth-gr-g4.gguf", dict(arch="granite", heads=4, kv_heads=1)),
                     ("synth-ll-h64.gguf", dict(arch="llama", heads=4, kv_heads=1, ropef=True, hd=64, six=False)),
                     ("synth-gr-h64.gguf", dict(arch="granite", heads=8, kv_heads=8, hd=64, six=False)),
                     ("synth-q2-h64.gguf", dict(arch="qwen2", heads=6, kv_heads=2, bias=True, untied=True, hd=64, q8=True))):
        if a.only not in (None, name):
            continue
        blob = build(np.random.default_rng(a.seed + len(name)), **kw)
        open(os.path.join(a.out, name), "wb").write(blob)
        print("%s: %d bytes" % (name, len(blob)))
    for name, make in (("synth-phi3-g4.gguf", build_phi3), ("synth-phi3-o24.gguf", lambda r: build_phi3(r, 24)), ("synth-q35-g4.gguf", build_q35),
                       ("synth-q35-27b.gguf", lambda r: build_q35(r, True)),
                       ("synth-q35-ud.gguf", lambda r: build_q35(r, True, True)),
                       *([("synth-q35-27w.gguf", lambda r: build_q35(r, True, ffn=17408))] if a.only == "synth-q35-27w.gguf" else []),
                       ("synth-q35-q4s.gguf", lambda r: build_q35(r, small=True)), ("synth-q35-w512.gguf", lambda r: build_q35(r, width=512)),
                       ("synth-q3moe-g4.gguf", lambda r: build_moe(r, True)),
                       ("synth-q35moe-g4.gguf", lambda r: build_moe(r, False)),
                       ("synth-q3moe-f4.gguf", lambda r: build_moe(r, True, True)), ("synth-q35moe-f4.gguf", lambda r: build_moe(r, False, True)),
                       ("synth-q35moe-f6.gguf", lambda r: build_moe(r, False, True, {"blk.1.ffn_down_exps.weight": g.T_Q6_K})),
                       ("synth-q35moe-g5.gguf", lambda r: build_moe(r, False, other={"ffn_%s.weight" % n: g.T_Q5_K for n in ("gate_exps", "up_exps", "gate_shexp", "up_shexp", "down_shexp")})),
                       ("synth-q35moe-mtp.gguf", build_moe_mtp), ("synth-q36moe-f4.gguf", build_moe36), ("synth-q3-tools.gguf", build_q3_tools),
                       ("synth-ll-tools.gguf", lambda rng: with_context(build(rng, arch="llama", heads=2, kv_heads=1, ropef=True), b"llama")),
                       ("synth-gr-tools.gguf", lambda rng: with_context(build(rng, arch="granite", heads=4, kv_heads=1), b"granite")),
                       ("synth-q35-tools.gguf", lambda r: with_calls35(lambda: build_q35(r))), ("synth-q4-tools.gguf", build_q4_tools), ("synth-gm-tools.gguf", build_gm_tools), ("synth-nl-tools.gguf", build_nl_tools),
                       ("synth-gm-g16.gguf", lambda r: build_gemma(r, 16, dict(
                           [("emb", g.T_Q4_K)] + [("blk.%s.weight" % n, g.T_Q6_K) for n in (
                               "0.attn_v", "0.ffn_down", "2.ffn_down")]))),
                       ("synth-gm-g8.gguf", lambda r: build_gemma(r, 8, dict(
                           [("emb", g.T_Q6_K), ("blk.1.ffn_down.weight", g.T_Q8_0)] + [("blk.%s.weight" % n, g.T_Q6_K) for n in (
                               "0.attn_q", "0.attn_k", "0.attn_v", "0.attn_output", "0.ffn_gate", "0.ffn_up",
                               "2.attn_q", "2.attn_k")]))),
                       ("synth-gm-g8q.gguf", lambda r: build_gemma(np.random.default_rng(162), 8, dict((k, g.T_Q8_0) for k in ("emb", "q", "k", "v", "o", "gate", "up", "down")))),
                       ("synth-gm-g8a.gguf", lambda r: build_gemma(np.random.default_rng(181), 8, dict(
                           [("emb", g.T_Q4_K), ("blk.1.ffn_down.weight", g.T_Q8_0)] + [("blk.%s.weight" % n, g.T_Q6_K) for n in (
                               "0.attn_q", "0.attn_k", "0.attn_v", "0.attn_output", "0.ffn_gate", "0.ffn_up",
                               "2.attn_q", "2.attn_k")]))),
                       ("synth-gm-g8b.gguf", lambda r: build_gemma(np.random.default_rng(259), 8, dict(emb=g.T_Q6_K))),
                       ("synth-gm-e2q.gguf", lambda r: build_gemma_ple(np.random.default_rng(12), {})),
                       ("synth-gm-e2b.gguf", lambda r: build_gemma_ple(np.random.default_rng(13), dict(
                           (k, g.T_Q4_K) for k in ("emb", "q", "k", "v", "o", "gate", "up", "ple_emb")))),
                       ("synth-gm-e4b.gguf", lambda r: build_gemma_ple(np.random.default_rng(13), dict(
                           [(k, g.T_Q4_K) for k in ("emb", "q", "k", "v", "o", "gate", "up", "down", "ple_emb")] +
                           [("blk.%d.%s.weight" % (l, n), g.T_Q6_K) for l in (0, 3, 4) for n in ("attn_v", "ffn_down")]))),
                       ("synth-gm-a4b.gguf", build_gemma_moe), ("synth-gm-a4m.gguf", lambda r: build_gemma_q4km(np.random.default_rng(135))),
                       ("synth-gm-a4q.gguf", lambda r: build_gemma_ud(np.random.default_rng(134))),
                       ("synth-gm-ag.gguf", lambda r: build_gemma_ud(np.random.default_rng(134), (0, 0, 0))),
                       ("synth-gptoss.gguf", build_gptoss), ("synth-gptoss-e.gguf", lambda r: build_gptoss(r, True)),
                       ("synth-gptoss-q8.gguf", lambda r: build_gptoss(r, q8=True)),
                       ("synth-mu-g16.gguf", lambda r: build_muse(r, 16, 1, {})),
                       ("synth-mu-mix.gguf", lambda r: build_muse(r, 4, 2, dict(v=g.T_Q6_K, down=g.T_Q6_K, lm=g.T_Q6_K, emb=g.T_Q8_0))),
                       ("synth-ink-g3.gguf", build_inkling), ("synth-ink-gz.gguf", lambda r: build_inkling(r, True)), ("synth-ink-gf.gguf", lambda r: build_inkling(r, every=True)),
                       ("synth-nm-f4.gguf", build_nemotron_wide), ("synth-nm-g4.gguf", build_nemotron), ("synth-nm-v8.gguf", lambda r: build_nemotron(r, g.T_Q8_0)), ("synth-nl-g4.gguf", lambda r: build_nemotron_moe(r, True)),
                       ("synth-nl-g5.gguf", lambda r: build_nemotron_moe(r, False)), ("synth-gh-g4.gguf", lambda r: build_graniteh(r, 4)),
                       ("synth-gh-g6.gguf", lambda r: build_graniteh(r, 2, v=g.T_Q6_K, down=g.T_Q6_K, **{"in": g.T_Q8_0}))):
        if a.only != name and (a.only or name in ("synth-q35moe-g5.gguf", "synth-q35-w512.gguf", "synth-phi3-o24.gguf", "synth-nm-v8.gguf", "synth-gm-g8a.gguf", "synth-gm-g8b.gguf", "synth-gm-ag.gguf", "synth-gm-e4b.gguf", "synth-ink-gf.gguf", "synth-q35-q4s.gguf", "synth-q35moe-f6.gguf", "synth-q35moe-mtp.gguf", "synth-q36moe-f4.gguf", "synth-q3-tools.gguf", "synth-q35-tools.gguf", "synth-q4-tools.gguf", "synth-gm-tools.gguf", "synth-nl-tools.gguf",
                                                             "synth-ll-tools.gguf", "synth-gr-tools.gguf")):
            continue
        blob = make(np.random.default_rng(a.seed + len(name)))
        if isinstance(blob, tuple):
            blob, ple = blob
            open(os.path.join(a.out, name + ".ple"), "wb").write(ple)
        open(os.path.join(a.out, name), "wb").write(blob)
        print("%s: %d bytes" % (name, len(blob)))


if __name__ == "__main__":
    main()
