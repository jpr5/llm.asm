#!/usr/bin/env python3
"""inkling_test.py -- Thinking Machines' Inkling 2 Mini architecture (GGUF inkling2_loop) on small generated files.

  inkling_test.py --out DIR --bin NAME=PATH [--bin ...] [--native NAME=PATH ...]
                  [--run "qemu-aarch64 -cpu max"] [--only CHECK,...] [--vocab-from REAL.gguf]

Writes into DIR the files below (python3 + numpy) and checks each engine binary on them against the numpy
forward pass of this script, written from llama.cpp's graph (src/models/inkling2.cpp, inkling2-loop.cpp), and
against scripts/arch_ref.py's tokenizer (o200k). --bin binaries run under --run, --native ones without it. A
binary whose NAME starts with "fast" runs in fast mode and is held to the reference only; the others (exact
mode) must give each other's logits byte for byte.

  synth-ink.gguf     dim 192, 8 stored layers (sliding window, full, in turn; blocks of 2), layers 2 to 5 run 3
                     times: 16 passes; 4 heads of 64 with 2 KV heads, window 24, distances up to 40; 8 experts of
                     width 128, 3 per token, NVFP4 with a scale per expert, the last two layers' Q8_0 without
  synth-ink-z.gguf   NVFP4 scale bytes of every exponent, 0 and 0x7F (zero) among them; blocks of zero codes; the
                     log-scaled positions begin at 8; a loop that runs twice
  synth-ink-t.gguf   a small one in whose first rows are NVFP4 scale bytes with a sign, which nobody reads, 0xFF among them, and 0x7F
  synth-ink-v.gguf   (--vocab-from, a real file or its first megabytes) the real vocabulary and template

  logits  --dump-all-logits of prompts of 30 and 90 tokens against the numpy forward pass with matmul inputs rounded
          to Q8_0 blocks; the exact binaries' logits the same bytes
  same    the logits and tokens of 8 tokens after a 41-token prompt, at 1 and 3 threads
  chunk   a prompt read in chunks against one token at a time: the same final logits and tokens
  chat    -p TEXT: the ids of the file's template rendered by jinja2
  tok     --raw texts: the reference tokenizer's ids
  refuse  broken files, each refused with its one line (exit 2)
"""
import argparse
import math
import os
import shlex
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
sys.path.insert(0, HERE)
import arch_ref  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402
import gptoss_test as gt  # noqa: E402
import refusal  # noqa: E402  (gptoss_test has its folder)
from gen_gguf import ARR, F32, I32, STR, T_BF16, T_F32, T_Q8_0, U32, kv, q8_tensor, s  # noqa: E402
from gptoss_test import KVALUES, TOK_TEXTS, act_quant, compare, engine_logits, print_tokens, real_vocabulary, rms, run  # noqa: E402

BOOL = 7
T_NVFP4 = 40
TPL = os.path.join(HERE, "inkling_chat_template.jinja")
TEMPLATE = open(TPL, "rb").read() if os.path.exists(TPL) else b"{{ messages }}"
SPECIALS = [b"<|unused|>", b"<|endoftext|>", b"<|message_user|>", b"<|message_model|>", b"<|message_system|>", b"<|message_tool|>",
            b"<|content_text|>", b"<|content_image|>", b"<|content_model_end_sampling|>", b"<|unused_200007|>",
            b"<|content_thinking|>", b"<|unused_200009|>", b"<|end_message|>", b"<|content_tool_error|>", b"<|content_xml|>",
            b"<|begin_of_text|>", b"<|content_invoke_tool_json|>", b"<|content_invoke_tool_text|>"]
SPECIAL_AT, VOCAB, PADDED = 1000, 1018, 1024
CTRL = ("q", "k", "v", "ffn")
MATRICES = tuple(x + ".weight" for x in ("token_embd", "output", "attn_q", "attn_k", "attn_v", "attn_gate", "attn_rel", "attn_output", "ffn_gate_up_exps", "ffn_down_exps"))


# ---------------------------------------------------------------- files
def vocabulary(rng):
    """gptoss_test.py's made-up vocabulary, with this family's special tokens and no unused entries at the end."""
    tokens, types, merges = gt.vocabulary(rng)
    tokens, types = tokens[:SPECIAL_AT], types[:SPECIAL_AT]
    return tokens + SPECIALS, types + [3] * len(SPECIALS), merges


def ue4m3(b):
    """NVFP4's scale bytes as ggml reads them: half of 2^(e - 7) (1 + m / 8), e > 0; m 2^-9 at e 0; 0 for 0x7F."""
    b = np.asarray(b, np.int64)
    b = np.where(b == 0x7F, 0, b & 0x7F)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, np.ldexp(m.astype(np.float64), -9), np.ldexp(1 + m / 8.0, e - 7))
    return np.where(b == 0, 0.0, v * 0.5)


def nvfp4_tensor(rng, M, K, edge=False, first=()):
    """Random NVFP4 blocks of 64 weights: 4 scale bytes (one per 16), 32 bytes of codes."""
    n = K // 64
    if edge:
        d = rng.integers(0, 128, (M, n, 4), dtype=np.uint8)
    else:
        d = rng.integers(8 * 3, 8 * 4, (M, n, 4), dtype=np.uint8)
    d[:len(first), 0, 0] = first[:M]            # (scale bytes of the first rows)
    q = rng.integers(0, 256, (M, n, 32), dtype=np.uint8)
    if edge:
        q[(np.arange(M * n).reshape(M, n) % 7) == 3] = 0
    return np.concatenate([d, q], axis=2).tobytes()


def build(rng, dim=192, heads=4, kvh=2, hd=64, layers=8, block=2, core=(2, 6), passes=3, rank=16, experts=8, used=3, ffn=128, window=24,
          extent=40, nrel=16, floor=8192, vocab=None, template=TEMPLATE, edge=False, first=(), drop_key=None, key_as_string=None, change=None,
          drop_tensor=None, retype=None, q8_from=6, soft=30.0, padded=PADDED, floats=False, blank=False):
    """An inkling2_loop GGUF file in bytes. blank: the matrices are zeros and not made, and the experts' gate and up are Q5_K
    where they are not NVFP4, as in Unsloth's file: (the file up to its tensors, [(offset, bytes)] of the rest, its size)."""
    tokens, types, merges = vocab or vocabulary(rng)
    nv = len(tokens)
    padded = max(padded, nv)
    p = "inkling2_loop."
    swa = [(l + 1) % block != 0 for l in range(layers)]
    keys = [("general.architecture", STR, b"inkling2_loop"), ("general.name", STR, b"synthetic inkling 2"), (p + "block_count", U32, layers),
            (p + "context_length", U32, 1048576), (p + "embedding_length", U32, dim), (p + "feed_forward_length", U32, ffn),
            (p + "attention.head_count", ARR, (U32, [heads] * layers)), (p + "attention.head_count_kv", ARR, (U32, [kvh] * layers)),
            (p + "attention.layer_norm_rms_epsilon", F32, 1e-6), (p + "expert_count", U32, experts), (p + "expert_used_count", U32, used),
            (p + "attention.key_length", U32, hd), (p + "attention.value_length", U32, hd), (p + "loop.count", U32, passes),
            (p + "loop.start", U32, core[0]), (p + "loop.end", U32, core[1]), (p + "loop.gate_rank", U32, rank), (p + "vocab_size", U32, padded),
            (p + "vocab_size_unpadded", U32, nv), (p + "expert_feed_forward_length", U32, ffn), (p + "attention.key_length_swa", U32, hd),
            (p + "attention.value_length_swa", U32, hd), (p + "rope.dimension_count", U32, 0), (p + "attention.sliding_window", U32, window),
            (p + "attention.sliding_window_pattern", ARR, (BOOL, swa)), (p + "shortconv.l_cache", U32, 4), (p + "expert_weights_scale", F32, 8.0),
            (p + "activation.situ_beta", F32, 4.0), (p + "activation.situ_linear_beta", F32, 25.0), (p + "attn_res.block_size", U32, block),
            (p + "final_logit_softcapping", F32, soft), (p + "attention.relative_length", U32, nrel), (p + "attention.relative_extent", U32, extent),
            (p + "attention.qk_clip", F32, 22.627416997969522), (p + "attention.relative_clip", F32, 8.0),
            (p + "attention.log_scale_floor", U32, floor), (p + "attention.log_scale_alpha", F32, 0.1)]
    keys += [("tokenizer.ggml.model", STR, b"gpt2"), ("tokenizer.ggml.pre", STR, b"inkling2"), ("tokenizer.ggml.tokens", ARR, (STR, tokens)),
             ("tokenizer.ggml.token_type", ARR, (I32, types)), ("tokenizer.ggml.merges", ARR, (STR, merges)),
             ("tokenizer.ggml.eos_token_id", U32, tokens.index(b"<|content_model_end_sampling|>")),
             ("tokenizer.ggml.padding_token_id", U32, tokens.index(b"<|endoftext|>")), ("tokenizer.ggml.add_bos_token", BOOL, False),
             ("tokenizer.chat_template", STR, template), ("general.file_type", U32, 15), (p + "loop.varying", BOOL, False)]
    keys = [(k, t, change[k] if change and k in change else v) for k, t, v in keys if k != drop_key]
    keys = [(k, STR, b"64") if k == key_as_string else (k, t, v) for k, t, v in keys]
    q, kvd = heads * hd, kvh * hd
    tens = [("output.weight", T_Q8_0, [dim, padded], None), ("output_norm.weight", T_F32, [dim], None), ("output_res_query.weight", T_F32, [dim], "query"),
            ("token_embd.weight", T_Q8_0, [dim, padded], None), ("token_embd_norm.weight", T_F32, [dim], None)]
    for l in range(layers):
        b = "blk.%d." % l
        ty = T_Q8_0 if l >= q8_from else T_NVFP4
        tens += [(b + "attn_gate.weight", T_Q8_0, [dim, q], None), (b + "attn_k.weight", T_Q8_0, [dim, kvd], None), (b + "attn_k_conv.weight", T_F32, [4, kvd], "conv"),
                 (b + "attn_output.weight", T_Q8_0, [q, dim], None), (b + "attn_post_conv.weight", T_F32, [4, dim], "conv"), (b + "attn_q.weight", T_Q8_0, [dim, q], None),
                 (b + "attn_q_clip.weight", T_F32, [hd, heads], None), (b + "attn_rel.weight", T_Q8_0, [dim, nrel * heads], None),
                 (b + "attn_rel_bias.weight", T_F32, [nrel, window if swa[l] else extent], "rel"), (b + "attn_rel_clip.weight", T_F32, [nrel, heads], None),
                 (b + "attn_sink_proj.weight", T_BF16, [dim, heads], "proj"), (b + "attn_v.weight", T_Q8_0, [dim, kvd], None), (b + "attn_v_conv.weight", T_F32, [4, kvd], "conv"),
                 (b + "exp_probs_b.bias", T_F32, [experts], "bias"), (b + "ffn_down_exps.weight", ty, [ffn, dim, experts], None),
                 (b + "ffn_gate_inp.weight", T_F32, [dim, experts], "proj"), (b + "ffn_gate_up_exps.weight", ty, [dim, 2 * ffn, experts], None),
                 (b + "ffn_norm.weight", T_F32, [dim], None), (b + "ffn_post_conv.weight", T_F32, [4, dim], "conv"), (b + "ffn_res_query.weight", T_F32, [dim], "query")]
        if ty == T_NVFP4:
            tens += [(b + "ffn_down_exps.scale", T_F32, [experts], "down"), (b + "ffn_gate_up_exps.scale", T_F32, [experts], None)]
        if swa[l]:
            tens += [(b + "attn_norm.weight", T_F32, [dim], None)]
        else:
            tens += [(b + "attn_%s_inp_norm.weight" % x, T_F32, [dim], None) for x in "qkv"]
            tens += [(b + "attn_%s_conv_proj.weight" % x, T_BF16, [dim, 4 * kvh], "proj") for x in "kv"]
        if l:
            tens += [(b + "attn_res_query.weight", T_F32, [dim] if swa[l] else [dim, 3], "query")]
        if core[0] <= l < core[1]:
            tens += [(b + "loop_msg_query.weight", T_F32, [dim, 4], "query")]
            for c in CTRL:
                tens += [(b + "loop_%s_ctrl_down.weight" % c, T_F32, [2 * dim, rank], "proj"), (b + "loop_%s_ctrl_gain.weight" % c, T_F32, [rank, dim], "conv"),
                         (b + "loop_%s_ctrl_forget.weight" % c, T_F32, [rank, dim], "conv")]
    tens = [t for t in tens if t[0] != drop_tensor]
    data, infos, vecs, end = bytearray(), b"", [], 0
    for name, t, dims, kind in tens:
        data += b"\0" * (-len(data) % 32)
        off, n = len(data), int(np.prod(dims))
        if blank:
            off = end + -end % 32
            if t == T_Q8_0 and "gate_up" in name:
                t = 13
            size = n // {T_F32: 1, T_BF16: 1, T_Q8_0: 32, T_NVFP4: 64, 13: 256}[t] * {T_F32: 4, T_BF16: 2, T_Q8_0: 34, T_NVFP4: 36, 13: 176}[t]
            if t in (T_F32, T_BF16):
                vecs.append((off, np.full(n, 0.01, "<f4").tobytes() if t == T_F32 else np.full(n, 0x3c24, "<u2").tobytes()))
            end = off + size
            infos += s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", t, off)
            continue
        if floats and t in (T_Q8_0, T_NVFP4):   # (to compare the graph alone with llama.cpp's: no rounded inputs)
            t, kind = T_F32, "proj"
        if t in (T_F32, T_BF16):
            v = {"bias": lambda: rng.normal(0, 0.1, n), "query": lambda: rng.normal(0, 1.0, n), "conv": lambda: rng.normal(0, 0.4, n), "rel": lambda: rng.normal(0, 0.3, n),
                 "down": lambda: rng.uniform(0.03, 0.09, n), "proj": lambda: rng.normal(0, 1.0 / math.sqrt(dims[0]), n)}.get(kind, lambda: rng.uniform(0.5, 1.5, n))()
            v = np.asarray(v, np.float32)
            data += v.tobytes() if t == T_F32 else (v.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        elif t == T_NVFP4:
            data += nvfp4_tensor(rng, dims[1] * dims[2], dims[0], edge, first)
        else:
            data += q8_tensor(rng, int(np.prod(dims[1:])), dims[0])
        infos += s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", 34 if name == retype else t, off)     # (34: a type that no loader reads)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(keys)) + b"".join(kv(*k) for k in keys) + infos
    head += b"\0" * (-len(head) % 32)
    if blank:
        return head, [(len(head) + o, v) for o, v in vecs], len(head) + end
    return head + bytes(data)


# ---------------------------------------------------------------- reference
class G(gt.G):
    """The tensors as the engine computes with them: the matrices of any type but NVFP4 as Q8_0 rows (Q4_K as itself),
    NVFP4 with its exact values, small ones as floats; float64."""
    floats = False                              # every F32 matrix as floats

    def get(self, name):
        if name in self.cache:
            return self.cache[name]
        dims, ty, off = self.t[name]
        n = int(np.prod(dims))
        if ty == T_NVFP4:
            blk = np.frombuffer(bytes(self.g.raw(name, n // 64 * 36)), np.uint8).reshape(-1, 36)
            c = blk[:, 4:].reshape(-1, 4, 8)
            w = np.concatenate([KVALUES[c & 15], KVALUES[c >> 4]], axis=2) * ue4m3(blk[:, :4])[:, :, None]
            w = w.reshape(dims[::-1])
        elif ty == T_BF16 and ("conv_proj" in name or "sink_proj" in name):
            w = (np.frombuffer(bytes(self.g.raw(name, 2 * n)), "<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(dims[::-1])
        elif ty == T_F32 and (len(dims) == 1 or self.floats or not name.endswith(MATRICES)):
            w = np.frombuffer(bytes(self.g.raw(name, 4 * n)), "<f4").astype(np.float64).reshape(dims[::-1])
        else:
            K, M = dims[0], n // dims[0]
            self.g.tensors[name] = [K, M], ty, off
            rows, wt = ga.rows_for(self.g, name, M, K)
            w = ga.dequant(rows, wt, K).astype(np.float64).reshape(dims[::-1])
        self.cache[name] = w
        return w


def nrm(x):
    return rms(x, 1.0, 1e-6)


def soft(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def sigm(x):
    return 1 / (1 + np.exp(-x))


def mix(states, q):
    """states: list of [n, dim]; q [nq, dim]: [n, nq, dim], the normed states weighed by softmax(state . q / sqrt(dim))."""
    st = np.stack([nrm(x) for x in states], axis=1)
    w = soft(np.einsum("nsd,qd->nqs", st, q) / math.sqrt(st.shape[-1]))
    return np.einsum("nqs,nsd->nqd", w, st)


def clip(x, t):
    return x * (t / np.maximum(np.sqrt((x * x).sum(axis=-1, keepdims=True)), t))


def conv(x, w, taps=None):
    """x [n, c] with zeros before it, w [c, 4] (oldest first), taps [n, heads, 4] (newest first)."""
    n, c = x.shape
    h = np.concatenate([np.zeros((3, c)), x])
    o = sum(h[i:i + n] * w[:, i] for i in range(4))
    if taps is not None:
        t = np.repeat(taps, c // taps.shape[1], axis=1)
        o = o + sum(h[3 - g:3 - g + n] * t[:, :, g] for g in range(4))
    return (x + o) / math.sqrt((2 if taps is not None else 1) * 4 + 1)


def forward(g, ids, quant=True, routes=None):
    """Logits after each position of ids (float64)."""
    K = lambda k: g.kv["inkling2_loop." + k]    # noqa: E731
    W = lambda k: g.get(k + ".weight")          # noqa: E731
    aq = act_quant if quant else (lambda v: v)
    L, dim, hd, eps = K("block_count"), K("embedding_length"), K("attention.key_length"), K("attention.layer_norm_rms_epsilon")
    heads, nk, block, n = K("attention.head_count")[0], K("attention.head_count_kv")[0], K("attn_res.block_size"), len(ids)
    E, used, nrel = K("expert_count"), K("expert_used_count"), K("attention.relative_length")
    pos = np.arange(n)
    tau = 1 + K("attention.log_scale_alpha") * np.log(np.maximum(1.0, (pos + 1) / K("attention.log_scale_floor")))

    def control(cur, msg, b, c):
        z = np.concatenate([nrm(cur), nrm(msg)], axis=1) @ W(b + "loop_%s_ctrl_down" % c).T
        return cur - np.tanh(z @ W(b + "loop_%s_ctrl_forget" % c).T) * cur + np.tanh(z @ W(b + "loop_%s_ctrl_gain" % c).T) * msg

    def layer(ip, cur, blocks, msg):
        b, swa, x0 = "blk.%d." % ip, K("attention.sliding_window_pattern")[ip], cur
        inp = [cur] * 3
        if ip:
            m = mix(blocks + [cur], W(b + "attn_res_query").reshape(-1, dim))
            inp = [m[:, 0]] * 3 if swa else [m[:, j] for j in range(3)]
        if msg is not None:
            inp = [control(inp[j], msg[:, j], b, CTRL[j]) for j in range(3)]
        hq, hk, hv = (rms(inp[j], W(b + ("attn_norm" if swa else "attn_%s_inp_norm" % "qkv"[j])), eps) for j in range(3))
        k, v = aq(hk) @ W(b + "attn_k").T, aq(hv) @ W(b + "attn_v").T
        tk = None if swa else (hk @ W(b + "attn_k_conv_proj").T).reshape(n, nk, 4)
        tv = None if swa else (hv @ W(b + "attn_v_conv_proj").T).reshape(n, nk, 4)
        k = clip(conv(k, W(b + "attn_k_conv"), tk).reshape(n, nk, hd), K("attention.qk_clip"))
        v = nrm(conv(v, W(b + "attn_v_conv"), tv).reshape(n, nk, hd))
        q = clip((aq(hq) @ W(b + "attn_q").T).reshape(n, heads, hd) * W(b + "attn_q_clip"), K("attention.qk_clip"))
        r = clip((aq(hq) @ W(b + "attn_rel").T).reshape(n, heads, nrel) * W(b + "attn_rel_clip"), K("attention.relative_clip"))
        if not swa:
            q, r = q * tau[:, None, None], r * tau[:, None, None]
        sink = hq @ W(b + "attn_sink_proj").T
        table = W(b + "attn_rel_bias")
        ext, att = len(table), np.zeros((n, heads, hd))
        for t in range(n):
            lo = max(0, t - K("attention.sliding_window") + 1) if swa else 0
            d = t - np.arange(lo, t + 1)
            for h in range(heads):
                bias = np.where(d < ext, table[np.minimum(d, ext - 1)] @ r[t, h], 0)
                z = k[lo:t + 1, h * nk // heads] @ q[t, h] / math.sqrt(hd) + bias
                w = soft(np.append(z, sink[t, h]))
                att[t, h] = w[:-1] @ v[lo:t + 1, h * nk // heads]
        o = att.reshape(n, -1) * sigm(aq(hq) @ W(b + "attn_gate").T)
        o = conv(aq(o) @ W(b + "attn_output").T, W(b + "attn_post_conv"))
        if ip % block == 0:
            blocks.append(x0)
            cur = o
        else:
            cur = x0 + o
        h = mix(blocks + [cur], W(b + "ffn_res_query").reshape(1, -1))[:, 0]
        if msg is not None:
            h = control(h, msg[:, 3], b, "ffn")
        h = rms(h, W(b + "ffn_norm"), eps)
        p = sigm(h @ W(b + "ffn_gate_inp").T)
        sel_p, hx, out = p + g.get(b + "exp_probs_b.bias"), aq(h), np.zeros_like(h)
        gu, dn = W(b + "ffn_gate_up_exps"), W(b + "ffn_down_exps")
        s1, s2 = ((g.get(b + x + ".scale") if b + x + ".scale" in g.t else np.ones(E)) for x in ("ffn_gate_up_exps", "ffn_down_exps"))
        F, b1, b2 = gu.shape[1] // 2, K("activation.situ_beta"), K("activation.situ_linear_beta")
        for t in range(n):
            sel = sorted(range(E), key=lambda e: (-sel_p[t, e], e))[:used]
            if routes is not None:
                routes.append(sel)
            for e in sel:
                z = gu[e] @ hx[t] * s1[e]
                a = b1 * np.tanh(z[:F] / b1) * sigm(z[:F]) * b2 * np.tanh(z[F:] / b2)
                out[t] += p[t, e] / p[t, sel].sum() * K("expert_weights_scale") * s2[e] * (dn[e] @ aq(a))
        return cur + conv(out, W(b + "ffn_post_conv"))

    x = rms(W("token_embd")[ids], W("token_embd_norm"), eps)
    blocks, start, end = [], K("loop.start"), K("loop.end")
    for ip in range(start):
        x = layer(ip, x, blocks, None)
    prelude, before = x, list(blocks)
    for ps in range(K("loop.count")):
        bank = blocks[len(before) + 1:] + [x]
        x, blocks = prelude, list(before)
        for ip in range(start, end):
            x = layer(ip, x, blocks, mix(bank, W("blk.%d.loop_msg_query" % ip)) if ps else None)
    for ip in range(end, L):
        x = layer(ip, x, blocks, None)
    h = rms(mix(blocks + [x], W("output_res_query").reshape(1, -1))[:, 0], W("output_norm"), eps)
    z = aq(h) @ W("output").T[:, :K("vocab_size_unpadded")]
    c = K("final_logit_softcapping")
    return c * np.tanh(z / c)


def chat_reference(tok, g, text):
    """The file's template, rendered by jinja2; {% generation %} is transformers' own mark."""
    try:
        import jinja2
    except ImportError:
        return None
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    t = g.g.kv["tokenizer.chat_template"].decode().replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    return tok.encode(env.from_string(t).render(messages=[{"role": "user", "content": text}]))


P_ = "inkling2_loop."
KEY = "error: GGUF metadata key " + P_ + "%s is missing or has an unexpected type"
SHAPE = "error: Inkling 2 shapes the engine does not run (widths, the loop, blocks, clips, vocabulary)"
REFUSE = {
    "bad-ink-nokey.gguf": (dict(drop_key=P_ + "attn_res.block_size"), KEY % "attn_res.block_size"),
    "bad-ink-keytype.gguf": (dict(key_as_string=P_ + "loop.count"), "gate:KEYTYPE"),
    "bad-ink-varying.gguf": (dict(change={P_ + "loop.varying": True}), SHAPE),
    "bad-ink-loop.gguf": (dict(change={P_ + "loop.end": 9}), SHAPE),
    "bad-ink-block.gguf": (dict(core=(3, 6)), SHAPE),
    "bad-ink-visits.gguf": (dict(change={P_ + "loop.count": 40}), SHAPE),
    "bad-ink-heads.gguf": (dict(change={P_ + "attention.head_count_kv": (U32, [2] * 7 + [1])}), SHAPE),
    "bad-ink-rope.gguf": (dict(change={P_ + "rope.dimension_count": 64}), SHAPE),
    "bad-ink-clip.gguf": (dict(change={P_ + "attention.qk_clip": float("nan")}), "gate:RANGE"),
    "bad-ink-vocab.gguf": (dict(change={P_ + "vocab_size_unpadded": 1000}), SHAPE),
    "bad-ink-experts.gguf": (dict(change={P_ + "expert_used_count": 40}), "gate:RANGE"),
    "bad-ink-tab.gguf": (dict(drop_tensor="blk.1.attn_rel_bias.weight"), "error: GGUF tensor blk.1.attn_rel_bias.weight is missing"),
    "bad-ink-msg.gguf": (dict(drop_tensor="blk.4.loop_msg_query.weight"), "error: GGUF tensor blk.4.loop_msg_query.weight is missing"),
    "bad-ink-oq.gguf": (dict(drop_tensor="output_res_query.weight"), "error: GGUF tensor output_res_query.weight is missing"),
    "bad-ink-type.gguf": (dict(retype="blk.0.attn_sink_proj.weight"), "gate:BLOCKS"),  # (TQ1_0's blocks have 256 weights)
    "bad-ink-template.gguf": (dict(template=b"{% for m in messages %}{{ m['content'] }}{% endfor %}"),
                              "error: the chat template in the GGUF file is none the engine knows (Llama 3, ChatML, DeepSeek-R1, "
                              "Mistral, Granite, Phi-4-mini, gpt-oss, Muse Glimmer, Inkling 2): its form, if TIE has it, is --chat-form N (docs/USAGE.md)"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", action="append", default=[], help="NAME=PATH [FLAGS]")
    ap.add_argument("--run", default="")
    ap.add_argument("--native", action="append", default=[], help="NAME=PATH, run without --run")
    ap.add_argument("--only", default="")
    ap.add_argument("--vocab-from", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    want = lambda c: not a.only or c in a.only.split(",")   # noqa: E731
    bins = [(b.split("=", 1)[0], shlex.split(a.run) + shlex.split(b.split("=", 1)[1])) for b in a.bin]
    bins += [(b.split("=", 1)[0], shlex.split(b.split("=", 1)[1])) for b in a.native]
    rng = np.random.default_rng(5)
    vocab, files, fails = vocabulary(rng), {}, 0
    for key, kw in (("ink", {}), ("ink-z", dict(edge=True, floor=8, passes=2)),
                    ("ink-s", dict(layers=2, core=(0, 2), passes=2, experts=4, used=4, q8_from=1)),
                    ("ink-t", dict(layers=2, core=(0, 2), passes=2, experts=4, used=4, q8_from=1, first=(0xFF, 0x80, 0x9B, 0x7F))), ("ink-v", None)):
        if kw is None:
            if not a.vocab_from:
                continue
            kw = dict(dim=64, ffn=64, layers=4, core=(2, 4), passes=2, experts=4, used=2, q8_from=2)
        files[key] = os.path.join(a.out, "synth-%s.gguf" % key)
        open(files[key], "wb").write(build(rng, vocab=real_vocabulary(a.vocab_from) if key == "ink-v" else vocab, **kw))

    def check(ok, line):
        nonlocal fails
        fails += not ok
        print(("ok   " if ok else "FAIL ") + line)

    def alike(what, res):
        """res: (binary, how) -> bytes; each binary's runs alike, the exact ones all alike."""
        ex = [k for k in res if not k[0].startswith("fast")]
        bad = [k for k, v in res.items() if not v or v != next(res[j] for j in res if j[0] == k[0])]
        bad += [k for k in ex if res[k] != res[ex[0]]]
        check(not bad, "%s: %d runs, the same bytes%s" % (what, len(res), " but %s" % sorted(set(bad)) if bad else ""))

    for key in [k for k in ("ink", "ink-v") if k in files]:
        g = G(files[key])
        tok = arch_ref.Tokenizer(g.g)
        for name, eng in bins:
            if want("tok"):
                bad = [t for t in TOK_TEXTS if print_tokens(eng, files[key], t) != tok.raw(t)]
                check(not bad, "tok %s %s: %d texts%s" % (key, name, len(TOK_TEXTS), bad or ""))
            if want("chat"):
                for text in ("What is the capital of France?", "hello  world\n\nok"):
                    exp = chat_reference(tok, g, text)
                    if exp is None:
                        print("SKIP chat (no jinja2)")
                        break
                    got = print_tokens(eng, files[key], text, raw=False)
                    check(got == exp, "chat %s %s %r: %d ids%s" % (key, name, text, len(got), "" if got == exp else " %s, want %s" % (got, exp)))
    if want("logits"):                          # (ink-s: few visits, no choice of experts: rounding stays small)
        for key in "ink-s", "ink-t":            # (ink-t: the large scale makes much of a rounding, too much of fast mode's; a scale read wrongly is 3 away)
            g, ids = G(files[key]), list(np.random.default_rng(11).integers(256, 900, 30))
            ref = forward(g, ids)
            for name, eng in bins:
                if key == "ink-t" and name.startswith("fast"):
                    continue
                lg = engine_logits(eng, files[key], ids, os.path.join(a.out, "lg-%s-%s.f32" % (key, name)))[0]
                d, most = float(np.abs(lg.reshape(ref.shape) - ref).max()), 0.3 if name.startswith("fast") else 0.5 if key == "ink-t" else 1e-3
                check(d < most, "logits %s %s n=30: %.1e from the reference at most (bound %g)" % (name, key, d, most))
        for key, n in (("ink", 30), ("ink", 90), ("ink-z", 30), ("ink-z", 90)):
            g, ids = G(files[key]), list(np.random.default_rng(11).integers(256, 900, n))
            ref = forward(g, ids)
            refnq, got = forward(g, ids, quant=False), {}
            for name, eng in bins:
                lg, so, se = engine_logits(eng, files[key], ids, os.path.join(a.out, "lg-%s-%s-%d.f32" % (key, name, n)))
                got[name, ""] = lg.tobytes()
                fails += not compare("logits %s %s n=%d" % (name, key, n), ref, refnq, lg, ref.shape[1])
                if key == "ink-z" and not name.startswith("fast"):  # (until an activation rounds the other way: small random models make much of it)
                    near = int((np.abs(lg.reshape(ref.shape) - ref).max(axis=1) < 1e-4).sum())
                    check(3 * near >= n, "logits %s %s n=%d: %d positions within 1e-4" % (name, key, n, near))
            alike("logits %s n=%d" % (key, n), got)
    if want("same"):
        res = {}
        for name, eng in bins:
            for t in (1, 3):
                lg, so, se = engine_logits(eng, files["ink"], list(range(300, 341)), os.path.join(a.out, "same-%s-%d.f32" % (name, t)), threads=t, n=8)
                res[name, t] = lg.tobytes() + so
        alike("same", res)
    if want("chunk"):
        for key, n in (("ink", 2), ("ink", 33), ("ink", 129), ("ink", 600), ("ink-z", 33), ("ink-z", 131)):
            for kv in ([], ["--kv", "f16"]):
                ids, res = ",".join(map(str, np.random.default_rng(100 + n).integers(256, 900, n))), {}
                for name, eng in bins:
                    for tag, extra in (("chunks1", ["-t", "1"]), ("chunks3", ["-t", "3"]), ("tokens", ["-t", "2", "--no-batch-prompt"])):
                        out = os.path.join(a.out, "chunk-%s-%s-%d-%s.f32" % (key, name, n, tag))
                        rc, so, se = run(eng + ["-m", files[key], "--tokens", ids, "-n", "6", "--dump-logits", out, "--print-tokens"] + extra + kv)
                        gen = [l for l in (so + se).splitlines() if l.startswith(b"GEN_TOKENS:")]
                        res[name, tag] = open(out, "rb").read() + gen[0] if rc == 0 and gen else b""
                alike("chunk %s n=%d %s" % (key, n, " ".join(kv)), res)
    if want("refuse"):
        for fname, (kw, line) in REFUSE.items():
            p = os.path.join(a.out, fname)
            open(p, "wb").write(build(np.random.default_rng(3), vocab=vocab, **kw))
            for name, eng in bins:
                rc, so, se = run(eng + ["-m", p, "-p", "x", "-n", "1"])
                msg = se.decode(errors="replace").strip()
                good = rc == 2 and refusal.is_((msg.splitlines() or [""])[-1], line)
                check(good, "refuse %s %s%s" % (fname, name, "" if good else ": exit %d, %r (want %r)" % (rc, msg[-300:], line)))
    print("FAILED" if fails else "PASS", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
