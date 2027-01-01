#!/usr/bin/env python3
"""models_test.py -- whole models against the exact-mode contract, byte for byte.

  models_test.py --lib-dir DIR --bin NAME=CMD [--bin ...] [--bin35 NAME=CMD ...] [--only GLOB]
      every case below: a small random GGUF file, run by the reference
      (ref/model.py, docs/EXACT.md) and by each engine. The logits after every
      prompt token (--dump-all-logits), then greedy tokens with their
      log-probabilities (the worker, gen_steps.py; the prompt read in chunks,
      and with --no-batch one token at a time) must be the reference's, each
      with another number of threads. The cases run side by side (--jobs).
  models_test.py --lib-dir DIR --check | --write
      no engine: the files' and the reference's bytes are those that
      golden.sha256 has (lines model/CASE.gguf, model/CASE.out); --write adds
      the lines of new cases, and never changes one that is there.
  models_test.py --lib-dir DIR --metal tie-metal [--only GLOB]
      the Apple GPU engine (docs/METAL.md) on the cases it can load; the others
      are skipped with its reason. Every logit after the prompt's first 1, 2, ...
      tokens (each a prompt of its own; of a long one some lengths) and at every
      generated token
  models_test.py --lib-dir DIR --save OUT
      only the cases' files, for a GPU pack: scripts/gpu/exact_prompts.sh
      TIEOPS CPU OUT/CASE.gguf OUT/CASE.ids (widths a multiple of 256)

The kernels' records (exact_gen.c) hold the operations; this holds what is made
of them: the order of a layer's steps, which rows are read, rotary scalings,
the KV caches, recurrent states, expert routing, and the matrices a loader
makes of each GGUF type. --bin35: the x86 engine's Qwen3.5 build, for the cases
that need it. Needs numpy and a C compiler.
"""
import argparse
import fnmatch
import hashlib
import multiprocessing
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "ref"), HERE, os.path.join(HERE, "../../aarch64/tests"), os.path.join(HERE, "../../scripts"), os.path.join(HERE, "gpu")]
import gemma_test  # noqa: E402
import gen_deepseek_gguf  # noqa: E402
import gen_fam_gguf  # noqa: E402
import gen_gguf as G  # noqa: E402
import gen_moe_gguf  # noqa: E402
import gen_qwen4_gguf  # noqa: E402
import golden_sum  # noqa: E402
import gptoss_test  # noqa: E402
import granite_test  # noqa: E402
import inkling_test  # noqa: E402
import model as ref  # noqa: E402
import muse_test  # noqa: E402
import near_types  # noqa: E402
import nemotron_test  # noqa: E402
import phi3_test  # noqa: E402
import spec_test  # noqa: E402
import steps_test as S  # noqa: E402
import worker_test  # noqa: E402
from gen_steps import steps  # noqa: E402

Q40, Q2K, Q3K, Q4K, Q5K, Q6K, F32T, F16T, BF16T = G.T_Q4_0, G.T_Q2_K, G.T_Q3_K, G.T_Q4_K, G.T_Q5_K, G.T_Q6_K, G.T_F32, G.T_F16, G.T_BF16
rng, template = S.rng, S.template
PROJ = ["%s.weight" % x for x in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")]
EMB = "token_embd.weight"


def of(t, **more):
    """Every projection of type t, then the given ones (emb: the embedding, _: a dot)."""
    return dict({p: t for p in PROJ}, **{EMB if k == "emb" else k.replace("_l", "blk.", 1).replace("__", ".") + ".weight": v for k, v in more.items()})


def qwen3(seed=5, shape=(256, 512, 2, 2, 1, 128), **kw):
    return G.build(rng(seed), template("qwen3"), shape=shape, **kw)[0]


def llama(**kw):
    """A small vocabulary and a context past two attention chunks."""
    return G.build_arch(rng(), n_vocab=1024, drop_key="llama.context_length", extra_key=("llama.context_length", G.U32, 2048), **kw)


def yarn(factor, orig, shape):
    k = "qwen3.rope.scaling."
    return qwen3(8, shape, extra_keys=[(k + "type", G.STR, b"yarn"), (k + "factor", G.F32, factor), (k + "original_context_length", G.U32, orig)])


def rope_freqs():
    """Llama 3.1's rope_freqs.weight: divisors of the inverse frequencies."""
    head, tens = S.parse(llama())
    return S.emit(head, tens + [["rope_freqs.weight", (16,), F32T, np.linspace(1.0, 32.0, 16, dtype=np.float32).tobytes()]])


def qwen2(shape=(64, 96, 2, 4, 2, 32)):
    """The Qwen3 file without its q / k norms, with biases on q, k and v."""
    (nk, kv), tens = S.parse(G.build(rng(), template("smollm2"), shape=shape)[0])
    r = rng(6)
    bias = [["blk.%d.attn_%s.bias" % (l, c), (n,), F32T, r.uniform(-1, 1, n).astype(np.float32).tobytes()]
            for l in range(shape[2]) for c, n in (("q", shape[3] * shape[5]), ("k", shape[4] * shape[5]), ("v", shape[4] * shape[5]))]
    return S.emit((nk, kv.replace(b"qwen3", b"qwen2")), [t for t in tens if "_norm.weight" not in t[0] or "attn_norm" in t[0] or
                                                         "ffn_norm" in t[0] or t[0] == "output_norm.weight"] + bias)


def granite4(**kw):
    return granite_test.build(rng(), vocab=G.arch_vocabulary(rng(), "granite", 4099), **kw)


def tiny_router(make):
    """gpt-oss with other routers, the same in each layer: make(experts, width, rng) -> weights, biases."""
    head, tens = S.parse(gptoss_test.build(rng(7), layers=2))
    weights, biases = make(8, 192, rng(9))
    new = {"ffn_gate_inp.weight": weights, "ffn_gate_inp.bias": biases}
    return S.emit(head, [[n, d, t, new[n[6:]].astype(np.float32).tobytes() if n[6:] in new else x] for n, d, t, x in tens])


def nemotron(**kw):
    return nemotron_test.build(rng(), nemotron_test.vocabulary(rng()), **kw)


def case(build, n=12, gen=4, kv=0, q35=0, ends=(), at=None, ask=False, ctx=2048):
    """ends: places of the prompt that hold Qwen's end-of-text token; at: the lengths of the prompt whose logits are
    looked at (None: all); ask: a POINT and a SCORE request instead (embeddings, Kev's vectors; rerank, decide);
    ctx: the context asked for."""
    return dict(build=build, n=n, gen=gen, kv=kv, q35=q35, ends=ends, at=at, ask=ask, ctx=ctx)


P4 = (256, 512, 2, 4, 2, 128)
CASES = {
    # attention: heads on KV heads, one to three chunks of 512 positions, the three caches
    "qwen3": case(lambda: qwen3(shape=(64, 96, 2, 2, 1, 32)), n=20),
    "qwen3-4h2k": case(lambda: qwen3(shape=(128, 96, 2, 4, 2, 64)), n=20),
    "llama-f32": case(llama, n=1100), "llama-f16": case(llama, n=600, kv=1), "llama-q8": case(llama, n=1100, kv=2),
    "qwen3-f16": case(lambda: qwen3(shape=P4), kv=1), "qwen3-q8": case(lambda: qwen3(shape=P4), kv=2),
    # rotary scalings, biases, Granite's scales, Phi's joined matrices
    "yarn": case(lambda: yarn(4.0, 4096, (256, 512, 2, 2, 1, 128)), n=40),
    "yarn-short": case(lambda: yarn(3.3, 300, (64, 96, 2, 2, 1, 64)), n=40),
    "llama3-freqs": case(rope_freqs, n=40), "qwen2": case(qwen2, n=20),
    "granite": case(lambda: G.build_arch(rng(), b"granite", eps=0.2, shape=(64, 96, 4, 2, 1, 32)), n=20),
    "phi3": case(lambda: phi3_test.build(rng()), n=20),
    # LongRoPE: texts of more than the 256 tokens that have the short factors, and one that grows past them
    "phi3-over": case(lambda: phi3_test.build(rng()), n=300, at=(255, 256, 257, 300)), "phi3-grows": case(lambda: phi3_test.build(rng()), n=250, gen=12),
    "phi3-mix": case(lambda: phi3_test.build(rng(), shape=(256, 512, 2, 4, 2, 64), factors=False, attn_factor=False, mtypes={
        "attn_qkv.weight": Q6K, EMB: Q6K, "ffn_up.weight": Q4K, "ffn_down.weight": Q6K})),
    # what the loader makes of each type, and of a group of two
    "load-q4km": case(lambda: qwen3(mtypes=of(Q4K, emb=Q6K, _l0__attn_v=Q6K, _l0__ffn_down=Q6K))),
    "load-q4ks": case(lambda: qwen3(mtypes=of(Q4K, emb=Q6K, _l0__attn_v=Q5K, _l0__ffn_down=Q5K))),
    "load-q5km": case(lambda: qwen3(mtypes=of(Q5K, emb=Q6K, _l0__attn_v=Q6K, _l0__ffn_down=Q6K))),
    "load-q6k": case(lambda: qwen3(mtypes=of(Q6K, emb=Q6K))), "load-q6k-head": case(lambda: qwen3(head=Q6K, mtypes=of(Q4K, emb=Q6K))),
    "load-q3k": case(lambda: qwen3(mtypes=of(Q3K, emb=Q3K))), "load-q2k": case(lambda: qwen3(mtypes=of(Q2K, emb=Q2K))),
    "load-f16": case(lambda: qwen3(mtypes=of(F16T, emb=F16T))), "load-f32": case(lambda: qwen3(mtypes=of(F32T))),
    "load-bf16": case(lambda: qwen3(mtypes=of(BF16T))),
    "load-each": case(lambda: qwen3(mtypes=dict(zip(PROJ, (Q5K, Q2K, F16T, Q3K, BF16T, Q6K, F32T)), **{EMB: Q5K}))),
}
CASES.update({
    # Mamba-2 hybrids, ReLU^2 blocks, routed experts, Q5_0 rows
    "granite4h": case(granite4, n=20),
    "granite4h-mix": case(lambda: S.granite(types=dict(q=Q4K, k=Q4K, v=Q6K, o=Q6K, gate=Q6K, up=Q6K, down=Q6K, emb=Q6K, out_proj=Q6K, **{"in": Q4K})), n=20),
    "nemotron": case(nemotron, n=20),
    "nemotron-mix": case(lambda: S.nemotron(types=dict(q=Q6K, k=Q6K, v=Q6K, o=Q6K, out_proj=Q4K, up=Q6K, down=Q6K, out=Q6K, **{"in": Q6K})), n=20),
    "nemotron-moe": case(lambda: nemotron(moe=True), n=20),
    "nemotron-moe-mix": case(lambda: S.nemotron(moe=True, F=256, Fsh=256, types=dict(up_sh=Q6K, down_sh=Q6K, q=Q4K, k=Q4K, v=Q6K, up_exps=Q6K)), n=20),
})


def gemma(**kw):
    vocab, merges = gemma_test.vocabulary()
    return gemma_test.build(rng(7), vocab=vocab, merges=merges, **kw)


# E2B / E4B in small: per-layer embeddings, the last three layers on other layers' K and V
PLE = dict(pattern=(1, 0, 1, 1, 0, 1, 1, 0), kvs=1, kvg=1, no_v_global=False, ple=64, shared=3)
G4 = dict(q=Q4K, k=Q4K, o=Q4K, gate=Q4K, up=Q4K, emb=Q4K)
CASES.update({
    # sliding windows (the last across attention chunks), GELU, soft-capped logits, per-layer embeddings, experts
    "gemma4": case(gemma, n=24), "gemma4-f16": case(gemma, n=24, kv=1),
    "gemma4-window": case(lambda: gemma(pattern=(1, 0), window=100), n=640),
    "gemma4-q5": case(lambda: gemma(dim=256, hidden=512, heads=8, softcap=30.0, types=dict(G4, v=Q5K, down=Q6K)), n=24),
    "gemma4-q6": case(lambda: gemma(dim=256, hidden=512, heads=8, softcap=30.0, types=dict(G4, v=Q6K, o=Q6K, gate=Q6K, up=Q6K, down=Q6K, emb=Q6K)), n=24),
    "gemma4-ple": case(lambda: gemma(hidden=[256] * 5 + [512] * 3, **PLE), n=24),
    "gemma4-ple-mix": case(lambda: gemma(dim=256, heads=8, softcap=30.0, hidden=[512] * 5 + [1024] * 3, types=dict(
        G4, v=Q6K, down=Q6K, ple_emb=Q5K, ple_gate=F32T, ple_out=F32T), **PLE), n=24),
    "gemma4-moe": case(lambda: gemma(hidden=160, moe=(8, 2, 96)), n=24),
    "gemma4-moe-mix": case(lambda: gemma(dim=256, hidden=256, heads=8, softcap=30.0, moe=(8, 2, 96), types=dict(G4, gu_exps=Q4K)), n=24),
})
CASES.update({
    # attention sinks (one chunk and two), MXFP4 rows (all their scales), OpenAI's gate, its YaRN, a softmax router
    "gpt-oss": case(lambda: gptoss_test.build(rng(7)), n=24), "gpt-oss-f16": case(lambda: gptoss_test.build(rng(7)), n=24, kv=1),
    "gpt-oss-edge": case(lambda: gptoss_test.build(rng(7), edge=True, experts=32), n=24),
    "gpt-oss-window": case(lambda: gptoss_test.build(rng(7), layers=2, window=100), n=640),
    # the 20B's proportions: 64 heads on 8, 32 experts, rows of 64 values times an odd number
    "gpt-oss-wide": case(lambda: gptoss_test.build(rng(7), dim=448, heads=64, kvh=8, layers=2, experts=32, ffn=448, window=20), n=40),
    # routers whose choice hangs on subnormal numbers: the biases alone, biases on equal larger logits, weights behind
    # larger ones that all experts share
    "gpt-oss-tiny-bias": case(lambda: tiny_router(lambda e, k, r: (np.zeros((e, k)), r.uniform(-1, 1, e) * 2.0**-126))),
    "gpt-oss-tiny-add": case(lambda: tiny_router(lambda e, k, r: (np.tile(np.eye(1, k), (e, 1)) * 2.0**-122, r.uniform(-1, 1, e) * 2.0**-126))),
    "gpt-oss-tiny-rows": case(lambda: tiny_router(lambda e, k, r: (np.concatenate(
        [np.tile(r.uniform(-1, 1, 32) * 2.0**-118, (e, 1)), r.uniform(-1, 1, (e, k - 32)) * 2.0**-126], 1), np.zeros(e)))),
})


def qwen35(**kw):
    return G.build35(rng(11), template("qwen35"), vocab=G.vocabulary(rng(11), q35=True), **kw)


def qwen_moe(tpl, exps=None, **kw):
    """A mixture; exps: the types of the experts' gate and up rows and of their down rows."""
    types = dict(kw.pop("mtypes", {}), **({"ffn_gate_exps.weight": exps[0], "ffn_up_exps.weight": exps[0], "ffn_down_exps.weight": exps[1]} if exps else {}))
    return gen_moe_gguf.build(rng(11), template(tpl), vocab=G.vocabulary(rng(11), q35=tpl == "qwen36"), mtypes=types, **kw)


def qwen4(shape={}, table=None, **types):
    """The file, and its table of n-gram rows (--ple)."""
    blob, rows, width = gen_qwen4_gguf.build(rng(13), template("qwen4"), G.vocabulary(rng(11), q35=True), **shape,
                                             mtypes={k.replace("_l", "blk.", 1).replace("__", ".") + ".weight": t for k, t in types.items()})
    return blob, gen_qwen4_gguf.build_ple(rng(20), rows, width, table or (Q8 if types else IQ4NL))


Q8, IQ4NL, IQ4XS = G.T_Q8_0, gen_qwen4_gguf.T_IQ4_NL, gen_qwen4_gguf.T_IQ4_XS


def qwen4_ud(top_k):
    """the types and the grouping (eight query heads a KV head) of Unsloth's UD-IQ4_XS of Qwen4-35B-A3B"""
    return qwen4(shape=dict(dim=512, heads=8, kv_heads=1, head_dim=256, rot=64, per=2, top_k=top_k), table=IQ4NL, **UD4)


UD4 = dict(ffn_gate_exps=IQ4XS, ffn_up_exps=IQ4XS, ffn_down_exps=Q4K, attn_qkv_gate=Q5K, hc_attn_up=Q6K, hc_ffn_up=Q6K, ple_key=BF16T, ple_value=BF16T, token_embd=Q5K,
           output=Q6K)


CASES.update({
    # Gated DeltaNet and gated attention with RoPE on part of a head, each layout of their matrices
    "qwen35": case(qwen35, q35=1),
    "qwen35-mix": case(lambda: qwen35(shape=(256, 512, 4, 4, 2, 64), rot=32, ab=Q6K, mtypes={
        "ffn_gate.weight": Q4K, "ffn_up.weight": Q6K, "attn_q.weight": Q4K, "attn_v.weight": Q6K, "attn_qkv.weight": Q4K,
        "attn_gate.weight": Q6K, EMB: Q4K}), q35=1),
    # a guessing layer behind the trunk (MTP block): read or not, no answer has another byte.  Its guesses are right as often as not (near)
    "qwen35-layer": case(lambda: qwen35(shape=(256, 512, 4, 16, 4, 256), interval=4, lin_heads=32, key_heads=16, rot=64, near=0.02, mtypes={
        "ffn_gate.weight": Q4K, "ffn_up.weight": Q4K, "attn_q.weight": Q4K, "attn_qkv.weight": Q4K}, head=Q8, mtp=1), gen=24, q35=1),
    # mixtures: a shared expert behind a gate, value heads in both orders, none (Qwen3-MoE)
    "qwen35-moe": case(lambda: qwen_moe("qwen36"), q35=1),
    "qwen35-moe-mix": case(lambda: qwen_moe("qwen36", (Q4K, Q5K), ab=F32T, head=Q6K, mtypes={"blk.3.ffn_down_exps.weight": Q6K}), q35=1),
    "qwen3-next": case(lambda: qwen_moe("qwen3next", nxt=True, shg=F16T, drop_key="qwen3next.full_attention_interval"), q35=1),
    "qwen3-next-in": case(lambda: qwen_moe("qwen3next", (Q4K, Q6K), nxt=True, legacy=True, ab=F32T, shg=BF16T, head=Q6K, mtypes={"ssm_in.weight": Q4K}), q35=1),
    "qwen3-moe": case(lambda: qwen_moe("qwen3", q3m=True, E=128, used=8), q35=1),
    "qwen3-moe-mix": case(lambda: qwen_moe("qwen3", (Q4K, Q4K), q3m=True, E=128, used=8, head=Q6K, mtypes={
        "attn_q.weight": Q4K, "attn_k.weight": Q4K, "attn_output.weight": Q4K, "attn_v.weight": Q6K}), q35=1),
    # hyper-connections, n-gram rows, the indexer's choice of cells
    "qwen4": case(qwen4, n=40, q35=1),
    "qwen4-layer": case(lambda: qwen4(shape=dict(near=0.02), table=IQ4NL), n=40, gen=24, q35=1),      # (its guessing layer: as qwen35-layer)
    "qwen4-mix": case(lambda: qwen4(attn_qkv_gate=Q6K, attn_q=Q4K, attn_k=Q4K, attn_v=Q6K, ssm_beta_alpha=Q4K, ffn_gate_exps=Q4K, ffn_up_exps=Q4K,
                                    ffn_down_exps=Q5K, _l0__ffn_gate_exps=IQ4XS, _l0__ffn_up_exps=IQ4XS, hc_attn_down_inject=Q4K,
                                    hc_ffn_down_inject=Q6K, ple_key=BF16T, ple_value=BF16T, token_embd=Q5K, output=Q6K), n=40, q35=1, ends=(9, 20, 21)),
})


def decays(blob, hv, g):
    """A Qwen3.5 file whose first DeltaNet heads forget at once: decays of about exp(g[h]), the input's part small."""
    (nk, kv), tens = S.parse(blob)
    for t in tens:
        if t[0].endswith("ssm_a"):
            a = np.frombuffer(t[3], np.float32).copy()
            a[:len(g)] = np.array(g, np.float32) / np.float32(1.5)
            t[3] = a.tobytes()
        if t[0].endswith("ssm_dt.bias"):        # softplus(1.25) = 1.5
            d = np.frombuffer(t[3], np.float32).copy()
            d[:len(g)] = 1.25
            t[3] = d.tobytes()
    return S.emit((nk, kv), tens)


K4 = dict({t: Q4K for t in ("attn_q.weight", "attn_k.weight", "attn_output.weight", "attn_qkv.weight", "ffn_gate.weight", "ffn_up.weight", "ssm_out.weight")},
          **{t: Q6K for t in ("attn_v.weight", "attn_gate.weight", "ffn_down.weight", EMB)})
# the types of the Q4_0 files of Gemma 4 that Google and ggml-org have
Q40S = dict({k: Q40 for k in ("q", "k", "v", "o", "gate", "up", "down", "ple_gate", "ple_out", "gu_exps", "down_exps")}, emb=Q8)
gemma_test.MORE_TYPES.update({t: G.MAKE[t] for t in (Q40, Q3K, Q2K, F16T)})
PLE4 = dict(PLE, dim=256, heads=8, softcap=30.0, hidden=[512] * 5 + [1024] * 3)
CASES.update({
    "gemma4-q40-google": case(lambda: gemma(types=dict(Q40S, emb=Q6K, ple_emb=Q6K, ple_proj=F16T), **PLE4), n=600),
    "gemma4-q40-ggml": case(lambda: gemma(types=dict(Q40S, ple_emb=Q40, ple_proj=BF16T), **PLE4), n=600),
    "gemma4-q40-moe": case(lambda: gemma(dim=256, hidden=256, heads=8, softcap=30.0, moe=(8, 2, 96), types=Q40S), n=24),
    "gemma4-bf16": case(lambda: gemma(types={k: BF16T for k in (*Q40S, "ple_emb", "ple_proj")}, **PLE4), n=24),
    # Qwen3.5's alpha and beta, whose rows are read as floats: of every kind of type
    "qwen35-256-ab": case(lambda: qwen35(shape=(256, 512, 4, 4, 2, 256), rot=64, ab=Q6K, mtypes=dict(K4, **{
        "blk.1.ssm_alpha.weight": Q5K, "blk.1.ssm_beta.weight": F16T, "blk.2.ssm_alpha.weight": Q3K, "blk.2.ssm_beta.weight": Q40})), q35=1),
    # a v of another type than q and k, one row format for the three
    "load-groups": case(lambda: qwen3(shape=(256, 512, 5, 4, 2, 128), mtypes=of(
        Q4K, _l0__attn_v=Q8, _l1__attn_q=Q6K, _l1__attn_k=Q6K, _l1__attn_v=Q8, _l2__attn_q=Q6K, _l2__attn_k=Q6K,
        _l3__attn_q=Q8, _l3__attn_k=Q8, _l3__attn_v=Q6K, _l4__attn_q=Q8, _l4__attn_k=Q8))),
    # shapes the GPU engines have kernels for (heads of 256, a model twice as wide as its experts), and decays that make
    # S dec subnormal
    "qwen35-256": case(lambda: qwen35(shape=(256, 512, 4, 4, 2, 256), rot=64, mtypes=K4), q35=1),
    "qwen35-256-q5": case(lambda: qwen35(shape=(256, 512, 4, 4, 2, 256), rot=64, ab=Q4K, mtypes=dict(K4, **{
        "attn_qkv.weight": Q5K, "ssm_out.weight": Q6K, "attn_output.weight": Q5K, "ffn_down.weight": Q5K, EMB: Q5K})), q35=1),
    "qwen35-forget": case(lambda: decays(qwen35(shape=(256, 512, 4, 4, 2, 256), rot=64, lin_heads=8, mtypes=K4), 8,
                                         (-91.6, -87.0, -100.0, -75.0, -60.0, -120.0)), n=24, q35=1),
    "qwen35-moe-256": case(lambda: qwen_moe("qwen36", dim=512, head_dim=256, rot=64), q35=1),
    "qwen4-256": case(lambda: qwen4(shape=dict(dim=512, head_dim=256, rot=64, per=2)), n=40, q35=1),
    "qwen4-ud": case(lambda: qwen4_ud(64), n=40, q35=1),
})
CASES.update({
    # an LM head of its own in Q4_K or Q5_K: this loader makes Q8_0 rows of it, for prompts and generated tokens alike,
    # also where a layer's Q4_K matrices stay as they are
    "head-q4k-qwen35": case(lambda: qwen35(shape=(256, 512, 4, 4, 2, 256), rot=64, head=Q4K, mtypes=K4), q35=1),
    "head-q5k-qwen35": case(lambda: qwen35(shape=(256, 512, 4, 4, 2, 256), rot=64, head=Q5K, mtypes=K4), q35=1),
    "head-q4k-qwen35-moe": case(lambda: qwen_moe("qwen36", dim=512, head_dim=256, rot=64, head=Q4K), q35=1),
    "head-q4k-qwen3-moe": case(lambda: qwen_moe("qwen3", q3m=True, E=128, used=8, head=Q4K), q35=1),
    "head-q4k-qwen4": case(lambda: qwen4(shape=dict(dim=512, head_dim=256, rot=64, per=2), table=IQ4NL, output=Q4K), q35=1),
})
LONG = (511, 512, 513, 640)
CASES.update({
    # more than one chunk of 512 cells in the layouts of heads of 128 and 256 (Qwen4: 512 cells its indexer chose)
    # a feed-forward of more than 16,384 values (Qwen3-14B's 17,408): the Metal kernel takes it in two passes
    "qwen3-wide": case(lambda: qwen3(shape=(256, 17408, 1, 2, 1, 128))),
    "qwen3-long": case(lambda: qwen3(mtypes=of(Q4K, _l0__attn_v=Q6K), drop_key="qwen3.context_length",
                                     extra_keys=[("qwen3.context_length", G.U32, 2048)]), n=640, at=LONG),
    "qwen35-long": case(lambda: qwen35(shape=(256, 512, 4, 4, 2, 256), rot=64, mtypes=K4, drop_key="qwen35.context_length",
                                       extra_key=("qwen35.context_length", G.U32, 2048)), n=640, at=LONG, q35=1),
    # heads wider than any model's: the reference has the room that a head needs, and no limit of its own
    "qwen35-768": case(lambda: qwen35(shape=(256, 512, 4, 4, 2, 768), rot=384, mtypes=K4, drop_key="qwen35.context_length",
                                      extra_key=("qwen35.context_length", G.U32, 2048)), n=640, at=LONG, q35=1),
    "qwen4-long": case(lambda: qwen4(shape=dict(dim=512, head_dim=256, rot=64, per=2, top_k=520)), n=640, at=(520, 523, 524, 525, 640), q35=1),
    # the requests without generated text: every token of theirs is a prompt's, so with Q6_K tensors it reads the Q8_0 rows (*-q6)
    "ask-qwen3": case(lambda: qwen3(shape=P4, mtypes=of(Q4K, _l0__attn_v=Q8, _l1__ffn_down=Q8, **{EMB: Q8})), ask=True),
    "ask-nemotron": case(nemotron, ask=True), "ask-llama": case(llama, ask=True), "ask-granite4h": case(granite4, ask=True), "ask-gemma4": case(gemma, ask=True),
    "ask-qwen35": case(lambda: qwen35(shape=(256, 512, 4, 4, 2, 256), rot=64, mtypes=dict(K4, **{t: Q5K for t in ("attn_v.weight", "attn_gate.weight", "ffn_down.weight", EMB)})), ask=True, q35=1), "ask-qwen3-moe": case(lambda: qwen_moe("qwen3", q3m=True, E=128, used=8), ask=True, q35=1),
    "ask-qwen4": case(lambda: qwen4(shape=dict(dim=512, head_dim=256, rot=64, per=2)), ask=True, q35=1),
    # decays below 2^-1022 and below what binary64 can hold: 0 (docs/EXACT.md, "Corrections to 0.1")
    "qwen35-forget-all": case(lambda: decays(qwen35(shape=(256, 512, 4, 4, 2, 256), rot=64, lin_heads=8, mtypes=K4), 8,
                                             (-706.0, -709.5, -720.0, -744.0, -746.0, -1100.0, -2900.0, -1e6)), n=24, q35=1),
    "ask-qwen3-q6": case(lambda: qwen3(shape=P4, mtypes=of(Q4K, emb=Q6K, _l0__attn_v=Q6K, _l0__ffn_down=Q6K, _l1__attn_output=Q6K, _l1__ffn_gate=Q6K, _l1__ffn_up=Q6K)), ask=True),
    "ask-granite4h-q6": case(lambda: S.granite(types=dict(q=Q4K, k=Q4K, v=Q6K, o=Q6K, gate=Q6K, up=Q6K, down=Q6K, emb=Q6K, out_proj=Q6K, **{"in": Q4K})), ask=True),
    "ask-nemotron-q6": case(lambda: S.nemotron(types=dict(q=Q6K, k=Q6K, v=Q6K, o=Q6K, out_proj=Q4K, up=Q6K, down=Q6K, out=Q6K, **{"in": Q6K})), ask=True),
    "ask-gemma4-q6": case(lambda: gemma(dim=256, hidden=512, heads=8, softcap=30.0, types=dict(G4, v=Q6K, o=Q6K, gate=Q6K, up=Q6K, down=Q6K, emb=Q6K)), ask=True),
    # Q4_0 matrices; Nemotron 3.5 Lightning's Q4_0 file in small (Q4_0 experts, 16 heads on a KV head)
    "load-q40": case(lambda: qwen3(mtypes=of(Q40, emb=Q40))),
    "nemotron-35": case(lambda: nemotron(moe=True, heads=16, kvh=1, F=160, types=dict({k: Q8 for k in (
        "emb", "out", "in", "out_proj", "q", "k", "v", "o", "up_sh", "down_sh")}, up_exps=Q40, down_exps=Q40)), n=20),
    "ask-nemotron-35": case(lambda: nemotron(moe=True, heads=16, kvh=1, F=160, types=dict({k: Q8 for k in (
        "emb", "out", "in", "out_proj", "q", "k", "v", "o", "up_sh", "down_sh")}, up_exps=Q40, down_exps=Q40)), ask=True),
})


def muse(**kw):
    return muse_test.build(rng(7), muse_test.vocabulary(rng()), **kw)


M4 = dict(dim=256, hidden=512, layers=4, heads=16, hd=32, types={k: Q4K for k in ("emb", "lm", "q", "k", "v", "agate", "o", "gate", "up", "down")})
CASES.update({
    # an attention gate, layers without rotation, two epsilons, small numbers before the after-norms, eight heads to a KV head
    "muse": case(lambda: muse(small=("o", "down"), cap=0.25), n=24), "muse-f16": case(muse, n=24, kv=1),
    "muse-window": case(lambda: muse(pattern=(1, 0), layers=2, window=100), n=640),
    "muse-q4": case(lambda: muse(swa_base=False, **M4), n=24),
    "muse-q6": case(lambda: muse(**dict(M4, types=dict(M4["types"], v=Q6K, o=Q6K, up=Q6K, down=Q6K, emb=Q6K, lm=Q6K))), n=24),
    "ask-muse": case(lambda: muse(**dict(M4, types=dict(M4["types"], down=Q6K, lm=Q6K))), ask=True),
})


def inkling(types=None, **kw):
    blob = inkling_test.build(rng(7), **kw)
    if types:
        head, tens = S.parse(blob)
        blob = S.emit(head, S.retype(tens, types, 9))
    return blob


CASES.update({
    # a loop with its messages and control values, attention residuals, a bias per distance, sinks, NVFP4 rows (all their scales)
    "inkling": case(inkling, n=24), "inkling-f16": case(inkling, n=24, kv=1),
    "inkling-wide-heads": case(lambda: inkling(dim=64, heads=2, kvh=1, hd=256, ffn=64), n=24),      # a head wider than the model
    "inkling-edge": case(lambda: inkling(edge=True, floor=8, passes=2), n=24),
    "inkling-window": case(lambda: inkling(layers=2, core=(0, 2), passes=2, window=100, extent=130), n=640, at=(1, 100, 512, 513, 640)),
    "inkling-mix": case(lambda: inkling(dim=256, ffn=256, q8_from=0, types=dict(attn_q=Q6K, attn_k=Q4K, attn_output=Q4K, token_embd=Q4K, output=Q6K,
                                                                                ffn_gate_up_exps=Q4K, ffn_down_exps=Q6K)), n=24),
    "ask-inkling": case(inkling, ask=True),
    # ssm_alpha and ssm_beta in F32, at a width an Apple GPU runs too
    "qwen35-moe-f32": case(lambda: qwen_moe("qwen36", dim=512, head_dim=256, rot=64, ab=F32T), q35=1),
})


def retyped(blob, **types):
    """The file with random matrices of other types in the places named."""
    head, tens = S.parse(blob)
    return S.emit(head, S.retype(tens, types, 9))


CASES.update({
    # an embedding in Q4_K that is no LM head, as in Q4_K_M files with an output.weight (docs/EXACT.md, "Load-time conversions")
    "embed-q4k": case(lambda: qwen3(head=Q6K, mtypes=of(Q4K, emb=Q4K))),
    "embed-q4k-gpt-oss": case(lambda: retyped(gptoss_test.build(rng(7), dim=256, layers=2), token_embd=Q4K, output=Q6K)),
    "head-q4k-gpt-oss": case(lambda: retyped(gptoss_test.build(rng(7), dim=256, layers=2), token_embd=Q6K, output=Q4K)),
    "gpt-oss-types": case(lambda: retyped(gptoss_test.build(rng(7), dim=256, layers=2), attn_q=Q4K, attn_k=Q6K, attn_v=F16T, attn_output=Q3K)),
})
CASES.update({
    # 4, 6, 8 and 3 query heads on a key's, and an attention layer behind another one: what a prompt's tokens but the last one
    # attend shows only there
    "qwen4-heads-%d-%d" % (h, k): case(lambda h=h, k=k, d=d: qwen4(shape=dict(layers=8, heads=h, kv_heads=k, head_dim=d)), n=150, at=(40, 150), q35=1)
    for h, k, d in ((8, 2, 64), (6, 1, 96), (8, 1, 256), (3, 1, 64))
})


# Qwen3.8-Flash-Next's proportions: Qwen4's network without the list of its layers' kinds (attention.recurrent_layers), experts 640
# wide, ten of them for a token, three value heads for a key head's one, six query heads on a key's, and every matrix by itself
FLASH = dict(layers=8, heads=12, kv_heads=2, head_dim=64, hk=4, hv=12, E=24, used=10, F=640, Fs=640, lr=320, ih=4, listed=False, parted=True)
CASES.update({
    "qwen4-flash": case(lambda: qwen4(shape=dict(FLASH, dim=640, per=2)), n=150, at=(1, 40, 150), q35=1),
    "qwen4-flash-types": case(lambda: qwen4(shape=dict(FLASH, dim=1024, per=4), table=IQ4NL, ffn_gate_exps=Q4K, ffn_up_exps=Q4K, ffn_down_exps=IQ4NL, ffn_gate_shexp=IQ4XS,
                                                       ffn_up_shexp=IQ4XS, ffn_down_shexp=IQ4NL, attn_qkv=Q4K, attn_gate=Q6K, hc_attn_down=Q4K, attn_q=Q4K, attn_k=Q4K, attn_v=Q6K, output=Q6K), n=40, q35=1),
    # experts whose width is a multiple of 32 and not of 256
    "qwen3-moe-96": case(lambda: qwen_moe("qwen3", q3m=True, F=96), n=40, q35=1),
    "qwen35-moe-160": case(lambda: qwen_moe("qwen36", F=160, Fs=224), n=40, q35=1),
})


def deepseek(table=Q8, **kw):
    """The file, and its table of n-gram rows (--ple)."""
    blob, rows, width = gen_deepseek_gguf.build(rng(17), **kw)
    return blob, gen_qwen4_gguf.build_ple(rng(20), max(rows, 1), width, table)


E4M3 = gen_qwen4_gguf.T_E4M3
CASES.update({
    # four streams, a window, compressed rows two to one and one to one, a choice among them, a pool, n-gram rows
    "deepseek": case(deepseek, n=60, gen=8),
    # groups of three and rows of their own, two choices from one source; a pool two layers share; other n-gram lengths
    "deepseek-ratios": case(lambda: deepseek(ratios=(0, 2, 1, 1), kv_from=(1, 2), index_from=(1, 2, 3), cand_from=2, engram=(0,), ngram=3, table=IQ4NL), n=60),
    "deepseek-three": case(lambda: deepseek(ratios=(0, 3, 3, 1), kv_from=(1, 3), index_from=(1, 2, 3), cand_from=3, engram=(), topk=5), n=60),
    # no pool, a window of four; experts limited at 0.3, one weight format per table
    "deepseek-window": case(lambda: deepseek(cand_from=-1, topk=3, window=4, table=E4M3), n=60),
    "deepseek-clamp": case(lambda: deepseek(heads=4, groups=2, ih=2, ihd=32, per=4, experts=6, used=2, clamp=0.3), n=60),
    # the release's proportions: heads of 512 of which 64 turn, keys of 128, 24 rows of 256 a token, many experts
    "deepseek-wide": case(lambda: deepseek(dim=256, heads=16, hd=512, rot=64, qr=128, groups=8, ih=8, ihd=128, per=8, ehd=256, experts=300, used=6, ffn=64,
                                           ratios=(0, 2, 1), kv_from=(1, 2), index_from=(1, 2), cand_from=2, engram=(1,)), n=40),
    # norms that leave values below the small floats' limits, streams that mix by 0 or 1
    "deepseek-edge": case(lambda: deepseek(edge=True), n=60),
    # more rows than one work item has keys, more cells than one chunk of attention
    "deepseek-long": case(lambda: deepseek(ratios=(0, 2, 1), kv_from=(1, 2), index_from=(1, 2), cand_from=-1, engram=(0,), window=300, topk=280), n=640, at=(1, 299, 301, 560, 640)),
    # a layer that chooses in the pool with one after it: what the earlier tokens of a prompt choose shows in the last one's logits
    "deepseek-pool": case(lambda: deepseek(ratios=(0, 1, 1, 1), kv_from=(1,), index_from=(1, 2), cand_from=1, topk=6, engram=()), n=60),
    "ask-deepseek": case(deepseek, ask=True),
})

CASES.update({"apart-" + k: v for k, v in {
    # No two numbers of a file are the same: layers, widths, heads, KV heads, a head's width, experts, experts taken, windows, the
    # vocabulary, the context.  In most models some of them are, and an engine that takes one for the other is right with those
    "qwen3": case(lambda: qwen3(shape=(96, 224, 5, 6, 3, 64)), n=20),
    "llama": case(lambda: llama(shape=(192, 224, 5, 6, 3, 32)), n=20),
    "qwen2": case(lambda: qwen2(shape=(192, 224, 5, 6, 3, 32)), n=20),
    "granite": case(lambda: granite_test.build(rng(), arch=b"granite", vocab=granite_test.with_chatml(G.arch_vocabulary(rng(), "granite", 4099)), dim=192, hidden=224, layers=5,
                                               heads=6, kvh=3, template=granite_test.TPL42, pre=b"granite-docling"), n=20),
    "granite4h": case(lambda: granite4(dim=192, hidden=224, layers=7, heads=6, kvh=3, H=12, N=16), n=20),
    "phi3": case(lambda: phi3_test.build(rng(7), shape=(384, 224, 5, 6, 3, 64), rot=48), n=20),
    "gemma4": case(lambda: gemma(dim=96, hidden=224, heads=6, kvs=3, hds=32, kvg=2, hdg=64, pattern=(1, 1, 0, 1, 1, 0, 1), window=5), n=24),
    "gemma4-ple": case(lambda: gemma(dim=96, hidden=[224, 160, 192, 256, 288, 320, 352, 384], heads=6, hds=32, hdg=64, window=5, **dict(PLE, ple=128)), n=24),
    "gemma4-moe": case(lambda: gemma(dim=96, hidden=224, heads=6, kvs=3, hds=32, kvg=2, hdg=64, pattern=(1, 1, 0, 1, 1, 0, 1), window=5, moe=(12, 4, 160)), n=24),
    "muse": case(lambda: muse(dim=96, hidden=224, layers=7, heads=6, kvh=3, hd=32, window=5), n=24),
    "gpt-oss": case(lambda: gptoss_test.build(rng(7), dim=192, heads=6, kvh=3, hd=64, layers=5, experts=12, used=4, ffn=160, window=7), n=24),
    "inkling": case(lambda: inkling(dim=192, heads=6, kvh=3, hd=64, layers=9, core=(2, 7), passes=4, rank=32, experts=12, used=5, ffn=320, window=21, extent=40, nrel=16), n=24),
    "nemotron": case(lambda: nemotron(dim=96, hidden=224, heads=6, kvh=3, hd=64, N=16), n=20),
    "nemotron-moe": case(lambda: nemotron(moe=True, dim=96, hidden=224, heads=6, kvh=3, hd=64, E=12, K=5, F=160, Fsh=128, P=32), n=20),
    "qwen35": case(lambda: qwen35(shape=(96, 224, 8, 6, 3, 64), interval=4, rot=32, lin_heads=10, key_heads=5), q35=1),
    "qwen35-moe": case(lambda: qwen_moe("qwen36", dim=96, layers=8, heads=6, kv_heads=3, head_dim=64, rot=32, hk=5, hv=10, E=12, used=7, F=512, Fs=256), q35=1),
    "qwen3-next": case(lambda: qwen_moe("qwen3next", nxt=True, shg=F16T, dim=96, layers=8, heads=6, kv_heads=3, head_dim=64, rot=32, hk=5, hv=10, E=12, used=7, F=512, Fs=256), q35=1),
    "qwen3-moe": case(lambda: qwen_moe("qwen3", q3m=True, dim=96, layers=5, heads=6, kv_heads=3, head_dim=64, E=12, used=7, F=512), q35=1),
    "qwen4": case(lambda: qwen4(shape=dict(dim=320, layers=8, heads=6, kv_heads=3, head_dim=96, rot=48, hk=5, hv=10, E=12, used=7, F=512, Fs=256, hc=4, lr=128, ih=2,
                                           top_k=24, per=5, ngram=3)), n=40, q35=1),
    "deepseek": case(lambda: deepseek(dim=192, heads=8, hd=96, rot=32, qr=128, groups=4, orank=64, window=10, experts=14, used=3, ffn=224, ih=2, ihd=160, topk=9, per=5,
                                      ehd=256), n=60)}.items()})

# The same in shapes and types that the GPU engines' kernels take too (head widths, rows of 256 values, experts in eights): what fits them
# leaves some numbers equal, as heads times their width and the model's width in Llama, Qwen2 and Granite
APART4 = dict(dim=512, heads=8, kv_heads=1, head_dim=256, rot=64, hk=5, hv=10, E=24, used=7, per=2, top_k=16, ih=4)
GM4 = dict.fromkeys(("emb", "q", "k", "v", "o", "gate", "up", "down"), Q4K)
CASES.update({"apart-gpu-" + k: v for k, v in {
    "qwen3": case(lambda: qwen3(shape=(512, 1024, 5, 6, 3, 128), mtypes=of(Q4K, emb=Q6K, _l0__attn_v=Q6K, _l0__ffn_down=Q6K)), n=20),
    "llama": case(lambda: gen_fam_gguf.build(rng(), "llama", 6, 3, untied=True, hidden=1024, layers=5), n=20),
    "qwen2": case(lambda: gen_fam_gguf.build(rng(), "qwen2", 6, 3, bias=True, hidden=1024, layers=5), n=20),
    "granite": case(lambda: gen_fam_gguf.build(rng(), "granite", 6, 3, hidden=1024, layers=5), n=20),
    "phi3": case(lambda: gen_fam_gguf.build_phi3(rng(), orig=320, shape=(768, 1024, 5, 6, 3, 128, 96)), n=20),
    "granite4h": case(lambda: granite4(dim=512, hidden=1024, layers=7, attn=(2, 5), heads=8, kvh=4, H=16, N=128, types=dict(
        dict.fromkeys(("in", "q", "k", "v", "o", "gate", "up", "down"), Q4K), out_proj=Q6K, emb=Q6K)), n=20),
    "nemotron": case(lambda: nemotron(dim=192, hidden=512, pattern="MFAMFAF", heads=10, kvh=2, hd=128, H=16, P=80, N=128, G=8, types=dict(
        dict.fromkeys(("emb", "q", "k", "v", "in", "up"), nemotron_test.T_Q5_0), o=Q4K, out_proj=Q4K, down=Q4K, out=Q8)), n=20),
    "nemotron-moe": case(lambda: nemotron(moe=True, dim=384, pattern="MFAFM", heads=16, kvh=1, hd=128, H=8, P=64, N=128, G=8, E=24, K=6, F=192, Fsh=320,
                                          drop=("nemotron_h_moe.expert_gating_func",), types=dict(dict.fromkeys(
                                              ("emb", "out", "in", "out_proj", "q", "k", "v", "o", "up_sh", "down_sh"), Q8), up_exps=G.T_Q4_0, down_exps=G.T_Q4_0)), n=20),
    "gemma4": case(lambda: gemma(dim=768, hidden=1024, heads=8, kvs=4, hds=256, kvg=1, hdg=512, pattern=(1, 1, 0, 1, 1, 0, 1), window=5, softcap=30.0, types=GM4), n=20),
    "gemma4-ple": case(lambda: gemma(dim=768, heads=8, softcap=30.0, hidden=[1024] * 4 + [1280] * 3, window=5, pattern=(1, 0, 1, 0, 1, 1, 0), kvs=2, kvg=2, hds=256,
                                     hdg=512, no_v_global=False, ple=256, shared=3, types=dict(GM4, v=Q6K, down=Q6K, ple_emb=Q4K, ple_gate=Q8, ple_out=Q8)), n=20),
    "gemma4-moe": case(lambda: gemma(dim=768, hidden=320, heads=16, kvs=8, hds=256, kvg=2, hdg=512, pattern=(1, 1, 0, 1, 0), window=9, softcap=30.0, moe=(24, 6, 192),
                                     types=dict({k: t for k, t in GM4.items() if k != "down"}, gu_exps=Q4K)), n=20),
    "muse": case(lambda: muse(dim=768, hidden=1024, layers=7, heads=8, kvh=4, hd=128, window=5, types=dict(GM4, lm=Q4K, agate=Q4K)), n=20),
    "gpt-oss": case(lambda: gptoss_test.build(rng(7), dim=320, heads=8, kvh=2, hd=64, layers=5, experts=24, used=4, ffn=192, window=7), n=20),
    "inkling": case(lambda: inkling(dim=512, heads=24, kvh=8, hd=128, layers=9, core=(2, 6), passes=4, block=2, experts=24, used=5, ffn=320, window=21, extent=40, floor=11), n=20),
    "qwen35": case(lambda: qwen35(shape=(512, 1024, 6, 8, 4, 256), interval=3, rot=64, lin_heads=10, key_heads=5, mtypes=K4), n=20, q35=1),
    "qwen35-moe": case(lambda: qwen_moe("qwen36", (Q4K, Q5K), dim=768, layers=6, heads=8, kv_heads=1, head_dim=256, rot=64, hk=5, hv=10, E=24, used=7, F=256, Fs=512,
                                        interval=3, head=Q6K), n=20, q35=1),
    "qwen3-moe": case(lambda: qwen_moe("qwen3", (Q4K, Q4K), q3m=True, dim=512, layers=5, heads=6, kv_heads=3, head_dim=128, E=24, used=7, F=256, head=Q6K, mtypes=dict(
        {t + ".weight": Q4K for t in ("attn_q", "attn_k", "attn_v", "attn_output", "token_embd")}, **{"blk.0.attn_v.weight": Q6K})), n=20, q35=1),
    "qwen4": case(lambda: qwen4(shape=APART4, table=IQ4NL, **UD4), n=20, q35=1)}.items()})


def neighbours(blob, base, odd, pairs):
    """The file with one matrix of each layer in another type than all others of that layer (near_types.py)"""
    if isinstance(blob, tuple):         # (Qwen4: and its table)
        return neighbours(blob[0], base, odd, pairs), *blob[1:]
    head, tens = S.parse(blob)
    types, missing = near_types.near([n for n, d, t, _ in tens if len(d) > 1 and d[0] % 256 == 0 and t not in (F32T, F16T, BF16T) and ".ple_" not in n], base, odd, pairs)
    missing = {k: n for k, n in missing.items() if "nextn.eh_proj" not in k}        # (the block that guesses ahead: exact mode runs none)
    if missing:
        raise SystemExit("neighbours: too few layers: %s" % missing)
    out = []
    for i, (name, dims, t, data) in enumerate(tens):
        if types.get(name, t) != t:
            t = types[name]
            data = {**G.MAKE, Q6K: G.q6k_tensor}[t](rng((9, i)), int(np.prod(dims[1:])), dims[0])
        out.append([name, dims, t, data])
    return S.emit(head, out)


PAIRS = ("qwen3", "granite", "granite4h", "nemotron")
NEAR = {
    "qwen3": (lambda n: qwen3(shape=(256, 256, n, 2, 1, 128)), 14, 0),
    "qwen35": (lambda n: qwen35(shape=(256, 256, n, 4, 2, 256), rot=64), 40, 1),
    "qwen3-moe": (lambda n: qwen_moe("qwen3", q3m=True, layers=n, E=8, used=2), 14, 1),
    "qwen35-moe": (lambda n: qwen_moe("qwen36", dim=512, head_dim=256, rot=64, layers=n, interval=2, E=8, used=2), 44, 1),
    "qwen4": (lambda n: qwen4(shape=dict(dim=512, head_dim=256, rot=64, per=2, layers=n, interval=3, E=8, used=2)), 78, 1),
    "gemma4": (lambda n: gemma(dim=256, hidden=256, heads=8, pattern=(1, 0) * (n // 2)), 28, 0),
    "gemma4-moe": (lambda n: gemma(dim=256, hidden=256, heads=8, moe=(4, 2, 256), pattern=(1, 0) * (n // 2)), 36, 0),
    "gpt-oss": (lambda n: gptoss_test.build(rng(7), dim=256, layers=n, experts=4, used=2, ffn=256), 14, 0),
    "granite4h": (lambda n: granite4(dim=256, hidden=256, layers=n, attn=tuple(range(1, n, 2))), 28, 0),
    "nemotron": (lambda n: nemotron(dim=256, hidden=256, pattern="MAF" * (n // 3)), 24, 0),
    "nemotron-moe": (lambda n: nemotron(moe=True, dim=256, F=256, Fsh=256, pattern="MAF" * (n // 3)), 24, 0),
    "qwen3-next": (lambda n: qwen_moe("qwen3next", nxt=True, layers=n, interval=2, E=8, used=2), 44, 1),
    "deepseek": (lambda n: deepseek(dim=256, heads=4, hd=128, qr=256, ffn=256), 4, 0),
    "muse": (lambda n: muse(dim=256, hidden=256, layers=n, heads=16, hd=32), 16, 0),
    "inkling": (lambda n: inkling(dim=256, ffn=256, experts=4, used=2, layers=n, core=(2, n - 2), passes=2, q8_from=0), 28, 0),
    "phi3": (lambda n: phi3_test.build(rng(), shape=(256, 256, n, 4, 2, 64)), 8, 0),
    "granite": (lambda n: G.build_arch(rng(), b"granite", shape=(256, 256, n, 2, 1, 128)), 14, 0),
}
CASES.update({"near-%s-%s" % (word, name): case(lambda make=make, n=n, base=base, odd=odd: neighbours(make(n), base, odd, name in PAIRS), n=9, gen=3, q35=q35)
              for name, (make, n, q35) in NEAR.items() for word, base, odd in (("q4k", Q4K, (Q6K, Q5K)), ("q6k", Q6K, (Q4K, Q8)), ("q8", Q8, (Q4K, Q6K)))})

KV = ("f32", "f16", "q8")


def prompt(c):
    return [248044 if i in c["ends"] else 40 + (7 * i + 3 * i * i) % 800 for i in range(c["n"])]


ASK = [40, 61, 94, 139, 196, 265, 346, 439, 544]        # the shared prefix, then POINT's groups and SCORE's
POINTS = [[[50, 51, 52], [53], [54, 55, 56, 57]], [[60]], [[70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81], [82, 83]]]
SCORES = [([90, 91], [[92], [93], [94, 95, 96]]), ([97], [[98, 99], [100]])]


def asked(path, c):
    """By the reference: the frames of the two requests, HIDDEN's then SCORED's, and ASK's 12 greedy tokens."""
    m = ref.Model(path, c["kv"])
    return [struct.pack("<IIII", g, k, len(v), pos) + v.tobytes() for g, k, pos, v in m.point(ASK, POINTS)] + [
        struct.pack("<IIIId", *f) for f in m.score(ASK, SCORES)], [g[0] for g in m.greedy(ASK, 12)]


def ask(cmd, path, want, tokens, flags, points=True):
    """"" or how the engine's frames differ. The tokens are asked for with drafts, every third one wrong
    (aarch64/tests/spec_test.py), so that the engine has to go back. points False: an engine that refuses POINT."""
    tok = worker_test.seg_tokens
    p, got = subprocess.Popen(cmd + ["-m", path, "--worker"] + flags, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL), []

    def send(kind, payload, *kinds):
        """The frames of these kinds up to the request's last one, that one's payload; an ERROR's: (None, payload)."""
        if kind:
            p.stdin.write(worker_test.frame(kind, payload))
            p.stdin.flush()
        out = []
        while True:
            h = p.stdout.read(8)
            if len(h) < 8:
                return None, b"the engine stopped"
            n, _, k, _ = struct.unpack("<IBBH", h)
            b = p.stdout.read(n)
            if k in kinds:
                out.append(b)
            elif k == worker_test.T_ERROR:
                return None, b
            elif k in (worker_test.T_READY, worker_test.T_DONE, spec_test.T_SPECD):
                return out, b

    def draft(flags, ids):
        return send(spec_test.T_SPEC, struct.pack("<IIIfQII", flags, len(tokens), 0, 0.0, 0, 1, 0) + tok(ids), worker_test.T_TOKEN)

    try:
        ready = send(0, b"")[1]
        slots = worker_test.ready_more(ready)[0]
        both = [(worker_test.T_POINT, worker_test.point_payload([tok(ASK)], [[[tok(p)] for p in g] for g in POINTS])),
                              (worker_test.T_SCORE, worker_test.score_payload([tok(ASK)], [([tok(own)], [[tok(x)] for x in cands]) for own, cands in SCORES]))]
        if slots > 1 and points:                # the two side by side, each in either slot
            for order in (both, both[::-1], [both[0], both[0]], [both[1], both[1]]):
                p.stdin.write(b"".join(worker_test.frame(k, b, reserved=i) for i, (k, b) in enumerate(order)))
                p.stdin.flush()
                seen, left = [[], []], 2
                while left:
                    h = p.stdout.read(8)
                    if len(h) < 8:
                        return "the engine stopped"
                    n, _, k, slot = struct.unpack("<IBBH", h)
                    b = p.stdout.read(n)
                    if k == worker_test.T_ERROR:
                        return "two at once: ERROR %r" % b
                    seen[slot] += [b] if k in (worker_test.T_HIDDEN, worker_test.T_SCORED) else []
                    left -= k == worker_test.T_DONE
                for i, (k, _) in enumerate(order):
                    if seen[i] != [w for w in want if (len(w) == 24) == (k == worker_test.T_SCORE)]:
                        return "two at once: the %s in slot %d differ" % ("scores" if k == worker_test.T_SCORE else "vectors", i)
        for kind, payload in both:
            out, end = send(kind, payload, worker_test.T_HIDDEN, worker_test.T_SCORED)
            if out is None and kind == worker_test.T_POINT and not points and b"not supported" in end:
                want = [w for w in want if len(w) == 24]
            elif out is None:
                return "ERROR %r" % end
            got += out or []
        for i, w in enumerate(want):
            if i >= len(got) or got[i] != w:
                what = "%s of group %d, %d" % ("the vector" if len(w) > 24 else "the score", *struct.unpack_from("<II", w))
                return what + (" missing" if i >= len(got) else " differs")
        if len(got) != len(want):
            return "%d frames, not %d" % (len(got), len(want))
        ids, out, end = [], *draft(spec_test.F_RESET | spec_test.F_PROMPT, ASK)
        if out is None:                         # (an engine without these steps for the family)
            return ""
        while True:
            ids += [struct.unpack_from("<I", b)[0] for b in out]
            if struct.unpack_from("<I", end)[0] or not out:
                break
            n = min(5, struct.unpack_from("<I", end, 8)[0]) if len(ids) == 1 else n
            out, end = draft(0, [t if (len(ids) + k) % 3 else (t + 1) % 200 for k, t in enumerate(tokens[len(ids):len(ids) + n])])
            if out is None:
                return "drafts: ERROR %r" % end
        return "" if ids and ids == tokens[:len(ids)] else "drafts: the tokens %r, not %r" % (ids, tokens)
    finally:
        p.stdin.close()
        p.stdout.close()
        p.wait()


def outputs(path, c):
    """The reference's: the logits after every prompt token, and the greedy tokens' log-probabilities."""
    m, steps_z = ref.Model(path, c["kv"]), []
    return m.logits(prompt(c), c["at"]), [g[1:] for g in m.greedy(prompt(c), c["gen"], keep=steps_z)], steps_z


def packed(z, gen):
    return z.tobytes() + b"".join(struct.pack("<d", lp) + b"".join(struct.pack("<Id", *t) for t in top) for lp, top in gen)


def frame(b):
    """A LOGPROBS frame without the tokens' texts."""
    lp, n, _ = struct.unpack_from("<dII", b)
    p, top = 16, []
    for _ in range(n):
        i, size, l = struct.unpack_from("<IId", b, p)
        p += 16 + size
        top.append((i, l))
    return lp, top


def engine(cmd, path, c, z, gen, tmp):
    """"" or how this engine differs from the reference."""
    ids, out = prompt(c), os.path.join(tmp, "z")
    flags = ["--exact", "-c", str(c["ctx"]), "--kv", KV[c["kv"]]] + (["--ple", path + ".ple"] if os.path.exists(path + ".ple") else [])
    if c["kv"] == 0:
        flags = [f for f in flags if f not in ("--kv", "f32")]          # (some families refuse the option)
    for k, want in zip(c["at"] or (), z):   # a long prompt: the logits of some of its beginnings
        r = subprocess.run(cmd + ["-m", path, "--tokens", ",".join(map(str, ids[:k])), "-n", "1", "--dump-logits", out, "-t", "2"] + flags,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if r.returncode:
            return "exit %d: %s" % (r.returncode, r.stderr.decode(errors="replace").strip()[-200:])
        if np.fromfile(out, np.float32).tobytes() != want.tobytes():
            return "the logits after the first %d tokens" % k
    r = subprocess.run(cmd + ["-m", path, "--tokens", ",".join(map(str, ids if not c["at"] else ids[:1])), "-n", "0", "--dump-all-logits", out, "-t", "3"] + flags,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if r.returncode:
        return "exit %d: %s" % (r.returncode, r.stderr.decode(errors="replace").strip()[-200:])
    got = np.fromfile(out, np.float32) if not c["at"] else z
    if got.size != z.size:
        return "%d logits, not %d" % (got.size, z.size)
    got = got.reshape(z.shape)
    bad = [i for i in range(len(z)) if got[i].tobytes() != z[i].tobytes()]
    if bad:
        j = int(np.flatnonzero(got[bad[0]].view(np.uint32) != z[bad[0]].view(np.uint32))[0])
        return "the logits after prompt token %d of %d (%d positions differ): id %d has %r, the reference %r" % (
            bad[0], len(ids), len(bad), j, float(got[bad[0], j]), float(z[bad[0], j]))
    for more in (["-t", "8"], ["-t", "1", "--no-batch"]):   # (the same bytes with any number of threads)
        got = steps(cmd, path, ids, c["gen"], flags + more)
        if isinstance(got, str):
            return " ".join(more + [got])
        got = [frame(b) for b in got]
        if len(got) < 2 or got != gen[:len(got)]:
            return " ".join(more + ["log-probabilities of generated token %d" % next((i for i, (a, b) in enumerate(zip(got, gen)) if a != b), len(got))])
    return ""


ASKED = None            # main's arguments, the engines and the recorded sums, for the processes that run the cases
REFUSED = ("does not list the type", "no kernels for the type", "not supported", "does not serve architecture", "needs head dim", "PLE: needs",
           "exact mode: ", "mixture of experts: ")


def says(label):
    """what the Mac's engine says there: its sentence, out of gpu/metal/prog.s"""
    with open(os.path.join(HERE, "../../gpu/metal/prog.s")) as f:
        return re.search(r'^%s: +\.asciz "([^"]*)"$' % label, f.read(), re.M).group(1)


# These would hide a fault anywhere else: each for its case alone.  Eight widths of the feed-forward rows, the program has two; heads of 768, no kernel has them
REFUSED_ALONE = {"apart-gemma4-ple": ("s_shape", "blk.0.ffn_gate.weight"), "qwen35-768": ("s_check", "")}


def metal(cmd, path, c, z, steps_z, tmp, name):
    """("" or how tie-metal differs from the reference, its reason not to load the file or "")."""
    refused = REFUSED + tuple(says(label) + more for label, more in [REFUSED_ALONE[name]]) if name in REFUSED_ALONE else REFUSED
    ids, out = prompt(c), os.path.join(tmp, "z")
    if c["kv"]:
        return "", "exact mode's cache is f32 there"
    ple = ["--ple", path + ".ple"] if os.path.exists(path + ".ple") else []
    if c["ask"]:                                # (steps_z: the greedy tokens)
        r = subprocess.run(cmd + ["-m", path, "-c", str(c["ctx"]), "--ids", "40", "-n", "1"] + ple, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        err = r.stderr.decode(errors="replace").strip().split("\n")[-1]
        if r.returncode and any(w in err for w in refused):
            return "", err.replace("tie-metal: ", "")
        return ask(cmd, path, z, steps_z, ["-c", str(c["ctx"])] + ple, points=False), ""
    n = len(ids)
    runs = list(zip(c["at"], [1] * len(z), z)) if c["at"] else [(k, 1, z[k - 1]) for k in range(1, n + 1) if n <= 40 or k in (1, 2, 7, 8, 9, 63, 64, 65, 511, 512, 513, 514, n)]
    for k, g, want in runs + [(n, i + 1, s) for i, s in enumerate(steps_z)]:
        r = subprocess.run(cmd + ["-m", path, "-c", str(c["ctx"]), "--ids", ",".join(map(str, ids[:k])), "-n", str(g), "--dump-logits", out] + ple,
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        err = r.stderr.decode(errors="replace").strip().split("\n")[-1]
        if r.returncode:
            why = [w for w in refused if w in err]
            return ("", err.replace("tie-metal: ", "")) if why else ("exit %d: %s" % (r.returncode, err[-200:]), "")
        if len(r.stdout.split()) < g:           # it stopped at an end of turn
            break
        got = np.fromfile(out, np.float32)
        if got.tobytes() != want[:len(got)].tobytes() or not len(got):
            bad = np.flatnonzero(got.view(np.uint32) != want[:len(got)].view(np.uint32))
            return "%d tokens, generated token %d: %d of %d logits, id %d has %r, the reference %r" % (
                k, g - 1, len(bad), len(got), bad[0], float(got[bad[0]]), float(want[bad[0]])), ""
    return "", ""


def one(name):
    """A case: (its line, whether it's wrong, the sums that golden.sha256 doesn't have)."""
    a, bins, bins35, lines = ASKED
    c, new = CASES[name], []
    with tempfile.TemporaryDirectory(prefix="exact-models-") as tmp:
        path, blob, ple = os.path.join(tmp, "m.gguf"), c["build"](), b""
        if isinstance(blob, tuple):
            blob, ple = blob
        if a.save:
            with open(os.path.join(a.save, name + ".ids"), "w") as f:
                f.write(",".join(map(str, prompt(c))))
            path = os.path.join(a.save, name + ".gguf")
        if os.path.exists(path + ".ple"):
            os.remove(path + ".ple")
        for p, b in ((path, blob), (path + ".ple", ple)):
            if b:
                with open(p, "wb") as f:
                    f.write(b)
        if a.save:
            return "", 0, []
        z, gen, steps_z = (*asked(path, c), ()) if c["ask"] else outputs(path, c)
        bad, skip = [], ""
        for ext, data in ((".gguf", blob + ple), (".out", b"".join(z) + struct.pack("<%dI" % len(gen), *gen) if c["ask"] else packed(z, gen))):
            key, h = "model/" + name + ext, hashlib.sha256(data).hexdigest()
            if key not in lines:
                new.append((key, h))
            elif lines[key] != h:
                bad.append("the %s not the recorded bytes" % ("generated file has (another numpy, or generator?)" if ext == ".gguf" else "reference's output has"))
        for b, cmd in bins35 if c["q35"] else bins:
            ple = ["--ple", path + ".ple"] if ple else []
            d = "" if c["ask"] else engine(cmd, path, c, z, gen, tmp)
            for more in (["-t", "2"], ["-t", "1", "--no-batch"], ["-t", "3", "--slots", "2"]) if c["ask"] else ():
                got = "" if d else ask(cmd, path, z, gen, ["--exact", "-c", str(c["ctx"])] + ple + more)
                d = d or (got and " ".join(more + [got]))
            if d:
                bad.append("%s: %s" % (b, d))
        if a.metal:
            d, skip = metal(shlex.split(a.metal), path, c, z, gen if c["ask"] else steps_z, tmp, name)
            bad += ["metal: " + d] if d else []
        return "%s %-18s %4d + %d tokens%s" % ("FAIL" if bad else "skip" if skip else "ok  ", name, len(ASK) if c["ask"] else c["n"], c["gen"],
                                              ": " + ("; ".join(bad) or skip) if bad or skip else ""), bool(bad), new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--cc", default="cc")
    ap.add_argument("--bin", action="append", default=[])
    ap.add_argument("--bin35", action="append", default=[])
    ap.add_argument("--metal", metavar="CMD")
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=min(12, (os.cpu_count() or 1) // 2 or 1), help="cases side by side")
    ap.add_argument("--save", metavar="DIR", help="only write the cases' files: CASE.gguf (Qwen4: CASE.gguf.ple too), CASE.ids")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    ref.load(build_dir=a.lib_dir, cc=a.cc)
    split = lambda bins: [(b.split("=", 1)[0], shlex.split(b.split("=", 1)[1])) for b in bins]
    bins, bins35 = split(a.bin), split(a.bin35) or split(a.bin)
    lines = golden_sum.read(os.path.join(HERE, "golden.sha256"))
    fails, new = 0, []
    global ASKED
    ASKED = a, bins, bins35, lines
    names = [name for name in CASES if not a.only or any(fnmatch.fnmatchcase(name, x) for x in a.only.split(","))]
    pool = multiprocessing.get_context("fork").Pool(a.jobs) if a.jobs > 1 and not a.metal else None     # (a Mac's GPU has one user)
    for line, bad, more in (pool.imap if pool else map)(one, names):
        fails += bad
        new += more
        if line:
            print(line, flush=True)
    if a.save:
        return 0
    if new and a.write:
        with open(os.path.join(HERE, "golden.sha256"), "a") as f:
            f.writelines("%s  %s\n" % (h, k) for k, h in new)
        print("added %d lines to golden.sha256; tests/exact/versions needs a line of it" % len(new))
    elif new:
        print("not in golden.sha256: " + ", ".join(k for k, _ in new))
        fails += 1
    gone = [k for k in lines if k.startswith("model/") and k[6:].rsplit(".", 1)[0] not in CASES]
    if gone:
        print("in golden.sha256 without a case: " + ", ".join(gone))
        fails += 1
    print("exact models: %s" % ("%d failed" % fails if fails else "the contract's bytes"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
