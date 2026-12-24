#!/usr/bin/env python3
"""gen_models.py OUT -- small files with random weights of three families that
tie-metal runs in exact mode, for tests of whole requests: synth-qwen3.gguf
(Q4_K_M types, a context of 8,192 tokens), synth-q35-g4.gguf (Qwen3.5) and
synth-q35moe-g4.gguf (its mixture of experts), the last two
tests/exact/gpu/gen_fam_gguf.py's. numpy; fixed seeds."""
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "aarch64", "tests"))
import gen_gguf as g  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
with open(os.path.join(g.HERE, "qwen3_chat_template.jinja"), "rb") as f:
    template = f.read()
q4 = {k + ".weight": g.T_Q4_K for k in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")}
types = dict(q4, **{"token_embd.weight": g.T_Q6_K, "blk.0.attn_v.weight": g.T_Q6_K, "blk.0.ffn_down.weight": g.T_Q6_K})
blob, _ = g.build(np.random.default_rng(41), template, drop_key="qwen3.context_length", extra_keys=(("qwen3.context_length", g.U32, 8192),),
                  shape=(256, 512, 2, 2, 1, 128), mtypes=dict(reversed(list(types.items()))))
with open(os.path.join(out, "synth-qwen3.gguf"), "wb") as f:
    f.write(blob)
print("synth-qwen3.gguf: %d bytes" % len(blob))
for name in ("synth-q35-g4.gguf", "synth-q35moe-g4.gguf"):
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "exact", "gpu", "gen_fam_gguf.py"), "--out", out, "--only", name], check=True)
