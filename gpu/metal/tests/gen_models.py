#!/usr/bin/env python3
"""gen_models.py OUT [NAME ...] -- small files with random weights of the families
that tie-metal runs in exact mode, for tests of whole requests; all without a NAME:
  synth-qwen3      Q4_K_M types, a context of 8,192 tokens
  synth-q35-g4     Qwen3.5, synth-q35moe-g4 its mixture of experts: files of
                   tests/exact/gpu/gen_fam_gguf.py
  synth-ll-g4, synth-q2-g4, synth-phi3-g4, synth-q3moe-f4   (named only) from there: Llama, Qwen2.5, Phi-4-mini, Qwen3's experts
  synth-qwen4      Qwen4, and its second file, the PLE table, synth-qwen4.gguf.ple:
                   the case qwen4-256 of tests/exact/models_test.py
  synth-gptoss     gpt-oss, the case gpt-oss-wide there
numpy; fixed seeds."""
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "aarch64", "tests"), os.path.join(ROOT, "tests", "exact")]
import gen_gguf as g  # noqa: E402


def write(name, blob):
    with open(os.path.join(sys.argv[1], name), "wb") as f:
        f.write(blob)
    print("%s: %d bytes" % (name, len(blob)))


def qwen3():
    with open(os.path.join(g.HERE, "qwen3_chat_template.jinja"), "rb") as f:
        template = f.read()
    # (the last entry that fits a tensor counts)
    types = {k + ".weight": g.T_Q4_K for k in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")}
    types.update({"token_embd.weight": g.T_Q6_K, "blk.0.attn_v.weight": g.T_Q6_K, "blk.0.ffn_down.weight": g.T_Q6_K})
    return g.build(np.random.default_rng(41), template, drop_key="qwen3.context_length", extra_keys=(("qwen3.context_length", g.U32, 8192),),
                   shape=(256, 512, 2, 2, 1, 128), mtypes=types)[0]


NAMES = sys.argv[2:] or ["synth-qwen3", "synth-q35-g4", "synth-q35moe-g4", "synth-qwen4", "synth-gptoss"]
os.makedirs(sys.argv[1], exist_ok=True)
for name in NAMES:
    if name == "synth-qwen3":
        write(name + ".gguf", qwen3())
    elif name == "synth-qwen4":
        import models_test
        blob, ple = models_test.CASES["qwen4-256"]["build"]()
        write(name + ".gguf", blob)
        write(name + ".gguf.ple", ple)
    elif name == "synth-gptoss":
        import models_test
        write(name + ".gguf", models_test.CASES["gpt-oss-wide"]["build"]())
    elif name in ("synth-q35-g4", "synth-q35moe-g4", "synth-ll-g4", "synth-q2-g4", "synth-phi3-g4", "synth-q3moe-f4") or name.startswith(("synth-gm-", "synth-mu-", "synth-gr-")):
        subprocess.run([sys.executable, os.path.join(ROOT, "tests", "exact", "gpu", "gen_fam_gguf.py"), "--out", sys.argv[1], "--only", name + ".gguf"], check=True)
    else:
        sys.exit("no model " + name)
