#!/usr/bin/env python3
"""same_test.py [--x86 BIN --x86-35 BIN] [--a64 BIN] [--gpu TIE_GPU] [--trace TIEOPS] [--nv] [--metal TIE_METAL] [--guard RUN] [--llama FILE] -- a file is one model, whoever reads it.

A name that is nearly one that a reader looks for, and a tensor that is there twice, must not give one engine other weights
than another one, and one that is no model has to be called what it is, in the same words by all of them (gen_gguf.py's NOT_MODELS:
an adapter, an mmproj, an importance matrix, a control vector, a draft, one part of several, an architecture that no engine
runs): a key that is like general.alignment but for its last letter changes nothing, and Qwen4's table is there once,
in the second file. Each engine has to run the files as they are, too. --llama: one that all of them take (make readers-files).
"""
import argparse
import os
import struct
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exact"), os.path.join(HERE, "..", "gate"), os.path.join(HERE, "..", "..", "aarch64", "tests")]
import gen_gguf as G    # noqa: E402
import gen_qwen4_gguf as Q  # noqa: E402
import models_test as M     # noqa: E402
import refusal  # noqa: E402
import run as R     # noqa: E402
import widths_test  # noqa: E402

TABLE = "per_layer_token_embd.weight"
UD = dict(shape=dict(dim=512, heads=8, kv_heads=1, head_dim=256, rot=64, per=2, top_k=64), types={
    k + ".weight": t for k, t in dict(ffn_gate_exps=M.IQ4XS, ffn_up_exps=M.IQ4XS, ffn_down_exps=M.Q4K, attn_qkv_gate=M.Q5K, hc_attn_up=M.Q6K,
                                      hc_ffn_up=M.Q6K, ple_key=M.BF16T, ple_value=M.BF16T, token_embd=M.Q5K, output=M.Q6K).items()})


def more_keys(blob, *keys):
    """the file with more keys in front of its own, its tensors' data where they were from the start of the data on"""
    nt, nk = struct.unpack_from("<QQ", blob, 8)
    at = data_at(blob)
    head = blob[:16] + struct.pack("<Q", nk + len(keys)) + b"".join(keys) + blob[24:at[0]]
    return head + b"\0" * (-len(head) % 32) + blob[at[1]:]


def data_at(b):
    """(where the tensors' list ends, where their data begins)"""
    _, tens = widths_test.parse(b)
    return widths_test.LIST_END, next(iter(tens.values()))[2]


def qwen4(twice_in_table=False, in_model=False):
    """the model's file and its table's"""
    was = Q.gguf

    def gguf(blob, nkeys, tens, rng, fill):
        if in_model and len(tens) > 2:
            tens = tens + [(TABLE, Q.T_IQ4_NL, [32, 64])]
            inner = fill
            fill = lambda name, t, dims: Q.iq4nl_tensor(np.random.default_rng(1), 64, 32) if name == TABLE else inner(name, t, dims)   # noqa: E731
        if twice_in_table and len(tens) == 1:
            tens = tens * 2
        return was(blob, nkeys, tens, rng, fill)
    Q.gguf = gguf
    try:
        blob, rows, width = Q.build(M.rng(13), M.template("qwen4"), G.vocabulary(M.rng(11), q35=True), **UD["shape"], mtypes=UD["types"])
        second = Q.build_ple(M.rng(20), rows, width, Q.T_IQ4_NL)
    finally:
        Q.gguf = was
    return blob, second


def main():
    ap = argparse.ArgumentParser()
    for o in "--x86", "--x86-35", "--a64", "--gpu", "--trace", "--metal", "--guard":
        ap.add_argument(o, type=os.path.abspath)
    ap.add_argument("--nv", action="store_true", help="the ARM64 engine for NVIDIA's driver, whose reader is tie-metal's too")
    ap.add_argument("--llama", default="build/hostile-gpu/synth-ll-g4.gguf")
    a = ap.parse_args()
    engines = [R.Cpu("x86", [a.x86, a.x86_35], a.guard)] if a.x86 else []
    engines += [R.Cpu("a64", [a.a64], a.guard)] if a.a64 else []
    engines += [R.Gpu(a.gpu, a.guard)] if a.gpu else []
    engines += [R.Trace(a.trace, a.guard)] if a.trace else []
    engines += [R.Metal(a.metal)] if a.metal else []
    if a.nv:                                # (its test has a module of the reference's name)
        ref = sys.modules.pop("model")
        sys.path.insert(0, os.path.join(HERE, "..", "..", "gpu", "arm64", "tests"))
        engines.append(R.Nv(tempfile.mkdtemp(prefix="same-nv-")))
        sys.modules["model"] = ref
    llama = b""
    if any(e.serves("llama") for e in engines):
        with open(a.llama, "rb") as f:
            llama = f.read()
    near = [G.kv(k, G.U32, 1 << 23) for k in ("general.alignmenx", "general.alignmenT")]
    good, table = qwen4()
    cases = [("llama as it is", "llama", llama, None, True), ("keys that are nearly general.alignment", "llama", more_keys(llama, *near), None, True)] if llama else []
    cases += [("qwen4 as it is", "qwen4exp", good, table, True), ("the table twice in the second file", "qwen4exp", good, qwen4(twice_in_table=True)[1], False),
             ("a table in the first file, too", "qwen4exp", qwen4(in_model=True)[0], table, False),
             ("a table's keys that are nearly general.alignment", "qwen4exp", good, more_keys(table, *near), True)]
    wrong, answers = 0, {}
    with tempfile.TemporaryDirectory() as tmp:
        R.HAVE["tmp"] = tmp
        for what, arch, blob, ple, runs in cases:
            path = os.path.join(tmp, "m.gguf")
            for p, b in (path, blob), (path + ".ple", ple):
                if b is not None:
                    with open(p, "wb") as f:
                        f.write(b)
            for e in engines:
                if not e.serves(arch):
                    continue
                how, said, answer, _ = e.ask(arch, path, path + ".ple" if ple else None, os.path.join(tmp, "p"))
                same = answers.setdefault((e.name, arch), answer) == answer if runs else True
                ok = (how == "runs" and same) if runs else how is None
                wrong += not ok
                print("%s  %s, %s: %s %s" % ("ok  " if ok else "FAIL", e.name, what, how or "refused:", said if same else "with other weights"))
        qwen3 = M.template("qwen3")
        for name, (how, line) in G.NOT_MODELS.items():
            path = os.path.join(tmp, name + ".gguf")
            with open(path, "wb") as f:
                f.write(G.build(M.rng(5), qwen3, **how)[0])
            for e in engines:
                if e.name == "trace":           # (a program for tests: it has no front end to ask)
                    continue
                runs, said, _, _ = e.ask("qwen3", path, None, os.path.join(tmp, "p"))
                ok = runs is None and refusal.words(line) in said
                wrong += not ok
                print("%s  %s, %s is called what it is: %s %s" % ("ok  " if ok else "FAIL", e.name, name, runs or "refused:", said))
        for key in b"ple.ngram_size", b"attention.indexer.top_k":   # the CPU engines say which key a Qwen4 file lacks
            path = os.path.join(tmp, "m.gguf")
            with open(path, "wb") as f:
                f.write(good.replace(b"qwen4exp." + key, b"qwen4exp." + key[:-1] + b"_"))
            with open(path + ".ple", "wb") as f:
                f.write(table)
            for e in engines:
                if e.name not in ("x86", "a64"):
                    continue
                runs, said, _, _ = e.ask("qwen4exp", path, path + ".ple", os.path.join(tmp, "p"))
                ok = runs is None and "qwen4exp." + key.decode() + " is missing" in said
                wrong += not ok
                print("%s  %s, a Qwen4 file without %s: %s %s" % ("ok  " if ok else "FAIL", e.name, key.decode(), runs or "refused:", said))
    print("same_test: %d wrong" % wrong)
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
