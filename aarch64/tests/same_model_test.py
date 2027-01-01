#!/usr/bin/env python3
"""same_model_test.py --bin ENGINE [--bin35 ENGINE] [--run PREFIX]: one model in files of two forms gives the same logits, bit for bit.
Generated files, exact mode. One line is a case:
  - Inkling 2's small matrices (the loop's, the sinks, the routers) in types that people make them in, and the same numbers in F32
  - Qwen3.5 with attn_qkv and attn_gate, ssm_beta and ssm_alpha each in one tensor (attn_qkv_gate, ssm_beta_alpha), and apart
  - Qwen4 the same, and its mixers' down and inject (Qwen3.8-Flash-Next's files have all of them apart)
--bin35: x86-64's other build, for Qwen3.5 and Qwen4."""
import argparse
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "scripts")]
import gen_gguf as G  # noqa: E402
import gen_qwen4_gguf as Q4  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402
import inkling_test as I  # noqa: E402

SMALL = re.compile(r"blk\.\d+\.(loop_.*|attn_sink_proj|attn_[kv]_conv_proj|ffn_gate_inp)\.weight$")


def read(blob):
    """(the header up to the first tensor's record, [(name, dimensions, type, bytes)])"""
    with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
        f.write(blob)
        f.flush()
        g = ga.GGUF(f.name)
        body = bytes(g.m)
    first = next(iter(g.tensors)).encode()
    tens = []
    for name, (dims, t, off) in g.tensors.items():
        size, n = ga.BLOCK[t]
        tens.append((name, dims, t, body[g.data + off:g.data + off + int(np.prod(dims)) // n * size]))
    return body[:body.index(struct.pack("<Q", len(first)) + first, 24)], tens


def write(head, tens):
    infos, data = b"", b""
    for name, dims, t, raw in tens:
        data += b"\0" * (-len(data) % 32)
        infos += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I%dQIQ" % len(dims), len(dims), *dims, t, len(data))
        data += raw
    h = head[:8] + struct.pack("<Q", len(tens)) + head[16:] + infos
    return h + b"\0" * (-len(h) % 32) + data


def retyped(blob, t):
    """the small matrices in type t, and the same numbers in F32"""
    head, tens = read(blob)
    out = [], []
    for name, dims, old, raw in tens:
        if not SMALL.match(name):
            for o in out:
                o.append((name, dims, old, raw))
            continue
        rows = int(np.prod(dims[1:]))
        raw = G.MAKE[t](np.random.default_rng(len(name) + int(name.split(".")[1])), rows, dims[0])
        blk = np.frombuffer(raw, np.uint8).reshape(rows, -1)
        w = ga.dequant(ga.ROWS[t](blk.reshape(rows, -1, ga.BLOCK[t][0])), 0, dims[0]) if t in ga.ROWS else ga.float_rows(blk, t)
        out[0].append((name, dims, t, raw))
        out[1].append((name, dims, ga.T_F32, np.asarray(w, "<f4").tobytes()))
    return [write(head, o) for o in out]


def fused(blob):
    """each pair one below the other in one tensor, and apart"""
    head, tens = read(blob)
    by, out = {t[0]: t for t in tens}, []
    for x in tens:
        name = x[0]
        for upper, lower, joined in (("attn_qkv.", "attn_gate.", "attn_qkv_gate."), ("ssm_beta.", "ssm_alpha.", "ssm_beta_alpha.")):
            if upper in name and name.replace(upper, lower) in by:
                y = by[name.replace(upper, lower)]
                assert x[2] == y[2] and x[1][0] == y[1][0]
                x = (name.replace(upper, joined), [x[1][0], x[1][1] + y[1][1]], x[2], x[3] + y[3])
            elif lower in name and name.replace(lower, upper) in by:
                x = None
                break
        if x:
            out.append(x)
    assert len(out) < len(tens)
    return write(head, out), blob


def parted(blob):
    """a Qwen4 file as it is, and each joined tensor as two"""
    head, tens = read(blob)
    by, out = {t[0]: t for t in tens}, []
    for name, dims, t, raw in tens:
        b = ".".join(name.split(".")[:2]) + "."
        for joined, upper, lower, rows in (("attn_qkv_gate.", "attn_qkv.", "attn_gate.", lambda: by[b + "ssm_out.weight"][1][0]),
                                           ("ssm_beta_alpha.", "ssm_beta.", "ssm_alpha.", lambda: dims[1] // 2), ("down_inject.", "down.", "inject.", lambda: 4)):
            if joined in name:
                n = rows()
                cut = len(raw) // dims[1] * (dims[1] - n)
                out += [(name.replace(joined, upper), [dims[0], dims[1] - n], t, raw[:cut]), (name.replace(joined, lower), [dims[0], n], t, raw[cut:])]
                break
        else:
            out.append((name, dims, t, raw))
    assert len(out) > len(tens) + 8
    return blob, write(head, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35")
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    rng = np.random.default_rng
    ink = I.build(rng(4), rank=32)
    cases = [("Inkling 2's small matrices in %s" % ga.TYPE_NAMES[t], a.bin, retyped(ink, t)) for t in (ga.T_BF16, ga.T_F16, ga.T_Q8_0, ga.T_Q4_1)]
    q35 = a.bin35 or a.bin
    with open(os.path.join(HERE, "qwen38_chat_template.jinja"), "rb") as f:
        tpl = f.read()
    proj = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
    big = dict(shape=(256, 512, 4, 24, 4, 256), interval=4, lin_heads=48, key_heads=16, rot=64)         # Qwen3.8-27B's head counts
    for what, kw in (("Q8_0", dict(ab=G.T_Q8_0)), ("BF16", dict(ab=G.T_BF16, mtypes=dict.fromkeys(proj, G.T_BF16))),
                     ("Q4_K", dict(big, ab=G.T_Q8_0, mtypes=dict.fromkeys(proj, G.T_Q4_K))), ("Q5_K, with a layer for drafts", dict(big, ab=G.T_Q8_0, mtp=1, mtypes=dict.fromkeys(proj, G.T_Q5_K)))):
        cases.append(("Qwen3.5's joined tensors in %s" % what, q35, fused(G.build35(rng(5), tpl, **kw))))
    with open(os.path.join(HERE, "qwen4_chat_template.jinja"), "rb") as f:
        tpl = f.read()
    for t in (Q4.T_Q8_0, Q4.T_Q4_K, Q4.T_Q6_K):
        kw = dict.fromkeys((x + ".weight" for x in ("attn_qkv_gate", "hc_attn_down_inject", "hc_ffn_down_inject", "ssm_beta_alpha")), t)
        blob, rows, width = Q4.build(rng(13), tpl, G.vocabulary(rng(11), q35=True), mtypes=kw)
        cases.append(("Qwen4's joined tensors in %s" % ga.TYPE_NAMES[t], q35, parted(Q4.joined(blob, Q4.build_ple(rng(20), rows, width, Q4.T_IQ4_NL)))))
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        for what, engine, blobs in cases:
            said = []
            for i, b in enumerate(blobs):
                p, q = "%s/%d.gguf" % (d, i), "%s/%d.bin" % (d, i)
                with open(p, "wb") as f:
                    f.write(b)
                r = subprocess.run(shlex.split(a.run) + [engine, "-m", p, "--tokens", "5,9,70,33,12,48,101,7", "-n", "1", "-t", "3", "-c", "64", "--dump-logits", q], capture_output=True, timeout=300)
                said.append(open(q, "rb").read() if r.returncode == 0 and os.path.exists(q) else r.stderr[-200:])
                if os.path.exists(q):
                    os.remove(q)
            ok = said[0] == said[1] and len(said[0]) > 1000
            bad += not ok
            print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else ": %d and %d bytes; %r" % (len(said[0]), len(said[1]), said[0][:200])))
    print("same_model_test: %d failure(s)" % bad)
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
