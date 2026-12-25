#!/usr/bin/env python3
"""test_act_bounds.py TIEOPS SHORT -- a prompt chunk's matrix products write inside
their activation's buffer.  TIEOPS: tieops linked against the tracing NVRM
(link.sh ops OUT, without TRACE_DATA); no GPU.

Two small files whose attention rows are wider than their DeltaNet rows, as
Qwen3.5-27B's are (2 x 24 x 256 of q | gate, (2 x 16 + 48) x 128 of q | k |
v): qwen35 and qwen35moe, matrices Q4_K. A chunk of 300 ids is traced and
every prefill GEMM's output, (rows - 1) ldy + M floats, must end inside the
allocation its address is in.  SHORT: the same with TRACE_SHORT=1, a tracing
NVRM that takes each buffer for half as long: it has to stop the program, as it
does when the GPU would fetch code past a buffer's end."""
import bisect
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
T = os.path.join(ROOT, "aarch64", "tests")
sys.path.insert(0, T)
import gen_gguf as G  # noqa: E402
import gen_moe_gguf as M  # noqa: E402

ROWS = 300


def files(d):
    q4 = {n + ".weight": G.T_Q4_K for n in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_qkv", "attn_gate",
                                            "ssm_out", "ffn_gate", "ffn_up", "ffn_down", "ffn_gate_exps",
                                            "ffn_up_exps", "ffn_down_exps")}
    v = G.vocabulary(np.random.default_rng(5), q35=True)
    tpl = open(os.path.join(T, "qwen35_chat_template.jinja"), "rb").read()
    b = G.build35(np.random.default_rng(1), tpl, interval=2, shape=(256, 256, 2, 4, 1, 256), lin_heads=2, rot=64, vocab=v,
                  mtypes=dict(q4, **{"token_embd.weight": G.T_Q6_K}))
    open(d + "/qwen35.gguf", "wb").write(b)
    tpl = open(os.path.join(T, "qwen36_chat_template.jinja"), "rb").read()
    b = M.build(np.random.default_rng(2), tpl, dim=512, layers=2, heads=4, kv_heads=1, head_dim=256, rot=64, hk=1, hv=2,
                E=8, used=2, F=256, Fs=256, interval=2, ab=G.T_Q8_0, head=G.T_Q6_K, vocab=v, mtypes=q4)
    open(d + "/qwen35moe.gguf", "wb").write(b)
    return ["qwen35", "qwen35moe"]


def check(syms, trace):
    """(GEMMs seen, those past their buffer) of one trace"""
    b = open(trace, "rb").read()
    addr = [a for a, _ in syms]
    byname = {n: a for a, n in syms}
    allocs, seen, bad, p = [], 0, [], 0
    images = [("q35_sass_begin", "q35_sass_end")]

    def alloc(va):
        i = bisect.bisect_right(allocs, (va, 1 << 62)) - 1
        return allocs[i] if i >= 0 and va < allocs[i][0] + allocs[i][1] else None

    while p < len(b):
        t = chr(b[p])
        if t in "ADSWH":
            x, y, _ = struct.unpack_from("<QQQ", b, p + 8)
            p += 32
            if t == "A":
                bisect.insort(allocs, (x, y))
            elif t == "S":
                p += 4 * x
            continue
        q = struct.unpack_from("<64I", b, p + 16)
        cb = b[p + 272:p + 1040]
        p += 1040
        pa = q[48] | (q[49] & 0x1ffff) << 32
        al = alloc(pa)
        for st, en in images:           # the image the program is in: the one of that size
            size = byname[en] - byname[st]
            if al is None or not size <= al[1] < size + 0x100000:
                continue
            i = bisect.bisect_right(addr, byname[st] + pa - al[0]) - 1
            name = syms[i][1]
            if "gemm_kq" not in name:
                continue
            seen += 1
            y, ldy, tiles = struct.unpack_from("<Q", cb, 0x160)[0], struct.unpack_from("<I", cb, 0x188)[0], \
                struct.unpack_from("<I", cb, 0x1a4)[0]
            out = alloc(y)
            end = y + 4 * ((ROWS - 1) * ldy + 64 * tiles)
            if out is None or end > out[0] + out[1]:
                bad.append("%s: %d rows of %d floats at %#x end %d bytes past their buffer"
                           % (name, ROWS, ldy, y, end - (out[0] + out[1]) if out else -1))
    return seen, bad


def main():
    tie, short = (os.path.abspath(x) for x in sys.argv[1:3])
    syms = sorted((int(f[0], 16), f[2]) for f in (x.split() for x in subprocess.run(
        ["nm", tie], capture_output=True, text=True, check=True).stdout.split("\n")) if len(f) == 3)
    ok = True
    with tempfile.TemporaryDirectory() as d:
        open(d + "/ids", "w").write(",".join(str(300 + i) for i in range(ROWS)))
        for f in files(d):
            r = subprocess.run([tie, f + ".gguf", "ids", "ids", "1"], cwd=d, capture_output=True, text=True,
                               env=dict(os.environ, TIE_MAX_SEQ="512"))
            if r.returncode:
                print("FAIL %s: tieops: %s" % (f, r.stderr[-200:]))
                ok = False
                continue
            seen, bad = check(syms, d + "/trace.bin")
            for line in bad:
                print("FAIL %s: %s" % (f, line))
            ok &= seen > 0 and not bad
            print("%s %s: %d prompt GEMMs inside their buffers" % ("PASS" if seen and not bad else "FAIL", f, seen - len(bad)))
            r = subprocess.run([short, f + ".gguf", "ids", "ids", "1"], cwd=d, capture_output=True, text=True,
                               env=dict(os.environ, TIE_MAX_SEQ="512"))
            told = r.returncode == 99 and "fetch code outside" in r.stderr
            print("%s %s: the tracing NVRM stops a launch whose code ends past its buffer%s" % (
                "PASS" if told else "FAIL", f, "" if told else ": status %d, %s" % (r.returncode, r.stderr[-200:])))
            ok &= told
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
