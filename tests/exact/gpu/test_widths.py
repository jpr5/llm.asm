#!/usr/bin/env python3
"""test_widths.py TIEOPS [--exact] [CASE ...] -- files whose widths stand to each other as no released model's do, on the op runtime without
a GPU: what a launch reads and writes lies inside what was allocated for it, or the file is refused.

TIEOPS is tieops linked against the tracing NVRM with TRACE_DATA=1 TRACE_GUARD=1 (scripts/gpu/trace/link.sh ops); its launches run on
the SASS emulator with --bounds (scripts/gpu/xemu/replay.py).  A prompt of 20 tokens and one after it, in fast mode; --exact: in exact mode.

  a model wider than its attention and its DeltaNet heads (Qwen3.5, its mixture, Qwen3's mixture)
  a Qwen4 whose shared expert, or the low rank of whose hyper-connections, is wider than its streams: a prompt of so many tokens
  that a chunk's int8 rows would not fit, of each launch the first and the last CTA (--last)
  a mixture whose router's numbers are finite and whose logits are not: the experts are ones that it has, and no answer is made of
  what another request left in the experts' scratch
  a cap of 0 on the logits is none, and a clip of 0, which a file can't mean, is refused: numbers with a fraction are compared
  Qwen4's n-gram rows of another width than the model, or that begin before the table: refused
  a weight of the model in the file of Qwen4's table: refused, as the model is without it; one that nothing asks for is left alone

Needs python3 with numpy. Exit status 1 when a case fails."""
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "ref"), os.path.join(ROOT, "aarch64", "tests")]
import gen_fam_gguf as F  # noqa: E402
import gen_gguf as G  # noqa: E402
import gen_moe_gguf as M  # noqa: E402
import models_test as T  # noqa: E402
import steps_test as S  # noqa: E402

K4 = dict({n + ".weight": G.T_Q4_K for n in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_qkv", "attn_gate", "ssm_out", "ffn_gate",
                                             "ffn_up", "ffn_down", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")})


def template(name):
    with open(os.path.join(ROOT, "aarch64", "tests", name), "rb") as f:
        return f.read()


def qwen35():
    return G.build35(np.random.default_rng(1), template("qwen35_chat_template.jinja"), interval=2, shape=(1024, 1024, 2, 1, 1, 256), lin_heads=2, rot=64,
                     vocab=G.vocabulary(np.random.default_rng(5), q35=True), mtypes=dict(K4, **{"token_embd.weight": G.T_Q6_K})), None


def moe(**kw):
    a = dict(dim=1024, layers=2, heads=1, kv_heads=1, head_dim=256, rot=64, hk=1, hv=2, E=8, used=2, F=256, Fs=256, interval=2, ab=G.T_Q8_0,
             head=G.T_Q6_K, mtypes=K4)
    a.update(kw)
    q3 = a.get("q3m")
    return M.build(np.random.default_rng(2), template("qwen3_chat_template.jinja" if q3 else "qwen36_chat_template.jinja"),
                   vocab=G.vocabulary(np.random.default_rng(5), q35=not q3), **a), None


def qwen4(**shape):
    return T.qwen4(shape=dict(dict(dim=512, layers=4, heads=8, kv_heads=1, head_dim=256, rot=64, per=2, top_k=64), **shape), table=T.IQ4NL, ffn_gate_exps=T.IQ4XS,
                   ffn_up_exps=T.IQ4XS, ffn_down_exps=T.Q4K, attn_qkv_gate=T.Q5K, hc_attn_up=T.Q6K, hc_ffn_up=T.Q6K, ple_key=T.BF16T, ple_value=T.BF16T,
                   token_embd=T.Q5K, output=T.Q6K)


def router(blob):
    """the largest numbers that binary32 has, of both signs, in every router"""
    head, tens = S.parse(blob)
    for t in tens:
        if t[0].endswith("ffn_gate_inp.weight"):
            n = int(np.prod(t[1]))
            t[3] = np.where(np.random.default_rng(3).integers(0, 2, n) == 1, 3.4e38, -3.4e38).astype("<f4").tobytes()
    return S.emit(head, tens)


def key(blob, name, change):
    """a key's value, from its type on, as change() makes it of its bytes"""
    (n, kv), tens = S.parse(blob)
    name = name.encode()
    i = kv.index(struct.pack("<Q", len(name)) + name) + 8 + len(name)
    old, new = change(kv[i:])
    return S.emit((n, kv[:i] + new + kv[i + old:]), tens)


def number(v):
    return lambda b: (8, struct.pack("<If", 6, v))


def negative():
    """the first n-gram head's rows begin 2^31 before the table, as a 32-bit number with a sign; without it they are rows of a
    table with so many (154 GB, all but its header a hole)"""
    def offsets(b):
        kind, item, n = struct.unpack_from("<IIQ", b)
        assert (kind, item) == (9, 11 if item == 11 else 10)
        return 16 + 8 * n, struct.pack("<IIQ", 9, 5, n) + struct.pack("<%di" % n, -(1 << 31), *struct.unpack_from("<%dQ" % n, b, 16)[1:])
    blob, table = qwen4()
    head, tens = S.parse(table)
    rows = (1 << 31) + (1 << 24)
    table = S.emit(head, [[tens[0][0], [tens[0][1][0], rows], tens[0][2], b""]])
    return key(blob, "qwen4exp.ple.head_offsets", offsets), (table, len(table) + rows * tens[0][1][0] // 32 * 18)


def beside(name=None):
    """a tensor of the model's in the table's file instead (None: one that no model has, in both files' way of Q8_0)"""
    blob, table = qwen4()
    head, tens = S.parse(blob)
    thead, ttens = S.parse(table)
    if name:
        ttens += [t for t in tens if t[0] == name]
        blob = S.emit(head, [t for t in tens if t[0] != name])
    else:
        ttens.append(["blk.0.not_a_weight", [256, 128], G.T_Q8_0, bytes(34 * 8 * 128)])
    return blob, S.emit(thead, ttens)


def gemma(cap):
    return key(F.build_gemma(np.random.default_rng(7), 4, {}), "gemma4.final_logit_softcapping", number(cap)), None


def inkling(clip):
    return key(F.build_inkling(np.random.default_rng(7)), "inkling2_loop.attention.relative_clip", number(clip)), None


CASES = {
    "qwen35": (qwen35, True), "qwen35moe": (moe, True),
    "qwen3moe": (lambda: moe(q3m=True, heads=4, head_dim=128, E=16, used=4), True),
    "qwen4-shared": (lambda: qwen4(Fs=4096, top_k=2048), 1100), "qwen4-rank": (lambda: qwen4(lr=3072, top_k=2048), 1400),
    "router-qwen35moe": (lambda: (router(moe(dim=512, heads=2)[0]), None), True),
    "router-qwen4": (lambda: (lambda b, t: (router(b), t))(*qwen4()), True),
    "rows": (lambda: qwen4(per=1), False),
    "negative": (negative, False),
    "beside-norm": (lambda: beside("blk.1.ple_norm_query.weight"), False), "beside-head": (lambda: beside("output_hc_norm.weight"), False),
    "beside-unused": (beside, True),
    "cap": (lambda: gemma(30.0), "+softcap"), "no-cap": (lambda: gemma(0.0), "-softcap"),
    "clip": (lambda: inkling(4.0), "+k_"), "no-clip": (lambda: inkling(0.0), False),
}


def last():
    """replay.py, but of each launch only the first and the last CTA: where they read and write, not what"""
    sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
    import replay
    run = replay.run_launch
    replay.run_launch = lambda k, jobs, order, *a, **how: run(k, jobs, order[:1] + order[1:][-1:], *a, **how)
    return replay.run()


def check(tie, name, exact):
    """-> whether the case is as it should be, and says so"""
    make, runs = CASES[name]
    n = 20 if runs is True or not isinstance(runs, int) or not runs else runs
    with tempfile.TemporaryDirectory() as d:
        blob, table = make()
        with open(d + "/m.gguf", "wb") as f:
            f.write(blob)
        env = dict(os.environ, TIE_MAX_SEQ="64" if n == 20 else "2048", TIE_CHUNK="512" if n == 20 else "2048", TIE_EXACT="t" if exact else "0", TIE_FAST="t")
        if table:
            table, size = table if isinstance(table, tuple) else (table, len(table))
            with open(d + "/ple", "wb") as f:
                f.write(table)
                f.truncate(size)
            env["TIE_PLE_PATH"] = d + "/ple"
        with open(d + "/ids", "w") as f:
            f.write(",".join(str(300 + 37 * i % 1000) for i in range(n)))
        r = subprocess.run([tie, d + "/m.gguf", "ids", "ids", "2"], cwd=d, env=env, capture_output=True, text=True, errors="replace")
        why = r.stderr.strip().split("\n")[-1][:200]
        if not runs or r.returncode:
            ok = not runs and r.returncode > 0
            print("%s %s: %s" % ("PASS" if ok else "FAIL", name, "status %d, %s" % (r.returncode, why)), flush=True)
            return ok
        if isinstance(runs, str):
            p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gpu", "xemu", "replay.py"), tie, "trace.bin", "--names"],
                               cwd=d, capture_output=True, text=True)
            ok = p.returncode == 0 and len(p.stdout) > 0 and (runs[1:] in p.stdout) == (runs[0] == "+")
            print("%s %s: a launch of %s: %s" % ("PASS" if ok else "FAIL", name, runs[1:], runs[1:] in p.stdout), flush=True)
            return ok
        how = [os.path.join(ROOT, "scripts", "gpu", "xemu", "replay.py")] if n == 20 else [os.path.abspath(__file__), "--last"]
        p = subprocess.run([sys.executable, *how, tie, "trace.bin", "--ids", "ids", "--head-ctas", "16",
                            "--stop-at-argmax", "2" if n == 20 else "1", "--bounds"], cwd=d, capture_output=True, text=True)
        told = [x for x in p.stdout.split("\n") if "outside" in x]
        ok = p.returncode == 0 and not told
        print("%s %s: %s" % ("PASS" if ok else "FAIL", name, "every launch inside what it was given" if ok else "\n  ".join(told[:4]) or (p.stdout + p.stderr)[-600:]), flush=True)
        return ok


def main():
    a = sys.argv[1:]
    if a[:1] == ["--last"]:
        del sys.argv[1]
        return last()
    exact = "--exact" in a
    a = [x for x in a if x != "--exact"]
    tie, names = os.path.abspath(a[0]), a[1:] or list(CASES)
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        bad = [ok for ok in pool.map(lambda x: check(tie, x, exact), names)].count(False)
    print("widths: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
