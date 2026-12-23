#!/usr/bin/env python3
"""test_tails.py OUT QWEN3.gguf QWEN35.gguf QWEN35X.gguf -- prompts that end in
a chunk of one token (512 k + 1 tokens, or any chunk size: TIE_CHUNK), on the
op runtime without a GPU: OUT/tieops-trace is tieops linked against the
tracing NVRM with TRACE_DATA=1 (scripts/gpu/test_tails.sh). Each prompt runs
as on a GA10x GPU (A10G) and as on an Ada one (L4, L40S: the pack's kh_isa
word set in a copy of the program), in fast mode and in exact mode (Qwen3.5:
QWEN35X.gguf, a file of the types and head sizes the pack's exact rows take).

Ada's fused gate|up + SwiGLU kernels (kq128_rows.inc) leave int8 rows in the
gate|up activation, which only the 128 x 128 down kernels read: any other
launch with that activation in its constants is an error. (v0.8.2: the last
layer's down product of a one-token chunk went to a decode GEMV, and the
prompt's logits were all 0 on an L4.)

Qwen3.5's striped decode attention (heads of 256, from position 1024 on; a
chunk of up to 4 tokens from 512 on) needs 33,792 bytes of scratch a head and
row: a launch whose scratch is smaller is an error. (v0.8.2: a decode step
gave it one row of v, 16 KB of the 528 KB Qwen3.5-4B needs, and an L4 took a
page fault.)
"""
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, Q3, Q35, Q35X = [os.path.abspath(a) for a in sys.argv[1:5]]
IMAGES = {"sass_kernels_start": "sass_kernels_end", "pack_code_start": "pack_code_end",
          "q35_sass_begin": "q35_sass_end", "ma_sass_kernels_start": "ma_sass_kernels_end",
          "ma_k_gemv_f32_4w": "ma_sass_moe_end", "kq128_start": "kq128_end"}
GLU = ("k_kq4_glu_128", "k_kq6_glu_128")
DOWN = ("k_kq4_imma_128", "k_kq6_imma_128")
STRIPES = 33792
bad = 0


def symbols(prog):
    r = subprocess.run(["nm", "-n", prog], capture_output=True, text=True, check=True).stdout
    return [(int(a, 16), n) for a, _, n in (x.split() for x in r.splitlines()) if "." not in n]


def as_ada(prog, out):
    """a copy of prog whose pack takes the GPU for an Ada one (kh_isa = 2)"""
    va = dict((n, a) for a, n in symbols(prog))["kh_isa"]
    b = bytearray(open(prog, "rb").read())
    off, n = struct.unpack_from("<Q", b, 32)[0], struct.unpack_from("<H", b, 56)[0]
    for i in range(n):
        t, _, o, v, _, fs = struct.unpack_from("<IIQQQQ", b, off + 56 * i)
        if t == 1 and v <= va < v + fs:
            struct.pack_into("<I", b, o + va - v, 2)
    open(out, "wb").write(b)
    os.chmod(out, 0o755)


def long_context(gguf, key, out):
    """the file with 4096 positions (the synthetic Qwen3 file has 512)"""
    b = bytearray(open(gguf, "rb").read())
    i = b.index(key.encode())
    assert b.count(key.encode()) == 1 and struct.unpack_from("<I", b, i + len(key))[0] == 4     # a u32
    struct.pack_into("<I", b, i + len(key) + 4, 4096)
    open(out, "wb").write(b)


def ids(n):
    return ",".join(str((i * 7919 + 1013) % 150000 + 300) for i in range(n))


def trace(prog, model, n, chunk, exact, gen=1):
    open(OUT + "/ids", "w").write(ids(n))
    env = dict(os.environ, TIE_MAX_SEQ="2048", TIE_CHUNK=str(chunk), TIE_EXACT="1" if exact else "0")
    p = subprocess.run([prog, model, "ids", OUT + "/ids", str(gen)], cwd=OUT, env=env, capture_output=True, text=True, errors="replace")
    assert p.returncode == 0, p.stderr[-400:]


def launches(syms):
    """[(kernel, its constants' 64-bit words, its grid (x, y, z), the buffers there are)] of
    OUT/trace.bin, in launch order"""
    b = open(OUT + "/trace.bin", "rb").read()
    addr = dict((n, a) for a, n in syms)
    names = dict((a, n) for a, n in syms if not n.endswith(("_start", "_end", "_begin")))
    allocs, out, p = [], [], 0
    while p < len(b):
        t = chr(b[p])
        if t == "L":
            q = struct.unpack_from("<64I", b, p + 16)
            pa = q[48] | ((q[49] & 0x1ffff) << 32)
            base, size = next(a for a in reversed(allocs) if a[0] <= pa < a[0] + a[1])
            # the image the allocation holds: the one that fills it best
            st = min((s for s, e in IMAGES.items() if addr[e] - addr[s] <= size), key=lambda s: size - addr[IMAGES[s]] + addr[s])
            out.append((names.get(addr[st] + pa - base, "?"), struct.unpack_from("<32Q", b, p + 272 + 0x160), q[12:15], allocs))
            p += 16 + 1024
            continue
        assert t in "ADSWH", "trace.bin: record %r at %d" % (t, p)
        x, y, _ = struct.unpack_from("<QQQ", b, p + 8)
        p += 32 + (4 * x if t == "S" else (y + 7) & ~7 if t in "DH" else 0)
        if t == "A":
            allocs.append((x, y))
    return out


def misread(stream):
    """launches that read a fused gate|up product's rows and are not its down GEMM"""
    rows, wrong, pairs = None, [], 0
    for i, (k, c, _, _) in enumerate(stream):
        if k in GLU:
            rows, pairs = c[0], pairs + 1
        elif rows is not None and rows in c:
            if k not in DOWN:
                wrong.append("launch %d of %d, %s" % (i, len(stream), k))
            rows = None
    if rows is not None:
        wrong.append("the last product's rows are never read")
    return pairs, wrong


def overrun(stream):
    """striped attention launches whose scratch (constants + 0x40: 33,792 bytes a head and row) ends past
    its allocation or runs over a buffer some launch is given"""
    used, wrong, n = set(v for _, c, _, _ in stream for v in c), [], 0
    for i, (k, c, (heads, rows, _), allocs) in enumerate(stream):
        if k == "q35_k_attn_gate_256_stripes":
            n += 1
            a, e = c[8], c[8] + STRIPES * heads * rows
            if not any(base <= a and e <= base + size for base, size in allocs) or any(a < v < e for v in used):
                wrong.append("launch %d of %d writes %d bytes of scratch into a smaller buffer" % (i, len(stream), e - a))
    return n, wrong


def next_token(stream, at):
    """exact mode's argmax writes the next id at the state block + at, where the host reads it, and
    the decode step's embedding takes that block"""
    out = [c[1] + 8 for k, c, _, _ in stream if k == "k_x_argmax_p2"]
    state = [c[2] for k, c, _, _ in stream if k.startswith("k_x_embed")][1:]
    return len(out) == 2 and state == [out[0] - at]


def head256(out):
    """a Q4_K_M-like Qwen3.5 file with heads of 256, as the published models have (the synthetic
    files' are of 32 and 128, which take other attention kernels)"""
    sys.path.insert(0, HERE + "/../../aarch64/tests")
    import gen_gguf as g
    t = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "attn_qkv", "attn_gate", "ssm_out")
    blob = g.build35(g.np.random.default_rng(1), open(g.HERE + "/qwen35_chat_template.jinja", "rb").read(),
                        shape=(256, 512, 2, 2, 1, 256), rot=64, ab=g.T_Q4_K, mtypes=dict({n + ".weight": g.T_Q4_K for n in t}, **{"token_embd.weight": g.T_Q6_K}))
    open(out, "wb").write(blob)


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("%-66s %s %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def main():
    long_context(Q3, "qwen3.context_length", OUT + "/q3.gguf")
    a10, l4 = OUT + "/tieops-trace", OUT + "/tieops-trace-ada"
    as_ada(a10, l4)
    syms = symbols(a10)
    prompts = [(1, 512), (513, 512), (1025, 512), (1537, 512)] + [(k * c + 1, c) for c in (1, 2, 7, 8, 9, 64, 100, 256, 511) for k in (1, 2)]
    near = [(512, 512), (514, 512), (1024, 512), (1026, 512)]
    for fam, model in (("qwen3", OUT + "/q3.gguf"), ("qwen35", Q35)):
        for gpu, prog in (("ga10x", a10), ("ada", l4)):
            for mode in (0, 1):
                pairs, wrong = 0, []
                for n, c in prompts + near:
                    trace(prog, Q35X if fam == "qwen35" and mode else model, n, c, mode)
                    p, w = misread(launches(syms))
                    pairs += p
                    wrong += ["%d tokens in chunks of %d: %s" % (n, c, x) for x in w]
                check("%s %s %s: %d prompts, %d fused products" % (fam, gpu, "exact" if mode else "fast", len(prompts + near), pairs), not wrong, "; ".join(wrong[:3]))
                if fam == "qwen3" and gpu == "ada" and not mode:
                    check("  (the fused product is in these streams)", pairs > 0)
    for fam, model, at in (("qwen3", OUT + "/q3.gguf", 8), ("qwen35", Q35X, 12)):
        trace(a10, model, 3, 512, 1, 2)
        check("%s exact: the next id is where the host reads it" % fam, next_token(launches(syms), at))
    # Qwen3.5's decode attention from position 1024 on: a one-token tail there, steps across it, and
    # chunks of 2 to 4 tokens past 512
    head256(OUT + "/q35-256.gguf")
    for gpu, prog in (("ga10x", a10), ("ada", l4)):
        n, wrong = 0, []
        for m, c, gen in ((1025, 512, 1), (1024, 512, 3), (1020, 512, 8), (1537, 512, 2), (514, 512, 1), (516, 512, 1), (1028, 512, 1)):
            trace(prog, OUT + "/q35-256.gguf", m, c, 0, gen)
            k, w = overrun(launches(syms))
            n += k
            wrong += ["%d tokens and %d more: %s" % (m, gen, x) for x in w]
        check("qwen35 %s fast, heads of 256: %d striped attentions' scratch" % (gpu, n), n > 0 and not wrong, "; ".join(wrong[:3]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
