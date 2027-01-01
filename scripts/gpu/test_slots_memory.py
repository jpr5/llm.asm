#!/usr/bin/env python3
"""test_slots_memory.py [TIEOPS]: the context that the engine takes by itself with several requests at a time, without a GPU.

Every request has caches and a recurrent layer's states of its own, so with N slots the engine's own choice of a context
(prog.asm size_context) has to be the largest of which N fit.  For files with the layers and widths of real models, few
expert or feed-forward weights and zeros for all of them: tieops with no GPU behind it, on a card said to have so much free
memory (TIE_FREE_MB), runs a pass of 1, 4, 8 and 16 requests.  What it allocates, start to end, has to fit, also what the first
pass adds; and little of the card may stay unused while the context is shorter than it could be.  When not all of them fit with 4,096
tokens each, the engine has fewer slots and says how many.

A context that was asked for (TIE_CTX_LEN, here as in the container) is made if it fits, with shorter prompt chunks if it has
to be, and else the longest that does, never shorter than the engine's own choice, with a line that says so.
"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests/exact/gpu"))
import test_real_files as R                                             # noqa: E402

BLOCK = {**R.BLOCK, 39: (32, 17)}
F, Q8, Q4, Q5, Q6, MX = 0, 8, 12, 13, 14, 39
OWN = 262144


def read(path):
    """a small file's metadata"""
    b, p = open(path, "rb").read(), 24
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def text(p):
        n = struct.unpack_from("<Q", b, p)[0]
        return b[p + 8:p + 8 + n].decode(), p + 8 + n

    def value(t, p):
        if t == 8:
            return text(p)
        if t == 9:
            t, n = struct.unpack_from("<IQ", b, p)
            p, out = p + 12, []
            for _ in range(n):
                v, p = value(t, p)
                out.append(v)
            return [t, out], p
        return struct.unpack_from(R.FMT[t], b, p)[0], p + size[t]
    keys = []
    for _ in range(struct.unpack_from("<Q", b, 16)[0]):
        k, p = text(p)
        t = struct.unpack_from("<I", b, p)[0]
        v, p = value(t, p + 4)
        keys.append((k, t, v))
    return keys


def write(path, src, change, tensors):
    """src's metadata with some of it changed, over zeros that take no room -> MiB of tensors"""
    arch, kv = next(v for k, _, v in src if k == "general.architecture"), []
    vocab = next(d[1] for n, d, _ in tensors if n == "token_embd.weight")
    for k, t, v in src:
        v = change.get(k[len(arch) + 1:] if k.startswith(arch + ".") else k, v)
        if k in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.scores"):
            v = [v[0], (v[1] + ["x%d" % i if v[0] == 8 else 1 for i in range(vocab - len(v[1]))])[:vocab]]
        kv.append((k, t, v))
    infos, off = b"", 0
    for n, dims, t in tensors:
        infos += R.value(8, n) + struct.pack("<I%dQIQ" % len(dims), len(dims), *dims, t, off)
        size = BLOCK[t][1]
        for i, d in enumerate(dims):
            size *= d // BLOCK[t][0] if i == 0 else d
        off += (size + 31) // 32 * 32
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(R.value(8, k) + struct.pack("<I", t) + R.value(t, v) for k, t, v in kv) + infos
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32))
        f.truncate(f.tell() + off)
    return off >> 20


def norm(b, d):
    return [(b + "attn_norm.weight", (d,), F)]


def qwen3(d=2560, ff=1024):
    t = [("output_norm.weight", (d,), F), ("token_embd.weight", (d, 151936), Q6)]
    for l in range(36):
        b = "blk.%d." % l
        t += norm(b, d) + [(b + "attn_%s.weight" % n, x, y) for n, x, y in (("q", (d, 4096), Q4), ("k", (d, 1024), Q4), ("v", (d, 1024), Q6), ("output", (4096, d), Q4), ("q_norm", (128,), F), ("k_norm", (128,), F))]
        t += [(b + "ffn_%s.weight" % n, x, y) for n, x, y in (("norm", (d,), F), ("gate", (d, ff), Q4), ("up", (d, ff), Q4), ("down", (ff, d), Q6))]
    return {"block_count": 36, "context_length": OWN, "embedding_length": d, "attention.head_count": 32, "attention.head_count_kv": 8, "attention.key_length": 128, "attention.value_length": 128,
            "feed_forward_length": ff}, t


def qwen35moe(d=2048, ff=256, e=16):
    t = [("output_norm.weight", (d,), F), ("token_embd.weight", (d, 248320), Q4), ("output.weight", (d, 248320), Q6)]
    for l in range(40):
        b = "blk.%d." % l
        if l % 4 == 3:
            a = (("attn_q", (d, 8192), Q4), ("attn_k", (d, 512), Q4), ("attn_v", (d, 512), Q6), ("attn_output", (4096, d), Q4), ("attn_q_norm", (256,), F), ("attn_k_norm", (256,), F))
        else:
            a = (("attn_gate", (d, 4096), Q4), ("attn_qkv", (d, 8192), Q4), ("ssm_alpha", (d, 32), Q8), ("ssm_beta", (d, 32), Q8), ("ssm_conv1d", (4, 8192), F), ("ssm_norm", (128,), F), ("ssm_out", (4096, d), Q4))
            t += [(b + "ssm_a", (32,), F), (b + "ssm_dt.bias", (32,), F)]
        t += norm(b, d) + [(b + n + ".weight", x, y) for n, x, y in a + (
            ("post_attention_norm", (d,), F), ("ffn_down_exps", (ff, d, e), Q5), ("ffn_gate_exps", (d, ff, e), Q4), ("ffn_up_exps", (d, ff, e), Q4), ("ffn_gate_inp", (d, e), F),
            ("ffn_down_shexp", (ff, d), Q4), ("ffn_gate_shexp", (d, ff), Q4), ("ffn_up_shexp", (d, ff), Q4), ("ffn_gate_inp_shexp", (d,), F))]
    return {"block_count": 40, "context_length": OWN, "embedding_length": d, "attention.head_count": 16, "attention.head_count_kv": 2, "expert_count": e, "expert_used_count": 8,
            "expert_feed_forward_length": ff, "expert_shared_feed_forward_length": ff, "ssm.group_count": 16, "ssm.time_step_rank": 32, "ssm.inner_size": 4096, "full_attention_interval": 4}, t


def gptoss(d=2880, ff=576, e=8):
    t = [("output_norm.weight", (d,), F), ("token_embd.weight", (d, 201088), Q8), ("output.weight", (d, 201088), Q8)]
    for l in range(24):
        b = "blk.%d." % l
        for n, i, o in (("q", d, 4096), ("k", d, 512), ("v", d, 512), ("output", 4096, d)):
            t += [(b + "attn_%s.weight" % n, (i, o), Q8), (b + "attn_%s.bias" % n, (o,), F)]
        for n, i, o in (("gate", d, ff), ("up", d, ff), ("down", ff, d)):
            t += [(b + "ffn_%s_exps.weight" % n, (i, o, e), MX), (b + "ffn_%s_exps.bias" % n, (o, e), F)]
        t += norm(b, d) + [(b + "attn_sinks.weight", (64,), F), (b + "ffn_gate_inp.weight", (d, e), F), (b + "ffn_gate_inp.bias", (e,), F), (b + "post_attention_norm.weight", (d,), F)]
    return {"block_count": 24, "context_length": OWN, "embedding_length": d, "feed_forward_length": ff, "expert_feed_forward_length": ff, "attention.head_count": 64, "attention.head_count_kv": 8,
            "expert_count": e, "expert_used_count": 4, "attention.sliding_window": 128}, t


def main():
    tieops = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build/gpu/ops/tieops"))
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, os.path.join(ROOT, "aarch64/tests/gen_gguf.py"), "--out", d], check=True, stdout=subprocess.DEVNULL)
        for n in ("synth-q35moe-g4", "synth-gptoss"):
            subprocess.run([sys.executable, os.path.join(ROOT, "tests/exact/gpu/gen_fam_gguf.py"), "--out", d, "--only", n + ".gguf"], check=True, stdout=subprocess.DEVNULL)
        for i in range(16):
            with open(os.path.join(d, "%d" % i), "w") as f:
                f.write(",".join(str(300 + i + j) for j in range(44)))
        with open(os.path.join(d, "3001"), "w") as f:
            f.write(",".join(str(300 + i % 900) for i in range(2990)))
        # (the small file whose metadata it has, its shape, whether exact mode has rows for that shape)
        for name, src, shape, modes in (("qwen3", "synth-g4-turns", qwen3, "0t"), ("qwen35moe", "synth-q35moe-g4", qwen35moe, "0"), ("gpt-oss", "synth-gptoss", gptoss, "0t")):
            model = os.path.join(d, "m.gguf")
            mib = write(model, read(os.path.join(d, src + ".gguf")), *shape())
            for exact in modes:
                for free in (mib + 5000, mib + 9000):
                    for k in (1, 4, 8, 16):
                        env = dict(os.environ, TIE_FREE_MB=str(free), TIE_ALLOC_LOG="1", TIE_PIECE="0", TIE_EXACT=exact, TIE_FAST="t")

                        def run(k, ids="0", **more):
                            cmd = ["nullslots"] + [x for i in range(k) for x in ("0", "40", "%d" % i)] if k > 1 else ["nullids", ids, "3"]
                            r = subprocess.run([tieops, model] + cmd, env=dict(env, **more), capture_output=True, cwd=d, timeout=600)
                            return r.returncode, r.stderr.decode("utf-8", "replace")
                        rc, t = run(k)
                        few = re.search(r"^ops: (\d+) requests at a time, \d+ tokens each: not %d, " % k, t, re.M)
                        if few:                         # so many it has, and no more: the pass of k is refused, one of these runs
                            few = int(few[1])
                            refused, (rc, t) = rc != 0 and few < k, run(few)
                        took = sum(int(n) for n, f in re.findall(r"alloc (\d+) (\d+) ", t) if not int(f) & 1) >> 20
                        ctx = int((re.findall(r"^ops: context (\d+)", t, re.M) or ["0"])[0])
                        # (a file whose own context, or exact mode's kernels, end before the memory does may leave some)
                        least = free * 3 // 4 if ctx < 32768 else 0
                        ok = rc == 0 and "ops: ready" in t and least <= took <= free and ctx >= (4096 if (few or k) > 1 else 2048) and (not few or refused)
                        if name == "qwen35moe" and k > 1:       # (copies of the running state: two for each request, wherever they are)
                            n = re.search(r"^ops: places of its last prompt that a request can go on from: (\d+) at most$", t, re.M)
                            ok = ok and n is not None and int(n[1]) >= 2
                        bad += not ok
                        print("%s  %-10s %s %5d MiB free, %2d requests%s: context %6d, %5d MiB%s" % (
                            "ok  " if ok else "FAIL", name, "exact" if exact == "t" else "fast ", free, k, ", but %d fit" % few if few else "", ctx, took,
                            "" if rc == 0 else "  " + t[-300:].replace("\n", " ")), flush=True)
                        for ask in (3001, 60000, OWN) if k < 8 else (OWN,):
                            rc, t = run(few or k, "%d" % ask if k == 1 and ask < 60000 else "0", TIE_CTX_LEN="%d" % ask)
                            took = sum(int(n) for n, f in re.findall(r"alloc (\d+) (\d+) ", t) if not int(f) & 1) >> 20
                            less = re.search(r"^ops: context (\d+), the most that fits into the GPU's free memory \(%d asked for\)$" % ask, t, re.M)
                            top = re.search(r"^ops: context (\d+), the most this model runs with", t, re.M)
                            got = int((less or top)[1]) if less or top else ask     # (nothing said: all of it)
                            ok = rc == 0 and "ops: ready" in t and took <= free and got >= min(ask, ctx) and (less is None or got < ask)
                            bad += not ok
                            print("%s  %-10s %s %5d MiB free, %2d requests: %d asked for, %6d, %5d MiB%s%s" % (
                                "ok  " if ok else "FAIL", name, "exact" if exact == "t" else "fast ", free, k, ask, got, took,
                                ", chunks of " + c[1] if (c := re.search(r"chunks of up to (\d+)", t)) else "", "" if rc == 0 else "  " + t[-300:].replace("\n", " ")), flush=True)
            if name == "qwen35moe":                     # little room beside the weights, as Qwen3.6-35B-A3B has on a card of 24 GB: four requests with 4,096
                r = subprocess.run([tieops, model, "nullslots"] + [x for i in range(4) for x in ("0", "40", "%d" % i)], capture_output=True, cwd=d, timeout=600,    # tokens each, and not three with
                                   env=dict(os.environ, TIE_FREE_MB=str(mib + 928), TIE_ALLOC_LOG="1", TIE_EXACT="0", TIE_FAST="t"))                               # larger chunks
                t = r.stderr.decode("utf-8", "replace")
                took, line = sum(int(n) for n, f in re.findall(r"alloc (\d+) (\d+) ", t) if not int(f) & 1) >> 20, re.search(r"^ops: 4 requests at a time, as TIE_SLOTS asks, (\d+) tokens each", t, re.M)
                ok = r.returncode == 0 and took <= mib + 928 and line is not None and int(line[1]) >= 4096
                bad += not ok
                print("%s  %-10s fast  %5d MiB free,  4 requests: %5d MiB, %s" % ("ok  " if ok else "FAIL", name, mib + 928, took, "; ".join(l for l in t.split("\n") if "requests" in l)), flush=True)
        # a file whose chunks have 2,048 tokens whatever the context: a longer one that was asked for has them shorter
        with open(os.path.join(R.HERE, "real_files.json")) as f:
            x = json.load(f)["gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"]
        R.write(model, x["keys"], x["tensors"])
        free = (os.path.getsize(model) >> 20) + 1200
        for ask, chunk in ((0, None), (3001, None), (60000, 1024), (OWN, 512)):
            env = dict(os.environ, TIE_FREE_MB=str(free), TIE_ALLOC_LOG="1", TIE_EXACT="0", TIE_FAST="t", TIE_CTX_LEN=str(ask))
            r = subprocess.run([tieops, model, "nullids", "0", "3"], env=env, capture_output=True, cwd=d, timeout=600)
            t = r.stderr.decode("utf-8", "replace")
            c, took = re.search(r"chunks of up to (\d+)", t), sum(int(n) for n, f in re.findall(r"alloc (\d+) (\d+) ", t) if not int(f) & 1) >> 20
            ok = r.returncode == 0 and took <= free and (int(c[1]) if c else None) == chunk
            bad += not ok
            print("%s  gemma4     fast  %5d MiB free: %d asked for, %5d MiB, %s" % ("ok  " if ok else "FAIL", free, ask, took,
                                                                                "; ".join(l for l in t.split("\n") if l.startswith("ops: ") and ("context" in l or "chunks" in l))), flush=True)
        # and the whole file on an L4: eight requests at a time, as somebody asked for, with chunks of 1,024, and not five with 2,048 (each request's
        # caches of the sliding layers have room for a chunk)
        R.write(model, x["keys"], x["tensors"], True)
        with open(os.path.join(d, "ids"), "w") as f:
            f.write("300,301,302,303")
        r = subprocess.run([tieops, model, "nullslots"] + ["0", "3", "ids"] * 8, env=dict(os.environ, TIE_FREE_MB="22026", TIE_ALLOC_LOG="1", TIE_EXACT="0", TIE_SMS="58"), capture_output=True, cwd=d, timeout=900)
        t = r.stderr.decode("utf-8", "replace")
        took, said = sum(int(n) for n, f in re.findall(r"alloc (\d+) (\d+) ", t) if not int(f) & 1) >> 20, "; ".join(l for l in t.split("\n") if "at a time" in l or "chunks" in l)
        ok = r.returncode == 0 and took <= 22026 and "ops: 8 requests at a time" in t and "chunks of up to 1024" in t
        bad += not ok
        print("%s  gemma4     fast  22026 MiB free,  8 requests: %5d MiB, %s" % ("ok  " if ok else "FAIL", took, said), flush=True)
    print("test_slots_memory: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
