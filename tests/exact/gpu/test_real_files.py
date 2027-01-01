#!/usr/bin/env python3
"""test_real_files.py [TIEOPS]: the models people download fit their graph programs, without the models or a GPU.

real_files.json holds what the headers of real GGUF files say: every metadata key but the tokenizer's lists, and every
tensor's name, dimensions and type (read from Hugging Face on December 23, 2026). The generated files of the other
tests have what their authors thought of; a key that a real file lacks, or a type in one layer, only shows here. For
each: a file with that header over zeros and a made-up vocabulary, with as few layers as have each kind of tensor once. tieops with no GPU behind it (its "null" commands) then records the decode graph and a
prompt's, in fast and in exact mode, at three contexts.
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
BLOCK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 6: (32, 22), 7: (32, 24), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 30: (1, 2), 39: (32, 17)}
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def value(t, v):
    if t == 8:
        v = v.encode()
        return struct.pack("<Q", len(v)) + v
    if t == 9:
        return struct.pack("<IQ", v[0], len(v[1])) + b"".join(value(v[0], x) for x in v[1])
    return struct.pack(FMT[t], v)


def write(path, keys, tensors, whole=False, vocabulary=None):
    """whole: with all its layers.  vocabulary: tokens, types and merges in place of the made-up ones"""
    kinds, keep = {i: set(t[3]) for i, t in enumerate(tensors) if t[3] != [-1]}, []
    if whole:
        kinds, keep = {}, sorted(set().union(*kinds.values()))
    while kinds:                                         # the layers kept: the one with the most new kinds, and so on
        keep.append(max(sorted(set().union(*kinds.values())), key=lambda l: sum(l in k for k in kinds.values())))
        kinds = {i: k for i, k in kinds.items() if keep[-1] not in k}
    keep.sort()
    n = len(keep)
    total = next(v for k, t, v in keys if k.endswith(".block_count"))
    vocab = next(t[1][1] for t in tensors if t[0] == "token_embd.weight")
    kv = []
    for k, t, v in keys:
        if k.endswith(".block_count"):
            v = n
        elif t == 9 and len(v[1]) == total:
            v = [v[0], [v[1][l] for l in keep]]
        kv.append((k, t, v))
    words = [bytes([33 + i]).decode() if i < 94 else "t%d" % i for i in range(vocab)]
    words, types, merges = vocabulary or (words, [1] * vocab, ["! !"])
    kv += [("tokenizer.ggml.tokens", 9, [8, words]), ("tokenizer.ggml.token_type", 9, [5, types]),
           ("tokenizer.ggml.merges", 9, [8, merges])]
    infos, off, count = b"", 0, 0
    for name, dims, t, layers in tensors:
        for l in layers:
            if l >= 0 and l not in keep:
                continue
            s = (name % keep.index(l) if l >= 0 else name).encode()
            infos += struct.pack("<Q", len(s)) + s + struct.pack("<I%dQIQ" % len(dims), len(dims), *dims, t, off)
            size, count = BLOCK[t][1], count + 1
            for i, d in enumerate(dims):
                size *= d // BLOCK[t][0] if i == 0 else d
            off += (size + 31) // 32 * 32
    head = b"GGUF" + struct.pack("<IQQ", 3, count, len(kv))
    head += b"".join(value(8, k) + struct.pack("<I", t) + value(t, v) for k, t, v in kv) + infos
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32))
        f.truncate(f.tell() + off)                       # (zeros that take no room)
    return n, total


def shape_of(keys):
    """what a file needs of write(): Qwen3.5's family all layers, as each fourth is another kind, and a vocabulary that its tokenizer takes"""
    if not keys[0][2].startswith("qwen35"):
        return False, None
    sys.path.insert(0, os.path.join(ROOT, "aarch64", "tests"))
    import gen_gguf
    import numpy as np
    tokens, types, merges = gen_gguf.vocabulary(np.random.default_rng(1), q35=True)[:3]
    return True, ([t.decode() for t in tokens], types, [m.decode() for m in merges])


def main():
    tieops = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build/gpu/ops/tieops"))
    with open(os.path.join(HERE, "real_files.json")) as f:
        files = json.load(f)
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        ids, path = os.path.join(d, "ids"), os.path.join(d, "m.gguf")
        with open(ids, "w") as f:
            f.write(",".join(str(300 + i) for i in range(40)))
        for name, x in files.items():
            n, total = write(path, x["keys"], x["tensors"], *shape_of(x["keys"]))
            for exact in ("0", "t"):
                wrong = []
                for c in (512, 4992, 32768):
                    # (t: rows that no card has run)
                    env = dict(os.environ, TIE_MAX_SEQ=str(c), TIE_EXACT=exact, TIE_FAST="t")
                    r = subprocess.run([tieops, path, "nullids", ids, "2"], env=env, capture_output=True, timeout=900)
                    t = r.stderr.decode("utf-8", "replace")
                    if r.returncode or "ops: ready" not in t or "no kernel" in t:
                        wrong.append("%d: exit %d, %s" % (c, r.returncode, " ".join(x for x in t.splitlines() if x.startswith("ops: "))[-160:]))
                bad += bool(wrong)
                print("%s  %-52s %s  %d of %d layers%s" % ("FAIL" if wrong else "ok  ", name, "exact" if exact == "t" else "fast ", n, total,
                                                           "  " + "; ".join(wrong) if wrong else ""), flush=True)
    print("test_real_files: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
