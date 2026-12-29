#!/usr/bin/env python3
"""small.py IN.gguf OUT.gguf ... -- a generated Qwen-vocabulary file with 1,344 tokens in place of 150,000 or 250,000: the texts
that the engines look for, a token for each byte, and the first rows of the embedding and of the output matrix. Everything else is
as it was. run.py changes such a file ten thousand times, and most of a program's time went into the vocabulary."""
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../../scripts"), os.path.join(HERE, "../../aarch64/tests")]
import fuzz_gguf as fuzz    # noqa: E402
import gen_gguf as G    # noqa: E402

N = 1344
ROWS = ("token_embd.weight", "output.weight")


def vocabulary(g):
    """(tokens, types, where an old id went): the file's own special tokens that a template or a key names, first"""
    enc = G.b2u(); old = dict(map(tuple, g.kv)); all_ = [old["tokenizer.ggml.tokens"][o + 8:o + 8 + n] for o, n in g.tokens]
    kinds = struct.unpack_from("<%di" % len(all_), old["tokenizer.ggml.token_type"], 16)
    tokens, types, went = [b"[PAD%d]" % i for i in range(N)], [5] * N, {}
    special = [i for i in range(len(all_)) if kinds[i] in (3, 4)][:200]
    words = [i for i in range(len(all_)) if all_[i] in (b"user", b"assistant", b"system", enc[10] * 2, enc[32] * 2)]
    for new, i in enumerate(special + words, 1):
        tokens[new], types[new], went[i] = all_[i], kinds[i], new
    space = enc[32] * 2
    if space not in tokens:
        tokens[999], types[999] = space, 1
    for b in range(256):
        tokens[1000 + b], types[1000 + b] = enc[b], 1
    return tokens, types, went


def shrink(src, dst):
    g = fuzz.Gguf(src); tokens, types, went = vocabulary(g); kv = []; first = b"".join
    for k, v in g.kv:
        if k == "tokenizer.ggml.tokens":
            v = v[:8] + struct.pack("<Q", N) + first(struct.pack("<Q", len(t)) + t for t in tokens)
        elif k == "tokenizer.ggml.token_type":
            v = v[:8] + struct.pack("<Q", N) + struct.pack("<%di" % N, *types)
        elif k == "tokenizer.ggml.merges":
            m = G.b2u()[32]; m = m + b" " + m; v = v[:8] + struct.pack("<QQ", 1, len(m)) + m
        elif k.endswith("_token_id") and v[:4] == b"\4\0\0\0":
            v = struct.pack("<II", 4, went.get(struct.unpack_from("<I", v, 4)[0], 1))
        elif k.endswith(".vocab_size"):
            v = struct.pack("<II", 4, N)
        kv.append((k, v))
    infos, data = b"", []; at = 0
    for n, d, t, off in g.tn:
        body = g.b[g.data + off:g.data + off + fuzz.size(d, t)]
        if n in ROWS:
            d = [d[0], N]; body = body[:fuzz.size(d, t)]
        infos += struct.pack("<Q", len(n)) + n.encode() + struct.pack("<I%dQIQ" % len(d), len(d), *d, t, at)
        body += b"\0" * (-len(body) % 32); data.append(body); at += len(body)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(g.tn), len(kv)) + first(struct.pack("<Q", len(k)) + k.encode() + v for k, v in kv) + infos
    with open(dst, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32) + first(data))


if __name__ == "__main__":
    for a, b in zip(sys.argv[1::2], sys.argv[2::2]):
        os.makedirs(os.path.dirname(b) or ".", exist_ok=True); shrink(a, b)
        print("%s: %d bytes, of %d" % (b, os.path.getsize(b), os.path.getsize(a)))
