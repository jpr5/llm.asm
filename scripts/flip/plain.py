#!/usr/bin/env python3
"""plain.py FILE.gguf DIR: a Qwen3 GGUF's weights as plain float32 in safetensors, in the names that Qwen's own files have; the tokenizer's files and config.json
are in DIR already.  Every number is worked out exactly (in 64 bits, which hold each product and difference of a block whole) and rounded once, to the nearest
float32.  Says how far that is from the exact value at most, and, where gguf-py is there, how far from what gguf-py reads."""
import hashlib, json, os, struct, sys
import numpy as np
src, out = sys.argv[1:3]; f = open(src, "rb"); rd = lambda s: struct.unpack("<" + s, f.read(struct.calcsize("<" + s)))
assert f.read(4) == b"GGUF"; ver, nt, nk = rd("IQQ"); SIMPLE = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
def text(): return f.read(rd("Q")[0])
def value(t):
    if t == 8: return text().decode("utf-8", "replace")
    if t == 9:
        e, n = rd("IQ")
        return [value(e) for _ in range(n)] if e in (8, 9) else list(rd(str(n) + SIMPLE[e]))
    return rd(SIMPLE[t])[0]
kv = {}
for _ in range(nk): k = text().decode(); kv[k] = value(rd("I")[0])
T = {}
for _ in range(nt):
    n = text().decode(); d = rd("I")[0]; dims = rd("%dQ" % d); t, off = rd("IQ"); T[n] = (dims, t, off)
al = kv.get("general.alignment", 32); base = (f.tell() + al - 1) // al * al; mm = np.memmap(src, np.uint8, "r")
assert kv["general.architecture"] == "qwen3"; print("tensors", nt, "layers", kv["qwen3.block_count"], flush=True)
half = lambda b: b.copy().view("<f2").astype(np.float64)
def q4k(b):         # d, dmin, 12 bytes of 6-bit scales and minimums, 256 nibbles
    n = len(b); d, dm = half(b[:, 0:2]), half(b[:, 2:4]); s = b[:, 4:16].reshape(n, 3, 4); a, m, x = s[:, 0], s[:, 1], s[:, 2]
    sc = np.concatenate([a & 63, (x & 15) | ((a >> 2) & 48)], 1).astype(np.float64); mi = np.concatenate([m & 63, (x >> 4) | ((m >> 2) & 48)], 1).astype(np.float64)
    q = b[:, 16:].reshape(n, 4, 1, 32); q = np.concatenate([q & 15, q >> 4], 2).reshape(n, 8, 32).astype(np.float64)
    return (d[:, :, None] * sc[:, :, None] * q - dm[:, :, None] * mi[:, :, None]).reshape(n, 256)
def q6k(b):         # 128 bytes of low nibbles, 64 of two high bits, 16 signed scales, d
    n = len(b); lo = b[:, :128].reshape(n, 2, 1, 64); lo = np.concatenate([lo & 15, lo >> 4], 2).reshape(n, 8, 32)
    h = b[:, 128:192].reshape(n, 2, 1, 32); h = np.concatenate([(h >> k) & 3 for k in (0, 2, 4, 6)], 2).reshape(n, 8, 32)
    q = ((lo | (h << 4)).astype(np.int16) - 32).reshape(n, 16, 16).astype(np.float64); s = b[:, 192:208].copy().view(np.int8).astype(np.float64)
    return (half(b[:, 208:210])[:, :, None] * s[:, :, None] * q).reshape(n, 256)
KIND = {12: ("Q4_K", 144, 256, q4k), 14: ("Q6_K", 210, 256, q6k), 0: ("F32", 4, 1, lambda b: b.copy().view("<f4").astype(np.float64)), 1: ("F16", 2, 1, half)}
try:
    from gguf import quants, GGMLQuantizationType as Q
except Exception: quants = None
def name(n):
    top = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight", "output.weight": "lm_head.weight"}
    if n in top: return top[n]
    _, i, r = n.split(".", 2); r = r[:-len(".weight")]
    m = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
         "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
    return "model.layers.%s.%s.weight" % (i, m[r])
shards, size = [[]], 0
for n, (dims, t, off) in T.items():
    b = int(np.prod(dims)) * 4
    if size + b > 4 << 30: shards.append([]); size = 0
    shards[-1].append(n); size += b
where, far, apart, count, kinds = {}, 0.0, 0.0, 0, {}
for k, names in enumerate(shards):
    p = "model-%05d-of-%05d.safetensors" % (k + 1, len(shards)); head, at = {"__metadata__": {"format": "pt"}}, 0
    for n in names:
        b = int(np.prod(T[n][0])) * 4; head[name(n)] = {"dtype": "F32", "shape": [int(x) for x in T[n][0][::-1]], "data_offsets": [at, at + b]}; at += b; where[name(n)] = p
    h = json.dumps(head).encode(); h += b" " * (-len(h) % 8); sha = hashlib.sha256()
    with open(os.path.join(out, p), "wb") as o:
        w = lambda x: (o.write(x), sha.update(x)); w(struct.pack("<Q", len(h))); w(h)
        for n in names:
            dims, t, off = T[n]; what, bs, per, how = KIND[t]; blocks = int(np.prod(dims)) // per; kinds[what] = kinds.get(what, 0) + 1
            step = max(1, (1 << 24) // per)
            for i in range(0, blocks, step):
                c = min(step, blocks - i); raw = np.asarray(mm[base + off + i * bs:base + off + (i + c) * bs]).reshape(c, bs); x = how(raw); y = x.astype("<f4")
                e = np.abs(y - x); z = np.abs(x); ok = z > 0; assert not e[~ok].any(); far = max(far, float((e[ok] / z[ok]).max(initial=0))); count += y.size
                if quants is not None and per > 1: apart = max(apart, float((np.abs(quants.dequantize(raw, Q(t)).reshape(-1).astype(np.float64) - x.reshape(-1))[ok.reshape(-1)] / z[ok]).max(initial=0)))
                w(y.tobytes())
    print(p, sha.hexdigest(), flush=True)
json.dump({"metadata": {"total_size": count * 4}, "weight_map": where}, open(os.path.join(out, "model.safetensors.index.json"), "w"))
c = json.load(open(os.path.join(out, "config.json"))); c.update({"torch_dtype": "float32", "tie_word_embeddings": "output.weight" not in T}); c.pop("dtype", None)
json.dump(c, open(os.path.join(out, "config.json"), "w"), indent=1)
print("PLAIN %d numbers, %s; own lm_head: %s; farthest from the exact value %.3g of it (float32's own rounding is %.3g); gguf-py %s" % (count, kinds, "output.weight" in T, far, 2.0 ** -24,
    "at most %.3g away" % apart if quants is not None else "not there"))
