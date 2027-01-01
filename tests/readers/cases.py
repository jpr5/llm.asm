#!/usr/bin/env python3
"""cases.py FILE.gguf ... -- how many versions of each file run.py makes, by what they change.

Files with one number changed, for every key that a reader of TIE's reads (keys.py) and for every kind of tensor of a small
file. Nothing here is random. A number gets
  - 0, 1, one less and one more, twice, and the largest numbers of 31, 32, 63 and 64 bits,
  - itself plus every power of two from 2^16 on: where a size is a product, one of these gives the product that the file
    really has, in 32 or in 64 bits, and only a check of the number itself, or of the whole product, sees the difference,
  - with the tensors made to fit (scripts/fuzz_gguf.py, fit): a ladder up to 2^20, so that the largest number an engine takes
    is run, and the next one is seen to be refused.
The same number also comes in the file's other types (a UINT64 whose low half is the right number, a BOOL, a text).
"""
import os
import re
import struct
import sys

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), x) for x in (os.path.join("..", "..", "scripts"), ".", os.path.join("..", "gate"))]
import fuzz_gguf as fuzz    # noqa: E402
import gate_test as gate    # noqa: E402
import keys     # noqa: E402

U32, I32, F32, BOOL, STR, ARR, U64 = 4, 5, 6, 7, 8, 9, 10
# keys that no small file has: what they are, and a value that a file of that family could have
ABSENT = {
    "general.file_type": (U32, 15), "general.name": (STR, b"a model"), "general.type": (STR, b"model"), "tokenizer.ggml.scores": None, "tokenizer.ggml.add_space_prefix": (BOOL, 0),
    "tokenizer.ggml.add_bos_token": (BOOL, 0), "tokenizer.ggml.bos_token_id": (U32, 1), "tokenizer.ggml.pre": (STR, b"qwen2"), "general.alignment": (U32, 32),
    "attention.head_count_kv": (U32, None), "attention.key_length": (U32, None), "attention.value_length": (U32, None), "attention.key_length_swa": (U32, None),
    "attention.value_length_swa": (U32, None), "attention.scale": (F32, 1.0), "attention.shared_kv_layers": (U32, 0), "attention.sliding_window": (U32, 64),
    "embedding_length_per_layer_input": (U32, 0), "embedding_scale": (F32, 1.0), "logit_scale": (F32, 1.0), "residual_scale": (F32, 1.0),
    "expert_count": (U32, 0), "expert_used_count": (U32, 0), "expert_feed_forward_length": (U32, 256), "expert_shared_feed_forward_length": (U32, 256),
    "expert_gating_func": (U32, 2), "expert_weights_norm": (BOOL, 1), "expert_weights_scale": (F32, 1.0), "feed_forward_length": (U32, 256),
    "final_logit_softcapping": (F32, 30.0), "context_length": (U32, 512), "loop.start": (U32, 0), "loop.end": (U32, 1), "loop.count": (U32, 1), "loop.varying": (BOOL, 0),
    "nextn_predict_layers": (U32, 0), "pooling_type": (U32, 0), "ple.head_offsets": (ARR, (U64, (0, 8))), "ple.head_vocab_sizes": (ARR, (U64, (8, 8))),
    "ple.layer_multipliers": (ARR, (U64, (1, 3))), "ple.layers": (ARR, (U32, (0,))), "ple.ngram_size": (U32, 2), "ple.heads_per_ngram": (U32, 2), "ple.conv_kernel": (U32, 4),
    "ple.eos_token_id": (U32, 0), "attention.compress_ratios": (ARR, (U32, (4, 4))), "attention.recurrent_layers": (ARR, (BOOL, (1, 0))), "attention.indexer.head_count": (U32, 2),
    "attention.indexer.key_length": (U32, 64), "attention.indexer.top_k": (U32, 64), "hyper_connection.count": (U32, 4), "hyper_connection.low_rank": (U32, 32),
    "rope.dimension_count": (U32, None), "rope.dimension_count_swa": (U32, None), "rope.freq_base": (F32, 10000.0), "rope.freq_base_swa": (F32, 10000.0),
    "rope.scaling.type": (STR, b"yarn"), "rope.scaling.factor": (F32, 4.0), "rope.scaling.original_context_length": (U32, 128), "rope.scaling.attn_factor": (F32, 1.0),
    "rope.scaling.finetuned": (BOOL, 0), "rope.scaling.yarn_beta_fast": (F32, 32.0), "rope.scaling.yarn_beta_slow": (F32, 1.0), "full_attention_interval": (U32, 2),
    "ssm.conv_kernel": (U32, 4), "ssm.state_size": (U32, 128), "ssm.group_count": (U32, 1), "ssm.time_step_rank": (U32, 2), "ssm.inner_size": (U32, 256),
    "attention.sliding_window_pattern": (ARR, (BOOL, (1, 0, 1))), "vocab_size": (U32, None), "vocab_size_unpadded": (U32, None),
}
TOKENS = "tokenizer.ggml.tokens"
TEXTS = ("tokenizer.chat_template", "general.name")
# changes of a "file" that change nothing of the model: whoever takes the file as it is takes these, with the same answer (run.py)
SAME = ("every tensor 16 bytes behind a line", "the architecture's key last", "the keys in the opposite order")


def pack(t, v):
    if t == STR:
        return struct.pack("<IQ", STR, len(v)) + v
    if t == ARR:
        e, l = v; return struct.pack("<IIQ", ARR, e, len(l)) + b"".join(struct.pack("<" + fuzz.FMT[e], x) for x in l)
    return struct.pack("<I" + fuzz.FMT[t], t, v)


def wanted(g):
    """the full names of the keys that a reader reads of a file of g's family"""
    return sorted({"%s.%s" % (a, k) if a else k for a, k in keys.every() if a in ("", g.arch)})


def start(g, name):
    """a key's own value, or the one of ABSENT -> bytes with the type in front"""
    kv = dict(map(tuple, g.kv))
    if name in kv:
        return kv[name], True
    short = name[len(g.arch) + 1:] if name.startswith(g.arch + ".") else name
    if short not in ABSENT:
        raise SystemExit("cases.py: a reader reads %s, %s has no such key, and ABSENT says nothing of it: which values does it need?" % (name, g.name))
    if ABSENT[short] is None:
        return None, False
    t, v = ABSENT[short]
    if v is None:
        n = lambda k: int(fuzz.number(kv, g.arch, k))
        dim, heads = n("embedding_length"), n("attention.head_count")
        head = n("attention.key_length") or dim // max(1, heads)
        v = {"attention.head_count_kv": heads, "vocab_size": len(g.tokens), "vocab_size_unpadded": len(g.tokens)}.get(short, head)
    return pack(t, v), False


def around(x, bits):
    """other values of a whole number x"""
    top = 1 << bits; out = {0, 1, x - 1, x + 1, 2 * x, x + 32, top // 2 - 1, top // 2, top - 1, top - 8, top - 32}
    if bits > 32:
        out |= {(1 << 31) - 1, 1 << 31, (1 << 32) - 1}
    out |= {x + (1 << j) for j in range(16, bits)}
    return sorted(v % top for v in out if v % top != x)


LADDER = sorted({1 << j for j in range(0, 21)} | {(1 << j) + 32 for j in range(5, 18)} | {(1 << j) + 256 for j in range(8, 18)} | {3 << j for j in range(0, 12)})
FLOATS = (0, 0x80000000, 1, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000)


def of_key(g, name):
    v, there = start(g, name)
    if v is None:
        return
    raw = lambda b: [["raw", name, b.hex()]]
    t, = struct.unpack_from("<I", v, 0)
    yield "none", [["del", name]] if there else []
    if not there:
        yield "as other files have it", raw(v)
    if t in fuzz.FMT and t not in (F32, BOOL, 12):
        bits = 8 * fuzz.SZ[t]; x = struct.unpack_from("<" + fuzz.FMT[t], v, 4)[0] % (1 << bits)
        for y in around(x, bits):
            yield "%d" % y, raw(struct.pack("<I", t) + y.to_bytes(bits // 8, "little"))
        if name.startswith(g.arch + ".") and there:
            for y in LADDER:
                if y != x:
                    yield "%d fitted" % y, raw(struct.pack("<I", t) + y.to_bytes(bits // 8, "little")) + [["fit"], ["again"]]
        for u in (0, 1, 2, 3, 4, 5, 6, 10, 11, 12):
            if u != t and (u in (6, 12) or x < 1 << 8 * fuzz.SZ[u] - 1):
                yield "%d of type %d" % (x, u), raw(struct.pack("<I" + fuzz.FMT[u], u, x))
        yield "2^32 + %d of type 10" % x, raw(struct.pack("<IQ", 10, x + (1 << 32)))
        yield "an array of one", raw(struct.pack("<IIQI", ARR, U32, 1, x & 0xFFFFFFFF))
    elif t == F32:
        for y in FLOATS:
            yield "bits %08x" % y, raw(struct.pack("<II", F32, y))
        yield "of type 12", raw(struct.pack("<Id", 12, struct.unpack_from("<f", v, 4)[0]))
        yield "of type 4", raw(struct.pack("<II", U32, 1))
    elif t == BOOL:
        for y in (0, 1, 2, 255):
            yield "%d" % y, raw(struct.pack("<IB", BOOL, y))
        yield "1 of type 4", raw(struct.pack("<II", U32, 1))
        yield "2^32 of type 10", raw(struct.pack("<IQ", U64, 1 << 32))
    elif t == STR:
        for what, y in (("empty", b""), ("a", b"a"), ("long", b"x" * 5000), ("with a 0", v[12:] + b"\0"), ("one byte less", v[12:-1])):
            yield what, raw(pack(STR, y))
    elif t == ARR:
        e, n = struct.unpack_from("<IQ", v, 4)
        for m in sorted({0, 1, n - 1} - {n}):
            yield "%d of %d" % (m, n), ([] if there else raw(v)) + [["short", name, m]]
        for m in (n + 1, 1 << 20, (1 << 20) + 1, 1 << 32, 1 << 61, (1 << 61) + n, (1 << 62) + n, (1 << 63) + n, (1 << 64) - 1):
            yield "says %d" % m, ([] if there else raw(v)) + [["count", name, m]]
        if e in fuzz.SZ:
            size = fuzz.SZ[e]; one = lambda i: int.from_bytes(v[16 + i * size:16 + (i + 1) * size], "little")
            yield "%d and one more" % n, raw(v[:8] + struct.pack("<Q", n + 1) + v[16:] + v[16:16 + size])
            for i in range(n) if n <= 16 else (0, 1, n - 1):
                values = around(one(i), 8 * size) if e not in (F32, BOOL) else FLOATS if e == F32 else (0, 1, 2, 255)
                for y in values:
                    yield "[%d] = %d" % (i, y), ([] if there else raw(v)) + [["elem", name, i, y]]
            if e != BOOL:
                for y in LADDER if n < 256 and there and name.startswith(g.arch + ".") else ():
                    yield "all %d fitted" % y, raw(v[:16] + b"".join((y if one(i) else 0).to_bytes(size, "little") if e != F32 else v[16 + i * size:20 + i * size] for i in range(n))) + [["fit"], ["again"]]
            for u in (U32, I32, U64):
                if u != e and e not in (F32,):
                    yield "of type %d" % u, raw(struct.pack("<IIQ", ARR, u, n) + b"".join(struct.pack("<" + fuzz.FMT[u], one(i) & 0x7FFFFFFF) for i in range(n)))
        elif name == TOKENS:
            for i in sorted({0, 1, len(g.tokens) - 1}):
                for what, y, k in (("empty", b"", 1), ("a 0", b"\0", 1), ("255 bytes", b"y", 255), ("256 bytes", b"y", 256), ("4097 bytes", b"y", 4097), ("65536 bytes", b"y", 65536),
                                   ("2^20 bytes", b"y", 1 << 20), ("2^20 + 1 bytes", b"y", (1 << 20) + 1)):
                    yield "[%d] %s" % (i, what), [["tok", i, y.hex(), k]]
        else:
            for i in sorted({0, (len(g.merges) if g.merges else 1) - 1}):
                for what, y in (("empty", b""), ("no space", b"ab"), ("a space", b" "), ("unknown tokens", b"\xff\xfe \xfd"), ("two spaces", b"a b c")):
                    yield "[%d] %s" % (i, what), [["merge", i, y.hex(), 1]]


def kinds(g):
    """one tensor of each kind: the first layer that has it"""
    seen = {}
    for x in g.tn:
        seen.setdefault(re.sub(r"^blk\.\d+\.", "", x[0]), x)
    return seen


def of_tensor(g, x):
    name, d, t, off = x; end = len(g.b) - g.data; size = fuzz.size(d, t); room = (end - size) // 32 * 32
    yield "none", [["tdel", name]]
    yield "twice", [["tdup", name]]
    yield "twice, in two places", [["tdup", name], ["toff", name, room if room != off else 0]]
    for y in [y for y in g.tn if y[0] != name and y[3] != off and fuzz.size(y[1], y[2]) >= size][:1]:
        yield "over another one", [["toff", name, y[3]]]
    if off + 32 <= room:
        yield "32 bytes on", [["toff", name, off + 32]]
    for i, n in enumerate(d):
        for y in sorted({0, 1, n - 1, n + 1, n + 32, n + 256, 2 * n} | {(n + (1 << j)) % (1 << 64) for j in (24, 26, 27, 28, 29, 30, 31, 32, 33, 48, 56, 58, 59, 60, 61, 62, 63)}):
            if y != n:
                yield "dim %d is %d" % (i, y), [["tdims", name, d[:i] + [y] + d[i + 1:]]]
    yield "a dimension of 1 more", [["tdims", name, d + [1]]]
    yield "five dimensions", [["tdims", name, d + [1] * (5 - len(d))]]
    yield "no dimensions", [["tdims", name, []]]
    if len(d) > 1:
        yield "the dimensions turned", [["tdims", name, d[::-1]]]
        yield "the dimensions folded", [["tdims", name, [d[0] * d[1]] + d[2:]]]
    for what, y in (("to the last byte", room), ("32 bytes past the end", room + 32), ("behind the end", end + 32), ("not on a line", off + 4), ("at 2^32", (1 << 32) + off), ("at 2^63", (1 << 63) + off),
                    ("32 before 2^64", (1 << 64) - 32), ("its size before 2^64", (1 << 64) - size), ("the header", (1 << 64) - g.data)):
        yield what, [["toff", name, y]]
    for u in list(fuzz.TYPES) + [4, 5, 9, 16, 24, 31, 77, 255, 256 + t, (1 << 31) + t]:
        if u != t:
            yield "type %d" % u, [["ttype", name, u], ["again"]]


def of_unused(g):
    """tensors that no engine reads, beside those that it does, each with data of its own: the gate looks at them as at all others, and what it
    lets through may not matter to anybody"""
    end = len(g.b) - g.data; layers = 1 + max([int(m[1]) for m in (re.match(r"blk\.(\d+)\.", x[0]) for x in g.tn) if m] or [-1])
    used = next((x for x in g.tn if re.match(r"blk\.0\.", x[0]) and len(x[1]) > 1), g.tn[0]); name, d, t, off = used; kind = name[6:]; add = lambda *a: [["tnew", *a]]
    here = fuzz.size(d, t); room = max(0, end - here) // 32 * 32
    for what, n in (("of no layer", "extra.weight"), ("of a layer", "blk.0.extra.weight"), ("of a layer too many", "blk.%d.%s" % (layers, kind)), ("of layer 254", "blk.254." + kind), ("of layer 255", "blk.255." + kind),
                    ("of layer 2^32", "blk.4294967296." + kind), ("of layer 2^64", "blk.18446744073709551616." + kind), ("of another part of the model", "v." + name), ("with no name", ""), ("of 64 letters", "x" * 64),
                    ("of 65536 letters", "x" * 65536), ("with a control character", "extra\x1b[2J"), ("with a used one's name and more", name + ".x")):
        yield what, add(n, d, t, None)
        yield what + ", twice", add(n, d, t, None) + add(n, [32], 0, None)
    n = "blk.0.extra.weight"
    for what, y in (("on a used one's end", off + here // 2 // 32 * 32), ("to the last byte", room), ("32 bytes past the end", room + 32), ("behind the end", end + 32), ("not on a line", off + 4), ("at 2^32", (1 << 32) + off),
                    ("at 2^63", (1 << 63) + off), ("32 before 2^64", (1 << 64) - 32), ("the header", (1 << 64) - g.data)):
        yield what, add(n, d, t, y)
    for what, y in (("no dimensions", []), ("a dimension of 0", [32, 0]), ("a width of 0", [0, 32]), ("a width of 1", [1, 32]), ("a width of 33", [33, 32]), ("four dimensions", [32, 1, 1, 1]), ("five dimensions", [32, 1, 1, 1, 1]),
                    ("2^31 dimensions", None), ("a product of 2^64", [1 << 32, 1 << 32]), ("a product of 2^64 and 32", [(1 << 59) + 1, 32]), ("a width of 2^63", [1 << 63, 1]), ("rows of 2^64 - 1", [32, (1 << 64) - 1])):
        for u in (0, t):
            yield "%s, type %d" % (what, u), add(n, y, u, None) if y is not None else add(n, [32], u, None) + [["tcount", n, 1 << 31]]
    for u in (4, 5, 31, 77, 255, 256 + t, (1 << 31) + t, (1 << 32) - 1):
        yield "of type %d" % u, add(n, d, u, None)
    # rows without end: the place is the file's last bytes, so that no wrong number in between ends a reader that goes on before it is out of the file
    last = max(0, end - 512) // 32 * 32; block = max(fuzz.TYPES[t][0], 32)
    yield "2^40 rows of a block and a half, type %d" % t, add(n, [block * 3 // 2, 1 << 40], t, last)
    for u in [*fuzz.TYPES, 16, 17, 18, 19, 22, 29, 41, 42]:
        yield "2^40 rows of 256, type %d" % u, add(n, [256, 1 << 40], u, last)
    # and a used one under a name that says the same number in another way
    for what, y in () if not name.startswith("blk.") else (("layer 00", "blk.00." + kind), ("layer +0", "blk.+0." + kind), ("layer 2^32", "blk.4294967296." + kind), ("layer ' 0'", "blk. 0." + kind)):
        yield "a used one as " + what, [["tname", name, y]]
        yield "a used one as %s, too" % what, add(y, d, t, None)


def header(g):
    for n in (0, 1, len(g.kv) - 1, len(g.kv) + 1, 1 << 16, 1 << 32, (1 << 32) + len(g.kv), (1 << 63) + len(g.kv), (1 << 64) - 1):
        yield "%d keys" % n, [["nk", n]]
    for n in (0, 1, len(g.tn) - 1, len(g.tn) + 1, 1 << 16, 1 << 32, (1 << 32) + len(g.tn), (1 << 63) + len(g.tn), (1 << 64) - 1):
        yield "%d tensors" % n, [["nt", n]]
    for n in (1, 32, 4096, (len(g.b) - g.data) // 2, len(g.b) - g.data, len(g.b) - g.data + 32, len(g.b) - 24, len(g.b) - 9):
        yield "%d bytes less" % n, [["cut", n]]


# Keys of which one has to go with the other: a reader that looks at the one alone never comes to its own limit for it
TOGETHER = (("expert_used_count", "expert_count"), ("attention.head_count_kv", "attention.head_count"), ("ssm.time_step_rank", "ssm.group_count"),
            ("attention.key_length", "attention.value_length", "rope.dimension_count"), ("attention.key_length_swa", "attention.value_length_swa", "rope.dimension_count_swa"))


def together(g):
    kv = dict(map(tuple, g.kv))
    for names in TOGETHER:
        names = [n for n in ("%s.%s" % (g.arch, k) for k in names) if n in kv and struct.unpack_from("<I", kv[n], 0)[0] == U32]
        for y in LADDER if len(names) > 1 else ():
            yield " and ".join(names), "%d fitted" % y, [["raw", n, pack(U32, y).hex()] for n in names] + [["fit"], ["again"]]


def drafts(g):
    """Layers for drafts come off the length of every list that has an entry for each layer: two of them, with each list in turn one
    number, empty or an entry long, and last with all lists as long as they have to be"""
    kv = dict(map(tuple, g.kv)); at = lambda k: "%s.%s" % (g.arch, k); more = at("nextn_predict_layers")
    n = int(fuzz.number(kv, g.arch, "block_count")); was = int(fuzz.number(kv, g.arch, "nextn_predict_layers"))
    lists = [k for k, v in kv.items() if k.startswith(g.arch + ".") and struct.unpack_from("<I", v, 0)[0] == ARR and struct.unpack_from("<Q", v, 8)[0] >= n > 1]
    if "cpu" not in keys.every().get((g.arch, "nextn_predict_layers"), ()):
        return
    if n:                                           # no layer is left for the model: no engine has anything to run
        yield more, "all layers", [["raw", more, pack(U32, n).hex()]]
        yield more, "the only layer", [["raw", at("block_count"), pack(U32, 1).hex()], ["raw", more, pack(U32, 1).hex()]]
    if not lists:
        return
    ops = [["raw", at("block_count"), pack(U32, n + 2).hex()], ["raw", more, pack(U32, was + 2).hex()]]
    for k in lists:
        v = kv[k]; e, = struct.unpack_from("<I", v, 4); ops.append(["raw", k, (v[:8] + struct.pack("<Q", n + 2) + v[16:16 + n * fuzz.SZ[e]] + bytes(2 * fuzz.SZ[e])).hex()])
    for k in lists:
        size = fuzz.SZ[struct.unpack_from("<I", kv[k], 4)[0]]; most = max(int.from_bytes(kv[k][16 + i * size:16 + (i + 1) * size], "little") for i in range(n))
        yield "%s with a shorter %s" % (more, k), "one number", ops + [["raw", k, (kv[k][4:8] + most.to_bytes(size, "little")).hex()]]
        for m in (0, 1):
            yield "%s with a shorter %s" % (more, k), "%d of %d" % (m, n + 2), ops + [["short", k, m]]
    yield more + " and a longer list each", "2 more", ops


def cases(g):
    """(what is changed, how, the changes for fuzz_gguf.apply)"""
    yield "file", "as it is", []
    for how, ops in header(g):
        yield "file", how, ops
    yield "file", "every tensor 16 bytes behind a line", [["behind", 16]]      # (the least that a GPU engine takes; --edges looks at the loads)
    if g.arch:
        yield "file", "the architecture's key last", [["last", "general.architecture"]]
        yield "file", "the keys in the opposite order", [["turn"]]
        for name in wanted(g):
            for how, ops in of_key(g, name):
                yield name, how, ops
            if any(k == name for k, _ in g.kv):
                yield name, "twice", [["dup", name]]
        yield from together(g)
        yield from drafts(g)
    for kind, x in kinds(g).items():
        for how, ops in of_tensor(g, x):
            yield "tensor " + kind, how, ops
    for how, ops in of_unused(g):
        yield "unused tensor", how, ops


class Bin:
    """an .asmbin file: a header of numbers at fixed places, whose names and places shared/constants.inc has"""
    def __init__(self, path):
        with open(path, "rb") as f:
            self.b = f.read()
        self.name = os.path.basename(path); self.v3 = struct.unpack_from("<I", self.b, 4)[0] == 3 and not struct.unpack_from("<Q", self.b, 88)[0]
        self.arch = "asmbin35" if self.v3 else "asmbin"

    def fields(self):
        """(name, place, bytes)"""
        text = keys.code("shared/constants.inc"); at = {}
        for name, place in re.findall(r"^%define HDR_(\w+)\s+(\d+)\s*$", text, re.M):
            if not name.startswith("FLAG") or name in ("FLAGS", "FLAGS2"):
                at[name] = int(place)
        old = {"Q4_MASK_V3"} | ({"Q4_MASK", "OFF_LM_HEAD"} if self.v3 else {n for n, p in at.items() if p >= 128})
        if len(at) < 40:
            raise SystemExit("cases.py: shared/constants.inc has %d numbers of an .asmbin header: there were 43" % len(at))
        out = [(n, p, 8 if n.startswith("OFF_") or n in ("LAYER_STRIDE", "FILE_SIZE", "LAYER_TYPE_MASK") else 4) for n, p in sorted(at.items()) if n not in old]
        u64 = lambda p: struct.unpack_from("<Q", self.b, p)[0]
        tok = u64(at["OFF_TOKENIZER"]); out += [("tokenizer %d" % i, tok + 8 * i, 8) for i in range(4)]
        tables = [tok + u64(tok + 8 * i) for i in range(4)]; vocab = struct.unpack_from("<I", self.b, at["VOCAB_SIZE"])[0]
        out += [("byte's token", tables[0], 4), ("token's place", tables[1] + 4, 4), ("last token's end", tables[1] + 4 * vocab, 4), ("merge's token", tables[3] + 8, 4)]
        if self.v3:
            out += [("layer 0 word %d" % i, u64(at["OFF_LAYER_TABLE"]) + 4 * i, 4) for i in range(2)]
            out += [("layer 0 slot %d" % i, u64(at["OFF_LAYER_TABLE"]) + 8 + 8 * i, 8) for i in range(16)]
        return out


class Marks(gate.Reader):
    """where the header's numbers stand; of a list of texts the first two lengths and the last one"""
    def values(self, t, n):
        if t != 8:
            return super().values(t, n)
        for i in range(n):
            keep = len(self.marks); skip = self.length(); self.at += skip
            if 2 <= i < n - 1:
                del self.marks[keep:]


class Numbers(Bin):
    """a GGUF file whose header gets every one of its numbers changed, one by one, where it stands: also those that no key and no tensor of
    cases() has, as a name's length, a value's type, how many entries a list says it has.  What each engine says of it goes by the gate alone
    (shared/model_rules.inc MR_GATE) and by what tie check says, not by accepted.txt"""
    def __init__(self, path):
        g = fuzz.Gguf(path); self.b, self.arch, self.name = g.b, g.arch, os.path.basename(path)

    def cases(self):
        yield "file", "as it is", []
        m = Marks(self.b, len(self.b), 0, gate.LIMIT["GATE_MAX_TENSORS"]); m.read()
        for at, size in m.marks:
            x = int.from_bytes(self.b[at:at + size], "little"); top = 1 << 8 * size
            for y in sorted({v % top for v in (*gate.NUMBERS[size], x - 32, x - 16, x - 1, x + 1, x + 8, x + 16, x + 32, 2 * x, x // 2)} - {x}):
                yield "number", "%d of %d at %d" % (y, size, at), [[at, y.to_bytes(size, "little").hex()]]

    def pick(self, how):
        """one of each kind: none, one more, one past 2^20 or 2^32, and the largest"""
        y, _, size, _, at = map(lambda s: int(s) if s.isdigit() else s, how.split(" ")); x = int.from_bytes(self.b[at:at + size], "little")
        return y in (0, x + 1, x - 16, 9, (1 << 20) + 1, (1 << 8 * size) - 1, 1 << 63, (1 << 32) + 1)


def cases_bin(g):
    yield "file", "as it is", []
    for n in (0, 4, 127, 128, 255, 256, len(g.b) // 2, len(g.b) - 64, len(g.b) - 1):
        yield "file", "%d bytes" % n, [["cut", n]]
    for name, at, size in g.fields():
        x = int.from_bytes(g.b[at:at + size], "little")
        for y in sorted(set(around(x, 8 * size)) | ({v for v in LADDER if v < 1 << 17} if size == 4 else {x + 64, x - 64, len(g.b), len(g.b) - 64, len(g.b) - 32}) - {x}):
            if y >= 0:
                yield name, "%d" % y, [[at, y.to_bytes(size, "little").hex()]]


def pick(what, how, g):
    """is a case in the part that runs for every change? One of the limits, one of 32 bits, one of 64, and what is short"""
    if what == "number":
        return g.pick(how)
    if what in ("file", "unused tensor") or " with a shorter " in what or how == "2 more" or g.arch.startswith("asmbin") or how in ("all layers", "the only layer", "none", "as other files have it", "2^20 + 1 bytes", "32 bytes past the end", "32 before 2^64", "at 2^63", "twice", "twice, in two places", "over another one"):
        return True
    m = re.fullmatch(r"(?:\[\d+\] = |dim \d is )?(\d+)( fitted)?", how)
    if m:
        n = int(m.group(1))
        if m.group(2):
            return n in (1, 8, 32, 256, 512, 2048, 4096, 8192, 32768, 32800, 65536, 1 << 20)
        return n in (0, 1, (1 << 32) - 1, (1 << 64) - 1) or n >> 31 == 1 or n >> 28 == 1 or n >> 24 == 1 or n >> 32 == 1 or n >> 59 == 1 or n >> 63 == 1 or n < 1 << 13
    return how.startswith(("2^32", "says 23", "says 46", "type 256", "bits 7f", "[0]", "0 of", "an array"))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        g = fuzz.Gguf(path); n, few = {}, 0
        for what, how, _ in cases(g):
            n[what.split(" ")[0]] = n.get(what.split(" ")[0], 0) + 1; few += pick(what, how, g)
        print("%-28s %6d cases, %5d of them for every change" % (g.name, sum(n.values()), few))
