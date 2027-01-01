#!/usr/bin/env python3
"""fuzz_gguf.py --x86 BIN --x86-35 BIN | --a64 BIN [--guard build/guard_run] [--seconds N] [--seed N] [--jobs N] [--keep DIR] FILE.gguf ...
fuzz_gguf.py ... --replay CASE.json|FOLDER ... FILE.gguf ...

A FILE without an architecture is a table of n-gram rows (--ple): FILE.gguf.ple goes with FILE.gguf, any other one with the qwen4exp files. A model file is hostile: the CPU engines on generated files with several faults at once. Every case takes one of the FILEs
(small ones, tests' generators write them) and changes it at one to six places: keys (numbers, types, lengths, arrays),
tensors (types, shapes, places), tokens, merges, token types, numbers in the weights, bytes, the end. In a part of the cases
the tensors' shapes are made to fit the changed keys (shared/model_rules.inc says which shape a tensor has to have), so that
the loader has nothing to refuse and the engine runs dimensions nobody made on purpose.

An engine may refuse a file with one line on stderr and status 1 or 2, or run it. It fails a case when it dies of a signal,
hangs, ends with another status, or prints a control character that came out of the file. With --guard (scripts/guard_run.c)
a read or write behind a memory block is a signal too.

--keep DIR gets a small JSON file per failure: the base file's name, the changes and the command line; --replay runs it.
A kept case can say what has to happen, for a fault that an engine can survive: "must": {"a64": "refuse", "x86": "run"}."""
import argparse, concurrent.futures as cf, json, os, random, re, resource, shlex, struct, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}
IN_35 = ("qwen35", "qwen35moe", "qwen3next", "qwen3moe", "qwen4exp")
TABLED = ("qwen4exp", "deepseek41")                                         # what runs with its table only
TYPES = {0: (32, 128), 1: (32, 64), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144),
         13: (256, 176), 14: (256, 210), 20: (32, 18), 21: (256, 110), 23: (256, 136), 30: (32, 64), 39: (32, 17), 40: (64, 36)}
INTS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 160, 192, 255, 256, 257, 320, 384, 511, 512, 513,
        1023, 1024, 2048, 4096, 8192, 10240, 20480, 32768, 65535, 65536, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF)
FLOATS = (0x7FC00000, 0xFFC00000, 0x7F800000, 0xFF800000, 0, 0x80000000, 1, 0x00800000, 0x7F7FFFFF, 0xBF800000, 0x3F800000, 0x358637BD, 0x49742400)
PROMPTS = ("Hello world, this is it", "", " ", "a", "\n\n  12345 \u00e9\u4e2d\U0001F600 don't", "<|im_start|>user <think> </s> [INST]", "x" * 700, "\u200b\u0301" * 40, "ab " * 150)


def rules():
    """tensor name behind blk.N. -> the shapes the rules give it: (weights per row, rows) in the rules' words, and whether they are deepseek41's
    alone (the programs ds_*), whose words mean other keys"""
    kind, shapes, ds, joins, part = {}, {}, False, [], {}
    for line in open(os.path.join(HERE, "../shared/model_rules.inc")):
        m = re.match(r'MR_(\w+)\s+(.*)', line)
        if not m or m.group(1) == "NOTE":
            continue
        op, a = m.group(1), [x.strip().strip('"') for x in m.group(2).split(",")]

        def add(k, w, r):
            shapes.setdefault(kind.get(k, k), []).append((w, r, ds)); part[k] = w, r
            for whole, upper, lower in joins:           # both halves in this program: the tensor that has them in one piece
                if k in (upper, lower) and upper in part and lower in part and part[upper][0] == part[lower][0]:
                    shapes.setdefault(kind[whole], []).append((w, "%s+%s" % (part[upper][1], part[lower][1]), ds))
        if op == "PROG":
            ds, part = a[0].startswith("ds_"), {}
        elif op == "JOIN":
            joins.append(a[:3])
        elif op == "KIND":
            kind[a[0]] = a[1]
        elif op in ("VEC", "FVEC"):
            add(a[0], a[1], None)
        elif op == "CONV":
            add(a[0], "4", a[1])
        elif op in ("F32M", "FMAT", "PARTS", "RUN", "F16M", "TRN", "FB", "TAB"):
            add(a[0], a[1], a[2])
        elif op == "MAT":
            for i in range(4, len(a), 2):
                add(a[i], a[1], a[i + 1])
        elif op == "ROWS":
            for i in range(3, len(a), 2):
                add(a[i], a[1], a[i + 1])
        elif op == "FUSED":
            add(a[2], a[1], "+".join(a[4::2]))
    return shapes


RULES = rules()


class Gguf:
    def __init__(self, path):
        self.name = os.path.basename(path); self.b = b = open(path, "rb").read(); self.o = 24; self.kv, self.tn = [], []
        _, nt, nk = struct.unpack_from("<IQQ", b, 4)
        for _ in range(nk):
            k = self.string(); at = self.o; self.skip(self.u32()); self.kv.append([k.decode(), b[at:self.o]])
        for _ in range(nt):
            n, d = self.string(), self.u32(); dims = list(struct.unpack_from("<%dQ" % d, b, self.o)); self.o += 8 * d
            t = self.u32(); off, = struct.unpack_from("<Q", b, self.o); self.o += 8; self.tn.append([n.decode(), dims, t, off])
        kv = dict(self.kv); self.align, = struct.unpack_from("<I", kv.get("general.alignment", b"\4\0\0\0\x20\0\0\0"), 4)
        self.data = self.o + -self.o % self.align; self.arch = kv.get("general.architecture", b"")[12:].decode()
        self.tokens = self.strings(kv["tokenizer.ggml.tokens"]) if "tokenizer.ggml.tokens" in kv else []; self.merges = self.strings(kv["tokenizer.ggml.merges"]) if "tokenizer.ggml.merges" in kv else None

    def u32(self):
        self.o += 4; return struct.unpack_from("<I", self.b, self.o - 4)[0]

    def string(self):
        n, = struct.unpack_from("<Q", self.b, self.o); self.o += 8 + n; return self.b[self.o - n:self.o]

    def skip(self, t):
        if t == 8:
            self.string()
        elif t == 9:
            e = self.u32(); n, = struct.unpack_from("<Q", self.b, self.o); self.o += 8
            if e in SZ:
                self.o += SZ[e] * n
            else:
                for _ in range(n):
                    self.skip(e)
        else:
            self.o += SZ[t]

    @staticmethod
    def strings(v):
        n, = struct.unpack_from("<Q", v, 8); o, out = 16, []
        for _ in range(n):
            l, = struct.unpack_from("<Q", v, o); out.append((o, l)); o += 8 + l
        return out


def number(kv, arch, name, default=0, layer=None):
    """a key's number; of an array the layer's entry, or the largest"""
    v = kv.get("%s.%s" % (arch, name))
    if v is None:
        return default
    t, = struct.unpack_from("<I", v, 0)
    if t == 9:
        e, = struct.unpack_from("<I", v, 4)
        x = struct.unpack_from("<%d%s" % ((len(v) - 16) // SZ[e], FMT[e]), v, 16) if e in FMT else ()
        return x[layer] if layer is not None and layer < len(x) else max(x, default=default)
    return struct.unpack_from("<" + FMT[t], v, 4)[0] if t in FMT and t != 6 else default


def widths(kv, arch, layer=None):
    """the rules' words for a file's keys: numbers, one dict per reading of a word that means two things"""
    n = lambda k, d=0: int(number(kv, arch, k, d, layer))
    dim, heads = n("embedding_length"), n("attention.head_count"); head = n("attention.key_length") or (dim // heads if heads else 0)
    if layer is not None and "%s.attention.sliding_window_pattern" % arch in kv and n("attention.sliding_window_pattern"):
        head = n("attention.key_length_swa") or head
    kvh = n("attention.head_count_kv", heads); e = n("expert_count"); f = n("expert_feed_forward_length") or n("feed_forward_length")
    st, grp, inner, dt = n("ssm.state_size"), n("ssm.group_count"), n("ssm.inner_size"), n("ssm.time_step_rank")
    hc, lr = n("hyper_connection.count"), n("hyper_connection.low_rank"); ikl, ih = n("attention.indexer.key_length"), n("attention.indexer.head_count")
    ple = n("embedding_length_per_layer_input"); w = dict(HEAD2=head // 2, PLEL=ple * n("block_count"), ONE=1, DIM=dim, HEADS=heads, HEAD=head, QDIM=heads * head, KVDIM=kvh * head, QG=2 * heads * head, HIDDEN=n("feed_forward_length") or n("expert_shared_feed_forward_length"),
             E=e, F=f, EF=e * f, E2F=2 * e * f, EDIM=e * dim, PLE=n("embedding_length_per_layer_input"), HCDIM=hc * dim, LR=lr, HC=hc, IKL=ikl, IQR=ih * ikl)
    if arch == "inkling2_loop":
        swa = layer is not None and n("attention.sliding_window_pattern"); rel = n("attention.relative_length")
        head = n("attention.key_length"); w.update(HEAD=head, QDIM=heads * head, KVDIM=kvh * head, REL=rel, RDIM=heads * rel, RANK=n("loop.gate_rank"), DIM2=2 * dim, DYN=4 * kvh, THREE=3, FOUR=4,
                                                   EXT=n("attention.sliding_window") if swa else n("attention.relative_extent"))
    if arch == "deepseek41":
        f = n("expert_feed_forward_length"); grp = n("attention.output_group_count"); ob = grp * n("attention.output_lora_rank")
        return [dict(w, HIDDEN=f, QLORA=n("attention.q_lora_rank"), OGK=heads * head // grp if grp else 0, OBK=ob, HCN=hc, HCM=hc * (hc + 2), HCK=hc * dim, THREE=3, KVM=head, IH=ih, IKM=ikl, IQM=ih * ikl,
                     EKK=(n("ple.ngram_size") - 1) * n("ple.heads_per_ngram") * ple, EKM=(hc + 1) * dim)]
    mamba = dict(w, INNER=inner, GROUPS=grp, GSIZE=inner // grp if grp else 0, SSMH=dt, CH=inner + 2 * grp * st, SINROWS=2 * inner + 2 * grp * st + dt)
    val = inner; delta = dict(w, LINH=dt, LINHD=inner // dt if dt else 0, VAL=val, CH=val + 2 * grp * st, CHVAL=2 * val + 2 * grp * st, LINH2=2 * dt)
    return [mamba, delta, dict(delta, HIDDEN=n("expert_shared_feed_forward_length")), dict(w, HIDDEN=f)]


def value(w, word):
    return 1 if word is None else sum(int(x) if x.isdigit() else w.get(x, -1 << 40) for x in word.split("+"))


def fit(g, kv, tn, other={}):
    """tn with the shapes that kv's numbers give, where the rules explain the base file's shapes. Where more than one
    rule does, other says which one a kind of tensor takes (0: the first)"""
    vocab = len(g.tokens); base = {t[0]: t[1] for t in g.tn}; out = []; was, now = dict(map(tuple, g.kv)), dict(map(tuple, kv)); memo = {}
    for name, dims, t, off in tn:
        d = base.get(name)
        if d is None or dims != d:
            out.append([name, dims, t, off]); continue
        short = re.sub(r"^blk\.\d+\.", "", name); cand = [(w, r) for w, r, ds in RULES.get(short, ()) if g.arch == "deepseek41" or not ds]
        if not name.startswith("blk."):
            cand = [("DIM", str(vocab)), ("DIM", None), ("HCDIM", None), ("HCDIM", "LR"), ("LR", "HCDIM"), ("HEAD2", None), ("DIM", "PLEL"), ("PLE", None), ("PLEL", str(vocab)), ("DIM", str(d[-1]))]
        rows = 1
        for x in d[1:]:
            rows *= x
        l = re.match(r"blk\.(\d+)\.", name); l = int(l.group(1)) if l else None
        if l not in memo:
            memo[l] = widths(was, g.arch, l), widths(now, g.arch, l)
        old, new = memo[l]; hit = []
        for o, n in zip(old, new):
            for w, r in cand:
                if value(o, w) == d[0] and value(o, r) == rows and value(n, w) >= 0 and value(n, r) >= 0:
                    x = [value(n, w)] + ([] if len(d) == 1 else [value(n, r)] if len(d) == 2 else [value(n, r) // n["E"] if n["E"] else 0, n["E"]])
                    hit += [x] if x not in hit else []
        if hit:
            dims = hit[other.get(short, 0) % len(hit)]
        if short == "ssm_norm.weight" and "%s.ssm.inner_size" % g.arch in now and g.arch not in IN_35:       # by group, a vector where there is one
            x = new[0]; dims = [x["GSIZE"], x["GROUPS"]] if x["GROUPS"] > 1 else [x["INNER"]]
        out.append([name, dims, t, off])
    return out


def size(dims, t):
    n = 1
    for x in dims:
        n *= x
    a, b = TYPES.get(t, (1, 4)); return n * b // a


ROOM = 1 << 16                                                              # what a change may add to the header of a file in place


def apply(g, ops, path, place=None):
    """write base file g with the changes ops to path. place (a dict, empty at first, for calls with one path): only what
    differs from the file of the call before is written, for a base file of a hundred megabytes in thousands of versions. One
    more key at the end, "general.room", then keeps the tensors at one place"""
    kv = [list(x) for x in g.kv]; tn = [[n, list(d), t, o] for n, d, t, o in g.tn]; nk = nt = None; cut = 0; flips = []; numbers = []; behind = 0; again = set()
    toks, mergs, types, counts = {}, {}, {}, {}
    find = lambda k: next((x for x in kv if x[0] == k), None)
    ten = lambda n: next((x for x in tn if x[0] == n), None)
    for op, *a in ops:
        if op == "num":                                                     # a number (or an array's numbers) of its own type
            x = find(a[0])
            if x:
                t, = struct.unpack_from("<I", x[1], 0)
                if t in FMT and t not in (6, 12):
                    x[1] = struct.pack("<I", t) + (a[1] % (1 << 8 * SZ[t])).to_bytes(SZ[t], "little")
        elif op == "bits":                                                  # a FLOAT32's bits
            x = find(a[0])
            if x:
                x[1] = struct.pack("<II", 6, a[1])
        elif op == "raw":                                                   # type and value as they are
            x = find(a[0])
            if x:
                x[1] = bytes.fromhex(a[1])
            else:
                kv.append([a[0], bytes.fromhex(a[1])])
        elif op == "elem":                                                  # an entry of an array of numbers
            x = find(a[0])
            if x and x[1][:4] == b"\x09\0\0\0":
                e, n = struct.unpack_from("<IQ", x[1], 4)
                if e in SZ and n:
                    at = 16 + a[1] % n * SZ[e]; x[1] = x[1][:at] + (a[2] % (1 << 8 * SZ[e])).to_bytes(SZ[e], "little") + x[1][at + SZ[e]:]
        elif op == "count":                                                 # an array's or string's length, its data as it is
            x = find(a[0])
            if x:
                at = 8 if x[1][:4] == b"\x09\0\0\0" else 4; x[1] = x[1][:at] + struct.pack("<Q", a[1] % (1 << 64)) + x[1][at + 8:]
        elif op == "short":                                                 # an array that ends after n entries
            x = find(a[0])
            if x and x[1][:4] == b"\x09\0\0\0":
                e, n = struct.unpack_from("<IQ", x[1], 4); n = min(n, a[1]); at = 16
                if e in SZ:
                    at += n * SZ[e]
                else:
                    for _ in range(n):
                        at += 8 + struct.unpack_from("<Q", x[1], at)[0]
                x[1] = x[1][:8] + struct.pack("<Q", n) + x[1][16:at]
        elif op == "del":
            kv = [x for x in kv if x[0] != a[0]]
        elif op == "dup":
            x = find(a[0]); kv += [list(x)] if x else []
        elif op in ("first", "more"):                                       # one more key of a name, in front or behind
            kv.insert(0 if op == "first" else len(kv), [a[0], bytes.fromhex(a[1])])
        elif op == "last":
            x = find(a[0])
            if x:
                kv.remove(x); kv.append(x)
        elif op == "turn":                                                  # the keys in the opposite order
            kv.reverse()
        elif op == "key":
            x = find(a[0])
            if x:
                x[0] = a[1]
        elif op == "nk":
            nk = a[0]
        elif op == "nt":
            nt = a[0]
        elif op == "tdel":
            tn = [x for x in tn if x[0] != a[0]]
        elif op == "tdup":
            x = ten(a[0]); tn += [[x[0], list(x[1]), x[2], x[3]]] if x else []
        elif op == "tadd":                                                  # one more, of another's shape and type, with a place of its own
            x = ten(a[1]); tn += [[a[0], list(x[1]), x[2], None]] if x else []
        elif op == "tnew":                                                  # a tensor of any numbers: name, dimensions, type, offset
            tn.append(list(a))
        elif op == "tcount":                                                # what a tensor says of how many dimensions it has
            counts[a[0]] = a[1]
        elif op == "tname":
            x = ten(a[0])
            if x:
                x[0] = a[1]
        elif op == "tdims":
            x = ten(a[0])
            if x:
                x[1] = a[1]
        elif op == "ttype":
            x = ten(a[0])
            if x:
                x[2] = a[1]
        elif op == "toff":
            x = ten(a[0])
            if x:
                x[3] = a[1]
        elif op == "behind":                                                # every tensor so many bytes later, and so its data
            behind = a[0]
        elif op == "tnum":                                                  # 32 bits in a tensor's data
            numbers.append(a)
        elif op == "fit":
            tn = fit(g, kv, tn, *a)
        elif op == "again":                                                 # every tensor that has grown gets a place of its own
            again.add(1)
        elif op == "tok":
            toks[a[0]] = bytes.fromhex(a[1]) * a[2]
        elif op == "merge":
            mergs[a[0]] = bytes.fromhex(a[1]) * a[2]
        elif op == "cut":
            cut = a[0]
        elif op == "flip":
            flips.append(a)
        else:
            raise ValueError(op)
    for key, new, was in (("tokenizer.ggml.tokens", toks, g.tokens), ("tokenizer.ggml.merges", mergs, g.merges)):
        x = find(key)
        if new and x and was and x[1] == dict(map(tuple, g.kv)).get(key):
            v, out, at = x[1], [], 0
            for i in sorted(i for i in new if i < len(was)):
                o, l = was[i]; out += [v[at:o], struct.pack("<Q", len(new[i])), new[i]]; at = o + 8 + l
            x[1] = b"".join(out) + v[at:]
    end = len(g.b) - g.data; base = {x[0]: x for x in g.tn}
    for x in tn:
        if x[3] is None:                                                    # (what has no size, or a made-up one, gets a place and no room)
            room = size(x[1], x[2]) if x[2] in TYPES and x[1] and all(0 < y < 1 << 64 for y in x[1]) else 32
            end += -end % 4096; x[3] = end; end += room if room < 1 << 30 else 32
    if again:
        for x in tn:
            if x[0] in base and x[3] == base[x[0]][3] and size(x[1], x[2]) > size(base[x[0]][1], base[x[0]][2]) and size(x[1], x[2]) < 1 << 33:
                end += -end % 4096; x[3] = end; end += size(x[1], x[2])
        if end > 3 << 30:                                                   # a model of that size is no bug
            raise OverflowError("a file of %d bytes" % end)
    if place is not None:
        kv.append(["general.room", struct.pack("<IQ", 8, 0)])
    h = [b"GGUF", struct.pack("<IQQ", 3, (len(tn) if nt is None else nt) % (1 << 64), (len(kv) if nk is None else nk) % (1 << 64))]
    for k, v in kv:
        k = k.encode("utf-8", "surrogateescape"); h += [struct.pack("<Q", len(k)), k, v]
    for n, d, t, o in tn:
        name = n; n = n.encode("utf-8", "surrogateescape"); h += [struct.pack("<QI", 0, 0)[:0], struct.pack("<Q", len(n)), n, struct.pack("<I%dQIQ" % len(d), counts.get(name, len(d)), *(x % (1 << 64) for x in d), t, (o + behind) % (1 << 64))]
    room = g.data + ROOM - sum(map(len, h))
    if place is not None and room >= 0:
        h[3 * len(kv) + 1] = struct.pack("<IQ", 8, room) + b"-" * room
    h = b"".join(h); h += b"\0" * (-len(h) % g.align + behind)
    old = place is not None and place.get("g") is g and place["head"] == len(h) and place["path"] == path
    if place is not None:
        whole = len(h) + len(g.b) - g.data
        place.update(g=g, path=path, head=len(h), spots=place["spots"] if old else [], whole=whole)
    with open(path, "r+b" if old else "wb") as f:
        f.write(h)
        if old:                                                             # what the file before had of its own
            was = f.seek(0, 2); data = memoryview(g.b)[g.data:]
            if was < whole:
                was = max(was, len(h)); f.seek(was); f.write(data[was - len(h):])
            f.truncate(whole)
            for at in place["spots"]:
                if at < whole:
                    f.seek(at); f.write(data[at - len(h):at - len(h) + 4])
            place["spots"] = []
        else:
            f.write(memoryview(g.b)[g.data:])
        if end > len(g.b) - g.data:
            f.truncate(len(h) + end)
        for name, at, bits in numbers:
            x = next((x for x in tn if x[0] == name), None)
            if x and size(x[1], x[2]) >= 4 and x[3] < end:
                at = len(h) + x[3] + at % (size(x[1], x[2]) // 4) * 4; f.seek(at); f.write(struct.pack("<I", bits))
                if place is not None:
                    place["spots"].append(at)
        for at, byte in flips:
            f.seek(at % len(h)); f.write(bytes([byte]))
        if cut:
            f.truncate(max(8, len(h) + end - cut if cut < len(h) + end else 8))


def sound(g, rnd):
    """changes that give a model whose numbers fit together, as odd as the engines' limits allow: what a loader takes"""
    kv = dict(map(tuple, g.kv)); a = g.arch + "."; have = lambda k: a + k in kv; ops = []; n = lambda k: int(number(kv, g.arch, k))
    pick = lambda *x: rnd.choice(x)

    def put(k, y):
        if have(k):
            v = kv[a + k]
            if v[:4] == b"\x09\0\0\0":                                     # an array: every entry that is not 0
                e, c = struct.unpack_from("<IQ", v, 4); old = struct.unpack_from("<%d%s" % (c, FMT[e]), v, 16)
                ops.append(["raw", a + k, (v[:16] + struct.pack("<%d%s" % (c, FMT[e]), *(y if x else 0 for x in old))).hex()])
            else:
                ops.append(["num", a + k, y])
    block = 256 if any(t[2] in (10, 11, 12, 13, 14, 21, 23) for t in g.tn) and rnd.random() < 0.8 else 32
    few = lambda: rnd.random() < 0.45                                       # not every number of a case is new
    if g.arch == "deepseek41":
        if few():
            put("embedding_length", 32 * pick(1, 2, 3, 4, 5, 8, 16))
        if few():
            hd = 32 * pick(1, 2, 3, 4, 8, 16); h = pick(1, 2, 4, 8, 16, 64); put("attention.key_length", hd); put("attention.value_length", hd); put("attention.head_count", h)
            put("attention.output_group_count", pick(*(x for x in (1, 2, 4, 8, 64) if h * hd % (32 * x) == 0)))
            ikl = 32 * pick(*(x for x in (1, 2, 4, 8) if 9 * x <= hd)); put("attention.indexer.key_length", ikl); put("rope.dimension_count", 16 * pick(*(x for x in (1, 2, 3, 4, 8, 16) if 16 * x <= min(hd, ikl))))
        if few():
            put("attention.q_lora_rank", 32 * pick(1, 2, 3, 8, 32)); put("attention.output_lora_rank", 32 * pick(1, 2, 3, 8)); put("attention.indexer.head_count", pick(1, 2, 3, 8, 64))
        if few():
            put("attention.sliding_window", pick(1, 2, 3, 31, 32, 33, 128, 1024)); put("attention.indexer.top_k", pick(1, 2, 7, 33, 512, 4096))
            put("attention.indexer.candidate_top_k_blocks", pick(1, 2, 300)); put("attention.indexer.candidate_block_size", pick(1, 2, 3, 8, 1000))
        if few():
            e = pick(1, 2, 3, 8, 17, 64, 384); put("expert_count", e); put("expert_used_count", rnd.randint(1, min(e, 16))); put("expert_feed_forward_length", 32 * pick(1, 2, 3, 8, 33, 72))
        if few():
            put("context_length", pick(1, 2, 63, 64, 65, 300, 4096, 1 << 20)); put("hyper_connection.sinkhorn_iterations", pick(1, 2, 64))
        if few():                                                           # the lists: which layers make rows, how many tokens each, who chooses
            r = pick(1, 2, 3, 5, 16); ops.extend(["elem", a + "attention.compress_ratios", i, r] for i in range(n("block_count")) if rnd.random() < 0.5)
            ops.append(["elem", a + pick("attention.kv_source_layers", "attention.indexer.source_layers", "ple.layers"), rnd.randrange(4), rnd.randrange(n("block_count"))])
        return ops + [["fit"], ["again"]]
    if few() and have("attention.key_length"):
        put("embedding_length", block * pick(1, 1, 2, 3, 4, 5, 8, 12))
    if few():
        put("feed_forward_length", block * pick(1, 2, 3, 7, 16, 33))
    if few():
        kvh = pick(1, 1, 2, 3, 4, 8); h = kvh * pick(1, 2, 3, 4, 6, 8); put("attention.head_count_kv", kvh); put("attention.head_count", h)
        if not have("attention.key_length"):
            put("embedding_length", h * 32 * pick(1, 2, 3, 4) * (block // 32 if rnd.random() < 0.5 else 1))
    if few():
        hd = 32 * pick(1, 2, 3, 4, 4, 5, 6, 8, 16); put("attention.key_length", hd); put("attention.value_length", hd); put("rope.dimension_count", hd if g.arch in ("gemma4", "muse-glimmer") else min(hd, 16 * pick(1, 2, 4, 8, 16)))
        if have("attention.key_length_swa"):
            sw = hd // pick(1, 1, 2) & ~31 or 32; put("attention.key_length_swa", sw); put("attention.value_length_swa", sw); put("rope.dimension_count_swa", sw)
    if g.arch in ("granitehybrid", "nemotron_h", "nemotron_h_moe"):
        if few():
            grp = pick(1, 1, 2, 4, 8); h = grp * pick(1, 2, 3, 4, 8); w = pick(16, 32, 48, 64, 80, 128); w = w if h // grp * w % 32 == 0 else 32
            put("ssm.group_count", grp); put("ssm.time_step_rank", h); put("ssm.inner_size", h * w); put("ssm.state_size", 16 * pick(1, 2, 3, 8, 16))
    elif have("ssm.group_count") and few():
        grp = pick(1, 1, 2, 3, 4, 8); h = grp * pick(1, 2, 3, 4); put("ssm.group_count", grp); put("ssm.time_step_rank", h); put("ssm.inner_size", 128 * h)
    if have("expert_count") and n("expert_count") and few():
        e = pick(1, 2, 3, 8, 16, 17, 64, 255, 256); put("expert_count", e); put("expert_used_count", pick(1, min(e, 16), min(e, 16), rnd.randint(1, min(e, 16))))
    if have("expert_feed_forward_length") and few():
        put("expert_feed_forward_length", 256 * pick(1, 2, 4, 8) if g.arch in IN_35 or block == 256 else 32 * pick(1, 2, 3, 8, 33, 64, 128))
    if few():
        put("expert_shared_feed_forward_length", block * pick(1, 2, 3, 8, 33))
    if g.arch == "qwen4exp" and few():
        put("hyper_connection.count", pick(2, 3, 4, 8)); put("hyper_connection.low_rank", 32 * pick(1, 2, 4, 8, 24)); ikl = 32 * pick(1, 2, 4, 8); put("attention.indexer.key_length", ikl); put("attention.indexer.head_count", pick(1, 2, 4, 16))
    if g.arch == "inkling2_loop":
        put("rope.dimension_count", 0)
        if few():
            r_ = 8 * pick(1, 2, 3, 4, 8); put("attention.relative_length", r_); put("loop.gate_rank", pick(1, 2, 7, 16, 64, 255, 256))
        if few():
            put("attention.relative_extent", pick(1, 2, 7, 8, 9, 40, 1024, 5000)); put("attention.sliding_window", pick(1, 2, 7, 8, 9, 40, 1024))
        if few():
            nl = n("block_count"); b = pick(1, 2, 3, 4, 8); st = b * rnd.randrange(0, (nl - 1) // b + 1); put("attn_res.block_size", b); put("loop.start", st); put("loop.end", rnd.randrange(st + 1, nl + 1)); put("loop.count", pick(1, 2, 3, 15))
        if few():
            put("expert_feed_forward_length", 64 * pick(1, 2, 3, 16, 33, 64)); e = pick(1, 2, 3, 8, 33, 64, 257, 512); put("expert_count", e); put("expert_used_count", min(e, pick(1, 2, 16, 32)))
        if few():
            put("embedding_length", 64 * pick(1, 2, 3, 5, 8, 12))
    if few():
        put("context_length", pick(1, 2, 63, 64, 65, 300, 4096, 1 << 20)); put("attention.sliding_window", pick(1, 2, 3, 64, 1024))
        if not any(v[:4] == b"\x09\0\0\0" and k.startswith(a) for k, v in g.kv):
            put("block_count", max(1, n("block_count") - pick(0, 0, 1, 2)))
    if rnd.random() < 0.4:                                                  # other types, a kind of tensor at a time
        kinds = sorted({re.sub(r"^blk\.\d+\.", "", t[0]) for t in g.tn if len(t[1]) > 1 and t[1][0] >= 32})
        for k in rnd.sample(kinds, min(len(kinds), pick(1, 2, 4))):
            t = pick(0, 1, 2, 6, 7, 8, 8, 12, 12, 13, 14, 23, 30); some = pick(0, 0, 1)
            ops += [["ttype", x[0], t] for x in g.tn if x[0].endswith("." + k) or x[0] == k for _ in range(1) if not some or rnd.random() < 0.5]
    return ops + [["fit"], ["again"]]


# the numbers of a file that sizes are made of
WIDTHS = ("embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
          "attention.key_length_swa", "attention.value_length_swa", "block_count", "embedding_length_per_layer_input", "expert_count", "expert_used_count",
          "expert_feed_forward_length", "expert_shared_feed_forward_length", "hyper_connection.count", "hyper_connection.low_rank", "attention.indexer.head_count",
          "attention.indexer.key_length", "attention.indexer.top_k", "ssm.inner_size", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.conv_kernel",
          "attention.relative_length", "attention.relative_extent", "attention.sliding_window", "attn_res.block_size", "loop.count", "rope.dimension_count",
          "ple.ngram_size", "ple.heads_per_ngram", "context_length")
WIDE = 0.1                                                                  # so many of the cases are products (--products: all)
BYTES = 3 << 29                                                             # of a file of products, at most


def products(g, rnd):
    """one of those numbers, or two or three, so that a product of it and others of the file is about as large as a buffer, or a little
    larger: what is held to a limit number by number may still be too much together. The tensors fit"""
    vals = {k: struct.unpack_from("<I", v, 4)[0] for k, v in g.kv if v[:4] in (b"\4\0\0\0", b"\5\0\0\0")}
    own = [k for k in vals if k[len(g.arch) + 1:] in WIDTHS and k.startswith(g.arch + ".")]
    wide, few = [k for k in own if vals[k] >= 32], [k for k in own if 1 < vals[k] <= 64]
    for _ in range(40):
        ops = []; now = dict(vals); step = rnd.choice((1, 32, 32, 32, 64, 256)); left = 1 << rnd.choice((12, 13, 14, 15, 15, 15, 16, 17))
        if rnd.random() < 0.7 and wide and few:                             # a width, and how many there are of it in the file as it is
            some = [rnd.choice(wide)]; left //= vals[rnd.choice(few)]
        else:
            some = rnd.sample(own, min(len(own), rnd.choice((1, 2, 2, 3))))
        for i, k in enumerate(some):
            x = left if i + 1 == len(some) else 1 << rnd.randrange(9)
            x = max(step, x // step * step + rnd.choice((-step, 0, step, step, step, 8 * step))); left = max(1, left // x); now[k] = x; ops.append(["num", k, x])
        kv = [[k, struct.pack("<II", struct.unpack_from("<I", v)[0], now[k]) if k in now else v] for k, v in g.kv]
        tn = fit(g, kv, g.tn)
        if rnd.random() < 0.7:                                              # and one kind of matrix in another type: it goes another way
            kind = rnd.choice([t[0] for t in tn if len(t[1]) > 1]).split(".")[-2]; new = rnd.choice((0, 0, 0, 1, 2, 6, 8, 12, 14))
            tn = [[n, d, new, o] if n.split(".")[-2:-1] == [kind] and len(d) > 1 else [n, d, t, o] for n, d, t, o in tn]
            ops += [["ttype", t[0], new] for t in tn if t[0].split(".")[-2:-1] == [kind] and len(t[1]) > 1]
        if sum(size(t[1], t[2]) for t in tn) < BYTES:
            return ops + [["fit"], ["again"]]
    return [["fit"], ["again"]]


def mutate(g, rnd):
    """the changes of one case"""
    if g.arch and rnd.random() < WIDE:
        return products(g, rnd)
    if g.arch and rnd.random() < 0.4:
        ops = sound(g, rnd)
        return ops if rnd.random() < 0.7 else ops + [["tnum", rnd.choice(g.tn)[0], rnd.randrange(1 << 24), rnd.choice(FLOATS)] for _ in range(rnd.choice((1, 20)))]
    ops = []; keys = [k for k, _ in g.kv]; own = [k for k in keys if k.startswith(g.arch + ".")]; tensors = [t[0] for t in g.tn]; kinds = dict((k, struct.unpack_from("<I", v, 0)[0]) for k, v in g.kv)
    vals = {k: struct.unpack_from("<I", v, 4)[0] for k, v in g.kv if kinds[k] in (4, 5)}; shape = rnd.random() < 0.45
    text = lambda: rnd.choice([b"", b"\0", b"\x1b[2J", b"a", b"\xff", b" ", b"\xe2\x96\x81", b"\xc4\xa0", b"\n", bytes(rnd.randrange(256) for _ in range(rnd.randrange(1, 9)))])

    def num(k):
        x = vals.get(k, 1)
        if shape and rnd.random() < 0.7:                                    # one that a model could have
            return rnd.choice((x * 2, x * 3, x * 4, max(1, x // 2), max(1, x // 4), x + 32, x + 64, x + 256, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 320, 384, 512, 768, 1024, 2048))
        return max(0, rnd.choice([rnd.choice(INTS), x + rnd.choice((-1, 1, 32, -32, 16, 256)), x * rnd.choice((2, 3)), x // 2, x // 4])) & 0xFFFFFFFF
    if shape:
        ints = [k for k in own if k in vals and "context" not in k]
        for k in rnd.sample(ints, min(len(ints), rnd.choice((1, 1, 2, 2, 3)))):
            y = num(k); ops.append(["num", k, y if y < 1 << 17 or rnd.random() < 0.1 else y & 1023])
        ops += [["fit"], ["again"]]
    if rnd.random() < 0.04:                                                 # the architecture twice
        a = rnd.choice(sorted({"qwen3", "qwen35", "qwen35moe", "qwen3next", "qwen3moe", "qwen4exp", "llama", "qwen2", "granite", "phi3", "gemma4", "muse-glimmer", "gpt-oss", "deepseek41", "granitehybrid", "nemotron_h", "nemotron_h_moe", "inkling2_loop"}))
        ops.append(["first" if rnd.random() < 0.5 else "more", "general.architecture", (struct.pack("<IQ", 8, len(a)) + a.encode()).hex()])
    for _ in range(rnd.choice((0, 0, 1, 2)) if shape else rnd.choice((1, 1, 2, 2, 3, 4, 6))):
        r = rnd.random()
        if r < 0.22:
            k = rnd.choice(own * 2 + keys); t = kinds[k]
            if t == 6:
                ops.append(["bits", k, rnd.choice(FLOATS) if rnd.random() < 0.8 else rnd.getrandbits(32)])
            elif t == 9 and k not in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges"):
                ops.append(["elem", k, rnd.randrange(1 << 20), rnd.choice(INTS)])
            else:
                ops.append(["num", k, num(k)])
        elif r < 0.30:
            k = rnd.choice(keys); q = rnd.random()
            ops.append(["del", k] if q < 0.3 else ["dup", k] if q < 0.45 else ["last", k] if q < 0.6 else ["short", k, rnd.choice((0, 1, 2, 255, 256, 1000, 100000))] if q < 0.8 else
                       ["count", k, rnd.choice((0, 1, 1 << 20, (1 << 20) + 1, 1 << 32, 1 << 61, 1 << 62, (1 << 64) - 1, (1 << 64) - 8, 1 << 63))])
        elif r < 0.36:
            k = rnd.choice(keys); t = rnd.choice(list(FMT) + [8, 9, 13, 255])
            v = struct.pack("<I", t) + (struct.pack("<Q", 3) + b"\x1b[m" if t == 8 else struct.pack("<IQ", rnd.choice((4, 5, 8, 9, 7, 11)), 0) if t == 9 else bytes(SZ.get(t, 4)))
            ops.append(["raw", k, v.hex()])
        elif r < 0.50:
            t = rnd.choice(g.tn); d = list(t[1]); i = rnd.randrange(len(d)); q = rnd.random()
            d[i] = rnd.choice(INTS + ((1 << 32), (1 << 61), (1 << 62), (1 << 63), (1 << 64) - 1, d[i] + 1, d[i] - 1, d[i] + 32, d[i] * 2, d[i] // 2))
            if q < 0.1:
                d = d + [rnd.choice((0, 1, 2, 1 << 62))] * rnd.randrange(1, 9)
            elif q < 0.2:
                d = [1] * 4 if q < 0.12 else [d[-1]] + d[:-1] if len(d) > 1 else []
            elif q < 0.35 and len(d) > 1:                                   # the same number of weights in another shape
                d = [t[1][0] * 2, t[1][1] // 2] + t[1][2:] if t[1][1] % 2 == 0 else [t[1][0] * t[1][1]] + t[1][2:]
            ops.append(["tdims", t[0], d])
        elif r < 0.58:
            ops.append(["ttype", rnd.choice(tensors), rnd.choice(list(TYPES) + [4, 5, 9, 15, 24, 26, 27, 28, 40, 255, 0xFFFFFFFF])]); ops += [["again"]] if rnd.random() < 0.6 else []
        elif r < 0.66:
            t = rnd.choice(g.tn); end = len(g.b) - g.data
            ops.append(["toff", t[0], rnd.choice((0, 1, 4, 32, t[3] + 4, t[3] + 32, max(0, t[3] - 32), end, end - 32, end - size(t[1], t[2]), end - size(t[1], t[2]) + 32, 1 << 32, 1 << 62, (1 << 64) - 32,
                                                      (1 << 64) - g.data, rnd.choice(g.tn)[3]))])
        elif r < 0.70:
            t = rnd.choice(tensors); q = rnd.random()
            ops.append(["tdel", t] if q < 0.4 else ["tdup", t] if q < 0.6 else ["tname", t, rnd.choice((rnd.choice(tensors), "", "blk.", "blk.999999999999.attn_q.weight", "blk.-1.attn_q.weight", t + "\x1b[2J", "\x1b]0;x\x07", "A" * 300,
                       re.sub(r"\.\d+\.", ".%d." % rnd.choice((0, 1, 9, 63, 255, 256, 4294967296)), t)))])
        elif r < 0.80 and g.tokens:
            for _ in range(rnd.choice((1, 1, 4, 300))):
                i = rnd.choice((rnd.randrange(300), rnd.randrange(len(g.tokens)), len(g.tokens) - 1 - rnd.randrange(min(300, len(g.tokens)))))
                ops.append(["tok", i, text().hex(), rnd.choice((1, 1, 1, 2, 40, 300, 5000, 100000)) if len(ops) < 20 else 1])
        elif r < 0.84 and g.merges:
            for _ in range(rnd.choice((1, 1, 4))):
                q = rnd.random(); i = rnd.randrange(len(g.tokens)); tok = g.tokens[i]; v = dict(map(tuple, g.kv))["tokenizer.ggml.tokens"]
                ops.append(["merge", rnd.randrange(len(g.merges)), (text() + b" " + text() if q < 0.7 else v[tok[0] + 8:tok[0] + 8 + tok[1]]).hex(), 1])
        elif r < 0.88 and g.tokens:
            k = "tokenizer.ggml.token_type" if rnd.random() < 0.7 or "tokenizer.ggml.scores" not in keys else "tokenizer.ggml.scores"
            ops += [["elem", k, rnd.randrange(1 << 20), rnd.choice((0, 1, 2, 3, 4, 5, 6, 7, 0xFFFFFFFF, 0x7FC00000))] for _ in range(rnd.choice((1, 5, 50)))]
        elif r < 0.94:
            ops += [["tnum", rnd.choice(tensors), rnd.randrange(1 << 24), rnd.choice(FLOATS)] for _ in range(rnd.choice((1, 3, 20)))]
        elif r < 0.96:
            ops.append(["cut", rnd.choice((1, 32, 4096, rnd.randrange(1, len(g.b))))])
        elif r < 0.98:
            ops += [["flip", rnd.choice((rnd.randrange(24), rnd.randrange(4000), rnd.randrange(1 << 40))), rnd.randrange(256)] for _ in range(rnd.choice((1, 2, 8)))]
        else:
            ops.append([rnd.choice(("nk", "nt")), rnd.choice((0, 1, len(g.kv) - 1, len(g.kv) + 1, len(g.tn) - 1, len(g.tn) + 1, 1 << 20, 1 << 32, 1 << 61, (1 << 64) - 1))])
    return ops


def refit(ops, rc, err):
    """an engine refused a tensor's shape: the changes with the next rule that explains the base file's -> changes, are they others"""
    m = rc not in (0, "hang") and re.search(rb"^error: GGUF tensor (?:blk\.\d+\.)?(\S+) does not have the shape", err, re.M)
    i = next((i for i, o in enumerate(ops) if o[0] == "fit"), None)
    if not m or i is None:
        return ops, False
    kind = m.group(1).decode(); other = dict(ops[i][1]) if len(ops[i]) > 1 else {}
    if other.get(kind, 0) > 3:
        return ops, False
    other[kind] = other.get(kind, 0) + 1
    return ops[:i] + [["fit", other]] + ops[i + 1:], True


def options(rnd):
    a = ["-t", rnd.choice(("1", "2", "3")), "-n", rnd.choice(("1", "3", "8")), "-c", rnd.choice(("1", "64", "512", "2048"))]
    a += rnd.choice(([], [], ["--raw"], ["--think"], ["--no-think"])) + rnd.choice(([], [], ["--exact"], ["--fast"], ["--fast-native"], ["--fast", "--kv", "q8"], ["--kv", "f16"], ["--kv", "q8"]))
    a += rnd.choice(([], [], ["--temp", "1", "--topp", "0.9"], ["--no-batch-prompt"]))
    return a + (["--tokens", rnd.choice(("0", "1,2,3", ",".join(str(i % 250) for i in range(100))))] if rnd.random() < 0.15 else ["-p", rnd.choice(PROMPTS)])


def run(cmd, seconds, env=None, cwd=None):
    lim = lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=lim, env=env, cwd=cwd)
    try:
        out, err = p.communicate(timeout=seconds); rc = p.returncode
    except subprocess.TimeoutExpired:
        p.kill(); out, err = p.communicate(); rc = "hang"
    return rc, out, err


def judge(rc, out, err):
    """what is wrong with an answer, or None"""
    if rc == "hang":
        return "hangs"
    guard = re.search(rb"guard_run: signal.*", err)
    if guard:
        return re.sub(r"0x7[0-9a-f]{8,}", "0x7..", guard.group(0).decode())
    zone = re.search(rb"guard_run: written behind the end of (\S+?):", err)
    if zone:
        return "written behind the end of %s" % zone.group(1).decode()
    if rc < 0 or rc > 128:
        return "dies of signal %d" % (-rc if rc < 0 else rc - 128)
    line = [x for x in err.split(b"\n") if x.startswith(b"error")]
    if rc and not line:
        return "status %d without a line" % rc
    odd = [x for x in err.replace(b"\xc2\xb7", b".").split(b"\n") if any(c < 32 and c != 9 or c > 126 for c in x)]
    if odd:
        return "a control character on stderr: %r" % odd[0][:120]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x86"); ap.add_argument("--x86-35"); ap.add_argument("--a64"); ap.add_argument("--run", default="", help="a command before the engine (qemu)")
    ap.add_argument("--guard", help="and PROGRAM.zones beside an engine: what redzones.py --list wrote"); ap.add_argument("--products", action="store_true"); ap.add_argument("--slack", default="0"); ap.add_argument("--seconds", type=float, default=600); ap.add_argument("--seed", type=int); ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--keep"); ap.add_argument("--replay", action="append", default=[], help="a kept case, or a folder of them"); ap.add_argument("--timeout", type=float, default=60); ap.add_argument("--tmp")
    ap.add_argument("-v", action="store_true"); ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    if args.products:
        global WIDE
        WIDE = 1
    if bool(args.a64) == bool(args.x86):
        ap.error("give --a64, or --x86 and --x86-35")
    every = [Gguf(f) for f in args.files]; base = [g for g in every if g.arch]; tables = [g for g in every if not g.arch]; seed = args.seed if args.seed is not None else int(time.time())
    own = {g.name: [t for t in tables if t.name == g.name + ".ple"] or [t for t in tables if not t.name.endswith(".ple")] for g in base if g.arch in TABLED}
    if not all(own.values()):
        ap.error("a qwen4exp or deepseek41 file needs its table (a file without an architecture): without it the engines refuse every case")
    prefix = ([args.guard, "-s", args.slack] if args.guard else []) + shlex.split(args.run); lock = threading.Lock(); seen, stats = {}, {}
    if args.keep:
        os.makedirs(args.keep, exist_ok=True)

    def engine(g):
        return args.a64 or (args.x86_35 if g.arch in IN_35 else args.x86)

    def one(tmp, g, ops, opt, name, t=None, tops=()):
        p = os.path.join(tmp, name + ".gguf"); q = os.path.join(tmp, name + "-table.gguf")
        try:
            apply(g, ops, p)
            if t:
                apply(t, tops, q)
            cmd = prefix[:1] + (["-z", engine(g) + ".zones"] if args.guard and os.path.exists(engine(g) + ".zones") else []) + prefix[1:] + [engine(g), "-m", p] + (["--ple", q] if t else []) + opt
            rc, out, err = run(cmd, args.timeout)
            if rc == "hang":                                                # or only slow, on a machine with much to do
                rc, out, err = run(cmd, 10 * args.timeout)
        finally:
            for f in (p, q):
                if os.path.exists(f):
                    os.unlink(f)
        return rc, out, err, judge(rc, out, err)
    bad = 0
    with tempfile.TemporaryDirectory(prefix="fuzz-gguf-", dir=args.tmp) as tmp:
        if args.replay:
            by = {g.name: g for g in every}
            cases = [f for r in args.replay for f in (sorted(os.path.join(r, x) for x in os.listdir(r) if x.endswith(".json")) if os.path.isdir(r) else [r])]
            for f in cases:
                c = json.load(open(f))
                need = [x for x in (c["file"], c.get("table")) if x and x not in by]
                if need:
                    print("FAIL  %s: its file %s is not given" % (f, need[0])); bad += 1; continue
                rc, out, err, why = one(tmp, by[c["file"]], c["ops"], c["options"], "r", by.get(c.get("table")), c.get("table_ops", ()))
                line = [x for x in err.decode("latin1").split("\n") if x.startswith("error")]; must = c.get("must", {}).get("a64" if args.a64 else "x86")
                ran = rc == 0 or line and line[-1] == "error: the model's output is not finite"          # a file of zeros: read whole and calculated
                if not why and must and must != ("run" if ran else "refuse"):
                    why = "has to %s: %s" % (must, line[0] if line else "it runs")
                bad += why is not None
                print("%s %s: %s" % ("FAIL " if why else "ok   ", os.path.basename(f), why or (line[0] if line else "it runs")))
            print("fuzz_gguf: %d failure(s) in %d kept cases" % (bad, len(cases))); return bad != 0
        t0 = time.time(); n = [0]

        def worker(w):
            rnd = random.Random(seed * 1000 + w)
            while time.time() - t0 < args.seconds:
                g = rnd.choice(base); ops, opt = mutate(g, rnd), options(rnd); t, tops = None, []
                if g.arch in TABLED:                                         # its table's file, or both
                    t = rnd.choice(own[g.name]); q = rnd.random(); tops = mutate(t, rnd) if q < 0.8 else []; ops = ops if q > 0.6 else []
                try:
                    for _ in range(12):
                        rc, out, err, why = one(tmp, g, ops, opt, "w%d" % w, t, tops)
                        ops, again = refit(ops, rc, err)
                        if not again:
                            break
                except (struct.error, OverflowError, OSError) as e:
                    if args.v:
                        print("skipped", e, ops[:4])
                    continue
                with lock:
                    n[0] += 1; k = (g.name, "runs" if rc == 0 else "refused"); stats[k] = stats.get(k, 0) + 1
                    if not why:
                        continue
                    key = (g.arch, re.sub(r"address .*?,|\d+ bytes|block of \d+", "", why)); seen[key] = seen.get(key, 0) + 1
                    if seen[key] > 3:
                        continue
                    c = dict(file=g.name, arch=g.arch, why=why, options=opt, ops=ops, **(dict(table=t.name, table_ops=tops) if t else {})); short = json.dumps(ops + tops)
                    print("FAIL  %s: %s\n      %s\n      %s" % (g.name, why, short if len(short) < 700 else short[:700] + " ...", " ".join(shlex.quote(x) for x in opt)[:200]), flush=True)
                    if args.keep:
                        json.dump(c, open(os.path.join(args.keep, "%s-%d-%d.json" % (g.arch, seed, n[0])), "w"))
        with cf.ThreadPoolExecutor(args.jobs) as ex:
            for f in [ex.submit(worker, w) for w in range(args.jobs)]:
                f.result()
        for g in base:
            print("      %-26s refused %6d, runs %6d" % (g.name, stats.get((g.name, "refused"), 0), stats.get((g.name, "runs"), 0)))
        print("fuzz_gguf: %d kinds of failure in %d cases, seed %d" % (len(seen), n[0], seed))
        for (a, why), k in sorted(seen.items(), key=lambda x: -x[1]):
            print("      %6d  %s: %s" % (k, a, why))
    return len(seen) != 0


if __name__ == "__main__":
    sys.exit(main())
