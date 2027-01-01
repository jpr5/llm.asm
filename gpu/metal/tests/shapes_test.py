#!/usr/bin/env python3
"""shapes_test.py --metal TIE_METAL [--gpu] [--cases N] [--seconds S] [--seed N] [--family F] [--jobs N] [--keep DIR]
-- model files of every width that a file may have: each launch of tie-metal reads and writes inside its buffers
(gpu/metal/tests/ranges.py), or the file is refused before a request.

TIE_METAL: scripts/metal/build.sh trace, for any Mac: launches are described and looked at, none runs; --gpu: the one of
build.sh guard, whose launches run on this Mac's GPU, a strip on both sides of every buffer.

A family's keys, tensors and shapes are read out of its graph program (gpu/bm/runtime/ops/families/*.asm), so a tensor or
a family that is new there is here too. The files are headers with holes behind them: their numbers are drawn at random
from the ends and the odd places of what the program's check lets through, and one in eight breaks it. Every file runs in
both modes, with prompts and contexts at and around the sizes of a chunk, a cache's block and the context. No request may refuse a file that the
engine started with: it has a kernel for every length of a prompt.

--planted: instead, the test's own: files that are as they should be, with a fault in each part that has to find one (guard.c,
zones.c): it has to be found.

First the shapes that were found too large once. python3 alone."""
import argparse
import concurrent.futures as cf
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, HERE)
import ranges  # noqa: E402

FAMILIES = os.path.join(ROOT, "gpu", "bm", "runtime", "ops", "families")
TYPE = {"f32": 0, "f16": 1, "q4_0": 2, "q4_1": 3, "q2_k": 10, "q5_0": 6, "q5_1": 7, "q8_0": 8, "q3_k": 11, "iq3_s": 21, "iq4_xs": 23, "q4_k": 12, "q5_k": 13, "q6_k": 14, "iq4_nl": 20, "bf16": 30, "mxfp4": 39}
U32, F32, BOOL, STR, ARR, U64 = 4, 6, 7, 8, 9, 10
EVERY = "test.every_layer"       # (not a key of theirs: Gemma 4's layers that read another's caches have k and v matrices, too, as Unsloth's files of E2B and E4B)
LAYERS = 130                    # more than the engine takes (prog.s PMAXL): a file that says 2^32 - 1 has so many here, and a list of them takes no 32 GB
CHUNK, STEP = 2048, 512         # metal.inc's MAXB, STATE_STEP


def everywhere(types):
    """a list of a graph program with what opg.inc adds to it for Metal"""
    more = ["q5_k", "q6_k", "q8_0"] if "q4_k" in types else []
    more += ["q4_0", "q4_1", "q5_0", "q5_1", "q2_k", "q3_k", "iq4_nl", "iq3_s", "iq4_xs", "f16", "bf16"] if {"q4_k", "q5_0"} & set(types) else []
    return types + [t for t in more if t not in types]


def choices(e):
    """an expression's  a ? b : c  at any depth, in Python's words"""
    depth, start, out = 0, 0, []
    for i, c in enumerate(e + ","):                             # the parts between commas
        if c == "," and not depth:
            out.append(e[start:i])
            start = i + 1
        depth += (c == "(") - (c == ")")
    if len(out) > 1:
        return ",".join(choices(x) for x in out)
    depth = nested = 0
    ask = None
    for i, c in enumerate(e):
        depth += (c == "(") - (c == ")")
        if depth == 0 and c == "?":
            ask, nested = (i, 0) if ask is None else (ask, nested + 1)
        elif depth == 0 and c == ":" and ask is not None:
            if not nested:
                return "((%s) if (%s) else (%s))" % (choices(e[ask + 1:i]), choices(e[:ask]), choices(e[i + 1:]))
            nested -= 1
    out, i = "", 0
    while i < len(e):                                           # no choice here: in its brackets
        if e[i] == "(":
            j, depth = i, 0
            while True:
                depth += (e[j] == "(") - (e[j] == ")")
                if not depth:
                    break
                j += 1
            out, i = out + "(" + choices(e[i + 1:j]) + ")", j + 1
        else:
            out, i = out + e[i], i + 1
    return out


class Layers:
    """a layer's tensor in an expression: wq[L]"""

    def __init__(self, name):
        self.name = name

    def __getitem__(self, layer):
        return self.name, layer


class Family:
    """a graph program's keys, tensors, shapes and check"""

    def __init__(self, name):
        with open(os.path.join(FAMILIES, {"nemotronmoe": "nemotronh"}.get(name, name) + ".asm"), encoding="utf-8") as f:
            src = re.sub(r"%ifdef METAL(.*?)(%else.*?)?%endif", r"\1", re.sub(r";[^\n]*", "", f.read()), flags=re.S)
        src = re.sub(r"%ifdef NM_MOE(.*?)(?:%else(.*?))?%endif", lambda m: m[1 if name == "nemotronmoe" else 2] or "", src, flags=re.S)
        src = re.sub(r"\\\n", " ", src)
        for word, means in re.findall(r"^ *%define (PLE_OK) +([^\n]+)", src, re.M):
            src = re.sub(r"(?<!define )\b%s\b" % word, means, src)
        self.name = name
        self.arch = re.search(r'^arch "?([\w-]+)"?', src, re.M).group(1)
        self.values = [(m[0], m[1], self.python(m[2], m[0] == "f32")) for m in re.findall(r"^(u32|f32) +(\w+) *= *([^\n]+)", src, re.M)]
        self.tensors = [(m[0] == "ltensor", m[1], m[2], everywhere([t for t in re.sub(r"\w+_too\((\w+)\)", r"\1", m[3]).split(" perm")[0].split() if t != "test"]), self.python(m[4]), self.python(m[5] or "1")) for m in re.findall(
            r'^(l?tensor) +(\w+) +"([^"]+)"[^\n]*? types ([\w ()=+]+?) +shape +k=(.+?)(?: +m=(.+?))? *$', src, re.M)]
        self.check = self.python(re.search(r"^check ([^\n]+)", src, re.M).group(1))
        self.keys = sorted(set(re.findall(r"@([\w.]+)", src)))

    @staticmethod
    def python(e, whole=False):
        e = re.sub(r"\bmeta(f?)(_or)?\(@([\w.]+)", r'meta\1\2("\3"', e)
        e = re.sub(r"\b(count|metasum|metamax)\(@([\w.]+)", r'\1("\2"', e)
        e = re.sub(r"ends\(@([\w.]+), *@([\w.]+)\)", r'ends("\1", "\2")', e)
        e = re.sub(r"!(?!=)", " not ", choices(e))
        return (e if whole else e.replace("/", "//")).replace("&&", " and ").replace("||", " or ").strip()

    def solve(self, keys, vocab, table):
        """the program's numbers for these keys -> names, what the check says"""
        def number(k):
            v = keys[k]
            return v if not isinstance(v, list) else sum(b << i for i, b in enumerate(v)) if isinstance(v[0], bool) else v[0]

        def rows(t):
            return vocab if self.name in MAMBA else heights(self.name, t, env, keys) if isinstance(t, tuple) else table if t == "ptab" else vocab
        env = dict(FILE_ORDER=1, max=max, min=min, sqrt=lambda x: x ** 0.5, EXACT=0, DRAFT=0, MAXSEQ=64, WTS=0,
                   meta=number, metaf=number, meta_or=lambda k, d: number(k) if k in keys else d, metaf_or=lambda k, d: number(k) if k in keys else d,
                   fdiv64=lambda x, y, z: x / (y * z), ring=lambda w: 64, count=lambda k: len(keys[k]) if isinstance(keys.get(k), list) else vocab,
                   metasum=lambda k: sum(each(keys, k)), metamax=lambda k: max(each(keys, k)), rows=rows, emb="emb", ptab="ptab",
                   cols=lambda t: 1,            # (ssm_a, ssm_d: as every file has them)
                   ends=lambda a, b: max(x + y for x, y in zip(keys[a], keys[b])))
        env.update({m: Layers(m) if per_layer else m for per_layer, m, *_ in self.tensors},
                   has=lambda t: there(self, *(t if isinstance(t, tuple) else (t, 0)), keys))     # (a file that a test writes has all that belong to it)
        for kind, name, e in self.values:
            env[name] = eval(e, {}, env)
        return env, bool(eval(self.check, {}, env))


def each(keys, k):
    """a key's numbers, one a layer"""
    return keys[k] if isinstance(keys[k], list) else [keys[k]] * min(keys["block_count"], LAYERS)


def heights(family, tensor, env, keys):
    """rows of a layer's tensor where the program asks for them: Gemma 4's layers differ"""
    name, layer = tensor
    hd = env["hds"] if keys["attention.sliding_window_pattern"][layer] else env["hdg"]
    return {"wq": env["nh"] * hd, "wk": each(keys, "attention.head_count_kv")[layer] * hd, "wgate": each(keys, "feed_forward_length")[layer]}[name]


MAMBA = ("nemotronh", "nemotronmoe")


def mamba(f, rnd, k):
    """Nemotron's keys: layers of three kinds, and a mixer's numbers"""
    n = k["block_count"] = rnd.randrange(2, 7)
    kinds = [0, 1, 2][:n] + [rnd.randrange(3) for _ in range(n - 3)]
    rnd.shuffle(kinds)
    heads = pick(rnd, (6, [1, 2, 8, 16]), (1, (1, 40, 1)))
    k.update({"attention.head_count_kv": [k["attention.head_count_kv"] * (x == 1) for x in kinds], "feed_forward_length": [k["feed_forward_length"] * (x == 2) for x in kinds],
              "ssm.group_count": rnd.choice([g for g in (1, 2, 4, 8) if heads % g == 0]), "ssm.time_step_rank": heads, "ssm.conv_kernel": 4,
              "ssm.state_size": pick(rnd, (6, [16, 64, 128]), (1, (4, 160, 4))), "ssm.inner_size": heads * pick(rnd, (6, [64, 80, 128]), (1, (32, 288, 16)))})
    if rnd.random() < .9:
        k["embedding_length"] = min(k["embedding_length"], 4096)
    for x in ("expert_count", "expert_used_count") if f.name == "nemotronh" else ():
        k.pop(x)


def there(f, ident, layer, keys):
    """does the file have this tensor in this layer"""
    k = keys.get
    if f.name in MAMBA:                                         # a layer is a mixer, attention or an FFN
        kind = 1 if ident in ("wq", "wk", "wv", "wo") else 2 if ident in ("wup", "wdown", "wrouter", "choice", "wue", "wde", "wus", "wds") else 0 if ident in (
            "ssm_in", "taps", "cbias", "dtbias", "ssm_a", "ssm_d", "snorm", "ssm_out") else None
        return kind in (None, 1 if any(each(keys, "attention.head_count_kv")[layer:layer + 1]) else 2 if any(each(keys, "feed_forward_length")[layer:layer + 1]) else 0) and (
            f.name == "nemotronh" or ident not in ("wup", "wdown"))
    if f.name != "gemma4":
        return True
    if ident in ("pemb", "pproj", "pnorm", "pgate", "pout", "po_norm"):
        return bool(k("embedding_length_per_layer_input", 0))
    if ident in ("rscale", "wrouter", "wgue", "wde", "dscale", "p1_norm", "x_norm", "p2_norm"):
        return bool(k("expert_count", 0))
    return ident not in ("wk", "wv", "k_norm") or k(EVERY, 0) or layer < keys["block_count"] - k("attention.shared_kv_layers", 0)


def sliding(f, rnd, k):
    """Gemma 4's and Muse Glimmer's keys: layers with a window and layers without, and what only some of Gemma's sizes have"""
    n = k["block_count"] = rnd.randrange(2, 7)
    k["attention.sliding_window_pattern"] = [i % 3 != 2 for i in range(n)] if rnd.random() < .7 else [rnd.random() < .5 for _ in range(n)]
    k.update({"rope.freq_base_swa": 10000.0, "final_logit_softcapping": 30.0, "logit_scale": 0.5, "rope.dimension_count": k["attention.key_length"]})
    if f.name != "gemma4":
        for x in ("expert_count", "expert_used_count", "expert_feed_forward_length"):
            k.pop(x, None)
        return
    hd, kv = k["attention.key_length"], k["attention.head_count_kv"]
    small = rnd.choice([32, 64, 128, hd])
    k.update({"attention.key_length_swa": small, "rope.dimension_count_swa": small, "attention.head_count_kv": [kv if rnd.random() < .7 or kv % 2 else kv // 2 for _ in range(n)]})
    for x in ("expert_count", "expert_used_count", "expert_feed_forward_length"):
        if x in k and rnd.random() < .5 or "expert_count" not in k:
            k.pop(x, None)
    if "expert_count" in k:
        k["embedding_length"] = min(k["embedding_length"], 4096)
    elif rnd.random() < .6:
        own = max(2, n - rnd.randrange(0, 3))
        k["attention.sliding_window_pattern"][own - 2:own] = [True, False]
        k.update({"embedding_length_per_layer_input": rnd.choice([32, 64, 256, 256, 48]), "attention.shared_kv_layers": n - own, EVERY: rnd.randrange(2)})
        k["feed_forward_length"] = [k["feed_forward_length"]] * own + [k["feed_forward_length"] * rnd.choice([1, 2])] * (n - own)


def pick(rnd, *weighted):
    """one of (weight, values or a range as (low, high, step))"""
    w, v = rnd.choices(weighted, [x[0] for x in weighted])[0]
    return rnd.choice(v) if isinstance(v, list) else rnd.randrange(v[0] // v[2], v[1] // v[2] + 1) * v[2]


def draw(f, rnd, big):
    """keys for one file"""
    top = 32768 if big else 1024
    width = lambda most: pick(rnd, (6, (256, min(top, most), 256)), (3, (32, min(top, most), 32)), (1, [min(top, most)]))
    hd = {"qwen3": 128, "qwen3moe": 128, "llama": 64, "qwen2": 64, "phi3": 128, "gptoss": 64}.get(f.name, 256)
    hd = pick(rnd, (14, [hd]), (1, [32, 64, 128, 192, 256, 255, 512, 1024, 2048]))
    nkv = pick(rnd, (6, [1, 2, 4, 8]), (1, (1, 64, 1)))
    nh = nkv * pick(rnd, (6, [1, 2, 4, 8]), (1, (1, 16, 1)))
    if nh * hd > top:
        nkv, nh = 1, max(1, min(top // hd, nh))
    k = {"block_count": rnd.randrange(1, 6), "embedding_length": width(32768), "attention.head_count": nh, "attention.head_count_kv": nkv,
         "attention.key_length": hd, "feed_forward_length": width(65536) * (2 if big and rnd.random() < .1 else 1), "attention.layer_norm_rms_epsilon": 1e-6,
         "rope.freq_base": 10000.0, "context_length": pick(rnd, (3, [64, 128, 512, 576, 4096, 65536, 131072, 262144]), (1, (1, 70000, 1)))}
    hk = rnd.choice([1, 1, 2, 4, 8, 16, 32])
    experts = pick(rnd, (4, [2, 8, 32, 64, 65, 128, 256, 512]), (1, (1, 513, 1)))
    k.update({"full_attention_interval": rnd.randrange(1, 5), "rope.dimension_count": pick(rnd, (8, [64, 128, hd]), (1, (2, 256, 2))), "ssm.group_count": hk,
              "ssm.time_step_rank": hk * rnd.choice([1, 2, 4]), "expert_count": experts, "expert_used_count": pick(rnd, (6, [1, 2, 4, 8]), (1, (1, 16, 1))),
              "expert_feed_forward_length": width(16384), "expert_shared_feed_forward_length": width(16384), "attention.sliding_window": pick(rnd, (3, [1, 20, 256, 4096]), (1, (1, 700, 1)))})
    k.update({"residual_scale": 0.25, "embedding_scale": 12.0, "logit_scale": 8.0, "attention.scale": 0.0625} if f.name == "granite" else {})
    if f.name in ("gemma4", "muse"):
        sliding(f, rnd, k)
    if f.name in MAMBA:
        mamba(f, rnd, k)
    if f.name in ("qwen35moe", "qwen3moe", "qwen4", "gptoss") and rnd.random() < .9:         # what the Metal kernels take of a mixture
        k["embedding_length"] = min(k["embedding_length"], 4096)
    if f.name == "qwen4":
        n, per = rnd.choice([2, 3, 4]), rnd.choice([1, 2, 4, 8])
        k.update({"hyper_connection.count": rnd.randrange(2, 9), "hyper_connection.low_rank": width(4096), "ple.ngram_size": n, "ple.heads_per_ngram": per, "ple.conv_kernel": 4,
                  "ple.eos_token_id": 3, "embedding_length_per_layer_input": 128, "attention.indexer.head_count": pick(rnd, (6, [1, 4, 8, 16]), (1, (1, 16, 1))),
                  "attention.indexer.key_length": pick(rnd, (14, [128]), (1, [64, 256])), "attention.indexer.top_k": pick(rnd, (6, [4, 64, 520, 4096]), (1, (1, 65536, 1)))})
        if rnd.random() < .9:
            k["embedding_length"] = (n - 1) * per * 128
        heads = (n - 1) * per
        k["ple.head_vocab_sizes"] = [rnd.randrange(1, 900) for _ in range(heads)]
        k["ple.head_offsets"] = [i * 1000 for i in range(heads)]
        k["ple.layer_multipliers"] = [2 * i + 1 for i in range(n)]
    if rnd.random() < .12:                                      # a number that breaks the check, or a size
        key = rnd.choice([x for x in k if isinstance(k[x], int)])
        k[key] = rnd.choice([0, 1, 3, k[key] * 2 + 1, 1 << 16, (1 << 31) + 1, (1 << 32) - 1])
    return {x: v for x, v in k.items() if x in f.keys or x in ("block_count", "context_length", "attention.head_count_kv", "attention.sliding_window_pattern") or x == "feed_forward_length" and f.name in MAMBA or x == EVERY or x.startswith("ple.")}


def gguf(path, arch, keys, tokens, tensors):
    """a file of these keys and tensors, all holes behind its header; its bytes"""
    s = lambda b: struct.pack("<Q", len(b)) + b
    kv = [(b"general.architecture", struct.pack("<I", STR) + s(arch.encode()))]
    for k, v in keys.items():
        val = struct.pack("<If", F32, v) if isinstance(v, float) else struct.pack("<II", U32, v & 0xffffffff) if isinstance(v, int) else (
            struct.pack("<IIQ", ARR, BOOL, len(v)) + bytes(v) if isinstance(v[0], bool) else struct.pack("<IIQ", ARR, U32, len(v)) + struct.pack("<%dI" % len(v), *v)
            if not k.startswith("ple.") else struct.pack("<IIQ", ARR, U64, len(v)) + struct.pack("<%dQ" % len(v), *v))
        kv.append((("%s.%s" % (arch, k)).encode(), val))
    kv.append((b"tokenizer.ggml.tokens", struct.pack("<IIQ", ARR, STR, tokens) + b"".join(s(b"t%d" % i) for i in range(tokens))))
    info, at, ones = b"", 0, []
    for name, (a, b), t in tensors:
        per, size = ranges.BLOCK[t]
        if name.startswith("rope_"):                            # (the engine divides by them: a 0 there gives an answer that isn't finite)
            ones.append((at, min(a, 1 << 16)))
        info += s(name.encode()) + struct.pack("<IQQIQ", 2, a, b, t, at)
        at += (a // per * size * b + 31) & ~31
    head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kv)) + b"".join(s(k) + v for k, v in kv) + info
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(((len(head) + 31) & ~31) + at)
        for off, n in ones:
            f.seek(((len(head) + 31) & ~31) + off)
            f.write(struct.pack("<f", 1.0) * n)
    return ((len(head) + 31) & ~31) + at


def write(f, keys, rnd, path, vocab, typed=None):
    """the file; -> does the program's check take it, its bytes, the second file or None"""
    table = 32 * 1000
    try:
        env, ok = f.solve(keys, vocab, table)
    except (ZeroDivisionError, OverflowError, IndexError):
        env, ok = None, False
    tensors, rest = [], None
    layers = min(keys["block_count"], LAYERS)
    kinds = {}
    for per_layer, ident, name, types, k, m in f.tensors:
        for layer in range(layers if per_layer else 1):
            if not there(f, ident, layer, keys):
                continue
            try:
                a, b = (max(int(eval(e, {}, dict(env, L=layer))), 0) if env else 256 for e in (k, m))
            except (ZeroDivisionError, OverflowError, IndexError):
                a, b, ok = 256, 1, False
            fit = [t for t in types if t in TYPE and TYPE[t] in ranges.BLOCK and a % ranges.BLOCK[TYPE[t]][0] == 0]
            if ident in ("wue", "wge") and "wge" in kinds:      # (gate and up of one type, as every file has them)
                fit = [kinds["wge"]] if kinds["wge"] in fit else fit
            if not fit:
                fit, ok = ["f32"], False
            t = typed if typed in fit else rnd.choice(fit)
            if ident.startswith("wge") or ident.startswith("wue"):
                t = kinds.setdefault("wge", t)
            if a * b > 1 << 40 or a > 1 << 31 or b > 1 << 34:
                return False, None, None
            entry = (name.replace("%d", str(layer)), (a, max(b, 1)), TYPE[t])
            if ident == "ptab":
                rest = path + ".ple"
                gguf(rest, f.arch, {}, 1, [entry])
            else:
                tensors.append(entry)
    return ok, gguf(path, f.arch, keys, vocab, tensors), rest


def run(a, path, ple, mode, ctx, n, more, fill):
    log = path + ".log"
    env = dict(os.environ, TIE_GUARD_LOG=log, **({"TIE_GUARD_FILL": fill, "TIE_GUARD_FILL_KV": fill} if a.gpu else {}))
    # (--any-weights: the files are holes of up to 256 GB, and a start that looks for infinities would read all of them)
    cmd = [a.metal, "-m", path, "-c", str(ctx), mode, "--ids", ",".join(str(i % 50) for i in range(n)), "-n", str(more), "--any-weights"] + (["--ple", ple] if ple else [])
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=300)
    b = b""                                                     # (refused before there was a buffer)
    if os.path.exists(log):
        with open(log, "rb") as f:
            b = f.read()
        os.unlink(log)
    return p.returncode, p.stderr.decode(errors="replace").strip().split("\n"), b


def one(a, seed, fixed=None):
    """drawn(), and again until one of its runs isn't refused, four times at most"""
    out = drawn(a, seed, fixed)
    for k in range(1, 4):
        if fixed or out[0] or len(out[3]) < max(out[2], 1):
            break
        more = drawn(a, seed + k * 1000003 * len(a.families), fixed)
        out = more[0], out[1] + more[1], out[2] + more[2], out[3] + more[3], out[4] | more[4]
    return out


def drawn(a, seed, fixed):
    """a file, in both modes -> (what is wrong, launches, runs, refused, kernels, {(family, buffer): (share, bytes, kernel)})"""
    rnd = random.Random(seed)
    f = fixed[0] if fixed else a.families[seed % len(a.families)]
    wrong, launches, runs, refused, seen = [], 0, 0, [], set()
    with tempfile.TemporaryDirectory(prefix="metal-shapes-") as td:
        path = os.path.join(td, "m.gguf")
        keys = dict(draw(f, rnd, False), **fixed[1]) if fixed else draw(f, rnd, not a.gpu and rnd.random() < .5)
        vocab = rnd.choice([100, 2048, 2049, 40000]) if not fixed else 100
        ok, size, ple = write(f, keys, rnd, path, vocab, fixed and fixed[2])
        if size is None or size > (1 << 38 if not a.gpu else 3 << 30):
            return [], 0, 0, ["too large a file for this test"], seen
        for mode in ("--exact", "--fast"):
            ctx = min(max(keys["context_length"], 64) & ~63, 262144)
            if not a.gpu and ctx > 5000 and rnd.random() < .7 or a.gpu and ctx > 1024:
                ctx = rnd.choice([64, 256, 576, 1024])
            n = min(rnd.choice([1, 2, rnd.randrange(3, 31), 31, 32, 33, rnd.randrange(34, CHUNK), STEP + 1, STEP + 33, CHUNK - 1, CHUNK, CHUNK + 1, CHUNK + 33, ctx - 2, ctx - 2]), ctx - 2)
            rc, said, log = run(a, path, ple, mode, ctx, n, 2, rnd.choice(["42280000", "3f800000"]))
            runs += 1
            what = "%s, %s, -c %d, %d ids, %s: " % (f.name, mode[2:], ctx, n, " ".join("%s=%s" % x for x in keys.items() if not isinstance(x[1], (float, list))))
            c = ranges.Check(log, path, ple)
            launches += c.launches
            seen |= set(c.seen)
            wrong += [what + x for x in c.bad[:3]]
            if rc < 0 or rc not in (0, 1) or any("guard:" in x for x in said):
                wrong.append(what + "status %d: %s" % (rc, said[-3:]))
            elif rc and c.launches and "not finite" not in said[-1]:
                wrong.append(what + "refused by a request, after %d launches: %s" % (c.launches, said[-1]))
            elif rc:
                refused.append(re.sub(r"[\d.]+", "N", said[-1])[:110])
            elif not ok:
                wrong.append(what + "taken, and the program's check says no")
            if fixed and (rc == 0 or bool(c.launches) and "not finite" in said[-1]) != fixed[3][mode]:     # (files of zeros: all logits are 0)
                wrong.append(what + "status %d, %s" % (rc, said[-1]))
            if wrong and a.keep:
                os.makedirs(a.keep, exist_ok=True)
                with open(os.path.join(a.keep, "%d.txt" % seed), "w") as g:
                    g.write("\n".join(wrong) + "\n")
    return wrong, launches, runs, refused, seen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", required=True, type=os.path.abspath)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--cases", type=int, default=400)
    ap.add_argument("--seconds", type=float, default=0, help="as many cases as go into this time")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--family")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--keep")
    ap.add_argument("--planted", action="store_true")
    a = ap.parse_args()
    names = re.findall(r'\.incbin "(\w+)\.opb"', ranges.text("prog.s"))
    a.families = [Family(n) for n in names if a.family in (None, n)]
    by = {f.name: f for f in a.families}
    jobs = a.jobs or (1 if a.gpu else max(1, (os.cpu_count() or 2) // 2))
    bad = ranges.unknown()
    for n in bad:
        print("FAIL %s: in mtl.s or in ranges.py's SPEC, not in both" % n)

    base = {"block_count": 2, "embedding_length": 256, "attention.head_count": 2, "attention.head_count_kv": 1, "context_length": 64}
    both, exact = {"--exact": True, "--fast": True}, {"--exact": True, "--fast": False}
    fixed = [("qwen3", dict(base, **{"attention.key_length": 128, "feed_forward_length": f, "embedding_length": d}), "q8_0", w) for d, f, w in (
        (256, 512, both), (160, 512, exact), (256, 224, exact), (192, 320, both))]
    fixed += [("gptoss", dict(base, **{"attention.key_length": 64, "attention.head_count": 1, "feed_forward_length": 64, "expert_feed_forward_length": 64,
                                       "expert_count": e, "expert_used_count": 4}), None, both) for e in (32, 256, 512)]
    # Gemma 4's shared caches: layers 2 and 3 read those of 0 and 1, by their own number of KV heads where they have a k matrix, else by the largest
    gemma = {"block_count": 4, "embedding_length": 256, "attention.head_count": 8, "attention.key_length": 256, "attention.key_length_swa": 128, "rope.dimension_count": 256, "rope.dimension_count_swa": 128,
             "feed_forward_length": 512, "context_length": 256, "attention.sliding_window": 20, "attention.sliding_window_pattern": [True, False, True, False], "final_logit_softcapping": 30.0,
             "rope.freq_base_swa": 10000.0, "embedding_length_per_layer_input": 256, "attention.shared_kv_layers": 2, "expert_count": 0}
    neither = {"--exact": False, "--fast": False}
    fixed += [("gemma4", dict(gemma, **{"attention.head_count_kv": kv, EVERY: every}), "q8_0", both if fits else neither) for every, kv, fits in (
        (1, [4, 4, 4, 4], True), (0, [4, 4, 4, 4], True), (1, [2, 2, 1, 2], True), (1, [1, 4, 4, 4], False), (1, [4, 1, 4, 4], False), (1, [2, 2, 2, 8], False), (0, [1, 4, 4, 4], False), (0, [0, 0, 0, 0], False))]
    fixed = [(by[n], k, t, w) for n, k, t, w in fixed if n in by]
    if a.planted:
        x, wrong = fixed[0], 0
        for what, env in [("nothing planted", {}), ("each buffer 1 byte shorter in the log", {"TIE_GUARD_SHORT": "1"}), ("a byte behind an array of the engine's", {"TIE_GUARD_ZONE": "g_opa,1"}),
                          ("a byte behind the last array", {"TIE_GUARD_ZONE": "g_toks,1"})] + [("%d bytes behind a buffer after launch %d" % (n, k), {"TIE_GUARD_FAULT": "%d,%d" % (k, n)}) for k, n in ((1, 1), (7, 4), (20, 64))] * a.gpu:
            os.environ.update(env)
            found = one(a, 900000, (x[0], x[1], x[2], x[3]))[0]
            for k in env:
                del os.environ[k]
            ok = bool(found) == bool(env)
            wrong += not ok
            print("%s %s: %s" % ("ok  " if ok else "FAIL", what, found[0][-200:] if found else "nothing found"), flush=True)
        print("shapes_test: %s" % ("%d planted faults FAILED" % wrong if wrong else "the planted faults are found: ok"))
        return int(wrong > 0)
    total, runs, refused, seen, t0, done = 0, 0, {}, set(), time.time(), 0

    def take(r):
        nonlocal total, runs, done
        wrong, launches, n, no, kernels_ = r
        done += 1
        total, runs = total + launches, runs + n
        seen.update(kernels_)
        for x in no:
            refused[x] = refused.get(x, 0) + 1
        for x in wrong:
            bad.append(x)
            if len(bad) < 40:
                print("FAIL " + x[:900], flush=True)
    for i, x in enumerate(fixed):
        take(one(a, 900000 + i, (x[0], x[1], None if x[0].name == "gptoss" else x[2], x[3])))
    with cf.ThreadPoolExecutor(jobs) as pool:
        at = a.seed * 1000000
        while time.time() - t0 < a.seconds or not a.seconds and done < a.cases + len(fixed):
            n = jobs * 8 if a.seconds else min(jobs * 8, a.cases + len(fixed) - done)
            for r in pool.map(lambda s: one(a, s), range(at, at + n)):
                take(r)
            at += n
    print("%d files, %d runs, %d launches of %d kernels in %.0f s; refused: %d" % (done, runs, total, len(seen), time.time() - t0, sum(refused.values())))
    for k, n in sorted(refused.items(), key=lambda x: -x[1]):
        print("  %5d  %s" % (n, k))
    print("kernels that no launch had: " + (" ".join(sorted(set(ranges.kernels()) - seen)) or "none"))
    print("shapes_test: %s" % ("%d FAILED" % len(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
