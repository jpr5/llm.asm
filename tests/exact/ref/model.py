#!/usr/bin/env python3
"""model.py -- whole models by the exact-mode contract (docs/EXACT.md): the
operations of exact_ref.c in the order the contract gives for each family, on
the matrices the loader is to make of a GGUF file (scripts/gguf_to_asmbin.py).

Slow and plain: one position at a time, one row at a time. logits(g, ids, n)
gives the logits after every position; the last len(ids) - n of them are
generated tokens, which read the Q6_K rows a loader keeps. No engine code is
used. numpy's binary32 +, -, *, / and sqrt round once, as the contract's fl.
"""
import copy
import ctypes as C
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../../scripts"))
import gguf_to_asmbin as ga  # noqa: E402

F = np.float32
LIB = None
Q8_0, Q4_K, Q6_K, MXFP4, NVFP4 = 0, 2, 3, 5, 7                      # exact_ref.h's weight types


def load(path=None, build_dir=None, cc="cc"):
    """exact_ref.c as a library (built into build_dir)."""
    global LIB
    if path is None:
        os.makedirs(build_dir, exist_ok=True)
        path = os.path.join(build_dir, "libexact_ref.so")
        subprocess.run([cc, "-std=c99", "-O2", "-Wall", "-ffp-contract=off", "-fno-fast-math", "-shared", "-fPIC",
                        os.path.join(HERE, "exact_ref.c"), "-lm", "-o", path + ".%d" % os.getpid()], check=True)
        os.replace(path + ".%d" % os.getpid(), path)            # (several at a time make it: whole, or as it was)
    L = C.CDLL(path)
    p, z, f = C.c_void_p, C.c_size_t, C.c_float
    for name, res, args in (
            ("ref_matvec", None, [C.c_int, p, p, z, z, z, p]), ("ref_dequant_row", None, [C.c_int, p, z, p]),
            ("ref_expf", f, [f]), ("ref_log", C.c_double, [C.c_double]), ("ref_exp", C.c_double, [C.c_double]),
            ("ref_rope_freqs", None, [p, z, f]), ("ref_rope_cs", None, [p, p, p, z, C.c_uint64]),
            ("ref_rope_apply", None, [p, p, p, z, z]), ("ref_rmsnorm", None, [p, p, p, z, f]),
            ("ref_softmax_ml", None, [p, z, p]), ("ref_silu_mul", None, [p, p, z]), ("ref_dot_f32", f, [p, p, z]),
            ("ref_saxpy", None, [p, p, z, f]), ("ref_att_scale", f, [z]),
            ("ref_attend_cached", None, [p, p, p, z, z, z, f, z, C.c_int, p, p]),
            ("ref_attend_bias", None, [p, p, p, z, z, z, f, z, C.c_int, p, p, p]),
            ("ref_oai_act", None, [p, p, p, p, z]), ("ref_gelu_mul", None, [p, p, z]), ("ref_softcap", None, [p, z, f]),
            ("ref_ssm_dt", None, [f, f, f, p, p]), ("ref_ssm_head", None, [p, p, p, p, p, z, z, f, f, f]),
            ("ref_conv4", None, [p, p, p, z]), ("ref_dn_head", None, [p, p, p, p, p, f, f]),
            ("ref_dn_gate", None, [f, f, f, f, p, p]), ("ref_l2norm", None, [p, z, C.c_int, f]),
            ("ref_sigmoid_mul", None, [p, p, z])):
        fn = getattr(L, name)
        fn.restype, fn.argtypes = res, args
    LIB = L


def P(a):
    return a.ctypes                             # (keeps a temporary array alive through the call)


def f32(a):
    return np.ascontiguousarray(a, F)


class Matrix:
    """M rows of K weights: `prompt` = (type, rows) that prompts read, `gen` those that generating reads."""

    def __init__(self, M, K, prompt, gen=None):
        self.M, self.K, self.prompt, self.gen = M, K, prompt, gen or prompt

    def __call__(self, x, gen=False, r0=0, r1=None):
        t, rows = self.gen if gen else self.prompt
        r1 = self.M if r1 is None else r1
        out = np.zeros(self.M, F)
        x = f32(x)
        assert x.shape == (self.K,)
        LIB.ref_matvec(t, P(rows), P(x), self.K, r0, r1, P(out))
        return out[r0:r1]

    def row(self, r):
        t, rows = self.prompt
        out = np.zeros(self.K, F)
        LIB.ref_dequant_row(t, P(rows[r]), self.K, P(out))
        return out


def part(m, r0, r1):
    """Rows r0 .. r1 - 1 of a matrix."""
    return Matrix(r1 - r0, m.K, (m.prompt[0], m.prompt[1][r0:r1]), (m.gen[0], m.gen[1][r0:r1]))


def rmsnorm(x, w, eps):
    out = np.empty(len(x), F)
    x, w = f32(x), f32(w)
    assert len(w) >= len(x)
    LIB.ref_rmsnorm(P(out), P(x), P(w), len(x), eps)
    return out


def swiglu(gate, up):
    g, up = f32(gate).copy(), f32(up)
    LIB.ref_silu_mul(P(g), P(up), len(g))
    return g


class Rope:
    """The angles' cos and sin by position. inv: binary64 inverse frequencies; scale: on cos and sin."""

    def __init__(self, inv, scale=None, pairs=False):
        self.inv, self.scale, self.pairs, self.memo = np.ascontiguousarray(inv, np.float64), scale, pairs, {}

    def __call__(self, vec, heads, hd, pos):
        """vec: heads rows of hd, the first 2 len(inv) values of each rotated."""
        h = len(self.inv)
        if pos not in self.memo:
            c, s = np.empty(h, F), np.empty(h, F)
            LIB.ref_rope_cs(P(c), P(s), P(self.inv), h, pos)
            if self.scale is not None:
                c, s = c * F(self.scale), s * F(self.scale)
            self.memo[pos] = c, s
        c, s = self.memo[pos]
        v = f32(vec).reshape(heads, hd).copy()
        if self.pairs:                          # llama.cpp's q / k rows: angle i turns values 2 i and 2 i + 1
            a, b = v[:, 0:2 * h:2].copy(), v[:, 1:2 * h:2].copy()
            v[:, 0:2 * h:2], v[:, 1:2 * h:2] = a * c - b * s, a * s + b * c
            return v
        for r in v:
            part = r[:2 * h].copy()
            LIB.ref_rope_apply(P(part), P(c), P(s), 1, 2 * h)
            r[:2 * h] = part
        return v


def freqs(rot, theta):
    inv = np.empty(rot // 2, np.float64)
    LIB.ref_rope_freqs(P(inv), rot, theta)
    return inv


def yarn(inv, theta, factor, orig, rot):
    """llama.cpp's YaRN (beta 32 and 1) on the inverse frequencies, in binary64; and the factor on cos and sin."""
    two_pi, s, n = 6.283185307179586, float(factor), rot // 2
    f = [inv[k] if k < n else inv[k - n] / float(theta) for k in range(rot)]
    low = max(sum(x >= two_pi * 32.0 / orig for x in f) - 1, 0)
    high = min(next((k for k, x in enumerate(f) if x <= two_pi / orig), rot), rot - 1)
    den, out = max(float(high) - float(low), 0.001), []
    for i in range(n):
        mix = 1.0 - min(max((i - float(low)) / den, 0.0), 1.0)
        out.append(((1.0 - mix) / s + mix) * inv[i])
    m, e = math.frexp(s)
    m, e = m * 2.0, e - 1
    z = (m - 1.0) / (m + 1.0)
    zz, t = z * z, 0.0
    for k in range(24):
        t += z / float(2 * k + 1)
        z *= zz
    return np.array(out), F(0.1 * (t + t + e * 0.6931471805599453) + 1.0)


def yarn_by_dims(inv, hd, theta, factor, orig, fast, slow):
    """YaRN by its correction dimensions (llama.cpp's rope_yarn, ext_factor 1), in binary64, on hd / 2 frequencies."""
    lt = LIB.ref_log(float(theta))
    corr = lambda b: float(hd) * LIB.ref_log(float(orig) / (float(F(b)) * 6.283185307179586)) / (lt + lt)
    lo, hi = max(math.floor(corr(fast)), 0.0), min(math.ceil(corr(slow)), float(hd - 1))
    span, s, out = max(hi - lo, 0.001), float(F(factor)), []
    for i in range(hd // 2):
        ramp = 1.0 - min(max((i - lo) / span, 0.0), 1.0)
        out.append(((1.0 - ramp) * (1.0 / s) + ramp) * inv[i])
    return np.array(out)


def attend(q, K, V, scale, kv, lo=0, sink=None):
    """One query head over the rows K, V of its KV head, the first at position lo."""
    out = np.empty(len(q), F)
    q, K, V = f32(q), f32(K), f32(V)
    LIB.ref_attend_cached(P(q), P(K), P(V), lo, len(K), len(q), scale, 512, kv, None if sink is None else P(sink), P(out))
    return out


def steered(place, l, v):
    """What a steering plan makes of v (docs/EXACT.md, "Steering"; tests/steer/families_test.py puts a plan in its place):
    "att" and "ffn", what the mixer and the FFN of the file's layer l add to the residual stream; "out", the stream after it,
    or its copies ([copies][width]: Qwen4); "fold", DeepSeek V4.1's four copies at one."""
    return v


STEER = [steered]


def put(x, y, place, l):
    return x + STEER[0](place, l, y)


def end(x, l):
    return STEER[0]("out", l, x)


class Model:
    def __init__(self, path, kv=0):
        self.path, self.g = path, ga.GGUF(path)
        g = self.g
        self.kv, self.cache = g.kv, kv
        self.arch = g.kv["general.architecture"].decode()
        if self.arch == "deepseek41":
            import deepseek                     # (a file of its own; it reads this one)
            self.__class__ = deepseek.DeepSeek
        else:
            self.__class__ = {"granitehybrid": Hybrid, "nemotron_h": Hybrid, "nemotron_h_moe": Hybrid, "gemma4": Gemma, "muse-glimmer": Muse, "gpt-oss": GptOss, "qwen35": Qwen35,
                              "qwen35moe": Qwen35, "qwen3next": Qwen35, "qwen3moe": Qwen35, "qwen4exp": Qwen4,
                              "inkling2_loop": Inkling}.get(self.arch, Model)
        self.dim, self.layers = self.k("embedding_length"), self.k("block_count")
        self.eps = F(self.k("attention.layer_norm_rms_epsilon"))
        self.setup()

    def k(self, name, default=None):
        return self.kv.get(self.arch + "." + name, default) if default is not None else self.kv[self.arch + "." + name]

    def has(self, name):
        return name in self.g.tensors

    def vec(self, name):
        dims, t, _ = self.g.tensors[name]
        assert t == 0, name
        return np.frombuffer(self.g.raw(name, 4 * int(np.prod(dims))).tobytes(), F)

    def raw6(self, name):
        dims, t, _ = self.g.tensors[name]
        assert t == 14
        return np.ascontiguousarray(self.g.raw(name, dims[1] * dims[0] // 256 * 210).reshape(dims[1], -1))

    def mat(self, name, keep=False, only=False, to_q8=False):
        """The loader's rows of a matrix. keep: generating reads a Q6_K matrix's own rows; only: prompts too;
        to_q8: a Q4_K one becomes Q8_0 rows for prompts, and with keep generating reads it as Q4_K."""
        dims, t, off = self.g.tensors[name]
        K, M = dims[0], int(np.prod(dims[1:]))
        self.g.tensors[name] = [K, M], t, off   # a stack of experts: one matrix, expert after expert
        sort = np.ascontiguousarray
        if t == 39:                             # MXFP4 blocks {scale byte, 16 code bytes}: the codes, then the scales
            blk = self.g.raw(name, M * K // 32 * 17).reshape(M, K // 32, 17)
            return Matrix(M, K, (MXFP4, sort(np.concatenate([blk[:, :, 1:].reshape(M, -1), blk[:, :, 0]], axis=1))))
        if t == 40:                             # NVFP4 blocks {4 scale bytes, 32 code bytes}: the same; the scale 0x7F is 0
            blk = self.g.raw(name, M * K // 64 * 36).reshape(M, K // 64, 36)
            sc = np.where(blk[:, :, :4] == 0x7F, 0, blk[:, :, :4] & 0x7F).astype(np.uint8)
            return Matrix(M, K, (NVFP4, sort(np.concatenate([blk[:, :, 4:].reshape(M, -1), sc.reshape(M, -1)], axis=1))))
        rows, wt = ga.rows_for(self.g, name, M, K, q4k_to_q8=to_q8)
        prompt, own = (wt, sort(rows)), None
        if t == 14 and (keep or only):
            own = Q6_K, sort(self.raw6(name))
        if t == 12 and to_q8 and keep:
            own = Q4_K, sort(ga.rows_for(self.g, name, M, K)[0])
        return Matrix(M, K, own if only and own else prompt, own)

    def qkv(self, b):
        """attn_q, attn_k, attn_v: one matrix to the engine. All Q4_K: Q4_K; else each as Q8_0 rows, and generating
        reads the file's where all three are Q6_K, or q and k Q4_K beside a Q6_K v."""
        t = [self.typ(b + "attn_%s.weight" % x) for x in "qkv"]
        keep = t in ([14, 14, 14], [12, 12, 14])
        return {x: self.mat(b + "attn_%s.weight" % x, keep, to_q8=t != [12] * 3) for x in "qkv"}

    def pair(self, one, two, keep=True):
        """Two matrices the engine runs as one (ffn_gate with ffn_up)."""
        t = [self.typ(one), self.typ(two)]
        return [self.mat(x, keep and t == [14, 14], to_q8=t != [12, 12]) for x in (one, two)]

    def typ(self, name):
        return self.g.tensors[name][1]

    # ---- the dense families ----
    def setup(self):
        a, L = self.arch, self.layers
        kvh = self.k("attention.head_count_kv")
        self.kv_layer = kvh if isinstance(kvh, list) else [kvh] * L       # (0: a hybrid's layer without attention)
        self.heads, self.kvh = self.k("attention.head_count"), max(self.kv_layer)
        self.hd = self.k("attention.key_length", self.dim // self.heads)
        self.scale, self.es, self.ls = LIB.ref_att_scale(self.hd), None, None
        self.file_eps = self.eps
        if a in ("granite", "granitehybrid"):
            self.granite()
        self.emb, self.head = self.ends()
        self.norm = self.vec("output_norm.weight")
        self.ids = self.head.M                  # ids the engine picks from
        self.rope = self.make_rope()
        self.L = [self.make_layer(l) for l in range(L)]

    def ends(self):
        """The embedding and the LM head. A Q4_K embedding that is no LM head becomes Q8_0 rows."""
        if not self.has("output.weight"):
            return self.mat("token_embd.weight"), self.mat("token_embd.weight", only=True)
        return self.mat("token_embd.weight", to_q8=True), self.mat("output.weight", only=True)

    def granite(self):
        """x = e * es, x += rs * f(x) runs as y = x / rs: y = e * (es / rs), y += f(y), with eps / rs^2 in every
        RMSNorm; the logits times 1 / ls. Each in binary64, rounded once."""
        es, rs, ls = (float(self.k(x + "_scale")) for x in ("embedding", "residual", "logit"))
        self.es, self.ls = F(es / rs), F(1.0 / ls)
        self.eps = F(float(self.eps) / (rs * rs))
        self.scale = F(self.k("attention.scale"))

    def make_rope(self):
        rot, theta, scale = self.k("rope.dimension_count", self.hd), F(self.k("rope.freq_base")), None
        inv = freqs(rot, theta)
        for name in ("rope_freqs.weight", "rope_factors_short.weight"):
            if self.has(name):
                base, inv = inv, inv / self.vec(name).astype(np.float64)
        if self.arch == "phi3" and "phi3.rope.scaling.attn_factor" in self.kv:
            scale = F(self.k("rope.scaling.attn_factor"))
        if self.kv.get(self.arch + ".rope.scaling.type") == b"yarn":
            inv, scale = yarn(inv, theta, F(self.k("rope.scaling.factor")), self.k("rope.scaling.original_context_length"), rot)
        rope = Rope(inv, scale, self.arch in ("llama", "granite"))
        if self.arch == "phi3" and self.has("rope_factors_long.weight"):
            self.orig = self.k("rope.scaling.original_context_length")
            self.ropes = rope, Rope(base / self.vec("rope_factors_long.weight").astype(np.float64), scale)
        return rope

    orig = 0                                    # LongRoPE: the most tokens of a text that has the short factors

    def text(self, n):
        """A text of n tokens comes (or several with one beginning, the longest of n)."""
        if self.orig:
            self.rope = self.ropes[n > self.orig]
        self.start()

    def make_layer(self, l):
        b, n = "blk.%d." % l, {}
        n["an"], n["fn"] = self.vec(b + "attn_norm.weight"), self.vec(b + "ffn_norm.weight")
        self.make_attention(n, b)
        self.make_ffn(n, b)
        return n

    def make_attention(self, n, b):
        if self.arch == "phi3":                 # attn_qkv: q, k and v rows
            m, q, k = self.mat(b + "attn_qkv.weight"), self.heads * self.hd, self.kvh * self.hd
            n["q"], n["k"], n["v"] = part(m, 0, q), part(m, q, q + k), part(m, q + k, q + 2 * k)
            n["o"] = self.mat(b + "attn_output.weight")
            return
        n.update(self.qkv(b))
        n["o"] = self.mat(b + "attn_output.weight", True)
        for x in "qkv":
            if self.has(b + "attn_%s.bias" % x):
                n["b" + x] = self.vec(b + "attn_%s.bias" % x)
        if self.has(b + "attn_q_norm.weight"):
            n["qn"], n["kn"] = self.vec(b + "attn_q_norm.weight"), self.vec(b + "attn_k_norm.weight")

    def make_ffn(self, n, b):
        if self.arch == "phi3":                 # ffn_up: gate, then up
            g = self.mat(b + "ffn_up.weight")
            n["gate"], n["up"] = part(g, 0, g.M // 2), part(g, g.M // 2, g.M)
            n["down"] = self.mat(b + "ffn_down.weight")
            return
        n["gate"], n["up"] = self.pair(b + "ffn_gate.weight", b + "ffn_up.weight")
        n["down"] = self.mat(b + "ffn_down.weight", True)

    def attention(self, n, x, st, pos, gen):
        h = rmsnorm(x, n["an"], self.eps)
        q, k, v = (n[c](h, gen) for c in "qkv")
        if "bq" in n:
            q, k, v = q + n["bq"], k + n["bk"], v + n["bv"]
        q, k = q.reshape(self.heads, -1), k.reshape(self.kvh, -1)
        if "qn" in n:
            q = np.stack([rmsnorm(r, n["qn"], self.eps) for r in q])
            k = np.stack([rmsnorm(r, n["kn"], self.eps) for r in k])
        if self.rope:
            q, k = self.rope(q, self.heads, self.hd, pos), self.rope(k, self.kvh, self.hd, pos)
        st.append((k, v.reshape(self.kvh, -1)))
        K, V = np.stack([s[0] for s in st], 1), np.stack([s[1] for s in st], 1)
        o = [attend(q[i], K[i * self.kvh // self.heads], V[i * self.kvh // self.heads], self.scale, self.cache) for i in range(self.heads)]
        return n["o"](np.concatenate(o), gen)

    def ffn(self, n, x, gen):
        h = rmsnorm(x, n["fn"], self.eps)
        return n["down"](swiglu(n["gate"](h, gen), n["up"](h, gen)), gen)

    def layer(self, l, x, pos, gen):
        n = self.L[l]
        x = put(x, self.attention(n, x, self.state[l], pos, gen), "att", l)
        return end(put(x, self.ffn(n, x, gen), "ffn", l), l)

    def embed(self, t):
        x = self.emb.row(t)
        return x if self.es is None else x * self.es

    def final(self, x):
        """What the LM head reads: a POINT request's vector (embeddings, Kev's head)."""
        return rmsnorm(x, self.norm, self.eps)

    def out(self, x):
        y = self.head(self.final(x))
        return y if self.ls is None else y * self.ls

    def start(self):
        self.pos, self.state, self.read = 0, [[] for _ in range(self.layers)], []

    def step(self, t, gen=False):
        """The logits after one more token; gen: a generated one, which reads the Q6_K rows a loader keeps."""
        if self.orig and self.pos == self.orig and self.rope is self.ropes[0]:
            before = self.read                  # it grows past the short factors: read again, as a prompt, with the long ones
            self.text(self.orig + 1)
            for u in before:
                self.through(u, False)
        return self.out(self.through(t, gen))

    def through(self, t, gen):
        x = self.embed(t)
        for l in range(self.layers):
            x = self.layer(l, x, self.pos, gen)
        self.pos += 1
        self.last = x
        self.read.append(t)
        return x

    def logits(self, ids, at=None):
        """After every token of a prompt, or after its first `at[0]`, `at[1]`, ... tokens."""
        if at and self.orig:                    # (each a text of its own)
            return np.stack([self.logits(ids[:k], (k,))[0] for k in at]) if len(at) > 1 else self.logits_of(ids[:at[0]], at)
        return self.logits_of(ids, at)

    def logits_of(self, ids, at):
        self.text(len(ids))
        keep = [z for z in (self.step(t) if at is None or i + 1 in at else self.feed(t) for i, t in enumerate(ids)) if z is not None]
        return np.stack(keep)

    def feed(self, t):
        """step() without the logits."""
        out, self.out = self.out, lambda x: None
        try:
            return self.step(t)
        finally:
            del self.out

    def after(self, prefix, more):
        """The state after a prefix, to go back to: self.back().  more: the tokens of the longest text behind it."""
        self.text(len(prefix) + more)
        for t in prefix:
            self.feed(t)
        self.saved = copy.deepcopy({k: v for k, v in self.__dict__.items() if k in ("pos", "state", "read", "toks", "phist")})

    def back(self):
        self.__dict__.update(copy.deepcopy(self.saved))

    def point(self, prefix, groups):
        """A POINT request: groups of parts of tokens after a prefix; the vector of each part's last token."""
        self.after(prefix, max(sum(map(len, parts)) for parts in groups))
        out = []
        for g, parts in enumerate(groups):
            self.back()
            for m, part in enumerate(parts):
                for t in part:
                    self.feed(t)
                out.append((g, m, self.pos - 1, f32(self.final(self.last)).reshape(-1)))
        return out

    def score(self, prefix, groups):
        """A SCORE request: groups of (tokens after the prefix, candidate continuations); ln p of each candidate, the sum
        of its tokens' in binary64."""
        self.after(prefix, max(len(own) + len(c) for own, cands in groups for c in cands))
        out = []
        for g, (own, cands) in enumerate(groups):
            self.back()
            for t in own[:-1]:
                self.feed(t)
            z, here = self.step(own[-1]), None
            here = copy.deepcopy({k: v for k, v in self.__dict__.items() if k in ("pos", "state", "read", "toks", "phist")})
            for c, cand in enumerate(cands):
                lp = logprob(z[:self.ids], cand[0])
                self.__dict__.update(copy.deepcopy(here))
                for t, u in zip(cand, cand[1:]):
                    lp += logprob(self.step(t)[:self.ids], u)
                out.append((g, c, len(cand), cand[0], lp))
        return out

    def greedy(self, ids, n, top=20, keep=None):
        """n greedy tokens after a prompt: [(token, ln p, [(id, ln p) of the `top` likeliest])], as a worker's
        LOGPROBS frames have them. keep: a list that gets the logits each was picked from."""
        self.text(len(ids))
        for t in ids:
            z = self.step(t)
        out = []
        for i in range(n):
            t, f = logprobs(z[:self.ids], top)
            if keep is not None:
                keep.append(z)
            out.append((t, *f))
            if i + 1 < n:
                z = self.step(t, True)
        return out


class Hybrid(Model):
    """Granite 4.0-H: in some layers a Mamba-2 mixer in place of the attention, then the FFN; no RoPE. Nemotron 3
    Nano: a layer is one block alone, a mixer, attention, or an FFN down (relu(up x)^2), with experts or without."""

    def make_rope(self):
        return None

    def make_layer(self, l):
        b, n, nemo = "blk.%d." % l, {"attn": self.kv_layer[l] > 0}, self.arch != "granitehybrid"
        n["an"] = self.vec(b + "attn_norm.weight")
        n["ffn"] = self.k("feed_forward_length")[l] > 0 if nemo else True
        n["mix"] = not n["attn"] and not (nemo and n["ffn"])
        if n["attn"]:
            self.make_attention(n, b)
        if n["mix"]:
            for x, name in (("cb", "ssm_conv1d.bias"), ("dtb", "ssm_dt.bias"), ("A", "ssm_a"), ("D", "ssm_d"), ("gn", "ssm_norm.weight")):
                n[x] = self.vec(b + name)
            n["in"], n["out"] = self.mat(b + "ssm_in.weight"), self.mat(b + "ssm_out.weight")
            n["taps"] = f32(self.vec(b + "ssm_conv1d.weight").reshape(-1, 4).T)
        if not nemo:
            n["fn"] = self.vec(b + "ffn_norm.weight")
            self.make_ffn(n, b)
        elif n["ffn"] and self.has(b + "ffn_gate_inp.weight"):
            n["up"], n["down"] = self.mat(b + "ffn_up_shexp.weight", True), self.mat(b + "ffn_down_shexp.weight", True)
            n["router"] = self.vec(b + "ffn_gate_inp.weight").reshape(-1, self.dim)
            n["pb"] = self.vec(b + "exp_probs_b.bias")
            n["eup"], n["edn"] = self.mat(b + "ffn_up_exps.weight", to_q8=True), self.mat(b + "ffn_down_exps.weight", to_q8=True)
        elif n["ffn"]:
            n["up"], n["down"] = self.mat(b + "ffn_up.weight", True), self.mat(b + "ffn_down.weight", True)
        return n

    def layer(self, l, x, pos, gen):
        n = self.L[l]
        if n["mix"]:
            x = put(x, self.mamba(n, rmsnorm(x, n["an"], self.eps), l), "att", l)
        if n["attn"]:
            x = put(x, self.attention(n, x, self.state[l], pos, gen), "att", l)
        if "fn" in n:
            return end(put(x, self.ffn(n, x, gen), "ffn", l), l)
        if n["ffn"]:
            h = rmsnorm(x, n["an"], self.eps)
            y = n["down"](relu2(n["up"](h, gen)), gen)
            x = put(x, self.experts(n, h, y) if "router" in n else y, "ffn", l)
        return end(x, l)

    def mamba(self, n, h, l):
        inner, N, H, G = (self.k(x) for x in ("ssm.inner_size", "ssm.state_size", "ssm.time_step_rank", "ssm.group_count"))
        p, c = inner // H, inner + 2 * G * N
        if not self.state[l]:
            self.state[l] = [np.zeros((3, c), F), np.zeros((H, N, p), F)]
        hist, S = self.state[l]
        w = n["in"](h)
        z, xbc, dt = w[:inner].copy(), w[inner:inner + c].copy(), w[inner + c:]
        LIB.ref_conv4(P(xbc), P(hist), P(n["taps"]), c)
        xbc = swiglu(xbc + n["cb"], np.ones(c, F))
        x, B, Cc = xbc[:inner].reshape(H, p).copy(), xbc[inner:inner + G * N].reshape(G, N).copy(), xbc[inner + G * N:].reshape(G, N).copy()
        y, a, b = np.empty((H, p), F), np.empty(1, F), np.empty(1, F)
        for i in range(H):
            g = i // (H // G)
            LIB.ref_ssm_dt(dt[i], n["dtb"][i], n["A"][i], P(a), P(b))
            LIB.ref_ssm_head(P(S[i]), P(x[i]), P(B[g]), P(Cc[g]), P(y[i]), p, N, b[0], a[0], n["D"][i])
        z = swiglu(z, y.reshape(-1)).reshape(G, -1)
        z = np.concatenate([rmsnorm(z[g], n["gn"].reshape(G, -1)[g], self.file_eps) for g in range(G)])
        return n["out"](z)

    def experts(self, n, x, shared):
        """Nemotron's routed experts, then the shared one."""
        E, k = self.k("expert_count"), self.k("expert_used_count")
        x = f32(x)
        l = [LIB.ref_dot_f32(P(f32(r)), P(x), self.dim) for r in n["router"]]
        p = np.array([sig(v) for v in l], F)
        sel = top_k(p + n["pb"], k)
        w = p[sel]
        if self.kv.get(self.arch + ".expert_weights_norm", False):
            total = F(0)
            for v in w:
                total = total + v
            w = w / max(total, F(6.103515625e-05))
        w = w * F(self.kv.get(self.arch + ".expert_weights_scale", 1.0))
        up, dn, ff = n["eup"], n["edn"], n["eup"].M // E
        acc = np.zeros(self.dim, F)
        for e, v in sorted(zip(sel, w)):        # by id, not by rank
            h = relu2(part(up, e * ff, (e + 1) * ff)(x))
            y = part(dn, e * self.dim, (e + 1) * self.dim)(h)
            LIB.ref_saxpy(P(acc), P(y), self.dim, v)
        LIB.ref_saxpy(P(acc), P(f32(shared)), self.dim, 1.0)
        return acc


class Gemma(Model):
    def setup(self):
        k = self.k
        self.heads, self.pat, self.win = k("attention.head_count"), k("attention.sliding_window_pattern"), k("attention.sliding_window")
        kvh = k("attention.head_count_kv")
        self.kv_layer = kvh if isinstance(kvh, list) else [kvh] * self.layers
        self.own = self.layers - self.kv.get("gemma4.attention.shared_kv_layers", 0)       # layers with a KV cache of their own
        self.hd = [k("attention.key_length_swa") if p else k("attention.key_length") for p in self.pat]
        ff = self.vec("rope_freqs.weight").astype(np.float64)
        self.ropes = [Rope(freqs(k("attention.key_length"), F(k("rope.freq_base"))) / ff),
                      Rope(freqs(k("attention.key_length_swa"), F(k("rope.freq_base_swa"))))]
        self.emb = self.mat("token_embd.weight")
        self.head = self.mat("token_embd.weight", only=True)
        self.norm, self.ids = self.vec("output_norm.weight"), self.head.M
        self.es, self.cap = np.sqrt(F(self.dim)), F(self.kv.get("gemma4.final_logit_softcapping", 0.0))
        self.ple = self.kv.get("gemma4.embedding_length_per_layer_input", 0)
        self.experts_n = self.kv.get("gemma4.expert_count", 0)
        if self.ple:
            self.pt, self.pp = self.mat("per_layer_token_embd.weight", to_q8=True), self.mat("per_layer_model_proj.weight", to_q8=True)
            r2 = np.sqrt(F(2))
            self.pw = self.vec("per_layer_proj_norm.weight") * (F(1) / r2)
            r = F(1) / np.sqrt(F(self.dim))
            self.peps, self.pts = self.eps / (r * r), np.sqrt(F(self.ple)) / r2
        self.L = [self.make_layer(l) for l in range(self.layers)]

    def make_layer(self, l):
        b, n = "blk.%d." % l, {}
        for x, name in (("an", "attn_norm"), ("qn", "attn_q_norm"), ("kn", "attn_k_norm"), ("fn", "ffn_norm"), ("pa", "post_attention_norm"),
                        ("pf", "post_ffw_norm"), ("os", "layer_output_scale"), ("p1", "post_ffw_norm_1"), ("p2", "pre_ffw_norm_2"),
                        ("po", "post_ffw_norm_2"), ("pn", "post_norm")):
            if self.has(b + name + ".weight"):
                n[x] = self.vec(b + name + ".weight")
        if l < self.own:
            names = [x for x in "qkv" if self.has(b + "attn_%s.weight" % x)]
            t = [self.typ(b + "attn_%s.weight" % x) for x in names]
            keep = self.pat[l] and t == [12, 12, 14]
            for x in names:
                n[x] = self.mat(b + "attn_%s.weight" % x, keep, to_q8=t != [12] * len(t))
        else:
            n["q"] = self.mat(b + "attn_q.weight")
        n["o"] = self.mat(b + "attn_output.weight")
        n["gate"], n["up"] = self.pair(b + "ffn_gate.weight", b + "ffn_up.weight", False)
        n["down"] = self.mat(b + "ffn_down.weight", True)
        if self.ple:
            n["pg"], n["pj"] = self.mat(b + "inp_gate.weight", to_q8=True), self.mat(b + "proj.weight", to_q8=True)
        if self.experts_n:
            n["router"], n["rs"] = self.vec(b + "ffn_gate_inp.weight").reshape(-1, self.dim), self.vec(b + "ffn_gate_inp.scale")
            n["egu"], n["edn"], n["ds"] = self.mat(b + "ffn_gate_up_exps.weight"), self.mat(b + "ffn_down_exps.weight"), self.vec(b + "ffn_down_exps.scale")
        return n

    def embed(self, t):
        x = self.emb.row(t) * self.es
        if self.ple:                            # the layers' inputs: a projection of x, normed, and the token's own row
            p = self.pp(x).reshape(self.layers, self.ple)
            row = (self.pt.row(t) * self.pts).reshape(self.layers, self.ple)
            self.pin = [rmsnorm(p[l], self.pw, self.peps) + row[l] for l in range(self.layers)]
        return x

    def layer(self, l, x, pos, gen):
        n, eps, swa, hd, kvh = self.L[l], self.eps, self.pat[l], self.hd[l], self.kv_layer[l]
        h, rope = rmsnorm(x, n["an"], eps), self.ropes[bool(swa)]
        q = rope(np.stack([rmsnorm(r, n["qn"], eps) for r in n["q"](h, gen).reshape(self.heads, hd)]), self.heads, hd, pos)
        src = l
        if l < self.own:
            k = n["k"](h, gen)
            v = n["v"](h, gen) if "v" in n else k
            one = np.ones(hd, F)
            v = np.stack([rmsnorm(r, one, eps) for r in v.reshape(kvh, hd)])
            k = rope(np.stack([rmsnorm(r, n["kn"], eps) for r in k.reshape(kvh, hd)]), kvh, hd, pos)
            self.state[l].append((k, v))
        else:                                   # the last sliding-window layer with a cache, or the last global one
            src = max(i for i in range(self.own) if bool(self.pat[i]) == bool(swa))
        lo = max(pos + 1 - self.win, 0) if swa else 0
        st = self.state[src][lo:]
        K, V = np.stack([s[0] for s in st], 1), np.stack([s[1] for s in st], 1)
        o = [attend(q[i], K[i * kvh // self.heads], V[i * kvh // self.heads], F(1), self.cache, lo) for i in range(self.heads)]
        x = put(x, rmsnorm(n["o"](np.concatenate(o), gen), n["pa"], eps), "att", l)
        h = rmsnorm(x, n["fn"], eps)
        d = n["down"](gelu(n["gate"](h, gen), n["up"](h, gen)), gen)
        if self.experts_n:
            d = rmsnorm(d, n["p1"], eps) + rmsnorm(self.experts(n, x), n["po"], eps)
        x = put(x, rmsnorm(d, n["pf"], eps), "ffn", l)
        if self.ple:
            x = x + rmsnorm(n["pj"](gelu(n["pg"](x), self.pin[l])), n["pn"], eps)
        return end(x * n["os"][0], l)

    def experts(self, n, x):
        xr = rmsnorm(x, np.ones(self.dim, F), self.eps) * (F(1) / np.sqrt(F(self.dim))) * n["rs"]
        l = np.array([LIB.ref_dot_f32(P(f32(r)), P(f32(xr)), self.dim) for r in n["router"]], F)
        sel = top_k(l, self.k("expert_used_count"))
        w = softmax_ranked(l[sel])
        xe, E, y = rmsnorm(x, n["p2"], self.eps), self.experts_n, None
        ff = n["egu"].M // E // 2
        for e, v in zip(sel, w):                # in rank order
            gu = part(n["egu"], 2 * e * ff, 2 * (e + 1) * ff)(xe)
            t = part(n["edn"], e * self.dim, (e + 1) * self.dim)(gelu(gu[:ff], gu[ff:])) * n["ds"][e] * v
            y = t if y is None else y + t
        return y

    def out(self, x):
        z = self.head(self.final(x))
        if self.cap:
            LIB.ref_softcap(P(z), len(z), self.cap)
        return z


class Muse(Model):
    """Muse Glimmer: Gemma's two kinds of layer, with a gate on the attention's output."""

    def ends(self):                             # (a Q4_K embedding stays what it is)
        return self.mat("token_embd.weight"), self.mat("output.weight", only=True)

    def make_rope(self):
        return Rope(freqs(self.hd, F(self.k("rope.freq_base_swa", self.k("rope.freq_base")))), pairs=True)

    def make_layer(self, l):
        b, n = "blk.%d." % l, {}
        for x, name in (("an", "attn_norm"), ("qn", "attn_q_norm"), ("kn", "attn_k_norm"), ("fn", "ffn_norm"), ("pa", "post_attention_norm"),
                        ("pf", "post_ffw_norm")):
            n[x] = self.vec(b + name + ".weight")
        names = "attn_q", "attn_k", "attn_v", "attn_gate"               # one matrix to the engine
        to_q8 = any(self.typ(b + x + ".weight") != 12 for x in names)
        n["q"], n["k"], n["v"], n["g"] = (self.mat(b + x + ".weight", to_q8=to_q8) for x in names)
        n["o"] = self.mat(b + "attn_output.weight")
        n["gate"], n["up"] = self.pair(b + "ffn_gate.weight", b + "ffn_up.weight", False)
        n["down"] = self.mat(b + "ffn_down.weight", True)
        return n

    def embed(self, t):
        return rmsnorm(self.emb.row(t), np.ones(self.dim, F), self.eps)

    def layer(self, l, x, pos, gen):
        n, st, swa, post = self.L[l], self.state[l], self.k("attention.sliding_window_pattern")[l], F(1e-8)
        h = rmsnorm(x, n["an"], self.eps)
        q, k = (np.stack([rmsnorm(r, n[w], self.eps) for r in n[c](h, gen).reshape(-1, self.hd)]) for c, w in (("q", "qn"), ("k", "kn")))
        if swa:
            q, k = self.rope(q, self.heads, self.hd, pos), self.rope(k, self.kvh, self.hd, pos)
        st.append((k, n["v"](h, gen).reshape(self.kvh, -1)))
        lo = max(pos + 1 - self.k("attention.sliding_window"), 0) if swa else 0
        K, V = np.stack([s[0] for s in st[lo:]], 1), np.stack([s[1] for s in st[lo:]], 1)
        o = np.concatenate([attend(q[i], K[i * self.kvh // self.heads], V[i * self.kvh // self.heads], self.scale, self.cache, lo)
                            for i in range(self.heads)])
        g = n["g"](h, gen)
        LIB.ref_sigmoid_mul(P(o), P(g), len(o))
        x = put(x, rmsnorm(n["o"](o, gen), n["pa"], post), "att", l)
        return end(put(x, rmsnorm(self.ffn(n, x, gen), n["pf"], post), "ffn", l), l)

    def out(self, x):
        z = self.head(self.final(x)) * F(self.k("logit_scale"))
        cap = F(self.k("final_logit_softcapping", 0.0))
        if cap:
            LIB.ref_softcap(P(z), len(z), cap)
        return z


class GptOss(Model):
    def ends(self):                             # (as every matrix of it but the experts' MXFP4: Q8_0 rows)
        emb = self.mat("token_embd.weight", to_q8=True)
        return emb, self.mat("output.weight", to_q8=True) if self.has("output.weight") else emb

    def make_rope(self):
        hd, theta = self.hd, F(self.k("rope.freq_base"))
        inv = freqs(hd, theta)
        if self.kv.get("gpt-oss.rope.scaling.type") != b"yarn":
            return Rope(inv)
        s = self.k("rope.scaling.factor")
        inv = yarn_by_dims(inv, hd, theta, s, self.k("rope.scaling.original_context_length"), self.k("rope.scaling.yarn_beta_fast"), self.k("rope.scaling.yarn_beta_slow"))
        return Rope(inv, F(LIB.ref_log(float(F(s))) * 0.1 + 1.0))

    def make_layer(self, l):
        b = "blk.%d." % l
        n = {"an": self.vec(b + "attn_norm.weight"), "fn": self.vec(b + "ffn_norm.weight" if self.has(b + "ffn_norm.weight") else b + "post_attention_norm.weight")}
        for x in "qkv":
            n[x], n["b" + x] = self.mat(b + "attn_%s.weight" % x, to_q8=True), self.vec(b + "attn_%s.bias" % x)
        n["o"], n["bo"] = self.mat(b + "attn_output.weight", to_q8=True), self.vec(b + "attn_output.bias")
        n["sink"] = self.vec(b + "attn_sinks.weight")
        n["router"], n["br"] = self.vec(b + "ffn_gate_inp.weight").reshape(-1, self.dim), self.vec(b + "ffn_gate_inp.bias")
        for x in ("gate", "up", "down"):
            n[x] = self.mat(b + "ffn_%s_exps.weight" % x, to_q8=True)
            n["b" + x] = self.vec(b + "ffn_%s_exps.bias" % x).reshape(self.k("expert_count"), -1)
        return n

    def layer(self, l, x, pos, gen):
        n, st = self.L[l], self.state[l]
        h = rmsnorm(x, n["an"], self.eps)
        q, k, v = (n[c](h) + n["b" + c] for c in "qkv")
        st.append((self.rope(k, self.kvh, self.hd, pos), v.reshape(self.kvh, -1)))
        q = self.rope(q, self.heads, self.hd, pos)
        lo = max(pos + 1 - self.k("attention.sliding_window"), 0) if l % 2 == 0 else 0
        K, V = np.stack([s[0] for s in st[lo:]], 1), np.stack([s[1] for s in st[lo:]], 1)
        o = [attend(q[i], K[i * self.kvh // self.heads], V[i * self.kvh // self.heads], self.scale, self.cache, lo, n["sink"][i:i + 1].copy())
             for i in range(self.heads)]
        x = put(x, n["o"](np.concatenate(o)) + n["bo"], "att", l)
        h = rmsnorm(x, n["fn"], self.eps)
        r = np.array([LIB.ref_dot_f32(P(f32(w)), P(h), self.dim) for w in n["router"]], F) + n["br"]
        sel = top_k(r, self.k("expert_used_count"))
        E, acc = len(r), np.zeros(self.dim, F)
        ff = n["gate"].M // E
        for e, w in sorted(zip(sel, softmax_ranked(r[sel]))):       # by id
            g, u = (f32(part(n[c], e * ff, (e + 1) * ff)(h)).copy() for c in ("gate", "up"))
            LIB.ref_oai_act(P(g), P(u), P(f32(n["bgate"][e])), P(f32(n["bup"][e])), ff)
            y = part(n["down"], e * self.dim, (e + 1) * self.dim)(g) + n["bdown"][e]
            LIB.ref_saxpy(P(acc), P(y), self.dim, w)
        return end(put(x, acc, "ffn", l), l)


class Qwen35(Model):
    """Qwen3.5 / 3.6 and Qwen3-Next: Gated DeltaNet layers, every full_attention_interval-th one attention with an
    output gate and RoPE on part of a head; a dense FFN or a mixture of experts. Qwen3-MoE: Qwen3's attention in
    every layer, a mixture without a shared expert. Generating reads what prompts do."""

    def setup(self):
        k = self.k
        self.q3m, self.next = self.arch == "qwen3moe", self.arch == "qwen3next"
        if self.arch != "qwen4exp":             # (a guessing layer behind them: no answer comes from it; Qwen4 has taken it off already)
            self.layers -= k("nextn_predict_layers", 0)
        self.every = 1 if self.q3m else k("full_attention_interval", 4)
        self.heads, self.kvh, self.hd = k("attention.head_count"), k("attention.head_count_kv"), k("attention.key_length")
        self.scale = LIB.ref_att_scale(self.hd)
        self.rope = Rope(freqs(self.hd if self.q3m else k("rope.dimension_count"), F(k("rope.freq_base"))))
        self.emb = self.mat("token_embd.weight", to_q8=True)
        self.head = self.mat("output.weight", to_q8=True) if self.has("output.weight") else self.emb
        self.norm, self.es, self.ls = self.vec("output_norm.weight"), None, None
        self.ids = ga.specials(self.g)[-1]      # ids from there on have no token
        self.L = [self.make_layer(l) for l in range(self.layers)]

    def floats(self, name):
        """A small matrix as binary32: the file's values, without a conversion to 8 bits."""
        dims, t, _ = self.g.tensors[name]
        return f32(ga.file_weights(self.g, name, int(np.prod(dims[1:])), dims[0]))

    def draft_block(self):
        """The guessing layer behind the last (nextn_predict_layers; docs/USAGE.md). No part of the contract, as Qwen4's below:
        the GPU's block takes the contract's steps, and tests/exact/gpu/test_draft.py compares the two."""
        b = "blk.%d.nextn." % self.layers
        self.eh, self.en, self.hn, self.sn = [self.mat(b + "eh_proj.weight")] + [self.vec(b + n + ".weight") for n in ("enorm", "hnorm", "shared_head_norm")]
        self.L.append(self.make_layer(self.layers))

    def draft(self, x, t, pos, st):
        """Logits for the token at pos + 2, from the last layer's output at position pos and the token t of pos + 1. st: the
        block's own state (a list), which has the positions before."""
        e, h = rmsnorm(self.emb.row(t), self.en, self.eps), rmsnorm(rmsnorm(x, self.norm, self.eps), self.hn, self.eps)
        self.state.append(st)
        try:
            x = self.layer(self.layers, self.eh(np.concatenate([e, h])), pos, True)
        finally:
            self.state.pop()
        return self.head(rmsnorm(x, self.sn, self.eps))

    def make_layer(self, l):
        b, n = "blk.%d." % l, {}
        n["an"] = self.vec(b + "attn_norm.weight")
        n["fn"] = self.vec(b + ("ffn_norm.weight" if self.q3m else "post_attention_norm.weight"))
        n["attn"] = (l + 1) % self.every == 0 or l == self.layers       # (the guessing layer attends)
        if n["attn"]:
            self.make_attn(n, b)
        else:
            self.make_deltanet(n, b)
        if self.has(b + "ffn_gate.weight"):
            n["gate"], n["up"] = self.pair(b + "ffn_gate.weight", b + "ffn_up.weight", False)
            n["down"] = self.mat(b + "ffn_down.weight")
        else:
            self.make_experts(n, b)
        return n

    def make_attn(self, n, b):
        for x in "qkv":                         # each in its own type
            n[x] = self.mat(b + "attn_%s.weight" % x)
        n["o"], n["qn"], n["kn"] = self.mat(b + "attn_output.weight"), self.vec(b + "attn_q_norm.weight"), self.vec(b + "attn_k_norm.weight")

    def make_experts(self, n, b):
        n["router"] = f32(self.floats(b + "ffn_gate_inp.weight").reshape(-1, self.dim))      # (F32, or BF16)
        n["egate"], n["eup"] = self.pair(b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight", False)
        n["edn"] = self.mat(b + "ffn_down_exps.weight")
        if not self.q3m:
            n["gate"], n["up"] = self.pair(b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight", False)
            n["down"], n["shg"] = self.mat(b + "ffn_down_shexp.weight"), self.floats(b + "ffn_gate_inp_shexp.weight").reshape(-1)

    def make_deltanet(self, n, b):
        hk, hv = self.k("ssm.group_count"), self.k("ssm.time_step_rank")
        r, n["out"] = hv // hk, self.mat(b + "ssm_out.weight")
        if self.has(b + "ssm_in.weight"):       # per key head: its q, its k, its r value heads, their z
            n["in"], per = [self.mat(b + "ssm_in.weight")], 2 * 128 + 2 * r * 128
            part = lambda o, w: [np.arange(g * per + o, g * per + o + w) for g in range(hk)]
            n["order"] = np.concatenate(part(0, 128) + part(128, 128) + part(256, r * 128) + part(256 + r * 128, r * 128))
        else:
            n["in"] = [self.mat(b + x) for x in ("attn_qkv.weight", "attn_gate.weight", "attn_qkv_gate.weight") if self.has(b + x)]
        if self.has(b + "ssm_beta_alpha.weight"):       # the beta rows of all, then the alpha rows
            w = self.floats(b + "ssm_beta_alpha.weight")
            n["b"], n["a"], n["key"] = w[:hv], w[hv:], [h % hk for h in range(hv)]
        elif self.next:                          # per key head: the beta rows of its value heads, then their alpha rows
            w = self.floats(b + "ssm_ba.weight").reshape(hk, 2, r, self.dim)
            n["b"], n["a"] = f32(w[:, 0].reshape(hv, -1)), f32(w[:, 1].reshape(hv, -1))
            n["key"] = [h // r for h in range(hv)]
        else:
            n["b"], n["a"] = self.floats(b + "ssm_beta.weight"), self.floats(b + "ssm_alpha.weight")
            n["key"] = [h % hk for h in range(hv)]
        n["taps"] = f32(self.vec(b + "ssm_conv1d.weight").reshape(-1, 4).T)
        n["A"], n["dtb"], n["gn"] = self.vec(b + "ssm_a"), self.vec(b + "ssm_dt.bias"), self.vec(b + "ssm_norm.weight")

    def layer(self, l, x, pos, gen):
        n = self.L[l]
        h = rmsnorm(x, n["an"], self.eps)
        x = put(x, self.attend(n, h, self.state[l], pos) if n["attn"] else self.deltanet(n, h, l), "att", l)
        h = rmsnorm(x, n["fn"], self.eps)
        return end(put(x, self.experts(n, h) if "router" in n else n["down"](swiglu(n["gate"](h), n["up"](h))), "ffn", l), l)

    def attend(self, n, h, st, pos):
        if not st:
            st.append({"kv": []})
        st = st[0]
        q, k, v, g = n["q"](h), n["k"](h), n["v"](h), None
        if not self.q3m:                        # W_q: per head its q rows, then its gate rows
            q = q.reshape(self.heads, 2, self.hd)
            q, g = q[:, 0], f32(q[:, 1]).reshape(-1)
        q = np.stack([rmsnorm(r, n["qn"], self.eps) for r in q.reshape(self.heads, -1)])
        k = np.stack([rmsnorm(r, n["kn"], self.eps) for r in k.reshape(self.kvh, -1)])
        q, k = self.rope(q, self.heads, self.hd, pos), self.rope(k, self.kvh, self.hd, pos)
        st["kv"].append((k, v.reshape(self.kvh, -1)))
        at = [st["kv"][c] for c in self.cells(n, f32(h), st, pos)]
        K, V = np.stack([s[0] for s in at], 1), np.stack([s[1] for s in at], 1)
        o = np.concatenate([attend(q[i], K[i * self.kvh // self.heads], V[i * self.kvh // self.heads], self.scale, self.cache)
                            for i in range(self.heads)])
        if g is not None:
            LIB.ref_sigmoid_mul(P(o), P(g), len(o))
        return n["o"](o)

    def cells(self, n, x, st, pos):
        return range(pos + 1)

    def gate(self, z, o):
        return swiglu(z, o)

    def deltanet(self, n, h, l):
        hk, hv = self.k("ssm.group_count"), self.k("ssm.time_step_rank")
        c = (2 * hk + hv) * 128
        if not self.state[l]:
            self.state[l] = [np.zeros((3, c), F), np.zeros((hv, 128, 128), F)]
        hist, S = self.state[l]
        w = np.concatenate([m(h) for m in n["in"]])
        if "order" in n:
            w = w[n["order"]]
        y, z = w[:c].copy(), w[c:].copy()
        LIB.ref_conv4(P(y), P(hist), P(n["taps"]), c)
        y = swiglu(y, np.ones(c, F)).reshape(-1, 128)
        q, k, v = y[:hk].copy(), y[hk:2 * hk].copy(), y[2 * hk:].copy()
        for i in range(hk):
            LIB.ref_l2norm(P(q[i]), 128, 1, F(1.0 / math.sqrt(128.0)))
            LIB.ref_l2norm(P(k[i]), 128, 0, 0.0)
        o, dec, beta, one = [], np.empty(1, F), np.empty(1, F), np.empty(128, F)
        for i in range(hv):
            a, b = (LIB.ref_dot_f32(P(f32(n[x][i])), P(h), self.dim) for x in "ab")
            LIB.ref_dn_gate(a, n["dtb"][i], n["A"][i], b, P(dec), P(beta))
            LIB.ref_dn_head(P(S[i]), P(q[n["key"][i]]), P(k[n["key"][i]]), P(v[i]), P(one), dec[0], beta[0])
            o.append(rmsnorm(one, n["gn"], self.eps))
        return n["out"](self.gate(z, np.concatenate(o)))

    def experts(self, n, h):
        l = np.array([LIB.ref_dot_f32(P(f32(r)), P(h), self.dim) for r in n["router"]], F)
        sel = top_k(l, self.k("expert_used_count"))
        ff, acc = n["eup"].M // len(l), np.zeros(self.dim, F)
        for e, w in sorted(zip(sel, softmax_ranked(np.where(np.isnan(l), F(-np.inf), l)[sel]))):      # by id
            y = part(n["edn"], e * self.dim, (e + 1) * self.dim)(swiglu(*(part(n[c], e * ff, (e + 1) * ff)(h) for c in ("egate", "eup"))))
            LIB.ref_saxpy(P(acc), P(y), self.dim, w)
        if "shg" in n:
            s = n["down"](swiglu(n["gate"](h), n["up"](h)))
            LIB.ref_saxpy(P(acc), P(s), self.dim, sig(LIB.ref_dot_f32(P(n["shg"]), P(h), self.dim)))
        return acc


class Qwen4(Qwen35):
    """Qwen4: hc copies of the residual stream, mixed into one before every block (hyper-connections); an attention
    layer attends to the blocks of cells its indexer picks; one layer adds rows of a table by the token's n-grams."""

    def setup(self):
        k = self.k
        self.layers -= k("nextn_predict_layers", 0)
        self.hc, self.lr, every = k("hyper_connection.count"), k("hyper_connection.low_rank"), k("full_attention_interval", 4)
        self.recurrent = k("attention.recurrent_layers", [(l + 1) % every != 0 for l in range(self.layers)])    # (not every file has the list)
        self.cr, self.topk = max(k("attention.compress_ratios")), k("attention.indexer.top_k")
        self.ih, self.ikl = k("attention.indexer.head_count"), k("attention.indexer.key_length")
        self.ng, self.per, self.eos = k("ple.ngram_size"), k("ple.heads_per_ngram"), k("ple.eos_token_id")
        self.table = ga.GGUF(self.path + ".ple")
        super().setup()
        self.mixers = [self.mixer("output_hc_", "down.weight")]
        self.inv = F(1) / F(self.hc)

    def vec(self, name):
        if name == "output_norm.weight":        # (its place is the last mixer's)
            return None
        return super().vec(name)

    def mixer(self, b, down="down_inject.weight"):
        if self.has(b + down):
            d = self.mat(b + down)
        else:                                   # two tensors, one matrix: Q4_K if both are, else both as Q8_0 rows
            two = [b + "down.weight", b + "inject.weight"]
            two = [self.mat(x, to_q8=[self.typ(y) for y in two] != [12, 12]) for x in two]
            assert two[0].prompt[0] == two[1].prompt[0]
            d = Matrix(two[0].M + two[1].M, two[0].K, (two[0].prompt[0], np.ascontiguousarray(np.concatenate([x.prompt[1] for x in two]))))
        return self.vec(b + "norm.weight").reshape(self.hc, -1), d, self.mat(b + "up.weight")

    def make_layer(self, l):
        b, n = "blk.%d." % l, {"attn": not self.recurrent[l]}
        n["m1"], n["m2"] = self.mixer(b + "hc_attn_"), self.mixer(b + "hc_ffn_")
        if n["attn"]:
            self.make_attn(n, b)
            for x in "qk":
                n["i" + x], n["in" + x] = self.mat(b + "indexer.%s_proj.weight" % x), self.vec(b + "indexer.%s_norm.weight" % x)
        else:
            self.make_deltanet(n, b)
        self.make_experts(n, b)
        if l in self.k("ple.layers"):
            n["pk"], n["pv"] = self.mat(b + "ple_key.weight"), self.mat(b + "ple_value.weight")
            n["pn"] = [self.vec(b + "ple_norm_%s.weight" % x).reshape(self.hc, -1) for x in ("key", "query", "conv")]
            n["pw"] = f32(self.floats(b + "ple_conv1d.weight").reshape(-1, 4).T)
        return n

    def start(self):
        super().start()
        self.toks, self.phist = [], [np.zeros((3, self.hc * self.dim), F) for _ in range(self.ng)]

    def draft_block(self):
        """The layer after the last (nextn_predict_layers): it guesses the token after the next (docs/QWEN4.md
        "Drafting"). A guess is never given out, so this is no part of the contract; the GPU's block takes the
        contract's steps all the same, and tests/exact/gpu/test_draft.py compares the two."""
        b = "blk.%d." % self.layers
        self.eh, self.en, self.hn = self.mat(b + "nextn.eh_proj.weight"), self.vec(b + "nextn.enorm.weight"), self.vec(b + "nextn.hnorm.weight").reshape(self.hc, -1)
        self.dmix = self.mixer(b + "nextn.hc_head_", "down.weight")
        self.L.append(self.make_layer(self.layers))

    def draft(self, res, t, pos, st):
        """Logits for the token at pos + 2, from the streams after position pos and the token t of pos + 1. st: the
        block's own state (a list), which has the positions before."""
        e, h = rmsnorm(self.emb.row(t), self.en, self.eps), [rmsnorm(s, w, self.eps) for s, w in zip(res, self.hn)]
        self.state.append(st)
        try:
            res = self.layer(self.layers, np.stack([self.eh(np.concatenate([e, s])) for s in h]), pos, True)
        finally:
            self.state.pop()
        return self.head(self.mix(res, self.dmix, False)[0])

    def embed(self, t):
        self.toks.append(t)
        return np.stack([self.emb.row(t)] * self.hc)

    def norms(self, r, w):
        return np.stack([rmsnorm(a, b, self.eps) for a, b in zip(r, w)])

    def mix(self, res, m, inject=True):
        """The streams as one, and each one's share of what is added next."""
        xn = self.norms(res, m[0])
        lo = m[1](xn.reshape(-1))
        w = [F(sig(v * self.inv)) * F(2) for v in lo[self.lr:]] if inject else None
        g = f32(m[2](swiglu(lo[:self.lr] * self.inv, np.ones(self.lr, F))))
        xn = f32(xn.reshape(-1)).copy()
        LIB.ref_sigmoid_mul(P(xn), P(g), len(xn))
        xn = xn.reshape(self.hc, -1)
        x = xn[0]
        for r in xn[1:]:
            x = x + r
        return x * self.inv, w

    def layer(self, l, res, pos, gen):
        n = self.L[l]
        if "pk" in n:
            res = self.ngrams(n, res, pos)
        x, w = self.mix(res, n["m1"])
        o = STEER[0]("att", l, self.attend(n, x, self.state[l], pos) if n["attn"] else self.deltanet(n, x, l))
        res = np.stack([r + o * v for r, v in zip(res, w)])
        x, w = self.mix(res, n["m2"])
        o = STEER[0]("ffn", l, self.experts(n, f32(x)))
        return STEER[0]("out", l, np.stack([r + o * v for r, v in zip(res, w)]))

    def final(self, res):
        return self.mix(res, self.mixers[0], False)[0]

    def out(self, res):
        return self.head(self.final(res))

    def gate(self, z, o):
        o = f32(o).copy()
        LIB.ref_sigmoid_mul(P(o), P(f32(z)), len(o))
        return o

    def cells(self, n, x, st, pos):
        """The indexer: a key per block of cr cells; once more blocks than top_k / cr are complete, the best and the
        tail that is not a block yet."""
        cr = self.cr
        raw = st.setdefault("raw", [])
        raw.append(n["ik"](x))
        if len(raw) % cr == 0:
            p = raw[-cr]
            for r in raw[1 - cr:]:
                p = p + r
            p = rmsnorm(p * (F(1) / F(cr)), n["ink"], self.eps)
            st.setdefault("pool", []).append(f32(self.rope(p, 1, self.ikl, pos + 1 - cr)[0]))
        pool, top = st.get("pool", []), self.topk // cr
        if len(pool) <= top:
            return range(pos + 1)
        q = [self.rope(rmsnorm(r, n["inq"], self.eps), 1, self.ikl, pos)[0] for r in n["iq"](x).reshape(self.ih, -1)]
        score = []
        for p in pool:
            s = F(0)
            for r in q:
                d = LIB.ref_dot_f32(P(f32(r)), P(p), self.ikl)
                s = F(d if d > 0 else 0) + s
            score.append(s)
        return [c for b in sorted(top_k(np.array(score, F), top)) for c in range(b * cr, b * cr + cr)] + list(range(len(pool) * cr, pos + 1))

    def ngrams(self, n, res, pos):
        c, mult = [self.toks[pos]], self.k("ple.layer_multipliers")
        for s in range(1, self.ng):             # the token s back; from an end of text or the start on: end of text
            c.append(self.eos if pos < s or (s > 1 and c[-1] == self.eos) else self.toks[pos - s])
        m, rows = c[0] * mult[0] % 2**64, []
        voc, off = self.k("ple.head_vocab_sizes"), self.k("ple.head_offsets")
        K, M = self.table.tensors["per_layer_token_embd.weight"][0]
        for s in range(1, self.ng):
            m ^= c[s] * mult[s] % 2**64
            for h in range((s - 1) * self.per, s * self.per):
                r = m % voc[h] + off[h]
                rows.append(ga.file_weights(self.table, "per_layer_token_embd.weight", M, K, r, r + 1)[0])
        e = f32(np.concatenate(rows))
        key, v = self.norms(n["pk"](e).reshape(self.hc, -1), n["pn"][0]), n["pv"](e)
        q, r, g = self.norms(res, n["pn"][1]), F(1) / np.sqrt(F(self.dim)), []
        for a, b in zip(key, q):
            s = F(LIB.ref_dot_f32(P(f32(a)), P(f32(b)), self.dim)) * r
            t = np.sqrt(max(abs(s), F(1e-6)))
            g.append(v * F(sig(-t if s < 0 else F(0) if s == 0 else t)))
        g = np.stack(g)
        y = f32(self.norms(g, n["pn"][2]).reshape(-1)).copy()
        LIB.ref_conv4(P(y), P(self.phist[pos % self.ng]), P(n["pw"]), len(y))
        return res + (g + swiglu(y, np.ones(len(y), F)).reshape(self.hc, -1))


class Inkling(Model):
    """Inkling 2 Mini: some layers run several times (a loop); attention without RoPE, a bias by distance instead; short
    convolutions; every block looks back at the ends of earlier groups of layers."""

    def setup(self):
        k = self.k
        self.heads, self.kvh, self.hd = k("attention.head_count")[0], k("attention.head_count_kv")[0], k("attention.key_length")
        self.scale, self.isd, self.nrel = LIB.ref_att_scale(self.hd), LIB.ref_att_scale(self.dim), k("attention.relative_length")
        self.start_l, self.end_l, self.passes, self.block = k("loop.start"), k("loop.end"), k("loop.count"), k("attn_res.block_size")
        self.emb, self.head = self.mat("token_embd.weight", to_q8=True), self.mat("output.weight", to_q8=True)
        self.en, self.norm, self.oq = self.vec("token_embd_norm.weight"), self.vec("output_norm.weight"), self.vec("output_res_query.weight")
        self.ids, self.es, self.ls = k("vocab_size_unpadded"), None, None
        self.head = part(self.head, 0, self.ids)
        self.one = np.ones(max(2 * self.dim, 256), F)       # (or a head's width)
        self.c5, self.c9 = F(1) / np.sqrt(F(5)), F(1) / np.sqrt(F(9))
        self.L = [self.make_layer(l) for l in range(self.layers)]
        core = list(range(self.start_l, self.end_l))
        self.visits = [(l, 0) for l in range(self.end_l)] + [(l, p) for p in range(1, self.passes) for l in core] + [(l, 0) for l in range(self.end_l, self.layers)]

    def small(self, name):
        """An F32 or BF16 tensor as binary32, rows first."""
        dims, t, _ = self.g.tensors[name]
        if t == 0:
            return self.vec(name).reshape(dims[::-1])
        assert t == 30, name
        return (np.frombuffer(self.g.raw(name, 2 * int(np.prod(dims))).tobytes(), "<u2").astype(np.uint32) << 16).view(F).reshape(dims[::-1])

    def make_layer(self, l):
        b, n = "blk.%d." % l, {"swa": self.k("attention.sliding_window_pattern")[l]}
        n["an"] = [self.vec(b + x) for x in (["attn_norm.weight"] * 3 if n["swa"] else ["attn_%s_inp_norm.weight" % c for c in "qkv"])]
        n["fn"], n["fq"] = self.vec(b + "ffn_norm.weight"), self.vec(b + "ffn_res_query.weight")
        for x, name in (("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("r", "attn_rel"), ("g", "attn_gate"), ("o", "attn_output")):
            n[x] = self.mat(b + name + ".weight", to_q8=True)
        for x, name in (("ck", "attn_k_conv"), ("cv", "attn_v_conv"), ("co", "attn_post_conv"), ("cf", "ffn_post_conv")):
            n[x] = f32(self.small(b + name + ".weight").T)      # by tap, the oldest first
        n["qc"], n["rc"] = self.small(b + "attn_q_clip.weight"), self.small(b + "attn_rel_clip.weight")
        n["tab"], n["sink"] = f32(self.small(b + "attn_rel_bias.weight").T), f32(self.small(b + "attn_sink_proj.weight"))
        if l:
            n["aq"] = self.vec(b + "attn_res_query.weight").reshape(-1, self.dim)
        if not n["swa"]:
            n["tk"], n["tv"] = f32(self.small(b + "attn_k_conv_proj.weight")), f32(self.small(b + "attn_v_conv_proj.weight"))
        if self.start_l <= l < self.end_l:
            n["mq"] = self.vec(b + "loop_msg_query.weight").reshape(4, -1)
            n["ctl"] = [(f32(self.small(b + "loop_%s_ctrl_down.weight" % c)), f32(self.small(b + "loop_%s_ctrl_forget.weight" % c).T),
                         f32(self.small(b + "loop_%s_ctrl_gain.weight" % c).T)) for c in ("q", "k", "v", "ffn")]
        n["router"], n["pb"] = f32(self.small(b + "ffn_gate_inp.weight")), self.vec(b + "exp_probs_b.bias")
        n["egu"], n["edn"] = self.mat(b + "ffn_gate_up_exps.weight"), self.mat(b + "ffn_down_exps.weight", to_q8=True)
        n["egs"], n["eds"] = (self.vec(b + x) if self.has(b + x) else None for x in ("ffn_gate_up_exps.scale", "ffn_down_exps.scale"))
        return n

    def dots(self, m, x):
        x = f32(x)
        return np.array([LIB.ref_dot_f32(P(f32(r)), P(x), len(x)) for r in m], F)

    def unit(self, x):
        return rmsnorm(x, self.one[:len(x)], F(1e-6))

    def mix(self, states, queries):
        """states: normed, oldest first. Per query their weighted sum, the weights softmax(state . query / sqrt(dim))."""
        out = []
        for q in queries:
            s = self.dots(states, q) * self.isd
            m = s[0]
            for v in s[1:]:
                m = v if v > m else m
            e, t = [cut(F(LIB.ref_exp(float(v - m)))) for v in s], F(0)
            for v in e:
                t = t + v
            y = np.zeros(self.dim, F)
            for v, st in zip(e, states):
                LIB.ref_saxpy(P(y), P(f32(st)), self.dim, v / t)
            out.append(y)
        return out

    def control(self, cur, msg, ctl):
        """(1 - forget) cur + gain msg."""
        d = self.dots(ctl[0], np.concatenate([self.unit(cur), self.unit(msg)]))
        out = []
        for m in ctl[1:]:
            y = np.zeros(self.dim, F)
            for v, col in zip(d, m):
                LIB.ref_saxpy(P(y), P(f32(col)), self.dim, v)
            LIB.ref_softcap(P(y), self.dim, 1.0)
            out.append(y)
        return (cur - out[0] * cur) + out[1] * msg

    def conv(self, x, taps, hist, dyn=None):
        """x: this position's row; hist: the three before it, moved on. dyn: per head four more taps, the newest first."""
        old, y = [f32(x)] + [h.copy() for h in hist[::-1]], f32(x).copy()
        LIB.ref_conv4(P(y), P(hist), P(taps), len(y))
        if dyn is not None:
            w = len(y) // len(dyn)
            for h, t in enumerate(dyn):
                yh = y[h * w:(h + 1) * w].copy()
                for g in range(4):
                    LIB.ref_saxpy(P(yh), P(f32(old[g][h * w:(h + 1) * w])), w, t[g])
                y[h * w:(h + 1) * w] = yh
        return (f32(x) + y) * (self.c5 if dyn is None else self.c9)

    def clip(self, x, t):
        """Rows no longer than t."""
        out, t = f32(x).copy(), F(t)
        for r in out:
            z = np.zeros(-(-len(r) // 32) * 32, F)
            z[:len(r)] = r
            n = np.sqrt(F(LIB.ref_dot_f32(P(z), P(z), len(z))))
            r *= t / (n if n > t else t)
        return out

    def visit(self, l, i, cur, blocks, msg, pos):
        """One layer; i: which visit, so which cache. blocks: the normed ends of the groups before."""
        n, x0, st, kvh, hd = self.L[l], cur, self.state[i], self.kvh, self.hd
        if not st:
            st += [[], [np.zeros((3, c), F) for c in (kvh * hd, kvh * hd, self.dim, self.dim)]]
        kv, hist = st
        inp = [cur] * 3
        if l:
            m = self.mix(blocks + [self.unit(cur)], n["aq"])
            inp = [m[0]] * 3 if n["swa"] else m
        if msg is not None:
            msg = self.mix(msg, n["mq"])
            inp = [self.control(inp[j], msg[j], n["ctl"][j]) for j in range(3)]
        hq, hk, hv = (rmsnorm(inp[j], n["an"][j], self.eps) for j in range(3))
        dk, dv = (None, None) if n["swa"] else (self.dots(n["tk"], hk).reshape(kvh, 4), self.dots(n["tv"], hv).reshape(kvh, 4))
        k = self.clip(self.conv(n["k"](hk), n["ck"], hist[0], dk).reshape(kvh, hd), self.k("attention.qk_clip"))
        v = np.stack([self.unit(r) for r in self.conv(n["v"](hv), n["cv"], hist[1], dv).reshape(kvh, hd)])
        q = self.clip(n["q"](hq).reshape(self.heads, hd) * n["qc"], self.k("attention.qk_clip"))
        r = self.clip(n["r"](hq).reshape(self.heads, -1) * n["rc"], self.k("attention.relative_clip"))
        floor = self.k("attention.log_scale_floor")
        if not n["swa"] and pos + 1 > floor:
            tau = F(1.0 + float(F(self.k("attention.log_scale_alpha"))) * LIB.ref_log(float(pos + 1) / float(floor)))
            q, r = q * tau, r * tau
        sink = self.dots(n["sink"], hq)
        kv.append((k, v))
        lo = max(pos + 1 - self.k("attention.sliding_window"), 0) if n["swa"] else 0
        K, V = np.stack([s[0] for s in kv[lo:]], 1), np.stack([s[1] for s in kv[lo:]], 1)
        o, ext = [], n["tab"].shape[1]
        for h in range(self.heads):
            b = np.zeros(ext, F)                # by distance
            for j in range(self.nrel):
                LIB.ref_saxpy(P(b), P(f32(n["tab"][j])), ext, r[h][j])
            d = pos - np.arange(lo, pos + 1)
            bias = f32(np.where(d < ext, b[np.minimum(d, ext - 1)], F(0)))
            y, g = np.empty(hd, F), h * kvh // self.heads
            LIB.ref_attend_bias(P(f32(q[h])), P(f32(K[g])), P(f32(V[g])), lo, len(d), hd, self.scale, 512, self.cache, P(f32([sink[h]])), P(bias), P(y))
            o.append(y)
        o = f32(np.concatenate(o))
        LIB.ref_sigmoid_mul(P(o), P(f32(n["g"](hq))), len(o))
        o = self.conv(n["o"](o), n["co"], hist[2])
        if l % self.block == 0:
            blocks.append(self.unit(x0))
            cur = o
        else:
            cur = x0 + o
        h = self.mix(blocks + [self.unit(cur)], [n["fq"]])[0]
        if msg is not None:
            h = self.control(h, msg[3], n["ctl"][3])
        return cur + self.conv(self.experts(n, rmsnorm(h, n["fn"], self.eps)), n["cf"], hist[3])

    def experts(self, n, h):
        E, used, acc = len(n["router"]), self.k("expert_used_count"), np.zeros(self.dim, F)
        p = np.array([sig(v) for v in self.dots(n["router"], h)], F)
        sel = top_k(p + n["pb"], used)
        t = F(0)
        for e in sel:
            t = t + p[e]
        t, ff = t + F(1e-20), n["egu"].M // E // 2
        beta, up = F(self.k("activation.situ_beta")), F(self.k("activation.situ_linear_beta"))
        for e in sorted(sel):                   # by id
            w = p[e] / t * F(self.k("expert_weights_scale"))
            gu = part(n["egu"], 2 * e * ff, 2 * (e + 1) * ff)(h)
            if n["egs"] is not None:
                gu = gu * n["egs"][e]
            g, a, u = f32(gu[:ff]).copy(), f32(gu[:ff]).copy(), f32(gu[ff:]).copy()
            LIB.ref_softcap(P(a), ff, beta)
            LIB.ref_sigmoid_mul(P(a), P(g), ff)
            LIB.ref_softcap(P(u), ff, up)
            y = part(n["edn"], e * self.dim, (e + 1) * self.dim)(a * u)
            LIB.ref_saxpy(P(acc), P(y), self.dim, w if n["eds"] is None else w * n["eds"][e])
        return acc

    def start(self):
        self.pos, self.state = 0, [[] for _ in self.visits]

    def step(self, t, gen=False):
        x, blocks = rmsnorm(self.emb.row(t), self.en, self.eps), []
        prelude = before = bank = None
        for i, (l, p) in enumerate(self.visits):
            if l == self.start_l:
                if p == 0:
                    prelude, before = x, list(blocks)
                else:                           # the pass before: the ends of its groups but the first's start, and its own
                    bank = blocks[len(before) + 1:] + [self.unit(x)]
                    x, blocks = prelude, list(before)
            x = self.visit(l, i, x, blocks, bank if p else None, self.pos)
        self.pos += 1
        self.last = blocks + [self.unit(x)]
        return self.out(self.last)

    def final(self, st):
        return rmsnorm(self.mix(st, [self.oq])[0], self.norm, self.eps)

    def out(self, st):
        z = f32(self.head(self.final(st))).copy()
        LIB.ref_softcap(P(z), len(z), F(self.k("final_logit_softcapping")))
        return z


def cut(v):
    """"Too small" (docs/EXACT.md): what an exponential or a sigmoid gives counts as zero below 2^-64."""
    return F(0) if v < F(2.0 ** -64) else v


def sig(v):
    """1 / (1 + exp(-v)) in binary64, rounded once."""
    return cut(F(1.0 / (LIB.ref_exp(-float(v)) + 1.0)))


def gelu(gate, up):
    g, up = f32(gate).copy(), f32(up)
    LIB.ref_gelu_mul(P(g), P(up), len(g))
    return g


def softmax_ranked(l):
    """Weights of the chosen experts from their logits, in rank order: (float) exp(l - l_0) in binary64, over their sum."""
    e, s = [cut(F(LIB.ref_exp(float(v - l[0])))) for v in l], F(0)
    for v in e:
        s = s + v
    return [v / s for v in e]


def relu2(x):
    """max(x, 0)^2, +0 for a zero of either sign."""
    m = np.where(x > 0, x, F(0))
    return m * m


def top_k(score, k):
    """The ids of the k largest scores, the lower id first among equals; NaN as -inf."""
    s = np.where(np.isnan(score), F(-np.inf), score) + F(0)
    return [int(i) for i in np.argsort(-s, kind="stable")[:k]]


def logprob(z, i):
    """ln p of one id, as logprobs()."""
    p = f32(z).copy()
    LIB.ref_softmax_ml(P(p), len(p), None)
    best = int(np.argmax(z))
    lz = LIB.ref_log(float(p[best]))
    return lz if i == best else (float(z[i]) - float(z[best])) + lz


def logprobs(z, top):
    """The likeliest id (the lower of equals), its ln p and those of the `top` likeliest: p of the largest logit by
    the contract's softmax, its log in binary64; any other's is its logit's distance added to that."""
    p = z.copy()
    LIB.ref_softmax_ml(P(p), len(p), None)
    order = np.argsort(-z, kind="stable")[:max(top, 1)]
    best, lz = int(order[0]), None
    lz = LIB.ref_log(float(p[best]))
    lp = [(int(i), (float(z[i]) - float(z[best])) + lz) for i in order]
    return best, (lp[0][1], lp[:top])
