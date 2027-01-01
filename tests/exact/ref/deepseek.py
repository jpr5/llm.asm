"""deepseek.py -- DeepSeek V4.1 (GGUF deepseek41) by the exact-mode contract, one token at a time: model.py's operations in
the order docs/EXACT.md gives ("DeepSeek V4.1"). Text only; without the drafter's layers.

A step reads the token's n-gram rows, then every layer: the coefficients of the four residual streams, attention over a
window and over chosen rows of a compressed cache, the coefficients again, the experts.
"""
import numpy as np

import model as M
from model import F, P, attend, cut, f32, freqs, part, rmsnorm, sig, swiglu, top_k, yarn_by_dims

TINY = F(2.0 ** -64)


# ---- rounding to small floats: what the model keeps between tokens is rounded as it was in training ----
def round_to(v, low, bits):
    """v to the nearest float with this many bits after the leading one, ties to even; below 2^low the step stays the same."""
    e = np.maximum(np.frexp(np.abs(v))[1] - 1, low)
    step = np.ldexp(F(1), e - bits).astype(F)
    return np.where(v == 0, F(0), np.rint(v / step) * step).astype(F)


def fp8(v):
    return round_to(v, -6, 3)


def fp4(v):
    return round_to(v, 0, 1)


def power_above(m, top):
    """2^ceil(log2(m / top)), the quotient by one multiplication."""
    f, e = np.frexp(m * (F(1) / F(top)))
    return np.ldexp(F(1), np.where(f == 0.5, e - 1, e)).astype(F)


def keep_window(x):
    """E4M3, a power of two for every 32 values."""
    v = f32(x).reshape(-1, 32)
    s = power_above(np.maximum(np.abs(v).max(1), F(1e-4)), 448)[:, None]
    return (fp8(np.clip(v / s, F(-448), F(448))) * s).reshape(-1)


def keep_index(x):
    """E2M1, a power of two for every 32 values: twice the values as whole numbers, and half the scales."""
    v = f32(x).reshape(-1, 32)
    m = np.abs(v).max(1)
    s = np.where(m < TINY, F(0), power_above(np.maximum(m, TINY), 6)).astype(F)
    c = np.zeros(v.shape, F)
    c[s > 0] = fp4(np.clip(v[s > 0] / s[s > 0][:, None], F(-6), F(6))) * F(2)
    return c.astype(np.int64), s * F(0.5)


def keep_row(x):
    """E2M1, an E4M3 scale for every 16 values."""
    v = f32(x).reshape(-1, 16)
    s = fp8(np.maximum(np.abs(v).max(1), F(6 * 2.0 ** -9)) / F(6))[:, None]
    return (fp4(np.clip(v / s, F(-6), F(6))) * s).reshape(-1)


def table_row(g, r):
    """A row of the table of n-gram rows. GGUF type 43: per 32 values a byte s, then E4M3 codes, times 2^(s - 127)."""
    K, rows = g.tensors["per_layer_token_embd.weight"][0]
    if g.tensors["per_layer_token_embd.weight"][1] != 43:
        return M.ga.file_weights(g, "per_layer_token_embd.weight", rows, K, r, r + 1)[0]
    at = g.data + g.tensors["per_layer_token_embd.weight"][2] + r * (K // 32 * 33)
    b = np.array(g.m[at:at + K // 32 * 33]).reshape(-1, 33)
    c = b[:, 1:].astype(np.int32)
    e, m = c >> 3 & 15, c & 7
    v = np.where(e > 0, np.ldexp(F(1), e - 10) * (8 + m), m * F(2.0 ** -9)).astype(F)
    return (np.where(c > 127, -v, v) * np.ldexp(F(1), b[:, :1].astype(np.int32) - 127)).astype(F).reshape(-1)


def chain(pairs, n):
    """The sum of w * v over (w, v), each step fused, from +0."""
    out = np.zeros(n, F)
    for w, v in pairs:
        M.LIB.ref_saxpy(P(out), P(f32(v)), n, F(w))
    return out


def expf(v):
    return F(M.LIB.ref_expf(F(v)))


def in_order(v):
    s = v[0]
    for x in v[1:]:
        s = s + x
    return s


class DeepSeek(M.Model):
    def setup(self):
        k = self.k
        self.heads, self.hd, self.scale = k("attention.head_count"), k("attention.key_length"), M.LIB.ref_att_scale(k("attention.key_length"))
        self.ratio, self.kv_from, self.index_from = k("attention.compress_ratios")[:self.layers], k("attention.kv_source_layers"), k("attention.indexer.source_layers")
        self.window, self.topk, self.ih = k("attention.sliding_window"), k("attention.indexer.top_k"), k("attention.indexer.head_count")
        self.cand, self.cblocks, self.csize = (k("attention.indexer." + x) for x in ("candidate_source_layer", "candidate_top_k_blocks", "candidate_block_size"))
        self.iscale = F(M.LIB.ref_att_scale(k("attention.indexer.key_length"))) * F(M.LIB.ref_att_scale(self.ih))
        self.groups, self.rot, self.hc = k("attention.output_group_count"), k("rope.dimension_count"), k("hyper_connection.count")
        self.rounds, self.heps = k("hyper_connection.sinkhorn_iterations"), F(k("hyper_connection.epsilon"))
        self.ng, self.per, self.ple, self.map = k("ple.ngram_size"), k("ple.heads_per_ngram"), k("ple.layers"), k("engram.token_map")
        self.table = M.ga.GGUF(self.path + ".ple") if self.ple else None
        self.rwin = M.Rope(freqs(self.rot, F(k("rope.freq_base"))), pairs=True)
        theta = F(k("attention.compress_rope_freq_base"))
        self.rcomp = M.Rope(yarn_by_dims(freqs(self.rot, theta), self.rot, theta, k("rope.scaling.factor"), k("rope.scaling.original_context_length"),
                                           k("rope.scaling.yarn_beta_fast"), k("rope.scaling.yarn_beta_slow")), pairs=True)
        self.emb, self.head = self.mat("token_embd.weight", to_q8=True), self.mat("output.weight", to_q8=True)
        self.norm, self.ids, self.ones = self.vec("output_norm.weight"), self.head.M, np.ones(self.hc * self.dim, F)
        self.L = [self.make_layer(l) for l in range(self.layers)]

    def make_layer(self, l):
        b, n = "blk.%d." % l, {}
        for x in ("attn_q_a", "attn_q_b", "attn_kv", "attn_output_a", "attn_output_b", "attn_compressor_kv", "attn_compressor_gate", "indexer.attn_k",
                  "indexer.attn_q_b", "indexer.proj", "engram_kv", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            if self.has(b + x + ".weight"):
                n[x] = self.mat(b + x + ".weight", to_q8=True)
        for x in ("attn_norm", "attn_q_a_norm", "attn_kv_a_norm", "attn_sinks", "attn_compressor_norm", "indexer.k_norm", "engram_gate", "ffn_norm", "ffn_gate_inp",
                  "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
            if self.has(b + x + ".weight"):
                n[x] = self.vec(b + x + ".weight")
        n["bias"] = self.vec(b + "exp_probs_b.bias")
        n["clamp"] = [F(self.k("swiglu_clamp_" + x)[l]) for x in ("exp", "shexp")]
        n["rope"] = self.rcomp if self.ratio[l] else self.rwin
        return n

    def start(self):
        self.pos, self.toks = 0, []
        self.state = [{"win": [], "raw": [], "rows": [], "keys": []} for _ in range(self.layers)]

    def step(self, t, gen=False):
        self.toks.append(t)
        x, pre = np.stack([self.emb.row(t)] * self.hc), [F(1)] + [F(0)] * (self.hc - 1)
        self.chosen = self.pool = None
        for l, n in enumerate(self.L):
            if l in self.ple:
                x = self.ngrams(n, x, self.ple.index(l))
            for block, f in (("attn", self.attention), ("ffn", self.experts)):
                c = self.coefficients(n, block, x)
                o = M.STEER[0]({"attn": "att"}.get(block, block), l, f(l, n, rmsnorm(chain(zip(pre, x), self.dim), n[block + "_norm"], self.eps)))
                pre, x = c[0], np.stack([chain([*zip(c[2][:, s], x), (c[1][s], o)], self.dim) for s in range(self.hc)])
            x = M.STEER[0]("fold", l, x)
        self.pos += 1
        self.last = chain(zip(pre, x), self.dim)
        return self.out(self.last)

    def out(self, x):
        return self.head(rmsnorm(x, self.norm, self.eps))

    # ---- the residual streams ----
    def coefficients(self, n, block, x):
        """What the next block reads of each stream, what each gets of this block's output, and what of the others."""
        h, xn = self.hc, rmsnorm(x.reshape(-1), self.ones, self.eps)
        m = np.array([M.LIB.ref_dot_f32(P(f32(w)), P(xn), len(xn)) for w in n["hc_%s_fn" % block].reshape(-1, len(xn))], F)
        s, b = n["hc_%s_scale" % block], n["hc_%s_base" % block]
        pre = [sig(m[i] * s[0] + b[i]) + self.heps for i in range(h)]
        post = [F(2) * sig(m[i] * s[1] + b[i]) for i in range(h, 2 * h)]
        c = (m[2 * h:] * s[2] + b[2 * h:]).reshape(h, h)
        c = np.array([[expf(v - r.max()) for v in r] for r in c], F)
        c = np.stack([r / in_order(r) + self.heps for r in c])
        for i in range(self.rounds):            # rows, then columns; the first time the rows have just been done
            if i:
                c = np.stack([r / (in_order(r) + self.heps) for r in c])
            c = c / (in_order(c) + self.heps)
        return pre, post, c

    def ngrams(self, n, x, i):
        """Rows of the table by the last 2, 3, .. tokens, added to each stream as far as they fit it."""
        mult = self.k("ple.layer_multipliers")[i * self.ng:]
        at = i * (self.ng - 1) * self.per
        voc, off = self.k("ple.head_vocab_sizes")[at:], self.k("ple.head_offsets")[at:]
        m, e = 0, []
        for s in range(self.ng):
            t = self.toks[self.pos - s] if self.pos >= s else self.k("engram.pad_token_id")
            m ^= self.map[t] * mult[s] % 2 ** 64
            for h in range((s - 1) * self.per, s * self.per) if s else ():
                r = m % voc[h] + off[h]
                e.append(table_row(self.table, r))
        kv = n["engram_kv"](np.concatenate(e)).reshape(self.hc + 1, -1)
        out = []
        for s in range(self.hc):
            q, k = rmsnorm(x[s], n["engram_gate"].reshape(self.hc, -1)[s], self.eps), rmsnorm(kv[s], self.ones[:self.dim], self.eps)
            d = F(M.LIB.ref_dot_f32(P(k), P(q), self.dim)) * (F(1) / np.sqrt(F(self.dim)))
            a = np.sqrt(max(abs(d), F(1e-6)))
            out.append(x[s] + kv[self.hc] * sig(-a if d < 0 else F(0) if d == 0 else a))
        return np.stack(out)

    # ---- attention ----
    def turn(self, n, rows, pos, back=False):
        """The last `rot` values of each row, turned to a position (or back from it)."""
        rows = f32(rows).copy()
        w = rows.shape[1]
        r = n["rope"]
        if back:                                # (q was turned to this position before: its angles are there)
            c, s = r.memo[pos]
            r = M.Rope(r.inv, pairs=True)
            r.memo[pos] = c, -s
        rows[:, w - self.rot:] = r(rows[:, w - self.rot:], len(rows), self.rot, pos)
        return rows

    def attention(self, l, n, h):
        st, pos, ratio = self.state[l], self.pos, self.ratio[l]
        qr = rmsnorm(n["attn_q_a"](h), n["attn_q_a_norm"], self.eps)
        q = self.turn(n, n["attn_q_b"](qr).reshape(self.heads, -1), pos)
        st["win"] = (st["win"] + [keep_window(self.turn(n, rmsnorm(n["attn_kv"](h), n["attn_kv_a_norm"], self.eps)[None], pos)[0])])[-self.window:]
        cells = list(st["win"])
        if ratio:
            if l in self.kv_from:
                self.src = st
                self.compress(n, h, st, ratio)
            if l in self.index_from:
                self.chosen = self.choose(l, n, h, qr)
            cells += [self.src["rows"][j] for j in self.chosen]
        K = np.stack(cells)
        o = np.stack([attend(q[i], K, K, self.scale, 0, 0, n["attn_sinks"][i:i + 1].copy()) for i in range(self.heads)])
        o = self.turn(n, o, pos, True).reshape(self.groups, -1)
        w = n["attn_output_a"].M // self.groups
        return n["attn_output_b"](np.concatenate([part(n["attn_output_a"], g * w, (g + 1) * w)(o[g]) for g in range(self.groups)]))

    def compress(self, n, h, st, ratio):
        """One row of `ratio` tokens, and its key for the index, once the last of them is there."""
        st["raw"].append((n["attn_compressor_kv"](h), n["attn_compressor_gate"](h) if ratio > 1 else None))
        if len(st["raw"]) < ratio:
            return
        raw, st["raw"], at = st["raw"], [], self.pos + 1 - ratio
        r = raw[0][0]
        if ratio > 1:                           # a softmax over the tokens for each value
            top = raw[0][1]
            for _, g in raw[1:]:
                top = np.maximum(top, g)
            e = [np.array([expf(v) for v in g - top], F) for _, g in raw]
            total, r = in_order(e), np.zeros(self.hd, F)
            for w, (v, _) in zip(e, raw):
                r = fma(w / total, v, r)
        r = rmsnorm(r, n["attn_compressor_norm"], self.eps)
        st["keys"].append(keep_index(self.turn(n, rmsnorm(n["indexer.attn_k"](r), n["indexer.k_norm"], self.eps)[None], at)[0]))
        st["rows"].append(keep_row(self.turn(n, r[None], at)[0]))

    def choose(self, l, n, h, qr):
        """The compressed rows this token reads, in the order of their positions."""
        keys = self.src["keys"]
        if not keys:
            return []
        q = [keep_index(r) for r in self.turn(n, n["indexer.attn_q_b"](qr).reshape(self.ih, -1), self.pos)]
        w, score = n["indexer.proj"](h) * self.iscale, np.zeros(len(keys), F)
        for (qc, qs), wh in zip(q, w):          # whole numbers for each 32 values, then their scales
            for j, (kc, ks) in enumerate(keys):
                d = in_order([F(int((a * b).sum())) * (s * t) for a, b, s, t in zip(qc, kc, qs, ks)])
                M.LIB.ref_saxpy(P(score[j:]), P(np.array([d if d > 0 else 0], F)), 1, wh)
        if l == self.cand:
            z = self.csize
            blocks = [score[i:i + z].max() for i in range(0, len(score), z)]
            blocks[-1] = F(np.inf)              # the newest is always in
            self.pool = {b * z + i for b in top_k(np.array(blocks, F), self.cblocks) for i in range(z)}
        elif self.pool is not None and l > self.cand >= 0:
            some = [j for j in range(len(score)) if j in self.pool]
            return sorted(some[i] for i in top_k(score[some], self.topk))
        return sorted(top_k(score, self.topk))

    # ---- experts ----
    def experts(self, l, n, h):
        p = np.array([np.sqrt(softplus(M.LIB.ref_dot_f32(P(f32(w)), P(h), self.dim))) for w in n["ffn_gate_inp"].reshape(-1, self.dim)], F)
        sel = top_k(p + n["bias"], self.k("expert_used_count"))
        total, scale, E = in_order([p[e] for e in sel]) + F(1e-20), F(self.k("expert_weights_scale")), len(p)

        def ffn(gate, up, down, c):
            return down(swiglu(np.minimum(gate(h), c), np.maximum(np.minimum(up(h), c), -c)))

        def of(m, e):
            return part(m, e * (m.M // E), (e + 1) * (m.M // E))
        out = [(p[e] / total * scale, ffn(*(of(n["ffn_%s_exps" % x], e) for x in ("gate", "up", "down")), n["clamp"][0])) for e in sorted(sel)]
        return chain(out + [(1, ffn(*(n["ffn_%s_shexp" % x] for x in ("gate", "up", "down")), n["clamp"][1]))], self.dim)


def fma(a, b, c):
    """a * b + c with one rounding: the product of two binary32 is exact in binary64, and the sum is rounded to odd there."""
    p, c = a.astype(np.float64) * b.astype(np.float64), c.astype(np.float64)
    s = p + c
    t = s - p
    err = (p - (s - t)) + (c - t)
    odd = (s.view(np.int64) & 1).astype(bool)
    away = np.where((err > 0) == (s > 0), 1, -1)
    fix = (err != 0) & ~odd
    s = np.where(fix, (s.view(np.int64) + np.where(fix, away, 0)).view(np.float64), s)
    return s.astype(F)


def softplus(v):
    """log(1 + exp(v)) in binary64, rounded once: the step of Mamba-2's."""
    v = float(v)
    return cut(F(v if v > 20.0 else 0.0 if v < -110.0 else M.LIB.ref_log(M.LIB.ref_exp(v) + 1.0)))
