"""gemma_small.py -- the small model that guesses for a Gemma 4 model (shared/gemma_mtp.inc), for tests: a made-up one that is often right
about a made-up big model, as the GGUF file that ggml-org publishes for the real ones, and what it guesses by tests/exact/ref/model.py's
operations (no engine code).

  tame(ks, tens)           a big model made of a random one, that writes a long text without repeating itself
  make(big, ks, tens, ..)  -> keys and tensors of the small model's file, for mtp_file_test.emit(), and
  Small(big, ks, tens)     the same one as a reference
"""
import struct

import numpy as np

import gen_gguf as G
import model as R

U32, F32, LIST, BOOL = 4, 6, 9, 7
OWN = "gemma4-assistant."


def q8(w):
    """float32 [M][K] -> (GGUF Q8_0 bytes, the engines' rows: K codes, then a 16-bit scale for each 32 of them)"""
    b = np.asarray(w, np.float32).reshape(-1, 32)
    d = (np.abs(b).max(1) / np.float32(127)).astype("<f2")
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(d[:, None] > 0, np.rint(b / d[:, None].astype(np.float32)), 0).clip(-127, 127).astype(np.int8)
    blob = np.concatenate([d.view(np.uint8).reshape(-1, 2), q.view(np.uint8)], 1).tobytes()
    M = len(w)
    return blob, rows_of(blob, M, np.shape(w)[1])


def rows_of(blob, M, K):
    b = np.frombuffer(blob, np.uint8).reshape(M, K // 32, 34)
    return np.ascontiguousarray(np.concatenate([b[:, :, 2:].reshape(M, K), b[:, :, :2].reshape(M, K // 16)], 1))


def number(ks, name):
    t, v = next((t, v) for k, t, v in ks if k == name)
    return struct.unpack("<f" if t == F32 else "<I", v)[0]


def listed(ks, name, L):
    """a key with one value, or one for each layer"""
    t, v = next((t, v) for k, t, v in ks if k == name)
    if t != LIST:
        return [struct.unpack("<I", v)[0]] * L
    e, n = struct.unpack_from("<IQ", v)
    return list(np.frombuffer(v, np.uint8 if e == BOOL else "<u4", n, 12))


def tame(ks, tens, much=0.03):
    """The big model writes token t + 1 behind token t, most of the time: so no pair of tokens comes twice, and the text itself gives no
    guess.  The rows of its embedding are one vector turned by the same angles again and again, the last layer's FFN is that turn (its
    gate is open for all, by a value that every row has), and what the other parts add is made small, by the weights of their norms."""
    L, dims = number(ks, "gemma4.block_count"), {n: d for n, d, _, _ in tens}
    W, V = dims["token_embd.weight"]
    F, last, rng = dims["blk.%d.ffn_up.weight" % (L - 1)][1], "blk.%d." % (L - 1), np.random.default_rng(11)
    half, amp = W // 2 - 1, 0.03
    turn = rng.uniform(0.2, 3.0, half)
    at = np.arange(V)[:, None] * turn + rng.uniform(0, 6, half)
    emb = np.concatenate([np.cos(at), np.sin(at), np.ones((V, 1)), np.zeros((V, 1))], 1) * amp
    A = np.eye(W)
    i = np.arange(half)
    A[i, i], A[i, half + i], A[half + i, i], A[half + i, half + i] = np.cos(turn), -np.sin(turn), np.sin(turn), np.cos(turn)
    gate, up, down = np.zeros((F, W)), np.zeros((F, W)), np.zeros((W, F))
    gate[:, W - 2] = 4
    up[:W, :], down[:, :W] = np.eye(W), A
    new = {"token_embd.weight": q8(emb)[0], last + "ffn_gate.weight": q8(gate)[0], last + "ffn_up.weight": q8(up)[0], last + "ffn_down.weight": q8(down)[0]}
    out = []
    for n, d, t, b in tens:
        by = much if n.endswith(("post_attention_norm.weight", "post_ffw_norm.weight", ".post_norm.weight", "post_ffw_norm_2.weight")) else 1
        if n == last + "post_ffw_norm.weight":
            b, by = np.ones(W, "<f4").tobytes(), 4
        elif n in (last + "ffn_norm.weight", last + "post_ffw_norm_1.weight", "output_norm.weight"):
            b = np.ones(W, "<f4").tobytes()
        if n in new:
            assert t == G.T_Q8_0, n
            b = new[n]
        out.append((n, d, t, (np.frombuffer(b, "<f4") * np.float32(by)).tobytes() if by != 1 else b))
    return out


def make(big, ks, tens, dim=128, hidden=192, heads=None, loud=0.12, seed=3):
    """big: the reference (model.py) of the big model; its next token after each one alone is what the small one is made to say.
    loud: how much its own layers add, so that what they do can be seen"""
    rng, W = np.random.default_rng(seed), big.dim
    k = lambda n: number(ks, "gemma4." + n)
    hds, hdg, H = k("attention.key_length_swa"), k("attention.key_length"), heads or k("attention.head_count") // 2
    L = number(ks, "gemma4.block_count")
    pat, kvh = listed(ks, "gemma4.attention.sliding_window_pattern", L), listed(ks, "gemma4.attention.head_count_kv", L)
    last = {s: next(int(kvh[i]) for i in reversed(range(L)) if bool(pat[i]) == bool(s)) for s in (0, 1)}
    own = [1, 1, 1, 0]
    V = big.emb.M
    nxt = np.empty(V, np.int64)
    for t in range(V):
        big.start()
        nxt[t] = int(np.argmax(big.step(t)))
    E = np.stack([big.emb.row(t) for t in range(V)]) * big.es
    P = np.linalg.qr(rng.standard_normal((W, W)))[0][:dim] if dim < W else np.eye(W)
    pre = np.concatenate([P * 2, rng.standard_normal((dim, W)) * 0.02], 1).astype(np.float32)
    X = E @ pre[:, :W].T
    X /= np.sqrt((X * X).mean(1, keepdims=True))
    Y = np.zeros((V, V), np.float32)
    Y[np.arange(V), nxt] = 1
    head = np.linalg.solve(X.T @ X + 0.1 * np.eye(dim), X.T @ Y).T
    t = {}

    def mat(name, w):
        t[name] = (np.shape(w)[::-1], G.T_Q8_0, q8(w)[0])

    def vec(name, v):
        t[name] = ((len(v),), 0, np.asarray(v, "<f4").tobytes())
    mat("nextn.pre_projection.weight", pre)
    mat("nextn.post_projection.weight", rng.standard_normal((W, dim)) * 0.2)
    vec("output_norm.weight", np.ones(dim))
    ropes = next(x for x in tens if x[0] == "rope_freqs.weight")
    t["rope_freqs.weight"] = ropes[1], ropes[2], ropes[3]
    mat("token_embd.weight", head)
    for i, s in enumerate(own):
        b, hd = "blk.%d." % i, hds if s else hdg
        for n, size, by in (("attn_norm", dim, 1), ("attn_q_norm", hd, 1), ("ffn_norm", dim, 1), ("post_attention_norm", dim, loud), ("post_ffw_norm", dim, loud)):
            vec(b + n + ".weight", rng.uniform(.6, 1.4, size) * by)
        vec(b + "layer_output_scale.weight", rng.uniform(.8, 1.2, 1))
        for n, M, K in (("attn_q", H * hd, dim), ("attn_output", dim, H * hd), ("ffn_gate", hidden, dim), ("ffn_up", hidden, dim), ("ffn_down", dim, hidden)):
            mat(b + n + ".weight", rng.standard_normal((M, K)) * 0.05)
    u = lambda n, v: [OWN + n, U32, struct.pack("<I", v)]
    f = lambda n: [OWN + n, F32, next(v for k_, _, v in ks if k_ == "gemma4." + n)]
    keys = [["general.architecture", 8, G.s(b"gemma4-assistant")], u("block_count", 4), u("embedding_length", dim), u("feed_forward_length", hidden),
            u("attention.head_count", H), [OWN + "attention.head_count_kv", LIST, struct.pack("<IQ4I", U32, 4, *(last[s] for s in own))],
            f("rope.freq_base"), f("rope.freq_base_swa"), f("attention.layer_norm_rms_epsilon"),
            u("attention.key_length", hdg), u("attention.value_length", hdg), u("attention.sliding_window", k("attention.sliding_window")),
            u("attention.shared_kv_layers", 4), [OWN + "attention.sliding_window_pattern", LIST, struct.pack("<IQ4B", BOOL, 4, *own)],
            u("attention.key_length_swa", hds), u("attention.value_length_swa", hds), u("rope.dimension_count", hdg), u("rope.dimension_count_swa", hds),
            u("embedding_length_out", W), u("nextn_predict_layers", 4)]
    return keys, [(n, *v) for n, v in t.items()]


class Small:
    """what such a file guesses (exact mode), given the big model's reference with all tokens before the newest one read"""

    def __init__(self, big, ks, tens):
        k = lambda n: number(ks, OWN + n)
        self.big, self.H, self.win, self.eps = big, k("attention.head_count"), k("attention.sliding_window"), np.float32(k("attention.layer_norm_rms_epsilon"))
        self.n = k("block_count")
        self.swa, self.kvh = listed(ks, OWN + "attention.sliding_window_pattern", self.n), listed(ks, OWN + "attention.head_count_kv", self.n)
        self.hd = [k("attention.key_length_swa") if s else k("attention.key_length") for s in self.swa]
        self.w = {}
        for n, d, t, b in tens:
            assert t in (0, G.T_Q8_0), (n, t)
            self.w[n] = np.frombuffer(b, "<f4") if t == 0 else R.Matrix(d[1], d[0], (0, rows_of(b, d[1], d[0])))

    def norm(self, x, w):
        return R.rmsnorm(x, self.w[w + ".weight"], self.eps)

    def guess(self, h, token, n):
        big, w, pos, out = self.big, self.w, self.big.pos, []
        last = [max(i for i in range(big.own) if bool(big.pat[i]) == s) for s in (False, True)]
        for _ in range(n):
            x = w["nextn.pre_projection.weight"](np.concatenate([big.emb.row(token) * big.es, h]))
            for i in range(self.n):
                b, s, hd = "blk.%d." % i, bool(self.swa[i]), self.hd[i]
                q = w[b + "attn_q.weight"](self.norm(x, b + "attn_norm")).reshape(self.H, hd)
                q = big.ropes[s](np.stack([self.norm(r, b + "attn_q_norm") for r in q]), self.H, hd, pos)
                lo = max(pos + 1 - self.win, 0) if s else 0
                st = big.state[last[s]][lo:]
                K, V = np.stack([a[0] for a in st], 1), np.stack([a[1] for a in st], 1)
                at = [R.attend(q[j], K[j * self.kvh[i] // self.H], V[j * self.kvh[i] // self.H], np.float32(1), big.cache, lo) for j in range(self.H)]
                x = x + self.norm(w[b + "attn_output.weight"](np.concatenate(at)), b + "post_attention_norm")
                y = self.norm(x, b + "ffn_norm")
                y = w[b + "ffn_down.weight"](R.gelu(w[b + "ffn_gate.weight"](y), w[b + "ffn_up.weight"](y)))
                x = (x + self.norm(y, b + "post_ffw_norm")) * w[b + "layer_output_scale.weight"][0]
            x = self.norm(x, "output_norm")
            token = int(np.argmax(w["token_embd.weight"](x)))
            out.append(token)
            h = w["nextn.post_projection.weight"](x)
        return out

    def tally(self, prompt, answer, most):
        """(right, all) of the guesses for this answer of the big model, when every pass has `most` of them while so many are wanted"""
        big, right, asked, i = self.big, 0, 0, 0
        big.start()
        for t in prompt:
            big.step(t)
        while i < len(answer) - 1:                      # the pass of answer[i]; it gives the scores that answer[i + 1] is taken from
            n = min(most, len(answer) - i - 2)
            g = self.guess(big.final(big.last), answer[i], n) if n > 0 else []
            hit = 0
            while hit < n and g[hit] == answer[i + 1 + hit]:
                hit += 1
            right, asked = right + hit, asked + len(g)
            for t in answer[i:i + 1 + hit]:
                big.step(t, True)
            i += 1 + hit
        return right, asked
