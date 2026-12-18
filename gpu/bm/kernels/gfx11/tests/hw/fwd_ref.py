#!/usr/bin/env python3
"""A Qwen3 dense prompt's exact forward pass from the reference functions
(tests/ref.py on tests/exact/ref/exact_ref.c) and the loader's rows
(scripts/gguf_to_asmbin.py), for finding where a backend's run leaves the
contract: the CPU engines' choices for a prompt (docs/GPU-OPS.md "Exact
mode": a layer's Q6_K matrices as Q8_0 rows by the integer route, a Q4_K
attn_q / attn_k beside a Q6_K attn_v as Q8_0 rows by the float route, the
other Q4_K matrices as they are; the head the file's rows).

  fwd_ref.py MODEL.gguf IDS_FILE [--rows N] [--out LOGITS.f32] [--dump DIR]

--rows N: the first N logits only (a large vocabulary). --dump DIR: every
step's values (DIR/L<layer>_<step>.f32, tokens x values).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.abspath(os.path.join(HERE, "../../../../../.."))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(TOP, "scripts"))
import ref  # noqa: E402
import gguf_to_asmbin as g2a  # noqa: E402


def matrix(g, name, M, K, layer_v_q6k=False, rows=None):
    """(ref weight type, rows) of a prompt's matrix"""
    t = g.tensors[name][1]
    r1 = M if rows is None else min(rows, M)
    if t == g2a.T_Q4_K and layer_v_q6k and (".attn_q." in name or ".attn_k." in name):
        rw, wt = g2a.rows_for(g, name, M, K, 0, r1, q4k_to_q8=True)
    else:
        rw, wt = g2a.rows_for(g, name, M, K, 0, r1)
    return (ref.REF_Q4_K if wt == 2 else ref.REF_Q8_0), rw


def head_rows(g, name, M, K, rows):
    """the LM head: the file's Q6_K rows, else the loader's"""
    dims, t, _ = g.tensors[name]
    r1 = min(rows, M) if rows else M
    if t == g2a.T_Q6_K:
        rs = g2a.SRC_ROW[t](K)
        off = g.data + g.tensors[name][2]
        return ref.REF_Q6_K, np.asarray(g.m[off:off + r1 * rs]).reshape(r1, rs)
    rw, wt = g2a.rows_for(g, name, M, K, 0, r1)
    return (ref.REF_Q4_K if wt == 2 else ref.REF_Q8_0), rw


def matvec(wt, rows, X, K):
    out = np.zeros((X.shape[0], rows.shape[0]), dtype=np.float32)
    for b in range(X.shape[0]):
        q, xs, xsum = ref.quant_q8(X[b])
        for i in range(rows.shape[0]):
            out[b, i] = ref.row_dot(wt, rows[i], q, xs, xsum, K)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("ids")
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--dump")
    a = ap.parse_args()
    g = g2a.GGUF(a.model)
    kv = g.kv
    D = kv["qwen3.embedding_length"]
    L = kv["qwen3.block_count"]
    F = kv["qwen3.feed_forward_length"]
    nh = kv["qwen3.attention.head_count"]
    nkv = kv["qwen3.attention.head_count_kv"]
    hd = kv.get("qwen3.attention.key_length", D // nh)
    eps = np.float32(kv["qwen3.attention.layer_norm_rms_epsilon"])
    theta = kv["qwen3.rope.freq_base"]
    ids = [int(t) for t in open(a.ids).read().split()]
    B = len(ids)
    vocab = g.tensors["token_embd.weight"][0][1]

    def dump(tag, v):
        if a.dump:
            np.ascontiguousarray(v, dtype=np.float32).tofile(os.path.join(a.dump, tag + ".f32"))

    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
    # the embedding: the loader's Q8_0 rows of the token's row
    emb_wt, _ = 0, None
    X = np.zeros((B, D), dtype=np.float32)
    for b, t in enumerate(ids):
        rw, wt = g2a.rows_for(g, "token_embd.weight", vocab, D, t, t + 1)
        X[b] = g2a.dequant(rw, wt, D)[0]
    dump("emb", X)
    inv = ref.rope_freqs(hd, theta)
    cs = [ref.rope_cs(inv, p) for p in range(B)]
    grp = nh // nkv
    for l in range(L):
        p = "blk.%d." % l
        v_q6k = g.tensors[p + "attn_v.weight"][1] == g2a.T_Q6_K
        n = np.stack([ref.rmsnorm(X[b], np.frombuffer(g2a.f32_vec(g, p + "attn_norm.weight", D), np.float32), eps)
                      for b in range(B)])
        dump("L%d_attn_norm" % l, n)
        Q = matvec(*matrix(g, p + "attn_q.weight", nh * hd, D, v_q6k), n, D)
        Kt = matvec(*matrix(g, p + "attn_k.weight", nkv * hd, D, v_q6k), n, D)
        V = matvec(*matrix(g, p + "attn_v.weight", nkv * hd, D, v_q6k), n, D)
        dump("L%d_q" % l, Q)
        dump("L%d_k" % l, Kt)
        dump("L%d_v" % l, V)
        qn = np.frombuffer(g2a.f32_vec(g, p + "attn_q_norm.weight", hd), np.float32)
        kn = np.frombuffer(g2a.f32_vec(g, p + "attn_k_norm.weight", hd), np.float32)
        for b in range(B):
            for h in range(nh):
                Q[b, h * hd:(h + 1) * hd] = ref.rmsnorm(Q[b, h * hd:(h + 1) * hd], qn, eps)
            for h in range(nkv):
                Kt[b, h * hd:(h + 1) * hd] = ref.rmsnorm(Kt[b, h * hd:(h + 1) * hd], kn, eps)
            Q[b] = ref.rope_apply(Q[b], cs[b][0], cs[b][1], nh, hd)
            Kt[b] = ref.rope_apply(Kt[b], cs[b][0], cs[b][1], nkv, hd)
        dump("L%d_q_rope" % l, Q)
        dump("L%d_k_rope" % l, Kt)
        A = np.zeros((B, nh * hd), dtype=np.float32)
        for b in range(B):
            for h in range(nh):
                kh = h // grp
                A[b, h * hd:(h + 1) * hd] = ref.attend_head(
                    Q[b, h * hd:(h + 1) * hd], Kt[:b + 1, kh * hd:(kh + 1) * hd],
                    V[:b + 1, kh * hd:(kh + 1) * hd], hd)
        dump("L%d_att" % l, A)
        O = matvec(*matrix(g, p + "attn_output.weight", D, nh * hd), A, nh * hd)
        X = (X + O).astype(np.float32)
        dump("L%d_x_att" % l, X)
        n = np.stack([ref.rmsnorm(X[b], np.frombuffer(g2a.f32_vec(g, p + "ffn_norm.weight", D), np.float32), eps)
                      for b in range(B)])
        G = matvec(*matrix(g, p + "ffn_gate.weight", F, D), n, D)
        U = matvec(*matrix(g, p + "ffn_up.weight", F, D), n, D)
        H = np.stack([ref.silu_mul(G[b], U[b]) for b in range(B)])
        dump("L%d_glu" % l, H)
        Dn = matvec(*matrix(g, p + "ffn_down.weight", D, F), H, F)
        X = (X + Dn).astype(np.float32)
        dump("L%d_x" % l, X)
    xl = ref.rmsnorm(X[-1], np.frombuffer(g2a.f32_vec(g, "output_norm.weight", D), np.float32), eps)
    hname = "output.weight" if "output.weight" in g.tensors else "token_embd.weight"
    wt, rows = head_rows(g, hname, vocab, D, a.rows)
    logits = matvec(wt, rows, xl[None, :], D)[0]
    if a.out:
        logits.tofile(a.out)
    print("fwd_ref: %d tokens, %d layers; logits[:4] %s" % (B, L, logits[:4]))


if __name__ == "__main__":
    main()
