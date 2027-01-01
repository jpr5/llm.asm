#!/usr/bin/env python3
"""deepseek_theirs.py -- our reference for DeepSeek V4.1 (ref/deepseek.py) against DeepSeek's own reference code.

  deepseek_theirs.py --theirs DIR --lib-dir DIR [--seeds N] [--tokens N]

DIR has model.py and engram.py of the release's inference/ folder (MIT; not part of this repository). They run on a CPU
here, with small random models (aarch64/tests/gen_deepseek_gguf.py) of several shapes: a first part of the text at once,
the rest one token at a time. Their GPU kernels (kernel.py, TileLang) can't run on a CPU, so this file has stand-ins for
the six of them, written from their source with PyTorch's operations.

What differs on purpose, and is therefore made equal: in front of a matrix we round to 8-bit integers and they to FP8,
so their products go through our matrices. All the rest is their code in binary32. Compared is what goes into and comes
out of every block, for every token: the same but for the last digits, except where a value lies on the edge of a
rounding step and falls on either side of it. Needs PyTorch 2.10 and sympy.
"""
import argparse
import importlib
import os
import sys
import tempfile
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "ref"), os.path.join(HERE, "../../aarch64/tests"), os.path.join(HERE, "../../scripts")]
import gen_deepseek_gguf as D  # noqa: E402
import gen_qwen4_gguf as Q  # noqa: E402
import model as ours  # noqa: E402

SHAPES = [{}, dict(ratios=(0, 2, 1, 1), kv_from=(1, 2), index_from=(1, 2, 3), cand_from=2, engram=(0,), ngram=3),
          dict(cand_from=-1, topk=3, window=4), dict(heads=4, groups=2, ih=2, ihd=32, per=4, experts=6, used=2, clamp=0.3),
          dict(ratios=(0, 3, 3, 1), kv_from=(1, 3), index_from=(1, 2, 3), cand_from=3, engram=(), topk=5)]


# ---- stand-ins for kernel.py ----
def power(amax, top):
    m, e = torch.frexp(amax * (1.0 / top))
    return torch.ldexp(torch.ones(()), torch.where(m == 0.5, e - 1, e))


def act_quant(x, block, fmt=None, dtype=None, inplace=False):
    assert inplace and fmt == "ue8m0"
    if x.ndim == 4:                             # the attention's output, in front of a matrix: ours rounds there
        return x
    v = x.unflatten(-1, (-1, block))
    s = power(v.abs().amax(-1, keepdim=True).clamp_min(1e-4), 448.0)
    return x.copy_(((v / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s).flatten(-2))


E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def fp4_act_quant(x, block, inplace, scale_dtype=torch.float8_e8m0fnu):
    v = x.unflatten(-1, (-1, block))
    m = v.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        s = (m.clamp_min(6 * 2.0 ** -9) / 6.0).to(torch.float8_e4m3fn).float()
    else:
        s = power(m.clamp_min(6 * 2.0 ** -126), 6.0)
    u = (v / s).clamp(-6, 6)
    d = (u.abs().unsqueeze(-1) - E2M1).abs()
    near = d == d.amin(-1, keepdim=True)        # of two equally near, the one with an even last bit
    pick = torch.where(near, torch.arange(8) % 2, 9).argmin(-1)
    return x.copy_((torch.copysign(E2M1[pick], u) * s).flatten(-2))


def sinkhorn(mixes, scale, base, hc, iters, eps):
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
    c = (mixes[..., 2 * hc:] * scale[2] + base[2 * hc:]).unflatten(-1, (hc, hc)).softmax(-1) + eps
    c = c / (c.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        c = c / (c.sum(-1, keepdim=True) + eps)
        c = c / (c.sum(-2, keepdim=True) + eps)
    return pre, post, c


def sparse_attn(q, kv, sink, idxs, scale):
    b, m, h, d = q.shape
    out = torch.zeros_like(q)
    for i in range(b):
        for j in range(m):
            at = idxs[i, j][idxs[i, j] >= 0].long()
            s = torch.cat([q[i, j] @ kv[i, at].T * scale, sink[:, None]], 1)
            out[i, j] = s.softmax(-1)[:, :-1] @ kv[i, at]
    return out


def topk(x, k, dim=-1, sorted=True):
    """Of equal ones the lower index, as we choose; PyTorch's takes any of them, and scores of 0 are common."""
    v, i = torch.sort(x, dim=dim, descending=True, stable=True)
    return torch.return_types.topk((v.narrow(dim, 0, k), i.narrow(dim, 0, k)))


class Proxy:
    """A module with some of its functions replaced."""

    def __init__(self, mod, **new):
        self.__dict__.update(new, _mod=mod)

    def __getattr__(self, name):
        return getattr(self._mod, name)


class Theirs:
    def __init__(self, folder):
        no = lambda *a, **k: None
        sys.modules["kernel"] = types.SimpleNamespace(act_quant=act_quant, fp4_act_quant=fp4_act_quant, fp4_gemm=no, fp8_gemm=no,
                                                      hc_split_sinkhorn=sinkhorn, sparse_attn=sparse_attn)
        sys.modules["image_processor"] = types.SimpleNamespace(IMAGE=0, IMAGE_END=1, IMAGE_NEW_LINE=2, IMAGE_START=3)
        sys.modules["vision"] = types.SimpleNamespace(Aligner=None, ViT=None)
        spec = lambda name: importlib.util.spec_from_file_location(name, os.path.join(folder, name + ".py"))
        for name in ("engram", "model"):
            s = spec(name)
            m = importlib.util.module_from_spec(s)
            keep = sys.modules.get(name)
            sys.modules[name] = m
            s.loader.exec_module(m)
            setattr(self, name, m)
            if keep is not None:                # (our own model.py has that name too)
                sys.modules[name] = keep
        self.rows = {}
        t = self.model

        def linear(x, w, bias=None):
            m = self.rows.get(id(w))
            if m is None:
                return torch.nn.functional.linear(x, w.to(x.dtype))
            flat = x.reshape(-1, x.shape[-1]).numpy()
            return torch.from_numpy(np.stack([m(r) for r in flat])).view(*x.shape[:-1], -1) if len(flat) else x.new_empty(*x.shape[:-1], m.M)

        def einsum(how, *a):
            if how != "bsgd,grd->bsgr":
                return torch.einsum(how, *a)
            o, m = a[0], self.out_a[self.at]
            self.at = (self.at + 1) % len(self.out_a)
            g, w = o.shape[2], m.M // o.shape[2]
            return torch.from_numpy(np.stack([[[ours.part(m, k * w, (k + 1) * w)(r[k].numpy()) for k in range(g)] for r in s] for s in o]))
        t.linear, t.F, t.torch = linear, Proxy(torch.nn.functional, linear=linear), Proxy(torch, einsum=einsum)
        t.ParallelHead.forward = lambda s, x, full=False: linear(x, s.weight)
        t.ParallelEngramEmbedding.forward = lambda s, i: self.table[i + s.base]

    def load(self, m):
        """A model of theirs with the numbers of ours."""
        k, t = m.k, self.model
        torch.set_default_dtype(torch.float32)
        self.engram.build_compressed_token_map = lambda tok: (m.map, k("engram.compressed_vocab_size"))
        self.engram.compute_hash_multipliers = lambda ids, n, v: torch.tensor(k("ple.layer_multipliers")).view(len(ids), n)
        sizes, n = k("ple.head_vocab_sizes"), (m.ng - 1) * m.per
        a = t.ModelArgs(
            max_batch_size=1, max_seq_len=512, temperature=0, dtype="bf16", expert_dtype=None, vocab_size=m.head.M, dim=m.dim, moe_inter_dim=k("expert_feed_forward_length"),
            n_layers=m.layers, n_mtp_layers=0, n_heads=m.heads, n_routed_experts=k("expert_count"), n_activated_experts=k("expert_used_count"), route_scale=k("expert_weights_scale"),
            swiglu_limit=k("swiglu_clamp_exp")[0], q_lora_rank=k("attention.q_lora_rank"), head_dim=m.hd, rope_head_dim=m.rot, o_groups=m.groups, o_lora_rank=k("attention.output_lora_rank"),
            window_size=m.window, compress_ratios=tuple(m.ratio), kv_source_layers=tuple(m.kv_from), index_source_layers=tuple(m.index_from),
            compress_rope_theta=k("attention.compress_rope_freq_base"), original_seq_len=k("rope.scaling.original_context_length"), rope_factor=k("rope.scaling.factor"),
            index_n_heads=m.ih, index_head_dim=k("attention.indexer.key_length"), index_topk=m.topk, candidate_source_layer=m.cand, candidate_topk_blocks=m.cblocks,
            candidate_block_size=m.csize, engram_layer_ids=tuple(m.ple), engram_num_embeddings=tuple(sum(sizes[i * n:(i + 1) * n]) for i in range(len(m.ple))),
            engram_max_ngram_size=m.ng, engram_vocab_size=k("engram.vocab_size"), engram_n_heads=m.per, engram_head_dim=k("embedding_length_per_layer_input"),
            engram_pad_id=k("engram.pad_token_id"), engram_compressed_vocab_size=k("engram.compressed_vocab_size"))
        with torch.no_grad():
            net = t.Transformer(a)
            self.rows, self.out_a, self.at = {}, [n["attn_output_a"] for n in m.L], 0
            put = lambda p, v: p.copy_(torch.from_numpy(np.array(v, np.float32).reshape(p.shape)))
            tie = lambda p, mat: self.rows.__setitem__(id(p), mat)
            put(net.embed.weight, np.stack([m.emb.row(i) for i in range(m.emb.M)]))
            tie(net.head.weight, m.head)
            put(net.norm.weight, m.norm)
            E = k("expert_count")
            for b, n in zip(net.layers, m.L):
                at = b.attn
                for p, x in ((at.wq_a, "attn_q_a"), (at.wq_b, "attn_q_b"), (at.wkv, "attn_kv"), (at.wo_b, "attn_output_b")):
                    tie(p.weight, n[x])
                for p, x in ((b.attn_norm.weight, "attn_norm"), (b.ffn_norm.weight, "ffn_norm"), (at.q_norm.weight, "attn_q_a_norm"), (at.kv_norm.weight, "attn_kv_a_norm"),
                             (at.attn_sink, "attn_sinks"), (b.ffn.gate.weight, "ffn_gate_inp"), (b.ffn.gate.bias, "bias"), (b.hc_attn_fn, "hc_attn_fn"),
                             (b.hc_attn_base, "hc_attn_base"), (b.hc_attn_scale, "hc_attn_scale"), (b.hc_ffn_fn, "hc_ffn_fn"), (b.hc_ffn_base, "hc_ffn_base"), (b.hc_ffn_scale, "hc_ffn_scale")):
                    put(p, n[x])
                if at.compressor is not None:
                    tie(at.compressor.wkv.weight, n["attn_compressor_kv"])
                    put(at.compressor.norm.weight, n["attn_compressor_norm"])
                    if at.compress_ratio > 1:
                        tie(at.compressor.wgate.weight, n["attn_compressor_gate"])
                if at.indexer is not None:
                    tie(at.indexer.wq_b.weight, n["indexer.attn_q_b"])
                    tie(at.indexer.weights_proj.weight, n["indexer.proj"])
                    if at.indexer.owns_k:
                        tie(at.indexer.wk.weight, n["indexer.attn_k"])
                        put(at.indexer.k_norm.weight, n["indexer.k_norm"])
                if b.engram is not None:
                    tie(b.engram.wkv.weight, n["engram_kv"])
                    put(b.engram.q_weight, n["engram_gate"])
                    b.engram.k_weight.fill_(1)
                    b.engram.embed.base = k("ple.head_offsets")[b.engram.layer_hash_index * (m.ng - 1) * m.per]
                for f, tail in [(b.ffn.shared_experts, "shexp")] + [(e, i) for i, e in enumerate(b.ffn.experts)]:
                    for p, x in ((f.w1, "gate"), (f.w2, "down"), (f.w3, "up")):
                        w = n["ffn_%s_%s" % (x, "shexp" if tail == "shexp" else "exps")]
                        tie(p.weight, w if tail == "shexp" else ours.part(w, tail * (w.M // E), (tail + 1) * (w.M // E)))
            if m.ple:
                K, R = m.table.tensors["per_layer_token_embd.weight"][0]
                self.table = torch.from_numpy(np.array(ours.ga.file_weights(m.table, "per_layer_token_embd.weight", R, K, 0, R), np.float32))
        return net

    def compare(self, m, ids, first):
        """{(part, layer): the difference at each token}, in the spread of the values. Parts: what the streams give a
        block, what attention and the experts make of it, the logits. Every block of theirs gets our input and passes on
        our output, so that a value on the edge of a rounding step counts once and not in all that follows."""
        saw = {}

        def watch(name):
            f = getattr(m, name)

            def g(l, n, h):
                o = f(l, n, h)
                saw.setdefault((name, l), []).append((np.array(h), np.array(o)))
                return o
            setattr(m, name, g)
        watch("attention")
        watch("experts")
        z, net, far = m.logits(ids), self.load(m), {}

        def differ(key, got, want):
            got = got[0].numpy()
            far.setdefault(key, []).extend(np.abs(got - want).max(1) / want.std(1))
            return torch.from_numpy(want.copy())[None]

        def hook(mod, name, l):
            rows = [np.stack(x) for x in zip(*saw[name, l])]
            part = lambda k: rows[k][self.done:self.done + self.now]
            mod.register_forward_pre_hook(lambda _, a: (differ(("streams to " + name, l), a[0], part(0)), *a[1:]))
            mod.register_forward_hook(lambda _, a, o: differ((name, l), o, part(1)))
        for l, b in enumerate(net.layers):
            hook(b.attn, "attention", l)
            hook(b.ffn, "experts", l)
        self.done = 0
        for some in [ids[:first]] + [[t] for t in ids[first:]]:
            self.now = len(some)
            differ(("logits", 0), net(torch.tensor([some]), self.done)[1], z[self.done:self.done + self.now])
            self.done += self.now
        return far


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theirs", required=True)
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=60)
    a = ap.parse_args()
    ours.load(build_dir=a.lib_dir)
    theirs, bad, torch.Tensor.topk = Theirs(a.theirs), 0, topk
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        for i, kw in enumerate(SHAPES):
            for seed in range(a.seeds):
                rng, path = np.random.default_rng(100 * i + seed), os.path.join(tmp, "m.gguf")
                blob, rows, width = D.build(rng, **kw)
                with open(path, "wb") as f:
                    f.write(blob)
                with open(path + ".ple", "wb") as f:
                    f.write(Q.build_ple(rng, max(rows, 1), width, D.T_Q8_0))
                m, ids = ours.Model(path), [int(t) for t in rng.integers(0, 900, a.tokens)]
                far = theirs.compare(m, ids, a.tokens - 12 - i % 2)
                near = {k: (np.array(v) < 1e-5).mean() for k, v in far.items()}
                off = sorted(k for k, v in near.items() if v < 0.8)
                total = np.concatenate([np.array(v) for v in far.values()])
                ok = not off and (total < 1e-5).mean() > 0.99 and total.max() < 0.05
                bad += not ok
                print("%s shape %d seed %d: %d comparisons, the same to 1e-5 in %.1f%%, median %.0e, the largest %.0e%s" % (
                    "ok  " if ok else "FAIL", i, seed, len(total), 100 * (total < 1e-5).mean(), np.median(total), total.max(),
                    "".join("\n       %s, layer %d: %.0f%%, the largest %.0e" % (*k, 100 * near[k], max(far[k])) for k in off)), flush=True)
    print("DeepSeek's code: %s" % ("%d failed" % bad if bad else "the same model"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
