#!/usr/bin/env python3
"""test_xattn.py -- the exact rows' q/k norm + RoPE + KV store, attention,
embedding and SwiGLU kernels (gpu/bm/kernels/sm86/exact_attn.inc,
exact_kernels.inc) on the emulator against the contract's reference
(tests/exact/ref/exact_ref.c, scripts/gguf_to_asmbin.py's widening), byte
for byte.  test_xattn.py [GROUP ...]  (default: all)"""
import os
import sys

import numpy as np

import xlayout
import xtest
import xemu

sys.path.insert(0, os.path.join(xtest.ROOT, "scripts"))
import gguf_to_asmbin as g2a  # noqa: E402

K = None
HD = 128                                # a head's values; the _h64 groups run at 64
SFX = ""                                # the kernels' names at that width


def kern():
    global K
    if K is None:
        K = xtest.kernels('%include "exact_kernels.inc"\n%include "exact_attn.inc"\n%include "exact_attnb.inc"\n%include "exact_attnd.inc"\n%include "exact_cv.inc"\n%include "exact_cv5.inc"\n'
                          '%include "exact_rope.inc"\n%include "exact_scale.inc"\n%include "exact_heads.inc"\n')
    return K


def places(mem, bytes_, n, busy=()):
    """n places of bytes_ for the kernels that keep their chunks' outputs, then a word a place (0: free)"""
    m = np.full(bytes_ * n + 4 * n + 256, 0xA5, np.uint8)
    w = m[bytes_ * n:bytes_ * n + 4 * n].view(np.uint32)
    w[:] = 0
    w[list(busy)] = 3
    return mem.put(m), w.copy()


def free(mem, at, words):
    """every place that was taken is free again (a busy one's word may have been counted up)"""
    got = mem.get(at, np.uint32, len(words))
    good = bool(((got == 0) == (words == 0)).all())
    if not good:
        print("FAIL the places' words: %s, before %s" % (got, words))
    return good


def state(mem, start, B):
    st = np.zeros(16, np.uint32)
    st[1], st[4], st[5] = start, B, start
    return mem.put(st)


def t_rope(rng):
    k, L = kern(), xtest.ref()
    ok = True
    for nh, nkv, B, start, maxseq, norm in [(4, 2, 3, 0, 64, 1), (8, 2, 2, 37, 64, 1), (2, 1, 1, 5, 16, 0)]:
        qkvd = (nh + 2 * nkv) * HD
        x = (rng.standard_normal((B, qkvd)) * np.exp2(rng.integers(-6, 6, (B, 1)))).astype(np.float32)
        x[0, 5] = np.float32(-0.0)
        qn = (rng.random(HD) + 0.5).astype(np.float32)
        kn = (rng.random(HD) + 0.5).astype(np.float32)
        cos = rng.uniform(-1, 1, (maxseq, HD // 2)).astype(np.float32)
        sin = rng.uniform(-1, 1, (maxseq, HD // 2)).astype(np.float32)
        eps = np.float32(1e-6)
        mem = xemu.Memory()
        X = mem.put(x)
        stride = maxseq * HD * 4
        KC = mem.zeros(nkv * stride, 0xA5)
        VC = mem.zeros(nkv * stride, 0xA5)
        p = (xemu.Params().q(0x160, X).q(0x168, mem.put(qn)).q(0x170, mem.put(kn)).q(0x178, KC).q(0x180, VC)
             .q(0x188, mem.put(cos)).q(0x190, mem.put(sin)).q(0x198, state(mem, start, B)).d(0x1a0, qkvd)
             .d(0x1a4, nh).d(0x1a8, nkv).d(0x1ac, stride).f(0x1b0, float(eps)).d(0x1b8, norm))
        k.launch("k_x_rope", (nh + nkv, B, 1), 32, p.bytes(), mem)
        gx = mem.get(X, np.float32, B * qkvd).reshape(B, qkvd)
        gk = mem.get(KC, np.float32, nkv * maxseq * HD).reshape(nkv, maxseq, HD)
        gv = mem.get(VC, np.float32, nkv * maxseq * HD).reshape(nkv, maxseq, HD)
        wq, gq, wk, gkk, wv, gvv = [], [], [], [], [], []
        for b in range(B):
            pos = start + b
            cb, sb = np.ascontiguousarray(cos[pos]), np.ascontiguousarray(sin[pos])
            for h in range(nh + nkv):
                v = np.ascontiguousarray(x[b, h * HD:(h + 1) * HD])
                y = np.zeros(HD, np.float32)
                if norm:
                    L.ref_rmsnorm(xtest.ptr(y), xtest.ptr(v), xtest.ptr(qn if h < nh else kn), HD, eps)
                else:
                    y[:] = v
                L.ref_rope_apply(xtest.ptr(y), xtest.ptr(cb), xtest.ptr(sb), 1, HD)
                if h < nh:
                    wq.append(y)
                    gq.append(gx[b, h * HD:(h + 1) * HD])
                else:
                    kv = h - nh
                    wk.append(y)
                    gkk.append(gk[kv, pos])
                    wv.append(x[b, (nh + nkv + kv) * HD:(nh + nkv + kv + 1) * HD])
                    gvv.append(gv[kv, pos])
        tag = "nh=%d nkv=%d B=%d start=%d norm=%d" % (nh, nkv, B, start, norm)
        ok &= xtest.report("rope q " + tag, np.concatenate(gq), np.concatenate(wq))
        ok &= xtest.report("rope k " + tag, np.concatenate(gkk), np.concatenate(wk))
        ok &= xtest.report("rope v " + tag, np.concatenate(gvv), np.concatenate(wv))
    return ok


def rope_pairs(y, cb, sb):
    """the CPU engines' rope_pairs (shared/arch.asm): (y[2i], y[2i+1]) by angle
    i, a' = fl(fl(a c) - fl(b s)), b' = fl(fl(a s) + fl(b c)), in binary32"""
    a, b = y[0::2].copy(), y[1::2].copy()
    c, s = cb[:HD // 2], sb[:HD // 2]
    y[0::2] = (a * c) - (b * s)
    y[1::2] = (a * s) + (b * c)


def t_rope_v(rng):
    """k_x_rope_b (q, k, v biases, NeoX halves), k_x_rope_p (adjacent
    pairs) and k_x_rope_r (halves on the first 96 dims), no q / k norm: the
    CPU engines' arch_qk_group"""
    k, L = kern(), xtest.ref()
    ok = True
    for kname, nh, nkv, B, start, maxseq in [("k_x_rope_b", 4, 2, 3, 0, 64), ("k_x_rope_b", 8, 2, 2, 37, 64),
                                             ("k_x_rope_b", 2, 1, 1, 5, 16), ("k_x_rope_p", 4, 2, 3, 0, 64),
                                             ("k_x_rope_p", 8, 2, 2, 37, 64), ("k_x_rope_p", 3, 1, 1, 15, 16),
                                             ("k_x_rope_r", 4, 2, 3, 0, 64), ("k_x_rope_r", 6, 2, 2, 37, 64),
                                             ("k_x_rope_r", 3, 1, 1, 15, 16)]:
        if HD != 128 and kname == "k_x_rope_r":
            continue
        qkvd = (nh + 2 * nkv) * HD
        x = (rng.standard_normal((B, qkvd)) * np.exp2(rng.integers(-6, 6, (B, 1)))).astype(np.float32)
        x[0, 5] = np.float32(-0.0)
        bq = rng.standard_normal(nh * HD).astype(np.float32)
        bk = rng.standard_normal(nkv * HD).astype(np.float32)
        bv = rng.standard_normal(nkv * HD).astype(np.float32)
        bq[7] = np.float32(-0.0)
        cos = rng.uniform(-1, 1, (maxseq, HD // 2)).astype(np.float32)
        sin = rng.uniform(-1, 1, (maxseq, HD // 2)).astype(np.float32)
        mem = xemu.Memory()
        X = mem.put(x)
        stride = maxseq * HD * 4
        KC = mem.zeros(nkv * stride, 0xA5)
        VC = mem.zeros(nkv * stride, 0xA5)
        p = (xemu.Params().q(0x160, X).q(0x178, KC).q(0x180, VC)
             .q(0x188, mem.put(cos)).q(0x190, mem.put(sin)).q(0x198, state(mem, start, B)).d(0x1a0, qkvd)
             .d(0x1a4, nh).d(0x1a8, nkv).d(0x1ac, stride)
             .q(0x1c0, mem.put(bq)).q(0x1c8, mem.put(bk)).q(0x1d0, mem.put(bv)))
        k.launch(kname + SFX, (nh + nkv, B, 1), 32, p.bytes(), mem)
        gx = mem.get(X, np.float32, B * qkvd).reshape(B, qkvd)
        gk = mem.get(KC, np.float32, nkv * maxseq * HD).reshape(nkv, maxseq, HD)
        gv = mem.get(VC, np.float32, nkv * maxseq * HD).reshape(nkv, maxseq, HD)
        bias = kname == "k_x_rope_b"
        wq, gq, wk, gkk, wv, gvv = [], [], [], [], [], []
        for b in range(B):
            pos = start + b
            cb, sb = np.ascontiguousarray(cos[pos]), np.ascontiguousarray(sin[pos])
            for h in range(nh + nkv):
                y = np.ascontiguousarray(x[b, h * HD:(h + 1) * HD]).copy()
                if bias:
                    y = y + (bq[h * HD:(h + 1) * HD] if h < nh else bk[(h - nh) * HD:(h - nh + 1) * HD])
                    L.ref_rope_apply(xtest.ptr(y), xtest.ptr(cb), xtest.ptr(sb), 1, HD)
                elif kname == "k_x_rope_r":
                    r = np.ascontiguousarray(y[:96])     # the first 96 dims, halves of 48
                    L.ref_rope_apply(xtest.ptr(r), xtest.ptr(cb), xtest.ptr(sb), 1, 96)
                    y[:96] = r
                else:
                    rope_pairs(y, cb, sb)
                if h < nh:
                    wq.append(y)
                    gq.append(gx[b, h * HD:(h + 1) * HD])
                else:
                    kv = h - nh
                    wk.append(y)
                    gkk.append(gk[kv, pos])
                    v = x[b, (nh + nkv + kv) * HD:(nh + nkv + kv + 1) * HD]
                    wv.append(v + bv[kv * HD:(kv + 1) * HD] if bias else v)
                    gvv.append(gv[kv, pos])
        tag = "%s nh=%d nkv=%d B=%d start=%d" % (kname + SFX, nh, nkv, B, start)
        ok &= xtest.report("rope q " + tag, np.concatenate(gq), np.concatenate(wq))
        ok &= xtest.report("rope k " + tag, np.concatenate(gkk), np.concatenate(wk))
        ok &= xtest.report("rope v " + tag, np.concatenate(gvv), np.concatenate(wv))
    return ok


def t_scale(rng):
    """k_x_scale: fl(x c) per value (the CPU engines' arch_emb / arch_logits)"""
    k = kern()
    ok = True
    for K, B, ldi, ldo, c in [(4096, 3, 4096, 4096, 12.0 / 0.22), (49159, 1, 49159, 49159, 1.0 / 16.0),
                              (300, 2, 320, 384, 0.1)]:
        x = (rng.standard_normal((B, ldi)) * np.exp2(rng.integers(-20, 20, (B, ldi)))).astype(np.float32)
        x[0, :4] = [0.0, -0.0, 1e-40, -3e-41]
        cf = np.float32(c)
        mem = xemu.Memory()
        X = mem.put(x)
        Y = mem.zeros(B * ldo * 4, 0xA5)
        p = xemu.Params().q(0x160, X).q(0x168, Y).d(0x170, K).d(0x174, ldi).d(0x178, ldo).f(0x17c, float(cf))
        k.launch("k_x_scale", ((K + 255) // 256, B, 1), 256, p.bytes(), mem)
        got = mem.get(Y, np.float32, B * ldo).reshape(B, ldo)[:, :K]
        ok &= xtest.report("scale K=%d B=%d" % (K, B), got.ravel(), (x[:, :K] * cf).ravel())
    return ok


def t_attn(rng):
    k, L = kern(), xtest.ref()
    ok = True
    scale = np.float32(L.ref_att_scale(HD))
    for nh, nkv, B, start, maxseq in [(4, 2, 3, 0, 64), (2, 1, 2, 60, 128), (4, 2, 2, 100, 128),
                                      (2, 1, 3, 510, 1024), (4, 1, 1, 1100, 1152), (5, 1, 2, 700, 768),
                                      (4, 1, 3, 29, 33), (8, 2, 2, 60, 63)]:
        group = nh // nkv
        qkvd = (nh + 2 * nkv) * HD
        x = rng.standard_normal((B, qkvd)).astype(np.float32)
        kc = (rng.standard_normal((nkv, maxseq, HD)) * 2).astype(np.float32)
        vc = rng.standard_normal((nkv, maxseq, HD)).astype(np.float32)
        mem = xemu.Memory()
        stride = maxseq * HD * 4
        O = mem.zeros(B * nh * HD * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, B)).d(0x188, qkvd).d(0x18c, nh * HD).d(0x190, stride)
             .f(0x194, float(scale)).d(0x198, group))
        gots = []
        for kname, sh in (("k_x_attn", 4096 * group), ("k_x_attn_t", 0xC200))[:2 if group >= 4 else 1]:
            O = mem.zeros(B * nh * HD * 4, 0xA5)
            p = p.q(0x160, O)
            k.launch(kname + SFX, (nkv, B, 1), 32 * group, p.bytes(), mem, shmem=sh)
            gots.append((kname, mem.get(O, np.float32, B * nh * HD).reshape(B, nh, HD)))
        got = gots[0][1]
        want = np.zeros_like(got)
        for b in range(B):
            n = start + b + 1
            for h in range(nh):
                kv = h // group
                q = np.ascontiguousarray(x[b, h * HD:(h + 1) * HD])
                kk = np.ascontiguousarray(kc[kv, :n])
                vv = np.ascontiguousarray(vc[kv, :n])
                o = np.zeros(HD, np.float32)
                L.ref_attend_head(xtest.ptr(q), xtest.ptr(kk), xtest.ptr(vv), n, HD, scale, 512, xtest.ptr(o))
                want[b, h] = o
        for kname, got in gots:
            ok &= xtest.report("%s nh=%d nkv=%d B=%d start=%d" % (kname[2:] + SFX, nh, nkv, B, start), got.ravel(), want.ravel())
    return ok


def t_attnw(rng):
    """the windowed kernels (k_x_attn_w, _tw): no window, one the context has not reached, one position,
    the edges of the tile and of a chunk of 512, a window over three chunks; with and without gpt-oss's
    attention sinks"""
    k, L = kern(), xtest.ref()
    ok = True
    scale = np.float32(L.ref_att_scale(HD))
    for i, (nh, nkv, B, start, maxseq, win) in enumerate([(8, 1, 3, 30, 64, 0), (4, 2, 3, 6, 64, 8), (8, 1, 2, 40, 64, 1),
                                           (4, 2, 3, 100, 128, 32), (8, 1, 2, 300, 320, 128), (4, 1, 3, 510, 1024, 128),
                                           (2, 1, 4, 637, 1024, 128), (4, 1, 2, 1600, 1664, 1024), (3, 1, 2, 1023, 1100, 512),
                                           (2, 1, 1, 700, 768, 0), (4, 1, 2, 1100, 1152, 0)]):
        sinks = (rng.standard_normal(nh) * 3).astype(np.float32) if i % 3 else None
        group, qkvd, stride = nh // nkv, (nh + 2 * nkv) * HD, maxseq * HD * 4
        x = rng.standard_normal((B, qkvd)).astype(np.float32)
        kc = (rng.standard_normal((nkv, maxseq, HD)) * 2).astype(np.float32)
        vc = rng.standard_normal((nkv, maxseq, HD)).astype(np.float32)
        want = np.zeros((B, nh, HD), np.float32)
        for b in range(B):
            n = start + b + 1
            lo = max(n - win, 0) if win else 0
            for h in range(nh):
                q, o = np.ascontiguousarray(x[b, h * HD:(h + 1) * HD]), np.zeros(HD, np.float32)
                L.ref_attend_cached(xtest.ptr(q), xtest.ptr(np.ascontiguousarray(kc[h // group, lo:n])),
                                    xtest.ptr(np.ascontiguousarray(vc[h // group, lo:n])), lo, n - lo, HD, scale, 512, 0, None if sinks is None else xtest.ptr(sinks[h:h + 1].copy()), xtest.ptr(o))
                want[b, h] = o
        for kname, sh in (("k_x_attn_w", 4096 * group), ("k_x_attn_tw", 0xC200))[:2 if group >= 4 else 1]:
            mem = xemu.Memory()
            O = mem.zeros(B * nh * HD * 4, 0xA5)
            p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
                 .q(0x180, state(mem, start, B)).d(0x188, qkvd).d(0x18c, nh * HD).d(0x190, stride)
                 .f(0x194, float(scale)).d(0x198, group).d(0x1a0, win).q(0x1a8, 0 if sinks is None else mem.put(sinks)))
            k.launch(kname + SFX, (nkv, B, 1), 32 * group, p.bytes(), mem, shmem=sh)
            ok &= xtest.report("%s nh=%d nkv=%d B=%d start=%d window=%d%s" % (kname[2:] + SFX, nh, nkv, B, start, win, "" if sinks is None else " sinks"),
                               mem.get(O, np.float32, B * nh * HD), want.ravel())
    return ok


def t_attnb(rng, new=False):
    """the 8-token kernel (exact_attnb.inc): chunk edges inside a CTA, a CTA of fewer tokens, the
    records past the shared ones (built with one chunk there); then the one that keeps its chunks'
    outputs, with a place for each, with some taken, and for too few chunks; new: the one that reads the
    keys once (exact_attnp.inc), over a cache of whole tiles, its chunks' memory full of something else"""
    L, ok = xtest.ref(), True
    scale = np.float32(L.ref_att_scale(HD))
    inc = '%include "exact_kernels.inc"\n%include "exact_attnb.inc"\n'
    if new:
        inc += '%include "exact_attnp.inc"\n'
    if HD != 128:
        inc += '%%assign xb_nv %d\nXATTNB k_x_attn_b%s\nXATTNB k_x_attn_bk%s, 0, 1\n' % (HD // 32, SFX, SFX)
    for shc, nkv, B, start, maxseq, g in [(64, 1, 8, 0, 64, 4), (64, 2, 3, 28, 64, 4), (64, 1, 10, 57, 80, 4),
                                          (64, 1, 8, 508, 516, 4), (64, 1, 8, 1020, 1100, 4),
                                          (1, 1, 2, 1700, 1800, 4), (64, 1, 9, 27, 64, 8), (64, 2, 2, 511, 520, 8), (64, 2, 3, 30, 64, 16),
                                          (64, 1, 3, 1, 32, 4), (64, 1, 5, 2, 32, 4), (64, 1, 1, 4, 32, 4), (64, 1, 2, 5, 32, 8)]:
        if g != 4 and HD != 128:                         # (groups of 8 and 16: heads of 128 alone)
            continue
        if new:
            maxseq = (maxseq + 31) // 32 * 32
        k = xtest.kernels(("%%define XB_SHC %d\n" % shc) + inc)
        nh = g * nkv                                     # (8, 16: two, four CTAs of 4 a KV head)
        qkvd = (nh + 2 * nkv) * HD
        x = rng.standard_normal((B, qkvd)).astype(np.float32)
        kc = (rng.standard_normal((nkv, maxseq, HD)) * 2).astype(np.float32)
        vc = rng.standard_normal((nkv, maxseq, HD)).astype(np.float32)
        if start == 57:
            kc[0, 40, 3], vc[0, 9, 5] = np.nan, -0.0         # a NaN score: e = +0
        if xtest.other():
            continue
        mem = xemu.Memory()
        O = mem.zeros(B * nh * HD * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, B)).d(0x188, qkvd).d(0x18c, nh * HD).d(0x190, maxseq * HD * 4 * 4 // g)
             .f(0x194, float(scale)).d(0x198, 4).d(0x19c, B).d(0x1b4, g // 4 - 1))
        kept, name, got = -(-(start + B) // 512) * 128 * HD, "attn_p" if new else "attn_b" + SFX, []
        if new:
            chunks = (start + B + 511) // 512
            p = p.q(0x1a0, mem.zeros(B * (nh // 4) * chunks * 2304, 0xA5)).d(0x1a8, B * (nh // 4) * 2304).d(0x1ac, nh // 4)
            k.launch("k_x_attn_p", (nh // 4, (B + 7) // 8, 1), 256, p.bytes(), mem, shmem=0x18000)
            got.append(mem.get(O, np.float32, B * nh * HD))
        for kept_, sms, less in (("", 0, 0), ("k", 64, 0), ("k", 5, 0), ("k", 64, 16)) if not new else ():
            busy = [0, 1, 4] if sms == 5 else []
            at, words = places(mem, kept - less, sms, busy) if sms else (0, None)
            p.q(0x1d0, at).d(0x1d8, kept - less).d(0x1dc, sms)
            k.launch("k_x_attn_b" + kept_ + SFX, (nh // 4, (B + 7) // 8, 1), 256, p.bytes(), mem, shmem=0x18000)
            ok &= not sms or free(mem, at + (kept - less) * sms, words)
            got.append(mem.get(O, np.float32, B * nh * HD))
            mem.write(O, b"\xA5" * (B * nh * HD * 4))
        want = np.zeros((B, nh, HD), np.float32)
        for b in range(B):
            n = start + b + 1
            for h in range(nh):
                q = np.ascontiguousarray(x[b, h * HD:(h + 1) * HD])
                o = np.zeros(HD, np.float32)
                L.ref_attend_head(xtest.ptr(q), xtest.ptr(np.ascontiguousarray(kc[h // g, :n])),
                                  xtest.ptr(np.ascontiguousarray(vc[h // g, :n])), n, HD, scale, 512, xtest.ptr(o))
                want[b, h] = o
        for how, o in zip(("", ", kept", ", kept in the free places", ", no room"), got):
            ok &= xtest.report(name + " nkv=%d group=%d B=%d start=%d records %d%s" % (nkv, g, B, start, shc, how), o, want.ravel())
    return ok


def t_attno(rng):
    """the kernel for any group (k_x_attn_o): 32 tokens of one query head a CTA, 4 a warp: warps whose tokens end
    in two tiles and in two chunks, of 1 to 3 tokens, a second CTA; its chunks' outputs in memory with places
    for all, with some taken, without memory and with too little (two passes)"""
    L, ok = xtest.ref(), True
    scale = np.float32(L.ref_att_scale(HD))
    k = kern()
    for g, nkv, B, start, maxseq in [(1, 1, 32, 0, 64), (1, 2, 7, 28, 64), (3, 1, 35, 57, 100), (1, 1, 9, 508, 520), (2, 1, 5, 509, 520),
                                     (1, 1, 6, 1021, 1100), (7, 1, 2, 61, 64), (1, 1, 33, 0, 40), (5, 2, 1, 1700, 1800), (1, 1, 4, 30, 34), (1, 1, 3, 1534, 1537)] + [
                                     (g, 1, 1 + g % 5, 1 + g % 4, 16) for g in range(1, 9)]:
        nh = g * nkv
        qkvd = (nh + 2 * nkv) * HD
        x = rng.standard_normal((B, qkvd)).astype(np.float32)
        kc = (rng.standard_normal((nkv, maxseq, HD)) * 2).astype(np.float32)
        vc = rng.standard_normal((nkv, maxseq, HD)).astype(np.float32)
        if start == 57:
            kc[0, 40, 3], vc[0, 9, 5] = np.nan, -0.0         # a NaN score: e = +0
            kc[0, 70, 3], kc[0, 95, 1] = np.nan, np.nan      # after some of the tokens
        if xtest.other():
            continue
        mem = xemu.Memory()
        O = mem.zeros(B * nh * HD * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, B)).d(0x188, qkvd).d(0x18c, nh * HD).d(0x190, maxseq * HD * 4)
             .f(0x194, float(scale)).d(0x198, g).d(0x19c, B).d(0x1b4, -(-65536 // g)))
        want = np.zeros((B, nh, HD), np.float32)
        for b in range(B):
            n = start + b + 1
            for h in range(nh):
                q, o = np.ascontiguousarray(x[b, h * HD:(h + 1) * HD]), np.zeros(HD, np.float32)
                L.ref_attend_head(xtest.ptr(q), xtest.ptr(np.ascontiguousarray(kc[h // g, :n])),
                                  xtest.ptr(np.ascontiguousarray(vc[h // g, :n])), n, HD, scale, 512, xtest.ptr(o))
                want[b, h] = o
        kept = -(-(start + B) // 512) * 128 * HD
        for sms, less in ((0, 0), (64, 0), (5, 0), (64, 16)):
            busy = [0, 1, 4] if sms == 5 else []
            at, words = places(mem, kept - less, sms, busy) if sms else (0, None)
            p.q(0x1d0, at).d(0x1d8, kept - less).d(0x1dc, sms)
            k.launch("k_x_attn_o" + SFX, (nh, (B + 31) // 32, 1), 256, p.bytes(), mem, shmem=0x18000)
            ok &= not sms or free(mem, at + (kept - less) * sms, words)
            ok &= xtest.report("attn_o%s nkv=%d group=%d B=%d start=%d places %d less %d" % (SFX, nkv, g, B, start, sms, less), mem.get(O, np.float32, B * nh * HD), want.ravel())
            mem.write(O, b"\xA5" * (B * nh * HD * 4))
    return ok


def t_attnbw(rng):
    """the 8-token kernel with a window and sinks (k_x_attn_bw): tokens whose windows start in one tile, in
    two, at a chunk's edge and in the chunk before it; no window, one that some tokens have reached"""
    k, L, ok = kern(), xtest.ref(), True
    scale = np.float32(L.ref_att_scale(HD))
    for i, (g, nkv, B, start, maxseq, win) in enumerate([
            (4, 1, 8, 0, 64, 0), (4, 2, 3, 28, 64, 8), (4, 1, 10, 57, 80, 1), (4, 1, 8, 124, 160, 128),
            (8, 2, 8, 300, 320, 128), (4, 1, 9, 505, 640, 128), (4, 1, 8, 636, 700, 128), (8, 1, 8, 508, 516, 0),
            (4, 1, 8, 1020, 1100, 0), (4, 1, 3, 1150, 1200, 640), (4, 1, 8, 1019, 1100, 512), (4, 1, 8, 66, 100, 64)]):
        nh, stride = g * nkv, maxseq * HD * 4
        sinks = (rng.standard_normal(nh) * 3).astype(np.float32) if i % 3 else None
        qkvd = (nh + 2 * nkv) * HD
        x = rng.standard_normal((B, qkvd)).astype(np.float32)
        kc = (rng.standard_normal((nkv, maxseq, HD)) * 2).astype(np.float32)
        vc = rng.standard_normal((nkv, maxseq, HD)).astype(np.float32)
        if start == 57:
            kc[0, 59, 3], vc[0, 60, 5] = np.nan, -0.0
        if xtest.other():
            continue
        mem = xemu.Memory()
        O = mem.zeros(B * nh * HD * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, B)).d(0x188, qkvd).d(0x18c, nh * HD).d(0x190, stride * 4 // g)
             .f(0x194, float(scale)).d(0x198, 4).d(0x19c, B).d(0x1b4, g // 4 - 1).d(0x1a0, win).q(0x1a8, 0 if sinks is None else mem.put(sinks)))
        kept = -(-(start + B) // 512) * 128 * HD
        got = []
        for name, sms, less in (("", 0, 0), ("k", 64, 0), ("k", 5, 0), ("k", 64, 16)):
            busy = [0, 1, 4] if sms == 5 else []
            at, words = places(mem, kept - less, sms, busy) if sms else (0, None)
            p.q(0x1d0, at).d(0x1d8, kept - less).d(0x1dc, sms)
            k.launch("k_x_attn_bw" + name + SFX, (nh // 4, (B + 7) // 8, 1), 256, p.bytes(), mem, shmem=0x18000)
            ok &= not sms or free(mem, at + (kept - less) * sms, words)
            got.append(mem.get(O, np.float32, B * nh * HD))
            mem.write(O, b"\xA5" * (B * nh * HD * 4))
        want = np.zeros((B, nh, HD), np.float32)
        for b in range(B):
            n = start + b + 1
            lo = max(n - win, 0) if win else 0
            for h in range(nh):
                q, o = np.ascontiguousarray(x[b, h * HD:(h + 1) * HD]), np.zeros(HD, np.float32)
                L.ref_attend_cached(xtest.ptr(q), xtest.ptr(np.ascontiguousarray(kc[h // g, lo:n])),
                                    xtest.ptr(np.ascontiguousarray(vc[h // g, lo:n])), lo, n - lo, HD, scale, 512, 0,
                                    None if sinks is None else xtest.ptr(sinks[h:h + 1].copy()), xtest.ptr(o))
                want[b, h] = o
        for name, o in zip(("", ", kept", ", kept in the free places", ", no room"), got):
            ok &= xtest.report("attn_bw" + SFX + " nkv=%d group=%d B=%d start=%d window=%d%s%s" % (nkv, g, B, start, win, "" if sinks is None else " sinks", name), o, want.ravel())
    return ok


def t_attnc(rng):
    """one token, a CTA a chunk, and the merge (k_x_attn_c, k_x_attn_m)"""
    k, L, ok = kern(), xtest.ref(), True
    scale = np.float32(L.ref_att_scale(HD))
    for nkv, start, maxseq, g in [(2, 0, 1024, 4), (1, 40, 512, 4), (1, 99, 512, 4), (1, 511, 1024, 4),
                                  (1, 1236, 2048, 4), (2, 40, 512, 8), (1, 1100, 1536, 8), (2, 530, 1024, 16), (1, 1, 512, 4), (1, 2, 512, 4), (1, 1027, 1536, 4), (1, 5, 512, 8), (1, 16500, 16896, 4)] + [(1, s, 512, 4) for s in range(3, 32)]:
        if g != 4 and HD != 128:
            continue
        nh = g * nkv                                     # (8, 16: two, four CTAs of 4 a KV head)
        qkvd, CH, n = (nh + 2 * nkv) * HD, maxseq // 512, start + 1
        x = rng.standard_normal((1, qkvd)).astype(np.float32)
        kc = (rng.standard_normal((nkv, maxseq, HD)) * 2).astype(np.float32)
        vc = rng.standard_normal((nkv, maxseq, HD)).astype(np.float32)
        mem = xemu.Memory()
        O = mem.zeros(nh * HD * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, 1)).d(0x188, qkvd).d(0x18c, nh * HD).d(0x190, maxseq * HD * 4 * 4 // g)
             .f(0x194, float(scale)).d(0x198, 4).q(0x1a0, mem.zeros(nh // 4 * CH * 16 * HD, 0xA5))
             .q(0x1a8, mem.zeros(nh // 4 * CH * 32, 0xA5)).d(0x1b0, CH).d(0x1b4, g // 4 - 1))
        k.launch("k_x_attn_c" + SFX, (nh // 4, CH, 1), 128, p.bytes(), mem, shmem=0x2400)
        k.launch("k_x_attn_m" + SFX, (nh // 4, 1, 1), 128, p.bytes(), mem, shmem=0x1000)
        want = np.zeros((nh, HD), np.float32)
        for h in range(nh):
            q, o = np.ascontiguousarray(x[0, h * HD:(h + 1) * HD]), np.zeros(HD, np.float32)
            L.ref_attend_head(xtest.ptr(q), xtest.ptr(np.ascontiguousarray(kc[h // g, :n])),
                              xtest.ptr(np.ascontiguousarray(vc[h // g, :n])), n, HD, scale, 512, xtest.ptr(o))
            want[h] = o
        ok &= xtest.report("attn_c" + SFX + " nkv=%d group=%d start=%d" % (nkv, g, start), mem.get(O, np.float32, nh * HD), want.ravel())
    return ok


def t_attnd(rng):
    """one token, groups of any size (k_x_attn_d, k_x_attn_ma): one or two CTAs a KV head, places left over; every
    number of tiles ahead, whole ones and not"""
    k, L, ok = kern(), xtest.ref(), True
    scale = np.float32(L.ref_att_scale(HD))
    for g, nkv, start, maxseq in [(1, 3, 40, 512), (1, 2, 1236, 2048), (2, 2, 99, 512), (3, 2, 511, 1024), (5, 2, 700, 1024), (6, 1, 40, 512), (7, 2, 513, 1024),
                                  (8, 1, 1100, 1536), (4, 2, 40, 512),
                                  (4, 1, 0, 512), (4, 1, 7, 512), (4, 1, 13, 512), (4, 1, 31, 512), (4, 1, 63, 512), (4, 2, 64, 512), (2, 1, 95, 512), (4, 1, 127, 512),
                                  (1, 1, 255, 512), (4, 1, 480, 512), (4, 1, 500, 512), (4, 1, 607, 1024), (4, 1, 1023, 1024), (1, 1, 1, 512), (2, 1, 2, 512), (3, 1, 3, 512), (5, 1, 5, 512), (8, 1, 6, 512), (2, 1, 16500, 16896)] + [(1, 1, s, 512) for s in range(32, 64)]:
        nh, CH, n, cpk = g * nkv, maxseq // 512, start + 1, 1 + (g > 4)
        qkvd, nx = (nh + 2 * nkv) * HD, nkv * cpk
        x = rng.standard_normal((1, qkvd)).astype(np.float32)
        kc = (rng.standard_normal((nkv, maxseq, HD)) * 2).astype(np.float32)
        vc = rng.standard_normal((nkv, maxseq, HD)).astype(np.float32)
        mem = xemu.Memory()
        O = mem.zeros(nh * HD * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, 1)).d(0x188, qkvd).d(0x18c, nh * HD).d(0x190, maxseq * HD * 4 // cpk)
             .f(0x194, float(scale)).d(0x198, g).q(0x1a0, mem.zeros(nx * CH * 16 * HD, 0xA5))
             .q(0x1a8, mem.zeros(nx * CH * 32, 0xA5)).d(0x1b0, CH).d(0x1b4, cpk - 1))
        k.launch("k_x_attn_d" + SFX, (nx, CH, 1), 256, p.bytes(), mem, shmem=0x2400)
        k.launch("k_x_attn_ma" + SFX, (nx, 1, 1), 128, p.bytes(), mem, shmem=0x1000)
        want = np.zeros((nh, HD), np.float32)
        for h in range(nh):
            q, o = np.ascontiguousarray(x[0, h * HD:(h + 1) * HD]), np.zeros(HD, np.float32)
            L.ref_attend_head(xtest.ptr(q), xtest.ptr(np.ascontiguousarray(kc[h // g, :n])),
                              xtest.ptr(np.ascontiguousarray(vc[h // g, :n])), n, HD, scale, 512, xtest.ptr(o))
            want[h] = o
        ok &= xtest.report("attn_d" + SFX + " nkv=%d group=%d start=%d" % (nkv, g, start), mem.get(O, np.float32, nh * HD), want.ravel())
    return ok


def t_attncw(rng):
    """one token with a window and sinks (k_x_attn_cw, k_x_attn_mw): lo inside a tile, at a chunk's edge, in the
    chunk before the token's, none; the cache's last position"""
    k, L, ok = kern(), xtest.ref(), True
    scale = np.float32(L.ref_att_scale(HD))
    for i, (g, nkv, start, maxseq, win) in enumerate([
            (4, 2, 0, 1024, 0), (8, 1, 40, 512, 8), (4, 1, 63, 64, 40), (8, 2, 300, 512, 128), (4, 1, 700, 1024, 128),
            (4, 1, 511, 512, 0), (8, 1, 560, 1024, 128), (4, 1, 639, 1024, 128), (4, 1, 1236, 2048, 0), (8, 1, 1500, 1536, 1000),
            (4, 1, 90, 512, 1), (4, 1, 16500, 16896, 0)]):
        nh, CH, n = g * nkv, (maxseq + 511) // 512, start + 1
        lo = max(n - win, 0) if win else 0
        sinks = (rng.standard_normal(nh) * 3).astype(np.float32) if i % 3 else None
        qkvd = (nh + 2 * nkv) * HD
        x = rng.standard_normal((1, qkvd)).astype(np.float32)
        kc = (rng.standard_normal((nkv, maxseq, HD)) * 2).astype(np.float32)
        vc = rng.standard_normal((nkv, maxseq, HD)).astype(np.float32)
        mem = xemu.Memory()
        O = mem.zeros(nh * HD * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, 1)).d(0x188, qkvd).d(0x18c, nh * HD).d(0x190, maxseq * HD * 4 * 4 // g)
             .f(0x194, float(scale)).d(0x198, 4).q(0x1a0, mem.zeros(nh // 4 * CH * 16 * HD, 0xA5))
             .q(0x1a8, mem.zeros(nh // 4 * CH * 32, 0xA5)).d(0x1b0, CH).d(0x1b4, g // 4 - 1)
             .d(0x1b8, win).q(0x1c0, 0 if sinks is None else mem.put(sinks)))
        k.launch("k_x_attn_cw" + SFX, (nh // 4, CH, 1), 128, p.bytes(), mem, shmem=0x2400)
        k.launch("k_x_attn_mw" + SFX, (nh // 4, 1, 1), 128, p.bytes(), mem, shmem=0x1000)
        want = np.zeros((nh, HD), np.float32)
        for h in range(nh):
            q, o = np.ascontiguousarray(x[0, h * HD:(h + 1) * HD]), np.zeros(HD, np.float32)
            L.ref_attend_cached(xtest.ptr(q), xtest.ptr(np.ascontiguousarray(kc[h // g, lo:n])),
                                xtest.ptr(np.ascontiguousarray(vc[h // g, lo:n])), lo, n - lo, HD, scale, 512, 0,
                                None if sinks is None else xtest.ptr(sinks[h:h + 1].copy()), xtest.ptr(o))
            want[h] = o
        ok &= xtest.report("attn_cw" + SFX + " nkv=%d group=%d start=%d of %d window=%d%s" % (nkv, g, start, maxseq, win, "" if sinks is None else " sinks"),
                           mem.get(O, np.float32, nh * HD), want.ravel())
    return ok


def t_embed(rng):
    k = kern()
    ok = t_embed_q4k(rng)
    for V, Kd, B in [(7, 512, 3), (5, 2560, 1)]:
        g = xlayout.q6k_gguf(rng, V, Kd)
        # blocks with every |v| small, and a zero block, as the integer route's edges
        gb = g.reshape(V, Kd // 256, 210)
        gb[0, 0, 192:208] = 0                               # m = 0 in every block of the super-block
        gb[1, 0, 192:208] = 1
        dev = xlayout.q6k_dev_rows(g, Kd)
        ids = rng.integers(0, V, B).astype(np.uint32)
        ids[0] = 0
        mem = xemu.Memory()
        W = mem.put(dev)
        Y = mem.zeros(B * Kd * 4, 0xA5)
        for mode in (1, 0):
            if mode:
                src = mem.put(ids)
            else:
                st = np.zeros(16, np.uint32)
                st[0] = ids[0]
                src = mem.put(st)
            p = (xemu.Params().q(0x160, W).q(0x168, Y).q(0x170, src).d(0x178, Kd).d(0x17c, dev.shape[1])
                 .d(0x180, mode))
            nb = B if mode else 1
            k.launch("k_x_embed_q6k", (Kd // 256, nb, 1), 256, p.bytes(), mem)
            got = mem.get(Y, np.float32, nb * Kd).reshape(nb, Kd)
            rows = g2a.q6k_rows(g.reshape(V, Kd // 256, 210))
            q8 = rows[:, :Kd].view(np.int8).astype(np.float32).reshape(V, Kd // 32, 32)
            sc = rows[:, Kd:].copy().view("<f2").astype(np.float32)
            want = (q8 * sc[..., None]).astype(np.float32).reshape(V, Kd)[ids[:nb]]
            ok &= xtest.report("embed q6k V=%d K=%d B=%d mode=%d" % (V, Kd, nb, mode), got.ravel(), want.ravel())
    return ok


def t_embed_q4k(rng):
    """k_x_embed_q4k: the float route's Q8_0 row of the token (as k_x_cv_q4k
    makes it), then x = q8 * scale"""
    k = kern()
    ok = True
    for V, Kd, B in [(6, 512, 3), (4, 4096, 2)]:
        g = xlayout.q4k_gguf(rng, V, Kd)
        dev = xlayout.q4k_dev_rows(g, Kd)
        with np.errstate(all="ignore"):
            rows = g2a.f32_q8_rows(g2a.float_rows(g, g2a.T_Q4_K))
        q8 = rows[:, :Kd].view(np.int8).astype(np.float32).reshape(V, Kd // 32, 32)
        sc = rows[:, Kd:Kd + Kd // 16].copy().view("<f2").astype(np.float32)
        ids = rng.integers(0, V, B).astype(np.uint32)
        mem = xemu.Memory()
        W = mem.put(dev)
        Y = mem.zeros(B * Kd * 4, 0xA5)
        for mode in (1, 0):
            if mode:
                src = mem.put(ids)
            else:
                st = np.zeros(16, np.uint32)
                st[0] = ids[0]
                src = mem.put(st)
            p = (xemu.Params().q(0x160, W).q(0x168, Y).q(0x170, src).d(0x178, Kd).d(0x17c, dev.shape[1])
                 .d(0x180, mode))
            nb = B if mode else 1
            k.launch("k_x_embed_q4k", (Kd // 256, nb, 1), 256, p.bytes(), mem)
            got = mem.get(Y, np.float32, nb * Kd).reshape(nb, Kd)
            with np.errstate(all="ignore"):
                want = (q8 * sc[..., None]).astype(np.float32).reshape(V, Kd)[ids[:nb]]
            ok &= xtest.report("embed q4k V=%d K=%d B=%d mode=%d" % (V, Kd, nb, mode), got.ravel(), want.ravel())
    return ok


def t_embed_q80(rng):
    """k_x_embed_q80: the pack's Q8_0 row of the token (K int8, K/32 fp16),
    x = q8 * scale"""
    k = kern()
    ok = True
    for V, Kd, B in [(6, 512, 3), (4, 1024, 2)]:
        q8 = rng.integers(-128, 128, (V, Kd)).astype(np.int8)
        sc = xlayout.f16_bits(rng, V * Kd // 32).reshape(V, Kd // 32)
        dev = np.concatenate([q8.view(np.uint8), sc.view(np.uint8).reshape(V, Kd // 16)], axis=1)
        ids = rng.integers(0, V, B).astype(np.uint32)
        mem = xemu.Memory()
        W = mem.put(dev)
        Y = mem.zeros(B * Kd * 4, 0xA5)
        for mode in (1, 0):
            if mode:
                src = mem.put(ids)
            else:
                st = np.zeros(16, np.uint32)
                st[0] = ids[0]
                src = mem.put(st)
            p = (xemu.Params().q(0x160, W).q(0x168, Y).q(0x170, src).d(0x178, Kd).d(0x17c, dev.shape[1])
                 .d(0x180, mode))
            nb = B if mode else 1
            k.launch("k_x_embed_q80", (Kd // 256, nb, 1), 256, p.bytes(), mem)
            got = mem.get(Y, np.float32, nb * Kd).reshape(nb, Kd)
            with np.errstate(all="ignore"):
                want = (q8.astype(np.float32).reshape(V, Kd // 32, 32)
                        * sc.view("<f2").astype(np.float32)[..., None]).astype(np.float32).reshape(V, Kd)[ids[:nb]]
            ok &= xtest.report("embed q80 V=%d K=%d B=%d mode=%d" % (V, Kd, nb, mode), got.ravel(), want.ravel())
    return ok


def t_swiglu(rng):
    k, L = kern(), xtest.ref()
    ok = True
    for B, M in [(1, 256), (3, 9728 // 4), (33, 64)]:
        gu = (rng.standard_normal((B, 2 * M)) * np.exp2(rng.integers(-4, 6, (B, 1)))).astype(np.float32)
        gu[0, 3] = np.float32(-0.0)
        gu[0, 4] = np.float32(-100.0)
        gu[-1, 5] = np.float32(1e-40)
        mem = xemu.Memory()
        X = mem.put(gu)
        ldb = (B + 31) // 32 * 32
        Q = mem.zeros(B * M, 0xA5)
        S = mem.zeros(4 * ldb * M // 32, 0xA5)
        U = mem.zeros(4 * ldb * M // 32, 0xA5)
        F = mem.zeros(4 * B * M, 0xA5)
        p = (xemu.Params().q(0x160, X).q(0x168, Q).q(0x170, S).q(0x178, U).d(0x180, M).d(0x184, 2 * M)
             .q(0x188, F).d(0x190, M).d(0x194, ldb))
        k.launch("k_x_swiglu", ((M // 32 + 7) // 8, B, 1), 256, p.bytes(), mem)
        wy = np.zeros((B, M), np.float32)
        wq, ws, wu = np.zeros((B, M), np.int8), np.zeros((B, M // 32), np.float32), np.zeros((B, M // 32), np.float32)
        for b in range(B):
            g = np.ascontiguousarray(gu[b, :M])
            up = np.ascontiguousarray(gu[b, M:])
            L.ref_silu_mul(xtest.ptr(g), xtest.ptr(up), M)
            wy[b] = g
            q, s, u = np.zeros(M, np.int8), np.zeros(M // 32, np.float32), np.zeros(M // 32, np.float32)
            L.ref_quant_q8(xtest.ptr(g), M, xtest.ptr(q), xtest.ptr(s), xtest.ptr(u))
            wq[b], ws[b], wu[b] = q, s, u
        tag = "B=%d M=%d" % (B, M)
        ok &= xtest.report("swiglu y " + tag, mem.get(F, np.float32, B * M), wy.ravel())
        ok &= xtest.report("swiglu codes " + tag, mem.get(Q, np.int8, B * M).astype(np.float32), wq.ravel().astype(np.float32))
        gs = mem.get(S, np.float32, ldb * M // 32).reshape(M // 32, ldb)[:, :B].T
        gu_ = mem.get(U, np.float32, ldb * M // 32).reshape(M // 32, ldb)[:, :B].T
        ok &= xtest.report("swiglu xs " + tag, gs.ravel(), ws.ravel())
        ok &= xtest.report("swiglu xsum " + tag, gu_.ravel(), wu.ravel())
    return ok


def t_cv(rng, types=("q6k", "q4k", "q5k")):
    k = kern()
    ok = True
    for typ, M, Kd in [("q6k", 5, 512), ("q6k", 3, 2560), ("q4k", 6, 512), ("q4k", 2, 2560), ("q5k", 6, 512), ("q5k", 2, 3072)]:
        if typ not in types:
            continue
        if typ == "q6k":
            g = xlayout.q6k_gguf(rng, M, Kd)
            g.reshape(M, Kd // 256, 210)[0, 0, 192:208] = 0
            dev = xlayout.q6k_dev_rows(g, Kd)
            want = g2a.q6k_rows(g.reshape(M, Kd // 256, 210))
        elif typ == "q5k":
            g = xlayout.q5k_gguf(rng, M, Kd)
            dev = g                                 # the pack's Q5_K rows: the GGUF blocks
            with np.errstate(all="ignore"):
                want = g2a.f32_q8_rows(g2a.float_rows(g, g2a.T_Q5_K))
        else:
            g = xlayout.q4k_gguf(rng, M, Kd)
            dev = xlayout.q4k_dev_rows(g, Kd)
            with np.errstate(all="ignore"):
                want = g2a.f32_q8_rows(g2a.float_rows(g, g2a.T_Q4_K))
        ds = (Kd + Kd // 16 + 15) // 16 * 16
        mem = xemu.Memory()
        S = mem.put(dev)
        D = mem.zeros(M * ds, 0xA5)
        p = xemu.Params().q(0x160, D).q(0x168, S).d(0x170, Kd).d(0x174, dev.shape[1]).d(0x178, ds)
        k.launch("k_x_cv_" + typ, (Kd // 256, M, 1), 256, p.bytes(), mem)
        got = mem.get(D, np.uint8, M * ds).reshape(M, ds)[:, :Kd + Kd // 16]
        bad = np.nonzero(got != want)
        if len(bad[0]):
            print("FAIL cv %s M=%d K=%d: %d bytes differ, first at %s" % (typ, M, Kd, len(bad[0]), (bad[0][0], bad[1][0])))
            ok = False
        else:
            print("PASS cv %s M=%d K=%d %d bytes" % (typ, M, Kd, got.size))
    return ok


def at_width(hd, f):
    """f with heads of hd values"""
    def run(rng):
        global HD, SFX
        HD, SFX = hd, "_h%d" % hd
        try:
            return f(rng)
        finally:
            HD, SFX = 128, ""
    return run


GROUPS = {"cv": t_cv, "rope": t_rope, "rope_v": t_rope_v, "scale": t_scale, "attn": t_attn, "attnb": t_attnb, "attnp": lambda rng: t_attnb(rng, True), "attnc": t_attnc, "attno": t_attno, "attnd": t_attnd, "embed": t_embed, "embed_q80": t_embed_q80, "swiglu": t_swiglu}
for _n in ("rope_v", "attn", "attnb", "attnc", "attno", "attnd"):      # the same kernels at heads of 64 (exact_heads.inc)
    GROUPS[_n + "_h64"] = at_width(64, GROUPS[_n])
GROUPS["attnw_h64"] = at_width(64, t_attnw)
GROUPS["attnbw_h64"] = at_width(64, t_attnbw)
GROUPS["attncw_h64"] = at_width(64, t_attncw)
SHARES = {n + w: 5 for n in ("attnb", "attnbw", "attno") for w in ("", "_h64")}      # (xtest.other)


def main():
    groups = sys.argv[1:] or list(GROUPS)
    ok = True
    for g in groups:
        ok &= GROUPS[g](np.random.default_rng(11))
    print("xattn: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
