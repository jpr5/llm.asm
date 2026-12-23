# The exact-mode contract

Exact mode (`--exact`, the default; `--exact-q6` is the same option under its earlier name) promises that the same model and the same input give the same output bytes on every supported machine, architecture and thread count. This file is that promise written down as arithmetic: for every operation exact mode runs, the exact sequence of rounding steps. Code that performs that sequence is correct on any chip; code that moves a rounding point is wrong, however close its numbers are.

- Integer arithmetic is exact, so it may be done in any order, with any instructions, in any lanes.
- Every floating-point step is fixed: which values are rounded, in what order, which ones are fused.
- A kernel family (AVX2, AVX-512 VNNI, AMX, NEON `sdot`/`smmla`, a GPU) may change everything else: data layout, interleaving and repacking, prefetch, tiling, which integer instructions, how many rows or tokens a pass computes, fusion of steps that are separate kernels here, and how rows are split over threads. Threads split work by output rows (and by tokens in a batch) only, never inside a row's sum.

The contract is derived from the kernels as they stand (x86 `shared/*.asm`, arm64 `aarch64/*.s`), which agree byte for byte. Its executable form is `tests/exact/ref/exact_ref.c`, portable C written as the steps below, and the golden suite built from it (`make test-exact-contract`, "Golden suite"). Fast mode (`--fast`, `--fast-prompt`, `--fast-native`) is not bound by it.

Since December 15, 2026, exact mode reads a GGUF file's Q6_K matrices as the file has them while generating (the Q6_K order below; before, the loader widened them to Q8_0 rows by the integer route and exact mode read those). Prompts still read the Q8_0 rows, which the loader keeps beside the Q6_K ones. This changes the output of files with Q6_K tensors (Q4_K_M, Q5_K_M, Q6_K files), not of Q8_0, Q4_0 or BF16 files or of .asmbin files (an .asmbin has no Q6_K rows: its converter widens them). It is one definition on every build that has an exact mode: the x86-64 engine (AVX2, AVX-512 VNNI, AMX) and the x86 bare-metal image, which runs that engine; the arm64 default build, the one-mode exact build (`A64_EXACT=1`), the ARMv8.0 build (`A64_PORTABLE=1`, whose Q6_K rows take their integer totals without `sdot`) and both arm64 bare-metal images, which lay the model out for the mode before the engine starts. `make test-exact-builds` and `make test-baremetal-gguf-a64` hold them to it ("Golden suite").

Which Q6_K matrices keep the file's rows is the loader's choice, the one `--fast-native` makes, and the same on every build:

| Files | generating reads the file's rows of | the widened Q8_0 rows of |
|---|---|---|
| dense (Qwen3, Llama, Qwen2, Mistral, Granite, SmolLM2) | q, k, v (all three Q6_K, or v Q6_K beside Q4_K q and k), attn_output, gate and up (both Q6_K), ffn_down, the LM head | the rest |
| Mamba-2 hybrids (Granite 4.0-H, Nemotron 3) | the same in their attention and FFN blocks, a shared expert's included; the LM head | the Mamba-2 mixer (ssm_in, ssm_out), the experts |
| Phi-4-mini | the LM head | every other |
| Gemma 4 | v beside Q4_K q and k in sliding-window layers with their own KV rows, ffn_down, a tied embedding as the LM head | the rest |
| Qwen3.5, the Qwen mixtures of experts, Qwen4, gpt-oss | none | all |

Qwen3.5's small ssm_alpha and ssm_beta run as floats of the file's values, in prompts too. `make test-exact-steps` holds both engines to this table ("Golden suite").

**Releases 0.8.0 to 0.8.3 break this definition on ARM64 for Mamba-2 hybrids:** they read the widened rows of the attention matrices, so for a Granite 4.0-H or Nemotron 3 file with Q6_K attention tensors (Granite 4.0-H Q4_K_M: attn_v of some layers) the generated tokens' logits are not x86-64's. x86-64 has it right in those releases.

Outside exact mode's definition: the x86 `AVX1=1` and `SSE2=1` builds have no fused multiply-add and `FAST_Q8=0` keeps activations in 32-bit floats: none of them gives exact mode's bytes for any file (Qwen3-0.6B Q8_0: `54aa60f3` for `AVX1=1` and `d6fe4c60` for `FAST_Q8=0` against `41844d28`), and none reads Q4_K files. The arm64 one-mode fast build (`A64_EXACT=0`) has no exact mode.

## Version

The contract has a version, one for every build. A [replay receipt](RECEIPTS.md) names it as `tie-exact/VERSION`, now `tie-exact/0.1`.

- **Now, before the final release: `0.N`.** `N` is a whole number that counts the changes, not a decimal: 0.9 is followed by 0.10. Any release can bring the next one, and an answer replays only on a release with the same `0.N`.
- **From the final release on: `1`, then `2`, `3`,** without a dot. From 1 on, a version is kept.

| Version | First release | What changed |
|---|---|---|
| 0.1 | 0.8.0 | the first numbered version: the arithmetic in this file. Releases 0.8.0 to 0.8.3 have it too, but for ARM64 on Mamba-2 hybrids (above); they were made before the number and give no receipts |

A change that can change exact mode's output bytes, in the arithmetic or in which rows a file's matrices are read from, takes the next number:

1. `server/exact.version`, the one place the number is kept: the server embeds it and the bare-metal images are built with it.
2. A new last line in `tests/exact/versions`: the number and the sha256 of `tests/exact/golden.sha256`.
3. A row in the table above.
4. The [reference answers](#reference-answers), recorded again.

Version 1 needs every family below covered by reference answers; `answers.py check` refuses it before.

`make exact-golden` refuses goldens that are not those of the current version, a number that skips or goes back, and anything that is neither `0.N` nor a whole number from 1; the server's tests compare the goldens too. Two things no check catches: an old line of `tests/exact/versions` edited in place, and a change to what the golden suite does not cover yet ("Gaps"), which needs a new number all the same.

## Notation

- `fl(e)`: `e` computed in IEEE-754 binary32 and rounded to nearest, ties to even. Every `+ - * /` and `sqrt` below on floats is one such rounding. `float(n)` converts an integer (exact below 2^24, rounded to nearest even above). `(float) d` converts a binary64 to binary32, rounded to nearest even.
- `fma(a, b, c)`: `a * b + c` with one rounding. Only the steps written as `fma` are fused; every other product is rounded before it is added.
- fp16 values (scales, `--kv f16`) widen to binary32 exactly, subnormals included.
- No flush-to-zero, no denormals-are-zero: subnormal inputs and results are kept (x86 MXCSR and arm64 FPCR at their defaults).
- Division and square root are correctly rounded (no reciprocal or reciprocal-square-root estimates).
- `max(a, b)` is `a > b ? a : b` (x86 `maxps`: the second operand on equality or NaN); `min(a, b)` is `a < b ? a : b`.
- `cvt(v)`: binary32 to int32 rounded to nearest even; a NaN or out-of-range value gives `INT32_MIN` (x86 `cvtps2dq`; arm64 mirrors it). `rint(v)`: round to an integral value, nearest even.
- A NaN produced by an invalid operation is `0xFFC00000` (x86's default NaN; the arm64 kernels map their default NaN to it where it can arise). The contract's domain is finite inputs and finite results except where an operation below says otherwise; the suite's `edge_*` groups show what happens outside it.
- Lane trees are given as explicit parenthesizations. "Lane `l`" means element positions congruent to `l`; a 4-lane machine implements an 8-lane tree with two registers.

## Activations: quantization to 8 bits

Every matrix-vector product first quantizes its input vector `x` (length `K`, a multiple of 32) in blocks of 32 (`quantize_x_q8_0`, `QXQ`):

1. `m` = the largest `|x_i|` of the block, by this tree over the 32 absolute values `a_0 .. a_31` (it matters only for NaN and for the sign of a zero): `t_l = max(max(a_l, a_{8+l}), max(a_{16+l}, a_{24+l}))` for `l = 0..7`; `u_l = max(t_l, t_{l+4})` for `l = 0..3`; `m = max(max(u_0, u_2), max(u_1, u_3))`.
2. `xs = fl(m * c)` with `c = fl(1/127)` = `0x3C010204` (a multiplication, not `m / 127`).
3. `inv = fl(127 / m)` if `m > 0`, else 0 (also for `m` NaN).
4. `q_i = clamp(cvt(fl(x_i * inv)), -127, 127)`, stored as int8. Codes are never -128.
5. `xsum = fl(float(sum of the block's q_i) * xs)` (the Q4_K kernels' min term).

The batched path quantizes each token the same way. Activations are never rounded per 256 values in exact mode (that is fast mode's Q4_K chunk arithmetic).

## Matrix-vector products

Per output row and token. `T_b` is the exact integer total of the 32 products of block `b` (`K/32` blocks). The scale step `s_b` is rounded once, then one fused multiply-add per block. Rows are independent; a batch (`matmul_q8_0_batch_range`, `q8b_*`, prompt chunks, batched decode) computes each (row, token) with exactly the steps of one token.

### Q8_0 (`--exact` 8-bit rows; also F16, BF16, F32, Q5_K, Q6_K, Q3_K, Q2_K, IQ4_NL, IQ4_XS weights after load)

Row: `K` int8 codes `w`, then `K/32` scales `ws` (fp16; `.asmbin` v1: fp32).

    T_b = sum of w_i * q_i over block b                  (exact; every int8 w, -128 included)
    s_b = fl(ws_b * xs_b)
    F[b mod 4] = fma(float(T_b), s_b, F[b mod 4])        for b < 4 * floor(K / 128), in order of b
    t = fma(float(T_b), s_b, t)                           for the remaining (tail) blocks, in order
    out = fl(fl(fl(F0 + F1) + fl(F2 + F3)) + t)           F0..F3, t start at +0

`|T_b| <= 32 * 128 * 127`, so `float(T_b)` is exact.

### Q4_0

Row: `K/2` bytes of codes, then `K/32` fp16 scales `d`. Codes in groups of 64 weights / 32 bytes: byte `j` of group `g` holds weight `64g + j` in its low nibble and weight `64g + 32 + j` in its high nibble. Weight value `(c - 8) * d`. `K` is a multiple of 64.

    T_b = sum of (c_i - 8) * q_i;  s_b = fl(d_b * xs_b);  then as Q8_0 (a 64-weight tail is two tail blocks)

### Q4_K (the engines' Q4_K rows)

Row: the codes as Q4_0's (4 bits, `0..15`, no offset), then per super-block of 256 weights a 16-byte header: fp16 `d`, fp16 `dmin`, 8 bytes `b_j = sc_lo | m_lo << 4`, a u32 `h`; `sc_j = sc_lo | ((h >> 2j) & 3) << 4`, `m_j = m_lo | ((h >> (16 + 2j)) & 3) << 4` (6 bits each). Sub-block `j` of super-block `s` is global block `8s + j`. `K` is a multiple of 256.

    S_j = fl(fl(float(sc_j) * d) * xs_j)
    M_j = fl(float(m_j) * dmin)
    G[j mod 4] = fma(M_j, xsum_j, G[j mod 4])
    F[j mod 4] = fma(float(T_j), S_j, F[j mod 4])        T_j = sum of c_i * q_i (exact)
    out = fl(fl(fl(F0 + F1) + fl(F2 + F3)) - fl(fl(G0 + G1) + fl(G2 + G3)))

`j mod 4` counts over the whole row (blocks `0, 1, 2, ...`); `G` and `F` are independent, so their relative order does not matter.

### Q6_K (generating)

Rows as GGUF stores them: per 256 weights 210 bytes `ql[128] qh[64] sc[16] d` (int8 scales, fp16 `d`). Weight `w` of a super-block (`h = w / 128`, `l = w mod 128`, `quad = l / 32`, `j = l mod 32`): `lo = ql[64h + j + 32 (quad & 1)]`, low nibble for `quad < 2`, high nibble otherwise; `q = lo | ((qh[32h + j] >> 2 quad) & 3) << 4`; value `d * sc[w / 16] * (q - 32)`.

    T_b = sum of q_i * sc_i * (code_i - 32) over block b  (exact; |T_b| < 2^24)
    F[b mod 4] = fma(float(T_b), fl(d * xs_b), F[b mod 4])
    out = fl(fl(fl(F0 + F1) + fl(F2 + F3)) + 0)

This is Q8_0's order with `ws_b = d` of the super-block. Prompts read the Q8_0 rows the loader also keeps; the LM head and a tied embedding are Q6_K rows only.

### Load-time conversions

Exact mode reads several GGUF types as Q8_0 rows made at load; the conversion is part of the contract. Integer route (Q6_K, Q3_K): per 32 weights with `m` the largest integer `|v|`, `q8 = sign(v) * floor((2 |v| 127 + m) / (2m))` and the block scale `fp16(fl(fl(d * m) / 127))`. Float route (F32, F16, BF16, Q5_K, Q2_K, IQ4_NL, IQ4_XS, converted Q4_K): each weight dequantized as llama.cpp does (one rounding per product and per subtraction), then `scale = fp16(fl(max |w| / 127))`, `q8 = rint(fl(w * fl(1 / scale)))` clamped to `-127..127`, zeros for a scale that rounds to zero. `scripts/gguf_to_asmbin.py` is the reference ([MODELS.md](MODELS.md)).

### Other formats exact mode runs, not in the golden suite yet

MXFP4 (gpt-oss experts) as in [VERIFICATION.md](VERIFICATION.md#what-exact-means); Q5_0 rows (`matmul_q5_0_range_px`).

## Elementwise operations and reductions

### exp (`fast_expf`)

The contract's own exp, used by softmax, SwiGLU and the attention merge (never a libm or GPU approximation):

    keep = (x >= lo)                                       lo = -87.3365447504 (binary32), false for NaN
    x = min(max(x, lo), hi)                                hi = 88.3762626647949
    k = rint(fl(x * log2e))                                log2e = 1.4426950408889634
    r = fma(-k, ln2_hi, x);  r = fma(-k, ln2_lo, r)        ln2_hi = 0.693359375, ln2_lo = -0.000212194440
    p = c6;  p = fma(p, r, c5); fma(p, r, c4); fma(p, r, c3); fma(p, r, c2); fma(p, r, 1); fma(p, r, 1)
    y = fl(p * 2^k)                                        2^k: exponent field k + 127
    exp(x) = keep ? y : +0

`c2 = 0.5`, `c3 = 0.1666666716337204`, `c4 = 0.0416666679084301`, `c5 = 0.008333333767950535`, `c6 = 0.0013888889225199819`, all binary32 (the decimal literals rounded to nearest).

### RMSNorm (`rmsnorm_avx2`; `n` a multiple of 32)

    acc[(i / 8) mod 4][i mod 8] = fma(x_i, x_i, acc[..][..])    i ascending, all accumulators from +0
    v_l = fl(fl(acc0_l + acc1_l) + fl(acc2_l + acc3_l))   l = 0..7
    w_l = fl(v_l + v_{l+4})                                l = 0..3
    ss  = fl(fl(w0 + w1) + fl(w2 + w3))
    inv = fl(1 / fl(sqrt(fl(fl(ss / float(n)) + eps))))
    out_i = fl(fl(x_i * inv) * g_i)

This 32-lane tree is the one every float dot product of the engines uses (`dot_f32`).

### RoPE (split halves, Qwen3 / NeoX)

Frequencies, once per model, in binary64 with the contract's own `log` and `exp`:

    step = -(log(double(theta)) / double(head_dim));  inv_freq_i = exp(double(2i) * step)

`log(x)`: `x = m * 2^e` with `m` in `[1, 2)` from the bits; if not `m < sqrt(2)`: `m = m * 0.5`, `e = e + 1`; `u = (m - 1) / (m + 1)`, `u2 = u * u`; `p = 1/13`, then `p = fma(p, u2, c)` for `c = 1/11, 1/9, 1/7, 1/5, 1/3, 1`; `p = p * u`; `p = p + p`; result `fma(double(e), ln2, p)`. `exp(x)`: `k = rint(x * log2e)`; `r = fma(-k, ln2, x)`; `r = fma(-k, 0, r)`; `p = 1/10!`, then `p = fma(p, r, c)` for `c = 1/9!, ..., 1/3!, 1/2, 1, 1`; result `p * 2^k`. All binary64; constants as in `shared/math.asm`.

Per position: `angle = fl64(double(pos) * inv_freq_i)`; `sin, cos` by `fast_sincos_f64`: `q = rint(angle * 2/pi)`, `r = fma(-q, pio2_hi, angle)`, `r = fma(-q, pio2_lo, r)`, `r2 = r * r`, `sin_r = r * Horner(r2)` and `cos_r = Horner(r2)` (degree 11 / 10, by fma), quadrant `q mod 4` selects and negates; then `cos_i = (float) cos`, `sin_i = (float) sin`.

Apply to each head (`h = head_dim / 2`): `x1' = fma(-x2, sin_i, fl(x1 * cos_i))`, `x2' = fma(x1, sin_i, fl(x2 * cos_i))` with `x1 = x_i`, `x2 = x_{i+h}`.

Not covered here: YaRN and the Llama 3 frequency scaling, partial rotary dimensions, and the other architectures' RoPE variants (they are in the engines; see "Gaps").

### Softmax (`softmax_ml_avx2`; attention, sampling)

1. `M`: for `n < 64`, `M = x_0`, then `M = max(M, x_i)` for `i = 1 .. n-1`. For `n >= 64`: four 8-lane accumulators start at `x_0 .. x_31`; each further whole group of 32 updates them lane-wise (`a = max(a, x)`); then `v_l = max(max(a0_l, a1_l), max(a2_l, a3_l))`, `u_l = max(v_l, v_{l+4})`, `M = max(max(u0, u2), max(u1, u3))`; then the elements after the last whole group of 32 one at a time.
2. `e_i = exp(fl(x_i - M))`.
3. Sum: element `i` of every whole group of 8 goes into lane `i mod 8` in order (`s_l = fl(s_l + e_i)` from +0); `S = fl(fl(fl(s0 + s4) + fl(s1 + s5)) + fl(fl(s2 + s6) + fl(s3 + s7)))`; then the elements after the last whole group of 8: `S = fl(S + e_i)` in order.
4. `x_i = fl(e_i * fl(1 / S))` (a reciprocal, then a multiplication).

### SwiGLU (`silu_mul`) and residual adds

    e = exp(-|g|);  num = (sign bit of g) ? e : 1;  out = fl(fl(fl(num * g) / fl(e + 1)) * up)

Residual add (`vec_add`): `x_i = fl(x_i + y_i)`.

### Embeddings

A token's row of a Q8_0 embedding: `x_i = fl(float(w_i) * ws_b)`; Q4_0: `fl(float(c - 8) * d)`. A Q6_K embedding is widened to its Q8_0 row by the integer route first.

### LM head, argmax, sampling

The LM head is a matrix-vector product above (Q8_0 rows, or a file's Q6_K rows). Greedy decoding takes `argmax`: the first index of the largest value for inputs without NaN; exactly: `n < 8` one at a time (strictly greater replaces); else 8 lanes over the whole groups of 8 (strictly greater replaces), the lanes merged in order 1..7 (greater replaces, equal keeps the smaller index, unordered never replaces), then the elements after the last whole group (strictly greater replaces).

Sampling (`sample_top_p`): `p_i = fl(logit_i * fl(1 / temp))`, softmax as above; xorshift64* (`s ^= s >> 12; s ^= s << 25; s ^= s >> 27`, output `s * 0x2545F4914F6CDD1D`), `u = fl(float(top 24 bits) * 2^-24)`; if not `fl(1 - topp) > 1e-5`: the first `i` whose running sum `c = fl(c + p_i)` is `>= u`, else the last index; otherwise `thr = fl(fl(max p * 1) * fl(1 - topp))` (max by `max` from `p_0`, in order), `target = fl(u * K)` with `K` the in-order sum of the `p_i >= thr`, and the first kept `i` whose running sum of kept values is `>= target`, else the last kept index. Top-k is not part of exact mode (the x86 routine has it, always off; the arm64 routine has none).

## Attention

Per query head and position, with K and V rows of `head_dim` floats (`--kv f32`; `--kv f16`: each value stored as fp16 rounded to nearest even when written, widened exactly when read, then the same steps).

    scale = fl(1 / fl(sqrt(float(head_dim))))
    s_t = fl(dot(q, k_t) * scale)                          dot: the 32-lane tree of RMSNorm
    p = softmax(s over the positions of the chunk), keeping M_c and S_c
    o_c,i = fma(p_t, v_t,i, o_c,i) for t ascending, from +0

Positions `0 .. pos` are split into chunks of 512 starting at 0 (`ATT_CHUNK`). With one chunk the output is `o_0`. With several (`ga_merge`): `M = max` of the `M_c` in order of `c`; `w_c = fl(exp(fl(M_c - M)) * S_c)`; `L = sum of w_c` in order from +0; `a_c = fl(w_c / L)`; `out_i = fma(a_c, o_c,i, out_i)` for `c` ascending, from +0. Pairing two query heads in one pass, the paged cache and any thread or tile split do not change these steps.

`--kv q8`: K and V rows stored as llama.cpp's q8_0 (int8 per 32 values, fp16 scale); scores quantize the query the same way and use int8 dot products per block with a fixed order of additions; V widens exactly (`int8 * scale`) and then follows the f32 steps ([VERIFICATION.md](VERIFICATION.md#8-bit-kv-cache)). The score order is not written out here yet ("Gaps").

`exp_f64`, `log_f64` and the attention steps are in `exact_ref.c` (`ref_attend_head`); the attention composition is not yet compared with the engines at kernel level.

## Gated DeltaNet (Qwen3.5)

Qwen3.5's linear-attention layers (`deltanet_layer`, `deltanet_heads_range`; x86 `shared/transformer.asm`, arm64 `aarch64/transformer.s`, the kernels in `shared/math.asm` / `aarch64/math.s`). Heads have 128 keys and 128 values; `H` value heads, `Hk` key heads, `C = 2 Hk 128 + H 128` conv channels. Per token, after the layer's RMSNorm:

1. Projections: `[q k v | z] = W_proj n` (one matrix-vector product above, or two when a file stores `attn_qkv` and `attn_gate` in different types); per value head `h`, `a_h = dot(W_a[h], n)` and `b_h = dot(W_b[h], n)` with f32 weights (`dot`: the 32-lane tree of RMSNorm).
2. Conv (`conv4_step_avx2`) over the `C` channels with the layer's last three pre-conv vectors `h0` (oldest), `h1`, `h2` and taps `w0..w3` (`w3` multiplies the current `x`), every product and sum rounded on its own:

        y = fl(fl(fl(fl(h0 * w0) + fl(h1 * w1)) + fl(h2 * w2)) + fl(x * w3))
        history <- [h1, h2, x]

   then `y = silu(y) * 1` (SwiGLU's steps above with `up = 1`).
3. Per key head: `q` and `k` are its 128-float slices of `y`. `l2norm(x)`: `ss = dot(x, x)`, `inv = fl(1 / fl(sqrt(fl(ss + 1e-6))))`, `x_i = fl(inv * x_i)` (`1e-6` in binary32). `q = l2norm(q)`, then `q_i = fl(qs * q_i)` with `qs = (float)(1 / sqrt(double(128)))` (binary64, then rounded); `k = l2norm(k)`. Value head `h` reads key head `h / (H / Hk)` (a GGUF file: `h mod Hk`).
4. Per value head, in binary64 with the contract's `exp` and `log` (RoPE's): `sp = double(a_h) + double(dt_bias_h)`; if not `sp > 20` (NaN included): `sp = log(exp(sp) + 1)`; `g = sp * double(neg_exp_a_h)` (the file's `-exp(A_log)`); `dec = (float) exp(g)`; `beta = (float) (1 / (exp(-double(b_h)) + 1))`.
5. State `S` (per layer and value head, `S[i][j]`: key `i`, value `j`; cleared when a pass starts at position 0), per value column `j` alone (`deltanet_head_avx2`):

        kv = fma(k_i, S_ij, kv)                  i = 0 .. 127, from +0 (the old S)
        delta = fl(fl(v_j - fl(kv * dec)) * beta)
        S_ij = fma(k_i, delta, fl(S_ij * dec));  o_j = fma(q_i, S_ij, o_j)    i = 0 .. 127, o_j from +0 (the new S)

6. Gated norm: `o_h = rmsnorm(o_h) * gnorm_w` (RMSNorm above, `n = 128`, the model's eps), then over the `H 128` values `z = silu(z) * o` (SwiGLU above), and `W_out z` (a matrix-vector product).

A prompt chunk runs each head over its tokens in order with exactly these steps per token. Qwen3.5's full-attention layers gate their output (`sigmoid_mul_avx2`): `e = exp(-|g|)`; `num = (sign bit of g) ? e : 1`; `o_i = fl(fl(num * o_i) / fl(e + 1))`; their partial RoPE and q / k norms are not written out here yet ("Gaps").

`exact_ref.c`: `ref_conv4`, `ref_l2norm`, `ref_dn_gate`, `ref_dn_head`, `ref_sigmoid_mul`; golden group `deltanet`.

## Golden suite

`tests/exact/` holds the contract's executable form and the checks that hold every kernel family to it.

- `ref/exact_ref.c`: the reference, one C function per operation above. Portable C99, built with `-ffp-contract=off`, explicit `fmaf` / `fma` where the contract fuses, no libm approximations. It gives the same bytes with gcc on x86-64 and on arm64, at `-O0` and `-O2` (checked); outside the domain (NaN from invalid operations) it would carry the host's default NaN, so the generator writes the contract's `0xFFC00000` there.
- `ref/exact_gen.c`: writes the golden records from fixed seeds into `build/exact/golden/` (22 groups, 1,683 records, about 26 MB): `quant`, `dequant`, `rmsnorm`, `rope` (frequencies, sin/cos, apply), `softmax`, `elem` (SwiGLU, residual add, dot, saxpy), `argmax_sample`, `transc` (exp, sin/cos, log, exp64), `mv_q8_0`, `mv_q8_0f32`, `mv_q4_0`, `mv_q4_k`, `mv_q6_k` (one token: K from 32 to 4,096 with every tail length, 1 to 33 rows, row ranges that start and end inside interleave groups), `mm_*` (batches of 1 to 33 tokens, row ranges), `mm_q8_0_q4model` (Q8_0 chunks in a model with Q4 matrices), `deltanet` (Qwen3.5: the conv step, the head step on a whole 128 x 128 state, the decay and write strength, the q / k l2norm, the attention's sigmoid gate), and three edge groups. Inputs include large and tiny magnitudes, subnormal blocks, ties of the code rounding, cancelling pairs, extreme codes (127, -127, -128, 0 / 15 nibbles, Q6_K scales -128 and 127) and extreme fp16 scales (65504, subnormal, zero, negative).
- `golden.sha256`: the goldens' bytes; `make exact-golden` regenerates them and checks.
- `exc_proto.h`: the record format every family's driver speaks (stdin: records; stdout: each record's output region).
- `drv/kx_x86.asm`, `drv/kx_a64.s`: the two CPU families' drivers. They call the engines' own entry points (quantize, then `matmul_q8_0_range` / `matmul_q8_0_batch_range` with the engine's dispatch), so the suite tests what the transformer runs (the `deltanet` group: `conv4_step_avx2`, `deltanet_head_avx2`, `sigmoid_mul_avx2`, and the decay / write strength and l2norm composed from `exp_f64`, `log_f64`, `dot_f32_avx2` and `scale_f32_avx2` as the transformers compose them). `EXC_SELECT` puts the driver on one kernel path: x86 `matmul_isa_init` modes and the start-up flags other CPUs get (AVX2; AVX-512 VNNI as on Intel; the same with threads sharing cores; as on AMD with q8z_rows and either Q4_K kernel; automatic, which takes AMX where the CPU has it); arm64 every Q8 kernel (`r1legacy`, `r1none`, `r2pf512`, `il16sdot`, `il8mmla`, `il4sdot`) with each Q4 kernel (`q4r1`, `q4il`) and its Q6_K kernel (`q6v_range`, or `q6i_range` on the 4-row copy), each on the copy the loader makes, plus the `A64_EXACT=1` build, the ARMv8.0 build (`A64_PORTABLE=1`, assembled for ARMv8.0; its one-token groups, since it reads prompts one token at a time) and the kernel-test way of repacking per call.
- `run_exact.py`: runs a driver on every group and requires byte equality record by record; reports the first differing value.
- `plant.py` (`make test-exact-plant`): breaks the contract on purpose in throwaway copies (reassociated block sums, FMA split into multiply and add, another lane tree, flush-to-zero, an approximate reciprocal square root, `m / 127` for `m * fl(1/127)`) and requires the suite to fail on each.
- `cert_test.py` (`make test-exact-cert`): the certification check below.
- `builds_test.py` (`make test-exact-builds`): the builds end to end, where a build can differ although its kernels pass (which rows a mode reads, how it is set up before the model is laid out). On generated GGUF files (Q8_0 only, every matrix Q6_K, the types of a Q4_K_M and of a Q5_K_M file, a Q6_K head) every build with an exact mode on the host (arm64: default, `A64_EXACT=1`, `A64_PORTABLE=1`; x86-64: the build and its AVX2 kernels) must give the same logits of every prompt position, the same text, and the same log-probabilities at each of 12 generated tokens, at 1 and 3 threads, with no mode flag, `--exact`, `--exact-q6` and `--exact --no-batch`; and for files with Q6_K tensors not the bytes of exact arithmetic on the widened Q8_0 rows. `make test-baremetal-gguf-a64` boots the arm64 images on such files; `make test-baremetal-gguf-x86` the x86 image.

- `steps_test.py` (`make test-exact-steps`): which Q6_K rows a loader has generating read, for every loader path and each role a tensor has in it. On small random files with Q6_K in one role, the log-probabilities of every generated token (`gen_steps.py`, through the engine's worker) must differ from those of the file with that matrix widened exactly where the table at the top says so, and be the same for every binary given. A prompt's logits and greedy text do not show this.

Targets: `make test-exact-ref` (goldens as recorded), `make test-exact-contract` (this host's family), `make test-exact-plant`, `make test-exact-cert`, `make test-exact-builds`, `make test-exact-steps`. CI: `.github/workflows/exact-contract.yml` (x86-64 and arm64 runners).

A GPU family plugs in the same way: a driver that reads the records of the groups it implements (`QUANT`, `MATVEC` for Q8_0 / Q4_K, `RMSNORM`, and so on) and writes the output regions, run by `run_exact.py --driver gpu=<cmd> --groups 'quant,mv_q8_0,mv_q4_k,rmsnorm'`; or a harness that reads `build/exact/golden/<group>.bin` / `.exp` directly. The goldens are generated, so the GPU box runs `make exact-golden` (a C compiler and python3) and checks `golden.sha256`.

## Reference answers

The golden suite checks operations. The reference answers check whole requests: `tests/exact/answers/` holds, for each model family, a small public model file (repository, revision, size, SHA-256; never the file), a few fixed requests, and what exact mode answers to them. For a chat these are the output's token ids, the SHA-256 of their log-probabilities (binary64, as the server gives them), the prompt's token count and fingerprint, the finish reason, the text and its SHA-256. The log-probabilities matter: other arithmetic changes them long before it changes a token. For embeddings it is the SHA-256 of each vector's 32-bit floats, for reranking the scores. Every file carries the version of the arithmetic.

The requests: a short prompt, a conversation (an old answer in the prompt), code (tabs and newlines), a sampled answer with a seed, and a prompt of about 1,700 tokens, which crosses the attention's 512-position chunks three times. `requests.json` has them.

```bash
make exact-answers URL=http://localhost:8080
```

asks a running server in exact mode the requests of the model it runs, compares, and prints pass or fail for the family (exit status 1: an answer differs). The server names its arithmetic version and its model file. Answers of another version are not compared (exit status 2). A GPU engine gives neither receipts nor log-probabilities, so there the text, the counts and the finish reason are compared, and you name the model: `ANSWERS_OPTS="--model qwen3-4b-q4_k_m"`. A no-OS GPU image does not name its version either: add `--arithmetic tie-exact/0.1`, which is then your word. To run every model found in a directory, one server after the other:

```bash
tests/exact/answers.py run --server build/server/server --engine build/asm-llm --engine35 build/asm-llm-qwen35 --models DIR
```

(`--engine35`: x86-64 only.) `answers.py --help` has the rest.

An answer that one kind of engine gave is a **candidate**: it can hold that engine's mistake. It becomes a reference when a second kind gives it too. `--add KIND --where TEXT` notes what an engine agrees with and what it does not. The kinds are `arm64`, `x86-64`, `nvidia`, `amd` and `metal`; two machines of one kind count once. The states: **covered** (two kinds, token ids recorded), **text only** (two kinds gave the same text and counts, but nobody recorded the ids), **candidate**, **missing**, and **disputed** (two kinds gave different answers, so one of them breaks the contract).

`make test-exact-answers` needs no model and is part of `make test-exact-ref`. It fails when

- `server/exact.version` changed and the answers were not recorded again,
- an answer changed and the version did not (`tests/exact/answers/versions` holds the hash of every answer at each version; with `ANSWERS_BASE=REVISION`, as CI runs it, an answer that two kinds gave may not change even if its line there changes with it),
- the version is a whole number and a family is not covered,
- the table below is not up to date.

After a new version: `answers.py record` with one engine, `answers.py run --add` with another.

"Yes" under a GPU: its engine has exact mode for the family. What the images and containers serve is in [MODELS.md](MODELS.md#which-models-run-where). `answers.py list` prints this table.

| family | CPU | NVIDIA | AMD | Apple GPU | references | model: engines that gave answers; or what to record |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3 | yes | yes | yes (V710) | yes | covered | qwen3-0.6b-q4_k_m: arm64, x86-64; qwen3-0.6b-q8_0: arm64, x86-64; qwen3-4b-q4_k_m: nvidia, x86-64 |
| Qwen3.5 | yes | yes | no | yes | covered | qwen3.5-0.8b-q4_k_m: arm64, x86-64; qwen3.5-4b-q4_k_m: nvidia, x86-64 |
| Qwen3-Embedding | yes | yes | no | no | covered | qwen3-embedding-0.6b-q8_0: arm64, nvidia, x86-64 |
| Qwen3-Reranker | yes | yes | no | no | covered | qwen3-reranker-0.6b-q8_0: arm64, nvidia, x86-64 |
| Llama 3.x | yes | heads of 128 only (3B, 8B; not 1B) | no | no | covered | llama-3.2-1b-instruct-q8_0: arm64, x86-64; llama-3.2-3b-instruct-q4_k_m: nvidia, x86-64 |
| Qwen2.5 | yes | heads of 128 only (3B, 7B; not 0.5B) | no | no | covered | qwen2.5-0.5b-instruct-q8_0: arm64, x86-64; qwen2.5-3b-instruct-q4_k_m: nvidia, x86-64 |
| Mistral v0.3 | yes | yes | no | no | candidate | mistral-7b-instruct-v0.3-q4_k_m: nvidia |
| Phi-4-mini | yes | yes | no | no | missing | bartowski/microsoft_Phi-4-mini-instruct-GGUF Q4_K_M, 2.5 GB, on a 16 GB machine of each CPU type (GitHub's runners have that); Unsloth's file has a merge outside its vocabulary and is refused |
| Granite 3.x | yes | heads of 128 only (8B; not 2B) | no | no | candidate | granite-3.1-2b-instruct-q4_k_m: x86-64 |
| Granite 4.1, 4.2 | yes | heads of 128 only (4.1 8B) | no | no | text only | granite-4.1-8b-q4_k_m: nvidia, x86-64 |
| Granite 4.0-H | yes | no | no | no | covered | granite-4.0-h-350m-q4_k_m: arm64, x86-64; granite-4.0-h-350m-q8_0: arm64, x86-64; granite-4.0-h-micro-q4_k_m: arm64, x86-64; granite-4.0-h-micro-q8_0: arm64, x86-64 |
| SmolLM2 | yes | no | no | no | covered | smollm2-135m-instruct-q8_0: arm64, x86-64 |
| Gemma 4 E2B, E4B, 12B, 31B | yes | no | no | no | missing | ggml-org/gemma-4-E2B-it-GGUF Q8_0, 5.0 GB, and a 12B file (no per-layer embeddings, another path), on a 16 GB machine of each CPU type (GitHub's runners have that) |
| Nemotron 3 Nano 4B | yes | no | no | no | covered | nemotron-3-nano-4b-q4_k_m: arm64, x86-64 |
| Kev decision models | yes | no | no | no | missing | kev-0.8b-q8_0, made by scripts/tie build --row kev-0.8b-q8_0, on a 16 GB machine of each CPU type (GitHub's runners have that); needs requests for /v1/decide and /v1/systemone |
| Qwen3-30B-A3B | yes | refuses to start | no | no | missing | Qwen/Qwen3-30B-A3B-GGUF Q4_K_M, 18.6 GB, on a 32 GB machine of each CPU type |
| Qwen3.5 and Qwen3.6 MoE | yes | refuses to start | no | yes | missing | unsloth/Qwen3.6-35B-A3B-GGUF UD-Q4_K_M, 22.1 GB, on a 64 GB machine of each CPU type |
| Qwen3-Next | yes | no | no | no | missing | unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF Q4_K_M, on a 128 GB machine of each CPU type |
| Qwen4 | yes | refuses to start | no | yes | missing | unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M, 35.2 GB in two files, on a 64 GB machine of each CPU type |
| gpt-oss | yes | no | no | no | missing | ggml-org/gpt-oss-20b-GGUF MXFP4, 12.1 GB, on a 32 GB machine of each CPU type; its requests need a fixed prompt_date |
| Gemma 4 26B-A4B | yes | no | no | no | missing | ggml-org/gemma-4-26B-A4B-it-GGUF Q8_0, on a 64 GB machine of each CPU type |
| Nemotron 3 Nano 30B-A3B | yes | no | no | no | missing | unsloth/Nemotron-3-Nano-30B-A3B-GGUF Q4_K_M, 24.6 GB, on a 64 GB machine of each CPU type |

What the table does not say:

- **NVIDIA.** The dense rows other than Qwen3.5's take attention heads of 128 values, so the smallest model of some families does not start in exact mode there, and those families have a second, larger file. The mixtures of experts and Qwen4 have no exact rows in use (Qwen3-30B-A3B's are under test): the engine refuses to start in exact mode, "no kernel for an op". Blackwell refuses exact mode for every model ([GPU-OPS.md](GPU-OPS.md#the-sm120-build-blackwell)).
- **Equal logits.** The smaller token id wins (`argmax` above). On NVIDIA, exact mode's argmax can take the larger of two that are a multiple of 65,536 apart. No request here is known to have such a tie, so they do not test it.
- **Real files compared in other ways.** For larger models [VERIFICATION.md](VERIFICATION.md) has hashes of logits and text that ARM64 and x86-64 machines gave alike. They are evidence that the arithmetic agrees, but not in this form.

## Certification

Each kernel in a family's dispatch tables carries an exact-certified flag (`XC_CERT`, bit 0 of the descriptor's flags): set only once the golden suite passes on that kernel on the family's CPUs.

- arm64 (`aarch64/q8sel.inc`): `q8_kdesc`, `q4_kdesc` and `q6_kdesc` entries have a flags word. With exact output asked for (`q8_exact`: `--exact`, the default; set by `main.s`), `q8_rt_init` selects certified kernels only: a kernel the user forced (`--kernel`, `--q4-kernel`; a Q4 family counts with its Q6_K kernel) that is not certified is refused (exit 1, "not certified for exact mode"); an uncertified kernel from the CPU table is replaced by the default kernel, and the cpu line says `(exact mode: certified kernels)`.
- x86-64 (`shared/matmul.asm` `x86_kdesc`): the kernel paths `matmul_isa_init` selects (AVX2 rows, the AVX-512 VNNI kernels, the VNNI one-token Q8_0 rows, AMX) with their flags. With exact output asked for (`main.asm`: `--exact` or `--exact-q6`), uncertified paths are left off (their rows fall back to AVX2); `--kernel vnni` with an uncertified VNNI path is refused, as is any run if the AVX2 rows are not certified.
- The kernel-test hooks (`q8_kernel_test`, `EXC_SELECT`) bypass the check, so a new kernel can be tested before it is certified. `XC_<NAME>=0` at assembly time clears a flag (`cert_test.py`).

## Gaps and ambiguities found

1. **Activation blocks with a tiny maximum.** When `0 < m < 127 / FLT_MAX` (about `3.7e-37`), `127 / m` is infinite: every value becomes `±inf` or NaN, `cvt` gives `INT32_MIN`, and every code is clamped to -127, positive values included. Both CPU engines do this identically (group `edge_quant_tiny` passes), but it is an artefact of x86's conversion rule: a GPU `cvt.rni.s32.f32` saturates `+inf` to `INT32_MAX` and would differ. Real activations never get there; a later definition could fix it (for example, codes 0 when `inv` is infinite), which would change no recorded hash.
2. **NaN encoding.** Results of invalid operations (overflow followed by `inf - inf` or `inf * 0`) are outside the domain; today both engines produce `0xFFC00000` in the groups tested (`edge_overflow` passes), which the contract adopts, but not every kernel was written with that in mind.
3. **Weight byte -128 in Q8_0** is exact on every kernel tested (`edge_q8_m128` passes), although DESIGN.md still says the fast arm64 variants need `[-127, 127]`.
4. **argmax and sampling with NaN** follow x86's 8-lane order; the contract states it, but a simpler rule (NaN never wins) would be easier for other families. Top-k sampling exists only in the x86 routine and is off; it is not part of the contract.
5. **Stale documentation.** aarch64/DESIGN.md "Exact arithmetic (x86 order)" for Q4 still describes the definition before December 2026 (eight float steps per block); VERIFICATION.md and this file describe the current one.
6. **Not yet in the golden suite** (the engines' x86-against-arm64 end-to-end tests cover them, the reference does not): the attention composition (paired heads, chunk merge) and the `--kv q8` score order; Qwen3.5's attention layers (partial RoPE, the q / k norms and the gate as composed there), Mamba-2 / SSM, MoE routing, Gemma 4, gpt-oss (sinks) and Nemotron layers; YaRN and other RoPE scalings; MXFP4 and Q5_0 rows; the load-time conversions as the asm loaders do them (the Python converter is compared with the gguf package, not with the loaders); `--kv f16` rounding as written by the engines.
7. **Bare-metal engines** run the same kernels but select them in their own start-up code; the certification check covers the Linux engines.
