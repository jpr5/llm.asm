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
| Muse Glimmer | ffn_down, the LM head | the rest |
| Gemma 4 | v beside Q4_K q and k in sliding-window layers with their own KV rows, ffn_down, the embedding as the LM head (a file with an `output.weight` is refused) | the rest |
| Qwen3.5, the Qwen mixtures of experts, Qwen4, gpt-oss, Inkling 2, DeepSeek V4.1 | none | all |

Every token of a prompt reads the prompt's rows, the last one too, whether the prompt is read in chunks or a token at a time (`--no-batch`). So does every token of a request that generates nothing (`/v1/decide`, `/v1/embeddings`, `/v1/rerank`, `/v1/systemone`; the engine's SCORE and POINT): the shared beginning, each question and each option. Only a token that was generated and is fed back reads the other rows.

Qwen3.5's small ssm_alpha and ssm_beta run as floats of the file's values, in prompts too. `make test-exact-steps` holds both engines to this table ("Golden suite").

**Releases 0.8.0 to 0.8.3 break this definition on ARM64 for Mamba-2 hybrids:** they read the widened rows of the attention matrices, so for a Granite 4.0-H or Nemotron 3 file with Q6_K attention tensors (Granite 4.0-H Q4_K_M: attn_v of some layers) the generated tokens' logits are not x86-64's. x86-64 has it right in those releases.

**Releases up to 0.8.4 give wrong `/v1/decide` scores for models that keep a state beside the KV cache**, for every question after the first and for every option after one of several tokens: the state was not put back to where they start, so they continued from the text before. Granite 4.0-H and Nemotron 3 on x86-64 (from 0.7.0), Qwen4 on x86-64 and ARM64 (from 0.8.0), Qwen3.5 and Qwen4 on Metal (from 0.8.0). On ARM64, drafts for a Qwen4 model (`--draft`) had the same fault after a wrong one: its text could differ from the text without drafts. The `ask-*` cases of the golden suite hold the engines to it.

**Releases up to 0.8.6 break this definition on NVIDIA and AMD GPUs for two kinds of Qwen3-shaped files.** With YaRN scaling (Qwen3's 128K files) they left the scaling out, in fast mode too. And where a layer's q, k and v, or its gate and up, are of types this table does not pair (a Q8_0 v beside Q4_K q and k), they read the file's rows and not the Q8_0 ones. The usual Q4_K_M, Q6_K and Q8_0 files have no such layers.

Outside exact mode's definition: the x86 `AVX1=1` and `SSE2=1` builds have no fused multiply-add and `FAST_Q8=0` keeps activations in 32-bit floats: none of them gives exact mode's bytes for any file (Qwen3-0.6B Q8_0: `54aa60f3` for `AVX1=1` and `d6fe4c60` for `FAST_Q8=0` against `41844d28`), and none reads Q4_K files. The arm64 one-mode fast build (`A64_EXACT=0`) has no exact mode.

## Version

The contract has a version, one for every build. A [replay receipt](RECEIPTS.md) names it as `tie-exact/VERSION`, now `tie-exact/0.2`.

- **Now, before the final release: `0.N`.** `N` is a whole number that counts the changes, not a decimal: 0.9 is followed by 0.10. Any release can bring the next one, and an answer replays only on a release with the same `0.N`.
- **From the final release on: `1`, then `2`, `3`,** without a dot. From 1 on, a version is kept.

From 1 on, each version also gets security fixes for a time after the next one is out, and its last release's cloud images stay for that time ([DISTRIBUTION.md](DISTRIBUTION.md#exact-versions-with-support)).

| Version | First release | What changed |
|---|---|---|
| 0.1 | 0.8.0 | the first numbered version: the arithmetic in this file. Releases 0.8.0 to 0.8.3 have it too, but for ARM64 on Mamba-2 hybrids (above); they were made before the number and give no receipts |
| 0.2 | the one after 0.8.6 | one rule for values that are too small to matter (["Too small"](#too-small)); an answer ends with an error where the model's output is not finite; every token of a request that generates nothing reads the prompt's rows (in 0.1 some read the other ones, which mattered for files with Q6_K tensors); no exception for the Apple GPU: every step gives the bytes below, subnormals included |

A change that can change exact mode's output bytes, in the arithmetic or in which rows a file's matrices are read from, takes the next number, unless it only [corrects an error](#corrections-to-01):

1. `server/exact.version`, the one place the number is kept: the server embeds it and the bare-metal images are built with it.
2. The changed goldens written (`golden_sum.py --write`, `models_test.py`), and a new last line in `tests/exact/versions`: the number and the sha256 of `tests/exact/golden.sha256`.
3. A row in the table above.
4. The [reference answers](#reference-answers), recorded again.
5. From 2 on: the line of the version before in `scripts/dist/exact-support.tsv` ([DISTRIBUTION.md](DISTRIBUTION.md#exact-versions-with-support)).

Records of what the golden suite did not cover before change no arithmetic and take no number: they are new lines at the end of `golden.sha256`, and `tests/exact/versions` gets a further line of the version it has. The check then wants every earlier line of that version to be the hash of a beginning of the list, so a record that changes as others are added is refused.

What a release had stays as it was: `tests/exact/released` has a line for each release since 0.8.4, and every line that `golden.sha256` and `versions` had then has to be there unchanged, in its order and in front of all later ones. When a release is made, `golden_sum.py --released vX.Y.Z` adds its line. Lines that no release had can still be put right: a record that was taken back before a release leaves with its line in `versions`.

### Corrections to 0.1

An error in an engine, where the old answer was wrong and not just another one, is corrected under the version it is in. The goldens and reference answers from before stay as they are, and the records that show the correction are added. What a release corrected is listed here. A receipt from before it that hit the error does not replay on a later release: the output tokens differ, and `scripts/tie replay` says that this can be the reason. Such a receipt is no less genuine: it replays on the release that made it. Every other receipt gives the same tokens as before.

| Release | What was wrong | Which receipts from before give other tokens now |
|---|---|---|
| 0.8.6 | A sampled answer could contain a token of probability 0: one that a grammar refuses, or one so unlikely that its probability is 0 in binary32 | Sampled answers with `top_p` 1 in which one of exactly two draws happened: `u` was 0 and token 0 had probability 0, or `u` was above the sum of all probabilities and the last token had probability 0. No other draw changed, and with a smaller `top_p` none did |
| 0.8.6 | A temperature so small that the largest logit divided by it is not finite (under about 1e-37) gave the vocabulary's last token | Answers asked for at such a temperature. They are temperature 0's answers now |
| 0.8.6 | `exp` in binary64 below about -709.4 or above 709.7 gave an infinity or a number of any size, of either sign, in place of 0 or `+inf` | Answers in which a decay, a write strength or a gate of a Qwen3.5 or Qwen4 file, or an expert's weight, got that small or that large. We have not seen a model that does |
| 0.8.6 | On ARM64, `/v1/decide` with several slots (the server's default is 4) gave wrong probabilities for all-Q8_0 files of the Mamba-2 hybrids | None: `/v1/decide` gives no receipts. Answers from it with `TIE_SLOTS=1`, and on x86-64, were right |

Version 1 needs every family below covered by reference answers; `answers.py check` refuses it before.

`make exact-golden` refuses goldens that are not those of the current version, a number that skips or goes back, and anything that is neither `0.N` nor a whole number from 1; the server's tests compare the goldens too. Two things no check catches: an old line of `tests/exact/versions` edited in place, and a change to what the golden suite does not cover yet ("Gaps"), which needs a new number all the same.

## Notation

- `fl(e)`: `e` computed in IEEE-754 binary32 and rounded to nearest, ties to even. Every `+ - * /` and `sqrt` below on floats is one such rounding. `float(n)` converts an integer (exact below 2^24, rounded to nearest even above). `(float) d` converts a binary64 to binary32, rounded to nearest even.
- `fma(a, b, c)`: `a * b + c` with one rounding. Only the steps written as `fma` are fused; every other product is rounded before it is added.
- fp16 values (scales, `--kv f16`) widen to binary32 exactly, subnormals included.
- No flush-to-zero, no denormals-are-zero: subnormal inputs and results are kept (x86 MXCSR and arm64 FPCR at their defaults). ["Too small"](#too-small) keeps them out of every hot path all the same.
- `cut(v)`: +0 where `v < 2^-64`, else `v` (a NaN stays). What it is for: ["Too small"](#too-small).
- Division and square root are correctly rounded (no reciprocal or reciprocal-square-root estimates).
- `max(a, b)` is `a > b ? a : b` (x86 `maxps`: the second operand on equality or NaN); `min(a, b)` is `a < b ? a : b`.
- `cvt(v)`: binary32 to int32 rounded to nearest even; a NaN or out-of-range value gives `INT32_MIN` (x86 `cvtps2dq`; arm64 mirrors it). `rint(v)`: round to an integral value, nearest even.
- A NaN produced by an invalid operation is `0xFFC00000` (x86's default NaN; the arm64 kernels map their default NaN to it where it can arise). The contract's domain is finite inputs and finite results except where an operation below says otherwise; the suite's `edge_*` groups show what happens outside it.
- Lane trees are given as explicit parenthesizations. "Lane `l`" means element positions congruent to `l`; a 4-lane machine implements an 8-lane tree with two registers.

## Too small

One number, `2^-64`: what is strictly below it counts as zero in two places, on every engine.

- **A block of 32 activations** whose largest magnitude is below it is quantized to zero codes and a zero scale ("Activations", next).
- **What an exponential, a sigmoid or a softplus gives**, once it is rounded to binary32 and before anything uses it: `cut` of it. That is every `exp` of "exp (`fast_expf`)" below, so attention, SwiGLU, GELU and sampling's softmax, and every `(float)` of an `exp`, of `1 / (exp(..) + 1)` or of `log(exp(..) + 1)` in this file: DeltaNet's decay and write strength, Mamba-2's `d` and `dA`, the weights of chosen experts, the gate of a shared expert, Nemotron's expert probabilities, Qwen4's `sig`. The numbers a server computes in binary64 ("What the server computes") are never rounded to binary32 first, so the rule does not touch them.

Why: a value that small can no longer change an answer, but multiplied on it soon becomes subnormal (below `2^-126`), which some GPUs take for zero and CPUs compute slowly. With a weight scale in fp16 (at least `2^-24`) or MXFP4's, a block at or above `2^-64` never gives a product a subnormal term or partial sum. Before 0.2 a block too small to scale came out as 32 codes of -127, an accident of x86's conversion of infinities.

## Activations: quantization to 8 bits

Every matrix-vector product first quantizes its input vector `x` (length `K`, a multiple of 32) in blocks of 32 (`quantize_x_q8_0`, `QXQ`):

1. `m` = the largest `|x_i|` of the block, by this tree over the 32 absolute values `a_0 .. a_31` (it matters only for NaN and for the sign of a zero): `t_l = max(max(a_l, a_{8+l}), max(a_{16+l}, a_{24+l}))` for `l = 0..7`; `u_l = max(t_l, t_{l+4})` for `l = 0..3`; `m = max(max(u_0, u_2), max(u_1, u_3))`.
2. `xs = fl(m * c)` with `c = fl(1/127)` = `0x3C010204` (a multiplication, not `m / 127`).
3. If `m < 2^-64`: every `q_i`, `xs` and `xsum` are 0 (["Too small"](#too-small)). Else `inv = fl(127 / m)`; 0 for `m` NaN, whose `xs` stays NaN.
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

This is Q8_0's order with `ws_b = d` of the super-block. Prompts read the Q8_0 rows the loader also keeps; the LM head and a tied embedding are Q6_K rows only (in the families that read the file's rows at all: the table at the top).

### Load-time conversions

Exact mode reads several GGUF types as Q8_0 rows made at load; the conversion is part of the contract. Integer route (Q6_K, Q3_K): per 32 weights with `m` the largest integer `|v|`, `q8 = sign(v) * floor((2 |v| 127 + m) / (2m))` and the block scale `fp16(fl(fl(d * m) / 127))`. Float route (F32, F16, BF16, Q5_K, Q4_1, Q5_1, Q2_K, the IQ types, NVFP4 outside Inkling 2's experts, converted Q4_K): each weight dequantized as llama.cpp does (one rounding per product and per subtraction), then `scale = fp16(fl(max |w| / 127))`, `q8 = rint(fl(w * fl(1 / scale)))` clamped to `-127..127`, zeros for a scale that rounds to zero. `scripts/gguf_to_asmbin.py` is the reference ([MODELS.md](MODELS.md)). Q5_0 and MXFP4 rows run as they are, without a conversion, and so do a GGUF file's Q4_0 rows: the Q8_0 row with the codes `c - 8` and the block's own scale gives the bytes of the Q4_0 row above. MXFP4 outside gpt-oss's experts, Q2_0 and Q1_0 become Q8_0 rows without rounding: the codes' values (-12 to 12; -1 to 2; -1 or 1) and the block's scale, for MXFP4 `2^(e - 128)` as an fp16, zeros below 2^-24.

Some matrices are one to the engine and have one row format for prompts: `ffn_gate` with `ffn_up`, and, except in the Qwen3.5 layouts (each its own type there), `attn_q`, `attn_k` and `attn_v` of a layer. Where all of such a group are Q4_K they run as Q4_K; otherwise each becomes Q8_0 rows, a Q4_K one among them by the float route. (While generating, the table at the top applies: a Q4_K `q` and `k` beside a Q6_K `v` are then read as Q4_K.) Gemma 4's experts are two matrices, `ffn_gate_up_exps` and `ffn_down_exps`, each in its own type: one in Q4_K runs as Q4_K. Nemotron 3's, `ffn_up_exps` and `ffn_down_exps`, become Q8_0 rows where they are in Q4_K, by the float route.

An embedding in Q4_K beside an LM head of its own is only looked up. It becomes Q8_0 rows by the float route in every family but Muse Glimmer, and a token's row is read from those, not from the file's codes. Q4_K_M files with an `output.weight` are such files (Granite 4.2 3B's, whose recorded answers under 0.2 were given with these rows). Muse Glimmer's embedding and a tied one of Gemma 4 stay Q4_K ("Embeddings"). In the other families that keep Q4_K rows the CPU engines refuse a tied embedding in Q4_K.

gpt-oss's embedding and LM head are Q8_0 rows whatever the file has, also in Q6_K and Q4_K, tied or not.

An LM head of its own in Q4_K (`output.weight`) becomes Q8_0 rows by the float route in Qwen3.5, the Qwen mixtures of experts and Qwen4, for prompts and while generating. The CPU engines refuse a dense file of another family with such a head, Muse Glimmer's excepted.  A Mac's GPU makes those rows too.  On NVIDIA there is no kernel that makes them for these families, so exact mode refuses the file there (`make test-exact-gpu-prompts-heads`); up to v0.8.7 it read the head as Q4_K and gave other bytes.

### MXFP4 (gpt-oss's experts)

Row: `K/2` bytes of codes, then `K/32` scale bytes `e`. Byte `j` of a block of 32 holds weight `j` in its low nibble and weight `16 + j` in its high one. The code's three low bits stand for `V = 0, 1, 2, 3, 4, 6, 8, 12`, the high bit for the sign, and the block's scale is `ws = 2^(e - 128)` (half the format's `2^(e - 127)`, since `V` is twice its values; subnormal for `e < 2`). With the integers `V` as codes and `ws` as the scales the steps are Q8_0's.

### NVFP4 rows

Inkling 2's experts. Row: `K/2` bytes of codes, then `K/16` scale bytes, `K` a multiple of 64. Group `s` is 16 weights: byte `8s + j` of the codes holds weight `16s + j` in its low nibble and weight `16s + 8 + j` in its high one. A code stands for `V` as in MXFP4, twice its value. The scale byte is an exponent `e` (4 bits) and `m` (3 bits) under a sign bit that counts as 0; a byte `0x7F` (no number) counts as 0: `d = 2^(e - 11) (8 + m)` for `e > 0`, `m 2^-10` for `e = 0`, half the format's value since `V` is twice its. The activations are quantized as for Q8_0 (blocks of 32, scales `xs`). Per row:

    T_s = sum of V_j * xq_j over the group's 16                exact integers
    F_l = fma(float(T_s), fl(d_s * xs_{floor(s / 2)}), F_l)    l = s mod 8, s ascending, from +0
    G_l = fl(F_l + F_{l+4})                                    l = 0..3
    y   = fl(fl(G_0 + G_1) + fl(G_2 + G_3))

`exact_ref.c`: `dot_nvfp4`; x86 `shared/matmul_nv.inc`, arm64 `aarch64/nv.inc`. Prompts and generating read the same rows.

## Elementwise operations and reductions

### exp (`fast_expf`)

The contract's own exp, used by softmax, SwiGLU and the attention merge (never a libm or GPU approximation):

    keep = (x >= lo)                                       lo = -44.3614158630371 (0xC2317217), false for NaN
    x = min(max(x, lo), hi)                                hi = 88.3762626647949
    k = rint(fl(x * log2e))                                log2e = 1.4426950408889634
    r = fma(-k, ln2_hi, x);  r = fma(-k, ln2_lo, r)        ln2_hi = 0.693359375, ln2_lo = -0.000212194440
    p = c6;  p = fma(p, r, c5); fma(p, r, c4); fma(p, r, c3); fma(p, r, c2); fma(p, r, 1); fma(p, r, 1)
    y = fl(p * 2^k)                                        2^k: exponent field k + 127
    exp(x) = keep ? y : +0

`c2 = 0.5`, `c3 = 0.1666666716337204`, `c4 = 0.0416666679084301`, `c5 = 0.008333333767950535`, `c6 = 0.0013888889225199819`, all binary32 (the decimal literals rounded to nearest). `lo` is the first binary32 value whose result is at least `2^-64`, so `exp` never gives a smaller one but +0.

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

`log(x)`: `x = m * 2^e` with `m` in `[1, 2)` from the bits; if not `m < sqrt(2)`: `m = m * 0.5`, `e = e + 1`; `u = (m - 1) / (m + 1)`, `u2 = u * u`; `p = 1/13`, then `p = fma(p, u2, c)` for `c = 1/11, 1/9, 1/7, 1/5, 1/3, 1`; `p = p * u`; `p = p + p`; result `fma(double(e), ln2, p)`. `exp(x)`: `k = rint(x * log2e)`; `r = fma(-k, ln2, x)`; `r = fma(-k, 0, r)`; `p = 1/10!`, then `p = fma(p, r, c)` for `c = 1/9!, ..., 1/3!, 1/2, 1, 1`; result `p * 2^k`, rounded once where it is subnormal, `+inf` for `x > 709.782712893384` and 0 for `x < -745.1332191019411`. All binary64; constants as in `shared/math.asm`.

Per position: `angle = fl64(double(pos) * inv_freq_i)`; `sin, cos` by `fast_sincos_f64`: `q = rint(angle * 2/pi)`, `r = fma(-q, pio2_hi, angle)`, `r = fma(-q, pio2_lo, r)`, `r2 = r * r`, `sin_r = r * Horner(r2)` and `cos_r = Horner(r2)` (degree 11 / 10, by fma), quadrant `q mod 4` selects and negates; then `cos_i = (float) cos`, `sin_i = (float) sin`.

Apply to each head (`h = head_dim / 2`): `x1' = fma(-x2, sin_i, fl(x1 * cos_i))`, `x2' = fma(x1, sin_i, fl(x2 * cos_i))` with `x1 = x_i`, `x2 = x_{i+h}`.

**Pairs (llama and granite files).** llama.cpp writes their `q` and `k` rows so that angle `i` turns the values `2i` and `2i + 1` of a head. They stay in that order, here and in the KV cache, and with `a = x_{2i}`, `b = x_{2i+1}`: `x_{2i}' = fl(fl(a * cos_i) - fl(b * sin_i))`, `x_{2i+1}' = fl(fl(a * sin_i) + fl(b * cos_i))`. Nothing is fused.

**Part of a head.** With `rope.dimension_count` `r` below the head's size the first `r` values are rotated (as halves of `r / 2`), with `inv_freq` of `r`; the rest stay.

**Frequency divisors.** A file's `rope_freqs.weight` (Llama 3.1 and later) or `rope_factors_short.weight` (Phi-4-mini) divides the table once, in binary64: `inv_freq_i = inv_freq_i / double(f_i)`.  Where the file also has `rope_factors_long.weight`, a text of more than `rope.scaling.original_context_length` tokens (4,096) has those divisors in place of the short ones, for every position from the first; the context that was asked for doesn't matter.  An answer that grows past so many tokens goes on as if all of the text before had been a prompt: it is read again with the long divisors, so what was written before stays as it is.  Texts that share a beginning in one request (rerank, `/v1/decide`) all have the divisors of the longest of them. Phi's `rope.scaling.attn_factor` multiplies the binary32 `cos_i` and `sin_i`.

**YaRN** (factor `s`, original context `L`, `beta` 32 and 1; `n = r / 2` pairs), once on the table, all in binary64. Let `f_k = inv_freq_k` for `k < n` and `inv_freq_{k-n} / double(theta)` for `n <= k < r`.

    low  = max(#{k : f_k >= 2 pi 32 / L} - 1, 0)          high = min(first k with f_k <= 2 pi / L (else r), r - 1)
    mix_i = 1 - min(max((i - low) / max(high - low, 0.001), 0), 1)
    inv_freq_i = ((1 - mix_i) / s + mix_i) * inv_freq_i
    factor on cos and sin = (float) (0.1 * ln(s) + 1)

`2 pi 32 / L` is `(2 pi * 32) / L`. `ln(s)`: `s = m * 2^e` with `m` in `[1, 2)`, `z = (m - 1) / (m + 1)`, the sum of `z^(2k+1) / (2k + 1)` for `k = 0 .. 23` in order (each power the one before times `z * z`), that sum added to itself, plus `e * ln2`.

### Softmax (`softmax_ml_avx2`; attention, sampling)

1. `M`: for `n < 64`, `M = x_0`, then `M = max(M, x_i)` for `i = 1 .. n-1`. For `n >= 64`: four 8-lane accumulators start at `x_0 .. x_31`; each further whole group of 32 updates them lane-wise (`a = max(a, x)`); then `v_l = max(max(a0_l, a1_l), max(a2_l, a3_l))`, `u_l = max(v_l, v_{l+4})`, `M = max(max(u0, u2), max(u1, u3))`; then the elements after the last whole group of 32 one at a time.
2. `e_i = exp(fl(x_i - M))`.
3. Sum: element `i` of every whole group of 8 goes into lane `i mod 8` in order (`s_l = fl(s_l + e_i)` from +0); `S = fl(fl(fl(s0 + s4) + fl(s1 + s5)) + fl(fl(s2 + s6) + fl(s3 + s7)))`; then the elements after the last whole group of 8: `S = fl(S + e_i)` in order.
4. `x_i = fl(e_i * fl(1 / S))` (a reciprocal, then a multiplication).

### SwiGLU (`silu_mul`) and residual adds

    e = exp(-|g|);  num = (sign bit of g) ? e : 1;  out = fl(fl(fl(num * g) / fl(e + 1)) * up)

Residual add (`vec_add`): `x_i = fl(x_i + y_i)`.

### Steering

Only with a steering file ([STEERING.md](STEERING.md)), and only in a layer that it names. `n`, the model's width, is a multiple of 32. The layer has `k` directions, each with a vector to read `r`, a vector to write `w` (the same one without probes), a strength `a` and a bias `b` (0 without biases; a clamp's threshold is in it: bias plus threshold, added in binary64 and rounded once to 32 bits). `h` is the token's residual stream at the end of the layer (for Gemma 4 after the per-layer embedding and `layer_output_scale`), or the FFN's or the mixer's output just before its residual add (for Gemma 4 and Muse Glimmer after the block's post-norm). For each direction `j` in order, all from `h` as it came:

1. 32 lanes from +0: `s_l = fl(s_l + fl(r_i * h_i))` with `l = i mod 32`, two roundings. `v_l = fl(fl(s_l + s_{l+8}) + fl(s_{l+16} + s_{l+24}))` for `l = 0..7`, `u_l = fl(v_l + v_{l+4})`, `t = fl(fl(u0 + u1) + fl(u2 + u3))`.
2. `t = fl(t - b)`; with a clamp, `t = t` if `t > 0`, else +0.
3. `c_j = fl(a * t)`. For a vector that is added: `c_j = -a`, and nothing is read.

Then for each direction in order: `h_i = fl(h_i - fl(c_j * w_i))`.

A model with four copies of its stream, `x0` to `x3` (Qwen4), after a layer: each copy is an `h` of its own, or the first alone is, or they are taken by their mean: `h_i = fl(fl(fl(x0_i + x1_i) + x2_i) + x3_i) * 0.25` in steps 1 to 3, and then each copy loses the same `c_j`: `x_i = fl(x_i - fl(c_j * w_i))`, the directions in order. DeepSeek V4.1 takes them by their mean at a fold, after a layer's second mix, and the attention's output of the same layer loses the same directions just before the first one, each read from that output itself.

`a` is the file's strength (or the one given) times the direction's scale times the layer's, multiplied in binary64 in that order and rounded once to 32 bits. A direction with `a = 0` is left out. The sums are per token, so chunks of a prompt and threads change nothing. This adds an operation and changes none: without a steering file every byte stays as it was, and the version is the same.

### Embeddings

A token's row of a Q8_0 embedding: `x_i = fl(float(w_i) * ws_b)`; Q4_0: `fl(float(c - 8) * d)`. Q4_K, where the embedding stays that: `fl(fl(fl(d * sc) * c) - fl(dmin * m))`. A Q6_K embedding is widened to its Q8_0 row by the integer route first.

### LM head, argmax, sampling

The LM head is a matrix-vector product above (Q8_0 rows, or a file's Q6_K rows). Greedy decoding takes `argmax`: the first index of the largest value for inputs without NaN; exactly: `n < 8` one at a time (strictly greater replaces); else 8 lanes over the whole groups of 8 (strictly greater replaces), the lanes merged in order 1..7 (greater replaces, equal keeps the smaller index, unordered never replaces), then the elements after the last whole group (strictly greater replaces).

Sampling (`sample_top_p`), on the logits after a bias and a grammar's `-inf`: `p_i = fl(logit_i * fl(1 / temp))`, softmax as above; where `fl(logit_t * fl(1 / temp))` is not finite for `t` the `argmax` (a temperature under about 1e-37), `p_t = 1` and every other `p_i = 0` instead; xorshift64* (`s ^= s >> 12; s ^= s << 25; s ^= s >> 27`, output `s * 0x2545F4914F6CDD1D`), `u = fl(float(top 24 bits) * 2^-24)`; if not `fl(1 - topp) > 1e-5`: of the `p_i > 0`, the first whose running sum `c = fl(c + p_i)` is `>= u`, else the last of them; otherwise `thr = fl(fl(max p * 1) * fl(1 - topp))` (max by `max` from `p_0`, in order), `target = fl(u * K)` with `K` the in-order sum of the `p_i >= thr`, and the first kept `i` whose running sum of kept values is `>= target`, else the last kept index. So a token whose probability is 0 is never picked, whatever `u` is, and a `u` equal to a running sum picks the token that made that sum. Top-k is not part of exact mode (the x86 routine has it, always off; the arm64 routine has none).

**Results that are not finite.** Before a token is picked, every logit the engine could pick from must be finite, and so must every value of a hidden vector that leaves the engine. These are the raw results: they are looked at before a logit bias, before the `-inf` that a grammar gives the ids it refuses, and before the temperature. With an infinity or a NaN among them, of whatever sign and on whatever id, or when all of them are the same number (two or more of them: that is what a pass leaves that lost its numbers on the way), the answer ends there: no token from those logits, no score, no vector, no receipt, but engine error 15, `the model's output is not finite`, the same on every engine (the server: status 500, `output_not_finite`; in a stream, that error after the tokens that came before). `argmax` and sampling therefore never see a NaN.

The same holds for a prompt's earlier rows, whose logits nobody asks for: each has to be finite where it enters the last layer that writes something of it for later tokens (keys and values, or a running state); where a layer's sum begins anew (Inkling 2), at every layer. What becomes of a row behind that point, no later token reads, and it isn't looked at. A row that isn't finite there ends the request with the same error, however the prompt was read, in chunks or one token at a time, and nothing of that request is kept for another one. The CPU engines need no look for it: the normalised row, its keys and its values are NaN then, and so is every row that reads them (`rows_test.py`, `make test-rows`).

A model file with a weight that is an infinity or a NaN doesn't start, on any engine: every number that is read of it is looked at once, as it is loaded, and the line at the start names the tensor. A second file (Qwen4's table) isn't read as a whole; a row of it with such a number ends the answer that needs the row, with the same error. So what the rule above meets are sound weights whose results are too large.

**Log-probabilities** (`logprobs`, `/v1/decide`): over the ids the engine can pick, `p` = the softmax above of the logits, `t` = the argmax of the logits; `ln p(t) = log(double(p_t))` (RoPE's `log`), and for any other id `ln p(i) = (double(z_i) - double(z_t)) + ln p(t)`.

## Attention

Per query head and position, with K and V rows of `head_dim` floats (`--kv f32`; `--kv f16`: each value stored as fp16 rounded to nearest even when written, widened exactly when read, then the same steps).

    scale = fl(1 / fl(sqrt(float(head_dim))))
    s_t = fl(dot(q, k_t) * scale)                          dot: the 32-lane tree of RMSNorm
    p = softmax(s over the positions of the chunk), keeping M_c and S_c
    o_c,i = fma(p_t, v_t,i, o_c,i) for t ascending, from +0

Positions `0 .. pos` are split into chunks of 512 starting at 0 (`ATT_CHUNK`). With one chunk the output is `o_0`. With several (`ga_merge`): `M = max` of the `M_c` in order of `c`; `w_c = fl(exp(fl(M_c - M)) * S_c)`; `L = sum of w_c` in order from +0; `a_c = fl(w_c / L)`; `out_i = fma(a_c, o_c,i, out_i)` for `c` ascending, from +0. Pairing two query heads in one pass, the paged cache and any thread or tile split do not change these steps.

**`--kv q8`.** A K or V row is stored per block of 32 values as `m = max |x|`, `d = fl(m / 127)`, the scale `ds = fp16(d)` and `c_i = rint(fl(x_i * fl(1 / d)))` as int8 (saturated), zeros where `ds` is 0. A score quantizes the query row the same way; for block `b`, `t_b = fl(float(I_b) * fl(dq_b * dk_b))` with `I_b` the exact integer dot product of the codes (the product of the scales is exact), and `s_t = fl(fl(fl(t0 + t1) + fl(t2 + t3)) * scale)`, blocks past the head's last counting as 0. V widens exactly (`c_i * ds`) and follows the steps above.

`exact_ref.c`: `ref_attend_cached`, `ref_attend_merge`, `ref_kvq_row`.

## Whole models

The order of the steps, per token; `N(x)` is RMSNorm with the block's weights and the file's epsilon, `W x` a matrix-vector product, `+` a residual add. `tests/exact/ref/model.py` is this section as code.

**Dense layer** (Qwen3, Llama, Qwen2, Mistral, Granite, SmolLM2, Phi-4-mini):

    h = N(x);  q, k, v = W_q h, W_k h, W_v h               Qwen2: then + the biases
    Qwen3: each head of q and of k through its RMSNorm (n = head_dim)
    RoPE on q and k at the token's position;  k and v into the cache
    head i of q attends to KV head floor(i * kv_heads / heads)
    x = x + W_o (the heads' outputs)
    h = N(x);  x = x + W_down (SwiGLU(W_gate h, W_up h))

and at the end `logits = W_head N(x)`. Phi-4-mini's `attn_qkv` and `ffn_up` hold the rows of `q, k, v` and of `gate, up`.

**Granite's scales** (`es` embedding, `rs` residual, `as` attention, `ls` logit): the file means `x = e * es`, `x += rs * f(x)`; it runs as `y = x / rs`. The embedding row is multiplied by `(float)(double(es) / double(rs))`, the residual adds are plain, every RMSNorm that reads the residual stream has the epsilon `(float)(double(eps) / (double(rs) * double(rs)))`, the scores' scale is `as`, and the logits are multiplied by `(float)(1 / double(ls))`.

**Gemma 4** (`d` its width; `model.py`: `Gemma`; x86 `shared/gemma.inc`, arm64 `aarch64/gemma.inc`):

    x = (the embedding row) * fl(sqrt(d))
    h = N(x);  q, k, v = W_q h, W_k h, W_v h               v = W_k h where the file has no W_v
    each head of q and of k through its RMSNorm; each head of v through RMSNorm with weights 1
    RoPE on q and k, with the layer kind's frequencies;  attention with scale = 1
    x = x + N(W_o (the heads' outputs))
    h = N(x);  x = x + N(W_down (gelu(W_gate h) * (W_up h)))
    x = x * (the layer's output scale)
    logits = softcap(W_head N(x))

- Every `N` has its own weights and the file's epsilon. A `v` taken from `W_k h` is `k` before its norm and RoPE.
- A sliding-window layer (window `W`) attends to the positions `max(pos + 1 - W, 0) .. pos`, a global one to all. Chunks end where they do without a window, at multiples of 512 counted from position 0, so the first may be short.
- A global layer's frequencies are divided by `rope_freqs.weight`; a sliding one's have a base and a head size of their own.
- The last `shared_kv_layers` layers have a `q` only and read the cache of the last earlier layer of their kind with one.
- `gelu(x) * up`: `t = fl(fl(fl(x * x) * k2) + k1)`, `u = fl(t * x)`, `e = exp(-|u|)`, `num = (sign bit of u) ? e : 1`, result `fl(fl(fl(num * x) / fl(e + 1)) * up)`; `k1 = 1.5957691216057308`, `k2 = 0.07135481627159595` in binary32.
- `softcap` with the file's `c`: `v = fl(z * fl(1 / c))`, `e = exp(-fl(|v| + |v|))`, `z = fl(fl(fl(1 - e) / fl(1 + e)) * c)` with the sign of `v`. A logit that is not finite becomes a NaN, not the cap, so that ["results that are not finite"](#lm-head-argmax-sampling) sees it.

*Per-layer inputs* (E2B, E4B; `n` values a layer). From the scaled embedding `x`, `p = W_pp x`, cut into one row a layer; `in_l = fl(rmsnorm(p_l) + fl(row_l * fl(fl(sqrt(n)) / fl(sqrt(2)))))` with `row` the token's row of `per_layer_token_embd`, the norm's weights each multiplied by `fl(1 / fl(sqrt(2)))` and its epsilon `fl(eps / fl(r * r))`, `r = fl(1 / fl(sqrt(d)))`. In each layer after the FFN's add: `x = x + N(W_pj (gelu(W_pg x) * in_l))`.

*Experts* (26B-A4B), beside the dense FFN `D = W_down (...)` above:

1. `r = rmsnorm(x)` with weights 1, `r_i = fl(fl(r_i * fl(1 / fl(sqrt(d)))) * rs_i)` (the router's scale row), `l_e = dot(router_e, r)`.
2. The `k` largest `l_e`, the lower id first among equals (-0 as +0, NaN as -inf). `u_j = cut((float) exp(double(l_j - l_0)))` for rank `j`, `w_j = fl(u_j / U)` with `U` their sum in rank order.
3. `y_e = W_down,e (gelu(W_gate,e h) * (W_up,e h))`, `h` = `x` through the experts' own norm; `E` = the sum over the chosen in RANK order of `fl(fl(y_e * ds_e) * w_e)`, the first taken as it is, each product rounded.
4. The FFN's output before its last norm is `fl(N(D) + N(E))`.

**Muse Glimmer** (`model.py`: `Muse`; the same two files as Gemma 4): Gemma 4's two kinds of layer, with one head width and one count of KV heads, and

    x = N(the embedding row)                               weights 1
    h = N(x);  q, k, v, g = W_q h, W_k h, W_v h, W_g h
    each head of q and of k through its RMSNorm;  v as it is
    RoPE on q and k in the sliding-window layers, none in the full ones;  attention with scale = fl(1 / fl(sqrt(head size)))
    a = the heads' outputs, each value times the sigmoid of g's
    x = x + N'(W_o a)
    h = N(x);  x = x + N'(W_down (silu(W_gate h) * (W_up h)))
    logits = softcap(fl(z * logit_scale)),  z = W_head N(x)

- `N` has the file's epsilon, `N'` 1e-8. RoPE turns the pairs `(2i, 2i + 1)`, as Llama's.
- The sigmoid's product is Qwen3.5's attention gate below: `e = exp(-|g|)`, `num = (sign bit of g) ? e : 1`, `a = fl(fl(num * a) / fl(e + 1))`.
- `W_q`, `W_k`, `W_v` and `W_g` are one matrix: Q4_K rows when all four are Q4_K, else Q8_0 rows.

**gpt-oss** (`model.py`: `GptOss`; x86 `shared/gptoss.inc`, arm64 `aarch64/gptoss.inc`): the dense layer's attention with biases on `q`, `k`, `v` and on `W_o`'s output, and with an attention sink; even layers (from 0) slide over the file's window as Gemma's do, odd ones attend to all.

- *Sink.* A head's sink `a` is a score without a value. With one chunk: `o_i = fl(c * o_i)`, `c = fl(S / fl(S + exp(fl(a - M))))` from the chunk's `M` and `S`. With several, `L` of the merge ends with `L = fl(L + exp(fl(a - M)))`.
- *Frequencies* (YaRN by correction dimensions; binary64, RoPE's `log`; head size `hd`, `lt = log(theta)`): `corr(b) = hd * log(L / (b * 2 pi)) / (lt + lt)`; `lo = max(floor(corr(beta_fast)), 0)`, `hi = min(ceil(corr(beta_slow)), hd - 1)`; `mix_i = 1 - min(max((i - lo) / max(hi - lo, 0.001), 0), 1)`; `inv_freq_i = ((1 - mix_i) * (1 / s) + mix_i) * inv_freq_i`; the cosines and sines times `(float)(log(s) * 0.1 + 1)`.
- *Experts.* `l_e = fl(dot(router_e, h) + b_e)`; choice and weights as Gemma's steps 2; each expert `y = W_down,e act(W_gate,e h, W_up,e h) + b`, `act(g, u) = fl(fl(X / fl(exp(fl(X * -1.702)) + 1)) * fl(Y + 1))` with `X = min(fl(g + bg), 7)`, `Y = max(min(fl(u + bu), 7), -7)`; the output is `o = fma(w_e, y_e, o)` from +0 in ascending id, then `x = x + o`.

**Inkling 2** (`model.py`: `Inkling`; x86 `shared/inkling.inc`, arm64 `aarch64/inkling.inc`; `d` its width). The layers of the loop run once per pass, each time with a cache and a history of their own; the others once. `n(x)` is RMSNorm with weights 1 and epsilon 1e-6, `N(x)` with the block's weights and the file's epsilon.

- *States.* What `x` was in front of each layer whose number is a multiple of `block_size`, after `n`, and at last `n(x)` itself. `mix(S, w)`: `s_i = fl(dot(S_i, w) * fl(1 / fl(sqrt(d))))`, `e_i = cut((float) exp(double(fl(s_i - max s))))`, `E` their sum in order from +0, the result the chain `y = fma(fl(e_i / E), S_i, y)` from +0 in order.
- *Passes.* Each begins with the loop's first `x` and the states from before the loop. Pass 2 and later have a bank: the states that the pass before made, but its first, and `n` of its last `x`. A visit there has four messages, `m_j = mix(bank, Q_j)` for q, k, v and the feed-forward, and `control(y, m) = fl(fl(y - fl(f * y)) + fl(g * m))`: `u_r = dot(D_r, [n(y); n(m)])`, `f` and `g` the chains `fma(u_r, F_r, f)` and `fma(u_r, G_r, g)` over `r` from +0, each value through Gemma's `softcap` with `c = 1`.

One visit of layer `l`:

    a_q, a_k, a_v = mix(states, A_q), mix(states, A_k), mix(states, A_v)    one of them for all three in a sliding-window
                                                                            layer; x itself in layer 0
    in a later pass a_j = control(a_j, m_j);  h_j = N_j(a_j)
    k = clip(conv(W_k h_k));  v = conv(W_v h_v), each head through n
    q, r = clip(fl((W_q h_q) * c_q)), clip(fl((W_r h_q) * c_r)), per head
    o = the heads' outputs, times the sigmoid of W_g h_q (Qwen3.5's attention gate);  o = conv(W_o o)
    x = o where l is a multiple of block_size, else fl(x + o)
    b = mix(states, B), in a later pass control(b, m_ffn);  x = fl(x + conv(experts(N(b))))

- *conv.* Gated DeltaNet's convolution over four positions with the file's taps (the three rows before are state, zeros at the start), then in a full layer's k and v, per KV head, four more taps `t = dot(T, h)`: `y = fma(t_i, x_{-i}, y)`, `i = 0..3`, the newest first; then `fl(fl(x + y) * fl(1 / fl(sqrt(5))))`, with the second taps `fl(1 / fl(sqrt(9)))`.
- *clip(x, c)*: `x * fl(c / max(fl(sqrt(dot(x, x))), c))` per head (the norm over zeros up to a multiple of 32 values).
- *Position.* A head's bias at distance `t` is the chain `b_t = fma(r_j, table_{j,t}, b_t)` over its `r` from +0, 0 beyond the table. A score is `fl(fl(dot(q, k_t) * scale) + b_t)`, and the head has gpt-oss's sink, `dot(sink, h_q)`. In a full layer, past `log_scale_floor` positions `f`: `q` and `r` times `(float)(1 + double(alpha) * log(double(pos + 1) / double(f)))`, after their clips.
- *Experts.* `p_e = cut((float)(1 / (exp(-double(dot(router_e, h))) + 1)))`; the `k` largest `fl(p_e + bias_e)`, chosen as in Gemma's step 2; `P` the sum of their `p` in rank order, then `+ 1e-20`; `w_e = fl(fl(p_e / P) * expert_weights_scale)`. An expert's `g` and `u` are its gate and up rows times `h` (and its scale, where the file has one), `y = W_down,e fl(softcap(g, beta) * sigmoid(g) * softcap(u, beta'))`, the sigmoid as in the attention gate; the output is `o = fma(w_e, y_e, o)` from +0 in ascending id, `w_e` first times the down rows' scale.

At the start `x = N(the embedding row)`; at the end `logits = softcap(W_out N(mix(states, R)))`.

## Gated DeltaNet (Qwen3.5)

Qwen3.5's linear-attention layers (`deltanet_layer`, `deltanet_heads_range`; x86 `shared/transformer.asm`, arm64 `aarch64/transformer.s`, the kernels in `shared/math.asm` / `aarch64/math.s`). Heads have 128 keys and 128 values; `H` value heads, `Hk` key heads, `C = 2 Hk 128 + H 128` conv channels. Per token, after the layer's RMSNorm:

1. Projections: `[q k v | z] = W_proj n` (one matrix-vector product above, or two when a file stores `attn_qkv` and `attn_gate` in different types); per value head `h`, `a_h = dot(W_a[h], n)` and `b_h = dot(W_b[h], n)` with f32 weights (`dot`: the 32-lane tree of RMSNorm).
2. Conv (`conv4_step_avx2`) over the `C` channels with the layer's last three pre-conv vectors `h0` (oldest), `h1`, `h2` and taps `w0..w3` (`w3` multiplies the current `x`), every product and sum rounded on its own:

        y = fl(fl(fl(fl(h0 * w0) + fl(h1 * w1)) + fl(h2 * w2)) + fl(x * w3))
        history <- [h1, h2, x]

   then `y = silu(y) * 1` (SwiGLU's steps above with `up = 1`).
3. Per key head: `q` and `k` are its 128-float slices of `y`. `l2norm(x)`: `ss = dot(x, x)`, `inv = fl(1 / fl(sqrt(fl(ss + 1e-6))))`, `x_i = fl(inv * x_i)` (`1e-6` in binary32). `q = l2norm(q)`, then `q_i = fl(qs * q_i)` with `qs = (float)(1 / sqrt(double(128)))` (binary64, then rounded); `k = l2norm(k)`. Value head `h` reads key head `h / (H / Hk)` (a GGUF file: `h mod Hk`).
4. Per value head, in binary64 with the contract's `exp` and `log` (RoPE's): `sp = double(a_h) + double(dt_bias_h)`; if not `sp > 20` (NaN included): `sp = log(exp(sp) + 1)`; `g = sp * double(neg_exp_a_h)` (the file's `-exp(A_log)`); `dec = cut((float) exp(g))`; `beta = cut((float) (1 / (exp(-double(b_h)) + 1)))`.
5. State `S` (per layer and value head, `S[i][j]`: key `i`, value `j`; cleared when a pass starts at position 0), per value column `j` alone (`deltanet_head_avx2`):

        kv = fma(k_i, S_ij, kv)                  i = 0 .. 127, from +0 (the old S)
        delta = fl(fl(v_j - fl(kv * dec)) * beta)
        S_ij = fma(k_i, delta, fl(S_ij * dec));  o_j = fma(q_i, S_ij, o_j)    i = 0 .. 127, o_j from +0 (the new S)

6. Gated norm: `o_h = rmsnorm(o_h) * gnorm_w` (RMSNorm above, `n = 128`, the model's eps), then over the `H 128` values `z = silu(z) * o` (SwiGLU above), and `W_out z` (a matrix-vector product).

A prompt chunk runs each head over its tokens in order with exactly these steps per token. Qwen3.5's full-attention layers gate their output (`sigmoid_mul_avx2`): `e = exp(-|g|)`; `num = (sign bit of g) ? e : 1`; `o_i = fl(fl(num * o_i) / fl(e + 1))` (["Qwen3.5, Qwen3-Next and Qwen3-MoE"](#qwen35-qwen3-next-and-qwen3-moe)).

`exact_ref.c`: `ref_conv4`, `ref_l2norm`, `ref_dn_gate`, `ref_dn_head`, `ref_sigmoid_mul`; golden group `deltanet`.

## Qwen3.5, Qwen3-Next and Qwen3-MoE

`model.py`: `Qwen35`; x86 the Qwen3.5 build (`shared/transformer.asm`, `shared/moe.inc`), arm64 `aarch64/transformer.s`, `aarch64/moe.inc`. Per token:

    x = the embedding row
    x = x + A(N(x))            A: attention where (layer + 1) mod interval = 0, else Gated DeltaNet
    x = x + B(N(x))            B: the dense layer's SwiGLU FFN, or the experts
    logits = W_head N(x)

`interval` is the file's `full_attention_interval`, 4 where it has none, 1 for Qwen3-MoE. The embedding and the head are Q8_0 rows whatever the file has; `ssm_alpha`, `ssm_beta` (Qwen3-Next: `ssm_ba`) and the shared expert's gate are read as floats, each the file's value; generating reads the rows a prompt does.

*Attention.* `attn_q` has, per head, `head_dim` rows of `q` and then `head_dim` rows of the gate `g`. Each head of `q` and `k` goes through its RMSNorm, then RoPE on the first `rope.dimension_count` values; attention as above; the heads' outputs times sigmoid of `g` (above); `W_o`. Qwen3-MoE has no gate and turns the whole head.

*Gated DeltaNet* as above. Value head `h` reads key head `h mod Hk`, in Qwen3-Next `floor(h / (H / Hk))`. Qwen3-Next's `ssm_ba` has per key head the beta rows of its value heads, then their alpha rows; its older `ssm_in` has per key head the rows of `q`, `k`, the value heads' `v` and their `z`.

*Experts.* `h = N(x)`:

1. `l_e = dot(router_e, h)`; the `k` largest, the lower id first among equals (-0 as +0, NaN as -inf); `u_j = cut((float) exp(double(l_j - l_0)))` for rank `j`, `w_j = fl(u_j / U)`, `U` their sum in rank order.
2. `y_e = W_down,e SwiGLU(W_gate,e h, W_up,e h)`; `o = fma(w_e, y_e, o)` from +0 in ascending id, not in rank order.
3. With a shared expert `s` (the same FFN on its own matrices) and its gate vector `a`: `o = fma(c, s, o)`, `c = cut((float)(1 / (exp(-double(dot(a, h))) + 1)))`.

## Qwen4

`model.py`: `Qwen4`; x86 `shared/qwen4.inc`, arm64 `aarch64/qwen4.inc`. The residual stream is `n` rows of `d` values (`hyper_connection.count`), each a copy of the embedding row at first. `f = fl(1 / float(n))`, `sig(v) = cut((float)(1 / (exp(-double(v)) + 1)))`.

    [the n-gram layer first: res = res + ...]
    x, w = mix(res);  o = attention or Gated DeltaNet of x;  res_s = fl(res_s + fl(w_s * o))
    x, w = mix(res);  o = the experts of x (above);          res_s = fl(res_s + fl(w_s * o))
    logits = W_head (x of the last mix)

There is no other norm around a block: `x` goes into its matrices as it is.

*mix* (a norm row per stream, `W_di`, `W_up`): `xn_s = rmsnorm(res_s)`; `[lo | inj] = W_di xn` (all streams one vector); `w_s = 2 sig(fl(inj_s * f))`; `lo = silu(fl(lo * f)) * 1`; `xn = xn` times the sigmoid of `W_up lo` (the output gate's steps above); `x = fl(fl(fl(xn_0 + xn_1) + ...) * f)`. The last mix has no `inj`.

*Gated DeltaNet* as Qwen3.5's, but the last step is `W_out (o` times the sigmoid of `z)`, by the output gate's steps, not `silu(z) * o`. `ssm_beta_alpha` has all beta rows, then all alpha rows.

*The indexer* of an attention layer (blocks of `r = 4` cells, `compress_ratios`; heads of `m` values). Each cell keeps `W_ik x`. When a block's last cell is in: `p = fl(fl(fl(c_0 + c_1) + ...) * fl(1 / float(r)))`, RMSNorm, RoPE at the block's first position. While at most `t = floor(top_k / r)` blocks are complete, attention is over every cell. After that `u_h = W_iq x` per head, RMSNorm, RoPE at the token's position; block `j` scores the sum over the heads in order, from +0, of `max(dot(u_h, p_j), 0)`; the `t` best (the lower block first among equals) and the cells of the block not complete yet are attended to in the order of their positions, as if they were positions 0, 1, 2 and so on of a cache (so chunks of 512 count over them). The attention itself is Qwen3.5's.

*The n-gram layer* (`ple.layers`; `g` sizes 2 to `ngram_size`). `c_0` is the token, `c_i` the token `i` back; from the start of the text on, and after a `c_i` with `i >= 1` that is the end-of-text token, every further `c_i` is that token. For size `g`, `m = (c_0 * k_0) xor ... xor (c_{g-1} * k_{g-1})` in 64 bits (`layer_multipliers`), and each of its heads reads table row `m mod vocab_h + offset_h`; the rows of all heads are the vector `e`. `key_s` = `W_key e` cut per stream, through RMSNorm; `v = W_value e`; `q_s = rmsnorm(res_s)`;

    t = fl(dot(key_s, q_s) * fl(1 / fl(sqrt(float(d)))));  a = fl(sqrt(max(|t|, 1e-6))) with t's sign, 0 for t = 0
    y_s = fl(v * sig(a));  n_s = rmsnorm(y_s);  z = silu(conv(n)) * 1;  res = fl(res + fl(y + z))

`conv` is Gated DeltaNet's step 2 over all `n d` values, with one history for each `position mod ngram_size`.

## DeepSeek V4.1

`tests/exact/ref/deepseek.py`, one token at a time; x86 `shared/deepseek.inc`, arm64 `aarch64/deepseek.inc`. `make test-deepseek-reference` compares the file with DeepSeek's own reference code. `n = 4` streams of `d` values (`hyper_connection.count`), each a copy of the embedding row at first; `chain(w_i, v_i)` is `y = fma(w_i, v_i, y)` from +0 in the order given; the epsilon of every RMSNorm is the file's. Every matrix is read as Q8_0 rows but the experts' (MXFP4 rows); the router, the coefficients' rows and the n-gram gates are binary32.

    p = (1, 0, 0, 0)
    per layer: [an n-gram layer first: x = x + ...]
      for f in attention, experts:
        a, b, C = coefficients(x)
        o = f(rmsnorm(chain(p_s, x_s)))
        x_s = chain(C_0s, x_0, .., C_3s, x_3, b_s, o)      all four from the old x
        p = a
    logits = W_head rmsnorm(chain(p_s, x_s))

So a block mixes the streams with the numbers that the block before it made.

*coefficients* (24 rows `R`, 3 scales `s`, 24 values `t`; `e` = `hyper_connection.epsilon`): `m_i = dot(R_i, rmsnorm(all streams as one vector, weights 1))`; `a_i = fl(sig(fl(fl(m_i s_0) + t_i)) + e)` for `i < n`; `b = 2 sig(m s_1 + t)` for the next `n`; the last `n n`, `c = fl(fl(m s_2) + t)`, are the matrix `C` by rows. Each row: `exp(fl(c - max))` (the contract's `exp` in binary32), over their sum in order, `+ e`. Then `sinkhorn_iterations` times: each row over `fl(its sum in order + e)` (not the first time), then each column over `fl(its sum in order + e)`.

*Attention* of layer `l` on `h`:

1. `r = rmsnorm(W_qa h)`; `q = W_qb r`, per head. The last `rope.dimension_count` values of a head are turned as pairs. The frequencies are `rope.freq_base`'s in layers without compressed rows, else those of `compress_rope_freq_base` with gpt-oss's YaRN; no factor on cos and sin.
2. `rmsnorm(W_kv h)`, turned like a head of `q`, then `keep8`: the token's row in the layer's window. It is key and value of every head.
3. A layer of `kv_source_layers` makes a compressed row of each `ratio` tokens when the last of them is there, for itself and the layers up to the next such layer. For ratio 1 `c = W_ck h`. Otherwise per value, over the group's tokens in order: `e_j = exp(fl(g_j - max g))`, `g = W_cg h`, `c = chain(fl(e_j / their sum in order), (W_ck h)_j)`. `c = rmsnorm(c)`. The index key is `rmsnorm(W_ik c)`, turned to the position of the group's first token, `keep4` of it. The row is `c` turned to the same position, `keepr` of it.
4. A layer of `indexer.source_layers` chooses `top_k` compressed rows; the layers after it use the same ones up to the next choice. Queries `u = keep4` of `W_iq r`, per index head, turned to the token's position. A head's score of a key: per 32 values the whole number `T_b = sum of the codes' products` and `v_b = fl(float(T_b) * (scale_u scale_k))`; the `v_b` added in order; +0 where that is not above 0. A row's score is the chain over the heads of `(w_h, that)`, `w = fl((W_iw h) * fl(fl(1 / fl(sqrt(index head size))) * fl(1 / fl(sqrt(index heads)))))`. The largest are chosen, the earlier row first among equals.
5. The layer `candidate_source_layer` also keeps a pool for the choosing layers after it: blocks of `candidate_block_size` rows, each with the largest score in it, the newest block before all others; the `candidate_top_k_blocks` best, the earlier first among equals. The later layers choose among the rows of those blocks only.
6. Each head attends to the last `sliding_window` rows of its window, oldest first, then to the chosen rows in order of position, as if they were positions 0, 1, 2 and so on of a cache, with the head's sink (gpt-oss's). The last values of the result are turned back: `a' = fl(fl(a c) - fl(b (-s)))`, `b' = fl(fl(a (-s)) + fl(b c))`.
7. The heads' results are cut into `output_group_count` groups; each goes through its own rows of `W_oa`; all of them together through `W_ob`.

*Kept numbers.* `E4M3` and `E2M1` round to the nearest value of the format, ties to the even last bit, with subnormals. `up(m, t)` is the smallest power of two that is at least `fl(m * fl(1 / t))`.

- `keep8`: per 32 values, `s = up(max(largest magnitude, 1e-4), 448)`, `E4M3(v / s) s`.
- `keep4`: per 32 values, `s = up(largest magnitude, 6)`, codes `2 E2M1(v / s)` and scale `s / 2`; both 0 where the largest magnitude is below 2^-64.
- `keepr`: per 16 values, `s = E4M3(fl(max(largest magnitude, 6 2^-9) / 6))`, `E2M1(fl(v / s))` cut to -6 .. 6, times `s`.

*Numbers that aren't finite.* Where a row that is rounded (to 8 bits, or kept), limited or put through a sigmoid has one, all of the row is NaN; so are the weights of a token's experts where a `p_e + bias_e` isn't finite, and a token's results of attention where a score of its index isn't. So the answer ends with an error. A file whose sinks have one is refused.

*Experts.* `p_e = fl(sqrt(cut((float) log(exp(double(dot(router_e, h))) + 1))))`, with Mamba-2's limits for large and small arguments. The `k` largest `fl(p_e + bias_e)`, chosen as in Gemma's step 2; `P` the sum of their `p` in rank order, then `+ 1e-20`; `w_e = fl(fl(p_e / P) * expert_weights_scale)`. With the layer's limit `c`: `y_e = W_down,e SwiGLU(min(W_gate,e h, c), max(min(W_up,e h, c), -c))`. The output is `chain(w_e, y_e)` in ascending id, then `(1, the shared expert's)`.

*The n-gram layer* `i` of `ple.layers`: Qwen4's, with these differences. A token stands for `token_map` of it; before the start of the text stands that of `engram.pad_token_id`, and no token ends the window. Multipliers, sizes and offsets are the layer's own part of the lists. One matrix gives the four keys and the value. The keys' norm has weights 1, the streams' has the gate's row. There is no convolution: `x_s = fl(x_s + fl(v * sig(a)))`.

## Mamba-2 (Granite 4.0-H, Nemotron 3)

A mixer layer (`gh_mamba`, x86 `shared/granite.inc`; `mamba2_layer`, arm64 `aarch64/transformer.s`): `H` heads of `P` channels, `N` states, `G` groups, `inner = H P`, `C = inner + 2 G N` conv channels. The state `S[h][n][p]` and the last three conv inputs start at zero at position 0. On the normed input `h`:

1. `[z | u | dt] = W_in h` (`inner`, `C` and `H` values).
2. `u` through the conv of [Gated DeltaNet](#gated-deltanet-qwen35) (step 2) with the layer's taps, `u = fl(u + bias)`, then `silu(u) * 1`; `[X | B | Cc] = u` (`inner`, `G N`, `G N`).
3. Per head `h`, group `g = floor(h / (H / G))`, in binary64 with RoPE's `exp` and `log`: `v = double(dt_h) + double(dt_bias_h)`; `sp = v` if `v > 20`, 0 if `v < -110`, else `log(exp(v) + 1)`; `d = cut((float) sp)`; `a = double(d) * double(A_h)`; `dA = 0` if `a < -110`, else `cut((float) exp(a))`.
4. Per channel `p` alone:

        xd = fl(X_p * d)
        s = fma(xd, B_n, fl(S[n][p] * dA));  S[n][p] = s;  y = fma(s, Cc_n, y)      n = 0 .. N-1, y from +0
        Y_p = fl(y + fl(X_p * D_h))

5. `z = silu(z) * Y` (SwiGLU's steps), RMSNorm per group of `inner / G` values with the layer's norm weights and the file's own epsilon (not Granite's), and `x = x + W_out z`.

Granite 4.0-H: a layer is a mixer or attention (Granite's scales, no RoPE), then the dense FFN. Nemotron 3 Nano: a layer is one block, `x = x + f(N(x))` with `f` a mixer, attention (no RoPE), or `W_down relu2(W_up h)`, `relu2(v) = fl(m * m)`, `m = max(v, +0)` (+0 for a zero of either sign).

**Nemotron's experts** (`nemoe.inc`, `aarch64/moe.inc`). With `s` the shared expert's `W_down relu2(W_up h)`:

1. `l_e = dot(router_e, h)` in binary32 (RMSNorm's tree); `p_e = cut((float)(1 / (exp(-double(l_e)) + 1)))`; the choice is by `fl(p_e + b_e)`.
2. The `k` largest, the lower id first among equals; -0 counts as +0 and NaN as -inf.
3. Their weights `p_e`; with `expert_weights_norm`, `S` = their sum in rank order, at least 2^-14, and `w = fl(p_e / S)`; then `w = fl(w * expert_weights_scale)`.
4. `y_e = W_down,e relu2(W_up,e h)`; `o = fma(w_e, y_e, o)` from +0 in ascending id, not in rank order; then `o = fma(1, s, o)`.

Q5_0 rows (per 32 weights fp16 `d`, 32 high bits, 16 bytes of low nibbles; weight `d * (q - 16)`) give the bytes of the Q8_0 row with the codes `q - 16` and the same scale, and Q4_0 rows those of the codes `c - 8`.

`exact_ref.c`: `ref_ssm_dt`, `ref_ssm_head`, `ref_conv4`; `model.py`: `Hybrid`.

## What the server computes

The engine sends logits' log-probabilities (above) and hidden vectors (the residual stream of a token after the final RMSNorm). What an answer holds beyond those the server computes in binary64 (`server/`; the no-OS images do the same in `platform/`), with `exp` as follows. Its executable form is `tests/exact/server_ref.py`.

`exp(x)`: +inf above `0x40862E42FEFA39EF` (709.78), 0 below `0xC0874910D52D3051` (-745.13), `1 + x` for `|x| < 2^-28`; else with `ln2_hi = 0x3FE62E42FEE00000`, `ln2_lo = 0x3DEA39EF35793C76`, `log2e = 0x3FF71547652B82FE`:

    k = trunc(fma(log2e, x, x < 0 ? -0.5 : 0.5))
    hi = fma(-ln2_hi, k, x);  lo = k * ln2_lo;  r = hi - lo;  t = r * r
    c = fma(t, p5, p4);  c = fma(t, c, p3);  c = fma(t, c, p2);  c = fma(t, c, p1);  c = fma(-t, c, r)
    exp(x) = (1 - ((lo - (r * c) / (2 - c)) - hi)) * 2^k            0 where that is below 2^-1074

`p1..p5 = 0x3FC5555555555555, 0xBF66C16C16BEBD93, 0x3F11566AAF25DE2C, 0xBEBBBD41C5D26BF1, 0x3E66376972BEA4D0`. This is arm64's `math.Exp` of Go, and not the engines' `exp_f64`.

- **`/v1/embeddings`**: `v` the first `n` values of the hidden vector (`dimensions`, else all): `s = fma(v_i, v_i, s)` in order from 0, `out_i = (float)(double(v_i) * (1 / sqrt(s)))`; zeros where `s = 0`.
- **`/v1/rerank`**: `1 / (1 + exp(ln p(no) - ln p(yes)))`.
- **`/v1/decide`**: an option's log-probability is the sum of its tokens' `ln p` in order (the engine's). `m` the largest, the choice the first that has it; `K` the sum of `exp(lp_i - m)` in order; `p_i = exp(lp_i - m) / K`; `option_mass = min(1, exp(m) * K)`.
- **`/v1/systemone`** (Kev): with the head's matrices as binary32 values, `q_i = b_i + (fma chain over j of W_ij v_j, from 0)` for the `<decide>` token's vector, `k` likewise for each option's; the option's logit `z = (fma chain over i of k_i q_i, from 0) * scale`; `p_i = exp((z_i - max z) / T)` over their sum in order. The score is the `fma` chain of `i * p_i`. A choice's confidence: `p` over its sum again, `(max p - 1/K) / (1 - 1/K)`. A score's: `max(0, 1 - E / D)`, `E` the `fma` chain of `p_i * |i - mode|`, `D` the mean of `|i - (K-1)/2|`; 1 for one option. Those numbers are given with 4 decimals, the exact binary64 value rounded to nearest, ties to even.

### How numbers are written

An answer's numbers are part of its bytes: the values of `/v1/embeddings` (binary32), the scores, probabilities and log-probabilities (binary64), and a receipt's `temperature` and `top_p` (binary32). Each is written in the fewest decimal digits that read back as the same number. Where several texts have that many digits, it's the one nearest to the number, and of two equally near the one whose last digit is even: 2^-12 as a binary32 is `0.00024414062`. (At a power of two the nearest may not read back; then it's the nearest that does.) Every release has written them so, containers and no-OS images alike.

The binary32 values have an exponent (`6.1035156e-05`) below 1e-4 and from 1e6, the binary64 ones in JSON below 1e-6 and from 1e21; `/v1/systemone` writes them as Python does.

The server does this itself (`server/internal/decimal`), because Go's own choice between two equally near texts isn't fixed: Go 1.26 writes 2^-12 with a 3 at the end, and no other binary32 value differently (all were compared). The no-OS images have it in `platform/fmt.s` and `fmt.asm`. `make test-decimal` holds the server to the text of every binary32 value, `make test-fmt-a64` and `test-fmt-x86` the images to the server.

## Golden suite

`tests/exact/` holds the contract's executable form and the checks that hold every kernel family to it.

- `ref/exact_ref.c`: the reference, one C function per operation above. Portable C99, built with `-ffp-contract=off`, explicit `fmaf` / `fma` where the contract fuses, no libm approximations. It gives the same bytes with gcc on x86-64 and on arm64, at `-O0` and `-O2` (checked); outside the domain (NaN from invalid operations) it would carry the host's default NaN, so the generator writes the contract's `0xFFC00000` there.
- `ref/exact_gen.c`: writes the golden records from fixed seeds into `build/exact/golden/` (24 groups, 1,850 records, about 26 MB): `quant`, `dequant`, `rmsnorm`, `rope` (frequencies, sin/cos, apply), `softmax`, `elem` (SwiGLU, residual add, dot, saxpy), `argmax_sample`, `transc` (exp, sin/cos, log, exp64), `mv_q8_0`, `mv_q8_0f32`, `mv_q4_0`, `mv_q4_k`, `mv_q6_k` (one token: K from 32 to 4,096 with every tail length, 1 to 33 rows, row ranges that start and end inside interleave groups), `mm_*` (batches of 1 to 33 tokens, row ranges), `mm_q8_0_q4model` (Q8_0 chunks in a model with Q4 matrices), `deltanet` (Qwen3.5: the conv step, the head step on a whole 128 x 128 state, the decay and write strength, the q / k l2norm, the attention's sigmoid gate), three edge groups, `subnormal` (sums whose rounding a subnormal addend decides: the DeltaNet head with subnormal and small decays, `saxpy` at ties of its addition; an engine that flushes subnormals fails them), and `corrections` (what [was wrong in 0.1](#corrections-to-01): draws with `u` 0 and its largest value beside tokens of probability 0, draws equal to a running sum, which keep their token, temperatures that make a logit overflow, probabilities just above and just below 2^-64, `exp` and the DeltaNet decay past the ends of the range). Inputs include large and tiny magnitudes, subnormal blocks, ties of the code rounding, cancelling pairs, extreme codes (127, -127, -128, 0 / 15 nibbles, Q6_K scales -128 and 127) and extreme fp16 scales (65504, subnormal, zero, negative).
- `golden.sha256`: the goldens' bytes; `make exact-golden` regenerates them and checks.
- `ref/model.py`, `models_test.py` (`make test-exact-models`): whole models. The cases `near-*` have a file of each family in which every matrix once has another type than its neighbours (`scripts/near_types.py`). For each case a small random GGUF file, run by the reference (`exact_ref.c`'s operations in the order this file gives, on the matrices `gguf_to_asmbin.py` makes) and by the engines; the logits after every prompt token and the log-probabilities of generated tokens, with the prompt read in chunks and one token at a time, must be the reference's bytes. It covers what is made of the operations: the steps' order, one to three attention chunks with each KV cache, the rotary scalings, every type a loader converts, which rows are read when, recurrent states and expert routing. Each case has two lines in `golden.sha256` (`model/CASE.gguf`, `model/CASE.out`), so a change to any of it changes a golden. Attention over more than 512 cells is covered with heads of 128 and 256, Qwen4's choice of 520 cells included (`*-long`). The `ask-*` cases are the requests without generated text, through the engine's worker: hidden vectors at several places of several groups that share a prefix (POINT), the log-probabilities of options of one and several tokens after it (SCORE), then greedy tokens with drafts of which every third is wrong (SPEC); each with the prompt in chunks, with `--no-batch` and with `--slots`, and the `*-q6` ones on files with Q6_K tensors. `--save` writes the files, which `scripts/gpu/exact_prompts.sh` runs on a GPU family's pack, on hardware or on its emulator, against the CPU engine.
- `server_ref.py`, `server.txt`: the server's own arithmetic ("What the server computes"), 687 lines of arguments and results in hexadecimal; Python integers and fractions, no libm. `server/exact_test.go` runs the server's functions on every line (`go test` on x86-64 and arm64). `make exact-golden` makes the file again, and its bytes are in `golden.sha256` (`server.exp`).
- `exc_proto.h`: the record format every family's driver speaks (stdin: records; stdout: each record's output region).
- `drv/kx_x86.asm`, `drv/kx_a64.s`: the two CPU families' drivers. They call the engines' own entry points (quantize, then `matmul_q8_0_range` / `matmul_q8_0_batch_range` with the engine's dispatch), so the suite tests what the transformer runs (the `deltanet` group: `conv4_step_avx2`, `deltanet_head_avx2`, `sigmoid_mul_avx2`, and the decay / write strength and l2norm composed from `exp_f64`, `log_f64`, `dot_f32_avx2` and `scale_f32_avx2` as the transformers compose them). `EXC_SELECT` puts the driver on one kernel path: x86 `matmul_isa_init` modes and the start-up flags other CPUs get (AVX2; AVX-512 VNNI as on Intel; the same with threads sharing cores; as on AMD with q8z_rows and either Q4_K kernel; automatic, which takes AMX where the CPU has it); arm64 every Q8 kernel (`r1legacy`, `r1none`, `r2pf512`, `il16sdot`, `il8mmla`, `il4sdot`) with each Q4 kernel (`q4r1`, `q4il`) and its Q6_K kernel (`q6v_range`, or `q6i_range` on the 4-row copy), each on the copy the loader makes, plus the `A64_EXACT=1` build, the ARMv8.0 build (`A64_PORTABLE=1`, assembled for ARMv8.0; its one-token groups, since it reads prompts one token at a time) and the kernel-test way of repacking per call.
- `drv/kx_metal.m`, `metal.sh` (`make test-exact-metal`, on a Mac with Xcode): the golden records through the Apple GPU's exact kernels, three times (the engine's choice of kernel, one row a simdgroup, tiles of 8 tokens), then `models_test.py`'s cases through `tie-metal`. Records of operations it has no kernel for are counted as skipped, and so is a case whose family, types or shape it refuses, with its reason.
- `weights_test.py` (`make test-weights`; on a GPU's runtime `make test-gpu-gate-weights`): every kind of tensor and weight type of every family, with one number that is an infinity or a NaN, the first one, one in the middle, the last one: the file must not start, and the line has to name the tensor.
- `finite_test.py` (`make test-exact-finite`): small files whose logits hold `+inf`, `-inf` or a NaN from the first token on, or from the token after a certain one; every kind of request must end in the error of ["LM head, argmax, sampling"](#lm-head-argmax-sampling), and one whose only infinities are a grammar's must not.
- `run_exact.py`: runs a driver on every group and requires byte equality record by record; reports the first differing value.
- `plant.py` (`make test-exact-plant`): breaks the contract on purpose in throwaway copies (reassociated block sums, FMA split into multiply and add, another lane tree, flush-to-zero, an approximate reciprocal square root, `m / 127` for `m * fl(1/127)`) and requires the suite to fail on each.
- `cert_test.py` (`make test-exact-cert`): the certification check below.
- `builds_test.py` (`make test-exact-builds`): the builds end to end, where a build can differ although its kernels pass (which rows a mode reads, how it is set up before the model is laid out). On generated GGUF files (Q8_0 only, every matrix Q6_K, the types of a Q4_K_M and of a Q5_K_M file, a Q6_K head) every build with an exact mode on the host (arm64: default, `A64_EXACT=1`, `A64_PORTABLE=1`; x86-64: the build and its AVX2 kernels) must give the same logits of every prompt position, the same text, and the same log-probabilities at each of 12 generated tokens, at 1 and 3 threads, with no mode flag, `--exact`, `--exact-q6` and `--exact --no-batch`; and for files with Q6_K tensors not the bytes of exact arithmetic on the widened Q8_0 rows. `make test-baremetal-gguf-a64` boots the arm64 images on such files; `make test-baremetal-gguf-x86` the x86 image.

- `steps_test.py` (`make test-exact-steps`): which Q6_K rows a loader has generating read, for every loader path and each role a tensor has in it. On small random files with Q6_K in one role, the log-probabilities of every generated token (`gen_steps.py`, through the engine's worker) must differ from those of the file with that matrix widened exactly where the table at the top says so, and be the same for every binary given. A prompt's logits and greedy text do not show this.

Targets: `make test-exact-ref` (goldens as recorded), `make test-exact-contract` (this host's family), `make test-exact-plant`, `make test-exact-cert`, `make test-exact-builds`, `make test-exact-steps`, `make test-exact-models`, `make test-exact-finite`, `make test-exact-metal` (not in CI: it needs an Apple GPU). CI: `.github/workflows/exact-contract.yml` (x86-64 and arm64 runners).

A GPU family plugs in the same way: a driver that reads the records of the groups it implements (`QUANT`, `MATVEC` for Q8_0 / Q4_K, `RMSNORM`, and so on) and writes the output regions, run by `run_exact.py --driver gpu=<cmd> --groups 'quant,mv_q8_0,mv_q4_k,rmsnorm'`; or a harness that reads `build/exact/golden/<group>.bin` / `.exp` directly. The goldens are generated, so the GPU box runs `make exact-golden` (a C compiler and python3) and checks `golden.sha256`.

## Reference answers

The golden suite checks operations. The reference answers check whole requests: `tests/exact/answers/` holds, for each model family, a small public model file (repository, revision, size, SHA-256; never the file), a few fixed requests, and what exact mode answers to them. For a chat these are the output's token ids, the SHA-256 of their log-probabilities (binary64, as the server gives them), the prompt's token count and fingerprint, the finish reason, the text and its SHA-256. The log-probabilities matter: other arithmetic changes them long before it changes a token. For embeddings it is the SHA-256 of each vector's 32-bit floats, for reranking the scores, for `/v1/decide` the options' log-probabilities, for Kev's `/v1/systemone` the head's logits. Every file carries the version of the arithmetic.

The requests: a short prompt, a conversation (an old answer in the prompt), code (tabs and newlines), a sampled answer with a seed, and a prompt of about 1,700 tokens, which crosses the attention's 512-position chunks three times. `requests.json` has them. gpt-oss puts the date in its prompt, so its requests fix it (`prompt_date`).

```bash
make exact-answers URL=http://localhost:8080
```

asks a running server in exact mode the requests of the model it runs, compares, and prints pass or fail for the family (exit status 1: an answer differs). The server names its arithmetic version and its model file. Answers of another version are not compared (exit status 2). Where a server gives no log-probabilities, the token ids and the text are compared.  An engine without receipts (the Apple GPU's up to v0.8.6, and an embedding model on an NVIDIA GPU) does not name its model file: you name it, `ANSWERS_OPTS="--model qwen3-4b-q4_k_m"`, and for a chat the text, the counts and the finish reason are compared.  A server that gives neither a receipt nor its version needs `--arithmetic tie-exact/0.2` too, which is then your word. To run every model found in a directory, one server after the other:

```bash
tests/exact/answers.py run --server build/server/server --engine build/asm-llm --engine35 build/asm-llm-qwen35 --models DIR
```

(`--engine35`: x86-64 only.) `answers.py --help` has the rest.

An answer that one kind of engine gave is a **candidate**: it can hold that engine's mistake. It becomes a reference when a second kind gives it too. `--add KIND --where TEXT` notes what an engine agrees with and what it does not. The kinds are `arm64`, `x86-64`, `nvidia`, `amd` and `metal`; two machines of one kind count once. The states: **covered** (two kinds, token ids recorded), **text only** (two kinds gave the same text and counts, but nobody recorded the ids), **candidate**, **missing**, and **disputed** (two kinds gave different answers, so one of them breaks the contract).

`make test-exact-answers` needs no model and is part of `make test-exact-ref`. It fails when

- `server/exact.version` changed and the answers were not recorded again,
- an answer changed and the version did not (`tests/exact/answers/versions` holds the hash of every answer at each version; with `ANSWERS_BASE=REVISION`, as CI runs it, an answer that two kinds gave may not change even if its line there changes with it; token ids may be added to one that had only its text),
- the version is a whole number and a family is not covered,
- the table below is not up to date.

After a new version: `answers.py record` with one engine, `answers.py run --add` with another. Or the workflow "Exact answers" (`.github/workflows/exact-answers.yml`), started by hand: it records them on an x86-64 and an ARM64 machine of GitHub's, puts both together (`answers.py merge`), and lists what is not the earlier version's (`answers.py changes`); its artifact is the folder to commit. A file above 13 GB has to be named, and runs there with swap.

"Yes" under a GPU: its engine has exact mode for the family. What the images and containers serve is in [MODELS.md](MODELS.md#which-models-run-where). `answers.py list` prints this table.

| family | CPU | NVIDIA | AMD | Apple GPU | references | model: engines that gave answers; or what to record |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3 | yes | yes | on the Radeon PRO V710 | yes | covered | qwen3-0.6b-q4_k_m: arm64, x86-64; qwen3-0.6b-q8_0: arm64, x86-64; qwen3-4b-q4_k_m: amd, arm64, nvidia, x86-64 |
| Qwen3.5 | yes | yes; 27B on the L40S | on the Radeon PRO V710 | yes | covered | ornith-1.5-9b-q4_k_m: arm64, nvidia, x86-64; qwen3.5-0.8b-q4_k_m: arm64, x86-64; qwen3.5-4b-q4_k_m: arm64, nvidia, x86-64 |
| Qwen3-Embedding | yes | yes | no | no | covered | qwen3-embedding-0.6b-q8_0: arm64, x86-64 |
| Qwen3-Reranker | yes | yes | no | no | covered | qwen3-reranker-0.6b-q8_0: arm64, x86-64 |
| Llama 3.x | yes | yes | no | no | covered | llama-3.2-1b-instruct-q4_k_m: arm64, x86-64; llama-3.2-1b-instruct-q8_0: arm64, x86-64; llama-3.2-3b-instruct-q4_k_m: arm64, x86-64 |
| Qwen2.5 | yes | yes (0.5B: the Q8_0 file) | no | no | covered | qwen2.5-0.5b-instruct-q8_0: arm64, x86-64; qwen2.5-3b-instruct-q4_k_m: arm64, x86-64 |
| Mistral v0.3 | yes | yes | no | no | covered | mistral-7b-instruct-v0.3-q4_k_m: arm64, x86-64 |
| Phi-4-mini | yes | yes | no | no | covered | phi-4-mini-instruct-q4_k_m: arm64, x86-64 |
| Granite 3.x | yes | yes | no | no | covered | granite-3.1-2b-instruct-q4_k_m: arm64, x86-64 |
| Granite 4.1, 4.2 | yes | yes | no | no | covered | granite-4.1-3b-q4_k_m: arm64, x86-64; granite-4.1-8b-q4_k_m: arm64, x86-64; granite-4.2-3b-q4_k_m: arm64, x86-64 |
| Granite 4.0-H | yes | no | no | no | covered | granite-4.0-h-350m-q4_k_m: arm64, x86-64; granite-4.0-h-350m-q8_0: arm64, x86-64; granite-4.0-h-micro-q4_k_m: arm64, x86-64; granite-4.0-h-micro-q8_0: arm64, x86-64 |
| SmolLM2 | yes | 1.7B; not 135M, 360M | no | no | covered | smollm2-1.7b-instruct-q4_k_m: arm64, x86-64; smollm2-135m-instruct-q8_0: arm64, x86-64 |
| Gemma 4 E2B, E4B, 12B, 31B | yes | 12B on the L4, A10G, L40S and RTX PRO 4500; 31B on the L40S and RTX PRO 4500 | no | no | covered | gemma-4-12b-it-q4_k_m: arm64, x86-64; gemma-4-31b-it-q4_k_m: arm64, nvidia; gemma-4-e2b-it-q4_k_m: arm64, x86-64 |
| Muse Glimmer 1.5 30B | yes | on the L4, A10G and L40S, Meta's Q4_K file | no | no | covered | muse-glimmer-1.5-30b-q4_k: arm64, nvidia, x86-64 |
| Nemotron 3 Nano 4B | yes | on the L4, A10G, L40S and RTX PRO 4500 | no | yes | covered | nemotron-3-nano-4b-q4_k_m: arm64, metal, nvidia, x86-64 |
| Kev decision models | yes | no | no | no | covered | kev-0.8b-q8_0: arm64, x86-64 |
| Qwen3-30B-A3B | yes | on the L4, A10G and L40S | no | no | covered | qwen3-30b-a3b-q4_k_m: arm64, x86-64 |
| Qwen3.5 and Qwen3.6 MoE | yes | on the L4, A10G, L40S, RTX PRO 4500 and DGX Spark | on the Radeon PRO V710 | yes | covered | qwen3.5-35b-a3b-q4_k_m: arm64, nvidia, x86-64; qwen3.6-35b-a3b-ud-q4_k_m-unsloth: arm64, nvidia, x86-64; qwen3.6-35b-a3b-ud-q4_k_m: arm64, nvidia, x86-64 |
| Qwen3-Next | yes | no | no | no | covered | qwen3-next-80b-a3b-instruct-q4_k_m: arm64, x86-64 |
| Qwen4 | yes | on the L4, A10G, L40S, RTX PRO 4500 and DGX Spark, Unsloth's UD-IQ4_XS | no | yes | covered | qwen4-35b-a3b-ud-iq4_xs: arm64, nvidia, x86-64; qwen4-35b-a3b-ud-q4_k_m: arm64, x86-64 |
| gpt-oss | yes | on the L4, A10G, L40S, RTX PRO 4500 and DGX Spark | no | yes | covered | gpt-oss-20b-mxfp4: arm64, metal, nvidia, x86-64 |
| Gemma 4 26B-A4B | yes | on the L4, A10G, L40S, RTX PRO 4500 and DGX Spark | no | no | covered | gemma-4-26b-a4b-it-q8_0: arm64, x86-64; gemma-4-26b-a4b-it-ud-q4_k_m: arm64, nvidia, x86-64 |
| Nemotron 3 Nano and 3.5 Lightning 30B-A3B | yes | 3.5 Lightning on the L4, A10G, L40S and RTX PRO 4500 | no | yes | covered | nemotron-3-nano-30b-a3b-q4_k_m: arm64, x86-64; nemotron-3.5-lightning-30b-a3b-q4_0: arm64, nvidia, x86-64 |

What the table does not say:

- **NVIDIA.** The dense rows other than Qwen3.5's take attention heads of 128 or 64 values and rows of a multiple of 128 values, so SmolLM2-135M and 360M do not start there. A model starts on the cards that have run it, and others refuse it.  The table has them from [`cards.tsv`](../server/internal/cards/cards.tsv), the one list that the engines, `tie build` and `tie start` go by.  How each was compared, in [GPU-OPS.md](GPU-OPS.md): [Qwen4](GPU-OPS.md#qwen4-in-exact-mode), with a context of up to 32,768 tokens, [Gemma 4](GPU-OPS.md#gemma-4-12b-31b-26b-a4b), [gpt-oss](GPU-OPS.md#gpt-oss-on-sm86), [Nemotron](GPU-OPS.md#mamba-2-on-sm86-nemotron-3-nemotron-35-granite-40-h), [Muse Glimmer](GPU-OPS.md#muse-glimmer), and all of them [on Blackwell](GPU-OPS.md#the-sm120-build-blackwell).
- **AMD.** The Radeon PRO V710 has exact mode for Qwen3 files with attention heads of 128 values, rows of a multiple of 256, and Q8_0, Q4_K and Q6_K matrices. It has it for Qwen3.5 and its mixtures with Q4_K, Q5_K and Q6_K matrices, too. Which files have run on a card: [GPU-AMD.md](GPU-AMD.md#the-container). No card has run the kernels for RDNA2 and RDNA4: the engine refuses exact mode there and says so.
- **The cards 0.2 has run on**, and what was compared: [GPU-OPS.md](GPU-OPS.md#tie-exact02-on-the-cards). The table lists an engine only for answers it gave with 0.2. The other files NVIDIA has exact mode for ran there with 0.1 and gave its answers, which are the same bytes as 0.2's.
- **Equal logits.** The smaller token id wins (`argmax` above). On NVIDIA, releases before 0.8.4 can take the larger of two that are a multiple of 65,536 apart. No request here is known to have such a tie, so they do not test it.
- **Real files compared in other ways.** For larger models [VERIFICATION.md](VERIFICATION.md) has hashes of logits and text that ARM64 and x86-64 machines gave alike. They are evidence that the arithmetic agrees, but not in this form.

## Certification

Each kernel in a family's dispatch tables carries an exact-certified flag (`XC_CERT`, bit 0 of the descriptor's flags): set only once the golden suite passes on that kernel on the family's CPUs.

- arm64 (`aarch64/q8sel.inc`): `q8_kdesc`, `q4_kdesc` and `q6_kdesc` entries have a flags word. With exact output asked for (`q8_exact`: `--exact`, the default; set by `main.s`), `q8_rt_init` selects certified kernels only: a kernel the user forced (`--kernel`, `--q4-kernel`; a Q4 family counts with its Q6_K kernel) that is not certified is refused (exit 1, "not certified for exact mode"); an uncertified kernel from the CPU table is replaced by the default kernel, and the cpu line says `(exact mode: certified kernels)`.
- x86-64 (`shared/matmul.asm` `x86_kdesc`): the kernel paths `matmul_isa_init` selects (AVX2 rows, the AVX-512 VNNI kernels, the VNNI one-token Q8_0 rows, AMX) with their flags. With exact output asked for (`main.asm`: `--exact` or `--exact-q6`), uncertified paths are left off (their rows fall back to AVX2); `--kernel vnni` with an uncertified VNNI path is refused, as is any run if the AVX2 rows are not certified.
- The kernel-test hooks (`q8_kernel_test`, `EXC_SELECT`) bypass the check, so a new kernel can be tested before it is certified. `XC_<NAME>=0` at assembly time clears a flag (`cert_test.py`).

## Gaps and ambiguities found

1. **NaN encoding.** Results of invalid operations (overflow followed by `inf - inf` or `inf * 0`) are outside the domain; today both engines produce `0xFFC00000` in the groups tested (`edge_overflow` passes), which the contract adopts, but not every kernel was written with that in mind.
2. **Weight byte -128 in Q8_0** is exact on every kernel tested (`edge_q8_m128` passes), although DESIGN.md still says the fast arm64 variants need `[-127, 127]`.
3. **Top-k sampling** exists only in the x86 routine and is off; it is not part of the contract.
4. **Bare-metal engines** run the same kernels but select them in their own start-up code; the certification check covers the Linux engines.
