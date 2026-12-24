/*
 * exact_ref.h -- reference implementation of TIE's exact-mode contract
 * (docs/EXACT.md). Test tooling only: slow, portable C99, every float step
 * written out as the contract states it. Build with -ffp-contract=off and
 * without -ffast-math; it needs IEEE-754 binary32/binary64 arithmetic with
 * round to nearest even, FLT_EVAL_METHOD == 0 and a correct fmaf/fma (C99).
 * No libm approximations are used: exp, log, sin and cos are the contract's
 * own polynomials.
 */
#ifndef EXACT_REF_H
#define EXACT_REF_H

#include <stdint.h>
#include <stddef.h>

/* ---- bit helpers ------------------------------------------------------ */
float    ref_f32(uint32_t bits);
uint32_t ref_bits32(float f);
double   ref_f64(uint64_t bits);
uint64_t ref_bits64(double d);
float    ref_f16_to_f32(uint16_t h);          /* exact widening */
uint16_t ref_f32_to_f16(float f);             /* round to nearest even */

/* ---- primitive operations whose edge cases the contract fixes ---------- */
float    ref_max(float a, float b);           /* a > b ? a : b (x86 maxps)  */
float    ref_min(float a, float b);           /* a < b ? a : b (x86 minps)  */
float    ref_rintf(float x);                  /* round to integer, RNE      */
double   ref_rint(double x);
int32_t  ref_cvt_i32(float x);                /* RNE; NaN / out of range -> INT32_MIN */
int64_t  ref_cvt_i64(double x);               /* RNE; NaN / out of range -> INT64_MIN */

/* ---- weight formats ---------------------------------------------------- */
enum {
    REF_Q8_0     = 0,   /* K int8 codes, then K/32 fp16 scales            */
    REF_Q4_0     = 1,   /* K/2 packed codes (64-weight groups), K/32 fp16 */
    REF_Q4_K     = 2,   /* K/2 packed codes, K/256 16-byte headers        */
    REF_Q6_K     = 3,   /* K/256 GGUF blocks of 210 bytes                 */
    REF_Q8_0_F32 = 4,   /* K int8 codes, then K/32 fp32 scales (v1)       */
    REF_MXFP4    = 5,   /* K/2 packed codes, then K/32 scale bytes         */
    REF_NVFP4    = 7    /* K/2 packed codes, then K/16 scale bytes         */
};
size_t ref_row_bytes(int wtype, size_t K);
int    ref_k_ok(int wtype, size_t K);         /* K a multiple of the block */

/* ---- activation quantization (Q8_0, blocks of 32) ---------------------- */
void  ref_quant_q8(const float *x, size_t K, int8_t *xq, float *xs, float *xsum);

/* one row against quantized activations */
float ref_row_dot(int wtype, const uint8_t *row, const int8_t *xq,
                  const float *xs, const float *xsum, size_t K);
/* out[r] for r in [r0, r1): quantize x, then each row */
void  ref_matvec(int wtype, const uint8_t *W, const float *x, size_t K,
                 size_t r0, size_t r1, float *out);
/* a batch of N tokens, out[n * M + r] */
void  ref_matmul_batch(int wtype, const uint8_t *W, const float *X, size_t K,
                       size_t M, size_t N, size_t r0, size_t r1, float *out);
/* a row widened to float (embedding lookup): Q8_0, Q8_0_F32, Q4_0, Q4_K */
void  ref_dequant_row(int wtype, const uint8_t *row, size_t K, float *out);

/* ---- elementwise and reductions ---------------------------------------- */
float ref_expf(float x);                      /* fast_expf: the contract's exp */
void  ref_sincos(double x, double *s, double *c);
double ref_log(double x);
double ref_exp(double x);
void  ref_rope_freqs(double *inv_freq, size_t head_dim, float theta);
void  ref_rope_cs(float *cos_out, float *sin_out, const double *inv_freq,
                  size_t half, uint64_t pos);
void  ref_rope_apply(float *vec, const float *cosb, const float *sinb,
                     size_t n_heads, size_t head_dim);
void  ref_rmsnorm(float *out, const float *x, const float *w, size_t n, float eps);
void  ref_softmax_ml(float *x, size_t n, float ml[2]);   /* ml may be NULL */
void  ref_silu_mul(float *gate, const float *up, size_t n);
void  ref_vec_add(float *dst, const float *src, size_t n);
float ref_dot_f32(const float *a, const float *b, size_t n);
void  ref_saxpy(float *dst, const float *src, size_t n, float alpha);
uint64_t ref_argmax(const float *x, size_t n);
uint64_t ref_sample(const float *logits, float *probs, size_t n, float temp,
                    float topp, uint64_t *rng);

/* ---- attention of one query head over positions [0, n) ----------------- */
/* k, v: n rows of head_dim floats (an f32 cache; --kv f16 widens exactly
 * first). Positions are split into chunks of chunk (512 in the engines);
 * with more than one chunk the chunks are merged as docs/EXACT.md states. */
void  ref_attend_head(const float *q, const float *k, const float *v, size_t n,
                      size_t head_dim, float att_scale, size_t chunk, float *out);
void  ref_attend_merge(const float *o, size_t stride, const float *ml, size_t nc, size_t head_dim, const float *sink, float *out);
/* the same over a cache of kind kv (0 binary32, 1 fp16, 2 q8), k and v as computed,
 * their first row at position lo */
void  ref_attend_cached(const float *q, const float *k, const float *v, size_t lo, size_t n, size_t head_dim,
                        float att_scale, size_t chunk, int kv, const float *sink, float *out);
void  ref_attend_bias(const float *q, const float *k, const float *v, size_t lo, size_t n, size_t head_dim,
                      float scale, size_t chunk, int kv, const float *sink, const float *bias, float *out);
void  ref_kvq_row(const float *x, size_t n, int8_t *q, float *scale);   /* an 8-bit cache row */
float ref_att_scale(size_t head_dim);         /* 1 / sqrt(head_dim) */

/* ---- Gemma 4, docs/EXACT.md "Gemma 4" ----------------------------------- */
void  ref_gelu_mul(float *gate, const float *up, size_t n);
void  ref_softcap(float *z, size_t n, float cap);

/* ---- gpt-oss, docs/EXACT.md "gpt-oss" ----------------------------------- */
void  ref_oai_act(float *gate, const float *up, const float *bias_gate, const float *bias_up, size_t n);

/* ---- Mamba-2 (Granite 4.0-H, Nemotron 3), docs/EXACT.md "Mamba-2" ------- */
void  ref_ssm_dt(float dt, float bias, float A, float *dt_out, float *dA_out);
void  ref_ssm_head(float *S, const float *x, const float *B, const float *C, float *y,
                   size_t P, size_t N, float dA, float dt, float D);

/* ---- Gated DeltaNet (Qwen3.5), docs/EXACT.md "Gated DeltaNet" ---------- */
void  ref_conv4(float *x, float *state, const float *w, size_t n);
void  ref_dn_head(float *S, const float *q, const float *k, const float *v,
                  float *o, float dec, float beta);   /* 128 x 128, in place */
void  ref_dn_gate(float a, float dt_bias, float neg_exp_a, float b,
                  float *dec, float *beta);
void  ref_l2norm(float *x, size_t n, int scale, float alpha);
void  ref_sigmoid_mul(float *dst, const float *gate, size_t n);

#endif
