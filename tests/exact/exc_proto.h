/*
 * exc_proto.h -- the record protocol of the exact-contract golden suite
 * (docs/EXACT.md, "Golden suite"). One family's harness hook is a driver
 * that reads records from stdin, runs each through that family's kernels and
 * writes each record's output region to stdout; tests/exact/run_exact.py
 * compares those bytes with the reference's. The same files feed any other
 * family (GPU) that implements the ops it supports.
 *
 * Record (little-endian, every record a multiple of 64 bytes):
 *   +0   u64 op
 *   +8   u64 rec_len
 *   +16  u64 out_off     output region, from the record's start
 *   +24  u64 out_len
 *   +32  u64 a[12]       arguments: values, float bits, or offsets of arrays
 *                        inside the record (P: pointer = record + a[i])
 * The output region holds the op's initial contents (in-place ops, a
 * sentinel 0xA5 fill elsewhere) and is written back whole, so a kernel that
 * stores outside its rows fails too.
 */
#ifndef EXC_PROTO_H
#define EXC_PROTO_H

#define EXC_HDR 128

enum {
    EXC_QUANT      = 1,  /* P a0 x, a1 K -> xq[K] i8, xs[K/32] f32, xsum[K/32] f32       */
    EXC_MATVEC     = 2,  /* a0 wtype, P a1 W, P a2 x, a3 K, a4 r0, a5 r1, a6 M -> out[M] f32 */
    EXC_BATCH      = 3,  /* a0 wtype, P a1 W, P a2 X[N][K], a3 K, a4 r0, a5 r1, a6 M, a7 N,
                            a8 the model's Q4 type (0: none; arm64 then reads prompt
                            chunks one vector at a time, q8b_pf_q4) -> out[N][M] f32      */
    EXC_DEQUANT    = 4,  /* a0 wtype (0 Q8_0, 4 Q8_0 f32 scales, 1 Q4_0), P a1 row, a2 K -> K f32 */
    EXC_RMSNORM    = 5,  /* P a0 x, P a1 w, a2 n, a3 eps bits -> out[n]                   */
    EXC_ROPE_FREQS = 6,  /* a0 head_dim, a1 theta bits -> head_dim/2 f64                   */
    EXC_ROPE_CS    = 7,  /* P a0 inv_freq f64, a1 half, a2 pos -> cos[half], sin[half]      */
    EXC_ROPE_APPLY = 8,  /* out = vec (in place), P a0 cos, P a1 sin, a2 n_heads, a3 head_dim */
    EXC_SOFTMAX_ML = 9,  /* out = x[n] (in place), then ml[2]; a0 n                         */
    EXC_SILU_MUL   = 10, /* out = gate (in place), P a0 up, a1 n                           */
    EXC_VEC_ADD    = 11, /* out = dst (in place), P a0 src, a1 n                           */
    EXC_DOT        = 12, /* P a0 a, P a1 b, a2 n -> f32                                    */
    EXC_SAXPY      = 13, /* out = dst (in place), P a0 src, a1 n, a2 alpha bits            */
    EXC_ARGMAX     = 14, /* P a0 x, a1 n -> u64                                             */
    EXC_SAMPLE     = 15, /* P a0 logits, a1 n, a2 temp bits, a3 topp bits;
                            out: u64 index, u64 rng (in place: the seed), probs[n]        */
    EXC_EXPF       = 16, /* P a0 x[8] -> 8 f32 (8 lanes)                                    */
    EXC_SINCOS     = 17, /* a0 f64 bits -> sin, cos f64                                     */
    EXC_LOG64      = 18, /* a0 f64 bits -> f64                                              */
    EXC_EXP64      = 19, /* a0 f64 bits -> f64                                              */
    /* Gated DeltaNet (Qwen3.5) */
    EXC_CONV4      = 20, /* out = x[n] then state[3][n] (both in place), P a0 w[4][n], a1 n  */
    EXC_DN_HEAD    = 21, /* out = S[128][128] (in place) then o[128]; P a0 q, P a1 k, P a2 v,
                            a3 dec bits, a4 beta bits                                     */
    EXC_DN_GATE    = 22, /* a0 a, a1 dt_bias, a2 neg_exp_a, a3 b (f32 bits) -> dec, beta f32 */
    EXC_L2NORM     = 23, /* out = x[a0] (in place), a1 1: then times a2 (f32 bits)          */
    EXC_SIGMOID_MUL = 24, /* out = dst (in place), P a0 gate, a1 n                          */
    EXC_CERT       = 29, /* the start-up kernel selection with exact output asked for
                            (certification, docs/EXACT.md): x86: a0 = matmul_isa_init
                            mode -> its result (-2: refused); arm64: a0 forced Q8 id
                            or -1, a1 forced Q4 id or -1, P a2 MIDR string (0: none),
                            a3 threads, a4 q8_exact -> rc (-2: refused), Q8 id, Q4
                            id, why (q8_sel_why)                                     */
    EXC_SELECT     = 30, /* family-specific kernel selection, not a golden record:
                            x86: a0 = matmul_isa_init mode (0 auto, 1 AVX2, 2 VNNI without
                            AMX), a1 = flags to force (bit 0: g_cpu_intel = a2, bit 1:
                            g_q8v1_paired = a3, bit 2: g_q4kv1_dense = a4, bit 3:
                            g_q8vnni1 = a5): the start-up choices of other CPUs;
                            arm64 run-time selection build: a0 = Q8 kernel id, a1 = Q4
                            kernel id (q8sel.inc), a2 = 1 to use the Q6_K kernel of the
                            Q4 kernel's family on its own layout (q6_kdesc), a3 = 1
                            to register each matrix as the loader does (the
                            kernel's own copy) instead of repacking it per call;
                            -> u64 status (x86: matmul_isa_init's bits; arm64: 0, or
                            -1 when the kernel cannot run on this CPU)              */
    EXC_NOPS       = 31
};

#endif
