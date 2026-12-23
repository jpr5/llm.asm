// ============================================================================
// kx_a64.s -- the arm64 family's hook into the exact-contract golden suite
// (docs/EXACT.md, tests/exact/exc_proto.h). Static, zero libc. Same records
// and outputs as tests/exact/drv/kx_x86.asm. Linked against the run-time
// selection build's matmul.o (the kernels the default binary's exact mode
// runs; EXC_SELECT forces one Q8 and one Q4 kernel, as --kernel /
// --q4-kernel do) or against the A64_EXACT=1 build's (EXC_SELECT then does
// nothing; its Q6_K kernel reads the 4-row copy, which the driver writes for
// each Q6_K record as the loader does: mm_q6_copy). Interleaved kernels repack each matrix per call (q8sel.inc's
// test mode); EXC_SELECT a2 = 1 also gives Q6_K rows the Q6_K kernel of the
// selected Q4 family on its own copy (q6_kdesc: q4il -> q6i_range on
// q6_repack_rows' 4-row layout), which the test mode alone would not.
// Exit codes: 0 ok, 2 bad op, 4 input too large.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .equ    IN_MAX, (192 * 1024 * 1024)
        .equ    R_OUTOFF, 16
        .equ    R_OUTLEN, 24
        .equ    A0, 32
        .equ    A1, 40
        .equ    A2, 48
        .equ    A3, 56
        .equ    A4, 64
        .equ    A5, 72
        .equ    A6, 80
        .equ    A7, 88
        .equ    A8, 96
        .equ    AT_HWCAP2, 26
        .equ    NOPS, 31
        .equ    Q6COPY_MAX, (8 * 1024 * 1024)

.macro  P reg, field
        ldr     \reg, [x19, #\field]
        add     \reg, \reg, x19
.endm
.macro  OUTP reg
        ldr     \reg, [x19, #R_OUTOFF]
        add     \reg, \reg, x19
.endm
.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

        // run-time selection build only (absent from the A64_EXACT=1 object)
        .weak   q8_kernel_test, q4_kernel_test, q8b_pf_q4
        .weak   q6i_range, q6i_range_x, q6_repack_rows
        .weak   q8_miss_fn, q8_hit_fn, q8_miss_xfn, q8_hit_xfn, q4_sel_id
        .weak   q8_rt_init, q8_sel_why, q8_sel_id, q8_exact
        // the one-mode exact build: its Q6_K kernel reads the 4-row copy
        .weak   mm_q6_copy

        .text
        .global _start
_start:
        ldr     x9, =mm_q6_copy                 // a build whose Q6_K kernel reads the
        cbz     x9, 1f                          // 4-row copy: Q6_K records get one
        ldr     x9, [x9]                        // (set_wtype)
        ADDR    x10, g_q6own
        str     x9, [x10]
1:
        mov     x0, sp                          // auxv: HWCAP2 for il8mmla
        ldr     x9, [x0]
        add     x10, x0, #8
        add     x10, x10, x9, lsl #3
        add     x10, x10, #8
1:      ldr     x11, [x10], #8
        cbnz    x11, 1b
        mov     x12, #0
2:      ldp     x11, x13, [x10], #16
        cbz     x11, 3f
        cmp     x11, #AT_HWCAP2
        b.ne    2b
        mov     x12, x13
3:      ADDR    x9, g_hwcap2
        str     x12, [x9]
        ADDR    x9, q4kb_off                    // exact mode: no per-256 Q4_K chunks
        mov     x10, #1
        str     x10, [x9]

        ADDR    x20, inbuf
        mov     x21, #0
4:      mov     x0, #0
        add     x1, x20, x21
        movz    x2, #(IN_MAX >> 16), lsl #16
        sub     x2, x2, x21
        cbz     x2, L_too_big
        mov     x8, #SYS_read
        svc     #0
        cmn     x0, #4
        b.eq    4b
        cmp     x0, #0
        b.le    5f
        add     x21, x21, x0
        b       4b
5:      add     x21, x20, x21
L_rec:
        cmp     x20, x21
        b.hs    L_end
        mov     x19, x20
        ldr     x9, [x19]
        cmp     x9, #NOPS
        b.hs    L_bad
        ADDR    x10, jt
        ldr     x9, [x10, x9, lsl #3]
        br      x9
L_after:
        ldr     x2, [x19, #R_OUTLEN]
        cbz     x2, 6f
        mov     x0, #1
        OUTP    x1
        bl      sys_write_all
6:      ldr     x9, [x19, #8]
        add     x20, x20, x9
        b       L_rec
L_end:
        mov     x0, #0
        bl      sys_exit_group
L_bad:
        mov     x0, #2
        bl      sys_exit_group
L_too_big:
        mov     x0, #4
        bl      sys_exit_group

// copy(x0 dst, x1 src, x2 n)
copy:
        cbz     x2, 2f
1:      ldrb    w9, [x1], #1
        strb    w9, [x0], #1
        subs    x2, x2, #1
        b.ne    1b
2:      ret

// set_wtype(x0 = protocol weight type, x1 = W, x2 = K, x3 = M): fp16 flag and
// q8_wtype as the transformer sets them; Q6_K rows at g_q6w (or, with
// EXC_SELECT's Q6_K copy, q6_repack_rows' layout of them in q6copy)
set_wtype:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x22, x23, [sp, #16]
        str     x24, [sp, #32]
        mov     x22, x0
        cmp     x22, #3
        b.ne    1f
        ADDR    x9, g_q6w
        str     x1, [x9]
        ADDR    x9, g_q6nq8
        mov     x10, #1
        str     x10, [x9]
        ADDR    x9, g_q6own
        ldr     x9, [x9]
        cbz     x9, 1f
        mov     x0, x1                          // W
        mov     x1, #0
        mov     x4, x2                          // K
        mov     x2, x3                          // rows
        mov     x3, x4
        ADDR    x4, q6copy
        mov     x5, #0
        bl      q6_repack_rows
        ADDR    x9, g_q6w
        ADDR    x10, q6copy
        str     x10, [x9]
1:      cmp     x22, #4
        cset    x0, ne                          // fp16 scales unless type 4
        bl      matmul_set_fp16
        cmp     x22, #4
        csel    x0, x22, xzr, ne
        bl      matmul_set_wq4
        ldr     x24, [sp, #32]
        ldp     x22, x23, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// maybe_register: with EXC_SELECT a3 = 1, the matrix of the record at x19
// goes into the copy table as the loader puts every Q8_0 / Q4_0 / Q4_K
// matrix there (q8_layout / q8_register), so the selected kernel runs on its
// own layout (the hit path), not the test mode's per-call repack
maybe_register:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, g_register
        ldr     x9, [x9]
        cbz     x9, 1f
        ldr     x3, [x19, #A0]
        cmp     x3, #2
        b.hi    1f
        P       x0, A1
        ldr     x1, [x19, #A6]
        ldr     x2, [x19, #A3]
        bl      q8_register
1:      ldp     x29, x30, [sp], #16
        ret

// ------------------------------------------------------------------- ops --
h_quant:
        P       x0, A0
        ldr     x1, [x19, #A1]
        bl      quantize_x_q8_0
        ldr     x22, [x19, #A1]
        OUTP    x0
        ADDR    x1, q8_xq
        mov     x2, x22
        bl      copy
        OUTP    x0
        add     x0, x0, x22
        ADDR    x1, q8_xs
        lsr     x2, x22, #3
        bl      copy
        OUTP    x0
        add     x0, x0, x22
        add     x0, x0, x22, lsr #3
        ADDR    x1, q8_xsum
        lsr     x2, x22, #3
        bl      copy
        b       L_after

h_matvec:                                       // tp_matmul_q8_0's order: quantize, then rows
        ldr     x0, [x19, #A0]
        P       x1, A1
        ldr     x2, [x19, #A3]
        ldr     x3, [x19, #A6]
        bl      set_wtype
        bl      maybe_register
        P       x0, A2
        ldr     x1, [x19, #A3]
        bl      quantize_x_q8_0
        P       x0, A1
        P       x1, A2
        OUTP    x2
        ldr     x3, [x19, #A3]
        ldr     x4, [x19, #A4]
        ldr     x5, [x19, #A5]
        bl      matmul_q8_0_range
        mov     x0, #0
        bl      matmul_set_wq4
        b       L_after

h_batch:                                        // tfb: q8b_quant per vector, one matmul
        ldr     x0, [x19, #A0]
        P       x1, A1
        ldr     x2, [x19, #A3]
        ldr     x3, [x19, #A6]
        bl      set_wtype
        bl      maybe_register
        ldr     x0, [x19, #A8]                  // a model with Q4 matrices (pf_q4_sel)
        cbz     x0, 1f
        ldr     x9, =q8b_pf_q4
        cbz     x9, 1f
        bl      q8b_pf_q4
1:      mov     x22, #0
2:      ldr     x9, [x19, #A7]
        cmp     x22, x9
        b.hs    3f
        ldr     x1, [x19, #A3]
        P       x0, A2
        mul     x9, x22, x1
        add     x0, x0, x9, lsl #2
        mov     x2, x22
        ldr     x3, [x19, #A7]
        bl      q8b_quant
        OUTP    x9                              // q8b_out[s] = out + s * M
        ldr     x10, [x19, #A6]
        mul     x10, x10, x22
        add     x9, x9, x10, lsl #2
        ADDR    x10, q8b_out
        str     x9, [x10, x22, lsl #3]
        add     x22, x22, #1
        b       2b
3:      ldr     x9, [x19, #A7]
        ADDR    x10, q8b_n
        str     x9, [x10]
        P       x0, A1
        mov     x1, #0
        OUTP    x2
        ldr     x3, [x19, #A3]
        ldr     x4, [x19, #A4]
        ldr     x5, [x19, #A5]
        bl      matmul_q8_0_range
        ADDR    x10, q8b_n
        str     xzr, [x10]
        mov     x0, #0
        bl      matmul_set_wq4
        b       L_after

h_dequant:
        ldr     x0, [x19, #A0]
        mov     x1, #0
        bl      set_wtype
        mov     x0, #0
        bl      matmul_set_wq4
        P       x0, A1
        OUTP    x1
        ldr     x2, [x19, #A2]
        ldr     x9, [x19, #A0]
        cmp     x9, #1
        b.eq    1f
        bl      dequant_row_q8_0
        b       L_after
1:      bl      dequant_row_q4_0
        b       L_after

h_rms:
        OUTP    x0
        P       x1, A0
        P       x2, A1
        ldr     x3, [x19, #A2]
        ldr     s0, [x19, #A3]
        bl      rmsnorm_avx2
        b       L_after
h_freqs:
        OUTP    x0
        ldr     x1, [x19, #A0]
        ldr     s0, [x19, #A1]
        bl      init_rope_freqs
        b       L_after
h_ropecs:
        OUTP    x0
        ldr     x3, [x19, #A1]
        add     x1, x0, x3, lsl #2
        P       x2, A0
        ldr     x4, [x19, #A2]
        bl      compute_rope_cs
        b       L_after
h_ropeapply:
        OUTP    x0
        P       x1, A0
        P       x2, A1
        ldr     x3, [x19, #A2]
        ldr     x4, [x19, #A3]
        bl      rope_apply_avx2
        b       L_after
h_softmax:
        OUTP    x0
        ldr     x1, [x19, #A0]
        add     x2, x0, x1, lsl #2
        bl      softmax_ml_avx2
        b       L_after
h_silu:
        OUTP    x0
        P       x1, A0
        ldr     x2, [x19, #A1]
        bl      silu_mul_avx2
        b       L_after
h_vecadd:
        OUTP    x0
        P       x1, A0
        ldr     x2, [x19, #A1]
        bl      vec_add_avx2
        b       L_after
h_dot:
        P       x0, A0
        P       x1, A1
        ldr     x2, [x19, #A2]
        bl      dot_f32_avx2
        OUTP    x9
        str     s0, [x9]
        b       L_after
h_saxpy:
        OUTP    x0
        P       x1, A0
        ldr     x2, [x19, #A1]
        ldr     s0, [x19, #A2]
        bl      saxpy_f32_avx2
        b       L_after
h_argmax:
        P       x0, A0
        ldr     x1, [x19, #A1]
        bl      argmax_f32
        OUTP    x9
        str     x0, [x9]
        b       L_after
h_sample:
        P       x0, A0
        OUTP    x1
        add     x1, x1, #16
        ldr     x2, [x19, #A1]
        ldr     s0, [x19, #A2]
        ldr     s1, [x19, #A3]
        OUTP    x3
        add     x3, x3, #8
        bl      sample_top_p
        OUTP    x9
        str     x0, [x9]
        b       L_after
h_expf:
        P       x9, A0
        ldp     q0, q1, [x9]
        bl      fast_expf_avx2
        OUTP    x9
        stp     q0, q1, [x9]
        b       L_after
h_sincos:
        ldr     d0, [x19, #A0]
        bl      fast_sincos_f64
        OUTP    x9
        stp     d0, d1, [x9]
        b       L_after
h_log:
        ldr     d0, [x19, #A0]
        bl      log_f64
        OUTP    x9
        str     d0, [x9]
        b       L_after
h_exp:
        ldr     d0, [x19, #A0]
        bl      exp_f64
        OUTP    x9
        str     d0, [x9]
        b       L_after

// Gated DeltaNet (Qwen3.5): the engine's conv4_step_avx2, deltanet_head_avx2
// and sigmoid_mul_avx2; the head's decay / write strength and the q / k
// l2norm as deltanet_heads_range and l2norm128 compose them (exp_f64,
// log_f64, dot_f32_avx2, scale_f32_avx2)
h_conv4:
        OUTP    x0                              // x, then the history
        ldr     x3, [x19, #A1]
        add     x1, x0, x3, lsl #2
        P       x2, A0
        bl      conv4_step_avx2
        b       L_after
h_dnhead:
        OUTP    x0                              // S, then o
        P       x1, A0
        P       x2, A1
        P       x3, A2
        add     x4, x0, #16, lsl #12            // o = S + 65536
        ADDR    x5, dn_delta
        ldr     s0, [x19, #A3]
        ldr     s1, [x19, #A4]
        bl      deltanet_head_avx2
        b       L_after
h_dngate:
        ldr     s0, [x19, #A0]
        fcvt    d0, s0
        ldr     s1, [x19, #A1]
        fcvt    d1, s1
        fadd    d0, d0, d1                      // sp
        fmov    d1, #20.0
        fcmp    d0, d1
        b.gt    1f
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        bl      log_f64
1:      ldr     s1, [x19, #A2]
        fcvt    d1, s1
        fmul    d0, d0, d1                      // g
        bl      exp_f64
        fcvt    s0, d0
        mov     w9, #0x1F800000                 // below 2^-64: 0
        fmov    s2, w9
        movi    d3, #0
        fcmp    s0, s2
        fcsel   s0, s3, s0, mi
        OUTP    x9
        str     s0, [x9]                        // dec
        ldr     s0, [x19, #A3]
        fcvt    d0, s0
        fneg    d0, d0
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fdiv    d1, d1, d0
        fcvt    s1, d1
        mov     w9, #0x1F800000                 // below 2^-64: 0
        fmov    s2, w9
        movi    d3, #0
        fcmp    s1, s2
        fcsel   s1, s3, s1, mi
        OUTP    x9
        str     s1, [x9, #4]                    // beta
        b       L_after
h_l2norm:
        OUTP    x0
        mov     x1, x0
        ldr     x2, [x19, #A0]
        bl      dot_f32_avx2
        ADDR    x9, t_l2eps
        ldr     s1, [x9]
        fadd    s0, s0, s1
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s0, s1, s0
        OUTP    x0
        ldr     x1, [x19, #A0]
        bl      scale_f32_avx2
        ldr     x9, [x19, #A1]
        cbz     x9, L_after
        OUTP    x0
        ldr     x1, [x19, #A0]
        ldr     s0, [x19, #A2]
        bl      scale_f32_avx2
        b       L_after
h_sigmoid:
        OUTP    x0
        P       x1, A0
        ldr     x2, [x19, #A1]
        bl      sigmoid_mul_avx2
        b       L_after

// EXC_SELECT: a0 Q8 kernel id, a1 Q4 kernel id, a2 1: Q6_K kernel of the Q4
// family on its own copy, a3 1: register every matrix (maybe_register). Status 0, or -1: not on this CPU (il8mmla without
// i8mm) or not this build.
h_select:
        mov     x22, #0
        ldr     x9, =q8_kernel_test
        cbz     x9, 9f                          // A64_EXACT=1 build: nothing to select
        ADDR    x9, g_hwcap2
        ldr     x0, [x9]
        ldr     x1, [x19, #A0]
        bl      q8_kernel_test
        cbnz    x0, 8f
        ldr     x0, [x19, #A1]
        bl      q4_kernel_test
        cbnz    x0, 8f
        ldr     x9, [x19, #A3]
        ADDR    x10, g_register
        str     x9, [x10]
        ldr     x9, [x19, #A2]
        cbz     x9, 9f
        ADDR    x9, q4_sel_id                   // q6_kdesc: q4r1 -> q6v_range (as set),
        ldr     x9, [x9]                        // q4il -> q6i_range on q6_repack_rows' copy
        cmp     x9, #1
        b.ne    9f
        ADDR    x10, q6i_range
        ADDR    x11, q6i_range_x
        ADDR    x9, q8_hit_fn
        str     x10, [x9, #24]
        ADDR    x9, q8_miss_fn
        str     x10, [x9, #24]
        ADDR    x9, q8_hit_xfn
        str     x11, [x9, #24]
        ADDR    x9, q8_miss_xfn
        str     x11, [x9, #24]
        ADDR    x9, g_q6own
        mov     x10, #1
        str     x10, [x9]
        b       9f
8:      mov     x22, #-1
9:      OUTP    x9
        str     x22, [x9]
        b       L_after

// EXC_CERT: the engine's start-up selection with exact output asked for or
// not: q8_exact = a4, q8_rt_init(hwcap2, a3 threads, a0 forced Q8 id or -1,
// P a2 MIDR string (a2 = 0: none), a1 forced Q4 id or -1, 0) -> rc, Q8 id,
// Q4 id, why (q8_sel_why)
h_cert:
        ldr     x9, =q8_rt_init
        cbz     x9, 1f
        ldr     x9, [x19, #A4]
        ADDR    x10, q8_exact
        str     x9, [x10]
        ADDR    x9, g_hwcap2
        ldr     x0, [x9]
        ldr     x1, [x19, #A3]
        ldr     x2, [x19, #A0]
        ldr     x3, [x19, #A2]
        cbz     x3, 2f
        add     x3, x3, x19
2:      ldr     x4, [x19, #A1]
        mov     x5, #0
        bl      q8_rt_init
        OUTP    x9
        str     x0, [x9]
        ADDR    x10, q8_sel_id
        ldr     x10, [x10]
        str     x10, [x9, #8]
        ADDR    x10, q4_sel_id
        ldr     x10, [x10]
        str     x10, [x9, #16]
        bl      q8_sel_why
        OUTP    x9
        str     x0, [x9, #24]
        b       L_after
1:      OUTP    x9
        mov     x10, #-3                        // no run-time selection in this build
        str     x10, [x9]
        b       L_after

        .section .rodata
        .balign 8
jt:
        .quad   L_bad, h_quant, h_matvec, h_batch, h_dequant, h_rms, h_freqs, h_ropecs     // 0-7
        .quad   h_ropeapply, h_softmax, h_silu, h_vecadd, h_dot, h_saxpy, h_argmax, h_sample // 8-15
        .quad   h_expf, h_sincos, h_log, h_exp                                             // 16-19
        .quad   h_conv4, h_dnhead, h_dngate, h_l2norm, h_sigmoid                         // 20-24
        .quad   L_bad, L_bad, L_bad, L_bad, h_cert                                         // 25-29
        .quad   h_select                                                                   // 30
        .if     (. - jt) / 8 - NOPS
        .error  "jump table size != NOPS"
        .endif

        .balign 4
t_l2eps:   .float  1.0e-6                       // l2norm128's epsilon

        .bss
        .balign 8
g_hwcap2:  .skip   8
dn_delta:  .skip   512
g_q6own:   .skip   8
g_register: .skip  8
        .balign 64
q6copy:    .skip   Q6COPY_MAX
        .balign 64
inbuf:     .skip   IN_MAX
