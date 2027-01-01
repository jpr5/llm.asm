; ============================================================================
; kernels/sm86/ops_pack.asm - the sm86 kernel pack of the op runtime
; (runtime/ops; GA10x, and AD10x runs the same SASS): one table, op x weight
; type (x condition) -> kernel + launch shape (runtime/ops/ops.inc PE_*), and
; the device layout of each weight type (PL_*).
;
; Its kernels are the dense image's (kernels/sm86/dense, kernels_sm86.o, as
; the Makefile builds it: -DQ4K_VEC -DQ4K_COMPACT): embeddings, norms, the
; Q8_1 / Q8 quantizers, the decode GEMVs (k_mv_q4k_c4 / _v4, k_mv_q6k_w4,
; k_matvec_q6_k_q8_1_4w), the fused decode attention, the batched prefill
; kernels, the int8 IMMA K-quant GEMMs on the repacked rows
; (pack_prefill_gemm_tab) with their block sums and stream-K fixup, the FP16
; HMMA GEMMs, argmax. The rows are the dense engine's choices (gpu_model.asm,
; asm-llm-gpu --kv-fp16): a Qwen3 file records the launches that engine
; makes, with the same arguments.
;
; TIE on top: the Qwen3.5 family's rows (qwen35_rows.inc, qwen35_args.inc:
; kernels/sm86/qwen35-moe's kernels, q35_*), Qwen4's (qwen4_rows.inc,
; qwen4_args.inc, qwen4_kernels.inc), exact mode's rows (exact_rows.inc,
; exact_args.inc) and their kernels (exact_code.inc), each behind the pack_*
; hooks below.
;
; Device layouts (the dense engine's, gguf_loader.asm pack_q4k_row with
; Q4K_COMPACT, pack_q6k_row):
;   Q4_K row: 128 nb nibble bytes | 32 nb group bytes (per 64 weights: f16 d,
;             f16 dmin, sc_lo, sc_hi, m_lo, m_hi) | 16 nb GGUF headers
;   Q6_K row: 192 nb ql|qh | 16 nb int8 scales | 2 nb f16 d, padded to 32
; ============================================================================
bits 64
default rel

%include "ops.inc"
%include "cards.inc"
%include "ran.inc"
extern g_card

%define F32_ZERO                0x00000000
%define F32_MAGIC_B0            0x4b000000
%define F32_NEG_MAGIC_B0        0xcb000000
%define F32_MAGIC_B1            0x47000000
%define F32_NEG_MAGIC_B1        0xc7000000

extern k_embed_q4_k, k_embed_q6_k, k_embed_batch_q4_k, k_embed_batch_q6_k
extern k_rmsnorm, k_rmsnorm_q8_1, k_quant_q8_1_vec
extern k_mv_q4k_c4, k_mv_q4k_v4, k_mv_q6k_w4, k_matvec_q6_k_q8_1_4w
extern k_fused_qk_rope_gqa_f16, k_swiglu_vec
extern k_rmsnorm_batch_outf16, k_rmsnorm_quant_q8_batch, k_quant_q8_batch
extern k_gemm_q4_k_hmma_sm86, k_gemm_q6_k_hmma_sm86
extern k_gemm_q4_k_hmma_64x128, k_gemm_q6_k_hmma_64x128
extern k_qk_norm_rope_kv_batch_f16
extern k_causal_gqa_batch_f16, k_causal_gqa_hmma_batch_f16
extern k_causal_gqa_batch_f16_outf16, k_causal_gqa_hmma_batch_f16_outf16
extern k_gemm_kq4_imma_64x128, k_gemm_kq6_imma_64x128, k_q8_sums_batch
extern k_swiglu_quant_q8_batch, pack_prefill_gemm_tab, pack_prefill_gemm_n
extern k_swiglu_batch_outf16, k_copy_last_x
extern sass_kernels_start, sass_kernels_end
extern ops_qmd, ops_qmd_x, enc_kernel_va, enc_slot, ops_ctx, ops_short

global pack_table, pack_table_end, pack_layouts, pack_layouts_end
global pack_images, pack_images_end, pack_name, pack_bpad
global pack_hold_ops, pack_regime, pack_state, pack_out_tok, pack_forms, pack_derive
global pack_tail_batch, pack_ctx_max
extern q35_sass_begin, q35_sass_end
extern ma_sass_kernels_start, ma_sass_kernels_end, ma_k_gemv_f32_4w, ma_sass_moe_end

%define QMD_DW11_SYSMEMBAR 0x44010000

; ---------------------------------------------------------------------------
; The table: ROW op, wt, layout, B class, family, in_fmt, out_fmt, cond,
; predicate, fused op, kernel, regs, smem, block, slots, args, shape, carveout,
; prefetch. Order matters: the first match wins. Rows of family 0 serve
; every family; a family's own rows (its numerics: the kernels its reference
; engine runs) come before them.
; ---------------------------------------------------------------------------
%ifdef SASS_SM120
%include "sm120_absent.inc"
extern pack_absent, card120_has
; CARD what: ZF clear: this card takes it by itself (runtime/ops/cards120.inc).  Keeps the registers
%macro CARD 1
    push rdx
    mov edx,%1
    call card120_has
    pop rdx
%endmacro
%define X_NO_KEEP                       ; (k_x_attn_bk*: no card of that kind has run them)
; the kind in the table of cards that have run a file (runtime/ops/ran.inc)
%ifdef SASS_SM90
%define KIND_120    3
%else
%define KIND_120    2
%endif
%endif
; a launch slot's size (the encoder's SLOT_BYTES): a row of several
; launches writes the n-th at its first slot + n * QSLOT
%ifdef SASS_SM120
%define QSLOT 2048
%else
%define QSLOT 1024
%endif
%macro ROW 19
%ifndef SM86ONLY_%[%11]
    dd %1, %2, %6, %7, PM_FAST, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endif
%endmacro
%define ONE PB_ONE
%define MANY PB_MANY
%define ANY PB_ANY
%define LP LAY_PACK
%define LA LAY_ANY
%include "tie_rows.inc"
%include "exact_gemml_defs.inc"

section .data
align 8
pack_table:
%ifdef SASS_SM120
%include "read120_rows.inc"
; Qwen3.5's Q4_K matrices for one token: a warp with whole rows, read in one piece (gemv120.inc)
ROW OP_MATMUL, WT_Q4_K, LAY_GGUF, ONE, FAM_QWEN35, FMT_Q8_1, FMT_F32, PC_ANY, p_fg_file, 0, k_fg_q4kp, 110, 0x400, 128, 1, a_fg_file, 0, 9, 4096
ROW OP_NORM, WT_NONE, LAY_ANY, ONE, FAM_QWEN35, FMT_F32, FMT_F32|FMT_Q8_1, PC_ANY, p_fg_norm, 0, k_fg_norm, 40, 0x400, 1024, 1, a_fg_norm, 0, 9, 4096
ROW OP_FFN_GLU, WT_Q4_K, LAY_GGUF, ONE, FAM_QWEN35, FMT_Q8_1, FMT_F32|FMT_Q8_1, PC_ANY, p_fg_glu, 0, k_fg_q4kp, 110, 0x400, 128, 1, a_fg_glu, 0, 9, 4096
; Qwen3.5's and 3.6's experts of a prompt with moe_fast.inc's kernels, all of moe_lists_args.inc's launches (down in Q4_K or Q5_K; the
; layers with Q6_K take moe120_rows.inc's): ahead of qwen35_rows.inc's
ROW OP_MOE_GLU, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_fx_q35, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0
; ... and Qwen4's, whose gates and ups are IQ4_XS; its experts of one token with exact mode's kernel for those
ROW OP_MOE_GLU, WT_IQ4_XS, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_fx_q35, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0
ROW OP_MOE_GLU, WT_Q5_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_fx_q35, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0
ROW OP_MOE_GLU, WT_IQ4_XS, LAY_GGUF, ONE, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_fx_q4_1, 0, k_x_gr_iq4xs, 112, 0x400, 128, 1, fx_q4_1, 0, 0, 0
%endif
%include "qwen4_rows.inc"
%ifndef SASS_SM120
%include "fast35n_rows.inc"
%elifdef OPS_SLOTS
%include "fast35n_rows.inc"
%endif
%include "qwen35_rows.inc"
; a whole activation row to another buffer (OPA_AUX = 1: tieops' logits dump)
BROW OP_LAST_ROW, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_x_dump, 0, k_x_copy, 16, 0x400, 256, 1, a_x_copy, 0, 0, 0
%ifndef SASS_SM120                      ; (not run on such a card)
%include "q5r_rows.inc"
%include "newx_rows.inc"
%include "slots35_rows.inc"
%include "heads_rows.inc"
%include "mamba_rows.inc"
%include "nmoe_rows.inc"
%include "gemma_rows.inc"
%include "gptoss_rows.inc"
%include "muse_rows.inc"
%include "ink_rows.inc"
%include "nemotron_rows.inc"
%else
%ifdef OPS_SLOTS
%include "slots120_rows.inc"
%include "slots35_rows.inc"
%endif
%include "long120_rows.inc"
%include "moe_fast_rows.inc"
%include "moe120_rows.inc"
%include "nemo120_rows.inc"
%include "gemma120_rows.inc"
%ifdef OPS_SLOTS                        ; several requests: a Q6_K matrix that no tile fits, one token after another
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv_n, 0, k_x_gr_q6k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
%endif
%include "new120_rows.inc"
%include "heads120_rows.inc"
%endif
; ---- dense (the Qwen3 engine's kernels): decode, B = 1 ----
ROW OP_EMBED,  WT_Q4_K, LP, ONE, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_k256d, 0, k_embed_q4_k, 32, 0x400, 256, 1, a_embed, 0, 0, 0
; the Q6_K embeddings use R30: 40 registers (Qwen3-4B's token_embd is Q6_K)
ROW OP_EMBED,  WT_Q6_K, LP, ONE, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_k256d, 0, k_embed_q6_k, 40, 0x400, 256, 1, a_embed, 0, 0, 0
ROW OP_NORM,   WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_rmsnorm, 40, 0x400, 256, 1, a_norm, 0, 0, 0
ROW OP_NORM,   WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8_1, PC_ANY, 0, 0, k_rmsnorm_q8_1, 40, 0x400, 1024, 1, a_norm_q81, 0, 0, 0
ROW OP_QUANT,  WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_Q8_1, PC_ANY, 0, 0, k_quant_q8_1_vec, 32, 0x400, 256, 1, a_quant_q81, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_K_GE_4096, 0, 0, k_mv_q4k_c4, 88, 0x400, 128, 1, a_mv_kq, 0, 0, 0
%ifndef SASS_SM120
ROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, p_c4, 0, k_mv_q4k_c4, 88, 0x400, 128, 1, a_mv_kq, 0, 0, 0
%endif
ROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, 0, 0, k_mv_q4k_v4, 80, 0x400, 128, 1, a_mv_kq, 0, 0, 0
%ifdef SASS_SM120
; SM120: upstream's Blackwell build has neither vector GEMV above; its own,
; four warps a row, reads the first two planes of the same rows
; ... a warp with whole rows, read in one piece (gemv120.inc)
ROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, p_fg, 0, k_fg_q4k, 110, 0x400, 128, 1, a_fg_pack, 0, 0, 0
extern k_matvec_q4_k_q8_1_4w
ROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, 0, 0, k_matvec_q4_k_q8_1_4w, 48, 0x400, 128, 1, a_mv_kq, 0, 0, 0
; nor the qwen35 engine's GEMVs on the Q8_1 vector (q35_k_mv_q4kg, q35_k_mv_q5kg):
; one token takes the f32 ones the chunk rows use
extern q35_k_gemv_q4k_1w, q35_k_gemv_q5k_1w
ROW OP_MATMUL, WT_Q4_K, LAY_GGUF, ONE, FAM_QWEN35, FMT_F32, FMT_F32, PC_ANY, p_ldy_m, 0, q35_k_gemv_q4k_1w, 48, 0x400, 128, 1, q_gemv_q4k, 0, 9, 4096
ROW OP_MATMUL, WT_Q5_K, LP, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_k256, 0, q35_k_gemv_q5k_1w, 64, 0x400, 128, 1, q_gemv_q5k, 0, 9, 4096
ROW OP_MATMUL, WT_Q5_K, LAY_GGUF, ONE, FAM_QWEN35, FMT_F32, FMT_F32, PC_ANY, p_k256, 0, q35_k_gemv_q5k_1w, 64, 0x400, 128, 1, q_gemv_q5k, 0, 9, 4096
ROW OP_FFN_GLU, WT_Q4_K, LAY_GGUF, ONE, FAM_QWEN35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_gemv_q4k_1w, 48, 0x400, 128, 1, q_glu_small, 0, 9, 4096
%endif
ROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_KSB_EVEN, 0, 0, k_mv_q6k_w4, 72, 0x400, 128, 1, a_mv_kq, 0, 0, 0
%ifndef SASS_SM120
ROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, p_w6, 0, k_mv_q6k_w4, 72, 0x400, 128, 1, a_mv_kq, 0, 0, 0
%endif
ROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, 0, 0, k_matvec_q6_k_q8_1_4w, 48, 0x400, 128, 1, a_mv_kq, 0, 0, 0
; q/k norm + RoPE + KV store and the attention of one token: one kernel
%ifdef SASS_SM120
; SM120's FP16-cache attention runs a four-timestep loop in R40..R91 (the
; dense engine gives it 96 registers there)
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_attn_pair, OP_ATTENTION, k_fused_qk_rope_gqa_f16, 96, 0x2800, 512, 1, a_attn_fused, 0, 0, 0
%else
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_attn_pair, OP_ATTENTION, k_fused_qk_rope_gqa_f16, 48, 0x2800, 512, 1, a_attn_fused, 0, 0, 0
%endif
ROW OP_SWIGLU, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_in_place, 0, k_swiglu_vec, 24, 0x400, 256, 1, a_swiglu, 0, 0, 0
ROW OP_ARGMAX, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, 0, PC_ANY, 0, 0, k_x_argmax_p1, 32, 0x400, 256, 2, a_argmax, 0, 0, 0
; ---- dense: a prefill chunk, B > 1 ----
ROW OP_EMBED,  WT_Q4_K, LP, MANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_k256d, 0, k_embed_batch_q4_k, 32, 0x400, 256, 1, a_embed_b, s_gy_b, 0, 0
ROW OP_EMBED,  WT_Q6_K, LP, MANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_k256d, 0, k_embed_batch_q6_k, 40, 0x400, 256, 1, a_embed_b, s_gy_b, 0, 0
ROW OP_NORM,   WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, 0, 0, k_rmsnorm_batch_outf16, 64, 0x400, 256, 1, a_norm_f16p, s_gx_b, 0, 0
ROW OP_NORM,   WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_w256, 0, k_rmsnorm_quant_q8_batch, 40, 0x400, 256, 1, a_norm_q8b, s_gx_bpad, 0, 0
ROW OP_QUANT,  WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_w256, 0, k_quant_q8_batch, 32, 0x400, 256, 1, a_quant_q8b, s_gx_bpad, 0, 0
;  on Ada, the 128 x 128 tiles first (kq128_rows.inc)
%include "kq128_rows.inc"
; the projections as int8 IMMA GEMMs on the repacked rows (the dense
; engine's pack_prefill_gemm_tab: gpu_prefill_batch .pack), on
; FMT_Q8S rows (the Q8 rows' block sums first); the FP16 HMMA GEMMs below
; for a shape they do not take
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kqd, 0, k_gemm_kq4_imma_64x128, 128, 0x7C00, 256, 1, q_kq, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kqd, 0, k_gemm_kq6_imma_64x128, 128, 0x7C00, 256, 1, q_kq, 0, 0, 0
ROW OP_QUANT,  WT_NONE, LA, MANY, FAM_QWEN3, FMT_Q8, FMT_Q8S, PC_ANY, 0, 0, k_q8_sums_batch, 64, 0x400, 256, 1, a_q8_sums, s_gx_bpad, 0, 0
ROW OP_SWIGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_glu_rows, 0, k_swiglu_quant_q8_batch, 32, 0x400, 256, 1, a_swiglu_q8b, s_gx_bpad, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_F16P, FMT_F32, PC_ANY, p_k256_m64, 0, k_gemm_q4_k_hmma_sm86, 128, 0x4000, 128, 1, a_gemm_hmma, s_gemm_q4k, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_F16P, FMT_F32, PC_ANY, p_k256_m64, 0, k_gemm_q6_k_hmma_sm86, 128, 0x4000, 128, 1, a_gemm_hmma, s_gemm_q6k, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_rope_plain, 0, k_qk_norm_rope_kv_batch_f16, 40, 0x400, 32, 1, a_rope_b, s_gy_b, 0, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, p_head_128, 0, k_causal_gqa_batch_f16_outf16, 64, 0x4000, 256, 1, a_attn_b_f16p, s_attn_f16p, 0, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_head_128, 0, k_causal_gqa_batch_f16, 64, 0x4000, 256, 1, a_attn_b_q8, s_attn_q8, 0, 0
ROW OP_SWIGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, 0, 0, k_swiglu_batch_outf16, 32, 0x400, 256, 1, a_swiglu_b, s_gy_b, 0, 0
; the last row of a chunk (the head reads one row)
ROW OP_LAST_ROW, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_copy_last_x, 24, 0x400, 256, 1, a_last_row, 0, 0, 0
%include "exact_rows.inc"
%include "exact_q4_rows.inc"
%include "exact_q35_rows.inc"
%include "dense_rows.inc"
%ifndef SASS_SM120
; several requests at a time: a matrix that none of those tiles takes, by a token each
EROW OP_MATMUL, WT_Q8_0, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_sl_gr, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_sl_gr, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_sl_mv, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_sl_mv, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
%endif
; a prompt's rows where they go into the last layer: are they finite (runtime/ops/finite.inc)?  In every build: without a row nobody looks
BROW OP_FINITE, WT_NONE, LA, ANYB, 0, FMT_F32, 0, PC_ANY, p_x_fin, 0, k_x_fin, 16, 0x400, 256, 1, a_x_fin, 0, 0, 0
%include "mixes_rows.inc"
%ifdef OPS_MTP
%include "draft_rows.inc"
%endif
pack_table_end:

; ---------------------------------------------------------------------------
; Device layouts: wt, block elements, GGUF bytes, device bytes, row align,
; converter
; ---------------------------------------------------------------------------
align 8
pack_layouts:
    dd WT_Q4_K, 256, 144, 176, 16, 0
    dq cv_q4k
    dd WT_Q6_K, 256, 210, 210, 32, 0
    dq cv_q6k
    dd WT_F32, 1, 4, 4, 16, 0
    dq cv_copy
    dd WT_Q5_K, 256, 176, 176, 16, 0    ; the GGUF blocks (dense_args.inc)
    dq cv_q5k
    dd WT_Q8_0, 32, 34, 34, 16, 0       ; K int8, then K/32 fp16 (dense_args.inc)
    dq cv_q8
    dd WT_Q4_0, 64, 36, 36, 16, 0       ; codes, then K/32 fp16 (nmoe_args.inc): two blocks at once,
    dq cv_q40                           ; so a row of an odd number of them is refused
    dd WT_MXFP4, 64, 34, 34, 16, 0      ; nibbles, then scale bytes (gptoss_args.inc): the same
    dq cv_mxfp4
%ifndef SASS_SM120
    dd WT_NVFP4, 64, 36, 36, 16, 0      ; nibbles, then scale bytes (ink_args.inc)
    dq cv_nvfp4
%endif
    dd WT_Q5_0, 32, 22, 34, 16, WT_Q8_0 ; as Q8_0 rows (q5_conv.inc)
    dq cv_q50
    dd WT_Q5_1, 32, 24, 34, 16, WT_Q8_0 ; (rounded: the float route)
    dq cv_q51
    dd WT_BF16, 32, 64, 34, 16, WT_Q8_0 ; (the float route)
    dq cv_bf16q
    dd WT_EXPERTS | WT_Q4_K, 256, 144, 144, 16, WT_Q4_K   ; the file's blocks (k_x_gm_q4kg)
    dq cv_q4kb
%ifndef SASS_SM120
    dd WT_EXPERTS | WT_Q5_1, 64, 48, 48, 16, WT_Q5_1      ; the file's weights, for k_gm_tile_q51 (gemma_tile.inc)
    dq cv_q51r
    dd WT_EXPERTS | WT_Q6_K, 256, 210, 272, 16, WT_Q8_0  ; the others as Q8_0 rows
    dq cv_q6k80
    dd WT_EXPERTS | WT_Q5_K, 256, 176, 272, 16, WT_Q8_0
    dq cv_q5k80
    dd WT_EXPERTS | WT_BF16, 1, 2, 4, 16, WT_F32    ; (perm floats)
    dq cv_bf16f
%endif
pack_layouts_end:

; the code images the encoder uploads (start, end): the dense kernels
pack_images:
    dq sass_kernels_start, sass_kernels_end
    dq pack_code_start, pack_code_end   ; exact mode's kernels (exact_code.inc)
    dq q35_sass_begin, q35_sass_end     ; the qwen35 kernels (q35_*)
    dq ma_sass_kernels_start, ma_sass_kernels_end   ; the multi-arch kernels (ma_*)
    dq ma_k_gemv_f32_4w, ma_sass_moe_end            ; and its experts' (its kernels_moe)
    dq kq128_start, kq128_end           ; the 128 x 128 prompt GEMMs (kq128_code.inc)
pack_images_end:

%ifdef SASS_SM90
pack_name:      db "sm90", 0
%elifdef SASS_SM120
pack_name:      db "sm120", 0
%else
pack_name:      db "sm86", 0
%endif
align 4
; the ops whose producer the runtime holds until its consumer says which
; form it reads (a norm that can also write Q8_1, a chunk's attention or
; SwiGLU that can write the GEMM's input form)
pack_hold_ops:  dq (1 << OP_NORM) | (1 << OP_ATTENTION) | (1 << OP_SWIGLU) | (1 << OP_FFN_GLU) | (1 << OP_GEGLU) | (1 << OP_SGATE) | (1 << OP_RELU2)

section .text

; ---------------------------------------------------------------------------
; Argument writers: (rdi = cbuf0, rsi = OPA, rdx = OPS context, rcx = QMD)
; ---------------------------------------------------------------------------
%macro GRID 3                           ; x, y, z (registers or immediates)
    mov dword [rcx+12*4],%1
    mov word [rcx+13*4],%2
    mov word [rcx+14*4],%3
%endmacro

; ---------------------------------------------------------------------------
; Values the dense kernels take that follow from the op's shape: the GQA
; group, its pair factor and reciprocal, 1/dim, 1/head_dim (rsi = OPA,
; rdx = context; the qwen3 engine computed them once per model)
; ---------------------------------------------------------------------------
ctx_attn:
    push rax
    push rcx
    push rdx
    push r8
    mov r8,rdx
    mov eax,[rsi+ATA_NH]
    xor edx,edx
    div dword [rsi+ATA_NKV]
    mov [r8+OC_GQA_GROUP],eax
    mov ecx,2
    test eax,1
    jz .pair
    mov ecx,1
.pair:
    mov [r8+OC_GQA_PAIR],ecx
    mov ecx,eax
    lea eax,[rcx+65535]
    xor edx,edx
    div ecx
    mov [r8+OC_GQA_RECIP],eax
    mov eax,__float32__(1.0)
    movd xmm1,eax
    mov eax,[rsi+ATA_HDIM]
    cvtsi2ss xmm0,rax
    divss xmm1,xmm0
    movd [r8+OC_INV_HDIM],xmm1
    pop r8
    pop rdx
    pop rcx
    pop rax
    ret
ctx_norm:
    push rax
    mov eax,__float32__(1.0)
    movd xmm1,eax
    mov eax,[rsi+OPA_K]
    cvtsi2ss xmm0,rax
    divss xmm1,xmm0
    movd [rdx+OC_INV_DIM],xmm1
    pop rax
    ret

a_embed:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_K]
    shr eax,8
    GRID eax,1,1
    ret

a_embed_b:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_IDS]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_K]
    shr eax,8
    GRID eax,1,1
    ret

; k_rmsnorm: one CTA
a_norm:
    call ctx_norm
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+NRA_W]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x17c],eax
    mov eax,[rdx+OC_INV_DIM]
    mov [rdi+0x180],eax
    ret

a_norm_q81:
    call a_norm
    mov rax,[rdx+OC_Q81]
    mov [rdi+0x188],rax
    mov rax,[rdx+OC_Q81_DS]
    mov [rdi+0x190],rax
    mov eax,[rsi+OPA_K]
    add eax,1023
    shr eax,10
    GRID eax,1,1
    ret

a_quant_q81:
    mov rax,[rdx+OC_Q81]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q81_DS]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    ret

; Q4_K / Q6_K x Q8_1 GEMVs (k_mv_* and k_matvec_* share the constant bank)
a_mv_kq:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q81]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x180],eax
    mov eax,[rsi+OPA_ADD]
    mov [rdi+0x184],eax
    mov rax,[rdx+OC_Q81_DS]
    mov [rdi+0x188],rax
    mov eax,[rsi+OPA_M]
    GRID eax,1,1
    ret

; fused q/k norm + RoPE + KV store + GQA (FP16 KV)
a_attn:
    push rbx
    call ctx_attn
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax                 ; q
    mov ebx,[rsi+ATA_NH]
    imul ebx,[rsi+ATA_HDIM]
    lea rax,[rax+rbx*4]
    mov [rdi+0x170],rax                 ; k
    mov ebx,[rsi+ATA_NKV]
    imul ebx,[rsi+ATA_HDIM]
    lea rax,[rax+rbx*4]
    mov [rdi+0x178],rax                 ; v
    mov rax,[rsi+ATA_QNORM]
    mov [rdi+0x180],rax
    mov rax,[rsi+ATA_KNORM]
    mov [rdi+0x188],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x190],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x198],rax
    mov rax,[rsi+ATA_COS]
    mov [rdi+0x1a0],rax
    mov rax,[rsi+ATA_SIN]
    mov [rdi+0x1a8],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x1b0],rax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+0x1b8],eax
    mov eax,[rdx+OC_GQA_RECIP]
    mov [rdi+0x1bc],eax
    mov eax,[rsi+ATA_SCALE]
    mov [rdi+0x1c0],eax
    mov eax,[rsi+ATA_EPS]
    mov [rdi+0x1c4],eax
    mov eax,[rdx+OC_INV_HDIM]
    mov [rdi+0x1c8],eax
    mov eax,[rdx+OC_GQA_GROUP]
    mov [rdi+0x1cc],eax
    mov eax,[rsi+ATA_FLAGS]
    and eax,ATF_QKNORM
    mov [rdi+0x1d0],eax
    mov eax,[rsi+ATA_NH]
    GRID eax,1,1
    pop rbx
    ret

a_swiglu:
    mov rax,[rsi+OPA_IN_VA]             ; gate, in place
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x170],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    ret

; two launches: per-CTA maxima, then one warp -> state.out_tok
a_argmax:
    push rbx
    push r12
    push r13
    mov rbx,rdx
    mov r12,rcx
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OC_SCRATCH]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x170],eax
    GRID 64,1,1
    lea r13,[r12+QSLOT]                 ; the second slot
    mov rdi,r13
    lea rsi,[rel k_x_argmax_p2]         ; (exact_tail.inc: they say when a logit is not finite)
    mov edx,24
    mov ecx,0x400
    mov r8d,32
    call ops_qmd
    mov dword [r13+11*4],QMD_DW11_SYSMEMBAR
    mov rax,[rbx+OC_SCRATCH]
    mov [r13+256+0x160],rax
    mov rax,[rbx+OC_STATE]
    mov [r13+256+0x168],rax
    pop r13
    pop r12
    pop rbx
    ret

a_norm_f16p:
    call ctx_norm
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+NRA_W]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x180],eax
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x184],eax
    mov eax,[rdx+OC_INV_DIM]
    mov [rdi+0x188],eax
    ret

a_norm_q8b:
    call ctx_norm
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rsi+NRA_W]
    mov [rdi+0x178],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x180],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x188],eax
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x18c],eax
    mov eax,[rdx+OC_INV_DIM]
    mov [rdi+0x190],eax
    ret

; the block sums of the Q8 rows (the IMMA GEMMs' FMT_Q8S): one CTA per row
a_q8_sums:
    mov rax,[rdx+OC_Q8B_SS]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    shr eax,5
    mov [rdi+0x178],eax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x180],rax
    ret

; SwiGLU of gate|up rows (IN, LDY = 2 M) quantized for the down projection
a_swiglu_q8b:
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x180],eax
    ret

a_quant_q8b:
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x180],eax
    ret

; FP16 HMMA K-quant GEMM: X in packed FP16, grid by s_gemm_*
a_gemm_hmma:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x180],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x184],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x188],eax
    mov eax,[rsi+OPA_ADD]
    mov [rdi+0x18c],eax
    mov eax,[rsi+OPA_LDY]
    mov [rdi+0x190],eax
    mov dword [rdi+0x194],1
    mov eax,[rsi+OPA_M]
    shr eax,6
    GRID 1,ax,1
    ret

a_rope_b:
    push rbx
    call ctx_attn
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+ATA_QNORM]
    mov [rdi+0x168],rax
    mov rax,[rsi+ATA_KNORM]
    mov [rdi+0x170],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x178],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x180],rax
    mov rax,[rsi+ATA_COS]
    mov [rdi+0x188],rax
    mov rax,[rsi+ATA_SIN]
    mov [rdi+0x190],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x198],rax
    mov eax,[rsi+ATA_NH]
    add eax,[rsi+ATA_NKV]
    add eax,[rsi+ATA_NKV]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x1a0],eax                 ; q|k|v row
    mov eax,[rsi+ATA_NH]
    mov [rdi+0x1a4],eax
    mov eax,[rsi+ATA_NKV]
    mov [rdi+0x1a8],eax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+0x1ac],eax
    mov eax,[rsi+ATA_EPS]
    mov [rdi+0x1b0],eax
    mov eax,[rdx+OC_INV_HDIM]
    mov [rdi+0x1b4],eax
    mov eax,[rsi+ATA_FLAGS]
    and eax,ATF_QKNORM
    mov [rdi+0x1b8],eax
    mov eax,[rsi+ATA_NH]
    add eax,[rsi+ATA_NKV]
    GRID eax,1,1
    pop rbx
    ret

a_attn_b_common:
    call ctx_attn
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x178],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x180],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x188],rax
    mov eax,[rsi+ATA_NH]
    add eax,[rsi+ATA_NKV]
    add eax,[rsi+ATA_NKV]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x190],eax
    mov eax,[rsi+ATA_NH]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x194],eax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+0x198],eax
    mov eax,[rdx+OC_GQA_RECIP]
    mov [rdi+0x19c],eax
    mov eax,[rsi+ATA_SCALE]
    mov [rdi+0x1a0],eax
    mov eax,[rdx+OC_GQA_PAIR]
    mov [rdi+0x1a4],eax
    ; k_atk_*: the CTAs of a K/V head (two of its heads each, the last one
    ; when they are odd) and what divides by them
    push rcx
    push rdx
    mov eax,[rdx+OC_GQA_GROUP]
    mov [rdi+0x1b0],eax
    lea ecx,[rax+1]
    shr ecx,1
    mov [rdi+0x1ac],ecx
    lea eax,[rcx+65535]
    xor edx,edx
    div ecx
    mov [rdi+0x1a8],eax
    pop rdx
    pop rcx
    ret
a_attn_b_f16p:
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x160],rax
    mov qword [rdi+0x168],0
    jmp a_attn_b_common
a_attn_b_q8:
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x168],rax
    jmp a_attn_b_common

; SwiGLU of a chunk into packed FP16 (the down projection's input):
; IN = gate rows, IN2 = up rows, both LDY floats apart
a_swiglu_b:
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_M]
    add eax,1023
    shr eax,10
    GRID eax,1,1
    ret

a_last_row:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    cmp dword [rdx+OC_FAM],FAM_QWEN35   ; its state block holds the dense kernels' (B at +16)
    jne .r
    mov ecx,0x170
    jmp q3_state
.r: ret

; ---------------------------------------------------------------------------
; Shapes: (rdi = QMD in the chain, rsi = OPA, edx = B, rcx = OPS context),
; at each run of a batched graph
; ---------------------------------------------------------------------------
; pack_bpad(edi = B) -> eax: the padded token count the batched quantizers
; and IMMA tiles use (state +24)
pack_bpad:
    lea eax,[rdi+127]
    and eax,-128
    cmp edi,64
    ja .r
    mov eax,64
    cmp edi,32
    ja .r
    lea eax,[rdi+15]
    and eax,-16
.r: ret

s_gy_b:
    mov [rdi+13*4],dx
    ret
s_gx_b:
    mov [rdi+12*4],edx
    ret
s_gx_bpad:
    push rdi
    mov edi,edx
    call pack_bpad
    pop rdi
    mov [rdi+12*4],eax
    ret

; patch_kernel(rdi = QMD, rsi = kernel CPU address, edx = gx, ecx = gy,
; r8d = dw17, r9d = dw18, r10d = dw20): the dense gpu_model.asm's
; patch_qmd_kernel (program, prefetch address, grid, shared, block, regs);
; the prefetch size and SASS version bytes of dw51 are kept
patch_kernel:
    push rbx
    push r12
    mov rbx,rdi
    mov r12d,edx
    push rcx
    push r8
    push r9
    push r10
    mov rdi,rsi
    call enc_kernel_va
    pop r10
    pop r9
    pop r8
    pop rcx
    mov [rbx+48*4],eax
    mov rdx,rax
    shr rdx,32
    and edx,0x1ffff
    mov [rbx+49*4],edx
    mov rdx,rax
    shr rdx,8
    mov [rbx+8*4],edx
    shr rdx,32
    and edx,0x1ff
    mov eax,[rbx+51*4]
    and eax,~0x1ff
    or eax,edx
    mov [rbx+51*4],eax
    mov [rbx+12*4],r12d
    mov [rbx+13*4],ecx
    mov [rbx+17*4],r8d
    mov [rbx+18*4],r9d
    mov [rbx+20*4],r10d
    pop r12
    pop rbx
    ret

; HMMA K-quant GEMM tile per chunk (dense gpu_prefill_batch .p_gemm_kq):
; 64x64 tiles, or 64x128 when B > 64 and the 64x64 grid would hold at least
; 160 x 128 rows of tiles; grid y = M / 64
s_gemm_q4k:
    lea rax,[rel k_gemm_q4_k_hmma_sm86]
    lea r11,[rel k_gemm_q4_k_hmma_64x128]
    jmp s_gemm_hmma
s_gemm_q6k:
    lea rax,[rel k_gemm_q6_k_hmma_sm86]
    lea r11,[rel k_gemm_q6_k_hmma_64x128]
s_gemm_hmma:
    push rbx
    mov ebx,[rsi+OPA_M]
    lea ecx,[rdx+63]
    shr ecx,6                           ; bn
    mov r8d,0x34444000
    mov r9d,0x00800030
    cmp edx,64
    jbe .tile
    mov r10d,ebx
    imul r10d,ecx
    cmp r10d,160 * 128
    jb .tile
    mov rax,r11
    inc ecx
    shr ecx,1
    mov r8d,0x34448000
    mov r9d,0x01000030
.tile:
    mov rsi,rax
    mov edx,ecx                         ; gx
    mov ecx,ebx
    shr ecx,6                           ; gy
    mov r10d,0x00228001
    call patch_kernel
    pop rbx
    ret

; batched attention: the FP32 kernel up to 32 tokens, the HMMA one above
; (attn_kv.inc's where p_atk says so)
s_attn_f16p:
%ifndef SASS_SM120
    lea r11,[rel k_atk_f16p]
    call p_atk
    jc s_atk
%endif
    lea rax,[rel k_causal_gqa_batch_f16_outf16]
    lea r11,[rel k_causal_gqa_hmma_batch_f16_outf16]
    jmp s_attn
s_attn_q8:
%ifndef SASS_SM120
    lea r11,[rel k_atk_q8]
    call p_atk
    jc s_atk
%endif
    lea rax,[rel k_causal_gqa_batch_f16]
    lea r11,[rel k_causal_gqa_hmma_batch_f16]
s_attn:
    push rbx
    mov ebx,[rsi+ATA_NH]
    push rax
    push rdx
    mov eax,ebx
    xor edx,edx
    div dword [rcx+OC_GQA_PAIR]
    mov ebx,eax                         ; gx = heads / pair
    pop rdx
    pop rax
    cmp edx,32
    ja .hmma
    mov rsi,rax
    lea ecx,[rdx+3]
    shr ecx,2
    mov edx,ebx
    mov r8d,0x34444000
    mov r9d,0x01000030
    mov r10d,0x00224001
    call patch_kernel
    pop rbx
    ret
.hmma:
    mov rsi,r11
    lea ecx,[rdx+15]
    shr ecx,4
    mov edx,ebx
    mov r8d,0x34444000
    mov r9d,0x00400030
    mov r10d,0x00228001
    call patch_kernel
    pop rbx
    ret

%ifndef SASS_SM120
; p_atk(edx = B) -> carry: a chunk for attn_kv.inc's kernels, more than 32
; tokens, on Ada
p_atk:
    cmp edx,33
    jb .no
    push rax
    push rcx
    push r11
    call kh_sm89
    pop r11
    pop rcx
    cmp eax,1
    pop rax
    jne .no
    stc
    ret
.no:
    clc
    ret

; s_atk: r11 = k_atk_q8 / k_atk_f16p, a CTA for two heads of a K/V head by 16
; tokens: grid (n_kv ceil(g / 2), ceil(B / 16))
s_atk:
    push rbx
    mov ebx,[rcx+OC_GQA_GROUP]
    inc ebx
    shr ebx,1
    imul ebx,[rsi+ATA_NKV]
    lea ecx,[rdx+15]
    shr ecx,4
    mov edx,ebx
    mov rsi,r11
    mov r8d,0x34444000
    mov r9d,0x00400030
    mov r10d,0x0022A801                 ; 168 registers
    call patch_kernel
    pop rbx
    ret
%endif

; ---------------------------------------------------------------------------
; Layout converters: (rdi = device row, rsi = GGUF row, rdx = columns)
; ---------------------------------------------------------------------------
cv_copy:
    lea rcx,[rdx*4]
    rep movsb
    ret

; Q4_K: nibbles, then the four 8-byte groups of each super-block, then its
; 16-byte header (G3's plane for k_mv_q4k_c4)
cv_q4k:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdx
    shr r12,8                           ; nb
    mov r13,r12
    shl r13,7
    add r13,rdi                         ; groups plane
    imul r14,r12,160
    add r14,rdi                         ; header plane
    xor r15d,r15d
.blk:
    cmp r15,r12
    jae .done
    ; nibbles: block bytes 16..143
    mov r8,rdi
    mov r9,r15
    shl r9,7
    add r8,r9
    lea r9,[rsi+16]
    mov ecx,8
.nb:
    movdqu xmm0,[r9]
    movdqu [r8],xmm0
    add r9,16
    add r8,16
    dec ecx
    jnz .nb
    ; header copy
    movdqu xmm0,[rsi]
    movdqu [r14],xmm0
    add r14,16
    ; groups: get_scale_min_k4 of the 12 packed bytes at +4
    mov ebx,[rsi]                       ; f16 d | f16 dmin
    xor ecx,ecx                         ; j = 0..7
.sc:
    cmp ecx,4
    jae .hi
    movzx eax,byte [rsi+4+rcx]
    and eax,63                          ; sc
    movzx edx,byte [rsi+8+rcx]
    and edx,63                          ; m
    jmp .put
.hi:
    movzx eax,byte [rsi+8+rcx]          ; q[j+4]
    mov edx,eax
    and eax,0x0f
    shr edx,4
    movzx r8d,byte [rsi+4+rcx-4]        ; q[j-4]
    shr r8d,6
    shl r8d,4
    or eax,r8d
    movzx r8d,byte [rsi+4+rcx]          ; q[j]
    shr r8d,6
    shl r8d,4
    or edx,r8d
.put:
    ; group c = j / 2: {d|dmin, sc[2c], sc[2c+1], m[2c], m[2c+1]}
    mov r8d,ecx
    shr r8d,1
    lea r9,[r13+r8*8]
    mov [r9],ebx
    mov r10d,ecx
    and r10d,1
    mov [r9+4+r10],al
    mov [r9+6+r10],dl
    inc ecx
    cmp ecx,8
    jb .sc
    add r13,32
    add rsi,144
    inc r15
    jmp .blk
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Q6_K: ql|qh, then the scale plane, then the d plane, zero-padded to 32
cv_q6k:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdx
    shr r12,8                           ; nb
    imul r15,r12,210
    neg r15
    and r15d,31                         ; padding
    imul r13,r12,192
    add r13,rdi                         ; scales
    mov r14,r12
    shl r14,4
    add r14,r13                         ; d
.blk:
    test r12,r12
    jz .pad
    mov ecx,12
.cp:
    movdqu xmm0,[rsi]
    movdqu [rdi],xmm0
    add rsi,16
    add rdi,16
    dec ecx
    jnz .cp
    movdqu xmm0,[rsi]
    movdqu [r13],xmm0
    add r13,16
    movzx eax,word [rsi+16]
    mov [r14],ax
    add r14,2
    add rsi,18
    dec r12
    jmp .blk
.pad:
    mov rdi,r14
    mov ecx,r15d
    xor eax,eax
    rep stosb
    pop r15
    pop r14
    pop r13
    pop r12
    ret


; ---------------------------------------------------------------------------
; Predicates (rdi = OPA, rsi = OPS context, rdx = the next call of a fused
; row) -> eax 1 match
; ---------------------------------------------------------------------------
; the decode attention reads the q|k|v the RoPE row wrote, into its own output
; (no biases, pairs or gates: dense_rows.inc's rows take those)
p_attn_pair:
    xor eax,eax
    test dword [rdi+ATA_FLAGS],ATF_NOT_PLAIN
    jnz p_attn_pair_any.r
p_attn_pair_any:
    call p_head_128
    test eax,eax
    jz .r
    xor eax,eax
    test rdx,rdx
    jz .r
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    mov eax,1
.r: ret

; the dense IMMA GEMMs (gpu_model.asm pf_retarget: every projection whose
; class has a pack GEMM): 64-row tiles, 256-deep blocks, any chunk
p_kqd:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],63
    jnz .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,32768
    ja .r
    mov edx,[rdi+OPA_WT]
    call kq_entry
    test r11,r11
    jz .r
    mov rcx,[rdi+OPA_W]
    test ecx,[r11+68]
    jnz .r
    mov eax,1
.r: ret

; k_swiglu_quant_q8_batch: gate and up in one row of 2 M (LDY), up after gate
; (as many values as p_w256 asks for)
p_glu_rows:
    mov ecx,[rdi+OPA_M]
    mov eax,ecx
    add ecx,ecx
    cmp ecx,[rdi+OPA_LDY]
    je shape_w256
    xor eax,eax
    ret

; k_swiglu_vec writes its gate in place
p_in_place:
    xor eax,eax
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdi+OPA_IN]
    sete al
    ret

; the fused decode attention: the first call's q|k|v and auxiliaries, the
; second's output
a_attn_fused:
    mov rax,[r8+OPA_OUT_VA]
    mov [rsi+OPA_OUT_VA],rax
    jmp a_attn

; ---------------------------------------------------------------------------
; The IMMA K-quant GEMMs (the dense engine's gpu_prefill_batch pack GEMMs):
; the table entry of pack_prefill_gemm_tab for the weight type, the
; constant bank, stream-K, and the fixup launch the dense engine's graph
; always has (a grid of one CTA that does nothing without stream-K)
; ---------------------------------------------------------------------------
%define QA(o) (0x160 + (o))
%macro A64 2                            ; args offset, source (64-bit); r11
    mov r11,%2
    mov [rdi+QA(%1)],r11
%endmacro
%macro A32 2                            ; args offset, source (32-bit); r11
    mov r11d,%2
    mov [rdi+QA(%1)],r11d
%endmacro
%define KQ_CFG          0               ; the fixup's carveout (the graph's)
%define KQ_PF           0               ; its prefetch (the graph's)
%define KQ_KSH          6               ; no empty CTAs: one per 64 of K at most

; kq_entry(edx = weight type) -> r11 = its pack_prefill_gemm_tab entry
; (72 bytes: +0 class 1 Q4_K / 2 Q6_K, +4 layout 0 (repacked rows), +28 and
; +32 the tile's M and B shifts, +56 the fixup kernel, +64 stream-K CTAs per
; SM, +68 the weight alignment mask), or 0 (clobbers r8 - r10)
kq_entry:
    mov r9d,1
    cmp edx,WT_Q4_K
    je .c
    mov r9d,2
    cmp edx,WT_Q6_K
    jne .no
.c: lea r11,[rel pack_prefill_gemm_tab]
    mov r10d,[rel pack_prefill_gemm_n]
    xor r8d,r8d                         ; the repacked rows (layout 0)
.f: test r10d,r10d
    jz .no
    cmp [r11],r9d
    jne .n
    cmp [r11+4],r8d
    je .r
.n: add r11,72
    dec r10d
    jmp .f
.no:
    xor r11d,r11d
.r: ret

; q_new(rsi = kernel, edx = regs, ecx = shared, r8d = block, r9d = carveout,
; r10d = prefetch) -> rax = a further launch of the row (QMD; its constant
; bank at +256, zeroed); 0 when out of slots, or of a kernel this build hasn't
; got: ops_short says why, and the call fails (graph.asm emit)
q_new:
%ifdef SASS_SM120
    push rax
    lea rax,[rel pack_absent]           ; an SM86-only kernel: the call fails
    cmp rsi,rax
    je .absent
    ; the multi-arch engine's kernels (ma_*) are SM86 code in every build:
    ; upstream has not ported it to SM120 (00-engine/PORTING_SM120.md)
    lea rax,[rel ma_sass_kernels_start]
    cmp rsi,rax
    jb .ok120
    lea rax,[rel ma_sass_kernels_end]
    cmp rsi,rax
    jb .absent
    lea rax,[rel ma_k_gemv_f32_4w]
    cmp rsi,rax
    jb .ok120
    lea rax,[rel ma_sass_moe_end]
    cmp rsi,rax
    jb .absent
.ok120:
    pop rax
    jmp .have
.absent:
    pop rax
    mov dword [rel ops_short],12        ; no SM120 kernel: the graph fails
    xor eax,eax
    ret
.have:
%endif
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov r12,rsi
    mov r13d,edx
    mov r14d,ecx
    mov r15d,r8d
    mov ebx,r9d
    mov ebp,r10d
    mov edi,1
    call enc_slot
    test rax,rax
    jz .full
    mov [rsp],rax
    lea rdi,[rax+256]
    xor eax,eax
    mov ecx,768 / 8
    rep stosq
    mov rdi,[rsp]
    mov rsi,r12
    mov edx,r13d
    mov ecx,r14d
    mov r8d,r15d
    mov r9d,ebx
    mov r10d,ebp
    call ops_qmd_x
    mov rax,[rsp]
    jmp .r
.full:
    mov dword [rel ops_short],5
.r: add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; kq_ctas(rbx = OPA, esi = tiles, r14d = stream-K CTAs) -> r14d: at most as
; many, so that no CTA's work starts with a lone 64-deep step of a tile (0:
; whole tiles). A Q4_K GEMM adds its minimum term for two steps at a time, and
; after a lone first step the other half of the product is shared memory the
; CTA never wrote, times 0: NaN when the bytes there read as one. Q6_K has no
; such term. And no split with CTAs that get no step of it: with more tiles than
; CTAs, the tiles past the whole rounds are split over all of them, and the fixup
; adds the partial tile of every CTA between a tile's first and last, also of
; those that wrote none, which is an earlier launch's. Whole tiles then. Keeps
; every register but eax, ecx, r9 - r11. And none at all of a tile of KQ_FEW values or less
; (whole tiles then): a last wave of such tiles is over at once, and on an L40S 384 tiles of
; 256 values took 2.1 ms split over 256 CTAs, the partial tiles' sums and all
kq_ctas:
    cmp dword [rbx+OPA_K],KQ_FEW
    jbe .none
    cmp r14d,esi
    jae .lone
    test r14d,r14d
    jz .r
    push rdx
    mov eax,esi
    xor edx,edx
    div r14d
    mov eax,[rbx+OPA_K]
    shr eax,6
    imul eax,edx                        ; the split tiles' steps
    test edx,edx
    pop rdx
    jz .r
    cmp eax,r14d
    jae .r
.none:
    xor r14d,r14d
    ret
.lone:
    cmp dword [rbx+OPA_WT],WT_Q4_K
    jne .r
    push rdx
    push r8
    push r12
    push r13
    mov r12d,[rbx+OPA_K]
    shr r12d,6                          ; steps in a tile
.n: cmp r14d,esi                        ; a whole tile first
    jbe .d
    mov r13d,esi
    imul r13d,r12d                      ; steps in all
    xor r8d,r8d                         ; CTA c: steps [c W / n, (c + 1) W / n)
    xor r9d,r9d
.c: inc r8d
    mov eax,r8d
    imul eax,r13d
    xor edx,edx
    div r14d
    mov r10d,eax                        ; its end
    sub eax,r9d
    jz .z                               ; empty
    cmp eax,1
    je .bad
    mov eax,r9d
    xor edx,edx
    div r12d
    inc edx
    cmp edx,r12d                        ; the last step of a tile
    je .bad
.z: mov r9d,r10d
    cmp r8d,r14d
    jb .c
    jmp .d
.bad:
    dec r14d
    jnz .n
.d: pop r13
    pop r12
    pop r8
    pop rdx
.r: ret

; q_kq: the GEMM (rdi = cbuf, rsi = OPA, rdx = context, rcx = QMD) on the
; FMT_Q8S rows, then its fixup
q_kq:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov edx,[rbx+OPA_WT]
    call kq_entry
    mov r15,r11                         ; the table entry
    mov ebp,[rbx+OPA_LDY]               ; ldy (0: M)
    test ebp,ebp
    jnz .ld
    mov ebp,[rbx+OPA_M]
.ld:
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [rbx+OPA_W]
    A64 0x10, [r12+OC_Q8B]
    A64 0x18, [r12+OC_Q8B_SC]
    A64 0x20, [r12+OC_STATE]
    mov [rdi+QA(0x28)],ebp
    A32 0x2c, [rbx+OPA_K]
    A32 0x30, [rbx+OPA_WSTRIDE]
    mov eax,[rbx+OPA_ADD]
    and eax,1
    mov [rdi+QA(0x34)],eax
    A64 0x38, [r12+OC_Q8B_SS]
    mov eax,[rbx+OPA_M]
    mov ecx,[r15+28]
    shr eax,cl
    mov [rdi+QA(0x44)],eax
    mov rcx,[r12+OC_FX]
    mov [rdi+QA(0x48)],rcx
    mov r8d,eax                         ; tiles in M
    mov ecx,[r15+32]
    mov edx,1
    shl edx,cl
    dec edx
    add edx,[rbx+OPA_ROWS]
    shr edx,cl                          ; tiles in B
    mov esi,r8d
    imul esi,edx                        ; tiles
    ; stream-K CTAs (0: tiles)
    xor r14d,r14d
    mov ecx,[r15+64]
    mov eax,[r12+OC_SMS]
    test eax,eax
    jnz .sms
    mov eax,80
.sms:
    imul ecx,eax
    cmp ecx,256
    jbe .ctas
    mov ecx,256
.ctas:
    test ecx,ecx
    jz .grid
    lea eax,[rcx+rcx]
    cmp esi,eax
    jae .grid
    lea eax,[rsi+rcx-1]
    push rdx
    xor edx,edx
    div ecx
    imul eax,ecx
    mov r14d,eax
    imul eax,esi,100
    xor edx,edx
    div r14d
    pop rdx
    xor r14d,r14d
    cmp eax,90
    jae .grid
    mov r14d,ecx
    mov eax,[rbx+OPA_K]
    shr eax,KQ_KSH
    imul eax,esi
    cmp r14d,eax
    cmova r14d,eax
    test r14d,r14d
    jnz .n
    inc r14d
.n: call kq_ctas
.grid:
    mov [rdi+QA(0x40)],r14d
    test r14d,r14d
    jz .tiles
    mov dword [r13+12*4],r14d
    mov dword [r13+13*4],1
    mov dword [r13+14*4],1
    jmp .launched
.tiles:
    mov [r13+12*4],edx
    mov [r13+13*4],r8d
    mov dword [r13+14*4],1
.launched:
    cmp qword [r15+56],0
    je .ret
    ; the fixup of the stream-K partial tiles
    mov rsi,[r15+56]
    mov edx,56
    mov ecx,0x400
    mov r8d,256
    mov r9d,KQ_CFG
    mov r10d,KQ_PF
    call q_new
    test rax,rax
    jz .ret
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [r12+OC_FX]
    A64 0x10, [r12+OC_STATE]
    mov [rdi+QA(0x18)],ebp
    mov ecx,[rbx+OPA_K]
    shr ecx,6
    mov [rdi+QA(0x1c)],ecx
    mov ecx,[rbx+OPA_M]
    shr ecx,6
    mov [rdi+QA(0x20)],ecx
    mov [rdi+QA(0x24)],r14d
    mov ecx,r14d
    test ecx,ecx
    jnz .fxg
    inc ecx                             ; no stream-K: one CTA that does nothing
.fxg:
    mov dword [rax+12*4],ecx
    mov dword [rax+13*4],1
    mov dword [rax+14*4],1
.ret:
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Host-side contracts of the pack's kernels
; ---------------------------------------------------------------------------
; pack_regime(edi = position) -> eax: decode choices that change with the
; position: the dense families' attention of many positions (heads_args.inc)
pack_regime:
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    je q4_regime
%ifdef SASS_SM120
    xor eax,eax                         ; (exact mode has one choice here)
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz hl_regime
    ret
%else
    jmp hl_regime
%endif

; pack_state(rdi = state block, esi = token, edx = start, ecx = B, r8d =
; family): the block in the layout the dense kernels read: +0 token, +4
; position, +8 out token, +16 B, +20 start, +24 padded B
pack_state:
    cmp r8d,FAM_QWEN35
    je q4_state
    mov [rdi],esi
    mov [rdi+4],edx
    mov [rdi+16],ecx
    mov [rdi+20],edx
    push rdi
    mov edi,ecx
    call pack_bpad
    pop rdi
    mov [rdi+24],eax
%ifdef SASS_SM120
    ; SM120's FP16-cache attention splits the past timesteps when state[+12]
    ; (splits - 1) and state[+28] (timesteps per split) say so: one split,
    ; that takes them all
    mov dword [rdi+12],0
    mov dword [rdi+28],0x7fff0000
%endif
    ret

; pack_out_tok(edi = family) -> eax: where the argmax writes the token
pack_out_tok:
    cmp edi,FAM_QWEN35
    je q35_out_tok
    mov eax,8
    ret

; pack_tail_batch(edi = family) -> eax 1: a one-token chunk after others
; runs the chunk graph at B = 1, as the dense engine's gpu_prefill_batch does
pack_tail_batch:
    cmp edi,FAM_QWEN35
    je q35_tail_batch
    mov eax,1
    ret

; pack_ctx_max() -> rax: the positions its rows serve at most (0: any): with
; an indexer (Qwen4), 32,768 on the GPUs that have run it past those where every cell
; is attended, for a file of a shape that has kernels there (q4_long), else those where every cell is attended (p_qsa), top_k +
; kpool - 1 (exact mode: whole tiles of 32, as k_x_attn35_c's cache has them: top_k);
; in exact mode a qwen35moe file, whose groups of 8 query heads only
; k_x_attn35_b and k_x_attn35_c read: the largest context whose logits were
; compared with the CPU engine's (p_x35_att_c has room for 127 chunks of 512);
; and there the files whose attention has no kernel further on: Gemma 4, Muse
; Glimmer, Nemotron 3.5 Lightning
extern prog_gguf_meta
extern g_ctx_fours
pack_ctx_max:
    cmp dword [rel g_arch_buf+4],'4exp' ; (nobody else reads the key)
    jne .any
    lea rdi,[rel k_qsa_top]
    call prog_gguf_meta
    jc .any
    mov eax,eax
    add rax,3                           ; kpool 4 (families/qwen4.asm)
%ifdef SASS_SM120
    cmp dword [rel g_card],CARD_SPARK
    je .dense                           ; (its own engine has no indexer, and its launches are held to this one's)
%endif
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .past                           ; past them (exact_q4i.inc, heads_long256.inc): the GPUs that have run it
    lea rdx,[rel q4_sms]
.sms:
    cmp dword [rdx],0
    je .dense
    mov ecx,[rel ops_ctx+OC_SMS]        ; (what may start: cards.inc)
    cmp cx,[rdx]
    je .past
    add rdx,4
    jmp .sms
.dense:
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .r
    and eax,-32
    jnz .r
    inc eax                             ; (not one tile: 1, for 0 says any, and a context of 1 answers nothing)
    ret
.past:
    call q4_long
    jc .dense
    mov [rel g_ctx_fours],rax           ; (past them the blocks of four cells are whole: prog.asm size_context)
    mov eax,32768
    ret
.any:
    xor eax,eax
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .r
    cmp dword [rel g_arch_buf+4],'35mo'
    jne .x1
    mov eax,32768
    ret
.x1:                                    ; the others' last kernels: gm_chunks' 128 and 256 records
    cmp dword [rel g_arch_buf],'gemm'
    jne .x2
    mov eax,131072
    ret
.x2:
    cmp dword [rel g_arch_buf],'muse'
    je .x3
    cmp dword [rel g_arch_buf+10],'_moe' ; nemotron_h_moe
    jne .r
.x3:
    mov eax,48128
.r: ret
; q4_long(rax = top_k + 3) -> CF clear: rows for longer contexts, in the mode asked for (exact_q4_args.inc p_x4_idx, p_x4_att,
; p_q4_att have the same conditions); rax kept
q4_long:
    push rbx
    push r12
    push r13
    mov r12,rax
    lea ecx,[rax-3]
    test ecx,3
    jnz .no
    cmp rax,32768
    jae .no
    lea rbx,[rel q4_shape]
.k: mov rdi,[rbx]
    test rdi,rdi
    jz .heads
    call prog_gguf_meta
    jc .no
    cmp eax,[rbx+8]
    jne .no
    add rbx,16
    jmp .k
.heads:
    lea rdi,[rel k_q4_nkv]
    call prog_gguf_meta
    jc .no
    mov r13d,eax
    lea rdi,[rel k_q4_nh]
    call prog_gguf_meta
    jc .no
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .exact
    cmp r13d,2                          ; fast: groups of 2 to 4, 6 or 8 on two KV heads
    jne .no
    test eax,1
    jnz .no
    shr eax,1
    lea ecx,[rax-2]
    cmp ecx,6
    ja .no
    cmp eax,4
    jbe .yes
    test eax,1
    jnz .no
    jmp .yes
.exact:
    test r13d,r13d                      ; exact: groups of eight
    jz .no
    shl r13,3
    cmp r13,rax
    jne .no
.yes:
    mov rax,r12
    clc
    jmp .r
.no:
    mov rax,r12
    stc
.r: pop r13
    pop r12
    pop rbx
    ret
align 8
q4_shape:   dq k_q4_ih, 4, k_q4_ihd, 128, k_q4_rot, 64, k_q4_hd, 256, 0
k_q4_ih:    db "@attention.indexer.head_count", 0
k_q4_ihd:   db "@attention.indexer.key_length", 0
k_q4_rot:   db "@rope.dimension_count", 0
k_q4_hd:    db "@attention.key_length", 0
k_q4_nh:    db "@attention.head_count", 0
k_q4_nkv:   db "@attention.head_count_kv", 0
align 4
%ifndef SASS_SM120
q4_sms:     RAN_QSA
%else
q4_sms:     RAN_QSA120
%endif
k_qsa_top:  db "@attention.indexer.top_k", 0

; pack_forms(edi = family) -> eax: the scratch forms its rows read; the
; one-row Q8_1 form in the prompt rows' storage, as the dense engine keeps it
pack_forms:
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz x_forms
    cmp edi,FAM_QWEN35
    je q35_forms
    jmp dense_forms                     ; (dense_args.inc)

; pack_derive(rdi = tensor record, esi = family) -> eax = a layout the pack
; makes on the GPU for it (0: none), rdx = its bytes. None here.
pack_derive:
%ifdef OPS_MTP
    call of_drafts                      ; the layer for drafts first: it reads exact mode's rows in either mode, and its types have no
    jnc .drafts                         ; say in which of fast mode's programs the model's own layers take (r8_scan, kh_scan)
%endif
%ifdef SASS_SM120
    call r8_scan                        ; the ffn_down matrices (read120_args.inc)
%endif
    call kh_scan                        ; and once more (kq128_args.inc)
    call .to_make
    jne .none
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz q35_derive                       ; (its copies are the fast rows')
    jmp x35_inplace                     ; exact mode's Q8_0 rows of a file with experts
%ifdef OPS_MTP
.drafts:
    call .to_make
    je x35_block
%endif
.none:
    xor eax,eax
    ret
.to_make:                               ; -> ZF: a Qwen3.5 file's matrix that isn't in that form already (q8_rows)
    cmp esi,FAM_QWEN35
    jne .m
    cmp dword [rdi+TR_LAY],LAY_GGUF
.m: ret

%include "shape_args.inc"
%include "qwen35_args.inc"
%include "moe_args.inc"
%include "qwen4_args.inc"
%include "exact_args.inc"
%include "exact_moe_args.inc"
%include "exact_q35_args.inc"
%include "exact_q4_args.inc"
%ifdef OPS_MTP
%include "draft_args.inc"
%endif
%include "dense_args.inc"
%include "q5_conv.inc"
%ifndef SASS_SM120
%include "heads_args.inc"
%include "gemma_args.inc"
%include "moe_lists_args.inc"
%include "mamba_args.inc"
%include "q5r_args.inc"
%include "nmoe_args.inc"
%include "gptoss_args.inc"
%include "muse_args.inc"
%include "ink_args.inc"
%include "gemvn_args.inc"
%include "fast35n_args.inc"
%else                                   ; gpt-oss (moe120_rows.inc)
%include "heads_args.inc"
%include "moe_lists_args.inc"
%include "gptoss_args.inc"
%include "gemma_args.inc"
%include "muse_args.inc"
%include "mamba_args.inc"
%include "nmoe_args.inc"
%include "q5r_args.inc"
%include "moe120_args.inc"
%include "moe_fast_args.inc"
%ifdef OPS_SLOTS
%include "gemvn_args.inc"
%include "fast35n_args.inc"
%endif
%endif
%include "kq128_args.inc"
%ifdef SASS_SM120
%include "sm120_args.inc"
%include "read120_args.inc"
%include "gemv120_args.inc"
%endif
%include "exact_code.inc"
%include "kq128_code.inc"               ; (kq_macros.inc: scripts/gpu/kq_macros.py)
