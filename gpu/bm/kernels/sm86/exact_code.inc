; ============================================================================
; kernels/sm86/exact_code.inc - the pack's own code image (pack_images):
; exact mode's kernels and the MoE ops' own (moe_kernels.inc) (docs/GPU-OPS.md "Exact mode"),
; Qwen4's fast ones (qwen4_kernels.inc)
; ============================================================================
%include "sass_sm86.inc"
%include "q4k/sass_q4k_ext.inc"

section .rodata
align 256
pack_code_start:
%include "exact_kernels.inc"
%include "exact_gemm.inc"
%include "exact_attn.inc"
%include "exact_attnb.inc"
%ifndef X_NO_KEEP
%include "exact_attnd.inc"
%endif
%include "exact_attnp.inc"
%include "exact_cv.inc"
%include "exact_cv5.inc"
%include "exact_rope.inc"
%include "exact_scale.inc"
%include "exact_tail.inc"
%include "exact_moe.inc"
%ifndef X_NO_Q35                        ; (a pack without exact_q35_rows.inc)
%include "exact_gemmg.inc"
%include "exact_gemvg.inc"
%include "exact_q35.inc"
%include "exact_attn35b.inc"
%include "exact_q4.inc"
%endif
%ifndef SASS_SM120                      ; heads of 64 (heads_rows.inc)
%include "exact_heads.inc"
%include "exact_gemmt.inc"             ; Q8_0 rows of 128 k + 64 values
%include "exact_gemvt.inc"             ; ... and the GEMV on them
%define XGE_NO_Q4KG
%include "exact_gemvr.inc"             ; ... four rows a warp
%ifndef SASS_SM120
%include "exact_q5r.inc"               ; ... and Q5_0 rows for it
%endif
%include "heads_fast.inc"
%include "heads_long.inc"
%include "heads_long256.inc"
%include "q4_attn.inc"
%include "heads_wide.inc"
%ifndef SASS_SM120
%include "exact_scanp.inc"             ; ... its scan of a chunk, in stages
%endif
%include "gemma_kernels.inc"            ; Gemma 4 (gemma_rows.inc)
%include "gemma_attn.inc"
%include "gemma_attnb.inc"
%include "gemma_fast.inc"
%include "gemma_wide.inc"
%include "gemma_long.inc"
%include "gemma_moe.inc"
%include "exact_gptoss.inc"             ; gpt-oss (gptoss_rows.inc)
%include "gemma_mix.inc"                ; Gemma 4's norms in one launch, and its router
%include "gemma_route.inc"
%include "exact_gemms.inc"              ; ... and the prompt GEMM with its operands in shared memory
%include "exact_gemmw.inc"              ; ... in tiles of 128 rows
%include "exact_delta35.inc"            ; (exact_q35_args.inc, exact_q4_args.inc)
%define XGL_NO_AHEAD
%include "exact_gemml.inc"              ; ... that load whole cache lines
%include "exact_gemmn.inc"              ; ... of NVFP4 rows
%include "exact_gemmf.inc"              ; ... for a few tokens
%include "exact_gemvn.inc"              ; ... whole rows for two to four of them
%include "gemma_tile.inc"               ; ... in one pass, for fast mode
%include "muse_kernels.inc"             ; Muse Glimmer (muse_rows.inc)
%include "exact_attn35q.inc"            ; Qwen3.5's prompt attention (exact_q35_rows.inc)
%include "exact_attnc.inc"              ; ... and Gemma 4's: K and V once for 32 queries
%include "exact_q4i.inc"                ; Qwen4's indexer (exact_q4_rows.inc)
%include "exact_dot4.inc"               ; ... and its alpha and beta for a prompt
%include "exact_mamba.inc"              ; Mamba-2 (mamba_rows.inc)
%include "exact_nmoe.inc"               ; Nemotron's experts (nmoe_rows.inc)
%include "exact_ink.inc"                ; Inkling 2 (ink_rows.inc)
%include "ink_fast.inc"
%else                                   ; new120_rows.inc
%include "exact_gemvr.inc"
%include "exact_heads.inc"              ; gpt-oss (moe120_rows.inc)
%include "heads_fast.inc"
%include "exact_gptoss.inc"
%include "exact_gemms.inc"
%include "exact_gemmw.inc"              ; ... in tiles of 128 rows
%include "exact_q5r.inc"                ; Nemotron (nemo120_rows.inc)
%include "exact_scanp.inc"
%include "exact_mamba.inc"
%include "exact_nmoe.inc"
%include "gemma_kernels.inc"            ; Gemma 4 (gemma120_rows.inc)
%include "gemma_attn.inc"               ; ... and Nemotron's attention, 16 query heads a KV head
%include "gemma_attnb.inc"
%include "gemma_moe.inc"
%include "gemma_mix.inc"
%include "gemma_fast.inc"
%include "gemma_wide.inc"
%include "muse_kernels.inc"
%include "gemma_route.inc"              ; ... its router
%include "exact_delta35.inc"            ; a prompt in exact mode (x_newb, exact_moe_args.inc): the delta rule
%include "exact_gemml.inc"              ; ... tiles that load whole cache lines
%ifdef OPS_SLOTS
%include "exact_gemmf.inc"              ; ... for a few tokens (slots120_rows.inc)
%include "exact_gemvn.inc"              ; ... whole rows for two to four of them
%endif
%include "exact_attnc.inc"              ; ... attention with heads of 256 and 512
%include "exact_q4i.inc"                ; Qwen4's indexer
%include "heads_long.inc"               ; ... and fast mode's attention over the cells that it chose
%include "heads_long256.inc"
%include "gemma_long.inc"
%include "q4_attn.inc"
%include "exact_elem.inc"               ; ... the quantizer and the gates
%include "gate120.inc"                  ; ... the shared expert's gate for one token
%include "moe_fast.inc"                 ; fast mode's own products for gpt-oss (moe_fast_rows.inc)
%include "gemv120.inc"                 ; ... and its GEMV on Q4_K rows
align 256
%include "../../../arm64/f16p.asm"     ; ... rows into packed f16
%endif
%include "moe_kernels.inc"
%include "qwen4_kernels.inc"
%ifdef OPS_MTP
%include "draft_kernels.inc"
%endif
%if STEERING
%include "exact_steer.inc"
%endif
align 256
pack_code_end:
