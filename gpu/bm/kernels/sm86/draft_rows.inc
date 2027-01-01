; ============================================================================
; kernels/sm86/draft_rows.inc - rows for drafting (draft_args.inc;
; runtime/ops/draft.inc): the copy of a recurrent state, and what the draft
; block of a Qwen4 file has that no other block does (its experts and shared expert, every
; matrix Q5_K in Unsloth's files: mixes_rows.inc)
; ============================================================================
BROW OP_COPY, WT_NONE, LA, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_vram_copy_128, 32, 0x400, 256, 1, q_copy, 0, 9, 4096
; (the other families' states: runtime/ops/copies.inc)
BROW OP_COPY, WT_NONE, LA, ANYB, 0, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_copy, 16, 0x400, 256, 1, a_x_copy, 0, 0, 0
BROW OP_HC_CAT, WT_NONE, LA, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_q4_hc_cat, 32, 0x400, 256, 1, q4_hccat, 0, 9, 4096
