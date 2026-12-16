; ============================================================================
; gpu/bm/packs/sm86/exact_ext.inc -- SASS macros the exact rows use beyond
; sass_sm86.inc and q4k/sass_q4k_ext.inc. Encodings as upstream's verified
; ones (00-engine/kernels/sm86/qwen35-moe/sass_qwen35_ext.inc: nvdisasm -b SM86).
; ============================================================================
%ifndef TIE_EXACT_EXT_INC
%define TIE_EXACT_EXT_INC

%ifnmacro S_SHF_L_U32_R
; S_SHF_L_U32_R Rd, Ra_lo, Rb_shift, Rc_hi, ctrl [, pred]  (SHF.L.U32 Rd, Ra, Rb, Rc:
; Rd = Ra << Rb, the shift 0..31)
%macro S_SHF_L_U32_R 5-6 PRED_PT
    dq (0x0219 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000600 | ((%4) & 255) | (%5))
%endmacro
%endif

%endif
