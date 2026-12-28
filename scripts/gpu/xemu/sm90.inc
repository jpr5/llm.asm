; scripts/gpu/xemu/sm90.inc - for the emulator's decoder alone (sm90.py): the constant load of
; an SM120 or SM90 build's S_MOV_C0 (00-engine/kernels/sm86/dense/sass_sm86.inc), by itself.
; S_LDC_C0 Rd, c0_byte_off, ctrl [, pred]: LDC Rd, c[0x0][off] (variable latency)
%macro S_LDC_C0 3-4 PRED_PT
    dq (0x0b82 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (255 << 24) | CBUF0_ENC(%2))
    dq (0x0000000000000800 | (%3))
%endmacro
