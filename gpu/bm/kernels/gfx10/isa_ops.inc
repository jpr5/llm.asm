; kernels/gfx10/isa_ops.inc - written by tools/gen_isa.py; do not edit.
; One macro per instruction (isa.inc explains the operands, records and hazards).
%macro s_mov_b32 2
    _HZ_SALU %1, 1, ((%2) == EXEC)
%%p:
    _SOP1 0x03, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_mov_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_not_b32 2
    _HZ_SALU %1, 1, ((%2) == EXEC)
%%p:
    _SOP1 0x07, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_not_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_brev_b32 2
    _HZ_SALU %1, 1, ((%2) == EXEC)
%%p:
    _SOP1 0x0b, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_brev_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_and_saveexec_b32 2
    _HZ_SALU %1, 1, 1
%%p:
    _SOP1 0x3c, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_and_saveexec_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_or_saveexec_b32 2
    _HZ_SALU %1, 1, 1
%%p:
    _SOP1 0x3d, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_or_saveexec_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_bcnt1_i32_b32 2
    _HZ_SALU %1, 1, ((%2) == EXEC)
%%p:
    _SOP1 0x0f, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_bcnt1_i32_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_mov_b64 2
    _HZ_SALU %1, 2, ((%2) == EXEC)
%%p:
    _SOP1 0x04, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_mov_b64", 0
    _K 2, %1, 2, 0
    _K 3, %2, 2, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_add_u32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x00, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_add_u32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_sub_u32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x01, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_sub_u32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_add_i32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x02, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_add_i32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_sub_i32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x03, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_sub_i32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_addc_u32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x04, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_addc_u32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_subb_u32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x05, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_subb_u32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_lshl_b32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x1e, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_lshl_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_lshr_b32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x20, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_lshr_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_ashr_i32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x22, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_ashr_i32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_min_i32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x06, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_min_i32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_min_u32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x07, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_min_u32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_max_i32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x08, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_max_i32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_max_u32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x09, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_max_u32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_and_b32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x0e, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_and_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_or_b32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x10, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_or_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_xor_b32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x12, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_xor_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_bfe_u32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x27, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_bfe_u32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_bfe_i32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x28, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_bfe_i32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_mul_i32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x26, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_mul_i32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_mul_hi_u32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x35, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_mul_hi_u32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cselect_b32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x0a, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cselect_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_lshl2_add_u32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x2f, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_lshl2_add_u32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_lshl3_add_u32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x30, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_lshl3_add_u32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_lshl4_add_u32 3
    _HZ_SALU %1, 1, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x31, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_lshl4_add_u32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_lshl_b64 3
    _HZ_SALU %1, 2, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x1f, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_lshl_b64", 0
    _K 2, %1, 2, 0
    _K 3, %2, 2, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_lshr_b64 3
    _HZ_SALU %1, 2, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x21, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_lshr_b64", 0
    _K 2, %1, 2, 0
    _K 3, %2, 2, 0
    _K 3, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cselect_b64 3
    _HZ_SALU %1, 2, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x0b, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cselect_b64", 0
    _K 2, %1, 2, 0
    _K 3, %2, 2, 0
    _K 3, %3, 2, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_and_b64 3
    _HZ_SALU %1, 2, ((%2) == EXEC || (%3) == EXEC)
%%p:
    _SOP2 0x0f, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_and_b64", 0
    _K 2, %1, 2, 0
    _K 3, %2, 2, 0
    _K 3, %3, 2, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_eq_i32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x00, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_eq_i32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_lg_i32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x01, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_lg_i32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_gt_i32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x02, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_gt_i32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_ge_i32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x03, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_ge_i32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_lt_i32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x04, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_lt_i32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_le_i32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x05, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_le_i32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_eq_u32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x06, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_eq_u32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_lg_u32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x07, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_lg_u32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_gt_u32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x08, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_gt_u32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_ge_u32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x09, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_ge_u32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_lt_u32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x0a, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_lt_u32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_le_u32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x0b, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_le_u32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_bitcmp0_b32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x0c, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_bitcmp0_b32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_bitcmp1_b32 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x0d, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_bitcmp1_b32", 0
    _K 3, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_eq_u64 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x12, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_eq_u64", 0
    _K 3, %1, 2, 0
    _K 3, %2, 2, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cmp_lg_u64 2
    _HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)
%%p:
    _SOPC 0x13, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cmp_lg_u64", 0
    _K 3, %1, 2, 0
    _K 3, %2, 2, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_movk_i32 2
    _HZ_SALU %1, 1, 0
%%p:
    _SOPK 0x00, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_movk_i32", 0
    _K 2, %1, 1, 0
    _K 4, ((%2) & 0xffff), 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_endpgm 0
%%p:
    _SOPP 0x01, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_endpgm", 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_barrier 0
%%p:
    _SOPP 0x0a, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_barrier", 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_nop 1
%%p:
    _SOPP 0x00, %1
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_nop", 0
    _K 4, %1, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_waitcnt 1
%%p:
    _SOPP 0x0c, _W10(%1)
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_waitcnt", 0
    _K 4, %1, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_sleep 1
%%p:
    _SOPP 0x0e, %1
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_sleep", 0
    _K 4, %1, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_branch 1
    _HZ_BR
%%p:
    _SOPP_BR 0x02, %1
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_branch", 0
    _K 7, %1, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cbranch_scc0 1
    _HZ_BR
%%p:
    _SOPP_BR 0x04, %1
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cbranch_scc0", 0
    _K 7, %1, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cbranch_scc1 1
    _HZ_BR
%%p:
    _SOPP_BR 0x05, %1
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cbranch_scc1", 0
    _K 7, %1, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cbranch_vccz 1
    _HZ_BR
%%p:
    _SOPP_BR 0x06, %1
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cbranch_vccz", 0
    _K 7, %1, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cbranch_vccnz 1
    _HZ_BR
%%p:
    _SOPP_BR 0x07, %1
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cbranch_vccnz", 0
    _K 7, %1, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cbranch_execz 1
    _HZ_BR
%%p:
    _SOPP_BR 0x08, %1
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cbranch_execz", 0
    _K 7, %1, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_cbranch_execnz 1
    _HZ_BR
%%p:
    _SOPP_BR 0x09, %1
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_cbranch_execnz", 0
    _K 7, %1, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_load_b32 3-4 0
    _HZ_SMEM %1, 1, %2
%%p:
    _SMEM 0x00, %1, %2, %3, %4
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_load_b32", 0
    _K 2, %1, 1, 0
    _K 2, %2, 2, 0
    _K 4, %3, 0, 0
    %if %4
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro s_load_b64 3-4 0
    _HZ_SMEM %1, 2, %2
%%p:
    _SMEM 0x01, %1, %2, %3, %4
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_load_b64", 0
    _K 2, %1, 2, 0
    _K 2, %2, 2, 0
    _K 4, %3, 0, 0
    %if %4
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro s_load_b128 3-4 0
    _HZ_SMEM %1, 4, %2
%%p:
    _SMEM 0x02, %1, %2, %3, %4
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_load_b128", 0
    _K 2, %1, 4, 0
    _K 2, %2, 2, 0
    _K 4, %3, 0, 0
    %if %4
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro s_load_b256 3-4 0
    _HZ_SMEM %1, 8, %2
%%p:
    _SMEM 0x03, %1, %2, %3, %4
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_load_b256", 0
    _K 2, %1, 8, 0
    _K 2, %2, 2, 0
    _K 4, %3, 0, 0
    %if %4
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro s_load_b512 3-4 0
    _HZ_SMEM %1, 16, %2
%%p:
    _SMEM 0x04, %1, %2, %3, %4
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_load_b512", 0
    _K 2, %1, 16, 0
    _K 2, %2, 2, 0
    _K 4, %3, 0, 0
    %if %4
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_nop 0
    _HZ_VALU -1, 0
%%p:
    dd 0x7E000000
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_nop", 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_mov_b32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x01, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mov_b32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_f32_i32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x05, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_f32_i32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_f32_u32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x06, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_f32_u32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_u32_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x07, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_u32_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_i32_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x08, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_i32_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_f16_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x0a, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_f16_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_f32_f16 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x0b, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_f32_f16_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_f32_ubyte0 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x11, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_f32_ubyte0_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_f32_ubyte1 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x12, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_f32_ubyte1_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_f32_ubyte2 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x13, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_f32_ubyte2_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_f32_ubyte3 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x14, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_f32_ubyte3_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_fract_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x20, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_fract_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_trunc_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x21, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_trunc_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_ceil_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x22, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_ceil_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_rndne_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x23, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_rndne_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_floor_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x24, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_floor_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_exp_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x25, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_exp_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_log_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x27, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_log_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_rcp_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x2a, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_rcp_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_rsq_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x2e, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_rsq_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_sqrt_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x33, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_sqrt_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_not_b32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x37, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_not_b32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_bfrev_b32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x38, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_bfrev_b32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_frexp_exp_i32_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x3f, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_frexp_exp_i32_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_frexp_mant_f32 2
    _HZ_VALU -1, 1
%%p:
    _VOP1 0x40, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_frexp_mant_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_readfirstlane_b32 2
    _HZ_VALU %1, 1
%%p:
    _VOP1 0x02, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_readfirstlane_b32_e32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_add_f32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x03, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_add_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_sub_f32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x04, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_sub_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_subrev_f32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x05, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_subrev_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_mul_f32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x08, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mul_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_mul_i32_i24 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x09, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mul_i32_i24_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_mul_u32_u24 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x0b, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mul_u32_u24_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_min_f32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x0f, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_min_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_max_f32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x10, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_max_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_min_i32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x11, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_min_i32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_max_i32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x12, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_max_i32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_min_u32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x13, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_min_u32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_max_u32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x14, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_max_u32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_lshlrev_b32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x1a, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_lshlrev_b32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_lshrrev_b32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x16, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_lshrrev_b32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_ashrrev_i32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x18, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_ashrrev_i32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_and_b32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x1b, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_and_b32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_or_b32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x1c, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_or_b32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_xor_b32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x1d, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_xor_b32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_add_nc_u32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x25, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_add_nc_u32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_sub_nc_u32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x26, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_sub_nc_u32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_subrev_nc_u32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x27, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_subrev_nc_u32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_fmac_f32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x2b, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_fmac_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_pk_rtz_f16_f32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x2f, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_pk_rtz_f16_f32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cndmask_b32 3
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x01, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cndmask_b32_e32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    _K 2, VCC, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_add_co_ci_u32 3
    _HZ_VALU VCC, 1
%%p:
    _VOP2 0x28, %1, %2, %3
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_add_co_ci_u32_e32", 0
    _K 1, %1, 1, 0
    _K 2, VCC, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    _K 2, VCC, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_fmamk_f32 4
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x2c, %1, %2, %4
    dd (%3) & 0xffffffff
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_fmamk_f32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 4, ((%3) & 0xffffffff), 0, 0
    _K 1, %4, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_fmaak_f32 4
    _HZ_VALU -1, 0
%%p:
    _VOP2 0x2d, %1, %2, %3
    dd (%4) & 0xffffffff
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_fmaak_f32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 1, %3, 1, 0
    _K 4, ((%4) & 0xffffffff), 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_lt_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x01, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_lt_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_lt_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x11, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_lt_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_lt_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x001, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_lt_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_eq_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x02, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_eq_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_eq_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x12, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_eq_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_eq_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x002, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_eq_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_le_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x03, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_le_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_le_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x13, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_le_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_le_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x003, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_le_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_gt_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x04, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_gt_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_gt_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x14, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_gt_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_gt_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x004, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_gt_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_lg_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x05, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_lg_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_lg_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x15, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_lg_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_lg_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x005, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_lg_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_ge_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x06, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_ge_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_ge_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x16, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_ge_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_ge_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x006, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_ge_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_o_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x07, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_o_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_o_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x17, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_o_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_o_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x007, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_o_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_u_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x08, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_u_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_u_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x18, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_u_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_u_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x008, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_u_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_nge_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x09, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_nge_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_nge_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x19, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_nge_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_nge_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x009, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_nge_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_nlg_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x0a, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_nlg_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_nlg_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x1a, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_nlg_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_nlg_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x00a, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_nlg_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_ngt_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x0b, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_ngt_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_ngt_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x1b, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_ngt_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_ngt_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x00b, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_ngt_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_nle_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x0c, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_nle_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_nle_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x1c, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_nle_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_nle_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x00c, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_nle_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_neq_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x0d, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_neq_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_neq_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x1d, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_neq_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_neq_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x00d, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_neq_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_nlt_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x0e, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_nlt_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_nlt_f32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x1e, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_nlt_f32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_nlt_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x00e, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_nlt_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_lt_i32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x81, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_lt_i32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_lt_i32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x91, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_lt_i32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_lt_i32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x081, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_lt_i32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_lt_u32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0xc1, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_lt_u32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_lt_u32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0xd1, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_lt_u32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_lt_u32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x0c1, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_lt_u32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_eq_i32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x82, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_eq_i32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_eq_i32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x92, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_eq_i32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_eq_i32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x082, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_eq_i32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_eq_u32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0xc2, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_eq_u32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_eq_u32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0xd2, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_eq_u32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_eq_u32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x0c2, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_eq_u32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_le_i32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x83, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_le_i32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_le_i32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x93, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_le_i32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_le_i32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x083, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_le_i32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_le_u32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0xc3, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_le_u32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_le_u32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0xd3, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_le_u32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_le_u32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x0c3, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_le_u32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_gt_i32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x84, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_gt_i32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_gt_i32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x94, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_gt_i32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_gt_i32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x084, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_gt_i32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_gt_u32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0xc4, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_gt_u32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_gt_u32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0xd4, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_gt_u32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_gt_u32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x0c4, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_gt_u32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_ne_i32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x85, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_ne_i32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_ne_i32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x95, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_ne_i32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_ne_i32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x085, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_ne_i32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_ne_u32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0xc5, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_ne_u32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_ne_u32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0xd5, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_ne_u32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_ne_u32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x0c5, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_ne_u32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_ge_i32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x86, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_ge_i32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_ge_i32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0x96, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_ge_i32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_ge_i32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x086, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_ge_i32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_ge_u32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0xc6, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_ge_u32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmpx_ge_u32 2
    _HZ_CMPX_PRE
    _HZ_VALU -1, 0
%%p:
    _VOPC 0xd6, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmpx_ge_u32_e32", 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
    _HZ_CMPX_POST
%endmacro
%macro v_cmp_ge_u32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x0c6, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_ge_u32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_class_f32 2
    _HZ_VALU VCC, 1
%%p:
    _VOPC 0x88, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_class_f32_e32", 0
    _K 2, VCC, 1, 0
    _K 3, %1, 1, 0
    _K 1, %2, 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_cmp_class_f32_e64 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x088, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cmp_class_f32_e64", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_add_f32_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x103, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_add_f32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_sub_f32_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x104, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_sub_f32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_mul_f32_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x108, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mul_f32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_min_f32_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x10f, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_min_f32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_max_f32_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x110, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_max_f32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_min_i32_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x111, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_min_i32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_max_i32_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x112, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_max_i32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_lshlrev_b32_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x11a, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_lshlrev_b32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_lshrrev_b32_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x116, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_lshrrev_b32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_and_b32_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x11b, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_and_b32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_add_nc_u32_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x125, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_add_nc_u32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_sub_nc_u32_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x126, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_sub_nc_u32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_mul_u32_u24_e64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x10b, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mul_u32_u24_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cndmask_b32_e64 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x101, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cndmask_b32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_mov_b32_e64 2-5 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x181, %1, %2, k(0), k(0), %3, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mov_b32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%3) >> 0) & 1) | ((((%4) >> 0) & 1) << 1))
    %if %5
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_f32_i32_e64 2-5 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x185, %1, %2, k(0), k(0), %3, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_f32_i32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%3) >> 0) & 1) | ((((%4) >> 0) & 1) << 1))
    %if %5
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_rndne_f32_e64 2-5 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x1a3, %1, %2, k(0), k(0), %3, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_rndne_f32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%3) >> 0) & 1) | ((((%4) >> 0) & 1) << 1))
    %if %5
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_i32_f32_e64 2-5 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x188, %1, %2, k(0), k(0), %3, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_i32_f32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%3) >> 0) & 1) | ((((%4) >> 0) & 1) << 1))
    %if %5
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_rcp_f32_e64 2-5 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x1aa, %1, %2, k(0), k(0), %3, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_rcp_f32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%3) >> 0) & 1) | ((((%4) >> 0) & 1) << 1))
    %if %5
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_sqrt_f32_e64 2-5 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x1b3, %1, %2, k(0), k(0), %3, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_sqrt_f32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%3) >> 0) & 1) | ((((%4) >> 0) & 1) << 1))
    %if %5
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_cvt_f32_f16_e64 2-5 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x18b, %1, %2, k(0), k(0), %3, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cvt_f32_f16_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%3) >> 0) & 1) | ((((%4) >> 0) & 1) << 1))
    %if %5
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_exp_f32_e64 2-5 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x1a5, %1, %2, k(0), k(0), %3, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_exp_f32_e64", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%3) >> 0) & 1) | ((((%4) >> 0) & 1) << 1))
    %if %5
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_fma_f32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x14b, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_fma_f32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_bfe_u32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x148, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_bfe_u32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_bfe_i32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x149, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_bfe_i32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_bfi_b32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x14a, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_bfi_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_alignbit_b32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x14e, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_alignbit_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_alignbyte_b32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x14f, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_alignbyte_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_min3_f32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x151, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_min3_f32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_min3_i32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x152, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_min3_i32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_max3_f32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x154, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_max3_f32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_max3_i32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x155, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_max3_i32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_med3_f32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x157, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_med3_f32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_med3_i32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x158, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_med3_i32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_div_fixup_f32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x15f, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_div_fixup_f32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_div_fmas_f32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x16f, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_div_fmas_f32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_xor3_b32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x178, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_xor3_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_perm_b32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x344, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_perm_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_lshl_add_u32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x346, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_lshl_add_u32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_add_lshl_u32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x347, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_add_lshl_u32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_add3_u32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x36d, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_add3_u32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_lshl_or_b32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x36f, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_lshl_or_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_and_or_b32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x371, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_and_or_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_or3_b32 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x372, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_or3_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_mad_u32_u24 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x143, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mad_u32_u24", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_mad_i32_i24 4-7 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x142, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mad_i32_i24", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_mul_lo_u32 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x169, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mul_lo_u32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_mul_hi_u32 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x16a, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mul_hi_u32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_ldexp_f32 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x362, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_ldexp_f32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_mbcnt_lo_u32_b32 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x365, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mbcnt_lo_u32_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_bcnt_u32_b32 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x364, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_bcnt_u32_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_permlane16_b32 4-7 0, 0, 0
    _HZ_PERM
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x377, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_permlane16_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_permlanex16_b32 4-7 0, 0, 0
    _HZ_PERM
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x378, %1, %2, %3, %4, %5, %6, %7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_permlanex16_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%5) >> 0) & 1) | ((((%6) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%5) >> 1) & 1) | ((((%6) >> 1) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 2) & 1) | ((((%6) >> 2) & 1) << 1))
    %if %7
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_pack_b32_f16 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x311, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_pack_b32_f16", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_readlane_b32 3-6 0, 0, 0
    _HZ_VALU %1, 1
%%p:
    _VOP3 0x360, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_readlane_b32", 0
    _K 2, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_writelane_b32 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x361, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_writelane_b32", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 1, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_lshlrev_b64 3-6 0, 0, 0
    _HZ_VALU -1, 1
%%p:
    _VOP3 0x2ff, %1, %2, %3, k(0), %4, %5, %6, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_lshlrev_b64", 0
    _K 1, %1, 2, 0
    _K 3, %2, 1, ((((%4) >> 0) & 1) | ((((%5) >> 0) & 1) << 1))
    _K 3, %3, 2, ((((%4) >> 1) & 1) | ((((%5) >> 1) & 1) << 1))
    %if %6
    _KT "clamp"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro v_div_scale_f32 5-6 0
    _HZ_VALU %2, 1
%%p:
    _VOP3B 0x16d, %1, %2, %3, %4, %5, %6
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_div_scale_f32", 0
    _K 1, %1, 1, 0
    _K 2, %2, 1, 0
    _K 3, %3, 1, ((((%6) >> 0) & 1) | ((((0) >> 0) & 1) << 1))
    _K 3, %4, 1, ((((%6) >> 1) & 1) | ((((0) >> 1) & 1) << 1))
    _K 3, %5, 1, ((((%6) >> 2) & 1) | ((((0) >> 2) & 1) << 1))
    db 0
    __SECT__
%endif
%endmacro
%macro v_add_co_u32 4-5 0
    _HZ_VALU %2, 1
%%p:
    _VOP3B 0x30f, %1, %2, %3, %4, k(0), %5
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_add_co_u32", 0
    _K 1, %1, 1, 0
    _K 2, %2, 1, 0
    _K 3, %3, 1, ((((%5) >> 0) & 1) | ((((0) >> 0) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 1) & 1) | ((((0) >> 1) & 1) << 1))
    db 0
    __SECT__
%endif
%endmacro
%macro v_sub_co_u32 4-5 0
    _HZ_VALU %2, 1
%%p:
    _VOP3B 0x310, %1, %2, %3, %4, k(0), %5
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_sub_co_u32", 0
    _K 1, %1, 1, 0
    _K 2, %2, 1, 0
    _K 3, %3, 1, ((((%5) >> 0) & 1) | ((((0) >> 0) & 1) << 1))
    _K 3, %4, 1, ((((%5) >> 1) & 1) | ((((0) >> 1) & 1) << 1))
    db 0
    __SECT__
%endif
%endmacro
%macro v_mad_u64_u32 5-6 0
    _HZ_VALU %2, 1
%%p:
    _VOP3B 0x176, %1, %2, %3, %4, %5, %6
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mad_u64_u32", 0
    _K 1, %1, 2, 0
    _K 2, %2, 1, 0
    _K 3, %3, 1, ((((%6) >> 0) & 1) | ((((0) >> 0) & 1) << 1))
    _K 3, %4, 1, ((((%6) >> 1) & 1) | ((((0) >> 1) & 1) << 1))
    _K 3, %5, 2, ((((%6) >> 2) & 1) | ((((0) >> 2) & 1) << 1))
    db 0
    __SECT__
%endif
%endmacro
%macro v_add_co_ci_u32_e64 5-6 0
    _HZ_VALU %2, 1
%%p:
    _VOP3B 0x128, %1, %2, %3, %4, %5, %6
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_add_co_ci_u32_e64", 0
    _K 1, %1, 1, 0
    _K 2, %2, 1, 0
    _K 3, %3, 1, ((((%6) >> 0) & 1) | ((((0) >> 0) & 1) << 1))
    _K 3, %4, 1, ((((%6) >> 1) & 1) | ((((0) >> 1) & 1) << 1))
    _K 3, %5, 1, ((((%6) >> 2) & 1) | ((((0) >> 2) & 1) << 1))
    db 0
    __SECT__
%endif
%endmacro
%macro v_dot4_i32_iu8 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP3P 0x16, %1, %2, %3, %4, 0, 0, 0, 7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_dot4_i32_iu8", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    _K 3, %4, 1, 0
    _K 8, 3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_dot4_u32_u8 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP3P 0x17, %1, %2, %3, %4, 0, 0, 0, 7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_dot4_u32_u8", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    _K 3, %4, 1, 0
    _K 8, %5, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_dot2_f32_f16 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP3P 0x13, %1, %2, %3, %4, 0, 0, 0, 7, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_dot2_f32_f16", 0
    _K 1, %1, 1, 0
    _K 3, %2, 1, 0
    _K 3, %3, 1, 0
    _K 3, %4, 1, 0
    _K 8, %5, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro v_mov_b32_dpp 3-4 0
    _HZ_VALU -1, 0
%%p:
    _VOP1_DPP 0x01, %1
    _DPPW %2, %3, %4, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mov_b32_dpp", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 9, %3, 0, %4
    db 0
    __SECT__
%endif
%endmacro
%macro v_add_f32_dpp 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP2_DPP 0x03, %1, %3
    _DPPW %2, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_add_f32_dpp", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 1, %3, 1, 0
    _K 9, %4, 0, %5
    db 0
    __SECT__
%endif
%endmacro
%macro v_mul_f32_dpp 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP2_DPP 0x08, %1, %3
    _DPPW %2, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_mul_f32_dpp", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 1, %3, 1, 0
    _K 9, %4, 0, %5
    db 0
    __SECT__
%endif
%endmacro
%macro v_max_f32_dpp 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP2_DPP 0x10, %1, %3
    _DPPW %2, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_max_f32_dpp", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 1, %3, 1, 0
    _K 9, %4, 0, %5
    db 0
    __SECT__
%endif
%endmacro
%macro v_min_f32_dpp 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP2_DPP 0x0f, %1, %3
    _DPPW %2, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_min_f32_dpp", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 1, %3, 1, 0
    _K 9, %4, 0, %5
    db 0
    __SECT__
%endif
%endmacro
%macro v_max_i32_dpp 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP2_DPP 0x12, %1, %3
    _DPPW %2, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_max_i32_dpp", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 1, %3, 1, 0
    _K 9, %4, 0, %5
    db 0
    __SECT__
%endif
%endmacro
%macro v_max_u32_dpp 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP2_DPP 0x14, %1, %3
    _DPPW %2, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_max_u32_dpp", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 1, %3, 1, 0
    _K 9, %4, 0, %5
    db 0
    __SECT__
%endif
%endmacro
%macro v_add_nc_u32_dpp 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP2_DPP 0x25, %1, %3
    _DPPW %2, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_add_nc_u32_dpp", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 1, %3, 1, 0
    _K 9, %4, 0, %5
    db 0
    __SECT__
%endif
%endmacro
%macro v_min_u32_dpp 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP2_DPP 0x13, %1, %3
    _DPPW %2, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_min_u32_dpp", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 1, %3, 1, 0
    _K 9, %4, 0, %5
    db 0
    __SECT__
%endif
%endmacro
%macro v_cndmask_b32_dpp 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP2_DPP 0x01, %1, %3
    _DPPW %2, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_cndmask_b32_dpp", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 1, %3, 1, 0
    _K 9, %4, 0, %5
    db 0
    __SECT__
%endif
%endmacro
%macro v_fmac_f32_dpp 4-5 0
    _HZ_VALU -1, 0
%%p:
    _VOP2_DPP 0x2b, %1, %3
    _DPPW %2, %4, %5, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_fmac_f32_dpp", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 1, %3, 1, 0
    _K 9, %4, 0, %5
    db 0
    __SECT__
%endif
%endmacro
%macro ds_load_b32 2-3 0
    _HZ_LDS
%%p:
    _DS 0x36, %1, %2, 0, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_load_b32", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_load_b64 2-3 0
    _HZ_LDS
%%p:
    _DS 0x76, %1, %2, 0, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_load_b64", 0
    _K 1, %1, 2, 0
    _K 1, %2, 1, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_load_b128 2-3 0
    _HZ_LDS
%%p:
    _DS 0xff, %1, %2, 0, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_load_b128", 0
    _K 1, %1, 4, 0
    _K 1, %2, 1, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_load_u8 2-3 0
    _HZ_LDS
%%p:
    _DS 0x3a, %1, %2, 0, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_load_u8", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_load_i8 2-3 0
    _HZ_LDS
%%p:
    _DS 0x39, %1, %2, 0, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_load_i8", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_load_u16 2-3 0
    _HZ_LDS
%%p:
    _DS 0x3c, %1, %2, 0, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_load_u16", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_store_b32 2-3 0
    _HZ_LDS
%%p:
    _DS 0x0d, 0, %1, %2, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_store_b32", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_store_b64 2-3 0
    _HZ_LDS
%%p:
    _DS 0x4d, 0, %1, %2, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_store_b64", 0
    _K 1, %1, 1, 0
    _K 1, %2, 2, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_store_b128 2-3 0
    _HZ_LDS
%%p:
    _DS 0xdf, 0, %1, %2, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_store_b128", 0
    _K 1, %1, 1, 0
    _K 1, %2, 4, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_store_b8 2-3 0
    _HZ_LDS
%%p:
    _DS 0x1e, 0, %1, %2, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_store_b8", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_store_b16 2-3 0
    _HZ_LDS
%%p:
    _DS 0x1f, 0, %1, %2, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_store_b16", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_add_u32 2-3 0
    _HZ_LDS
%%p:
    _DS 0x00, 0, %1, %2, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_add_u32", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_add_f32 2-3 0
    _HZ_LDS
%%p:
    _DS 0x15, 0, %1, %2, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_add_f32", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_load_2addr_b32 4
    _HZ_LDS
%%p:
    _DS 0x37, %1, %2, 0, 0, %3, %4
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_load_2addr_b32", 0
    _K 1, %1, 2, 0
    _K 1, %2, 1, 0
    _K 10, %3, 0, 0
    _K 11, %4, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_store_2addr_b32 5
    _HZ_LDS
%%p:
    _DS 0x0e, 0, %1, %2, %3, %4, %5
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_store_2addr_b32", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 1, %3, 1, 0
    _K 10, %4, 0, 0
    _K 11, %5, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_bpermute_b32 3-4 0
    _HZ_LDS
%%p:
    _DS 0xb3, %1, %2, %3, 0, (%4) & 0xff, (%4) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_bpermute_b32", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 1, %3, 1, 0
    _K 6, %4, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro ds_swizzle_b32 2-3 0
    _HZ_LDS
%%p:
    _DS 0x35, %1, %2, 0, 0, (%3) & 0xff, (%3) >> 8
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "ds_swizzle_b32", 0
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 6, %3, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro global_load_u8 3-5 0, 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x08, %1, %2, 0, %3, %4, %5
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_load_u8", 0
    _K 1, %1, 1, 0
    %if (%3) == NUL
    _K 1, %2, 2, 0
    _KT "off"
    %else
    _K 1, %2, 1, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    %if %5
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro global_load_i8 3-5 0, 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x09, %1, %2, 0, %3, %4, %5
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_load_i8", 0
    _K 1, %1, 1, 0
    %if (%3) == NUL
    _K 1, %2, 2, 0
    _KT "off"
    %else
    _K 1, %2, 1, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    %if %5
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro global_load_u16 3-5 0, 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x0a, %1, %2, 0, %3, %4, %5
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_load_u16", 0
    _K 1, %1, 1, 0
    %if (%3) == NUL
    _K 1, %2, 2, 0
    _KT "off"
    %else
    _K 1, %2, 1, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    %if %5
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro global_load_i16 3-5 0, 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x0b, %1, %2, 0, %3, %4, %5
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_load_i16", 0
    _K 1, %1, 1, 0
    %if (%3) == NUL
    _K 1, %2, 2, 0
    _KT "off"
    %else
    _K 1, %2, 1, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    %if %5
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro global_load_b32 3-5 0, 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x0c, %1, %2, 0, %3, %4, %5
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_load_b32", 0
    _K 1, %1, 1, 0
    %if (%3) == NUL
    _K 1, %2, 2, 0
    _KT "off"
    %else
    _K 1, %2, 1, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    %if %5
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro global_load_b64 3-5 0, 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x0d, %1, %2, 0, %3, %4, %5
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_load_b64", 0
    _K 1, %1, 2, 0
    %if (%3) == NUL
    _K 1, %2, 2, 0
    _KT "off"
    %else
    _K 1, %2, 1, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    %if %5
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro global_load_b96 3-5 0, 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x0f, %1, %2, 0, %3, %4, %5
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_load_b96", 0
    _K 1, %1, 3, 0
    %if (%3) == NUL
    _K 1, %2, 2, 0
    _KT "off"
    %else
    _K 1, %2, 1, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    %if %5
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro global_load_b128 3-5 0, 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x0e, %1, %2, 0, %3, %4, %5
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_load_b128", 0
    _K 1, %1, 4, 0
    %if (%3) == NUL
    _K 1, %2, 2, 0
    _KT "off"
    %else
    _K 1, %2, 1, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    %if %5
    _KT "glc"
    %endif
    db 0
    __SECT__
%endif
%endmacro
%macro global_store_b8 3-4 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x18, 0, %1, %2, %3, %4, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_store_b8", 0
    %if (%3) == NUL
    _K 1, %1, 2, 0
    _K 1, %2, 1, 0
    _KT "off"
    %else
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro global_store_b16 3-4 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x1a, 0, %1, %2, %3, %4, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_store_b16", 0
    %if (%3) == NUL
    _K 1, %1, 2, 0
    _K 1, %2, 1, 0
    _KT "off"
    %else
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro global_store_b32 3-4 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x1c, 0, %1, %2, %3, %4, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_store_b32", 0
    %if (%3) == NUL
    _K 1, %1, 2, 0
    _K 1, %2, 1, 0
    _KT "off"
    %else
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro global_store_b64 3-4 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x1d, 0, %1, %2, %3, %4, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_store_b64", 0
    %if (%3) == NUL
    _K 1, %1, 2, 0
    _K 1, %2, 2, 0
    _KT "off"
    %else
    _K 1, %1, 1, 0
    _K 1, %2, 2, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro global_store_b96 3-4 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x1f, 0, %1, %2, %3, %4, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_store_b96", 0
    %if (%3) == NUL
    _K 1, %1, 2, 0
    _K 1, %2, 3, 0
    _KT "off"
    %else
    _K 1, %1, 1, 0
    _K 1, %2, 3, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro global_store_b128 3-4 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x1e, 0, %1, %2, %3, %4, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_store_b128", 0
    %if (%3) == NUL
    _K 1, %1, 2, 0
    _K 1, %2, 4, 0
    _KT "off"
    %else
    _K 1, %1, 1, 0
    _K 1, %2, 4, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro global_atomic_add_u32 3-4 0
    _HZ_VMEM %3
%%p:
    _GLOBAL 0x32, 0, %1, %2, %3, %4, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "global_atomic_add_u32", 0
    %if (%3) == NUL
    _K 1, %1, 2, 0
    _K 1, %2, 1, 0
    _KT "off"
    %else
    _K 1, %1, 1, 0
    _K 1, %2, 1, 0
    _K 2, %3, 2, 0
    %endif
    _K 6, %4, 0, 0
    db 0
    __SECT__
%endif
%endmacro
