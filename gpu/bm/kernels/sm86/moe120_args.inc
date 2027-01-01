; ============================================================================
; kernels/sm86/moe120_args.inc - the predicates of moe120_rows.inc: a row's own,
; for gpt-oss alone
; ============================================================================
p_oss:                                  ; -> eax 1: the file is a gpt-oss
    xor eax,eax
    cmp dword [rel g_arch_buf+4],'oss'
    sete al
    ret
%macro P_OSS 1-2                        ; P_OSS p[, name]: name_o (p_o), the predicate p for that model
%if %0 == 2
%2_o:
%else
%1_o:
%endif
    call p_oss
    test eax,eax
    jnz %1
    ret
%endmacro
P_OSS p_h_k64
P_OSS p_go_norm_qf
P_OSS p_gr_few
P_OSS p_h_gs
P_OSS p_h_rope_b
P_OSS p_h_att_bw
P_OSS p_h_att_t
P_OSS p_h_att_cw
P_OSS p_h_att, p_h_att_o
P_OSS p_h_att_2
P_OSS p_h_att_4
P_OSS p_go_pair
P_OSS p_go_route2
P_OSS p_go_route
P_OSS p_ml_few
P_OSS p_ml_glu

; Nemotron's (nemo120_rows.inc)
P_NH p_nh_k128, p_h_k128
P_NH p_nh_k256, p_k256
P_NH p_nh_attq, p_mu_attq
P_NH p_nh_att1, p_mu_att1
P_NH p_nh_att, p_mu_att
P_NH p_nh_attf, p_mu_wide_f
P_NH p_nh_ml_few, p_ml_few
P_NH p_nh_ml_glu, p_ml_glu
a_f16p:                                 ; k_f16p (gpu/arm64/f16p.asm): a CTA a row
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x170],eax
    mov eax,[rsi+OPA_ROWS]
    GRID eax,1,1
    ret
p_mu_wide_f:
    call p_mu_wide
    test eax,eax
    jnz p_mu_attf
    ret

; p_x_mm_odd_g: rows that upstream's Q6_K GEMM hasn't in tiles of 128
p_x_mm_odd_g:
    xor eax,eax
    test dword [rdi+OPA_M],127
    jnz p_x_mm_g
    ret
; Gemma 4's (gemma120_rows.inc)
%macro P_GM 1                           ; p_g: the predicate p for that model
%1_g:
    call p_gm_q8e
    test eax,eax
    jnz %1
    ret
%endmacro
P_GM p_gm_route_1
P_GM p_gm_route_c
P_GM p_gm_route
P_GM p_x_mm
P_GM p_k256
P_GM p_ml_few
P_GM p_ml_glu
P_GM p_gr_few
P_GM p_h_gs
P_GM p_h_gs_l_nb
P_GM p_h_gs_h_nb
P_NEWB p_gm_attb_256
P_NEWB p_gm_attb_512
P_NEWW p_ml_few_g
P_NEWW p_gm_gr
p_gm_rope_256_r:                        ; ... on a card that has run it
    call p_gm_rope_256
    jmp p_gm_ran
p_gm_rope_512_r:
    call p_gm_rope_512
    jmp p_gm_ran

p_gr_n: jmp p_gr
