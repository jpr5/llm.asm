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

; what other models' lists ask for: not here (sm120_absent.inc)
x_mg_gelu:
    xor eax,eax
    ret
p_gr_n: jmp p_gr
