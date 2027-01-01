; ============================================================================
; evidence.inc -- what evidence.asm gives attest.asm (Azure, Intel TDX) and
; nitro.asm (AWS)
; ============================================================================

%define BUILD_MAX       1048576         ; a build manifest is a few KiB, and the answer has 4 MiB

extern tcg2_locate, tcg2_extend, log_copy, ob_hex, ob_b64, ob_events, ob_receipt, ob_end, sha_of, parse_nonce, which_receipt, att_bind, der_len
extern st_proof                         ; steer.asm
extern ev_config, ev_steer, ev_manifest, ev_model, ev_firmware, ev_ple, hexdig, s_c_failed, s_m_failed, s_c_nonce, s_m_nonce, s_c_notfound, s_m_off
extern g_att_fail, g_att_cfg_absent, g_att_build, g_att_build_len, g_att_build_absent, g_att_model_absent, g_att_fw_absent
extern g_att_log, g_att_log_len, g_att_log_events, g_att_ndig, g_att_dig, g_att_dummy, g_att_nonce, g_att_zero

; EPUTS "text": a literal on the firmware console
%macro  EPUTS 1+
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    lea     rdi, [rel %%s]
    call    efi_puts
%endmacro

; OBS "text": a literal into the answer
%macro  OBS 1+
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    lea     rdi, [rel %%s]
    call    ob_s
%endmacro
