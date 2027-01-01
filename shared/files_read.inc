; files_read.inc -- main.asm: what READY says of the files beside the model (file_rules.inc). aarch64/files_read.inc is the same.

%if PLE_ARG
extern ple_tab
%endif

section .text

; files_read() -> eax: the bits for READY's feature word; 0 without --mtp and --ple
files_read:
    push    rbx                         ; 1 push + ret = 16
    xor     ebx, ebx
%if PLE_ARG
    cmp     qword [rel g_ple_path], 0
    je      .no_table
    mov     ebx, FR_USED * W_FEAT_TABLE
    mov     eax, FR_NO_READER * W_FEAT_TABLE
    cmp     qword [rel ple_tab], 0
    cmove   ebx, eax
.no_table:
    cmp     qword [rel g_mtp_path], 0
    je      .ret
    call    files_layer
    or      ebx, eax
%endif
.ret:
    mov     eax, ebx
    pop     rbx
    ret

; files_layer() -> eax: the bits of --mtp's file.  It counts as used only when what guesses with it is there: the memory that a request's first
; guess would ask for is asked for here.  A function of its own: the images take no such file (scripts/image_parts_x86.tsv)
files_layer:
%if GR_LY
    cmp     dword [rel gs_mode], 0
    je      .off
    cmp     dword [rel gs_lmode], 0
    je      .off
    GL_NONE .cannot
    sub     rsp, 8                      ; 8 + ret = 16
    call    gr_batch_ok
    test    rax, rax
    jz      .without
    GL      ready
    test    eax, eax
    jz      .without
    add     rsp, 8
    mov     eax, FR_USED * W_FEAT_LAYER
    ret
.off:
    mov     eax, FR_OFF * W_FEAT_LAYER
    ret
.without:
    add     rsp, 8
.cannot:
%endif
    mov     eax, FR_CANNOT * W_FEAT_LAYER
    ret
