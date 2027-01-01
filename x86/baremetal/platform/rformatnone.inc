; rformatnone.inc -- in place of rformat.inc in an image without the module that writes answers in JSON (STRUCTURED=0; docs/STRUCTURED.md): a request
; for more than text is refused.
%if AF_PART == 1
.rf_js:
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .rf_next
%elif AF_PART == 2
    call    rf_check
    test    eax, eax
    jz      .rf_ok
    FAIL    "unsupported_parameter", "response_format", "response_format must be text: built without structured output (make STRUCTURED=1)"
.rf_ok:
    lea     rbp, [rel g_gen]
    mov     dword [rbp + GR_GKIND], 0
%elif AF_PART == 3
; rf_check() -> eax = 1: response_format asks for more than text
rf_check:
    push    r14
    push    r15
    sub     rsp, 8
    cmp     qword [rel c_rf_on], 0
    je      .text
    cmp     qword [rel c_rf_bad], 0
    jne     .more
    mov     r14, [rel c_rf_type]
    test    r14, r14
    jz      .more
    mov     r15, [rel c_rf_type_len]
    KEY     "text", .text
.more:
    mov     eax, 1
    jmp     .r
.text:
    xor     eax, eax
.r: add     rsp, 8
    pop     r15
    pop     r14
    ret
%endif
