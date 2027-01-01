; rformat.inc -- the module that writes answers in JSON (docs/STRUCTURED.md), in an image: response_format's json_schema, read and checked as
; server/structured.go does it. api.asm includes it once for each AF_PART. Without the module (STRUCTURED=0) rformatnone.inc is in its place.
%if STRUCTURED == 0
%include "rformatnone.inc"
%elif AF_PART == 1                        ; (api_chat) response_format's "json_schema"
.rf_js:                                 ; {"name": "...", "schema": {...}, "strict": b}
    call    js_null
    test    eax, eax
    jnz     .rf_next
    mov     qword [rel c_rf_schema], 0
    mov     qword [rel c_rf_js_ok], 0
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '{'
    je      .js_open
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .rf_next
.js_open:
    mov     qword [rel c_rf_js_ok], 1
    inc     r12
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .js_key
    inc     r12
    jmp     .rf_next
.js_key:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    call    js_null
    test    eax, eax
    jnz     .js_null
    KEY     "name", .js_name
    KEY     "strict", .js_strict
    KEY     "schema", .js_schema
.js_skip:
    call    js_skip
    test    eax, eax
    jnz     .bad_json
.js_next:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .js_key
    cmp     eax, '}'
    jne     .bad_json
    jmp     .rf_next
.js_null:                               ; "schema": null is no schema
    KEY     "schema", .js_noschema
    jmp     .js_next
.js_noschema:
    mov     qword [rel c_rf_schema], 0
    jmp     .js_next
.js_name:
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '"'
    je      .js_skip
.js_wrong:
    mov     qword [rel c_rf_js_ok], 0
    jmp     .js_skip
.js_strict:
    call    js_bool
    test    edx, edx
    jz      .js_wrong
    jmp     .js_next
.js_schema:                             ; kept as it is: escapes stay escaped
    mov     r14, r12
    call    js_raw
    test    eax, eax
    jnz     .bad_json
    mov     [rel c_rf_schema], r14
    mov     rax, r12
    sub     rax, r14
    mov     [rel c_rf_schema_len], rax
    jmp     .js_next
%elif AF_PART == 2                      ; (api_chat) the refusals, and what the answer has to be
.rf:
    call    rf_check                    ; rax = 0 or a FAIL below, rdx = grammar kind
    cmp     eax, 1
    je      .rf1
    cmp     eax, 2
    je      .rf2
    cmp     eax, 3
    je      .rf3
    cmp     eax, 4
    je      .rf4
    cmp     eax, 5
    je      .rf5
    jmp     .rf_ok
.rf1:
    FAIL    "invalid_value", "response_format", "response_format must be an object with a type"
.rf2:
    FAIL    "invalid_value", "response_format.type", "response_format.type must be text, json_object or json_schema"
.rf3:
    FAIL    "invalid_value", "response_format.json_schema", "response_format.json_schema must be an object with a schema"
.rf4:
    FAIL    "invalid_value", "response_format.json_schema.schema", "response_format.json_schema.schema is required"
.rf5:
    FAIL    "invalid_schema", "response_format", "response_format: schema too large (at most 131072 bytes)"
.rf_think:
    FAIL    "unsupported_parameter", "response_format", "response_format cannot be combined with thinking (think / enable_thinking)"
.rf_ok:
    lea     rbp, [rel g_gen]
    mov     [rbp + GR_GKIND], edx
    test    edx, edx
    jz      .rf_set
    cmp     qword [rel c_tools], 0
    je      .rf_alone
    FAIL    "unsupported_parameter", "response_format", "response_format cannot be combined with tools"
.rf_alone:
    cmp     qword [rel c_think], 1      ; (asked for: without the switch it is off here)
    je      .rf_think
    test    qword [rel g_engine_info + EI_THINK], 2
    jz      .rf_set
    mov     qword [rel c_think], 0
.rf_set:
    mov     rax, [rel c_rf_schema_len]
    mov     [rbp + GR_SCHEMA_LEN], eax
    mov     rax, [rel c_rf_schema]
    mov     [rbp + GR_SCHEMA], rax
%elif AF_PART == 3
; rf_check() -> rax = 0, or which response_format refusal (1 .. 5, api_chat);
; rdx = GR_GKIND. A schema is compacted in place (as json.Compact).
rf_check:
    push    r14
    push    r15
    sub     rsp, 8
    xor     eax, eax
    xor     edx, edx
    cmp     qword [rel c_rf_on], 0
    je      .r
    mov     eax, 1
    cmp     qword [rel c_rf_bad], 0
    jne     .r
    mov     r14, [rel c_rf_type]
    mov     eax, 2
    test    r14, r14
    jz      .r
    mov     r15, [rel c_rf_type_len]
    KEY     "text", .text
    KEY     "json_object", .object
    KEY     "json_schema", .schema
    mov     eax, 2
    xor     edx, edx
    jmp     .r
.text:
    xor     eax, eax
    xor     edx, edx
    jmp     .r
.object:
    xor     eax, eax
    mov     edx, 1
    jmp     .r
.schema:
    mov     eax, 3
    xor     edx, edx
    cmp     qword [rel c_rf_js_ok], 0
    je      .r
    mov     eax, 4
    mov     rsi, [rel c_rf_schema]
    test    rsi, rsi
    jz      .r
    mov     rcx, [rel c_rf_schema_len]
    add     rcx, rsi                    ; end
    mov     rdi, rsi                    ; write
    xor     r8d, r8d                    ; in a string
.c: cmp     rsi, rcx
    jae     .cdone
    movzx   eax, byte [rsi]
    inc     rsi
    test    r8d, r8d
    jnz     .instr
    cmp     eax, ' '
    jbe     .c                          ; blanks between tokens
    cmp     eax, '"'
    sete    r8b
    mov     [rdi], al
    inc     rdi
    jmp     .c
.instr:
    mov     [rdi], al
    inc     rdi
    cmp     eax, '"'
    je      .send
    cmp     eax, '\'
    jne     .c
    cmp     rsi, rcx
    jae     .cdone
    mov     al, [rsi]
    inc     rsi
    mov     [rdi], al
    inc     rdi
    jmp     .c
.send:
    xor     r8d, r8d
    jmp     .c
.cdone:
    sub     rdi, [rel c_rf_schema]
    mov     [rel c_rf_schema_len], rdi
    mov     eax, 5
    xor     edx, edx
    cmp     rdi, 131072
    ja      .r
    xor     eax, eax
    mov     edx, 2
.r: add     rsp, 8
    pop     r15
    pop     r14
    ret
%endif
