; keepnone.inc -- in place of keep_calls.inc and keep.inc in an engine without the module that keeps the start of a prompt (KEPT=0;
; docs/build-your-own.md): READY doesn't offer it, a request with an owner is refused as one with an unknown flag, each prompt is read whole, and
; --keep-mem and its like end the engine with a line. aarch64/keepnone.inc is the same.
%define WF_KEPT             0
%macro KEPT_ASKED_MEM 0
    mov     rdi, r14
    call    kept_none
%endmacro
%macro KEPT_READY 0
    call    kept_state
%endmacro
%macro KEPT_BEGIN 0
%if LR_ON
    lea     rdi, [rel g_ctx]            ; which rotary factors it is read with
    mov     rdi, [rdi + CTX_KV_TABLE]
    mov     rsi, r14
    call    lr_start
%endif
%endmacro
%macro KEPT_CACHE 1
    xor     %1, %1
%endmacro
%macro KEPT_SLOT_BEGIN 0
%if LR_ON
    call    kp_cache
    mov     rdi, rax
    mov     rsi, r13
    call    lr_start
%endif
    xor     eax, eax
%endmacro
%macro KEPT_SLOT_SAID 0
    mov     esi, 40
%endmacro
%macro KEPT_SLOT_STAYS 0
    xor     r14d, r14d
%endmacro
%macro KEPT_SLOT_OTHER 0
    mov     ebx, edi
%endmacro
%macro KEPT_BSS 0
kc_bytes:         resq 1                ; one copy of a running state, 0: the model has none (guess_rows.inc)
%endmacro
%macro KEPT_SETTINGS 0
%endmacro
%macro KEPT_ASKED_SHARES 0
%endmacro
%macro KEPT_COPIES 0
%endmacro
%macro KEPT_FEATURES 0
%endmacro
%macro KEPT_TRIM 0
%endmacro
%macro KEPT_OWNER 0
%endmacro
%macro KEPT_IF_OWNER 1
%endmacro
%macro KEPT_RAN 0
%endmacro
%macro KEPT_END 0
%endmacro
%macro KEPT_SAID 0
%endmacro
%macro KEPT_OTHER 0
%endmacro
%macro KEPT_IF_RUNS 1
%endmacro
%macro KEPT_FROM 0
%endmacro
%macro KEPT_COPY 1
%endmacro
%macro KEPT_SLICE 0
%endmacro
%macro KEPT_KV_IN 0
%endmacro
%macro KEPT_TAB 0
%endmacro
%macro KEPT_WROTE 0
%endmacro
%macro KEPT_SLOT_ENDS 0
%endmacro
%macro KEPT_SLOT_HIGH 0
%endmacro
%macro KEPT_SLOT_END 0
%endmacro
%macro KEPT_SLOT_SLICE 0
%endmacro
%macro KEPT_FLAGS 0
%endmacro
