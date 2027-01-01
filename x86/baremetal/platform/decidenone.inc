; decidenone.inc -- in place of what decide.asm has in an image without decide (DECIDE=0): POST /v1/decide is refused with a line
; that says so.  aarch64/baremetal/platform/decidenone.inc is the same.
extern conn_in, k_memset, vec_fail, g_vtcb, s_t_invalid
section .text
global api_decide, decide_finalize, store_over

; store_over(rdi = tcb): the request is over: the first of the inputs that embeddings or rerank had, whose number was in the job
store_over:
    call    conn_in
    mov     rdi, rax
    mov     esi, OVER
    mov     edx, 256
    jmp     k_memset

; api_decide(rdi = tcb)
api_decide:
    mov     [rel g_vtcb], rdi
    mov     edi, 404
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_none_code]
    xor     ecx, ecx
    lea     r8, [rel s_none]
    jmp     vec_fail

decide_finalize:                        ; (no job is ever one of its)
    ret

section .rodata
s_none_code:    db "not_supported", 0
s_none:         db "this server was built without decide (make DECIDE=1)", 0
