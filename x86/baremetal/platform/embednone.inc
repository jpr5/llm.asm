; embednone.inc -- in place of embed.inc in an image without embeddings and reranking (EMBEDDINGS=0): POST /v1/embeddings and
; POST /v1/rerank are refused with a line that says so.  aarch64/baremetal/platform/embednone.inc is the same.
global api_vec, vec_done, vec_finalize

; api_vec(rdi = tcb)
api_vec:
    mov     [rel g_vtcb], rdi
    mov     edi, 404
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_none_code]
    xor     ecx, ecx
    lea     r8, [rel s_none]
    jmp     vec_fail

; vec_done(rdi = job) -> rax = 0: a decision has one frame
vec_done:
    xor     eax, eax
    ret

vec_finalize:
    jmp     decide_finalize

section .rodata
s_none_code:    db "not_supported", 0
s_none:         db "this server was built without embeddings (make EMBEDDINGS=1)", 0
section .text

