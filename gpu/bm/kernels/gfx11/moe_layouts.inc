; ============================================================================
; kernels/gfx11/moe_layouts.inc - pack_layouts' rows for a stack of experts
; (a program's "perm experts"): the file's bits in every type, in the planes
; of the pack's other rows, rows on 16 bytes: an expert's down rows are short
; (512 values), and 256 bytes each would cost a third more of the card.
;   Q5_K row: the codes' low nibbles (K/2), the 16-byte headers (K/16), the
;             codes' high bits (K/8)
; Exact mode widens Q5_K and Q6_K rows as it reads them (k_moe.inc)
; ============================================================================
    dd WT_EXPERTS | WT_Q8_0, 32, 34, 34, 16, WT_Q8_0
    dq cv_q80
    dd WT_EXPERTS | WT_Q4_K, 256, 144, 144, 16, WT_Q4_K
    dq cv_q4k
    dd WT_EXPERTS | WT_Q5_K, 256, 176, 176, 16, WT_Q5_K
    dq cv_q5k_x
    dd WT_EXPERTS | WT_Q6_K, 256, 210, 210, 16, WT_Q6_K
    dq cv_q6k
    dd WT_EXPERTS | WT_BF16, 1, 2, 4, 16, WT_F32        ; (perm floats: the router and the shared expert's gate)
    dq cv_bf16x
section .text
; Q5_K: GGUF blocks {16-byte header, 32 bytes of high bits, 128 code bytes} -> the three planes
cv_q5k_x:
    mov rcx,rdx
    shr rcx,8
    shl rcx,4
    mov rax,rdx
    shr rax,1
    lea r8,[rdi+rax]                    ; headers
    lea r9,[r8+rcx]                     ; high bits
    shr rcx,4
.b: test rcx,rcx
    jz .r
    movdqu xmm0,[rsi]
    movdqu [r8],xmm0
    movdqu xmm0,[rsi+16]
    movdqu xmm1,[rsi+32]
    movdqu [r9],xmm0
    movdqu [r9+16],xmm1
%assign o 0
%rep 8
    movdqu xmm0,[rsi+48+o]
    movdqu [rdi+o],xmm0
%assign o o + 16
%endrep
    add r8,16
    add r9,32
    add rdi,128
    add rsi,176
    dec rcx
    jmp .b
.r: ret
; BF16: an f32's upper half
cv_bf16x:
    movzx eax,word [rsi]
    shl eax,16
    mov [rdi],eax
    add rsi,2
    add rdi,4
    dec rdx
    jnz cv_bf16x
    ret
section .data
