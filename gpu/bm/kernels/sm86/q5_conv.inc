; ============================================================================
; kernels/sm86/q5_conv.inc - rows of the types that K-quants cannot hold (any
; multiple of 32 values), made Q8_0 rows on the host as they load
; ============================================================================

; cv_q50(rdi = dst row, rsi = src row, rdx = cols): a Q5_0 row (per 32 weights
; fp16 d, their high bits, their low nibbles; w = d (q - 16)) as the Q8_0 row
; of codes q - 16 and the same scales, as the CPU engines' loaders make it
cv_q50:
    lea r8,[rdi+rdx]                    ; the scales after the K codes
    shr rdx,5
.b: movzx eax,word [rsi]
    mov [r8],ax
    mov r9d,[rsi+2]                     ; the high bits, weight i at bit i
    xor ecx,ecx
.w: movzx eax,byte [rsi+6+rcx]          ; low nibbles: weight i, i + 16
    mov r10d,eax
    and eax,15
    shr r10d,4
    bt r9d,ecx
    jnc .l
    or eax,16
.l: lea r11d,[rcx+16]
    bt r9d,r11d
    jnc .h
    or r10d,16
.h: sub eax,16
    sub r10d,16
    mov [rdi+rcx],al
    mov [rdi+rcx+16],r10b
    inc ecx
    cmp ecx,16
    jb .w
    add rsi,22
    add rdi,32
    add r8,2
    dec rdx
    jnz .b
    ret
