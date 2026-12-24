; ============================================================================
; runtime/ops/recode.inc -- GGUF types that no kernel reads, rewritten row by
; row as Q6_K blocks while they are uploaded (included by prog.asm; for a
; program that takes the file's own layout, weights gguf). Q6_K's w = d s q
; (d FP16, s an int8 for each 16 weights, q -32 .. 31) holds every weight of
; these exactly:
;   Q3_K   d (sc - 32) q     sc 6 bits for each 16 weights, q -4 .. 3
;   IQ3_S  d (2 sc + 1) k    sc 4 bits for each 32, k odd, -15 .. 15
; From place on the tensor is a Q6_K one (TR_TYPE; TR_SRCT: the file's), with
; rows of its own behind the file's data. The file's stay on the GPU, unread.
; ============================================================================
%macro IQ3_NOTE 1+
%endmacro
%macro IQ3_ROWS 1-*
    dw %{1:-1}
%endmacro

section .rodata
align 8
recodes:                                ; as pack_layouts
    dd WT_Q3_K, 256, 110, 210, 1, 0
    dq rc_q3k
    dd WT_IQ3_S, 256, 110, 210, 1, 0
    dq rc_iq3s
recodes_end:
align 2
rc_grid:
%include "../../../../shared/iq3s_grid.inc"

section .bss
rc_q:           resb 256                ; a block's q + 32

section .text
; recode_of(edi = GGUF type) -> rax = its entry, or 0 (clobbers rcx)
recode_of:
    lea rax,[rel recodes]
.l: cmp [rax],edi
    je .r
    add rax,PL_SIZE
    lea rcx,[rel recodes_end]
    cmp rax,rcx
    jb .l
    xor eax,eax
.r: ret

; rc_blocks: a converter (rdi = device row, rsi = GGUF row, rdx = columns)
; around the block function r9: rsi = the block; it writes rc_q and the 16
; scales at rdi + 192, and keeps rbx, rsi, rdi
rc_q3k:
    lea r9,[rel rc_b_q3k]
    jmp rc_blocks
rc_iq3s:
    lea r9,[rel rc_b_iq3s]
rc_blocks:
    push rbx
    mov rbx,rdx
    shr rbx,8
    jz .d
.b: call r9
    ; ql [128] and qh [64] of the 256 values: a half's 32 l + i, l = 0 .. 3
    lea r8,[rel rc_q]
    xor ecx,ecx                         ; 0 .. 31, then 64 .. 95 of ql
    mov r10,rdi
    lea r11,[rdi+128]
.h: mov edx,32
.i: movzx eax,byte [r8+64]              ; ql[i]: 0 .. 31 | 64 .. 95 << 4
    shl eax,4
    mov cl,[r8]
    and cl,15
    or al,cl
    mov [r10],al
    movzx eax,byte [r8+96]              ; ql[i + 32]: 32 .. 63 | 96 .. 127 << 4
    shl eax,4
    mov cl,[r8+32]
    and cl,15
    or al,cl
    mov [r10+32],al
    mov al,[r8]                         ; qh[i]: the upper two bits of the four
    shr al,4
    mov cl,[r8+32]
    shr cl,4
    shl cl,2
    or al,cl
    mov cl,[r8+64]
    and cl,0x30
    or al,cl
    mov cl,[r8+96]
    and cl,0x30
    shl cl,2
    or al,cl
    mov [r11],al
    inc r8
    inc r10
    inc r11
    dec edx
    jnz .i
    add r8,96
    add r10,32
    lea rax,[rel rc_q+256]
    cmp r8,rax
    jb .h
    add rsi,110
    add rdi,210
    dec rbx
    jnz .b
.d: pop rbx
    ret

; Q3_K: a mask byte for each i of 32 at 0 (bit j / 32), 2-bit codes at 32 (32
; bytes a half, pair (j / 32) % 4), the scales' 4 + 2 bits at 96, d at 108
rc_b_q3k:
    push rbx
    lea r8,[rel rc_q]
    xor edx,edx                         ; j
.j: mov eax,edx
    and eax,31
    mov ebx,edx
    shr ebx,7
    shl ebx,5
    add ebx,eax
    movzx ebx,byte [rsi+rbx+32]
    movzx eax,byte [rsi+rax]
    mov ecx,edx
    shr ecx,5
    shr eax,cl
    and eax,1                           ; 0: q is 4 less
    add ecx,ecx
    and ecx,6
    shr ebx,cl
    and ebx,3
    lea eax,[rbx+rax*4+28]
    mov [r8+rdx],al
    inc edx
    cmp edx,256
    jb .j
    xor edx,edx
.s: mov eax,edx                         ; scale s: byte s % 8's nibble s / 8, byte 8 + s % 4's pair s / 4
    and eax,7
    movzx eax,byte [rsi+rax+96]
    mov ecx,edx
    shr ecx,3
    shl ecx,2
    shr eax,cl
    and eax,15
    mov ebx,edx
    and ebx,3
    movzx ebx,byte [rsi+rbx+104]
    mov ecx,edx
    shr ecx,2
    add ecx,ecx
    shr ebx,cl
    and ebx,3
    shl ebx,4
    lea eax,[rax+rbx-32]
    mov [rdi+rdx+192],al
    inc edx
    cmp edx,16
    jb .s
    mov ax,[rsi+108]
    mov [rdi+208],ax
    pop rbx
    ret

; IQ3_S: d at 0, 64 numbers of rows of four at 2, their ninth bits at 66, 256
; signs at 74, a 4-bit scale for each 32 at 106
rc_b_iq3s:
    push rbx
    push rbp
    lea r8,[rel rc_q]
    lea r10,[rel rc_grid]
    xor ebp,ebp                         ; j
.g: mov edx,ebp
    shr edx,2
    xor eax,eax
    bt [rsi+66],edx
    adc eax,eax
    shl eax,8
    mov al,[rsi+rdx+2]
    movzx ebx,word [r10+rax*2]
.w: mov eax,ebx
    and eax,15
    lea eax,[rax+rax+1]                 ; |k|
    mov ecx,eax
    neg ecx
    bt [rsi+74],ebp
    cmovc eax,ecx
    add eax,32
    mov [r8+rbp],al
    shr ebx,4
    inc ebp
    test ebp,3
    jnz .w
    cmp ebp,256
    jb .g
    xor edx,edx
.s: mov ecx,edx
    shr ecx,1
    shl ecx,2
    mov eax,[rsi+106]
    shr eax,cl
    and eax,15
    lea eax,[rax+rax+1]
    mov [rdi+rdx+192],al
    inc edx
    cmp edx,16
    jb .s
    mov ax,[rsi]
    mov [rdi+208],ax
    pop rbp
    pop rbx
    ret
