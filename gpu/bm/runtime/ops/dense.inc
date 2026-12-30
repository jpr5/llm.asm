; ============================================================================
; runtime/ops/dense.inc -- how a dense model's prompt is cut up for the GPU in fast mode (included by prog.asm, sm86): by a
; rule from the model's width and the GPU's SMs, so that a new model needs no line of its own.
;
; A matrix with W rows and C tokens is W / 128 x C / 128 tiles, one an SM at a time (kq128.inc). They go in waves, and the
; last one is seldom full. Two things keep the SMs busy:
; - the chunk: the smallest of 512, 1,024 and 2,048 tokens that gives a matrix of the model's width DN_WAVES waves, else 2,048.
;   On an L4 (58 SMs) 5,120 rows and 1,024 tokens are 5.5 waves, and 2,048 tokens read no faster; 4,096 rows are 4.4 waves,
;   and 2,048 tokens read 4% faster. More only takes the context's memory. A chunk is shorter where its buffers don't fit
;   (rows_fit);
; - the split (g_dn_split): the tiles of an uneven last wave are shared out among all SMs (kq128_args.inc kh_sk, p_kg).
; What follows from the first: a chunk of more than 512 tokens takes the attention that shares the cache among a group's
; heads from its first position on (heads_args.inc hw_early).
;
; The tables: which programs are dense, the GPUs that ran by the rule (TIE_FAST=t: any), and the models it's wrong for.
; ============================================================================
%define DN_WAVES        5
%define DN_CHUNK        1               ; the chunk by the rule (else rows_max's own)
%define DN_SPLIT        2
%define DN_WIDE         4               ; Gemma's attention with a group's heads together (gemma_wide.inc)

section .rodata
align 4
; general.architecture (12 bytes), what it takes
dn_archs:
%macro DN_ARCH 2
dn_%1:
%defstr %%s %1
%%n: db %%s
    times 12 - ($ - %%n) db 0
    dd %2
%endmacro
    DN_ARCH llama,   DN_CHUNK | DN_SPLIT
    DN_ARCH granite, DN_CHUNK | DN_SPLIT
    DN_ARCH phi3,    DN_CHUNK | DN_SPLIT
    DN_ARCH qwen2,   DN_CHUNK | DN_SPLIT
    DN_ARCH qwen3,   DN_CHUNK | DN_SPLIT
    DN_ARCH qwen35,  DN_CHUNK | DN_SPLIT
    DN_ARCH gemma4,  DN_SPLIT | DN_WIDE         ; (its chunks have 2,048 tokens: rows_max)
    dd 0
; SMs of the GPUs that have run by the rule: the L4, the A10G, the L40S
dn_cards:       dd 58, 80, 142, 0
; the exceptions: the architecture, the width, SMs, the chunk's tokens at most (0: 512, or rows_max's own), what it takes
dn_except:
%macro DN_NOT 5
    dd dn_%1 - dn_archs, %2, %3, %4, %5
%endmacro
    DN_NOT gemma4, 3840, 142, 0, DN_WIDE        ; the 12B on an L40S: 2% at most from the split, and then 2 of 72 chat texts had a KL over 0.05
    DN_NOT qwen35, 5120, 80, 1024, DN_CHUNK | DN_SPLIT  ; the 27B files on an A10G: 2,048 tokens are no faster and take a seventh of the context
    dd -1

section .text
; dn_chunks(rcx = the architecture's name) -> edx = g_dn_big: the tokens that a chunk of a dense file has at most in fast
; mode, or 0: MAX_CHUNK (another program, exact mode, a GPU that hasn't run by the rule); g_dn_split and g_dn_wide.  Keeps rax, rcx
dn_chunks:
    push rax
    push rcx
    push rbx
    push r12
    push r13
    xor r12d,r12d                       ; the chunk
    xor r13d,r13d                       ; DN_*
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .done
    ; the program
    lea rbx,[rel dn_archs]
.arch:
    cmp dword [rbx],0
    je .done
    xor edx,edx
.c: mov al,[rcx+rdx]
    cmp al,[rbx+rdx]
    jne .next
    inc edx
    test al,al
    jnz .c
    jmp .found
.next:
    add rbx,16
    jmp .arch
    ; the GPU
.found:
    mov edi,[rel gpu_sm_count]
    test edi,edi
    jz .done
    test dword [rel ops_mode],PM_FTEST
    jnz .rule
    lea rdx,[rel dn_cards]
.g: mov eax,[rdx]
    test eax,eax
    jz .done
    add rdx,4
    cmp eax,edi
    jne .g
.rule:
    lea rdi,[rel s_k_dim]
    call meta_value                     ; eax: the width
    jc .done
    mov edi,[rel gpu_sm_count]
    mov r13d,[rbx+12]
    ; an exception
    lea rdx,[rel dn_except]
    lea r8,[rel dn_archs]
    sub r8,rbx
    neg r8
.x: cmp dword [rdx],-1
    je .waves
    cmp r8d,[rdx]
    jne .xn
    cmp eax,[rdx+4]
    jne .xn
    cmp edi,[rdx+8]
    jne .xn
    mov r12d,[rdx+12]
    mov r13d,[rdx+16]
    jmp .done
.xn:
    add rdx,20
    jmp .x
.waves:
    test r13d,DN_CHUNK
    jz .done
    add eax,127
    shr eax,7                           ; tiles of the width
    imul edi,edi,DN_WAVES
    mov r12d,MAX_CHUNK
.w: mov edx,r12d
    shr edx,7
    imul edx,eax
    cmp edx,edi
    jae .big
    add r12d,r12d
    cmp r12d,BIG_CHUNK
    jb .w
.big:
    cmp r12d,MAX_CHUNK
    ja .done
    xor r12d,r12d
.done:
    mov [rel g_dn_big],r12d
    mov eax,r13d
    shr eax,1
    and eax,1                           ; DN_SPLIT
    mov [rel g_dn_split],eax
    shr r13d,2                          ; DN_WIDE
    mov [rel g_dn_wide],r13d
    mov edx,r12d
    pop r13
    pop r12
    pop rbx
    pop rcx
    pop rax
    ret
