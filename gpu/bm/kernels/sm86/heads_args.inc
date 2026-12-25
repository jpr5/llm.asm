; ============================================================================
; kernels/sm86/heads_args.inc - argument writers and predicates of
; heads_rows.inc (heads of 64; Q8_0 rows of 128 k values, k odd)
; ============================================================================
%define HD_W    64

; p_h_width(rdi = OPA) -> ZF set, eax 0: heads of 64, every rotary dim, one to
; eight query heads a KV head (ecx: how many); ZF clear, eax 0: not
p_h_width:
    cmp dword [rdi+ATA_HDIM],HD_W
    jne .no
    mov ecx,[rdi+ATA_ROT]
    test ecx,ecx
    jz .rot
    cmp ecx,HD_W
    jne .no
.rot:
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .no
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    mov ecx,eax
    test edx,edx
    pop rdx
    jnz .no
    lea eax,[rcx-1]
    cmp eax,8
    jae .no
    xor eax,eax
    ret
.no:
    xor eax,eax
    cmp esp,0                           ; (ZF clear)
    ret

; the RoPE rows: halves (fast: llama's rows are permuted to them at upload),
; halves after the q, k, v biases, adjacent pairs; no q / k norm
p_h_rope:
    xor r8d,r8d
    jmp p_h_rope_f
p_h_rope_b:
    mov r8d,ATF_BIAS
    jmp p_h_rope_f
p_h_rope_p:
    mov r8d,ATF_PAIRS
p_h_rope_f:
    call p_h_width
    jne .r
    mov ecx,[rdi+ATA_FLAGS]
    and ecx,ATF_NOT_PLAIN | ATF_QKNORM
    cmp ecx,r8d
    sete al
.r: ret

; one token's RoPE and attention: the attention reads the q|k|v this RoPE wrote
p_h_pair:
    xor r8d,r8d
    jmp p_h_pair_f
p_h_pair_b:
    mov r8d,ATF_BIAS
p_h_pair_f:
    call p_h_rope_f
    test eax,eax
    jz .r
    xor eax,eax
    test rdx,rdx
    jz .r
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdx+OPA_IN]
    sete al
.r: ret

; attention: _2, _4: at most so many query heads a KV head
p_h_att_2:
    mov r8d,2
    jmp p_h_att_n
p_h_att_4:
    mov r8d,4
    jmp p_h_att_n
p_h_att:
    mov r8d,8
p_h_att_n:
    call p_h_width
    jne .r
    cmp ecx,r8d
    ja .r
    test dword [rdi+ATA_FLAGS],ATF_NOT_PLAIN
    setz al
.r: ret

p_h_att_k128:                           ; an output row of 128 k values, k odd
    call p_h_att
    test eax,eax
    jnz p_h_k128
    ret

; exact, a prompt chunk's rows: four query heads a KV head and at most 96
; chunks of 512 positions (64 records in shared memory, 32 in an output row)
p_h_att_b:
    call p_h_att
    test eax,eax
    jz .r
    cmp ecx,4
    sete al
    cmp dword [rdi+ATA_KVSTRIDE],96 * 512 * HD_W * 4
    jbe .r
    xor eax,eax
.r: ret

p_h_att_o:                              ; any number of heads, at most 72 chunks (k_x_attn_o_h64)
    call p_h_att
    cmp dword [rdi+ATA_KVSTRIDE],72 * 512 * HD_W * 4
    jbe .r
    xor eax,eax
.r: ret

p_h_att_d:                             ; one token, any number of heads (k_x_attn_d_h64)
    call p_h_att
    jmp x_d_fits

p_h_att_bw:                             ; the same with a window or sinks: groups of 8 too
    call p_h_att
    test eax,eax
    jz .r
    cmp ecx,8
    je .c
    cmp ecx,4
    sete al
.c: cmp dword [rdi+ATA_KVSTRIDE],96 * 512 * HD_W * 4
    jbe .r
    xor eax,eax
.r: ret

p_h_att_t:                              ; four or more: K through a shared tile
    call p_h_att
    test eax,eax
    jz .r
    cmp ecx,4
    setae al
.r: ret

; exact, one token: four query heads a KV head, a cache of whole tiles of 32
; positions, at most 128 chunks, whose outputs fit FMT_Q8E's rows (p_x_att_c)
p_h_att_cw:                             ; the same with a window or sinks: groups of 8 too
    call p_h_att
    test eax,eax
    jz p_h_att_c.r
    cmp ecx,8
    je p_h_att_c.g
    jmp p_h_att_c.f
p_h_att_c:
    call p_h_att
    test eax,eax
    jz .r
.f: cmp ecx,4
    jne .no
.g: mov eax,[rdi+ATA_KVSTRIDE]
    test eax,32 * HD_W * 4 - 1
    jnz .no
    add eax,512 * HD_W * 4 - 1
    shr eax,17                          ; / (512 x 256)
    cmp eax,128
    ja .no
    imul eax,[rdi+ATA_NH]
    imul eax,eax,(4 * HD_W * 4 + 32) / 4
    cmp eax,[rel x_q8e_n]
    ja .no
    mov eax,1
.r: ret
.no:
    xor eax,eax
    ret

; Q8_0 rows of 128 k values, k odd; p_h_mm: and 64 k output rows
p_h_mm:
    xor eax,eax
    test dword [rdi+OPA_M],63
    jnz p_h_k128.r
p_h_k128:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    mov ecx,[rdi+OPA_K]
    and ecx,255
    cmp ecx,128
    sete al
.r: ret

; Q8_0 rows of 128 k + 64 values; p_h_mm64: and 64 k output rows
p_h_mm64:
    xor eax,eax
    test dword [rdi+OPA_M],63
    jnz p_h_k64.r
p_h_k64:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    mov ecx,[rdi+OPA_K]
    cmp ecx,128
    jb .r
    and ecx,127
    cmp ecx,64
    sete al
.r: ret

; ... of any 64 k values, 64 k output rows: k_x_gs_q80
p_h_gs:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],63
    jnz .r
    cmp dword [rdi+OPA_K],128
    jb .r
    test dword [rdi+OPA_K],63
    setz al
.r: ret

; ... of up to 7 tokens: the eight-lane GEMV (a prompt's GEMMs work 32 tokens at a time)
; (p_h_gv: of 64 k values, any k from 2 on)
; exact_gemvr.inc's Q8_0 rows: whole 32-blocks; p_gr_few: fewer than eight tokens
p_gr_few:
    cmp dword [rdi+OPA_ROWS],1
    ja p_h_gv
p_gr:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],31
    setz al
.r: ret
p_h_gv64:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],8
    jb p_h_k64
    ret
p_h_gv:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],8
    jae .r
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdi+OPA_K],128
    jb .r
    test dword [rdi+OPA_K],63
    setz al
.r: ret

; k_h_embed_q80: a_x_embed's bank, a CTA more for the values past the last 256
a_h_embed:
    call a_x_embed
    inc dword [rcx+12*4]
    ret

; k_h_attn: k_x_attn's bank and block, B; 32 tokens a CTA
a_h_attn:
    call a_x_attn
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    add eax,31
    shr eax,5
    mov [rcx+13*4],ax
    ret

; the windowed kernels: a_x_attn's bank, the window and the sinks
a_x_attn_w:
    mov eax,[rsi+ATA_WINDOW]
    mov [rdi+0x1a0],eax
    mov rax,[rsi+ATA_SINK]
    mov [rdi+0x1a8],rax
    jmp a_x_attn

a_x_attn_bwk:                           ; ... its chunks' outputs kept
    call a_x_attn_bw
    jmp x_keep
a_x_attn_bw:                            ; the same, 8 tokens a CTA
    call a_x_attn_w
    jmp a_x_attn_b.b

; k_h_attn, then k_h_quant_q8 on its rows
a_h_attn_q:
    call a_h_attn
    push rbx
    push r12
    mov rbx,rsi
    mov r12,rdx
    QNEW k_h_quant_q8, 48, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    lea r8,[rax+256+0x160]
    mov rcx,[r12+OC_Q8B]
    mov [r8],rcx
    mov rcx,[r12+OC_Q8B_SC]
    mov [r8+8],rcx
    mov rcx,[rbx+OPA_OUT_VA]
    mov [r8+0x10],rcx
    mov qword [r8+0x18],0               ; no norm
    mov rcx,[r12+OC_STATE]
    mov [r8+0x20],rcx
    mov ecx,[rbx+OPA_K]
    mov [r8+0x28],ecx
    mov rcx,rax
    push rcx
    mov edi,[rbx+OPA_ROWS]
    call pack_bpad
    pop rcx
    QG rcx, eax, 1, 1
.r: pop r12
    pop rbx
    ret

; k_x_attn_c_h64, then k_x_attn_m_h64: a_x_attn_c's launches (exact_args.inc)
; with rows of 64 floats
a_h_attn_cw:                            ; with a window, sinks and groups of 8
    mov eax,[rsi+ATA_WINDOW]
    mov [rdi+0x1b8],eax
    mov rax,[rsi+ATA_SINK]
    mov [rdi+0x1c0],rax
    stc
    jmp a_h_attn_c.w
a_h_attn_c:
    clc
.w: push rbx
    push r12
    push r13
    sbb r13d,r13d                       ; -1: a window's kernels
    call a_x_attn
    mov eax,[rsi+ATA_KVSTRIDE]
    add eax,512 * HD_W * 4 - 1
    shr eax,17
    mov [rdi+0x1b0],eax                 ; chunks of the cache
    mov r8d,eax
    call x_att_groups
    mov ebx,eax
    mov eax,r8d
    mov dword [rcx+18*4],(128 << 16) | X_QMD_VERSION
    GRID ebx,ax,1
    imul eax,ebx
    shl rax,10                          ; a chunk's four outputs
    mov r8,[rdx+OC_Q8E]
    mov [rdi+0x1a0],r8
    add r8,rax
    mov [rdi+0x1a8],r8
    mov r12,rdi
    test r13d,r13d
    jnz .mw
    QNEW k_x_attn_m_h64, 72, 0x1000, 128, 0, 0
    jmp .m
.mw:
    QNEW k_x_attn_mw_h64, 72, 0x1000, 128, 0, 0
.m: test rax,rax
    jz .r
    mov rcx,rax
    xor r8d,r8d
.cp:                                    ; the same bank
    mov rdx,[r12+0x160+r8]
    mov [rax+256+0x160+r8],rdx
    add r8d,8
    cmp r8d,0x68
    jb .cp
    QG rcx, ebx, 1, 1
.r: pop r13
    pop r12
    pop rbx
    ret

; one token's attention after HL_MIN positions or more (heads_long.inc's k_h_attn_l*)
%ifndef HL_BYTES                        ; (heads_long.inc)
%define HL_CTAS     16
%define HL_HEADS    128
%define HL_BYTES    (HL_HEADS * (HL_CTAS * (128 * 4 + 8) + 4))
%endif
%ifndef HL_MIN
%define HL_MIN      1024
%endif
extern zero_dev
section .data
align 8
hl_join:        dq 0                    ; the join's memory (HL_BYTES); hl_asked: asked for before
hl_asked:       dd 0
section .text
; hl_regime(edi = position) -> eax 1: from here on (pack_regime)
hl_regime:
    xor eax,eax
    test dword [rel ops_mode],PM_FTEST
    jz .r
    cmp edi,HL_MIN
    setae al
.r: ret

; p_hl(rdi = the RoPE's OPA, rsi = OC) -> eax 1: this position, shape and GPU, and the memory
p_hl:
    xor eax,eax
    cmp dword [rsi+OC_START],HL_MIN
    jb .r
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .r
    cmp dword [rdi+ATA_NH],HL_HEADS
    ja .r
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    mov r8d,edx
    pop rdx
    test r8d,r8d
    jnz .no
    dec eax
    cmp eax,8
    jae .no
    test eax,eax
    jnz .mem
    lea eax,[rcx+rcx]                   ; a head alone in its group: two CTAs a head, or as before
    cmp [rel ops_ctx+OC_SMS],eax
    jb .no
.mem:
    cmp qword [rel hl_join],0
    jne .yes
    cmp dword [rel hl_asked],0
    jne .no
    mov dword [rel hl_asked],1
    push rdi
    push rsi
    push rdx
    push rcx
    sub rsp,8
    mov edi,HL_BYTES
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .a
    mov [rel hl_join],rax
    mov rdi,rax
    mov edx,HL_BYTES
    call zero_dev                       ; the arrivals: 0 between launches
.a: add rsp,8
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    cmp qword [rel hl_join],0
    je .no
.yes:
    mov eax,1
.r: ret
.no:
    xor eax,eax
    ret

%macro P_HL 2                           ; %1: %2 (one token's fused rows before these) and p_hl
%1: call %2
    test eax,eax
    jnz p_hl
    ret
%endmacro
P_HL p_hl_pair, p_attn_pair
P_HL p_hl_pair_b, p_attn_pair_bias
P_HL p_hl_pair_64, p_h_pair
P_HL p_hl_pair_64b, p_h_pair_b

; the RoPE's launch (%2), then the attention's (r8 = its OPA)
%macro A_HL 2
%1: push r8
    push rdx
    sub rsp,8
    call %2
    add rsp,8
    pop rdx
    pop r8
    jmp hl_attn
%endmacro
A_HL a_hl_rope, a_rope_b
A_HL a_hl_rope_b, a_rope_b_bias
A_HL a_hl_rope_64, a_x_rope
A_HL a_hl_rope_64b, a_x_rope_v
hl_attn:
    push rbx
    push r12
    sub rsp,8
    mov rbx,r8
    mov r12,rdx
    cmp dword [rbx+ATA_HDIM],64
    je .h64
    QNEW k_h_attn_l, 200, 0x4800, 256, 0, 0
    jmp .n
.h64:
    QNEW k_h_attn_l_h64, 200, 0x4800, 256, 0, 0
.n: test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov rsi,rbx
    mov rdx,r12
    call a_hl_attn
.r: add rsp,8
    pop r12
    pop rbx
    ret

a_hl_attn:
    call a_x_attn
    mov dword [rcx+18*4],(256 << 16) | X_QMD_VERSION
    mov rax,[rel hl_join]
    mov [rdi+0x1a0],rax
    push rdx
    mov eax,[rel ops_ctx+OC_SMS]        ; S: a CTA an SM, HL_CTAS at most
    xor edx,edx
    div dword [rsi+ATA_NKV]
    cmp eax,HL_CTAS
    jbe .s
    mov eax,HL_CTAS
.s: cmp eax,1
    adc eax,0
    mov [rdi+0x1a8],eax
    mov r8d,eax
    add eax,65535
    xor edx,edx
    div r8d
    mov [rdi+0x1ac],eax
    pop rdx
    imul r8d,[rsi+ATA_NKV]
    GRID r8d,1,1
    ret
