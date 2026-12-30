; ============================================================================
; runtime/ops/finite.inc -- fast mode and weights that are not finite
; (included by prog.asm, for every backend).
;
; An infinity or a NaN in a model file (a damaged one) has to end a request
; with "not finite" and no token (docs/EXACT.md, "Results that are not
; finite"). In exact mode most of them reach the logits, where the argmax finds
; them; behind a sigmoid gate one doesn't, so there the gates' rows are looked
; at (fin_gates).
; Fast mode's kernels make activation rows 8-bit, and there it is gone. No
; finite weight of a K-quant or an FP16 gives an infinity on the way: rows
; are normalized before every product. So the file's values are looked at
; once, as the rows are uploaded, while they are in the CPU's cache:
;   a row of the token embedding   its token id is kept (FIN_IDS at most), and
;                                  a request that reads that token gets no
;                                  answer from there on; the others do
;   any other weight, or an embedding that is the LM head too
;                                  every request would read it: none gets an
;                                  answer
; A run then costs one compare. "No answer" is what the argmax's own finding
; looks like: token -1, and a NaN in the logits for whoever reads them.
;
; Not looked at: exact mode's other weights (above), the metadata's numbers, and a
; second GGUF (Qwen4's table: read by the host, per token).
; ============================================================================
%define FIN_IDS         256

section .rodata
; type, bytes per block, where its FP16 scales are, how many (1 or 2)
fin_blocks:     dd WT_Q4_K, 144, 0, 2,  WT_Q5_K, 176, 0, 2,  WT_Q6_K, 210, 208, 1
                dd WT_Q4_0, 18, 0, 1,  WT_Q5_0, 22, 0, 1,  WT_Q5_1, 24, 0, 2
                dd WT_Q8_0, 34, 0, 1,  WT_IQ4_NL, 18, 0, 1,  WT_IQ4_XS, 136, 0, 1
                dd WT_Q3_K, 110, 108, 1,  WT_IQ3_S, 110, 0, 1,  -1, 0, 0, 0
align 16
fin_x32:        times 4 dd 0x7f800000   ; exponent bits
fin_x16:        times 8 dw 0x7c00
fin_xb16:       times 8 dw 0x7f80
k_fin_emb:      db "token_embd.weight"
K_FIN_EMB_LEN   equ $ - k_fin_emb
k_fin_out:      db "output.weight"
K_FIN_OUT_LEN   equ $ - k_fin_out
; the ends of the names of the tensors that a sigmoid comes after: length, text (Qwen3.5's gate is in attn_q)
%macro FIN_GATE 1
    db %%e - %%t
%%t: db %1
%%e:
%endmacro
fin_gates:
    FIN_GATE ".attn_gate.weight"
    FIN_GATE ".attn_qkv_gate.weight"
    FIN_GATE ".attn_q.weight"
    FIN_GATE ".ssm_beta.weight"
    FIN_GATE ".ssm_beta_alpha.weight"
    FIN_GATE ".ffn_gate_inp_shexp.weight"
    db 0
s_fin:          db "ops: the model file is damaged: a value that is not finite in ", 0

section .bss
alignb 8
fin_buf:        resb 128
fin_ids:        resd FIN_IDS
fin_n:          resd 1                  ; ids in fin_ids
fin_all:        resd 1                  ; 1: every request
fin_hit:        resd 1                  ; 1: this sequence read such a weight
fin_on:         resd 1                  ; the upload looks: 1 at every row (fast mode), 2 at the gates' (exact mode)

section .text
; fin_init(): before the upload
fin_init:
    xor eax,eax
    mov [rel fin_n],eax
    mov [rel fin_all],eax
    mov [rel fin_hit],eax
    inc eax
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .on
    inc eax
.on:
    mov [rel fin_on],eax
    ret

; fin_gate(rbx = tensor record) -> ZF 0: it is one of fin_gates. Keeps rax, rsi, rdi
fin_gate:
    push rsi
    push rdi
    lea r8,[rel fin_gates]
.g: movzx ecx,byte [r8]
    test ecx,ecx
    jz .r
    inc r8
    mov edx,[rbx+TR_NLEN]
    cmp edx,ecx
    jb .n
    mov rsi,[rbx+TR_NAME]
    add rsi,rdx
    sub rsi,rcx
    mov rdi,r8
    add r8,rcx
    repe cmpsb
    jne .g
    or ecx,1
.r: pop rdi
    pop rsi
    ret
.n: add r8,rcx
    jmp .g

; fin_row(rsi = a row of the file, edi = type, rdx = cols) -> eax 1: every
; value is finite (or the type is none of the above), 0; keeps rsi
fin_row:
    cmp edi,WT_F32
    je .f32
    cmp edi,WT_F16
    je .f16
    cmp edi,WT_BF16
    je .bf16
    cmp edi,WT_MXFP4
    je .mx
    lea r8,[rel fin_blocks]
.t: mov eax,[r8]
    cmp eax,-1
    je .yes
    cmp eax,edi
    je .blocks
    add r8,16
    jmp .t
.blocks:
    mov rcx,rdx                         ; blocks: of 256 values, or of 32
    shr rcx,8
    cmp edi,WT_Q8_0
    jbe .b32                            ; (Q4_0, Q5_0, Q5_1, Q8_0)
    cmp edi,WT_IQ4_NL
    jne .nb
.b32:
    mov rcx,rdx
    shr rcx,5
.nb:
    test rcx,rcx
    jz .yes
    mov r9d,[r8+4]
    mov r10d,[r8+8]
    add r10,rsi
    xor edx,edx
    cmp dword [r8+12],2
    je .two
    ; an exponent of all ones carries out of its field when one is added to it
.one:
    movzx eax,word [r10]
    add r10,r9
    and eax,0x7c00
    add eax,0x0400
    or edx,eax
    dec rcx
    jnz .one
    jmp .carry
.two:
    mov eax,[r10]
    add r10,r9
    and eax,0x7c007c00
    add eax,0x04000400
    or edx,eax
    dec rcx
    jnz .two
.carry:
    xor eax,eax
    test edx,0x80008000
    setz al
    ret
.mx:                                    ; MXFP4: a scale byte, then 32 weights; 0xff is the format's NaN
    mov rcx,rdx
    mov r10,rsi
    shr rcx,5
    jz .yes
.mxl:
    cmp byte [r10],0xff
    je .no
    add r10,17
    dec rcx
    jnz .mxl
    jmp .yes
.f16:
    movdqa xmm2,[rel fin_x16]
    jmp .w
.bf16:
    movdqa xmm2,[rel fin_xb16]
.w: mov rcx,rdx                         ; 16-bit values: eight at a time, then one
    mov r10,rsi
    pxor xmm3,xmm3
    shr rcx,3
    jz .w1
.w8:
    movdqu xmm0,[r10]
    pand xmm0,xmm2
    pcmpeqw xmm0,xmm2
    por xmm3,xmm0
    add r10,16
    dec rcx
    jnz .w8
.w1:
    and edx,7
    jz .v
    movd r8d,xmm2
    and r8d,0xffff
.w1l:
    movzx eax,word [r10]
    and eax,r8d
    cmp eax,r8d
    je .no
    add r10,2
    dec edx
    jnz .w1l
    jmp .v
.f32:
    movdqa xmm2,[rel fin_x32]
    mov rcx,rdx
    mov r10,rsi
    pxor xmm3,xmm3
    shr rcx,2
    jz .d1
.d4:
    movdqu xmm0,[r10]
    pand xmm0,xmm2
    pcmpeqd xmm0,xmm2
    por xmm3,xmm0
    add r10,16
    dec rcx
    jnz .d4
.d1:
    and edx,3
    jz .v
.d1l:
    mov eax,[r10]
    and eax,0x7f800000
    cmp eax,0x7f800000
    je .no
    add r10,4
    dec edx
    jnz .d1l
.v: pmovmskb eax,xmm3
    test eax,eax
    jnz .no
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; fin_up(rbx = tensor record, rsi = the file's row, rax = its index): notes a
; row that is not finite; keeps every register but rax, rcx, rdx, r8 .. r11
; and xmm0 .. xmm3
fin_up:
    cmp dword [rel fin_on],1
    jb .r
    je .look
    call fin_gate
    jz .r
.look:
    push rdi
    push rsi
    push rax
    mov edi,[rbx+TR_SRCT]               ; the row's type in the file
    test edi,edi
    jnz .ty
    mov edi,[rbx+TR_FTYPE]
    and edi,~WT_EXPERTS
    jnz .ty
    mov edi,[rbx+TR_TYPE]
.ty:
    mov rdx,[rbx+TR_NE0]
    call fin_row
    test eax,eax
    pop rax
    jnz .ok
    call fin_mark
.ok:
    pop rsi
    pop rdi
.r: ret

; fin_mark(rbx = tensor record, rax = row)
fin_mark:
    push r12
    mov r12,rax
    mov eax,[rel fin_n]
    or eax,[rel fin_all]
    jnz .said
    mov rsi,[rbx+TR_NAME]               ; the first one is named
    mov ecx,[rbx+TR_NLEN]
    cmp ecx,120
    jbe .cp
    mov ecx,120
.cp:
    lea rdi,[rel fin_buf]
    rep movsb
    mov word [rdi],10
    lea rdi,[rel s_fin]
    call say
    lea rdi,[rel fin_buf]
    call say
.said:
    cmp dword [rbx+TR_NLEN],K_FIN_EMB_LEN
    jne .all
    mov rsi,[rbx+TR_NAME]
    lea rdi,[rel k_fin_emb]
    mov ecx,K_FIN_EMB_LEN
    repe cmpsb
    jne .all
    lea rdi,[rel k_fin_out]             ; the embedding is the LM head too?
    mov esi,K_FIN_OUT_LEN
    call t_find
    test rax,rax
    jz .all
    mov ecx,[rel fin_n]
    cmp ecx,FIN_IDS
    jae .all
    lea rdx,[rel fin_ids]
    mov [rdx+rcx*4],r12d
    inc dword [rel fin_n]
    pop r12
    ret
.all:
    mov dword [rel fin_all],1
    pop r12
    ret

; fin_range(rdi = first file byte, rsi = bytes): a program that takes the
; file's own layout uploads the data region in pieces, and no row is
; converted: the rows of its tensors that begin in this piece
fin_range:
    cmp dword [rel fin_on],0
    je .r0
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12,rdi
    lea r13,[rdi+rsi]                   ; the piece's end
    xor ebp,ebp
.t: cmp rbp,[rel g_nt]
    jae .d
    imul rbx,rbp,TR_SIZE
    lea rax,[rel t_rec]
    add rbx,rax
    inc rbp
    cmp dword [rbx+TR_USED],0
    je .t
    cmp dword [rbx+TR_LAY],LAY_GGUF
    jne .t
    mov r8,[rbx+TR_OFF]
    add r8,[rel g_data]                 ; the tensor's first byte
    cmp r8,r13
    jae .t
    mov ecx,[rbx+TR_SRCSTR]
    test ecx,ecx
    jz .t
    xor r14d,r14d                       ; the first row from r12 on
    mov rax,r12
    sub rax,r8
    jbe .row
    lea rax,[rax+rcx-1]
    xor edx,edx
    div rcx
    mov r14,rax
.row:
    cmp r14,[rbx+TR_NE1]
    jae .t
    mov ecx,[rbx+TR_SRCSTR]
    mov rsi,r14
    imul rsi,rcx
    add rsi,[rbx+TR_OFF]
    add rsi,[rel g_data]
    cmp rsi,r13
    jae .t
    mov rax,r14
    call fin_up
    inc r14
    jmp .row
.d: pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.r0:ret

; fin_reset(): a new sequence
fin_reset:
    mov eax,[rel fin_all]
    mov [rel fin_hit],eax
    ret

; fin_tokens(rsi = token ids, rcx = how many): the tokens a run reads
fin_tokens:
    cmp dword [rel fin_n],0
    je .r
    lea rdx,[rel fin_ids]
.i: test rcx,rcx
    jz .r
    mov eax,[rsi+rcx*4-4]
    mov r8d,[rel fin_n]
.l: cmp eax,[rdx+r8*4-4]
    je .hit
    dec r8d
    jnz .l
    dec rcx
    jmp .i
.hit:
    mov dword [rel fin_hit],1
.r: ret

; fin_out(): after a run, before anyone reads its token or its logits
fin_out:
    cmp dword [rel fin_hit],0
    je .r
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok
    mov rcx,[rel ops_ctx+OC_STATE]
    mov dword [rcx+rax],-1
    cmp qword [rel logits_va],0
    je .r
    mov byte [rel g_stage_zero],0
    mov rdi,[rel g_stage]
    mov eax,0x7fc00000
    mov ecx,64
    rep stosd
    sfence
    mov rdi,[rel logits_va]
    mov rsi,[rel g_stage]
    mov edx,256
    jmp fam_dma
.r: ret
