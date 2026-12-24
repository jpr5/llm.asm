; ============================================================================
; kernels/sm86/kq128_args.inc - predicates and argument writers of the
; 128 x 128 prompt GEMMs (kq128.inc, kq128_rows.inc): Ada only (kh_sm89),
; the dense IMMA GEMMs' conditions (p_kqd) with M a multiple of 128.
;
; The gate|up product with its SwiGLU (p_kh_glu, q_kh_glu) writes the down
; GEMM's FMT_Q8S rows into the gate|up activation's own buffer (2 ff f32 a
; row, MAX_CHUNK rows: int8 [T][ff] at 0, scales at 512 ff, XS at 576 ff),
; not into the shared FMT_Q8 scratch, which holds its input; the runtime
; sees the pair as writing f32 (the activation's only reader is the down
; GEMM: p_kh_dn takes it, by its handle, and reads those rows). The pair
; is fused only where every ffn_down matrix of the model is one the rows
; here take (kh_scan, from pack_derive at load), and never in a chunk of one
; token (ops_many: the tail of a prompt of 512 k + 1): there the last layer's
; down product is held until the head reads it, after the chunk's rows are
; over, and goes to a decode GEMV, which reads the activation as f32.
; ============================================================================

extern fam_qmd, ops_many

section .data
align 4
kh_isa:         dd 0                    ; 0 not asked yet, 1 another GPU, 2 Ada
kh_glu_act:     dd NO_ACT               ; the activation holding a fused pair's rows
kh_glu_off:     dd 0                    ; 1: a ffn_down these rows do not take
kh_whole:       dd 0                    ; 1: q_kh writes a grid of whole tiles
align 8
kh_scan_last:   dq 0

section .text

; kh_sm89() -> eax 1 on Ada: the SASS version the family's QMD filler writes
; (QMD dw51[31:24]: 0x89 on Ada, 0x86 on GA10x), asked once on scratch
; memory (keeps rdi, rsi, rdx)
kh_sm89:
    cmp dword [rel kh_isa],0
    jne .r
    push rdi
    push rsi
    push rdx
    sub rsp,768
    mov rdi,rsp
    xor eax,eax
    mov ecx,768 / 8
    rep stosq
    mov rdi,rsp                         ; QMD (512 B of scratch)
    lea rcx,[rsp+512]                   ; constant bank (VA and host pointer)
    mov r10,rcx
    mov esi,0x10000                     ; a program VA (only written into the QMD)
    mov edx,256
    mov r8d,32
    mov r9d,0x400
    call fam_qmd
    movzx eax,byte [rsp+51*4+3]
    mov ecx,1
    cmp eax,0x89
    jne .s
    mov ecx,2
.s: mov [rel kh_isa],ecx
    add rsp,768
    pop rdx
    pop rsi
    pop rdi
.r: xor eax,eax
    cmp dword [rel kh_isa],2
    sete al
    ret

; p_kh: the dense IMMA GEMMs' conditions, M a multiple of 128, on Ada
p_kh:
    call p_kqd
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+OPA_M],127
    jnz .r
    jmp kh_sm89
.r: ret

; p_kh_whole: any other dense product whose 64 x 128 launch (q_kq) is a grid
; of whole tiles: a whole tile's values are the same to the bit on 64 and on
; 128 rows, and there are as many waves (q_kq puts two of its tiles on an SM).
; A product that q_kq splits between CTAs stays there: another split would
; round its sums in another order.
p_kh_whole:
    call p_kh
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+OPA_ADD],1
    jnz .r
    push rdx
    mov edx,[rdi+OPA_WT]
    call kq_entry                       ; r11: q_kq's kernel
    pop rdx
    test r11,r11
    jz .r
    ; q_kq's choice: whole tiles from two waves on, when the last wave is 90%
    ; full, or when the tiles past the first have fewer steps than there are
    ; CTAs (kq_ctas)
    push rdx
    mov ecx,[r11+28]
    mov r8d,[rdi+OPA_M]
    shr r8d,cl                          ; tiles in M
    mov ecx,[r11+32]
    mov edx,1
    shl edx,cl
    dec edx
    add edx,[rdi+OPA_ROWS]
    shr edx,cl                          ; tiles in B
    imul r8d,edx                        ; tiles
    mov ecx,[r11+64]
    mov eax,[rel ops_ctx+OC_SMS]
    test eax,eax
    jnz .sms
    mov eax,80
.sms:
    imul ecx,eax
    cmp ecx,256
    jbe .ctas
    mov ecx,256
.ctas:
    test ecx,ecx
    jz .whole
    lea eax,[rcx+rcx]
    cmp r8d,eax
    jae .whole
    mov r9d,ecx
    lea eax,[r8+rcx-1]
    xor edx,edx
    div ecx
    imul ecx,eax                        ; the places in its waves
    imul eax,r8d,100
    xor edx,edx
    div ecx
    cmp eax,90
    jae .whole
    sub r8d,r9d
    jbe .split
    mov eax,[rdi+OPA_K]
    shr eax,6
    imul eax,r8d
    cmp eax,r9d
    jb .whole
.split:
    pop rdx
    xor eax,eax
.r: ret
.whole:
    pop rdx
    mov eax,1
    ret

; p_kh_dn: the down GEMM of a fused gate|up product (its input's rows are
; the pair's, p_kh_glu)
p_kh_dn:
    xor eax,eax
    mov ecx,[rdi+OPA_IN]
    cmp ecx,[rel kh_glu_act]
    jne .r
    jmp p_kh
.r: ret

; p_kh_glu(rdi = the gate|up MATMUL, rdx = the SWIGLU after it): one product
; of 2 ff rows (gate, then up), its SwiGLU in place on the rows of 2 ff, ff a
; multiple of 256 (the down GEMM's K), every ffn_down taken here and more than
; one token in the chunk
p_kh_glu:
    xor eax,eax
    test rdx,rdx
    jz .r
    cmp dword [rdx+OPA_OP],OP_SWIGLU
    jne .r
    cmp dword [rel kh_glu_off],0
    jne .r
    cmp dword [rel ops_many],0
    jne .r
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    cmp ecx,[rdx+OPA_OUT]
    jne .r
    test dword [rdi+OPA_ADD],1
    jnz .r
    mov ecx,[rdx+OPA_M]                 ; ff
    test ecx,255
    jnz .r
    test ecx,ecx
    jz .r
    cmp ecx,32768
    ja .r
    lea r8d,[rcx+rcx]
    cmp r8d,[rdi+OPA_M]
    jne .r
    cmp r8d,[rdx+OPA_LDY]
    jne .r
    mov r9d,[rdi+OPA_LDY]
    test r9d,r9d
    jz .ld
    cmp r9d,r8d
    jne .r
.ld:
    jmp p_kh
.r: ret

; kh_scan(rdi = tensor record): a ffn_down matrix the rows here do not take
; (not Q4_K / Q6_K in the pack's layout, K not a multiple of 256 or above
; 32768, M not a multiple of 128) turns the fused pair off for the model;
; a new pass over the records (a new model) starts clean. Keeps rdi, rsi.
kh_scan:
    cmp rdi,[rel kh_scan_last]
    ja .same
    mov dword [rel kh_glu_off],0
.same:
    mov [rel kh_scan_last],rdi
    mov r8,[rdi+TR_NAME]
    mov ecx,[rdi+TR_NLEN]
    sub ecx,8
    jl .r
    mov rax,'ffn_down'
.f: cmp [r8+rcx],rax
    je .down
    dec ecx
    jns .f
.r: ret
.down:
    mov eax,[rdi+TR_TYPE]
    cmp eax,WT_Q4_K
    je .t
    cmp eax,WT_Q6_K
    jne .off
.t: cmp dword [rdi+TR_LAY],LAY_PACK
    jne .off
    mov rax,[rdi+TR_NE0]
    test eax,255
    jnz .off
    cmp rax,32768
    ja .off
    mov rax,[rdi+TR_NE1]
    test eax,127
    jnz .off
    ret
.off:
    mov dword [rel kh_glu_off],1
    ret

; q_kh: the GEMM (rdi = cbuf, rsi = OPA, rdx = context, rcx = QMD) on the
; FMT_Q8S rows, stream-K over one CTA an SM when the tiles are fewer than
; two waves and the last wave is less than 90% full, then the fixup
; (k_kq_fixup_128, 512 threads: a grid of one CTA that does nothing
; without stream-K), as q_kq
q_kh:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov ebp,[rbx+OPA_LDY]
    test ebp,ebp
    jnz .ld
    mov ebp,[rbx+OPA_M]
.ld:
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [rbx+OPA_W]
    A64 0x10, [r12+OC_Q8B]
    A64 0x18, [r12+OC_Q8B_SC]
    A64 0x20, [r12+OC_STATE]
    mov [rdi+QA(0x28)],ebp
    A32 0x2c, [rbx+OPA_K]
    A32 0x30, [rbx+OPA_WSTRIDE]
    mov eax,[rbx+OPA_ADD]
    and eax,1
    mov [rdi+QA(0x34)],eax
    A64 0x38, [r12+OC_Q8B_SS]
    mov dword [rdi+QA(0x50)],128        ; rows a tile index steps
    mov dword [rdi+QA(0x54)],0
    mov eax,[rbx+OPA_M]
    shr eax,7
    mov [rdi+QA(0x44)],eax
    mov rcx,[r12+OC_FX]
    mov [rdi+QA(0x48)],rcx
    mov r8d,eax                         ; tiles in M
    mov edx,[rbx+OPA_ROWS]
    add edx,127
    shr edx,7                           ; tiles in B
    mov esi,r8d
    imul esi,edx                        ; tiles
    ; stream-K CTAs (0: tiles): one an SM, at most 128 (FX: 128 tiles)
    xor r14d,r14d
    cmp dword [rel kh_whole],0
    jne .grid
    mov ecx,[r12+OC_SMS]
    test ecx,ecx
    jnz .sms
    mov ecx,80
.sms:
    cmp ecx,128
    jbe .ctas
    mov ecx,128
.ctas:
    lea eax,[rcx+rcx]
    cmp esi,eax
    jae .grid
    lea eax,[rsi+rcx-1]
    push rdx
    xor edx,edx
    div ecx
    imul eax,ecx
    mov r14d,eax
    imul eax,esi,100
    xor edx,edx
    div r14d
    pop rdx
    xor r14d,r14d
    cmp eax,90
    jae .grid
    mov r14d,ecx
    mov eax,[rbx+OPA_K]
    shr eax,KQ_KSH
    imul eax,esi
    cmp r14d,eax
    cmova r14d,eax
    test r14d,r14d
    jnz .n
    inc r14d
.n: call kq_ctas
.grid:
    mov [rdi+QA(0x40)],r14d
    test r14d,r14d
    jz .tiles
    mov dword [r13+12*4],r14d
    mov dword [r13+13*4],1
    mov dword [r13+14*4],1
    jmp .launched
.tiles:
    mov [r13+12*4],edx
    mov [r13+13*4],r8d
    mov dword [r13+14*4],1
.launched:
    lea rsi,[rel k_kq_fixup_128]
    mov edx,56
    mov ecx,0x400
    mov r8d,512
    mov r9d,KQ_CFG
    mov r10d,KQ_PF
    call q_new
    test rax,rax
    jz .ret
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [r12+OC_FX]
    A64 0x10, [r12+OC_STATE]
    mov [rdi+QA(0x18)],ebp
    mov ecx,[rbx+OPA_K]
    shr ecx,6
    mov [rdi+QA(0x1c)],ecx
    mov ecx,[rbx+OPA_M]
    shr ecx,7
    mov [rdi+QA(0x20)],ecx
    mov [rdi+QA(0x24)],r14d
    mov ecx,r14d
    test ecx,ecx
    jnz .fxg
    inc ecx                             ; no stream-K: one CTA that does nothing
.fxg:
    mov dword [rax+12*4],ecx
    mov dword [rax+13*4],1
    mov dword [rax+14*4],1
.ret:
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; q_kh_whole: q_kh without stream-K (p_kh_whole's products)
q_kh_whole:
    mov dword [rel kh_whole],1
    sub rsp,8
    call q_kh
    add rsp,8
    mov dword [rel kh_whole],0
    ret

; q_kh_dn: q_kh on the fused pair's rows in the input activation (OPA_IN_VA:
; int8 at 0, scales at 512 K, XS at 576 K); the activation is f32 again after
q_kh_dn:
    push rdi
    push rsi
    sub rsp,8
    call q_kh
    add rsp,8
    pop rsi
    pop rdi
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+QA(0x10)],rax
    mov ecx,[rsi+OPA_K]
    imul rcx,rcx,512
    add rcx,rax
    mov [rdi+QA(0x18)],rcx
    mov ecx,[rsi+OPA_K]
    imul rcx,rcx,576
    add rax,rcx
    mov [rdi+QA(0x38)],rax
    mov dword [rel kh_glu_act],NO_ACT
    ret

; q_kh_glu(rdi = cbuf, rsi = the MATMUL, rdx = context, rcx = QMD, r8 = the
; SWIGLU): one tile a CTA, grid (T / 128, ff / 64); the rows go to the
; activation's buffer (q_kh_dn reads them)
q_kh_glu:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+QA(0x00)],rax              ; int8 rows
    mov r9d,[r8+OPA_M]                  ; ff
    imul r10,r9,512
    add r10,rax
    mov [rdi+QA(0x18)],r10              ; scales
    imul r10,r9,576
    add r10,rax
    mov [rdi+QA(0x58)],r10              ; XS
    A64 0x08, [rsi+OPA_W]
    A64 0x10, [rdx+OC_Q8B]
    A64 0x20, [rdx+OC_STATE]
    mov [rdi+QA(0x28)],r9d
    A32 0x2c, [rsi+OPA_K]
    A32 0x30, [rsi+OPA_WSTRIDE]
    A64 0x38, [rdx+OC_Q8B_SS]
    mov dword [rdi+QA(0x40)],0
    mov eax,r9d
    shr eax,6
    mov [rdi+QA(0x44)],eax              ; tiles: ff / 64
    mov dword [rdi+QA(0x50)],64
    lea r10d,[r9-64]
    mov [rdi+QA(0x54)],r10d             ; the up rows: ff - 64 past the gate rows
    mov r10d,[rsi+OPA_ROWS]
    add r10d,127
    shr r10d,7
    mov [rcx+12*4],r10d
    mov [rcx+13*4],eax
    mov dword [rcx+14*4],1
    mov eax,[r8+OPA_OUT]
    mov [rel kh_glu_act],eax
    ret
