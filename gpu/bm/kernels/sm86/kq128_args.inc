; ============================================================================
; kernels/sm86/kq128_args.inc - predicates and argument writers of the
; 128 x 128 prompt GEMMs (kq128.inc, kq128_rows.inc): Ada only (kh_sm89; f35_tiles), or an A10G too (kh_tiles),
; the dense IMMA GEMMs' conditions (p_kqd) with M a multiple of 128.
;
; The gate|up product with its SwiGLU (p_kh_glu, q_kh_glu) writes the down
; GEMM's FMT_Q8S rows into the gate|up activation's own buffer (2 ff f32 a
; row, C = OC_MAX_CHUNK rows: int8 [T][ff] at 0, scales at C ff, XS at 9/8 C ff),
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
k80_glu_off:    dd 0                    ; 1: a ffn_down that p_k80 does not take
kh_whole:       dd 0                    ; 1: q_kh writes a grid of whole tiles, or
kh_ctas:        dd 0                    ; splits them between so many CTAs
align 8
kg_opa:         times OPA_SIZE db 0     ; q_sgu80's two products
kg_ctas:        dd 0                    ; the CTAs that q_kg splits a product between, 0: as many as SMs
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

; p_kh_gemm: Gemma's dense products, split between CTAs or not (a fused pair's rows: p_kh_dn)
p_kh_gemm:
    xor eax,eax
    cmp dword [rel g_arch_buf],'gemm'
    jne .r
    mov ecx,[rdi+OPA_IN]
    cmp ecx,[rel kh_glu_act]
    jne p_kh
.r: ret

; p_kh: the dense IMMA GEMMs' conditions, M a multiple of 128, on Ada
p_kh:
    call p_kqd
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+OPA_M],127
    jnz .r
    jmp kh_tiles
.r: ret

; kh_tiles() -> eax 1: a GPU that takes these tiles for Q4_K and Q6_K: Ada, and an A10G for the families that were
; faster with them there: Muse Glimmer, Qwen3, Qwen2.5, Llama, Granite, Phi and Gemma 4
; (gm_mode; the 12B's file has run there with them). Keeps rdi, rsi, rdx
kh_tiles:
    call kh_sm89
    test eax,eax
    jnz .r
    test dword [rel ops_mode],PM_FTEST  ; (under test there for every dense model)
    setnz al
    jnz .r
    mov eax,[rel g_arch_buf]
    mov ecx,[rel g_arch_buf+4]
    cmp eax,'muse'
    je .y
    cmp eax,'llam'
    je .y
    cmp eax,'phi3'
    je .y
    cmp eax,'gran'                      ; ("granite" and its end)
    jne .q
    cmp ecx,'ite'
    je .y
.q: cmp eax,'qwen'
    jne .g
    cmp cx,'3'                          ; ("qwen3" and "qwen2", and their ends)
    je .y
    cmp cx,'2'
    je .y
.g: xor eax,eax
    cmp ecx,'a4'
    jne .r
    test dword [rel ops_mode],PM_GMF
    setnz al
.r: ret
.y: mov eax,1
    ret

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
    jnz kh_is_whole
    xor eax,eax
.r: ret

; kh_is_whole(rdi = OPA, r11 = the 64 x 128 kernel's table entry) -> eax 1: q_kq,
; and q35_kq, launch it as whole tiles
kh_is_whole:
    ; q_kq's choice: whole tiles from two waves on, or when the last wave is
    ; 90% full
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
    mov r9d,ecx
    lea eax,[rcx+rcx]
    cmp r8d,eax
    jae .whole
    lea eax,[r8+rcx-1]
    xor edx,edx
    div ecx
    imul ecx,eax                        ; the places in its waves
    imul eax,r8d,100
    xor edx,edx
    div ecx
    cmp eax,90
    jae .whole
    ; and for tiles of few steps, or when a CTA would get no step of the tiles past the whole
    ; rounds (kq_ctas)
    cmp dword [rdi+OPA_K],KQ_FEW
    jbe .whole
    cmp r8d,r9d
    jbe .no
    mov eax,r8d
    xor edx,edx
    div r9d
    mov eax,[rdi+OPA_K]
    shr eax,6
    imul eax,edx
    cmp eax,r9d
    jb .whole
.no:
    pop rdx
    xor eax,eax
    ret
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

; p_kh_dng: Gemma's (kq6r.inc)
p_kh_dng:
    cmp dword [rel g_arch_buf],'gemm'
    je p_kh_dn
    xor eax,eax
    ret

; p_kh_glu(rdi = the gate|up MATMUL, rdx = the SWIGLU after it): one product
; of 2 ff rows (gate, then up), its SwiGLU in place on the rows of 2 ff, ff a
; multiple of 256 (the down GEMM's K), every ffn_down taken here and more than
; one token in the chunk
p_kh_glu:
    mov ecx,OP_SWIGLU
    jmp kh_glu
; ... with Gemma's gate
p_kh_gelu:
    mov ecx,OP_GEGLU
kh_glu:
    xor eax,eax
    test rdx,rdx
    jz .r
    cmp [rdx+OPA_OP],ecx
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
    mov dword [rel k80_glu_off],0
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
    mov r9d,[rdi+TR_NLEN]               ; (the experts' are another op's)
    sub r9d,ecx
    cmp r9d,13
    jb .q80
    cmp dword [r8+rcx+8],'_exp'
    je .kq
.q80:
    cmp dword [rdi+TR_TYPE],WT_Q8_0
    jne .no80
    cmp dword [rdi+TR_LAY],LAY_PACK
    jne .no80
    mov rax,[rdi+TR_NE0]
    test eax,63
    jnz .no80
    cmp rax,32768
    ja .no80
    mov rax,[rdi+TR_NE1]
    test eax,127
    jz .kq
.no80:
    mov dword [rel k80_glu_off],1
.kq:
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

%ifndef SASS_SM120
; ---- Q8_0 rows on FMT_Q8's (k_k80_*: Gemma's so far): K a multiple of 64, M of 128,
; more than 64 tokens
p_k80:
    call p_k80_any
    test eax,eax
    jz .r
    mov ecx,[rdi+OPA_IN]
    cmp ecx,[rel kh_glu_act]            ; (a fused pair's rows: p_k80_dn's)
    setne al
.r: ret
p_k80_dn:
    xor eax,eax
    mov ecx,[rdi+OPA_IN]
    cmp ecx,[rel kh_glu_act]
    je p_k80_any
    ret
p_k80_any:
    call p_gm_q8e
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],127
    jnz .r
    mov ecx,[rdi+OPA_K]
    test ecx,63
    jnz .r
    cmp ecx,32768
    ja .r
    cmp dword [rdi+OPA_ROWS],64
    jbe .r
    test dword [rdi+OPA_W],15
    jnz .r
    jmp kh_sm89                         ; (an A10G read 26B-A4B's prompts 1.6% slower on them)
.r: ret
; Nemotron-H's (q5r_rows.inc): the same shapes, 256 tokens or more, by kg80_ctas
p_nh80:
    call p_nh
    test eax,eax
    jz .r
    xor eax,eax
    mov ecx,[rdi+OPA_LDY]
    test ecx,ecx
    jz .m
    cmp ecx,[rdi+OPA_M]
    jne .r
.m: cmp dword [rdi+OPA_M1],0
    jne .r
    mov ecx,[rdi+OPA_K]
    test ecx,63
    jnz .r
    cmp ecx,32768
    jbe kg80_ok
.r: ret
q_nh80:
    push rdi
    push rcx
    mov rdi,rsi
    call kg80_ctas
    mov [rel kh_ctas],ecx
    pop rcx
    pop rdi
    mov dword [rel kh_whole],1
    sub rsp,8
    call q_kh
    add rsp,8
    mov dword [rel kh_whole],0
    mov dword [rel kh_ctas],0
    ret
; the gate|up product with gelu (p_kh_glu's conditions; ff a multiple of 64)
p_k80_gelu:
    xor eax,eax
    test rdx,rdx
    jz .r
    cmp dword [rdx+OPA_OP],OP_GEGLU
    jne .r
    cmp dword [rel k80_glu_off],0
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
    test ecx,63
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
    jz p_k80
    cmp r9d,r8d
    je p_k80
.r: ret
q_k80_gelu:
    call q_kh_glu
    A64 0x60, [rdx+OC_Q8B_SC]           ; the input's scales
    ret
%endif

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
    ; stream-K CTAs (0: tiles): one an SM, at most 128
    mov r14d,[rel kh_ctas]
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
%ifndef SASS_SM120
    cmp dword [rel kh_whole],0          ; (whole tiles leave nothing to add)
    jne .ret
%endif
.launched:
    lea rsi,[rel k_kq_fixup_128]
    mov edx,56
%ifndef SASS_SM120
    cmp dword [rel kh_ctas],0
    je .fx
    lea rsi,[rel k_kq_fixup_128w]
    mov edx,128
.fx:
%endif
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

%ifndef SASS_SM120
; kh_sk(rdi = OPA) -> eax 1: two waves of tiles or more, whose last leaves 7% or more of the SMs idle: stream-K over a CTA an SM
; (kg_split). q_kh splits fewer than two waves itself. On an L4 (58 SMs) the 4,096 rows of an 8B file's matrices and 512 tokens are 128
; tiles: a third wave for twelve of them; the 3,840 of Gemma 4 12B's 120, one for four. The files and GPUs of dense.inc, others under
; test. Keeps rdi, rsi, rdx
extern g_dn_split
kh_sk:
    xor eax,eax
    cmp dword [rel g_dn_split],0
    jne kg_split
    test dword [rel ops_mode],PM_FTEST
    jnz kg_split
    ret

; p_kh_sk: a dense product but the pair's, that kh_sk splits (its sum with OUT too)
p_kh_sk:
    call p_kh
    test eax,eax
    jz .r
    jmp kh_sk
.r: ret

; q_kh_sk: q_kh, stream-K over a CTA an SM
q_kh_sk:
    mov eax,[rdx+OC_SMS]
    mov [rel kh_ctas],eax
    mov dword [rel kh_whole],1
    sub rsp,8
    call q_kh
    add rsp,8
    mov dword [rel kh_whole],0
    mov dword [rel kh_ctas],0
    ret
%endif

%ifndef SASS_SM120
; q_kh_g: Gemma's (gemma_rows.inc), split between SMs as kh_sk says
q_kh_g:
    push rdi
    push rcx
    mov rdi,rsi
    call kh_sk
    pop rcx
    pop rdi
    test eax,eax
    jnz q_kh_sk
    jmp q_kh
%endif

; q_kh_dn: q_kh on the fused pair's rows in the input activation (OPA_IN_VA:
; int8 at 0, scales at C K, XS at 9/8 C K); the activation is f32 again after
q_kh_dn:
    push rdi
    push rsi
    sub rsp,8
%ifndef SASS_SM120
    push rdi
    push rcx
    mov rdi,rsi
    call kh_sk
    pop rcx
    pop rdi
    test eax,eax
    jz .whole
    call q_kh_sk
    jmp .d
.whole:
%endif
    call q_kh
.d: add rsp,8
    pop rsi
    pop rdi
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+QA(0x10)],rax
    mov ecx,[rel ops_ctx+OC_MAX_CHUNK]
    mov r9d,[rsi+OPA_K]
    imul rcx,r9
    add rax,rcx
    mov [rdi+QA(0x18)],rax
    shr rcx,3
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
    mov r10d,[rel ops_ctx+OC_MAX_CHUNK]
    imul r10,r9
    add rax,r10
    mov [rdi+QA(0x18)],rax              ; scales
    shr r10,3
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

%ifndef SASS_SM120
; ---------------------------------------------------------------------------
; Qwen3.5's (k_kq4g_*: the file's blocks, FMT_Q8XS rows; qwen35_rows.inc)
; ---------------------------------------------------------------------------
; p_kg_whole: a Q4_K or Q6_K product that q35_kq would launch as whole 64 x 128 tiles
p_kg_whole:
    call p_kq
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+OPA_M],127
    jnz .r
    call f35_tiles
    test eax,eax
    jz .r
    mov edx,[rdi+OPA_WT]
    call q35_kq_entry
    jmp kh_is_whole
.r: ret

; q_kg_whole: q35_kq's arguments for tiles of 128 rows
q_kg_whole:
    mov r8,rdx                          ; context
    A64 0x00, [rsi+OPA_OUT_VA]
    A64 0x08, [rsi+OPA_W]
    A64 0x10, [r8+OC_Q8X]
    A64 0x18, [r8+OC_Q8X_SC]
    mov rax,[r8+OC_STATE]
    sub rax,8                           ; (B at +8)
    mov [rdi+QA(0x20)],rax
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+QA(0x28)],eax
    A32 0x2c, [rsi+OPA_K]
    A32 0x30, [rsi+OPA_WSTRIDE]
    mov eax,[rsi+OPA_ADD]
    and eax,1
    mov [rdi+QA(0x34)],eax
    A64 0x38, [r8+OC_Q8X_SS]
    mov dword [rdi+QA(0x40)],0
    mov eax,[rsi+OPA_M]
    shr eax,7
    mov [rdi+QA(0x44)],eax
    mov dword [rdi+QA(0x50)],128
    mov dword [rdi+QA(0x54)],0
    mov edx,[rsi+OPA_ROWS]
    add edx,127
    shr edx,7
    mov [rcx+12*4],edx
    mov [rcx+13*4],eax
    mov dword [rcx+14*4],1
    ret

; p_kg80: a Q8_0 product (the planar copies: K int8, K / 32 fp16) on tiles of 128 rows by 128 tokens,
; an SM one: whole ones that leave few SMs idle, or split between CTAs (kg80_ctas)
p_kg80:
    call p_q8g
    test eax,eax
    jnz kg80_ok
    ret
kg80_ok:                                ; (rdi = OPA: K, M, the rows and W) -> eax
    xor eax,eax
    test dword [rdi+OPA_M],127
    jnz .r
    cmp dword [rdi+OPA_K],1024
    jb .r
    cmp dword [rdi+OPA_ROWS],256
    jb .r
    test dword [rdi+OPA_W],15
    jnz .r
    call kh_sm89
    test eax,eax
    jz .r
    call kg80_ctas
    xor eax,eax
    test ecx,ecx
    setns al
.r: ret

; kg80_ctas(rdi = OPA) -> ecx: 0 whole tiles (their rounds fill 88% of the SMs' places), as many CTAs
; as SMs (kg_split), or for fewer tiles than SMs as many a tile as fit in a round, of four steps or more
; each, if they fill 80% of it; else -1. Keeps rdi, rsi, rdx
kg80_ctas:
    push rdx
    push rbx
    mov ebx,[rel ops_ctx+OC_SMS]
    test ebx,ebx
    jz .no
    mov r8d,[rdi+OPA_ROWS]
    add r8d,127
    shr r8d,7
    mov eax,[rdi+OPA_M]
    shr eax,7
    imul r8d,eax                        ; tiles
    lea eax,[r8+rbx-1]
    xor edx,edx
    div ebx
    imul eax,ebx                        ; the places of their rounds
    imul eax,eax,88
    imul ecx,r8d,100
    cmp ecx,eax
    mov ecx,0
    jae .r
    call kg_split
    mov ecx,ebx
    test eax,eax
    jnz .r
    mov eax,ebx
    xor edx,edx
    div r8d                             ; CTAs a tile
    mov ecx,[rdi+OPA_K]
    shr ecx,8
    cmp ecx,eax
    cmova ecx,eax
    cmp ecx,2
    jb .no
    imul ecx,r8d
    imul eax,ecx,100
    imul edx,ebx,80
    cmp eax,edx
    jae .r
.no:
    mov ecx,-1
.r: pop rbx
    pop rdx
    ret
q_kg80:
    push rdi
    push rcx
    mov rdi,rsi
    call kg80_ctas
    mov eax,ecx
    pop rcx
    pop rdi
    test eax,eax
    jz q_kg_whole
    mov [rel kg_ctas],eax
    sub rsp,8
    call q_kg
    add rsp,8
    mov dword [rel kg_ctas],0
    ret

; kg_split(rdi = OPA) -> eax 1: tiles of 128 rows by 128 tokens, one or more an SM, that
; would leave 7% or more of the last round's SMs idle, and enough steps to split the
; tiles past the whole rounds over all SMs (two each, or more). Keeps rdi, rsi, rdx
kg_split:
    push rdx
    push rbx
    mov ebx,[rel ops_ctx+OC_SMS]
    test ebx,ebx
    jz .no
    cmp dword [rdi+OPA_K],KQ_FEW        ; (kq_ctas)
    jbe .no
    mov r8d,[rdi+OPA_ROWS]
    add r8d,127
    shr r8d,7
    mov eax,[rdi+OPA_M]
    shr eax,7
    imul r8d,eax                        ; tiles
    cmp r8d,ebx
    jb .no
    mov eax,r8d
    xor edx,edx
    div ebx
    test edx,edx
    jz .no
    mov r9d,edx                         ; past the whole rounds
    inc eax
    imul eax,ebx
    imul eax,eax,93
    imul ecx,r8d,100
    cmp ecx,eax
    jae .no
    mov eax,[rdi+OPA_K]
    shr eax,6
    imul eax,r9d
    lea ecx,[rbx*2]
    cmp eax,ecx
    jb .no
    mov eax,1
    jmp .r
.no:
    xor eax,eax
.r: pop rbx
    pop rdx
    ret

%ifndef SASS_SM120
; p_c4(rdi = OPA): one token times Q4_K rows of fewer than 4,096 columns with k_mv_q4k_c4 too (ops_pack.asm). It reads 144 bytes of a
; super-block, k_mv_q4k_v4 160, and computes a little more: right where the memory is what a token waits for. By c4_ran: SMs, the fewest
; columns, and the fewest of a matrix with C4_BIG weights (an L4: Qwen2.5-3B's gate and up, 11,008 x 2,048, gain; 8,192 x 2,048 don't);
; other GPUs under test.  Keeps rdi, rsi, rdx
%define C4_BIG          (20 << 20)
c4_ran:         dd 58, 2560, 2048,  80, 3072, 3072,  142, 2048, 2048,  0
p_c4:
    test dword [rel ops_mode],PM_FTEST
    jnz .yes
    lea r8,[rel c4_ran]
.l: mov eax,[r8]
    test eax,eax
    jz .r
    cmp eax,[rel g_card]
    lea r8,[r8+12]
    jne .l
    mov eax,[rdi+OPA_K]
    cmp eax,[r8-8]
    jae .yes
    cmp eax,[r8-4]
    jb .no
    imul eax,[rdi+OPA_M]
    cmp eax,C4_BIG
    jae .yes
.no:
    xor eax,eax
.r: ret
.yes:
    mov eax,1
    ret

; p_w6(rdi = OPA): one token times long Q6_K rows with an odd number of super-blocks with k_mv_q6k_w4 too, on c4_ran's GPUs. The kernel
; wants rows that start on 4 bytes: here every row is padded to 32 (pack_q6k_row). Qwen2.5-3B's ffn_down has 43; a turn of its four
; warps is 16, and Gemma 4 12B's rows of 15 gained nothing on an A10G, so short ones keep their sums.  Keeps rdi, rsi, rdx
p_w6:
    test dword [rel ops_mode],PM_FTEST
    jnz .yes
    xor eax,eax
    cmp dword [rdi+OPA_K],8192
    jb .r
    lea r8,[rel c4_ran]
.l: mov eax,[r8]
    add r8,12
    test eax,eax
    jz .r
    cmp eax,[rel g_card]
    jne .l
.yes:
    mov eax,1
.r: ret
%endif

; p_kg: a Q4_K or Q6_K product on tiles of 128 rows that stream-K splits (kg_split). Another
; split rounds the sums in another order, so without the rows under test only the files and GPUs of dense.inc
; take it, and the 27B's (5,120 values in a row) with an MTP block, Qwen3.8's, on any
extern g_q35_mtp
p_kg:
    xor eax,eax
    call f35_new
    jz .r
    test dword [rel ops_mode],PM_FTEST
    jnz .any
    cmp dword [rel g_dn_split],0
    jne .any
    cmp dword [rel g_q35_mtp],0
    je .r
    xor eax,eax
    cmp dword [rdi+OPA_K],5120
    je .any
    cmp dword [rdi+OPA_M],5120
    jne .r
.any:
    call p_kq
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+OPA_M],127
    jnz .r
    call f35_tiles
    test eax,eax
    jnz kg_split
.r: ret

; q_kg: q_kg_whole's arguments, stream-K over a CTA an SM, then the fixup
q_kg:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    call q_kg_whole
    mov r14d,[rel kg_ctas]
    test r14d,r14d
    jnz .n
    mov r14d,[r12+OC_SMS]
.n:
    mov [rdi+QA(0x40)],r14d
    A64 0x48, [r12+OC_KQ_FX]
    mov [r13+12*4],r14d
    mov dword [r13+13*4],1
    lea rsi,[rel k_kq_fixup_128w]
    cmp dword [rbx+OPA_WT],WT_Q6_K
    jne .f
    lea rsi,[rel k_kq_fixup_128e]
.f: mov edx,128
    mov ecx,0x400
    mov r8d,512
    mov r9d,9
    mov r10d,4096
    call q_new
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [r12+OC_KQ_FX]
    mov rcx,[r12+OC_STATE]
    sub rcx,8
    mov [rdi+QA(0x10)],rcx
    mov ecx,[rbx+OPA_LDY]
    test ecx,ecx
    jnz .ld
    mov ecx,[rbx+OPA_M]
.ld:
    mov [rdi+QA(0x18)],ecx
    mov ecx,[rbx+OPA_K]
    shr ecx,6
    mov [rdi+QA(0x1c)],ecx
    mov ecx,[rbx+OPA_M]
    shr ecx,7
    mov [rdi+QA(0x20)],ecx
    mov [rdi+QA(0x24)],r14d
    mov [rax+12*4],r14d
    mov dword [rax+13*4],1
    mov dword [rax+14*4],1
.r: add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; p_kg_glu(rdi = the FFN_GLU, rdx = the down MATMUL after it): gate and up one
; Q4_K matrix in the file, the down one a type that q35_kq reads, and its input
; the pair's only output
p_kg_glu:
    xor eax,eax
    test rdx,rdx
    jz .r
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,[rdx+OPA_K]
    jne .r
    mov ecx,[rdi+OPA_ROWS]
    cmp ecx,[rdx+OPA_ROWS]
    jne .r
    mov ecx,[rdx+OPA_WT]
    cmp ecx,WT_Q4_K
    je .t
    cmp ecx,WT_Q6_K
    je .t
    cmp ecx,WT_Q5_K
    jne .r
.t: push rdi
    push rdx
    mov rdi,rdx
    call p_kq
    pop rdx
    pop rdi
    test eax,eax
    jz .r
    call p_glu_kq
    test eax,eax
    jz .r
    call f35_tiles
    test eax,eax
    jz .r
    mov edx,WT_Q4_K                     ; the 64 x 128 GEMM over both: whole tiles
    call q35_kq_entry
    shl dword [rdi+OPA_M],1
    call kh_is_whole
    shr dword [rdi+OPA_M],1
.r: ret

; q_kg_glu(rdi = cbuf, rsi = the FFN_GLU, rdx = context, rcx = QMD, r8 = the down
; MATMUL): the pair's tiles (q_kh_glu's), whose rows go to the scratch (A3: 2 ff f32
; a row, C = OC_MAX_CHUNK rows: int8 [T][ff], scales at C ff, XS at 9/8 C ff), not into
; FMT_Q8XS's storage, which holds the pair's input; then the down GEMM on those
q_kg_glu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdx
    mov rbx,r8
    mov r8,[rsi+OPA_A3_VA]
    mov [rdi+QA(0x00)],r8               ; int8 rows
    mov r9d,[rsi+OPA_M]                 ; ff
    mov r15d,[r12+OC_MAX_CHUNK]
    imul r15,r9
    lea r14,[r15+r8]
    mov [rdi+QA(0x18)],r14              ; scales
    shr r15,3
    add r15,r14
    mov [rdi+QA(0x58)],r15              ; XS
    mov r13,r8
    A64 0x08, [rsi+OPA_W]
    A64 0x10, [r12+OC_Q8X]
    mov rax,[r12+OC_STATE]
    sub rax,8
    mov [rdi+QA(0x20)],rax
    mov [rdi+QA(0x28)],r9d
    A32 0x2c, [rsi+OPA_K]
    A32 0x30, [rsi+OPA_WSTRIDE]
    A64 0x38, [r12+OC_Q8X_SS]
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
    ; the down GEMM, its input the scratch's rows
    push qword [r12+OC_Q8X]
    push qword [r12+OC_Q8X_SC]
    push qword [r12+OC_Q8X_SS]
    mov [r12+OC_Q8X],r13
    mov [r12+OC_Q8X_SC],r14
    mov [r12+OC_Q8X_SS],r15
    cmp dword [rbx+OPA_WT],WT_Q5_K      ; (the tiles of 128 rows below have Q4_K's and Q6_K's kernels only)
    je .k64
    lea r14,[rel q_kg_whole]
    mov rdi,rbx
    call p_kg
    test eax,eax
    jz .whole
    lea r14,[rel q_kg]
    lea rsi,[rel k_kq4g_imma_128]
    mov r15d,232
    mov r13d,0xD000
    cmp dword [rbx+OPA_WT],WT_Q6_K
    jne .go
    lea rsi,[rel k_kq6g_imma_128]
    mov r15d,248
    mov r13d,0xD400
    jmp .go
.whole:
    lea rsi,[rel k_kq4g_imma_128]
    mov r15d,232
    mov r13d,0xD000
    cmp dword [rbx+OPA_WT],WT_Q6_K
    jne .q4
    mov rdi,rbx
    call p_kg_whole
    test eax,eax
    jz .k64
    lea rsi,[rel k_kq6g_imma_128]
    mov r15d,248
    mov r13d,0xD400
    jmp .go
.q4:
    cmp dword [rbx+OPA_WT],WT_Q4_K
    jne .k64
    mov rdi,rbx
    call p_kg_whole
    lea rsi,[rel k_kq4g_imma_128]
    test eax,eax
    jnz .go
    lea rsi,[rel q35_k_gemm_kq4g_imma_64x128]
.k64:
    lea r14,[rel q35_kq]
    mov r15d,128
    mov r13d,0x7C00
    cmp dword [rbx+OPA_WT],WT_Q4_K
    je .go
    lea rsi,[rel q35_k_gemm_kq6g_imma_64x128]
    cmp dword [rbx+OPA_WT],WT_Q6_K
    je .go
    lea rsi,[rel q35_k_gemm_kq5g_imma_64x128]
.go:
    mov edx,r15d
    mov ecx,r13d
    mov r8d,256
    mov r9d,17
    mov r10d,8192
    call q_new
    test rax,rax
    jz .out
    mov rcx,rax
    lea rdi,[rax+256]
    mov rsi,rbx
    mov rdx,r12
    call r14
.out:
    pop qword [r12+OC_Q8X_SS]
    pop qword [r12+OC_Q8X_SC]
    pop qword [r12+OC_Q8X]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif
