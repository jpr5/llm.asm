; ============================================================================
; kernels/sm86/gemma_args.inc - argument writers and predicates of
; gemma_rows.inc
; ============================================================================
%define GM_QKV  (ATF_QKNORM | ATF_VNORM)
%define GM_NOT  (ATF_BIAS | ATF_PAIRS | ATF_QGATE | ATF_GATE)

; norm_add: k_x_norm_add's sixteen warps a row for a few rows, four for a chunk
p_gm_few:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    ja .r
    jmp p_gm_k32
.r: ret
p_gm_k32:
    xor eax,eax
    test dword [rdi+OPA_K],31
    setz al
    ret

; every layer has these, so they say which models start (p_gm_ran)
p_gm_few_r:
    call p_gm_few
    jmp p_gm_ran
p_gm_k32_r:
    call p_gm_k32
; p_gm_ran(rdi = OPA with K = dim, eax = the row's answer) -> eax: 1 when a card has run
; the model in this mode, exact mode this kind of card (ran.inc: a model is told by its
; width), or a harness asks (TIE_EXACT=t, TIE_FAST=t). Else 0, and why in ops_why
p_gm_ran:
    test eax,eax
    jz .r
    cmp dword [rel g_arch_buf+4],'a4'   ; "gemma4"; Muse Glimmer's own rows ask for its GPUs
    jne .r
%ifdef SASS_SM120
    call gm_reads
    jz .types
%endif
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .r
    push rcx
    push rdx
    push rsi
%ifdef SASS_SM120
    call gm_width
%else
    mov eax,[rdi+OPA_K]
%endif
    mov esi,eax
    call x_ran_width
    test eax,eax
    jnz .d
%ifndef SASS_SM120
    test dword [rel ops_mode],PM_EXACT  ; (before Blackwell fast mode asks for the model alone, not for the card)
    jnz .no
    lea rdx,[rel x_ran]
.l: cmp byte [rdx],0
    je .no
    cmp esi,[rdx+RAN_WIDTH]             ; (Gemma's rows alone have one)
    je .yes
    add rdx,RAN_ROW
    jmp .l
.yes:
    mov eax,1
    jmp .d
%endif
.no:
    lea rax,[rel gm_fast_not]
    lea rsi,[rel x_not_ran]
    test dword [rel ops_mode],PM_EXACT
    cmovnz rax,rsi
    mov [rel ops_why],rax
    xor eax,eax
.d: pop rsi
    pop rdx
    pop rcx
.r: ret
%ifdef SASS_SM120
.types:
    lea rax,[rel gm_types]
    cmp dword [rel r8_glu_off],0
    jne .say
    lea rax,[rel gm_fast_not]
.say:
    mov [rel ops_why],rax
    xor eax,eax
    ret
%endif

section .data
gm_fast_not:    db "fast mode is switched off for this model: no card has run it yet (the CPU engines run it)", 10, 0
%ifdef SASS_SM120
gm_types:       db "fast mode has no kernels here for the types of this file's feed-forward matrices: ffn_gate and ffn_up have to be Q4_K, ffn_down Q4_K or Q6_K, or all of them Q8_0"
                db " (exact mode, TIE_EXACT=1, has some for the others)", 10, 0
%endif
section .text

%ifdef SASS_SM120
; gm_reads() -> ZF set: a dense file in fast mode that doesn't take the 8-bit rows (r8_mode: its types, the card, confidential mode), and whose
; feed-forward isn't all in Q8_0, which has rows of its own (dense_rows.inc): a
; prompt's chunk has no other kernels in this build, so the model would start and each prompt fail.  Keeps the registers
gm_reads:
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .r
    test dword [rel ops_mode],PM_R8
    jnz .r
    cmp dword [rel r8_moe],0            ; (the mixture's chunks have kernels for 16-bit rows)
    jne .r
    cmp dword [rel r8_q80],0
.r: ret
gm_width:                               ; -> eax the model's width: its embedding's columns.  Keeps rdi
    push rdi
    lea rdi,[rel x_emb]
    mov esi,x_emb_n
    call t_find
    pop rdi
    test rax,rax
    jz .r
    mov eax,[rax+TR_NE0]
.r: ret
%endif

; gpt-oss's fast rows for Q8_0 matrices of 128 k + 64 values, for this family
p_gm_q8e:                               ; -> eax 1: Gemma's
    xor eax,eax
    cmp dword [rel g_arch_buf],'gemm'
    sete al
    ret
p_gm_k64:
    call p_gm_q8e
    test eax,eax
    jz .r
    jmp p_h_k64
.r: ret
p_gm_few64:
    call p_gm_q8e
    test eax,eax
    jz .r
    jmp p_go_few
.r: ret
.fast:                                  ; (no card has run its fast rows right)
    lea rax,[rel s_fast_off]
    mov [rel ops_why],rax
    xor eax,eax
    ret

; a Q4_K embedding whose rows are the LM head's too stays Q4_K (the other
; families' becomes Q8_0 rows: k_x_embed_q4k)
p_gm_embed:
    xor eax,eax
    cmp dword [rel g_arch_buf],'gemm'
    je .gm
    cmp dword [rel g_arch_buf],'muse'
    je p_x_k256
.r: ret
.gm:                                    ; (not E2B's and E4B's table of per-layer inputs)
    test dword [rdi+OPA_ADD],2
    jz p_x_k256
    ret

; RoPE: q, k and v normed, every rotary dim, the head's width
p_gm_rope_256:
    mov ecx,256
    jmp p_gm_rope
p_gm_rope_512:
    mov ecx,512
p_gm_rope:
    xor eax,eax
    cmp [rdi+ATA_HDIM],ecx
    jne .r
    cmp dword [rdi+ATA_ROT],0
    je .rot
    cmp [rdi+ATA_ROT],ecx
    jne .r
.rot:
    mov ecx,[rdi+ATA_FLAGS]
    and ecx,GM_QKV | GM_NOT
    cmp ecx,GM_QKV
    sete al
.r: ret

; gm_group(rdi = OPA) -> ecx query heads a KV head when that is 1, 2, 4, 8 or
; 16 and nothing else is asked of the attention, else 0. Keeps rdx
gm_group:
    test dword [rdi+ATA_FLAGS],GM_NOT
    jnz .no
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
    test eax,ecx                        ; a power of two
    jnz .no
    cmp ecx,16
    ja .no
    ret
.no:
    xor ecx,ecx
    ret

; a chunk's rows: at most 64 chunks of 512 positions (the records in shared)
p_gm_att_256:
    mov r8d,256
    jmp p_gm_att
p_gm_att_512:
    mov r8d,512
p_gm_att:
    xor eax,eax
    cmp [rdi+ATA_HDIM],r8d
    jne .r
    imul r8d,r8d,4 * 32768
    cmp [rdi+ATA_KVSTRIDE],r8d
    ja .r
    call gm_group
    xor eax,eax
    test ecx,ecx
    setnz al
.r: ret

; the same by k_x_attn_gb*: a cache of 256 x head_dim positions (a record a chunk of 512 of
; them in a query's output row)
p_gm_attb_256:
    mov r8d,256
    jmp p_gm_attb
p_gm_attb_512:
    mov r8d,512
p_gm_attb:
    xor eax,eax
    cmp [rdi+ATA_HDIM],r8d
    jne .r
    imul r8d,r8d
    shl r8d,10
    cmp [rdi+ATA_KVSTRIDE],r8d
    ja .r
    call gm_group
    xor eax,eax
    test ecx,ecx
    setnz al
.r: ret

; one token: the group its kernel is made for, and room for the chunks'
; outputs and records in FMT_Q8E's rows (nothing reads those between a norm's
; readers and the output projection's quant)
p_gm_att1_256:
    mov r8d,256
    mov r9d,2
    jmp p_gm_att1
p_gm_att1_512_8:
    mov r8d,512
    mov r9d,8
    jmp p_gm_att1
p_gm_att1_512_16:
    mov r8d,512
    mov r9d,16
p_gm_att1:
    call p_gm_att
    test eax,eax
    jz .r
    cmp ecx,r9d
    jne .no
    call gm_chunks
    imul eax,[rdi+ATA_NH]
    mov ecx,[rdi+ATA_HDIM]
    lea ecx,[rcx*4+8]
    imul eax,ecx
    cmp eax,[rel x_q8e_n]
    ja .no
    mov eax,1
.r: ret
.no:
    xor eax,eax
    ret

; gm_chunks(rdi = OPA) -> eax: the chunks of 512 positions a token can see: its
; cache's, and with a window W no more than (W + 510) / 512 + 1. Clobbers ecx
gm_chunks:
    push rdx
    mov ecx,[rdi+ATA_HDIM]
    shl ecx,2 + 9
    mov eax,[rdi+ATA_KVSTRIDE]
    lea eax,[rax+rcx-1]
    xor edx,edx
    div ecx
    pop rdx
    mov ecx,[rdi+ATA_WINDOW]
    test ecx,ecx
    jz .r
    add ecx,510
    shr ecx,9
    inc ecx
    cmp eax,ecx
    cmova eax,ecx
.r: ret

; gm_mask(rsi = OPA, r8d = bytes a value) -> eax: what a position is and-ed
; with to give its row of the cache: rows - 1 when the cache's rows are a power
; of two (all ones otherwise: the cache then has a row for every position).
; Clobbers r8, r9
gm_mask:
    push rcx
    push rdx
    imul r8d,[rsi+ATA_HDIM]
    mov eax,[rsi+ATA_KVSTRIDE]
    xor edx,edx
    div r8d
    lea ecx,[rax-1]
    test eax,ecx
    mov eax,-1
    cmovz eax,ecx
    pop rdx
    pop rcx
    ret

a_gm_norm_add:
    call a_x_norm                       ; (out, in, weights, K, eps, the strides)
    mov rax,[rsi+NAA_SCALE]
    mov [rdi+0x190],rax
    ret

; a router without a bias on rows of 256 k values: Qwen's kernel
p_gm_route:
    xor eax,eax
    cmp qword [rdi+MOA_BIAS],0
    jne .r
    test dword [rdi+OPA_K],255
    jz p_go_route_any
.r: ret

a_gm_norm_mul:
    call a_x_norm
    mov eax,[rsi+NMA_C]
    mov ecx,__float32__(1.0)            ; no c: 1
    test eax,eax
    cmovz eax,ecx
    mov [rdi+0x190],eax
    ret

; OP_PLE_IN, OP_PLE_GATE (gemma_kernels.inc)
p_gm_ple_in:
    xor eax,eax
    cmp dword [rdi+PIA_N],256
    jne .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret
a_gm_ple_in:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x170],rax
    mov rax,[rsi+PIA_W]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x180],eax
    mov r8d,[rsi+PIA_EPS]
    mov [rdi+0x184],r8d
    mov r8d,[rsi+PIA_C]
    mov [rdi+0x188],r8d
    mov r8d,[rsi+PIA_C2]
    mov [rdi+0x18c],r8d
    shr eax,8
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret
a_gm_ple_gate:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov eax,[rsi+PGA_COL]
    shl rax,2
    add rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x170],rax
    mov eax,[rsi+PGA_LDX]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x178],eax
    add eax,255
    shr eax,8
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret

a_gm_softcap:
    call a_x_scale
    mov eax,__float32__(1.0)
    movd xmm0,eax
    divss xmm0,[rsi+SCA_C]
    movd [rdi+0x180],xmm0
    ret

a_gm_rope:
    call a_x_rope
    mov r8d,4
gm_rope_tail:
    test dword [rsi+ATA_FLAGS],ATF_QALONE
    jz .kv                              ; q alone: no warp for a KV head, and rows of q
    mov eax,[rsi+ATA_NH]
    mov [rcx+12*4],eax
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x1a0],eax
.kv:
    call gm_mask
    mov [rdi+0x1c4],eax
    mov eax,[rsi+ATA_FLAGS]
    and eax,ATF_VISK
    mov [rdi+0x1c0],eax
    ret

; the attention kernels' bank; T tokens by Q query heads a CTA of 16 warps
a_gm_attn:
    call a_x_attn
    push rbx
    push r12
    push rcx
    push rdx
    push rdi
    mov rdi,rsi
    call gm_group
    pop rdi
    mov ebx,ecx                         ; Q = the group
    mov eax,16
    xor edx,edx
    div ebx
    mov r12d,eax                        ; T
    pop rdx
    pop rcx
    call gm_attn_tail
    mov [rdi+0x1a0],r12d
    mov dword [rcx+18*4],(512 << 16) | X_QMD_VERSION
    mov eax,[rsi+OPA_ROWS]
    lea eax,[rax+r12-1]
    push rdx
    xor edx,edx
    div r12d
    pop rdx
    mov r8d,eax
    mov eax,[rsi+ATA_NKV]
    GRID eax,r8w,1
    pop r12
    pop rbx
    ret

a_gm_attnb:                             ; the same in warps of four queries
    push rcx
    call a_gm_attn
    pop rcx
    mov dword [rcx+18*4],(128 << 16) | X_QMD_VERSION
    ret

a_gm_attnc:                             ; the same bank for k_x_attn_gc*
    push rcx
    call a_gm_attn
    pop rcx
    mov r9d,128 * 512                   ; (heads of 512; those of 256 take half)
    jmp x_attnc

; gm_attn_tail(ebx = Q): what both forms take beside a_x_attn's
gm_attn_tail:
    mov [rdi+0x198],ebx
    mov eax,16
    push rdx
    xor edx,edx
    div ebx
    pop rdx
    mov [rdi+0x1c4],eax
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    mov eax,[rsi+ATA_WINDOW]
    test eax,eax
    jnz .w
    mov eax,0x7fffffff
.w: mov [rdi+0x1a4],eax
    mov r8d,4
    call gm_mask
    mov [rdi+0x1a8],eax
    mov dword [rdi+0x1ac],16            ; one CTA a KV head and T tokens
    ret

; one token: a CTA a KV head and chunk, then k_x_attn_gm*
a_gm_attn1:
    call a_x_attn
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rcx
    mov r14,rsi
    push rdi
    mov rdi,rsi
    call gm_group
    pop rdi
    mov ebx,ecx
    mov rcx,r13
    call gm_attn_tail
    mov dword [rdi+0x1a0],1
    push rdi
    mov rdi,rsi
    call gm_chunks
    pop rdi
    mov [rdi+0x1c0],eax
    mov ebx,eax                         ; chunks
    mov r8,[rdx+OC_Q8E]
    mov [rdi+0x1b0],r8
    imul eax,[rsi+ATA_NH]
    mov ecx,[rsi+ATA_HDIM]
    shl ecx,2
    imul rax,rcx
    add r8,rax
    mov [rdi+0x1b8],r8
    mov rcx,r13
    mov eax,[rsi+ATA_NKV]
    GRID eax,bx,1
    cmp dword [rsi+ATA_HDIM],128
    je .n
    cmp dword [rsi+ATA_HDIM],256
    jne .w
    QNEW k_x_attn_gm256, 104, 0x600, 32, 0, 0
    jmp .m
.n: QNEW k_x_attn_gm128, 104, 0x600, 32, 0, 0
    jmp .m
.w: QNEW k_x_attn_gm512, 104, 0x600, 32, 0, 0
.m: test rax,rax
    jz .r
    xor r8d,r8d
.cp:                                    ; the same bank
    mov rdx,[r12+0x160+r8]
    mov [rax+256+0x160+r8],rdx
    add r8d,8
    cmp r8d,0x68
    jb .cp
    mov rcx,rax
    mov eax,[r14+ATA_NH]
    QG rcx, eax, 1, 1
.r: pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Fast mode: the FP16 cache
; ---------------------------------------------------------------------------
; a layer without v (ATF_VISK): its rows are q | k
gm_ldq:                                 ; -> eax the elements that v doesn't take
    xor eax,eax
    test dword [rsi+ATA_FLAGS],ATF_VISK | ATF_QALONE
    jz .r
    mov eax,[rsi+ATA_NKV]
    imul eax,[rsi+ATA_HDIM]
    test dword [rsi+ATA_FLAGS],ATF_QALONE   ; (nor k)
    jz .r
    add eax,eax
.r: ret

a_gm_ropef:
    call a_x_rope
    call gm_ldq
    sub [rdi+0x1a0],eax
    mov r8d,2
    jmp gm_rope_tail

p_gm_attf_256:
    mov ecx,256
    jmp p_gm_attf
p_gm_attf_512:
    mov ecx,512
p_gm_attf:
    xor eax,eax
    cmp [rdi+ATA_HDIM],ecx
    jne .r
    call gm_group
    xor eax,eax
    test ecx,ecx
    setnz al
.r: ret

; one token: a CTA a query head
a_gm_attnf1:
    call a_x_attn
    call gm_ldq
    sub [rdi+0x188],eax
    push rbx
    push rcx
    push rdi
    mov rdi,rsi
    call gm_group
    pop rdi
    mov ebx,ecx
    pop rcx
    call gm_attn_tail
    mov r8d,2
    call gm_mask
    mov [rdi+0x1a8],eax
    mov dword [rcx+18*4],(512 << 16) | X_QMD_VERSION
    mov eax,[rsi+ATA_NH]
    GRID eax,1,1
    pop rbx
    ret

; ... after a long prompt, a layer without a window: several CTAs share the positions, each for up to four heads
; (gemma_long.inc), from GL_FROM positions on (under test: HL_TEST; heads_args.inc hl_from, pack_regime)
%define GL_FROM     1024
p_gl_512:
    call p_gm_attf_512
    test eax,eax
    jz .r
    xor eax,eax
    call hl_card
    jz .r
    cmp dword [rdi+ATA_WINDOW],0
    jne .r
    cmp dword [rdi+ATA_NH],32           ; (the join's memory)
    ja .r
    mov r9d,GL_FROM
    test dword [rel ops_mode],PM_FTEST
    jz .from
    mov r9d,HL_TEST
.from:
    mov [rel hl_from],r9d
    cmp [rsi+OC_START],r9d
    jae p_hl.mem
.r: ret
a_gl_512:
    call a_x_attn
    mov dword [rcx+18*4],(256 << 16) | X_QMD_VERSION
    push rcx
    push rdi
    mov rdi,rsi
    call gm_group
    pop rdi
    mov r8d,[rsi+ATA_NKV]
    xor eax,eax                         ; log2 of the parts of a group
.p: cmp ecx,4
    jbe .q
    shr ecx,1
    add r8d,r8d
    inc eax
    jmp .p
.q: mov [rdi+0x198],ecx
    mov [rdi+0x19c],eax
    pop rcx
    push r8
    mov r8d,2
    call gm_mask
    pop r8
    mov [rdi+0x1b0],eax
    mov eax,[rel hl_lane]
    add rax,[rel hl_join]
    mov [rdi+0x1a0],rax
    jmp hl_share

; a chunk's rows: four query heads of a KV head a CTA at 128, two at 256 (fewer
; in a smaller group), one at 512; a warp a query head and 64 of its values; 32 tokens
a_gm_attnf:
    call a_x_attn
    call gm_ldq
    sub [rdi+0x188],eax
    push rbx
    push r12
    push rcx
    push rdi
    mov rdi,rsi
    call gm_group
    pop rdi
    mov r12d,ecx                        ; the group
    pop rcx
    mov eax,512                         ; 512 / head_dim, the group at most
    push rdx
    xor edx,edx
    div dword [rsi+ATA_HDIM]
    pop rdx
    mov ebx,eax
    cmp ebx,r12d
    cmova ebx,r12d
    call gm_attn_tail
    mov r8d,2
    call gm_mask
    mov [rdi+0x1a8],eax
    push rdx
    mov eax,ebx                         ; 16 / CTAs a KV head = 16 Q / group
    shl eax,4
    xor edx,edx
    div r12d
    mov [rdi+0x1ac],eax
    mov eax,[rsi+ATA_NH]
    xor edx,edx
    div ebx
    pop rdx
    mov r8d,[rsi+OPA_ROWS]
    add r8d,31
    shr r8d,5
    GRID eax,r8w,1
    mov eax,[rsi+ATA_HDIM]              ; block = 32 Q head_dim / 64
    shr eax,1
    imul eax,ebx
    shl eax,16
    or eax,X_QMD_VERSION
    mov [rcx+18*4],eax
    pop r12
    pop rbx
    ret

; ... with a group's heads together, 16 rows a warp (gemma_wide.inc): more than 16 rows, on the GPUs that
; ran them (runtime/ops/dense.inc dn_cards; Blackwell's: cards120.inc), elsewhere under test
%ifndef SASS_SM120
extern g_dn_wide
%endif
p_gw_256:
    call p_gm_attf_256
    jmp p_gw
p_gw_512:
    call p_gm_attf_512
p_gw:
    test eax,eax
    jz .r
    cmp dword [rdi+OPA_ROWS],17
    jb .no
%ifdef SASS_SM120
    CARD CARD_WIDE
%else
    cmp dword [rel g_dn_wide],0
%endif
    jne .r
    test dword [rel ops_mode],PM_FTEST
    jnz .r
.no:
    xor eax,eax
.r: ret
a_gw:
    call a_x_attn
    call gm_ldq
    sub [rdi+0x188],eax
    mov eax,[rsi+ATA_WINDOW]
    test eax,eax
    jnz .w
    mov eax,0x7fffffff
.w: mov [rdi+0x1ac],eax
    mov r8d,2
    call gm_mask
    mov [rdi+0x1b0],eax
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    push rbx
    mov r8d,[rdi+0x198]                 ; the group: 1, 2, 4, 8 or 16
    xor r9d,r9d                         ; log2 of its CTAs
.p: cmp r8d,4
    jbe .q
    shr r8d,1
    inc r9d
    jmp .p
.q: mov [rdi+0x1a0],r8d
    mov [rdi+0x1a8],r9d
    mov ebx,4                           ; blocks of 16 rows: 4 / Q
    shr r8d,1
.b: test r8d,r8d
    jz .g
    shr ebx,1
    shr r8d,1
    jmp .b
.g: mov [rdi+0x1a4],ebx
    shl ebx,4
    mov eax,[rsi+OPA_ROWS]
    lea eax,[rax+rbx-1]
    push rdx
    xor edx,edx
    div ebx
    pop rdx
    mov r8d,eax
    push rcx
    mov ecx,r9d
    mov eax,[rsi+ATA_NKV]
    shl eax,cl
    pop rcx
    GRID eax,r8w,1
    mov eax,[rsi+ATA_HDIM]              ; a block of 128 threads, or 256
    shr eax,1
    shl eax,16
    or eax,X_QMD_VERSION
    mov [rcx+18*4],eax
    pop rbx
    ret

a_gm_geglu:
    call a_swiglu
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .l
    mov eax,[rsi+OPA_M]
.l: mov [rdi+0x174],eax
    mov eax,[rsi+OPA_ROWS]
    mov [rcx+13*4],ax
    ret

; ---------------------------------------------------------------------------
; The norms between two matrix products in one launch (gemma_mix.inc)
; ---------------------------------------------------------------------------
; a model whose dense matrices are Q4_K or Q6_K (kh_scan: every ffn_down): their tiles read
; FMT_Q8S, so a chunk's rows are written in it at once
%macro GM_Q8S 1
p_gm_%1s:
    cmp dword [rel kh_glu_off],0
    jne p_gm_no
    jmp p_gm_%1
%endmacro
GM_Q8S mix1
GM_Q8S mix2
GM_Q8S mix_120
GM_Q8S mix_168
GM_Q8S mixn1
GM_Q8S mixn2
GM_Q8S mixn_120
GM_Q8S mixn_168
; one product's rows in (gm_mix_is), or two; K up to 3072, the 12B's or the 31B's lengths
; (serves(norm_mix) asks with K = 0: the program sees to the rest)
p_gm_mix1:
    cmp dword [rdi+OPA_K],3072
    ja p_gm_no
    cmp dword [rdi+OPA_IN2],NO_ACT
    je gm_yes
    cmp dword [rdi+OPA_K],0
    je gm_yes
p_gm_no:
    xor eax,eax
    ret
gm_yes:
    mov eax,1
    ret
p_gm_mix2:
    cmp dword [rdi+OPA_K],3072
    ja p_gm_no
    cmp dword [rdi+OPA_IN2],NO_ACT
    je p_gm_no
    cmp dword [rdi+OPA_A3+4],NO_ACT     ; (its kernel writes neither A4 nor A5)
    jne p_gm_no
    jmp gm_yes
p_gm_mix_120:
    mov ecx,113 * 32
    jmp gm_mix_len
p_gm_mix_168:
    mov ecx,161 * 32
gm_mix_len:                             ; K from ecx to ecx + 15 * 32, without A1, A4, A5
    mov eax,[rdi+OPA_K]
    sub eax,ecx
    cmp eax,15 * 32
    ja p_gm_no
    cmp dword [rdi+OPA_IN2],NO_ACT
    jne p_gm_no
    cmp dword [rdi+OPA_A3+4],NO_ACT
    jne p_gm_no
    jmp gm_yes
; ... with the norm behind it, of the same rows
p_gm_mixn1:
    call gm_mixn
    jz p_gm_mix1
    jmp p_gm_no
p_gm_mixn2:
    call gm_mixn
    jz p_gm_mix2
    jmp p_gm_no
p_gm_mixn_120:
    call gm_mixn
    jz p_gm_mix_120
    jmp p_gm_no
p_gm_mixn_168:
    call gm_mixn
    jz p_gm_mix_168
    jmp p_gm_no
; gm_mixn(rdi = the NORM_MIX, rdx = the call after it or 0) -> ZF: a norm of the new
; stream into another activation, and the first has no output of its own
gm_mixn:
    test rdx,rdx
    jz .no
    cmp dword [rdi+OPA_OUT],NO_ACT
    jne .r
    mov ecx,[rdi+OPA_A3]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    cmp ecx,[rdx+OPA_OUT]
    je .no
    mov ecx,[rdi+OPA_K]
    cmp ecx,[rdx+OPA_K]
    jne .r
    mov ecx,[rdi+NRA_EPS]
    cmp ecx,[rdx+NRA_EPS]
    jne .r
    mov ecx,[rdi+OPA_ROWS]
    cmp ecx,[rdx+OPA_ROWS]
    jne .r
    cmp dword [rdx+NRA_FLAGS],0
.r: ret
.no:
    or ecx,-1                           ; (ZF clear)
    ret

; the int8 rows: FMT_Q8E's
a_gm_mix:
    call gm_mix
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x1a8],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x1b0],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x1b8],rax
    mov eax,[rsi+OPA_ROWS]
    XLDB
    shl eax,2
    mov [rdi+0x1fc],eax
    add eax,eax
    mov [rdi+0x1f0],eax
    mov dword [rdi+0x1f4],4
    ret
; ... FMT_Q8_1's, for one token: {xs, xsum / 8} a block (k_quant_q8_1_vec's sum is of the floats)
a_gm_mix81:
    call gm_mix
    mov rax,[rdx+OC_Q81]
    mov [rdi+0x1a8],rax
    mov rax,[rdx+OC_Q81_DS]
    mov [rdi+0x1b0],rax
    add rax,4
    mov [rdi+0x1b8],rax
    mov dword [rdi+0x1f0],16
    mov dword [rdi+0x1fc],8
    mov dword [rdi+0x208],0x3e000000
    mov dword [rdi+0x20c],1
    ret
; ... FMT_Q8S's: FMT_Q8's and the steps' {xs, xs, xsum, xsum} of k_q8_sums_batch
a_gm_mixs:
    call a_gm_mixb
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x200],rax
    mov rax,[rdx+OC_Q8B_SS]
    mov [rdi+0x1b0],rax
    add rax,8
    mov [rdi+0x1b8],rax
    mov eax,[rsi+OPA_ROWS]
    add eax,127
    and eax,-128
    shl eax,4
    mov [rdi+0x1f0],eax
    mov dword [rdi+0x1f4],16
    ret
; ... FMT_Q8's, with the rows of zeros that the tensor cores' tiles take
a_gm_mixb:
    call gm_mix
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x1a8],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x1b0],rax
    mov dword [rdi+0x1f0],8
    mov dword [rdi+0x1fc],4
    mov eax,[rsi+OPA_K]
    shr eax,3
    mov [rdi+0x1f4],eax
    cmp qword [rdi+0x198],0
    je .r
    push rdi
    mov edi,[rsi+OPA_ROWS]
    call pack_bpad
    pop rdi
    GRID eax,1,1
.r: ret

; gm_mix(rdi = bank, rsi = OPA, rcx = QMD, r8 = the norm behind it or 0)
gm_mix:
    mov rax,[rsi+OPA_A3_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov rax,[rsi+NXA_W1]
    mov [rdi+0x178],rax
    mov rax,[rsi+NXA_W2]
    mov [rdi+0x180],rax
    mov rax,[rsi+NXA_WF]
    mov [rdi+0x188],rax
    mov rax,[rsi+NXA_S]
    mov [rdi+0x190],rax
    mov r9,rsi
    test r8,r8
    cmovnz r9,r8                        ; whose norm the first output is
    mov rax,[r9+NRA_W]
    mov [rdi+0x198],rax
    mov rax,[r9+OPA_OUT_VA]
    mov [rdi+0x1a0],rax
    mov rax,[rsi+OPA_A3_VA+8]
    mov [rdi+0x1c0],rax
    mov rax,[rsi+NXA_WR]
    mov [rdi+0x1c8],rax
    mov rax,[rsi+OPA_A3_VA+16]
    mov [rdi+0x1d0],rax
    mov rax,[rsi+NXA_WE]
    mov [rdi+0x1d8],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x1e0],eax
    cvtsi2ss xmm1,eax
    mov eax,1
    cvtsi2ss xmm0,eax
    divss xmm0,xmm1
    movss [rdi+0x1e8],xmm0
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x1e4],eax
    mov eax,[rsi+NXA_C]
    mov [rdi+0x1ec],eax
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x1f8],eax
    mov dword [rdi+0x208],0x3f800000
    GRID eax,1,1
    ret

; ---------------------------------------------------------------------------
; The router in tiles (gemma_route.inc), then k_x_route (a_xmr's launches)
; ---------------------------------------------------------------------------
p_gm_route_1:
    cmp dword [rdi+OPA_ROWS],8
    ja p_gm_no
    cmp dword [rdi+OPA_K],3072
    jbe p_gm_route
    jmp p_gm_no
p_gm_route_c:
    test dword [rdi+OPA_M],15
    jz p_gm_route
    jmp p_gm_no
a_gm_route_1:
    mov eax,[rsi+OPA_M]
    shr eax,2
    mov r8d,[rsi+OPA_ROWS]
    jmp gm_route
a_gm_route_c:
    mov eax,[rsi+OPA_M]
    shr eax,4
    mov r8d,[rsi+OPA_ROWS]
    add r8d,31
    shr r8d,5
gm_route:                               ; (rcx = the QMD, eax, r8d = its grid)
    push rcx
    push rax
    push r8
    call a_xmr
    pop r8
    pop rax
    pop rcx
    QG rcx, eax, r8d, 1
    ret

; a token's Q8_0 matrices on the exact GEMV that reads a row in one piece
p_gm_gr:
    call p_gm_q8e
    test eax,eax
    jz .r
    test dword [rdi+OPA_K],63
    setz al
.r: ret
; its gate, in the next product's form
p_gm_glu1:
    call p_gm_q8e
    test eax,eax
    jnz p_x_glu
    ret
