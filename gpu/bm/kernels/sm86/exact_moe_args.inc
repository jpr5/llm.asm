; ============================================================================
; kernels/sm86/exact_moe_args.inc - the argument writers and predicates of
; exact mode's rows on the GGUF blocks (exact_moe.inc: the Qwen3.5 numerics
; family's qwen3moe files) and of the MoE ops' exact rows; the experts'
; FMT_Q8E scratch (x_moe_alloc)
; ============================================================================

; FMT_Q8E rows of the experts' h (silu(gate) up, B used rows of at most
; XM_MAXF): codes [rows][F], xs and xsum [F / 32][rows rounded up to 32]
%define XM_MAXF         2048
%define XM_CODES        (MOE_SLOTS * XM_MAXF)
%define XM_SCALES       (MOE_SLOTS * (XM_MAXF / 32) * 4)
; the lists by expert (k_x_bucket): counts, {slot, token} [E][OC_MAX_CHUNK]; the
; Q8_0 rows of a Q6_K matrix, or of as many of its experts at a time as fit
%define XM_LISTS        (MOE_MAX_E * 8)         ; a token's
; and their tiles' words (k_x_tiles): a token's, and one an expert
%define XM_WORDS        (MOE_MAX_K * 4 / 64)
%define XM_WORDS_E      (MOE_MAX_E * 4)
%define XM_CV           (64 << 20)
%ifndef MX_MODES
%define MX_MODES        (PM_FAST | PM_FTEST)                ; the modes in which mixtures in mixed types take the newer kernels (mx_tiles, fx_lists, x_mg)
%endif
%ifndef XM_PASS
%define XM_PASS         XM_CV                   ; the rows made for one launch of a GEMM (PACK_DEFS=-DXM_PASS=N: fewer, to compare)
%endif
; the router's logits (k_x_rdots)
%define XM_LOGITS       (MOE_MAX_E * 4)         ; a token's
; the experts' tiles that load whole cache lines (exact_gemml.inc: k_x_gl_q4ke, k_x_gl_q80e; x_gl_on): beside the
; words of the lists' tiles they need the inputs' xs and xsum a token after another (k_x_xst), in 2 XM_SCALES
%ifndef XGL_OFF
%define XM_XT
%endif
; groups of 64 rows that a CTA of k_x_gd_q40 takes in turn
%ifndef XGS_ROWS
%define XGS_ROWS 2
%endif
; the tiles of the lists that it takes (k_x_nm_tiles, moe_lists_args.inc ml_places): MOE_SLOTS / 64
; and an expert's one
%define XM_PLACES       8192
; a chunk from here on reads its matrices with the GEMMs (below: the GEMVs)
%define XM_GEMM_ROWS    16

; x_experts() -> rax: the tensor record of the file's first layer with experts
; (its down matrices), 0: none
x_experts:
    xor eax,eax
; ... the first whose down matrices are of type eax
x_experts_of:
    push r13
    lea r13,[rel x_exps]
    jmp x_exps_of
; ... the first of the model's layers (x_mtp's isn't one) whose gate matrices are
x_gates_of:
    push r13
    lea r13,[rel x_gate]
x_exps_of:
    push rbx
    push r12
    sub rsp,40
    mov r12d,eax
    xor ebx,ebx
.l: mov dword [rsp],'blk.'
    lea rdi,[rsp+4]
    mov eax,ebx
    xor edx,edx
    mov ecx,10
    div ecx
    test eax,eax
    jz .u
    add al,'0'
    stosb
.u: lea eax,[rdx+'0']
    stosb
    mov rsi,r13
    mov ecx,x_exps_n
    rep movsb
    mov rsi,rdi
    mov rdi,rsp
    sub rsi,rdi
    call t_find
    test rax,rax
    jz .n
    test r12d,r12d
    jz .r
    cmp [rax+TR_TYPE],r12d
    jne .n
    mov rdi,rax
    call x_mtp
    mov rax,rdi
    jz .r
.n: inc ebx
    cmp ebx,99
    jbe .l
    xor eax,eax
.r: add rsp,40
    pop r12
    pop rbx
    pop r13
    ret
x_exps:     db ".ffn_down_exps.weight"
x_exps_n    equ $ - x_exps
x_gate:     db ".ffn_gate_exps.weight"      ; (as long)

; x_mtp(rdi = a tensor record, "blk.N.ffn_*_exps.weight") -> ZF clear: block N is the one after the model's
; layers (it has a "blk.N.nextn.eh_proj.weight").  Keeps rdi
x_mtp:
    push rdi
    push rbx
    sub rsp,72
    mov rsi,[rdi+TR_NAME]
    mov ecx,[rdi+TR_NLEN]
    cmp ecx,40
    ja .no
    mov rdi,rsp
    mov eax,4                           ; to the second dot
.c: movzx edx,byte [rsi+rax]
    inc eax
    cmp edx,'.'
    je .n
    cmp eax,ecx
    jb .c
    jmp .no
.n: mov ecx,eax
    mov ebx,eax
    rep movsb
    lea rsi,[rel x_eh]
    mov ecx,x_eh_n
    rep movsb
    mov rdi,rsp
    lea esi,[rbx+x_eh_n]
    call t_find
    test rax,rax
    jmp .r
.no:
    xor eax,eax
.r: lea rsp,[rsp+72]
    pop rbx
    pop rdi
    ret
x_eh:       db "nextn.eh_proj.weight"
x_eh_n      equ $ - x_eh

; x_lists() -> eax 1: the file has experts that moe_lists_args.inc reads in fast mode
; too, for which the exact rows' form and scratch are made: MXFP4, NVFP4, Q4_0, Q8_0, Q5_0 or
; Q5_1 ones (Qwen's Q4_K mixtures, whose down matrices may be Q5_K or Q6_K, have rows of
; their own); or Mamba-2 mixers (x_mamba) or rows of 128 k + 64 values, whose fast rows read
; that form; or is Gemma's; or it has rows under 256 values (x_narrow)
x_lists:
    call x_narrow
    jz .wide
    ret
.wide:
%ifdef SASS_SM120
    cmp dword [rel g_arch_buf+4],'35mo' ; (Blackwell: fast mode reads Q6_K down matrices with exact
    je .d5                              ; mode's kernels, moe120_rows.inc, or all of them with moe_fast.inc's)
    cmp dword [rel g_arch_buf+4],'4exp'
    jne .any
.d5:
    call fx_on
    jnz .y
    mov eax,WT_Q6_K
    call x_experts_of
    test rax,rax
    jnz .y
    ret
.any:
%endif
    xor eax,eax
    cmp dword [rel g_arch_buf],'gemm'   ; (Gemma: norm_mix and one token's Q8_0 products)
    je .y
    call x_experts
    test rax,rax
    jz .odd
    mov ecx,[rax+TR_TYPE]
    xor eax,eax
    cmp ecx,WT_MXFP4
    je .y
    cmp ecx,WT_NVFP4
    je .y
    cmp ecx,WT_Q4_0
    je .y
    cmp ecx,WT_Q5_0
    je .y
    cmp ecx,WT_Q5_1
    je .y
    cmp ecx,WT_Q8_0
    je .y
    mov eax,WT_Q8_0                     ; (or a later layer's)
    call x_experts_of
    test rax,rax
    jnz .y
    mov eax,WT_Q5_K                     ; (gates whose few rows go by exact mode's kernels)
    call x_gates_of
    test rax,rax
    jnz .y
    mov eax,WT_Q6_K
    call x_gates_of
    test rax,rax
    jz .r
.y: mov eax,1
    ret
.odd:
    call x_mamba
    test eax,eax
    jnz .r
    lea rdi,[rel x_emb]
    mov esi,x_emb_n
    sub rsp,8
    call t_find
    add rsp,8
    test rax,rax
    jz .r
    mov ecx,[rax+TR_NE0]
    and ecx,127
    xor eax,eax
    cmp ecx,64
    sete al
.r: ret
; x_mamba() -> eax 1: a nemotron_h, nemotron_h_moe or granitehybrid file. Keeps the others
x_mamba:
    xor eax,eax
    cmp dword [rel g_arch_buf],'nemo'
    jne .g
    cmp dword [rel g_arch_buf+4],'tron'
    jmp .is
.g: cmp dword [rel g_arch_buf],'gran'
    jne .r
    cmp dword [rel g_arch_buf+4],'iteh'
.is:
    sete al
.r: ret
; x_narrow() -> eax 1, ZF clear: the file has a Q8_0 matrix whose rows are under 256 values, which p_short's row reads (dense_rows.inc)
extern t_rec, g_nt
x_narrow:
    lea rcx,[rel t_rec]
    mov rdx,[rel g_nt]
.l: xor eax,eax
    test rdx,rdx
    jz .r
    cmp dword [rcx+TR_TYPE],WT_Q8_0
    jne .n
    cmp qword [rcx+TR_NE0],256
    jae .n
    inc eax
.r: test eax,eax
    ret
.n: add rcx,TR_SIZE
    dec rdx
    jmp .l
x_emb:      db "token_embd.weight"
x_emb_n     equ $ - x_emb

; x_moe_alloc() -> rax 0 | -1: the scratch, for a file with experts
x_moe_alloc:
    sub rsp,8
    mov qword [rel xm_q8],0
    mov qword [rel xm_cv],0
%ifdef OPS_KEEP
    mov dword [rel x_nkept],0
%endif
    call x_experts
    test rax,rax
    jz .ok
    mov edi,[rel ops_ctx+OC_MAX_CHUNK]
    imul edi,edi,XM_LISTS + XM_WORDS + XM_LOGITS
    add edi,XM_CODES + 2 * XM_SCALES + MOE_MAX_E * 4 + XM_WORDS_E + XM_PLACES + XM_CV
%ifdef XM_XT
    mov qword [rel xm_xt],0
    call x_gl_on.may
    jz .size
    add edi,2 * XM_SCALES
.size:
%endif
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel xm_q8],rax
    add rax,XM_CODES
    mov [rel xm_xs],rax
    add rax,XM_SCALES
    mov [rel xm_xsum],rax
    add rax,XM_SCALES
    mov [rel xm_cnt],rax
    add rax,MOE_MAX_E * 4
    mov [rel xm_list],rax
    mov ecx,[rel ops_ctx+OC_MAX_CHUNK]
    imul edx,ecx,XM_LISTS
    add rax,rdx
    mov [rel xm_tiles],rax
    imul edx,ecx,XM_WORDS
    lea rax,[rax+rdx+XM_WORDS_E]
    mov [rel xm_logits],rax
    imul ecx,ecx,XM_LOGITS
    add rax,rcx
    mov [rel xm_places],rax
    add rax,XM_PLACES
    mov [rel xm_cv],rax
%ifdef XM_XT
    add rax,XM_CV
    call x_gl_on.may
    jz .ok
    mov [rel xm_xt],rax
%endif
.ok:
    xor eax,eax
    add rsp,8
    ret
.oom:
    mov rax,-1
    add rsp,8
    ret

; ---- the GEMVs on the file's Q4_K rows and on a Q6_K file's rows as their
; Q8_0 rows (k_x_gv_q4kg, k_x_gv_q6kg), one matrix
p_xwv:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdi+OPA_M],64            ; (ssm_alpha, ssm_beta: exact_q35_args.inc)
    jbe .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

a_xwv:
    call x_mm_common                    ; Y, W, the FMT_Q8E rows, M, K, stride, add
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+0x198],eax
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+0x19c],eax
    mov qword [rdi+0x1a0],0
    mov dword [rdi+0x1a8],1
    mov dword [rdi+0x1ac],0
    mov dword [rdi+0x1b0],0
    mov dword [rdi+0x1b4],0
    mov dword [rdi+0x1b8],0
    mov eax,[rsi+OPA_M]
    add eax,15
    shr eax,4
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,1,r8w
    ret

; a_xwv for a kernel whose warps take c0[0x1bc] rows (exact_gemvr.inc): as many as spread M rows
; over the warps that all SMs hold at once, 20 each, in as many waves as leave a warp 8 at most
%ifndef XGE_WARPS
%define XGE_WARPS       20
%endif
%ifndef XGE_ROWS
%define XGE_ROWS        8
%endif
a_xwv_even:
    call a_xwv
    push rdx
    mov r10d,[rsi+OPA_M]
    mov r9d,r10d
    call xge_rows
    mov [rdi+0x1bc],eax
    mov r8d,eax
    xor eax,eax
    cmp dword [rsi+OPA_K],2880          ; (a longer row's loads, Nemotron 3 Nano 4B's, would leave its end out)
    ja .far
    call xge_ahead
.far:
    mov [rdi+0x1c8],eax
    mov eax,r8d
    lea r8d,[rax*4]
    lea eax,[r9+r8-1]
    xor edx,edx
    div r8d
    pop rdx
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,1,r8w
    ret
; xge_ahead -> eax: XGR_AHEAD's word for k_x_ge_q80 and _q40 (exact_gemvr.inc). Keeps all else
%ifndef XGE_AHEAD
%define XGE_AHEAD       1
%endif
xge_ahead:
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    cmp dword [rel g_card],CARD_L4
    mov eax,XGE_AHEAD
    je .r
    xor eax,eax
.r: pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret
; xge_rows(r10d = rows of a launch) -> eax: those of a warp, r10d: the CTAs of all the waves.
; Clobbers rdx, r8, r11
xge_rows:
    mov r11d,XGE_WARPS
.of:                                    ; (r11d = the warps that an SM holds: gemvn_args.inc)
    mov r8d,[rel ops_ctx+OC_SMS]
    test r8d,r8d
    jnz .sms
    mov r8d,80
.sms:
    imul r11d,r8d
    imul r8d,r11d,XGE_ROWS              ; rows of a full wave
    dec r10d
    mov eax,r10d
    xor edx,edx
    div r8d
    inc eax
    imul r11d,eax                       ; warps in all the waves
    mov eax,r10d
    xor edx,edx
    div r11d
    inc eax
    mov r10d,r11d
    shr r10d,2
    ret

; ---- a chunk's GEMMs on the file's rows (k_x_gm_q4kg), one matrix, no list
p_xgm:
    call p_xwv
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],XM_GEMM_ROWS
    jb .r
    test dword [rdi+OPA_M],63
    setz al
.r: ret

a_xgm:
    call x_mm_common
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+0x198],eax
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    XLDB
    mov [rdi+0x1a0],eax
    mov eax,[rsi+OPA_M]
    shr eax,6
    mov r8d,eax
    mov eax,[rsi+OPA_ROWS]
    add eax,31
    shr eax,5
    GRID eax,r8w,1
    ret

a_xgs:                                  ; ... in tiles of 64 tokens: k_x_gs_q80
    call a_xgm
    mov r8d,[rsi+OPA_M]
    shr r8d,6
    mov eax,[rsi+OPA_ROWS]
    add eax,63
    shr eax,6
    GRID eax,r8w,1
    ret

%ifdef SASS_SM120
; x_tiled() -> ZF clear: rows under test were asked for, or an RTX PRO 4500 (82 SMs), which has run
; them (docs/GPU-OPS.md). Never for a DGX Spark's 48: this engine's launches there are those of
; gpu/arm64, which hasn't got the tiles
x_tiled:
    cmp dword [rel g_card],CARD_SPARK
    je .r
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .r
    push rax
    xor eax,eax
    cmp dword [rel g_card],CARD_PRO4500
    sete al
    test eax,eax
    pop rax
.r: ret
%endif

; x_gm_q80, x_gm_q4kg -> rax a launch or 0: the GEMM of a list's tokens or all on Q8_0 rows, on
; the file's Q4_K rows: k_x_gm_*, exact_gemms.inc's where x_newe says so, or exact_gemmw.inc's in the
; modes of PM_NEW; a_xgn: a_xgm for either
x_gm_q80:
    sub rsp,8
    X_TILES
    jnz .w
    call x_newe
    jnz .n
    QNEW k_x_gm_q80, 248, 0x400, 128, 0, 0
    jmp .r
.n: QNEW k_x_gs_q80, 240, 0x12000, 256, 26, 0
    jmp .r
.w: QNEW k_x_gw_q80, 252, 0x15800, 256, 26, 0
.r: add rsp,8
    ret
x_gm_q4kg:
    sub rsp,8
    X_TILES
    jnz .w
    call x_newe
    jnz .n
    QNEW k_x_gm_q4kg, 248, 0x400, 128, 0, 0
    jmp .r
.n: QNEW k_x_gs_q4kg, 240, 0x12000, 256, 26, 0
    jmp .r
.w: QNEW k_x_gw_q4kg, 252, 0x15800, 256, 26, 0
.r: add rsp,8
    ret

; x_gl_on() -> ZF clear: the lists of experts have the words of k_x_tiles and exact_gemml.inc's tiles: exact mode on a GPU
; that has run them with this kind of model (x_gl_q3, _q35, _q4; Gemma 4: PM_GMX), or rows under test. Keeps the registers
x_gl_on:
%ifdef XM_XT
    cmp qword [rel xm_xt],0             ; (x_moe_alloc asked first: .may)
    je .r
.may:
%ifdef SASS_SM120
    jmp x_newb
%else
    test dword [rel ops_mode],PM_XTEST
    jnz .r
    test dword [rel ops_mode],PM_EXACT
    jz .r
    test dword [rel ops_mode],PM_GMX
    jnz .r
    push rcx
    lea rcx,[rel x_gl_q4]
    cmp dword [rel g_arch_buf+4],'4exp'
    je x_new.in
    lea rcx,[rel x_gl_q3]
    cmp dword [rel g_arch_buf+4],'3moe'
    je x_new.in
    lea rcx,[rel x_gl_q35]
    cmp dword [rel g_arch_buf+4],'35mo'
    je x_new.in
    pop rcx
    cmp eax,eax                         ; (ZF: no other kind)
%endif
%else
    X_TILES
%endif
.r: ret
; x_words() -> ZF clear: the lists have those words: for either kind of tiles
x_words:
    call x_gl_on
    jnz .r
%ifdef SASS_SM120
    X_TILES
%else
    call mx_tiles
%endif
.r: ret
%ifndef SASS_SM120
; mx_tiles(rbx = OPA) -> ZF clear: fast mode's lists of Qwen's experts take gemma_tile.inc's tiles, which an L4, an A10G and an L40S ran for
; Gemma's, and an L40S for these: rows of 64 k values in tiles of 128.  Keeps the registers
mx_tiles:
    test dword [rel ops_mode],MX_MODES
    jz .r
    test dword [rbx+OPA_K],127
    jnz .no
    test dword [rbx+OPA_M],127
    jnz .no
    test esp,esp
.r: ret
.no:
    cmp esp,esp
    ret
%endif

; x_gm_q80l, x_gm_q4kgl: the same for lists alone, x_gm_lists after them: exact_gemml.inc's where x_gl_on says so
x_gm_q80l:
%ifdef SASS_SM120
    call fx_lists
    jz .exact
    sub rsp,8
    QNEW k_fx_q80, 244, 0x8000, 128, FX_CFG, 0
    add rsp,8
    ret
.exact:
%endif
%ifdef XM_XT
    call x_gl_on
    jz .older
    xor edi,edi
    jmp x_gl_new
.older:
%ifndef SASS_SM120
    call mx_tiles
    jz x_gm_q80
    sub rsp,8
    QNEW k_gm_tile_q80, 252, 0xf000, 256, 26, 0
    add rsp,8
    ret
%else
    jmp x_gm_q80
%endif
%else
    jmp x_gm_q80
%endif
x_gm_q4kgl:
%ifdef XM_XT
    call x_gl_on
    jz .older
    mov edi,1
    jmp x_gl_new
.older:
%ifndef SASS_SM120
    call mx_tiles
    jz x_gm_q4kg
    sub rsp,8
    QNEW k_gm_tile_q4kg, 252, 0xf000, 256, 26, 0
    add rsp,8
    ret
%else
    jmp x_gm_q4kg
%endif
%else
    jmp x_gm_q4kg
%endif
%ifdef XM_XT
; x_gl_new(edi = 1: Q4_K blocks, 0: Q8_0 rows, 2 (Blackwell): the Q8_0 rows of Q5_K blocks, made as they are read) -> rax the GEMM's launch or 0, after those of k_x_xst for its xs and Q4_K's
; xsum; x_gl_done(r15 = the GEMM's launch, its bank written; rbx = OPA) writes theirs, and does nothing for other GEMMs.
; Keeps the registers
x_gl_new:
    push rdi
    mov qword [rel xm_xtl],0
    mov qword [rel xm_xtl+8],0
    QNEW k_x_xst, 68, 0x400, 128, 0, 0
    test rax,rax
    jz .r
    mov [rel xm_xtl],rax
    cmp dword [rsp],1
    jne .q8
    QNEW k_x_xst, 68, 0x400, 128, 0, 0
    test rax,rax
    jz .r
    mov [rel xm_xtl+8],rax
%ifdef SASS_SM120
    QNEW k_x_gl_q4ka, 254, 0x13000, 256, 26, 0
%else
    QNEW k_x_gl_q4ke, 254, 0x13000, 256, 26, 0
%endif
    jmp .r
.q8:
%ifdef SASS_SM120
    cmp dword [rsp],2
    je .q5
    QNEW k_x_gl_q80a, 254, 0xd800, 256, 26, 0
    jmp .r
.q5:
    QNEW k_x_gl_q5a, 254, 0xd800, 256, 26, 0
%else
    QNEW k_x_gl_q80e, 254, 0xd800, 256, 26, 0
%endif
.r: pop rdi
    ret
x_gl_done:
    cmp qword [rel xm_xtl],0
    je .r
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    lea rdi,[r15+256]
    mov r8d,[rdi+0x18c]
    shr r8d,5                           ; blocks
    lea r9d,[r8+3]
    and r9d,-4
    mov [rdi+0x1d0],r9d                 ; a row of k_x_xst's
%ifdef SASS_SM120                       ; the tile whose rows this one has come: an SM has one at a time (XGL_AHEAD)
    xor eax,eax
%ifndef AH120_OFF
    mov eax,[rel ops_ctx+OC_SMS]
%endif
    mov [rdi+0x1d4],eax
    mov eax,[r15+12*4]
    mov [rdi+0x1d8],eax
    movzx eax,word [r15+13*4]
    mov [rdi+0x1dc],eax
%endif
    mov edx,[rbx+OPA_ROWS]
    cmp dword [rdi+0x1bc],0
    jne .tok
    imul edx,[rbx+MOA_USED]             ; the slots'
.tok:
    mov ecx,[rdi+0x1a0]
    mov r10,[rel xm_xt]
    mov rsi,[rel xm_xtl]
    mov rax,[rdi+0x178]
    mov [rdi+0x178],r10
    call .one
    mov rsi,[rel xm_xtl+8]
    test rsi,rsi
    jz .d
    add r10,XM_SCALES
    mov rax,[rdi+0x180]
    mov [rdi+0x180],r10
    call .one
.d: mov qword [rel xm_xtl],0
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
.r: ret
.one:                                   ; rsi the launch, rax in, r10 out
    mov [rsi+256+0x160],r10
    mov [rsi+256+0x168],rax
    mov [rsi+256+0x170],edx
    mov [rsi+256+0x174],ecx
    mov [rsi+256+0x178],r8d
    mov [rsi+256+0x17c],r9d
    push rcx
    push rdx
    lea ecx,[r8+15]
    shr ecx,4
    add edx,127
    shr edx,7
    QG rsi, ecx, edx, 1
    pop rdx
    pop rcx
    ret
%endif

; the lists of experts r13d on, ebp of them (rbx = OPA). x_gm_words, before x_gm_q80 or x_gm_q4kg:
; their tiles' words when the GEMM takes those (x_tiles) -> rax 0: no room for the launch.
; x_gm_lists, after it (r15 = the launch, edx = an expert's rows): its lists and grid
x_gm_words:
    mov eax,1
    call x_words
    jnz x_tiles
    ret
x_gm_lists:
    lea rdi,[r15+256]
    mov eax,r13d
    mov ecx,[rel ops_ctx+OC_MAX_CHUNK]
    mov [rdi+0x1b8],ecx
    shl ecx,3
    imul rax,rcx
    add rax,[rel xm_list]
    mov [rdi+0x1a8],rax
    call x_words
    jnz .n
    mov eax,r13d
    shl rax,2
    add rax,[rel xm_cnt]
    mov [rdi+0x1b0],rax
    mov ecx,[rbx+OPA_ROWS]              ; tiles of 32 tokens, exact_gemms.inc's of 64
    add ecx,31
    shr ecx,5
    call x_newe
    jz .g
    inc ecx
    shr ecx,1
.g: shr edx,6
    QG r15, ecx, edx, ebp
    ret
.n: mov rax,[rel xm_tiles]
    mov [rdi+0x1b0],rax
    mov ecx,[rel xm_ntiles]
    add edx,127
    shr edx,7
%ifndef SASS_SM120
    call x_gl_on
    jnz .gl
    call mx_tiles
    jz .gl
    push rsi                            ; (the rows first in the grid, then the tiles)
    push r8
    sub rsp,8
    mov esi,edx
    mov r8d,ecx
    mov ecx,2
    call ml_ahead
    QG r15, esi, r8d, 1
    add rsp,8
    pop r8
    pop rsi
    ret
.gl:
%endif
    QG r15, ecx, edx, 1
%ifdef XM_XT
    jmp x_gl_done
%else
    ret
%endif

; x_tiles(r13d = the first expert, ebp = experts, rbx = OPA) -> rax 0: no room: k_x_tiles's
; words for those lists, at xm_tiles, xm_ntiles of them, unless the op has just made them
x_tiles:
    sub rsp,8
    cmp [rel xm_tiled],r13d
    jne .m
    mov eax,1
    cmp [rel xm_tiled+4],ebp
    je .r
.m: mov [rel xm_tiled],r13d
    mov [rel xm_tiled+4],ebp
    mov eax,[rbx+OPA_ROWS]              ; at most: every route's 64th, and one an expert
    lea ecx,[rax+63]
    shr ecx,6
    imul ecx,ebp
    imul eax,[rbx+MOA_USED]
    shr eax,6
    add eax,ebp
    cmp eax,ecx
    cmova eax,ecx
    mov [rel xm_ntiles],eax
    cmp dword [rbx+OPA_ROWS],MAX_CHUNK
    ja .long
    QNEW k_x_tiles, 56, 0x400, 32, 0, 0
    jmp .n
.long:                                  ; more than eight tiles an expert
    QNEW k_gm_tiles, 56, 0x400, 32, 0, 0
.n: test rax,rax
    jz .r
    mov rcx,[rel xm_tiles]
    mov [rax+256+0x160],rcx
    mov ecx,r13d
    shl rcx,2
    add rcx,[rel xm_cnt]
    mov [rax+256+0x168],rcx
    mov [rax+256+0x170],ebp
    mov ecx,[rel xm_ntiles]
    mov [rax+256+0x174],ecx
    QG rax, 1, 1, 1
.r: add rsp,8
    ret
a_xgn:
    X_TILES
    jnz a_xgw
    call x_newe
    jnz a_xgs
    jmp a_xgm
a_xgw:                                  ; a_xgm for exact_gemmw.inc's tiles of 128 rows by 64 tokens
    call a_xgm
    mov r8d,[rsi+OPA_M]
    add r8d,127
    shr r8d,7
    mov eax,[rsi+OPA_ROWS]
    add eax,63
    shr eax,6
    GRID eax,r8w,1
    ret

; ---- exact_gemmf.inc's tiles of 64 rows by 16 tokens: one matrix, the pack's rows, any number of tokens
; (p_x_mm_few: one tile of them; more go to the tiles that take them together)
p_x_mm_few:
    cmp dword [rdi+OPA_ROWS],16
    jbe p_x_mm_f
    xor eax,eax
    ret
; ... and of 8 tokens (k_x_gf8_*)
p_x_mm_eight:
    cmp dword [rdi+OPA_ROWS],8
    jbe p_x_mm_f
    xor eax,eax
    ret
p_x_mm_eight8:
    cmp dword [rdi+OPA_ROWS],8
    jbe p_x_mm_few8
    xor eax,eax
    ret
p_x_mm_few8:                            ; (Q8_0: K of 32)
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    ja p_x_mm_f.r
    cmp dword [rdi+OPA_M1],0
    jne p_x_mm_f.r
    test dword [rdi+OPA_M],15
    jnz p_x_mm_f.r
    test dword [rdi+OPA_K],31
    setz al
    ret
p_x_mm_f:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],15
    jnz .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

a_xgf:
    call a_xgm
    mov r8d,[rsi+OPA_M]
    add r8d,63
    shr r8d,6
    mov eax,[rsi+OPA_ROWS]
    add eax,15
    shr eax,4
    GRID eax,r8w,1
    ret

; ---- and on a Q6_K or Q5_K matrix: its Q8_0 rows made first (k_x_cvf_q6kg,
; k_x_cvf_q5kg), then k_x_gm_q80
p_xgm6:
    call p_xgm
    test eax,eax
    jz .r
    xor eax,eax
    cmp qword [rel xm_cv],0
    je .r
    push rdx
    mov eax,[rdi+OPA_K]
    call x_q8_stride
    mov edx,[rdi+OPA_M]
    imul rax,rdx
    pop rdx
    cmp rax,XM_CV
    mov eax,0
    setbe al
.r: ret

%ifdef OPS_KEEP
; ---- the experts' Q8_0 rows made once, at load, where the card has the room (prog.asm keep_rows): Q5_K and Q6_K
; down matrices (x_mg_grp), IQ4_XS gate and up ones (exact_q4_args.inc x4_gu); in a file of Qwen's
%define KEEP_MAX        160
global pack_keep_of, pack_keep_add
; pack_keep_of(rdi = tensor record) -> eax 1, rdx the rows' bytes, ecx a row's; or 0
pack_keep_of:
    call x_keep_on
    jz .no
    cmp dword [rdi+TR_LAY],LAY_GGUF
    jne .no
    mov eax,[rdi+TR_NLEN]
    cmp eax,24
    jb .no
    add rax,[rdi+TR_NAME]
    cmp dword [rax-12],'_exp'           ; "blk.N.ffn_down_exps.weight"
    jne .no
    cmp dword [rdi+TR_TYPE],WT_IQ4_XS
    je .gu
    cmp dword [rdi+TR_TYPE],WT_Q5_K
    je .down
    cmp dword [rdi+TR_TYPE],WT_Q6_K
    jne .no
.down:
    cmp dword [rax-16],'down'
    jne .no
    jmp .k
.gu:
    cmp dword [rax-16],'down'
    je .no
.k: call x_mtp                          ; (Qwen4's own layer for drafts: a few tokens at a time)
    jnz .no
    mov rax,[rdi+TR_NE0]
    test rax,rax
    jz .no
    test eax,255
    jnz .no
    call x_q8_stride
    mov ecx,eax
    mov rdx,[rdi+TR_NE1]
    imul rdx,rax
    mov eax,1
    ret
.no:
    xor eax,eax
    ret
; pack_keep_add(rdi = a matrix's VA, rsi = its rows')
pack_keep_add:
    mov eax,[rel x_nkept]
    cmp eax,KEEP_MAX
    jae .r
    lea rcx,[rel x_kepts]
    shl eax,4
    mov [rcx+rax],rdi
    mov [rcx+rax+8],rsi
    inc dword [rel x_nkept]
.r: ret
; x_keep_on() -> ZF clear: exact mode on a GPU that has read this kind of file so, or rows under test.  Keeps the registers
x_keep_on:
%ifdef SASS_SM120
    cmp dword [rel g_arch_buf+4],'4exp' ; (Qwen4 reads no faster with them: 6,256 MiB for nothing on an RTX PRO 4500)
    jne x_newb
%else
    test dword [rel ops_mode],PM_XTEST
    jnz .r
    test dword [rel ops_mode],PM_EXACT
    jz .r
    push rcx
    lea rcx,[rel x_keep_q4]
    cmp dword [rel g_arch_buf+4],'4exp'
    je x_new.in
    lea rcx,[rel x_keep_q3]
    cmp dword [rel g_arch_buf+4],'3moe'
    je x_new.in
    lea rcx,[rel x_keep_q35]
    cmp dword [rel g_arch_buf+4],'35mo'
    je x_new.in
    pop rcx
    cmp eax,eax                         ; (ZF: no other kind)
%endif
.r: ret
; x_rkept(rax = a matrix's VA) -> rax its rows' or 0.  Keeps the others
x_rkept:
    push rcx
    push rdx
    lea rdx,[rel x_kepts]
    mov ecx,[rel x_nkept]
.l: dec ecx
    js .no
    cmp [rdx],rax
    je .y
    add rdx,16
    jmp .l
.y: mov rax,[rdx+8]
    jmp .r
.no:
    xor eax,eax
.r: pop rdx
    pop rcx
    ret
; the launch that makes them: the experts' kernels, over a whole matrix
p_x_keep:
    xor eax,eax
    cmp dword [rdi+OPA_M1],1
    sete al
    ret
a_x_keep:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W1]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x170],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x174],eax
    mov eax,[rsi+OPA_LDY]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x17c],eax
    add eax,15
    shr eax,4
    QG rcx, eax, 1, 1
    ret
%endif

; x_q8_stride(eax = K) -> rax: a Q8_0 row's bytes (K codes, K / 32 fp16), 16-aligned
x_q8_stride:
    push rcx
    mov ecx,eax
    shr ecx,4
    lea eax,[rax+rcx+15]
    and eax,-16
    pop rcx
    ret

; x_row_bytes(edi = weight type, esi = K) -> eax: a row's bytes: the file's blocks, or Q8_0 rows made
x_row_bytes:
    cmp edi,WT_Q8_0
    jne moe_row_bytes
    mov eax,esi
    jmp x_q8_stride

; x_cvq(rdi = the bank, r10 = the file's rows, r9d = rows, eax = K, r11d = their
; stride; rcx = QMD): k_x_cvf_q6kg or k_x_cvf_q5kg into xm_cv
x_cvq:
    mov [rdi+0x168],r10
    mov r10,[rel xm_cv]
    mov [rdi+0x160],r10
    mov [rdi+0x170],eax
    mov [rdi+0x174],r11d
    call x_q8_stride
    mov [rdi+0x178],eax
    mov [rdi+0x17c],r9d
    lea r10d,[r9+15]
    shr r10d,4
    QG rcx, r10d, 1, 1
    ret

q_xgm6:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r10,[rbx+OPA_W]
    mov r9d,[rbx+OPA_M]
    mov eax,[rbx+OPA_K]
    mov r11d,[rbx+OPA_WSTRIDE]
    call x_cvq
    call x_gm_q80
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov rsi,rbx
    mov rdx,r12
    call a_xgn
    mov rax,[rel xm_cv]
    mov [rdi+0x168],rax
    mov eax,[rbx+OPA_K]
    call x_q8_stride
    mov [rdi+0x190],eax
.r: add rsp,8
    pop r12
    pop rbx
    ret

; ---- a chunk's last row only (NRF_LAST, a head after a chunk): the norm of
; that row (the chunk's OC_CHUNK rows), one row out
p_x_norm_l:
    xor eax,eax
    test dword [rdi+OPA_K],31
    jnz .r
    test dword [rdi+NRA_FLAGS],NRF_LAST
    setnz al
.r: ret

x_norm_last:                            ; [rdi+0x168] += (OC_CHUNK - 1) K 4, grid 1
    mov eax,[rdx+OC_CHUNK]
    test eax,eax
    jz .g
    dec eax
    imul eax,[rsi+OPA_K]
    shl rax,2
    add [rdi+0x168],rax
.g: mov eax,1
    GRID eax,1,1
    ret

a_x_norm_l:
    call a_x_norm
    jmp x_norm_last

a_x_norm_lq:
    call a_x_norm_q
    mov dword [rdi+0x1a8],32            ; one row: ldb 32
    jmp x_norm_last
%ifdef SASS_SM120
; ... with exact_gptoss.inc's sixteen warps, 96 blocks of 32 at most; p_lanes: the row of OP_LANE
p_x_norm_qfl:
    cmp dword [rdi+OPA_K],3072
    jbe p_x_norm_l
    xor eax,eax
    ret
a_x_norm_qfl:
    call a_x_norm_qf
    mov dword [rdi+0x1a8],32
    jmp x_norm_last
p_lanes:
    mov eax,1
    ret
; x_even(rdi = the bank, eax = a matrix's rows, r8d = matrices, r9d = warps an SM holds) -> eax CTAs a matrix.  A one-token
; product is as slow as its last warp: every warp that all SMs hold at once gets the same share of the rows, in as many
; waves as leave a warp XEV_ROWS at most (exact_gemvr.inc's k_x_ge_*, c0[0x1bc]).  Keeps the other registers but r8, r9
%ifndef XEV_ROWS
%define XEV_ROWS        8
%endif
x_even:
    push rbx
    push rcx
    push rdx
    mov ebx,eax                         ; a matrix's rows
    imul r9d,[rel ops_ctx+OC_SMS]       ; warps in a wave
    imul eax,r8d
    dec eax
    mov ecx,eax                         ; all rows - 1
    mov eax,r9d
    imul eax,[rel xev_rows]
    xchg eax,ecx                        ; rows in a full wave
    push rax
    xor edx,edx
    div ecx
    inc eax                             ; waves
    imul r9d,eax                        ; warps in all of them
    pop rax
    xor edx,edx
    div r9d
    inc eax
    mov ecx,eax                         ; rows a warp
    shr r9d,2
.l: lea r10d,[rcx*4]                    ; each matrix's rows are rounded up to whole CTAs: when that makes
    lea eax,[rbx+r10-1]                 ; more than there is room for, a row more a warp
    xor edx,edx
    div r10d
    mov r10d,eax
    imul r10d,r8d
    cmp r10d,r9d
    jbe .ok
    inc ecx
    jmp .l
.ok:
    mov [rdi+0x1bc],ecx
    mov dword [rdi+0x1c8],0
    pop rdx
    pop rcx
    pop rbx
    ret
; a_xwv in even shares, 88 registers
a_xwv_ev:
    call a_xwv
    mov eax,[rsi+OPA_M]
    mov r8d,1
    mov r9d,[rel xev_warps88]
    call x_even
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,1,r8w
    ret
section .data
align 4
xev_warps88:    dd 16                   ; warps an SM holds of a kernel with 88 registers, with 96
xev_warps96:    dd 12
xev_rows:       dd XEV_ROWS
section .text
%endif

; ---- the dense rows' RoPE, attention and argmax in this family: its state
; block (qwen35_args.inc q35_state) keeps the dense one, whose position they
; read, at + Q35_DENSE_STATE, and its next token at +12 (theirs: +8)
a_x_rope35:
    call a_x_rope
    mov ecx,0x198
    jmp q3_state

a_x_attn35:
    call a_x_attn
    mov ecx,0x180
    jmp q3_state

a_x_argmax35:                           ; (k_argmax_p2, the second slot, writes state + 8)
    push rcx
    sub rsp,8
    call a_argmax
    add rsp,8
    pop rcx
    add qword [rcx+QSLOT+256+0x168],4
    ret

; x_moe_ran() -> eax 1: exact mode of this file's architecture has given the CPU
; engine's logits, generated tokens' included, on this GPU (x_ran), or the harness
; asks for rows under test (TIE_EXACT=t). Else 0, and why in ops_why
extern g_arch_buf, ops_why, s_untested, g_fam_send
x_moe_ran:
    mov eax,1
    test dword [rel ops_mode],PM_XTEST
    jnz .r
    call x_ran_here
    test eax,eax
    jnz .r
    lea rcx,[rel x_not_ran]
    mov [rel ops_why],rcx
.r: ret

; x_ran_here() -> eax 1: this GPU has run a file of this architecture in the mode asked for (runtime/ops/ran.inc; the rows with
; its SM count), else 0.  x_ran_width(eax = the model's width): ... and of this width.  Clobbers rcx and rdx alone
x_ran_width:
    push rdi
    push rbx
    push rsi
    mov esi,eax
    jmp x_ran_mode
x_ran_here:
    push rdi
    push rbx
    push rsi
    xor esi,esi
x_ran_mode:
    lea rbx,[rel x_ran]
    mov edi,RAN_FAST
    test dword [rel ops_mode],PM_EXACT
    jz x_ran_in
    mov edi,RAN_EXACT
x_ran_in:
%ifdef SASS_SM120
    mov edx,KIND_120
%else
    call kh_sm89
    mov edx,eax                         ; 1: Ada
%endif
.l: cmp byte [rbx],0
    je .no
    mov rcx,[rel g_arch_buf]
    cmp rcx,[rbx]
    jne .n
    mov rcx,[rel g_arch_buf+8]
    cmp rcx,[rbx+8]
    jne .n
    cmp edx,[rbx+RAN_KIND]
    jne .n
    mov ecx,[rel ops_ctx+OC_SMS]        ; (what may start: cards.inc)
    cmp ecx,[rbx+RAN_SMS]
    jne .n
    test [rbx+RAN_MODES],edi
    jz .n
%ifdef SASS_SM120
    test dword [rbx+RAN_MODES],RAN_OPEN
    jz .any
    cmp qword [rel g_fam_send],0
    jne .n
.any:
%endif
    test esi,esi
    jz .y
    cmp esi,[rbx+RAN_WIDTH]
    je .y
.n: add rbx,RAN_ROW
    jmp .l
.y: mov eax,1
    jmp .r
.no:
    xor eax,eax
.r: pop rsi
    pop rbx
    pop rdi
    ret

; x_newn() -> ZF clear: this GPU has run k_x_norm4f and k_x_dot_q8f with this file's
; architecture (x_newn_ran), or rows under test were asked for. Keeps the registers but eax
x_newn:
    test dword [rel ops_mode],PM_XTEST
    jnz .r
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    call .ran
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    test eax,eax
.r: ret
.ran:
%ifdef SASS_SM120                       ; (Blackwell's cards have one table for every question)
    jmp x_ran_here
%else
    push rdi
    push rbx
    push rsi
    xor esi,esi
    mov edi,RAN_BOTH
    lea rbx,[rel x_newn_ran]
    jmp x_ran_in
%endif

%ifdef SASS_SM120
; x_newb() -> ZF clear: exact mode reads a prompt with the kernels that the A10G, the L4 and the L40S had first (exact_gemml.inc,
; exact_delta35.inc, exact_attnc.inc) and keeps the experts' rows (x_keep_on): a card that has run them with this kind of
; file (x_newb_ran), or rows under test. Never a DGX Spark's 48 SMs (as x_tiled). Keeps the registers
x_newb:
    push rax
    xor eax,eax
    cmp dword [rel g_card],CARD_SPARK
    je .t
    inc eax
    test dword [rel ops_mode],PM_XTEST
    jnz .t
    dec eax
    test dword [rel ops_mode],PM_EXACT
    jz .t
    push rcx
    lea rcx,[rel x_newb_ran]
    call .look
    pop rcx
.t: test eax,eax
    pop rax
    ret
.look:                                  ; (rcx = a table, eax = 0) -> eax 1: this file on this card is in it.  Clobbers rcx
    push rdx
.l: mov edx,[rcx]
    test edx,edx
    jz .d
    add rcx,8
    cmp edx,[rel g_arch_buf+4]
    jne .l
    mov edx,[rcx-4]
    cmp edx,[rel g_card]
    jne .l
    inc eax
.d: pop rdx
    ret
; P_NEWB p: p_nb, the predicate p of a row for those cards (gpu/arm64/gen.py leaves such rows out)
%macro P_NEWB 1
%1_nb:
    call x_newb
    jnz %1
    xor eax,eax
    ret
%endmacro
; x_neww() -> ZF clear: a written token's kernels in even shares of the rows (x_even), its norms and its branches side by
; side: the cards and files that have run them (x_neww_ran), in both modes where both have the row, or rows under test.
; Keeps the registers
x_neww:
    push rax
    xor eax,eax
    cmp dword [rel g_card],CARD_SPARK
    je .t
    cmp dword [rel g_arch_buf+4],'oss'  ; (as x_newb)
    je .t
    inc eax
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .t
    dec eax
    push rcx
    lea rcx,[rel x_neww_ran]
    call x_newb.look
    pop rcx
.t: test eax,eax
    pop rax
    ret
%macro P_NEWW 1-2                       ; p_nw, for such rows
%1_nw:
    call x_neww
    jnz %1
    xor eax,eax
    ret
%endmacro
P_NEWW p_x_norm_qfl
P_NEWW p_x_norm_f
P_NEWW p_lanes
P_NEWW p_x35_mv
P_NEWW p_x35_glu1
P_NEWW p_xmg_few
P_NEWW p_x4_mg_gr
%endif

; x_newe() -> ZF clear: this GPU has run the newer kernels for experts' rows as the file has
; them (k_x_gr_iq4xs, k_x_cvg_iq4xs, k_x_gr_q4kg, k_x_gs_q4kg), with this kind of model
; (x_newe_q4, _q3, _q35: Qwen4, and Qwen3's and Qwen3.5's mixtures; PM_GMF, PM_GMX: Gemma 4) or on a card that takes them for every one (x_newe_ran), or rows under
; test were asked for. Keeps the registers
%ifdef SASS_SM120
x_newe:
; x_new() on SM120: a DGX Spark's GPU, which has 48 SMs (gpu/arm64 runs it, not this engine: for
; its traces), an RTX PRO 4500 (82), or a card that has run this file's mixture of experts with them (ran.inc): its
; build has no older kernels for those
x_new:
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .r
    push rax
    mov eax,1
    cmp dword [rel ops_ctx+OC_SMS],CARD_SPARK   ; (by the SMs: a card without a name has no other kernels here, either; cards.inc)
    je .t
    cmp dword [rel ops_ctx+OC_SMS],CARD_PRO4500
    je .t
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    call x_ran_here
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
.t: test eax,eax
    pop rax
.r: ret
%else
x_newf:                                 ; the same for exact_gemmf.inc's tiles of a few tokens (x_newf_ran)
    push rcx
    lea rcx,[rel x_newf_ran]
    jmp x_new.in
x_newa:                                 ; the same for k_x_attn_bk_h64 and k_x_attn_o_h64 (x_newa_ran)
    push rcx
    lea rcx,[rel x_newa_ran]
    jmp x_new.in
x_norm22:                               ; ... for k_x_norm_qf22 and k_x_g4y_q80
    push rcx
    lea rcx,[rel x_norm22_ran]
    jmp x_new.in
x_newe:
    push rcx
    lea rcx,[rel x_newe_q4]
    cmp dword [rel g_arch_buf+4],'4exp'
    je x_new.in
    test dword [rel ops_mode],PM_GMF | PM_GMX
    jnz .gm
    lea rcx,[rel x_newe_q3]
    cmp dword [rel g_arch_buf+4],'3moe'
    je x_new.in
    lea rcx,[rel x_newe_q35]
    cmp dword [rel g_arch_buf+4],'35mo'
    je x_new.in
    lea rcx,[rel x_newe_ran]
    jmp x_new.in
.gm:
    pop rcx
    ret
; x_new() -> ZF clear: this GPU has run the kernels for a matrix row in one piece and for a
; prompt's tiles in shared memory (x_new_ran: exact_gemvr.inc's k_x_gr_q80, _q6k, _mx,
; _q4k, exact_gemms.inc's k_x_gs_q80, _mx, _q4k, and k_x_norm_qf), or rows under test were
; asked for. Keeps the registers
x_new:
    push rcx
    lea rcx,[rel x_new_ran]
.in:
    push rax
    push rdx
    push r8
    push r9
    push r10
    push r11
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .r
    push rcx
    call kh_sm89
    pop rcx
.l: cmp dword [rcx],-1
    je .r                               ; (ZF)
    cmp eax,[rcx]
    jne .n
    mov edx,[rel ops_ctx+OC_SMS]        ; (what may start: cards.inc)
    cmp edx,[rcx+4]
    jne .n
    or eax,1
    jmp .r
.n: add rcx,8
    jmp .l
.r: pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rax
    pop rcx
    ret

%endif

; P_NEW p, P_NEWE p: p_n, p_ne, the predicate p of a row for those GPUs
%macro P_NEW 1
%1_n:
    call x_new
    jnz %1
    xor eax,eax
    ret
%endmacro
%macro P_NEWA 1                         ; p_na: ... that have run the attention x_newa_ran is for
%1_na:
    call x_newa
    jnz %1
    xor eax,eax
    ret
%endmacro
%macro P_NEWF 1                         ; p_nf: ... that have run the tiles of a few tokens
%1_nf:
    call x_newf
    jnz %1
    xor eax,eax
    ret
%endmacro
%macro P_NEWE 1
%1_ne:
    call x_newe
    jnz %1
    xor eax,eax
    ret
%endmacro
P_NEW p_x_mv
P_NEW p_x_mm
P_NEW p_x35_mv
P_NEW p_x35_mm
P_NEW p_x35_glu1
P_NEW p_x35_glub
; p_l: exact_gemml.inc's tiles of 128 rows, whose time is about that of a tile of 64: rows of whole
; chunks of %2 values; p_l_n: on the GPUs that have run them (x_new)
%macro P_GL 2
%1_l:
    test dword [rdi+OPA_K],%2 - 1
    jz %1
    xor eax,eax
    ret
%endmacro
P_GL p_x_mm, 256
P_GL p_x35_mm, 256
P_GL p_x35_glub, 256
P_GL p_h_gs, 128
p_h_gs_h:                               ; ... of 128 k + 64 values (k_x_gl_q80h)
    test dword [rdi+OPA_K],64
    jz .no
    test dword [rdi+OPA_K],63
    jz p_h_gs
.no:
    xor eax,eax
    ret
%ifdef SASS_SM120
P_NEWB p_x_mm_l
P_NEWB p_x35_mm_l
P_NEWB p_x35_glub_l
P_NEWB p_h_gs_l
P_NEWB p_h_gs_h
%endif
%ifndef SASS_SM120
P_NEWE p_xwv_few
P_NEWE p_xgm
P_NEWE p_xmg_few
P_NEWE p_x4_mg_gr
P_NEWA p_h_att_b
P_NEWA p_h_att_o
P_NEWA p_x_att_b
P_NEWA p_x_att_o
P_NEWA p_x_att_d
P_NEWA p_h_att_d
P_NEWA p_x_norm_f
P_NEW p_gr_few
P_NEW p_gr
P_NEW p_h_gs
P_NEW p_h_gv64
P_NEWF p_x_mm_eight
P_NEWF p_x_mm_eight8
P_NEWF p_x_mm_few
P_NEWF p_x_mm_few8
P_NEWF p_x_mm_f
P_NEW p_go_few
P_NEW p_go_norm_qf

; p_sl_gr, p_sl_mv: with several requests at a time (hl_lanes, runtime/ops/slots.inc) a matrix that no tile
; takes (a vocabulary that isn't a multiple of 64, in the head for all of them): a token after the other
p_sl_gr:
    cmp dword [rel hl_lanes],2
    jae p_gr_n
    xor eax,eax
    ret
p_sl_q8e:                               ; (slots35_rows.inc: the head's input in fast mode)
    xor eax,eax
    cmp dword [rel hl_lanes],2
    setae al
    ret
p_sl_mv:
    cmp dword [rel hl_lanes],2
    jae p_x_mv_n
    xor eax,eax
    ret

; p_gw_fit(rdi = OPA) -> ZF clear: a prompt's matrix takes exact_gemmw.inc's tiles of 128 rows
; sooner than exact_gemms.inc's of 64, by the rounds in which the SMs, one tile each, are
; done: a tile of 128 takes 1.54 of the other's time. Keeps the registers but the flags
p_gw_fit:
    push rax
    push rcx
    push rdx
    push r8
    push r9
    mov r8d,[rdi+OPA_ROWS]
    add r8d,63
    shr r8d,6
    mov r9d,[rel ops_ctx+OC_SMS]
    test r9d,r9d
    jz .r
    mov eax,[rdi+OPA_M]
    add eax,63
    shr eax,6
    imul eax,r8d
    lea eax,[rax+r9-1]
    xor edx,edx
    div r9d
    imul ecx,eax,13                     ; rounds of 64
    mov eax,[rdi+OPA_M]
    add eax,127
    shr eax,7
    imul eax,r8d
    lea eax,[rax+r9-1]
    xor edx,edx
    div r9d
    imul eax,eax,20                     ; ... of 128
    cmp eax,ecx
    seta al
    xor al,1
.r: pop r9
    pop r8
    pop rdx
    pop rcx
    pop rax
    ret
P_NEW p_x_mm_l
P_NEW p_x35_mm_l
P_NEW p_x35_glub_l
P_NEW p_h_gs_l
%macro P_GW 1
%1_w:
    push rsi
    push r9
    mov esi,[rdi+OPA_M]
    mov r9d,[rdi+OPA_K]
    call tile_gap                       ; (moe_lists_args.inc)
    pop r9
    pop rsi
    jc %%no
    call p_gw_fit
    jnz %1
%%no:
    xor eax,eax
    ret
%endmacro
P_GW p_x_mm
P_GW p_x35_mm
P_GW p_x35_glub
P_GW p_h_gs
%endif

section .data
align 4
; 1: Ada, SMs, as below
x_new_ran:      dd 1, 58,  0, 80,  1, 142,  -1
x_newe_ran:     dd 1, 58,  -1
x_newa_ran:     dd 1, 58,  0, 80,  1, 142,  -1
x_newf_ran:     dd 1, 58,  0, 80,  1, 142,  -1
x_norm22_ran:   dd 1, 58,  0, 80,  -1
x_newe_q4:      dd 1, 58,  0, 80,  1, 142,  -1
x_newe_q3:      dd 1, 58,  1, 142,  -1
x_newe_q35:     dd 1, 58,  0, 80,  1, 142,  -1
%ifdef OPS_DRAFT
x_keep_q4:      dd 1, 142,  -1          ; (the L40S: a card of 24 GB has no room for them)
x_keep_q3:      dd -1
x_keep_q35:     dd 1, 142,  -1
%endif
%ifdef XM_XT
x_gl_q4:        dd 1, 58,  0, 80,  1, 142,  -1
x_gl_q3:        dd 1, 58,  1, 142,  -1
x_gl_q35:       dd 1, 58,  0, 80,  1, 142,  -1
%endif
%define RAN_ROWS
%include "ran.inc"
section .data
align 8
; as x_ran: k_x_norm4f, k_x_dot_q8f (x_newn)
x_newn_ran:
RAN 'qwen4exp', 0, AD10X, 58, RAN_BOTH          ; Qwen4-35B-A3B
RAN 'qwen4exp', 0, GA10X, 80, RAN_BOTH
RAN 'qwen4exp', 0, AD10X, 142, RAN_BOTH
RAN 'qwen35moe', 0, AD10X, 58, RAN_BOTH         ; Qwen3.5-35B-A3B, Qwen3.6-35B-A3B
RAN 'qwen35moe', 0, GA10X, 80, RAN_BOTH
RAN 'qwen35moe', 0, AD10X, 142, RAN_BOTH
    dq 0, 0
%ifdef SASS_SM120
x_newb_ran:                             ; architecture, SMs
    dd '35mo', 82                       ; Qwen3.5-35B-A3B and Qwen3.6-35B-A3B
    dd 'a4', 82                         ; Gemma 4 26B-A4B
    dd '4exp', 82                       ; Qwen4-35B-A3B
    dd 'oss', 82                        ; gpt-oss-20b
    dd 0
x_neww_ran:
    dd '35mo', 82
    dd 'a4', 82
    dd '4exp', 82                       ; Qwen4-35B-A3B
    dd 0
%endif
x_not_ran:      db "exact mode was asked for (--exact, or TIE_EXACT=1), and this model has not been checked in it on this GPU", 10, 0
section .text

; ---- moe_route: k_x_rdots, k_x_route (E <= 256, used <= 32). Every file with
; experts needs it, so it is where a GPU no such file has run on is refused
p_xmr:
    push rdx
    call x_moe_ran
    pop rdx
    test eax,eax
    jnz .any
    ret
.any:
    xor eax,eax
    cmp dword [rdi+OPA_M],256
    ja .r
    mov ecx,[rdi+MOA_USED]
    test ecx,ecx
    jz .r
    cmp ecx,32
    ja .r
    cmp ecx,[rdi+OPA_M]
    ja .r
    test dword [rdi+OPA_M],7
    jnz .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

a_xmr:
    push rbx
    mov rbx,rsi
    mov rax,[rel xm_logits]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x178],eax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x17c],eax
    mov [rdi+0x184],eax                 ; the rows K apart
    mov eax,[rbx+OPA_ROWS]
    mov [rdi+0x180],eax
    add eax,3
    shr eax,2
    mov edx,[rbx+OPA_M]
    shr edx,3
    QG rcx, edx, eax, 1
    QNEW k_x_route, 112, 0x400, 32, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rel xm_logits]
    mov [rdi+0x168],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x178],eax
    mov eax,[rbx+MOA_USED]
    mov [rdi+0x180],eax
    add eax,eax
    mov [rdi+0x188],eax
    mov eax,[rbx+OPA_ROWS]
    QG rcx, eax, 1, 1
.r: pop rbx
    ret

; ---- moe_glu: the experts' gate and up rows (the row's type) for each (token, route)
; into A4 as [B used][gate | up], h = silu(gate) up into the experts'
; FMT_Q8E rows, their down rows (Q4_K, Q5_K, Q6_K or Q8_0) into A4 as [B used][K], then
; the sum in ascending expert id (k_x_moe_sum) into OUT.  Q8_0 beside Q8_0, Q4_K or IQ4_XS is moe_lists_args.inc's
p_xmg:
    xor eax,eax
    mov ecx,[rdi+OPA_WT1]
    cmp ecx,[rdi+OPA_WT]
    jne .r
    cmp ecx,WT_IQ4_XS                   ; (exact_q4_rows.inc's rows)
    je .gu
    cmp ecx,WT_Q4_K
    je .gu
    cmp dword [rdi+OPA_WT2],WT_Q8_0
    jne .mix
    cmp ecx,WT_Q8_0
    je .r
.mix:                                   ; (draft_rows.inc's)
    cmp ecx,WT_Q8_0
    je .gu
    cmp ecx,WT_Q5_K
    je .down
    cmp ecx,WT_Q6_K
    jne .r
.down:
    cmp dword [rdi+OPA_WT2],WT_Q8_0
    je .t
.gu:
    mov ecx,[rdi+OPA_WT2]
    cmp ecx,WT_Q4_K
    je .t
    cmp ecx,WT_Q5_K
    je .t
    cmp ecx,WT_Q6_K
    jne .r
.t: test dword [rdi+OPA_K],255
    jnz .r
    mov ecx,[rdi+OPA_M]
    test ecx,255
    jnz .r
    cmp ecx,XM_MAXF
    ja .r
    add ecx,ecx
    cmp ecx,[rdi+OPA_K]                 ; gate | up fit in a slot of A4
    ja .r
    mov ecx,[rdi+MOA_USED]
    test ecx,ecx
    jz .r
    cmp ecx,MOE_MAX_K
    ja .r
    cmp dword [rdi+OPA_A3+4],NO_ACT     ; A4
    je .r
    cmp qword [rel xm_q8],0
    je .r
    imul ecx,[rdi+OPA_ROWS]             ; h's rows fit the scratch, as p_ml_glu looks: a chunk can have 2,048 tokens
    add ecx,31
    and ecx,-32
    push rdx
    mov edx,[rdi+OPA_M]
    imul rdx,rcx
    cmp rdx,XM_CODES
    setbe al
    pop rdx
.r: ret

p_mix: jmp p_xmg                        ; (mixes_rows.inc's: names of their own, by which gpu/arm64/gen.py leaves them out)
p_mix_grp: jmp p_x4_mg_grp
p_xwv_few:                              ; p_xwv, p_xmg, but no prompt's chunk (p_xgm, p_xmg_grp)
    call p_xwv
    jmp p_xmg_few.few
section .data
align 4
global x_list_rows                      ; the experts' lists from so many tokens on, a GEMV for each token and route below
x_list_rows:    dd XM_GEMM_ROWS         ; (runtime/ops/slots.inc: fewer, where they are of several requests)
section .text
p_xmg_few:
    call p_xmg
.few:
    test eax,eax
    jz .r
    xor eax,eax
    mov ecx,[rel x_list_rows]
    cmp [rdi+OPA_ROWS],ecx
    setb al
.r: ret

%ifdef SASS_SM120
x_mgre:                                 ; ... whose warps have even shares of the rows (k_x_ge_*)
    mov byte [rel xm_gr],2
    jmp x_mg.f
%endif
x_mgr:                                  ; the same with exact_gemvr.inc's kernels (gate and up: the row's)
    stc
    jmp x_mg.e
x_mg:
    clc
.e: setc byte [rel xm_gr]
.f:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,24
    mov rbx,rsi
    mov r12,rdx
    mov r13,rdi
    mov r14,rcx
    ; the routes' rows: ldb of h, B used
    mov eax,[rbx+OPA_ROWS]
    imul eax,[rbx+MOA_USED]
    XLDB
    mov [rsp],eax                       ; h's ldb
    mov edi,[rbx+OPA_WT]
    mov esi,[rbx+OPA_K]
    call x_row_bytes
    mov [rsp+4],eax                     ; gate / up row bytes
    mov edi,[rbx+OPA_WT2]
    mov esi,[rbx+OPA_M]
    call x_row_bytes
    mov [rsp+8],eax                     ; down row bytes
    ; 1, 2. gate, up: A4[n][0 .. 2M) = {gate_e, up_e} . x_b, one launch
    mov rdi,r13
    mov rax,[rbx+OPA_W]
    call .gu
    mov rax,[rbx+OPA_W1]
    mov [rdi+0x1c0],rax
    mov ecx,[rbx+OPA_M]
    mov [rdi+0x1b8],ecx
    add ecx,ecx
    mov [rdi+0x188],ecx
%ifdef SASS_SM120
    cmp byte [rel xm_gr],2
    je .gue
%endif
    add ecx,15
    shr ecx,4
.gug:
    mov edx,[rbx+MOA_USED]
    mov r8d,[rbx+OPA_ROWS]
    QG r14, ecx, edx, r8d
    ; 3. h = silu(gate) up, quantized
    mov eax,[rsp]
    call x_mg_glu
    test rax,rax
    jz .r
    ; 4. down: A4[n][0 .. K) = down_e . h_n
%ifdef SASS_SM120
%ifdef OPS_KEEP
    cmp byte [rel xm_gr],2
    jne .dfile
    mov rax,[rbx+OPA_W2]                ; (its Q8_0 rows where they are kept: keep_rows)
    call x_rkept
    test rax,rax
    jz .dfile
    mov [rsp+16],rax
    mov byte [rel xm_gr],3
    QNEW k_x_ge_q80, 88, 0x400, 128, 0, 0
    jmp .dn
.dfile:
%endif
%endif
    cmp dword [rbx+OPA_WT2],WT_Q6_K
    je .d6
    cmp dword [rbx+OPA_WT2],WT_Q5_K
    je .d5
    cmp dword [rbx+OPA_WT2],WT_Q8_0
    je .d8
    cmp byte [rel xm_gr],0
    jne .d4r
    QNEW k_x_gv_q4kg, 104, 0x400, 128, 0, 0
    jmp .dn
.d4r:
%ifdef SASS_SM120
    cmp byte [rel xm_gr],2
    jne .d4o
    QNEW k_x_ge_q4kg, 96, 0x400, 128, 0, 0
    jmp .dn
.d4o:
%endif
    QNEW k_x_gr_q4kg, 96, 0x400, 128, 0, 0
    jmp .dn
.d5:
%ifdef SASS_SM120
    cmp byte [rel xm_gr],2
    jne .d5o
    test dword [rel ops_mode],MX_MODES
    jz .d5o
    call fx_on
    jz .d5o
    mov byte [rel xm_gr],4
    QNEW k_fx_ge_q5kg, 100, 0x400, 128, 0, 0
    jmp .dn
.d5o:
%endif
    QNEW k_x_gv_q5kg, 136, 0x400, 128, 0, 0
    jmp .dn
.d8:
    QNEW k_x_gr_q80, 88, 0x400, 128, 0, 0
    jmp .dn
.d6:
    QNEW k_x_gv_q6kg, 136, 0x400, 128, 0, 0
.dn:
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_W2]
    mov [rdi+0x168],rax
    mov rax,[rel xm_q8]
    mov [rdi+0x170],rax
    mov rax,[rel xm_xs]
    mov [rdi+0x178],rax
    mov rax,[rel xm_xsum]
    mov [rdi+0x180],rax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x188],eax                 ; rows: K
    mov [rdi+0x19c],eax                 ; Y rows K apart
    mov ecx,[rsp+8]
    imul eax,ecx
    mov [rdi+0x1ac],eax                 ; an expert's K rows
    mov eax,[rbx+OPA_M]
    mov [rdi+0x18c],eax                 ; of M
    mov [rdi+0x190],ecx
    mov dword [rdi+0x194],0
    mov eax,[rsp]
    mov [rdi+0x198],eax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x1a0],rax
    mov eax,[rbx+MOA_USED]
    mov [rdi+0x1a8],eax
    mov dword [rdi+0x1b0],1             ; the input row is the route's
    mov dword [rdi+0x1b4],1
    mov dword [rdi+0x1b8],0
    mov ecx,[rbx+OPA_K]
%ifdef SASS_SM120
    cmp byte [rel xm_gr],3
    je .dgk
    cmp byte [rel xm_gr],4
    je .dge
    cmp byte [rel xm_gr],2
    jne .dgo
    cmp dword [rbx+OPA_WT2],WT_Q4_K
    je .dge
.dgo:
%endif
    add ecx,15
    shr ecx,4
.dg:
    mov edx,[rbx+MOA_USED]
    mov r8d,[rbx+OPA_ROWS]
    QG r15, ecx, edx, r8d
    ; 5. OUT (+)= the routes' sum in ascending expert id
    call x_mg_sum
.r: add rsp,24
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%ifdef SASS_SM120
.gue:
    call .share
    jmp .gug
.dge:
    call .share
    jmp .dg
.dgk:
    mov rax,[rsp+16]                    ; M codes, then M / 32 scales
    mov [rdi+0x168],rax
    mov eax,[rbx+OPA_M]
    mov edx,eax
    shr edx,4
    add eax,edx
    mov [rdi+0x190],eax
    imul eax,[rbx+OPA_K]
    mov [rdi+0x1ac],eax
    mov r9d,[rel xev_warps88]
    call .share8
    jmp .dg
.share:                                 ; (ecx = a route's rows, rdi = the bank) -> ecx its CTAs
    mov r9d,[rel xev_warps96]
.share8:
    mov eax,ecx
    mov r8d,[rbx+MOA_USED]
    imul r8d,[rbx+OPA_ROWS]
    call x_even
    mov ecx,eax
    ret
%endif
; .gu: the gate / up launch's bank (rdi = cbuf, rax = W): Y = A4 (rows 2M
; apart), the token's FMT_Q8E rows (the program's x), the routes
.gu:
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rax
    mov rax,[r12+OC_Q8E]
    mov [rdi+0x170],rax
    mov rax,[r12+OC_Q8E_XS]
    mov [rdi+0x178],rax
    mov rax,[r12+OC_Q8E_XSUM]
    mov [rdi+0x180],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x188],eax
    add eax,eax
    mov [rdi+0x19c],eax                 ; ldy 2M
    mov eax,[rbx+OPA_K]
    mov [rdi+0x18c],eax
    mov eax,[rsp+4+8]                   ; (the caller's frame: return address above it)
    mov [rdi+0x190],eax
    imul eax,[rbx+OPA_M]
    mov [rdi+0x1ac],eax                 ; an expert's M rows
    mov dword [rdi+0x194],0
    mov eax,[rbx+OPA_ROWS]
    XLDB
    mov [rdi+0x198],eax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x1a0],rax
    mov eax,[rbx+MOA_USED]
    mov [rdi+0x1a8],eax
    mov dword [rdi+0x1b0],0
    mov dword [rdi+0x1b4],1
    ret

; x_mg_glu(rbx = OPA, eax = h's ldb) -> rax the launch or 0 (clobbers r15, rbp):
; h = silu(gate) up, quantized (k_x_swiglu on the B used rows of A4)
x_mg_gelu:                              ; the same with gelu(gate)
    mov ebp,eax
    sub rsp,8
%ifdef SASS_SM120
    call xe_on
    jz .o
    QNEW k_x_geglu_l, 126, 0x400, 128, 0, 0
    jmp x_mg_glu.bank
.o:
%endif
    QNEW k_x_geglu, 64, 0x400, 256, 0, 0
    jmp x_mg_glu.bank
x_mg_glu:
    mov ebp,eax
    sub rsp,8
%ifdef SASS_SM120
    call xe_on
    jz .o
    QNEW k_x_swiglu_l, 126, 0x400, 128, 0, 0
    jmp .bank
.o:
%endif
    QNEW k_x_swiglu, 64, 0x400, 256, 0, 0
.bank:
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rax
    mov rax,[rel xm_q8]
    mov [rdi+0x168],rax
    mov rax,[rel xm_xs]
    mov [rdi+0x170],rax
    mov rax,[rel xm_xsum]
    mov [rdi+0x178],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x180],eax
    mov [rdi+0x190],eax                 ; up M floats after gate
    add eax,eax
    mov [rdi+0x184],eax                 ; rows 2M apart
    mov qword [rdi+0x188],0
    mov eax,ebp
    mov [rdi+0x194],eax
    mov ecx,[rbx+OPA_M]
    shr ecx,5
%ifdef SASS_SM120
    call xe_on
    jz .g
    mov eax,[rbx+OPA_ROWS]
    imul eax,[rbx+MOA_USED]
    call xe_grid
    QG r15, eax, 1, 1
    mov rax,r15
    jmp .r
.g:
%endif
    add ecx,7
    shr ecx,3
    mov edx,[rbx+OPA_ROWS]
    imul edx,[rbx+MOA_USED]
    QG r15, ecx, edx, 1
    mov rax,r15
.r: add rsp,8
    ret

%ifdef SASS_SM120
; ---- exact_elem.inc's quantizer and gates: a block of 32 values a lane, for a chunk of 16 rows or more on the
; cards of x_newb
; xe_on(rbx = OPA) -> ZF clear: the experts' gate takes them (rows of 32 k values, 64 at least: p_xmg, p_ml_glu).  Keeps the registers
xe_on:
%ifdef XE_OFF                           ; (to compare them on a card)
    cmp eax,eax
    ret
%endif
    cmp dword [rbx+OPA_ROWS],16
    jb .no
    test dword [rbx+OPA_M],31
    jnz .no
    cmp dword [rbx+OPA_M],64
    jae x_newb
.no:
    cmp eax,eax
    ret
; xe_grid(rdi = the bank, eax = rows, ecx = a row's blocks) -> eax CTAs
xe_grid:
    push rdx
    imul eax,ecx
    mov [rdi+0x1a0],eax
    push rax
    mov eax,0xffffffff                  ; ceil(2^32 / ecx), ecx >= 2
    xor edx,edx
    div ecx
    inc eax
    mov [rdi+0x1a4],eax
    pop rax
    add eax,127
    shr eax,7
    pop rdx
    ret
; the rows' own: OP_QUANT, OP_GEGLU, OP_SWIGLU
p_xe_quant:
    mov eax,[rdi+OPA_K]
    jmp p_xe
p_xe_glu:
    test dword [rdi+OPA_LDY],3
    jnz p_xe.no
    mov eax,[rdi+OPA_IN2_VA]            ; up's offset, of 4 k floats
    sub eax,[rdi+OPA_IN_VA]
    test eax,15
    jnz p_xe.no
    mov eax,[rdi+OPA_M]
p_xe:
%ifndef XE_OFF
    cmp dword [rdi+OPA_ROWS],16
    jb .no
    test eax,31
    jnz .no
    cmp eax,64
    jb .no
    mov eax,1
    ret
%endif
.no:
    xor eax,eax
    ret
P_NEWB p_xe_quant
P_NEWB p_xe_glu
a_xe_quant:
    call a_x_quant
    mov ecx,[rsi+OPA_K]
xe_row:
    shr ecx,5
    mov eax,[rsi+OPA_ROWS]
    call xe_grid
    mov r8d,eax
    mov rcx,rdi
    sub rcx,256                         ; (the launch: its descriptor, then its bank)
    GRID r8d,1,1
    ret
a_xe_glu:
    call a_x_swiglu
    mov ecx,[rsi+OPA_M]
    jmp xe_row

; the router's logits by gemma_route.inc's tiles of 16 experts by 32 tokens, and Qwen3.5's F32 ssm_alpha and ssm_beta, which
; are such dots too
p_xmr_c:
    cmp dword [rdi+OPA_ROWS],16
    jb .no
    test dword [rdi+OPA_M],15
    jz p_xmr
.no:
    xor eax,eax
    ret
P_NEWB p_xmr_c
p_xmr_1:                                ; k_x_rdots_1: a few tokens
    cmp dword [rdi+OPA_ROWS],8
    ja .no
    cmp dword [rdi+OPA_K],3072
    jbe p_xmr
.no:
    xor eax,eax
    ret
P_NEWW p_xmr_1
; k_x_gate_add1, k_x_gate_fma1 (gate120.inc): rows of 2,048 values
p_x35_ga1:
    cmp dword [rdi+OPA_K],2048
    je p_x35_ga
    xor eax,eax
    ret
P_NEWW p_x35_ga1
p_x4_ga1:
    cmp dword [rdi+OPA_K],2048
    je p_x4_ga
    xor eax,eax
    ret
P_NEWW p_x4_ga1
p_x35_dotc:
    cmp dword [rdi+OPA_ROWS],16
    jb .no
    test dword [rdi+OPA_M],15
    jnz .no
    mov eax,[rdi+OPA_LDY]               ; (a token's results side by side, the rows too)
    test eax,eax
    jz .w
    cmp eax,[rdi+OPA_M]
    jne .no
.w: mov eax,[rdi+OPA_K]
    shl eax,2
    cmp eax,[rdi+OPA_WSTRIDE]
    je p_x35_dot
.no:
    xor eax,eax
    ret
P_NEWB p_x35_dotc
a_x35_dotc:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x17c],eax
    mov [rdi+0x184],eax
    mov r8d,[rsi+OPA_ROWS]
    mov [rdi+0x180],r8d
    add r8d,31
    shr r8d,5
    mov eax,[rsi+OPA_M]
    mov [rdi+0x178],eax
    shr eax,4
    GRID eax,r8w,1
    ret
%endif

; x_mg_sum(rbx = OPA) (clobbers r15): OUT (+)= the routes' sum in ascending
; expert id
x_mg_sum:
    sub rsp,8
    QNEW k_x_moe_sum, 56, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    call x_mg_sum_c0
.r: add rsp,8
    ret
; x_mg_sum_c0(rbx = OPA, r15 = the launch, rdi = its bank)
x_mg_sum_c0:
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x178],eax
    mov [rdi+0x184],eax
    mov [rdi+0x188],eax
    mov eax,[rbx+MOA_USED]
    mov [rdi+0x17c],eax
    mov eax,[rbx+OPA_ADD]
    and eax,1
    mov [rdi+0x180],eax
    mov ecx,[rbx+OPA_K]
    add ecx,255
    shr ecx,8
    mov edx,[rbx+OPA_ROWS]
    QG r15, ecx, edx, 1
    ret

%ifdef SASS_SM120
; p_xmg6, _few, _grp: the same for Q6_K down matrices alone (fast mode, moe120_rows.inc), on a card that
; has run such a file (x_new), or under test
%macro P_XMG6 1
    cmp dword [rdi+OPA_WT2],WT_Q6_K
    jne x_untested.no
    call x_new
    jnz %1
    jmp x_untested
%endmacro
x_untested:                             ; no card has run it: the reason, and no
    lea rax,[rel s_untested]
    mov [rel ops_why],rax
.no:
    xor eax,eax
    ret
p_xmg6:     P_XMG6 p_xmg
p_xmg6_few: P_XMG6 p_xmg_few
p_xmg6_grp: P_XMG6 p_xmg_grp
%endif

; ---- moe_glu of a chunk: the lists by expert, then an expert's rows once for
; its tokens (k_x_gm_*): gate and up into A4 (x4_gu: other types than Q4_K), h, the down rows (Q5_K and
; Q6_K ones as Q8_0 rows, XM_CV's worth of experts at a time: from as many routes on
; as there are experts, whose rows are all made), the sum
p_xmg_grp:
    call p_xmg
    test eax,eax
    jz .r
    xor eax,eax
    mov ecx,[rel x_list_rows]
    cmp [rdi+OPA_ROWS],ecx
    jb .r
    mov ecx,[rdi+OPA_M]
    or ecx,[rdi+OPA_K]
    test ecx,63
    jnz .r
    mov ecx,[rdi+MOA_NEXP]
    test ecx,ecx
    jz .r
    cmp ecx,MOE_MAX_E
    ja .r
    cmp dword [rdi+OPA_WT2],WT_Q4_K
    je .y
    mov eax,[rdi+OPA_ROWS]
    imul eax,[rdi+MOA_USED]
    cmp eax,ecx
    jb .no
    push rdx
    mov eax,[rdi+OPA_M]                 ; an expert's Q8_0 rows fit
    call x_q8_stride
    mov edx,[rdi+OPA_K]
    imul rax,rdx
    pop rdx
    cmp rax,XM_CV
    ja .no
.y: mov eax,1
    ret
.no:
    xor eax,eax
.r: ret

; x_mg_lists(rbx = OPA, rdi = k_x_bucket's bank, rcx = its QMD)
x_mg_lists:
    mov dword [rel xm_tiled+4],0
    mov rax,[rel xm_cnt]
    mov [rdi+0x160],rax
    mov rax,[rel xm_list]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov eax,[rbx+OPA_ROWS]
    mov [rdi+0x178],eax
    mov eax,[rbx+MOA_USED]
    mov [rdi+0x17c],eax
    mov eax,[rbx+MOA_NEXP]
    mov [rdi+0x180],eax
    mov r8d,[rel ops_ctx+OC_MAX_CHUNK]
    mov [rdi+0x184],r8d
    add eax,3
    shr eax,2
    QG rcx, eax, 1, 1
    ret

x_mg_grp:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,40
    mov rbx,rsi
    mov r12,rdx
    ; 1. the lists
    call x_mg_lists
%ifdef SASS_SM120
    mov eax,[rbx+OPA_ROWS]
    imul eax,[rbx+MOA_USED]
    XLDB
    mov [rsp],eax                       ; h's ldb
    mov ebp,eax
    test dword [rel ops_mode],MX_MODES
    jz .two
    call x_fx_glu                       ; fast mode's: gate, up and h in one
    jnz .two
    test rax,rax
    jz .r
    jmp .h
.two:
%endif
    ; 2. gate, up: A4[n][0 .. M), [M .. 2M)
    mov rax,[rbx+OPA_W]
    xor ecx,ecx
    call .gu
    test rax,rax
    jz .r
    mov rax,[rbx+OPA_W1]
    mov ecx,[rbx+OPA_M]
    call .gu
    test rax,rax
    jz .r
    ; 3. h
    mov eax,[rbx+OPA_ROWS]
    imul eax,[rbx+MOA_USED]
    XLDB
    mov [rsp],eax                       ; h's ldb
    call x_mg_glu
    test rax,rax
    jz .r
.h: ; 4. down: A4[n][0 .. K)
    mov edi,[rbx+OPA_WT2]
    mov esi,[rbx+OPA_M]
    call x_row_bytes
    mov [rsp+4],eax                     ; the file's row bytes
    mov [rsp+8],eax                     ; the rows' the GEMM reads
    mov eax,[rbx+MOA_NEXP]
    mov [rsp+12],eax                    ; experts a pass
    mov dword [rsp+16],0                ; the pass's first
    mov qword [rsp+24],0                ; the rows kept (x_rkept)
    mov dword [rsp+32],0                ; 1: Q5_K blocks for k_x_gl_q5a
    cmp dword [rbx+OPA_WT2],WT_Q4_K
    je .pass
    mov eax,[rbx+OPA_M]
    call x_q8_stride
    mov [rsp+8],eax
    mov rax,[rbx+OPA_W2]                ; (Q8_0: every expert in one)
    mov [rsp+24],rax
    cmp dword [rbx+OPA_WT2],WT_Q8_0
    je .pass
    mov qword [rsp+24],0
%ifdef OPS_KEEP
    mov rax,[rbx+OPA_W2]
    call x_rkept
    mov [rsp+24],rax
    test rax,rax
    jnz .pass                           ; (every expert in one)
%endif
    mov eax,[rsp+8]
%ifdef SASS_SM120
%ifndef XQ5_OFF                         ; (to compare it on a card)
    cmp dword [rbx+OPA_WT2],WT_Q5_K     ; Q5_K blocks as they are, every expert in one too
    jne .made
    call x_gl_on
    jz .made
    mov dword [rsp+32],1
    mov eax,[rsp+4]
    mov [rsp+8],eax
    jmp .pass
.made:
    mov eax,[rsp+8]
%endif
%endif
    mov ecx,[rbx+OPA_K]
    imul rcx,rax
    mov eax,XM_PASS
    xor edx,edx
    div rcx
    cmp eax,[rsp+12]
    jae .pass
    mov [rsp+12],eax
.pass:
    mov eax,[rbx+MOA_NEXP]
    sub eax,[rsp+16]
    jbe .sum
    cmp eax,[rsp+12]
    jbe .n
    mov eax,[rsp+12]
.n: mov [rsp+20],eax                    ; the pass's experts
    cmp dword [rbx+OPA_WT2],WT_Q4_K
    je .q4
    cmp qword [rsp+24],0
    jne .kept
%ifdef SASS_SM120
    cmp dword [rsp+32],0
    jne .q5
%endif
    cmp dword [rbx+OPA_WT2],WT_Q5_K
    je .cv5
    QNEW k_x_cvf_q6kg, 136, 0x400, 128, 0, 0
    jmp .cvq
.cv5:
    QNEW k_x_cvf_q5kg, 136, 0x400, 128, 0, 0
.cvq:
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov r9d,[rsp+20]
    imul r9d,[rbx+OPA_K]                ; rows
    mov r11d,[rsp+4]
    mov eax,[rsp+16]
    imul eax,[rbx+OPA_K]
    imul rax,r11
    add rax,[rbx+OPA_W2]
    mov r10,rax
    mov eax,[rbx+OPA_M]
    call x_cvq
    call .words
    jz .r
    call x_gm_q80l
    test rax,rax
    jz .r
    mov r15,rax
    mov rax,[rel xm_cv]
    jmp .dn
.kept:
    call .words
    jz .r
    call x_gm_q80l
    test rax,rax
    jz .r
    mov r15,rax
    mov rax,[rsp+24]
    jmp .dn
%ifdef SASS_SM120
.q5:
    call .words
    jz .r
    mov edi,2
    call x_gl_new
    test rax,rax
    jz .r
    mov r15,rax
    mov rax,[rbx+OPA_W2]
    jmp .dn
%endif
.q4:
    call .words
    jz .r
    call x_gm_q4kgl
    test rax,rax
    jz .r
    mov r15,rax
    mov rax,[rbx+OPA_W2]
.dn:
    lea rdi,[r15+256]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rax
    mov rax,[rel xm_q8]
    mov [rdi+0x170],rax
    mov rax,[rel xm_xs]
    mov [rdi+0x178],rax
    mov rax,[rel xm_xsum]
    mov [rdi+0x180],rax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x188],eax                 ; rows: K
    mov [rdi+0x198],eax                 ; Y rows K apart
    mov ecx,[rsp+8]
    mov [rdi+0x190],ecx
    imul eax,ecx
    mov [rdi+0x1c0],eax                 ; an expert's K rows
    mov eax,[rbx+OPA_M]
    mov [rdi+0x18c],eax                 ; of M
    mov eax,[rsp]
    mov [rdi+0x1a0],eax
    mov dword [rdi+0x1bc],0             ; the input row is the slot's
    mov edx,[rbx+OPA_K]                 ; the pass's lists
    mov r13d,[rsp+16]
    mov ebp,[rsp+20]
    call x_gm_lists
    mov eax,[rsp+20]
    add [rsp+16],eax
    jmp .pass
    ; 5. the sum
.sum:
    call x_mg_sum
.r: add rsp,40
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
; .words -> ZF: no room: the words of the pass's tiles
.words:
    mov r13d,[rsp+8+16]
    mov ebp,[rsp+8+20]
    sub rsp,8
    call x_gm_words
    add rsp,8
    test rax,rax
    ret
; .gu(rax = the matrix, ecx = its place in a slot of A4) -> rax the launch or 0
.gu:
%ifdef SASS_SM120
    cmp dword [rbx+OPA_WT],WT_Q5_K
    jne .nfx
    call fx_many
    jz .nfx
    mov esi,[rbx+OPA_M]                 ; (moe_fast.inc's on the file's blocks)
    lea r13d,[rsi*2]
    jmp x_ml_glu.gu
.nfx:
%endif
    cmp dword [rbx+OPA_WT],WT_Q4_K
    jne x4_gu_grp                       ; (exact_q4_args.inc)
    push rax
    push rcx
    sub rsp,8
    xor r13d,r13d                       ; every expert
    mov ebp,[rbx+MOA_NEXP]
    call x_gm_words
    test rax,rax
    jz .nw
    call x_gm_q4kgl
.nw:
    add rsp,8
    pop rcx
    pop rdx
    test rax,rax
    jz .gr
    lea rdi,[rax+256]
    mov [rdi+0x168],rdx
    shl rcx,2
    add rcx,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rcx
    mov rdx,[r12+OC_Q8E]
    mov [rdi+0x170],rdx
    mov rdx,[r12+OC_Q8E_XS]
    mov [rdi+0x178],rdx
    mov rdx,[r12+OC_Q8E_XSUM]
    mov [rdi+0x180],rdx
    mov ecx,[rbx+OPA_M]
    mov [rdi+0x188],ecx
    lea edx,[rcx*2]
    mov [rdi+0x198],edx                 ; slots 2M apart
    mov r15,rax
    mov edi,WT_Q4_K
    mov esi,[rbx+OPA_K]
    mov [r15+256+0x18c],esi
    call moe_row_bytes
    lea rdi,[r15+256]
    mov [rdi+0x190],eax
    imul eax,[rbx+OPA_M]
    mov [rdi+0x1c0],eax                 ; an expert's M rows
    mov eax,[rbx+OPA_ROWS]
    XLDB
    mov [rdi+0x1a0],eax
    mov dword [rdi+0x1bc],1             ; the input row is the token's
    mov edx,[rbx+OPA_M]
    call x_gm_lists
    mov rax,r15
.gr:
    ret

section .bss
xm_q8:          resq 1
%ifdef OPS_KEEP
x_kepts:        resq 2 * KEEP_MAX       ; a matrix's VA, its rows'
x_nkept:        resd 2
%endif
xm_gr:          resq 1                  ; x_mgr's
xm_xs:          resq 1
xm_xsum:        resq 1
xm_cnt:         resq 1
xm_tile:        resq 1                  ; the lists' GEMM: tokens a tile, rows a tile
xm_rtile:       resq 1
xm_placed:      resq 1                  ; .. 1, 4: its CTAs are k_x_nm_tiles' places
xm_places:      resq 1
xm_list:        resq 1
xm_tiles:       resq 1                  ; their tiles' words, how many, and the experts they're of
xm_ntiles:      resq 1
xm_tiled:       resd 2
xm_logits:      resq 1
xm_cv:          resq 1
%ifdef XM_XT
xm_xt:          resq 1
xm_xtl:         resq 2                  ; k_x_xst's launches of the GEMM that x_gl_new gave
%endif
section .text
