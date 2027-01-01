; ============================================================================
; kernels/sm86/moe_lists_args.inc - OP_MOE_GLU by lists of tokens, for every
; family whose experts are not Qwen's Q4_K ones: a launch makes each expert's list
; of tokens (k_x_bucket), then an expert's rows are read once for all of its
; tokens. The family's choices are fields of
; the call (runtime/ops/ops.inc):
;   weights    a matrix's type picks its GEMM (.kind: MXFP4, NVFP4, Q4_0, Q8_0, Q4_K in the
;              file's blocks); gate and up alike
;   gate, up   W0 and W1; or W0 alone, each expert's M gate rows then its M up rows
;              (MOF_FUSED); or W0 alone, up without a gate
;   activation MOA_ACT (.act): each kernel takes k_x_go_act's bank and grid
;   the sum    ascending expert id by fma, with biases or not; or rank order, with a
;              scale an expert or not (gemma_moe.inc)
; A few tokens take a GEMV for each of their routes instead (x_ml_few)
; Steps and arithmetic: docs/EXACT.md; the kernels: exact_gemmt.inc,
; exact_gemvr.inc, exact_gptoss.inc, exact_nmoe.inc, exact_moe.inc
; ============================================================================

; ml_stride(eax = K, r8d = weight type) -> eax: a device row's bytes (pack_layouts)
ml_stride:
    cmp r8d,WT_Q4_0
    je .q40
    cmp r8d,WT_Q5_K
    jne .k4
    shr eax,8
    imul eax,eax,176
    ret
.k4:
    cmp r8d,WT_IQ4_XS
    je .iq4
    cmp r8d,WT_Q4_K
    jne .mx
    shr eax,8
    imul eax,eax,144
    ret
.iq4:
    shr eax,8
    imul eax,eax,136
    ret
.mx:
    cmp r8d,WT_NVFP4
    je .nv
    cmp r8d,WT_Q5_1
    je .q51
    cmp r8d,WT_MXFP4
    jne x_q8_stride
    push rcx
    mov ecx,eax
    shr eax,1
    shr ecx,5
    lea eax,[rax+rcx+15]
    and eax,-16
    pop rcx
    ret
.nv:                                    ; nibbles, K / 16 scale bytes (K of 64)
    shr eax,6
    imul eax,eax,36
    add eax,15
    and eax,-16
    ret
.q51:                                   ; 48 bytes for 64 (gemma_tile.inc)
    shr eax,6
    imul eax,eax,48
    ret
.q40:                                   ; nibbles, K / 32 fp16
    push rcx
    mov ecx,eax
    shr eax,1
    shr ecx,4
    lea eax,[rax+rcx+15]
    and eax,-16
    pop rcx
    ret

; ml_slot(rdi = OPA) -> eax: floats of a slot of A4 (gate | up, or up)
ml_slot:
    mov eax,[rdi+OPA_M]
    cmp qword [rdi+OPA_W1],0
    jne .two
    test dword [rdi+MOA_FLAGS],MOF_FUSED
    jz .r
.two:
    add eax,eax
.r: ret

%ifndef SASS_SM120
; ml_tiles() -> ZF clear: fast mode's tiles for a prompt's experts (gemma_tile.inc): under test, or
; Gemma's file on a GPU that has run them. Keeps the registers
ml_tiles:
    test dword [rel ops_mode],PM_FTEST
    jnz .r
    test dword [rel ops_mode],PM_GMF
    jz .r
    push rax
    push rcx
    lea rcx,[rel ml_tiles_ran]
.l: mov eax,[rcx]
    add rcx,4
    test eax,eax
    jz .d
    cmp eax,[rel g_card]
    jne .l
    test eax,eax                        ; (not 0)
.d: pop rcx
    pop rax
.r: ret
section .data
align 4
ml_tiles_ran:   dd 58, 80, 142, 0       ; SMs: L4 58, A10G 80, L40S 142
section .text
%endif

; tile_gap(esi = rows, r9d = values in one) -> CF set: they may not come in tiles of 128 rows.  In the last tile the half that a matrix
; hasn't got asks for its 99th group of 64 values (gemma_tile.inc) or 128 (exact_gemmw.inc) from the lane's own on, to load
; nothing: rows with so many groups have one there.  Keeps the registers
TILE_NONE           equ 99
tile_gap:
    test esi,127                        ; (CF clear)
    jz .r
    cmp r9d,TILE_NONE * 64 + 1
    cmc
.r: ret

p_ml_glu:
    call ml_slot
    mov ecx,[rdi+OPA_M]
    cmp dword [rdi+MOA_ACT],MOA_ACT_RELU2
    je .relu2
    cmp dword [rdi+MOA_SUM],1
    ja .no
    je .sum
    cmp qword [rdi+MOA_DS],0            ; (rank order's alone takes scales)
    jne .no
    jmp .sum_ok
.sum:
    cmp qword [rdi+MOA_BD],0            ; and no biases
    jne .no
.sum_ok:
    cmp dword [rdi+MOA_ACT],MOA_ACT_SITU ; gate and up in one, without biases
    je .situ
    cmp qword [rdi+MOA_GS],0
    jne .no
    cmp dword [rdi+MOA_ACT],MOA_ACT_GELU
    ja .no
    cmp eax,ecx                         ; each takes a gate, and gpt-oss's its biases
    je .no
    cmp dword [rdi+MOA_ACT],MOA_ACT_OAI
    jne .types
    cmp qword [rdi+MOA_BG],0
    je .no
    cmp qword [rdi+MOA_BU],0
    je .no
    jmp .types
.situ:
    test dword [rdi+MOA_FLAGS],MOF_FUSED
    jz .no
    cmp qword [rdi+OPA_W1],0
    jne .no
    cmp qword [rdi+MOA_BD],0
    je .types
    jmp .no
.relu2:                                 ; up alone, without a bias on it
    cmp eax,ecx
    jne .no
    cmp qword [rdi+MOA_BU],0
    jne .no
    test dword [rdi+MOA_SUM],~2         ; ascending ids alone, no scales; 2: OUT, the shared
    jnz .no                             ; expert's rows, goes through the activation too, and the sum
    cmp dword [rdi+MOA_SUM],0           ; comes later (OP_ADDTO)
    je .own
    cmp dword [rdi+OPA_ROWS],XM_GEMM_ROWS
    jae .no
    mov edx,[rdi+OPA_LDY]
    test edx,edx
    jz .no
    test edx,31
    jnz .no
    cmp qword [rdi+OPA_W1],0
    jne .no
.own:
    cmp qword [rdi+MOA_DS],0
    jne .no
.types:
    mov eax,[rdi+OPA_WT2]
    cmp eax,WT_Q5_1                     ; (only when prog.asm made such rows)
    je .w0
    call .type
    jne .no
.w0:
    mov eax,[rdi+OPA_WT]
    call .type
    je .t
    cmp eax,WT_Q4_K                     ; (its rows: K / 256 blocks)
    jne .no
    test dword [rdi+OPA_K],255
    jnz .no
.t:
    cmp eax,WT_Q8_0                     ; (Gemma's: no card has run it on such rows)
    jne .w1
    cmp dword [rel g_arch_buf+4],'a4'
    jne .w1
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jz .no
.w1:
    cmp qword [rdi+OPA_W1],0
    je .shape
    cmp [rdi+OPA_WT1],eax
    jne .no
.shape:
    mov edx,[rdi+OPA_K]
    cmp ecx,128
    jb .no
    cmp edx,128
    jb .no
    or edx,ecx
    test edx,63
    jnz .no
    mov edx,[rdi+MOA_USED]
    test edx,edx
    jz .no
    cmp edx,MOE_MAX_K
    ja .no
    mov eax,[rdi+MOA_NEXP]
    test eax,eax
    jz .no
    cmp eax,MOE_MAX_E
    ja .no
    cmp dword [rdi+OPA_A3+4],NO_ACT     ; A4
    je .no
    cmp qword [rel xm_q8],0
    je .no
    imul edx,[rdi+OPA_ROWS]             ; h's rows fit the scratch: codes, scales
    add edx,31
    and edx,-32
    imul rdx,rcx
    xor eax,eax
    cmp rdx,XM_CODES
    setbe al
    ret
.type:                                  ; ZF: a type of 32 k values
    cmp eax,WT_MXFP4
    je .tr
    cmp eax,WT_Q4_0
    je .tr
    cmp eax,WT_NVFP4
    je .tr
    cmp eax,WT_Q8_0
.tr: ret
.no:
    xor eax,eax
    ret

x_ml_glu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    xor r14d,r14d
    call x_mg_lists
    call .slot
%ifdef SASS_SM120
    cmp dword [rbx+OPA_WT],WT_Q4_0      ; (moe_fast.inc's have tiles of their own: x_tiles)
    jne .wt
    call fx_many
    jnz .up
.wt:
%endif
    cmp dword [rbx+OPA_WT],WT_Q4_0
    je .tiles
    cmp dword [rbx+OPA_WT2],WT_Q4_0
    je .tiles
    cmp dword [rbx+OPA_WT],WT_NVFP4
    je .tilesx
    cmp dword [rbx+OPA_WT2],WT_NVFP4
    jne .up
.tilesx:                                ; (fast mode's: x_tiles)
    test dword [rel ops_mode],PM_FTEST
    jnz .up
.tiles:                                 ; the GEMMs' tiles, for k_x_gd_q40 and k_x_gl_nv
    QNEW k_x_nm_tiles, 80, 0x400, 32, 0, 0
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    call ml_places
    mov [rdi+0x184],eax
    mov [rdi+0x188],ecx
    mov rax,[rel xm_cnt]
    mov [rdi+0x160],rax
    mov rax,[rel xm_places]
    mov [rdi+0x168],rax
    mov eax,[rbx+MOA_NEXP]
    mov [rdi+0x180],eax
    QG r15, 1, 1, 1
.up:
%ifdef SASS_SM120
    call x_fx_glu                       ; fast mode's own for gpt-oss: gate, up and the activation in one
    jnz .upx
    test rax,rax
    jz .r
    jmp .down
.upx:
%endif
    ; gate and up: A4[n][0 .. M), [M .. 2M); one launch of 2M rows when fused
    mov rax,[rbx+OPA_W]
    xor ecx,ecx
    mov esi,[rbx+OPA_M]
    cmp qword [rbx+OPA_W1],0
    jne .g
    mov esi,r13d
.g: call .gu
    test rax,rax
    jz .r
    mov rax,[rbx+OPA_W1]
    test rax,rax
    jz .act
    mov ecx,[rbx+OPA_M]
    mov esi,ecx
    call .gu
    test rax,rax
    jz .r
    ; h: the activation's kernel, every one with the same bank and grid
.act:
    cmp dword [rbx+MOA_ACT],MOA_ACT_OAI
    je .oai
    cmp dword [rbx+MOA_ACT],MOA_ACT_SITU
    je .situ
    cmp dword [rbx+MOA_ACT],MOA_ACT_GELU
    je .gelu
    ja .relu2
    mov eax,ebp
    call x_mg_glu                       ; silu(gate) up (its own bank: k_x_swiglu)
    jmp .acted
.gelu:
    mov eax,ebp
    call x_mg_gelu                      ; (k_x_swiglu's bank too)
.acted:
    test rax,rax
    jz .r
    jmp .down
.relu2:
    cmp dword [rbx+MOA_SUM],0
    jne .both
    QNEW k_x_nm_act, 64, 0x400, 256, 0, 0
    jmp .bank
.both:
    QNEW k_x_nm_act2, 64, 0x400, 256, 0, 0
    jmp .bank
.situ:
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .situx
    QNEW k_g_ink_act, 64, 0x400, 256, 0, 0
    jmp .bank
.situx:
    QNEW k_x_ink_act, 64, 0x400, 256, 0, 0
    jmp .bank
.oai:
    QNEW k_x_go_act, 64, 0x400, 256, 0, 0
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
    mov [rdi+0x194],ebp
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x198],rax
    mov rax,[rbx+MOA_BG]
    mov [rdi+0x1a0],rax
    mov rax,[rbx+MOA_BU]
    mov [rdi+0x1a8],rax
    mov edx,[rbx+MOA_USED]
    mov [rdi+0x1b0],edx
    cmp dword [rbx+MOA_ACT],MOA_ACT_SITU
    jne .actg
    mov rax,[rbx+MOA_GS]
    mov [rdi+0x1a0],rax
    mov eax,__float32__(1.0)
    movd xmm0,eax
    movaps xmm1,xmm0
    mov eax,[rbx+MOA_BETA]
    mov [rdi+0x1a8],eax
    divss xmm0,[rbx+MOA_BETA]
    movd [rdi+0x1ac],xmm0
    mov eax,[rbx+MOA_BETA2]
    mov [rdi+0x1b8],eax
    divss xmm1,[rbx+MOA_BETA2]
    movd [rdi+0x1bc],xmm1
.actg:
    mov ecx,[rbx+OPA_M]
    add ecx,255
    shr ecx,8
    cmp dword [rbx+MOA_ACT],MOA_ACT_RELU2
    jne .ag
    mov dword [rdi+0x1b8],0
    mov dword [rdi+0x1b4],8             ; k_x_nm_act: a few tokens' in 256 values a CTA
    cmp dword [rbx+MOA_SUM],0
    jne .second
    test r14d,r14d
    jnz .ag
    mov dword [rdi+0x1b4],64            ; .. a chunk's in 2048
    add ecx,7
    shr ecx,3
    jmp .ag
.second:                                ; the shared expert's row beside them, into FMT_Q8E
    mov [rdi+0x1bc],ecx
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x1c0],rax
    mov rax,[r12+OC_Q8E]
    mov [rdi+0x1c8],rax
    mov rax,[r12+OC_Q8E_XS]
    mov [rdi+0x1d0],rax
    mov rax,[r12+OC_Q8E_XSUM]
    mov [rdi+0x1d8],rax
    mov eax,[rbx+OPA_ROWS]
    XLDB
    mov [rdi+0x1e4],eax
    mov eax,[rbx+OPA_LDY]
    mov [rdi+0x1e0],eax
    add eax,255
    shr eax,8
    lea eax,[rax+rcx-1]
    push rdx
    xor edx,edx
    div ecx
    pop rdx
    add edx,eax
.ag:
    mov r8d,[rbx+OPA_ROWS]
    QG r15, ecx, edx, r8d
.down:                                  ; A4[n][0 .. K)
    test r14d,r14d
    jnz .down1
    mov rax,[rbx+OPA_W2]
    xor ecx,ecx
    mov esi,[rbx+OPA_K]                 ; rows
    mov r9d,[rbx+OPA_M]                 ; of
    mov r8d,[rbx+OPA_WT2]
    call .gm
    test rax,rax
    jz .r
    mov rax,[rel xm_q8]
    mov [rdi+0x170],rax
    mov rax,[rel xm_xs]
    mov [rdi+0x178],rax
    mov rax,[rel xm_xsum]
    mov [rdi+0x180],rax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x198],eax                 ; slots K apart
    mov [rdi+0x1a0],ebp
    mov dword [rdi+0x1bc],0             ; the input row is the slot's
%ifdef XM_XT
    call x_gl_done
%endif
    ; the sum: in ascending expert id, or by rank
.sum:
    mov rax,r15
    cmp dword [rbx+MOA_SUM],2           ; (OP_ADDTO's: a_addsum)
    je .r
    cmp dword [rbx+MOA_SUM],0
    jne .rank
    cmp qword [rbx+MOA_BD],0
    jne .bias
    call x_mg_sum
    jmp .r
.bias:
%ifdef SASS_SM120
    call x_fx_sum
    jz .r
%endif
    QNEW k_x_moe_sumb, 80, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rcx,[rbx+MOA_BD]
    mov [rdi+0x190],rcx
    call x_mg_sum_c0
    jmp .r
.rank:
    QNEW k_x_moe_sum_r, 64, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rcx,[rbx+MOA_DS]
    mov [rdi+0x198],rcx
    call x_mg_sum_c0
.r: add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
; .slot: r13d = a slot's floats, ebp = h's ldb
.slot:
    mov rdi,rbx
    call ml_slot
    mov r13d,eax
    mov ebp,[rbx+OPA_ROWS]
    imul ebp,[rbx+MOA_USED]
    add ebp,31
    and ebp,-32
    ret
; a few tokens' down rows: h's rows, a slot each
.down1:
    call .gv
    test rax,rax
    jz .r
    mov rax,[rbx+OPA_W2]
    mov [rdi+0x168],rax
    mov rax,[rel xm_q8]
    mov [rdi+0x170],rax
    mov rax,[rel xm_xs]
    mov [rdi+0x178],rax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x188],eax                 ; rows
    mov [rdi+0x19c],eax                 ; slots K apart
    mov eax,[rbx+OPA_M]
    mov [rdi+0x18c],eax                 ; of M
    mov r8d,[rbx+OPA_WT2]
    call ml_stride
    mov [rdi+0x190],eax
    imul eax,[rbx+OPA_K]
    mov [rdi+0x1ac],eax                 ; an expert's bytes
    mov [rdi+0x198],ebp
    mov dword [rdi+0x1b0],1             ; the input row is the slot's
    mov qword [rdi+0x1b8],0
    mov ecx,[rbx+OPA_K]
    call .gvgrid
    jmp .sum
; .gv -> rax a launch of W2's GEMV or 0 (r15 too), rdi its bank
.gv:
    sub rsp,8
    cmp dword [rbx+OPA_WT2],WT_NVFP4
    je .gvnv
%ifndef SASS_SM120
    cmp dword [rbx+OPA_WT2],WT_Q5_1
    jne .gv8
    QNEW k_gm_gr_q51, 96, 0x400, 128, 0, 0
    test rax,rax
    jz .gvt
    mov rcx,[rel xm_xsum]
    mov [rax+256+0x180],rcx
    jmp .gvt
.gv8:
%endif
    cmp dword [rbx+OPA_WT2],WT_MXFP4
    je .gvmx
    cmp dword [rbx+OPA_WT2],WT_Q4_0
    je .gv4
%ifdef SASS_SM120
    call ml_even
    jz .gvn
    mov eax,[rel xev_warps88]
    mov [rel xm_ev],eax
    QNEW k_x_ge_q80, 88, 0x400, 128, 0, 0
    jmp .gvt
.gvn:
%endif
    call x_new
    jz .gvo
    QNEW XGV_Q80, XGV_REGS, 0x400, 128, 0, 0
    jmp .gvt
.gvo:
    QNEW k_x_gv_q80, 88, 0x400, 128, 0, 0
    jmp .gvt
.gv4:
    QNEW k_x_ge_q40, 88, 0x400, 128, 0, 0
    jmp .gvt
.gvnv:
    QNEW k_x_ge_nv, 88, 0x400, 128, 0, 0
    jmp .gvt
.gvmx:
    call x_many
    test eax,eax
    jz .gvm2
    QNEW k_x_gr_mxs, 104, 0x400, 128, 0, 0
    jmp .gvt
.gvm2:
    QNEW XGV_MX, XGV_REGS, 0x400, 128, 0, 0
.gvt:
    add rsp,8
    mov r15,rax
    lea rdi,[rax+256]
; .gvbank(rdi): what both launches share: Y, the routes
.gvbank:
    push rax
    test r15,r15
    jz .gvr
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rax
    mov dword [rdi+0x194],0
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x1a0],rax
    mov eax,[rbx+MOA_USED]
    mov [rdi+0x1a8],eax
    mov dword [rdi+0x1b4],1
.gvr:
    pop rax
    ret
; .gvgrid(ecx = rows, r15 = the launch): 16 rows a CTA; k_x_ge_q40's and _nv's warps take as many as
; a_xwv_even gives them, over all routes
.gvgrid:
%ifdef SASS_SM120
    mov r9d,[rel xm_ev]
    test r9d,r9d
    jz .gvfix
    mov dword [rel xm_ev],0
    push rdi
    lea rdi,[r15+256]
    mov eax,ecx
    mov r8d,[rbx+MOA_USED]
    imul r8d,[rbx+OPA_ROWS]
    call x_even
    pop rdi
    mov ecx,eax
    jmp .gvg
.gvfix:
%endif
    cmp dword [rbx+OPA_WT2],WT_NVFP4
    je .gvev
    cmp dword [rbx+OPA_WT2],WT_Q4_0
    jne .gv16
.gvev:
    mov r9d,ecx
    mov r10d,ecx
    imul r10d,[rbx+MOA_USED]
    imul r10d,[rbx+OPA_ROWS]
    call xge_rows                       ; -> eax, r10d the CTAs that hold them all
    push rbx
    mov r11d,[rbx+MOA_USED]
    imul r11d,[rbx+OPA_ROWS]
    mov ebx,eax
.gvs:                                   ; each route's rows are rounded up to whole CTAs: when that
    mov [r15+256+0x1bc],ebx             ; makes more than there is room for, a row more a warp
    lea r8d,[rbx*4]
    lea eax,[r9+r8-1]
    xor edx,edx
    div r8d
    mov ecx,eax
    imul eax,r11d
    inc ebx
    cmp eax,r10d
    ja .gvs
    pop rbx
    call xge_ahead
    mov [r15+256+0x1c8],eax
    jmp .gvg
.gv16:
    add ecx,15
    shr ecx,4
.gvg:
    mov edx,[rbx+MOA_USED]
    mov r8d,[rbx+OPA_ROWS]
    QG r15, ecx, edx, r8d
    ret
; .gu(rax = the matrix, ecx = its place in a slot of A4, esi = an expert's rows) ->
; rax the launch or 0: the tokens' FMT_Q8E rows in
.gu:
    mov r9d,[rbx+OPA_K]
    mov r8d,[rbx+OPA_WT]
    call .gm
    test rax,rax
    jz .gr
    mov rcx,[r12+OC_Q8E]
    mov [rdi+0x170],rcx
    mov rcx,[r12+OC_Q8E_XS]
    mov [rdi+0x178],rcx
    mov rcx,[r12+OC_Q8E_XSUM]
    mov [rdi+0x180],rcx
    mov [rdi+0x198],r13d                ; slots apart
    push rax
    mov eax,[rbx+OPA_ROWS]
    XLDB
    mov [rdi+0x1a0],eax
    pop rax
    mov dword [rdi+0x1bc],1             ; the input row is the token's
%ifdef XM_XT
    call x_gl_done
%endif
.gr:
    ret
; .gm(rax = the matrix, ecx = Y's first float in a slot, esi = an expert's rows, r9d
; = their length, r8d = their type) -> rax the launch or 0, rdi its bank: what gate,
; up and down share
.gm:
    push rax
    push rcx
    push rsi
    push r9
    push r8
    mov dword [rel xm_tile],64          ; tokens a tile
    mov dword [rel xm_placed],0
    cmp r8d,WT_Q4_0
    je .q40
    cmp r8d,WT_NVFP4
    je .nv
%ifdef SASS_SM120
    cmp r8d,WT_Q5_K                     ; (p_fx_q35's down matrix: k_fx_q5g alone reads it, and the tiles of 64 rows are for Q8_0)
    je .words
%endif
    call tile_gap
    jc .narrow
    X_TILES
    jnz .words
%ifndef SASS_SM120
%ifdef XM_XT
    cmp r8d,WT_Q4_K                     ; (x_gl_new's: Q4_K blocks and Q8_0 rows)
    je .gl
    cmp r8d,WT_Q8_0
    jne .ngl
.gl:
    call x_gl_on
    jnz .words
.ngl:
%endif
    cmp r8d,WT_MXFP4                    ; (fast mode's tiles, gemma_tile.inc: Q8_0 and Q4_K rows)
    je .t64
    call ml_tiles
    jnz .words
.t64:
%endif
.narrow:                                ; tiles of 64 rows
    cmp r8d,WT_Q4_K
    je .q4
    call x_new
    jz .old
    cmp r8d,WT_MXFP4
    je .mx
    QNEW k_x_gs_q80, 240, 0x12000, 256, 26, 0
    jmp .kind
.mx:
    QNEW k_x_gs_mx, 240, 0x12000, 256, 26, 0
    jmp .kind
.nv:
%ifndef SASS_SM120
    call tile_gap
    jc .nv64
    test dword [rel ops_mode],PM_FTEST  ; (ink_fast.inc's tiles)
    jnz .words
.nv64:
%endif
    mov dword [rel xm_rtile],64
    mov dword [rel xm_placed],4
    QNEW k_x_gl_nv, 254, 0x13000, 256, 26, 0
    jmp .kindr
.q4:
    test dword [rel ops_mode],PM_FTEST
    jnz .q4s
    call x_newe                         ; (else the older one)
    jz .q4o
.q4s:
    QNEW k_x_gs_q4kg, 240, 0x12000, 256, 26, 0
    jmp .kind
.words:                                 ; tiles of 128 rows, a CTA a tile that there is: under test
    mov dword [rel xm_rtile],128
    push r13
    push rbp
    push r8
    xor r13d,r13d
    mov ebp,[rbx+MOA_NEXP]
    call x_tiles
    pop r8
    pop rbp
    pop r13
    test rax,rax
    jz .kindr
%ifndef SASS_SM120
    test dword [rel ops_mode],PM_NEW | PM_EXACT
    jz .fast
%else
    call fx_many
    jnz .fx
.nfx:
%endif
    cmp r8d,WT_Q4_K
    je .q4w
    cmp r8d,WT_MXFP4
    je .mxw
%ifdef XM_XT
%ifdef SASS_SM120
    call x_gl_on
    jz .gw0
%endif
    xor edi,edi
    call x_gl_new                       ; (x_gl_done: when the bank is written)
    jmp .kindr
%endif
%ifdef SASS_SM120
.gw0:
    QNEW k_x_gw_q80, 252, 0x15800, 256, 26, 0
    jmp .kindr
%endif
%ifdef SASS_SM120
.fx:                                    ; moe_fast.inc's: the same tiles and bank
    cmp r8d,WT_MXFP4
    je .fxm
    cmp r8d,WT_Q4_0
    je .fx0
    cmp r8d,WT_Q4_K
    je .fx4
    cmp r8d,WT_Q5_K
    je .fx5
    cmp r8d,WT_Q8_0
    jne .nfx
    cmp dword [rel g_arch_buf+4],'oss'
    jne .fx8
    QNEW k_fx_q80, 244, 0x8000, 128, FX_CFG, 0
    jmp .kindr
.fx8:                                   ; (the others': the rows first in the grid, then the tiles)
    mov dword [rel xm_placed],2
    QNEW k_fx_q80a, 254, 0x8000, 128, FX_CFG, 0
    jmp .kindr
.fx5:
    mov dword [rel xm_placed],2
    QNEW k_fx_q5g, 254, 0x8000, 128, FX_CFG, 0
    jmp .kindr
.fx4:
    mov dword [rel xm_placed],2
    QNEW k_fx_q4g, 254, 0x8000, 128, FX_CFG, 0
    jmp .kindr
.fxm:
    call ah_gpu
    test eax,eax
    jz .fxm0
    mov dword [rel xm_placed],2
    QNEW k_fx_mxa, 254, 0x8000, 128, FX_CFG, 0
    jmp .kindr
.fxm0:
    QNEW k_fx_mx, 244, 0x8000, 128, FX_CFG, 0
    jmp .kindr
.fx0:
    QNEW k_fx_q40, 244, 0x8000, 128, FX_CFG, 0
    jmp .kindr
%endif
.mxw:
    QNEW k_x_gw_mx, 252, 0x15800, 256, 26, 0
    jmp .kindr
.q4w:
%ifdef XM_XT
%ifdef SASS_SM120
    call x_gl_on
    jz .gw1
%endif
    mov edi,1
    call x_gl_new
    jmp .kindr
%endif
%ifdef SASS_SM120
.gw1:
    QNEW k_x_gw_q4kg, 252, 0x15800, 256, 26, 0
    jmp .kindr
%endif
%ifndef SASS_SM120
.fast:
    cmp r8d,WT_NVFP4
    je .nvf
    mov dword [rel xm_placed],2         ; (the rows first in the grid, then the tiles)
    cmp r8d,WT_Q5_1
    je .q51f
    cmp r8d,WT_Q4_K
    je .q4f
    QNEW k_gm_tile_q80, 252, 0xf000, 256, 26, 0
    jmp .kindr
.nvf:
    mov dword [rel xm_placed],3         ; (a grid of (1, the rows, the tiles))
    QNEW k_g_ink_tile8, 252, 0xf000, 256, 26, 0
    jmp .kindr
.q4f:
    QNEW k_gm_tile_q4kg, 252, 0xf000, 256, 26, 0
    jmp .kindr
.q51f:
    QNEW k_gm_tile_q51, 252, 0xf000, 256, 26, 0
    jmp .kindr
%endif
.q4o:
    mov dword [rel xm_tile],32
    QNEW k_x_gm_q4kg, 248, 0x400, 128, 0, 0
    jmp .kind
.q40:
%ifdef SASS_SM120
    call fx_many
    jnz .words
%endif
    mov dword [rel xm_placed],1         ; (a CTA a tile of k_x_nm_tiles')
    QNEW k_x_gd_q40, 254, 0x12000, 256, 26, 0
    jmp .kind
.old:
    mov dword [rel xm_tile],32
    cmp r8d,WT_MXFP4
    je .mxo
    QNEW k_x_gt_q80, 248, 0x400, 128, 0, 0
    jmp .kind
.mxo:
    QNEW k_x_gt_mx, 248, 0x400, 128, 0, 0
.kind:
    mov dword [rel xm_rtile],64
.kindr:
    pop r8
    pop r9
    pop rsi
    pop rcx
    pop rdx
    test rax,rax
    jz .gr
    mov r15,rax
    lea rdi,[rax+256]
    mov [rdi+0x168],rdx
    shl rcx,2
    add rcx,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rcx
    mov [rdi+0x188],esi
    mov [rdi+0x18c],r9d
    mov eax,r9d
    call ml_stride
    mov [rdi+0x190],eax
    imul eax,esi
    mov [rdi+0x1c0],eax                 ; an expert's bytes
    mov dword [rdi+0x194],0
    mov rax,[rel xm_list]
    mov [rdi+0x1a8],rax
    mov rax,[rel xm_cnt]
    mov [rdi+0x1b0],rax
    mov eax,[rel ops_ctx+OC_MAX_CHUNK]
    mov [rdi+0x1b8],eax
    mov eax,[rbx+OPA_ROWS]
    mov ecx,[rel xm_tile]
    lea eax,[rax+rcx-1]
    xor edx,edx
    div ecx
    push rax                            ; tiles
    mov ecx,[rel xm_rtile]
    lea eax,[rsi+rcx-1]
    xor edx,edx
    div ecx
    mov esi,eax                         ; ... of rows
    pop rcx
    mov r8d,[rbx+MOA_NEXP]
    cmp dword [rel xm_placed],3
    je .tl
    cmp dword [rel xm_placed],1
    je .plc
    cmp dword [rel xm_placed],4
    jne .rt
.plc:
    mov rax,[rel xm_places]
    mov [rdi+0x1c8],rax
    cmp dword [rel xm_placed],4         ; (k_x_gl_nv: 64 rows a CTA)
    je .pl
    mov dword [rdi+0x1d0],XGS_ROWS      ; groups of 64 rows a CTA
    add esi,XGS_ROWS-1
    mov eax,esi
    xor edx,edx
    mov ecx,XGS_ROWS
    div ecx
    mov esi,eax
.pl:
    call ml_places
    mov r8d,eax
    cmp dword [rel xm_placed],4
    je .pg
    mov ecx,XGS_ROWS
    call ml_ahead
.pg:
    mov ecx,1
    jmp .grid
.tl:                                    ; (k_g_ink_tile8: the rows' tiles are the fast dimension)
    mov rax,[rel xm_tiles]
    mov [rdi+0x1b0],rax
    mov r8d,[rel xm_ntiles]
    mov ecx,2
    call ml_ahead
    mov ecx,1
    jmp .grid
.rt:
    cmp dword [rel xm_rtile],128
    jne .grid
    mov rax,[rel xm_tiles]
    mov [rdi+0x1b0],rax
    mov ecx,[rel xm_ntiles]
    mov r8d,1
    cmp dword [rel xm_placed],2
    jne .grid
    mov r8d,ecx
    mov ecx,2
    call ml_ahead
    mov ecx,esi
    mov esi,r8d
    mov r8d,1
.grid:
    QG r15, ecx, esi, r8d
    mov rax,r15
    ret

; ml_places(rbx = OPA) -> eax places for the tiles of 64 tokens that the lists can fill, ecx those
; of one list: (B used + 63 E) / 64 at most, and no more than all lists could have
ml_places:
    push rdx
    mov ecx,[rbx+OPA_ROWS]
    mov eax,ecx
    imul eax,[rbx+MOA_USED]
    imul edx,[rbx+MOA_NEXP],63
    add eax,edx
    shr eax,6
    add ecx,63
    shr ecx,6
    mov edx,[rbx+MOA_NEXP]
    imul edx,ecx
    cmp eax,edx
    cmova eax,edx
    pop rdx
    ret

; ml_ahead(rdi = a GEMM's bank, esi = the CTAs that share a tile's rows: its grid's fast dimension, r8d =
; the tiles' places, the slow one, ecx = groups of 64 rows a CTA): moe_ahead.inc's words: the CTA
; whose rows each has come into the L2 cache is as many later as the GPU runs at once. The cards
; that take it: ah_ran. Keeps rdi, rsi, r8
%ifndef FX_WAVE
%define FX_WAVE 4
%endif
%ifndef AH_WAVE
%define AH_WAVE 4                       ; quarters of the SMs
%endif
ml_ahead:
    mov [rdi+0x1e4],ecx
    mov dword [rdi+0x1dc],0
    push r8
    call ah_gpu
    pop r8
    test eax,eax
    jz .r
%ifndef SASS_SM120                      ; (there ah_gpu has said it)
    call ah_ran
    test eax,eax
    jz .r
%endif
    mov eax,[rel ops_ctx+OC_SMS]
    imul eax,eax,AH_WAVE
    shr eax,2
%ifdef SASS_SM120
    cmp dword [rel xm_placed],2         ; (moe_fast.inc's: as many CTAs later as FX_WAVE quarters of the SMs)
    jne .w
    imul eax,eax,FX_WAVE
    shr eax,2
.w: test eax,eax
%endif
    jz .r
    xor edx,edx
    div esi
    mov [rdi+0x1d4],edx
    mov [rdi+0x1d8],eax
    mov [rdi+0x1dc],r8d
    mov [rdi+0x1e0],esi
.r: ret

; ---- a few tokens (one while generating): a GEMV for each (token,
; route) in the lists' place, gate and up in one launch; then as above
p_ml_few:
    call p_ml_glu
    test eax,eax
    jz .r
    xor eax,eax
    mov ecx,[rdi+OPA_WT]                ; (down's kernel: .gv)
    cmp ecx,[rdi+OPA_WT2]
    je .rows
    cmp ecx,WT_Q4_K
    jne .r
    cmp dword [rdi+OPA_WT2],WT_Q5_1
    je .rows
    cmp dword [rdi+OPA_WT2],WT_Q8_0
    jne .r
.rows:
    mov ecx,[rel x_list_rows]
    cmp [rdi+OPA_ROWS],ecx
    setb al
.r: ret

; Qwen's experts whose down matrices are Q8_0 rows made in place (x35_inplace: K and M of 256)
p_xmg8_few:
    call p_ml_few
    jmp p_xmg8.w2
p_xmg8:
    call p_ml_glu
.w2:
    cmp dword [rdi+OPA_WT2],WT_Q8_0
    jne .no
    mov ecx,[rdi+OPA_K]
    or ecx,[rdi+OPA_M]
    test ecx,255
    jz .r
.no:
    xor eax,eax
.r: ret

p_ml_few_w:                             ; ... on a GPU of XGV_MANY SMs, which gives each less of its memory:
    push rdi                            ; three pieces of a row on the way (an L40S: 3 to 4 us of 29 to 53)
    call x_many
    pop rdi
    test eax,eax
    jnz p_ml_few
    ret
x_many:                                 ; -> eax 1: k_x_gr_mxs
    xor eax,eax
    cmp dword [rel ops_ctx+OC_SMS],XGV_MANY
    setae al
    ret

x_ml_few:                               ; (rdi, rcx: the first launch's bank and QMD)
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r14d,1
    mov r15,rcx
    push rdi
    call x_ml_glu.slot
    pop rdi
    call x_ml_glu.gvbank
    mov rax,[rbx+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[r12+OC_Q8E]
    mov [rdi+0x170],rax
    mov rax,[r12+OC_Q8E_XS]
    mov [rdi+0x178],rax
    mov rax,[r12+OC_Q8E_XSUM]           ; (Q4_K's)
    mov [rdi+0x180],rax
    mov [rdi+0x188],r13d                ; gate's rows and up's
    mov [rdi+0x19c],r13d                ; slots apart
    mov eax,[rbx+OPA_K]
    mov [rdi+0x18c],eax
    mov r8d,[rbx+OPA_WT]
    call ml_stride
    mov [rdi+0x190],eax
    mov dword [rdi+0x1b8],0
    mov rcx,[rbx+OPA_W1]
    test rcx,rcx
    jz .one
    mov [rdi+0x1c0],rcx                 ; up's from row M on
    mov ecx,[rbx+OPA_M]
    mov [rdi+0x1b8],ecx
    imul eax,ecx
    jmp .st
.one:
    imul eax,r13d
.st:
    mov [rdi+0x1ac],eax                 ; an expert's bytes
    mov eax,[rbx+OPA_ROWS]
    XLDB
    mov [rdi+0x198],eax
    mov dword [rdi+0x1b0],0             ; the input row is the token's
%ifdef SASS_SM120
    call ml_even
    jz .nev
    cmp dword [rbx+OPA_WT],WT_Q4_K      ; (k_x_ge_q4kg)
    jne .nev
    mov eax,[rel xev_warps96]
    mov [rel xm_ev],eax
.nev:
%endif
    mov ecx,r13d
    call x_ml_glu.gvgrid
    jmp x_ml_glu.act
%ifdef SASS_SM120
; ml_even(rbx = OPA) -> ZF clear: Gemma 4's few tokens' products in even shares of the rows (x_neww)
ml_even:
%ifdef XEV_OFF
    cmp eax,eax
    ret
%endif
    cmp dword [rel g_arch_buf+4],'a4'
    je x_neww
    cmp eax,eax
    ret
section .bss
alignb 4
xm_ev:          resd 1                  ; warps an SM of the launch whose grid comes next, 0: 16 rows a CTA
section .text
%endif
