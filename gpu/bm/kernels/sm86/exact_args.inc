; ============================================================================
; kernels/sm86/exact_args.inc - exact mode's argument writers, predicates and
; Q8_0 prompt rows (pack_derive_alt), the scratch forms of the exact and the
; Qwen3.5 rows (pack_forms_alloc), and the pack hooks' exact-mode answers
; ============================================================================
extern ops_mode, ops_many, t_find, beside_q6
; the QMD version byte the writers that set a launch's block (DW18) keep:
; v03_00's here, a pack on another QMD defines its own first (kernels/sm70:
; v02_02's 0x22)
%ifndef X_QMD_VERSION
%define X_QMD_VERSION 0x30
%endif
global pack_forms_alloc, pack_derive_alt

; pack_forms in exact mode: FMT_Q8E only
x_forms:
    mov eax,FMT_Q8E
    ret

extern fam_alloc, zero_dev, g_max_seq
section .data
align 8
x_kept:         dq 0                    ; k_x_attn_bk's memory, and its bytes for a SM
x_kept_sm:      dd 0
section .text
; pack_forms_alloc(edi = family, rsi = max K) -> rax 0 | -1: the GGUF-block
; IMMA GEMMs' forms (upstream qwen35's sizes) and their stream-K tiles
pack_forms_alloc:
    push rbx
    push r12
    lea rbx,[rel ops_ctx]
    mov r12,rsi
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .q8e
%ifdef X_NO_Q8X
    ; a pack without the GGUF-block IMMA GEMMs (kernels/sm70): no fast forms
    xor eax,eax
    pop r12
    pop rbx
    ret
%else
    mov rdi,r12
    mov eax,[rbx+OC_MAX_CHUNK]
    imul rdi,rax
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8X],rax
    mov rdi,r12
    mov eax,[rbx+OC_MAX_CHUNK]
    shr eax,3
    imul rdi,rax
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8X_SC],rax
    mov rdi,r12                         ; scales and block sums: K / 64 steps x
    mov eax,[rbx+OC_MAX_CHUNK]
    shr eax,2
    imul rdi,rax                       ; 16 bytes per token (upstream's kq_ss)
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8X_SS],rax
    mov edi,KQ_FX_BYTES
%ifndef SASS_SM120
    mov eax,[rel ops_ctx+OC_SMS]        ; (a tile of 128 x 128 for each SM: q_kg)
    shl eax,16
    cmp eax,edi
    cmova edi,eax
%endif
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_KQ_FX],rax
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    jne .fast
    call moe_alloc                      ; a file with experts: their scratch
    test rax,rax
    jnz .oom
.fast:                                  ; (x_lists: experts in Q8_0; on Blackwell in Q6_K, too)
    call x_lists
    test eax,eax
    jnz .q8e
.fok:
    xor eax,eax
    pop r12
    pop rbx
    ret
%endif
.q8e:
    ; FMT_Q8E: int8 [OC_MAX_CHUNK][max K], xs and xsum [max K / 32][OC_MAX_CHUNK]; Gemma's
    ; and Inkling's twice (a branch has the second half: runtime/ops/graph.asm "Lanes")
%ifdef OPS_LANES                        ; (Blackwell's build: Qwen's mixtures too; a DGX Spark's GPU has no branches)
    cmp dword [rel g_card],CARD_SPARK
    je .q8e1
    cmp dword [rel g_arch_buf],'gemm'
    je .q8e2
    cmp dword [rel g_arch_buf+4],'35mo'
    je .q8e2
    cmp dword [rel g_arch_buf+4],'4exp'
    jne .q8e1
.q8e2:
    add r12d,r12d
.q8e1:
%elifdef OPS_DRAFT
    cmp dword [rel g_arch_buf],'gemm'
    je .q8e2
    cmp dword [rel g_arch_buf],'inkl'
    jne .q8e1
.q8e2:
    add r12d,r12d
.q8e1:
%endif
    mov edi,[rbx+OC_MAX_CHUNK]
    imul rdi,r12
    mov [rel x_q8e_n],edi
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8E],rax
    mov edi,[rbx+OC_MAX_CHUNK]
    shr edi,3
    imul rdi,r12
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8E_XS],rax
    mov edi,[rbx+OC_MAX_CHUNK]
    shr edi,3
    imul rdi,r12
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8E_XSUM],rax
%ifndef X_NO_Q35                        ; (exact_moe_args.inc)
    call x_moe_alloc                    ; a file with experts: their h rows
    test rax,rax
    jnz .oom
%endif
%ifndef X_NO_Q35
    mov edi,[rbx+OC_XATT_N]             ; k_x_attn_p's chunks (exact_attnp.inc; prog.asm xatt_fit)
    test edi,edi
    jz .xa
    imul rdi,rdi,XATT_SLOT
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_XATT],rax
.xa:
%endif
    xor eax,eax
    pop r12
    pop rbx
    ret
.oom:
    mov rax,-1
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Exact mode (kernels/sm86/exact_*.inc): argument writers, predicates, the
; Q8_0 prompt rows
; ---------------------------------------------------------------------------
; ldb of FMT_Q8E: the rows rounded up to 32 (eax = rows) -> eax
%macro XLDB 0
    add eax,31
    and eax,-32
%endmacro

a_x_embed:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x168],rax
    mov r8d,[rsi+OPA_ROWS]
    mov rax,[rdx+OC_STATE]              ; a decode step: the state's token
    xor r9d,r9d
    cmp r8d,1
    ja .ids
    cmp dword [rel ops_many],0
    je .w
.ids:
    mov rax,[rdx+OC_IDS]                ; a chunk: its ids
    mov r9d,1
.w: mov [rdi+0x170],rax
    mov [rdi+0x180],r9d
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_K]
    shr eax,8
    GRID eax,r8w,1
    ret

a_x_norm:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+NRA_W]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov [rdi+0x180],eax
    mov [rdi+0x184],eax
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x17c],eax
    mov dword [rdi+0x188],0
    mov eax,[rsi+OPA_ROWS]
    GRID eax,1,1
    ret

a_x_norm_q:
    call a_x_norm
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x190],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x198],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x1a0],rax
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+0x1a8],eax
    ; sixteen warps a row: they quantize the row's 32-blocks in parallel
    mov eax,16
    mov [rdi+0x1ac],eax
    shl eax,5+16
    or eax,X_QMD_VERSION
    mov [rcx+18*4],eax                  ; block = 32 W
    ret

; k_x_norm_f, _qf (exact_gptoss.inc): sixteen warps a row
%ifndef X_NO_KEEP
a_x_norm_f:
    call a_x_norm
    mov dword [rcx+18*4],(512 << 16) | X_QMD_VERSION
    jmp x_norm_1n
%define X_NORM_QF
%elifdef SASS_SM120
%define X_NORM_QF                       ; (a written token's: new120_rows.inc)
%endif
%ifndef X_NO_KEEP
a_x_norm_qf22:
    call a_x_norm_qf
    mov dword [rdi+0x1ac],22
    mov dword [rcx+18*4],(22 << (5+16)) | X_QMD_VERSION     ; block = 32 W
    ret
%endif
%ifdef X_NORM_QF
a_x_norm_qf:
    call a_x_norm_q
x_norm_1n:
    mov eax,1
    cvtsi2ss xmm0,eax
    cvtsi2ss xmm1,dword [rsi+OPA_K]
    divss xmm0,xmm1
    movss [rdi+0x1b0],xmm0              ; fl(1 / n)
    ret
%endif

a_x_quant:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x180],eax
    mov [rdi+0x184],eax
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+0x188],eax
    mov eax,[rsi+OPA_K]
    shr eax,5
    add eax,7
    shr eax,3
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret

; the matrix products' common arguments: out, weights, FMT_Q8E, M, K,
; stride, add
x_mm_common:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x178],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x180],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x188],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x18c],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x190],eax
    mov eax,[rsi+OPA_ADD]
    and eax,1
    mov [rdi+0x194],eax
    ret

a_x_mv:
    call x_mm_common
    mov dword [rdi+0x198],32            ; ldb of one row
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    GRID eax,1,1
    ret

a_x_mv8:                                ; (eight lanes a row: sixteen rows a CTA)
    call x_mm_common
    mov dword [rdi+0x198],32            ; ldb of one row (the kernels assume it)
    mov eax,[rsi+OPA_M]
    add eax,15
    shr eax,4
    GRID eax,1,1
    ret

a_x_mm:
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
    mov eax,[rsi+OPA_M]                 ; (token tiles first: k_x_mm_*)
    shr eax,6
    mov r8d,eax
    mov eax,[rsi+OPA_ROWS]
    add eax,31
    shr eax,5
    GRID eax,r8w,1
    ret

; k_x_rope takes a_rope_b's arguments; grid y = the rows
a_x_rope:
    call a_rope_b
    mov eax,[rsi+OPA_ROWS]
    mov [rcx+13*4],ax
    ret

a_x_attn:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x170],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x178],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x180],rax
    mov eax,[rsi+ATA_NH]
    add eax,[rsi+ATA_NKV]
    add eax,[rsi+ATA_NKV]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x188],eax
    mov eax,[rsi+ATA_NH]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x18c],eax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+0x190],eax
    mov eax,[rsi+ATA_SCALE]
    mov [rdi+0x194],eax
    push rdx
    mov eax,[rsi+ATA_NH]
    xor edx,edx
    div dword [rsi+ATA_NKV]
    pop rdx
    mov [rdi+0x198],eax                 ; group: a warp per query head
    shl eax,5+16
    or eax,X_QMD_VERSION
    mov [rcx+18*4],eax                  ; block = 32 group
    mov dword [rdi+0x1b4],0
    mov eax,[rsi+ATA_NKV]
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
%ifndef X_NO_Q35                        ; Qwen3.5's state block (exact_moe_args.inc)
    cmp dword [rdx+OC_FAM],FAM_QWEN35
    jne .r
    push rcx
    mov ecx,0x180
    call q3_state
    pop rcx
.r:
%endif
    ret

; the kernels of groups of 4: x_att_groups(rdi = their bank, rsi = OPA) -> eax
; CTAs in x: a group of 8 (k_x_attn35_*: of 6 and 7 too) as two on one KV head,
; which take 8 less the group's heads twice; of 16 as four (keeps rcx, rdx)
x_att_groups:
    push rcx
    mov ecx,[rsi+ATA_NKV]
    mov eax,ecx
    shl eax,4
    cmp eax,[rsi+ATA_NH]
    jne .g8
    shr dword [rdi+0x190],2
    mov dword [rdi+0x1b4],3
    shl ecx,2
    jmp .g
.g8:
    lea eax,[rcx*4]
    sub eax,[rsi+ATA_NH]
    jz .g
    shr dword [rdi+0x190],1
    lea eax,[rax+rcx*4]                 ; nkv (8 - group)
    add ecx,ecx
    push rdx
    push rcx
    shr ecx,1
    xor edx,edx
    div ecx
    pop rcx
    pop rdx
    shl eax,16
    or eax,1
    mov [rdi+0x1b4],eax
.g: mov eax,ecx
    pop rcx
    ret

a_x_attn_o:                             ; 32 tokens of a query head a CTA, a warp 4 of them
    call a_x_attn
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    add eax,31
    shr eax,5
    mov r8d,eax
    mov dword [rcx+18*4],(256 << 16) | X_QMD_VERSION
    push rdx
    mov eax,65535
    xor edx,edx
    div dword [rdi+0x198]
    inc eax                             ; ceil(65536 / group)
    pop rdx
    mov [rdi+0x1b4],eax
    mov eax,[rsi+ATA_NH]
    GRID eax,r8w,1
    jmp x_keep
a_x_attn_bk:                            ; a_x_attn_b, its chunks' outputs kept in x_kept
    call a_x_attn_b
x_keep:                                 ; their memory: 16 KB a chunk of 512 positions (heads of 128, else half)
    mov r9d,16384
x_keep_n:                               ; r9d bytes a chunk
    push rdi                            ; for each SM, 64 chunks at most, and after it a word a place, 0 before
    push rsi                            ; the first launch.  Asked for with the first of these launches, when all that the
    push rdx                            ; model needs is there.  Without it, or with one chunk: two passes
    push rcx
    push rdi
    mov r8d,[rel ops_ctx+OC_SMS]
    mov rax,[rel x_kept]
    test rax,rax
    jnz .is
    cmp dword [rel x_kept_sm],0         ; (asked for before)
    jne .none
    mov rcx,[rel g_max_seq]
    add rcx,511
    shr rcx,9
    cmp rcx,64
    jbe .k
    mov ecx,64
.k: mov eax,ecx
    imul ecx,r9d
    mov [rel x_kept_sm],ecx
    cmp eax,1
    jbe .none
    mov edi,ecx
    imul rdi,r8
    add rdi,4096
    xor esi,esi
    call fam_alloc
    mov [rel x_kept],rax
    test rax,rax
    jz .none
    mov r8d,[rel ops_ctx+OC_SMS]
    mov edi,[rel x_kept_sm]
    imul rdi,r8
    add rdi,rax
    mov edx,4096
    call zero_dev
    mov r8d,[rel ops_ctx+OC_SMS]
    mov rax,[rel x_kept]
.is:
    mov ecx,[rel x_kept_sm]
    jmp .set
.none:
    xor eax,eax
    xor ecx,ecx
    xor r8d,r8d
.set:
    pop rdi
    mov [rdi+0x1d0],rax
    mov [rdi+0x1d8],ecx
    mov [rdi+0x1dc],r8d
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    ret
a_x_attn_b:                             ; 8 tokens a CTA, a warp a token
    call a_x_attn
.b: mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    add eax,7
    shr eax,3
    mov r8d,eax
    mov dword [rcx+18*4],(256 << 16) | X_QMD_VERSION
    call x_att_groups
    GRID eax,r8w,1
    ret

; x_attnc(rdi = the bank, rcx = QMD, rsi = OPA): what exact_attnc.inc's kernels take beside it: a warp eight queries of a KV head,
; a CTA 32, its chunks' outputs kept, r9d bytes a chunk (keeps rcx, rdx)
x_attnc:
    mov dword [rcx+18*4],(128 << 16) | X_QMD_VERSION
    push rbx
    push rdx
    mov ebx,[rsi+ATA_NKV]
    mov eax,[rsi+ATA_NH]
    xor edx,edx
    div ebx
    mov r8d,eax                         ; the group
    add eax,32767
    xor edx,edx
    div r8d
    shl eax,16
    or eax,r8d
    mov [rdi+0x1b4],eax
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    imul eax,r8d
    add eax,31
    shr eax,5
    pop rdx
    GRID ebx,ax,1
    pop rbx
    jmp x_keep_n

%ifndef X_NO_Q35                        ; (sm70 has no such row)
; k_x_attn_p: as k_x_attn_b, with slots for the chunks (exact_attnp.inc)
a_x_attn_p:
    call a_x_attn_b
    mov rax,[rdx+OC_XATT]
    mov [rdi+0x1a0],rax
    mov eax,[rsi+ATA_NH]
    shr eax,2
    mov [rdi+0x1ac],eax                 ; CTAs in x
    imul eax,[rsi+OPA_ROWS]
    imul eax,eax,XATT_SLOT
    mov [rdi+0x1a8],eax
    ret
p_x_att_p:                              ; p_x_att_b, a cache of whole tiles of 32 positions,
    test dword [rdi+ATA_KVSTRIDE],32 * 512 - 1 ; and slots for the prompt so far
    jnz .no
    mov eax,[rsi+OC_START]
    mov ecx,[rdi+OPA_ROWS]
    lea eax,[rax+rcx+511]
    shr eax,9
    imul eax,ecx
    mov ecx,[rdi+ATA_NH]
    shr ecx,2
    imul rax,rcx
    mov ecx,[rsi+OC_XATT_N]
    cmp rax,rcx
    jbe p_x_att_b
.no:
    xor eax,eax
    ret
%endif

%ifndef X_NO_Q35                        ; (QNEW: exact_moe_args.inc; sm70 has no such row)
; one token: the chunks' outputs and records in FMT_Q8E's int8 rows (nothing
; reads those between a norm's readers and the output projection's quant)
%ifndef X_NO_KEEP
; ... groups of any size, heads of 64 or 128 (exact_attnd.inc's k_x_attn_d*, k_x_attn_ma*): one or two CTAs a KV head
a_x_attn_d:
    call a_x_attn
    push rbx
    push r12
    push r13
    mov r13d,[rsi+ATA_HDIM]
    mov r8d,r13d
    shl r8d,11                          ; a chunk of the cache
    push rdx
    mov eax,[rsi+ATA_KVSTRIDE]
    lea eax,[rax+r8-1]
    xor edx,edx
    div r8d
    pop rdx
    mov [rdi+0x1b0],eax
    mov r8d,eax
    mov ebx,[rsi+ATA_NKV]
    mov dword [rdi+0x1b4],0
    cmp dword [rdi+0x198],4
    jbe .g
    add ebx,ebx
    mov dword [rdi+0x1b4],1
    shr dword [rdi+0x190],1
.g: mov dword [rcx+18*4],(256 << 16) | X_QMD_VERSION
    GRID ebx,r8w,1
    imul r8d,ebx
    imul r8,r13
    shl r8,4                            ; a chunk's four outputs
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x1a0],rax
    add rax,r8
    mov [rdi+0x1a8],rax
    mov r12,rdi
    cmp r13d,64
    je .h64
    QNEW k_x_attn_ma, 72, 0x1000, 128, 0, 0
    jmp .m
.h64:
    QNEW k_x_attn_ma_h64, 72, 0x1000, 128, 0, 0
.m: test rax,rax
    jz .r
    mov rcx,rax
    xor r8d,r8d
.cp:                                    ; the same bank
    mov rdx,[r12+0x160+r8]
    mov [rax+256+0x160+r8],rdx
    add r8d,8
    cmp r8d,0x58
    jb .cp
    QG rcx, ebx, 1, 1
.r: pop r13
    pop r12
    pop rbx
    ret
%endif
a_x_attn_c:
    call a_x_attn
    push rbx
    push r12
    mov eax,[rsi+ATA_KVSTRIDE]
    add eax,512 * 512 - 1
    shr eax,18
    mov [rdi+0x1b0],eax                 ; chunks of the cache
    mov r8d,eax
    call x_att_groups
    mov ebx,eax
    mov eax,r8d
    mov dword [rcx+18*4],(128 << 16) | X_QMD_VERSION
    GRID ebx,ax,1
    imul eax,ebx
    shl rax,11
    mov r8,[rdx+OC_Q8E]
    mov [rdi+0x1a0],r8
    add r8,rax
    mov [rdi+0x1a8],r8
    mov r12,rdi
    QNEW k_x_attn_m, 72, 0x1000, 128, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    xor r8d,r8d
.cp:                                    ; the same bank
    mov rdx,[r12+0x160+r8]
    mov [rax+256+0x160+r8],rdx
    add r8d,8
    cmp r8d,0x58
    jb .cp
    QG rcx, ebx, 1, 1
.r: pop r12
    pop rbx
    ret
%endif

a_x_swiglu:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x180],eax
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+0x184],eax
    mov qword [rdi+0x188],0             ; no f32 copy
    mov rax,[rsi+OPA_IN2_VA]
    sub rax,[rsi+OPA_IN_VA]
    shr rax,2
    mov [rdi+0x190],eax                 ; up, in floats after gate
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+0x194],eax
    mov eax,[rsi+OPA_M]
    shr eax,5
    add eax,7
    shr eax,3
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret

; the load-time conversion: W the copy, W1 the tensor as uploaded, LDY the
; copy's row stride
a_x_cv:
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
    mov eax,[rsi+OPA_K]
    shr eax,8
    mov r8d,[rsi+OPA_M]                 ; (rows < 65536: p_x_cv)
    GRID eax,r8w,1
    ret

a_x_fin:
    mov eax,[rsi+OPA_K]
    imul eax,[rsi+FNA_ROW]
    shl rax,2
    add rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_STATE]
    add rax,ST_FIN
    mov [rdi+0x168],rax
    mov r8d,[rsi+FNA_LOOK]
    lea rax,[rax+r8*4+ST_LOOKS-ST_FIN]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_K]
    imul eax,[rsi+OPA_ROWS]
    shr eax,2
    mov [rdi+0x170],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    ret
p_x_fin:                                ; (K a multiple of four; a grid's side has 16 bits: 16,777,215 groups)
    xor eax,eax
    test dword [rdi+OPA_K],3
    jnz .r
    mov ecx,[rdi+OPA_K]
    imul rcx,[rdi+OPA_ROWS]
    shr rcx,2
    cmp rcx,65535 * 256
    ja .r
    inc eax
.r: ret
a_x_copy:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x170],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    ret

p_x_dump:
    xor eax,eax
    cmp dword [rdi+OPA_AUX],1
    sete al
    ret

; Every file's embedding row has this one, so on SM120 (Blackwell) it is where
; exact mode refuses an architecture that has not run in it on such a card:
; all but those of runtime/ops/ran.inc (TIE_EXACT=t takes them all)
p_x_k256:
    xor eax,eax
%ifdef SASS_SM120
    test dword [rel ops_mode],PM_XTEST
    jnz .k
    push rdx
    call x_ran_here
    pop rdx
    test eax,eax
    mov eax,0
    jnz .k
    call x_dense_ran
    test eax,eax
    mov eax,0
    jz .no
.k:
%endif
    test dword [rdi+OPA_K],255
    setz al
    ret
%ifdef SASS_SM120
.no:
    lea rcx,[rel x_not_ran]
    mov [rel ops_why],rcx
    ret

; x_dense_ran() -> eax 1: this Blackwell card has run this dense family in the mode asked for (ran.inc: every card, or this one),
; or rows under test were asked for.  x_dense_h64(): ... with heads of 64.  Clobber rcx and r8 alone
x_dense_h64:
    mov r8d,RAN_H64
    jmp x_dense_ran.in
x_dense_ran:
    xor r8d,r8d
.in:
    mov eax,1
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .r
    push rbx
    lea ecx,[r8+RAN_FAST]
    test dword [rel ops_mode],PM_EXACT
    jz .m
    lea ecx,[r8+RAN_EXACT]
.m: mov r8d,ecx                         ; the bits that a row needs
    lea rbx,[rel x_ran]
.l: cmp byte [rbx],0
    je .no
    mov rcx,[rel g_arch_buf]
    cmp rcx,[rbx]
    jne .n
    mov rcx,[rel g_arch_buf+8]
    cmp rcx,[rbx+8]
    jne .n
    mov ecx,[rbx+RAN_MODES]
    and ecx,r8d
    cmp ecx,r8d
    jne .n
    mov ecx,[rbx+RAN_SMS]
    test ecx,ecx                        ; (every card, in confidential mode too)
    jz .y
    cmp ecx,[rel ops_ctx+OC_SMS]        ; (what may start: cards.inc)
    jne .n
    test dword [rbx+RAN_MODES],RAN_OPEN
    jz .y
    cmp qword [rel g_fam_send],0
    je .y
.n: add rbx,RAN_ROW
    jmp .l
.no:
    xor eax,eax
.y: pop rbx
.r: ret
%endif

p_x_cv:
    xor eax,eax
    cmp dword [rdi+OPA_M],65535
    ja .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

p_x_norm_q:                             ; p_x_norm, and 16 rows at most
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    ja .r
    jmp p_x_norm
.r: ret

%ifndef X_NO_Q35                        ; (sm70 has neither row)
%ifndef SASS_SM120
; x35_new() -> ZF clear: this GPU has given the CPU engine's bytes with exact mode's newer
; Qwen3.5 kernels (k_x_norm_16, k_x_dot_q4kg_4, k_x_attn35_q): an L40S, or rows under test
; were asked for. Keeps the registers but eax
x35_new:
    test dword [rel ops_mode],PM_XTEST
    jnz .r
    call kh_sm89
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rel g_card],CARD_L40S
    sete al
    test eax,eax
.r: ret
p_x_norm16:                             ; k_x_norm_16: whole 512s
    call x35_new
    jz .no
    test dword [rdi+OPA_K],511
    jz p_x_norm
.no:
    xor eax,eax
    ret
%endif
%endif
%ifdef X_NORM_QF
p_x_norm_f:                             ; k_x_norm_f, _qf: 96 blocks of 32 at most
    xor eax,eax
    cmp dword [rdi+OPA_K],3072
    jbe p_x_norm
    ret
%endif
%ifndef X_NO_KEEP
; a row of 97 to 132 32-blocks, on the cards that have run k_x_norm_qf22 (x_norm22_ran)
p_x_norm_f22:
    mov eax,[rdi+OPA_K]
    sub eax,3104
    cmp eax,4224 - 3104
    ja .no
    call x_norm22
    jnz p_x_norm
.no:
    xor eax,eax
    ret
%endif
p_x_norm:
    xor eax,eax
    test dword [rdi+OPA_K],31
    jnz .r
    test dword [rdi+NRA_FLAGS],NRF_LAST
    setz al
.r: ret

p_x_mv:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

p_x_mm:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],63
    jnz .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

p_x_glu:
    xor eax,eax
    test dword [rdi+OPA_M],31
    setz al
    ret

; head_dim 128, every rotary dim, the GQA group up to 8, no bias or gate
p_x_att_t:                              ; p_x_att, and a group of 4 or more
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .no
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    pop rdx
    cmp eax,4
    jb .no
    jmp p_x_att
.no:
    xor eax,eax
    ret

; x_group48(rdi = OPA) -> eax 1: a group of 4, or one of 8 in a file with experts
; (a dense file's group of 8 keeps the kernels it has run on a GPU with)
x_group48:
    mov eax,[rdi+ATA_NKV]
    test eax,eax
    jz .r
    shl eax,2
    cmp eax,[rdi+ATA_NH]
    je .y
    add eax,eax
    cmp eax,[rdi+ATA_NH]
    jne .n
%ifndef X_NO_Q35
    cmp dword [rel g_arch_buf+4],'3moe' ; "qwen3moe", "qwen35moe"
    je .y
    cmp dword [rel g_arch_buf+4],'35mo'
    je .y
%endif
.n: xor eax,eax
    ret
.y: mov eax,1
.r: ret

p_x_att_o:                              ; p_x_att, at most 80 chunks: an output row holds the records of
    cmp dword [rdi+ATA_KVSTRIDE],80 * 512 * 512 ; 16 past the shared 64 (k_x_attn_o)
    jbe p_x_att
    xor eax,eax
    ret

%define X_D_END     4096
p_x_att_d:                             ; one token, any group: a cache of whole tiles of 32
    call p_x_att                        ; positions, at most 128 chunks, whose outputs fit FMT_Q8E's rows
x_d_fits:                              ; (eax: 0 refuses)
    test eax,eax
    jz .r
    push rdx
    mov ecx,[rdi+ATA_HDIM]
    shl ecx,7                           ; a tile
    mov eax,[rdi+ATA_KVSTRIDE]
    xor edx,edx
    div ecx
    test edx,edx
    jnz .no
    add eax,15
    shr eax,4                           ; chunks
    cmp eax,128
    ja .no
    mov ecx,[rdi+ATA_NKV]
    imul eax,ecx
    shl ecx,2
    cmp [rdi+ATA_NH],ecx
    jbe .one
    add eax,eax                         ; two CTAs a KV head
.one:
    mov ecx,[rdi+ATA_HDIM]
    shl ecx,4
    add ecx,32
    imul eax,ecx
    cmp eax,[rel x_q8e_n]
    ja .no
    mov eax,1
    pop rdx
%ifndef X_NO_KEEP
    ; groups of 4: k_x_attn_c reads faster from X_D_END positions on (pack_regime)
    mov dword [rel hl_from],-1
    mov ecx,[rdi+ATA_NKV]
    shl ecx,2
    cmp [rdi+ATA_NH],ecx
    jne .r
    mov dword [rel hl_from],X_D_END
    cmp dword [rsi+OC_START],X_D_END
    jb .r
    xor eax,eax
%endif
.r: ret
.no:
    xor eax,eax
    pop rdx
    ret

p_x_att_b:                              ; p_x_att, a group of 4 or 8, at most 65,536
    call x_group48                      ; positions (the kernel's chunk records)
    test eax,eax
    jz .no
    cmp dword [rdi+ATA_KVSTRIDE],65536 * 512
    jbe p_x_att
.no:
    xor eax,eax
    ret

p_x_att_c:                              ; p_x_att, a group of 4 or 8, a cache of whole
    call x_group48                      ; tiles of 32 positions, at most 128 chunks,
    test eax,eax                        ; whose outputs fit FMT_Q8E's rows
    jz .no
    mov r8d,8
.fit:
    mov eax,[rdi+ATA_KVSTRIDE]
    test eax,32 * 512 - 1
    jnz .no
    add eax,512 * 512 - 1
    shr eax,18
    cmp eax,128
    ja .no
    imul eax,[rdi+ATA_NH]
    imul eax,eax,(2048 + 32) / 4
    cmp eax,[rel x_q8e_n]
    jbe p_x_att.n
.no:
    xor eax,eax
    ret

; a group of 16 (exact_rows.inc's rows under test): p_x_att, p_x_att_b, p_x_att_c
x_group16:                              ; (rdi = OPA) -> ZF: one
    mov eax,[rdi+ATA_NKV]
    shl eax,4
    cmp eax,[rdi+ATA_NH]
    mov r8d,16
    ret
p_x_att16_b:
    cmp dword [rdi+ATA_KVSTRIDE],65536 * 512
    ja p_x_att_c.no
p_x_att16:
    call x_group16
    je p_x_att.n
    xor eax,eax
    ret
p_x_att16_c:
    call x_group16
    je p_x_att_c.fit
    xor eax,eax
    ret

p_x_att:
    mov r8d,8                           ; the largest group
.n:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],128
    jne .r
    mov ecx,[rdi+ATA_ROT]
    test ecx,ecx
    jz .rot
    cmp ecx,128
    jne .r
.rot:
    test dword [rdi+ATA_FLAGS],ATF_NOT_PLAIN
    jnz .r
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .r
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    mov ecx,edx
    pop rdx
    test ecx,ecx
    jnz .no
    cmp eax,r8d
    ja .no
    test eax,eax
    jz .no
    mov eax,1
    ret
.no:
    xor eax,eax
.r: ret

; pack_derive_alt(rdi = tensor record, esi = family) -> eax = LAY_Q8ROWS, rdx
; bytes, ecx row stride; or eax 0. Exact mode's prompt rows of a dense file
; (the CPU engines' loaders, docs/GPU-OPS.md "Exact mode"): a layer's Q6_K
; matrix by the integer route, its Q5_K matrices by the float route, and the
; Q4_K attn_q and attn_k of a layer whose attn_v is Q6_K by the float route.
; And for one token's products in both modes: a Q5_0 matrix's rows of five bits
; (LAY_Q5ROWS, q5r_args.inc)
pack_derive_alt:
%ifdef Q5R_ROWS
    call q5r_derive
    test eax,eax
    jnz .got
%endif
    push rbx
    mov rbx,rdi
%ifdef OPS_MTP
    call of_drafts                      ; (the layer for drafts reads exact mode's rows in either)
    jnc .exact
%endif
    xor eax,eax
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .fast
.exact:
    xor eax,eax
    cmp esi,FAM_QWEN35
    je .q35
    cmp esi,FAM_QWEN3
    jne .r
    mov ecx,[rbx+TR_NLEN]
    cmp ecx,4
    jb .r
    mov rcx,[rbx+TR_NAME]
    cmp dword [rcx],'blk.'
    jne .r
    mov rcx,[rbx+TR_NE0]
    test ecx,255
    jnz .r
    cmp dword [rbx+TR_TYPE],WT_Q6_K
    je .yes
    cmp dword [rbx+TR_TYPE],WT_Q5_K     ; (read as these rows alone: prog.asm wsel)
    je .yes
    cmp dword [rbx+TR_TYPE],WT_Q4_K
    jne .r
    cmp dword [rbx+TR_ONLY2],0          ; a group of mixed types (prog.asm mark_groups)
    jne .yes
    mov rdi,rbx
    call beside_q6                      ; attn_q or attn_k, and attn_v is Q6_K?
    test eax,eax
    jz .r
.yes:
    mov rcx,[rbx+TR_NE0]
    mov rax,rcx
    shr rax,4
    add rcx,rax
    add rcx,15
    and rcx,-16                         ; K int8 + K/32 fp16, 16-aligned
    mov rdx,rcx
    imul rdx,[rbx+TR_NE1]
    mov eax,LAY_Q8ROWS
.r: pop rbx
    ret
.fast:                                  ; fast mode: Qwen4's BF16 matrices as Q8_0 rows
%ifndef X_NO_Q35
    cmp esi,FAM_QWEN35
    jne .r
%ifdef SASS_SM120
    call fx_w8                          ; (Blackwell: with moe_fast.inc's kernels, and the Q6_K ones too)
    jz .r
%else
    cmp dword [rbx+TR_TYPE],WT_BF16
    jne .r
%endif
    call x35_derive
    test eax,eax
    jz .r
    mov eax,LAY_Q8PLANAR                ; (the same rows)
%endif
    jmp .r
.q35:
%ifdef X_NO_Q35                         ; a pack without exact_q35_rows.inc
    jmp .r
%else
    call x35_derive
    jmp .r
%endif
.got:
    ret

section .bss
alignb 4
global x_q8e_n                          ; (graph.asm: lane 2's half)
x_q8e_n:        resd 1                  ; bytes of FMT_Q8E's int8 rows
section .text
