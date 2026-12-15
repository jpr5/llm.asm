; ============================================================================
; gpu/bm/ops/graph.asm -- the op runtime of TIE's GPU engine (ops.inc).
;
; A model family records its forward pass once per entry point (ops_begin,
; ops_record per op, ops_end); each op becomes one launch, chosen from the
; kernel pack (pack_table: the first row of the op, the weight type, the
; mode and a matching condition). Activation formats are settled here, not
; in the model: a producer whose output form depends on its consumer (a norm
; feeding a K-quant matvec writes Q8_1 as well; a prefill norm feeding an
; HMMA GEMM writes packed FP16) is held until the consumer is recorded, and
; when a consumer needs a form nobody wrote, a conversion row (OP_QUANT) is
; inserted. Shared scratch forms (Q8_1, packed FP16, batched Q8) belong to
; one activation at a time.
;
; A recorded graph is a hardware chain: each launch starts when the one
; before it ends, the last one signals a flag, and one pushbuffer submit
; runs the whole graph (QMD v3, Ampere / Ada: DEPENDENT_QMD0). A batched
; graph's launches are resized at each run by the pack's shape functions
; for that chunk's token count.
; ============================================================================
bits 64
default rel

%include "ops.inc"
%include "nvrm_consts.inc"

%define MAX_ACTS        48
%define SLOT_BYTES      1024            ; 256 B QMD + 768 B constant bank 0
%define CHAIN_QMD       256
%define MAX_PATCHES     1536
%define PR_IDX          0
%define PR_ENTRY        8
%define PR_OPA          16
%define PR_SIZE         (16 + OPA_SIZE)
%define PF_DECODE       8192            ; program prefetch bytes per launch
%define PF_BATCH        16384
%define SMEM_CFG_BATCH  17              ; 64 KiB shared carveout in batched graphs
%define ALLOC_SYS       (1 | 2 | 8)     ; GPU_ALLOC_SYSMEM | CPU | LOW_VA

; act record
%define AC_VA           0
%define AC_F32          8               ; u32 1: f32 values valid
%define AC_PEND         12              ; u32 1: a held producer (AC_OPA)
%define AC_OPA          16
%define AC_SIZE         (16 + OPA_SIZE)

; graph record (the model owns the storage)
%define GRA_KIND        0
%define GRA_N           4
%define GRA_SLOT0       8
%define GRA_NPATCH      12
%define GRA_CHAIN       16
%define GRA_PB          24
%define GRA_PBDW        32
%define GRA_PATCH0      36              ; first patch index
%define GRA_SIZE        48

extern pack_table, pack_table_end, pack_code_start, pack_code_end
extern sass_kernels_start, sass_kernels_end
extern fam_alloc, fam_dma, fam_submit, fam_wait, fam_qmd

global ops_init, ops_upload_code, ops_act, ops_act_va, ops_begin, ops_record, ops_end
global ops_run, ops_flush, ops_qmd, ops_kernel_va, ops_ctx, ops_set_grid
global ops_mode, ops_err

section .text

; ---------------------------------------------------------------------------
; ops_init(rdi = launch slots, rsi = staging VA) -> rax 0 | -1
; Slot pool, chains (one copy per slot), state, ids and pushbuffers, all in
; coherent system memory (CPU VA == GPU VA).
; ---------------------------------------------------------------------------
ops_init:
    push rbx
    push r12
    mov [rel g_nslots],edi
    mov [rel g_stage],rsi
    mov eax,edi
    imul rdi,rax,SLOT_BYTES + CHAIN_QMD
    add rdi,16384                       ; state, flag, ids, pushbuffers
    mov esi,ALLOC_SYS
    call fam_alloc
    test rax,rax
    jz .fail
    mov [rel ops_ctx+OC_STATE],rax
    lea rcx,[rax+0x100]
    mov [rel g_sem],rcx
    lea rcx,[rax+0x180]
    mov [rel g_flag],rcx
    lea rcx,[rax+0x200]
    mov [rel g_pbs],rcx                 ; 0x200 .. 0x1000: pushbuffers, 64 B each
    lea rcx,[rax+0x1000]
    mov [rel ops_ctx+OC_IDS],rcx        ; 0x1000 .. 0x2000: ids (u32 [MAX_CHUNK])
    lea rcx,[rax+16384]
    mov [rel g_slots],rcx
    mov eax,[rel g_nslots]
    imul rax,rax,SLOT_BYTES
    add rcx,rax
    mov [rel g_chains],rcx
    mov dword [rel g_next],0
    mov dword [rel g_npb],0
    mov dword [rel g_npatch],0
    mov dword [rel g_nacts],0
    mov dword [rel ops_ctx+OC_MAX_CHUNK],MAX_CHUNK
    xor eax,eax
    jmp .ret
.fail:
    mov rax,-1
.ret:
    pop r12
    pop rbx
    ret

; ops_upload_code() -> rax 0 | -1: upstream's kernel image and the pack's
; own kernels to device memory (a QMD prefetch may read past a kernel's
; end: each copy has PF_BATCH bytes of slack)
ops_upload_code:
    push rbx
    lea rdi,[rel sass_kernels_start]
    lea rsi,[rel sass_kernels_end]
    call .up
    test rax,rax
    jz .fail
    mov [rel ops_ctx+OC_CODE_VA],rax
    lea rdi,[rel pack_code_start]
    lea rsi,[rel pack_code_end]
    call .up
    test rax,rax
    jz .fail
    mov [rel ops_ctx+OC_PACK_VA],rax
    xor eax,eax
    pop rbx
    ret
.fail:
    mov rax,-1
    pop rbx
    ret
; (rdi = start, rsi = end) -> rax = VA or 0, in staging-sized pieces
.up:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    sub r13,rdi                         ; bytes
    lea rdi,[r13+PF_BATCH]
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .up_r
    mov r14,rax
    xor r15d,r15d
.up_l:
    cmp r15,r13
    jae .up_done
    mov rcx,r13
    sub rcx,r15
    mov eax,16 << 20
    cmp rcx,rax
    cmova rcx,rax
    push rcx
    mov rdi,[rel g_stage]
    lea rsi,[r12+r15]
    rep movsb
    sfence
    pop rdx
    push rdx
    lea rdi,[r14+r15]
    mov rsi,[rel g_stage]
    call fam_dma
    pop rdx
    add r15,rdx
    jmp .up_l
.up_done:
    mov rax,r14
.up_r:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; ops_kernel_va(rdi = kernel CPU address) -> rax = device VA (0: unknown)
ops_kernel_va:
    lea rax,[rel sass_kernels_start]
    cmp rdi,rax
    jb .pack
    lea rcx,[rel sass_kernels_end]
    cmp rdi,rcx
    jae .pack
    sub rdi,rax
    mov rax,[rel ops_ctx+OC_CODE_VA]
    add rax,rdi
    ret
.pack:
    lea rax,[rel pack_code_start]
    cmp rdi,rax
    jb .none
    lea rcx,[rel pack_code_end]
    cmp rdi,rcx
    jae .none
    sub rdi,rax
    mov rax,[rel ops_ctx+OC_PACK_VA]
    add rax,rdi
    ret
.none:
    xor eax,eax
    ret

; ops_act(rdi = f32 VA) -> eax = handle (f32 valid)
ops_act:
    mov eax,[rel g_nacts]
    cmp eax,MAX_ACTS
    jae .full
    inc dword [rel g_nacts]
    imul rcx,rax,AC_SIZE
    lea rdx,[rel g_acts]
    add rdx,rcx
    mov [rdx+AC_VA],rdi
    mov dword [rdx+AC_F32],1
    mov dword [rdx+AC_PEND],0
    ret
.full:
    mov dword [rel ops_err],1
    xor eax,eax
    ret

; ops_act_va(edi = handle) -> rax = f32 VA
ops_act_va:
    mov eax,edi
    imul rax,rax,AC_SIZE
    lea rcx,[rel g_acts]
    mov rax,[rcx+rax+AC_VA]
    ret

; ops_begin(rdi = graph record, esi = GK_*)
ops_begin:
    mov [rel g_cur],rdi
    mov [rdi+GRA_KIND],esi
    mov eax,[rel g_next]
    mov [rdi+GRA_SLOT0],eax
    mov dword [rdi+GRA_N],0
    mov eax,[rel g_npatch]
    mov [rdi+GRA_PATCH0],eax
    mov dword [rdi+GRA_NPATCH],0
    ; every activation's scratch forms are stale at a graph's start
    mov dword [rel g_own_q81],-1
    mov dword [rel g_own_f16p],-1
    mov dword [rel g_own_q8b],-1
    mov dword [rel g_own_q8s],-1
    ret

; ---------------------------------------------------------------------------
; ops_record(rdi = OPA) -> rax 0 | -1 (no pack row, or out of slots: ops_err)
; ---------------------------------------------------------------------------
ops_record:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov r12,rdi
    mov eax,[r12+OPA_OP]
    ; producers held until their consumer says what form it reads
    cmp eax,OP_NORM
    je .hold
    cmp eax,OP_NORM_B
    je .hold
    cmp eax,OP_ATTN_B
    je .hold
    cmp eax,OP_SWIGLU_B
    je .hold
    ; a consumer: its row, then its input in the form the row reads
    mov rdi,r12
    xor esi,esi
    call select
    test rax,rax
    jz .nosel
    mov r13,rax
    mov edx,[r13+PE_IN_FMT]
    test edx,edx
    jz .emit
    mov edi,[r12+OPA_IN]
    mov esi,edx
    mov edx,[r12+OPA_K]
    call ensure_fmt
    test rax,rax
    jnz .fail
    cmp dword [r12+OPA_OP],OP_SWIGLU    ; second inputs are f32 today
    jne .emit
.emit:
    mov rdi,r13
    mov rsi,r12
    call emit
    jmp .ret
.hold:
    mov edi,[r12+OPA_OUT]
    call act_ptr
    mov rbx,rax
    cmp dword [rbx+AC_PEND],0
    je .h_ok
    ; a held producer nobody read: its default form first
    mov edi,[r12+OPA_OUT]
    call flush_pending
    test rax,rax
    jnz .fail
.h_ok:
    lea rdi,[rbx+AC_OPA]
    mov rsi,r12
    mov ecx,OPA_SIZE
    rep movsb
    mov dword [rbx+AC_PEND],1
    mov dword [rbx+AC_F32],0
    mov edi,[r12+OPA_OUT]
    call disown
    xor eax,eax
    jmp .ret
.nosel:
    mov eax,[r12+OPA_OP]
    shl eax,8
    or eax,2
    mov [rel ops_err],eax
.fail:
    mov rax,-1
.ret:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; act_ptr(edi = handle) -> rax = record
act_ptr:
    mov eax,edi
    imul rax,rax,AC_SIZE
    lea rcx,[rel g_acts]
    add rax,rcx
    ret

; disown(edi = handle): its scratch forms are stale
disown:
    cmp [rel g_own_q81],edi
    jne .a
    mov dword [rel g_own_q81],-1
.a: cmp [rel g_own_f16p],edi
    jne .b
    mov dword [rel g_own_f16p],-1
.b: cmp [rel g_own_q8b],edi
    jne .c
    mov dword [rel g_own_q8b],-1
.c: cmp [rel g_own_q8s],edi
    jne .d
    mov dword [rel g_own_q8s],-1
.d: ret

; has_fmt(edi = handle, esi = FMT_*) -> eax 1 | 0
has_fmt:
    cmp esi,FMT_F32
    jne .q81
    call act_ptr
    mov eax,[rax+AC_F32]
    ret
.q81:
    xor eax,eax
    cmp esi,FMT_Q8_1
    jne .f16
    cmp [rel g_own_q81],edi
    sete al
    ret
.f16:
    cmp esi,FMT_F16P
    jne .q8
    cmp [rel g_own_f16p],edi
    sete al
    ret
.q8:
    cmp esi,FMT_Q8
    jne .q8s
    cmp [rel g_own_q8b],edi
    sete al
    ret
.q8s:
    cmp esi,FMT_Q8S
    jne .no
    cmp [rel g_own_q8s],edi
    jne .no
    cmp [rel g_own_q8b],edi
    sete al
.no:
    ret

; ---------------------------------------------------------------------------
; ensure_fmt(edi = handle, esi = FMT_*, edx = row length) -> rax 0 | -1
; A held producer is emitted in the row that writes the form (or the form a
; conversion reads); otherwise a conversion row is inserted.
; ---------------------------------------------------------------------------
ensure_fmt:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,OPA_SIZE
    mov r12d,edi
    mov r13d,esi
    mov r15d,edx
    mov edi,r12d
    call act_ptr
    mov rbx,rax
    cmp dword [rbx+AC_PEND],0
    je .have
    ; held producer: a row of it that writes the form?
    lea rdi,[rbx+AC_OPA]
    mov esi,r13d
    call select
    test rax,rax
    jz .via_conv
    mov dword [rbx+AC_PEND],0
    mov rdi,rax
    lea rsi,[rbx+AC_OPA]
    call emit
    jmp .ret
.via_conv:
    ; held producer, then a conversion from a form it writes
    lea rdi,[rel q_opa]
    call conv_row                       ; rax = OP_QUANT row writing r13d
    test rax,rax
    jz .err
    mov r14,rax
    mov edi,r12d
    mov esi,[r14+PE_IN_FMT]
    mov edx,r15d
    call ensure_fmt
    test rax,rax
    jnz .ret
    jmp .conv
.have:
    mov edi,r12d
    mov esi,r13d
    call has_fmt
    test eax,eax
    jnz .ok
    call conv_row
    test rax,rax
    jz .err
    mov r14,rax
    mov edi,r12d
    mov esi,[r14+PE_IN_FMT]
    mov edx,r15d
    call ensure_fmt
    test rax,rax
    jnz .ret
.conv:
    mov rdi,rsp                         ; the conversion's call
    xor eax,eax
    mov ecx,OPA_SIZE
    rep stosb
    mov dword [rsp+OPA_OP],OP_QUANT
    mov dword [rsp+OPA_WT],WT_NONE
    mov [rsp+OPA_IN],r12d
    mov [rsp+OPA_OUT],r12d
    mov [rsp+OPA_M],r15d
    mov [rsp+OPA_K],r15d
    mov rdi,r14
    mov rsi,rsp
    call emit
    jmp .ret
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov eax,r13d
    shl eax,8
    or eax,3
    mov [rel ops_err],eax
    mov rax,-1
.ret:
    add rsp,OPA_SIZE
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; conv_row(r13d = form wanted) -> rax = the first OP_QUANT row writing it
conv_row:
    lea rax,[rel pack_table]
.l: lea rcx,[rel pack_table_end]
    cmp rax,rcx
    jae .none
    cmp dword [rax+PE_OP],OP_QUANT
    jne .n
    mov ecx,[rel ops_mode]
    test [rax+PE_MODE],ecx
    jz .n
    test [rax+PE_OUT_FMT],r13d
    jnz .r
.n: add rax,PE_SIZE
    jmp .l
.none:
    xor eax,eax
.r: ret

; flush_pending(edi = handle) -> rax 0 | -1: a held producer in the first
; row of its op (its default form)
flush_pending:
    push rbx
    call act_ptr
    mov rbx,rax
    cmp dword [rbx+AC_PEND],0
    je .z
    mov dword [rbx+AC_PEND],0
    lea rdi,[rbx+AC_OPA]
    xor esi,esi
    call select
    test rax,rax
    jz .bad
    mov rdi,rax
    lea rsi,[rbx+AC_OPA]
    call emit
    pop rbx
    ret
.z: xor eax,eax
    pop rbx
    ret
.bad:
    mov dword [rel ops_err],4
    mov rax,-1
    pop rbx
    ret

; ---------------------------------------------------------------------------
; select(rdi = OPA, esi = form the row must write, or 0) -> rax = row or 0
; ---------------------------------------------------------------------------
select:
    push rbx
    mov r8d,[rdi+OPA_OP]
    mov r9d,[rdi+OPA_WT]
    mov r10d,[rdi+OPA_K]
    lea rax,[rel pack_table]
.l: lea rcx,[rel pack_table_end]
    cmp rax,rcx
    jae .none
    cmp [rax+PE_OP],r8d
    jne .n
    mov ecx,[rel ops_mode]
    test [rax+PE_MODE],ecx
    jz .n
    mov ecx,[rax+PE_WT]
    cmp ecx,WT_ANY
    je .wt_ok
    cmp ecx,r9d
    jne .n
.wt_ok:
    test esi,esi
    jz .fmt_ok
    test [rax+PE_OUT_FMT],esi
    jz .n
.fmt_ok:
    mov ecx,[rax+PE_COND]
    cmp ecx,PC_ANY
    je .r
    cmp ecx,PC_K_GE_4096
    jne .c2
    cmp r10d,4096
    jae .r
    jmp .n
.c2:
    cmp ecx,PC_K_LT_4096
    jne .c3
    cmp r10d,4096
    jb .r
    jmp .n
.c3:
    mov ebx,r10d
    shr ebx,8
    and ebx,1
    cmp ecx,PC_KSB_EVEN
    jne .c4
    test ebx,ebx
    jz .r
    jmp .n
.c4:
    cmp ecx,PC_KSB_ODD
    jne .n
    test ebx,ebx
    jnz .r
.n: add rax,PE_SIZE
    jmp .l
.none:
    xor eax,eax
.r: pop rbx
    ret

; ---------------------------------------------------------------------------
; emit(rdi = row, rsi = OPA) -> rax 0 | -1: the row's launch(es) into the
; current graph, its activation forms noted
; ---------------------------------------------------------------------------
emit:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov rbx,rdi
    mov rbp,[rel g_cur]
    ; the record's copy, with its activations' VAs
    lea rdi,[rel e_opa]
    mov ecx,OPA_SIZE
    rep movsb
    lea r12,[rel e_opa]
    mov edi,[r12+OPA_IN]
    call ops_act_va
    mov [r12+OPA_IN_VA],rax
    mov edi,[r12+OPA_IN2]
    call ops_act_va
    mov [r12+OPA_IN2_VA],rax
    mov edi,[r12+OPA_OUT]
    call ops_act_va
    mov [r12+OPA_OUT_VA],rax
    mov eax,[rbx+PE_OUT_FMT]
    mov [r12+OPA_FMT],eax
    ; slots
    mov r13d,[rbx+PE_SLOTS]
    test r13d,r13d
    jnz .s1
    mov r13d,1
.s1:
    mov eax,[rel g_next]
    lea ecx,[rax+r13]
    cmp ecx,[rel g_nslots]
    ja .full
    mov [rel g_next],ecx
    add [rbp+GRA_N],r13d
    mov r14d,eax                        ; first slot
    imul r15,rax,SLOT_BYTES
    add r15,[rel g_slots]               ; its QMD
    mov rdi,r15
    mov rsi,[rbx+PE_KERNEL]
    mov edx,[rbx+PE_REGS]
    mov ecx,[rbx+PE_SMEM]
    mov r8d,[rbx+PE_BLOCK]
    call ops_qmd
    test rax,rax
    jnz .bad
    ; the row's constant bank and static grid
    lea rdi,[r15+256]
    mov rsi,r12
    lea rdx,[rel ops_ctx]
    mov rcx,r15
    call [rbx+PE_ARGS]
    ; a batched row's shape is redone at each run
    cmp qword [rbx+PE_SHAPE],0
    je .noted
    mov eax,[rel g_npatch]
    cmp eax,MAX_PATCHES
    jae .full
    inc dword [rel g_npatch]
    inc dword [rbp+GRA_NPATCH]
    imul rdi,rax,PR_SIZE
    lea rcx,[rel g_patches]
    add rdi,rcx
    mov eax,r14d
    sub eax,[rbp+GRA_SLOT0]
    mov [rdi+PR_IDX],eax
    mov [rdi+PR_ENTRY],rbx
    add rdi,PR_OPA
    mov rsi,r12
    mov ecx,OPA_SIZE
    rep movsb
.noted:
    ; forms: what the row wrote to OUT
    mov edi,[r12+OPA_OUT]
    mov r13d,[rbx+PE_OUT_FMT]
    cmp dword [rbx+PE_OP],OP_ARGMAX
    je .done
    cmp dword [rbx+PE_OP],OP_QUANT
    je .forms
    call disown
    mov edi,[r12+OPA_OUT]
    call act_ptr
    xor ecx,ecx
    test r13d,FMT_F32
    setnz cl
    mov [rax+AC_F32],ecx
.forms:
    mov edi,[r12+OPA_OUT]
    test r13d,FMT_Q8_1
    jz .f1
    mov [rel g_own_q81],edi
.f1:
    test r13d,FMT_F16P
    jz .f2
    mov [rel g_own_f16p],edi
.f2:
    test r13d,FMT_Q8
    jz .f3
    mov [rel g_own_q8b],edi
    mov dword [rel g_own_q8s],-1
.f3:
    test r13d,FMT_Q8S
    jz .done
    mov [rel g_own_q8s],edi
.done:
    xor eax,eax
    jmp .ret
.full:
    mov dword [rel ops_err],5
    jmp .fail
.bad:
    mov dword [rel ops_err],6
.fail:
    mov rax,-1
.ret:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; ops_qmd(rdi = QMD, rsi = kernel CPU address, edx = regs, ecx = shared
; bytes, r8d = threads) -> rax 0 | -1: a launch descriptor through the
; family (constant bank 0 at QMD + 256), the block, the current graph's
; carveout and prefetch. Grid (1, 1, 1).
; ---------------------------------------------------------------------------
ops_qmd:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12d,edx
    mov r13d,ecx
    mov r14d,r8d
    mov rdi,rsi
    call ops_kernel_va
    test rax,rax
    jz .bad
    mov rsi,rax
    mov rdi,rbx
    mov edx,PF_DECODE
    mov rcx,[rel g_cur]
    cmp dword [rcx+GRA_KIND],GK_BATCH
    jne .pf
    mov edx,PF_BATCH
.pf:
    lea rcx,[rbx+256]
    mov r8d,r12d
    mov r9d,r13d
    mov r10,rcx
    call fam_qmd
    mov eax,r14d
    shl eax,16
    or eax,0x30
    mov [rbx+18*4],eax
    mov rcx,[rel g_cur]
    cmp dword [rcx+GRA_KIND],GK_BATCH
    jne .ok
    mov eax,[rbx+17*4]
    and eax,~(0x3f << 18)
    or eax,(SMEM_CFG_BATCH << 18)
    mov [rbx+17*4],eax
    mov eax,[rbx+20*4]
    and eax,~(0x3f << 17)
    or eax,(SMEM_CFG_BATCH << 17)
    mov [rbx+20*4],eax
.ok:
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ops_set_grid(rdi = QMD, esi = x, edx = y, ecx = z)
ops_set_grid:
    mov [rdi+12*4],esi
    mov [rdi+13*4],dx
    mov [rdi+14*4],cx
    ret

; ---------------------------------------------------------------------------
; ops_end() -> rax 0 | -1: held producers out, the chain packed and linked,
; its pushbuffer
; ---------------------------------------------------------------------------
ops_end:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,[rel g_cur]
    xor r12d,r12d
.fl:
    cmp r12d,[rel g_nacts]
    jae .flushed
    mov edi,r12d
    call flush_pending
    test rax,rax
    jnz .ret
    inc r12d
    jmp .fl
.flushed:
    mov eax,[rbx+GRA_N]
    test eax,eax
    jz .empty
    ; the chain: a 256-byte copy of each QMD, each linked to the next
    mov eax,[rbx+GRA_SLOT0]
    mov r12d,eax
    shl rax,8
    add rax,[rel g_chains]
    mov [rbx+GRA_CHAIN],rax
    mov rdi,rax
    imul rsi,r12,SLOT_BYTES
    add rsi,[rel g_slots]
    mov r13d,[rbx+GRA_N]
.cp:
    mov ecx,CHAIN_QMD / 8
    rep movsq
    add rsi,SLOT_BYTES - CHAIN_QMD
    dec r13d
    jz .tail
    mov rax,rdi                         ; the child
    shr rax,8
    mov [rdi-CHAIN_QMD+QMD_DEP0_PTR_OFF],eax
    and dword [rdi-CHAIN_QMD+QMD_DEP0_CTRL_OFF],~QMD_DEP0_MASK
    or dword [rdi-CHAIN_QMD+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
    jmp .cp
.tail:
    and dword [rdi-CHAIN_QMD+QMD_DEP0_CTRL_OFF],~QMD_DEP0_MASK
    mov r8,[rel g_flag]
    mov [rdi-CHAIN_QMD+24*4],r8d
    mov rax,r8
    shr rax,32
    and eax,0xff
    or eax,QMD_REL0_FLAGS_64B
    mov [rdi-CHAIN_QMD+25*4],eax
    mov qword [rdi-CHAIN_QMD+26*4],1
    ; the pushbuffer: invalidate L1 data and (batched graphs are patched at
    ; each run) the scheduler's QMD cache, then one launch of the root
    mov eax,[rel g_npb]
    cmp eax,(0x1000 - 0x200) / 64
    jae .err
    inc dword [rel g_npb]
    shl eax,6
    add rax,[rel g_pbs]
    mov [rbx+GRA_PB],rax
    mov r8,rax
    xor ecx,ecx
    mov dword [r8+rcx*4],NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc ecx
    mov dword [r8+rcx*4],NVC7C0_INV_GLOBAL_DATA_VAL
    inc ecx
    cmp dword [rbx+GRA_NPATCH],0
    je .pb_root
    mov dword [r8+rcx*4],NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    inc ecx
    mov dword [r8+rcx*4],0
    inc ecx
.pb_root:
    mov rax,[rbx+GRA_CHAIN]
    shr rax,8
    mov dword [r8+rcx*4],NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    inc ecx
    mov [r8+rcx*4],eax
    inc ecx
    mov dword [r8+rcx*4],NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    inc ecx
    mov dword [r8+rcx*4],NVC7C0_PCAS_PREFETCH_SCHEDULE
    inc ecx
    mov [rbx+GRA_PBDW],ecx
.empty:
    xor eax,eax
    jmp .ret
.err:
    mov dword [rel ops_err],7
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; ops_run(rdi = graph, esi = B) -> eax 1 done | 0 timeout. The model has
; written the state block (token, position, B, start position) first.
; ---------------------------------------------------------------------------
ops_run:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12d,esi
    mov r13d,[rbx+GRA_NPATCH]
    mov r14d,[rbx+GRA_PATCH0]
.p: test r13d,r13d
    jz .go
    imul r15,r14,PR_SIZE
    lea rax,[rel g_patches]
    add r15,rax
    mov eax,[r15+PR_IDX]
    shl rax,8
    mov rdi,[rbx+GRA_CHAIN]
    add rdi,rax
    lea rsi,[r15+PR_OPA]
    mov edx,r12d
    lea rcx,[rel ops_ctx]
    mov rax,[r15+PR_ENTRY]
    call [rax+PE_SHAPE]
    inc r14d
    dec r13d
    jmp .p
.go:
    mov rax,[rel g_flag]
    mov qword [rax],0
    sfence
    mov rdi,[rbx+GRA_PB]
    mov esi,[rbx+GRA_PBDW]
    call fam_submit
    mov rdi,[rel g_flag]
    mov esi,1
    call fam_wait
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ops_flush() -> eax 1 | 0: every GPU cache invalidated after the code and
; the constant banks are written (once, after the last ops_end)
ops_flush:
    push rbx
    mov r8,[rel g_pbs]
    add r8,0x1000 - 0x200 - 64          ; the last pushbuffer slot
    mov r9,[rel g_sem]
    inc qword [rel g_seq]
    mov r10,[rel g_seq]
    xor ecx,ecx
    mov dword [r8+rcx*4],NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc ecx
    mov dword [r8+rcx*4],NVC7C0_INV_ALL_CACHES_VAL
    inc ecx
    mov dword [r8+rcx*4],NVM_HDR(1, NVC7C0_WAIT_FOR_IDLE, 1)
    inc ecx
    mov dword [r8+rcx*4],0
    inc ecx
    mov dword [r8+rcx*4],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    inc ecx
    mov [r8+rcx*4],r9d
    inc ecx
    mov rax,r9
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov [r8+rcx*4],r10d
    inc ecx
    mov rax,r10
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov dword [r8+rcx*4],NVC56F_SEM_EXEC_REL64
    inc ecx
    sfence
    mov rdi,r8
    mov esi,ecx
    call fam_submit
    mov rdi,[rel g_sem]
    mov rsi,[rel g_seq]
    call fam_wait
    pop rbx
    ret

section .data
align 4
ops_mode:       dd PM_FAST

section .bss
alignb 64
ops_ctx:        resb OC_SIZE
g_acts:         resb MAX_ACTS * AC_SIZE
alignb 16
e_opa:          resb OPA_SIZE
q_opa:          resb OPA_SIZE
g_patches:      resb MAX_PATCHES * PR_SIZE
alignb 8
g_cur:          resq 1
g_slots:        resq 1
g_chains:       resq 1
g_stage:        resq 1
g_sem:          resq 1
g_flag:         resq 1
g_pbs:          resq 1
g_seq:          resq 1
g_nslots:       resd 1
g_next:         resd 1
g_npb:          resd 1
g_npatch:       resd 1
g_nacts:        resd 1
g_own_q81:      resd 1
g_own_f16p:     resd 1
g_own_q8b:      resd 1
g_own_q8s:      resd 1
ops_err:        resd 1
