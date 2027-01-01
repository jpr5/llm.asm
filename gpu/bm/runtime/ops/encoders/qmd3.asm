; ============================================================================
; runtime/ops/encoders/qmd3.asm - the op runtime's NVIDIA encoder (QMD v3:
; Ampere GA10x, Ada AD10x). The recorder (runtime/ops/graph.asm) asks it for
; launch slots, the kernel pack's rows fill them (ops_qmd, then their
; argument writers), and a finished graph is one hardware chain: each launch
; starts when the one before it ends (DEPENDENT_QMD0), the last one releases
; a semaphore, and one pushbuffer submit runs the whole graph.
;
; Slots are written in host memory (QMD, then constant bank 0 at +256, 1 KiB
; each) and copied whole to a device pool of the same layout when the graph
; ends (BAR-mapped VRAM, write-combined stores), as the qwen35 engine does.
; Persistent graphs (decode, recorded once per regime) sit at the start of
; the pool; one dynamic graph (a prefill chunk, recorded per run) sits after
; them and is rewritten each time.
;
; The code images are the pack's (pack_images: start, end pairs), uploaded
; once. Interface (runtime/ops/README.md): enc_init, enc_upload_code,
; enc_kernel_va, enc_reset, enc_begin, enc_slot, ops_qmd, ops_qmd_x,
; enc_end, enc_run, enc_submit, enc_maybe_split, enc_flush.
;
; Profiling (a host that sets enc_prof_buf before enc_init; tieops
; TIE_PROF=PATH): every launch also releases its second semaphore with the
; GPU's timestamp when it ends (QMD RELEASE1, four words), each submit
; releases one from the channel when its first launch may start, and
; enc_run, once the graph is done, appends a record per launch to the
; host's buffer: the time from the launch before it (or its segment's
; start) to its end. With enc_prof_buf 0 nothing of this runs and the
; descriptors and pushbuffers are the same bytes.
; ============================================================================
bits 64
default rel

%include "ops.inc"
%include "nvrm_consts.inc"

%ifdef OPS_DRAFT
%define ENC_FORKS                       ; branches side by side (qmd3_forks.inc): with drafting's lanes, or
%elifdef OPS_LANES
%define ENC_FORKS                       ; ... by themselves (Blackwell: qmd3_dag.inc)
%endif

; QMD_V02 (scripts/gpu/ops_sm70.sh): the same encoder for Volta GV100 (QMD
; v02_02, kernels/sm70/dense's nvrm_consts.inc): compute class C3C0 and
; GPFIFO C36F have the methods below at the same offsets, but the signalling
; PCAS is SEND_SIGNALING_PCAS_B with INVALIDATE | SCHEDULE; the dependent
; QMD's pointer is DW15 and its link two bits of DW4; RELEASE0 is DW23-25
; with its enable in DW4 and one 32-bit word of payload (the tail's
; sequence: the control page's upper half stays 0); the version byte of DW18
; is 0x22. No profiling (its RELEASE1 layout is v3's).
%ifdef QMD_V02
%define NVC7C0_WAIT_FOR_IDLE            NVC3C0_WAIT_FOR_IDLE
%define NVC7C0_INV_SHADER_CACHES_NO_WFI NVC3C0_INV_SHADER_CACHES_NO_WFI
%define NVC7C0_INV_ALL_CACHES_VAL       NVC3C0_INV_ALL_CACHES_VAL
%define NVC7C0_INV_GLOBAL_DATA_VAL      NVC3C0_INV_GLOBAL_DATA_VAL
%define NVC7C0_INVALIDATE_SKED_CACHES   NVC3C0_INVALIDATE_SKED_CACHES
%define NVC7C0_SEND_PCAS_A              NVC3C0_SEND_PCAS_A
%define NVC7C0_SEND_SIGNALING_PCAS2_B   NVC3C0_SEND_SIGNALING_PCAS_B
%define NVC7C0_PCAS_PREFETCH_SCHEDULE   NVC3C0_PCAS_INVALIDATE_SCHEDULE
%define NVC56F_SEM_ADDR_LO              NVC36F_SEM_ADDR_LO
%define NVC56F_SEM_EXEC_REL64           NVC36F_SEM_EXEC_REL64
%define QMD_DEP0_MASK                   QMD_DW4_DEP_LINK
%define QMD_VERSION_BYTE                QMD_VERSION_V02_02
%else
%define QMD_VERSION_BYTE                0x30
%endif

%ifdef SASS_SM120
; SM120 (Blackwell, class CEC0) takes only QMD v05_00 (384 B): the slots are
; authored as v03 (QMD, constant bank 0 at +256) as on Ampere and Ada, and
; enc_end writes each one's v05 shadow at +1024 (qmd_to_v5, upstream's
; qmd_v5_table.inc); the chain links the shadows
%ifdef SASS_SM90
%include "qmd_v4_table.inc"             ; Hopper (class CBC0): the same with QMD v04_00, 384 B too
%else
%include "qmd_v5_table.inc"
%define QMD5_MAJOR      5
%define QMD5_REL0_ADDR  60              ; bytes: RELEASE_SEMAPHORE0_ADDR (bit 480, 40 wide)
%define QMD5_REL0_PAYLOAD 68            ; ... _PAYLOAD (bit 544)
%endif
%define SLOT_SHIFT      11
%define QMD5_OFF        1024
%else
%define SLOT_SHIFT      10
%endif
%define SLOT_BYTES      (1 << SLOT_SHIFT) ; 256 B QMD + 768 B constant bank 0 (+ v05)
; two graphs of a decode step stay recorded below DYN_SLOT0 (Qwen4-35B-A3B in exact
; mode: 1,705 launches each, and 2,543 for a chunk of 512)
%ifdef SASS_SM120
%define DYN_SLOTS       4096
%ifndef OPS_MTP
%define DYN_SLOT0       4096            ; dynamic graphs start here
%else
%define DYN_SLOT0       16384           ; ... or here, in a run that drafts: the passes of two tokens and of four (draft.inc)
%define SLOTS_AT_RUN
%endif
%define MAX_SLOTS       (DYN_SLOT0 + DYN_SLOTS)
%else
%ifdef OPS_DRAFT                        ; (and there, one of two tokens and one of four, draft.inc)
%define DYN_SLOT0       16384
%else
%define DYN_SLOT0       8192
%endif
%define MAX_SLOTS       (DYN_SLOT0 + 8192)
%endif
%ifndef SLOTS_AT_RUN
%define DYN_AT          DYN_SLOT0
%define SLOTS_AT        MAX_SLOTS
%else
%define DYN_AT          dword [rel g_dyn_at]    ; (enc_init)
%define SLOTS_AT        dword [rel g_slots_at]
%endif
%define PF_DECODE       8192            ; default program prefetch per launch
%define PF_BATCH        16384           ; (the most: ops_qmd_x)
%define CODE_ROOM       (PF_BATCH + 4096) ; behind each code image: a GPU stops with Xid 31 where it fetches
                                        ; ahead and nothing is mapped
%define SM_REGS         65536           ; what an SM has for a launch's threads, each one's rounded up to eight:
%ifdef SASS_SM120                       ; a launch that wants more ends with Xid 13 (docs/GPU-OPS.md)
%define OWN_REGS        2               ; what the card adds to each thread's (qmd_to_v5).  Hopper (SASS_SM90) has the
                                        ; same two numbers: 64K registers by NVIDIA's Hopper tuning guide, and ptxas
                                        ; counts two for each thread beside those its program names.  No card has said so
%else
%define OWN_REGS        0
%endif
%define CFG_DEFAULT     9               ; 32 KiB shared / 96 KiB L1
%define CFG_BATCH       17              ; 64 KiB shared in batched graphs
%define ALLOC_SYS       (1 | 2 | 8)     ; GPU_ALLOC_SYSMEM | CPU | LOW_VA
%define ALLOC_BARVRAM   (2 | 8 | 16)    ; CPU-mapped VRAM (BAR1)

; profiling: stamps (16 bytes: payload, 0, timestamp) per slot at the end of
; its launch, then one per slot at the start of a segment that begins there;
; the host's buffer: per slot u32 kernel CPU address, u32 op, then records
; of PROF_REC bytes: u32 kernel, u16 op, u8 graph (kind | dynamic << 1), u8
; 1 at a segment's first launch, u32 ns, u32 graph run
%define PROF_META       (MAX_SLOTS * 8)
%define PROF_REC        16
%define REL1_FOURW      (1 << 23)       ; RELEASE1 ENABLE, STRUCTURE_SIZE four words
%define SEM_EXEC_REL_TS 0x03100001      ; channel semaphore: release, WFI, 64-bit, timestamp

; graph record (the runtime owns the storage, 64 bytes)
%define GRA_KIND        0
%define GRA_N           4
%define GRA_SLOT0       8
%define GRA_DYN         12
%define GRA_ROOT        16              ; device VA of the first QMD
%define GRA_INVALL      24              ; u32 1: next run invalidates every cache
%define GRA_WFI         28              ; u16 1: a segment of it is in flight (its
                                        ; next submit waits for idle first);
                                        ; +30 u16 1: split already
%define GRA_TAIL        32              ; u64 host address of the last QMD
%define GRA_ARMED       40              ; u32 1: run by fam_turn (enc_run)
%define GRA_LANES       44              ; u32 1: two lanes, submitted by ln_submit (qmd3_lanes.inc),
                                        ; 2: branches, by fk_submit (qmd3_forks.inc), 3: requests
                                        ; side by side, by side_submit (qmd3_side.inc)

%define MAX_IMAGES      8

extern ops_lost, ops_err, ops_while
%ifdef SLOTS_AT_RUN
extern dr_on
%endif
extern pack_images, pack_images_end
extern fam_alloc, fam_dma, fam_submit, fam_wait, fam_qmd, fam_send, ops_ctx, ops_short

global g_fam_arm, g_fam_turn
global enc_init, enc_upload_code, enc_kernel_va, enc_reset, enc_begin, enc_slot
global ops_qmd, ops_qmd_x, enc_end, enc_run, enc_flush, enc_cur_graph
global enc_row_cfg, enc_row_pf, enc_forget, enc_split_at, enc_maybe_split, enc_submit, enc_quiet
global enc_row_op, enc_prof_buf, enc_prof_cap, enc_prof_n, enc_prof_meta

section .text

; enc_init(rsi = staging VA) -> rax 0 | -1: the control page (pushbuffers,
; semaphore) in coherent system memory, the device pool in BAR VRAM
enc_init:
    push rbx
    mov [rel g_stage],rsi
    mov edi,1 << 20
    mov esi,ALLOC_SYS
    call fam_alloc
    test rax,rax
    jz .fail
    mov [rel g_ctrl],rax
%ifdef SLOTS_AT_RUN
    mov eax,4096
    mov ecx,DYN_SLOT0
    cmp dword [rel dr_on],0
    cmovne eax,ecx
    mov [rel g_dyn_at],eax
    add eax,DYN_SLOTS
    mov [rel g_slots_at],eax
    shl eax,SLOT_SHIFT
    mov edi,eax
%else
    mov edi,MAX_SLOTS * SLOT_BYTES
%endif
    mov esi,ALLOC_BARVRAM
    call fam_alloc
    test rax,rax
    jz .fail
    mov [rel g_pool],rax
    mov dword [rel g_next],0
    mov qword [rel g_seq],0
    cmp qword [rel enc_prof_buf],0
    je .noprof
%ifdef QMD_V02
    jmp .noprof                         ; (no profiling on v02_02)
%endif
    mov edi,MAX_SLOTS * 32              ; end stamps, then segment start stamps
    mov esi,ALLOC_SYS
    call fam_alloc
    test rax,rax
    jz .fail
    mov [rel g_stamps],rax
.noprof:
    xor eax,eax
    pop rbx
    ret
.fail:
    mov rax,-1
    pop rbx
    ret

; enc_upload_code() -> rax 0 | -1: the pack's code images to device memory
; (a QMD prefetch may read past a kernel's end: each copy has CODE_ROOM behind it)
enc_upload_code:
    push rbx
    push r12
    sub rsp,8
    lea rbx,[rel pack_images]
    xor r12d,r12d
.img:
    lea rax,[rel pack_images_end]
    cmp rbx,rax
    jae .ok
    cmp r12d,MAX_IMAGES
    jae .fail
    mov rdi,[rbx]
    mov rsi,[rbx+8]
    call .up
    test rax,rax
    jz .fail
    lea rcx,[rel g_img_va]
    mov [rcx+r12*8],rax
    inc r12d
    add rbx,16
    jmp .img
.ok:
    xor eax,eax
    jmp .r
.fail:
    mov rax,-1
.r: add rsp,8
    pop r12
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
    lea rdi,[r13+CODE_ROOM]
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

; enc_kernel_va(rdi = kernel CPU address) -> rax = device VA (0: unknown)
enc_kernel_va:
    lea rdx,[rel pack_images]
    xor ecx,ecx
.l: lea rax,[rel pack_images_end]
    cmp rdx,rax
    jae .no
    cmp rdi,[rdx]
    jb .n
    cmp rdi,[rdx+8]
    jae .n
    mov rax,rdi
    sub rax,[rdx]
    lea r8,[rel g_img_va]
    add rax,[r8+rcx*8]
    ret
.n: add rdx,16
    inc ecx
    jmp .l
.no:
    xor eax,eax
    ret

; enc_reset(): the persistent graphs are recorded again from the pool's start
enc_reset:
    mov dword [rel g_next],0
%ifdef OPS_DRAFT
    mov dword [rel g_fk_next],0
%endif
    ret

; enc_begin(rdi = graph record, esi = GK_*, edx = 1 dynamic | 0 persistent)
enc_begin:
    mov [rel g_cur],rdi
    mov [rdi+GRA_KIND],esi
    mov [rdi+GRA_DYN],edx
    mov dword [rdi+GRA_N],0
    mov dword [rdi+GRA_WFI],0
%ifdef ENC_FORKS
    mov dword [rdi+GRA_LANES],0
    mov dword [rel enc_lane],0
    mov dword [rel enc_forks],0
%endif
    mov eax,DYN_AT
    test edx,edx
    jnz .s
    mov eax,[rel g_next]
.s: mov [rdi+GRA_SLOT0],eax
    mov [rel g_cur_next],eax
    ret

; enc_slot(edi = count) -> rax = host QMD of the first (0: out of slots);
; constant bank 0 at +256, the next slot at +SLOT_BYTES
enc_slot:
    mov rcx,[rel g_cur]
    mov eax,[rel g_cur_next]
    lea edx,[rax+rdi]
    cmp dword [rcx+GRA_DYN],0
    jne .dyn
    cmp edx,DYN_AT
    ja .full
    jmp .ok
.dyn:
    cmp edx,SLOTS_AT
    ja .full
.ok:
    mov [rel g_cur_next],edx
    add [rcx+GRA_N],edi
%ifdef ENC_FORKS
    lea rcx,[rel g_slot_lane]           ; (qmd3_forks.inc)
    push rax
    mov dl,[rel enc_lane]
.ln:
    mov [rcx+rax],dl
    inc eax
    cmp eax,[rel g_cur_next]
    jb .ln
    pop rax
%endif
    imul rax,rax,SLOT_BYTES
    lea rcx,[rel g_host]
    add rax,rcx
    ret
.full:
    xor eax,eax
    ret

; ops_qmd(rdi = host QMD, rsi = kernel CPU address, edx = regs, ecx = shared
; bytes, r8d = threads) -> rax 0 | -1 (a kernel that no image has, or more registers
; than an SM's: ops_short 6, 14 fail the call, also where a row's further launch is asked for): a launch descriptor with the current
; row's carveout and prefetch (enc_row_cfg / enc_row_pf, 0: the graph's
; defaults). ops_qmd_x takes them in r9d / r10d. Grid (1, 1, 1).
ops_qmd:
    mov r9d,[rel enc_row_cfg]
    mov r10d,[rel enc_row_pf]
ops_qmd_x:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov [rsp],rsi                       ; the kernel (a profile's record)
    mov rbx,rdi
    mov r12d,edx
    mov r13d,ecx
    mov r14d,r8d
    mov r15d,r9d
    mov ebp,r10d
    lea eax,[rdx+OWN_REGS+7]
    and eax,~7
    imul eax,r8d
    cmp eax,SM_REGS
    ja .many
    mov rcx,[rel g_cur]
    test r15d,r15d
    jnz .cfg
    mov r15d,CFG_DEFAULT
    cmp dword [rcx+GRA_KIND],GK_BATCH
    jne .cfg
    mov r15d,CFG_BATCH
.cfg:
    test ebp,ebp
    jnz .pf
    mov ebp,PF_DECODE
    cmp dword [rcx+GRA_KIND],GK_BATCH
    jne .pf
    mov ebp,PF_BATCH
.pf:
    cmp ebp,PF_BATCH                    ; never past the room behind the image
    jbe .pf_ok
    mov ebp,PF_BATCH
.pf_ok:
    mov rdi,rsi
    call enc_kernel_va
    test rax,rax
    jz .bad
    mov rsi,rax
    mov rdi,rbx
    mov edx,ebp
    lea r10,[rbx+256]                   ; the constant bank (host)
    call dev_of
    mov rcx,rax                         ; its device VA
    mov r8d,r12d
    mov r9d,r13d
    call fam_qmd
    mov eax,r14d
    shl eax,16
    or eax,QMD_VERSION_BYTE
    mov [rbx+18*4],eax
    cmp r15d,CFG_DEFAULT
    je .cfg_done
    mov eax,[rbx+17*4]
    and eax,~(0x3f << 18)
    mov ecx,r15d
    shl ecx,18
    or eax,ecx
    mov [rbx+17*4],eax
    mov eax,[rbx+20*4]
    and eax,~(0x3f << 17)
    mov ecx,r15d
    shl ecx,17
    or eax,ecx
    mov [rbx+20*4],eax
.cfg_done:
%ifdef OPS_MTP
    mov rcx,rbx                         ; the slot's op (qmd3_lanes.inc)
    lea rdx,[rel g_host]
    sub rcx,rdx
    shr rcx,SLOT_SHIFT
    lea rdx,[rel g_slot_op]
    mov eax,[rel enc_row_op]
    mov [rdx+rcx],al
%endif
    ; constant bank 0 at its device address; a dynamic graph's banks change
    ; between runs: INVALIDATE (bit 18 of its size word)
    lea r10,[rbx+256]
    call dev_of
    mov [rbx+32*4],eax
    shr rax,32
    and eax,0x1ffff
    or eax,(0x30 << 19)
    mov rcx,[rel g_cur]
    cmp dword [rcx+GRA_DYN],0
    je .noinv
    or eax,(1 << 18)
.noinv:
    mov [rbx+33*4],eax
    mov rax,[rel g_stamps]
    test rax,rax
    jz .done
    ; profiling: RELEASE1 writes the launch's end time to its slot's stamp;
    ; the slot's kernel and op for the record
    mov rcx,rbx
    lea rdx,[rel g_host]
    sub rcx,rdx
    shr rcx,SLOT_SHIFT                  ; slot
    mov rdx,rcx
    shl rdx,4
    add rax,rdx
    mov [rbx+28*4],eax
    shr rax,32
    and eax,0xff
    or eax,REL1_FOURW
    mov [rbx+29*4],eax
    mov [rbx+30*4],ecx
    mov dword [rbx+31*4],0
    mov rdx,[rel enc_prof_buf]
    mov rax,[rsp]
    mov [rdx+rcx*8],eax
    mov eax,[rel enc_row_op]
    mov [rdx+rcx*8+4],eax
.done:
    xor eax,eax
    jmp .ret
.many:
    mov dword [rel ops_short],14
    jmp .no
.bad:
    mov dword [rel ops_short],6
.no:
    mov rax,-1
.ret:
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; dev_of(r10 = host address in the slots) -> rax = device address
dev_of:
    lea rax,[rel g_host]
    neg rax
    add rax,r10
    add rax,[rel g_pool]
    ret

; grids(rbx = the graph being recorded) -> CF set: a launch of it has more workgroups in y or z than the 16 bits that a card reads
; of each (x has 32): it would run the rest of a division by 65,536 of them, or none, and say nothing (ops_err 16).  Whoever has more rows
; puts them into x, or starts several launches.  Keeps all but rax, rcx, rdx
grids:
    mov ecx,[rbx+GRA_N]
    mov eax,[rbx+GRA_SLOT0]
    imul rax,rax,SLOT_BYTES
    lea rdx,[rel g_host]
    add rdx,rax
.l: sub ecx,1
    jb .ok
    mov eax,[rdx+13*4]
    cmp eax,[rel enc_grid_max]
    ja .no
    mov eax,[rdx+14*4]
    add rdx,SLOT_BYTES
    cmp eax,[rel enc_grid_max]
    jbe .l
.no:
    mov dword [rel ops_err],16
    stc
    ret
.ok:
    clc
    ret

; enc_end() -> rax 0 | -1: the chain linked, its tail releasing the
; semaphore, the slots copied to the device pool
enc_end:
    cmp dword [rel ops_lost],0          ; (the GPU may still read that memory: enc_submit, too)
    je .go
    mov rax,-1
    ret
.go:
    push rbx
    push r12
    push r13
    mov rbx,[rel g_cur]
    call grids
    mov rax,-1
    jc .r
    mov eax,[rbx+GRA_N]
    test eax,eax
    jz .ok
%ifdef OPS_SLOTS
    cmp dword [rel enc_side],0          ; requests side by side (qmd3_side.inc)
    je .no_side
    cmp dword [rel enc_forks],0
    je .no_side
    call enc_end_side
    jmp .r
.no_side:
%endif
    cmp dword [rbx+GRA_DYN],0
    jne .linked
%ifdef ENC_FORKS
    cmp dword [rel enc_forks],0
    je .chain
    call enc_end_forks
    jmp .r
.chain:
%endif
    mov eax,[rel g_cur_next]
    mov [rel g_next],eax
.linked:
    mov r12d,[rbx+GRA_SLOT0]
    imul r12,r12,SLOT_BYTES
    lea rax,[rel g_host]
    add r12,rax                         ; first host slot
    mov r10,r12
    call dev_of
    mov [rbx+GRA_ROOT],rax
    mov r13d,[rbx+GRA_N]
    mov rdi,r12
.lk:
    dec r13d
    jz .tail
    lea r10,[rdi+SLOT_BYTES]
    call dev_of
    shr rax,8
    mov [rdi+QMD_DEP0_PTR_OFF],eax
    and dword [rdi+QMD_DEP0_CTRL_OFF],~QMD_DEP0_MASK
    or dword [rdi+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
    add rdi,SLOT_BYTES
    jmp .lk
.tail:
    and dword [rdi+QMD_DEP0_CTRL_OFF],~QMD_DEP0_MASK
    mov dword [rdi+11*4],QMD_DW11_SYSMEMBAR
    mov rax,[rel g_ctrl]
    add rax,0x2000
%ifdef QMD_V02
    or dword [rdi+4*4],QMD_DW4_REL0_EN
    mov [rdi+QMD_REL0_ADDR_LO_OFF],eax
    shr rax,32
    and eax,0xff
    or eax,QMD_REL0_STRUCT_1W
    mov [rdi+QMD_REL0_ADDR_HI_OFF],eax
    mov dword [rdi+QMD_REL0_PAYLOAD_OFF],0
%else
    mov [rdi+24*4],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rdi+25*4],eax
    mov qword [rdi+26*4],0
%endif
    mov [rbx+GRA_TAIL],rdi
%ifdef SASS_SM120
    ; each slot's v05 shadow; DEP0 moves to the next slot's shadow
    mov rdi,r12
    mov r13d,[rbx+GRA_N]
.v5:
    call qmd_to_v5
    add rdi,SLOT_BYTES
    dec r13d
    jnz .v5
    add qword [rbx+GRA_ROOT],QMD5_OFF
%endif
    ; to the device pool
    mov r10,r12
    call dev_of
    mov rdi,rax
    mov rsi,r12
    mov edx,[rbx+GRA_N]
    shl rdx,SLOT_SHIFT
    push rax
    push rdx
    call stream
    pop rsi
    pop rdi
    call fam_send
    mov dword [rbx+GRA_INVALL],1
    mov dword [rbx+GRA_ARMED],0
.ok:
    xor eax,eax
.r:
    pop r13
    pop r12
    pop rbx
    ret

; stream(rdi = dst, rsi = src, rdx = bytes): write-combined copy
stream:
    mov rcx,rdx
    shr rcx,6
    jz .t
.l: movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rsi+32]
    movdqu xmm3,[rsi+48]
    movntdq [rdi],xmm0
    movntdq [rdi+16],xmm1
    movntdq [rdi+32],xmm2
    movntdq [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .l
.t: mov rcx,rdx
    and ecx,63
    rep movsb
    sfence
    ret

; enc_run(rdi = graph) -> eax 1 done | 0 timeout: enc_submit, what the host has to do meanwhile (ops_while), then the
; wait for its tail (and so for every segment before it)
enc_run:
    cmp qword [rel g_stamps],0
%ifdef ENC_FORKS
    je .plain
    cmp dword [rdi+GRA_LANES],0         ; (no launch of a lane has a launch before it that
    je .prof                            ; its time could count from)
.plain:
%else
    jne .prof
%endif
%ifdef SASS_SM120
    cmp qword [rel g_fam_turn],0        ; a persistent graph, once it has run
    je .own                             ; (GRA_INVALL), as one turn of a fixed
    cmp dword [rdi+GRA_DYN],0           ; schedule: gpu/bm/cc
    jne .own
    cmp dword [rdi+GRA_INVALL],0
    je enc_turn
.own:
%endif
    call enc_submit
    call .while
    mov rdi,[rel g_ctrl]
    add rdi,0x2000
    mov rsi,[rel g_seq]
    jmp fam_wait
.while:
    cmp qword [rel ops_while],0
    je .none
    jmp [rel ops_while]
.none:
    ret
.prof:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rdi
    call enc_submit
    call .while
    mov rdi,[rel g_ctrl]
    add rdi,0x2000
    mov rsi,[rel g_seq]
    call fam_wait
    mov r12d,eax
    mov rdi,rbx
    call prof_collect
    mov eax,r12d
    add rsp,8
    pop r12
    pop rbx
    ret

; prof_collect(rdi = graph, done): a record per launch of its last run to
; the host's buffer (as long as it has room)
prof_collect:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov rbx,rdi
    mov eax,[rbx+GRA_N]
    test eax,eax
    jz .r
    mov r12d,[rbx+GRA_SLOT0]            ; the last segment's first slot
    lea r13d,[r12+rax]                  ; end
    mov r14d,r12d                       ; the graph's first slot
    cmp dword [rbx+GRA_DYN],0
    je .first
    mov r14d,DYN_AT
.first:
    mov r15,[rel g_stamps]
    ; the tail's own stamp may land after the done semaphore
    lea eax,[r13-1]
    shl eax,4
    mov ecx,1 << 24
.spin:
    cmp qword [r15+rax+8],0
    jne .go
    pause
    dec ecx
    jnz .spin
.go:
    mov ebp,[rbx+GRA_KIND]
    mov eax,[rbx+GRA_DYN]
    and eax,1
    shl eax,1
    or ebp,eax                          ; graph byte
    mov r8,[rel enc_prof_buf]
    mov r9d,r14d                        ; slot
.l: cmp r9d,r13d
    jae .done
    mov rax,[rel enc_prof_n]
    cmp rax,[rel enc_prof_cap]
    jae .done
    shl rax,4
    lea r10,[r8+rax+PROF_META]          ; the record
    mov eax,r9d
    shl eax,4
    mov r11,[r15+rax+8]                 ; end
    xor edx,edx                         ; segment start?
    cmp r9d,r14d
    je .seg
    cmp r9d,r12d
    je .seg
    mov rcx,[r15+rax-16+8]              ; the launch before it ended
    jmp .dur
.seg:
    mov rcx,[r15+rax+MAX_SLOTS * 16 + 8]
    mov edx,1
.dur:
    sub r11,rcx
    jae .pos
    xor r11d,r11d
.pos:
    mov ecx,0xffffffff
    cmp r11,rcx
    cmova r11,rcx
    mov eax,[r8+r9*8]
    mov [r10],eax
    mov eax,[r8+r9*8+4]
    mov [r10+4],ax
    mov [r10+6],bpl
    mov [r10+7],dl
    mov [r10+8],r11d
    mov eax,[rel g_prof_run]
    mov [r10+12],eax
    inc qword [rel enc_prof_n]
    inc r9d
    jmp .l
.done:
    inc dword [rel g_prof_run]
.r: pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; enc_submit(rdi = graph): the tail's release value patched, one pushbuffer:
; wait for idle when a segment of the graph is in flight, invalidate (every
; cache for a dynamic graph or the first run of a persistent one, else
; global data), the scheduler's QMD cache, the root. Does not wait. Nothing for
; a graph whose last launch was the one that enc_maybe_split sent.
enc_submit:
    cmp dword [rel ops_lost],0
    je .go
    ret
.go:
    cmp dword [rdi+GRA_N],0
    je .empty
%ifdef OPS_SLOTS
    cmp dword [rdi+GRA_LANES],3
    je side_submit
%endif
%ifdef OPS_MTP
    cmp dword [rdi+GRA_LANES],1
    je ln_submit
%ifdef OPS_DRAFT
    cmp dword [rdi+GRA_LANES],1
    ja fk_submit
%endif
%endif
    push rbx
    push r12
    mov rbx,rdi
    inc qword [rel g_seq]
    ; the tail in the device pool: its release payload
    mov r10,[rbx+GRA_TAIL]
    call dev_of
    mov rcx,[rel g_seq]
%ifdef QMD_V02
    mov [rax+QMD_REL0_PAYLOAD_OFF],ecx
%elifdef SASS_SM120
    mov [rax+QMD5_OFF+QMD5_REL0_PAYLOAD],rcx
    lea rdi,[rax+QMD5_OFF+64]
    mov esi,32
    call fam_send
%else
    mov [rax+26*4],rcx
%endif
    sfence
    mov edi,[rel g_pbn]                 ; a pushbuffer of its own (the GPU may
    inc dword [rel g_pbn]               ; not have read the one before)
    and edi,7
    shl edi,8
    add rdi,[rel g_ctrl]
    add rdi,0x1000
    xor ecx,ecx
    cmp word [rbx+GRA_WFI],0
    je .nowfi
    mov word [rbx+GRA_WFI],0
    mov dword [rdi],NVM_HDR(1, NVC7C0_WAIT_FOR_IDLE, 1)
    mov dword [rdi+4],0
    mov ecx,8
.nowfi:
    mov r12,[rel g_stamps]
    test r12,r12
    jz .noprof
    ; profiling: the segment's end stamps cleared (enc_run waits for its
    ; last), and the channel's release, once what came before is idle, of
    ; the time its first launch may start
    push rdi
    push rcx
    mov eax,[rbx+GRA_SLOT0]
    shl eax,4
    lea rdi,[r12+rax]
    mov ecx,[rbx+GRA_N]
    shl ecx,1
    xor eax,eax
    rep stosq
    pop rcx
    pop rdi
    mov eax,[rbx+GRA_SLOT0]
    shl eax,4
    lea r12,[r12+rax+MAX_SLOTS * 16]
    mov dword [rdi+rcx],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    mov [rdi+rcx+4],r12d
    shr r12,32
    mov [rdi+rcx+8],r12d
    mov eax,[rbx+GRA_SLOT0]
    mov [rdi+rcx+12],eax
    mov dword [rdi+rcx+16],0
    mov dword [rdi+rcx+20],SEM_EXEC_REL_TS
    add ecx,24
.noprof:
    mov dword [rdi+rcx],NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov eax,NVC7C0_INV_GLOBAL_DATA_VAL
    cmp dword [rbx+GRA_DYN],0
    jne .all
    cmp dword [rbx+GRA_INVALL],0
    je .inv
    mov dword [rbx+GRA_INVALL],0
.all:
    mov eax,NVC7C0_INV_ALL_CACHES_VAL
.inv:
    mov [rdi+rcx+4],eax
    mov dword [rdi+rcx+8],NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    mov dword [rdi+rcx+12],0
    mov dword [rdi+rcx+16],NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    mov rax,[rbx+GRA_ROOT]
    shr rax,8
    mov [rdi+rcx+20],eax
    mov dword [rdi+rcx+24],NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    mov dword [rdi+rcx+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    lea esi,[rcx+32]
    shr esi,2
    call fam_submit
    pop r12
    pop rbx
.empty:
    ret

%ifdef SASS_SM120
; enc_turn(rdi = graph) -> eax 1 done | 0 timeout: the graph run by a host
; that has its start laid out on the GPU: only the state block goes in, and it
; comes back with the token (fam_turn). fam_arm lays it out, again after any
; other submit. The tail then sets a word of its own to 1, which the host
; clears.
enc_turn:
    push rbx
    mov rbx,rdi
    cmp dword [rbx+GRA_ARMED],0
    je .arm
    call [rel g_fam_turn]
    cmp eax,2                           ; no longer laid out
    jne .r
.arm:
    mov r10,[rbx+GRA_TAIL]
    call dev_of
    lea rdi,[rax+QMD5_OFF]
    mov rcx,[rel g_ctrl]
    add rcx,0x2040
    mov [rdi+QMD5_REL0_ADDR],ecx
    shr rcx,32
    mov [rdi+QMD5_REL0_ADDR+4],cl
    mov qword [rdi+QMD5_REL0_PAYLOAD],1
    add rdi,32
    mov esi,64
    call fam_send
    mov rdi,[rel g_ctrl]                ; a pushbuffer that stays
    add rdi,0x1800
    mov dword [rdi],NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov dword [rdi+4],NVC7C0_INV_GLOBAL_DATA_VAL
    mov dword [rdi+8],NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    mov dword [rdi+12],0
    mov dword [rdi+16],NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    mov rax,[rbx+GRA_ROOT]
    shr rax,8
    mov [rdi+20],eax
    mov dword [rdi+24],NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    mov dword [rdi+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    mov esi,8
    mov rdx,[rel ops_ctx+OC_STATE]
    mov rcx,[rel g_ctrl]
    add rcx,0x2040
    call [rel g_fam_arm]                ; (pushbuffer, dwords, state, done)
    test eax,eax
    jz .r
    mov dword [rbx+GRA_ARMED],1
    call [rel g_fam_turn]
.r: pop rbx
    ret

; qmd_to_v5(rdi = a host slot): its v03 QMD's fields to the v05 layout at
; +QMD5_OFF (upstream's gpu_qmd_to_v5 on cached memory): MAJOR 5, GRID_CTA,
; two more registers (SM120 keeps two per thread), and DEPENDENT_QMD0 to the
; next slot's shadow. Keeps rdi
qmd_to_v5:
    lea r8,[rdi+QMD5_OFF]
    push rdi
    mov rdi,r8
    xor eax,eax
    mov ecx,QMD5_SIZE / 8
    rep stosq
    pop rdi
    push rbx
    lea r9,[rel qmd5_rows]
    mov r10d,QMD5_ROWS
.row:
    movzx eax,word [r9]                 ; src bit
    movzx edx,word [r9+2]               ; dst bit
    mov ecx,eax
    shr ecx,3
    mov r11,[rdi+rcx]
    mov ecx,eax
    and ecx,7
    shr r11,cl
    movzx ecx,byte [r9+4]               ; width
    mov eax,1
    shl rax,cl
    dec rax
    and r11,rax
    movzx ecx,byte [r9+5]               ; shift
    shr r11,cl
    mov ecx,edx
    and ecx,7
    shl r11,cl
    shr edx,3
    or [r8+rdx],r11
    add r9,6
    dec r10d
    jnz .row
    or qword [r8+(QMD5_MAJOR_BIT >> 3)],(QMD5_MAJOR << (QMD5_MAJOR_BIT & 7))
    or qword [r8+(QMD5_TYPE_BIT >> 3)],(2 << (QMD5_TYPE_BIT & 7))
    movzx eax,word [r8+(QMD5_REGS_BIT >> 3)]
    mov ecx,eax
    and eax,0x1ff
    add eax,OWN_REGS
    cmp eax,255
    jbe .regs
    mov eax,255
.regs:
    and ecx,~0x1ff
    or ecx,eax
    mov [r8+(QMD5_REGS_BIT >> 3)],cx
    test byte [rdi+QMD_DEP0_CTRL_OFF],1
    jz .done
    add dword [r8+(QMD5_DEP0_PTR_BIT >> 3)],QMD5_OFF >> 8
.done:
    pop rbx
    ret
%endif

; enc_forget(): the slots as they were at the start: a launch has only as many arguments as its kernel takes, and behind them stands what
; the graph before had there (prompt_check.inc records many that never run).  When none is recorded that still counts
enc_forget:
    lea rdi,[rel g_host]
    mov ecx,MAX_SLOTS * SLOT_BYTES / 8
    xor eax,eax
    rep stosq
    ret

; enc_quiet() -> eax 1 | 0: everything that was submitted has ended (a segment of a graph that could not be made whole, too)
enc_quiet:
    mov rdi,[rel g_ctrl]
    test rdi,rdi
    jz .y
    add rdi,0x2000
    mov rsi,[rel g_seq]
    cmp [rdi],rsi
    jb fam_wait
.y: mov eax,1
    ret

; enc_maybe_split(): when the dynamic graph being recorded holds
; enc_split_at launches and was not split yet, its launches so far go to the
; GPU as one segment and recording goes on into a second one, which waits
; for the first: the GPU runs while the host records the rest.  -> eax 0 | -1: there was no room to lay it out
enc_maybe_split:
    mov eax,[rel enc_split_at]
    test eax,eax
    jz .r
    mov rcx,[rel g_cur]
    cmp dword [rcx+GRA_DYN],0
    je .r
    cmp word [rcx+GRA_WFI+2],0
    jne .r
    cmp [rcx+GRA_N],eax
    jb .r
    push rbx
    mov rbx,rcx
    mov word [rbx+GRA_WFI+2],1
%ifdef OPS_SLOTS
    mov eax,[rel g_cur_next]            ; its last launch as it is without the segment's end (enc_again)
    dec eax
    imul rax,rax,SLOT_BYTES
    lea rcx,[rel g_host]
    add rax,rcx
    mov [rel g_seam],rax
    mov ecx,[rax+11*4]
    mov [rel g_seam_dw],ecx
%endif
    call enc_end
    test rax,rax
    jnz .no
    mov rdi,rbx
    call enc_submit
    mov eax,[rel g_cur_next]
    mov [rbx+GRA_SLOT0],eax
    mov dword [rbx+GRA_N],0
    mov word [rbx+GRA_WFI],1
    pop rbx
.r: xor eax,eax
    ret
.no:                                    ; (it isn't laid out: not submitted)
    pop rbx
    mov eax,-1
    ret

%ifdef OPS_SLOTS
; enc_again(rdi = a dynamic graph that has run, and no other was recorded since) -> rax 0 | -1: made one
; chain when it was run in two segments, so that enc_run runs all of it again
enc_again:
    cmp word [rdi+GRA_WFI+2],0
    jne .two
    xor eax,eax
    ret
.two:
    push rbx
    mov rbx,rdi
    mov [rel g_cur],rbx
    mov word [rbx+GRA_WFI+2],0
    xor eax,eax                         ; side by side, as it was laid out: a decode graph recorded since has cleared this
    cmp dword [rbx+GRA_LANES],3
    sete al
    mov [rel enc_forks],eax
    mov eax,[rbx+GRA_SLOT0]
    add eax,[rbx+GRA_N]
    sub eax,DYN_AT
    mov [rbx+GRA_N],eax
%ifdef SLOTS_AT_RUN
    mov eax,DYN_AT
    mov [rbx+GRA_SLOT0],eax
%else
    mov dword [rbx+GRA_SLOT0],DYN_SLOT0
%endif
    mov rcx,[rel g_seam]                ; the first segment's end is a launch like the others again
    mov eax,[rel g_seam_dw]
    mov [rcx+11*4],eax
    mov dword [rcx+24*4],0
    mov dword [rcx+25*4],0
    mov qword [rcx+26*4],0
    call enc_end
    pop rbx
    ret
%endif

; enc_flush() -> eax 1 | 0: every GPU cache invalidated after the code is
; written (once, after the first graphs)
enc_flush:
    push rbx
    mov r8,[rel g_ctrl]
    add r8,0x3000
    mov r9,[rel g_ctrl]
    add r9,0x2000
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
    mov rdi,[rel g_ctrl]
    add rdi,0x2000
    mov rsi,[rel g_seq]
    call fam_wait
    pop rbx
    ret

%ifdef OPS_MTP
%include "encoders/qmd3_lanes.inc"
%endif
%ifdef OPS_DRAFT
%include "encoders/qmd3_forks.inc"
%elifdef ENC_FORKS
%include "encoders/qmd3_dag.inc"
%endif
%ifdef OPS_SLOTS
%include "encoders/qmd3_side.inc"
%endif

enc_cur_graph:
    mov rax,[rel g_cur]
    ret

section .data
%ifdef SLOTS_AT_RUN
align 4, db 0
g_dyn_at:       dd DYN_SLOT0            ; a run that drafts; enc_init sets them
g_slots_at:     dd MAX_SLOTS
%endif
align 4
enc_grid_max:   dd 65535                ; (test_weights_apart.py writes another into a copy of the program)
enc_split_at:   dd 24                   ; launches of a dynamic graph's first segment (0: none)
enc_row_cfg:    dd 0
enc_row_pf:     dd 0
enc_row_op:     dd 0                    ; the op of the row being written (a profile's record)
%ifdef ENC_FORKS
global enc_lane, enc_forks
global dev_of
enc_lane:       dd 0                    ; the lane of the launches asked for from now on
enc_forks:      dd 0                    ; 1: the graph being recorded has branches
%ifdef OPS_SLOTS
global enc_side
enc_side:       dd 0                    ; 1: ... which are requests', side by side (slots.inc)
%endif
%endif
align 8
enc_prof_meta:  dq PROF_META            ; the host's buffer: where its records begin

section .bss
alignb 8
enc_prof_buf:   resq 1                  ; the host's profile buffer (0: no profiling)
enc_prof_cap:   resq 1                  ; its records
enc_prof_n:     resq 1                  ; records written
section .data                           ; what is called through lies in front of every buffer
align 8
g_fam_arm:      dq 0                    ; gpu/bm/cc: cc_arm, cc_turn (else 0)
g_fam_turn:     dq 0
section .bss
alignb 8
g_stamps:       resq 1
g_prof_run:     resd 1
%ifdef OPS_SLOTS
global enc_again
g_seam:         resq 1                  ; the first segment's last launch, and its word 11
g_seam_dw:      resd 1
%endif
alignb 64
g_host:         resb MAX_SLOTS * SLOT_BYTES
alignb 8
g_cur:          resq 1
g_img_va:       resq MAX_IMAGES         ; the device copies of pack_images
g_ctrl:         resq 1
g_pool:         resq 1
g_stage:        resq 1
g_seq:          resq 1
g_pbn:          resd 1                  ; pushbuffers submitted (their ring slot)
g_next:         resd 1
g_cur_next:     resd 1
