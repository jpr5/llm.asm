; ============================================================================
; gpu/amd/dispatch.inc -- running a kernel on the compute queue: the kernel's
; 64-byte descriptor (the AMDGPUUsage layout upstream's kernels carry: rsrc1,
; rsrc2, rsrc3, code entry, LDS bytes) becomes PM4: the shader registers
; (SET_SH_REG), the kernel argument pointer in user SGPRs 0-1, one
; DISPATCH_DIRECT, and a RELEASE_MEM fence after the caches are written back.
; This is the queue form the CP's own AQL path reaches too; a PM4 queue needs
; no HSA signals or packet processor state, and VMID 0 needs no page tables.
; ============================================================================
%define KD_GROUP_SEGMENT    0
%define KD_KERNARG_SIZE     8
%define KD_ENTRY            16
%define KD_RSRC3            44
%define KD_RSRC1            48
%define KD_RSRC2            52
%define SH(r)               ((r) - SH_REG_START)

section .text

; kd_dispatch(rdi = descriptor VRAM offset, rsi = kernarg VRAM offset, edx = workgroups x,
;             ecx = workitems per group x, r8d = workgroups y) -> eax 0 / -1 (5 s), av_wait_us = time
;
; What goes around the launch depends on av_sync (TIE_AMDVF_SYNC):
;   full (1): every launch as amdgpu's kernel queue submits: HDP flush, CS_PARTIAL_FLUSH,
;       ACQUIRE_MEM writing back and invalidating every cache level, the launch, a fence
;       after GL2 is written back.
;   lean (0, default): what AQL's barrier bit and agent-scope acquire/release give a KFD
;       queue. A batch (the launches between two fences) starts with the HDP flush and GL2
;       written back and invalidated (the CPU wrote kernel arguments, inputs, the ring
;       itself through BAR0, behind GL2's back); each launch waits for the one before
;       (CS_PARTIAL_FLUSH) and invalidates only the per-CU caches (scalar, vector L0, GL1);
;       a fenced launch ends the batch with GL2 written back and invalidated, so the CPU
;       reads results from VRAM and the next batch starts clean.
; av_no_fence = 1: no fence after this launch (the batch goes on); av_no_commit = 1: the
; packets stay in the ring until ring_commit (kfd_submit).
%macro RP 1
    mov rdi,rbx
    mov esi,%1
    call ring_put
%endmacro

kd_dispatch:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov r12,rdi
    mov r13,rsi
    mov r14d,edx
    mov r15d,ecx
    mov [av_tmp_gy],r8d
    mov rbx,[av_q]                                  ; the queue: the compute queue, or the process queue
    mov rdi,r12
    call vva
    mov rbp,rax                                     ; the descriptor (CPU)
    cmp byte [av_sync],0
    jne .head
    cmp byte [av_batch_open],0
    jne .launch
.head:
    mov byte [av_batch_open],1
    ; HDP flush from the queue (gfx_v11_0_ring_emit_hdp_flush): the CPU's
    ; register flush reaches HDP only while this VF holds the GPU, so after
    ; REL_GPU_INIT_ACCESS the CP itself writes GPU_HDP_FLUSH_REQ and waits for
    ; its bit in GPU_HDP_FLUSH_DONE (CP2 << pipe for MEC 1), as amdgpu does
    ; before every submission.
    RP PKT3(PKT3_WAIT_REG_MEM, 5)
    RP 0x43                                         ; register space, write then wait, equal, ME
    RP NBIF_VF_GPU_HDP_FLUSH_REQ
    RP NBIF_VF_GPU_HDP_FLUSH_DONE
    RP [av_hdp_ref]
    RP [av_hdp_ref]
    RP 0x20                                         ; poll interval
    ; the launches before this one have finished (as AQL's barrier bit orders them)
    RP PKT3(PKT3_EVENT_WRITE, 0)
    RP CS_PARTIAL_FLUSH | (4 << 8)
    ; caches clean and invalid before the kernel reads what the CPU wrote (gfx_v11_0_emit_mem_sync):
    ; GCR_CNTL GLI_INV, GLM_WB/INV, GLK_INV, GLV_INV, GL1_INV, GL2_INV, GL2_WB
    RP PKT3(PKT3_ACQUIRE_MEM, 6)
    RP 0
    RP 0xffffffff
    RP 0xffffff
    RP 0
    RP 0
    RP 0xA
    RP (1 << 14) | (1 << 15) | (1 << 5) | (1 << 4) | (1 << 9) | (1 << 8) | (1 << 7) | (1 << 0)
    jmp .regs
.launch:
    ; inside a batch: the launch before has finished, the per-CU caches drop what it left
    ; (GLK_INV, GLV_INV, GL1_INV); GL2 is shared by every CU and stays.
    ; (Measurements only: av_sync 2 leaves out the ACQUIRE_MEM, 3 both, 4 puts them after
    ; the shader registers, just before the launch.)
    cmp byte [av_sync],3
    jae .regs
    RP PKT3(PKT3_EVENT_WRITE, 0)
    RP CS_PARTIAL_FLUSH | (4 << 8)
    cmp byte [av_sync],2
    je .regs
    call kd_acquire_cu
.regs:
    ; program address
    mov rdi,r12
    call vmc
    add rax,[rbp+KD_ENTRY]
    mov [av_tmp_pgm],rax
    RP PKT3(PKT3_SET_SH_REG, 2)
    RP SH(GC_COMPUTE_PGM_LO)
    mov rax,[av_tmp_pgm]
    shr rax,8
    RP eax
    mov rax,[av_tmp_pgm]
    shr rax,40
    RP eax
    ; resources: rsrc1, rsrc2 (+ LDS blocks of 512 bytes from the descriptor)
    RP PKT3(PKT3_SET_SH_REG, 2)
    RP SH(GC_COMPUTE_PGM_RSRC1)
    RP [rbp+KD_RSRC1]
    mov eax,[rbp+KD_GROUP_SEGMENT]
    add eax,[av_dyn_lds]                            ; + dynamic LDS (kfd_dispatch's r8d)
    add eax,511
    shr eax,9
    shl eax,15
    or eax,[rbp+KD_RSRC2]
    RP eax
    RP PKT3(PKT3_SET_SH_REG, 1)
    RP SH(GC_COMPUTE_PGM_RSRC3)
    RP [rbp+KD_RSRC3]
    ; no scratch, no limits
    RP PKT3(PKT3_SET_SH_REG, 1)
    RP SH(GC_COMPUTE_TMPRING_SIZE)
    RP 0
    RP PKT3(PKT3_SET_SH_REG, 1)
    RP SH(GC_COMPUTE_RESOURCE_LIMITS)
    RP 0
    ; start at 0, workgroup size
    RP PKT3(PKT3_SET_SH_REG, 6)
    RP SH(GC_COMPUTE_START_X)
    RP 0
    RP 0
    RP 0
    RP r15d
    RP 1
    RP 1
    ; the kernel argument pointer in user SGPRs 0-1
    mov rdi,r13
    call vmc
    mov [av_tmp_pgm],rax
    RP PKT3(PKT3_SET_SH_REG, 2)
    RP SH(GC_COMPUTE_USER_DATA_0)
    RP [av_tmp_pgm]
    RP [av_tmp_pgm+4]
    cmp byte [av_sync],4
    jne .go
    cmp byte [av_batch_open],2
    jne .go
    RP PKT3(PKT3_EVENT_WRITE, 0)
    RP CS_PARTIAL_FLUSH | (4 << 8)
    call kd_acquire_cu
.go:
    mov byte [av_batch_open],2
    ; go: wave32, start at 0
    RP PKT3(PKT3_DISPATCH_DIRECT, 3)
    RP r14d
    RP [av_tmp_gy]
    RP 1
    RP (1 << 0) | (1 << 2) | (1 << 15)              ; COMPUTE_SHADER_EN, FORCE_START_AT_000, CS_W32_EN
    cmp byte [av_no_fence],0
    jne .nofence
    call kd_fence
.nofence:
    xor eax,eax
    cmp byte [av_no_commit],0
    jne .out
    mov rdi,rbx
    call ring_commit
    xor eax,eax
    cmp byte [av_no_wait],0                         ; kfd_dispatch: kfd_wait waits
    jne .out
    mov edi,[av_q_fence]
    mov esi,[av_kcq_seq]
    mov edx,5000
    call wait_wb
    test eax,eax
    jnz .late
    call q_retire
    xor eax,eax
    jmp .out
.late:
    LOG "dispatch: fence timeout (fence "
    mov edi,VO_WB
    call vva
    mov edx,[av_q_fence]
    mov ecx,[rax+rdx]
    LOGX rcx
    LOG ", rptr "
    mov rdx,[av_q]
    mov edx,[rdx+R_WB]
    mov ecx,[rax+rdx]
    LOGX rcx
    LOG ", wptr "
    mov rdx,[av_q]
    LOGX qword [rdx+R_WPTR]
    LOG ")"
    LOGNL
    mov eax,-1
.out:
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; kd_acquire_cu (rbx = ring): ACQUIRE_MEM invalidating the scalar, vector L0 and GL1 caches
kd_acquire_cu:
    RP PKT3(PKT3_ACQUIRE_MEM, 6)
    RP 0
    RP 0xffffffff
    RP 0xffffff
    RP 0
    RP 0
    RP 0xA
    RP (1 << 9) | (1 << 8) | (1 << 7)
    ret

; kd_fence: the next fence value (av_kcq_seq) to the queue's WB slot at end of pipe, after the
; caches are written back (gfx_v11_0_ring_emit_fence); in lean mode GL2 is also invalidated and
; the batch ends. The value is written past GL2 (CACHE_POLICY 3, bypass).
kd_fence:
    push rbx
    mov rbx,[av_q]
    inc dword [av_kcq_seq]
    mov byte [av_batch_open],0
    RP PKT3(PKT3_RELEASE_MEM, 6)
    ; GCR_SEQ, GL2_WB, GLM_INV, GLM_WB, CACHE_POLICY 3, CACHE_FLUSH_AND_INV_TS, EVENT_INDEX 5;
    ; lean: + GL2_INV, GL1_INV, GLV_INV
    mov esi,(1 << 22) | (1 << 21) | (1 << 13) | (1 << 12) | (3 << 25) | CACHE_FLUSH_AND_INV_TS_EVENT | (5 << 8)
    cmp byte [av_sync],0
    jne .f
    or esi,(1 << 20) | (1 << 15) | (1 << 14)
.f:
    mov rdi,rbx
    call ring_put
    RP 1 << 29                                      ; DATA_SEL 1: 32 bits
    mov edi,VO_WB
    call vmc
    mov ecx,[av_q_fence]
    add rax,rcx
    mov [av_tmp_fence],rax
    RP [av_tmp_fence]
    RP [av_tmp_fence+4]
    RP [av_kcq_seq]
    RP 0
    RP 0
    pop rbx
    ret

; amdvf_env: the driver's experiment switches from the environment (getenv; g_envp set):
;   TIE_AMDVF_SYNC=full   per-launch cache flushes as amdgpu's kernel queue (default lean)
;   TIE_AMDVF_MTYPE=nc    VMID 0's VRAM cached non-coherently in GL2 (default uc, as amdgpu)
;   TIE_AMDVF_VRAM=uc     the kernels' VRAM through the system aperture, uncached for them (the
;                         shim's default is the cached view, gfx_vm0_pt: BAR0 and every kfd_alloc
;                         buffer at VRAM_ALIAS + offset, through VMID 0's page table, MTYPE NC)
amdvf_env:
    sub rsp,8
    lea rdi,[s_env_sync]
    call getenv
    test rax,rax
    jz .m
    movzx ecx,byte [rax]
    cmp ecx,'f'
    jne .s2
    mov byte [av_sync],1
.s2:
    cmp ecx,'p'
    jne .s3
    mov byte [av_sync],2
.s3:
    cmp ecx,'n'
    jne .s4
    mov byte [av_sync],3
.s4:
    cmp ecx,'r'
    jne .m
    mov byte [av_sync],4
.m:
    lea rdi,[s_env_mtype]
    call getenv
    test rax,rax
    jz .r
    cmp byte [rax],'n'
    jne .r
    mov byte [av_mtype_nc],1
.r:
%ifdef AMDVF_BAR0_FIXED
    ; the shim's VRAM: the cached view at VRAM_ALIAS unless TIE_AMDVF_VRAM=uc
    lea rdi,[s_env_vram]
    call getenv
    test rax,rax
    jz .pt
    cmp byte [rax],'u'
    je .r2
.pt:
    mov byte [av_vram_pt],1
    mov rax,VRAM_ALIAS
    mov [av_bar0_va],rax
%endif
.r2:
    LOG "amdvf: launches "
    movzx eax,byte [av_sync]
    LOGD rax
    LOG " ("
    cmp byte [av_sync],0
    jne .full
    LOG "lean"
    jmp .p
.full:
    cmp byte [av_sync],1
    jne .exp
    LOG "full"
    jmp .p
.exp:
    LOG "measurement only"
.p:
    LOG ")"
    LOG ", VMID 0 MTYPE "
    cmp byte [av_mtype_nc],0
    jne .nc
    LOG "UC"
    jmp .q
.nc:
    LOG "NC"
.q:
    cmp byte [av_vram_pt],0
    jne .q1
    LOG ", kernels' VRAM through the system aperture (uncached)"
    jmp .q2
.q1:
    LOG ", kernels' VRAM through VMID 0's page table (NC)"
.q2:
    LOGNL
    add rsp,8
    ret

; q_retire: the queue has run everything up to its write pointer (its fence
; came back), so its MQD's read and write pointers move up to it. On the
; shared VF the queue comes back after a world switch from the MQD as
; ADD_QUEUE gave it, read pointer and all, and would run the whole ring again
; from there; with the MQD kept at the last retired packet, only the work in
; flight at the switch can run twice. (Experiment: av_no_retire turns it off.)
q_retire:
    cmp byte [av_no_retire],0
    jne .r
    mov edi,[av_q_mqd]
    call vva
    mov rdx,[av_q]
    mov rcx,[rdx+R_WPTR]
    mov [rax+MQD_cp_hqd_pq_wptr_lo],ecx
    mov r8,rcx
    shr r8,32
    mov [rax+MQD_cp_hqd_pq_wptr_lo+4],r8d
    mov r8,[rdx+R_BYTES]
    shr r8,2
    dec r8
    and rcx,r8
    mov [rax+MQD_cp_hqd_pq_rptr],ecx
    call hdp_flush
.r:
    ret

; kernel_upload(rdi = VRAM offset (256-byte aligned), rsi = descriptor in RAM, edx = bytes)
kernel_upload:
    push rdi
    call vram_copy
    call hdp_flush
    pop rdi
    ret

section .data
align 8
av_q:           dq ring_kcq
av_q_fence:     dd WB_KCQ_FENCE
av_hdp_ref:     dd 4                            ; CP2: MEC 1 pipe 0
av_q_mqd:       dd VO_KCQ_MQD
av_no_retire:   db 0
av_sync:        db 0
av_mtype_nc:    db 0
av_vram_pt:     db 0
section .rodata
s_env_sync:     db "TIE_AMDVF_SYNC=", 0
s_env_mtype:    db "TIE_AMDVF_MTYPE=", 0
s_env_vram:     db "TIE_AMDVF_VRAM=", 0
section .bss
alignb 8
av_tmp_pgm:     resq 1
av_tmp_gy:      resd 1
av_kcq_seq:     resd 1
av_dyn_lds:     resd 1
av_no_wait:     resb 1
av_no_fence:    resb 1
av_no_commit:   resb 1
av_batch_open:  resb 1
alignb 8
av_tmp_fence:   resq 1
section .text
