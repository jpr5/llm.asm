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
    ; HDP flush from the queue (gfx_v11_0_ring_emit_hdp_flush): the CPU's
    ; register flush reaches HDP only while this VF holds the GPU, so after
    ; REL_GPU_INIT_ACCESS the CP itself writes GPU_HDP_FLUSH_REQ and waits for
    ; its bit in GPU_HDP_FLUSH_DONE (CP2 << pipe for MEC 1), as amdgpu does
    ; before every submission.
    mov rdi,rbx
    mov esi,PKT3(PKT3_WAIT_REG_MEM, 5)
    call ring_put
    mov rdi,rbx
    mov esi,0x43                                    ; register space, write then wait, equal, ME
    call ring_put
    mov rdi,rbx
    mov esi,NBIF_VF_GPU_HDP_FLUSH_REQ
    call ring_put
    mov rdi,rbx
    mov esi,NBIF_VF_GPU_HDP_FLUSH_DONE
    call ring_put
    mov rdi,rbx
    mov esi,[av_hdp_ref]
    call ring_put
    mov rdi,rbx
    mov esi,[av_hdp_ref]
    call ring_put
    mov rdi,rbx
    mov esi,0x20                                    ; poll interval
    call ring_put
    ; the launches before this one have finished (as AQL's barrier bit orders them)
    mov rdi,rbx
    mov esi,PKT3(PKT3_EVENT_WRITE, 0)
    call ring_put
    mov rdi,rbx
    mov esi,CS_PARTIAL_FLUSH | (4 << 8)
    call ring_put
    ; caches clean and invalid before the kernel reads what the CPU wrote (gfx_v11_0_emit_mem_sync)
    mov rdi,rbx
    mov esi,PKT3(PKT3_ACQUIRE_MEM, 6)
    call ring_put
    mov rdi,rbx
    xor esi,esi
    call ring_put
    mov rdi,rbx
    mov esi,0xffffffff
    call ring_put
    mov rdi,rbx
    mov esi,0xffffff
    call ring_put
    mov rdi,rbx
    xor esi,esi
    call ring_put
    mov rdi,rbx
    xor esi,esi
    call ring_put
    mov rdi,rbx
    mov esi,0xA
    call ring_put
    mov rdi,rbx
    mov esi,(1 << 14) | (1 << 15) | (1 << 5) | (1 << 4) | (1 << 9) | (1 << 8) | (1 << 7) | (1 << 0)
    call ring_put
    ; program address
    mov rdi,r12
    call vmc
    add rax,[rbp+KD_ENTRY]
    mov [av_tmp_pgm],rax
    mov rdi,rbx
    mov esi,PKT3(PKT3_SET_SH_REG, 2)
    call ring_put
    mov rdi,rbx
    mov esi,SH(GC_COMPUTE_PGM_LO)
    call ring_put
    mov rax,[av_tmp_pgm]
    shr rax,8
    mov rdi,rbx
    mov esi,eax
    call ring_put
    mov rax,[av_tmp_pgm]
    shr rax,40
    mov rdi,rbx
    mov esi,eax
    call ring_put
    ; resources: rsrc1, rsrc2 (+ LDS blocks of 512 bytes from the descriptor)
    mov rdi,rbx
    mov esi,PKT3(PKT3_SET_SH_REG, 2)
    call ring_put
    mov rdi,rbx
    mov esi,SH(GC_COMPUTE_PGM_RSRC1)
    call ring_put
    mov rdi,rbx
    mov esi,[rbp+KD_RSRC1]
    call ring_put
    mov eax,[rbp+KD_GROUP_SEGMENT]
    add eax,[av_dyn_lds]                            ; + dynamic LDS (kfd_dispatch's r8d)
    add eax,511
    shr eax,9
    shl eax,15
    or eax,[rbp+KD_RSRC2]
    mov rdi,rbx
    mov esi,eax
    call ring_put
    mov rdi,rbx
    mov esi,PKT3(PKT3_SET_SH_REG, 1)
    call ring_put
    mov rdi,rbx
    mov esi,SH(GC_COMPUTE_PGM_RSRC3)
    call ring_put
    mov rdi,rbx
    mov esi,[rbp+KD_RSRC3]
    call ring_put
    ; no scratch, no limits
    mov rdi,rbx
    mov esi,PKT3(PKT3_SET_SH_REG, 1)
    call ring_put
    mov rdi,rbx
    mov esi,SH(GC_COMPUTE_TMPRING_SIZE)
    call ring_put
    mov rdi,rbx
    xor esi,esi
    call ring_put
    mov rdi,rbx
    mov esi,PKT3(PKT3_SET_SH_REG, 1)
    call ring_put
    mov rdi,rbx
    mov esi,SH(GC_COMPUTE_RESOURCE_LIMITS)
    call ring_put
    mov rdi,rbx
    xor esi,esi
    call ring_put
    ; start at 0, workgroup size
    mov rdi,rbx
    mov esi,PKT3(PKT3_SET_SH_REG, 6)
    call ring_put
    mov rdi,rbx
    mov esi,SH(GC_COMPUTE_START_X)
    call ring_put
    mov rdi,rbx
    xor esi,esi
    call ring_put
    mov rdi,rbx
    xor esi,esi
    call ring_put
    mov rdi,rbx
    xor esi,esi
    call ring_put
    mov rdi,rbx
    mov esi,r15d
    call ring_put
    mov rdi,rbx
    mov esi,1
    call ring_put
    mov rdi,rbx
    mov esi,1
    call ring_put
    ; the kernel argument pointer in user SGPRs 0-1
    mov rdi,r13
    call vmc
    mov [av_tmp_pgm],rax
    mov rdi,rbx
    mov esi,PKT3(PKT3_SET_SH_REG, 2)
    call ring_put
    mov rdi,rbx
    mov esi,SH(GC_COMPUTE_USER_DATA_0)
    call ring_put
    mov rdi,rbx
    mov esi,[av_tmp_pgm]
    call ring_put
    mov rdi,rbx
    mov esi,[av_tmp_pgm+4]
    call ring_put
    ; go: wave32, start at 0
    mov rdi,rbx
    mov esi,PKT3(PKT3_DISPATCH_DIRECT, 3)
    call ring_put
    mov rdi,rbx
    mov esi,r14d
    call ring_put
    mov rdi,rbx
    mov esi,[av_tmp_gy]
    call ring_put
    mov rdi,rbx
    mov esi,1
    call ring_put
    mov rdi,rbx
    mov esi,(1 << 0) | (1 << 2) | (1 << 15)         ; COMPUTE_SHADER_EN, FORCE_START_AT_000, CS_W32_EN
    call ring_put
    ; fence: end of pipe, L2 written back (gfx_v11_0_ring_emit_fence)
    inc dword [av_kcq_seq]
    mov rdi,rbx
    mov esi,PKT3(PKT3_RELEASE_MEM, 6)
    call ring_put
    mov rdi,rbx
    mov esi,(1 << 22) | (1 << 21) | (1 << 13) | (1 << 12) | (3 << 25) | CACHE_FLUSH_AND_INV_TS_EVENT | (5 << 8)
    call ring_put
    mov rdi,rbx
    mov esi,1 << 29                                 ; DATA_SEL 1: 32 bits
    call ring_put
    mov edi,VO_WB
    call vmc
    mov ecx,[av_q_fence]
    add rax,rcx
    mov [av_tmp_pgm],rax
    mov rdi,rbx
    mov esi,[av_tmp_pgm]
    call ring_put
    mov rdi,rbx
    mov esi,[av_tmp_pgm+4]
    call ring_put
    mov rdi,rbx
    mov esi,[av_kcq_seq]
    call ring_put
    mov rdi,rbx
    xor esi,esi
    call ring_put
    mov rdi,rbx
    xor esi,esi
    call ring_put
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
section .bss
alignb 8
av_tmp_pgm:     resq 1
av_tmp_gy:      resd 1
av_kcq_seq:     resd 1
av_dyn_lds:     resd 1
av_no_wait:     resb 1
section .text
