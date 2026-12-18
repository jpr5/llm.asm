; ============================================================================
; gpu/amd/gfx.inc -- GC 11.0.3 after the PSP has loaded the CP and MES
; firmware: the CP's RS64 start addresses, VMID 0's GPU VM, the per-VMID
; shader memory config, doorbells, then MES (scheduler + its KIQ) and one
; compute queue mapped through MES. Each block names the amdgpu function it
; follows (gfx_v11_0.c, gfxhub_v3_0.c, mes_v11_0.c); the register writes are
; derived from that source, compared with session 1's mmiotrace of amdgpu on
; this VF (rdna-run/s2/analysis), not replayed from it.
;
; Every GC register write in the full-access window goes through the RLC
; (gc_w / gc_r in core.inc); the host rejects a few (DB_RING_CONTROL: "not in
; range" for amdgpu too), which the driver never touches.
; ============================================================================
%include "structs.inc"

; PM4 (nvd.h)
%define PKT3(op, n)             ((3 << 30) | (((n) & 0x3fff) << 16) | (((op) & 0xff) << 8))
%define PKT3_NOP                0x10
%define PKT3_DISPATCH_DIRECT    0x15
%define PKT3_WRITE_DATA         0x37
%define PKT3_EVENT_WRITE        0x46
%define PKT3_WAIT_REG_MEM       0x3C
%define PKT3_RELEASE_MEM        0x49
%define PKT3_INDIRECT_BUFFER    0x3F
%define PKT3_ACQUIRE_MEM        0x58
%define PKT3_SET_SH_REG         0x76
%define PKT3_MAP_QUEUES         0xA2
%define SH_REG_START            0x2c00
%define WRITE_DATA_DST_MEM      (5 << 8)
%define WR_CONFIRM              (1 << 20)
%define CACHE_FLUSH_AND_INV_TS_EVENT 0x14
%define CS_PARTIAL_FLUSH        0x07
; MES API (mes_v11_api_def.h)
%define MES_API_TYPE_SCHEDULER  1
%define MES_SCH_API_SET_HW_RSRC 0
%define MES_SCH_API_ADD_QUEUE   2
%define MES_SCH_API_REMOVE_QUEUE 3
%define MES_SCH_API_QUERY_SCHEDULER_STATUS 11
%define MES_SCH_API_SET_HW_RSRC_1 19
%define MES_HDR(op)             (MES_API_TYPE_SCHEDULER | ((op) << 4) | (64 << 12))
%define MES_QUEUE_TYPE_COMPUTE  1

section .text

; ---- after the PSP ------------------------------------------------------------
; gfx_wait_autoload -> eax 0 / -1 (gfx_v11_0_wait_for_rlc_autoload_complete: CP_STAT == 0
; and RLC_RLCS_BOOTLOAD_STATUS.BOOTLOAD_COMPLETE)
gfx_wait_autoload:
    push rbx
    push r12
    mov ebx,2000
.w:
    mov edi,GC_CP_STAT
    call gc_r
    mov r12d,eax
    mov edi,GC_RLC_RLCS_BOOTLOAD_STATUS
    call gc_r
    test r12d,r12d
    jnz .n
    test eax,eax
    js .ok                      ; bit 31
.n:
    mov edi,1000
    call sleep_us
    dec ebx
    jnz .w
    LOG "gfx: RLC autoload did not complete (CP_STAT "
    LOGX r12
    LOG ", BOOTLOAD_STATUS "
    LOGX rax
    LOG ")"
    LOGNL
    mov eax,-1
    jmp .out
.ok:
    LOG "gfx: RLC autoload complete (BOOTLOAD_STATUS "
    LOGX rax
    LOG "), GB_ADDR_CONFIG "
    mov edi,GC_GB_ADDR_CONFIG
    call gc_r
    LOGX rax
    LOGNL
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; gfx_config_rs64 (gfx_v11_0_config_gfx_rs64): each CP engine's program counter start from
; its firmware header, per pipe (GRBM_GFX_CNTL), then a reset pulse of its pipes.
gfx_config_rs64:
    push rbx
    push r12
    push r13
    ; PFP, ME: me 0, pipes 0 and 1
    mov edi,FW_PFP
    call fw_ptr
    mov r12,rax
    xor ebx,ebx
.pfp:
    xor edi,edi
    mov esi,ebx
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    mov esi,[r12+GFX2_START_HI]
    shl esi,30
    mov eax,[r12+GFX2_START_LO]
    shr eax,2
    or esi,eax
    mov edi,GC_CP_PFP_PRGRM_CNTR_START
    call gc_w
    mov esi,[r12+GFX2_START_HI]
    shr esi,2
    mov edi,GC_CP_PFP_PRGRM_CNTR_START_HI
    call gc_w
    inc ebx
    cmp ebx,2
    jb .pfp
    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    mov edi,GC_CP_ME_CNTL
    call gc_r
    mov r13d,eax
    or eax,(1 << 18) | (1 << 19)    ; PFP_PIPE0/1_RESET
    mov esi,eax
    mov edi,GC_CP_ME_CNTL
    call gc_w
    mov esi,r13d
    and esi,~((1 << 18) | (1 << 19))
    mov edi,GC_CP_ME_CNTL
    call gc_w
    mov edi,FW_ME
    call fw_ptr
    mov r12,rax
    xor ebx,ebx
.me:
    xor edi,edi
    mov esi,ebx
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    mov esi,[r12+GFX2_START_HI]
    shl esi,30
    mov eax,[r12+GFX2_START_LO]
    shr eax,2
    or esi,eax
    mov edi,GC_CP_ME_PRGRM_CNTR_START
    call gc_w
    mov esi,[r12+GFX2_START_HI]
    shr esi,2
    mov edi,GC_CP_ME_PRGRM_CNTR_START_HI
    call gc_w
    inc ebx
    cmp ebx,2
    jb .me
    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    mov edi,GC_CP_ME_CNTL
    call gc_r
    mov r13d,eax
    or eax,(1 << 20) | (1 << 21)    ; ME_PIPE0/1_RESET
    mov esi,eax
    mov edi,GC_CP_ME_CNTL
    call gc_w
    mov esi,r13d
    and esi,~((1 << 20) | (1 << 21))
    mov edi,GC_CP_ME_CNTL
    call gc_w
    ; MEC: me 1, pipes 0..3
    mov edi,FW_MEC
    call fw_ptr
    mov r12,rax
    xor ebx,ebx
.mec:
    mov edi,1
    mov esi,ebx
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    mov esi,[r12+GFX2_START_HI]
    shl esi,30
    mov eax,[r12+GFX2_START_LO]
    shr eax,2
    or esi,eax
    mov edi,GC_CP_MEC_RS64_PRGRM_CNTR_START
    call gc_w
    mov esi,[r12+GFX2_START_HI]
    shr esi,2
    mov edi,GC_CP_MEC_RS64_PRGRM_CNTR_START_HI
    call gc_w
    inc ebx
    cmp ebx,4
    jb .mec
    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    mov edi,GC_CP_MEC_RS64_CNTL
    call gc_r
    mov r13d,eax
    or eax,0xF << 16                ; MEC_PIPE0..3_RESET
    mov esi,eax
    mov edi,GC_CP_MEC_RS64_CNTL
    call gc_w
    mov esi,r13d
    and esi,~(0xF << 16)
    mov edi,GC_CP_MEC_RS64_CNTL
    call gc_w
    pop r13
    pop r12
    pop rbx
    ret

; gfx_vm0_pt (the shim's default; TIE_AMDVF_VRAM=uc for the aperture): the kernels' VRAM
; through VMID 0's page table, cacheable.
; Session 26 measured that what reaches the shaders through the system aperture is uncached
; for them (the same kernels under KFD on uncached buffers ran at TIE's clocks and times, the
; memory controllers three to four times busier), and that the aperture's MTYPE in
; GCMC_VM_MX_L1_TLB_CNTL does not change it on this VF. KFD's VRAM goes through page tables
; with MTYPE NC (gmc_v11_0_get_vm_pte), so here VMID 0 gets the process queue's tables
; (uq_page_tables: VA VRAM_ALIAS + x -> VRAM x, 2 MB pages, MTYPE 0 = NC, as KFD's) over the
; whole 48-bit range. The system aperture (all of the framebuffer's MC range) stays where the
; host put it: the VF cannot move it (the RLC refuses GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR,
; session 27), so the cached VRAM is a second view at VRAM_ALIAS, where the shim maps BAR0 for
; the CPU too (CPU VA == GPU VA stays): every kfd_alloc buffer, the code, the kernel arguments
; and the IBs live there and are cached in GL2, while the driver's rings, MQDs, fences and
; firmware keep their MC addresses (vmc) and stay uncached as before. The IB prologue's full
; acquire (GL2 written back and invalidated) covers what the CPU wrote, and the fence's
; RELEASE_MEM writes GL2 back before the CPU reads results.
gfx_vm0_pt:
    mov rax,VRAM_ALIAS
    mov [av_pt_va],rax
    call uq_page_tables
    mov edi,GC_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32
    mov esi,VO_PT | 1
    call gc_w
    mov edi,GC_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32
    xor esi,esi
    call gc_w
    mov edi,GC_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32
    xor esi,esi
    call gc_w
    mov edi,GC_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_HI32
    xor esi,esi
    call gc_w
    mov edi,GC_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32
    mov esi,0xffffffff
    call gc_w
    mov edi,GC_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_HI32
    mov esi,0xf
    call gc_w
    LOG "gfx: VMID 0 page table at VRAM "
    LOGX VO_PT
    LOG ": VA "
    LOGX qword [av_pt_va]
    LOG " + x -> VRAM x, NC"
    LOGNL
    jmp gfx_vm0_tlb

; gfx_vm0 (gfxhub_v3_0_gart_enable, the parts a VF programs): VMID 0's page table is one
; empty page of ours (VRAM offset | valid), over a 2 MB range nothing uses; every address
; the driver gives the GPU is in the framebuffer, inside the system aperture the host set,
; so VMID 0 never walks it. L1 TLB as amdgpu (0x1859), context 0 enabled, flat, no retry.
gfx_vm0:
    push rbx
    cmp byte [av_vram_pt],0
    jne gfx_vm0_pt
    mov edi,VO_GART
    mov esi,4096
    call vram_zero
    call hdp_flush
    mov edi,GC_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32
    mov esi,VO_GART | 1
    call gc_w
    mov edi,GC_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32
    xor esi,esi
    call gc_w
    mov edi,GC_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32
    mov esi,0xfff00000              ; 0x7FFF00000000 >> 12
    call gc_w
    mov edi,GC_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_HI32
    mov esi,7
    call gc_w
    mov edi,GC_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32
    mov esi,0xfff001ff
    call gc_w
    mov edi,GC_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_HI32
    mov esi,7
    call gc_w
gfx_vm0_tlb:
    ; ENABLE_L1_TLB, SYSTEM_ACCESS_MODE 3, ADVANCED_DRIVER_MODEL, and the MTYPE of every access
    ; through the system aperture (all of VMID 0's VRAM): UC as amdgpu sets it (0x1859), or with
    ; TIE_AMDVF_MTYPE=nc non-coherent cached (0x0059), as KFD's page tables map VRAM for its
    ; queues: GL2 then keeps what kernels reuse. The driver's own launches keep GL2 honest
    ; around the CPU (dispatch.inc: GL2 written back and invalidated where the CPU hands over).
    mov esi,0x1859
    cmp byte [av_mtype_nc],0
    je .uc
    mov esi,0x0059
.uc:
    mov edi,GC_GCMC_VM_MX_L1_TLB_CNTL
    call gc_w
    mov edi,GC_GCMC_VM_MX_L1_TLB_CNTL
    call gc_r
    LOG "gfx: VMID 0 MX_L1_TLB_CNTL "
    LOGX rax
    LOGNL
    mov edi,GC_GCVM_CONTEXT0_CNTL
    call gc_r
    and eax,~(0x6 | 0x80)           ; PAGE_TABLE_DEPTH 0, RETRY_PERMISSION_OR_INVALID_PAGE_FAULT 0
    or eax,1                        ; ENABLE_CONTEXT
    cmp byte [av_vram_pt],0
    je .flat
    and eax,~0x78                   ; the cached view: four levels, 9-bit blocks, as the
    or eax,3 << 1                   ; process VMIDs (gfx_vm0_pt)
.flat:
    mov esi,eax
    mov edi,GC_GCVM_CONTEXT0_CNTL
    call gc_w
    ; invalidate VMID 0's translations on engine 17 (L1 and L2 PTEs/PDEs)
    mov edi,GC_GCVM_INVALIDATE_ENG17_REQ
    mov esi,0x00f80001
    call gc_w
    mov ebx,1000
.ack:
    mov edi,GC_GCVM_INVALIDATE_ENG17_ACK
    call gc_r
    test eax,1
    jnz .acked
    mov edi,10
    call udelay
    dec ebx
    jnz .ack
    LOG "gfx: GC VM invalidate not acknowledged"
    LOGNL
.acked:
    LOG "gfx: VMID 0: page table at VRAM "
    LOGX VO_GART
    LOG ", CONTEXT0_CNTL "
    mov edi,GC_GCVM_CONTEXT0_CNTL
    call gc_r
    LOGX rax
    LOGNL
    pop rbx
    ret

; gfx_constants (gfx_v11_0_constants_init, VMID 0): SH_MEM_CONFIG 64-bit addressing, unaligned
; access, instruction prefetch 3 -- what amdgpu programs for every VMID.
gfx_constants:
    sub rsp,8
    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    mov edi,GC_SH_MEM_CONFIG
    mov esi,0xc00c
    call gc_w
    add rsp,8
    ret

; gfx_doorbells: the doorbell aperture (RCC_DOORBELL_APER_EN, as amdgpu's nbio init), and
; the CP's doorbell ranges (gfx_v11_0_cp_set_doorbell_range): gfx 0x458..0x7f8, MEC 0..0x450.
gfx_doorbells:
    sub rsp,8
    mov edi,NBIF_RCC_DOORBELL_APER_EN
    mov esi,1
    call wreg
    mov edi,GC_CP_RB_DOORBELL_RANGE_LOWER
    mov esi,0x458
    call gc_w
    mov edi,GC_CP_RB_DOORBELL_RANGE_UPPER
    mov esi,0x7f8
    call gc_w
    mov edi,GC_CP_MEC_DOORBELL_RANGE_LOWER
    xor esi,esi
    call gc_w
    mov edi,GC_CP_MEC_DOORBELL_RANGE_UPPER
    mov esi,0x450
    call gc_w
    add rsp,8
    ret

; gfx_cp_enable (gfx_v11_0_cp_compute_enable / _gfx_enable, RS64): MEC pipes 0..3 active and
; unhalted; PFP and ME unhalted (CE stays halted).
gfx_cp_enable:
    sub rsp,8
    mov edi,GC_CP_MEC_RS64_CNTL
    mov esi,0xF << 26
    call gc_w
    mov edi,GC_CP_ME_CNTL
    mov esi,1 << 24
    call gc_w
    add rsp,8
    ret

; ---- MES ------------------------------------------------------------------------
; mes_enable (mes_v11_0_enable): reset both MES pipes, point each at its firmware's start
; (mes_uc_start_addr >> 2, from the files' headers), and run them.
mes_enable:
    push rbx
    push r12
    sub rsp,8
    mov edi,GC_CP_MES_CNTL
    call gc_r
    or eax,(1 << 16) | (1 << 17)    ; MES_PIPE0/1_RESET
    mov esi,eax
    mov edi,GC_CP_MES_CNTL
    call gc_w
    xor ebx,ebx
.p:
    mov edi,3
    mov esi,ebx
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    lea edi,[rbx+FW_MES]            ; pipe 0: MES (mes_2), pipe 1: MES KIQ (mes1)
    call fw_ptr
    mov r12,rax
    mov eax,[r12+MES_UC_START_LO]
    mov edx,[r12+MES_UC_START_HI]
    shl rdx,32
    or rax,rdx
    shr rax,2
    mov r12,rax
    mov edi,GC_CP_MES_PRGRM_CNTR_START
    mov esi,r12d
    call gc_w
    shr r12,32
    mov edi,GC_CP_MES_PRGRM_CNTR_START_HI
    mov esi,r12d
    call gc_w
    inc ebx
    cmp ebx,2
    jb .p
    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    mov edi,GC_CP_MES_CNTL
    mov esi,(1 << 26) | (1 << 27)   ; MES_PIPE0/1_ACTIVE, unhalted
    call gc_w
    mov edi,500
    call udelay
    ; firmware versions as the running pipes report them (mes_v11_0_get_fw_version)
    xor ebx,ebx
.v:
    mov edi,3
    mov esi,ebx
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    mov edi,GC_CP_MES_GP3_LO
    call gc_r
    mov [av_mes_ver+rbx*4],eax
    inc ebx
    cmp ebx,2
    jb .v
    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    LOG "mes: running; scheduler version "
    mov eax,[av_mes_ver]
    LOGX rax
    LOG ", KIQ version "
    mov eax,[av_mes_ver+4]
    LOGX rax
    LOGNL
    add rsp,8
    pop r12
    pop rbx
    ret

; mqd_init(rdi = MQD VRAM offset, rsi = ring VRAM offset, edx = ring bytes, ecx = EOP VRAM offset,
;          r8d = doorbell dword offset, r9d = WB slot (rptr; wptr at +8), [rsp+8] = 1 for MES/KIQ
;          (mes_v11_0_mqd_init), 0 for a compute queue (gfx_v11_0_compute_mqd_init))
mqd_init:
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
    mov r15,rcx
    mov ebx,r8d
    mov ebp,r9d
    mov eax,[rsp+64]
    mov [av_tmp_kind],eax
    mov rdi,r12
    mov esi,MQD_SIZE
    call vram_zero
    mov rdi,r15
    mov esi,4096
    call vram_zero
    mov rdi,r13
    mov esi,r14d
    call vram_zero
    mov rdi,r12
    call vva
    mov r11,rax                                     ; the MQD (CPU)
    mov dword [r11+MQD_header],0xC0310800
    mov dword [r11+MQD_compute_pipelinestat_enable],1
    mov dword [r11+MQD_compute_static_thread_mgmt_se0],-1
    mov dword [r11+MQD_compute_static_thread_mgmt_se1],-1
    mov dword [r11+MQD_compute_static_thread_mgmt_se2],-1
    mov dword [r11+MQD_compute_static_thread_mgmt_se3],-1
    mov dword [r11+MQD_compute_misc_reserved],7
    mov rdi,r15
    call vmc
    shr rax,8
    mov [r11+MQD_cp_hqd_eop_base_addr_lo],eax
    shr rax,32
    mov [r11+MQD_cp_hqd_eop_base_addr_hi],eax
    mov dword [r11+MQD_cp_hqd_eop_control],8         ; EOP_SIZE: 2^(8+1) dwords = 2 KB
    mov rdi,r12
    call vmc
    mov ecx,eax
    and ecx,0xfffffffc
    mov [r11+MQD_cp_mqd_base_addr_lo],ecx
    shr rax,32
    mov [r11+MQD_cp_mqd_base_addr_hi],eax
    mov dword [r11+MQD_cp_mqd_control],DEF_CP_MQD_CONTROL    ; VMID 0
    mov rdi,r13
    call vmc
    shr rax,8
    mov [r11+MQD_cp_hqd_pq_base_lo],eax
    shr rax,32
    mov [r11+MQD_cp_hqd_pq_base_hi],eax
    mov edi,VO_WB
    call vmc
    add rax,rbp
    mov ecx,eax
    and ecx,0xfffffffc
    mov [r11+MQD_cp_hqd_pq_rptr_report_addr_lo],ecx
    mov rcx,rax
    shr rcx,32
    and ecx,0xffff
    mov [r11+MQD_cp_hqd_pq_rptr_report_addr_hi],ecx
    add rax,8
    mov ecx,eax
    and ecx,0xfffffff8
    mov [r11+MQD_cp_hqd_pq_wptr_poll_addr_lo],ecx
    shr rax,32
    and eax,0xffff
    mov [r11+MQD_cp_hqd_pq_wptr_poll_addr_hi],eax
    ; PQ_CONTROL: QUEUE_SIZE = log2(ring dwords) - 1, UNORD_DISPATCH, PRIV_STATE, KMD_QUEUE
    mov ecx,r14d
    shr ecx,2
    bsr ecx,ecx
    dec ecx
    mov eax,DEF_CP_HQD_PQ_CONTROL
    and eax,~0x3f3f
    or eax,ecx
    or eax,(1 << 28) | (1 << 30) | (1 << 31)
    cmp dword [av_tmp_kind],0
    je .cq
    or eax,1 << 27                                  ; NO_UPDATE_RPTR (MES and KIQ)
    jmp .pqc
.cq:
    or eax,9 << 8                                   ; RPTR_BLOCK_SIZE: 4 KB
.pqc:
    mov [r11+MQD_cp_hqd_pq_control],eax
    mov eax,ebx
    shl eax,2
    or eax,1 << 30                                  ; DOORBELL_EN
    mov [r11+MQD_cp_hqd_pq_doorbell_control],eax
    mov dword [r11+MQD_cp_hqd_vmid],0
    mov dword [r11+MQD_cp_hqd_persistent_state],(DEF_CP_HQD_PERSISTENT_STATE & ~0x3ff00) | (0x55 << 8)
    mov dword [r11+MQD_cp_hqd_ib_control],DEF_CP_HQD_IB_CONTROL
    mov dword [r11+MQD_cp_hqd_iq_timer],DEF_CP_HQD_IQ_TIMER
    mov dword [r11+MQD_cp_hqd_quantum],DEF_CP_HQD_QUANTUM
    mov dword [r11+MQD_cp_hqd_active],1
    ; the ring's read and write pointers start at 0
    mov edi,VO_WB
    call vva
    mov qword [rax+rbp],0
    mov qword [rax+rbp+8],0
    call hdp_flush
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; kiq_init_registers (mes_v11_0_queue_init_register): the KIQ's HQD (me 3, pipe 1) written
; from its MQD through the RLC, then activated. The KIQ is the one queue a VF maps by hand.
kiq_init_registers:
    push rbx
    mov edi,VO_KIQ_MQD
    call vva
    mov rbx,rax
    mov edi,3
    mov esi,1
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    mov edi,GC_CP_HQD_VMID
    xor esi,esi
    call gc_w
    mov edi,GC_CP_HQD_PQ_DOORBELL_CONTROL
    xor esi,esi
    call gc_w
    mov edi,GC_CP_MQD_BASE_ADDR
    mov esi,[rbx+MQD_cp_mqd_base_addr_lo]
    call gc_w
    mov edi,GC_CP_MQD_BASE_ADDR_HI
    mov esi,[rbx+MQD_cp_mqd_base_addr_hi]
    call gc_w
    mov edi,GC_CP_MQD_CONTROL
    xor esi,esi
    call gc_w
    mov edi,GC_CP_HQD_PQ_BASE
    mov esi,[rbx+MQD_cp_hqd_pq_base_lo]
    call gc_w
    mov edi,GC_CP_HQD_PQ_BASE_HI
    mov esi,[rbx+MQD_cp_hqd_pq_base_hi]
    call gc_w
    mov edi,GC_CP_HQD_PQ_RPTR_REPORT_ADDR
    mov esi,[rbx+MQD_cp_hqd_pq_rptr_report_addr_lo]
    call gc_w
    mov edi,GC_CP_HQD_PQ_RPTR_REPORT_ADDR_HI
    mov esi,[rbx+MQD_cp_hqd_pq_rptr_report_addr_hi]
    call gc_w
    mov edi,GC_CP_HQD_PQ_CONTROL
    mov esi,[rbx+MQD_cp_hqd_pq_control]
    call gc_w
    mov edi,GC_CP_HQD_PQ_WPTR_POLL_ADDR
    mov esi,[rbx+MQD_cp_hqd_pq_wptr_poll_addr_lo]
    call gc_w
    mov edi,GC_CP_HQD_PQ_WPTR_POLL_ADDR_HI
    mov esi,[rbx+MQD_cp_hqd_pq_wptr_poll_addr_hi]
    call gc_w
    mov edi,GC_CP_HQD_PQ_DOORBELL_CONTROL
    mov esi,[rbx+MQD_cp_hqd_pq_doorbell_control]
    call gc_w
    mov edi,GC_CP_HQD_PERSISTENT_STATE
    mov esi,[rbx+MQD_cp_hqd_persistent_state]
    call gc_w
    mov edi,GC_CP_HQD_ACTIVE
    mov esi,1
    call gc_w
    mov edi,GC_CP_HQD_ACTIVE
    call gc_r
    LOG "kiq: HQD me 3 pipe 1 active ("
    LOGX rax
    LOG ")"
    LOGNL
    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    pop rbx
    ret

; ---- rings (PM4 for KIQ and the compute queue, API frames for MES) -----------------
; A ring: [r+0] VRAM offset, [r+8] bytes, [r+16] wptr (dwords, 64-bit), [r+24] doorbell dword
; offset, [r+28] WB slot.
%define R_OFF   0
%define R_BYTES 8
%define R_WPTR  16
%define R_DB    24
%define R_WB    28

; ring_put(rdi = ring, esi = dword)
ring_put:
    push rbx
    mov rbx,rdi
    mov rax,[rbx+R_WPTR]
    mov rcx,[rbx+R_BYTES]
    shr rcx,2
    dec rcx
    and rax,rcx
    mov rcx,[av_vram]
    add rcx,[rbx+R_OFF]
    mov [rcx+rax*4],esi
    inc qword [rbx+R_WPTR]
    pop rbx
    ret

; ring_commit(rdi = ring): the write pointer to its WB slot and its doorbell (64-bit)
ring_commit:
    push rbx
    mov rbx,rdi
    call hdp_flush
    mov edi,VO_WB
    call vva
    mov ecx,[rbx+R_WB]
    mov rdx,[rbx+R_WPTR]
    mov [rax+rcx+8],rdx
    call hdp_flush
    mov eax,[rbx+R_DB]
    mov rcx,[av_db]
    mov rdx,[rbx+R_WPTR]
    mov [rcx+rax*4],rdx
    pop rbx
    ret

; wait_wb(edi = WB byte offset, esi = value, edx = timeout ms) -> eax 0 when the dword equals
; the value, -1 on timeout
wait_wb:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    imul r14,r14,1000
    call now_us
    mov rbx,rax
    mov [av_wb_serviced],rax
.w:
    mov edi,VO_WB
    call vva
    mov eax,[rax+r12]
    cmp eax,r13d
    je .ok
    pause
    call now_us
    ; the host's mailbox and the VF2PF heartbeat once a millisecond, not on
    ; every poll: their register reads would add tens of microseconds to a fence
    mov rcx,rax
    sub rcx,[av_wb_serviced]
    cmp rcx,1000
    jb .t
    mov [av_wb_serviced],rax
    call vf2pf_heartbeat
    call mbox_service
    call now_us
.t:
    sub rax,rbx
    cmp rax,r14
    jb .w
    mov eax,-1
    jmp .out
.ok:
    call now_us
    sub rax,rbx
    mov [av_wait_us],rax
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; pm4_write_wb(rdi = ring, esi = WB byte offset, edx = value): WRITE_DATA to memory, confirmed
pm4_write_wb:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12d,esi
    mov r13d,edx
    mov rdi,rbx
    mov esi,PKT3(PKT3_WRITE_DATA, 3)
    call ring_put
    mov rdi,rbx
    mov esi,WRITE_DATA_DST_MEM | WR_CONFIRM
    call ring_put
    mov edi,VO_WB
    call vmc
    add rax,r12
    push rax
    mov rdi,rbx
    mov esi,eax
    call ring_put
    pop rax
    shr rax,32
    mov rdi,rbx
    mov esi,eax
    call ring_put
    mov rdi,rbx
    mov esi,r13d
    call ring_put
    pop r13
    pop r12
    pop rbx
    ret

; ring_test(rdi = ring, esi = magic) -> eax 0 / -1: WRITE_DATA the magic to WB_SCRATCH, wait 1 s
ring_test:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rdi
    mov r12d,esi
    mov edi,VO_WB
    call vva
    mov dword [rax+WB_SCRATCH],0xCAFEDEAD
    mov rdi,rbx
    mov esi,WB_SCRATCH
    mov edx,r12d
    call pm4_write_wb
    mov rdi,rbx
    call ring_commit
    mov edi,WB_SCRATCH
    mov esi,r12d
    mov edx,[av_ring_wait_ms]
    call wait_wb
    add rsp,8
    pop r12
    pop rbx
    ret

; kiq_map_mes -> eax 0 / -1 (mes_v11_0_kiq_enable_queue): the KIQ maps the MES scheduler queue
; (MAP_QUEUES: me 2, pipe 0, queue 0, engine 5) from its MQD, then a ring test on the KIQ.
kiq_map_mes:
    push rbx
    lea rbx,[ring_kiq]
    mov rdi,rbx
    mov esi,PKT3(PKT3_MAP_QUEUES, 5)
    call ring_put
    mov rdi,rbx
    mov esi,(2 << 18) | (5 << 26) | (1 << 29)       ; ME 2, ENGINE_SEL 5, NUM_QUEUES 1
    call ring_put
    mov rdi,rbx
    mov esi,(DB_MES_RING0 * 2) << 2                 ; DOORBELL_OFFSET
    call ring_put
    mov edi,VO_MES_MQD
    call vmc
    push rax
    mov rdi,rbx
    mov esi,eax
    call ring_put
    pop rax
    shr rax,32
    mov rdi,rbx
    mov esi,eax
    call ring_put
    mov edi,VO_WB
    call vmc
    add rax,WB_MES_WPTR
    push rax
    mov rdi,rbx
    mov esi,eax
    call ring_put
    pop rax
    shr rax,32
    mov rdi,rbx
    mov esi,eax
    call ring_put
    mov rdi,rbx
    mov esi,0x0BADC0DE
    call ring_test
    test eax,eax
    jnz .bad
    LOG "kiq: MAP_QUEUES (MES scheduler) done, ring test passed in "
    LOGD qword [av_wait_us]
    LOG " us"
    LOGNL
    xor eax,eax
    jmp .out
.bad:
    LOG "kiq: ring test failed (KIQ rptr "
    mov edi,VO_WB
    call vva
    mov eax,[rax+WB_KIQ_RPTR]
    LOGX rax
    LOG ")"
    LOGNL
    mov eax,-1
.out:
    pop rbx
    ret

; mes_submit(rsi = 256-byte frame in RAM, edi = byte offset of its api_status) -> eax 0 / -1:
; the frame with its completion fence (WB_MES_FENCE, a new sequence number) on the MES ring.
mes_submit:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13d,edi
    inc dword [av_mes_seq]
    mov edi,VO_WB
    call vmc
    add rax,WB_MES_FENCE
    mov [r12+r13],rax                   ; api_completion_fence_addr
    mov eax,[av_mes_seq]
    mov [r12+r13+8],rax                 ; api_completion_fence_value
    xor ebx,ebx
.c:
    lea rdi,[ring_mes]
    mov esi,[r12+rbx*4]
    call ring_put
    inc ebx
    cmp ebx,64
    jb .c
    lea rdi,[ring_mes]
    call ring_commit
    mov edi,WB_MES_FENCE
    mov esi,[av_mes_seq]
    mov edx,3000
    call wait_wb
    pop r13
    pop r12
    pop rbx
    ret

; mes_frame_clear(edi = opcode) -> rax = g_frame, zeroed, header set
mes_frame_clear:
    push rdi
    lea rdi,[g_frame]
    mov ecx,64
    xor eax,eax
    rep stosd
    pop rdi
    shl edi,4
    or edi,MES_API_TYPE_SCHEDULER | (64 << 12)
    lea rax,[g_frame]
    mov [rax],edi
    ret

; mes_hw_init -> eax 0 / -1 (mes_v11_0_hw_init): SET_HW_RSRC, SET_HW_RSRC_1,
; QUERY_SCHEDULER_STATUS, with the resources amdgpu gives it (amdgpu_mes_init).
mes_hw_init:
    push rbx
    push r12
    sub rsp,8
    mov edi,VO_SCH_CTX
    mov esi,0x2000
    call vram_zero
    mov edi,VO_RES1
    mov esi,128 * 4096
    call vram_zero
    mov edi,MES_SCH_API_SET_HW_RSRC
    call mes_frame_clear
    mov rbx,rax
    mov dword [rbx+HWR_vmid_mask_mmhub],0xff00
    mov dword [rbx+HWR_vmid_mask_gfxhub],0xff00
    mov dword [rbx+HWR_gds_size],0x1000
    mov dword [rbx+HWR_paging_vmid],0
    xor ecx,ecx
.cm:
    mov dword [rbx+HWR_compute_hqd_mask+rcx*4],0xe  ; queue 0 of each pipe is the kernel's
    inc ecx
    cmp ecx,4
    jb .cm
    mov dword [rbx+HWR_gfx_hqd_mask],0x2
    mov dword [rbx+HWR_sdma_hqd_mask],0xfc
    mov dword [rbx+HWR_sdma_hqd_mask+4],0xfc
    xor ecx,ecx
.ad:
    lea eax,[0x200 + rcx*2]                         ; aggregated doorbells: unused dword slots
    mov [rbx+HWR_aggregated_doorbells+rcx*4],eax
    inc ecx
    cmp ecx,5
    jb .ad
    mov edi,VO_SCH_CTX
    call vmc
    mov [rbx+HWR_g_sch_ctx_gpu_mc_ptr],rax
    mov edi,VO_QUERY_FENCE
    call vmc
    mov [rbx+HWR_query_status_fence_gpu_mc_ptr],rax
    ; the IP bases, segments 0..4, as the discovery table gives them
    lea rsi,[bases_gc]
    xor ecx,ecx
.b:
    mov eax,[rsi+rcx*4]
    mov [rbx+HWR_gc_base+rcx*4],eax
    mov eax,[rsi+20+rcx*4]
    mov [rbx+HWR_mmhub_base+rcx*4],eax
    mov eax,[rsi+40+rcx*4]
    mov [rbx+HWR_osssys_base+rcx*4],eax
    inc ecx
    cmp ecx,5
    jb .b
    ; disable_reset, use_different_vmid_compute, disable_mes_log, enable_level_process_quantum_check,
    ; enable_reg_active_poll
    mov dword [rbx+HWR_flags],(1 << 0) | (1 << 1) | (1 << 2) | (1 << 6) | (1 << 10)
    mov dword [rbx+HWR_oversubscription_timer],50
    mov rsi,rbx
    mov edi,HWR_api_status
    call mes_submit
    LOG "mes: SET_HW_RSRC -> "
    LOGD rax
    LOGNL
    test eax,eax
    jnz .fail
    mov eax,[av_mes_ver]
    and eax,0xfff
    cmp eax,0x52
    jb .q
    mov edi,MES_SCH_API_SET_HW_RSRC_1
    call mes_frame_clear
    mov rbx,rax
    mov dword [rbx+HWR1_flags],1                    ; enable_mes_info_ctx
    mov edi,VO_RES1
    call vmc
    mov [rbx+HWR1_cleaner_shader_fence_mc_addr],rax
    mov rsi,rbx
    mov edi,HWR1_api_status
    call mes_submit
    LOG "mes: SET_HW_RSRC_1 -> "
    LOGD rax
    LOGNL
    test eax,eax
    jnz .fail
.q:
    mov edi,MES_SCH_API_QUERY_SCHEDULER_STATUS
    call mes_frame_clear
    mov rsi,rax
    mov edi,QS_api_status
    call mes_submit
    LOG "mes: QUERY_SCHEDULER_STATUS -> "
    LOGD rax
    LOGNL
    test eax,eax
    jnz .fail
    xor eax,eax
    jmp .out
.fail:
    mov eax,-1
.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; kcq_add -> eax 0 / -1 (gfx_v11_0_kcq_init_queue + mes_v11_0_map_legacy_queue): the compute
; queue's MQD (MEC 1, pipe 0, queue 0, VMID 0, PM4), mapped by MES as a legacy kernel queue,
; then a ring test through its doorbell.
kcq_add:
    push rbx
    sub rsp,16
    mov qword [rsp],0                               ; compute queue MQD form
    mov edi,VO_KCQ_MQD
    mov esi,VO_KCQ_RING
    mov edx,KCQ_RING_BYTES
    mov ecx,VO_KCQ_EOP
    mov r8d,DB_MEC_RING0 * 2
    mov r9d,WB_KCQ_RPTR
    call mqd_init
    mov edi,VO_KCQ_MQD                              ; a kernel queue keeps its HQD inactive until mapped
    call vva
    mov dword [rax+MQD_cp_hqd_active],0
    ; as amdgpu's kernel compute queue: tunnel dispatch, pipe priority 2, queue priority 15
    or dword [rax+MQD_cp_hqd_pq_control],1 << 29
    mov dword [rax+MQD_cp_hqd_pipe_priority],2
    mov dword [rax+MQD_cp_hqd_queue_priority],15
    call hdp_flush
    mov edi,MES_SCH_API_ADD_QUEUE
    call mes_frame_clear
    mov rbx,rax
    mov dword [rbx+AQ_pipe_id],0
    mov dword [rbx+AQ_queue_id],0
    mov dword [rbx+AQ_doorbell_offset],DB_MEC_RING0 * 2
    mov edi,VO_KCQ_MQD
    call vmc
    mov [rbx+AQ_mqd_addr],rax
    mov edi,VO_WB
    call vmc
    add rax,WB_KCQ_WPTR
    mov [rbx+AQ_wptr_addr],rax
    mov dword [rbx+AQ_queue_type],MES_QUEUE_TYPE_COMPUTE
    mov dword [rbx+AQ_flags],1 << 13                ; map_legacy_kq
    mov rsi,rbx
    mov edi,AQ_api_status
    call mes_submit
    LOG "mes: ADD_QUEUE (legacy compute queue, MEC 1 pipe 0 queue 0) -> "
    LOGD rax
    LOGNL
    test eax,eax
    jnz .out
    lea rdi,[ring_kcq]
    mov esi,0x600DF00D
    call ring_test
    test eax,eax
    jnz .bad
    LOG "kcq: ring test passed in "
    LOGD qword [av_wait_us]
    LOG " us"
    LOGNL
    xor eax,eax
    jmp .out
.bad:
    LOG "kcq: ring test failed (rptr "
    mov edi,VO_WB
    call vva
    mov eax,[rax+WB_KCQ_RPTR]
    LOGX rax
    LOG ")"
    LOGNL
    mov eax,-1
.out:
    add rsp,16
    pop rbx
    ret

; gfx_bringup -> eax 0 / -1: everything after the PSP, in amdgpu's order (gfx_v11_0_hw_init,
; gfx_v11_0_cp_resume, mes_v11_0_kiq_hw_init, mes_v11_0_hw_init, gfx_v11_0_kcq_resume)
gfx_bringup:
    sub rsp,8
    call gfx_wait_autoload
    test eax,eax
    jnz .out
    call gfx_config_rs64
    call gfx_vm0
    call uq_vmids
    call gfx_constants
    call gfx_doorbells
    call gfx_cp_enable
    call mes_enable
    ; KIQ: RLC_CP_SCHEDULERS names it (me 3 pipe 1 queue 0, valid), its MQD, its HQD
    mov edi,GC_RLC_CP_SCHEDULERS
    call gc_r
    and eax,0xffffff00
    or eax,(3 << 5) | (1 << 3) | 0x80
    mov esi,eax
    mov edi,GC_RLC_CP_SCHEDULERS
    call gc_w
    sub rsp,16
    mov qword [rsp],1                               ; the MES/KIQ MQD form
    mov edi,VO_KIQ_MQD
    mov esi,VO_KIQ_RING
    mov edx,KIQ_RING_BYTES
    mov ecx,VO_KIQ_EOP
    mov r8d,DB_MES_RING1 * 2
    mov r9d,WB_KIQ_RPTR
    call mqd_init
    add rsp,16
    call kiq_init_registers
    ; the MES scheduler queue: its MQD, mapped by the KIQ
    sub rsp,16
    mov qword [rsp],1
    mov edi,VO_MES_MQD
    mov esi,VO_MES_RING
    mov edx,MES_RING_BYTES
    mov ecx,VO_MES_EOP
    mov r8d,DB_MES_RING0 * 2
    mov r9d,WB_MES_RPTR
    call mqd_init
    add rsp,16
    call kiq_map_mes
    test eax,eax
    jnz .out
    call mes_hw_init
    test eax,eax
    jnz .out
    cmp byte [av_kcq_late],0
    jne .out
    call kcq_add
.out:
    add rsp,8
    ret

; kcq_remove -> eax 0 / -1 (mes_v11_0_unmap_legacy_queue): MES unmaps the compute queue
kcq_remove:
    sub rsp,8
    mov edi,MES_SCH_API_REMOVE_QUEUE
    call mes_frame_clear
    mov dword [rax+RQ_doorbell_offset],DB_MEC_RING0 * 2
    mov dword [rax+RQ_flags],1 << 3                 ; unmap_legacy_queue
    mov dword [rax+RQ_pipe_id],0
    mov dword [rax+RQ_queue_id],0
    mov dword [rax+RQ_queue_type],MES_QUEUE_TYPE_COMPUTE
    mov rsi,rax
    mov edi,RQ_api_status
    call mes_submit
    LOG "mes: REMOVE_QUEUE (compute queue) -> "
    LOGD rax
    LOGNL
    add rsp,8
    ret

; hqd_dequeue(edi = me, esi = pipe) (mes_v11_0_kiq_dequeue): ask the HQD to drain, wait for
; it to go inactive, then clear its doorbell and pointers
hqd_dequeue:
    push rbx
    push r12
    push r13
    mov r12d,edi
    mov r13d,esi
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    mov edi,GC_CP_HQD_ACTIVE
    call gc_r
    test eax,1
    jz .idle
    mov edi,GC_CP_HQD_DEQUEUE_REQUEST
    mov esi,1
    call gc_w
    mov ebx,1000
.w:
    mov edi,GC_CP_HQD_ACTIVE
    call gc_r
    test eax,1
    jz .idle
    mov edi,10
    call udelay
    dec ebx
    jnz .w
    LOG "fini: HQD me "
    LOGD r12
    LOG " pipe "
    LOGD r13
    LOG " stayed active"
    LOGNL
.idle:
    mov edi,GC_CP_HQD_PQ_DOORBELL_CONTROL
    mov esi,1 << 31                                 ; DOORBELL_HIT, not enabled
    call gc_w
    mov edi,GC_CP_HQD_PQ_DOORBELL_CONTROL
    xor esi,esi
    call gc_w
    mov edi,GC_CP_HQD_PQ_WPTR_LO
    xor esi,esi
    call gc_w
    mov edi,GC_CP_HQD_PQ_WPTR_HI
    xor esi,esi
    call gc_w
    mov edi,GC_CP_HQD_PQ_RPTR
    xor esi,esi
    call gc_w
    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    pop r13
    pop r12
    pop rbx
    ret

; gfx_fini -> eax 0 / -1 (amdgpu's unload under SR-IOV: REQ_GPU_FINI_ACCESS, the queues
; unmapped and the MES pipes dequeued and halted (gfx_v11_0_hw_fini, mes_v11_0_kiq_hw_fini),
; REL_GPU_FINI_ACCESS)
gfx_fini:
    sub rsp,8
    mov edi,IDH_REQ_GPU_FINI_ACCESS
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call mbox_request
    test eax,eax
    jnz .out
    cmp byte [av_uq_on],0
    je .kcq
    call uq_remove
.kcq:
    call kcq_remove
    mov edi,3                                       ; the MES scheduler queue
    xor esi,esi
    call hqd_dequeue
    mov edi,3                                       ; the KIQ
    mov esi,1
    call hqd_dequeue
    mov edi,GC_RLC_CP_SCHEDULERS                    ; no KIQ any more (mes_v11_0_kiq_clear)
    call gc_r
    and eax,~0xff
    mov esi,eax
    mov edi,GC_RLC_CP_SCHEDULERS
    call gc_w
    mov edi,GC_CP_MES_CNTL                          ; MES halted, pipes in reset, icache invalid
    mov esi,(1 << 30) | (1 << 16) | (1 << 17) | (1 << 4)
    call gc_w
    mov edi,GC_CP_MEC_RS64_CNTL                     ; MEC halted
    mov esi,(1 << 30)
    call gc_w
    LOG "fini: queues unmapped, MES and MEC halted"
    LOGNL
    mov edi,IDH_REL_GPU_FINI_ACCESS
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call mbox_request
.out:
    add rsp,8
    ret

section .data
align 8
; rings: VRAM offset, bytes, wptr, doorbell dword offset, WB slot
ring_kiq:   dq VO_KIQ_RING, KIQ_RING_BYTES, 0
            dd DB_MES_RING1 * 2, WB_KIQ_RPTR
ring_mes:   dq VO_MES_RING, MES_RING_BYTES, 0
            dd DB_MES_RING0 * 2, WB_MES_RPTR
ring_kcq:   dq VO_KCQ_RING, KCQ_RING_BYTES, 0
            dd DB_MEC_RING0 * 2, WB_KCQ_RPTR
; IP bases, segments 0..4 (this VF's discovery table): GC, MMHUB, OSSSYS
bases_gc:   dd 0x1260, 0xa000, 0x1c000, 0x2402c00, 0
bases_mm:   dd 0x1a000, 0x2408800, 0, 0, 0
bases_oss:  dd 0x10a0, 0x240a000, 0, 0, 0
av_ring_wait_ms: dd 1000                            ; ring_test's wait

section .bss
alignb 8
av_wait_us:     resq 1
av_wb_serviced: resq 1                              ; wait_wb: last mailbox/heartbeat service
av_mes_ver:     resd 2
av_mes_seq:     resd 1
av_tmp_kind:    resd 1
av_kcq_late:    resb 1                              ; map the compute queue after full access ends
alignb 16
g_frame:        resd 64
section .text
