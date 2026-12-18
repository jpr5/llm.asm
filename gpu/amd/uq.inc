; ============================================================================
; gpu/amd/uq.inc -- a process queue: what ROCm's KFD gives a user queue on
; this VF, with TIE's own page tables. MES schedules it (and saves and
; restores it when the host switches VFs); it runs in a VMID MES assigns
; (8..15). Its page tables map GPU VA = MC address onto the VF's VRAM with
; 2 MB pages, so every address the driver hands out means the same in VMID 0
; and in the process VMID. (kfd_mqd_manager_v11.c init_mqd/update_mqd,
; kfd_device_queue_manager.c add_queue_mes, mes_v11_0_add_hw_queue,
; gfxhub_v3_0_setup_vmid_config, gfx_v11_0_constants_init.)
; ============================================================================
%define PTE_VALID       (1 << 0)
%define PTE_EXEC        (1 << 4)
%define PTE_READ        (1 << 5)
%define PTE_WRITE       (1 << 6)
%define PTE_FRAG(x)     ((x) << 7)
%define PDE_PTE         (1 << 54)
%define VM_CNTX_CNTL    0x007ffe07      ; GCVM_CONTEXT1..15_CNTL as amdgpu writes it: on, 4 levels,
                                        ; 9-bit blocks, every protection fault reported
%if UQ_RING_BYTES == 0x40000
%define UQ_QUEUE_SIZE   15              ; log2(ring dwords) - 1
%elif UQ_RING_BYTES == 0x10000
%define UQ_QUEUE_SIZE   13
%else
%error "UQ_QUEUE_SIZE for this UQ_RING_BYTES"
%endif
%define PT_GB           32              ; GB of VRAM the process page tables map (NV24: 25.7)
; MESAPI__SUSPEND / MESAPI__RESUME (mes_v11_api_def.h, pack 4): byte offsets
%define MES_SCH_API_SUSPEND     6
%define MES_SCH_API_RESUME      7
%define SUSP_flags              4
%define SUSP_fence_addr         16
%define SUSP_fence_value        24
%define SUSP_api_status         28
%define RES_flags               4
%define RES_api_status          16
%define WB_UQ_SUSP              0x90

section .text

; uq_vmids (in full access): contexts 1..15 as amdgpu sets them (4-level tables over a 48-bit
; VA range), and the per-VMID shader memory config of the KFD VMIDs 8..15
uq_vmids:
    push rbx
    xor ebx,ebx
.c:
    lea edi,[GC_GCVM_CONTEXT1_CNTL + rbx]
    mov esi,VM_CNTX_CNTL
    call gc_w
    lea edi,[GC_GCVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32 + rbx*2]
    xor esi,esi
    call gc_w
    lea edi,[GC_GCVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32 + rbx*2]
    xor esi,esi
    call gc_w
    lea edi,[GC_GCVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32 + rbx*2]
    mov esi,0xffffffff
    call gc_w
    lea edi,[GC_GCVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32 + rbx*2]
    mov esi,0xf
    call gc_w
    inc ebx
    cmp ebx,15
    jb .c
    mov ebx,8
.v:
    xor edi,edi
    xor esi,esi
    xor edx,edx
    mov ecx,ebx
    call grbm_select
    mov edi,GC_SH_MEM_CONFIG
    mov esi,0xc00c
    call gc_w
    mov edi,GC_SH_MEM_BASES
    mov esi,0x00010002              ; private aperture 1 << 48, shared 2 << 48 (KFD's)
    call gc_w
    inc ebx
    cmp ebx,16
    jb .v
    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    pop rbx
    ret

; uq_page_tables: PDB2 -> PDB1 -> PDB0 (2 MB pages as PTEs, PDE_PTE), mapping VA av_pt_va + x
; onto VRAM x for x < PT_GB GB (av_pt_va: av_fb_mc for the process queue, VRAM_ALIAS for VMID 0's
; cached VRAM; 512 GB aligned)
uq_page_tables:
    push rbx
    push r12
    mov edi,VO_PT
    mov esi,(2 + PT_GB) * 4096
    call vram_zero
    mov rbx,[av_vram]
    ; PDB2: the entry covering av_fb_mc (VA bits 47..39)
    mov rax,[av_pt_va]
    shr rax,39
    and eax,511
    mov rcx,VO_PT + 4096                    ; PDB1's VRAM address
    or rcx,PTE_VALID
    mov [rbx+VO_PT+rax*8],rcx
    ; PDB1: PT_GB entries from the GB av_fb_mc is in (VA bits 38..30)
    mov rax,[av_pt_va]
    shr rax,30
    and eax,511
    xor ecx,ecx
.p1:
    lea rdx,[rcx+2]
    shl rdx,12
    add rdx,VO_PT                           ; PDB0 number ecx
    or rdx,PTE_VALID
    lea r8,[rax+rcx]
    mov [rbx+VO_PT+4096+r8*8],rdx
    inc ecx
    cmp ecx,PT_GB
    jb .p1
    ; PDB0s: 512 x 2 MB each
    xor ecx,ecx                             ; 2 MB page index over all of them
    mov r12,PDE_PTE | PTE_FRAG(9) | PTE_VALID | PTE_EXEC | PTE_READ | PTE_WRITE
.p0:
    mov rdx,rcx
    shl rdx,21
    or rdx,r12
    mov [rbx+VO_PT+2*4096+rcx*8],rdx
    inc ecx
    cmp ecx,PT_GB * 512
    jb .p0
    call hdp_flush
    pop r12
    pop rbx
    ret

; uq_add -> eax 0 / -1: the process queue's MQD (init_mqd/update_mqd for a PM4 compute queue,
; no CWSR), then MES ADD_QUEUE (add_queue_mes), then a ring test through its doorbell
uq_add:
    push rbx
    push r12
    sub rsp,8
    mov rax,[av_fb_mc]
    mov [av_pt_va],rax
    call uq_page_tables
    mov edi,VO_PROC_CTX
    mov esi,0x2000
    call vram_zero
    mov edi,VO_UQ_RING
    mov esi,UQ_RING_BYTES
    call vram_zero
    mov edi,VO_UQ_EOP
    mov esi,4096
    call vram_zero
    mov edi,VO_UQ_MQD
    mov esi,MQD_SIZE
    call vram_zero
    mov edi,VO_WB
    call vva
    mov qword [rax+WB_UQ_RPTR],0
    mov qword [rax+WB_UQ_WPTR],0
    mov edi,VO_UQ_MQD
    call vva
    mov rbx,rax
    mov dword [rbx+MQD_header],0xC0310800
    mov dword [rbx+MQD_compute_pipelinestat_enable],1
    mov dword [rbx+MQD_compute_static_thread_mgmt_se0],-1
    mov dword [rbx+MQD_compute_static_thread_mgmt_se1],-1
    mov dword [rbx+MQD_compute_static_thread_mgmt_se2],-1
    mov dword [rbx+MQD_compute_static_thread_mgmt_se3],-1
    mov dword [rbx+MQD_cp_hqd_persistent_state],1 | (0x55 << 8)     ; PRELOAD_REQ, PRELOAD_SIZE
    ; RPTR_BLOCK_SIZE 5, UNORD_DISPATCH, QUEUE_SIZE log2(ring dwords) - 1
    mov dword [rbx+MQD_cp_hqd_pq_control],(5 << 8) | (1 << 28) | UQ_QUEUE_SIZE
    mov dword [rbx+MQD_cp_mqd_control],1 << 8                       ; PRIV_STATE
    mov edi,VO_UQ_MQD
    call vmc
    mov [rbx+MQD_cp_mqd_base_addr_lo],eax
    shr rax,32
    mov [rbx+MQD_cp_mqd_base_addr_hi],eax
    mov dword [rbx+MQD_cp_hqd_quantum],1 | (1 << 4) | (1 << 8)     ; QUANTUM_EN, SCALE 1, DURATION 1
    mov dword [rbx+MQD_cp_hqd_hq_status0],1 << 14
    mov edi,VO_UQ_RING
    call vmc
    shr rax,8
    mov [rbx+MQD_cp_hqd_pq_base_lo],eax
    shr rax,32
    mov [rbx+MQD_cp_hqd_pq_base_hi],eax
    mov edi,VO_WB
    call vmc
    lea rcx,[rax+WB_UQ_RPTR]
    mov [rbx+MQD_cp_hqd_pq_rptr_report_addr_lo],ecx
    shr rcx,32
    mov [rbx+MQD_cp_hqd_pq_rptr_report_addr_hi],ecx
    lea rcx,[rax+WB_UQ_WPTR]
    mov [rbx+MQD_cp_hqd_pq_wptr_poll_addr_lo],ecx
    shr rcx,32
    mov [rbx+MQD_cp_hqd_pq_wptr_poll_addr_hi],ecx
    mov dword [rbx+MQD_cp_hqd_pq_doorbell_control],DB_UQ_DW << 2
    mov dword [rbx+MQD_cp_hqd_ib_control],3 << 20
    mov dword [rbx+MQD_cp_hqd_eop_control],8
    mov edi,VO_UQ_EOP
    call vmc
    shr rax,8
    mov [rbx+MQD_cp_hqd_eop_base_addr_lo],eax
    shr rax,32
    mov [rbx+MQD_cp_hqd_eop_base_addr_hi],eax
    call hdp_flush
    ; ADD_QUEUE
    mov edi,MES_SCH_API_ADD_QUEUE
    call mes_frame_clear
    mov rbx,rax
    mov dword [rbx+AQ_process_id],1
    mov qword [rbx+AQ_page_table_base_addr],VO_PT | PTE_VALID
    mov qword [rbx+AQ_process_va_start],0
    mov rax,0xFFFFFFFFF
    mov [rbx+AQ_process_va_end],rax
    mov qword [rbx+AQ_process_quantum],100000       ; 10 ms in 100 ns units
    mov edi,VO_PROC_CTX
    call vmc
    mov [rbx+AQ_process_context_addr],rax
    mov qword [rbx+AQ_gang_quantum],10000           ; 1 ms
    mov edi,VO_GANG_CTX
    call vmc
    mov [rbx+AQ_gang_context_addr],rax
    mov dword [rbx+AQ_inprocess_gang_priority],1    ; normal
    mov dword [rbx+AQ_gang_global_priority_level],1
    mov dword [rbx+AQ_doorbell_offset],DB_UQ_DW
    mov edi,VO_UQ_MQD
    call vmc
    mov [rbx+AQ_mqd_addr],rax
    mov edi,VO_WB
    call vmc
    add rax,WB_UQ_WPTR
    mov [rbx+AQ_wptr_addr],rax                      ; the MC address (MES API version >= 2)
    mov dword [rbx+AQ_queue_type],MES_QUEUE_TYPE_COMPUTE
    mov dword [rbx+AQ_vm_context_cntl],VM_CNTX_CNTL
    mov dword [rbx+AQ_flags],1 << 9                 ; is_kfd_process
    mov dword [rbx+AQ_gds_size],UQ_RING_BYTES / 4   ; queue size in dwords (MES reads it here)
    mov rsi,rbx
    mov edi,AQ_api_status
    call mes_submit
    LOG "mes: ADD_QUEUE (process queue, PM4, VMID from MES) -> "
    LOGD rax
    LOGNL
    test eax,eax
    jnz .out
    cmp byte [av_uq_kick],0
    je .test
    call uq_kick
.test:
    mov eax,[av_uq_wait_ms]
    test eax,eax
    jz .w
    mov [av_ring_wait_ms],eax
.w:
    lea rdi,[ring_uq]
    mov esi,0x0DDBA11
    call ring_test
    mov dword [av_ring_wait_ms],1000
    test eax,eax
    jnz .bad
    LOG "uq: ring test passed in "
    LOGD qword [av_wait_us]
    LOG " us; MQD VMID "
    mov edi,VO_UQ_MQD
    call vva
    mov eax,[rax+MQD_cp_hqd_vmid]
    LOGD rax
    LOGNL
    xor eax,eax
    jmp .out
.bad:
    LOG "uq: ring test failed (rptr "
    mov edi,VO_WB
    call vva
    mov ecx,[rax+WB_UQ_RPTR]
    LOGX rcx
    LOG ", MQD active "
    mov edi,VO_UQ_MQD
    call vva
    mov ecx,[rax+MQD_cp_hqd_active]
    LOGX rcx
    LOG ")"
    LOGNL
    call uq_diag
    mov eax,-1
.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; uq_diag: what the process queue's MQD holds after MES had it (the fields the CP and MES
; write back), and MES's own answer to QUERY_SCHEDULER_STATUS
uq_diag:
    push rbx
    mov edi,VO_UQ_MQD
    call vva
    mov rbx,rax
    LOG "uq: MQD vmid "
    mov eax,[rbx+MQD_cp_hqd_vmid]
    LOGX rax
    LOG " pq_rptr "
    mov eax,[rbx+MQD_cp_hqd_pq_rptr]
    LOGX rax
    LOG " pq_wptr "
    mov eax,[rbx+MQD_cp_hqd_pq_wptr_lo]
    LOGX rax
    LOG " dequeue_request "
    mov eax,[rbx+MQD_cp_hqd_dequeue_request]
    LOGX rax
    LOG " hq_status0 "
    mov eax,[rbx+MQD_cp_hqd_hq_status0]
    LOGX rax
    LOG " persistent_state "
    mov eax,[rbx+MQD_cp_hqd_persistent_state]
    LOGX rax
    LOG " pq_control "
    mov eax,[rbx+MQD_cp_hqd_pq_control]
    LOGX rax
    LOGNL
    mov edi,VO_WB
    call vva
    LOG "uq: wptr poll slot "
    mov rcx,[rax+WB_UQ_WPTR]
    LOGX rcx
    LOGNL
    mov edi,MES_SCH_API_QUERY_SCHEDULER_STATUS
    call mes_frame_clear
    mov rsi,rax
    mov edi,QS_api_status
    call mes_submit
    LOG "uq: QUERY_SCHEDULER_STATUS -> "
    LOGD rax
    LOGNL
    pop rbx
    ret

; uq_kick (TIE_AMDVF_UQKICK / run ... uqkick): MES SUSPEND then RESUME of every gang, as a
; world switch would have MES do, so the scheduler maps the process queue it holds
uq_kick:
    push rbx
    mov edi,VO_WB
    call vva
    mov qword [rax+WB_UQ_SUSP],0
    mov edi,MES_SCH_API_SUSPEND
    call mes_frame_clear
    mov rbx,rax
    mov dword [rbx+SUSP_flags],1                    ; suspend_all_gangs
    mov edi,VO_WB
    call vmc
    add rax,WB_UQ_SUSP
    mov [rbx+SUSP_fence_addr],rax
    mov dword [rbx+SUSP_fence_value],1
    mov rsi,rbx
    mov edi,SUSP_api_status
    call mes_submit
    LOG "mes: SUSPEND (all gangs) -> "
    LOGD rax
    mov edi,VO_WB
    call vva
    LOG ", suspend fence "
    mov rcx,[rax+WB_UQ_SUSP]
    LOGX rcx
    LOGNL
    mov edi,MES_SCH_API_RESUME
    call mes_frame_clear
    mov dword [rax+RES_flags],1                     ; resume_all_gangs
    mov rsi,rax
    mov edi,RES_api_status
    call mes_submit
    LOG "mes: RESUME (all gangs) -> "
    LOGD rax
    LOGNL
    pop rbx
    ret

; uq_remove (mes_v11_0_remove_hw_queue): MES unmaps the process queue
uq_remove:
    sub rsp,8
    mov edi,MES_SCH_API_REMOVE_QUEUE
    call mes_frame_clear
    mov dword [rax+RQ_doorbell_offset],DB_UQ_DW
    push rax
    mov edi,VO_GANG_CTX
    call vmc
    mov rcx,rax
    pop rax
    mov [rax+RQ_gang_context_addr],rcx
    mov rsi,rax
    mov edi,RQ_api_status
    call mes_submit
    LOG "mes: REMOVE_QUEUE (process queue) -> "
    LOGD rax
    LOGNL
    add rsp,8
    ret

; uq_use -> eax 0 / -1: add the process queue and send the kernels there from now on
uq_use:
    sub rsp,8
    call uq_add
    test eax,eax
    jnz .out
    lea rax,[ring_uq]
    mov [av_q],rax
    mov dword [av_q_fence],WB_UQ_FENCE
    mov dword [av_q_mqd],VO_UQ_MQD
    mov byte [av_uq_on],1
    xor eax,eax
.out:
    add rsp,8
    ret

section .bss
alignb 8
av_pt_va:   resq 1
av_uq_on:   resb 1
av_uq_kick: resb 1                      ; MES SUSPEND + RESUME after ADD_QUEUE
alignb 4
av_uq_wait_ms: resd 1                   ; the process queue's ring test wait (0: 1 s)
section .data
align 8
ring_uq:    dq VO_UQ_RING, UQ_RING_BYTES, 0
            dd DB_UQ_DW, WB_UQ_RPTR
section .text
