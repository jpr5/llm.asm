; ============================================================================
; gpu/vfio/amd/gpu_amdvf.asm -- the op layer's AMD driver interface
; (gpu/bm/amd/gpu_if.inc on the opsgfx11 branch: gpu_init, gpu_alloc,
; gpu_dma_copy, gpu_submit_compute, gpu_wait_u64, gpu_sm_count,
; gpu_fill_qmd_base) on TIE's own V710 VF driver, for tieops and the gfx11
; kernel runner (DRIVER_OBJ=build/gpu/amdvf/gpu_amdvf.o).
;
; It is kfd_shim.asm (the bring-up, VRAM at CPU VA == GPU VA, the exit
; through a fork, kfd_shim.asm's SHIM_FORK) with these calls on top:
;   gpu_alloc       VRAM at its MC address, for every flag: the GPU is given
;                   no host memory, so SYSMEM and CPU allocations are VRAM the
;                   CPU reaches through BAR0 (write-combined, vfio.inc)
;   gpu_dma_copy    the CPU's copy through BAR0 (streaming stores); a source that
;                   is itself VRAM (an SYSMEM staging buffer: here BAR-mapped VRAM,
;                   which the CPU reads back only slowly) is copied by the GPU
;                   (upstream's dword copy kernel), the last bytes by the CPU
;   gpu_submit_compute  the HDP flush and GL2 written back and invalidated on
;                   the ring (the CPU wrote the IB, its arguments and its
;                   inputs behind GL2), then INDIRECT_BUFFER; no fence of the
;                   driver's own (the IB's RELEASE_MEM is it)
;   gpu_wait_u64    polls the IB's 64-bit fence through BAR0, serving the
;                   host's mailbox and the VF2PF heartbeat while it waits
; and, for the GPU container's family (gpu/bm/amd/family.asm):
;   gpu_dma_copy    out of VRAM into host memory too: the CPU's streaming loads
;   gpu_vram_free   what gpu_alloc can still give, less a reserve at the top (the
;                   host's critical region sits there)
;   gpu_idle        between requests: the mailbox and the heartbeat, about once
;                   a second -> eax 1: the host reset the VF, and nothing on it is left
;   gpu_fw_refused  after gpu_init failed: the status with which this host's PSP
;                   refused AMD's firmware, or 0
; ============================================================================
%define SHIM_FORK
%include "kfd_shim.asm"
%include "load.inc"
%include "rdna3.inc"
section .rodata
align 256
%include "copy_kernel.inc"
section .text
%define GA_KD_COPY      (VO_CODE + 0x1000)
%define GA_KARG         (VO_CODE + 0x10000)

global gpu_init, gpu_alloc, gpu_dma_copy, gpu_submit_compute, gpu_wait_u64
global gpu_fill_qmd_base, gpu_sm_count
global gpu_vram_free, gpu_idle, gpu_fw_refused
%define GA_RESERVE      (512 << 20)

section .text

; gpu_init(edi = GPU ordinal) -> rax 0 | negative
gpu_init:
    sub rsp,8
    call kfd_init
    test rax,rax
    js .out
    mov dword [gpu_sm_count],54
    mov edi,GA_KD_COPY
    lea rsi,[amd_copy_kd]
    mov edx,AMD_COPY_SIZE
    call kernel_upload
    xor eax,eax
.out:
    add rsp,8
    ret

; gpu_alloc(rdi = bytes, esi = GPU_ALLOC_* flags) -> rax = address (0: none), rdx = handle
; None of it in the last GA_RESERVE bytes, where the host's critical region is, whatever the flags
gpu_alloc:
    sub rsp,8
    call gpu_vram_free
    lea rcx,[rdi+4095]              ; (past 2^64: kfd_alloc's to refuse)
    and rcx,-4096
    cmp rcx,rax
    ja .none
    xor esi,esi
    call kfd_alloc
    test rax,rax
    jns .ok
    xor eax,eax
.ok:
    mov rdx,rax
    add rsp,8
    ret
.none:
    xor eax,eax
    jmp .ok

; gpu_dma_copy(rdi = device address, rsi = CPU address, rdx = bytes) -> eax 1; 0: the GPU's
; copy did not come back. rdi host memory, rsi VRAM: read back by the CPU
gpu_dma_copy:
    push rbx
    push r12
    push r13
    mov rbx,rdx
    mov rax,rdi
    sub rax,[av_vram]
    jb .back
    cmp rax,[av_vram_bytes]
    jae .back
    ; a source in VRAM (BAR0): the GPU copies whole KB, 4-byte aligned
    mov rax,rsi
    sub rax,[av_vram]
    jb .cpu
    cmp rax,[av_vram_bytes]
    jae .cpu
    cmp rbx,1024
    jb .cpu
    mov eax,esi
    or eax,edi
    test eax,3
    jnz .cpu
    mov r12,rdi
    mov r13,rsi
    mov rcx,[av_vram]
    mov [rcx+GA_KARG],rsi
    mov [rcx+GA_KARG+8],rdi
    lea rdi,[rcx+GA_KD_COPY]
    lea rsi,[rcx+GA_KARG]
    mov rdx,rbx
    shr rdx,2
    and edx,-256
    mov ecx,256
    xor r8d,r8d
    call kfd_dispatch
    mov edi,10000
    call kfd_wait
    test rax,rax
    jnz .lost
    mov rax,rbx
    and rax,-1024
    lea rdi,[r12+rax]
    lea rsi,[r13+rax]
    and ebx,1023
    jmp .tail
.cpu:
    test edi,31
    jnz .tail
    mov rdx,rbx
    and rdx,-32
    jz .tail
    sub rbx,rdx
    call bar_write                  ; rdi, rsi advance past what it wrote
.tail:
    mov rcx,rbx
    rep movsb
    sfence
    mov eax,1
.out:
    pop r13
    pop r12
    pop rbx
    ret
.lost:
    xor eax,eax
    jmp .out
.back:
    mfence                          ; no line streamed earlier stands in for these
    mov eax,edi
    or eax,esi
    test eax,31
    jnz .tail
    mov rdx,rbx
    and rdx,-32
    jz .tail
    sub rbx,rdx
    call bar_read                   ; rdi, rsi advance
    jmp .tail

; gpu_submit_compute(rdi = IB address, esi = dwords); without room in the ring nothing goes in,
; and the wait for it says so
gpu_submit_compute:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,esi
    mov rbx,[g_ring]
    call shim_room                  ; fence and wait once the ring has run this far
    test rax,rax
    jnz .out
    RP PKT3(PKT3_WAIT_REG_MEM, 5)
    RP 0x43
    RP NBIF_VF_GPU_HDP_FLUSH_REQ
    RP NBIF_VF_GPU_HDP_FLUSH_DONE
    RP [av_hdp_ref]
    RP [av_hdp_ref]
    RP 0x20
    RP PKT3(PKT3_EVENT_WRITE, 0)
    RP CS_PARTIAL_FLUSH | (4 << 8)
    RP PKT3(PKT3_ACQUIRE_MEM, 6)
    RP 0
    RP 0xffffffff
    RP 0xffffff
    RP 0
    RP 0
    RP 0xA
    RP (1 << 14) | (1 << 15) | (1 << 5) | (1 << 4) | (1 << 9) | (1 << 8) | (1 << 7) | (1 << 0)
    RP PKT3(PKT3_INDIRECT_BUFFER, 2)
    mov eax,r12d
    and eax,0xfffffffc
    RP eax
    mov rax,r12
    shr rax,32
    and eax,0xffff
    RP eax
    mov eax,r13d
    or eax,1 << 23                  ; INDIRECT_BUFFER_VALID, VMID 0
    RP eax
    call kfd_submit
.out:
    pop r13
    pop r12
    pop rbx
    ret

; gpu_wait_u64(rdi = CPU address, rsi = target) -> eax 1 once the u64 there is >= target,
; 0 after 20 s, or once a launch found no room in the ring
gpu_wait_u64:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    xor eax,eax
    cmp byte [g_ring_lost],0
    jne .out
    call now_us
    mov rbx,rax
    mov r14,rax
.w:
    mov rax,[r12]
    cmp rax,r13
    jae .ok
    pause
    call now_us
    mov rcx,rax
    sub rcx,r14
    cmp rcx,1000
    jb .t
    mov r14,rax
    call vf2pf_heartbeat
    call mbox_service
    call now_us
.t:
    sub rax,rbx
    cmp rax,20000000
    jb .w
    LOG "gpu_amdvf: fence wait timed out (have "
    LOGX qword [r12]
    LOG ", want "
    LOGX r13
    LOG ")"
    LOGNL
    xor eax,eax
    jmp .out
.ok:
    mov rax,[g_wptr_sub]
    mov [g_wptr_done],rax
    call q_retire
    mov eax,1
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

gpu_fill_qmd_base:
    ret

gpu_vram_free:
    call kfd_avail_vram
    sub rax,GA_RESERVE
    jns .r
    xor eax,eax
.r: ret

gpu_idle:
    sub rsp,8
    call vf2pf_heartbeat
    call mbox_service
    xor eax,eax
    cmp dword [av_mb_seen],IDH_FLR_NOTIFICATION
    je .lost
    cmp dword [av_mb_seen],IDH_FLR_NOTIFICATION_CMPL
    jne .r
.lost:
    mov eax,1
.r: add rsp,8
    ret

gpu_fw_refused:
    mov eax,[av_fw_status]
    cmp eax,-1                      ; no answer at all is no refusal
    jne .r
    xor eax,eax
.r: ret

section .bss
alignb 4
gpu_sm_count:   resd 1
section .text
