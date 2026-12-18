; ============================================================================
; gpu/vfio/amd/kfd_shim.asm -- upstream's kfd.asm interface (kfd_init,
; kfd_alloc, kfd_dispatch, kfd_wait, the print helpers, g_kfd) on TIE's own
; V710 driver instead of /dev/kfd, so upstream's gfx1100 test programs
; (00-engine/kernels/gfx1032/test_*.asm with gfx1100's kernels) run unchanged
; through it. scripts/gpu/amdvf.sh builds each test with this object.
;
; The kfd contract is CPU VA == GPU VA. Here BAR0 is mapped at the CPU VA
; that equals the VF's framebuffer MC address (0x80_0000_0000), and kfd_alloc
; hands out VRAM there: every buffer is VRAM, written by the CPU through BAR0.
; KA_USERPTR (anonymous host pages) is refused: no host memory is given to the
; GPU. kfd_dispatch puts the AQL-style launch on the compute queue as PM4
; (dispatch.inc) behind a CS_PARTIAL_FLUSH, so launches stay ordered as AQL
; barrier packets keep them; kfd_wait waits for the last fence.
;
; TIE_AMDVF_GROUP / TIE_GPU pick the VFIO group and the VF; TIE_FIRMWARE the
; firmware directory. Full access is released (REL_GPU_INIT_ACCESS) before the
; first kernel, as amdgpu does: the host resets a VF that holds it for more
; than a few seconds. TIE_AMDVF_HOLD=1 keeps it (short runs only). After the
; release the VF is world-switched with the other VFs, and kfd_wait keeps the
; queue's MQD at the last retired packet (q_retire, docs/GPU-AMD.md). The
; program's exit (any exit_group: the test sources' own "syscall" goes through
; amdvf_syscall) asks for full access again, unloads and resets the VF.
; ============================================================================
bits 64
default rel
%define AMDVF_LIB
%define AMDVF_BAR0_FIXED 0x8000000000

%include "sys.inc"
%include "vfio.inc"
%include "core.inc"
%include "layout.inc"
%include "psp.inc"
%include "virt.inc"
%include "gfx.inc"
%include "dispatch.inc"
%include "uq.inc"

%define KFD_GPU_ID          8
%define KFD_GFXV            12
%define KFD_QUEUE_ID        72
%define KFD_LAST_ERR        76
%define KFD_CU_NUM          88
%define KFD_VRAM_SIZE       96
%define KFD_STATE_SIZE      128
%define KA_USERPTR          4
%define SHIM_HEAP           (VO_DATA + 0x01000000)  ; kfd_alloc's VRAM, 4 KB aligned

global g_kfd, kfd_init, kfd_alloc, kfd_dispatch, kfd_wait, kfd_now_ns
global kfd_puts, kfd_putu, kfd_puthex, kfd_eputs, kfd_eputu, kfd_eputhex
global kfd_avail_vram, amdvf_syscall

section .text

; kfd_init(edi = gpu index) -> rax 0 | negative
kfd_init:
    push rbx
    call shim_env                   ; the environment, from /proc/self/environ
    lea rdi,[s_env_group]
    call getenv
    test rax,rax
    jnz .g
    lea rax,[s_def_group]
.g:
    mov rbx,rax
    lea rdi,[s_env_gpu]
    call getenv
    test rax,rax
    jnz .b
    lea rax,[s_def_bdf]
.b:
    mov rdi,rbx
    mov rsi,rax
    call vfio_open
    test eax,eax
    jnz .fail
    call fw_read_all
    test eax,eax
    jnz .fail
    mov edi,IDH_REQ_GPU_INIT_DATA
    xor esi,esi
    mov edx,GPU_CRIT_REGION_V2
    xor ecx,ecx
    call mbox_request
    test eax,eax
    jnz .fail
    mov edi,NBIF_RCC_CONFIG_MEMSIZE
    call rreg
    shl rax,20
    mov [av_vram_bytes],rax
    mov byte [av_rlcg_quiet],0
    call discovery_check_quiet
    test eax,eax
    jnz .fail
    mov edi,IDH_REQ_GPU_INIT_ACCESS
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call mbox_request
    test eax,eax
    jnz .fail
    mov byte [g_shim_full],1
    mov edi,GC_GCMC_VM_FB_LOCATION_BASE
    call gc_r
    and eax,0xffffff
    shl rax,24
    mov [av_fb_mc],rax
    cmp rax,[av_vram]
    jne .where
    call psp_ring_init
    test eax,eax
    jnz .fail
    call psp_load_all
    test eax,eax
    jnz .fail
    call gfx_bringup
    test eax,eax
    jnz .fail
    call pf2vf_read
    call vf2pf_write
    lea rdi,[s_env_hold]
    call getenv
    test rax,rax
    jz .rel
    cmp byte [rax],'1'
    je .hold
.rel:
    call shim_release
.hold:
    mov dword [g_kfd+KFD_GPU_ID],0x7461
    mov dword [g_kfd+KFD_GFXV],110001
    mov dword [g_kfd+KFD_QUEUE_ID],0
    mov dword [g_kfd+KFD_CU_NUM],54
    mov rax,[av_vram_bytes]
    mov [g_kfd+KFD_VRAM_SIZE],rax
    mov qword [g_heap],SHIM_HEAP
    xor eax,eax
    pop rbx
    ret
.where:
    LOG "kfd_shim: the framebuffer is not at the CPU address BAR0 was mapped to"
    LOGNL
.fail:
    mov dword [g_kfd+KFD_LAST_ERR],-5
    mov rax,-1
    pop rbx
    ret

; shim_env: g_envp for getenv, read from /proc/self/environ (the test's _start owns the stack)
shim_env:
    push rbx
    lea rdi,[s_environ]
    lea rsi,[g_envbuf]
    mov edx,16384 - 1
    call file_read
    test rax,rax
    jle .none
    lea rcx,[g_envbuf]
    mov byte [rcx+rax],0
    ; split NUL-separated strings into g_envv
    xor ebx,ebx
    lea rdx,[g_envbuf]
    lea r8,[rcx+rax]
.s:
    cmp rdx,r8
    jae .end
    cmp ebx,255
    jae .end
    mov [g_envv+rbx*8],rdx
    inc ebx
.n:
    cmp byte [rdx],0
    je .z
    inc rdx
    jmp .n
.z:
    inc rdx
    jmp .s
.end:
    mov qword [g_envv+rbx*8],0
.none:
    lea rax,[g_envv]
    mov [g_envp],rax
    pop rbx
    ret

; shim_release: REL_GPU_INIT_ACCESS once
shim_release:
    cmp byte [g_shim_full],0
    je .r
    mov byte [g_shim_full],0
    sub rsp,8
    mov edi,IDH_REL_GPU_INIT_ACCESS
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call mbox_request
    call rel_settle
    add rsp,8
.r:
    ret

; kfd_alloc(rdi = bytes, esi = KA_* flags) -> rax = VA (CPU == GPU) | -errno
kfd_alloc:
    test esi,KA_USERPTR
    jnz .nohost
    add rdi,4095
    and rdi,-4096
    mov rax,[g_heap]
    lea rcx,[rax+rdi]
    cmp rcx,[av_vram_bytes]
    ja .full
    mov [g_heap],rcx
    add rax,[av_vram]
    ret
.nohost:
    mov rax,-38                     ; ENOSYS: no host memory for the GPU here
    mov [g_kfd+KFD_LAST_ERR],eax
    ret
.full:
    mov rax,-12
    mov [g_kfd+KFD_LAST_ERR],eax
    ret

; kfd_avail_vram -> rax = bytes kfd_alloc can still give
kfd_avail_vram:
    mov rax,[av_vram_bytes]
    sub rax,[g_heap]
    ret

; kfd_dispatch(rdi = kd VA, rsi = kernarg VA, edx = grid_x (work-items), ecx = workgroup_x,
;              r8d = dynamic LDS bytes) -> rax 0
kfd_dispatch:
    push rbx
    sub rdi,[av_vram]               ; VRAM offsets
    sub rsi,[av_vram]
    mov [av_dyn_lds],r8d
    mov eax,edx
    xor edx,edx
    mov ebx,ecx
    add eax,ecx
    dec eax
    div ebx                         ; workgroups = ceil(grid / wg)
    mov edx,eax
    mov ecx,ebx
    mov r8d,1
    mov byte [av_no_wait],1
    call kd_dispatch
    mov byte [av_no_wait],0
    xor eax,eax
    pop rbx
    ret

; kfd_wait(rdi = timeout ms) -> rax 0 | -1
kfd_wait:
    mov edx,edi
    mov edi,[av_q_fence]
    mov esi,[av_kcq_seq]
    call wait_wb
    test eax,eax
    jnz .w
    call q_retire
    xor eax,eax
.w:
    movsxd rax,eax
    ret

; kfd_now_ns -> rax
kfd_now_ns:
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    sub rsp,16
    mov edi,CLOCK_MONOTONIC
    mov rsi,rsp
    mov eax,SYS_CLOCK_GET
    syscall
    imul rax,[rsp],1000000000
    add rax,[rsp+8]
    add rsp,16
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret

kfd_puts:
kfd_eputs:
    jmp puts
kfd_putu:
kfd_eputu:
    jmp putd
kfd_puthex:
kfd_eputhex:
    jmp putx

; amdvf_syscall: the test sources' "syscall", unchanged but for exit_group / exit: before the
; process ends, full access is released (if still held), the driver unloads, and the VF is reset.
amdvf_syscall:
    cmp eax,231
    je .exit
    cmp eax,60
    je .exit
    syscall
    ret
.exit:
    push rdi
    cmp qword [g_dev],0
    je .x
    call shim_release
    call gfx_fini
    call vfio_reset
    LOG "kfd_shim: released, unloaded, VF reset; VF2PF heartbeats "
    mov eax,[av_vf2pf_count]
    LOGD rax
    LOGNL
.x:
    pop rdi
    mov eax,231
    syscall
    hlt

; discovery_check_quiet: discovery_check without the per-IP lines
discovery_check_quiet:
    jmp discovery_check

section .rodata
s_env_group:    db "TIE_AMDVF_GROUP=", 0
s_env_gpu:      db "TIE_GPU=", 0
s_env_hold:     db "TIE_AMDVF_HOLD=", 0
s_def_group:    db "/dev/vfio/noiommu-0", 0
s_def_bdf:      db "0002:00:00.0", 0
s_environ:      db "/proc/self/environ", 0

section .bss
alignb 64
g_kfd:          resb 4096
alignb 8
g_envp:         resq 1
g_heap:         resq 1
g_envv:         resq 256
g_envbuf:       resb 16384
g_shim_full:    resb 1
