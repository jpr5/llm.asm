; ============================================================================
; gpu/vfio/amd/kfd_shim.asm -- upstream's kfd.asm interface (kfd_init,
; kfd_alloc, kfd_dispatch, kfd_wait, the print helpers, g_kfd) on TIE's own
; V710 driver instead of /dev/kfd, so upstream's gfx1100 test programs
; (00-engine/kernels/gfx1032/test_*.asm with gfx1100's kernels) run unchanged
; through it. scripts/gpu/amdvf.sh builds each test with this object.
;
; The kfd contract is CPU VA == GPU VA. Here BAR0 is mapped at VRAM_ALIAS
; (0x4000_0000_0000), the GPU's cached view of VRAM through VMID 0's page
; table (gfx_vm0_pt), and kfd_alloc hands out VRAM there: every buffer is
; VRAM, written by the CPU through BAR0. With TIE_AMDVF_VRAM=uc BAR0 sits at
; the VF's framebuffer MC address (0x80_0000_0000), the system aperture's
; uncached view, as before.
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
%include "layout.inc"
%include "core.inc"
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
%define KQ_SIGNAL           1
; SHIM_WORKER's parent waits for these: SIGHUP, SIGINT, SIGTERM, SIGCHLD
%define SIGS_PARENT         ((1 << 0) | (1 << 1) | (1 << 14) | (1 << 16))
; the rings take a decode step's launches (~45 dwords each); a batch that comes within
; 4096 dwords of a ring's size is fenced and waited for on the way (shim_room)
%define SHIM_HEAP           (VO_DATA + 0x01000000)  ; kfd_alloc's VRAM, 4 KB aligned

; the environment: more than Linux gives a program (6 MB with its pointers). In a cluster it has some
; variables for each service there; a page that isn't used costs nothing
%define ENV_BYTES           (8 << 20)
%define ENV_VARS            (1 << 20)

global g_kfd, kfd_init, kfd_alloc, kfd_dispatch, kfd_wait, kfd_now_ns
global kfd_enqueue, kfd_submit, kfd_free_bo, kfd_last_handle, kfd_csig, kfd_enqueue_barrier
global kfd_puts, kfd_putu, kfd_puthex, kfd_eputs, kfd_eputu, kfd_eputhex
global kfd_avail_vram, amdvf_syscall

section .text

; kfd_init(edi = gpu index) -> rax 0 | negative
kfd_init:
    push rbx
    call shim_env                   ; the environment, from /proc/self/environ
    call amdvf_env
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
    call vram_size
    test eax,eax
    jnz .fail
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
    cmp byte [av_vram_pt],0
    je .mc
    mov rax,VRAM_ALIAS                  ; BAR0 at the cached view (TIE_AMDVF_VRAM=uc: at the MC address)
.mc:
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
    ; TIE_AMDVF_QUEUE=uq: launches on a MES process queue in its own VMID, through TIE's
    ; page tables (VRAM non-coherent cached, as KFD maps it), instead of the kernel queue
    ; in VMID 0 (uq.inc)
    lea rdi,[s_env_queue]
    call getenv
    test rax,rax
    jz .kq
    cmp byte [rax],'u'
    jne .kq
    ; uqk: MES SUSPEND + RESUME after ADD_QUEUE; uqw: a 10 s ring test
    cmp byte [rax+2],'k'
    jne .nk
    mov byte [av_uq_kick],1
.nk:
    cmp byte [rax+2],'w'
    jne .nw
    mov dword [av_uq_wait_ms],10000
.nw:
    call uq_use
    test eax,eax
    jnz .fail
    lea rax,[ring_uq]
    mov [g_ring],rax
.kq:
    lea rdi,[s_env_hold]
    call getenv
    test rax,rax
    jz .rel
    cmp byte [rax],'1'
    je .hold
.rel:
    call shim_release
.hold:
%ifdef SHIM_FORK
    call shim_fork
%endif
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
    ; a VF left in full access, or half brought up, is the host's to reset: give full access
    ; back and reset the VF before reporting the failure
    cmp byte [g_shim_full],0
    je .f
    call shim_release
    call vfio_reset
    mov qword [g_dev],0
    LOG "kfd_shim: bring-up failed; full access released, VF reset"
    LOGNL
.f:
    mov dword [g_kfd+KFD_LAST_ERR],-5
    mov rax,-1
    pop rbx
    ret

; shim_env: g_envp for getenv, read from /proc/self/environ (the test's _start owns the stack)
shim_env:
    push rbx
    lea rdi,[s_environ]
    lea rsi,[g_envbuf]
    mov edx,ENV_BYTES - 1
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
    cmp ebx,ENV_VARS - 1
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
    jc .full
    and rdi,-4096
    mov rax,[g_heap]
    mov rcx,rax
    add rcx,rdi
    jc .full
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
;              r8d = dynamic LDS bytes) -> rax 0: one fenced launch, submitted (kfd_wait waits)
kfd_dispatch:
    mov r9d,KQ_SIGNAL
    call kfd_enqueue
    jmp kfd_submit

; kfd_enqueue(rdi = kd VA, rsi = kernarg VA, edx = grid_x, ecx = workgroup_x, r8d = LDS bytes,
;             r9d = KQ_* flags) -> rax 0. The launch goes into the ring after the ones before
; it (each waits for the one before, as AQL's barrier bit has it); KQ_SIGNAL fences it (the
; batch ends there, kfd_wait waits for it). Nothing runs before kfd_submit.
kfd_enqueue:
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
    mov ebp,r8d
    mov ebx,r9d
    call shim_room
    test rax,rax
    js .out
    sub r12,[av_vram]               ; VRAM offsets
    sub r13,[av_vram]
    mov [av_dyn_lds],ebp
    mov eax,r14d
    xor edx,edx
    add eax,r15d
    dec eax
    div r15d                        ; workgroups = ceil(grid / wg)
    mov rdi,r12
    mov rsi,r13
    mov edx,eax
    mov ecx,r15d
    mov r8d,1
    mov byte [av_no_commit],1
    xor eax,eax
    test ebx,KQ_SIGNAL
    setz al
    mov [av_no_fence],al
    call kd_dispatch
    mov byte [av_no_commit],0
    mov byte [av_no_fence],0
    xor eax,eax
.out:
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; shim_room -> rax 0 | -1: room in the ring for another launch; a batch this long is
; fenced, submitted and waited for first. -1 stays (g_ring_lost): the CP may not have read what
; the next launch would lie on, so nothing goes into the ring any more, and no wait says done
shim_room:
    sub rsp,8
    or rcx,-1
    cmp byte [g_ring_lost],0
    jne .r
    mov rcx,[g_ring]
    mov rax,[rcx+R_WPTR]
    sub rax,[g_wptr_done]
    mov rdx,[rcx+R_BYTES]
    shr rdx,2
    sub rdx,4096
    xor ecx,ecx
    cmp rax,rdx
    jb .r
    call kd_fence
    call kfd_submit
    mov edi,10000
    call kfd_wait
    mov rcx,rax
    test rax,rax
    setnz [g_ring_lost]
.r:
    mov rax,rcx
    add rsp,8
    ret

; kfd_submit -> rax 0: the queued launches to the CP (write pointer, doorbell)
kfd_submit:
    sub rsp,8
    mov rax,[g_ring]
    mov rax,[rax+R_WPTR]
    cmp rax,[g_wptr_sub]
    je .r
    mov [g_wptr_sub],rax
    mov rdi,[g_ring]
    call ring_commit
.r:
    xor eax,eax
    add rsp,8
    ret

; kfd_wait(rdi = timeout ms) -> rax 0 | -1: the last fence came back
kfd_wait:
    sub rsp,8
    or eax,-1
    cmp byte [g_ring_lost],0
    jne .w
    mov edx,edi
    mov edi,[av_q_fence]
    mov esi,[av_kcq_seq]
    call wait_wb
    test eax,eax
    jnz .w
    mov rax,[g_wptr_sub]
    mov [g_wptr_done],rax
    call q_retire
    xor eax,eax
.w:
    movsxd rax,eax
    add rsp,8
    ret

; kfd_free_bo, kfd_enqueue_barrier: upstream's Qwen4 engine only; VRAM here is one heap
kfd_free_bo:
    xor eax,eax
    ret
kfd_enqueue_barrier:
    mov rax,-38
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
    call shim_cleanup
    pop rdi
    mov eax,231
    syscall
    hlt

; shim_cleanup: release full access (if still held), unload, reset the VF (once)
shim_cleanup:
    cmp qword [g_dev],0
    je .x
    sub rsp,8
    call shim_release
    call gfx_fini
    call vfio_reset
    mov qword [g_dev],0
    LOG "kfd_shim: released, unloaded, VF reset; VF2PF heartbeats "
    mov eax,[av_vf2pf_count]
    LOGD rax
    LOGNL
    add rsp,8
.x:
    ret

%ifdef SHIM_FORK
; shim_fork: for programs whose exits the shim cannot see (upstream's engines exit through
; their own syscalls): the process forks once the VF is up. The child returns and runs the
; program on the VF (same file descriptors, same shared BAR mappings); the parent waits for it
; to end, however it ends, then lets the VF go (shim_cleanup) and exits with its status.
; SHIM_WORKER (tie-gpu, a server's child process): the signals that would end the parent
; end the child instead, and the parent goes on to the clean exit; a parent that is killed
; outright takes the child with it, and Linux resets the VF when its file closes.
shim_fork:
%ifdef SHIM_WORKER
    sub rsp,24
    mov qword [rsp],SIGS_PARENT
    xor edi,edi                     ; SIG_BLOCK
    mov rsi,rsp
    lea rdx,[g_oldsigs]
    mov r10d,8
    mov eax,14                      ; rt_sigprocmask
    syscall
    add rsp,24
    mov eax,39                      ; getpid
    syscall
    mov [g_parent],eax
%endif
    mov eax,57                      ; fork
    syscall
    test rax,rax
    jz .child
    js .nofork                      ; run without the clean exit
    mov [g_child],rax
%ifdef SHIM_WORKER
    ; a signal to end goes to the child; its end is a SIGCHLD
.sig:
    sub rsp,24
    mov qword [rsp],SIGS_PARENT
    mov rdi,rsp
    xor esi,esi
    xor edx,edx
    mov r10d,8
    mov eax,128                     ; rt_sigtimedwait, no limit
    syscall
    add rsp,24
    cmp rax,17                      ; SIGCHLD
    je .w
    test rax,rax
    js .sig                         ; EINTR
    mov rdi,[g_child]
    mov esi,15                      ; SIGTERM
    mov eax,62                      ; kill
    syscall
    jmp .sig
%endif
.w:
    mov rdi,[g_child]
    lea rsi,[g_wstatus]
    xor edx,edx
    xor r10d,r10d
    mov eax,61                      ; wait4
    syscall
    cmp rax,-4                      ; EINTR
    je .w
    call shim_cleanup
    mov eax,[g_wstatus]
    mov edi,eax
    shr edi,8
    and edi,0xff                    ; exit status
    and eax,0x7f
    jz .e
    lea edi,[rax+128]               ; killed by a signal
.e:
    mov eax,231
    syscall
    hlt
.nofork:
    mov qword [g_child],-1
.child:
%ifdef SHIM_WORKER
    sub rsp,8
    mov edi,2                       ; SIG_SETMASK: the mask as it was
    lea rsi,[g_oldsigs]
    xor edx,edx
    mov r10d,8
    mov eax,14
    syscall
    cmp qword [g_child],0           ; (no fork: no parent to watch)
    jne .solo
    mov edi,1                       ; PR_SET_PDEATHSIG
    mov esi,9
    xor edx,edx
    xor r10d,r10d
    xor r8d,r8d
    mov eax,157                     ; prctl
    syscall
    mov eax,110                     ; getppid: gone before that?
    syscall
    cmp eax,[g_parent]
    je .solo
    mov edi,1
    mov eax,231
    syscall
.solo:
    add rsp,8
%endif
    ret
%endif

; discovery_check_quiet: discovery_check without the per-IP lines
discovery_check_quiet:
    jmp discovery_check

section .rodata
s_env_group:    db "TIE_AMDVF_GROUP=", 0
s_env_gpu:      db "TIE_GPU=", 0
s_env_hold:     db "TIE_AMDVF_HOLD=", 0
s_env_queue:    db "TIE_AMDVF_QUEUE=", 0
s_def_group:    db "/dev/vfio/noiommu-0", 0
s_def_bdf:      db "0002:00:00.0", 0
s_environ:      db "/proc/self/environ", 0

section .data
align 8
g_ring:         dq ring_kcq         ; the queue kfd_enqueue fills (uq: ring_uq)
section .bss
alignb 64
g_kfd:          resb 4096
alignb 8
g_envp:         resq 1
g_heap:         resq 1
g_envv:         resq ENV_VARS
g_envbuf:       resb ENV_BYTES
g_shim_full:    resb 1
g_ring_lost:    resb 1              ; the ring was full and its fence never came (shim_room)
alignb 8
g_wptr_sub:     resq 1              ; the ring's write pointer at the last submit
g_wptr_done:    resq 1              ; ... at the last fence waited for
kfd_last_handle: resq 1
kfd_csig:       resq 1
g_child:        resq 1
g_oldsigs:      resq 1
g_parent:       resd 1
alignb 8
g_wstatus:      resq 1
