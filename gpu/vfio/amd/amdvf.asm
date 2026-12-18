; ============================================================================
; gpu/vfio/amd/amdvf.asm -- tie-amdvf: TIE's own driver for the Azure V710
; SR-IOV VF (gfx1101) as a static Linux program over VFIO, and its hardware
; tests. No libc, no amdgpu. Built by scripts/gpu/amdvf.sh:
;   nasm -f elf64 -I gpu/amd/ -I gpu/vfio/amd/ amdvf.asm; ld -static
;
;   tie-amdvf load GROUP BDF MODEL [reset]
;       MODEL into the VF's VRAM through BAR0 from the CPU, read back and
;       checked against MODEL.crc (TIE's model check), load.inc.
;
;   tie-amdvf probe GROUP BDF [reset]
;       mailbox handshake (REQ_GPU_INIT_DATA, IP discovery and the critical
;       region, REQ_GPU_INIT_ACCESS), GC registers through the RLC, release;
;       with "reset", an FLR through VFIO at the end.
;
; GROUP is the VFIO group (/dev/vfio/noiommu-0 on Azure: no guest IOMMU),
; BDF the VF (0002:00:00.0). Firmware comes from $TIE_FIRMWARE (default
; /firmware): the files gpu/firmware.pins names for AMD.
; ============================================================================
bits 64
default rel

%include "sys.inc"
%include "vfio.inc"
%include "core.inc"
%include "layout.inc"
%include "psp.inc"
%include "virt.inc"
%include "gfx.inc"
%include "dispatch.inc"
%include "uq.inc"
%include "tests.inc"
%include "load.inc"

section .text
global _start
_start:
    mov rbx,rsp
    mov rax,[rbx]               ; argc
    mov [g_argc],rax
    lea rcx,[rbx+8]
    mov [g_argv],rcx
    lea rcx,[rbx+16+rax*8]
    mov [g_envp],rcx
    and rsp,-16
    cmp qword [g_argc],4
    jb usage
    mov rcx,[g_argv]
    mov rdi,[rcx+8]
    lea rsi,[s_probe]
    call streq
    test eax,eax
    jnz cmd_probe
    mov rcx,[g_argv]
    mov rdi,[rcx+8]
    lea rsi,[s_run]
    call streq
    test eax,eax
    jnz cmd_run
    mov rcx,[g_argv]
    mov rdi,[rcx+8]
    lea rsi,[s_load]
    call streq
    test eax,eax
    jz usage
    cmp qword [g_argc],5
    jae cmd_load
usage:
    LOG "usage: tie-amdvf probe GROUP BDF [reset]"
    LOGNL
    LOG "       tie-amdvf run GROUP BDF [hold] [bw] [clk] [uq|uqpre] [uqkick] [uqwait] [fini] [reset]"
    LOGNL
    LOG "       tie-amdvf load GROUP BDF MODEL [reset]"
    LOGNL
    mov edi,2
    jmp exit

exit:
    mov eax,SYS_EXIT_GROUP
    syscall
    hlt

; argflag(rdi = word) -> eax 1 when an argument after GROUP BDF equals it
argflag:
    push rbx
    push r12
    mov r12,rdi
    mov ebx,4
.a:
    cmp rbx,[g_argc]
    jae .no
    mov rcx,[g_argv]
    mov rdi,[rcx+rbx*8]
    mov rsi,r12
    call streq
    test eax,eax
    jnz .out
    inc ebx
    jmp .a
.no:
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; open_vf: VFIO, then the VF's identity -> eax 0 / -1
open_vf:
    sub rsp,8
    mov rcx,[g_argv]
    mov rdi,[rcx+16]
    mov rsi,[rcx+24]
    call vfio_open
    test eax,eax
    jnz .out
    mov edi,NBIF_RCC_IOV_FUNC_IDENTIFIER
    call rreg
    LOG "vf: IOV_FUNC_IDENTIFIER "
    LOGX rax
    mov edi,NBIF_RCC_CONFIG_MEMSIZE
    call rreg
    LOG ", CONFIG_MEMSIZE "
    LOGD rax
    LOG " MB, VRAM[0] "
    mov rcx,[av_vram]
    mov ecx,[rcx]
    LOGX rcx
    LOGNL
    xor eax,eax
.out:
    add rsp,8
    ret

; handshake: REQ_GPU_INIT_DATA, the VRAM size, IP discovery -> eax 0 / negative
handshake:
    sub rsp,8
    mov edi,IDH_REQ_GPU_INIT_DATA
    xor esi,esi
    mov edx,GPU_CRIT_REGION_V2
    xor ecx,ecx
    call mbox_request
    test eax,eax
    jnz .out
    LOG "vf: host answered INIT_DATA with critical region version "
    mov eax,[av_mb_rcv+4]
    LOGD rax
    LOGNL
    mov edi,NBIF_RCC_CONFIG_MEMSIZE
    call rreg
    shl rax,20
    mov [av_vram_bytes],rax
    call discovery_check
.out:
    add rsp,8
    ret

cmd_probe:
    call open_vf
    test eax,eax
    jnz fail
    call handshake
    test eax,eax
    jnz fail
    ; keep the critical region (64 KB: IP discovery and what follows) as evidence
    lea rdi,[s_crit_file]
    mov rsi,[av_disc]
    mov edx,DISC_TMR_BYTES
    call file_write
    LOG "probe: critical region saved to crit-region.bin"
    LOGNL
    ; full access
    mov edi,IDH_REQ_GPU_INIT_ACCESS
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call mbox_request
    test eax,eax
    jnz fail
    ; GC registers: through the RLC, and directly for comparison
    lea r12,[probe_regs]
.rr:
    mov ebx,[r12]
    test ebx,ebx
    jz .rw
    mov edi,ebx
    call gc_r
    mov r13d,eax
    mov edi,ebx
    call rreg
    mov r14d,eax
    LOG "probe: GC "
    LOGX rbx
    LOG "  rlcg "
    LOGX r13
    LOG "  direct "
    LOGX r14
    LOGNL
    add r12,4
    jmp .rr
.rw:
    ; a write through the RLC, read back: the MEC doorbell range amdgpu programs
    mov edi,GC_CP_MEC_DOORBELL_RANGE_UPPER
    mov esi,0x450
    call gc_w
    mov edi,GC_CP_MEC_DOORBELL_RANGE_UPPER
    call gc_r
    LOG "probe: CP_MEC_DOORBELL_RANGE_UPPER <- 0x450 through the RLC, reads back "
    LOGX rax
    LOGNL
    ; a per-VMID register behind GRBM_GFX_CNTL (VMID 8's SH_MEM_CONFIG), then back to 0
    xor edi,edi
    xor esi,esi
    xor edx,edx
    mov ecx,8
    call grbm_select
    mov edi,GC_SH_MEM_CONFIG
    call gc_r
    LOG "probe: VMID 8 SH_MEM_CONFIG "
    LOGX rax
    LOGNL
    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call grbm_select
    ; MMHUB, read directly: where the host put this VF's framebuffer
    lea r12,[probe_mm]
.mm:
    mov ebx,[r12]
    test ebx,ebx
    jz .rel
    mov edi,ebx
    call rreg
    LOG "probe: MMHUB "
    LOGX rbx
    LOG " = "
    LOGX rax
    LOGNL
    add r12,4
    jmp .mm
.rel:
    LOG "probe: RLCG errors "
    mov eax,[av_rlcg_errs]
    LOGD rax
    LOGNL
    mov edi,IDH_REL_GPU_INIT_ACCESS
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call mbox_request
    lea rdi,[s_reset]
    call argflag
    test eax,eax
    jz .done
    call now_us
    mov r12,rax
    call vfio_reset
    mov r13,rax
    call now_us
    sub rax,r12
    LOG "probe: VFIO_DEVICE_RESET (FLR) rc "
    LOGX r13
    LOG " in "
    LOGD rax
    LOG " us; VRAM[0] now "
    mov rcx,[av_vram]
    mov ecx,[rcx]
    LOGX rcx
    LOG ", mailbox RCV_DW0 "
    mov edi,NBIF_VF_MAILBOX_MSGBUF_RCV_DW0
    call rreg
    LOGX rax
    LOGNL
.done:
    LOG "probe: done"
    LOGNL
    xor edi,edi
    jmp exit

; run: the whole driver. Handshake, full access, firmware through the PSP, GC/MES/compute queue,
; release, kernels (inside the full-access window with "hold"), then with "fini" the unload,
; with "reset" an FLR.
cmd_run:
    call amdvf_env
    call open_vf
    test eax,eax
    jnz fail
    call fw_read_all
    test eax,eax
    jnz fail
    call handshake
    test eax,eax
    jnz fail
    call now_us
    mov [g_t_full],rax
    mov edi,IDH_REQ_GPU_INIT_ACCESS
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call mbox_request
    test eax,eax
    jnz fail
    mov edi,GC_GCMC_VM_FB_LOCATION_BASE
    call gc_r
    and eax,0xffffff
    shl rax,24
    mov [av_fb_mc],rax
    LOG "run: framebuffer at MC "
    LOGX rax
    LOGNL
    lea rdi,[s_late]
    call argflag
    mov [av_kcq_late],al
    lea rdi,[s_noretire]
    call argflag
    mov [av_no_retire],al
    lea rdi,[s_bw]
    call argflag
    mov [av_bw],al
    lea rdi,[s_clk]
    call argflag
    mov [av_clk],al
    call psp_ring_init
    test eax,eax
    jnz .rel_fail
    call psp_load_all
    test eax,eax
    jnz .rel_fail
    call gfx_bringup
    test eax,eax
    jnz .rel_fail
    call pf2vf_read
    call vf2pf_write
    LOG "virt: VF2PF written at VRAM "
    LOGX VO_VF2PF
    LOGNL
    lea rdi,[s_uqkick]
    call argflag
    mov [av_uq_kick],al
    lea rdi,[s_uqwait]
    call argflag
    test eax,eax
    jz .nw
    mov dword [av_uq_wait_ms],10000
.nw:
    ; uqpre: the process queue added in full access, before the release
    lea rdi,[s_uqpre]
    call argflag
    test eax,eax
    jz .post
    call uq_use
.post:
    lea rdi,[s_hold]
    call argflag
    mov [g_hold],al
    test al,al
    jnz .uq
    call release_init
    cmp byte [av_kcq_late],0
    je .uq
    call kcq_add
.uq:
    lea rdi,[s_uqpre]
    call argflag
    test eax,eax
    jnz .uqpost
    lea rdi,[s_uq]
    call argflag
    test eax,eax
    jz .tests
    call uq_use
    jmp .tests
.uqpost:
    ; after the release: the process queue's ring test again
    lea rdi,[ring_uq]
    mov esi,0x0DDBA12
    call ring_test
    LOG "uq: ring test after the release: "
    LOGD rax
    LOG " ("
    LOGD qword [av_wait_us]
    LOG " us)"
    LOGNL
    call uq_diag
.tests:
    call run_tests
    mov [g_fails],eax
    cmp byte [g_hold],0
    je .fini
    call release_init
.fini:
    lea rdi,[s_fini]
    call argflag
    test eax,eax
    jz .reset
    call gfx_fini
.reset:
    lea rdi,[s_reset]
    call argflag
    test eax,eax
    jz .done
    call vfio_reset
    LOG "run: VFIO_DEVICE_RESET (FLR) rc "
    LOGX rax
    LOGNL
.done:
    LOG "run: VF2PF heartbeats written: "
    mov eax,[av_vf2pf_count]
    LOGD rax
    LOGNL
    LOG "run: done, "
    mov eax,[g_fails]
    LOGD rax
    LOG " failed"
    LOGNL
    mov edi,[g_fails]
    test edi,edi
    jz exit
    mov edi,1
    jmp exit
.rel_fail:
    call release_init
    jmp fail

; load: the handshake (the VF's VRAM size), then the model into VRAM through BAR0 and its
; check read back from there (load.inc). No GPU work: the CPU writes VRAM itself.
cmd_load:
    call open_vf
    test eax,eax
    jnz fail
    call handshake
    test eax,eax
    jnz fail
    mov rcx,[g_argv]
    mov rdi,[rcx+32]
    mov esi,VO_END
    call model_load
    mov [g_fails],eax
    lea rdi,[s_reset]
    call argflag
    test eax,eax
    jz .d
    call vfio_reset
    LOG "load: VFIO_DEVICE_RESET (FLR) rc "
    LOGX rax
    LOGNL
.d:
    mov edi,[g_fails]
    and edi,0xff
    jmp exit

; release_init: REL_GPU_INIT_ACCESS, with the time the VF held full access
release_init:
    sub rsp,8
    call now_us
    sub rax,[g_t_full]
    LOG "run: full access held for "
    xor edx,edx
    mov ecx,1000
    div rcx
    LOGD rax
    LOG " ms"
    LOGNL
    mov edi,IDH_REL_GPU_INIT_ACCESS
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call mbox_request
    call rel_settle
    add rsp,8
    ret

fail:
    LOG "tie-amdvf: failed"
    LOGNL
    mov edi,1
    jmp exit

section .rodata
s_probe:        db "probe", 0
s_run:          db "run", 0
s_load:         db "load", 0
s_hold:         db "hold", 0
s_fini:         db "fini", 0
s_late:         db "late", 0
s_noretire:     db "noretire", 0
s_bw:           db "bw", 0
s_clk:          db "clk", 0
s_uq:           db "uq", 0
s_uqpre:        db "uqpre", 0
s_uqkick:       db "uqkick", 0
s_uqwait:       db "uqwait", 0
s_reset:        db "reset", 0
s_crit_file:    db "crit-region.bin", 0
align 4
probe_regs:     dd GC_GB_ADDR_CONFIG, GC_CP_STAT, GC_GRBM_STATUS, GC_RLC_RLCS_BOOTLOAD_STATUS
                dd GC_CC_GC_SA_UNIT_DISABLE, GC_CC_RB_BACKEND_DISABLE, GC_CP_MEC_RS64_CNTL, GC_CP_MES_CNTL
                dd GC_SH_MEM_CONFIG, GC_GCVM_CONTEXT0_CNTL, GC_GCMC_VM_FB_LOCATION_BASE, GC_GCMC_VM_FB_LOCATION_TOP
                dd GC_GCMC_VM_SYSTEM_APERTURE_LOW_ADDR, GC_GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR, GC_GCMC_VM_FB_OFFSET
                dd GC_GCMC_VM_AGP_BOT, GC_GCMC_VM_AGP_TOP, GC_GCMC_VM_AGP_BASE, GC_RLC_CP_SCHEDULERS, 0
probe_mm:       dd MMHUB_MMMC_VM_FB_LOCATION_BASE, MMHUB_MMMC_VM_FB_LOCATION_TOP, MMHUB_MMMC_VM_FB_OFFSET
                dd MMHUB_MMMC_VM_SYSTEM_APERTURE_LOW_ADDR, MMHUB_MMMC_VM_SYSTEM_APERTURE_HIGH_ADDR
                dd MMHUB_MMMC_VM_AGP_BOT, MMHUB_MMMC_VM_AGP_TOP, MMHUB_MMMC_VM_AGP_BASE, MMHUB_MMVM_CONTEXT0_CNTL, 0

section .bss
alignb 8
g_argc:         resq 1
g_argv:         resq 1
g_envp:         resq 1
g_t_full:       resq 1
g_fails:        resd 1
g_hold:         resb 1
