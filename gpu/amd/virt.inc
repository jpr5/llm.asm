; ============================================================================
; gpu/amd/virt.inc -- the data the host and the VF exchange in VRAM
; (amdgv_sriovmsg.h, amdgpu_virt.c). With a critical region of version 1 the
; host's area starts at VRAM 0: the VBIOS image (64 KB), then PF2VF (1 KB,
; the host's), then VF2PF (1 KB, ours). PF2VF names the host's feature flags,
; how the VF must reach registers, and how often it wants VF2PF refreshed (the
; heartbeat: amdgpu rewrites VF2PF every vf2pf_update_interval_ms). Both carry
; a byte-sum checksum.
; ============================================================================
%define VO_PF2VF                (64 * 1024)
%define VO_VF2PF                (65 * 1024)
%define PF2VF_checksum          16
%define PF2VF_feature_flags     20
%define PF2VF_interval_ms       88
%define PF2VF_fcn_idx           100
%define PF2VF_reg_access_flags  104
%define PF2VF_gpu_capacity      192
%define VF2PF_BYTES             1024
%define VF2PF_checksum          16
%define VF2PF_driver_version    20
%define VF2PF_fb_usage          92
%define VF2PF_fb_vis_usage      140
%define VF2PF_fb_vis_size       144
%define VF2PF_fb_size           148
%define VF2PF_ucode_info        152
%define SRIOV_UCODE_ID_ME       3
%define SRIOV_UCODE_ID_PFP      4
%define SRIOV_UCODE_ID_MEC      10

section .text

; sriov_checksum(rsi = block (CPU), ecx = bytes, edx = the checksum stored in it) -> eax
; (amd_sriov_msg_checksum with key 0: the byte sum, minus the stored checksum's bytes)
sriov_checksum:
    xor eax,eax
    push rcx
.s:
    movzx r8d,byte [rsi+rcx-1]
    add eax,r8d
    dec ecx
    jnz .s
    pop rcx
    mov r8d,4
.m:
    movzx r9d,dl
    sub eax,r9d
    shr edx,8
    dec r8d
    jnz .m
    ret

; pf2vf_read -> eax 0 / -1: check the host's PF2VF block and keep what the driver uses
pf2vf_read:
    push rbx
    mov rbx,[av_vram]
    add rbx,VO_PF2VF
    ; a copy: the host may rewrite it while we sum it
    lea rdi,[g_pf2vf]
    mov rsi,rbx
    mov ecx,1024 / 4
    rep movsd
    lea rsi,[g_pf2vf]
    cmp dword [rsi],0x400
    jne .bad
    cmp dword [rsi+4],2
    jne .bad
    mov ecx,0x400
    mov edx,[rsi+PF2VF_checksum]
    call sriov_checksum
    lea rsi,[g_pf2vf]
    cmp eax,[rsi+PF2VF_checksum]
    jne .sum
    mov eax,[rsi+PF2VF_feature_flags]
    mov [av_gim_feature],eax
    mov eax,[rsi+PF2VF_reg_access_flags]
    mov [av_reg_access],eax
    mov eax,[rsi+PF2VF_interval_ms]
    mov [av_vf2pf_ms],eax
    LOG "virt: PF2VF v2 at VRAM "
    LOGX VO_PF2VF
    LOG " (checksum ok): features "
    mov eax,[av_gim_feature]
    LOGX rax
    LOG ", register access "
    mov eax,[av_reg_access]
    LOGX rax
    LOG " (GC through the RLC: "
    and eax,4
    shr eax,2
    LOGD rax
    LOG "), VF2PF every "
    mov eax,[av_vf2pf_ms]
    LOGD rax
    LOG " ms, function "
    lea rsi,[g_pf2vf]
    mov eax,[rsi+PF2VF_fcn_idx]
    LOGD rax
    LOGNL
    xor eax,eax
    jmp .out
.sum:
    LOG "virt: PF2VF checksum mismatch"
    LOGNL
    mov eax,-1
    jmp .out
.bad:
    LOG "virt: no PF2VF v2 block at VRAM 64 KB (header "
    mov eax,[rsi]
    LOGX rax
    LOG ")"
    LOGNL
    mov eax,-1
.out:
    pop rbx
    ret

; vf2pf_write: our VF2PF block (amdgpu_virt_write_vf2pf_data): header (1 KB, version 3), driver
; "TIE amdvf", the VRAM we use and have, the CP firmware versions we loaded, checksum. Called at
; init and as the heartbeat (at most vf2pf_update_interval_ms apart while the driver runs).
vf2pf_write:
    push rbx
    lea rbx,[g_vf2pf]
    mov rdi,rbx
    mov ecx,VF2PF_BYTES / 4
    xor eax,eax
    rep stosd
    mov dword [rbx],VF2PF_BYTES
    mov dword [rbx+4],3
    lea rdi,[rbx+VF2PF_driver_version]
    lea rsi,[s_drv_version]
    mov ecx,s_drv_version_len
    rep movsb
    mov dword [rbx+VF2PF_fb_usage],(VO_END - VO_BASE) >> 20
    mov rax,[av_vram_bytes]
    shr rax,20
    mov [rbx+VF2PF_fb_size],eax
    mov [rbx+VF2PF_fb_vis_size],eax
    mov dword [rbx+VF2PF_fb_vis_usage],(VO_END - VO_BASE) >> 20
    ; ucode_info: { u8 id, u32 version } x 24, packed
    mov byte [rbx+VF2PF_ucode_info+0],SRIOV_UCODE_ID_PFP
    mov edi,FW_PFP
    call fw_ptr
    mov eax,[rax+FH_UCODE_VERSION]
    mov [rbx+VF2PF_ucode_info+1],eax
    mov byte [rbx+VF2PF_ucode_info+5],SRIOV_UCODE_ID_ME
    mov edi,FW_ME
    call fw_ptr
    mov eax,[rax+FH_UCODE_VERSION]
    mov [rbx+VF2PF_ucode_info+6],eax
    mov byte [rbx+VF2PF_ucode_info+10],SRIOV_UCODE_ID_MEC
    mov edi,FW_MEC
    call fw_ptr
    mov eax,[rax+FH_UCODE_VERSION]
    mov [rbx+VF2PF_ucode_info+11],eax
    mov rsi,rbx
    mov ecx,VF2PF_BYTES
    xor edx,edx
    call sriov_checksum
    mov [rbx+VF2PF_checksum],eax
    mov rdi,[av_vram]
    add rdi,VO_VF2PF
    mov rsi,rbx
    mov ecx,VF2PF_BYTES / 4
    rep movsd
    call hdp_flush
    call now_us
    mov [av_vf2pf_last],rax
    inc dword [av_vf2pf_count]
    pop rbx
    ret

; vf2pf_heartbeat: rewrite VF2PF when the interval the host asked for has passed
vf2pf_heartbeat:
    call now_us
    sub rax,[av_vf2pf_last]
    mov ecx,[av_vf2pf_ms]
    test ecx,ecx
    jz .no
    imul rcx,rcx,1000
    cmp rax,rcx
    jb .no
    jmp vf2pf_write
.no:
    ret

; rel_settle: after REL_GPU_INIT_ACCESS, 300 ms before the queue gets work.
; Measured on the V710 (NV4 and NV24): a kernel that is still running when the
; host first takes the GPU back after the release is never preempted (no
; compute wave save/restore here), and the host resets the VF a few seconds
; later (FLR_NOTIFICATION, FLR_NOTIFICATION_CMPL): upstream's test_bw, whose
; first launch streams 1.5 GB, failed so every time. Short kernels first, or
; this wait, and the same launch runs at full bandwidth. amdgpu never sees it:
; its own init goes on for far longer than this after the release.
rel_settle:
    mov edi,300000
    jmp sleep_us

section .rodata
s_drv_version:  db "TIE amdvf", 0
s_drv_version_len equ $ - s_drv_version
section .bss
alignb 8
av_vf2pf_last:  resq 1
av_gim_feature: resd 1
av_reg_access:  resd 1
av_vf2pf_ms:    resd 1
av_vf2pf_count: resd 1
alignb 16
g_pf2vf:        resb 1024
g_vf2pf:        resb VF2PF_BYTES
section .text
