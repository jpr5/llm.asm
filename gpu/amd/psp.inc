; ============================================================================
; gpu/amd/psp.inc -- loading the VF's firmware through the PSP (MP0 13.0.10).
;
; Under SR-IOV the host's PSP is already running its secure OS; a VF only gets
; a GPCOM ring (C2PMSG_101: command, C2PMSG_102/103: ring address, then
; C2PMSG_102: write pointer + C2PMSG_101 = CONSUME_CMD) and may load the
; firmware the host lets it (amdgpu_virt_fw_load_skip_check for 13.0.10: CAP,
; the CP RS64 images with their stacks, MES and MES KIQ with theirs). Each
; load is a 1 KB command buffer (psp_gfx_cmd_resp) naming the firmware's MC
; address, size and type; the PSP writes the frame's fence value when done
; and a status in the buffer's response. After the last one (MES KIQ stack),
; GFX_CMD_ID_AUTOLOAD_RLC starts the RLC's autoload of what was loaded.
; (psp_v13_0.c, amdgpu_psp.c, psp_gfx_if.h; amdgpu_ucode.c for which part of
; each file is the image.)
; ============================================================================
%define GFX_CTRL_CMD_ID_INIT_GPCOM_RING     0x00020000
%define GFX_CTRL_CMD_ID_CONSUME_CMD         0x00090000
%define GFX_CTRL_CMD_ID_DESTROY_GPCOM_RING  0x000C0000
%define GFX_CMD_ID_LOAD_IP_FW               0x06
%define GFX_CMD_ID_AUTOLOAD_RLC             0x21
%define PSP_RING_BYTES      0x1000
%define PSP_FRAME_DW        16
%define PSP_CMD_RESP_STATUS 864         ; psp_gfx_cmd_resp.resp.status
%define PSP_CMD_RESP_FW_LO  872
; firmware types (psp_gfx_if.h)
%define FWT_CP_MES          33
%define FWT_MES_STACK       34
%define FWT_CP_MES_KIQ      81
%define FWT_MES_KIQ_STACK   82
%define FWT_RS64_PFP        87
%define FWT_RS64_ME         88
%define FWT_RS64_MEC        89
%define FWT_RS64_PFP_P0_STACK 90
; firmware file headers (amdgpu_ucode.h)
%define FH_UCODE_VERSION    16
%define FH_ARRAY_OFFSET     24
%define GFX2_UCODE_SIZE     36
%define GFX2_DATA_SIZE      44
%define GFX2_DATA_OFFSET    48
%define GFX2_START_LO       52
%define GFX2_START_HI       56
%define MES_UCODE_SIZE      36
%define MES_UCODE_OFFSET    40
%define MES_DATA_SIZE       48
%define MES_DATA_OFFSET     52
%define MES_UC_START_LO     56
%define MES_UC_START_HI     60
; firmware files: index into fw_files
%define FW_PFP      0
%define FW_ME       1
%define FW_MEC      2
%define FW_MES      3
%define FW_MES1     4
%define FW_COUNT    5
%define FW_MAX_BYTES (512 * 1024)
%define G_PATH_BYTES 512
%define FW_HEAD 64                      ; bytes of a file that the fields above lie in

section .text

; vmc(rdi = VRAM offset) -> rax = its MC address
vmc:
    mov rax,[av_fb_mc]
    add rax,rdi
    ret
; vva(rdi = VRAM offset) -> rax = its CPU address (BAR0)
vva:
    mov rax,[av_vram]
    add rax,rdi
    ret

; vram_zero(rdi = VRAM offset, rsi = bytes, multiple of 4)
vram_zero:
    push rdi
    call vva
    mov rdi,rax
    mov rcx,rsi
    shr rcx,2
    xor eax,eax
    rep stosd
    pop rdi
    ret
; vram_copy(rdi = VRAM offset, rsi = source, rdx = bytes): dword stores, the tail zero-padded
vram_copy:
    push rdi
    call vva
    mov rdi,rax
    mov rcx,rdx
    shr rcx,2
    rep movsd
    mov rcx,rdx
    and ecx,3
    jz .d
    xor eax,eax
.t:                             ; the last 1..3 bytes as one dword
    shl eax,8
    mov al,[rsi+rcx-1]
    dec ecx
    jnz .t
    mov [rdi],eax
.d:
    pop rdi
    ret

; fw_read_all -> eax 0 / -1: read the five firmware files from $TIE_FIRMWARE (default /firmware)
fw_read_all:
    push rbx
    push r12
    push r13
    lea rdi,[s_env_fw]
    call getenv
    test rax,rax
    jnz .dir
    lea rax,[s_def_fw]
.dir:
    mov r13,rax
    xor ebx,ebx
.f:
    lea rdi,[g_path]
    mov rsi,r13
    mov rdx,[fw_names+rbx*8]
    mov ecx,G_PATH_BYTES
    call strcpy2
    lea rdi,[g_path]
    mov r12,rbx
    imul r12,r12,FW_MAX_BYTES
    lea rsi,[fw_buf]
    add rsi,r12
    mov edx,FW_MAX_BYTES
    call file_read
    test rax,rax
    jle .bad
    mov [fw_len+rbx*8],rax
    LOG "fw: "
    lea rdi,[g_path]
    call puts
    LOG " "
    LOGD rax
    LOG " bytes, ucode version "
    lea rsi,[fw_buf]
    add rsi,r12
    mov eax,[rsi+FH_UCODE_VERSION]
    LOGX rax
    LOGNL
    inc ebx
    cmp ebx,FW_COUNT
    jb .f
    xor eax,eax
    jmp .out
.bad:
    LOG "fw: cannot read "
    lea rdi,[g_path]
    call puts
    LOG " (scripts/gpu/firmware.sh fetch-amd; TIE_FIRMWARE=its directory)"
    LOGNL
    mov eax,-1
.out:
    pop r13
    pop r12
    pop rbx
    ret

; fw_ptr(edi = file index) -> rax = its bytes in fw_buf
fw_ptr:
    mov eax,edi
    imul rax,rax,FW_MAX_BYTES
    lea rcx,[fw_buf]
    add rax,rcx
    ret

; psp_wait101 -> eax 0 when C2PMSG_101 shows the response flag with status 0 (5 s)
psp_wait101:
    push rbx
    push r12
    mov ebx,5000
.w:
    mov edi,MP0_MP0_SMN_C2PMSG_101
    call rreg
    mov r12d,eax
    and eax,0x8000FFFF
    cmp eax,0x80000000
    je .ok
    mov edi,1000
    call sleep_us
    dec ebx
    jnz .w
    LOG "psp: no response in C2PMSG_101 ("
    LOGX r12
    LOG ")"
    LOGNL
    mov eax,-1
    jmp .out
.ok:
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; psp_ring_init -> eax 0 / -1: (re)create the VF's GPCOM ring
psp_ring_init:
    push rbx
    mov dword [av_psp_seq],0
    mov edi,MP0_MP0_SMN_C2PMSG_101          ; stop the ring the last driver left
    mov esi,GFX_CTRL_CMD_ID_DESTROY_GPCOM_RING
    call wreg
    mov edi,20000
    call sleep_us
    call psp_wait101
    test eax,eax
    jnz .out
    ; An engine that was ended leaves its fences in the card's memory, and the numbers begin at 1 again: none of them may pass for an
    ; answer to this one.  The PSP's, now that it writes no more, and the queues' page with all that lies beside it.
    mov edi,VO_PSP_RING
    mov esi,0x3000
    call vram_zero
    mov edi,VO_MES
    mov esi,VO_RES1 - VO_MES
    call vram_zero
    call hdp_flush
    mov edi,VO_PSP_RING
    call vmc
    mov rbx,rax
    mov edi,MP0_MP0_SMN_C2PMSG_102
    mov esi,ebx
    call wreg
    mov edi,MP0_MP0_SMN_C2PMSG_103
    shr rbx,32
    mov esi,ebx
    call wreg
    mov edi,MP0_MP0_SMN_C2PMSG_101
    mov esi,GFX_CTRL_CMD_ID_INIT_GPCOM_RING
    call wreg
    mov edi,20000
    call sleep_us
    call psp_wait101
    test eax,eax
    jnz .out
    mov edi,MP0_MP0_SMN_C2PMSG_101
    call rreg
    LOG "psp: GPCOM ring at VRAM "
    LOGX VO_PSP_RING
    LOG " created (C2PMSG_101 "
    LOGX rax
    mov edi,MP0_MP0_SMN_C2PMSG_102
    call rreg
    LOG ", wptr "
    LOGX rax
    LOG ")"
    LOGNL
    xor eax,eax
.out:
    pop rbx
    ret

; psp_submit(edi = cmd_id, esi = fw type, rdx = fw MC address, ecx = fw bytes) -> eax = response status,
; or -1 on a fence timeout (5 s). Builds the command buffer in VRAM, a ring frame, and kicks the PSP.
psp_submit:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r13d,esi
    mov r14,rdx
    mov r15d,ecx
    mov edi,VO_PSP_CMD
    mov esi,1024
    call vram_zero
    mov edi,VO_PSP_CMD
    call vva
    mov [rax+8],r12d                ; cmd_id
    mov [rax+28],r14d               ; cmd_load_ip_fw: fw_phy_addr_lo
    mov rcx,r14
    shr rcx,32
    mov [rax+32],ecx                ;                 fw_phy_addr_hi
    mov [rax+36],r15d               ;                 fw_size
    mov [rax+40],r13d               ;                 fw_type
    ; the frame at the PSP's write pointer
    mov edi,MP0_MP0_SMN_C2PMSG_102
    call rreg
    mov ebx,eax                     ; wptr, dwords
    and eax,(PSP_RING_BYTES / 4) - 16       ; (whole frames of 64 bytes, inside the ring, whatever it says)
    mov edi,VO_PSP_RING
    lea rdi,[rdi+rax*4]
    mov esi,64
    push rdi
    call vram_zero
    pop rdi
    call vva
    mov rcx,rax
    mov edi,VO_PSP_CMD
    call vmc
    mov [rcx+0],eax                 ; cmd_buf_addr_lo
    shr rax,32
    mov [rcx+4],eax                 ; cmd_buf_addr_hi
    mov edi,VO_PSP_FENCE
    call vmc
    mov [rcx+12],eax                ; fence_addr_lo
    shr rax,32
    mov [rcx+16],eax                ; fence_addr_hi
    inc dword [av_psp_seq]
    mov eax,[av_psp_seq]
    mov [rcx+20],eax                ; fence_value
    call hdp_flush
    add ebx,PSP_FRAME_DW
    and ebx,(PSP_RING_BYTES / 4) - 1
    mov edi,MP0_MP0_SMN_C2PMSG_102
    mov esi,ebx
    call wreg
    mov edi,MP0_MP0_SMN_C2PMSG_101
    mov esi,GFX_CTRL_CMD_ID_CONSUME_CMD
    call wreg
    ; the fence
    call now_us
    mov rbx,rax
    mov edi,VO_PSP_FENCE
    call vva
    mov r13,rax
.w:
    mov eax,[r13]
    cmp eax,[av_psp_seq]
    je .done
    mov edi,100
    call udelay
    call now_us
    sub rax,rbx
    cmp rax,5000000
    jb .w
    LOG "psp: fence timeout (fence "
    mov eax,[r13]
    LOGX rax
    LOG ", C2PMSG_101 "
    mov edi,MP0_MP0_SMN_C2PMSG_101
    call rreg
    LOGX rax
    LOG ")"
    LOGNL
    mov eax,-1
    jmp .out
.done:
    call now_us
    sub rax,rbx
    mov [av_psp_last_us],rax
    mov edi,VO_PSP_CMD
    call vva
    mov eax,[rax+PSP_CMD_RESP_STATUS]
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; fw_section(rbx = a line of fw_loads, r15d = the next free VRAM offset) -> rsi = the section, r14d = its bytes, more
; than 0; CF: it isn't inside its file, or it has no room before VO_FW_END.  Keeps rbx, r12, r15
fw_section:
    movzx edi,byte [rbx+1]          ; file
    mov r8,[fw_len+rdi*8]
    cmp r8,FW_HEAD
    jb .bad                         ; (shorter than the fields below)
    call fw_ptr
    mov rsi,rax
    movzx edi,byte [rbx+1]
    movzx r13d,byte [rbx+2]         ; 0 code, 1 data/stack
    cmp edi,FW_MES
    jae .mes
    ; CP RS64 (gfx_firmware_header_v2_0): code = [ucode_array_offset, +ucode_size], stack = [data_offset, +data_size]
    mov r14d,[rsi+GFX2_UCODE_SIZE]
    mov eax,[rsi+FH_ARRAY_OFFSET]
    test r13d,r13d
    jz .have
    mov r14d,[rsi+GFX2_DATA_SIZE]
    mov eax,[rsi+GFX2_DATA_OFFSET]
    jmp .have
.mes:
    ; MES (mes_firmware_header_v1_0): code = [mes_ucode_offset, +size], data = [mes_ucode_data_offset, +size]
    mov r14d,[rsi+MES_UCODE_SIZE]
    mov eax,[rsi+MES_UCODE_OFFSET]
    test r13d,r13d
    jz .have
    mov r14d,[rsi+MES_DATA_SIZE]
    mov eax,[rsi+MES_DATA_OFFSET]
.have:
    test r14d,r14d
    jz .bad
    movzx edi,byte [rbx+1]
    lea rcx,[rax+r14]               ; (32 bits each: no carry)
    cmp rcx,[fw_len+rdi*8]
    ja .bad
    lea rcx,[r14+0xFFF]
    and rcx,-4096
    mov edx,r15d
    add rcx,rdx
    cmp rcx,VO_FW_END
    ja .bad
    add rsi,rax
    clc
    ret
.bad:
    stc
    ret

; psp_load_all -> eax 0 / -1: put every image in VRAM and have the PSP load it, then start the
; RLC autoload. The list (fw_loads) is amdgpu's order for MP0 13.0.10 under SR-IOV, CAP aside
; (no CAP image is published in linux-firmware; amdgpu loads it only when present).
psp_load_all:
    push rbx
    push r12
    push r13
    push r14
    push r15
    ; every section first, before anything goes to the card
    mov r15d,VO_FW
    lea rbx,[fw_loads]
.look:
    cmp byte [rbx],0
    je .good
    call fw_section
    jc .damaged
    add r14d,0xFFF
    and r14d,~0xFFF
    add r15d,r14d
    add rbx,3
    jmp .look
.damaged:
    LOG "fw: a firmware file is damaged, or its parts are larger than the room for them: file "
    movzx eax,byte [rbx+1]
    LOGD rax
    LOGNL
    jmp .fail
.good:
    mov edi,VO_FW
    mov esi,VO_FW_END - VO_FW
    call vram_zero
    mov r15d,VO_FW                  ; next free VRAM offset
    lea rbx,[fw_loads]
.l:
    movzx r12d,byte [rbx]           ; fw type
    test r12d,r12d
    jz .auto
    call fw_section                 ; (looked at above: it is one)
    mov edi,r15d
    mov rdx,r14
    call vram_copy
    call hdp_flush
    mov edi,r15d
    call vmc
    mov rdx,rax
    mov edi,GFX_CMD_ID_LOAD_IP_FW
    mov esi,r12d
    mov ecx,r14d
    call psp_submit
    LOG "psp: LOAD_IP_FW type "
    LOGD r12
    LOG " ("
    LOGD r14
    LOG " bytes at VRAM "
    LOGX r15
    LOG ") -> status "
    LOGX rax
    LOG " in "
    LOGD qword [av_psp_last_us]
    LOG " us"
    LOGNL
    mov [av_fw_status],eax          ; the host's answer, for who asks why
    test eax,eax
    jnz .fail
    add r14d,0xFFF
    and r14d,~0xFFF
    add r15d,r14d
    add rbx,3
    jmp .l
.auto:
    mov edi,GFX_CMD_ID_AUTOLOAD_RLC
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call psp_submit
    LOG "psp: AUTOLOAD_RLC -> status "
    LOGX rax
    LOGNL
    test eax,eax
    jnz .fail
    xor eax,eax
    jmp .out
.fail:
    mov eax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

section .rodata
s_env_fw:   db "TIE_FIRMWARE=", 0
s_def_fw:   db "/firmware", 0
fn_pfp:     db "/gc_11_0_3_pfp.bin", 0
fn_me:      db "/gc_11_0_3_me.bin", 0
fn_mec:     db "/gc_11_0_3_mec.bin", 0
fn_mes:     db "/gc_11_0_3_mes_2.bin", 0
fn_mes1:    db "/gc_11_0_3_mes1.bin", 0
align 8
fw_names:   dq fn_pfp, fn_me, fn_mec, fn_mes, fn_mes1
; (type, file, 0 code / 1 stack) in amdgpu's AMDGPU_UCODE_ID order
fw_loads:
    db FWT_RS64_PFP, FW_PFP, 0
    db FWT_RS64_ME, FW_ME, 0
    db FWT_RS64_MEC, FW_MEC, 0
    db FWT_RS64_PFP_P0_STACK, FW_PFP, 1
    db FWT_RS64_PFP_P0_STACK + 1, FW_PFP, 1
    db FWT_RS64_PFP_P0_STACK + 2, FW_ME, 1
    db FWT_RS64_PFP_P0_STACK + 3, FW_ME, 1
    db FWT_RS64_PFP_P0_STACK + 4, FW_MEC, 1
    db FWT_RS64_PFP_P0_STACK + 5, FW_MEC, 1
    db FWT_RS64_PFP_P0_STACK + 6, FW_MEC, 1
    db FWT_RS64_PFP_P0_STACK + 7, FW_MEC, 1
    db FWT_CP_MES, FW_MES, 0
    db FWT_MES_STACK, FW_MES, 1
    db FWT_CP_MES_KIQ, FW_MES1, 0
    db FWT_MES_KIQ_STACK, FW_MES1, 1
    db 0

section .bss
alignb 8
av_fb_mc:       resq 1
av_psp_last_us: resq 1
av_fw_status:   resd 1              ; the last LOAD_IP_FW's status (0: taken; -1: no answer)
av_psp_seq:     resd 1
alignb 8
fw_len:         resq FW_COUNT
g_path:         resb G_PATH_BYTES
alignb 4096
fw_buf:         resb FW_MAX_BYTES * FW_COUNT
section .text
