; ============================================================================
; gpu/bm/gb20x/cc/gb20x_cc.inc -- upstream's Blackwell driver on a card in
; confidential mode (docs/GPU-CC.md, "Without NVIDIA's driver"). Included into
; the build's copy of bmb.asm by scripts/gpu/bmb_gb20x.py --cc, which also leads
; its places of call here. BEING BUILT: a card has seen it up to the first objects. The engine's
; calls through the channels are in gb20x_cc_work.inc.
;
;   cc_mode      before anything: is the card in that mode, and not in the one
;                for developers?
;   cc_session   once the first stage runs: the session (SPDM) through one
;                shared page pair and MAILBOX0, then the first two messages,
;                which upstream queues before the start
;   cc_push, cc_pop   the message queue, each message sealed in whole pages
;   cc_fb_page   a page of the card's memory, by the firmware's own command:
;                BAR 1 is closed
;   cc_sec_open  the security engine's channel, the one way in for the bytes that
;                the other channels run on; cc_sec_in, cc_sec_run
;   cc_copy_open a copy channel with keys, its queue in the card's memory: the way
;                out, and the fast way in
;   cc_compute   the compute channel, its queue there too, and upstream's hello kernel
;                on it. Upstream's own two channels are not opened in this mode
;
; The cryptography is behind ST_TIE_CC in the system table that TIE's family
; adapter makes (gpu/bm/gb20x/cc/glue.asm, gpu/cc/session). From NVIDIA's open
; kernel modules (MIT), read, not copied: the files docs/GPU-CC.md names.
; ============================================================================
%macro CC_CALL 1                        ; keeps rbx, rbp, r12-r15
    mov rax,[sys_table]
    mov rax,[rax+ST_TIE_CC]
    mov rax,[rax+%1]
    push rbp
    mov rbp,rsp
    and rsp,-16
    cld
    call rax
    mov rsp,rbp
    pop rbp
%endmacro

cc_mode:
    mov edi,CC_REG_MODE
    call gpu_rd32
    mov [cc_reg],eax
    show k_cc_mode,[cc_reg],8
    say k_nl
    mov eax,[cc_reg]
    cmp eax,-1
    je .no
    and eax,3
    cmp eax,1
    je .r
.no:
    say k_cc_not
    xor eax,eax
.r: ret

; the first stage's session part runs, or it left an error (cc_bad)
cc_chk_started:
    mov edi,NV_GSP_MAILBOX0
    call gpu_rd32
    mov [last_mb0],eax
    test eax,eax
    jz .r
    cmp eax,CC_MB_STARTED
    je .yes
    cmp eax,[buf_dev+8*D2]              ; the parameters' address is still there
    je .no
    mov byte [cc_bad],1
.yes:
    mov eax,1
.r: ret
.no:
    xor eax,eax
    ret
cc_chk_answer:
    mov edi,NV_GSP_MAILBOX0
    call gpu_rd32
    mov [last_mb0],eax
    xor ecx,ecx
    cmp eax,CC_MB_ANSWER
    sete cl
    mov eax,ecx
    ret
cc_chk_cleared:
    mov edi,NV_GSP_MAILBOX0
    call gpu_rd32
    mov [last_mb0],eax
    test eax,eax
    setz al
    movzx eax,al
    ret

; cc_exchange(rdi, rsi = frame in memory of its own, rdx = its bytes) -> rax = bytes of the
; answer, copied over it, or -1. System V, called by the session.
cc_exchange:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx,rsi
    cmp rdx,CC_FRAME
    ja .no
    mov rdi,[buf_host+8*D12]
    mov rcx,rdx
    rep movsb
    mfence
    cmp byte [cc_calls],0
    jne .call
    mov edi,NV_GSP_MAILBOX0
    mov esi,CC_MB_REQUEST
    call gpu_wr32
    test eax,eax
    jz .no
    poll_until cc_chk_answer,10000
    test eax,eax
    jz .no
.answered:
    lfence
    mov rsi,[buf_host+8*D12]
    mov ecx,[rsi+4]                     ; read once: what is copied is what was measured
    cmp ecx,CC_FRAME-12
    ja .no
    add ecx,12
    mov eax,ecx
    mov rdi,rbx
    rep movsb
    lea edx,[rax-12]
    mov [rbx+4],edx
    jmp .r
.no:
    mov rax,-1
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.call:                                  ; the firmware serves calls: it passes the frame on
    call m_clear
    mov byte [m_tx+M_CTL_HDR+4],CC_SPDM_CTRL
    mov edx,CC_CMD_SPDM
    mov ecx,CC_SPDM_PARAMS
    mov byte [cc_hush],1
    call m_ctl
    mov byte [cc_hush],0
    test eax,eax
    jz .no
    cmp dword [rx_wire+48+M_CTL_HDR+CC_SPDM_STATUS],0
    jne .no
    jmp .answered

; cc_session() -> eax = 1 with the keys made and the first two messages queued
cc_session:
    push rbx
    push r12
    say k_cc_wait
    mov byte [cc_bad],0
    poll_until cc_chk_started,10000
    test eax,eax
    jz .late
    cmp byte [cc_bad],0
    jne .bad
    lea rdi,[cc_exchange]
    CC_CALL CC_OPEN
    mov rbx,rax
    test rax,rax
    js .refused
    mov byte [cc_on],1
    mov edi,NV_GSP_MAILBOX0
    mov esi,CC_MB_KEYS
    call gpu_wr32
    test eax,eax
    jz .bad
    poll_until cc_chk_cleared,10000
    test eax,eax
    jz .late
    call build_sysinfo
    lea rsi,[sysinfo_buf]
    mov edx,SYSTEM_BYTES
    mov ecx,RPC_FN_SET_SYSTEM_INFO
    call queue_rpc
    test eax,eax
    jz .bad
    lea rsi,[reg_table]
    mov edx,REG_TABLE_BYTES
    mov ecx,RPC_FN_SET_REGISTRY
    call queue_rpc
    test eax,eax
    jz .bad
    say k_cc_ok
    mov eax,1
.r: pop r12
    pop rbx
    ret
.late:
    say k_cc_late
    jmp .fail
.refused:
    neg ebx
    show k_cc_refused,ebx,4
    say k_nl
    jmp .fail
.bad:
    say k_cc_failed
.fail:
    show k_mb0,[last_mb0],8
    say k_nl
    call dump_gsp_state
    mov byte [failed],1
    xor eax,eax
    jmp .r

; ---------------------------------------------------------------------------
; The queue: 63 pages after the header page; the write index is at +16 of the
; writer's header, the read index of its queue at +32 of the reader's.
; ---------------------------------------------------------------------------
; cc_put(rdi = writer, rsi = reader, rdx = pages, ecx = how many) -> eax = how many, or 0
cc_put:
    mov r10d,[rdi+16]
    mov r11d,[rsi+32]
    cmp r10d,63
    jae .no
    cmp r11d,63
    jae .no
    mov eax,r11d
    sub eax,r10d
    dec eax
    jns .free
    add eax,63
.free:                                  ; one page always stays free
    cmp ecx,eax
    ja .no
    mov r8,rdi
    mov r9d,ecx
    mov eax,ecx
    mov rsi,rdx
.p: lea edi,[r10+1]
    shl edi,12
    add rdi,r8
    mov ecx,512
    rep movsq
    inc r10d
    cmp r10d,63
    jb .n
    xor r10d,r10d
.n: dec r9d
    jnz .p
    mfence
    mov [r8+16],r10d
    ret
.no:
    xor eax,eax
    ret

; cc_take(rdi = writer, rsi = reader, rdx = room for 16 pages, r9 = 1: only look) -> eax = pages of the
; next message, copied; 0: none, or not all of it is there
cc_take:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov ebx,[rdi+16]
    mov r15d,[rsi+32]
    cmp ebx,63
    jae .none
    cmp r15d,63
    jae .none
    sub ebx,r15d
    jz .none
    jns .there
    add ebx,63
.there:                                 ; ebx pages are there
    lfence
    mov ecx,1
    mov eax,r15d
    call .copy
%if CC_FW == 610
    mov ecx,[r14+16]                    ; the length of the sealed part, from our copy
    add ecx,CC_HEAD+4095
    jc .none
    shr ecx,12
%else
    mov ecx,[r14+40]                    ; how many pages, from our copy
    test ecx,ecx
    jz .none
%endif
    cmp ecx,16
    ja .none
    cmp ecx,ebx
    ja .none
    mov ebx,ecx
    mov eax,r15d
    call .copy
    lea eax,[r15+rbx]
    cmp eax,63
    jb .w
    sub eax,63
.w: mfence
    mov [r13+32],eax
    mov eax,ebx
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.none:
    xor eax,eax
    jmp .r
.copy:                                  ; ecx pages from page eax on
    mov r8d,ecx
    mov rdi,r14
.c: lea esi,[rax+1]
    shl esi,12
    add rsi,r12
    mov ecx,512
    rep movsq
    inc eax
    cmp eax,63
    jb .cn
    xor eax,eax
.cn:dec r8d
    jnz .c
    ret

; queue_push's place: (rdi = writer, rsi = reader, rdx = wire form, rcx) -> eax = pages or 0
cc_push:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
    test rsi,rsi                        ; nobody reads yet: our own header's zeros
    cmovz r13,rdi
    mov ebx,[rdx+24]                    ; the message with its own header
    cmp ebx,65536-CC_HEAD
    ja .no
    lea rsi,[rdx+16]
    lea rdi,[cc_buf+CC_HEAD]
    mov ecx,ebx
    rep movsb
    lea rdi,[cc_buf]
    mov esi,65536
    mov edx,ebx
    CC_CALL CC_SEAL
    test rax,rax
    jle .no
    mov ecx,eax
    mov rdi,r12
    mov rsi,r13
    lea rdx,[cc_buf]
    call cc_put
    jmp .r
.no:
    say k_cc_seal
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

; queue_pop's place: (rdi = writer, rsi = reader, rdx = wire form, rcx) -> rax = bytes of the wire form, as queue_pop, or 0
cc_pop:
    push rbx
    push r12
    mov r12,rdx
    lea rdx,[cc_buf]
    call cc_take
    test eax,eax
    jz .r
    lea rdi,[cc_buf]
    mov esi,eax
    shl esi,12
    CC_CALL CC_UNSEAL
    test rax,rax
    jle .bad                            ; the session is over; nothing more will verify
    cmp rax,65536-16
    ja .bad
    mov ebx,[cc_buf+CC_HEAD+8]          ; the message says its length itself, its own header with it: so much has to be there.
    cmp ebx,32                          ; (behind it lies what an earlier one left)
    jb .bad
    cmp rbx,rax
    ja .bad
    mov qword [r12],0
    mov qword [r12+8],0
    lea rdi,[r12+16]
    lea rsi,[cc_buf+CC_HEAD]
    mov ecx,eax
    rep movsb
    lea eax,[rbx+16+7]
    and eax,-8
.r: pop r12
    pop rbx
    ret
.bad:
    say k_cc_open
    xor eax,eax
    jmp .r

; ---------------------------------------------------------------------------
; cc_fb_page: fb_page's middle (rbx = the page in the card's memory, r12 = ours,
; r13d = 1: write it first) -> eax = 1 with fb_vbuf = the page as read
; ---------------------------------------------------------------------------
cc_fb_page:
    test r13d,r13d
    jz .read
    lea rdi,[cc_buf]                    ; sealed in memory of ours, then copied out
    mov rsi,r12
    mov ecx,512
    rep movsq
    lea rdi,[cc_buf]
    mov esi,4096
    lea rdx,[cc_tag]
    CC_CALL CC_MEM_SEAL
    test rax,rax
    js .no
    lea rsi,[cc_buf]
    mov rdi,[buf_host+8*D13]
    mov ecx,512
    rep movsq
    call m_clear
    lea rdi,[m_tx+M_CTL_HDR]
    mov rax,[buf_dev+8*D13]
    mov [rdi],rax                       ; from: shared system memory
    mov qword [rdi+8],4096
    mov dword [rdi+24],1
    lea rsi,[cc_tag]
    lea rdi,[m_tx+M_CTL_HDR+32]
    movsq
    movsq
    mov [rdi],rbx                       ; to: the card's
    mov qword [rdi+8],4096
    mov dword [rdi+24],2
    mov dword [rdi+28],2                ; as NVIDIA's driver calls the card's memory
    call .ask
    jz .no
.read:
    call m_clear
    lea rdi,[m_tx+M_CTL_HDR]
    mov [rdi],rbx
    mov qword [rdi+8],4096
    mov dword [rdi+24],2
    mov dword [rdi+28],2                ; as NVIDIA's driver calls the card's memory
    mov rax,[buf_dev+8*D13]
    mov [rdi+48],rax
    mov qword [rdi+56],4096
    mov dword [rdi+72],1
    call .ask
    jz .no
    lea rsi,[rx_wire+48+M_CTL_HDR+32]
    lea rdi,[cc_tag]
    movsq
    movsq
    mov rsi,[buf_host+8*D13]
    lea rdi,[fb_vbuf]
    mov ecx,512
    rep movsq
    lea rdi,[fb_vbuf]
    mov esi,4096
    lea rdx,[cc_tag]
    CC_CALL CC_MEM_OPEN
    test rax,rax
    js .no
    mov eax,1
    ret
.no:
    say k_cc_memory
    xor eax,eax
    ret
.ask:
    mov qword [m_tx+M_CTL_HDR+80],4096
    mov edx,CC_CMD_MEMORY
    mov ecx,CC_MEM_PARAMS
    mov byte [cc_hush],1
    call m_ctl
    mov byte [cc_hush],0
    test eax,eax
    jnz .asked
    show k_m_status,[m_nv_status],8
    say k_nl
    xor eax,eax
.asked:
    ret

; cc_tabs_get() -> eax = 1 with cc_tabs = memory of ours for the page tables, zeros at first
cc_tabs_get:
    cmp qword [cc_tabs],0
    jne .ok
    mov edi,EFI_BOOT_SERVICES_DATA
    mov esi,M2_TWIN
    lea rdx,[cc_tabs]
    boot_call BS_ALLOCATE_POOL
    test rax,rax
    jns .ok
    mov qword [cc_tabs],0
    xor eax,eax
    ret
.ok:
    mov eax,1
    ret

; cc_names: the firmware gives the part of it that signs reports what belongs in there: the driver's version, the
; VBIOS's, the board's names. Without it a report is good, but NVIDIA's reference values for it can't be found
cc_names:
    call m_clear
    mov byte [m_tx+M_CTL_HDR+4],CC_SPDM_NAMES
    mov edx,CC_CMD_SPDM
    mov ecx,CC_SPDM_PARAMS
    call m_ctl
    test eax,eax
    jz .no
    cmp dword [rx_wire+48+M_CTL_HDR+CC_SPDM_STATUS],0
    je .r
.no:
    say k_cc_names
.r: ret

; cc_guest: the first call of NVIDIA's driver once the firmware serves calls: whose messages these are. They
; are those of the release that the firmware is from, and the card's report names it as the driver's
; version: by it NVIDIA's reference values are found. Without it there is no version in the report, so an
; answer that isn't there stops nothing else
cc_guest:
    call m_clear
    lea rdi,[m_tx]
    mov dword [rdi],CC_VGX_MAJOR        ; vgpu_version.h, of that release
    mov dword [rdi+4],CC_VGX_MINOR
    mov eax,256
    mov [rdi+8],eax
    mov [rdi+12],eax
    mov [rdi+16],eax
    add rdi,24
    lea rsi,[cc_release]
    mov ecx,cc_release_end-cc_release
    rep movsb
    mov dword [m_tx+24+2*256],'TIE'
    mov edx,CC_GUEST_BYTES
    mov ecx,CC_FN_GUEST
    mov byte [m_rpc_anylen],1
    call m_rpc
    mov byte [m_rpc_anylen],0
    test eax,eax
    jnz .r
    say k_cc_guest
.r: ret
cc_release: db FW_NAME,0
cc_release_end:

; cc_clear() -> eax = 1: the slab's part for the channels' instance blocks and method buffers is
; zeros, by the firmware
cc_clear:
    push rbx
    xor ebx,ebx
.n: mov rax,[m2_fb]
    add rax,rbx
    call cc_wipe
    test eax,eax
    jz .no
    add ebx,0x10000
    cmp ebx,CC_SLAB
    jb .n
    mov eax,1
.no:
    pop rbx
    ret

; cc_wipe(rax = where in the card's memory) -> eax = 1: 64 KB there are zeros
cc_wipe:
    push rax
    call m_clear
    pop rax
    lea rdi,[m_tx+M_CTL_HDR]
    mov [rdi+48],rax
    mov qword [rdi+56],0x10000
    mov dword [rdi+72],2
    mov dword [rdi+76],2
    mov qword [rdi+80],0x10000
    mov dword [rdi+92],1                ; fill, with zeros
    mov edx,CC_CMD_MEMORY
    mov ecx,CC_MEM_PARAMS
    call m_ctl
    test eax,eax
    jnz .r
    say k_cc_memory
    xor eax,eax
.r: ret

; cc_goodbye: after the unload message the firmware says that its keys are gone, and waits for us
cc_goodbye:
    poll_until .gone,4000
    test eax,eax
    jz .r
    mov edi,NV_GSP_MAILBOX1
    mov esi,CC_MB_BYE
    call gpu_wr32
.r: ret
.gone:
    mov edi,NV_GSP_MAILBOX1
    call gpu_rd32
    xor ecx,ecx
    cmp eax,CC_MB_GONE
    sete cl
    cmp eax,CC_MB_GONE+0x1c
    sete al
    or al,cl
    movzx eax,al
    ret

; ---------------------------------------------------------------------------
; The security engine's channel. Its queue, end pointer and pushbuffers are in
; shared memory, and it does nothing that isn't signed: it decrypts bytes of
; ours into the card's memory, and writes a count for us when that is done.
; What it is, and the methods: docs/GPU-CC.md, server/internal/gpucc/stream.go.
; ---------------------------------------------------------------------------
%define CC_AREA 0x170000                ; the arena's part for it, behind the engine HAL's, below A_CTX: shared
%define CC_AREA_BYTES 0x10000
%define S_RING CC_AREA
%define S_USERD (CC_AREA+0x1000)
%define S_PB (CC_AREA+0x2000)           ; 4 pushbuffers of 1 KiB, in turns
%define S_SIGN (CC_AREA+0x3000)         ; 128 signatures, in turns
%define S_SEM (CC_AREA+0x4000)
%define S_TAG (CC_AREA+0x4100)          ; 128 tags, in turns
%define S_NOTE (CC_AREA+0x4a00)         ; the copy channel: what it copies out when it is done,
%define S_DONE (CC_AREA+0x4a40)         ; and where to
%define S_TAKEN (CC_AREA+0x4b00)        ; the short way: the state block is in
%define S_OTAG (CC_AREA+0x4a80)         ; its tag for a page out, and the IV that it writes too
%define S_ITAG (CC_AREA+0x4ac0)
%define S_DATA (CC_AREA+0x5000)
%define S_DATA_BYTES 0x9000
%define S_OUT (CC_AREA+0xe000)          ; a page out, a page in
%define S_IN (CC_AREA+0xf000)
; in the card's memory, from m2_sfb_off on: upstream's fault buffer, which this mode leaves out
%define P_PAGE 0                        ; two pages for the test
%define P_RING 0x10000
%define P_USERD 0x11000
%define P_PB 0x12000                    ; 16 pushbuffers of 1 KiB, in turns
%define F_AINST 0x20000
%define P_NEXT 0x6000                   ; from the copy channel's queue, end and pushbuffers to the compute channel's
%define P_SEM 0x1c000                   ; semaphores: +0 the channel's own, +0x20 a launch's
%define P_CODE 0x1d000
%define P_QMD 0x1e000                   ; as upstream's A_QMD: v03, constants at +0x100, v05 at +0x500
%define P_OUT 0x1f000
%define P_CTX 0x40000                   ; the security engine's context: what it keeps of a channel
%define CC_CTX_BYTES 0x10000            ; as NVIDIA's driver gave it on this card
%define CC_SEM_RELEASE 0x01100001       ; clc96f.h: after idle, 64 bits
%define CC_SEM_WAIT 0x01000003          ; until it is that or more
%define F_SINST 0x18000                 ; in the slab: instance block and RAMFC, the method buffer at +0x1000
%if CC_AREA < A_OUT2+0x1000 || CC_AREA+CC_AREA_BYTES > A_CTX || F_SINST < F_EINST+0x1000+M2_MTHD || F_AINST < F_SINST+0x1000+M2_MTHD || F_AINST+0x1000+M2_MTHD > F_PT
%error the security engine's memory overlaps something
%endif
%if F_AINST+0x1000+M2_MTHD > CC_SLAB || CC_SLAB > F_PT
%error cc_clear leaves a channel out, or takes the page tables
%endif
%define SEC_SRC 0x400                   ; clcba2.h; an address is two methods, its upper half first
%define SEC_DST 0x408
%define SEC_SIZE 0x410
%define SEC_TAG 0x414
%define SEC_SIGN 0x41c
%define SEC_SEM 0x440
%define SEC_PAYLOAD 0x448
%define SEC_RELEASE 0x450
%define SEC_EXECUTE 0x470

; cc_runlist(edi = the engine's type in the device table) -> eax = its runlist, or -1
cc_runlist:
    push rbx
    push r12
    push r13
    push r14
    mov r14d,edi
    xor r13d,r13d
.round:
    call m_clear
    mov [m_tx+M_CTL_HDR],r13d
    mov edx,M_CMD_DI
    mov ecx,M_DI_BYTES
    call m_ctl
    test eax,eax
    jz .no
    mov ebx,[rx_wire+48+M_CTL_HDR+4]
    cmp ebx,M_DI_MAX
    ja .no
    lea r12,[rx_wire+48+M_CTL_HDR+12]
.e: test ebx,ebx
    jz .next
    mov eax,[r12+4*M_DI_RUNLIST]
    cmp [r12+4*M_DI_TYPE],r14d
    je .there
    add r12,M_DI_ENTRY
    inc r13d
    dec ebx
    jmp .e
.next:
    cmp dword [rx_wire+48+M_CTL_HDR+8],0
    je .no
    cmp r13d,M_DI_MAX*M_DI_ROUNDS
    jb .round
.no:
    mov eax,-1
.r: pop r14
    pop r13
    pop r12
    pop rbx
    ret
.there:
    mov ecx,[r12+4*11]                  ; engine_info.h: where its registers are, and those of its channels
    mov [cc_rl_pri],ecx
    mov ecx,[r12+4*14]
    mov [cc_rl_ch],ecx
    jmp .r

; cc_tell(edi = a channel's doorbell value, rsi = its runlist's two addresses): after work that didn't end,
; what the card's registers say about it. Reads only
cc_tell:
    push rbx
    push r12
    push r13
    push r14
    push r15
    movzx r12d,di
    mov ebx,[rsi]
    mov r13d,[rsi+4]
    show k_cc_tell,r12d,4
    show k_cc_tell_at,ebx,8
    lea edi,[r13+4*r12]
    call .look
    mov [cc_look],eax                   ; gb202/dev_runlist.h NV_CHRAM_CHANNEL
    show k_cc_tell_ch,[cc_look],8
    lea r14,[cc_tell_rl]                ; the runlist's
    mov r15d,ebx
    call .list
    mov edi,ebx                         ; and those of the unit that reads its queues
    add edi,0x10
    call .look
    test eax,1 << 31
    jz .r
    and eax,0x3fffc00
    mov r15d,eax
    show k_cc_tell_pb,r15d,8
    lea r14,[cc_tell_pbdma]
    call .list
.r: say k_nl
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.list:
    movsx eax,word [r14]
    test eax,eax
    js .e
    push rax
    show k_cc_tell_reg,[rsp],3
    pop rax
    lea edi,[r15+rax]
    call .look
    mov [cc_look],eax
    show k_cc_tell_is,[cc_look],8
    add r14,2
    jmp .list
.e: ret
.look:                                  ; edi -> eax; only where the window has registers
    test edi,3
    jnz .none
    cmp edi,0x1000000
    jb gpu_rd32
.none:
    mov eax,-1
    ret
cc_tell_rl: dw 0x000,0x004,0x010,0x014,0x080,0x084,0x088,0x08c,0x100,0x104,0x108,0x200,0x204,0x208,-1
cc_tell_pbdma: dw 0x000,0x014,0x018,0x01c,0x044,0x050,0x054,0x058,0x05c,0x0c0,0x0c4,0x0d0,0x100,0x108,0x120,0x148,-1

; cc_group(esi = handle, ecx = engine) -> eax = 1: a channel group in the channels' address space
cc_group:
    push rcx
    push rsi
    call m_clear
    pop rsi
    pop rcx
    mov dword [m_tx+M_ALLOC_HDR+8],M2_H_VASU
    mov [m_tx+M_ALLOC_HDR+12],ecx
    mov edi,M_H_DEVICE
    mov edx,M2_CL_TSG
    mov ecx,20
    jmp m_alloc

; cc_ch_fill(eax = the queue's place in the arena, ecx = engine, edx = the slab's part for the
; channel) -> rbx = the parameters of a channel with keys, but for the end pointer and the count
cc_ch_fill:
    push rax
    push rcx
    push rdx
    call m_clear
    lea rbx,[m_tx+M_ALLOC_HDR]
    mov eax,[rsp+16]
    call m2_va
    mov [rbx+CH_GPFIFO],rax
    mov dword [rbx+CH_ENTRIES],M2_RING
    mov dword [rbx+CH_FLAGS],CC_SECURE
    mov eax,[rsp+8]
    mov [rbx+CH_ENGINE],eax
    mov dword [rbx+CH_IFLAGS],M2_UP_IFLAGS
    lea rdi,[rbx+CH_INST]
    mov eax,[rsp]
    mov edx,0x1000
    call m2_fdesc
    lea rdi,[rbx+CH_RAMFC]
    mov eax,[rsp]
    mov edx,0x200
    call m2_fdesc
    lea rdi,[rbx+CH_MTHD]
    mov eax,[rsp]
    add eax,0x1000
    mov edx,M2_MTHD
    call m2_fdesc
    add rsp,24
    ret

; cc_sched(edi = group) -> eax = 1: its channels may run
cc_sched:
    push rdi
    call m_clear
    pop rdi
    mov byte [m_tx+M_CTL_HDR],1
    mov edx,M2_CMD_SCHED
    mov ecx,3
    jmp m2_ctl

; cc_token(edi = channel, ecx = runlist) -> eax = what its doorbell is rung with, or 0 (m2_token)
cc_token:
    push rcx
    push rdi
    call m_clear
    pop rdi
    mov dword [m_tx+M_CTL_HDR],-1
    mov edx,M2_CMD_TOKEN
    mov ecx,4
    call m2_ctl
    pop rcx
    test eax,eax
    jz .r
    movzx eax,word [rx_wire+48+M_CTL_HDR]
    shl ecx,16
    or eax,ecx
    or eax,M2_TOKEN_DB
.r: ret

; cc_sec_open() -> eax = 1 with the channel open and a page through it, there and back
cc_sec_open:
    push rbx
    push r12
    push r13
    cmp byte [m2_ctx_fb],1              ; the part of the arena from A_CTX on is the card's memory
    jne .no
    mov byte [m2_step],0x30
    call m_clear
    mov dword [m_tx+M_CTL_HDR],CC_ENG_SEC
    mov edx,CC_CMD_MASKS
    mov ecx,CC_MASKS_PARAMS
    call m_ctl
    test eax,eax
    jz .no
    lea rsi,[rx_wire+48+M_CTL_HDR+4+12] ; a program's
    lea rdi,[cc_mask]
    mov ecx,3
    rep movsd
    mov byte [m2_step],0x31             ; the masks first, as NVIDIA's driver
    call m_clear
    mov byte [m_tx+M_CTL_HDR],1
    mov edx,CC_CMD_READY
    mov ecx,1
    call m_ctl
    test eax,eax
    jz .no
    mov byte [m2_step],0x32
    mov edi,CC_RM_SEC
    call cc_runlist
    cmp eax,0x7f                        ; the doorbell has seven bits for it
    ja .no
    mov [cc_rl_s],eax
    mov rax,[cc_rl_pri]
    mov [cc_tell_s],rax

    mov byte [m2_step],0x33
    mov esi,CC_H_SGROUP
    mov ecx,CC_ENG_SEC
    call cc_group
    test eax,eax
    jz .no

    mov byte [m2_step],0x34
    lea rdi,[cc_mask]
    lea rsi,[cc_iv]
    CC_CALL CC_SEC_OPEN
    test rax,rax
    js .no
    mov eax,S_RING
    mov ecx,CC_ENG_SEC
    mov edx,F_SINST
    call cc_ch_fill
    lea rdi,[rbx+CH_USERD]
    mov eax,S_USERD
    mov edx,0x200
    call m2_desc
    lea rsi,[cc_iv]
    lea rdi,[rbx+CC_CH_IV]
    mov ecx,14
    rep movsd
    mov edi,CC_H_SGROUP
    mov esi,CC_H_SCH
    mov edx,M2_CL_GPFIFO
    mov ecx,CH_BYTES
    call m_alloc
    test eax,eax
    jz .no

    ; its context: without one the engine takes the channel, and does nothing for it
    mov ebx,[m2_sfb_off]
    add ebx,P_CTX
    mov eax,ebx
    add rax,[m2_fb]
    call cc_wipe
    test eax,eax
    jz .no
    call m_clear
    mov eax,ebx
    call m2_va
    lea rbx,[m_tx+M_CTL_HDR]
    mov dword [rbx+PR_ENGINE],CC_ENG_SEC
    mov dword [rbx+4],M_H_CLIENT
    mov dword [rbx+PR_CHCLIENT],M_H_CLIENT
    mov dword [rbx+PR_OBJECT],CC_H_SCH
    mov [rbx+24],rax                    ; mapped there, and how long
    mov qword [rbx+32],CC_CTX_BYTES
    mov edi,M_H_SUBDEV
    mov edx,M2_CMD_PROMOTE
    mov ecx,PR_BYTES
    call m2_ctl
    test eax,eax
    jz .no

    mov byte [m2_step],0x35
    call m_clear
    mov edi,CC_H_SCH
    mov esi,CC_H_SEC
    mov edx,CC_CL_SEC
    xor ecx,ecx
    call m_alloc
    test eax,eax
    jz .no
    mov byte [m2_step],0x36
    mov edi,CC_H_SGROUP
    call cc_sched
    test eax,eax
    jz .no
    mov byte [m2_step],0x37
    mov edi,CC_H_SCH
    mov ecx,[cc_rl_s]
    call cc_token
    test eax,eax
    jz .no
    mov [cc_tok_s],eax

    ; a page through it, into memory of the card's that nothing uses in this mode
    ; (upstream's fault buffer lies there), and back by the firmware
    mov byte [m2_step],0x38
    lea rdi,[cc_page]
    xor ecx,ecx
.fill:
    imul eax,ecx,0x9e3779b1
    mov [rdi+rcx*4],eax
    inc ecx
    cmp ecx,1024
    jb .fill
    mov eax,[m2_sfb_off]
    lea rsi,[cc_page]
    mov edx,4096-16
    call cc_sec_in
    test eax,eax
    jz .no
    mov eax,[m2_sfb_off]
    add eax,4096-16
    lea rsi,[cc_page+4096-16]
    mov edx,16
    call cc_sec_in
    test eax,eax
    jz .no
    call cc_sec_run
    test eax,eax
    jz .refused
    mov byte [m2_step],0x39
    mov ebx,[m2_sfb_off]
    add rbx,[m2_fb]
    xor r13d,r13d
    call cc_fb_page
    test eax,eax
    jz .no
    lea rsi,[cc_page]
    lea rdi,[fb_vbuf]
    mov ecx,512
    repe cmpsq
    jne .other
    say k_cc_sec_ok
    mov eax,1
.r: pop r13
    pop r12
    pop rbx
    ret
.refused:
    say k_cc_sec_no
    jmp .no
.other:
    say k_cc_sec_other
.no:
    xor eax,eax
    jmp .r

; cc_op(ecx = method, eax = value): one pair more. cc_op2: an address, rax.
cc_op2:
    push rax
    shr rax,32
    call cc_op
    pop rax
    add ecx,4
cc_op:
    mov edx,[cc_nop]
    lea r8,[cc_ops]
    mov [r8+rdx*8],ecx
    mov [r8+rdx*8+4],eax
    inc dword [cc_nop]
    ret
cc_op_sign:                             ; where this operation's signature will be
    mov eax,[cc_nsig]
    shl eax,5
    add eax,S_SIGN
    call m2_va
    mov ecx,SEC_SIGN
    jmp cc_op2

; cc_signed() -> eax = 1 with the operation signed and in the pushbuffer, a method at a time
cc_signed:
    lea rdi,[cc_ops]
    mov esi,[cc_nop]
    shl esi,3
    lea rdx,[cc_sig]
    CC_CALL CC_SEC_SIGN
    test rax,rax
    js .no
    mov eax,[cc_nsig]
    shl eax,5
    add eax,S_SIGN
    call m2_hp
    mov rdi,rax
    lea rsi,[cc_sig]
    mov ecx,4
    rep movsq
    inc dword [cc_nsig]
    and dword [cc_nsig],127
    mov eax,[cc_tail]
    and eax,3
    shl eax,10
    add eax,S_PB
    call m2_hp
    mov ecx,[cc_pbn]
    lea rdi,[rax+rcx*4]
    lea rsi,[cc_ops]
    mov ecx,[cc_nop]
    lea eax,[rcx*2]
    add [cc_pbn],eax
.m: mov eax,[rsi]
    shr eax,2
    or eax,(1 << 29) | (1 << 16) | (1 << 13)
    mov [rdi],eax
    mov eax,[rsi+4]
    mov [rdi+4],eax
    add rsi,8
    add rdi,8
    dec ecx
    jnz .m
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; cc_sec_in(eax = where in the arena, the card's part, rsi = bytes of ours, edx = how many, both in
; 16s) -> eax = 1, or 0 with nothing sent. It happens at the next cc_sec_run.
cc_sec_in:
    push rbx
    push r12
    push r13
    mov ebx,eax
    mov r12d,edx
    or eax,edx
    test eax,15
    jnz .no
    cmp ebx,A_CTX
    jb .no
    test edx,edx
    jz .no
    cmp edx,S_DATA_BYTES
    ja .no
    mov r13d,[cc_at]
    lea eax,[r13+rdx]
    cmp eax,S_DATA_BYTES
    ja .no
    cmp dword [cc_pbn],256-20-12        ; room for this one, and for the count at the end
    ja .no
    lea rdi,[cc_buf]                    ; sealed in memory of ours, then copied out
    mov ecx,edx
    rep movsb
    lea rdi,[cc_buf]
    mov esi,r12d
    lea rdx,[cc_tag]
    CC_CALL CC_SEC_SEAL
    test rax,rax
    js .no
    lea eax,[r13+S_DATA]
    call m2_hp
    mov rdi,rax
    lea rsi,[cc_buf]
    mov ecx,r12d
    rep movsb
    mov eax,[cc_ntag]
    shl eax,4
    add eax,S_TAG
    call m2_hp
    mov rdi,rax
    lea rsi,[cc_tag]
    movsq
    movsq
    mov dword [cc_nop],0
    lea eax,[r13+S_DATA]
    call m2_va
    mov ecx,SEC_SRC
    call cc_op2
    mov eax,ebx
    call m2_va
    mov ecx,SEC_DST
    call cc_op2
    mov eax,r12d
    mov ecx,SEC_SIZE
    call cc_op
    mov eax,[cc_ntag]
    shl eax,4
    add eax,S_TAG
    call m2_va
    mov ecx,SEC_TAG
    call cc_op2
    call cc_op_sign
    xor eax,eax
    mov ecx,SEC_EXECUTE
    call cc_op
    inc dword [cc_ntag]
    and dword [cc_ntag],127
    lea eax,[r13+r12+255]
    and eax,~255
    mov [cc_at],eax
    call cc_signed
    jmp .r
.no:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

; cc_sec_run() -> eax = 1 when the security engine has done all that cc_sec_in gave it
cc_sec_run:
    push rbx
    inc dword [cc_seq]
    mov dword [cc_nop],0
    call cc_op_sign
    mov eax,S_SEM
    call m2_va
    mov ecx,SEC_SEM
    call cc_op2
    mov eax,[cc_seq]
    mov ecx,SEC_PAYLOAD
    call cc_op
    xor eax,eax
    mov ecx,SEC_RELEASE
    call cc_op
    call cc_signed
    test eax,eax
    jz .r
    mov ebx,[cc_tail]
    mov eax,ebx
    and eax,3
    shl eax,10
    add eax,S_PB
    call m2_va
    mov edx,[cc_pbn]
    shl rdx,42
    or rax,rdx
    mov rcx,[m2_host]
    mov [rcx+rbx*8+S_RING],rax
    inc ebx
    and ebx,M2_RING-1
    mov [cc_tail],ebx
    mov dword [cc_pbn],0
    mov dword [cc_at],0
    sfence
    mov [rcx+S_USERD+USERD_GPPUT],ebx
    mfence
    mov edi,M2_DOORBELL
    mov esi,[cc_tok_s]
    call gpu_wr32
    test eax,eax
    jz .r
    mov eax,S_SEM
    mov edx,[cc_seq]
    call cc_spin
    test eax,eax
    jnz .r
    mov edi,[cc_tok_s]
    lea rsi,[cc_tell_s]
    call cc_tell
    xor eax,eax
.r: pop rbx
    ret

; ---------------------------------------------------------------------------
; A copy channel with keys. Its queue, end pointer and pushbuffers are in the card's
; memory, so the security engine writes them: what the doorbell starts is what we sealed.
; ---------------------------------------------------------------------------
; cc_copy_open() -> eax = 1 with the channel open, and a page through it out, in and out
cc_copy_open:
    push rbx
    push r12
    push r13
    mov byte [m2_step],0x40
    ; units 0 and 1 are engine 4, 2 and 3 engine 5, as kernel_ce_gb202.c has it, and none is the graphics
    ; engine's too in this mode: one that it shares doesn't encrypt
    call m_clear
    lea rdi,[m_tx+M_CTL_HDR]
    mov ecx,CC_UNITS+4
    mov eax,0xf
    rep stosd
    mov dword [rdi],(1 << 4) | (1 << 5)
    mov byte [rdi+4],1
    mov eax,4
    lea rdi,[m_tx+M_CTL_HDR]
    stosd
    stosd
    inc eax
    stosd
    stosd
    mov edx,CC_CMD_CEMAP
    mov ecx,CC_CEMAP_PARAMS
    call m_ctl
    test eax,eax
    jz .no
    call m_clear
    mov edx,CC_CMD_CEDB
    mov ecx,4
    call m_ctl
    test eax,eax
    jz .no
    xor r12d,r12d
.ask:
    call m_clear
    lea eax,[r12+M_ENG_COPY0]
    mov [m_tx+M_CTL_HDR],eax
    mov edx,CC_CMD_CE
    mov ecx,8
    call m_ctl
    test eax,eax
    jz .other                           ; no such engine
    test byte [rx_wire+48+M_CTL_HDR+5],CC_CE_SECURE
    jnz .found
.other:
    inc r12d
    cmp r12d,CC_COPIES
    jb .ask
    say k_cc_copy_none
    jmp .no
.found:
    add r12d,M_ENG_COPY0
    mov [cc_ce],r12d
    mov edi,r12d                        ; (the device table counts these the same)
    call cc_runlist
    cmp eax,0x7f
    ja .no
    mov [cc_rl_a],eax
    mov rax,[cc_rl_pri]
    mov [cc_tell_a],rax

    mov byte [m2_step],0x41             ; an empty queue
    lea rdi,[cc_page]
    mov ecx,512
    xor eax,eax
    rep stosq
    xor ebx,ebx
.clean:
    mov eax,[m2_sfb_off]
    lea eax,[rax+rbx+P_RING]
    lea rsi,[cc_page]
    mov edx,4096
    call cc_sec_in
    test eax,eax
    jz .no
    add ebx,4096
    cmp ebx,0x2000
    jb .clean
    call cc_sec_run
    test eax,eax
    jz .no

    mov byte [m2_step],0x42
    mov esi,CC_H_AGROUP
    mov ecx,[cc_ce]
    call cc_group
    test eax,eax
    jz .no
    mov byte [m2_step],0x43
    mov eax,[m2_sfb_off]
    add eax,P_RING
    mov ecx,[cc_ce]
    mov edx,F_AINST
    call cc_ch_fill                     ; its count starts with zeros
    lea rdi,[rbx+CH_USERD]
    mov eax,[m2_sfb_off]
    add eax,P_USERD
    mov edx,0x200
    call m2_fdesc
    mov edi,CC_H_AGROUP
    mov esi,CC_H_ACH
    mov edx,M2_CL_GPFIFO
    mov ecx,CH_BYTES
    call m_alloc
    test eax,eax
    jz .no
    CC_CALL CC_COPY_OPEN                ; the firmware's seed has moved, so ours does
    mov byte [m2_step],0x44
    call m_clear
    mov dword [m_tx+M_ALLOC_HDR],1      ; NVB0B5_ALLOCATION_PARAMETERS: the engine by its type
    mov eax,[cc_ce]
    mov [m_tx+M_ALLOC_HDR+4],eax
    mov edi,CC_H_ACH
    mov esi,CC_H_COPY
    mov edx,M2_CL_DMA
    mov ecx,8
    call m_alloc
    test eax,eax
    jz .no
    mov byte [m2_step],0x45
    mov edi,CC_H_AGROUP
    call cc_sched
    test eax,eax
    jz .no
    mov byte [m2_step],0x46
    mov edi,CC_H_ACH
    mov ecx,[cc_rl_a]
    call cc_token
    test eax,eax
    jz .no
    mov [cc_tok_a],eax

    ; the page that the security engine brought in, out
    mov byte [m2_step],0x47
    mov ecx,0
    mov eax,M2_CL_DMA
    call cc_c1
    xor eax,eax
    call cc_copy_out
    call cc_copy_run
    test eax,eax
    jz .no
    call cc_copy_got
    test eax,eax
    jz .no
    mov ecx,0x9e3779b1
    call .same
    jne .wrong

    ; another in, and out again
    mov byte [m2_step],0x48
    lea rdi,[cc_page]
    xor ecx,ecx
.fill:
    imul eax,ecx,0x2545f491
    mov [rdi+rcx*4],eax
    inc ecx
    cmp ecx,1024
    jb .fill
    lea rdi,[cc_page]
    mov esi,4096
    lea rdx,[cc_tag]
    CC_CALL CC_COPY_SEAL
    test rax,rax
    js .no
    mov eax,S_IN
    call m2_hp
    mov rdi,rax
    lea rsi,[cc_page]
    mov ecx,512
    rep movsq
    mov eax,S_ITAG
    call m2_hp
    mov rdi,rax
    lea rsi,[cc_tag]
    movsq
    movsq
    mov eax,4096
    call cc_copy_in
    mov eax,4096
    call cc_copy_out
    call cc_copy_run
    test eax,eax
    jz .no
    call cc_copy_got
    test eax,eax
    jz .no
    mov ecx,0x2545f491
    call .same
    jne .wrong
    say k_cc_copy_ok
    mov eax,1
.r: pop r13
    pop r12
    pop rbx
    ret
.wrong:
    say k_cc_sec_other
.no:
    xor eax,eax
    jmp .r
.same:                                  ; ZF: cc_page is the page that ecx makes
    lea rdi,[cc_page]
    xor edx,edx
.s: mov eax,edx
    imul eax,ecx
    cmp [rdi+rdx*4],eax
    jne .d
    inc edx
    cmp edx,1024
    jb .s
    cmp eax,eax
.d: ret

; words for the pushbuffer: cc_c1(ecx = method, eax = value); cc_ca(ecx, rax = an address)
; cc_g1: the same on the compute channel; cc_h1: a method of the channel itself
cc_h1:
    xor r8d,r8d
    jmp cc_c1.w
cc_g1:
    mov r8d,1 << 13
    jmp cc_c1.w
cc_c1:
    mov r8d,4 << 13
.w: lea rdi,[cc_cpb]
    mov edx,[cc_cpn]
    lea rdi,[rdi+rdx*4]
    shr ecx,2
    or ecx,(1 << 29) | (1 << 16)
    or ecx,r8d
    mov [rdi],ecx
    mov [rdi+4],eax
    add dword [cc_cpn],2
    ret
cc_ca:
    push rax
    push rcx
    shr rax,32
    call cc_c1
    pop rcx
    pop rax
    add ecx,4
    jmp cc_c1

; cc_copy_out(eax = which byte from P_PAGE on): a page of the card's to S_OUT, encrypted
; cc_copy_in(eax): S_IN, with the tag at S_ITAG, to the card's page
%define CE_MODE 0x500                   ; clcab5.h, as stream.go has them
%define CE_ITAG 0x514
%define CE_OTAG 0x530                   ; and the IV's place behind it
%define CE_FROM 0x400
%define CE_TO 0x408
%define CE_BYTES 0x418
%define CE_LAUNCH 0x300
%define CE_SECURE 0x4100186             ; across, with the keys
%define CE_SHARED 0x4200186             ; both sides shared
cc_copy_out:
    push rbx
    mov ebx,eax
    xor eax,eax
    mov ecx,CE_MODE
    call cc_c1
    mov eax,S_OTAG
    call m2_va
    mov ecx,CE_OTAG
    call cc_ca
    mov eax,S_OTAG+0x20
    call m2_va
    mov ecx,CE_OTAG+8
    call cc_ca
    mov eax,[m2_sfb_off]
    lea eax,[rax+rbx+P_PAGE]
    call m2_va
    mov ecx,CE_FROM
    call cc_ca
    mov eax,S_OUT
    call m2_va
    jmp cc_copy_in.to
cc_copy_in:
    push rbx
    mov ebx,eax
    mov eax,1
    mov ecx,CE_MODE
    call cc_c1
    mov eax,S_ITAG
    call m2_va
    mov ecx,CE_ITAG
    call cc_ca
    mov eax,S_IN
    call m2_va
    mov ecx,CE_FROM
    call cc_ca
    mov eax,[m2_sfb_off]
    lea eax,[rax+rbx+P_PAGE]
    call m2_va
.to:
    mov ecx,CE_TO
    call cc_ca
    mov eax,4096
    mov ecx,CE_BYTES
    call cc_c1
    mov eax,CE_SECURE
    mov ecx,CE_LAUNCH
    call cc_c1
    pop rbx
    ret

; cc_queue(edi = 0 the copy channel, 1 the compute channel) -> eax = 1 with cc_cpb, its entry and the
; queue's new end given to the security engine, for the next cc_sec_run. The doorbell comes after that
cc_queue:
    call w_long
    push rbx
    push r12
    push r13
    push r14
    mov r14d,edi
    imul r13d,edi,P_NEXT
    add r13d,[m2_sfb_off]               ; the channel's part
    lea rax,[cc_tails]
    mov r12d,[rax+r14*4]
    and r12d,15
    shl r12d,10
    lea r12d,[r12+r13+P_PB]
    mov eax,r12d
    lea rsi,[cc_cpb]
    mov edx,[cc_cpn]
    lea edx,[rdx*4+15]
    and edx,~15
    call cc_sec_in
    test eax,eax
    jz cc_enter.r
    mov eax,r12d
    call m2_va
    mov edx,[cc_cpn]
    shl rdx,42
    or rax,rdx
    mov dword [cc_cpn],0
    jmp cc_enter.in
; cc_enter(edi = 0 or 1, as above, rax = an entry): only the queue's part, for a pushbuffer that is there.
; With cc_hold 1 without the queue's new end: the card sees nothing of it, whoever rings, until that is written
cc_enter:
    call w_long
    push rbx
    push r12
    push r13
    push r14
    mov r14d,edi
    imul r13d,edi,P_NEXT
    add r13d,[m2_sfb_off]
.in:
    lea rcx,[cc_tails]
    mov ebx,[rcx+r14*4]
    mov qword [cc_two+8],0              ; 16 bytes at a time: two entries
    mov [cc_two],rax
    lea rcx,[cc_lasts]
    test ebx,1
    jz .even
    mov rdx,[rcx+r14*8]
    mov [cc_two],rdx
    mov [cc_two+8],rax
.even:
    mov [rcx+r14*8],rax
    mov ecx,ebx
    and ecx,~1
    lea eax,[r13+rcx*8+P_RING]
    lea rsi,[cc_two]
    mov edx,16
    call cc_sec_in
    test eax,eax
    jz .r
    inc ebx
    and ebx,M2_RING-1
    lea rax,[cc_tails]
    mov [rax+r14*4],ebx
    cmp byte [cc_hold],0
    jne .held
    mov qword [cc_two],0                ; the 16 bytes around GET and PUT
    mov [cc_two+8],ebx
    mov [cc_two+12],ebx
    lea eax,[r13+P_USERD+0x80]
    lea rsi,[cc_two]
    mov edx,16
    call cc_sec_in
.r: pop r14
    pop r13
    pop r12
    pop rbx
    ret
.held:
    mov eax,1
    jmp .r

; cc_copy_run() -> eax = 1 when the copy channel has done cc_cpb. The pushbuffer, its entry and the
; queue's new end go in by the security engine first; only then the doorbell, as the card reads ahead
cc_copy_run:
    inc dword [cc_cn]                   ; at the end it copies our number to where we look
    mov eax,S_NOTE
    call m2_hp
    mov ecx,[cc_cn]
    mov [rax],ecx
    mov eax,S_NOTE
    call m2_va
    mov ecx,CE_FROM
    call cc_ca
    mov eax,S_DONE
    call m2_va
    mov ecx,CE_TO
    call cc_ca
    mov eax,4
    mov ecx,CE_BYTES
    call cc_c1
    mov eax,CE_SHARED
    mov ecx,CE_LAUNCH
    call cc_c1
    xor edi,edi
    call cc_queue
    test eax,eax
    jz .r
    call cc_sec_run
    test eax,eax
    jz .r
    mov edi,M2_DOORBELL
    mov esi,[cc_tok_a]
    call gpu_wr32
    test eax,eax
    jz .r
    mov byte [cc_ahead],0               ; (that entry had the place of the one ahead)
    mov eax,S_DONE
    mov edx,[cc_cn]
    call cc_spin
    test eax,eax
    jnz .r
    say k_cc_copy_no
    mov edi,[cc_tok_a]
    lea rsi,[cc_tell_a]
    call cc_tell
    xor eax,eax
.r: ret
%if USERD_GPGET != 0x88 || USERD_GPPUT != 0x8c
%error GET and PUT are not where cc_copy_run puts them
%endif

; cc_copy_got() -> eax = 1 with S_OUT decrypted in cc_page. Copied out of shared memory first
cc_copy_got:
    mov eax,S_OUT
    call m2_hp
    mov rsi,rax
    lea rdi,[cc_page]
    mov ecx,512
    rep movsq
    mov eax,S_OTAG
    call m2_hp
    mov rsi,rax
    lea rdi,[cc_tag]
    movsq
    movsq
    lea rdi,[cc_page]
    mov esi,4096
    lea rdx,[cc_tag]
    CC_CALL CC_COPY_UNSEAL
    test rax,rax
    js .no
    mov eax,1
    ret
.no:
    say k_cc_copy_bad
    xor eax,eax
    ret

; cc_sem(eax = a place from m2_sfb_off on, edx = value, ecx = CC_SEM_...): for either channel's pushbuffer
cc_sem:
    push rbx
    push r12
    mov ebx,edx
    mov r12d,ecx
    add eax,[m2_sfb_off]
    call m2_va
    push rax
    mov ecx,NVC56F_SEM_ADDR_LO
    call cc_h1
    pop rax
    shr rax,32
    mov ecx,NVC56F_SEM_ADDR_LO+4
    call cc_h1
    mov eax,ebx
    mov ecx,NVC56F_SEM_ADDR_LO+8
    call cc_h1
    xor eax,eax
    mov ecx,NVC56F_SEM_ADDR_LO+12
    call cc_h1
    mov eax,r12d
    mov ecx,NVC56F_SEM_ADDR_LO+16
    call cc_h1
    pop r12
    pop rbx
    ret

; cc_page_in(eax = a page from m2_sfb_off on) -> eax = 1 with cc_page given to the security engine
cc_page_in:
    add eax,[m2_sfb_off]
    lea rsi,[cc_page]
    mov edx,4096
    jmp cc_sec_in
cc_page_fill:                           ; eax in every word of cc_page
    lea rdi,[cc_page]
    mov ecx,1024
    rep stosd
    ret

; cc_go() -> eax = 1: what cc_queue has put into the compute channel's queue runs
cc_go:
    call cc_sec_run
    test eax,eax
    jz .r
    mov edi,M2_DOORBELL
    mov esi,[m2_tok_c]
    call gpu_wr32
.r: ret

; cc_answer(eax = a semaphore's place, edx = value, r12d = a page's place) -> eax = 1 with that page of
; the card's in cc_page, copied out once the semaphore has the value
cc_answer:
    mov ecx,CC_SEM_WAIT
    call cc_sem
    mov eax,r12d
    call cc_copy_out
    call cc_copy_run
    test eax,eax
    jz .r
    jmp cc_copy_got
.r: ret

; cc_compute() -> eax = 1 with the compute channel open and 256 of 256 right answers from a launch
cc_compute:
    push rbx
    push r12
    push r13
    mov byte [m2_step],0x50             ; an empty queue, no semaphore
    xor eax,eax
    call cc_page_fill
    mov eax,P_RING+P_NEXT
    call cc_page_in
    test eax,eax
    jz .no
    mov eax,P_USERD+P_NEXT
    call cc_page_in
    test eax,eax
    jz .no
    mov eax,P_SEM
    call cc_page_in
    test eax,eax
    jz .no
    call cc_sec_run
    test eax,eax
    jz .no
    mov byte [m2_step],0x51
    mov eax,[m2_sfb_off]
    add eax,P_RING+P_NEXT
    mov ecx,M2_ENG_GR
    mov edx,F_CINST
    call cc_ch_fill
    mov dword [rbx+CH_FLAGS],0          ; no keys: it can't touch shared memory
    mov dword [rbx+CH_CTXSHARE],M2_H_CTXS
    lea rdi,[rbx+CH_USERD]
    mov eax,[m2_sfb_off]
    add eax,P_USERD+P_NEXT
    mov edx,0x200
    call m2_fdesc
    mov edi,M2_H_TSG
    mov esi,M2_H_CCH
    mov edx,M2_CL_GPFIFO
    mov ecx,CH_BYTES
    call m_alloc
    test eax,eax
    jz .no
    mov byte [m2_step],0x52
    call m_clear
    mov edi,M2_H_CCH
    mov esi,M2_H_CMP
    mov edx,M2_CL_COMPUTE
    xor ecx,ecx
    call m_alloc
    test eax,eax
    jz .no
    mov byte [m2_step],0x53             ; its context, as upstream's steps 15 and 16
    mov esi,M2_H_CCH
    lea rdi,[m2_user_rows]
    mov ecx,3
    mov edx,1
    call m2_promote
    test eax,eax
    jz .no
    mov byte [m2_step],0x54
    mov esi,M2_H_CCH
    lea rdi,[m2_user_rows]
    mov ecx,11
    mov edx,2
    call m2_promote
    test eax,eax
    jz .no
    mov byte [m2_step],0x55
    mov edi,M2_H_TSG
    call cc_sched
    test eax,eax
    jz .no
    mov byte [m2_step],0x56
    mov edi,M2_H_CCH
    mov ecx,[m_rl_gr]
    call cc_token
    test eax,eax
    jz .no
    mov [m2_tok_c],eax

    mov byte [m2_step],0x57             ; the engine's object and windows, and that it runs
    mov eax,M2_CL_COMPUTE
    mov ecx,NVC7C0_SET_OBJECT
    call cc_g1
    mov eax,GPU_LOCAL_MEM_WINDOW >> 32
    mov ecx,NVC7C0_SET_SHADER_LOCAL_MEM_WIN_A
    call cc_g1
    mov eax,GPU_LOCAL_MEM_WINDOW & 0xffffffff
    mov ecx,NVC7C0_SET_SHADER_LOCAL_MEM_WIN_A+4
    call cc_g1
    mov eax,GPU_SHARED_MEM_WINDOW >> 32
    mov ecx,NVC7C0_SET_SHADER_SHARED_MEM_WIN_A
    call cc_g1
    mov eax,GPU_SHARED_MEM_WINDOW & 0xffffffff
    mov ecx,NVC7C0_SET_SHADER_SHARED_MEM_WIN_A+4
    call cc_g1
    mov eax,P_SEM
    mov edx,1
    mov ecx,CC_SEM_RELEASE
    call cc_sem
    mov edi,1
    call cc_queue
    test eax,eax
    jz .no
    call cc_go
    test eax,eax
    jz .no
    mov eax,P_SEM
    mov edx,1
    mov r12d,P_SEM
    call cc_answer
    test eax,eax
    jz .no
    cmp qword [cc_page],1
    jne .wrong

    mov byte [m2_step],0x58             ; the kernel, its descriptor, and a place for the answers
    xor eax,eax
    call cc_page_fill
    lea rdi,[cc_page]
    lea rsi,[sass_hello_kernel]
    mov ecx,M2_HELLO_BYTES
    rep movsb
    mov eax,P_CODE
    call cc_page_in
    test eax,eax
    jz .no
    mov eax,0xeeeeeeee
    call cc_page_fill
    mov eax,P_OUT
    call cc_page_in
    test eax,eax
    jz .no
    xor eax,eax
    call cc_page_fill
    call cc_descriptor
    mov eax,P_QMD
    call cc_page_in
    test eax,eax
    jz .no
    call cc_sec_run
    test eax,eax
    jz .no
    mov byte [m2_step],0x59
    mov eax,NVC7C0_INV_ALL_CACHES_VAL
    mov ecx,NVC7C0_INV_SHADER_CACHES_NO_WFI
    call cc_g1
    mov eax,[m2_sfb_off]
    add eax,P_QMD+M2_QMD5
    call m2_va
    shr rax,8
    mov ecx,NVC7C0_SEND_PCAS_A
    call cc_g1
    mov eax,NVC7C0_PCAS_PREFETCH_SCHEDULE
    mov ecx,NVC7C0_SEND_SIGNALING_PCAS2_B
    call cc_g1
    mov edi,1
    call cc_queue
    test eax,eax
    jz .no
    call cc_go
    test eax,eax
    jz .no
    mov eax,P_SEM+0x20
    mov edx,1
    mov r12d,P_OUT
    call cc_answer
    test eax,eax
    jz .no
    lea rsi,[cc_page]
    xor ecx,ecx
.v: lea eax,[rcx+rcx*2+0x1000]
    cmp [rsi+rcx*4],eax
    jne .wrong
    inc ecx
    cmp ecx,256
    jb .v
    say k_cc_compute_ok
    mov eax,1
.r: pop r13
    pop r12
    pop rbx
    ret
.wrong:
    say k_cc_compute_bad
.no:
    xor eax,eax
    jmp .r

; the hello kernel's descriptor in cc_page: upstream's m2_fill_qmd, with our addresses and an
; answer in the card's own memory
cc_descriptor:
    push rbx
    lea rbx,[cc_page]
    call m2_fill_qmd
    mov dword [rbx+11*4],QMD_DW11_FLAGS
    mov dword [rbx+18*4],(256 << 16) | 0x30
    mov eax,[m2_sfb_off]
    add eax,P_QMD+M2_CBUF
    call m2_va
    mov [rbx+32*4],eax
    shr rax,32
    and eax,0x1ffff
    or eax,0x30 << 19
    mov [rbx+33*4],eax
    mov eax,[m2_sfb_off]
    add eax,P_CODE
    call m2_va
    mov [rbx+48*4],eax
    mov rdx,rax
    shr rdx,32
    and edx,0x1ffff
    mov [rbx+49*4],edx
    shr rax,8
    mov [rbx+8*4],eax
    shr rax,32
    and eax,0x1ff
    and dword [rbx+51*4],~0x1ff
    or [rbx+51*4],eax
    mov eax,[m2_sfb_off]
    add eax,P_OUT
    call m2_va
    mov [rbx+M2_CBUF+0x160],rax
    mov dword [rbx+M2_CBUF+0x168],0x1000
    mov eax,[m2_sfb_off]
    add eax,P_SEM+0x20
    call m2_va
    mov [rbx+24*4],eax
    shr rax,32
    and eax,0xff
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+25*4],eax
    mov dword [rbx+26*4],1
    mov dword [rbx+27*4],0
    mov rdi,rbx
    lea rsi,[rbx+M2_QMD5]
    call m2_qmd_to_v5
    pop rbx
    ret

k_cc_compute_ok: db 'CC compute channel: its queue in the card',39,'s memory; the hello kernel ran there, 256 of 256 answers right.',10,0
k_cc_compute_bad: db 'CC FAIL: a wrong answer from the compute channel.',10,0
k_cc_copy_ok:   db 'CC copy channel: its queue in the card',39,'s memory; a page out, another in and out, the same bytes.',10,0
k_cc_copy_none: db 'CC FAIL: no copy engine that encrypts.',10,0
k_cc_names:     db 'CC: the firmware does not name driver, VBIOS and board in its reports.',10,0
k_cc_guest:     db 'CC: the firmware does not take our version: its report will not name one.',10,0
k_cc_tell:      db 'CC: channel ',0
k_cc_tell_at:   db ', its runlist at ',0
k_cc_tell_ch:   db ', state ',0
k_cc_tell_pb:   db 10,' its queues are read at ',0
k_cc_tell_reg:  db ' ',0
k_cc_tell_is:   db ':',0
k_cc_copy_no:   db 'CC FAIL: the copy engine did not do what it was sent.',10,0
k_cc_copy_bad:  db 'CC FAIL: a page from the copy engine does not verify.',10,0
k_cc_sec_ok:    db 'CC security engine: a page into the card',39,'s memory, and the same bytes back.',10,0
k_cc_sec_no:    db 'CC FAIL: the security engine did not do what it was sent.',10,0
k_cc_sec_other: db 'CC FAIL: other bytes in the card',39,'s memory than were sent.',10,0
k_cc_mode:    db 'confidential mode register ',0
k_cc_not:     db 10,'X0: the card is not in confidential mode, or in the one for developers.',10,0
k_cc_wait:    db 'CC session with the card (SPDM)',10,0
k_cc_ok:      db 'CC session open: the card',39,'s certificate leads to NVIDIA, keys made, first messages sealed.',10,0
k_cc_late:    db 'CC FAIL: no answer from the first stage in 10 s.',10,0
k_cc_refused: db 'CC FAIL: the session was refused, error ',0
k_cc_failed:  db 'CC FAIL: the first stage left an error, or a write was refused.',10,0
k_cc_seal:    db 'CC FAIL: a message could not be sealed.',10,0
k_cc_open:    db 'CC FAIL: a message from the firmware does not verify; the session is over.',10,0
k_cc_memory:  db 'CC FAIL: the firmware did not move a page of the card',39,'s memory.',10,0

%ifdef BMB_SIM
; ---------------------------------------------------------------------------
; The card's side under QEMU: its keys and its half of the session are a Go
; program's behind COM2 (server/internal/gpucc, TestImage), which has this machine's memory too.
; Out: 0xFE, a letter, u32 bytes, u64 where they lie, u64 where the answer goes; back: u32 bytes,
; when they are there.
; ---------------------------------------------------------------------------
%define COM2 0x2F8
%ifndef BMB_FAULT
%define BMB_FAULT 0
%endif
sim_ser_out:                            ; rsi, ecx
    test ecx,ecx
    jz .r
.w: mov edx,COM2+5
    in al,dx
    test al,0x20
    jz .w
    mov edx,COM2
    mov r8d,16
.b: lodsb
    out dx,al
    dec ecx
    jz .r
    dec r8d
    jnz .b
    jmp .w
.r: ret
sim_ser_in:                             ; rdi, ecx
    test ecx,ecx
    jz .r
.w: mov edx,COM2+5
    in al,dx
    test al,1
    jz .w
    mov edx,COM2
    in al,dx
    stosb
    dec ecx
    jnz .w
.r: ret
; (al = letter, rsi, ecx = bytes, rdi = where to) -> eax = bytes of the answer
sim_go:
    push rbx
    push rdi
    mov byte [sim_ask],0xFE             ; (the firmware prints to this port too: text)
    mov [sim_ask+1],al
    mov [sim_ask+2],ecx
    mov [sim_ask+6],rsi
    mov [sim_ask+14],rdi
    cmp byte [sim_ser_on],0
    jne .on
    mov byte [sim_ser_on],1
    mov edx,COM2+2                      ; FIFOs on and empty
    mov al,7
    out dx,al
.on:
    lea rsi,[sim_ask]
    mov ecx,22
    call sim_ser_out
    lea rdi,[sim_ask]
    mov ecx,4
    call sim_ser_in
    mov eax,[sim_ask]
    pop rdi
    pop rbx
    ret

sim_h_ccmode:
%if BMB_FAULT == 101
    mov eax,3
%elif BMB_FAULT == 102
    xor eax,eax
%else
    mov eax,1
%endif
    ret

sim_h_ccmb1:
    mov eax,[sim_cc_mb1]
    ret

; the first stage is up: it wants the session's buffer in its parameters, and an empty queue
sim_cc_up:
    mov rsi,[buf_host+8*D2]
    cmp dword [rsi+56],1
    jne .bad
    cmp dword [rsi+72],CC_FRAME
    jne .bad
    cmp dword [rsi],CC_SETTINGS
    jne .bad
    mov rax,[buf_host+8*D9]
    cmp qword [rax+32],CC_HEAD          ; how long a page's head is
    jne .bad
    mov rax,[buf_dev+8*D12]
    cmp [rsi+64],rax
    jne .bad
    mov rsi,[buf_host+8*D10]
    cmp dword [rsi+0x1000+16],0
    jne .bad
    mov dword [sim_mb0],CC_MB_STARTED
    ret
.bad:
    say k_sim_cc_bad
    mov dword [sim_mb0],0x55
    ret

; a write to MAILBOX0 (esi)
sim_cc_mb0:
    cmp esi,CC_MB_KEYS
    je .keys
    mov rsi,[buf_host+8*D12]
    mov ecx,CC_FRAME
    mov rdi,rsi
    mov al,'S'
    call sim_go
    test eax,eax                        ; the card does not answer
    jz .r
    mov dword [sim_mb0],CC_MB_ANSWER
.r: ret
.keys:
    mov dword [sim_mb0],0
    mov dword [sim_ticks],0
    mov dword [sim_state],2             ; on to the lockdown's end
    ret

sim_cc_pop:                             ; as queue_pop, by the card's keys
    push rbx
    mov rbx,rdx
    lea rdx,[sim_cc_buf]
    call cc_take
    test eax,eax
    jz .r
    mov ecx,eax
    shl ecx,12
    lea rsi,[sim_cc_buf]
    lea rdi,[rbx+16]
    mov al,'R'
    call sim_go
.r: pop rbx
    ret
sim_cc_push:                            ; as queue_push
    push rbx
    push r12
    mov rbx,rdi
    mov r12,rsi
    lea rsi,[rdx+16]
    mov ecx,[rdx+24]
    lea rdi,[sim_cc_buf]
    mov al,'W'
    call sim_go
    mov ecx,eax
    shr ecx,12
    jz .r
    mov rdi,rbx
    mov rsi,r12
    lea rdx,[sim_cc_buf]
    call cc_put
.r: pop r12
    pop rbx
    ret

%define CC_OWN_BYTES 0x20000            ; of the card's memory, in the Go program: from m2_sfb_off on
; the command CC_CMD_MEMORY: one page, to or from the table window
; a frame of the session by the firmware's command
sim_cc_spdm:
    cmp byte [sim_body+M_CTL_HDR],0
    jne .bad
    cmp dword [sim_body+M_CTL_HDR+4],CC_SPDM_NAMES
    jne .frame
    or byte [sim_cc_got],16
    ret
.frame:
    cmp dword [sim_body+M_CTL_HDR+4],CC_SPDM_CTRL
    jne .bad
    test byte [sim_cc_got],16           ; (a real one would leave the names out)
    jz .bad
    mov rsi,[buf_host+8*D12]
    mov ecx,CC_FRAME
    mov rdi,rsi
    mov al,'S'
    call sim_go
    test eax,eax
    jz .bad
    mov dword [sim_body+M_CTL_HDR+CC_SPDM_STATUS],0
    ret
.bad:
    mov dword [sim_body+M_CTL_HDR+CC_SPDM_STATUS],0x1f
    ret
sim_cc_memory:
    push rbx
    lea rbx,[sim_body+M_CTL_HDR]
    cmp dword [rbx+92],1                ; a fill: with zeros, 64 KB, in the slab
    jne .copy
    cmp dword [rbx+72],2
    jne .bad
    mov rax,[rbx+48]
    sub rax,[m2_fb]
    mov ecx,[m2_sfb_off]
    add ecx,P_CTX
    cmp rax,rcx                         ; or the security engine's context
    je .fill
    cmp rax,F_PT-0x10000
    ja .bad
.fill:
    cmp qword [rbx+80],0x10000
    ja .bad
    lea rdi,[rbx]
    mov ecx,6
    xor eax,eax
    repe scasq
    jne .bad
    jmp .r
.copy:
    cmp qword [rbx+80],4096
    jne .bad
    cmp dword [rbx+92],0
    jne .bad
    cmp dword [rbx+24],2
    jne .own
    mov rdi,[rbx]                       ; out of what the security engine writes: the Go program has it
    sub rdi,[m2_fb]
    mov eax,[m2_sfb_off]
    sub rdi,rax
    cmp rdi,CC_OWN_BYTES-4096
    ja .own
    mov rax,[rbx]
    mov [sim_cc_buf],rax
    mov ecx,8
    mov al,'F'
    lea rsi,[sim_cc_buf]
    lea rdi,[sim_cc_buf]
    call sim_go
    jmp .sealed
.own:
    cmp dword [rbx+24],1
    jne .out
    mov rdi,[rbx+48]
    call .window
    jc .bad
    mov rsi,[rbx]
    cmp rsi,[buf_dev+8*D13]
    jne .bad
    mov rsi,[buf_host+8*D13]            ; (the same, where we see it)
    push rdi
    lea rdi,[sim_cc_buf]
    mov ecx,512
    rep movsq
    lea rsi,[rbx+32]
    movsq
    movsq
    mov rax,[rbx+48]                    ; and where it goes: it reads the page tables itself
    stosq
    lea rsi,[sim_cc_buf]
    mov ecx,4120
    pop rdi
    mov al,'O'
    call sim_go
    cmp eax,4096
    jne .bad
    jmp .r
.out:
    mov rdi,[rbx]
    call .window
    jc .bad
    mov rsi,rdi
    lea rdi,[sim_cc_buf]
    mov ecx,4096
    mov al,'E'
    call sim_go
.sealed:
    cmp eax,4096+16
    jne .bad
    lea rsi,[sim_cc_buf]
    mov rdi,[rbx+48]
    cmp rdi,[buf_dev+8*D13]
    jne .bad
    mov rdi,[buf_host+8*D13]            ; (the same, where we see it)
    mov ecx,512
    rep movsq
    lea rdi,[rbx+32]
    movsq
    movsq
.r: pop rbx
    ret
.bad:
    say k_sim_cc_mem
    mov dword [sim_body+12],0x1f
    pop rbx
    ret
.window:                                ; rdi = the card's address -> ours; carry: outside
    sub rdi,[m2_tbase]
    jc .w
    cmp rdi,M2_TWIN-4096
    ja .no
    lea rax,[sim_fbpt]
    add rdi,rax
    clc
.w: ret
.no:
    stc
    ret
; the command for clients' work, and the one for the masks
sim_cc_ready:
    cmp byte [sim_body+M_CTL_HDR],1
    jne sim_cc_no
    test byte [sim_cc_got],2
    jz sim_cc_no
    or byte [sim_cc_got],1
    ret
sim_cc_masks:
    cmp dword [sim_body+M_CTL_HDR],CC_ENG_SEC
    jne sim_cc_no
    or byte [sim_cc_got],2
    xor ecx,ecx
    lea rdi,[sim_body+M_CTL_HDR+4]
    mov al,'K'
    jmp sim_go
; the security engine's context; the doorbell does nothing without it
sim_cc_ctx:
    lea rsi,[sim_body+M_CTL_HDR]
    cmp dword [rsi+PR_ENGINE],CC_ENG_SEC
    jne sim_cc_no
    cmp dword [rsi+PR_CHCLIENT],M_H_CLIENT
    jne sim_cc_no
    cmp dword [rsi+PR_COUNT],0
    jne sim_cc_no
    mov rax,M2_AVA+P_CTX
    mov ecx,[m2_sfb_off]
    add rax,rcx
    cmp [rsi+24],rax
    jne sim_cc_no
    cmp qword [rsi+32],CC_CTX_BYTES
    jne sim_cc_no
    or byte [sim_cc_got],4
    ret
; new keys for the copy channel: the Go program moves on to them
sim_cc_keys:
    lea rsi,[sim_body+M_CTL_HDR]
    cmp dword [rsi],1
    jne sim_cc_no
    cmp dword [rsi+4],M_H_CLIENT
    jne sim_cc_no
    cmp dword [rsi+4+64*4],CC_H_ACH
    jne sim_cc_no
    cmp byte [rsi+4+2*64*4],1
    jne sim_cc_no
    xor ecx,ecx
    lea rdi,[sim_cc_buf]
    mov al,'N'
    call sim_go
    cmp eax,1
    jne sim_cc_no
    ret
; what a copy engine can: the third one encrypts
%define SIM_CE (M_ENG_COPY0+2)
sim_cc_cemap:
    lea rsi,[sim_body+M_CTL_HDR]
    cmp dword [rsi],4
    jne sim_cc_no
    cmp dword [rsi+3*4],5
    jne sim_cc_no
    cmp dword [rsi+CC_UNITS*4],0xf            ; not shared with the graphics engine
    jne sim_cc_no
    cmp dword [rsi+(CC_UNITS+4)*4],0x30
    jne sim_cc_no
    cmp byte [rsi+(CC_UNITS+5)*4],1
    jne sim_cc_no
    or byte [sim_cc_got],8
sim_cc_fine:
    ret
sim_cc_caps:
    test byte [sim_cc_got],8
    jz sim_cc_no
    mov eax,[sim_body+M_CTL_HDR]
    cmp eax,SIM_CE
    ja sim_cc_no
    mov dword [sim_body+M_CTL_HDR+4],1
    jne .r
    mov dword [sim_body+M_CTL_HDR+4],(CC_CE_SECURE << 8) | 1
.r: ret
sim_cc_sched:
    cmp eax,M2_CMD_SCHED
    jne sim_cc_no
    cmp byte [sim_body+M_CTL_HDR],1
    jne sim_cc_no
    ret
sim_cc_no:
    mov dword [sim_body+12],0x1f
    ret

; the security engine's channel, as sim_m2_gpfifo_ok: ZF = 1 refused. Its count and nonce are the
; Go program's to judge
sim_cc_chan:
    cmp byte [sim_cc_got],3
    jne .no
    cmp dword [sim_body+4],CC_H_SGROUP
    jne .no
    cmp dword [sim_body+M_ALLOC_HDR+CH_FLAGS],CC_SECURE
    jne .no
    cmp dword [sim_body+M_ALLOC_HDR+CH_IFLAGS],M2_UP_IFLAGS
    jne .no
    cmp dword [sim_body+M_ALLOC_HDR+CH_USERD+16],M2_ADDR_SYSMEM
    jne .no
    cmp dword [sim_body+M_ALLOC_HDR+CH_INST+16],M2_ADDR_FBMEM
    jne .no
    cmp dword [sim_body+M_ALLOC_HDR+CH_RAMFC+16],M2_ADDR_FBMEM
    jne .no
    cmp dword [sim_body+M_ALLOC_HDR+CH_MTHD+16],M2_ADDR_FBMEM
    jne .no
    lea rsi,[sim_body+M_ALLOC_HDR+CC_CH_IV]
    mov ecx,56
    lea rdi,[sim_cc_buf]
    mov al,'C'
    call sim_go
    cmp eax,1
    jne .no
    test eax,eax
    ret
.no:
    xor eax,eax
    ret

; a channel's record in upstream's bmb_sim.inc, which comes later: its SC_ offsets
%define SIM_H 0
%define SIM_CHID 4
%define SIM_GPFIFO 8
%define SIM_ENTRIES 16
%define SIM_GET 20
%define SIM_USERD 24
; the copy channel with keys: its end pointer in the card's memory, its count from zero
sim_cc_cchan:
    cmp dword [sim_body+4],CC_H_AGROUP
    jne sim_cc_chan.no
    cmp dword [sim_body+M_ALLOC_HDR+CH_FLAGS],CC_SECURE
    jne sim_cc_chan.no
    mov dl,'Q'
.mem:
    cmp dword [sim_body+M_ALLOC_HDR+CH_IFLAGS],M2_UP_IFLAGS
    jne sim_cc_chan.no
    cmp dword [sim_body+M_ALLOC_HDR+CH_USERD+16],M2_ADDR_FBMEM
    jne sim_cc_chan.no
    cmp dword [sim_body+M_ALLOC_HDR+CH_INST+16],M2_ADDR_FBMEM
    jne sim_cc_chan.no
    cmp dword [sim_body+M_ALLOC_HDR+CH_RAMFC+16],M2_ADDR_FBMEM
    jne sim_cc_chan.no
    cmp dword [sim_body+M_ALLOC_HDR+CH_MTHD+16],M2_ADDR_FBMEM
    jne sim_cc_chan.no
    lea rdi,[sim_body+M_ALLOC_HDR+CC_CH_IV]
    mov ecx,14
    xor eax,eax
    repe scasd
    jne sim_cc_chan.no
    mov rax,[sim_body+M_ALLOC_HDR+CH_USERD]
    mov [sim_cc_buf],rax                ; the card's address of the one, the channel's of the other
    mov rax,[sim_body+M_ALLOC_HDR+CH_GPFIFO]
    mov [sim_cc_buf+8],rax
    lea rsi,[sim_cc_buf]
    lea rdi,[sim_cc_buf]
    mov ecx,16
    mov al,dl
    call sim_go
    cmp eax,1
    jne sim_cc_chan.no
    test eax,eax
    ret

; the compute channel: as that one, but with no keys, and in upstream's group
sim_cc_gchan:
    cmp dword [sim_body+M_ALLOC_HDR+CH_FLAGS],0
    jne sim_cc_chan.no
    cmp dword [sim_body+M_ALLOC_HDR+CH_CTXSHARE],M2_H_CTXS
    jne sim_cc_chan.no
    mov dl,'U'
    jmp sim_cc_cchan.mem

; the compute channel's doorbell
sim_cc_gdb:
    mov r13d,M2_H_CCH
    mov r14b,'G'
    jmp sim_cc_cdb.go
; its doorbell: the Go program has the queue
sim_cc_cdb:
    mov r13d,CC_H_ACH
    mov r14b,'D'
.go:
    movzx eax,si
    mov edx,SIM_CHID
    call sim_m2_ch
    test rax,rax
    jz .bad
    cmp [rax+SIM_H],r13d
    jne .bad
    cmp r14b,'D'                        ; what lies in the staging for it
    jne .no_in
    mov eax,[w_used]
    test eax,eax
    jz .no_in
    xor ecx,ecx
    call .stage_in
    mov eax,64*W_PIECES
    mov ecx,ST_TAGS
    call .stage_in
.no_in:
    mov r12,[m2_host]
    lea rsi,[r12+CC_AREA]
    lea rdi,[sim_cc_buf]
    mov ecx,CC_AREA_BYTES
    mov al,r14b
    call sim_go
    cmp eax,CC_AREA_BYTES
    jne .r
    cmp r14b,'D'
    jne .no_out
    mov eax,[w_oused]
    test eax,eax
    jz .no_out
    mov ecx,CC_HALF
    call .stage_out
    mov eax,64*W_PIECES
    mov ecx,CC_HALF+ST_TAGS
    call .stage_out
.no_out:
    lea rsi,[sim_cc_buf]
    lea rdi,[r12+CC_AREA]
    mov ecx,CC_AREA_BYTES/8
    rep movsq
.r: ret
.bad:
    say k_sim_cc_sec
    ret
.at:                                    ; ecx = where in the staging, eax = how much
    add ecx,[cc_stage]
    mov edx,[cc_stage]
    mov [sim_cc_buf],edx
    mov [sim_cc_buf+4],ecx
    mov [sim_cc_buf+8],eax
    lea rsi,[sim_cc_buf]
    ret
.stage_in:
    push rax
    call .at
    push rcx
    lea rdi,[sim_cc_buf]
    mov ecx,12
    mov al,'A'
    call sim_go
    pop rax
    call m2_hp
    mov rsi,rax
    pop rcx
    lea rdi,[sim_cc_buf]
    mov al,'B'
    jmp sim_go
.stage_out:
    call .at
    mov eax,ecx
    call m2_hp
    mov rdi,rax
    mov ecx,12
    mov al,'b'
    jmp sim_go

; the security engine's doorbell (esi = the token): each pushbuffer goes to the Go program with all
; of the shared part, and that part comes back
sim_cc_db:
    movzx eax,si
    mov edx,SIM_CHID
    call sim_m2_ch
    test rax,rax
    jz .bad
    cmp dword [rax+SIM_H],CC_H_SCH
    jne .bad
    mov rbx,rax
    mov r12,[m2_host]
    mov rax,[rbx+SIM_USERD]
    sub rax,[m2_dev]
    cmp rax,S_USERD
    jne .bad
    test byte [sim_cc_got],4
    jz .r
.entry:
    mov eax,[rbx+SIM_GET]
    cmp eax,[r12+S_USERD+USERD_GPPUT]
    je .r
    mov rcx,[rbx+SIM_GPFIFO]
    lea rax,[rcx+rax*8]
    call sim_va2host
    test rax,rax
    jz .bad
    mov rax,[rax]
    mov rcx,rax
    shr rcx,42
    shl ecx,2
    mov rdx,(1 << 40)-1
    and rax,rdx
    mov rdx,M2_AVA+CC_AREA
    sub rax,rdx
    mov [sim_cc_buf],eax
    mov [sim_cc_buf+4],ecx
    shr rax,32
    jnz .bad
    lea rdi,[sim_cc_buf+8]
    lea rsi,[r12+CC_AREA]
    mov ecx,CC_AREA_BYTES/8
    rep movsq
    lea rsi,[sim_cc_buf]
    lea rdi,[sim_cc_buf]
    mov ecx,CC_AREA_BYTES+8
    mov al,'P'
    call sim_go
    cmp eax,CC_AREA_BYTES               ; refused: nothing runs any more
    jne .r
    lea rsi,[sim_cc_buf]
    lea rdi,[r12+CC_AREA]
    mov ecx,CC_AREA_BYTES/8
    rep movsq
    mov eax,[rbx+SIM_GET]
    inc eax
    cmp eax,[rbx+SIM_ENTRIES]
    jb .w
    xor eax,eax
.w: mov [rbx+SIM_GET],eax
    mov [r12+S_USERD+USERD_GPGET],eax
    jmp .entry
.bad:
    say k_sim_cc_sec
.r: ret
k_sim_cc_sec: db 'SIM: a doorbell, a queue or a pushbuffer that is not the security engine',39,'s.',10,0
k_sim_cc_bad: db 'SIM: start parameters without the session buffer, or messages before the session.',10,0
k_sim_cc_mem: db 'SIM: a memory command that is not one page of the window.',10,0
%endif
