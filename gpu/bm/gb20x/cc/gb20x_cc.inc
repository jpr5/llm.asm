; ============================================================================
; gpu/bm/gb20x/cc/gb20x_cc.inc -- upstream's Blackwell driver on a card in
; confidential mode (docs/GPU-CC.md, "Without NVIDIA's driver"). Included into
; the build's copy of bmb.asm by scripts/gpu/bmb_gb20x.py --cc, which also leads
; its places of call here. BEING BUILT: no card has seen it, and it ends where
; the channels begin, whose memory has to move into the card.
;
;   cc_mode      before anything: is the card in that mode, and not in the one
;                for developers?
;   cc_session   once the first stage runs: the session (SPDM) through one
;                shared page pair and MAILBOX0, then the first two messages,
;                which upstream queues before the start
;   cc_push, cc_pop   the message queue, each message sealed in whole pages
;   cc_fb_page   a page of the card's memory, by the firmware's own command:
;                BAR 1 is closed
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
    mov edi,NV_GSP_MAILBOX0
    mov esi,CC_MB_REQUEST
    call gpu_wr32
    test eax,eax
    jz .no
    poll_until cc_chk_answer,10000
    test eax,eax
    jz .no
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
    mov ecx,[r14+16]                    ; the length of the sealed part, from our copy
    add ecx,CC_HEAD+4095
    jc .none
    shr ecx,12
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

; queue_pop's place: (rdi = writer, rsi = reader, rdx = wire form, rcx) -> rax = pages or 0
cc_pop:
    push rbx
    push r12
    mov r12,rdx
    lea rdx,[cc_buf]
    call cc_take
    test eax,eax
    jz .r
    mov ebx,eax
    lea rdi,[cc_buf]
    mov esi,eax
    shl esi,12
    CC_CALL CC_UNSEAL
    test rax,rax
    jle .bad                            ; the session is over; nothing more will verify
    cmp rax,65536-16
    ja .bad
    mov qword [r12],0
    mov qword [r12+8],0
    lea rdi,[r12+16]
    lea rsi,[cc_buf+CC_HEAD]
    mov ecx,eax
    rep movsb
    mov eax,ebx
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
    call .ask
    jz .no
.read:
    call m_clear
    lea rdi,[m_tx+M_CTL_HDR]
    mov [rdi],rbx
    mov qword [rdi+8],4096
    mov dword [rdi+24],2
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
    call m_ctl
    test eax,eax
    ret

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
; program's behind COM2 (server/internal/gpucc, TestImage). Out: 0xFE, a letter,
; u32 bytes, the bytes; back: u32 bytes, the bytes.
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
    push rsi
    push rcx
    cmp byte [sim_ser_on],0
    jne .on
    mov byte [sim_ser_on],1
    mov edx,COM2+2                      ; FIFOs on and empty
    mov al,7
    out dx,al
.on:
    lea rsi,[sim_ask]
    mov ecx,6
    call sim_ser_out
    pop rcx
    pop rsi
    call sim_ser_out
    lea rdi,[sim_ask]
    mov ecx,4
    call sim_ser_in
    mov ebx,[sim_ask]
    pop rdi
    mov ecx,ebx
    call sim_ser_in
    mov eax,ebx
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

; the first stage is up: it wants the session's buffer in its parameters, and an empty queue
sim_cc_up:
    mov rsi,[buf_host+8*D2]
    cmp dword [rsi+56],1
    jne .bad
    cmp dword [rsi+72],CC_FRAME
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

; the command CC_CMD_MEMORY: one page, to or from the table window
sim_cc_memory:
    push rbx
    lea rbx,[sim_body+M_CTL_HDR]
    cmp qword [rbx+80],4096
    jne .bad
    cmp dword [rbx+92],0
    jne .bad
    cmp dword [rbx+24],1
    jne .out
    mov rdi,[rbx+48]
    call .window
    jc .bad
    mov rsi,[rbx]
    cmp rsi,[buf_dev+8*D13]
    jne .bad
    push rdi
    lea rdi,[sim_cc_buf]
    mov ecx,512
    rep movsq
    lea rsi,[rbx+32]
    movsq
    movsq
    lea rsi,[sim_cc_buf]
    mov ecx,4112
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
    lea rsi,[sim_cc_buf]
    mov rdi,[rbx+48]
    cmp rdi,[buf_dev+8*D13]
    jne .bad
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
k_sim_cc_bad: db 'SIM: start parameters without the session buffer, or messages before the session.',10,0
k_sim_cc_mem: db 'SIM: a memory command that is not one page of the window.',10,0
%endif
