; ============================================================================
; runtime/ops/encoders/qmd3_side.inc -- a dynamic graph in which the calls that several
; requests make on their own state run side by side (qmd3.asm; OPS_SLOTS builds:
; runtime/ops/slots.inc).
;
; The recorder gives each launch a lane (enc_lane, graph.asm lane_go): 0 the graph itself,
; 1 .. SD_LANES a request's.  Each run of launches with one lane is an ordinary chain.  Chains whose
; lanes follow one another upwards are started together, any other one alone, and the
; channel waits for all that it started.  The parts are qmd3_forks.inc's: the QMD's dependent launch
; and release, the host class's semaphore acquire; a semaphore a lane.  The places of a
; graph count on from the one before, whose last launches may still run; a graph that runs
; again (enc_again) finds the semaphores at 0.
; Blackwell: laid out the same way, then each launch's v05 shadow made (qmd_to_v5), which is what
; the channel and the links start.
; ============================================================================
%define SD_LANES        16
%define SD_SEM          0x2400          ; in the control page: a semaphore a lane, 64 bytes apart
%define SD_PB           0xa0000         ; four pushbuffers in turn
%define SD_PB_MAX       0x10000
%define GRA_SD_RAN      60              ; u32 1: submitted since it was laid out (GRA_FK_* as a graph with branches)
%ifndef FK_PB                           ; (no qmd3_forks.inc in this build)
%define FK_PB           0x20000
%define GRA_FK_OFF      48              ; u32 the graph's pushbuffer (from FK_PB)
%define GRA_FK_N        52              ; u32 its dwords
%define GRA_FK_PAY      56              ; u32 the dword of the end's payload
%define LN_SEM_ACQ64    0x01000003      ; NVC56F_SEM_EXECUTE: ACQ_CIRC_GEQ, a 64-bit payload
%endif

section .text
; enc_end_side(rbx = the graph) -> rax 0 | -1 (its pushbuffer has no room)
enc_end_side:
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,SD_LANES * 8 + 24           ; [rsp] the chains of a place: u32 last slot, u32 lane; behind them +0 how many
    mov r12d,[rbx+GRA_SLOT0]
    mov r13d,[rbx+GRA_N]
    add r13d,r12d                       ; the end
    mov eax,[rel g_sd_n]
    inc dword [rel g_sd_n]
    and eax,3
    imul eax,eax,SD_PB_MAX
    add eax,SD_PB - FK_PB
    mov [rbx+GRA_FK_OFF],eax
    mov r14,[rel g_ctrl]
    lea r14,[r14+rax+FK_PB]
    xor r15d,r15d
    cmp word [rbx+GRA_WFI],0            ; the segment before is over first
    je .inv
    mov word [rbx+GRA_WFI],0
    mov dword [r14],NVM_HDR(1, NVC7C0_WAIT_FOR_IDLE, 1)
    mov dword [r14+4],0
    mov r15d,2
.inv:
    lea rdi,[r14+r15*4]
    mov dword [rdi],NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov dword [rdi+4],NVC7C0_INV_ALL_CACHES_VAL
    mov dword [rdi+8],NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    mov dword [rdi+12],0
    add r15d,4
.place:
    cmp r12d,r13d
    jae .end
    lea eax,[r15*4+(SD_LANES * 10 + 16) * 4]
    cmp eax,SD_PB_MAX
    ja .full
    inc qword [rel g_sd_place]
    mov dword [rsp+SD_LANES*8],0
.start:                                 ; a chain: r12d on, lane ebp
    lea rcx,[rel g_slot_lane]
    movzx ebp,byte [rcx+r12]
    cmp ebp,SD_LANES
    ja .full
    imul r10,r12,SLOT_BYTES
    lea rax,[rel g_host]
    add r10,rax
    call dev_of                         ; the pushbuffer starts its first launch
%ifdef SASS_SM120
    add rax,QMD5_OFF
%endif
    shr rax,8
    lea rdi,[r14+r15*4]
    mov dword [rdi],NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    mov [rdi+4],eax
    mov dword [rdi+8],NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    mov dword [rdi+12],NVC7C0_PCAS_PREFETCH_SCHEDULE
    add r15d,4
.link:                                  ; r10 the launch r12d
    and dword [r10+QMD_DEP0_CTRL_OFF],~QMD_DEP0_MASK
    xor eax,eax                         ; (no release of a place before, when it was a chain's last: enc_again)
    mov [r10+24*4],rax
    mov [r10+26*4],rax
    inc r12d
    cmp r12d,r13d
    jae .last
    lea rcx,[rel g_slot_lane]
    movzx eax,byte [rcx+r12]
    cmp eax,ebp
    jne .last
    mov rdx,r10
    add r10,SLOT_BYTES
    call dev_of
    shr rax,8
    mov [rdx+QMD_DEP0_PTR_OFF],eax
    or dword [rdx+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
    jmp .link
.last:                                  ; its last launch releases the lane's semaphore with the place's number
    mov dword [r10+11*4],QMD_DW11_SYSMEMBAR
    mov edx,ebp
    shl edx,6
    add rdx,SD_SEM
    add rdx,[rel g_ctrl]
    mov [r10+24*4],edx
    shr rdx,32
    or edx,QMD_REL0_FLAGS_64B
    mov [r10+25*4],edx
    mov rax,[rel g_sd_place]
    mov [r10+26*4],rax
    mov ecx,[rsp+SD_LANES*8]
    mov [rsp+rcx*8],ebp
    inc dword [rsp+SD_LANES*8]
    cmp r12d,r13d                       ; the next one beside it?
    jae .wait
    test ebp,ebp
    jz .wait
    lea rcx,[rel g_slot_lane]
    movzx eax,byte [rcx+r12]
    cmp eax,ebp
    ja .start
.wait:                                  ; the channel goes on when all have released
    mov ecx,[rsp+SD_LANES*8]
.w: dec ecx
    js .place
    mov edx,[rsp+rcx*8]
    shl edx,6
    add rdx,SD_SEM
    add rdx,[rel g_ctrl]
    lea rdi,[r14+r15*4]
    mov dword [rdi],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    mov [rdi+4],edx
    shr rdx,32
    mov [rdi+8],edx
    mov rax,[rel g_sd_place]
    mov [rdi+12],rax
    mov dword [rdi+20],LN_SEM_ACQ64
    add r15d,6
    jmp .w
.end:                                   ; the channel releases the semaphore the host waits for
    mov rax,[rel g_ctrl]
    add rax,0x2000
    lea rdi,[r14+r15*4]
    mov dword [rdi],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    mov [rdi+4],eax
    shr rax,32
    mov [rdi+8],eax
    mov qword [rdi+12],0                ; (side_submit's)
    mov dword [rdi+20],NVC56F_SEM_EXEC_REL64
    lea eax,[r15+3]
    mov [rbx+GRA_FK_PAY],eax
    add r15d,6
    mov [rbx+GRA_FK_N],r15d
    mov r10d,[rbx+GRA_SLOT0]            ; to the device pool, as enc_end
    imul r10,r10,SLOT_BYTES
    lea rax,[rel g_host]
    add r10,rax
%ifdef SASS_SM120
    mov rdi,r10
    mov ebp,[rbx+GRA_N]
    push r10
.v5:
    call qmd_to_v5
    add rdi,SLOT_BYTES
    dec ebp
    jnz .v5
    pop r10
%endif
    mov rsi,r10
    call dev_of
    mov [rbx+GRA_ROOT],rax
    mov rdi,rax
    mov edx,[rbx+GRA_N]
    shl rdx,SLOT_SHIFT
    push rdi
    push rdx
    call stream
    pop rsi
    pop rdi
    call fam_send
    mov dword [rbx+GRA_ARMED],0
    mov dword [rbx+GRA_LANES],3
    mov dword [rbx+GRA_SD_RAN],0
    xor eax,eax
    jmp .ret
.full:
    mov rax,-1
.ret:
    add rsp,SD_LANES * 8 + 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    ret

; side_submit(rdi = the graph): the host's payload; the semaphores to 0 when it runs again (nothing runs then)
side_submit:
    push rbx
    mov rbx,rdi
    inc qword [rel g_seq]
    cmp dword [rbx+GRA_SD_RAN],0
    je .pay
    mov rdi,[rel g_ctrl]
    add rdi,SD_SEM
    xor eax,eax
    mov ecx,(SD_LANES + 1) * 8
    rep stosq
.pay:
    mov dword [rbx+GRA_SD_RAN],1
    mov rdi,[rel g_ctrl]
    mov eax,[rbx+GRA_FK_OFF]
    lea rdi,[rdi+rax+FK_PB]
    mov eax,[rbx+GRA_FK_PAY]
    mov rcx,[rel g_seq]
    mov [rdi+rax*4],rcx
    sfence
    mov esi,[rbx+GRA_FK_N]
    call fam_submit
    pop rbx
    ret

section .bss
alignb 8
g_sd_place:     resq 1                  ; places so far
g_sd_n:         resd 1                  ; graphs so far
section .text
