; ============================================================================
; gpu/amd/core.inc -- TIE's own driver for the AMD Radeon PRO V710 SR-IOV
; virtual function (Azure NVads V710 v5): gfx1101, GC 11.0.3, PSP 13.0.10,
; NBIF 4.3.0. The part every step needs: register access, the mailbox to the
; host, the VF's IP discovery table, and GC register access through the RLC.
;
; What the host does and what the VF does (docs/GPU-AMD.md): AMD's host
; driver owns the physical GPU, has loaded PSP SOS, SMU, RLC, IMU and SDMA
; firmware, and gives this VF a slice of VRAM and of GPU time. The VF asks the
; host for "full access" through a mailbox in NBIF, loads its own CP and MES
; firmware through the PSP, and releases full access. GC registers are written
; through the RLC (SCRATCH_REG0..3 and RLC_SPARE_INT_0: "RLCG"), because the
; host filters the VF's direct GC writes. The protocol is amdgpu's
; (mxgpu_nv.c, amdgpu_virt.c in Linux), read, not copied: this file is NASM.
;
; Platform contract (gpu/vfio/amd/amdvf.asm provides it): av_mmio (BAR5,
; 512 KB of registers), av_vram (BAR0, the VF's VRAM: av_vram_map bytes), av_db
; (BAR2, doorbells) mapped uncached; now_us, sleep_us, udelay; the LOG macros.
; ============================================================================

%include "regs.inc"

; mailbox: requests (VF -> host) and events (host -> VF), mxgpu_nv.h
%define IDH_REQ_GPU_INIT_ACCESS     1
%define IDH_REL_GPU_INIT_ACCESS     2
%define IDH_REQ_GPU_FINI_ACCESS     3
%define IDH_REL_GPU_FINI_ACCESS     4
%define IDH_REQ_GPU_RESET_ACCESS    5
%define IDH_REQ_GPU_INIT_DATA       6
%define IDH_READY_TO_ACCESS_GPU     1
%define IDH_FLR_NOTIFICATION        2
%define IDH_FLR_NOTIFICATION_CMPL   3
%define IDH_FAIL                    5
%define IDH_REQ_GPU_INIT_DATA_READY 7
%define GPU_CRIT_REGION_V2          2
; the mailbox control register's two bytes: TRN (ours) and RCV (the host's)
%define MBOX_TRN_BYTE   (NBIF_VF_MAILBOX_CONTROL * 4)
%define MBOX_RCV_BYTE   (NBIF_VF_MAILBOX_CONTROL * 4 + 1)

; RLCG: SCRATCH_REG1[30:28] = command, [27:24] = error, [19:0] = dword address
%define RLCG_GC_WRITE   (0 << 28)
%define RLCG_GC_READ    (1 << 28)
%define RLCG_ADDR_MASK  0xFFFFF
%define RLCG_ERR_MASK   0xF000000

; IP discovery (discovery.h)
%define DISC_BINARY_SIG 0x28211407
%define DISC_TABLE_SIG  0x53445049
%define DISC_TMR_BYTES  (64 * 1024)     ; at the top of the VF's VRAM
%define HWID_GC         11
%define HWID_MMHUB      34
%define HWID_MP0        255
%define HWID_NBIF       108
%define HWID_OSSSYS     40
%define HWID_SDMA0      42
%define HWID_HDP        41

section .text

; ---- registers ------------------------------------------------------------
; rreg(edi = dword index) -> eax
rreg:
    mov rax,[av_mmio]
    mov eax,[rax+rdi*4]
    ret
; wreg(edi = dword index, esi = value)
wreg:
    mov rax,[av_mmio]
    mov [rax+rdi*4],esi
    ret

; hdp_flush: the CPU's writes to VRAM through BAR0 pass HDP; flush them before
; the GPU reads (amdgpu's nbio remap HDP flush, as the trace of amdgpu shows:
; a write of 0, then a read to post it).
hdp_flush:
    push rax
    sfence                          ; write-combined BAR0 stores first (vfio.inc, map_bar0_wc)
    mov rax,[av_mmio]
    mov dword [rax+NBIF_VF_HDP_MEM_COHERENCY_FLUSH_CNTL*4],0
    mov eax,[rax+NBIF_RCC_CONFIG_MEMSIZE*4]
    pop rax
    ret

; ---- mailbox ----------------------------------------------------------------
; mbox_trans(edi = request, esi = data1, edx = data2, ecx = data3) -> eax 0, or -1 when
; the host did not acknowledge within 500 ms (amdgpu goes on in that case too).
mbox_trans:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    mov r15d,ecx
    mov rbx,[av_mmio]
    ; clear our valid bit until the host's acknowledge of the last message drops
    mov ecx,1000
.clr:
    mov byte [rbx+MBOX_TRN_BYTE],0
    test byte [rbx+MBOX_TRN_BYTE],2
    jz .send
    push rcx
    mov edi,1000
    call sleep_us
    pop rcx
    dec ecx
    jnz .clr
.send:
    mov [rbx+NBIF_VF_MAILBOX_MSGBUF_TRN_DW0*4],r12d
    mov [rbx+NBIF_VF_MAILBOX_MSGBUF_TRN_DW1*4],r13d
    mov [rbx+NBIF_VF_MAILBOX_MSGBUF_TRN_DW2*4],r14d
    mov [rbx+NBIF_VF_MAILBOX_MSGBUF_TRN_DW3*4],r15d
    mov byte [rbx+MBOX_TRN_BYTE],1
    mov r12d,100                ; 100 x 5 ms
.ack:
    test byte [rbx+MBOX_TRN_BYTE],2
    jnz .acked
    mov edi,5000
    call sleep_us
    dec r12d
    jnz .ack
    mov byte [rbx+MBOX_TRN_BYTE],0
    mov eax,-1
    jmp .out
.acked:
    mov byte [rbx+MBOX_TRN_BYTE],0
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%define MBOX_START_US   600000000       ; how long the start waits for the host
%define MBOX_OTHER_US   75000000        ; and any other request
%define MBOX_START_MS   2000            ; the start asks again so often: a host that is busy with the card's reset drops what it's asked, and answers the first question after that at once
%define MBOX_OTHER_MS   15000           ; and any other request (as amdgpu)
%define MBOX_CLEAR_US   100000          ; the valid bit is gone by then after an acknowledgement, or it's of a new message

; mbox_take(rbx = av_mmio) -> eax = a message of the host's that is new, logged and acknowledged; 0: there is none.  Keeps the others.
; Its word stays after the acknowledgement, only the valid bit goes: the same word is a new message once that bit was gone and is back
mbox_take:
    mov eax,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW0*4]
    test eax,eax
    jz .none
    cmp eax,[av_mb_seen]
    jne .new
    call mbox_fresh
    jz .none
.new:
    call mbox_nl
    inc dword [av_mb_msgs]
    LOG "mailbox: the host sent "
    LOGD rax
    LOG " ("
    push rax
    mov eax,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW1*4]
    LOGX rax
    pop rax
    LOG "), acknowledged"
    LOGNL
mbox_ack:                               ; (eax = its word)
    push rax
    call now_us
    mov [av_mb_acked],rax
    pop rax
    mov [av_mb_seen],eax
    mov byte [av_mb_open],1
    mov byte [rbx+MBOX_RCV_BYTE],2      ; RCV_MSG_ACK
    ret
mbox_take.none:
    xor eax,eax
    ret

; mbox_fresh(rbx = av_mmio) -> ZF 0: the valid bit is set, and not for the message that was acknowledged last.  Keeps all.
; mbox_fresh_ask, for the word that somebody waits for: also when the bit has been set for too long to be that one's
mbox_fresh_ask:
    call mbox_fresh
    jnz .r
    test byte [rbx+MBOX_RCV_BYTE],1
    jz .r
    push rax
    call now_us
    sub rax,[av_mb_acked]
    cmp rax,MBOX_CLEAR_US
    pop rax
    ja .r                               ; (ZF 0)
    cmp eax,eax
.r: ret
mbox_fresh:
    test byte [rbx+MBOX_RCV_BYTE],1
    jnz .set
    mov byte [av_mb_open],0
    cmp eax,eax
    ret
.set:
    cmp byte [av_mb_open],1             ; (0 or 1)
    ret

mbox_nl:                                ; ends the line that a request has begun.  Keeps all
    cmp byte [av_mb_line],0
    je .r
    mov byte [av_mb_line],0
    LOGNL
.r: ret

; mbox_poll(edi = event, esi = timeout ms) -> eax 0 (received and acknowledged), -1 timeout, -2 the host answered IDH_FAIL,
; -3 the host has reset the function meanwhile (what was asked before is gone).  av_mb_rcv[0..3] hold the message.  Whatever else the host
; sends is taken and named: it sends nothing more before that
mbox_poll:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov rbx,[av_mmio]
    call now_us
    mov r13,rax
    mov r14d,esi
    imul r14,r14,1000
.p:
    mov eax,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW0*4]
    cmp eax,IDH_FAIL
    je .old
    cmp eax,r12d
    jne .other
    cmp byte [av_mb_start],0            ; for the card itself an answer counts only if it came after the question: the one
    je .got                             ; before may have been for an engine that has ended
.old:
    cmp eax,[av_mb_had]
    jne .mine
    call mbox_fresh_ask
    jz .on
.mine:
    cmp eax,IDH_FAIL
    jne .got
    call mbox_ack
    mov eax,-2
    jmp .out
.other:
    call mbox_take
    cmp eax,IDH_FLR_NOTIFICATION_CMPL
    jne .on
    mov eax,-3
    jmp .out
.on:
    call mbox_say
    mov edi,1000
    call sleep_us
    call now_us
    sub rax,r13
    cmp rax,r14
    jb .p
    mov eax,-1
    jmp .out
.got:
    mov [av_mb_rcv],eax
    mov ecx,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW1*4]
    mov [av_mb_rcv+4],ecx
    mov ecx,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW2*4]
    mov [av_mb_rcv+8],ecx
    mov ecx,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW3*4]
    mov [av_mb_rcv+12],ecx
    call mbox_ack
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; mbox_say(rbx = av_mmio): while the start waits for the host: a line after a second, then one a minute
mbox_say:
    cmp byte [av_mb_start],0
    je .r
    call now_us
    cmp rax,[av_mb_next]
    jb .r
    call mbox_nl
    mov rcx,rax
    sub rcx,[av_mb_first]
    cmp rcx,30000000
    jae .still
    LOG "gpu: waiting for the card's host, which hasn't handed the card over yet; after an engine that was ended by force that can take minutes.  Up to "
    LOGD MBOX_START_US / 60000000
    LOG " minutes"
    mov rax,[av_mb_first]
    jmp .next
.still:
    push rax
    mov rax,rcx
    xor edx,edx
    mov ecx,60000000
    div rcx
    LOG "gpu: still waiting for the card's host, "
    LOGD rax
    LOG " of "
    LOGD MBOX_START_US / 60000000
    LOG " minutes (asked "
    mov eax,[av_mb_asked]
    LOGD rax
    LOG " times; its last word "
    mov eax,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW0*4]
    LOGX rax
    LOG ", control "
    mov eax,[rbx+NBIF_VF_MAILBOX_CONTROL*4]
    LOGX rax
    LOG ")"
    pop rax
.next:
    LOGNL
.n: add rax,60000000
    mov [av_mb_next],rax
.r: ret

; mbox_request(edi = request, esi = data1, edx = data2, ecx = data3) -> eax 0 / negative.
; Sends, and for the requests the host answers, waits for the answer, and asks again: for the two of the start (INIT_DATA, INIT_ACCESS)
; every 2 s and for 10 minutes in all, since a host that still has to do with an engine ended by force has taken 5; for the others every
; 15 s and for 75.  An answer to an earlier question that comes behind the one taken is a message like any other (mbox_take).
; Five IDH_FAIL end it, too.  Logs the round trip.
mbox_request:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    mov r15d,ecx
    call now_us
    mov [av_mb_t0],rax
    mov dword [av_mb_asked],0
    mov byte [av_mb_start],0
    lea rcx,[rax+MBOX_OTHER_US]
    mov [av_mb_end],rcx
    mov ebp,-1                  ; the event we wait for
    cmp r12d,IDH_REQ_GPU_INIT_DATA
    jne .e1
    mov ebp,IDH_REQ_GPU_INIT_DATA_READY
    jmp .start
.e1:
    cmp r12d,IDH_REQ_GPU_FINI_ACCESS
    je .rdy
    cmp r12d,IDH_REQ_GPU_RESET_ACCESS
    je .rdy
    cmp r12d,IDH_REQ_GPU_INIT_ACCESS
    jne .go
    mov ebp,IDH_READY_TO_ACCESS_GPU
.start:
    mov byte [av_mb_start],1
    cmp qword [av_mb_first],0           ; the two have their minutes together
    jne .both
    mov [av_mb_first],rax
.both:
    lea rcx,[rax+1000000]
    mov [av_mb_next],rcx
    mov rcx,[av_mb_first]
    add rcx,MBOX_START_US
    mov [av_mb_end],rcx
    jmp .go
.rdy:
    mov ebp,IDH_READY_TO_ACCESS_GPU
.go:
    LOG "mailbox: send {"
    LOGD r12
    LOG ","
    LOGD r13
    LOG ","
    LOGD r14
    LOG ","
    LOGD r15
    LOG "}"
    mov byte [av_mb_line],1
    mov ebx,5
.try:
    push rbx
    mov rbx,[av_mmio]
    mov eax,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW0*4]
    mov [av_mb_had],eax
    call mbox_fresh_ask                 ; one that nobody has acknowledged is taken first
    jz .clean
    call mbox_take.new
.clean:
    pop rbx
    inc dword [av_mb_asked]
    mov edi,r12d
    mov esi,r13d
    mov edx,r14d
    mov ecx,r15d
    call mbox_trans
    test eax,eax
    jz .acked
    cmp dword [av_mb_asked],1
    jne .acked
    LOG " (no ack from the host within 500 ms, going on)"
.acked:
    cmp ebp,-1
    jne .wait
    call mbox_nl
    xor eax,eax
    jmp .out
.wait:
    mov edi,ebp
    mov esi,MBOX_OTHER_MS
    cmp byte [av_mb_start],0
    je .poll
    mov esi,MBOX_START_MS
.poll:
    call mbox_poll
    test eax,eax
    jz .got
    cmp eax,-2
    jne .late
    call mbox_nl
    LOG "mailbox: the host refuses {"
    LOGD r12
    LOG "}"
    LOGNL
    dec ebx
    jz .none
    mov edi,1000000
    call sleep_us
.late:
    call now_us
    cmp rax,[av_mb_end]
    jb .try
.none:
    call mbox_nl
    cmp byte [av_mb_start],0
    je .short
    call now_us
    sub rax,[av_mb_first]
    xor edx,edx
    mov ecx,1000000
    div rcx
    LOG "gpu: the card's host hasn't handed the card over in "
    LOGD rax
    LOG " s: this engine ends without it.  If the next one gets no answer either, stop the machine and start it again"
    LOGNL
.short:
    LOG "mailbox: {"
    LOGD r12
    LOG "} -> no answer, asked "
    mov eax,[av_mb_asked]
    LOGD rax
    LOG " times"
    LOGNL
    mov eax,-1
    jmp .out
.got:
    cmp byte [av_mb_line],0
    jne .same
    LOG "mailbox: {"
    LOGD r12
    LOG "}"
.same:
    mov byte [av_mb_line],0
    call now_us
    sub rax,[av_mb_t0]
    LOG " -> {"
    LOGX qword [av_mb_rcv]
    LOG " "
    push rax
    mov eax,[av_mb_rcv+8]
    LOGX rax
    LOG " "
    mov eax,[av_mb_rcv+12]
    LOGX rax
    pop rax
    LOG "} after "
    xor edx,edx
    mov ecx,1000
    div rcx
    LOGD rax
    LOG " ms"
    LOGNL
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

; mbox_service: a message the host sent on its own (amdgpu's mailbox interrupt handler,
; xgpu_nv_mailbox_rcv_irq: QUERY_ALIVE, FLR notifications, ...) is logged and acknowledged.
; Polled from the driver's wait loops; there are no interrupts.
mbox_service:
    push rbx
    mov rbx,[av_mmio]
    call mbox_take
    pop rbx
    ret

; ---- GC registers through the RLC -------------------------------------------
; rlcg(edi = GC dword index, esi = value, edx = RLCG_GC_WRITE | RLCG_GC_READ) -> eax = SCRATCH_REG0
; afterwards (the value read, for a read). GRBM_GFX_CNTL and GRBM_GFX_INDEX are not
; registers the RLC writes for us: their values go to SCRATCH_REG2 and _3 and the RLC
; applies them to the accesses that follow (amdgpu_virt_rlcg_reg_rw).
rlcg:
    push rbx
    push r12
    push r13
    mov rbx,[av_mmio]
    cmp edi,GC_GRBM_GFX_CNTL
    jne .n1
    mov [rbx+GC_SCRATCH_REG2*4],esi
    mov [av_grbm_cntl],esi
    xor eax,eax
    jmp .out
.n1:
    cmp edi,GC_GRBM_GFX_INDEX
    jne .n2
    mov [rbx+GC_SCRATCH_REG3*4],esi
    mov [av_grbm_index],esi
    xor eax,eax
    jmp .out
.n2:
    mov r12d,edi
    mov [rbx+GC_SCRATCH_REG0*4],esi
    or edi,edx
    mov [rbx+GC_SCRATCH_REG1*4],edi
    mov dword [rbx+GC_RLC_SPARE_INT_0*4],1
    mov r13d,50000              ; x 10 us
.poll:
    mov eax,[rbx+GC_SCRATCH_REG1*4]
    test eax,RLCG_ADDR_MASK
    jz .done
    mov edi,10
    call udelay
    dec r13d
    jnz .poll
    mov eax,[rbx+GC_SCRATCH_REG1*4]
    or eax,0x80000000           ; mark a timeout
.done:
    test eax,0x8F000000
    jz .ok
    inc dword [av_rlcg_errs]
    mov [av_rlcg_last_err],eax
    cmp byte [av_rlcg_quiet],0
    jne .ok
    LOG "rlcg: error "
    LOGX rax
    LOG " on register "
    LOGX r12
    LOGNL
.ok:
    mov eax,[rbx+GC_SCRATCH_REG0*4]
.out:
    pop r13
    pop r12
    pop rbx
    ret

; gc_w(edi = GC register, esi = value) / gc_r(edi) -> eax
gc_w:
    mov edx,RLCG_GC_WRITE
    jmp rlcg
gc_r:
    xor esi,esi
    mov edx,RLCG_GC_READ
    jmp rlcg

; grbm_select(edi = me, esi = pipe, edx = queue, ecx = vmid): GRBM_GFX_CNTL (soc21_grbm_select)
grbm_select:
    and edi,3
    shl edi,2
    and esi,3
    or edi,esi
    and ecx,15
    shl ecx,4
    or edi,ecx
    and edx,7
    shl edx,8
    or edi,edx
    mov esi,edi
    mov edi,GC_GRBM_GFX_CNTL
    jmp gc_w

; ---- the card's memory ----------------------------------------------------------
; vram_size -> eax 0 / -1: av_vram_bytes, as the host's register says it; it has to be what
; BAR0 maps at the most, and room for the driver's own part and the critical region at the least
vram_size:
    mov edi,NBIF_RCC_CONFIG_MEMSIZE
    call rreg
    shl rax,20                  ; (from MB, 32 bits)
    mov [av_vram_bytes],rax
    cmp rax,VO_END + DISC_TMR_BYTES
    jb .bad
    cmp rax,[av_vram_map]
    ja .bad
    xor eax,eax
    ret
.bad:
    LOG "vf: the host says that the card has "
    LOGX rax
    LOG " bytes of memory, and its window is "
    LOGX qword [av_vram_map]
    LOGNL
    mov eax,-1
    ret

; ---- IP discovery -------------------------------------------------------------
; discovery_check: read the VF's IP discovery table at the top 64 KB of its VRAM
; (critical region v1), log every IP, and check that the bases regs.inc was
; generated from are this VF's. -> eax 0 ok, -1 no table (or not all of it in the
; 64 KB), -2 bases differ.
discovery_check:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rax,[av_vram_bytes]
    sub rax,DISC_TMR_BYTES
    add rax,[av_vram]
    mov rbx,rax                 ; the table
    mov [av_disc],rax
    cmp dword [rbx],DISC_BINARY_SIG
    jne .none
    movzx eax,word [rbx+4]
    LOG "discovery: binary v"
    LOGD rax
    movzx eax,word [rbx+6]
    LOG "."
    LOGD rax
    movzx r12d,word [rbx+12]    ; table_list[IP_DISCOVERY].offset
    cmp r12d,DISC_TMR_BYTES - 20
    ja .cut
    cmp dword [rbx+r12],DISC_TABLE_SIG
    jne .none
    movzx eax,word [rbx+r12+4]
    LOG ", IP table v"
    LOGD rax
    LOGNL
    movzx r13d,word [rbx+r12+16]  ; die 0's offset (die_info[0].die_offset)
    cmp r13d,DISC_TMR_BYTES - 4
    ja .cut
    movzx r14d,word [rbx+r13+2]   ; number of IPs
    lea r13,[rbx+r13+4]
    lea r12,[rbx+DISC_TMR_BYTES]  ; the table's end
    xor r15d,r15d               ; bad bases
.ip:
    test r14d,r14d
    jz .end
    lea rax,[r13+12]            ; (its first base with it)
    cmp rax,r12
    ja .cut
    movzx eax,word [r13]        ; hw_id
    movzx ecx,byte [r13+2]      ; instance
    movzx edx,byte [r13+3]      ; number of bases
    test ecx,ecx
    jnz .next
    LOG "  hw "
    LOGD rax
    LOG " v"
    movzx esi,byte [r13+4]
    LOGD rsi
    LOG "."
    movzx esi,byte [r13+5]
    LOGD rsi
    LOG "."
    movzx esi,byte [r13+6]
    LOGD rsi
    LOG " base0 "
    mov esi,[r13+8]
    LOGX rsi
    ; the bases regs.inc assumed
    mov edi,-1
    cmp eax,HWID_GC
    jne .c1
    mov edi,BASE_GC_0
    mov [av_ver_gc],esi
    mov esi,[r13+4]
    mov [av_ver_gc],esi
    mov esi,[r13+8]
.c1:
    cmp eax,HWID_MMHUB
    jne .c2
    mov edi,BASE_MMHUB_0
.c2:
    cmp eax,HWID_MP0
    jne .c3
    mov edi,BASE_MP0_0
    mov esi,[r13+4]
    mov [av_ver_mp0],esi
    mov esi,[r13+8]
.c3:
    cmp eax,HWID_NBIF
    jne .c4
    mov edi,BASE_NBIF_0
.c4:
    cmp edi,-1
    je .nl
    cmp edi,esi
    je .match
    LOG "  <- regs.inc has "
    LOGX rdi
    inc r15d
    jmp .nl
.match:
    LOG "  (as regs.inc)"
.nl:
    LOGNL
.next:
    movzx edx,byte [r13+3]
    lea r13,[r13+8+rdx*4]
    dec r14d
    jmp .ip
.end:
    xor eax,eax
    test r15d,r15d
    jz .out
    mov eax,-2
    jmp .out
.cut:
    LOG "discovery: the table does not end in its 64 KB"
    LOGNL
    mov eax,-1
    jmp .out
.none:
    LOG "discovery: no table at the top of VRAM (signature "
    mov eax,[rbx]
    LOGX rax
    LOG ")"
    LOGNL
    mov eax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

section .bss
alignb 8
av_mmio:        resq 1
av_vram:        resq 1
av_db:          resq 1
av_vram_bytes:  resq 1
av_vram_map:    resq 1
av_disc:        resq 1
av_mb_t0:       resq 1
av_mb_first:    resq 1                  ; when the start first asked the host, 0: not yet
av_mb_end:      resq 1                  ; until when a request waits
av_mb_next:     resq 1                  ; when the wait says its next line
av_mb_acked:    resq 1                  ; when the last message was acknowledged
av_mb_rcv:      resd 4
av_mb_seen:     resd 1
av_mb_msgs:     resd 1
av_mb_had:      resd 1                  ; the host's word before the request went out
av_mb_asked:    resd 1
av_mb_start:    resb 1                  ; 1: a request of the start
av_mb_open:     resb 1                  ; 1: the valid bit is still that of the message acknowledged last
av_mb_line:     resb 1                  ; 1: the log's line isn't ended
alignb 4
av_rlcg_errs:   resd 1
av_rlcg_last_err: resd 1
av_grbm_cntl:   resd 1
av_grbm_index:  resd 1
av_ver_gc:      resd 1
av_ver_mp0:     resd 1
av_rlcg_quiet:  resb 1
section .text
