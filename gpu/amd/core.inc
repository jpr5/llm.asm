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
; 512 KB of registers), av_vram (BAR0, the VF's VRAM), av_db (BAR2,
; doorbells) mapped uncached; now_us, sleep_us, udelay; the LOG macros.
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

; mbox_poll(edi = event, esi = timeout ms) -> eax 0 (received and acknowledged), -1 timeout,
; -2 the host answered IDH_FAIL. av_mb_rcv[0..3] hold the message.
mbox_poll:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi
    mov rbx,[av_mmio]
    call now_us
    mov r13,rax
    mov r14d,esi
    imul r14,r14,1000
.p:
    mov eax,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW0*4]
    cmp eax,r12d
    je .got
    cmp eax,IDH_FAIL
    je .fail
    mov edi,1000
    call sleep_us
    call now_us
    sub rax,r13
    cmp rax,r14
    jb .p
    mov eax,-1
    jmp .out
.fail:
    mov byte [rbx+MBOX_RCV_BYTE],2
    mov eax,-2
    jmp .out
.got:
    mov [av_mb_rcv],eax
    mov eax,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW1*4]
    mov [av_mb_rcv+4],eax
    mov eax,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW2*4]
    mov [av_mb_rcv+8],eax
    mov eax,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW3*4]
    mov [av_mb_rcv+12],eax
    mov byte [rbx+MBOX_RCV_BYTE],2      ; RCV_MSG_ACK
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; mbox_request(edi = request, esi = data1, edx = data2, ecx = data3) -> eax 0 / negative.
; Sends, and for the requests the host answers, waits for the answer (five tries, as amdgpu).
; Logs the round trip.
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
    mov ebp,-1                  ; the event we wait for
    cmp r12d,IDH_REQ_GPU_INIT_DATA
    jne .e1
    mov ebp,IDH_REQ_GPU_INIT_DATA_READY
.e1:
    cmp r12d,IDH_REQ_GPU_INIT_ACCESS
    je .rdy
    cmp r12d,IDH_REQ_GPU_FINI_ACCESS
    je .rdy
    cmp r12d,IDH_REQ_GPU_RESET_ACCESS
    jne .go
.rdy:
    mov ebp,IDH_READY_TO_ACCESS_GPU
.go:
    mov ebx,5
.try:
    call now_us
    mov [av_mb_t0],rax
    LOG "mailbox: send {"
    LOGD r12
    LOG ","
    LOGD r13
    LOG ","
    LOGD r14
    LOG ","
    LOGD r15
    LOG "}"
    mov edi,r12d
    mov esi,r13d
    mov edx,r14d
    mov ecx,r15d
    call mbox_trans
    test eax,eax
    jz .acked
    LOG " (no ack from the host within 500 ms, going on)"
.acked:
    cmp ebp,-1
    jne .wait
    LOGNL
    xor eax,eax
    jmp .out
.wait:
    mov edi,ebp
    mov esi,15000
    call mbox_poll
    test eax,eax
    jz .got
    LOG " -> no answer ("
    LOGD rax
    LOG ")"
    LOGNL
    dec ebx
    jnz .try
    mov eax,-1
    jmp .out
.got:
    call now_us
    sub rax,[av_mb_t0]
    LOG " -> {"
    LOGX qword [av_mb_rcv]
    LOG " "
    mov eax,[av_mb_rcv+8]
    LOGX rax
    LOG " "
    mov eax,[av_mb_rcv+12]
    LOGX rax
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
    mov eax,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW0*4]
    test eax,eax
    jz .out
    cmp eax,[av_mb_seen]
    je .out
    mov [av_mb_seen],eax
    inc dword [av_mb_msgs]
    LOG "mailbox: the host sent "
    LOGD rax
    LOG " ("
    mov eax,[rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW1*4]
    LOGX rax
    LOG "), acknowledged"
    LOGNL
    mov byte [rbx+MBOX_RCV_BYTE],2
.out:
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

; ---- IP discovery -------------------------------------------------------------
; discovery_check: read the VF's IP discovery table at the top 64 KB of its VRAM
; (critical region v1), log every IP, and check that the bases regs.inc was
; generated from are this VF's. -> eax 0 ok, -1 no table, -2 bases differ.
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
    cmp dword [rbx+r12],DISC_TABLE_SIG
    jne .none
    movzx eax,word [rbx+r12+4]
    LOG ", IP table v"
    LOGD rax
    LOGNL
    movzx r13d,word [rbx+r12+16]  ; die 0's offset (die_info[0].die_offset)
    movzx r14d,word [rbx+r13+2]   ; number of IPs
    lea r13,[rbx+r13+4]
    xor r15d,r15d               ; bad bases
.ip:
    test r14d,r14d
    jz .end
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
av_disc:        resq 1
av_mb_t0:       resq 1
av_mb_rcv:      resd 4
av_mb_seen:     resd 1
av_mb_msgs:     resd 1
av_rlcg_errs:   resd 1
av_rlcg_last_err: resd 1
av_grbm_cntl:   resd 1
av_grbm_index:  resd 1
av_ver_gc:      resd 1
av_ver_mp0:     resd 1
av_rlcg_quiet:  resb 1
section .text
