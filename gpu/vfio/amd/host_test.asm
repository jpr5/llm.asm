; ============================================================================
; gpu/vfio/amd/host_test.asm -- the V710 driver's readers without a card, on
; memory that ends where the card's would (a page behind it that can't be
; touched), for gpu/vfio/amd_host_test.py. LOG lines go to stderr.
;   host_test f            the firmware files of TIE_FIRMWARE to the "card", whose
;                          PSP takes everything; what lies in the firmware's room
;                          after it goes to ./fw.out. Status 0, 1 (refused), 3 (not read)
;   host_test d MB TABLE   the host says MB of memory; its table (64 KB) at the top of
;                          the window. Status 0, 1 (refused), 2 (other bases), 3 (MB refused)
;   host_test a            what gpu_alloc gives of a card of 4 GB: its driver's part and the last
;                          512 MB never. Status 0, or the number of the step that went another way
;   host_test r            the ring of launches with a CP that reads it, through it more than twice
;   host_test s            ... and with one that stopped: what finds no room isn't written over what
;                          it may not have read, and no wait and no copy after it counts as done,
;                          not even when the fence comes late. Status 0, or the number of the step
;   host_test o            what an engine that was ended left in the card's memory, and the PSP still writes until it is told to stop: no
;                          fence and no pointer of it is there for the next one.  Status 0, or the number of the step
;   host_test m CASE [S]   the start asks for the card, and a host answers it as CASE says (host: below), S seconds after the first question.
;                          Built with CLOCK_FAST=60: a minute takes a second.  Status 0 (it has the card), 1 (the start ends without it);
;                          the last line says how long that took
;   host_test l MODEL      the tool's model check. Status 0, 1 (a block differs), 2 (refused)
; ============================================================================
%define LOG_FD 2
%include "gpu_amdvf.asm"

%define WINDOW          (VO_END + (64 << 20))
%define MMIO            (4 << 20)
%define GA_TOP          (0x100000000 - GA_RESERVE)
%define RING            VO_END                  ; the test's own places in the window
%define RING_BYTES      0x10000
%define RING_LAUNCHES   585                     ; that fill it: 28 dwords each
%define IB_FENCE        (RING + RING_BYTES)
%define COPY_FROM       (IB_FENCE + 0x1000)
%define COPY_TO         (COPY_FROM + 0x1000)
%define SYS_MPROTECT    10
%define SYS_CLONE       56

section .text
global _start
_start:
    mov r15,rsp
    and rsp,-16
    call shim_env
    mov edi,WINDOW + 4096
    call pages
    mov [av_vram],rax
    mov qword [av_vram_map],WINDOW
    lea rdi,[rax+WINDOW]
    call fence
    mov edi,MMIO
    call pages
    mov [av_mmio],rax
    mov rax,[r15+16]
    mov al,[rax]
    cmp al,'d'
    je .table
    cmp al,'l'
    je .load
    cmp al,'a'
    je .alloc
    cmp al,'r'
    je .ring
    cmp al,'s'
    je .ring
    cmp al,'o'
    je .old
    cmp al,'m'
    je .mail
    ; ---- f
    mov rdi,[av_vram]
    add rdi,VO_FW_END
    call fence
    call thread
    test rax,rax
    jz psp
    call fw_read_all
    mov edi,3
    test eax,eax
    jnz .exit
    call psp_load_all
    mov ebx,eax
    lea rdi,[s_out]
    mov rsi,[av_vram]
    add rsi,VO_FW
    mov edx,VO_FW_END - VO_FW
    call file_write
    mov edi,ebx
    neg edi
    jmp .exit
.table:
    mov rsi,[r15+24]
    xor eax,eax
.n: movzx ecx,byte [rsi]
    sub ecx,'0'
    jb .set
    imul rax,rax,10
    add rax,rcx
    inc rsi
    jmp .n
.set:
    mov rcx,[av_mmio]
    mov [rcx+NBIF_RCC_CONFIG_MEMSIZE*4],eax
    mov rdi,[r15+32]
    mov rsi,[av_vram]
    add rsi,WINDOW - DISC_TMR_BYTES
    mov edx,DISC_TMR_BYTES
    call file_read
    call vram_size
    mov edi,3
    test eax,eax
    jnz .exit
    call discovery_check
    mov edi,eax
    neg edi
    jmp .exit
.alloc:
    mov rax,GA_TOP + GA_RESERVE
    mov [av_vram_bytes],rax
    mov qword [g_heap],SHIM_HEAP
    lea r12,[steps]
    xor ebx,ebx
.step:
    inc ebx
    mov rdi,[r12]
    test rdi,rdi
    jz .all
    mov esi,[r12+16]                    ; flags
    call gpu_alloc
    test rax,rax
    jz .none
    sub rax,[av_vram]
.none:
    cmp rax,[r12+8]
    mov edi,ebx
    jne .exit
    add r12,24
    jmp .step
.all:
    xor edi,edi
    jmp .exit
.ring:
    mov r14d,eax                        ; 'r' or 's'
    mov qword [av_vram_bytes],WINDOW
    mov byte [av_no_retire],1
    mov edi,4096
    call pages
    mov [av_db],rax
    lea rax,[ring_kcq]
    mov [av_q],rax
    mov qword [rax+R_OFF],RING
    mov qword [rax+R_BYTES],RING_BYTES
    mov rcx,[av_vram]
    mov qword [rcx+COPY_FROM],0x5a5a
    cmp r14b,'s'
    je .full
    call thread
    test rax,rax
    jz cp
    mov ebx,3 * RING_LAUNCHES
.go:
    call .launch
    dec ebx
    jnz .go
    mov edi,1
    cmp qword [ring_kcq+R_WPTR],2 * RING_LAUNCHES * 28
    jb .exit
    call .wait
    mov edi,2
    cmp eax,1
    jne .exit
    call .copy
    mov edi,3
    cmp eax,1
    jne .exit
    jmp .all
.full:                                  ; launches until one has waited: the ring has its fence behind the ones before, no more
    mov rbx,[ring_kcq+R_WPTR]
    call now_us
    mov r12,rax
    call .launch
    call now_us
    sub rax,r12
    cmp rax,5000000
    jb .full
    add rbx,8                           ; kd_fence's
    mov edi,1
    cmp [ring_kcq+R_WPTR],rbx
    jne .exit
    call .launch
    mov edi,2
    cmp [ring_kcq+R_WPTR],rbx
    jne .exit
    call .wait
    mov edi,3
    test eax,eax
    jnz .exit
    mov rcx,[av_vram]                   ; the fence, late
    mov edx,[av_q_fence]
    mov eax,[av_kcq_seq]
    mov [rcx+rdx+VO_WB],eax
    call .copy
    mov edi,4
    test eax,eax
    jnz .exit
    mov edi,5
    cmp [ring_kcq+R_WPTR],rbx
    jne .exit
    jmp .all
.launch:
    mov edi,0x1000
    mov esi,16
    jmp gpu_submit_compute
.wait:                                  ; for a fence that an earlier launch has left at its value
    mov rdi,[av_vram]
    add rdi,IB_FENCE
    mov qword [rdi],1
    mov esi,1
    jmp gpu_wait_u64
.copy:
    mov rsi,[av_vram]
    lea rdi,[rsi+COPY_TO]
    add rsi,COPY_FROM
    mov edx,1024
    jmp gpu_dma_copy
.old:
    mov rdi,[av_vram]
    add rdi,VO_BASE
    mov ecx,(VO_RES1 - VO_BASE) / 4
    mov eax,1                           ; the first number that a new one waits for
    rep stosd
    call thread
    test rax,rax
    jz old
    call psp_ring_init
    mov edi,1
    test eax,eax
    jnz .exit
    mov edi,VO_PSP_FENCE
    call .none_left
    mov edi,2
    jnz .exit
    mov edi,VO_WB
    call .none_left
    mov edi,3
    jnz .exit
    jmp .all
.none_left:                             ; (edi = a page of the card's) -> ZF: it is all zeros
    add rdi,[av_vram]
    mov ecx,1024
    xor eax,eax
    repe scasd
    ret
.mail:
    mov rax,[r15+24]
    mov al,[rax]
    mov [m_case],al
    cmp qword [r15],3
    jbe .m
    mov rsi,[r15+32]
    xor eax,eax
.mn:
    movzx ecx,byte [rsi]
    sub ecx,'0'
    jb .ms
    imul rax,rax,10
    add rax,rcx
    inc rsi
    jmp .mn
.ms:
    imul rax,rax,1000000
    mov [m_after],rax
.m: mov rbx,[av_mmio]
    cmp byte [m_case],'s'               ; what the host told an engine that has ended: its word is still there ('s'), or nobody
    je .left                            ; has acknowledged it ('v')
    cmp byte [m_case],'v'
    jne .go2
    mov byte [rbx+MBOX_RCV_BYTE],1
.left:
    mov dword [rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW0*4],IDH_READY_TO_ACCESS_GPU
.go2:
    call now_us
    mov r12,rax
    call thread
    test rax,rax
    jz host
    mov edi,IDH_REQ_GPU_INIT_ACCESS
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call mbox_request
    mov ebx,eax
    call now_us
    sub rax,r12
    mov r12,rax
    cmp byte [m_case],'l'               ; the answer to the second question comes when the start goes on already
    jne .took
    mov r13d,5000
.more:
    mov edi,1000
    call sleep_us
    mov eax,[av_mb_msgs]
    test eax,eax
    jz .none_yet
    LOG "a second answer: taken"
    LOGNL
    jmp .took
.none_yet:
    call mbox_service
    dec r13d
    jnz .more
.took:
    mov rax,r12
    xor edx,edx
    mov ecx,1000000
    div rcx
    LOG "took "
    LOGD rax
    LOG " s"
    LOGNL
    mov edi,ebx
    neg edi
    jmp .exit
.load:
    mov qword [av_vram_bytes],WINDOW
    mov rdi,[r15+24]
    mov esi,VO_END
    call model_load
    mov edi,2
    test eax,eax
    js .exit
    mov edi,eax
.exit:
    mov eax,SYS_EXIT_GROUP
    syscall

thread:                                 ; -> rax 0 in the new thread
    pop rbx
    mov edi,0x50f00                     ; VM, FS, FILES, SIGHAND, THREAD, SYSVSEM
    lea rsi,[psp_stack+4096]
    xor edx,edx
    xor r10d,r10d
    xor r8d,r8d
    mov eax,SYS_CLONE
    syscall
    jmp rbx

cp:                                     ; the card's CP: whatever the doorbell says is there, it has run
    mov rcx,[av_vram]
    mov edx,[av_q_fence]
    mov rbx,[av_db]
    xor r8d,r8d
.l: pause
    mov eax,[ring_kcq+R_DB]
    mov rax,[rbx+rax*4]
    cmp rax,r8
    je .l
    mov r8,rax
    mov eax,[av_kcq_seq]
    mov [rcx+rdx+VO_WB],eax
    jmp .l

psp:                                    ; the card's PSP: whatever it is asked, it has done
    mov rcx,[av_vram]
.l: mov eax,[av_psp_seq]
    mov [rcx+VO_PSP_FENCE],eax
    pause
    jmp .l

old:                                    ; the card's PSP, at the last command of the engine before: that one's fence comes when it's told to stop
    mov rcx,[av_vram]
    mov rbx,[av_mmio]
.l: pause
    mov eax,[rbx+MP0_MP0_SMN_C2PMSG_101*4]
    cmp eax,GFX_CTRL_CMD_ID_DESTROY_GPCOM_RING
    jne .i
    mov dword [rcx+VO_PSP_FENCE],1
    jmp .yes
.i: cmp eax,GFX_CTRL_CMD_ID_INIT_GPCOM_RING
    jne .l
.yes:
    mov dword [rbx+MP0_MP0_SMN_C2PMSG_101*4],0x80000000
    jmp .l

host:                                   ; the V710's host.  It takes every question, and gives the card to the first one that comes m_after after the first
    mov rbx,[av_mmio]                   ; ('n': to none; 'f': it says no each time).  'o': after the first one it sends FLR_NOTIFICATION, and
    xor r12d,r12d                       ; its answer as soon as that is acknowledged.  'c': FLR_NOTIFICATION_CMPL, and what was asked before is gone.
                                        ; 'l': it answers each question, m_after behind it (r14, r15: when the first two came)
    xor r13d,r13d
    xor r14d,r14d
    xor r15d,r15d
.l: mov edi,1000
    call sleep_us
    cmp byte [rbx+MBOX_RCV_BYTE],2      ; an acknowledgement takes the valid bit away, the word stays
    jne .a
    mov byte [rbx+MBOX_RCV_BYTE],0
.a: cmp byte [m_case],'l'
    je .slow
    cmp byte [m_case],'o'
    jne .ask
    cmp r13d,1
    jne .ask
    cmp byte [rbx+MBOX_RCV_BYTE],0
    jne .ask
    inc r13d
    mov ecx,IDH_READY_TO_ACCESS_GPU
    jmp .say
.slow:
    cmp byte [rbx+MBOX_RCV_BYTE],0
    jne .ask
    test r14,r14
    jz .ask
    call now_us
    sub rax,r14
    cmp rax,[m_after]
    jb .ask
    mov r14,r15
    xor r15d,r15d
    mov ecx,IDH_READY_TO_ACCESS_GPU
    jmp .say
.ask:
    mov eax,1
    mov ecx,3
    lock cmpxchg [rbx+MBOX_TRN_BYTE],cl
    jne .l
    call now_us
    cmp byte [m_case],'l'
    jne .take
    test r14,r14
    cmovz r14,rax
    jz .l
    mov r15,rax
    jmp .l
.take:
    test r12,r12
    jnz .again
    mov r12,rax
.again:
    sub rax,r12
    mov ecx,IDH_FAIL
    cmp byte [m_case],'f'
    je .say
    cmp byte [m_case],'n'
    je .l
    mov ecx,IDH_FLR_NOTIFICATION
    cmp byte [m_case],'o'
    je .once
    mov ecx,IDH_FLR_NOTIFICATION_CMPL
    cmp byte [m_case],'c'
    jne .due
.once:
    test r13d,r13d
    jnz .due
    inc r13d
    jmp .say
.due:
    cmp byte [rbx+MBOX_RCV_BYTE],0
    jne .l
    cmp rax,[m_after]
    jb .l
    mov ecx,IDH_READY_TO_ACCESS_GPU
.say:
    mov [rbx+NBIF_VF_MAILBOX_MSGBUF_RCV_DW0*4],ecx
    mov byte [rbx+MBOX_RCV_BYTE],1
    jmp .l

pages:                                  ; (rdi = bytes) -> rax: memory, private, of zeros
    mov rsi,rdi
    xor edi,edi
    mov edx,PROT_RW
    mov r10d,MAP_PRIVATE | MAP_ANONYMOUS | 0x4000       ; NORESERVE
    mov r8,-1
    xor r9d,r9d
    mov eax,SYS_MMAP
    syscall
    ret
fence:                                  ; (rdi = a page) nobody reads or writes it
    mov esi,4096
    xor edx,edx
    mov eax,SYS_MPROTECT
    syscall
    ret

section .rodata
s_out:  db "fw.out", 0
align 8
steps:                                  ; bytes, the offset that it gives (0: none), flags; what the CPU asks for lies there, too
    dq -1, 0, 0, -4096, 0, 0, -4095, 0, 0
    dq 1 << 62, 0, 0
    dq 1, SHIM_HEAP, 0
    dq 4097, SHIM_HEAP + 0x1000, 3
    dq GA_TOP - SHIM_HEAP - 0x3000 + 1, 0, 0
    dq GA_TOP - SHIM_HEAP - 0x3000 + 1, 0, 3
    dq GA_TOP - SHIM_HEAP - 0x3000, SHIM_HEAP + 0x3000, 0
    dq 1, 0, 0, 1, 0, 1, 1, 0, 3
    dq 0
section .bss
alignb 16
psp_stack: resb 4096
m_after:   resq 1
m_case:    resb 1
