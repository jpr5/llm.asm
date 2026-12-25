; ============================================================================
; runtime/ops/encoders/qmd3_forks.inc -- a graph with branches that run side by
; side (qmd3.asm; OPS_DRAFT builds, as qmd3_lanes.inc).
;
; The recorder gives each launch a lane (enc_lane, graph.asm "Lanes"): 0 the
; graph itself, 1 and 2 two branches that need nothing of each other.  Each run
; of launches with one lane is an ordinary chain; the channel starts a chain of
; lane 1 and the chain of lane 2 behind it together, any other one alone, and
; waits for what it started.  So the small launches of one branch cost no time
; of their own while the other's matrix product reads memory.
; The parts are qmd3_lanes.inc's: the QMD's dependent launch and release, the
; host class's semaphore acquire.  A persistent graph has its own pushbuffer, written
; once, and its places count from 1 in every run.  A dynamic one's segments take eight
; in turn, and their places count on, because the segment before may still run.
; ============================================================================
%define FK_PB           0x20000         ; in the control page: the graphs' pushbuffers
%define FK_PB_MAX       0x40000
%define FK_DYN_PB       0x60000         ; ... and eight for dynamic ones
%define FK_DYN_MAX      0x8000
%define FK_SEM_A        0x2100
%define FK_SEM_B        0x2140
%define FK_SEM_DYN      0x80            ; (a dynamic graph's two behind them)
%define GRA_FK_OFF      48              ; u32 the graph's pushbuffer (from FK_PB)
%define GRA_FK_N        52              ; u32 its dwords
%define GRA_FK_PAY      56              ; u32 the dword of the end's payload

section .text
; enc_end_forks(rbx = the graph) -> rax 0 | -1 (its pushbuffer has no room)
enc_end_forks:
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,56                          ; [rsp] A's first and last host slot, +16 B's, +32 the place,
                                        ; +40 a dynamic graph's FK_SEM_DYN, +44 the pushbuffer's end
    mov r12d,[rbx+GRA_SLOT0]
    mov r13d,[rbx+GRA_N]
    add r13d,r12d                       ; the end
    mov dword [rsp+32],0
    mov dword [rsp+36],0
    mov dword [rsp+40],0
    mov dword [rsp+44],FK_PB_MAX
    mov eax,[rel g_fk_next]
    cmp dword [rbx+GRA_DYN],0
    je .off
    mov rax,[rel g_fk_place]
    mov [rsp+32],rax
    mov dword [rsp+40],FK_SEM_DYN
    mov eax,[rel g_fk_dyn]
    inc dword [rel g_fk_dyn]
    and eax,7
    imul eax,eax,FK_DYN_MAX
    add eax,FK_DYN_PB - FK_PB
    lea ecx,[rax+FK_DYN_MAX]
    mov [rsp+44],ecx
.off:
    mov [rbx+GRA_FK_OFF],eax
    mov r14,[rel g_ctrl]
    lea r14,[r14+rax+FK_PB]
    mov dword [r14],NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov dword [r14+4],NVC7C0_INV_ALL_CACHES_VAL     ; (fk_submit's)
    mov dword [r14+8],NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    mov dword [r14+12],0
    mov r15d,4
    cmp word [rbx+GRA_WFI],0            ; the segment before is over first
    je .place
    mov word [rbx+GRA_WFI],0
    mov dword [r14],NVM_HDR(1, NVC7C0_WAIT_FOR_IDLE, 1)
    mov dword [r14+4],0
    mov dword [r14+8],NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov dword [r14+12],NVC7C0_INV_ALL_CACHES_VAL
    mov dword [r14+16],NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    mov dword [r14+20],0
    mov r15d,6
.place:
    mov eax,[rbx+GRA_FK_OFF]
    lea eax,[rax+r15*4+64*4]
    cmp eax,[rsp+44]
    ja .full
    inc qword [rsp+32]
    mov rdi,rsp
    call .chain                         ; -> eax its lane
    mov qword [rsp+16],0
    cmp eax,1
    jne .go
    cmp r12d,r13d
    jae .go
    lea rcx,[rel g_slot_lane]
    cmp byte [rcx+r12],2
    jne .go
    lea rdi,[rsp+16]
    call .chain
.go:
    mov rsi,rsp
    mov edx,FK_SEM_A
    add edx,[rsp+40]
    call .start
    lea rsi,[rsp+16]
    mov edx,FK_SEM_B
    add edx,[rsp+40]
    call .start
    mov edx,FK_SEM_A
    add edx,[rsp+40]
    call .wait
    cmp qword [rsp+16],0
    je .next
    mov edx,FK_SEM_B
    add edx,[rsp+40]
    call .wait
.next:
    cmp r12d,r13d
    jb .place
    ; ---- the graph's end: the channel releases the semaphore the host waits for
    mov rax,[rel g_ctrl]
    add rax,0x2000
    lea rdi,[r14+r15*4]
    mov dword [rdi],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    mov [rdi+4],eax
    shr rax,32
    mov [rdi+8],eax
    mov qword [rdi+12],0                ; (fk_submit's)
    mov dword [rdi+20],NVC56F_SEM_EXEC_REL64
    lea eax,[r15+3]
    mov [rbx+GRA_FK_PAY],eax
    add r15d,6
    mov [rbx+GRA_FK_N],r15d
    cmp dword [rbx+GRA_DYN],0
    je .own
    mov rax,[rsp+32]
    mov [rel g_fk_place],rax
    jmp .pool
.own:
    mov eax,[rbx+GRA_FK_OFF]
    lea eax,[rax+r15*4+255]
    and eax,~255
    mov [rel g_fk_next],eax
    mov eax,[rel g_cur_next]
    mov [rel g_next],eax
.pool:                                  ; ---- to the device pool, as enc_end
    mov r10d,[rbx+GRA_SLOT0]
    imul r10,r10,SLOT_BYTES
    lea rax,[rel g_host]
    add r10,rax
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
    mov dword [rbx+GRA_INVALL],1
    mov dword [rbx+GRA_ARMED],0
    mov dword [rbx+GRA_LANES],2
    xor eax,eax
    jmp .ret
.full:
    mov rax,-1
.ret:
    add rsp,56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    ret

; .chain(rdi = where its first and last host slot go): the launches from r12d on
; with one lane, linked -> eax their lane, r12d behind them
.chain:
    lea rcx,[rel g_slot_lane]
    movzx ebp,byte [rcx+r12]
    imul r10,r12,SLOT_BYTES
    lea rax,[rel g_host]
    add r10,rax
    mov [rdi],r10
.c_l:
    and dword [r10+QMD_DEP0_CTRL_OFF],~QMD_DEP0_MASK
    mov [rdi+8],r10
    inc r12d
    cmp r12d,r13d
    jae .c_r
    lea rcx,[rel g_slot_lane]
    movzx eax,byte [rcx+r12]
    cmp eax,ebp
    jne .c_r
    mov rdx,r10
    add r10,SLOT_BYTES
    call dev_of
    shr rax,8
    mov [rdx+QMD_DEP0_PTR_OFF],eax
    or dword [rdx+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
    jmp .c_l
.c_r:
    mov eax,ebp
    ret

; .start(rsi = a chain, 0: none, edx = its semaphore): its last launch releases the
; semaphore with the place's number, the pushbuffer starts its first
.start:
    cmp qword [rsi],0
    je .s_r
    mov rdi,[rsi+8]
    mov dword [rdi+11*4],QMD_DW11_SYSMEMBAR
    mov edx,edx
    add rdx,[rel g_ctrl]
    mov [rdi+24*4],edx
    shr rdx,32
    or edx,QMD_REL0_FLAGS_64B
    mov [rdi+25*4],edx
    mov rax,[rsp+8+32]
    mov [rdi+26*4],rax
    mov r10,[rsi]
    call dev_of
    shr rax,8
    lea rdi,[r14+r15*4]
    mov dword [rdi],NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    mov [rdi+4],eax
    mov dword [rdi+8],NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    mov dword [rdi+12],NVC7C0_PCAS_PREFETCH_SCHEDULE
    add r15d,4
.s_r:
    ret
; .wait(edx = a semaphore): the channel goes on when it has this place's number
.wait:
    mov edx,edx
    add rdx,[rel g_ctrl]
    lea rdi,[r14+r15*4]
    mov dword [rdi],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    mov [rdi+4],edx
    shr rdx,32
    mov [rdi+8],edx
    mov rax,[rsp+8+32]
    mov [rdi+12],rax
    mov dword [rdi+20],LN_SEM_ACQ64
    add r15d,6
    ret

; fk_submit(rdi = the graph): the host's payload; and a persistent one's semaphores to 0
; (nothing of it runs) and its caches: its pushbuffer again
fk_submit:
    push rbx
    mov rbx,rdi
    inc qword [rel g_seq]
    mov rdi,[rel g_ctrl]
    mov eax,[rbx+GRA_FK_OFF]
    lea rdi,[rdi+rax+FK_PB]
    cmp dword [rbx+GRA_DYN],0
    jne .pay
    mov rcx,[rel g_ctrl]
    mov qword [rcx+FK_SEM_A],0
    mov qword [rcx+FK_SEM_B],0
    mov eax,NVC7C0_INV_GLOBAL_DATA_VAL
    cmp dword [rbx+GRA_INVALL],0
    je .inv
    mov dword [rbx+GRA_INVALL],0
    mov eax,NVC7C0_INV_ALL_CACHES_VAL
.inv:
    mov [rdi+4],eax
.pay:
    mov eax,[rbx+GRA_FK_PAY]
    mov rcx,[rel g_seq]
    mov [rdi+rax*4],rcx
    sfence
    mov esi,[rbx+GRA_FK_N]
    call fam_submit
    pop rbx
    ret

section .bss
alignb 4
g_fk_next:      resd 1                  ; the next graph's pushbuffer
g_fk_dyn:       resd 1                  ; dynamic segments so far
alignb 8
g_fk_place:     resq 1                  ; ... and their places
g_slot_lane:    resb MAX_SLOTS          ; each slot's lane
section .text
