; ============================================================================
; runtime/ops/encoders/qmd3_dag.inc -- a graph with branches that run side by side,
; on Blackwell (qmd3.asm, SASS_SM120; the other cards' is qmd3_forks.inc).
;
; The recorder gives each launch a lane (graph.asm "Lanes"): 0 the graph itself, 1
; and 2 two branches that need nothing of each other.  Each run of launches with one
; lane is a chain, and a chain of lane 2 behind one of lane 1 is its neighbour.  The
; launch before the two starts both (a descriptor has two dependents), and what comes
; after them has a count of two, which the last launch of each takes one off: the card
; starts it at zero.  So the graph is still one submit with one start and one end, as
; without branches, and nobody waits in between but the card's scheduler.  All of it
; is in NVIDIA's descriptor header, clcec0qmd.h (open-gpu-doc): DEPENDENT_QMD0 and 1
; with QMD_SCHEDULE or QMD_DECREMENT_DEPENDENCE, DEPENDENCE_COUNTER and HW_ONLY_DEPENDENCE_COUNTER.
; ============================================================================
%define D5_COUNT        (QMD5_OFF + 16)         ; u16 DEPENDENCE_COUNTER (bit 128)
%define D5_HWCOUNT      (QMD5_OFF + 24)         ; u16 HW_ONLY_DEPENDENCE_COUNTER (bit 192): without it an RTX PRO 4500 stops the
                                                ; channel at the first decrement (SKEDCHECK36_DEPENDENCE_COUNTER_UNDERFLOW)
%define D5_DEP          (QMD5_OFF + 42)         ; a byte a dependent: enable, action << 1, prefetch << 4 (bits 336, 344)
%define D5_PTR          (QMD5_OFF + 48)         ; u32 a dependent: its descriptor's address >> 8 (bits 384, 416)
%define D5_SCHEDULE     (1 | 1 << 1 | 1 << 4)   ; (QMD_DEP0_LINK)
%define D5_DECREMENT    (1 | 4 << 1)

section .text
; enc_end_forks(rbx = the graph) -> rax 0 | -1 (it begins or ends with two branches)
enc_end_forks:
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,56                          ; [rsp] what is over last: one or two host slots, +16 how many
                                        ; +24 the chains of this place: first, last; +40 ... the second's
    mov r12d,[rbx+GRA_SLOT0]
    mov r13d,[rbx+GRA_N]
    add r13d,r12d                       ; the end
    cmp dword [rbx+GRA_DYN],0
    jne .own
    mov eax,[rel g_cur_next]
    mov [rel g_next],eax
.own:
    ; the last launch tells the host
    lea eax,[r13-1]
    call .slot
    mov [rbx+GRA_TAIL],rax
    mov dword [rax+11*4],QMD_DW11_SYSMEMBAR
    mov rcx,[rel g_ctrl]
    add rcx,0x2000
    mov [rax+24*4],ecx
    shr rcx,32
    or ecx,QMD_REL0_FLAGS_64B
    mov [rax+25*4],ecx
    mov qword [rax+26*4],0
    ; each slot's v05 shadow, without a dependent yet
    mov ebp,r12d
.v5:
    mov eax,ebp
    call .slot
    mov rdi,rax
    and dword [rdi+QMD_DEP0_CTRL_OFF],~QMD_DEP0_MASK
    call qmd_to_v5
    inc ebp
    cmp ebp,r13d
    jb .v5
    mov dword [rsp+16],0
.place:
    lea rdi,[rsp+24]
    call .chain                         ; -> eax its lane
    mov r14d,1
    cmp eax,1
    jne .join
    cmp r12d,r13d
    jae .join
    lea rcx,[rel g_slot_lane]
    cmp byte [rcx+r12],2
    jne .join
    lea rdi,[rsp+40]
    call .chain
    mov r14d,2
.join:                                  ; every one that is over last starts, or counts for, every one of this place
    mov ebp,[rsp+16]
    test ebp,ebp
    jnz .links
    cmp r14d,1                          ; the graph's first
    jne .bad
    mov r10,[rsp+24]
    call dev_of
    add rax,QMD5_OFF
    mov [rbx+GRA_ROOT],rax
    jmp .over
.links:
    xor r15d,r15d                       ; chain
.lc:
    mov eax,r15d
    shl eax,4
    mov r10,[rsp+24+rax]                ; its first
    cmp ebp,2
    jne .one
    mov word [r10+D5_COUNT],2
    mov word [r10+D5_HWCOUNT],2
.one:
    call dev_of
    add rax,QMD5_OFF
    shr rax,8
    xor ecx,ecx
.lt:
    mov rdx,[rsp+rcx*8]
    mov [rdx+r15*4+D5_PTR],eax
    mov byte [rdx+r15+D5_DEP],D5_SCHEDULE
    cmp ebp,2
    jne .nx
    mov byte [rdx+r15+D5_DEP],D5_DECREMENT
.nx:
    inc ecx
    cmp ecx,ebp
    jb .lt
    inc r15d
    cmp r15d,r14d
    jb .lc
.over:
    mov rax,[rsp+32]
    mov [rsp],rax
    mov rax,[rsp+48]
    mov [rsp+8],rax
    mov [rsp+16],r14d
    cmp r12d,r13d
    jb .place
    cmp r14d,1
    jne .bad
    ; to the device pool, as enc_end
    mov eax,[rbx+GRA_SLOT0]
    call .slot
    mov rsi,rax
    mov r10,rax
    call dev_of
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
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    add rsp,56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    ret
; .slot(eax) -> rax its host slot
.slot:
    imul rax,rax,SLOT_BYTES
    push rcx
    lea rcx,[rel g_host]
    add rax,rcx
    pop rcx
    ret
; .chain(rdi = where its first and last host slot go): the launches from r12d on with one lane, each started by
; the one before it -> eax their lane, r12d behind them
.chain:
    lea rcx,[rel g_slot_lane]
    movzx ebp,byte [rcx+r12]
    mov eax,r12d
    call .slot
    mov [rdi],rax
    mov r10,rax
.c_l:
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
    add rax,QMD5_OFF
    shr rax,8
    mov [rdx+D5_PTR],eax
    mov byte [rdx+D5_DEP],D5_SCHEDULE
    jmp .c_l
.c_r:
    mov eax,ebp
    ret

section .bss
g_slot_lane:    resb MAX_SLOTS          ; each slot's lane
section .text
