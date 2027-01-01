; ============================================================================
; runtime/ops/encoders/qmd3_lanes.inc -- one graph of several lanes (qmd3.asm;
; OPS_MTP): the same launches for two to DR_LANES tokens, side by side.
;
; The graph holds N launches of the first token, the same N of each other one on
; its own buffers, and behind every token but the last a copy per recurrent
; state. Launches of one matrix
; that run together read it from memory once and from the GPU's cache once,
; and share the time a launch takes to start.
;
; A token needs these things of the one before: its keys and values, its
; indexer's keys (Qwen4 past the positions that it keeps anyway), its recurrent states, and that the one before is through with a state before it goes
; on with it (the copy, for tokens that have to be taken back, comes between).
; All are in the launches of a few ops (ln_dep), about one place a layer. So
; each lane is an ordinary chain cut at those places, and the channel starts
; the pieces together: the first token's up to and with its next such place
; (and the copies), beside the second's from the place before up to that one,
; the third's from the place before that, and so on.
; A piece's last launch releases its lane's semaphore, and the channel waits
; for all before it starts the next ones. Only documented parts: the QMD's
; dependent launch and release, the host class's semaphore acquire.
; Blackwell: laid out the same way, then each launch's v05 shadow made (qmd_to_v5), which is what
; the channel and the links start.
; ============================================================================
%define LN_PB           0x10000         ; in the control page: the pushbuffers (64 KiB): one for two lanes, one for more
%define LN_PB_SZ        0x8000
%define LN_PB_MAX       (LN_PB_SZ / 4)
%define LN_SEM          0x2800          ; a semaphore a lane, 64 bytes apart
%define LN_SEM_ACQ64    0x01000003      ; NVC56F_SEM_EXECUTE: ACQ_CIRC_GEQ, a 64-bit payload
%define GRA_LN_PB       48              ; u32 which of the pushbuffers

global enc_end_lanes

section .text
; ln_dep(eax = an op) -> CF: the next token's launch of it needs this one's
ln_dep:
    cmp eax,OP_ROPE_KV
    je .y
    cmp eax,OP_CONV_L2
    je .y
    cmp eax,OP_DELTA
    je .y
    cmp eax,OP_PLE_MIX
    je .y
    cmp eax,OP_QSA_INDEX
    je .y
    clc
    ret
.y: stc
    ret

; enc_end_lanes(edi = N, esi = copies behind a token, edx = lanes, 2 .. DR_LANES) -> rax 0 | -1 (the lanes are not
; the same launches, or too many): enc_end for a graph recorded as above. The copies of a lane are in the
; order of its ops with a state (CONV_L2, DELTA, PLE_MIX), one each
%define LE_N        0
%define LE_COPIES   4
%define LE_LANES    8
%define LE_PLACE    12                  ; places begun
%define LE_LANE     16                  ; the lane at hand
%define LE_AT       24                  ; by lane: its next launch
%define LE_COPY     (LE_AT + DR_LANES * 4)      ; and its next copy
%define LE_ENDS     (LE_COPY + DR_LANES * 4)    ; its piece's first and last host slots
%define LE_SIZE     (LE_ENDS + DR_LANES * 16)
enc_end_lanes:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,LE_SIZE + 8
    mov rbx,[rel g_cur]
    mov [rsp+LE_N],edi
    mov [rsp+LE_COPIES],esi
    mov [rsp+LE_LANES],edx
    call grids                          ; (qmd3.asm)
    jc .bad
    mov edx,[rsp+LE_LANES]
    lea eax,[rdx-2]
    cmp eax,DR_LANES - 2
    ja .bad
    lea eax,[rdi+rsi]
    imul eax,edx
    sub eax,esi
    cmp [rbx+GRA_N],eax
    jne .bad
    cmp edi,2
    jb .bad
    cmp dword [rbx+GRA_DYN],0
    jne .bad
    mov r12d,[rbx+GRA_SLOT0]
    lea r13,[rel g_slot_op]
    add r13,r12                         ; ops of the first lane
    lea r8d,[rdx-1]
    imul r8d,edi
    xor ecx,ecx
.same:                                  ; (each launch and the one a lane on)
    mov al,[r13+rcx]
    lea edx,[rcx+rdi]
    cmp al,[r13+rdx]
    jne .bad
    inc ecx
    cmp ecx,r8d
    jb .same
    xor eax,eax
    mov [rsp+LE_PLACE],eax
    xor ecx,ecx
.zero:
    mov [rsp+LE_AT+rcx*4],eax
    mov [rsp+LE_COPY+rcx*4],eax
    inc ecx
    cmp ecx,DR_LANES
    jb .zero
    cmp dword [rsp+LE_LANES],2
    seta al
    mov [rbx+GRA_LN_PB],eax
    imul eax,eax,LN_PB_SZ
    mov r14,[rel g_ctrl]
    lea r14,[r14+rax+LN_PB]
    xor r15d,r15d                       ; dwords
    mov dword [r14],NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov dword [r14+4],NVC7C0_INV_ALL_CACHES_VAL     ; (ln_submit's)
    mov dword [r14+8],NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    mov dword [r14+12],0
    mov r15d,4
.step:
    lea eax,[r15+DR_LANES*10+16]
    cmp eax,LN_PB_MAX
    ja .bad
    inc dword [rsp+LE_PLACE]
    mov dword [rsp+LE_LANE],0
.lane:
    mov ecx,[rsp+LE_LANE]
    mov eax,ecx
    shl eax,4
    lea rsi,[rsp+LE_ENDS+rax]
    mov qword [rsi],0
    mov ebp,[rsp+LE_AT+rcx*4]
    test ecx,ecx
    jnz .later
    call .rest                          ; the first token's piece: to the end of its next dependent run
    mov eax,ebp
    push rax
    call .run
    pop rcx
    call .copies
    jc .bad
    jmp .piece
.later:                                 ; another's: its last run and on, up to the next one; a place behind the lane
    mov eax,[rsp+LE_PLACE]              ; before it (the second's first beside the first's)
    cmp eax,ecx
    jb .none
    je .on                              ; (its first piece ends before the first run)
    mov eax,ebp
    push rax
    call .run
    pop rcx
    call .copies
    jc .bad
.on:
    call .rest
.piece:
    mov ecx,[rsp+LE_LANE]
    mov [rsp+LE_AT+rcx*4],ebp
.none:
    inc dword [rsp+LE_LANE]
    mov eax,[rsp+LE_LANE]
    cmp eax,[rsp+LE_LANES]
    jb .lane
    ; ---- all started, then all waited for
    xor ecx,ecx
.st:
    call .start
    inc ecx
    cmp ecx,[rsp+LE_LANES]
    jb .st
    xor ecx,ecx
.wt:
    call .wait
    inc ecx
    cmp ecx,[rsp+LE_LANES]
    jb .wt
    mov ecx,[rsp+LE_LANES]              ; the last lane is the last to be through
    mov eax,[rsp+LE_N]
    cmp [rsp+LE_AT+rcx*4-4],eax
    jb .step
    xor ecx,ecx
.all:                                   ; every launch and copy is in it
    cmp [rsp+LE_AT+rcx*4],eax
    jne .bad
    lea edx,[rcx+1]
    cmp edx,[rsp+LE_LANES]
    jae .end
    mov esi,[rsp+LE_COPIES]
    cmp [rsp+LE_COPY+rcx*4],esi
    jne .bad
    mov ecx,edx
    jmp .all
.end:
    ; ---- the graph's end: the channel releases the semaphore the host waits for
    mov rax,[rel g_ctrl]
    add rax,0x2000
    lea rdi,[r14+r15*4]
    mov dword [rdi],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    mov [rdi+4],eax
    shr rax,32
    mov [rdi+8],eax
    mov qword [rdi+12],0                ; (ln_submit's)
    mov dword [rdi+20],NVC56F_SEM_EXEC_REL64
    lea eax,[r15+3]
    mov ecx,[rbx+GRA_LN_PB]
    lea rdx,[rel g_ln_pay]
    mov [rdx+rcx*8],eax
    add r15d,6
    mov [rdx+rcx*8+4],r15d
    ; ---- to the device pool, as enc_end
    mov eax,[rel g_cur_next]
    mov [rel g_next],eax
    imul r10,r12,SLOT_BYTES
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
    mov dword [rbx+GRA_INVALL],1
    mov dword [rbx+GRA_LANES],1
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    add rsp,LE_SIZE + 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
; (these: rsi = the lane's piece, ebp = its next launch; they are called one deep, or two with a push)
; .rest: launches up to the next dependent run
.rest:
    cmp ebp,[rsp+8+LE_N]
    jae .r_r
    movzx eax,byte [r13+rbp]
    call ln_dep
    jc .r_r
    mov edi,[rsp+8+LE_LANE]
    imul edi,[rsp+8+LE_N]
    add edi,r12d
    add edi,ebp
    call .add
    inc ebp
    jmp .rest
.r_r:
    ret
; .run (a push before the call): the run
.run:
    cmp ebp,[rsp+16+LE_N]
    jae .r_r
    movzx eax,byte [r13+rbp]
    call ln_dep
    jnc .r_r
    mov edi,[rsp+16+LE_LANE]
    imul edi,[rsp+16+LE_N]
    add edi,r12d
    add edi,ebp
    call .add
    inc ebp
    jmp .run
; .copies(ecx = the run's first launch) -> CF: too many: a copy for each op of it that has a state; none behind the last lane
.copies:
    mov eax,[rsp+8+LE_LANE]
    inc eax
    cmp eax,[rsp+8+LE_LANES]
    jae .c_ok
    mov r8d,OP_ROPE_KV                  ; the op before
.c: cmp ecx,ebp
    jae .c_ok
    movzx eax,byte [r13+rcx]
    inc ecx
    cmp eax,r8d
    je .c
    mov r8d,eax
    call ln_dep
    jnc .c
    cmp eax,OP_ROPE_KV
    je .c
    cmp eax,OP_QSA_INDEX
    je .c
    mov r9d,[rsp+8+LE_LANE]
    mov edx,[rsp+8+LE_COPY+r9*4]
    cmp edx,[rsp+8+LE_COPIES]
    jae .c_bad
    inc dword [rsp+8+LE_COPY+r9*4]
    mov edi,[rsp+8+LE_LANES]            ; behind all the lanes: the first one's copies, the second's
    imul edi,[rsp+8+LE_N]
    imul r9d,[rsp+8+LE_COPIES]
    add edi,r9d
    add edi,r12d
    add edi,edx
    push rcx
    push r8
    call .add
    pop r8
    pop rcx
    jmp .c
.c_ok:
    clc
    ret
.c_bad:
    stc
    ret
; .add(edi = slot, rsi = a piece: its first and last host slots): at its end
.add:
    imul rdi,rdi,SLOT_BYTES
    lea rax,[rel g_host]
    add rdi,rax
    and dword [rdi+QMD_DEP0_CTRL_OFF],~QMD_DEP0_MASK
    cmp qword [rsi],0
    jne .link
    mov [rsi],rdi
    mov [rsi+8],rdi
    ret
.link:
    mov r10,rdi
    call dev_of
    shr rax,8
    mov rdx,[rsi+8]
    mov [rdx+QMD_DEP0_PTR_OFF],eax
    or dword [rdx+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
    mov [rsi+8],rdi
    ret
; .start(ecx = a lane; kept): its piece's last launch releases its
; semaphore with the number of the place, the pushbuffer starts its first
.start:
    mov eax,ecx
    shl eax,4
    lea rsi,[rsp+8+LE_ENDS+rax]
    cmp qword [rsi],0
    je .s_r
    mov rdi,[rsi+8]
    mov dword [rdi+11*4],QMD_DW11_SYSMEMBAR
    mov edx,ecx
    shl edx,6
    add rdx,[rel g_ctrl]
    add rdx,LN_SEM
    mov [rdi+24*4],edx
    shr rdx,32
    or edx,QMD_REL0_FLAGS_64B
    mov [rdi+25*4],edx
    mov eax,[rsp+8+LE_PLACE]
    mov [rdi+26*4],eax
    mov dword [rdi+27*4],0
    mov r10,[rsi]
    push rcx
    call dev_of
    pop rcx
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
.s_r:
    ret
; .wait(ecx = a lane; kept): the channel goes on when its semaphore has this place's number
.wait:
    mov eax,ecx
    shl eax,4
    cmp qword [rsp+8+LE_ENDS+rax],0
    je .s_r
    mov edx,ecx
    shl edx,6
    add rdx,[rel g_ctrl]
    add rdx,LN_SEM
    lea rdi,[r14+r15*4]
    mov dword [rdi],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    mov [rdi+4],edx
    shr rdx,32
    mov [rdi+8],edx
    mov eax,[rsp+8+LE_PLACE]
    mov [rdi+12],eax
    mov dword [rdi+16],0
    mov dword [rdi+20],LN_SEM_ACQ64
    add r15d,6
    ret

; ln_submit(rdi = the graph): the semaphores to 0 (nothing of it runs), the host's
; payload, the caches; the same pushbuffer again
ln_submit:
    push rbx
    mov rbx,rdi
    inc qword [rel g_seq]
    mov rdi,[rel g_ctrl]
%assign _j 0
%rep DR_LANES
    mov qword [rdi+LN_SEM+64*_j],0
%assign _j _j+1
%endrep
    mov ecx,[rbx+GRA_LN_PB]
    imul eax,ecx,LN_PB_SZ
    lea rdi,[rdi+rax+LN_PB]
    mov eax,NVC7C0_INV_GLOBAL_DATA_VAL
    cmp dword [rbx+GRA_INVALL],0
    je .inv
    mov dword [rbx+GRA_INVALL],0
    mov eax,NVC7C0_INV_ALL_CACHES_VAL
.inv:
    mov [rdi+4],eax
    lea rdx,[rel g_ln_pay]
    mov eax,[rdx+rcx*8]
    mov esi,[rdx+rcx*8+4]
    mov rcx,[rel g_seq]
    mov [rdi+rax*4],rcx
    sfence
    call fam_submit
    pop rbx
    ret

section .bss
alignb 4
g_ln_pay:       resd 2 * 2              ; by pushbuffer: the dword of the end's payload, its dwords
g_slot_op:      resb MAX_SLOTS          ; each slot's op
section .text
