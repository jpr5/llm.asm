; ============================================================================
; runtime/ops/encoders/qmd3_lanes.inc -- one graph of two lanes (qmd3.asm;
; OPS_DRAFT): the same launches for two tokens, side by side.
;
; The graph holds N launches of the first token, the same N of the second on
; its own buffers, and a copy per recurrent state. Two launches of one matrix
; that run together read it from memory once and from the GPU's cache once,
; and share the time a launch takes to start.
;
; The second token needs these things of the first: its keys and values, its
; indexer's keys (Qwen4 past the positions that it keeps anyway), its recurrent states, and that the first is through with a state before it goes
; on with it (the copy, for a token that has to be taken back, comes between).
; All are in the launches of a few ops (ln_dep), about one place a layer. So
; each lane is an ordinary chain cut at those places, and the channel starts
; the pieces two by two: the first token's up to and with its next such place
; (and the copies), beside the second's from the place before up to that one.
; A piece's last launch releases its lane's semaphore, and the channel waits
; for both before it starts the next two. Only documented parts: the QMD's
; dependent launch and release, the host class's semaphore acquire.
; ============================================================================
%define LN_PB           0x10000         ; in the control page: the pushbuffer (64 KiB)
%define LN_PB_MAX       (0x10000 / 4)
%define LN_SEM_A        0x2080
%define LN_SEM_B        0x20c0
%define LN_SEM_ACQ64    0x01000003      ; NVC56F_SEM_EXECUTE: ACQ_CIRC_GEQ, a 64-bit payload

global enc_end_lanes

section .text
; ln_dep(eax = an op) -> CF: the second token's launch of it needs the first's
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

; enc_end_lanes(edi = N, esi = copies) -> rax 0 | -1 (the two halves are not the same
; launches, or too many): enc_end for a graph recorded as above. The copies are in the
; order of the first lane's ops with a state (CONV_L2, DELTA, PLE_MIX), one each
enc_end_lanes:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,72
    ; [rsp] N, +4 copies, +8 next copy, +12 place (pieces begun), +16 the first lane's
    ; next launch, +20 the second's, +24 A's first and last host slots, +40 B's
    mov rbx,[rel g_cur]
    mov [rsp],edi
    mov [rsp+4],esi
    lea eax,[rdi*2+rsi]
    cmp [rbx+GRA_N],eax
    jne .bad
    cmp edi,2
    jb .bad
    cmp dword [rbx+GRA_DYN],0
    jne .bad
    mov r12d,[rbx+GRA_SLOT0]
    lea r13,[rel g_slot_op]
    add r13,r12                         ; ops of the first lane
    xor ecx,ecx
.same:
    mov al,[r13+rcx]
    lea edx,[rcx+rdi]
    cmp al,[r13+rdx]
    jne .bad
    inc ecx
    cmp ecx,edi
    jb .same
    xor eax,eax
    mov [rsp+8],eax
    mov [rsp+12],eax
    mov [rsp+16],eax
    mov [rsp+20],eax
    mov r14,[rel g_ctrl]
    add r14,LN_PB
    xor r15d,r15d                       ; dwords
    mov dword [r14],NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov dword [r14+4],NVC7C0_INV_ALL_CACHES_VAL     ; (ln_submit's)
    mov dword [r14+8],NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    mov dword [r14+12],0
    mov r15d,4
.step:
    lea eax,[r15+64]
    cmp eax,LN_PB_MAX
    ja .bad
    inc dword [rsp+12]
    ; ---- the first token's piece: to the end of its next dependent run, its copies
    mov qword [rsp+24],0
    mov ebp,[rsp+16]
.a1:                                    ; before the run
    cmp ebp,[rsp]
    jae .a_done
    movzx eax,byte [r13+rbp]
    call ln_dep
    jc .a2
    lea edi,[r12+rbp]
    lea rsi,[rsp+24]
    call .add
    inc ebp
    jmp .a1
.a2:                                    ; the run
    cmp ebp,[rsp]
    jae .a3
    movzx eax,byte [r13+rbp]
    call ln_dep
    jnc .a3
    lea edi,[r12+rbp]
    lea rsi,[rsp+24]
    call .add
    inc ebp
    jmp .a2
.a3:                                    ; a copy for each op of it that has a state
    mov ecx,[rsp+16]
    mov r8d,OP_ROPE_KV                  ; the op before
.a4:
    cmp ecx,ebp
    jae .a_done
    movzx eax,byte [r13+rcx]
    inc ecx
    cmp eax,r8d
    je .a4
    mov r8d,eax
    call ln_dep
    jnc .a4
    cmp eax,OP_ROPE_KV
    je .a4
    cmp eax,OP_QSA_INDEX
    je .a4
    mov edx,[rsp+8]
    cmp edx,[rsp+4]
    jae .bad
    inc dword [rsp+8]
    mov eax,[rsp]
    lea edi,[r12+rax*2]
    add edi,edx
    push rcx
    push r8
    lea rsi,[rsp+16+24]
    call .add
    pop r8
    pop rcx
    jmp .a4
.a_done:
    mov [rsp+16],ebp
    ; ---- the second token's: its last run and on, up to the next one
    mov qword [rsp+40],0
    mov ebp,[rsp+20]
.b1:
    cmp ebp,[rsp]
    jae .b_done
    movzx eax,byte [r13+rbp]
    call ln_dep
    jnc .b2
    cmp dword [rsp+12],1                ; (the first piece ends before the first run)
    je .b_done
    mov edi,[rsp]
    add edi,r12d
    add edi,ebp
    lea rsi,[rsp+40]
    call .add
    inc ebp
    jmp .b1
.b2:
    cmp ebp,[rsp]
    jae .b_done
    movzx eax,byte [r13+rbp]
    call ln_dep
    jc .b_done
    mov edi,[rsp]
    add edi,r12d
    add edi,ebp
    lea rsi,[rsp+40]
    call .add
    inc ebp
    jmp .b2
.b_done:
    mov [rsp+20],ebp
    ; ---- both started, then both waited for
    lea rsi,[rsp+24]
    mov edx,LN_SEM_A
    call .start
    lea rsi,[rsp+40]
    mov edx,LN_SEM_B
    call .start
    mov edx,LN_SEM_A
    cmp qword [rsp+24],0
    je .w2
    call .wait
.w2:
    mov edx,LN_SEM_B
    cmp qword [rsp+40],0
    je .w3
    call .wait
.w3:
    mov eax,[rsp]
    cmp [rsp+16],eax
    jb .step
    cmp [rsp+20],eax
    jb .step
    mov eax,[rsp+8]
    cmp eax,[rsp+4]
    jne .bad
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
    mov [rel g_ln_pay],eax
    add r15d,6
    mov [rel g_ln_n],r15d
    ; ---- to the device pool, as enc_end
    mov eax,[rel g_cur_next]
    mov [rel g_next],eax
    imul r10,r12,SLOT_BYTES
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
    mov dword [rbx+GRA_LANES],1
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    add rsp,72
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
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
; .start(rsi = a piece, edx = its lane's semaphore): its last launch releases the
; semaphore with the number of the place, the pushbuffer starts its first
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
    mov eax,[rsp+8+12]
    mov [rdi+26*4],eax
    mov dword [rdi+27*4],0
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
    mov eax,[rsp+8+12]
    mov [rdi+12],eax
    mov dword [rdi+16],0
    mov dword [rdi+20],LN_SEM_ACQ64
    add r15d,6
    ret

; ln_submit(rdi = the graph): both semaphores to 0 (nothing of it runs), the host's
; payload, the caches; the same pushbuffer again
ln_submit:
    push rbx
    mov rbx,rdi
    inc qword [rel g_seq]
    mov rdi,[rel g_ctrl]
    mov qword [rdi+LN_SEM_A],0
    mov qword [rdi+LN_SEM_B],0
    add rdi,LN_PB
    mov eax,NVC7C0_INV_GLOBAL_DATA_VAL
    cmp dword [rbx+GRA_INVALL],0
    je .inv
    mov dword [rbx+GRA_INVALL],0
    mov eax,NVC7C0_INV_ALL_CACHES_VAL
.inv:
    mov [rdi+4],eax
    mov eax,[rel g_ln_pay]
    mov rcx,[rel g_seq]
    mov [rdi+rax*4],rcx
    sfence
    mov esi,[rel g_ln_n]
    call fam_submit
    pop rbx
    ret

section .bss
alignb 4
g_ln_pay:       resd 1                  ; the dword of the end's payload
g_ln_n:         resd 1                  ; the pushbuffer's dwords
g_slot_op:      resb MAX_SLOTS          ; each slot's op
section .text
