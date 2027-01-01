; ============================================================================
; gpu/bm/gb20x/cc/gb20x_cc_work.inc -- the engine's calls (alloc, dma, submit,
; wait, and which bytes go over) on a card in confidential mode, through the
; three channels of gb20x_cc.inc. What server/internal/gpucc/worker and card do
; for the engine under Linux (docs/GPU-CC.md, "Go and the assembly worker"),
; with one copy channel in place of two: the calls come one after the other.
;
; Memory the engine touches itself (flags & 2) is ours, encrypted, below 4 GB,
; and the card has memory of its own mapped at the same address. w_send names
; what of it the card shall see at the next submit; w_back what comes back after
; each wait. Everything else is the card's alone.
;
; What crosses is sealed or opened in cc_big, memory of ours, and copied: the
; host never sees a part that isn't sealed yet, and can't change one that is
; already checked.
; ============================================================================
%include "../../cc/state.inc"           ; CC_ALIGN, CC_TURN_MAX
%define W_PIECE 0x100000                ; one encrypted copy at most, as on Linux
%define W_SENDS 64
%define W_BACKS 8
; New keys for the copy channel (docs/GPU-CC.md, "Encryption, IVs, keys"). NVIDIA's lower mark, in
; blocks of 16 bytes and one for each message, and its upper one, which nothing passes; and half
; of the messages that a direction's count has room for
%define W_SPENT 24300000000
%ifdef BMB_SIM                          ; often, so that the test sees it: 8 MB
%define W_RENEW 0x80000
%define W_BULK 0x400000                 ; after so much of one call it looks at the marks again
%else
%define W_RENEW 23300000000
%define W_BULK 0x40000000
%endif
%define W_MESSAGES 0x80000000
%define W_UNSURE 8                      ; after so many pushbuffers the card vouches for them itself (they have 16 places)
%define W_LAUNCH_MS 30000               ; how long a launch may take
%define CE_PLAIN 0x4000186              ; both sides the card's
; The pushbuffer (cc_cpb, and its place on the card) has 256 words.  Beyond W_FULL nothing more is begun.  Behind that come at most a
; piece in (18), a copy (12), the compute channel's end (8), and w_flush's answer (22) and number (12)
%define W_FULL 180
%if W_FULL+18+12+8+22+12 > 256
%error the copy channel's pushbuffer
%endif
%if ST_TAGS+64*W_PIECES > CC_HALF || M2_AVA+M2_MAX > EH_VRAM_VA
%error the staging doesn't fit, or the arena reaches into the card's memory
%endif

; cc_tables(rdi = our private copy of the tables, with the arena in it) -> eax = 1 with all of the
; card's memory behind the slab in it too, in pages of 2 MB: at EH_VRAM_VA + its address, but for the
; last CC_POOL_BYTES, which have the addresses of the engine's own copy. The card has not seen the
; tables yet, so nothing has to be flushed
cc_tables:
    push rbx
    push r12
    push r13
    push r15
    mov r15,rdi
    xor ecx,ecx                         ; (it may run twice)
.zero:
    cmp ecx,M2_PD1_ARENA
    je .keep
    cmp ecx,M2_PD1_SRV
    je .keep
    mov qword [r15+rcx*8+A_PD1],0
.keep:
    inc ecx
    cmp ecx,512
    jb .zero
    call eh_carve
    test eax,eax
    jz .no
    mov rax,[eh_vram_limit]
    sub rax,CC_POOL_BYTES
    cmp rax,[eh_vram_base]
    jbe .no
    mov [eh_vram_limit],rax
    mov [cc_pool_fb],rax
    cmp qword [cc_pool],0
    jne .pooled
    mov edi,CC_POOL_BYTES
    CC_CALL CC_LOW
    test rax,rax
    jz .no
    test eax,0x1fffff
    jnz .no
    lea rdx,[rax+CC_POOL_BYTES]
    mov rcx,EH_GSP_VA
    cmp rdx,rcx
    ja .no
    mov [cc_pool],rax
.pooled:
    mov rbx,[m2_tbytes]
    mov [cc_tab0],rbx
    mov r12,[eh_vram_base]
.v: cmp r12,[eh_vram_limit]
    jae .vdone
    mov rdi,EH_VRAM_VA
    add rdi,r12
    mov rsi,r12
    call .big
    jz .no
    add r12,0x200000
    jmp .v
.vdone:
    xor r12d,r12d
.p: mov rdi,[cc_pool]
    add rdi,r12
    mov rsi,[cc_pool_fb]
    add rsi,r12
    call .big
    jz .no
    add r12,0x200000
    cmp r12,CC_POOL_BYTES
    jb .p
    mov [m2_tbytes],rbx
    mov eax,1
.r: pop r15
    pop r13
    pop r12
    pop rbx
    ret
.no:
    say k_cc_tables
    xor eax,eax
    jmp .r
.big:                                   ; rdi = where, rsi = the card's page -> ZF = 1: no room
    mov rax,rdi
    shr rax,29
    cmp rax,512
    jae .full
    lea rdx,[r15+rax*8+A_PD1]
    mov rcx,[rdx]
    test rcx,rcx
    jnz .have
    lea rax,[rbx+0x1000]
    cmp rax,M2_TWIN
    ja .full
    push rdi
    lea rdi,[r15+rbx]
    mov ecx,512
    xor eax,eax
    rep stosq
    pop rdi
    mov rcx,[m2_tbase]
    lea rcx,[rcx+rbx+EH_PDE_VID]
    mov [rdx],rcx
    add rbx,0x1000
.have:
    shr rcx,12
    shl rcx,12
    sub rcx,[m2_tbase]
    cmp rcx,[cc_tab0]                   ; a table of the arena's or the firmware's: not ours to fill
    jb .full
    mov rax,rdi
    shr rax,21
    and eax,0xff
    shl eax,4
    add rcx,r15
    lea rdx,[rsi+EH_PTE_VID]
    mov [rcx+rax],rdx
    or eax,1
    ret
.full:
    xor eax,eax
    ret

; cc_work_init() -> eax = 1: buffers, and the compute engine's local memory
cc_work_init:
    push rbx
    push rbx
    call eh_tsc_rate
    mov rax,[eh_vram_base]
    mov rdx,EH_VRAM_VA
    add rax,rdx
    mov [eh_vram_va_cur],rax
    mov rax,[cc_pool]
    mov [cc_pool_at],rax
    mov edi,EFI_BOOT_SERVICES_DATA
    mov esi,W_PIECE+4096
    lea rdx,[cc_big]
    boot_call BS_ALLOCATE_POOL
    test rax,rax
    js .no
    mov edi,W_PIECE
    xor esi,esi
    call w_alloc
    mov [cc_scratch],rax
    test rax,rax
    jz .no
    mov edi,W_PIECE                     ; zeros, for what w_alloc gives (the pool still has nothing else)
    xor esi,esi
    call w_alloc
    mov [cc_zeros],rax
    test rax,rax
    jz .no
    mov rdi,rax
    mov rsi,[cc_pool]
    mov edx,W_PIECE
    call w_put
    test eax,eax
    jz .no
    call w_flush
    test eax,eax
    jz .no
    mov edi,EH_LMEM
    xor esi,esi
    call w_alloc
    test rax,rax
    jz .no
    mov rbx,rax
    shr rax,32
    mov ecx,NVC7C0_SET_SHADER_LOCAL_MEM_A
    call cc_g1
    mov eax,ebx
    mov ecx,NVC7C0_SET_SHADER_LOCAL_MEM_A+4
    call cc_g1
    xor eax,eax
    mov ecx,NVC7C0_SET_SHADER_LOCAL_MEM_NT_A
    call cc_g1
    mov eax,0x40000
    mov ecx,NVC7C0_SET_SHADER_LOCAL_MEM_NT_A+4
    call cc_g1
    mov eax,0xff
    mov ecx,NVC7C0_SET_SHADER_LOCAL_MEM_NT_A+8
    call cc_g1
    mov edi,1
    call cc_queue
    test eax,eax
    jz .no
    call cc_go
    jmp .r
.no:
    xor eax,eax
.r: pop rbx
    pop rbx
    ret

; w_vram() -> rax = the card's bytes that nobody has yet
w_vram:
    mov rax,EH_VRAM_VA
    add rax,[eh_vram_limit]
    sub rax,[eh_vram_va_cur]
    ret

; w_alloc(rdi = bytes, esi = flags) -> rax = address, or 0. With flags & 2 it holds zeros on both sides
w_alloc:
    test rdi,rdi
    jz .no
    mov rax,rdi
    shr rax,40
    jnz .no
    add rdi,4095
    and rdi,-4096
    test esi,2
    jz .card
    mov rax,[cc_pool_at]
    lea rdx,[rax+rdi]
    mov rcx,[cc_pool]
    add rcx,CC_POOL_BYTES
    cmp rdx,rcx
    ja .no
    mov [cc_pool_at],rdx
    push rbx
    push r12
    push r13
    mov r13,rax
    mov rbx,rax
    mov r12,rdi
.z: call w_room
    test eax,eax
    jz .zr
    mov edx,W_PIECE
    cmp r12,rdx
    cmovb rdx,r12
    mov rax,[cc_zeros]
    mov rsi,rbx
    add rbx,rdx
    sub r12,rdx
    mov ecx,CE_PLAIN
    call w_copy
    test r12,r12
    jnz .z
    call w_flush
    test eax,eax
    jz .zr
    mov rax,r13
.zr:pop r13
    pop r12
    pop rbx
    ret
.card:
    mov rax,[eh_vram_va_cur]
    lea rdx,[rax+rdi]
    mov rcx,EH_VRAM_VA
    add rcx,[eh_vram_limit]
    cmp rdx,rcx
    ja .no
    mov [eh_vram_va_cur],rdx
    ret
.no:
    xor eax,eax
    ret

; w_ours(rdi = address, rsi = bytes) -> CF = 0 if all of it is memory that the engine was given for itself
w_ours:
    mov rax,rdi
    sub rax,[cc_pool]
    jb .r
    mov rdx,[cc_pool_at]
    sub rdx,rdi
    jb .r
    cmp rdx,rsi
.r: ret

; w_put(rdi = the card's address, rsi = bytes of ours, rdx = how many; address and number in 32s) ->
; eax = 1: they go over with the next w_flush
w_put:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    cmp byte [w_dead],0
    jne .no
    mov eax,edi
    or eax,edx
    test eax,31
    jnz .bad
.l: test r13,r13
    jz .ok
    mov r14d,W_PIECE
    cmp r13,r14
    cmovb r14,r13
    cmp dword [cc_cpn],W_FULL
    ja .flush
    mov eax,[w_used]
    add eax,r14d
    cmp eax,ST_TAGS
    ja .flush
    cmp dword [w_count],W_PIECES
    jb .room
.flush:
    call w_flush
    test eax,eax
    jz .no
    jmp .l
.room:
    mov rax,r14
    call w_spend
    jz .no
    mov rdi,[cc_big]
    mov rsi,r12
    mov rcx,r14
    rep movsb
    mov rdi,[cc_big]
    mov rsi,r14
    lea rdx,[cc_tag]
    CC_CALL CC_COPY_SEAL
    test rax,rax
    js .bad
    mov r15d,[cc_stage]
    add r15d,[w_used]
    mov eax,r15d
    call m2_hp
    mov rdi,rax
    mov rsi,[cc_big]
    mov rcx,r14
    rep movsb
    mov eax,[w_count]
    shl eax,6
    add eax,[cc_stage]
    add eax,ST_TAGS
    push rax
    call m2_hp
    mov rdi,rax
    lea rsi,[cc_tag]
    movsq
    movsq
    mov eax,1
    mov ecx,CE_MODE
    call cc_c1
    pop rax
    call m2_va
    mov ecx,CE_ITAG
    call cc_ca
    mov eax,r15d
    call m2_va
    mov rsi,rbx
    mov edx,r14d
    mov ecx,CE_SECURE
    call w_copy
    lea eax,[r14+255]
    and eax,~255
    add [w_used],eax
    inc dword [w_count]
    add rbx,r14
    add r12,r14
    sub r13,r14
    jmp .l
.ok:
    mov eax,1
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    call w_die
.no:
    xor eax,eax
    jmp .r

; w_copy(rax = from, rsi = to, edx = bytes, ecx = CE_...): one copy in the pushbuffer
w_copy:
    push rcx
    push rdx
    push rsi
    mov ecx,CE_FROM
    call cc_ca
    pop rax
    mov ecx,CE_TO
    call cc_ca
    pop rax
    mov ecx,CE_BYTES
    call cc_c1
    pop rax
    mov ecx,CE_LAUNCH
    jmp cc_c1

; w_spend(rax = bytes) -> ZF = 1: the key has done enough
w_spend:
    add rax,31                          ; a message counts as one more
    shr rax,4
    add rax,[w_spent]
    mov rcx,W_SPENT
    cmp rax,rcx
    ja .no
    mov [w_spent],rax
    inc qword [w_said]
    or eax,1
    ret
.no:
    say k_cc_spent
    mov byte [w_dead],1
    xor eax,eax
    ret

; w_due() -> CF = 1: it is time for new keys
w_due:
    mov rax,W_RENEW-1
    cmp rax,[w_spent]
    jb .r
    mov eax,W_MESSAGES-1
    cmp rax,[w_said]
.r: ret

; w_renew() -> eax = 1: the copy channel has keys that are good for what comes. Between two calls of the
; engine's, when nothing is sealed that the card has not read: the firmware takes the channel off its engine, gives
; it the next keys and puts it back, and we make the same ones. The counts start again with them
w_renew:
    call w_due
    jc .now
    mov eax,1
    ret
.now:
    call w_long
    cmp byte [cc_ahead],0
    je .even
    call cc_copy_run                    ; an entry that nobody has rung for would run when the channel comes back
    test eax,eax
    jz w_die
.even:
    call w_sure
    test eax,eax
    jz .r
    call m_clear
    lea rax,[m_tx+M_CTL_HDR]
    mov dword [rax],1
    mov dword [rax+4],M_H_CLIENT
    mov dword [rax+4+64*4],CC_H_ACH
    mov byte [rax+4+2*64*4],1
    mov edx,CC_CMD_KEYS
    mov ecx,CC_KEYS_PARAMS
    mov byte [cc_hush],1
    call m_ctl
    mov byte [cc_hush],0
    test eax,eax
    jz .no
    CC_CALL CC_COPY_OPEN
    mov qword [w_spent],0
    mov qword [w_said],0
    mov eax,1
    ret
.no:
    say k_cc_renew
    jmp w_die
.r: ret

; w_flush() -> eax = 1 when the copy channel has done all that is in the pushbuffer.  It says so in shared
; memory, where the host can write too, which is good enough to go on with: what must not start before the
; copies waits for them on the card (w_submit).  But the pushbuffers have 16 places, and before one is
; written again a sealed answer has to have come, which only the card can make, and makes when it gets there
w_flush:
    cmp byte [w_dead],0
    jne w_die.r
    cmp dword [cc_cpn],0
    je .none
    inc byte [w_unsure]
    cmp byte [w_unsure],W_UNSURE
    jae .sealed
    call cc_copy_run
    mov dword [w_used],0
    mov dword [w_count],0
    test eax,eax
    jz w_die
    ret
.sealed:
    mov rdi,[cc_zeros]
    lea rsi,[w_word]
    mov edx,32
    call w_out
    test eax,eax
    jz w_die.r
    call cc_copy_run
    mov dword [w_used],0
    mov dword [w_count],0
    test eax,eax
    jz w_die
    mov byte [w_unsure],0
    jmp w_got
.none:
    mov eax,1
    ret
; w_sure() -> eax = 1: the same, and the card has vouched for all of it
w_sure:
    cmp byte [w_dead],0
    jne w_die.r
    movzx eax,byte [w_unsure]
    or eax,[cc_cpn]
    jz w_flush.none
    mov byte [w_unsure],W_UNSURE
    jmp w_flush.sealed
; nothing works after an error: the counts on both sides differ then
w_die:
    cmp byte [w_dead],0
    jne .r
    mov byte [w_dead],1
    say k_cc_dead
.r: xor eax,eax
    ret

; w_out(rdi = the card's address, in 32s, rsi = where to, rdx = bytes, W_PIECE at most) -> eax = 1: they
; are here after cc_copy_run and w_got
w_out:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    lea r14,[rdx+31]
    and r14,-32
    test ebx,31
    jnz .bad
    cmp r14,W_PIECE
    ja .bad
    cmp dword [w_ocount],W_PIECES
    jae .bad
    mov r15d,[w_oused]
    lea eax,[r15+r14]
    cmp eax,ST_TAGS
    ja .bad
    mov rax,r14
    call w_spend
    jz .no
    mov eax,[w_ocount]
    mov ecx,eax
    shl ecx,5
    lea rdx,[w_outs]
    add rdx,rcx
    mov [rdx],r12
    mov [rdx+8],r13
    mov [rdx+16],r14
    mov [rdx+24],r15
    shl eax,6
    add eax,[cc_stage]
    add eax,CC_HALF+ST_TAGS
    push rax
    xor eax,eax
    mov ecx,CE_MODE
    call cc_c1
    mov eax,[rsp]
    call m2_va
    mov ecx,CE_OTAG
    call cc_ca
    pop rax
    add eax,32
    call m2_va
    mov ecx,CE_OTAG+8
    call cc_ca
    mov eax,[cc_stage]
    lea eax,[rax+r15+CC_HALF]
    call m2_va
    mov rsi,rax
    mov rax,rbx
    mov edx,r14d
    mov ecx,CE_SECURE
    call w_copy
    lea eax,[r14+255]
    and eax,~255
    add [w_oused],eax
    inc dword [w_ocount]
    mov eax,1
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    call w_die
.no:
    xor eax,eax
    jmp .r

; w_got() -> eax = 1 with all that w_out asked for checked and in its place
w_got:
    push rbx
    push r12
    xor ebx,ebx
.l: cmp ebx,[w_ocount]
    jae .ok
    mov eax,ebx
    shl eax,5
    lea r12,[w_outs]
    add r12,rax
    mov eax,[cc_stage]
    add eax,[r12+24]
    add eax,CC_HALF
    call m2_hp
    mov rsi,rax
    mov rdi,[cc_big]
    mov rcx,[r12+16]
    rep movsb
    mov eax,ebx
    shl eax,6
    add eax,[cc_stage]
    add eax,CC_HALF+ST_TAGS
    call m2_hp
    mov rsi,rax
    lea rdi,[cc_tag]
    movsq
    movsq
    mov rdi,[cc_big]
    mov rsi,[r12+16]
    lea rdx,[cc_tag]
    CC_CALL CC_COPY_UNSEAL
    test rax,rax
    js .bad
    mov rsi,[cc_big]
    mov rdi,[r12]
    mov rcx,[r12+8]
    rep movsb
    inc ebx
    jmp .l
.bad:
    say k_cc_copy_bad
    call w_die
    jmp .r
.ok:
    mov eax,1
.r: mov dword [w_ocount],0
    mov dword [w_oused],0
    pop r12
    pop rbx
    ret

; w_send(rdi = address, rsi = bytes): for the card to see at the next submit. Keeps all but rax, rcx, r11
w_send:
    mov ecx,[w_nsend]
    cmp ecx,W_SENDS
    jb .put
    push rdi
    push rsi
    push rdx
    push r8
    push r9
    push r10
    call w_sends
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rsi
    pop rdi
    xor ecx,ecx
.put:
    shl ecx,4
    lea rax,[w_list]
    mov [rax+rcx],rdi
    mov [rax+rcx+8],rsi
    inc dword [w_nsend]
    ret

; w_whole(rdi = address, rsi = bytes) -> eax = 1: the blocks of 32 bytes that it lies in go over
w_whole:
    lea rdx,[rdi+rsi+31]
    and rdi,-32
    and rdx,-32
    sub rdx,rdi
    mov rsi,rdx
    push rdx
    call w_ours
    pop rdx
    jb .bad
    mov rsi,rdi
    jmp w_put
.bad:
    say k_cc_range
    jmp w_die
; w_sends() -> eax = 1: all that w_send has named
w_sends:
    push rbx
    xor ebx,ebx
.l: cmp ebx,[w_nsend]
    jae .ok
    mov eax,ebx
    shl eax,4
    lea rcx,[w_list]
    mov rdi,[rcx+rax]
    mov rsi,[rcx+rax+8]
    call w_whole
    test eax,eax
    jz .r
    inc ebx
    jmp .l
.ok:
    mov eax,1
.r: mov dword [w_nsend],0
    pop rbx
    ret

; w_back(rdi = address, in 32s, rsi = bytes) -> eax = 1: after each wait our copy is the card's
w_back:
    mov ecx,[w_nback]
    cmp ecx,W_BACKS-1                   ; (one is left for what a wait may need itself)
    jae .no
    mov eax,edi
    test eax,CC_ALIGN-1
    jnz .no
    cmp rsi,W_PIECE/4                   ; so that they all fit
    ja .no
    call w_ours
    jb .no
    shl ecx,4
    lea rax,[w_backs]
    mov [rax+rcx],rdi
    mov [rax+rcx+8],rsi
    inc dword [w_nback]
    mov eax,1
    ret
.no:
    say k_cc_range
    jmp w_die

; w_dma(rdi = to, rsi = from, rdx = bytes) -> eax = 1
w_dma:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    test rdx,rdx
    jz .ok
    call w_renew
    test eax,eax
    jz .r
    xor r14d,r14d                       ; 1 to us, 2 from us
    mov rdi,rbx
    mov rsi,r13
    call w_ours
    adc r14d,0
    xor r14d,1
    mov rdi,r12
    mov rsi,r13
    call w_ours
    jb .kinds
    or r14d,2
.kinds:
    cmp r14d,3
    je .both
    cmp r14d,2
    je .in
    cmp r14d,1
    je .out
.inside:                                ; the card's to the card's
    mov r15,1 << 30
    cmp r13,r15
    cmovb r15,r13
    call w_room
    test eax,eax
    jz .r
    mov rax,r12
    mov rsi,rbx
    mov edx,r15d
    mov ecx,CE_PLAIN
    call w_copy
    add rbx,r15
    add r12,r15
    sub r13,r15
    jnz .inside
    call w_flush
    jmp .r
.both:
    mov rdi,rbx
    mov rsi,r12
    mov rcx,r13
    rep movsb
    jmp .ok
.in:
    mov eax,ebx
    or eax,r13d
    test eax,31
    jnz .odd
.i: mov r15d,W_BULK
    cmp r13,r15
    cmovb r15,r13
    mov rdi,rbx
    mov rsi,r12
    mov rdx,r15
    call w_put
    test eax,eax
    jz .r
    add rbx,r15
    add r12,r15
    sub r13,r15
    jz .ok
    call w_renew
    test eax,eax
    jz .r
    jmp .i
.odd:                                   ; by way of a place that lies on a boundary
    mov r15d,W_PIECE
    cmp r13,r15
    cmovb r15,r13
    mov rdi,[cc_scratch]
    mov rsi,r12
    lea rdx,[r15+31]
    and rdx,-32
    call w_put
    test eax,eax
    jz .r
    mov rax,[cc_scratch]
    mov rsi,rbx
    mov edx,r15d
    mov ecx,CE_PLAIN
    call w_copy
    add rbx,r15
    add r12,r15
    sub r13,r15
    jz .ok
    call w_room
    test eax,eax
    jz .r
    jmp .odd
.out:
    call w_flush
    test eax,eax
    jz .r
.o: mov r15d,W_PIECE
    cmp r13,r15
    cmovb r15,r13
    mov rdi,r12
    mov rsi,rbx
    mov rdx,r15
    call w_out
    test eax,eax
    jz .r
    call cc_copy_run
    test eax,eax
    jz .dead
    call w_got
    test eax,eax
    jz .r
    add rbx,r15
    add r12,r15
    sub r13,r15
    jz .ok
    call w_renew
    test eax,eax
    jnz .o
    jmp .r
.ok:
    mov eax,1
    jmp .r
.dead:
    call w_die
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; w_room() -> eax = 1 with room for another copy in the pushbuffer
w_room:
    cmp dword [cc_cpn],W_FULL
    ja w_flush
    mov eax,1
    ret

; w_submit(rdi = a pushbuffer of ours, esi = words) -> eax = 1: it runs, after all that was named is there.
; The card reads a queue's entry ahead, so a semaphore before it would not do: the copy channel itself moves the
; compute channel's end on, behind the copies, as in w_arm.  A doorbell before that finds nothing to run
w_submit:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12d,esi
    test esi,esi
    jz .bad
    cmp esi,65536
    ja .bad
    call w_renew
    test eax,eax
    jz .r
    call w_sends
    test eax,eax
    jz .r
    mov rdi,rbx
    lea rsi,[r12*4]
    call w_whole
    test eax,eax
    jz .r
    mov rax,r12
    shl rax,42
    or rax,rbx
    mov edi,1
    mov byte [cc_hold],1
    call cc_enter
    mov byte [cc_hold],0
    test eax,eax
    jz .bad
    mov eax,P_NEXT
    call w_arm.on
    call w_flush
    test eax,eax
    jz .r
    mov edi,M2_DOORBELL
    mov esi,[m2_tok_c]
    call gpu_wr32
    test eax,eax
    jnz .r
.bad:
    call w_die
.r: pop r13
    pop r12
    pop rbx
    ret

; w_wait(rdi = a 64-bit word of ours, rsi = value) -> eax = 1 when the card's has that value or more, with
; w_back's ranges here
w_wait:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    mov esi,8
    call w_ours
    jb .bad
    call w_flush
    test eax,eax
    jz .r
    mov eax,ebx
    mov ecx,NVC56F_SEM_ADDR_LO
    call cc_h1
    mov rax,rbx
    shr rax,32
    mov ecx,NVC56F_SEM_ADDR_LO+4
    call cc_h1
    mov eax,r12d
    mov ecx,NVC56F_SEM_ADDR_LO+8
    call cc_h1
    mov rax,r12
    shr rax,32
    mov ecx,NVC56F_SEM_ADDR_LO+12
    call cc_h1
    mov eax,CC_SEM_WAIT
    mov ecx,NVC56F_SEM_ADDR_LO+16
    call cc_h1
    xor r13d,r13d
.b: cmp r13d,[w_nback]
    jae .run
    mov eax,r13d
    shl eax,4
    lea rcx,[w_backs]
    mov rdi,[rcx+rax]
    mov rdx,[rcx+rax+8]
    mov rsi,rdi
    call w_out
    test eax,eax
    jz .r
    inc r13d
    jmp .b
.run:
    mov dword [cc_patience],W_LAUNCH_MS
    call cc_copy_run
    mov dword [cc_patience],0
    test eax,eax
    jz .late
    call w_got
    test eax,eax
    jz .r
    mov [rbx],r12
    mov eax,1
    jmp .r
.late:
    say k_cc_slow
.bad:
    call w_die
.r: pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; The short way for a token (docs/GPU-CC.md, "What crosses for one token"), with one copy
; channel: both queues hold the same entry in every place, and nothing of them is written
; again while tokens follow each other, so the security engine has no part in it. The copy channel's
; entry takes the state block in, moves the compute channel's end on and says so; the CPU rings for the
; launch, whose tail sets a word; the same entry has waited for that word, clears it, sends the block
; out, moves its own channel's end on, and says so. That queue always ends one entry ahead, for which
; nobody has rung: only the CPU does, for the next token.
; ---------------------------------------------------------------------------
%define CE_WORD 0x240                   ; clcab5.h SET_SEMAPHORE_A, B, PAYLOAD; and add one to it, 0 after the payload
%define CE_ADD_ONE 0x40D800C
; w_arm(rdi = a pushbuffer of ours, esi = words, rdx = the state block, one of w_back's ranges, rcx = the
; 64-bit word that its launch sets to 1) -> eax = 1: from now on w_turn runs it
w_arm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12d,esi
    mov r13,rdx
    mov r14,rcx
    call w_long
    mov eax,r13d
    or eax,r14d
    test eax,CC_ALIGN-1
    jnz .bad
    test r12d,r12d
    jz .bad
    cmp r12d,65536
    ja .bad
    xor ecx,ecx
    lea rdx,[w_backs]
.b: cmp ecx,[w_nback]
    jae .bad
    cmp [rdx],r13
    je .state
    add rdx,16
    inc ecx
    jmp .b
.state:
    mov rax,[rdx+8]
    test eax,CC_ALIGN-1
    jnz .bad
    cmp rax,CC_TURN_MAX
    ja .bad
    mov [w_tn],eax
    mov [w_tstate],r13
    call w_renew
    test eax,eax
    jz .r
    call w_sends
    test eax,eax
    jz .r
    mov rdi,rbx
    lea rsi,[r12*4]
    call w_whole
    test eax,eax
    jz .r
    xor eax,eax
    call cc_page_fill
    mov rdi,r14
    lea rsi,[cc_page]
    mov edx,32
    call w_put
    test eax,eax
    jz .r
    call w_sure                         ; (the queue is written over)
    test eax,eax
    jz .r
    ; the copy channel's pushbuffer
    mov eax,1
    mov ecx,CE_MODE
    call cc_c1
    mov eax,S_ITAG
    call m2_va
    mov ecx,CE_ITAG
    call cc_ca
    mov eax,S_IN
    call m2_va
    mov rsi,r13
    mov edx,[w_tn]
    mov ecx,CE_SECURE
    call w_copy
    mov eax,P_NEXT
    call .on
    mov edi,S_TAKEN
    call .say
    mov edx,1
    mov edi,CC_SEM_WAIT
    call .word
    xor edx,edx
    mov edi,CC_SEM_RELEASE
    call .word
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
    mov eax,S_OUT
    call m2_va
    mov rsi,rax
    mov rax,r13
    mov edx,[w_tn]
    mov ecx,CE_SECURE
    call w_copy
    xor eax,eax
    call .on
    mov edi,S_DONE
    call .say
    ; it, and both queues; the copy channel's ends one entry ahead
    mov r15d,[cc_tails]
    and r15d,15
    shl r15d,10
    add r15d,[m2_sfb_off]
    add r15d,P_PB
    mov eax,r15d
    lea rsi,[cc_cpb]
    mov edx,[cc_cpn]
    lea edx,[rdx*4+15]
    and edx,~15
    call cc_sec_in
    test eax,eax
    jz .bad
    mov eax,r15d
    call m2_va
    mov edx,[cc_cpn]
    shl rdx,42
    or rax,rdx
    mov dword [cc_cpn],0
    mov [cc_lasts],rax
    mov ecx,P_RING
    call .ring
    jz .bad
    mov rax,r12
    shl rax,42
    or rax,rbx
    mov [cc_lasts+8],rax
    mov ecx,P_NEXT+P_RING
    call .ring
    jz .bad
    mov eax,[cc_tails]
    inc eax
    and eax,M2_RING-1
    mov qword [cc_two],0
    mov [cc_two+8],eax
    mov [cc_two+12],eax
    mov eax,[m2_sfb_off]
    add eax,P_USERD+0x80
    lea rsi,[cc_two]
    mov edx,16
    call cc_sec_in
    test eax,eax
    jz .bad
    call cc_sec_run                     ; no doorbell
    test eax,eax
    jz .bad
    mov dword [w_turns],0
    mov byte [w_armed],1
    mov eax,1
    jmp .r
.bad:
    call w_die
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.on:                                    ; eax = 0 or P_NEXT: that channel's end, one entry on
    add eax,[m2_sfb_off]
    add eax,P_USERD+USERD_GPPUT
    call m2_va
    mov ecx,CE_WORD
    call cc_ca
    mov eax,M2_RING-1
    mov ecx,CE_WORD+8
    call cc_c1
    mov eax,CE_ADD_ONE
    mov ecx,CE_LAUNCH
    jmp cc_c1
.say:                                   ; edi = a place in shared memory: our number, there
    mov eax,edi
    call m2_va
    mov rsi,rax
    mov eax,S_NOTE
    call m2_va
    mov edx,4
    mov ecx,CE_SHARED
    jmp w_copy
.word:                                  ; edx = value, edi = CC_SEM_...: on the launch's word
    push rdi
    push rdx
    mov eax,r14d
    mov ecx,NVC56F_SEM_ADDR_LO
    call cc_h1
    mov rax,r14
    shr rax,32
    mov ecx,NVC56F_SEM_ADDR_LO+4
    call cc_h1
    pop rax
    mov ecx,NVC56F_SEM_ADDR_LO+8
    call cc_h1
    xor eax,eax
    mov ecx,NVC56F_SEM_ADDR_LO+12
    call cc_h1
    pop rax
    mov ecx,NVC56F_SEM_ADDR_LO+16
    jmp cc_h1
.ring:                                  ; rax = an entry, ecx = a queue's place -> ZF = 1: no room
    push rcx
    lea rdi,[cc_page]
    mov ecx,M2_RING
    rep stosq
    pop rax
    add eax,[m2_sfb_off]
    lea rsi,[cc_page]
    mov edx,M2_RING*8
    call cc_sec_in
    test eax,eax
    ret

; w_turn() -> eax = 1: the state block in, the launch, the state block back; 2: not laid out (any more); 0: over
w_turn:
    cmp byte [w_dead],0
    jne w_die.r
    cmp byte [w_armed],0
    je .not
    call w_due
    jc .not                             ; (w_arm sees to the new keys)
    cmp dword [cc_cpn],0                ; copies that nobody has sent off yet, a new sequence's zeros for one: they are sealed
    jne .not                            ; with earlier numbers than the turn's, and belong before it
    ; the turn carries the state block alone.  Whatever else the card is to see before this launch, a position's angles for one, goes the
    ; long way: w_arm sends it
    mov ecx,[w_nsend]
    lea rdx,[w_list]
.named:
    dec ecx
    js .all
    mov rax,[rdx]
    sub rax,[w_tstate]
    jb .not
    add rax,[rdx+8]
    jc .not
    mov r8d,[w_tn]
    cmp rax,r8
    ja .not
    add rdx,16
    jmp .named
.all:
    push rbx
    push r12
    mov ebx,[w_tn]
    mov r12,[w_tstate]
    mov eax,ebx
    call w_spend
    jz .no
    mov eax,ebx
    call w_spend
    jz .no
    mov rsi,r12
    lea rdi,[cc_page]
    mov ecx,ebx
    rep movsb
    lea rdi,[cc_page]
    mov esi,ebx
    lea rdx,[cc_tag]
    CC_CALL CC_COPY_SEAL
    test rax,rax
    js .bad
    mov eax,S_IN
    call m2_hp
    mov rdi,rax
    lea rsi,[cc_page]
    mov ecx,ebx
    rep movsb
    mov eax,S_ITAG
    call m2_hp
    mov rdi,rax
    lea rsi,[cc_tag]
    movsq
    movsq
    inc dword [cc_cn]
    mov eax,S_NOTE
    call m2_hp
    mov ecx,[cc_cn]
    mov [rax],ecx
    mfence
    mov edi,M2_DOORBELL
    mov esi,[cc_tok_a]
    call gpu_wr32
    test eax,eax
    jz .bad
    mov eax,S_TAKEN
    mov edx,[cc_cn]
    call cc_spin
    test eax,eax
    jz .untaken
    mov edi,M2_DOORBELL
    mov esi,[m2_tok_c]
    call gpu_wr32
    test eax,eax
    jz .bad
    mov dword [cc_patience],W_LAUNCH_MS
    mov eax,S_DONE
    mov edx,[cc_cn]
    call cc_spin
    mov dword [cc_patience],0
    test eax,eax
    jz .late
    mov eax,S_OUT
    call m2_hp
    mov rsi,rax
    lea rdi,[cc_page]
    mov ecx,ebx
    rep movsb
    mov eax,S_OTAG
    call m2_hp
    mov rsi,rax
    lea rdi,[cc_tag]
    movsq
    movsq
    lea rdi,[cc_page]
    mov esi,ebx
    lea rdx,[cc_tag]
    CC_CALL CC_COPY_UNSEAL
    test rax,rax
    js .open
    lea rsi,[cc_page]
    mov rdi,r12
    mov ecx,ebx
    rep movsb
    inc dword [w_turns]
    mov dword [w_nsend],0               ; (the state block: the card has it)
    mov eax,1
.r: pop r12
    pop rbx
    ret
.not:
    mov eax,2
    ret
.untaken:
    say k_cc_copy_no
    jmp .bad
.open:
    say k_cc_copy_bad
    jmp .bad
.late:
    say k_cc_slow
.bad:
    call w_die
.no:
    xor eax,eax
    jmp .r

; w_long(): back to queues that are written entry by entry, from where the turns have come to. Keeps all but rcx, rdx
w_long:
    cmp byte [w_armed],0
    je .r
    mov byte [w_armed],0
    mov byte [cc_ahead],1
    mov ecx,[w_turns]
    mov edx,[cc_tails]
    add edx,ecx
    and edx,M2_RING-1
    mov [cc_tails],edx
    add ecx,[cc_tails+4]
    and ecx,M2_RING-1
    mov [cc_tails+4],ecx
.r: ret

; w_report(rdi = 32 bytes, rsi = room, rdx = its bytes) -> rax = bytes of the card's signed report over them,
; or less than 0. Between two launches: nothing else is under way
w_report:
    mov byte [cc_calls],1               ; (the firmware's mailbox was for the start)
    CC_CALL CC_REPORT
    ret

; cc_spin(eax = where in the arena, edx = value) -> eax = 1 when that 32-bit word has the value: m2_wait
; looks once in a millisecond, and a token has several of these
cc_spin:
    cmp qword [eh_tsc_ms],0             ; (not measured yet)
    je m2_wait
    push rbx
    push r12
    push r13
    mov ebx,eax
    mov r12d,edx
    call m2_hp
    mov r13,rax
    mov ecx,[cc_patience]
    test ecx,ecx
    jnz .ms
    mov ecx,5000
.ms:
    imul rcx,[eh_tsc_ms]
    mov r8,rcx
    rdtsc
    shl rdx,32
    or rax,rdx
    add r8,rax
.l: cmp [r13],r12d
    je .ok
    pause
    rdtsc
    shl rdx,32
    or rax,rdx
    cmp rax,r8
    jb .l
    mov eax,ebx                         ; a last look, and what it holds on the console
    mov edx,r12d
    call m2_wait
    jmp .r
.ok:
    lfence
    mov eax,1
.r: pop r13
    pop r12
    pop rbx
    ret

%macro CC_WORK_DATA 0
k_cc_tables: db 'CC: no room for the page tables, or no memory of the card to map.',13,10,0
k_cc_spent: db 'CC: the copy channel',39,'s keys have done as much as they may; start the machine again.',13,10,0
k_cc_renew: db 'CC: the firmware gave the copy channel no new keys.',13,10,0
k_cc_dead: db 'CC: nothing more goes to the card after this.',13,10,0
k_cc_range: db 'CC: a range that the engine does not have.',13,10,0
k_cc_slow: db 'CC: a launch did not end in time.',13,10,0
%endmacro
