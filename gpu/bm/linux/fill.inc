; ============================================================================
; gpu/bm/linux/fill.inc -- what a request left on the card, written over before the next one
; (included by main.asm: tieops alone, a test's; scripts/gpu/test_left.py).
;
;   TIE_FILL=?              every allocation of the op runtime on stderr: "FILL SITE BYTES FLAGS VA", SITE the address
;                           behind its call of fam_alloc, which a test finds in the symbols
;   TIE_FILL=A,B,../C,D,..  decimal: before each pass of the model the memory that the sites A, B, .. asked for gets
;                           FILL_WORD in every 32 bits: the scratch, which nothing may read before a launch of the pass has
;                           written it.  And before a request that keeps nothing of an earlier prompt its part of what C, D, .. asked for:
;                           the caches and the running states of its place
;
; The word is a NaN as float32, no small number as an index, and what an int8 row doesn't hold: an answer that
; has anything to do with it isn't the answer that the request has with fresh memory.  On a card as on the emulator.
; ============================================================================
%define FILL_WORD       0x7fc5a5a5
%define FILL_BUF        (1 << 20)
%define FILL_SITES      64
%define FILL_ALLOCS     1024
%ifndef ALLOC_SYS
%define ALLOC_SYS       (1 | 2 | 8)     ; (ops.inc's)
%endif

section .bss
alignb 8
section .data                           ; what is called through lies in front of every buffer
align 8
fill_next:      dq 0                    ; the host's own allocation
section .bss
alignb 8
fill_buf:       resq 1
fill_scratch:   resq FILL_SITES + 1     ; sites, and 0
fill_states:    resq FILL_SITES + 1
fill_tab:       resq 3 * FILL_ALLOCS    ; site, VA, bytes
fill_n:         resd 1
fill_tell:      resd 1                  ; TIE_FILL=?
fill_on:        resd 1

section .rodata
s_fill:         db "FILL ", 0

section .text
; fill_env(rdi = behind "TIE_FILL="): keeps rcx
fill_env:
    push rcx
    mov dword [rel fill_on],1
    cmp byte [rdi],'?'
    jne .list
    mov dword [rel fill_tell],1
    pop rcx
    ret
.list:
    lea rdx,[rel fill_scratch]
.next:
    xor eax,eax
.d: movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .end
    imul rax,rax,10
    add rax,rcx
    inc rdi
    jmp .d
.end:
    test rax,rax
    jz .sep
    lea rcx,[rel fill_scratch + 8 * FILL_SITES]
    cmp rdx,rcx
    je .sep
    lea rcx,[rel fill_states + 8 * FILL_SITES]
    cmp rdx,rcx
    je .sep
    mov [rdx],rax
    add rdx,8
.sep:
    movzx eax,byte [rdi]
    inc rdi
    cmp al,','
    je .next
    cmp al,'/'
    jne .r
    lea rdx,[rel fill_states]
    jmp .next
.r: pop rcx
    ret

; fill_hook(): the host's allocation goes through here from now on, if somebody asked
fill_hook:
    cmp dword [rel fill_on],0
    je .r
    mov rax,[rel env+QE_GPU_ALLOC]
    mov [rel fill_next],rax
    lea rax,[rel fill_alloc]
    mov [rel env+QE_GPU_ALLOC],rax
.r: ret

; fill_alloc(rdi = bytes, esi = flags) -> rax = VA, as the host's; called by fam_alloc (prog.asm), whose caller is
; 32 bytes above the return address
fill_alloc:
    push rbx
    push r12
    push r13
    mov rbx,[rsp+24+32]
    mov r12,rdi
    mov r13d,esi
    call [rel fill_next]
    test rax,rax
    jz .r
    push rax
    push rdx
    test r13d,3                         ; (what the CPU writes, too, is written before each pass)
    jnz .noted
    mov ecx,[rel fill_n]
    cmp ecx,FILL_ALLOCS
    jae .noted
    imul edx,ecx,24
    lea rcx,[rel fill_tab]
    add rcx,rdx
    mov [rcx],rbx
    mov [rcx+8],rax
    mov [rcx+16],r12
    inc dword [rel fill_n]
.noted:
    cmp dword [rel fill_tell],0
    je .out
    push rax
    mov edi,2
    lea rsi,[rel s_fill]
    call write_cstr
    mov rsi,rbx
    call .num
    mov rsi,r12
    call .num
    mov esi,r13d
    call .num
    mov rsi,[rsp]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_nl]
    call write_cstr
    pop rax
.out:
    pop rdx
    pop rax
.r: pop r13
    pop r12
    pop rbx
    ret
.num:
    sub rsp,8
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_sp]
    call write_cstr
    add rsp,8
    ret

; fill_pass(): the scratch, before a pass
fill_pass:
    lea rsi,[rel fill_scratch]
    xor edi,edi
    mov edx,1
    jmp fill_these
; fill_place(edi = a request's place): the states there, before a request that keeps nothing
fill_place:
    lea rsi,[rel fill_states]
%ifdef OPS_SLOTS
    mov edx,[rel sl_n]
    cmp edx,1
    adc edx,0                           ; (0: one)
%else
    mov edx,1
%endif
; fill_these(rsi = sites, edi = part, edx = of so many): keeps rbx, rbp, r12 .. r15
fill_these:
    cmp qword [rsi],0
    je .r0
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r12,rsi
    mov r13d,edi
    mov r14d,edx
    cmp qword [rel fill_buf],0
    jne .go
    mov edi,FILL_BUF
    mov esi,ALLOC_SYS
    call [rel fill_next]
    test rax,rax
    jz .r
    mov [rel fill_buf],rax
    mov rdi,rax
    mov eax,FILL_WORD
    mov ecx,FILL_BUF / 4
    rep stosd
    sfence
.go:
    xor ebx,ebx
.a: cmp ebx,[rel fill_n]
    jae .r
    imul ecx,ebx,24
    inc ebx
    lea rbp,[rel fill_tab]
    add rbp,rcx
    mov rax,[rbp]
    mov rcx,r12
.s: cmp qword [rcx],0
    je .a
    cmp rax,[rcx]
    je .mine
    add rcx,8
    jmp .s
.mine:
    mov rax,[rbp+16]
    xor edx,edx
    div r14
    mov r15,rax                         ; bytes
    imul rax,r13
    add rax,[rbp+8]
    mov rbp,rax                         ; where
.p: test r15,r15
    jz .a
    mov edx,FILL_BUF
    cmp r15,rdx
    cmovb rdx,r15
    sub r15,rdx
    mov rdi,rbp
    add rbp,rdx
    mov rsi,[rel fill_buf]
    call [rel env+QE_GPU_DMA]
    jmp .p
.r: add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.r0:
    ret
