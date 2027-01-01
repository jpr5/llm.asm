; ple_rows.inc -- which rows of a table of n-gram rows (--ple FILE) a token has, and how they are asked for when they don't lie in memory: for the
; x86-64 CPU engine (shared/ple.inc) and the GPU engines (gpu/bm/kernels/sm86/qwen4_ple.inc).  Macros and numbers alone: a file that
; includes this has no code from it before it asks for some.  PLE_DIR: where shared/ is, for a build without -I to it.
;
; A prompt's token takes (ngram - 1) * per rows from anywhere in a table of 11.5 GB.  One that comes from a disk takes 0.1 ms and more, and one
; after the other that is all the time a prompt takes.  So all addresses of a run are found first (PLE_ADDRS), and when a row turns out not to have been
; in memory (PLE_LOOK), the host reads those that follow it, PLE_SIDE of them side by side (host_ahead.inc); behind them the next one is looked at
; again.  Rows in memory cost no call at all.
%ifndef PLE_ROWS_INC
%define PLE_ROWS_INC
%ifndef PLE_DIR
%define PLE_DIR ""
%endif
%macro PLE_NOTE 0-1+
%endmacro
%macro PLE_NUM 2
%define %1 %2
%endmacro
%strcat PLE_NUMS PLE_DIR, "ple_nums.inc"
%include PLE_NUMS

; the numbers of one set of rows (PLD_*, u64 each)
%define PLD_NG          0               ; the largest n-gram
%define PLD_PER         8               ; heads of each size
%define PLD_PHD         16              ; values of a row
%define PLD_MULT        24              ; -> [ngram] multipliers, u64
%define PLD_OFF         32              ; -> [heads] first rows, u64
%define PLD_VOC         40              ; -> [heads] rows, u64
%define PLD_HEADS       48              ; ple_open: heads to look at (all of the model's)
%define PLD_N           7

%ifndef PLE_SLOW_TSC
%define PLE_SLOW_TSC    (PLE_SLOW_US * 2500)    ; in the TSC's steps
%endif

; PLE_ADDRS name: name(rdi = PLD_*, rsi = c [ngram] u64, rdx = the table's rows, rcx = a row's bytes, r8 = out) -> r8 past the last address: where the rows of
; one window are: per n-gram size n (2 .. ngram) m = (c_0 m_0) ^ .. ^ (c_{n-1} m_{n-1}), 64-bit products over the window c (the
; token, then those before it; what it is, the family says), and head h of that size has row m mod vocab_h + offset_h.
; Clobbers rax, rdx, r9 .. r11
%macro PLE_ADDRS 1
%1:
    push rbx
    push rbp
    push r12
    push r14
    mov r12,rdx
    mov r9,[rdi+PLD_MULT]
    mov r10,[rsi]
    imul r10,[r9]                       ; m
    mov ebp,1                           ; n - 1
    xor ebx,ebx                         ; head
%%n:
    cmp rbp,[rdi+PLD_NG]
    jae %%r
    mov rax,[rsi+rbp*8]
    imul rax,[r9+rbp*8]
    xor r10,rax
    mov r11,[rdi+PLD_PER]
%%h:
    mov rax,r10
    xor edx,edx
    mov r14,[rdi+PLD_VOC]
    div qword [r14+rbx*8]
    mov r14,[rdi+PLD_OFF]
    add rdx,[r14+rbx*8]
    imul rdx,rcx
    add rdx,r12
    mov [r8],rdx
    add r8,8
    inc ebx
    dec r11
    jnz %%h
    inc ebp
    jmp %%n
%%r:
    pop r14
    pop r12
    pop rbp
    pop rbx
    ret
%endmacro

; PLE_NEXT: rsi = the next row's address, from [r12]; the one PLE_FETCH_AT behind it comes into the cache (each is at another place; behind the last
; address there have to be as many more words, of anything: a prefetch of no address does nothing).  Clobbers rax
%macro PLE_NEXT 0
    mov rsi,[r12]
    mov rax,[r12+8*PLE_FETCH_AT]
    prefetcht0 [rax]
    add r12,8
%endmacro

; PLE_TIME bytes: rsi = a row that may not be in memory -> eax = the TSC's steps that it took.  Clobbers rbx, rdx
%macro PLE_TIME 1
    rdtsc
    mov ebx,eax
    movzx eax,byte [rsi]
    movzx eax,byte [rsi+%1-1]           ; (it may be in two pages)
    rdtsc                               ; (behind a page's fault, whatever else goes out of order)
    sub eax,ebx
%endmacro

; PLE_IS_COLD name, bytes: name(rdi = the table, rsi = its rows) -> eax 1: much of it isn't in memory (PLE_COLD of PLE_PROBES rows, other ones at each
; call), 0.  In memory: some microseconds, else PLE_COLD waits.  Clobbers rcx, rdx, rsi, r8 .. r10
%macro PLE_IS_COLD 2
%1:
    push rbx
    mov r8,rdi
    mov rax,rsi
    xor edx,edx
    mov ecx,PLE_PROBES
    div rcx
    mov r9,rax                          ; rows from one to the next
    xor r10d,r10d
    test rax,rax
    jz %%r                              ; (a table of a test)
    rdtsc                               ; where the first one is
    mov eax,eax
    xor edx,edx
    div r9
    imul rsi,rdx,%2
    add rsi,r8
    imul r9,r9,%2
%%l:
    PLE_TIME %2
    cmp eax,PLE_SLOW_TSC
    jb %%in
    inc r10d
    cmp r10d,PLE_COLD
    je %%r
%%in:
    add rsi,r9
    dec ecx
    jnz %%l
%%r:
    xor eax,eax
    cmp r10d,PLE_COLD
    sete al
    pop rbx
    ret
%endmacro

; PLE_LOOK bytes, call: rsi = a row that may not be in memory, r12 .. rbp = the addresses after it, r14d = how many from this row on have been
; asked for (PLE_HERE: they are all here).  Where the row is slow: the call (host_ahead.inc's: rdi = addresses, rsi = how many, rdx = bytes: a number or
; a register).  Clobbers rax, rbx, rdx, rdi
%define PLE_HERE        0x7fffffff
%macro PLE_LOOK 2
    test r14d,r14d
    jnz %%asked
    PLE_TIME %1
    cmp eax,PLE_SLOW_TSC
    jb %%r
    push rsi
    mov rdi,r12
    mov rsi,rbp
    sub rsi,r12
    shr rsi,3
    jz %%n                              ; (it was the last one)
    mov eax,PLE_SIDE
    cmp rsi,rax
    cmova rsi,rax
    mov r14d,esi
    mov rdx,%1
    call %2
%%n:
    pop rsi
    jmp %%r
%%asked:
    dec r14d
%%r:
%endmacro
%endif
