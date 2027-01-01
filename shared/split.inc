; ============================================================================
; split.inc -- a model's matrix products split over several machines; included
; by threads.asm (Linux). aarch64/split.inc does the same.
;
; Every machine runs the same engine on the same tokens. Of a matrix product
; machine p of n computes the output rows [R(p), R(p + 1)) alone,
; R(p) = floor(M p / n) rounded down to a multiple of SP_ALIGN, R(n) = M; then
; each gives the others its rows, and all have the whole vector. A row is one
; sum, made on one machine: no sum crosses machines, so exact mode's bytes are
; those of one machine. Everything but the products is done on every machine.
;
; split_open.asm has the options, looks who is at the other ends and greets them.
; Without --split nothing happens here.
;
;   tp_matmul_q8_0 -> sp_matmul          where sp_n is not 0
;   tp_matmul_part(tp_matmul_q8_0's arguments, r9 = first): rows [first, first + rows) of W into the same places of
;                                        out, on this machine alone
;   sp_rows(rcx = M) -> rax = this machine's first row of a product, rdx = how many
;                                        (all: not split, or M below SP_MIN)
;   sp_gather_at(rdi = out, rsi = M, rdx = bytes from one output to the next, rcx =
;                outputs)                the exchange after products that a family runs in
;                                        jobs of its own (gptoss.inc: the experts)
; Through SP_CALL (constants.inc), where the model is split:
;   sp_agree(eax) -> eax = what machine 0 has there: where a clock or a pipe would decide
;                                        (a worker's look whether a frame has come). Keeps the rest
;   sp_least(rax) -> rax = the least that any machine has there (64 bits): where each one's memory would decide. Keeps the rest
;   sp_fed_rows(rdi = token ids, rsi = their positions, 64 bits each, rdx = n): the same, of several sequences
;   sp_fed(rdi = token ids, rsi = n, rdx = position of the first), sp_fed1(edi = id, rsi = position): they are read now.
;                                        Keep all registers
;   sp_report                            one line on stderr (tp_shutdown)
;
; The one collective is sp_gather_at. A message: a header of 16 bytes (sequence
; number, bytes after it; CRC-32C of these 8 bytes and the rows, SP_MARK), then the
; rows, token after token. A header that isn't the expected one, rows with another
; sum, a closed socket or a silent one ends the engine with a line: the machines
; are never out of step, and no number changes on the way, in silence. The sum is
; against accidents; who can write into the line can make one that fits. SP_MARK has
; the tokens in it that this machine has read so far: all have to read the same.
; ============================================================================

; for split_open.asm
global sp_fd
global sp_me
global sp_n
global sp_seq
global sp_iov
global sp_hdr
global sp_in
global sp_io

global sp_agree
global sp_least
global sp_false
global sp_blame
global sp_fed_rows
global sp_fed
global sp_fed1
global sp_report
global sp_rows
global sp_gather_at
global tp_matmul_part
extern q8b_n
extern q8b_out_stride
extern sys_exit_group
extern sys_clock_ns
extern write_cstr
extern write_u64

%define SP_SMALL        32768           ; up to here all write first, then all read (a socket holds it)
%define SP_MARK         0x53454954              ; "TIES", in front of a message's rows
%define SP_ASK          0x41454954              ; "TIEA", in place of it: a word of machine 0's
%define SP_WORD         0x57454954              ; "TIEW": a number of each machine's (sp_least)
%define SYS_sendmsg     46                      ; in place of writev: a closed line is an error, and no signal
%define MSG_NOSIGNAL    0x4000
%define SP_IOV          (1 + 2 * PREFILL_BATCH_MAX * 16)        ; pieces: gate and up of each expert of each token (GO_MAX_K)
%define SP_IOV_CALL     1024            ; the kernel's limit
%define SYS_readv       19
%define SYS_writev      20

section .bss
alignb 8
sp_n:           resq 1                  ; machines; 0: not split
sp_me:          resq 1
tp_row0:        resq 1                  ; the first row of the job (tp_run_rows)
sp_seq:         resq 1
sp_cnt:         resq 1                  ; the exchange: outputs, bytes from one to the next
sp_str:         resq 1
sp_ns:          resq 1                  ; time in sp_gather
sp_bytes:       resq 1                  ; sent
sp_false:       resq 1                  ; the machines, a bit each, that gave the first rows that can't be right, until a known prompt is (prove.inc)
sp_read:        resq 1                  ; CRC-32C of the tokens read so far, with their positions
sp_fd:          resd SP_MAX
sp_hdr:         resb SP_HELLO           ; the message sent (or the greeting: constants.inc)
sp_in:          resb SP_HELLO           ; the message read
sp_iov:         resq 2 * SP_IOV
sp_msg:         resq 7                  ; struct msghdr: name, its length, pieces, how many, 3 more

section .rodata
sp_e_still:     db "error: --split: nothing has moved for a while (--split-wait) between this machine and machine ", 0
sp_e_sum:       db "error: --split: numbers changed on their way from machine ", 0
sp_e_false1:    db "error: --split: machine ", 0
sp_e_false2:    db " gave numbers that aren't finite or are far too large, so it computes wrongly: all start over", 10, 0
sp_e_own:       db "error: --split: numbers of this machine aren't finite or are far too large, for a known prompt too: it computes wrongly, or another one that it took numbers from: all start over", 10, 0
sp_e_all:       db "error: --split: a known prompt gives no finite result either, and not by one machine's numbers alone: all start over", 10, 0
sp_e_end:       db "; the answer cannot be finished", 10, 0
sp_e_lost:      db "error: --split: the connection to machine ", 0
sp_e_lost2:     db " ended, or it is out of step; the answer cannot be finished", 10, 0
sp_e_read:      db "error: --split: other tokens than here, or in other portions, are read by machine ", 0
sp_m_1:         db "[asm-llm] split  : machine ", 0
sp_m_2:         db " of ", 0
sp_m_3:         db ", ", 0
sp_m_4:         db " exchanges, ", 0
sp_m_5:         db " bytes sent, ", 0
sp_m_6:         db " us in them", 10, 0

section .text

; sp_io(edi = machine, esi = SYS_writev or SYS_readv, edx = pieces): sp_iov whole,
; in as many calls as it takes. The end on an error or a closed socket.
sp_io:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15d, edi
    mov     r12d, esi
    mov     r13d, edx                   ; pieces left
    lea     rbx, [rel sp_iov]
    lea     rax, [rel sp_fd]
    mov     r14d, [rax + rdi*4]
.again:
    mov     edi, r14d
    mov     rsi, rbx
    mov     edx, SP_IOV_CALL
    cmp     r13d, edx
    cmovb   edx, r13d
    mov     eax, r12d
    cmp     eax, SYS_writev
    jne     .call
    mov     [rel sp_msg + 16], rsi
    mov     [rel sp_msg + 24], rdx
    lea     rsi, [rel sp_msg]
    mov     edx, MSG_NOSIGNAL
    mov     eax, SYS_sendmsg
.call:
    syscall
    cmp     rax, -4                     ; EINTR
    je      .again
    lea     rsi, [rel sp_e_still]
    cmp     rax, -11                    ; EAGAIN: the limit
    je      sp_end
    test    rax, rax
    jle     sp_lost
.took:
    mov     rcx, [rbx + 8]
    cmp     rax, rcx
    jb      .part
    sub     rax, rcx
    add     rbx, 16
    dec     r13d
    jz      .whole
    test    rax, rax                    ; (a call takes no more than SP_IOV_CALL)
    jnz     .took
    jmp     .again
.whole:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.part:
    add     [rbx], rax
    sub     [rbx + 8], rax
    jmp     .again

; the connection to machine r15d is gone; sp_end: rsi = the line, up to its number
sp_lost:
    lea     rsi, [rel sp_e_lost]
    lea     rbx, [rel sp_e_lost2]
    jmp     sp_end.line
sp_end:
    lea     rbx, [rel sp_e_end]
.line:
    mov     rax, [rel sp_false]         ; it's one other machine that computes wrongly: that is why, whoever went first
    popcnt  rcx, rax
    cmp     ecx, 1
    jne     .plain
    bsf     rcx, rax
    cmp     rcx, [rel sp_me]
    je      .plain
    and     rsp, -16
    call    sp_blame
    jmp     .out
.plain:
    mov     edi, 2
    call    write_cstr
    mov     edi, 2
    lea     esi, [r15 + 1]              ; (people count from 1)
    call    write_u64
    mov     edi, 2
    mov     rsi, rbx
    call    write_cstr
.out:
    mov     edi, 1
    jmp     sys_exit_group

; sp_first(rcx = M, rax = machine) -> rax = its first row. Clobbers rdx
sp_first:
    SP_FIRST [rel sp_n]
    ret

; tp_matmul_q8_0 where the model is split (same arguments)
sp_matmul:
    cmp     rcx, SP_MIN
    jb      ..@tp_matmul_whole
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdx                    ; out
    mov     r12, rcx                    ; M
    mov     rax, [rel sp_me]
    call    sp_first
    mov     r13, rax
    mov     rax, [rel sp_me]
    inc     rax
    call    sp_first
    sub     rax, r13                    ; this machine's rows
    mov     [rel tp_row0], r13
    mov     rcx, rax
    mov     rdx, rbx
    call    ..@tp_matmul_whole
    mov     qword [rel tp_row0], 0
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, [rel q8b_out_stride]
    mov     rcx, [rel q8b_n]
    cmp     rcx, 1
    adc     rcx, 0
    call    sp_gather_at
    pop     r13
    pop     r12
    pop     rbx
    ret

tp_matmul_part:
    sub     rsp, 8
    mov     [rel tp_row0], r9
    call    ..@tp_matmul_whole
    mov     qword [rel tp_row0], 0
    add     rsp, 8
    ret

sp_rows:
    xor     eax, eax
    mov     rdx, rcx
    cmp     qword [rel sp_n], 0
    je      .ret
    cmp     rcx, SP_MIN
    jb      .ret
    push    rbx
    mov     rax, [rel sp_me]
    call    sp_first
    mov     rbx, rax
    mov     rax, [rel sp_me]
    inc     rax
    call    sp_first
    mov     rdx, rax
    sub     rdx, rbx
    mov     rax, rbx
    pop     rbx
.ret:
    ret

; this machine's rows of each output to the others, theirs into it
sp_gather_at:
    cmp     qword [rel sp_n], 0
    je      sp_rows.ret
    cmp     rsi, SP_MIN
    jb      sp_rows.ret
    mov     [rel sp_str], rdx
    mov     [rel sp_cnt], rcx
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    call    sys_clock_ns
    sub     [rel sp_ns], rax
    ; the longest message, the last machine's, decides the order, on every machine alike
    mov     rcx, r13
    mov     rax, [rel sp_n]
    dec     rax
    call    sp_first
    mov     r14, r13
    sub     r14, rax
    imul    r14, [rel sp_cnt]
    shl     r14, 2
    xor     ebx, ebx
    cmp     r14, SP_SMALL
    ja      .pairs
.w:                                     ; short: to all, then from all
    cmp     rbx, [rel sp_me]
    je      .wn
    mov     edi, ebx
    call    sp_send
.wn:
    inc     ebx
    cmp     rbx, [rel sp_n]
    jb      .w
    xor     ebx, ebx
.r:
    cmp     rbx, [rel sp_me]
    je      .rn
    mov     edi, ebx
    call    sp_recv
.rn:
    inc     ebx
    cmp     rbx, [rel sp_n]
    jb      .r
    jmp     .done
.pairs:                                 ; long: pair by pair, in the order (0 1), (0 2), .., (1 2), ..; the lower one
    cmp     rbx, [rel sp_me]            ; of a pair writes first, so nobody waits for a full socket
    je      .pn
    jb      .higher
    mov     edi, ebx
    call    sp_send
    mov     edi, ebx
    call    sp_recv
    jmp     .pn
.higher:
    mov     edi, ebx
    call    sp_recv
    mov     edi, ebx
    call    sp_send
.pn:
    inc     ebx
    cmp     rbx, [rel sp_n]
    jb      .pairs
.done:
    cmp     qword [rel sp_false], 0
    jne     .looked
    call    sp_find
.looked:
    inc     qword [rel sp_seq]
    call    sys_clock_ns
    add     [rel sp_ns], rax
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; sp_find(), in sp_gather_at's registers, when all rows are there: sp_false. What went into this product was right as far as anybody
; can see, as nobody had been found before it, so whose rows aren't has computed them wrongly: not finite, or 2^64 and more, which no
; model's product comes near (from such numbers another machine's next ones would overflow, and it would look like that one's fault).
; Says who it was, and decides nothing about an answer. xmm0-xmm5 clobbered
%define SP_HUGE 0x5F7FFFFF              ; the largest float32 below 2^64
sp_find:
    mov     eax, 0x7FFFFFFF
    movd    xmm4, eax
    pshufd  xmm4, xmm4, 0
    mov     eax, SP_HUGE
    movd    xmm5, eax
    pshufd  xmm5, xmm5, 0
    xor     ebx, ebx
.m:
    mov     eax, ebx
    lea     r9, [rel sp_in]
    call    sp_pieces
    lea     rdi, [rel sp_iov]
    pxor    xmm3, xmm3
.piece:
    dec     edx
    jz      .all
    add     rdi, 16
    mov     rsi, [rdi]
    mov     rcx, [rdi + 8]
    shr     rcx, 2
.v:
    sub     rcx, 8
    jb      .rest
    movdqu  xmm0, [rsi]
    movdqu  xmm1, [rsi + 16]
    pand    xmm0, xmm4
    pand    xmm1, xmm4
    pcmpgtd xmm0, xmm5
    pcmpgtd xmm1, xmm5
    por     xmm3, xmm0
    por     xmm3, xmm1
    add     rsi, 32
    jmp     .v
.rest:
    add     rcx, 8
    jz      .piece
.one:
    movd    xmm0, [rsi]
    pand    xmm0, xmm4
    pcmpgtd xmm0, xmm5
    por     xmm3, xmm0
    add     rsi, 4
    dec     rcx
    jnz     .one
    jmp     .piece
.all:
    pmovmskb eax, xmm3
    test    eax, eax
    jz      .next
    bts     [rel sp_false], rbx
.next:
    inc     ebx
    cmp     rbx, [rel sp_n]
    jb      .m
    ret

; sp_blame(): the line that says who computes wrongly
sp_blame:
    push    rbx
    mov     rax, [rel sp_false]
    lea     rsi, [rel sp_e_all]
    popcnt  rcx, rax
    cmp     ecx, 1
    jne     .say
    bsf     rbx, rax
    lea     rsi, [rel sp_e_own]
    cmp     rbx, [rel sp_me]
    je      .say
    mov     edi, 2
    lea     rsi, [rel sp_e_false1]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rbx + 1]              ; (people count from 1)
    call    write_u64
    lea     rsi, [rel sp_e_false2]
.say:
    mov     edi, 2
    call    write_cstr
    pop     rbx
    ret

; sp_send / sp_recv(edi = machine), in sp_gather_at's registers: r12 = out, r13 = M
sp_send:
    push    rdi
    mov     rax, [rel sp_me]
    lea     r9, [rel sp_hdr]
    call    sp_pieces
    mov     rax, [rel sp_seq]
    shl     rax, 32
    or      rax, r8                     ; bytes below 2^32: a batch of 128 x 2^18 rows
    mov     [rel sp_hdr], rax
    add     [rel sp_bytes], r8
    call    sp_sum
    mov     [rel sp_hdr + 8], rax
    pop     rdi
    mov     esi, SYS_writev
    jmp     sp_io
sp_recv:
    push    rdi
    mov     eax, edi
    lea     r9, [rel sp_in]
    call    sp_pieces
    mov     rax, [rel sp_seq]
    shl     rax, 32
    or      rax, r8
    mov     rcx, [rsp]
    mov     [rsp], rax
    mov     edi, ecx
    push    rcx
    mov     esi, SYS_readv
    call    sp_io
    pop     r15                         ; (sp_lost names it; sp_gather_at has saved r15)
    pop     rax
    cmp     rax, [rel sp_in]
    jne     sp_lost
    lea     rsi, [rel sp_e_read]
    mov     ecx, SP_MARK
    xor     ecx, [rel sp_read]
    cmp     [rel sp_in + 12], ecx
    jne     sp_end
    push    rax
    mov     eax, r15d                   ; (sp_io has moved the pieces' starts)
    lea     r9, [rel sp_in]
    call    sp_pieces
    pop     rax
    call    sp_sum
    lea     rsi, [rel sp_e_sum]
    cmp     eax, [rel sp_in + 8]
    jne     sp_end
    ret

; sp_sum(rax = a header's first 8 bytes, sp_iov, edx = pieces) -> rax = its second: (SP_MARK ^ sp_read) << 32 |
; CRC-32C of those 8 and the rows. Keeps edx. Three sums side by side, a third of a piece each, would be faster; one goes at
; 8 bytes in 3 cycles, and no line is that fast.
sp_sum:
    xor     ecx, ecx
    crc32   rcx, rax
    lea     rdi, [rel sp_iov]
    mov     r10d, edx
.piece:
    dec     r10d
    jz      .out
    add     rdi, 16
    mov     rsi, [rdi]
    mov     r8, [rdi + 8]
    shr     r8, 2                       ; float32 values
    jz      .piece
    shr     r8, 1
    jnc     .pairs
    crc32   ecx, dword [rsi]
    add     rsi, 4
.pairs:
    test    r8, r8
    jz      .piece
.lp:
    crc32   rcx, qword [rsi]
    add     rsi, 8
    dec     r8
    jnz     .lp
    jmp     .piece
.out:
    mov     eax, SP_MARK
    xor     eax, [rel sp_read]
    shl     rax, 32
    or      rax, rcx
    ret

sp_agree:
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    mov     ecx, [rel sp_seq]           ; {the word, sequence number; CRC-32C of these, SP_ASK}
    shl     rcx, 32
    mov     eax, eax
    or      rax, rcx
    inc     qword [rel sp_seq]
    xor     ecx, ecx
    crc32   rcx, rax
    mov     rdx, SP_ASK << 32
    or      rcx, rdx
    mov     [rel sp_hdr], rax
    mov     [rel sp_hdr + 8], rcx
    xor     ebx, ebx
    cmp     qword [rel sp_me], 0
    jne     .ask
.tell:
    inc     ebx
    cmp     rbx, [rel sp_n]
    jae     .told
    mov     edi, ebx
    mov     esi, SYS_writev
    lea     rax, [rel sp_hdr]
    call    .io
    jmp     .tell
.ask:
    xor     edi, edi
    mov     esi, SYS_readv
    lea     rax, [rel sp_in]
    call    .io
    mov     rax, [rel sp_in]
    mov     rcx, rax
    shr     rcx, 32
    lea     edx, [rcx + 1]
    cmp     edx, [rel sp_seq]
    jne     .lost
    xor     ecx, ecx
    crc32   rcx, rax
    mov     rdx, SP_ASK << 32
    or      rcx, rdx
    cmp     rcx, [rel sp_in + 8]
    jne     .lost
    mov     [rel sp_hdr], rax
.told:
    mov     eax, [rel sp_hdr]
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    ret
.lost:
    xor     r15d, r15d                  ; machine 0
    jmp     sp_lost
.io:
    mov     [rel sp_iov], rax
    mov     qword [rel sp_iov + 8], 16
    mov     edx, 1
    jmp     sp_io

sp_least:
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    push    r15
    mov     r12, rax
    call    .second                     ; {the number; CRC-32C of the sequence number and it, SP_WORD}: to all, then from all
    mov     [rel sp_hdr], rax
    mov     [rel sp_hdr + 8], rcx
    xor     ebx, ebx
.w:
    cmp     rbx, [rel sp_me]
    je      .wn
    mov     edi, ebx
    mov     esi, SYS_writev
    lea     rax, [rel sp_hdr]
    call    sp_agree.io
.wn:
    inc     ebx
    cmp     rbx, [rel sp_n]
    jb      .w
    xor     ebx, ebx
.r:
    cmp     rbx, [rel sp_me]
    je      .rn
    mov     edi, ebx
    mov     esi, SYS_readv
    lea     rax, [rel sp_in]
    call    sp_agree.io
    mov     r15d, ebx
    mov     rax, [rel sp_in]
    call    .second
    cmp     rcx, [rel sp_in + 8]
    jne     sp_lost
    cmp     rax, r12
    cmovb   r12, rax
.rn:
    inc     ebx
    cmp     rbx, [rel sp_n]
    jb      .r
    inc     qword [rel sp_seq]
    mov     rax, r12
    pop     r15
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    ret
.second:                                ; rax = a number -> rcx = its message's second half (clobbers rdx)
    mov     ecx, [rel sp_seq]
    crc32   rcx, rax
    mov     rdx, SP_WORD << 32
    or      rcx, rdx
    ret

sp_fed_rows:
    push    rdi
    push    rsi
    push    rdx
    mov     rsi, rdx
    xor     edx, edx
    call    sp_fed
    mov     rdi, [rsp + 8]              ; the positions' halves
    add     rsi, rsi
    call    sp_fed
    pop     rdx
    pop     rsi
    pop     rdi
    ret

sp_fed1:
    push    rax
    push    rcx
    mov     eax, edi
    mov     ecx, [rel sp_read]
    crc32   ecx, eax
    crc32   ecx, esi
    mov     [rel sp_read], ecx
    pop     rcx
    pop     rax
    ret
sp_fed:
    push    rax
    push    rcx
    xor     eax, eax
    mov     ecx, [rel sp_read]
    crc32   ecx, edx
.lp:
    cmp     rax, rsi
    jae     .out
    crc32   ecx, dword [rdi + rax*4]
    inc     rax
    jmp     .lp
.out:
    mov     [rel sp_read], ecx
    pop     rcx
    pop     rax
    ret

; sp_pieces(rax = whose rows, r9 = header) -> sp_iov, edx = pieces, r8 = bytes after the header
sp_pieces:
    mov     r10, rax
    mov     rcx, r13
    call    sp_first
    mov     r11, rax                    ; the first row
    lea     rax, [r10 + 1]
    call    sp_first
    sub     rax, r11
    lea     r10, [rax*4]                ; bytes a token
    lea     rdi, [rel sp_iov]
    mov     [rdi], r9
    mov     qword [rdi + 8], 16
    mov     rcx, [rel sp_cnt]
    mov     edx, 1
    xor     r8d, r8d
    test    r10, r10
    jz      .out
    lea     rax, [r12 + r11*4]
.lp:
    add     rdi, 16
    mov     [rdi], rax
    mov     [rdi + 8], r10
    add     r8, r10
    inc     edx
    add     rax, [rel sp_str]
    dec     rcx
    jnz     .lp
.out:
    ret

sp_report:
    push    rbx
    dec     qword [rel sp_seq]          ; (the greeting was none)
    inc     qword [rel sp_me]           ; (people count from 1)
    mov     rax, [rel sp_ns]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     [rel sp_ns], rax
    lea     rbx, [rel .words]
.lp:
    mov     rsi, [rbx]
    test    rsi, rsi
    jz      .end
    mov     edi, 2
    call    write_cstr
    mov     rax, [rbx + 8]
    test    rax, rax
    jz      .end
    mov     rsi, [rax]
    mov     edi, 2
    call    write_u64
    add     rbx, 16
    jmp     .lp
.end:
    pop     rbx
    ret
section .rodata
align 8
.words:         dq sp_m_1, sp_me, sp_m_2, sp_n, sp_m_3, sp_seq, sp_m_4, sp_bytes, sp_m_5, sp_ns, sp_m_6, 0
section .text
