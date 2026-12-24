; ============================================================================
; tls.asm -- HTTPS between tcp.asm and http.asm, in images built with BM_TLS.
; The protocol is rustls and the crypto is HACL* (x86/baremetal/tls, linked as
; one object). This file gives them memory, random bytes, the time and a way out, and
; carries the bytes:
;
;   T_RX  what TCP received, encrypted  -> tls_step -> TL_TEXT, which http.asm reads
;   tcp_write(text)                     -> tls_write -> T_TX, for TCP to send
;
; Every connection has a pool of memory of its own. Rust can't go on after a fault or
; without memory: such a call ends in tls_abort, which goes back to where tls_guard was
; called. The connection is reset, and its pool starts over. Nothing else is touched:
; the server's settings, which all connections read, are in another pool and don't change.
; All of it runs on the boot core, between two steps of the engine. So no more than TLS_TURNS
; handshakes go on in each round (tls_turn): a signature for each of 32 connections in one
; round would hold up everybody's answers. One alone would be too few: a step can take
; seconds, and 32 clients who come together would wait for 64 of them.
; ============================================================================

%include "bm.inc"

%define TL_CONN         0               ; rustls's connection
%define TL_STATE        8               ; TLS_*
%define TL_TEXT         16              ; TCP_RX_SIZE bytes: the request, TL_TEXT_LEN of it so far
%define TL_TEXT_LEN     24
%define TL_POOL         32
%define TL_EVIDENCE     40              ; tls_evidence has let its request through
%define TL_TURNS        48              ; the turns its handshake has had, up to 2
%define TL_SEEN         56              ; T_RX_LEN after its last turn: only more is a reason for another
%define H_START         T_APP + 8       ; http.asm: from when READ_TIMEOUT_S counts
%define TLS_TURNS       4               ; handshakes in one round, each under 1 ms
%define TL_SHIFT        1               ; a record here is half a TCP record
%define TL_SIZE         64
%if TL_SIZE << TL_SHIFT != T_SIZE
%error "tl_of divides by T_SIZE"
%endif
%if TL_SIZE != 64 || TCP_MAX_CONN & (TCP_MAX_CONN - 1) || TCP_MAX_CONN > 64
%error "tls_turn counts connections in 64s, a power of two of them, and has a bit for each"
%endif
%define TLS_HELLO       1               ; in its handshake
%define TLS_OPEN        2
%define TLS_OVER        3
%ifndef TLS_POOL                        ; (a test makes it too small)
%define TLS_POOL        98304           ; a connection takes 19 KB; an upload one record of 16 KB more
%endif
%define CERT_MAX        1024
%define TLS_OUT         8192            ; a handshake's answer: under 2 KB
%define TLS_MORE        534             ; what a record adds to its text at the most (tls_room)
%define TLS_LAST        2048            ; of T_TX, kept free for tls_bye and an alert
%define EVIDENCE_BURST  5
%define EVIDENCE_NS     10000000000
%define DIED            -2              ; tls_guard: the call ended in tls_abort

; lib.rs: struct Step, and what tls_step returns
%define SP_IN           0
%define SP_IN_LEN       8
%define SP_OUT          16
%define SP_OUT_ROOM     24
%define SP_TEXT         32
%define SP_TEXT_ROOM    40
%define SP_USED         48
%define SP_OUT_LEN      56
%define SP_TEXT_LEN     64
%define SP_SIZE         72
%define STEP_WAIT       0
%define STEP_OPEN       1
%define STEP_ENDED      2
%define STEP_FULL       3

; a block of a pool: its size with this header, and whether it is taken
%define B_SIZE          0               ; 0 = the pool's end
%define B_TAKEN         8
%define B_HEAD          16

; the CPU has to have what Vale's AES-GCM uses: PCLMULQDQ, SSSE3, SSE4.1, MOVBE, AES-NI, AVX
%define NEEDS (1 << 1) | (1 << 9) | (1 << 19) | (1 << 22) | (1 << 25) | (1 << 28)

extern tls_start, tls_certificate, tls_accept, tls_step, tls_write
extern plat_alloc, plat_fatal, plat_unix_time, kputs, kputu
extern k_memcpy, k_memset, tcp_flush, tcp_reset, g_tcbs, g_net_ip, plat_clock_ns

section .text
global tls_turn, tls_evidence, tls_unasked
global tls_key, tls_init, g_tls_info, tls_new, tls_pump, tls_text, tls_tx, tls_bye, tls_forget
global tls_alloc, tls_free, tls_random, tls_time, tls_abort

; tls_key() -> rax = 0, or why there can't be any HTTPS (a text for the console). Makes the
; server's key: new at every start, nowhere but in this VM's memory. Before ExitBootServices,
; as attest.asm measures its public half (g_tls_info). There is no plat_alloc yet, so the
; server's settings live in the image's own memory.
tls_key:
    push    rbx
    mov     eax, 1
    cpuid                               ; rbx is free here
    mov     eax, ecx
    and     eax, NEEDS
    cmp     eax, NEEDS
    lea     rax, [rel s_no_aes]
    jne     .r
    shr     ecx, 30                     ; RDRAND
    and     ecx, 1
    mov     [rel g_tls_rdrand], rcx
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    shr     ebx, 18                     ; RDSEED
    and     ebx, 1
    mov     [rel g_tls_rdseed], rbx
    lea     rax, [rel s_no_random]
    or      rbx, [rel g_tls_rdrand]
    jz      .r
    lea     rdi, [rel g_tls_keep]
    call    pool_use
    lea     rax, [rel tls_start]
    lea     rdi, [rel g_tls_info]
    call    tls_guard
    lea     rcx, [rel s_no_key]
    cmp     rax, DIED
    je      .no
    test    rax, rax
    jz      .no
    mov     [rel g_tls_server], rax
    xor     eax, eax
.r: pop     rbx
    ret
.no:
    mov     rax, rcx
    pop     rbx
    ret

; tls_init(): the certificate, now that the address is known, and every connection's
; buffers. Stops the machine if it can't: it would be open to everybody on the way.
tls_init:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_tls]
    xor     r12d, r12d
.l: mov     edi, TCP_RX_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .no_mem
    mov     [rbx + TL_TEXT], rax
    mov     edi, TLS_POOL
    call    plat_alloc
    test    rax, rax
    jz      .no_mem
    mov     [rbx + TL_POOL], rax
    add     rbx, TL_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONN
    jb      .l

    lea     rax, [rel g_tls_keep]
    mov     [rel g_tls_pool], rax
    mov     rdi, [rel g_tls_server]
    lea     rax, [rel tls_certificate]
    lea     rsi, [rel g_net_ip]
    mov     edx, 1
    lea     rcx, [rel g_tls_cert]
    mov     r8d, CERT_MAX
    call    tls_guard
    cmp     rax, DIED
    je      .failed
    test    rax, rax
    jz      .failed
    mov     r12, rax
    KPUTS   "tls: HTTPS only, TLS 1.3. The certificate, made at this start: "
    mov     rdi, r12
    call    kputu
    KPUTS   ` bytes\n`
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.no_mem:
    lea     rdi, [rel s_no_mem]
    jmp     .fatal
.failed:
    lea     rdi, [rel s_no_key]
.fatal:
    call    plat_fatal

; tl_of(rdi = tcb) -> rax = its record here. Changes nothing else.
tl_of:
    push    rdi
    lea     rax, [rel g_tcbs]
    sub     rdi, rax
    shr     rdi, TL_SHIFT
    lea     rax, [rel g_tls]
    add     rax, rdi
    pop     rdi
    ret

; tls_text(rdi = tcb) -> rax = the request as far as it came, rdx = its length
tls_text:
    call    tl_of
    mov     rdx, [rax + TL_TEXT_LEN]
    mov     rax, [rax + TL_TEXT]
    ret

; ----------------------------------------------------------------------------
; What the library asks for
; ----------------------------------------------------------------------------

; pool_use(rdi = pool): empty it, and take memory from it from now on
pool_use:
    push    rdi
    xor     esi, esi
    mov     edx, TLS_POOL
    call    k_memset                    ; nothing of the last connection stays
    pop     rdi
    mov     qword [rdi + B_SIZE], TLS_POOL - B_HEAD
    mov     qword [rdi + TLS_POOL - B_HEAD + B_TAKEN], 1 ; the end: size 0
    mov     [rel g_tls_pool], rdi
    ret

; tls_alloc(rdi = bytes, rsi = align) -> rax, or 0: the first free block that is
; long enough. Free ones that follow each other become one on the way.
tls_alloc:
    xor     eax, eax
    cmp     rsi, B_HEAD
    ja      .r
    cmp     rdi, TLS_POOL
    ja      .r
    add     rdi, B_HEAD + 15
    and     rdi, -16                    ; the block needed
    mov     rax, [rel g_tls_pool]
.scan:
    mov     r8, [rax + B_SIZE]
    test    r8, r8
    jz      .none
    cmp     qword [rax + B_TAKEN], 0
    jne     .next
.merge:
    lea     r9, [rax + r8]
    cmp     qword [r9 + B_TAKEN], 0
    jne     .fit
    add     r8, [r9 + B_SIZE]
    mov     [rax + B_SIZE], r8
    jmp     .merge
.fit:
    mov     r9, r8
    sub     r9, rdi
    jb      .next
    cmp     r9, 2 * B_HEAD              ; the rest is a block of its own, if it is worth one
    jb      .take
    mov     [rax + B_SIZE], rdi
    lea     r10, [rax + rdi]
    mov     [r10 + B_SIZE], r9
    mov     qword [r10 + B_TAKEN], 0
.take:
    mov     qword [rax + B_TAKEN], 1
    add     rax, B_HEAD
.r: ret
.next:
    add     rax, r8
    jmp     .scan
.none:
    xor     eax, eax
    ret

; tls_free(rdi = block, or 0)
tls_free:
    test    rdi, rdi
    jz      .r
    mov     qword [rdi - B_HEAD + B_TAKEN], 0
.r: ret

; tls_random(rdi = 32 bytes): from RDSEED, or RDRAND if that has nothing for long.
; The 64-bit forms: AMD's Zen 5 can give 0 for the shorter ones and call it random.
; Not 0, nor all ones, nor the same twice: CPUs have given each and called it random.
; No other source: without one of them there is no key and no connection.
tls_random:
    xor     ecx, ecx
    xor     r8d, r8d                    ; the word before
.word:
    xor     edx, edx                    ; tries
    cmp     qword [rel g_tls_rdseed], 0
    je      .rdrand
.seed:
    rdseed  rax
    jnc     .seed_no
    lea     rsi, [rax + 1]
    cmp     rsi, 1                      ; 0 or all ones
    jbe     .seed_no
    cmp     rax, r8
    jne     .have
.seed_no:
    pause
    inc     edx
    cmp     edx, 10000
    jb      .seed
    xor     edx, edx
.rdrand:
    cmp     qword [rel g_tls_rdrand], 0
    je      tls_abort
.rand:
    rdrand  rax
    jnc     .rand_no
    lea     rsi, [rax + 1]
    cmp     rsi, 1
    jbe     .rand_no
    cmp     rax, r8
    jne     .have
.rand_no:
    inc     edx
    cmp     edx, 1000
    jb      .rand
    jmp     tls_abort
.have:
    mov     r8, rax
    mov     [rdi + rcx * 8], rax
    inc     ecx
    cmp     ecx, 4
    jb      .word
    xor     eax, eax
    ret

tls_time:
    jmp     plat_unix_time

; tls_guard(rax = function, its arguments in place) -> rax = what it returns, or DIED
tls_guard:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     [rel g_tls_back], rsp
    call    rax
.back:
    mov     qword [rel g_tls_back], 0
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

tls_abort:
    mov     rsp, [rel g_tls_back]
    test    rsp, rsp
    jz      .lost
    cld
    mov     rax, DIED
    jmp     tls_guard.back
.lost:                                  ; outside a call: can't be
    lea     rsp, [rel g_tls_out + TLS_OUT]
    lea     rdi, [rel s_lost]
    call    plat_fatal

; ----------------------------------------------------------------------------
; A connection
; ----------------------------------------------------------------------------

; tls_new(rdi = tcb): the first look at a connection. -> rax = 0, or 1: no
tls_new:
    push    rbx
    call    tl_of
    mov     rbx, rax
    xor     eax, eax
    mov     [rbx + TL_STATE], rax
    mov     [rbx + TL_TEXT_LEN], rax
    mov     [rbx + TL_EVIDENCE], rax
    mov     [rbx + TL_TURNS], rax
    mov     [rbx + TL_SEEN], rax
    mov     rdi, [rbx + TL_POOL]
    call    pool_use
    lea     rax, [rel tls_accept]
    mov     rdi, [rel g_tls_server]
    call    tls_guard
    cmp     rax, DIED
    je      .no
    mov     [rbx + TL_CONN], rax
    mov     qword [rbx + TL_STATE], TLS_HELLO
    xor     eax, eax
    pop     rbx
    ret
.no:
    mov     eax, 1
    pop     rbx
    ret

; tls_turn(): at the start of a round, the next TLS_TURNS connections after the last one
; whose handshakes have something new to read. (Those that ended are TLS_OVER.)
tls_turn:
    mov     rcx, [rel g_tls_last]
    lea     r8, [rel g_tls]
    lea     r9, [rel g_tcbs]
    xor     r11d, r11d                  ; a bit for each that has its turn
    mov     esi, TLS_TURNS
    mov     r10d, TCP_MAX_CONN
.l: inc     ecx
    and     ecx, TCP_MAX_CONN - 1
    mov     eax, ecx
    shl     eax, 6
    cmp     qword [r8 + rax + TL_STATE], TLS_HELLO
    jne     .n
    mov     rdi, [r8 + rax + TL_SEEN]
    shl     eax, TL_SHIFT
    cmp     dword [r9 + rax + T_STATE], TS_OPEN
    jne     .n
    cmp     [r9 + rax + T_RX_LEN], rdi
    je      .n
    bts     r11, rcx
    mov     [rel g_tls_last], rcx
    dec     esi
    jz      .r
.n: dec     r10d
    jnz     .l
.r: mov     [rel g_tls_turn], r11
    ret

; tls_evidence(rdi = tcb): a request for evidence without a token -> rax = 1: go on, 0: too
; many. EVIDENCE_BURST at once, then one every EVIDENCE_NS, for everybody together: each
; keeps the hardware busy, up to seconds. As evidenceLimit in server/auth.go. A request is
; counted once, however often http.asm looks at it.
tls_evidence:
    push    rbx
    call    tl_of
    mov     rbx, rax
    mov     eax, 1
    cmp     qword [rbx + TL_EVIDENCE], 0
    jne     .r
    call    plat_clock_ns
    mov     r8, rax                     ; now
    mov     r9, [rel g_tls_ev_last]
    mov     r10, EVIDENCE_NS
    test    r9, r9
    jnz     .since
    mov     [rel g_tls_ev_last], r8
    mov     qword [rel g_tls_ev_left], EVIDENCE_BURST
    jmp     .take
.since:
    sub     rax, r9
    xor     edx, edx
    div     r10                         ; as many more as there were intervals
    test    rax, rax
    jz      .take
    mov     rcx, rax
    imul    rcx, r10
    add     [rel g_tls_ev_last], rcx
    add     rax, [rel g_tls_ev_left]
    mov     ecx, EVIDENCE_BURST
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel g_tls_ev_left], rax
.take:
    xor     eax, eax
    cmp     qword [rel g_tls_ev_left], 0
    je      .r
    dec     qword [rel g_tls_ev_left]
    inc     eax
    mov     [rbx + TL_EVIDENCE], rax
.r: pop     rbx
    ret

; tls_unasked(rdi = tcb): it asked in a way that keeps no hardware busy (attest.asm: a bad
; nonce), so it doesn't count
tls_unasked:
    call    tl_of
    xor     ecx, ecx
    cmp     [rax + TL_EVIDENCE], rcx
    je      .r
    mov     [rax + TL_EVIDENCE], rcx
    cmp     qword [rel g_tls_ev_left], EVIDENCE_BURST
    jae     .r
    inc     qword [rel g_tls_ev_left]
.r: ret

; tls_pump(rdi = tcb): what TCP has, as far as it goes. -> rax = 1: there may be
; more of the request (tls_text), 0: not yet, 2: not yet, and not for want of the
; client: its handshake waits for a turn, -1: the connection is over
tls_pump:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    call    tl_of
    mov     r12, rax
    mov     rax, [r12 + TL_STATE]
    cmp     rax, TLS_HELLO
    jb      .over
    cmp     rax, TLS_OVER
    je      .over
    cmp     qword [rbx + T_RX_LEN], 0
    je      .idle
    cmp     rax, TLS_HELLO
    jne     .mine
    mov     rax, [r12 + TL_SEEN]        ; nothing new: it's the client that keeps us waiting
    cmp     [rbx + T_RX_LEN], rax
    je      .idle
    lea     rcx, [rel g_tls]            ; a handshake waits for its turn
    mov     rdx, r12
    sub     rdx, rcx
    shr     rdx, 6
    mov     rcx, [rel g_tls_turn]
    bt      rcx, rdx
    jnc     .later
    cmp     qword [r12 + TL_TURNS], 2
    jae     .mine
    inc     qword [r12 + TL_TURNS]
.mine:
    ; room for all that this call can say: a handshake's answer, or an alert
    mov     eax, TCP_TX_SIZE - TLS_OUT
    cmp     [rbx + T_TX_LEN], rax
    ja      .idle
    mov     rax, [r12 + TL_POOL]
    mov     [rel g_tls_pool], rax
    lea     r13, [rel g_tls_step]
    mov     rax, [rbx + T_RX]
    mov     [r13 + SP_IN], rax
    mov     rax, [rbx + T_RX_LEN]
    mov     [r13 + SP_IN_LEN], rax
    lea     rax, [rel g_tls_out]
    mov     [r13 + SP_OUT], rax
    mov     qword [r13 + SP_OUT_ROOM], TLS_OUT
    mov     rax, [r12 + TL_TEXT]
    add     rax, [r12 + TL_TEXT_LEN]
    mov     [r13 + SP_TEXT], rax
    mov     eax, TCP_RX_SIZE
    sub     rax, [r12 + TL_TEXT_LEN]
    mov     [r13 + SP_TEXT_ROOM], rax
    lea     rax, [rel tls_step]
    mov     rdi, [r12 + TL_CONN]
    mov     rsi, r13
    call    tls_guard
    cmp     rax, DIED
    je      .died
    movsxd  r14, eax
    ; what it took leaves the front of the buffer
    mov     rdx, [rbx + T_RX_LEN]
    mov     rax, [r13 + SP_USED]
    sub     rdx, rax
    mov     [rbx + T_RX_LEN], rdx
    mov     [r12 + TL_SEEN], rdx
    mov     rdi, [rbx + T_RX]
    lea     rsi, [rdi + rax]
    test    rax, rax
    jz      .kept
    call    k_memcpy
.kept:
    mov     rax, [r13 + SP_TEXT_LEN]
    add     [r12 + TL_TEXT_LEN], rax
    mov     rdx, [r13 + SP_OUT_LEN]
    test    rdx, rdx
    jz      .said
    mov     rdi, [rbx + T_TX]
    add     rdi, [rbx + T_TX_LEN]
    lea     rsi, [rel g_tls_out]
    add     [rbx + T_TX_LEN], rdx
    call    k_memcpy
    mov     rdi, rbx
    call    tcp_flush
.said:
    cmp     r14, STEP_WAIT
    jl      .failed
    je      .wait
    mov     qword [r12 + TL_STATE], TLS_OPEN
    cmp     r14, STEP_ENDED
    jne     .text
    or      dword [rbx + T_FLAGS], TF_FIN_RCVD ; as when TCP's other end has closed its side
.text:
    mov     eax, 1
    jmp     .r
.later:                                 ; the client's time begins when it is its turn again.
    cmp     qword [r12 + TL_TURNS], 2   ; Twice, as a handshake takes: not for one that comes
    jae     .idle                       ; byte by byte
    call    plat_clock_ns
    mov     [rbx + H_START], rax
    mov     eax, 2
    jmp     .r
.idle:
    mov     rax, [r12 + TL_STATE]       ; 1 with TLS_OPEN, 0 in the handshake
    dec     rax
    jmp     .r
.wait:
    cmp     qword [rbx + T_RX_LEN], TCP_RAW_SIZE ; full, and no record in it: can't be
    jae     .died
    xor     eax, eax
    jmp     .r
.failed:                                ; the alert is on its way
    mov     qword [r12 + TL_STATE], TLS_OVER
.over:
    mov     rax, -1
    jmp     .r
.died:
    mov     qword [r12 + TL_STATE], TLS_OVER
    mov     rdi, rbx
    call    tcp_reset
    mov     rax, -1
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tls_tx(rdi = tcb, rsi = text, rdx = length) -> rax = bytes taken (maybe 0): what
; tcp_write is in these images. Less than all of it only when T_TX is full.
tls_tx:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     qword [rsp], 0              ; taken
    mov     rbx, rdi
    mov     r13, rsi
    mov     r15, rdx                    ; left
    call    tl_of
    mov     r12, rax
    test    r15, r15
    jz      .full
    test    dword [rbx + T_FLAGS], TF_DEAD
    jnz     .full
    cmp     qword [r12 + TL_STATE], TLS_OPEN
    jne     .fail                       ; nobody to say it to: never in the clear
.record:
    ; as much as fits, with room kept for the last word (tls_bye) and an alert
    mov     r9d, TCP_TX_SIZE - TLS_LAST
    sub     r9, [rbx + T_TX_LEN]
    mov     r14, r9
    sub     r14, 2 * TLS_MORE           ; two records at the most (tls_room)
    jle     .full
    mov     eax, 16384
    cmp     r14, rax
    cmova   r14, rax
    cmp     r14, r15
    cmova   r14, r15
    xor     ecx, ecx
    call    tls_say
    test    rax, rax
    jz      .fail
    add     [rsp], r14
    add     r13, r14
    sub     r15, r14
    jnz     .record
.full:
    cmp     qword [rsp], 0
    je      .r
    mov     rdi, rbx
    call    tcp_flush
    jmp     .r
.fail:
    mov     qword [rsp], 0
    mov     qword [r12 + TL_STATE], TLS_OVER
    mov     rdi, rbx
    call    tcp_reset
.r: mov     rax, [rsp]
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tls_say(rbx = tcb, r12 = its record, r13 = text, r14 = length, ecx = 1: and no more,
; r9 = room): encrypt it behind what T_TX has. -> rax = 0: it failed
tls_say:
    sub     rsp, 8
    mov     rax, [r12 + TL_POOL]
    mov     [rel g_tls_pool], rax
    mov     r8, [rbx + T_TX]
    add     r8, [rbx + T_TX_LEN]
    mov     rdi, [r12 + TL_CONN]
    mov     rsi, r13
    mov     rdx, r14
    lea     rax, [rel tls_write]
    call    tls_guard
    cmp     rax, DIED
    je      .no
    add     [rbx + T_TX_LEN], rax
    add     rsp, 8
    ret
.no:
    xor     eax, eax
    add     rsp, 8
    ret

; tls_bye(rdi = tcb): tcp_close is about to end the connection. Without this
; word the other side can't tell the end of an answer from one that was cut off.
; Then tls_forget.
tls_bye:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    call    tl_of
    mov     r12, rax
    cmp     qword [r12 + TL_STATE], TLS_OPEN
    jne     .r
    test    dword [rbx + T_FLAGS], TF_DEAD
    jnz     .r
    xor     r13d, r13d
    xor     r14d, r14d
    mov     ecx, 1
    mov     r9d, TCP_TX_SIZE
    sub     r9, [rbx + T_TX_LEN]
    call    tls_say
.r: mov     rdi, rbx
    call    tls_forget
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tls_forget(rdi = tcb): the connection is over, and the application is done with it
; (tls_bye, tcp_abort). Its keys go now, not when somebody else takes the place.
tls_forget:
    push    rbx
    call    tl_of
    mov     rbx, rax
    xor     eax, eax
    mov     [rbx + TL_CONN], rax
    cmp     [rbx + TL_STATE], rax       ; never looked at: nothing there
    je      .r
    mov     qword [rbx + TL_STATE], TLS_OVER
    mov     rdi, [rbx + TL_POOL]
    call    pool_use
.r: pop     rbx
    ret

section .rodata
s_no_aes:       db `tls: this CPU lacks AES-NI, PCLMULQDQ, MOVBE or AVX, and HTTPS needs them\n`, 0
s_no_random:    db `tls: this CPU has neither RDSEED nor RDRAND, and HTTPS needs random numbers\n`, 0
s_no_mem:       db `tls: not enough memory\n`, 0
s_no_key:       db `tls: the key or the certificate could not be made\n`, 0
s_lost:         db `tls: a fault outside a call\n`, 0

section .bss
alignb 16
g_tls:          resb TCP_MAX_CONN * TL_SIZE
g_tls_step:     resb SP_SIZE
g_tls_turn:     resq 1                  ; tls_turn: a bit for each connection,
g_tls_last:     resq 1                  ; and the number of the last one
g_tls_ev_last:  resq 1                  ; tls_evidence: when it was last counted up,
g_tls_ev_left:  resq 1                  ; and how many are left
g_tls_server:   resq 1
g_tls_pool:     resq 1                  ; where tls_alloc takes memory from
g_tls_back:     resq 1                  ; tls_guard's stack, 0 outside
g_tls_rdseed:   resq 1
g_tls_rdrand:   resq 1
g_tls_info:     resb TLS_INFO + 5
g_tls_cert:     resb CERT_MAX
alignb 16
g_tls_out:      resb TLS_OUT
g_tls_keep:     resb TLS_POOL           ; the key and the server's settings, for good
