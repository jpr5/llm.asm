; ============================================================================
; echo.asm -- a model-free engine: the smallest implementation of the engine
; interface (docs/BAREMETAL.md), written directly against the platform
; services. It answers with the last message in upper case, 16 bytes per
; "token", one piece per engine_step for each of its slots= requests at
; once. The ids that a receipt is about are made up, and the same for the same
; request: a prompt's are its bytes in upper case, an answer's its pieces' numbers.
; The conversion runs through plat_parallel_for, so booting this
; engine exercises the platform and the core pool without any model.
; Four messages are for the watchdog's test (watchdog.asm): "#hang" never
; ends; "#busy" never ends either, but counts as an engine at work does; "#long"
; is a step of LONG_NS that counts, and then an answer like any other. "#step" waits
; while others run, and once it is alone makes STEPS steps of a second each.
; With logprobs each piece has made-up ones: its own, by its number, and the alternatives
; that are asked for, each the piece again.
; Same behaviour as aarch64/baremetal/engine/echo.s. Build with BM_ENGINE=echo.
; ============================================================================

%include "bm.inc"

%define PIECE           16
%define IDS_AT_ONCE     64
%define CHUNK           256             ; bytes per parallel-for index
%define BUF_SIZE        262144
%define CHECK_N         1000
%define CHECK_WAIT_NS   2000000000      ; how long an index waits for the other cores
%define DEF_SLOTS       4
%define LONG_NS         8000000000
%define BEAT_NS         100000000
%define STEPS           30
; a slot: its request, the upper-cased text, how much of it is out
%define ES_REQ          0
%define ES_LEN          8
%define ES_SENT         16
%define ES_PIECES       24
%define ES_CANCEL       32
%define ES_BUF          40              ; BUF_SIZE bytes
%define ES_SIZE         48

extern g_cfg, k_streq
extern plat_alloc, plat_parallel_for, plat_ncpus, plat_clock_ns, kputs, kputu

%ifdef BM_NITRO
extern efi_slurp, g_fw, g_fw_len
section .rodata
s_fw:           db "GSP.DAT", 0
%endif

section .text
global engine_load, engine_init, engine_info, engine_generate
global engine_keeps, engine_slots, engine_start, engine_cancel, engine_step, engine_beats, engine_lost, engine_open

; engine_load(rdi = plat_env) -> LOAD_WHOLE: no model here; a payload file,
; if there is one, arrives whole in ENV_PAYLOAD as before.
engine_load:
%ifdef BM_NITRO                         ; a test's stand-in for a GPU's firmware
    sub     rsp, 8
    lea     rdi, [rel s_fw]
    call    efi_slurp
    add     rsp, 8
    test    rax, rax
    jle     .r
    mov     [rel g_fw], rax
    mov     [rel g_fw_len], rdx
.r:
%endif
    mov     eax, LOAD_WHOLE
    ret

; engine_init(rdi = plat_env) -> 0. Checks the pool: CHECK_N indices, each
; adding its number to one sum, must give CHECK_N * (CHECK_N - 1) / 2; and
; every worker that took part is counted.
engine_init:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, [rdi + ENV_SLOTS]      ; slots=: requests at once
    mov     eax, DEF_SLOTS
    test    rbx, rbx
    cmovz   rbx, rax
    mov     [rel g_nslots], rbx
    lea     r12, [rel g_es]             ; a buffer for each
.buf:
    mov     edi, BUF_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .fail
    mov     [r12 + ES_BUF], rax
    add     r12, ES_SIZE
    dec     rbx
    jnz     .buf
    mov     qword [rel g_sum], 0
    call    plat_ncpus
    mov     [rel g_check_n], rax
    call    plat_clock_ns
    add     rax, CHECK_WAIT_NS
    mov     [rel g_check_end], rax
    lea     rdi, [rel check_fn]
    xor     esi, esi
    mov     edx, CHECK_N
    call    plat_parallel_for
    cmp     qword [rel g_sum], CHECK_N * (CHECK_N - 1) / 2
    jne     .fail
    KPUTS   "echo: pool check passed, "
    popcnt  rdi, [rel g_workers]
    call    kputu
    KPUTS   " of "
    call    plat_ncpus
    mov     rdi, rax
    call    kputu
    KPUTS   `\x20cores took part\n`
    xor     eax, eax
    jmp     .ret
.fail:
    mov     rax, -1
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; (arg, index, worker); an index is held until every core of the pool has
; taken one (or CHECK_WAIT_NS has passed), so that each core gets some
; however late the host runs it: a fixed wait per index left a vCPU the host
; ran late with none (x2apic=1 under KVM, "3 of 4 cores took part")
check_fn:
    lock add [rel g_sum], rsi
    lock bts qword [rel g_workers], rdx
.w: popcnt  rax, [rel g_workers]
    cmp     rax, [rel g_check_n]
    jae     .r
    pause
    call    plat_clock_ns
    cmp     rax, [rel g_check_end]
    jb      .w
.r: ret

engine_info:
    push    rbx
    mov     rbx, rdi
    lea     rax, [rel s_name]
    mov     [rbx + EI_NAME], rax
    mov     qword [rbx + EI_CTX], BUF_SIZE
    mov     qword [rbx + EI_MAX_TOKENS], 32768
    mov     qword [rbx + EI_THINK], 3   ; the switch changes nothing
    call    plat_ncpus
    mov     [rbx + EI_THREADS], rax
    mov     rax, [rel g_nslots]
    mov     [rbx + EI_SLOTS], rax
    mov     rdi, [rel g_cfg + CFG_ENGINE] ; engine_args=--exact: it gives receipts, as the real one
    test    rdi, rdi                    ; (of token ids that it makes up)
    jz      .r
    lea     rsi, [rel s_exact]
    call    k_streq
    test    rax, rax
    jz      .r
    lea     rax, [rel s_f32]
    mov     [rbx + EI_EXACT], rax
.r: pop     rbx
    ret

; engine_slots() -> rax = requests at once (slots=, default 4)
engine_slots:
    mov     rax, [rel g_nslots]
    ret

; engine_keeps() -> eax 1: the platform's part of it (keep.asm) is tested here; there is nothing to keep
engine_keeps:
    mov     eax, 1
    ret

; engine_start(rdi = gen_req, rsi = slot) -> 0, GEN_BAD_REQUEST,
; GEN_TOO_LONG. The last message is upper-cased into the slot's buffer now;
; engine_step emits it a piece at a time.
engine_start:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     dword [rbx + GR_DONE], 0
    mov     dword [rbx + GR_STATUS], 0
    mov     qword [rbx + GR_ERRMSG], 0
    imul    r14, rsi, ES_SIZE
    lea     rax, [rel g_es]
    add     r14, rax                    ; the slot
    mov     rcx, [rbx + GR_NMSG]
    test    rcx, rcx
    jnz     .have
    mov     eax, GEN_BAD_REQUEST
    jmp     .ret
.have:
    dec     rcx
    imul    rcx, rcx, MSG_SIZE
    add     rcx, [rbx + GR_MSGS]
    mov     r12, [rcx + MSG_TEXT]       ; last message
    mov     r13, [rcx + MSG_LEN]
    cmp     r13, BUF_SIZE
    jbe     .fits
    mov     eax, GEN_TOO_LONG
    jmp     .ret
.fits:
    cmp     r13, 5
    jne     .text
    cmp     byte [r12], '#'
    jne     .text
    mov     eax, [r12 + 1]
    cmp     eax, 'hang'
    je      .hang
    cmp     eax, 'busy'
    je      .busy
    cmp     eax, 'long'
    je      .long
    cmp     eax, 'step'
    je      .steps
    cmp     eax, 'ends'
    jne     .text
    mov     dword [rel g_ended], LOST_ENDED ; the next step finds it
.text:
    mov     [rel g_src], r12
    mov     [rel g_len], r13
    mov     rax, [r14 + ES_BUF]
    mov     [rel g_buf], rax
    lea     rdi, [rel upper_fn]
    xor     esi, esi
    lea     rdx, [r13 + CHUNK - 1]
    shr     rdx, 8
    call    plat_parallel_for
    mov     [r14 + ES_LEN], r13
    xor     eax, eax
    mov     [r14 + ES_SENT], rax
    mov     [r14 + ES_PIECES], rax
    mov     [r14 + ES_CANCEL], rax
    mov     [r14 + ES_REQ], rbx
.ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

.steps:
    mov     [rel g_step_slot], r14
    mov     qword [rel g_steps], STEPS
    jmp     .text
.hang:
    pause
    jmp     .hang
.busy:
    call    beat
    jmp     .busy
.long:
    call    plat_clock_ns
    mov     rcx, LONG_NS
    add     rax, rcx
    mov     [rsp], rax
.lo:call    beat
    cmp     rax, [rsp]
    jb      .lo
    jmp     .text

; beat() -> rax = plat_clock_ns after BEAT_NS more; counts one
beat:
    push    rbx
    call    plat_clock_ns
    lea     rbx, [rax + BEAT_NS]
.l: pause
    call    plat_clock_ns
    cmp     rax, rbx
    jb      .l
    inc     qword [rel g_beats]
    pop     rbx
    ret

; engine_beats() -> rax: moves while a step is under way
engine_beats:
    mov     rax, [rel g_beats]
    ret

; engine_lost() -> eax = 0, or LOST_ENDED after "#ends"
engine_lost:
    mov     eax, [rel g_ended]
    ret

; engine_open(..) -> rax = 0: no chat template here (EI_VOCAB 0: nobody asks)
engine_open:
    xor     eax, eax
    ret

; engine_cancel(rdi = slot)
engine_cancel:
    cmp     rdi, MAX_SLOTS
    jae     .r
    imul    rdi, rdi, ES_SIZE
    lea     rax, [rel g_es]
    mov     qword [rax + rdi + ES_CANCEL], 1
.r: ret

; engine_step() -> rax = 1 while a request runs, 0 when none does: each
; running request gets one piece (or ends: all sent, max_tokens, cancelled,
; or its receiver wants no more)
engine_step:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    lea     r14, [rel g_es]
    xor     r15d, r15d                  ; slot
    mov     qword [rsp], 0              ; still running
    cmp     qword [rel g_steps], 0
    je      .slot
    mov     rax, r14                    ; "#step": is it alone?
    mov     ecx, MAX_SLOTS
.other:
    cmp     rax, [rel g_step_slot]
    je      .o2
    cmp     qword [rax + ES_REQ], 0
    jne     .slot
.o2:add     rax, ES_SIZE
    dec     ecx
    jnz     .other
    dec     qword [rel g_steps]
    mov     r12d, 10
.beats:
    call    beat
    dec     r12d
    jnz     .beats
.slot:
    mov     rbx, [r14 + ES_REQ]
    test    rbx, rbx
    jz      .next
    cmp     qword [rel g_steps], 0
    je      .runs
    mov     qword [rsp], 1
    cmp     r14, [rel g_step_slot]
    je      .next                       ; it waits
.runs:
    cmp     dword [rel g_ended], 0
    jne     .ended
    mov     r12, [r14 + ES_SENT]
    mov     rbp, [r14 + ES_PIECES]
    mov     r13, [r14 + ES_LEN]
    mov     eax, GS_CANCELLED
    cmp     qword [r14 + ES_CANCEL], 0
    jne     .end
    mov     eax, GS_STOP
    cmp     r12, r13
    jae     .end
    mov     eax, GS_LENGTH
    cmp     rbp, [rbx + GR_MAX_TOKENS]
    jae     .end
    test    rbp, rbp
    jnz     .piece
    call    prompt_ids
.piece:
    mov     rdx, r13
    sub     rdx, r12
    mov     eax, PIECE
    cmp     rdx, rax
    cmova   rdx, rax
    add     [r14 + ES_SENT], rdx
    inc     qword [r14 + ES_PIECES]
    cmp     dword [rbx + GR_LP], 0
    je      .send
    push    rdx
    push    rdx
    call    piece_lp
    pop     rdx
    pop     rdx
.send:
    mov     rdi, [rbx + GR_CTX]
    mov     rsi, [r14 + ES_BUF]
    add     rsi, r12
    mov     ecx, ebp                    ; its id
    mov     r8, rsi                     ; as the model wrote it: the same
    mov     r9, rdx
    call    [rbx + GR_EMIT]
    test    rax, rax
    jnz     .cancelled
    mov     qword [rsp], 1
    jmp     .next
.ended:                                 ; as asmllm.asm does when its guest has exited
    mov     dword [rbx + GR_STATUS], -1
    jmp     .over
.cancelled:
    mov     rbp, [r14 + ES_PIECES]
    mov     eax, GS_CANCELLED
.end:
    mov     [rbx + GR_STOP], rax
    mov     [rbx + GR_NPROMPT], r13
    mov     [rbx + GR_NGEN], rbp
    mov     qword [rbx + GR_PREFILL_NS], 0
    mov     qword [rbx + GR_DECODE_NS], 0
    mov     dword [rbx + GR_STATUS], 0
.over:
    mov     dword [rbx + GR_DONE], 1
    mov     qword [r14 + ES_REQ], 0
.next:
    add     r14, ES_SIZE
    inc     r15d
    cmp     r15d, MAX_SLOTS
    jb      .slot
    mov     rax, [rsp]
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; piece_lp(rbx = gen_req, r14 = its slot, r12 = where the piece is, rdx = its bytes, ebp = its number): the piece's
; log-probabilities, a LOGPROBS frame: {f64 its own, u32 n, u32 0, n times {u32 id, u32 bytes, f64, the bytes}}
piece_lp:
    sub     rsp, 8
    mov     r8, rdx
    lea     rdx, [rel g_lpf]
    mov     eax, ebp
    and     eax, 15
    inc     eax
    cvtsi2sd xmm0, eax
    mulsd   xmm0, [rel lp_step]
    movsd   [rdx], xmm0
    mov     r9d, [rbx + GR_LP]
    dec     r9d
    mov     [rdx + 8], r9d
    mov     dword [rdx + 12], 0
    lea     rdi, [rdx + 16]
    xor     r10d, r10d
.alt:
    cmp     r10d, r9d
    jae     .told
    inc     r10d
    cvtsi2sd xmm0, r10d
    mulsd   xmm0, [rel lp_step]
    mov     [rdi], r10d
    mov     [rdi + 4], r8d
    movsd   [rdi + 8], xmm0
    add     rdi, 16
    mov     rsi, [r14 + ES_BUF]
    add     rsi, r12
    mov     ecx, r8d
    rep movsb
    jmp     .alt
.told:
    mov     rcx, rdi
    sub     rcx, rdx
    mov     rdi, [rbx + GR_CTX]
    mov     esi, WT_LOGPROBS
    call    [rbx + GR_RESULT]
    add     rsp, 8
    ret

; prompt_ids(rbx = gen_req, r14 = its slot): the prompt's ids, if the request wants them
prompt_ids:
    push    r12
    push    r13
    sub     rsp, IDS_AT_ONCE * 4 + 8
    test    qword [rbx + GR_FLAGS], GRF_PROMPT
    jz      .r
    xor     r12d, r12d
.some:
    mov     r13, [r14 + ES_LEN]
    sub     r13, r12
    jz      .r
    mov     eax, IDS_AT_ONCE
    cmp     r13, rax
    cmova   r13, rax
    mov     rsi, [r14 + ES_BUF]
    add     rsi, r12
    xor     ecx, ecx
.id:
    movzx   eax, byte [rsi + rcx]
    mov     [rsp + rcx * 4], eax
    inc     ecx
    cmp     ecx, r13d
    jb      .id
    add     r12, r13
    mov     rdi, [rbx + GR_CTX]
    mov     esi, WT_PROMPT
    mov     rdx, rsp
    shl     ecx, 2
    call    [rbx + GR_RESULT]
    jmp     .some
.r: add     rsp, IDS_AT_ONCE * 4 + 8
    pop     r13
    pop     r12
    ret

; engine_generate(rdi = gen_req) -> GEN_*: one request in slot 0, to its end
; (the console); GR_POLL between pieces, nonzero cancels
engine_generate:
    push    rbx
    mov     rbx, rdi
    xor     esi, esi
    call    engine_start
    test    rax, rax
    jnz     .ret
.l: cmp     dword [rbx + GR_DONE], 0
    jne     .ok
    mov     rax, [rbx + GR_POLL]
    test    rax, rax
    jz      .step
    mov     rdi, [rbx + GR_CTX]
    call    rax
    test    rax, rax
    jz      .step
    xor     edi, edi
    call    engine_cancel
.step:
    call    engine_step
    jmp     .l
.ok:
    xor     eax, eax
.ret:
    pop     rbx
    ret

; (arg, index, worker): upper-case CHUNK bytes of the source into the buffer
upper_fn:
    mov     r8, [rel g_src]
    mov     r9, [rel g_len]
    mov     r10, [rel g_buf]
    mov     rcx, rsi
    shl     rcx, 8
    lea     rdx, [rcx + CHUNK]
    cmp     rdx, r9
    cmova   rdx, r9
.l: cmp     rcx, rdx
    jae     .e
    movzx   eax, byte [r8 + rcx]
    lea     esi, [rax - 'a']
    cmp     esi, 25
    ja      .s
    sub     eax, 32
.s: mov     [r10 + rcx], al
    inc     rcx
    jmp     .l
.e: ret

section .rodata
s_exact:        db "--exact", 0
s_f32:          db "f32", 0
s_name: db "echo", 0
align 8, db 0
lp_step:        dq -0.125

section .bss
alignb 8
g_buf:  resq 1
global g_workers
g_workers: resq 1                       ; bit per worker id that ran a piece
g_sum:  resq 1
g_check_n: resq 1                       ; cores in the pool check
g_check_end: resq 1                     ; plat_clock_ns deadline of its wait
g_src:  resq 1
g_len:  resq 1
g_nslots: resq 1
g_beats: resq 1
g_steps:        resq 1                  ; "#step": how many are left, and whose they are
g_step_slot:    resq 1
g_ended: resq 1                         ; "#ends": the engine is gone
g_es:   resb MAX_SLOTS * ES_SIZE
g_lpf:  resb 16 + 20 * (16 + PIECE)     ; piece_lp's: 20 alternatives at most (api.asm)
