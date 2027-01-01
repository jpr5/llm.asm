; ============================================================================
; main.asm -- what the machine does once the platform is up: start the
; engine, then serve HTTP. Without a network it says why and ends as onexit=
; says. An image that one builds for oneself (BM_PROMPT: the Makefile's without
; HTTPS) has a prompt at the serial console instead, for that and mode=console.
; Talks to the payload only through the engine interface (docs/BAREMETAL.md).
; The x86 counterpart of aarch64/baremetal/platform/main.s. Server mode
; brings the network card up (net.asm) and serves HTTP (http.asm). Before serving,
; md_token settles the bearer token (metadata.asm).
; ============================================================================

%include "bm.inc"

%ifdef BM_PROMPT
extern con_readline, g_power_console
%endif
%define LINE_MAX        4096
%define NO_NET_EXIT     4               ; [exit 4]: no network

extern tcp_cap_note, keep_note
extern net_start, http_serve, md_token, power_poll, power_expired
extern kputs, kputu, kputx, kwrite, kputc, plat_exit, plat_ncpus, plat_mem_total
extern g_mem_used, g_mem_want, plat_keep, plat_keep_back, plat_fatal
extern boot_mark, boot_mem_mark, boot_print, k_strlen, k_atou
extern engine_init, engine_info, engine_generate, g_st_pack, g_st_taken
%ifdef ENGINE_LATE
; The GPU image (scripts/gpu/bm.sh): a server starts the network and reads the
; cloud's user data before engine_init, so that TIE_EXACT there chooses the
; mode the engine starts in (g_exact_ask, gpu/bm/engine.asm).
extern g_md_exact, g_exact_ask
%ifndef BM_CVM                          ; (a confidential card's evidence, google.asm, has no place for what steers a model:
%if STEERING
%define GPU_STEER                       ; that image stops at steer=)
extern g_steer, g_steer_choice, g_steer_of, engine_steer, st_size, st_block
%endif
%macro KP_NOTE 0-1+
%endmacro
%macro KP_RULE 2
%xdefine %1 %2
%endmacro
%include "steer_rules.inc"
%endif
%endif
%ifdef BM_SELFTEST
extern selftest_run
%endif
extern g_cfg, g_payload, g_payload_len, g_load, g_mmu_fw, g_x2apic, g_tsc_hz, g_nx, k_streq

%ifdef BM_PAGER
extern g_ple_mem, g_ple_len
%endif
section .text
global plat_main, env_fill, cfg_num, g_engine_info, g_unprot, g_allow_unprot

; ----------------------------------------------------------------------------
; Memory protection, as on ARM (main.s): without page tables of our own
; (mmu.asm found no memory for them) or without NX (data executable), the
; image refuses to serve unless TIE_ALLOW_UNPROTECTED_MEMORY=1 is in the cloud's
; user data (metadata.asm; any other value there refuses), else
; allow_unprotected_memory=1 in LLM.CFG. Allowed, it serves with a warning, and
; /readyz names what is missing.
; ----------------------------------------------------------------------------

%ifdef GPU_STEER
; gpu_steer(): steer= of LLM.CFG for the GPU engine: the list in that file (steer.asm), and who says what a request gets of it
gpu_steer:
    mov     rcx, [rel g_st_pack]
    test    rcx, rcx
    jz      .r
    mov     rax, [rcx + SK_LIST]
    add     rax, rcx
    mov     [rel g_steer], rax
    mov     rax, [rcx + SK_LIST_LEN]
    mov     [rel g_steer + 8], rax
    mov     dword [rel g_steer_choice], 1
    lea     rax, [rel .of]
    mov     [rel g_steer_of], rax
.r: ret
.of:                                    ; (rbx = request) -> eax = 0, or not: refused
    sub     rsp, 8
    mov     rdi, rbx
    call    st_size
    xor     esi, esi                    ; no file
    test    eax, eax
    jz      .set
    lea     rdi, [rel g_st_block]
    mov     rsi, rbx
    call    st_block                    ; the strengths, how many, the file (steer_rules.inc)
    mov     esi, [rax - 4]
    mov     ecx, [rax - 8]
    lea     rdx, [rel g_st_block]
.set:
    mov     edi, -1
    call    engine_steer
    add     rsp, 8
    ret
%endif

; prot_note(): what is missing, in g_unprot (0: nothing)
prot_note:
    sub     rsp, 8
    xor     eax, eax
    lea     rcx, [rel s_no_pt_nx]
    lea     rdx, [rel s_no_pt]
    cmp     qword [rel g_nx], 0
    cmove   rdx, rcx
    cmp     qword [rel g_mmu_fw], 0
    cmovne  rax, rdx
    lea     rcx, [rel s_no_nx]
    jne     .set
    cmp     qword [rel g_nx], 0
    cmove   rax, rcx
.set:
    mov     [rel g_unprot], rax
    test    rax, rax
    jz      .r
    KPUTS   "warning: no memory protection ("
    mov     rdi, [rel g_unprot]
    call    kputs
    KPUTS   `): the image will not serve unless TIE_ALLOW_UNPROTECTED_MEMORY=1\n`
.r: add     rsp, 8
    ret

; prot_gate(): returns if protected or allowed, otherwise refuses and stops
prot_gate:
    push    rbx
    mov     rbx, [rel g_unprot]
    test    rbx, rbx
    jz      .ok
    mov     rax, [rel g_allow_unprot]   ; from the user data: 1 allowed, 2 not
    test    rax, rax
    jnz     .have
    mov     eax, 2
    mov     rdi, [rel g_cfg + CFG_UNPROT]
    test    rdi, rdi
    jz      .have
    lea     rsi, [rel s_one]
    call    k_streq
    test    rax, rax
    mov     eax, 2
    jz      .have
    mov     eax, 1
.have:
    cmp     eax, 1
    jne     .refuse
    KPUTS   `\n**********************************************************************\n`
    KPUTS   "WARNING: SERVING WITHOUT MEMORY PROTECTION ("
    mov     rdi, rbx
    call    kputs
    KPUTS   `)\nTIE_ALLOW_UNPROTECTED_MEMORY is set: a memory-safety bug in the request path\n`
    KPUTS   `can take over the machine. /readyz reports it.\n`
    KPUTS   `**********************************************************************\n`
.ok:
    pop     rbx
    ret
.refuse:
    KPUTS   "error: refusing to serve without memory protection ("
    mov     rdi, rbx
    call    kputs
    KPUTS   `); TIE_ALLOW_UNPROTECTED_MEMORY=1 in the user data or allow_unprotected_memory=1 in LLM.CFG overrides\n`
    mov     edi, 3
    jmp     plat_exit

; mem_note(rdi = the allocation there was no room for, or 0): after a failed
; start, what was missing, with what the server has to have beside the engine
; (g_mem_kept). The weights are one allocation, and memory below and above
; 4 GiB are two pieces.
mem_note:
    test    rdi, rdi
    jz      .r
    push    rbx
    mov     rbx, rdi
    KPUTS   "memory: at least "
    mov     rdi, [rel g_mem_used]
    add     rdi, [rel g_mem_kept]
    lea     rdi, [rdi + rbx + 0xFFFFF]
    call    .mib
    KPUTS   " MiB needed, "
    call    plat_mem_total
    mov     rdi, rax
    call    .mib
    KPUTS   " MiB there; no room for "
    lea     rdi, [rbx + 0xFFFFF]
    shr     rdi, 20
    call    kputu
    KPUTS   ` MiB in one piece\n`
    pop     rbx
.r: ret
.mib:                                   ; with the model's
    add     rdi, [rel g_payload_len]
    add     rdi, [rel g_load + LOAD_MEM]
    shr     rdi, 20
    jmp     kputu

; plat_no_mem(rdi = message): the server has no room for something that it can't
; do without: the figures, and the machine stops
global plat_no_mem, g_mem_kept
plat_no_mem:
    and     rsp, -16
    push    rdi
    push    rdi
    mov     qword [rel g_mem_kept], 0
    mov     rdi, [rel g_mem_want]
    call    mem_note
    pop     rdi
    pop     rdi
    jmp     plat_fatal

plat_main:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    KPUTS   "platform: x86-64, "
    call    plat_ncpus
    mov     rdi, rax
    call    kputu
    KPUTS   " cpus, "
    call    plat_mem_total
    shr     rax, 20
    mov     rdi, rax
    call    kputu
    KPUTS   " MiB free, payload "
    mov     rdi, [rel g_payload_len]
    call    kputu
    KPUTS   " bytes at "                ; (efi_alloc_high: above 4 GiB where it fits)
    mov     rdi, [rel g_payload]
    call    kputx
    KPUTS   ", loaded "
    mov     rdi, [rel g_load + LOAD_MEM]
    call    kputu
    KPUTS   " bytes (at most "           ; (while the load step ran)
    mov     rdi, [rel g_load + LOAD_PEAK]
    call    kputu
    KPUTS   `)\n`
    call    prot_note
    lea     r12, [rel g_cfg]
%ifdef BM_SELFTEST
    mov     rdi, [r12 + CFG_SELFTEST]
    test    rdi, rdi
    jz      .no_st
    call    selftest_run
.no_st:
%endif
    lea     r13, [rel g_env]            ; filled before engine_load (env_fill)
    mov     rax, [rel g_payload]
    mov     [r13 + ENV_PAYLOAD], rax
    mov     rax, [rel g_payload_len]
    mov     [r13 + ENV_PAYLOAD_LEN], rax
%ifdef BM_PAGER
    mov     rax, [rel g_ple_mem]
    mov     [r13 + ENV_PLE], rax
    mov     rax, [rel g_ple_len]
    mov     [r13 + ENV_PLE_LEN], rax
%endif
    xor     eax, eax                    ; the load step is over
    mov     [r13 + ENV_READ], rax
    mov     [r13 + ENV_ALLOC], rax
    mov     [r13 + ENV_FREE], rax
    cmp     qword [rel g_load + LOAD_FAILED], 0
    je      .init
    mov     rdi, [r13 + ENV_ERRMSG]     ; said on the firmware's console already
    test    rdi, rdi
    jz      .lf
    call    kputs
.lf:
    cmp     qword [rel g_load + LOAD_FAILED], LOAD_FAILED_CHECK
    jne     .lfe
    KPUTS   `model check failed\n`
    jmp     .lfx
.lfe:
    cmp     qword [rel g_load + LOAD_FAILED], LOAD_FAILED_CFG
    je      .lfx
    mov     rdi, [rel g_load + LOAD_WANT]
    call    mem_note
    KPUTS   `engine_load failed\n`
.lfx:
    mov     edi, 2
    call    plat_exit
.init:
%ifdef ENGINE_LATE
    mov     qword [rel g_net_up], 0
    mov     rax, [r12 + CFG_MODE]
    cmp     byte [rax], 's'
    jne     .late
    call    net_start
    test    rax, rax
    jnz     .late                       ; said and handled after engine_init
    mov     qword [rel g_net_up], 1
    call    md_token                    ; TIE_API_KEY and TIE_EXACT from the user data
    mov     eax, [rel g_md_exact]
    mov     [rel g_exact_ask], eax
.late:
%endif
    mov     edi, MEM_ENGINE0
    call    boot_mem_mark
    mov     rdi, [r13 + ENV_SLOTS]      ; what the server needs after the engine has
    mov     edx, BM_DEF_SLOTS           ; started stays out of its reach: answer buffers
    test    rdi, rdi                    ; for the slots asked for, connections, a margin
    cmovz   rdi, rdx
    imul    rdi, rdi, MEM_PER_SLOT
    add     rdi, MEM_SPARE
    mov     [rel g_mem_kept], rdi
    call    plat_keep
    mov     rdi, r13
%ifdef GPU_STEER
    call    gpu_steer
%endif
    call    engine_init
    mov     r14, rax
    call    plat_keep_back
    mov     edi, MEM_ENGINE1
    call    boot_mem_mark
    mov     edi, BOOT_ENGINE
    call    boot_mark
    test    r14, r14
    jz      .info
    mov     rdi, [rel g_mem_want]
    call    mem_note
    KPUTS   `engine_init failed\n`
    mov     edi, 2
    call    plat_exit
.info:
%ifdef GPU_STEER
    cmp     qword [rel g_steer], 0      ; its runtime has checked the list and has it on the card, or this start had ended
    setne   [rel g_st_taken]
%endif
    cmp     qword [rel g_st_pack], 0    ; steer=, and an engine that hasn't taken it: it never runs without its steering
    je      .steered
    cmp     qword [rel g_st_taken], 0
    jne     .steered
    KPUTS   `error: steer= in LLM.CFG: the engine of this image has no steering\n`
    mov     edi, 2
    call    plat_exit
.steered:
    lea     r14, [rel g_engine_info]
    mov     rdi, r14
    call    engine_info
    mov     rax, [r12 + CFG_NAME]       ; model_name= overrides the model id
    test    rax, rax
    jz      .say
    mov     [r14 + EI_NAME], rax
.say:
    KPUTS   "engine: "
    mov     rdi, [r14 + EI_NAME]
    call    kputs
    KPUTS   ", context "
    mov     rdi, [r14 + EI_CTX]
    call    kputu
    KPUTS   ", threads "
    mov     rdi, [r14 + EI_THREADS]
    call    kputu
    KPUTS   `\n`

    mov     rax, [r12 + CFG_MODE]
    cmp     byte [rax], 's'
    jne     .console
%ifdef ENGINE_LATE
    cmp     qword [rel g_net_up], 0
    je      .no_net
%else
    call    net_start
    test    rax, rax
    jnz     .no_net
    call    md_token                    ; TIE_API_KEY from the cloud's user data
%endif
    call    prot_gate
    call    tcp_cap_note                ; the TCP per-peer cap (tcp.asm)
    call    keep_note                   ; for whom prompts are kept (keep.asm)
%ifdef BM_PROMPT
    mov     qword [rel g_power_console], 1 ; Ctrl-D asks for a stop
%endif
    call    http_serve                  ; does not return
.no_net:
%ifndef BM_PROMPT
    KPUTS   `no network: an image that only answers over the network has nothing left to do\n`
    xor     edi, edi
    call    boot_print
    mov     edi, NO_NET_EXIT
    call    plat_exit
.console:
    KPUTS   `error: mode=console: this image has no prompt at the serial console\n`
    mov     edi, 2
    call    plat_exit
%else
    KPUTS   `no network: serial console\n`
    xor     edi, edi
    call    boot_print

.console:
    call    prot_gate
    lea     r14, [rel g_req]
    lea     r15, [rel g_msg]
    mov     qword [r14 + GR_NMSG], 1
    mov     [r14 + GR_MSGS], r15
    mov     qword [r15 + MSG_ROLE], ROLE_USER
    mov     rdi, [r12 + CFG_MAXTOK]
    call    cfg_num
    test    rax, rax
    jnz     .mt
    mov     eax, 128
.mt:
    mov     [r14 + GR_MAX_TOKENS], rax
    mov     dword [r14 + GR_TEMP], 0    ; temperature 0, top_p 0.95
    mov     dword [r14 + GR_TOP_P], 0x3F733333
    mov     qword [r14 + GR_SEED], 42
    mov     qword [r14 + GR_FLAGS], 0
    lea     rax, [rel console_poll]
    mov     [r14 + GR_POLL], rax
    mov     qword [r14 + GR_CTX], 0
    mov     rbx, [r12 + CFG_PROMPT]
    test    rbx, rbx
    jz      .repl
    ; one prompt, raw bytes between two marker lines, then exit
    mov     rdi, rbx
    call    k_strlen
    mov     [r15 + MSG_TEXT], rbx
    mov     [r15 + MSG_LEN], rax
    lea     rax, [rel emit_raw]
    mov     [r14 + GR_EMIT], rax
    KPUTS   `[generate]\n`
    mov     rdi, r14
    call    engine_generate
    mov     rbx, rax
    call    print_done
    mov     rdi, rbx
    call    plat_exit

.repl:
    lea     rax, [rel emit_text]
    mov     [r14 + GR_EMIT], rax
    KPUTS   `one prompt per line, Ctrl-D to stop\n`
.prompt:
    KPUTS   "> "
    lea     rdi, [rel g_line]
    mov     esi, LINE_MAX
    call    con_readline
    test    rax, rax
    js      .eof
    jz      .prompt
    lea     rcx, [rel g_line]
    mov     [r15 + MSG_TEXT], rcx
    mov     [r15 + MSG_LEN], rax
    mov     rdi, r14
    call    engine_generate
    mov     rbx, rax
    call    print_done
    test    rbx, rbx
    jns     .prompt
.eof:
    xor     edi, edi
    call    plat_exit

; "[done status=S stop=R prompt=P completion=C]"; rbx = status, r14 = request
print_done:
    sub     rsp, 8
    KPUTS   `\n[done status=`
    mov     rdi, rbx
    test    rbx, rbx
    jns     .pos
    KPUTS   "-"
    mov     rdi, rbx
    neg     rdi
.pos:
    call    kputu
    KPUTS   " stop="
    mov     rdi, [r14 + GR_STOP]
    call    kputu
    KPUTS   " prompt="
    mov     rdi, [r14 + GR_NPROMPT]
    call    kputu
    KPUTS   " completion="
    mov     rdi, [r14 + GR_NGEN]
    call    kputu
    KPUTS   `]\n`
    test    rbx, rbx                    ; refused: why
    jle     .r
    cmp     qword [r14 + GR_ERRMSG], 0
    je      .r
    KPUTS   "error: "
    mov     rdi, [r14 + GR_ERRMSG]
    call    kputs
    KPUTS   `\n`
.r: add     rsp, 8
    ret

; poll callback of the console: a stop request cuts the answer short after
; stop_ms
console_poll:
    sub     rsp, 8
    call    power_poll
    test    rax, rax
    jz      .r
    call    power_expired
.r: add     rsp, 8
    ret

; emit callbacks of the console: (ctx, bytes, n) -> 0
emit_raw:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rsi
    lea     r12, [rsi + rdx]
.l: cmp     rbx, r12
    jae     .e
    movzx   edi, byte [rbx]
    inc     rbx
    call    kputc
    jmp     .l
.e: xor     eax, eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
emit_text:
    sub     rsp, 8
    mov     rdi, rsi
    mov     rsi, rdx
    call    kwrite
    xor     eax, eax
    add     rsp, 8
    ret
%endif

; env_fill() -> rax = g_env with what LLM.CFG says (name, threads, context,
; engine options). Called by efi.asm before engine_load.
env_fill:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_cfg]
    lea     r12, [rel g_env]
    mov     rax, [rbx + CFG_MODEL]
    mov     [r12 + ENV_NAME], rax
    mov     rdi, [rbx + CFG_THREADS]
    call    cfg_num
    mov     [r12 + ENV_THREADS], rax
    mov     rdi, [rbx + CFG_CTX]
    call    cfg_num
    mov     [r12 + ENV_CTX], rax
    mov     rax, [rbx + CFG_ENGINE]
    mov     [r12 + ENV_OPTIONS], rax
    mov     rdi, [rbx + CFG_SLOTS]
    call    cfg_num
    mov     ecx, MAX_SLOTS
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [r12 + ENV_SLOTS], rax
    mov     rax, r12
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; cfg_num(rdi = decimal string or 0) -> rax = value (0 if absent)
cfg_num:
    xor     eax, eax
    test    rdi, rdi
    jz      .r
    jmp     k_atou
.r: ret

section .rodata
s_no_pt:        db "no page tables", 0
s_no_nx:        db "no NX", 0
s_no_pt_nx:     db "no page tables, no NX", 0
s_one:          db "1", 0

section .bss
%ifdef GPU_STEER
alignb 16
g_st_block:     resb 4095 * 4 + 12      ; (a file's directions at most: steer.asm)
%endif
alignb 8
g_mem_kept:     resq 1                  ; what the server has to have beside the engine
g_unprot:       resq 1                  ; what memory protection is missing (text), 0: none
g_allow_unprot: resq 1                  ; TIE_ALLOW_UNPROTECTED_MEMORY in the user data: 1 = "1", 2 = other
%ifdef ENGINE_LATE
g_net_up:       resq 1
%endif
alignb 16
g_engine_info:  resb EI_SIZE
%ifdef BM_PROMPT
g_msg:          resb MSG_SIZE
g_line:         resb LINE_MAX
%endif

; what says which function runs next: in front of every buffer (link.ld)
section .bss.front nobits alloc noexec write align=64
alignb 64
g_req:          resb GR_SIZE
g_env:          resb ENV_SIZE
