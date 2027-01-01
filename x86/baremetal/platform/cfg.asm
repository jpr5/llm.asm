; ============================================================================
; cfg.asm -- \LLM.CFG: "key=value" lines, '#' comments. Values stay in the
; file buffer (NUL-terminated in place); g_cfg holds one pointer per known
; key. The keys and their meaning are those of aarch64/baremetal/platform/
; cfg.s (docs/BAREMETAL.md, "LLM.CFG"), plus two of this platform:
;
;   clock=auto|cpuid|hv|hpet|pmtimer|pit   where the TSC frequency comes
;                         from (clock.asm); auto takes the first that works
;   x2apic=1              switch the local APIC to x2APIC mode before the
;                         other cores are started (tests the x2APIC path on
;                         machines whose firmware leaves xAPIC mode on)
; ============================================================================

%include "bm.inc"

extern k_streq, k_strlen

section .text
global cfg_parse, cfg_defaults, cfg_check, cfg_keep, keep_word, cfg_keys

; cfg_parse(rdi = buffer, rsi = length); the buffer has room for one more byte
cfg_parse:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi                    ; cursor
    lea     r12, [rdi + rsi]            ; end
    mov     byte [r12], 0
    mov     qword [rel g_cfg_odd], 0
.line:
    cmp     rbx, r12
    jae     .done
    mov     r13, rbx                    ; line start
.eol:
    cmp     rbx, r12
    jae     .eol_found
    mov     al, [rbx]
    cmp     al, 10
    je      .eol_found
    cmp     al, 13
    je      .eol_found
    inc     rbx
    jmp     .eol
.eol_found:
    cmp     rbx, r12
    jae     .term_done
    mov     byte [rbx], 0
    inc     rbx
.term_done:
    mov     al, [r13]
    test    al, al
    jz      .line
    cmp     al, '#'
    je      .line
    mov     r14, r13                    ; find '='
.eq:
    mov     al, [r14]
    test    al, al
    jz      .line
    cmp     al, '='
    je      .eq_found
    inc     r14
    jmp     .eq
.eq_found:
    mov     byte [r14], 0
    inc     r14                         ; r13 = key, r14 = value
    lea     r15, [rel cfg_keys]
    xor     ebp, ebp
.key:
    cmp     ebp, CFG_COUNT
    jae     .odd
    mov     rdi, r13
    mov     rsi, r15
    call    k_streq
    test    eax, eax
    jnz     .hit
    mov     rdi, r15
    call    k_strlen
    lea     r15, [r15 + rax + 1]
    inc     ebp
    jmp     .key
.hit:
    lea     rax, [rel g_cfg]
    mov     [rax + rbp * 8], r14
    jmp     .line
.odd:
    cmp     qword [rel g_cfg_odd], 0
    jne     .line
    mov     [rel g_cfg_odd], r13        ; cfg_check says it
    jmp     .line
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

cfg_defaults:
    lea     rcx, [rel g_cfg]
    cmp     qword [rcx + CFG_MODEL], 0
    jne     .m
    lea     rax, [rel s_def_model]
    mov     [rcx + CFG_MODEL], rax
.m: cmp     qword [rcx + CFG_MODE], 0
    jne     .p
    lea     rax, [rel s_def_mode]
    mov     [rcx + CFG_MODE], rax
.p: cmp     qword [rcx + CFG_PORT], 0
    jne     .r
    lea     rax, [rel s_def_port]
    mov     [rcx + CFG_PORT], rax
.r: ret

; cfg_check() -> rax = 0, or the message (NUL-terminated): a key that takes a number has something else, "8k" for
; example, which k_atou would read as 8. Digits are a number, up to 18 of them; "auto" is the engine's or the
; platform's own choice where 0 is that (cfg_nums). Or: a key that no image has, a misspelled api_key= for example, without
; which everybody would be served; its name alone is said, the value can be a secret. watchdog= and tcp_peer_conns= say so themselves and keep their default.
cfg_check:
    push    rbx
    push    r12
    push    r13
    mov     r13, [rel g_cfg_odd]
    test    r13, r13
    jz      .known
    lea     rdi, [rel cfg_msg]
    lea     rsi, [rel s_odd]
    mov     ecx, 64
    call    put
    mov     rsi, r13
    mov     ecx, 64
    call    put
    lea     rsi, [rel s_odd_end]
    mov     ecx, 64
    call    put
    lea     rax, [rel cfg_msg]
    jmp     .r
.known:
    lea     rbx, [rel cfg_nums]
.key:
    movzx   r12d, byte [rbx]            ; the key's place
    cmp     r12d, 0xFF
    je      .ok
    lea     rax, [rel g_cfg]
    mov     r13, [rax + r12 * 8]
    test    r13, r13
    jz      .next
    cmp     byte [rbx + 1], 1
    jne     .digits
    cmp     dword [r13], 'auto'
    jne     .digits
    cmp     byte [r13 + 4], 0
    je      .next
.digits:
    xor     ecx, ecx
    xor     edx, edx                    ; its value
.d: movzx   eax, byte [r13 + rcx]
    test    eax, eax
    jz      .end
    sub     eax, '0'
    cmp     eax, 9
    ja      .bad
    lea     rdx, [rdx + rdx * 4]
    lea     rdx, [rax + rdx * 2]
    inc     ecx
    cmp     ecx, 18
    jbe     .d
    jmp     .bad
.end:
    test    ecx, ecx
    jz      .bad                        ; nothing after the =
    cmp     byte [rbx + 1], 3
    jne     .next
    dec     rdx                         ; a port: another one would be cut to 16 bits
    cmp     rdx, 65535
    jae     .bad
.next:
    add     rbx, 2
    jmp     .key
.ok:
    lea     rbx, [rel cfg_keep_msg]     ; (its message)
    mov     r12d, CFG_PROMPT_CACHE / 8
    mov     r13, [rel g_cfg + CFG_PROMPT_CACHE]
    call    cfg_keep
    test    rax, rax
    js      .bad
    xor     eax, eax
.r: pop     r13
    pop     r12
    pop     rbx
    ret
.bad:
    lea     rdi, [rel cfg_msg]
    lea     rsi, [rel s_bad_line]
    mov     ecx, 64
    call    put
    lea     rsi, [rel cfg_keys]         ; the key's name
.name:
    test    r12d, r12d
    jz      .named
.skip:
    cmp     byte [rsi], 0
    lea     rsi, [rsi + 1]
    jne     .skip
    dec     r12d
    jmp     .name
.named:
    mov     ecx, 64
    call    put
    mov     byte [rdi], '='
    inc     rdi
    mov     rsi, r13
    mov     ecx, 40                     ; as much of the value as says which line it is
    call    put
    lea     rsi, [rel s_bad_num]
    lea     rax, [rel s_bad_auto]
    cmp     byte [rbx + 1], 1
    cmove   rsi, rax
    lea     rax, [rel s_bad_keep]
    cmova   rsi, rax
    lea     rax, [rel s_bad_port]
    cmp     byte [rbx + 1], 3
    cmove   rsi, rax
    mov     ecx, 128
    call    put
    lea     rax, [rel cfg_msg]
    jmp     .r

; cfg_keep() -> rax = prompt_cache=: KEEP_CLIENT, also without the line, KEEP_TOKEN, KEEP_KEY, KEEP_OFF; -1: something else
cfg_keep:
    mov     eax, KEEP_CLIENT
    mov     rdi, [rel g_cfg + CFG_PROMPT_CACHE]
    test    rdi, rdi
    jz      keep_word.r
    push    rdi
    call    k_strlen
    pop     rdi
    mov     rsi, rax
; keep_word(rdi = text, rsi = bytes) -> rax = KEEP_*; -1: none of them. Leaf; clobbers nothing else
keep_word:
    mov     rax, -1
    cmp     rsi, 3
    je      .three
    cmp     rsi, 6
    je      .six
    cmp     rsi, 5
    jne     .r
    cmp     dword [rdi], 'toke'
    jne     .r
    cmp     byte [rdi + 4], 'n'
    jne     .r
    mov     eax, KEEP_TOKEN
.r: ret
.six:
    cmp     dword [rdi], 'clie'
    jne     .r
    cmp     word [rdi + 4], 'nt'
    jne     .r
    mov     eax, KEEP_CLIENT
    ret
.three:
    cmp     word [rdi], 'ke'
    jne     .off
    cmp     byte [rdi + 2], 'y'
    jne     .r
    mov     eax, KEEP_KEY
    ret
.off:
    cmp     word [rdi], 'of'
    jne     .r
    cmp     byte [rdi + 2], 'f'
    jne     .r
    mov     eax, KEEP_OFF
    ret

; put(rdi = where, rsi = text, ecx = at most) -> rdi behind it, NUL-terminated
put:
    mov     al, [rsi]
    test    al, al
    jz      .e
    mov     [rdi], al
    inc     rsi
    inc     rdi
    dec     ecx
    jnz     put
.e: mov     byte [rdi], 0
    ret

section .rodata
; the keys that take a number: place, 1: "auto" is one, 3: a port
cfg_nums:
    db      CFG_CTX / 8, 1
    db      CFG_THREADS / 8, 1
    db      CFG_SLOTS / 8, 1
    db      CFG_MAXTOK / 8, 1
    db      CFG_QUEUE / 8, 0
    db      CFG_PORT / 8, 3
    db      CFG_STOP_MS / 8, 0
    db      0xFF
s_odd:          db `error: this image doesn't know this key of LLM.CFG: "`, 0
s_odd_end:      db `"\n`, 0
s_bad_line:     db `error: this line of LLM.CFG is unclear: "`, 0
s_bad_num:      db `": digits alone\n`, 0
s_bad_auto:     db `": digits alone, or auto\n`, 0
s_bad_keep:     db `": client, token, key or off\n`, 0
s_bad_port:     db      `": digits alone, 1 to 65535\n`, 0
cfg_keep_msg:   db CFG_PROMPT_CACHE / 8, 2 ; (as in cfg_nums; 2: s_bad_keep)
cfg_keys:                               ; order = CFG_* offsets
    db      "mode", 0
    db      "model_path", 0
    db      "threads", 0
    db      "ctx_len", 0
    db      "port", 0
    db      "api_key", 0
    db      "model_name", 0
    db      "prompt", 0
    db      "engine_args", 0
    db      "onexit", 0
    db      "ip", 0
    db      "gw", 0
    db      "default_max_tokens", 0
    db      "trace", 0
    db      "uart", 0
    db      "power", 0
    db      "stop_ms", 0
    db      "sleep_button", 0
    db      "gvnic", 0
    db      "metadata", 0
    db      "metadata_addr", 0
    db      "clock", 0
    db      "x2apic", 0
    db      "slots", 0
    db      "queue_size", 0
    db      "allow_unprotected_memory", 0
    db      "tcp_peer_conns", 0
    db      "allow_unprotected_tcp", 0
    db      "verify", 0
    db      "model_sha256", 0
    db      "model_crc", 0
    db      "engine_version", 0
    db      "engine_commit", 0
    db      "ple_path", 0
    db      "ple_sha256", 0
    db      "ple_crc", 0
    db      "watchdog", 0
    db      "attest_open", 0
    db      "prompt_cache", 0
    db      "steer", 0
    db      "steer_sha256", 0
    db      "steering", 0
%ifdef BM_SELFTEST
    db      "selftest", 0
%endif
    db      0
s_def_model:    db "MODEL.BIN", 0
s_def_mode:     db "server", 0
s_def_port:     db "8080", 0

section .bss
alignb 8
global g_cfg, g_cfg_odd
g_cfg:  resq    CFG_COUNT
g_cfg_odd: resq 1                       ; the first key that is none of cfg_keys, or 0
cfg_msg: resb   256
