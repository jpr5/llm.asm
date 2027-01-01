; ============================================================================
; watchdog.asm -- restarts the machine when the engine stands still
; (docs/BAREMETAL.md, "Watchdog"). The rules are those of
; aarch64/baremetal/platform/watchdog.s.
;
; Nothing here takes an interrupt. The main core counts: g_wd_beat goes up at
; every turn of http.asm's loop (one engine step each: a prompt chunk of each
; slot, or a token), and the engine has a counter of its own that moves inside
; a long step (engine_beats: a layer, on the CPU; a prompt chunk, on a GPU).
; The cores that wait for work (smp.asm: parked, or in plat_event_wait) call
; wd_look, and one of them at a time compares: neither counter has moved for
; watchdog= seconds (TIE_WATCHDOG= in the user data wins), or the loop has not turned for LOOP_TIMES as long while
; the engine still counts -> the machine is restarted.
;
; Only http.asm's loop arms it, so loading, the model check and the engine's
; own start are never timed. A look adds at most a second, so a machine that
; its host has paused is not taken for one that stands still.
;
; What stays after the restart is a UEFI variable: how many restarts in a row,
; and when. The next start reads it, deletes it and says so (wd_efi, wd_start,
; /v1/internal/boot). A restart counts as "in a row" when the machine had
; served less than an hour. After WD_MAX of them the machine is left as it is;
; one that cannot keep the variable is only restarted after an hour. The
; host can write the variable: it decides nothing but this count.
;
; The firmware may hang, answer late or refuse, and the engine may go on
; meanwhile. So the core that restarts the machine keeps the one stack for that
; until it is back from it (g_wd_owned): as long as it isn't, no other core
; begins a restart, and only a machine that has served an hour is reset. The
; firmware's code is executable in that core alone, and only during the call
; (mmu_fw_enter).
; ============================================================================

%include "bm.inc"

%define WD_DEFAULT      120             ; seconds
%define WD_LONGEST      86400
%define WD_STACK        65536           ; the firmware's code runs on it
%define WD_MAX          3               ; restarts in a row
%define WD_HOUR         3600
%define LOOP_TIMES      30
%define LOST_S          3               ; for the answers that are on their way when the GPU is lost
%define FW_WAIT_S       15              ; the firmware has this long to write the variable
%define WD_MAGIC        0x31474F4457454954 ; "TIEWDOG1"
%define WD_ATTR         7               ; non-volatile, boot services, runtime

%define WV_MAGIC        0               ; the variable
%define WV_COUNT        8
%define WV_TIME         16              ; seconds since 1970
%define WV_SERVED       24              ; seconds it had served
%define WV_SIZE         32

%define ST_RUNTIME      88
%define RT_GETVAR       72
%define RT_SETVAR       88

%define WDS_WATCH       0               ; g_wd_state
%define WDS_FIRING      1
%define WDS_LEFT        2               ; stands still, and stays so

extern g_cfg, g_tsc_hz, g_efi_systab, g_cpus_up, kputs, kputu, kputx, kwrite, k_strlen
extern plat_unix_time, plat_date, plat_reset, plat_reset_raw, mmu_fw_enter, mmu_fw_leave, clock_delay_us, engine_beats, engine_lost
extern efi_puts, ob_s, ob_u, g_md_wd, g_md_wd_set
%ifdef BM_CVM
extern g_tdx
%endif

section .text
global wd_parse, wd_efi, wd_start, wd_stop, wd_lost, wd_look, wd_json, wd_fault, g_wd_beat, g_wd_lost, g_wd_count

; wd_efi(): before ExitBootServices: what the last start left behind is read
; and deleted. Firmware calls: 32 bytes of shadow space, rsp aligned.
wd_efi:
    push    rbx
    sub     rsp, 48
    mov     rbx, [rel g_efi_systab]
    mov     rbx, [rbx + ST_RUNTIME]
    test    rbx, rbx
    jz      .r
    mov     qword [rel g_wd_size], WV_SIZE
    lea     rcx, [rel wd_name]
    lea     rdx, [rel wd_guid]
    xor     r8d, r8d                    ; (the attributes are not asked for)
    lea     r9, [rel g_wd_size]
    lea     rax, [rel g_wd_var]
    mov     [rsp + 32], rax
    call    [rbx + RT_GETVAR]
    mov     rcx, 0x800000000000000E     ; EFI_NOT_FOUND: there are variables, not this one
    cmp     rax, rcx
    je      .can
    mov     rcx, 0x8000000000000005     ; EFI_BUFFER_TOO_SMALL: not one of ours
    cmp     rax, rcx
    je      .drop
    test    rax, rax
    jnz     .r                          ; no variables here
    cmp     qword [rel g_wd_size], WV_SIZE
    jne     .drop
    mov     rax, WD_MAGIC
    cmp     [rel g_wd_var + WV_MAGIC], rax
    jne     .drop
    mov     rax, [rel g_wd_var + WV_COUNT]
    test    rax, rax
    jz      .drop
    mov     ecx, WD_MAX
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel g_wd_count], rax
    lea     rdi, [rel s_efi]
    call    efi_puts
.drop:
    lea     rcx, [rel wd_name]
    lea     rdx, [rel wd_guid]
    mov     r8d, WD_ATTR
    xor     r9d, r9d                    ; no bytes: deleted
    mov     qword [rsp + 32], 0
    call    [rbx + RT_SETVAR]
    test    rax, rax
    jnz     .r                          ; then it cannot be written later either
.can:
    mov     qword [rel g_wd_nv], 1
.r: add     rsp, 48
    pop     rbx
    ret

; wd_start(): the server's loop begins. Says what it does, and arms it.
wd_start:
    push    rbx
    cmp     qword [rel g_wd_count], 0
    je      .fresh
    KPUTS   "watchdog: this machine was restarted because the engine stood still, or was lost"
    call    wd_when
    KPUTS   `; restarts in a row: `
    mov     rdi, [rel g_wd_count]
    call    kputu
    KPUTS   `\n`
.fresh:
    mov     ebx, WD_DEFAULT
    mov     rdi, [rel g_cfg + CFG_WATCHDOG]
    test    rdi, rdi
    jz      .user
    call    k_strlen
    mov     rsi, rax
    mov     rdi, [rel g_cfg + CFG_WATCHDOG]
    call    wd_parse
    test    rax, rax
    js      .bad
    mov     rbx, rax
    jmp     .user
.bad:
    KPUTS   `watchdog: watchdog= in LLM.CFG is not 0 to 86400: the default is kept\n`
.user:                                  ; the cloud's user data wins
    cmp     qword [rel g_md_wd_set], 0
    je      .have
    mov     rax, [rel g_md_wd]
    test    rax, rax
    js      .ubad
    mov     rbx, rax
    KPUTS   `watchdog: TIE_WATCHDOG in the user data decides\n`
    jmp     .have
.ubad:
    KPUTS   `watchdog: TIE_WATCHDOG in the user data is not 0 to 86400: ignored\n`
.have:
    test    ebx, ebx
    jz      .off
    mov     qword [rel g_wd_may], 1
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rel g_wd_since], rax
    cmp     qword [rel g_cpus_up], 1
    jbe     .alone
    KPUTS   "watchdog: the machine restarts when the engine stands still for "
    mov     edi, ebx
    call    kputu
    KPUTS   ` s\n`
    mov     [rel g_wd_seconds], rbx
    mov     rax, [rel g_tsc_hz]
    mul     rbx
    mov     [rel g_wd_limit], rax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rel g_wd_since], rax
    mov     [rel g_wd_last], rax
    mov     [rel g_wd_next], rax
    mov     qword [rel g_wd_armed], 1
    jmp     .r
.off:
    KPUTS   `watchdog: off (set to 0)\n`
    jmp     .r
.alone:
    KPUTS   `watchdog: off: this machine has one core, and another one has to watch it\n`
.r: pop     rbx
    ret

; wd_parse(rdi = text, rsi = length) -> rax = 0 to WD_LONGEST, or -1. Clobbers
; rcx, rdx.
wd_parse:
    xor     eax, eax
    xor     ecx, ecx
    test    rsi, rsi
    jz      .bad
.d: movzx   edx, byte [rdi + rcx]
    sub     edx, '0'
    cmp     edx, 9
    ja      .bad
    imul    eax, eax, 10
    add     eax, edx
    cmp     eax, WD_LONGEST
    ja      .bad
    inc     rcx
    cmp     rcx, rsi
    jb      .d
    ret
.bad:
    mov     rax, -1
    ret

; " on YYYY-MM-DD at HH:MM:SS UTC", when the machine had a clock
wd_when:
    push    rbx
    push    r12
    sub     rsp, 40
    mov     rax, [rel g_wd_var + WV_TIME]
    mov     rcx, 253402300800           ; the year 10000
    cmp     rax, rcx
    jae     .r
    mov     ecx, 86400
    xor     edx, edx
    div     rcx
    mov     ebx, edx                    ; second of the day
    cmp     eax, 365
    jb      .r
    mov     edi, eax
    mov     rsi, rsp
    call    plat_date
    KPUTS   " on "
    mov     rdi, rsp
    mov     esi, 10
    call    kwrite
    KPUTS   " at "
    mov     eax, ebx                    ; "HH:MM:SS"
    xor     edx, edx
    mov     ecx, 3600
    div     ecx
    mov     r12d, edx
    mov     rdi, rsp
    call    .two
    mov     eax, r12d
    xor     edx, edx
    mov     ecx, 60
    div     ecx
    mov     r12d, edx
    lea     rdi, [rsp + 3]
    call    .two
    mov     eax, r12d
    lea     rdi, [rsp + 6]
    call    .two
    mov     byte [rsp + 2], ':'
    mov     byte [rsp + 5], ':'
    mov     rdi, rsp
    mov     esi, 8
    call    kwrite
    KPUTS   " UTC"
.r: add     rsp, 40
    pop     r12
    pop     rbx
    ret
.two:                                   ; eax = 0 to 99, two digits at rdi
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    add     dl, '0'
    mov     [rdi], al
    mov     [rdi + 1], dl
    ret

; wd_stop(): the machine is going down for another reason
wd_stop:
    mov     qword [rel g_wd_armed], 0
    mov     qword [rel g_wd_may], 0
    ret

; ----------------------------------------------------------------------------
; wd_lost(): after each step of the loop, on its own core.  An engine that can answer nothing any more says why (engine_lost,
; bm.inc LOST_*): the GPU has work whose end nobody saw (a wait ran out of time; it may still run and write into its memory,
; and only a reset of the card ends that for certain), it computes wrongly, or the engine's program has ended.  Only a restart helps: the machine
; restarts.  Every request gets an error from that moment, and /readyz says 503; the answers that
; are there have LOST_S seconds to go out.  Counted as wd_fire's other restarts are; on a machine with one core, too.  Where there is no restart (watchdog=0,
; or too many in a row) the machine stays, and answers every request with an error
; ----------------------------------------------------------------------------
wd_lost:
    sub     rsp, 8
    call    engine_lost
    test    eax, eax
    jz      .r
    mov     ecx, eax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rdx, [rel g_wd_lost]
    test    rdx, rdx
    jnz     .again
    imul    rdx, [rel g_tsc_hz], LOST_S
    add     rax, rdx
    mov     [rel g_wd_lost], rax
    lea     rdi, [rel s_lost_gpu]
    lea     rax, [rel s_lost_ended]
    cmp     ecx, LOST_ENDED
    cmove   rdi, rax
    lea     rax, [rel s_lost_wrong]
    cmp     ecx, LOST_WRONG
    cmove   rdi, rax
    call    kputs
    cmp     qword [rel g_wd_may], 0
    jne     .r
    KPUTS   `watchdog: not restarted: watchdog=0. Restart the machine to serve again\n`
.r: add     rsp, 8
    ret
.again:
    cmp     rax, rdx
    jl      .r
    cmp     qword [rel g_wd_may], 0
    je      .r
    cmp     qword [rel g_wd_state], WDS_WATCH
    jne     .r                          ; (it has been said, or another core is at it)
    mov     ecx, 1
    xchg    [rel g_wd_owned], ecx
    test    ecx, ecx
    jnz     .r
    mov     qword [rel g_wd_state], WDS_FIRING
    mov     [rel g_wd_fired], rax
    call    wd_fire
    mov     qword [rel g_wd_may], 0     ; back: it stays as it is, and that is said once
    mov     dword [rel g_wd_owned], 0
    jmp     .r

; wd_json(): appends {"seconds":..., "restarts_in_a_row":..., "restarted_at":...,
; "served_s":...} to the HTTP body; seconds 0: off; the last two are of the
; start before this one, 0 without a restart
wd_json:
    sub     rsp, 8
    lea     rdi, [rel s_j_sec]
    call    ob_s
    mov     rdi, [rel g_wd_seconds]
    call    ob_u
    lea     rdi, [rel s_j_count]
    call    ob_s
    mov     rdi, [rel g_wd_count]
    call    ob_u
    lea     rdi, [rel s_j_at]
    call    ob_s
    xor     edi, edi
    cmp     qword [rel g_wd_count], 0
    cmovne  rdi, [rel g_wd_var + WV_TIME]
    call    ob_u
    lea     rdi, [rel s_j_served]
    call    ob_s
    xor     edi, edi
    cmp     qword [rel g_wd_count], 0
    cmovne  rdi, [rel g_wd_var + WV_SERVED]
    call    ob_u
    lea     rdi, [rel s_j_end]
    call    ob_s
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; wd_look(): called by a waiting core every few thousand turns of its loop.
; Keeps every register but rax, rcx, rdx and r8 to r11, and does not touch the
; vector registers.
; ----------------------------------------------------------------------------
wd_look:
    cmp     qword [rel g_wd_armed], 0
    je      .r
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    cmp     rax, [rel g_wd_next]        ; ten looks a second, all cores together
    jl      .r
    mov     ecx, 1
    xchg    [rel g_wd_lock], ecx
    test    ecx, ecx
    jnz     .r
    mov     r8, rax                     ; now
    mov     r9, [rel g_tsc_hz]
    mov     rcx, r8
    sub     rcx, [rel g_wd_last]        ; since the last look, a second at most
    jle     .out                        ; (another core has just looked)
    cmp     rcx, r9
    cmova   rcx, r9
    mov     [rel g_wd_last], r8
    mov     rax, r9
    xor     edx, edx
    mov     r10d, 10
    div     r10
    add     rax, r8
    mov     [rel g_wd_next], rax
    cmp     qword [rel g_wd_state], WDS_FIRING
    je      .firing
    mov     rax, [rel g_wd_beat]
    cmp     rax, [rel g_wd_seen]
    jne     .moved
    add     [rel g_wd_turn], rcx        ; the loop stands
    call    engine_beats
    cmp     rax, [rel g_wd_eseen]
    jne     .inside
    add     [rel g_wd_still], rcx       ; and the engine does
    jmp     .judge
.moved:
    mov     [rel g_wd_seen], rax
    xor     eax, eax
    mov     [rel g_wd_turn], rax
    mov     [rel g_wd_still], rax
    mov     [rel g_wd_state], rax       ; WDS_WATCH
    jmp     .out
.inside:
    mov     [rel g_wd_eseen], rax
    mov     qword [rel g_wd_still], 0
.judge:
    cmp     qword [rel g_wd_state], WDS_WATCH
    jne     .out                        ; it has been said
    mov     rax, [rel g_wd_limit]
    cmp     [rel g_wd_still], rax
    ja      .fire
    imul    rax, rax, LOOP_TIMES
    cmp     [rel g_wd_turn], rax
    jbe     .out
.fire:
    mov     ecx, 1
    xchg    [rel g_wd_owned], ecx
    test    ecx, ecx
    jnz     .hung                       ; a core has not come back from the last time
    mov     qword [rel g_wd_state], WDS_FIRING
    mov     [rel g_wd_fired], r8
    mov     dword [rel g_wd_lock], 0
    mov     [rel g_wd_rsp], rsp         ; only the core that owns the stack gets here
    lea     rsp, [rel wd_stack + WD_STACK]
    push    rdi
    push    rsi
    call    wd_fire
    pop     rsi
    pop     rdi
    mov     rsp, [rel g_wd_rsp]
    mov     dword [rel g_wd_owned], 0
    ret
.firing:                                ; the core that restarts it hangs in the firmware
    mov     rcx, r8
    sub     rcx, [rel g_wd_fired]
    mov     rax, r9
    mov     r10d, FW_WAIT_S
    mul     r10
    cmp     rcx, rax
    jbe     .out
.hung:
    call    wd_served
    cmp     rax, WD_HOUR
    jae     plat_reset_raw
    mov     qword [rel g_wd_state], WDS_LEFT
    push    rdi
    push    rsi
    KPUTS   `watchdog: the firmware has not come back from the last call: no restart in the first hour\n`
    pop     rsi
    pop     rdi
.out:
    mov     dword [rel g_wd_lock], 0
.r: ret

; wd_served() -> rax = seconds since wd_start. Clobbers rcx, rdx.
wd_served:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, [rel g_wd_since]
    xor     edx, edx
    div     qword [rel g_tsc_hz]
    ret

; wd_fire(): say it, remember it, restart. Returns only when the machine is
; to be left as it is, before any firmware call.
wd_fire:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 48
    cld
    cmp     qword [rel g_wd_lost], 0
    jne     .said
    KPUTS   `\nwatchdog: the engine has made no step for `
    mov     rax, [rel g_wd_turn]
    xor     edx, edx
    div     qword [rel g_tsc_hz]
    mov     rdi, rax
    call    kputu
    KPUTS   ` s\n`
.said:
    call    wd_served
    mov     r12, rax
    mov     rbx, [rel g_wd_count]
    cmp     r12, WD_HOUR
    jb      .short
    xor     ebx, ebx                    ; it had served: a new count
    jmp     .may
.short:
    cmp     rbx, WD_MAX
    jae     .enough
    cmp     qword [rel g_wd_nv], 0
    je      .blind
%ifdef BM_CVM
    cmp     qword [rel g_tdx], 0        ; no firmware calls in a TDX guest (plat_exit)
    jne     .blind
%endif
.may:
    inc     rbx
    cmp     qword [rel g_wd_nv], 0
    je      .go
%ifdef BM_CVM
    cmp     qword [rel g_tdx], 0
    jne     .go
%endif
    mov     rax, WD_MAGIC
    mov     [rel g_wd_var + WV_MAGIC], rax
    mov     [rel g_wd_var + WV_COUNT], rbx
    mov     [rel g_wd_var + WV_SERVED], r12
    call    plat_unix_time
    mov     [rel g_wd_var + WV_TIME], rax
    mov     rax, [rel g_efi_systab]
    mov     r13, [rax + ST_RUNTIME]
    call    mmu_fw_enter                ; the firmware's code may run now, in this core
    test    rax, rax
    jnz     .kept
    fxsave64 [rel g_wd_fx]              ; (it may use the vector registers, which wd_look keeps)
    lea     rcx, [rel wd_name]
    lea     rdx, [rel wd_guid]
    mov     r8d, WD_ATTR
    mov     r9d, WV_SIZE
    lea     rax, [rel g_wd_var]
    mov     [rsp + 32], rax
    call    [r13 + RT_SETVAR]
    cld
    fxrstor64 [rel g_wd_fx]
    mov     r13, rax
    call    mmu_fw_leave
    cmp     qword [rel g_wd_state], WDS_WATCH
    je      .goes_on
    mov     rax, r13
    test    rax, rax
    jz      .go
.kept:
    KPUTS   "watchdog: the firmware did not keep the count of restarts: status "
    mov     rdi, rax
    call    kputx
    KPUTS   `\n`
    cmp     r12, WD_HOUR
    jae     .go
    KPUTS   `watchdog: no restart without it in the first hour\n`
    jmp     .left
.goes_on:                               ; the firmware took its time, and the loop turns again
    KPUTS   `watchdog: the engine works again: not restarted\n`
    jmp     .r
.go:
    mov     qword [rel g_wd_go], 1
    KPUTS   "watchdog: restarting the machine, restart in a row: "
    mov     rdi, rbx
    call    kputu
    KPUTS   `\n`
    mov     edi, 20000                  ; the UART's last bytes
    call    clock_delay_us
    jmp     plat_reset
.enough:
    KPUTS   "watchdog: not restarted: it was already restarted "
    mov     rdi, rbx
    call    kputu
    KPUTS   ` times in a row\n`
    jmp     .left
.blind:
    KPUTS   `watchdog: not restarted: this machine cannot count its restarts, and it has served for less than an hour\n`
.left:
    mov     qword [rel g_wd_state], WDS_LEFT
.r: add     rsp, 48
    pop     r13
    pop     r12
    pop     rbx
    ret

; wd_fault(): plat_exit asks: a fault while the machine was being restarted?
; Then it restarts, if that is counted or the machine had served an hour.
wd_fault:
    cmp     qword [rel g_wd_state], WDS_FIRING
    jne     wd_stop
    cmp     qword [rel g_wd_go], 0
    jne     plat_reset_raw
    call    wd_served
    cmp     rax, WD_HOUR
    jae     plat_reset_raw
    jmp     wd_stop

section .rodata
align 8
wd_guid:        dd 0x7d3c54a1           ; TIE's own
                dw 0x9b0e, 0x4f6a
                db 0x8c, 0x21, 0x5e, 0x93, 0xd7, 0x40, 0x1b, 0x6f
wd_name:        dw 'T','i','e','W','a','t','c','h','d','o','g',0
s_efi:          db "watchdog: the last start ended because the engine stood still, or was lost", 10, 0
s_lost_gpu:     db "watchdog: the GPU did not say in time that its work is over, and may still be at it: it gets nothing more, and every request ends with an error", 10, 0
s_lost_ended:   db "watchdog: the engine has ended: every request gets an error", 10, 0
s_lost_wrong:   db "watchdog: the GPU computes wrongly: a prompt that is known to be sound gives no numbers, or the same one everywhere: every request gets an error", 10, 0
s_j_sec:        db `{"seconds":`, 0
s_j_count:      db `,"restarts_in_a_row":`, 0
s_j_at:         db `,"restarted_at":`, 0
s_j_served:     db `,"served_s":`, 0
s_j_end:        db "}", 0

section .bss
alignb 64
g_wd_beat:      resq 8                  ; the loop's turns (http.asm), on a line of its own
g_wd_next:      resq 1                  ; time of the next look
g_wd_armed:     resq 1
g_wd_may:       resq 1                  ; 1: watchdog= allows restarts (armed: and another core watches the loop)
g_wd_lost:      resq 1                  ; when the machine restarts because the engine is lost (wd_lost), or 0
g_wd_last:      resq 1                  ; and of the last one
g_wd_since:     resq 1                  ; armed at
g_wd_limit:     resq 1                  ; watchdog=, in ticks
g_wd_seconds:   resq 1
g_wd_seen:      resq 1                  ; the two counters at the last look
g_wd_eseen:     resq 1
g_wd_still:     resq 1                  ; ticks without either
g_wd_turn:      resq 1                  ; ticks without a turn of the loop
g_wd_state:     resq 1
g_wd_fired:     resq 1
g_wd_go:        resq 1                  ; 1: the restart is counted, or may go without
g_wd_rsp:       resq 1
g_wd_owned:     resq 1                  ; 1: a core is on wd_stack
g_wd_count:     resq 1                  ; restarts in a row before this start
g_wd_nv:        resq 1                  ; 1: the firmware keeps variables
g_wd_size:      resq 1
g_wd_var:       resb WV_SIZE
g_wd_lock:      resd 1
alignb 16
g_wd_fx:        resb 512                ; the vector registers of the core that calls the firmware
wd_stack:       resb WD_STACK
