// ============================================================================
// watchdog.s -- restarts the machine when the engine stands still
// (docs/BAREMETAL.md, "Watchdog").
//
// Nothing here takes an interrupt. The main core counts: g_wd_beat goes up at
// every turn of http.s's loop (one engine step each: a prompt chunk of each
// slot, or a token), and the engine has a counter of its own that moves inside
// a long step (engine_beats: a layer). The cores that wait for work (smp.s:
// parked, or in plat_event_wait) call wd_look, and one of them at a time
// compares: neither counter has moved for watchdog= seconds (TIE_WATCHDOG= in
// the user data wins), or the loop has not turned for LOOP_TIMES as long while the engine still counts -> the
// machine is restarted. The generic timer's event stream (EVENT_STREAM) ends
// their WFE often enough.
//
// Only http.s's loop arms it, so loading, the model check and the engine's own
// start are never timed. A look adds at most a second, so a machine that its
// host has paused is not taken for one that stands still.
//
// What stays after the restart is a UEFI variable: how many restarts in a row,
// and when. The next start reads it, deletes it and says so (wd_efi, wd_start,
// /v1/internal/boot). A restart counts as "in a row" when the machine had
// served less than an hour. After WD_MAX of them the machine is left as it is;
// one that cannot keep the variable is only restarted after an hour. The host
// can write the variable: it decides nothing but this count.
//
// The firmware may hang, answer late or refuse, and the engine may go on
// meanwhile. So the core that restarts the machine keeps the one stack for that
// until it is back from it (g_wd_owned): as long as it isn't, no other core
// begins a restart, and only a machine that has served an hour is reset. A
// core that has let the firmware's code run (mmu_fw_exec) is not used again.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    WD_DEFAULT,     120             // seconds
        .equ    WD_LONGEST,     86400
        .equ    WD_MAX,         3               // restarts in a row
        .equ    WD_HOUR,        3600
        .equ    LOOP_TIMES,     30
        .equ    LOST_S,         3               // for the answers that are on their way when the engine is lost
        .equ    FW_WAIT_S,      15              // the firmware has this long to write the variable
        .equ    WD_ATTR,        7               // non-volatile, boot services, runtime
        .equ    WD_STACK,       65536           // the firmware's code runs on it

        .equ    WV_MAGIC,       0               // the variable
        .equ    WV_COUNT,       8
        .equ    WV_TIME,        16              // seconds since 1970
        .equ    WV_SERVED,      24              // seconds it had served
        .equ    WV_SIZE,        32

        .equ    ST_RUNTIME,     88
        .equ    RT_GETVAR,      72
        .equ    RT_SETVAR,      88

        .equ    WDS_WATCH,      0               // g_wd_state
        .equ    WDS_FIRING,     1
        .equ    WDS_LEFT,       2               // stands still, and stays so

        .text
        .global wd_parse, wd_efi, wd_start, wd_stop, wd_lost, wd_look, wd_json, wd_fault, g_wd_beat, g_wd_lost, g_wd_count

// wd_efi(): before ExitBootServices: what the last start left behind is read
// and deleted
        .type wd_efi, %function
wd_efi:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        LDG     x19, g_efi_systab
        ldr     x19, [x19, #ST_RUNTIME]
        cbz     x19, 9f
        mov     x9, #WV_SIZE
        STG     x9, g_wd_size
        ADRL    x0, wd_name
        ADRL    x1, wd_guid
        mov     x2, #0                          // (the attributes are not asked for)
        ADRL    x3, g_wd_size
        ADRL    x4, g_wd_var
        ldr     x9, [x19, #RT_GETVAR]
        blr     x9
        ldr     x9, =0x800000000000000E         // EFI_NOT_FOUND: there are variables, not this one
        cmp     x0, x9
        b.eq    8f
        ldr     x9, =0x8000000000000005         // EFI_BUFFER_TOO_SMALL: not one of ours
        cmp     x0, x9
        b.eq    1f
        cbnz    x0, 9f                          // no variables here
        LDG     x9, g_wd_size
        cmp     x9, #WV_SIZE
        b.ne    1f
        ADRL    x10, g_wd_var
        ldp     x9, x11, [x10]                  // WV_MAGIC, WV_COUNT
        ldr     x12, wd_magic
        cmp     x9, x12
        b.ne    1f
        cbz     x11, 1f
        mov     x9, #WD_MAX
        cmp     x11, x9
        csel    x11, x11, x9, lo
        STG     x11, g_wd_count
        ADRL    x0, s_efi
        bl      efi_puts
1:      ADRL    x0, wd_name
        ADRL    x1, wd_guid
        mov     x2, #WD_ATTR
        mov     x3, #0                          // no bytes: deleted
        mov     x4, #0
        ldr     x9, [x19, #RT_SETVAR]
        blr     x9
        cbnz    x0, 9f                          // then it cannot be written later either
8:      mov     x9, #1
        STG     x9, g_wd_nv
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size wd_efi, . - wd_efi
        .ltorg
        .balign 8
wd_magic:       .ascii "TIEWDOG1"

// wd_idle(arg): a job that is over at once: its core is then parked, and watches
wd_idle:
        ret

// wd_start(): the server's loop begins. Says what it does, and arms it.
        .type wd_start, %function
wd_start:
        ENTER
        LDG     x9, g_wd_count
        cbz     x9, 1f
        KPUTS   "watchdog: this machine was restarted because the engine stood still, or was lost"
        bl      wd_when
        KPUTS   "; restarts in a row: "
        LDG     x0, g_wd_count
        bl      kputu
        KPUTS   "\n"
1:      mov     x19, #WD_DEFAULT
        LDG     x0, g_cfg + CFG_WATCHDOG
        cbz     x0, 3f
        bl      k_strlen
        mov     x1, x0
        LDG     x0, g_cfg + CFG_WATCHDOG
        bl      wd_parse
        tbnz    x0, #63, 2f
        mov     x19, x0
        b       3f
2:      KPUTS   "watchdog: watchdog= in LLM.CFG is not 0 to 86400: the default is kept\n"
3:      LDG     x9, g_md_wd_set                 // the cloud's user data wins
        cbz     x9, 5f
        LDG     x9, g_md_wd
        tbnz    x9, #63, 4f
        mov     x19, x9
        KPUTS   "watchdog: TIE_WATCHDOG in the user data decides\n"
        b       5f
4:      KPUTS   "watchdog: TIE_WATCHDOG in the user data is not 0 to 86400: ignored\n"
5:      cbz     x19, 7f
        mov     x9, #1
        STG     x9, g_wd_may
        isb
        mrs     x9, cntvct_el0
        STG     x9, g_wd_since
        ADRL    x0, wd_idle                     // with one engine thread no other core has
        mov     x1, #0                          // been started yet
        bl      plat_cpu_start
        cmp     x0, #0
        b.ge    6f
        LDG     x9, g_cpus + CPU_SIZE + CPU_STATE // none free: is another one at work?
        cmp     w9, #CPU_RUN
        b.ne    8f
6:      KPUTS   "watchdog: the machine restarts when the engine stands still for "
        mov     x0, x19
        bl      kputu
        KPUTS   " s\n"
        STG     x19, g_wd_seconds
        mrs     x9, cntfrq_el0
        mul     x9, x9, x19
        STG     x9, g_wd_limit
        isb
        mrs     x9, cntvct_el0
        STG     x9, g_wd_since
        STG     x9, g_wd_last
        STG     x9, g_wd_next
        ADRL    x10, g_wd_armed
        mov     x9, #1
        stlr    x9, [x10]
        b       9f
7:      KPUTS   "watchdog: off (set to 0)\n"
        b       9f
8:      KPUTS   "watchdog: off: this machine has one core, and another one has to watch it\n"
9:      LEAVE
        .size wd_start, . - wd_start
        .ltorg

// wd_parse(x0 = text, x1 = length) -> x0 = 0 to WD_LONGEST, or -1. Leaf;
// clobbers x9 to x13.
wd_parse:
        mov     x9, #0                          // the value
        mov     x10, #0
        mov     x11, #10
        ldr     x12, =WD_LONGEST
        cbz     x1, 2f
1:      ldrb    w13, [x0, x10]
        sub     w13, w13, #'0'
        cmp     w13, #9
        b.hi    2f
        madd    x9, x9, x11, x13
        cmp     x9, x12
        b.hi    2f
        add     x10, x10, #1
        cmp     x10, x1
        b.lo    1b
        mov     x0, x9
        ret
2:      mov     x0, #-1
        ret
        .ltorg

// " on YYYY-MM-DD at HH:MM:SS UTC", when the machine had a clock
        .type wd_when, %function
wd_when:
        ENTER   16
        ADRL    x9, g_wd_var
        ldr     x9, [x9, #WV_TIME]
        ldr     x10, =253402300800              // the year 10000
        cmp     x9, x10
        b.hs    9f
        ldr     x10, =86400
        udiv    x0, x9, x10                     // the day
        msub    x19, x0, x10, x9                // and its second
        cmp     x0, #365
        b.lo    9f
        add     x1, x29, #96
        bl      plat_date
        KPUTS   " on "
        add     x0, x29, #96
        mov     x1, #10
        bl      kwrite
        KPUTS   " at "
        add     x0, x29, #96                    // "HH:MM:SS"
        mov     x9, #60
        udiv    x10, x19, x9
        msub    x12, x10, x9, x19               // seconds
        udiv    x13, x10, x9                    // hours
        msub    x11, x13, x9, x10               // minutes
        mov     x9, #10
        mov     w14, #':'
        strb    w14, [x0, #2]
        strb    w14, [x0, #5]
        .macro  TWO reg, at
        udiv    x15, \reg, x9
        msub    x14, x15, x9, \reg
        add     w15, w15, #'0'
        add     w14, w14, #'0'
        strb    w15, [x0, #\at]
        strb    w14, [x0, #\at + 1]
        .endm
        TWO     x13, 0
        TWO     x11, 3
        TWO     x12, 6
        mov     x1, #8
        bl      kwrite
        KPUTS   " UTC"
9:      LEAVE   16
        .size wd_when, . - wd_when
        .ltorg

// wd_stop(): the machine is going down for another reason
wd_stop:
        STG     xzr, g_wd_armed
        STG     xzr, g_wd_may
        ret

// ----------------------------------------------------------------------------
// wd_lost(): after each step of the loop, on its own core. An engine that can
// answer nothing any more says so (engine_lost, bm.inc LOST_*; here: the
// engine's program has ended). Only a restart helps: the machine restarts.
// Every request gets an error from that moment, and /readyz says 503; the
// answers that are there have LOST_S seconds to go out. Counted as wd_fire's
// other restarts are; on a machine with one core, too. Where there is no
// restart (watchdog=0, or too many in a row) the machine stays, and answers
// every request with an error.
// ----------------------------------------------------------------------------
        .type wd_lost, %function
wd_lost:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      engine_lost
        cbz     x0, 9f
        isb
        mrs     x9, cntvct_el0
        LDG     x10, g_wd_lost
        cbnz    x10, 1f
        mrs     x11, cntfrq_el0
        mov     x12, #LOST_S
        madd    x9, x11, x12, x9
        STG     x9, g_wd_lost
        ADRL    x0, s_lost_ended
        bl      kputs
        LDG     x9, g_wd_may
        cbnz    x9, 9f
        KPUTS   "watchdog: not restarted: watchdog=0. Restart the machine to serve again\n"
        b       9f
1:      cmp     x9, x10
        b.lt    9f
        LDG     x10, g_wd_may
        cbz     x10, 9f
        LDG     x10, g_wd_state
        cbnz    x10, 9f                         // (WDS_WATCH; it has been said, or another core is at it)
        ADRL    x12, g_wd_owned
        mov     w13, #1
        swpal   w13, w14, [x12]
        cbnz    w14, 9f
        mov     x10, #WDS_FIRING
        STG     x10, g_wd_state
        STG     x9, g_wd_fired
        bl      wd_fire
        STG     xzr, g_wd_may                   // back: it stays as it is, and that is said once
        ADRL    x9, g_wd_owned
        stlr    wzr, [x9]
9:      ldp     x29, x30, [sp], #16
        ret
        .size wd_lost, . - wd_lost
        .ltorg

// wd_json(): appends {"seconds":..., "restarts_in_a_row":..., "restarted_at":...,
// "served_s":...} to the HTTP body; seconds 0: off; the last two are of the
// start before this one, 0 without a restart
        .type wd_json, %function
wd_json:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, #0
        mov     x20, #0
        LDG     x9, g_wd_count
        cbz     x9, 1f
        ADRL    x9, g_wd_var
        ldp     x19, x20, [x9, #WV_TIME]        // and WV_SERVED
1:      ADRL    x0, s_j_sec
        bl      ob_s
        LDG     x0, g_wd_seconds
        bl      ob_u
        ADRL    x0, s_j_count
        bl      ob_s
        LDG     x0, g_wd_count
        bl      ob_u
        ADRL    x0, s_j_at
        bl      ob_s
        mov     x0, x19
        bl      ob_u
        ADRL    x0, s_j_served
        bl      ob_s
        mov     x0, x20
        bl      ob_u
        ADRL    x0, s_j_end
        bl      ob_s
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size wd_json, . - wd_json

// ----------------------------------------------------------------------------
// wd_look(): called by a waiting core each time its WFE ends. Clobbers x9 to
// x17; does not touch the vector registers.
// ----------------------------------------------------------------------------
        .type wd_look, %function
wd_look:
        LDG     x9, g_wd_armed
        cbz     x9, 9f
        mrs     x9, cntvct_el0                  // now
        LDG     x10, g_wd_next                  // ten looks a second, all cores together
        cmp     x9, x10
        b.lt    9f
        ADRL    x17, g_wd_lock
        mov     w10, #1
        swpal   w10, w11, [x17]
        cbnz    w11, 9f
        LDG     x10, g_wd_last
        subs    x10, x9, x10                    // since the last look, a second at most
        b.le    8f                              // (another core has just looked)
        mrs     x11, cntfrq_el0
        cmp     x10, x11
        csel    x10, x10, x11, lo
        STG     x9, g_wd_last
        mov     x12, #10
        udiv    x12, x11, x12
        add     x12, x12, x9
        STG     x12, g_wd_next
        LDG     x12, g_wd_state
        cmp     x12, #WDS_FIRING
        b.eq    5f
        LDG     x13, g_wd_beat
        LDG     x14, g_wd_seen
        cmp     x13, x14
        b.ne    2f
        LDG     x13, g_wd_turn                  // the loop stands
        add     x13, x13, x10
        STG     x13, g_wd_turn
        stp     x0, x30, [sp, #-16]!
        bl      engine_beats                    // (x0 only)
        mov     x14, x0
        ldp     x0, x30, [sp], #16
        LDG     x15, g_wd_eseen
        LDG     x12, g_wd_still
        add     x12, x12, x10                   // and the engine does
        cmp     x14, x15
        csel    x12, x12, xzr, eq
        STG     x14, g_wd_eseen
        STG     x12, g_wd_still
        LDG     x14, g_wd_state
        cbnz    x14, 8f                         // it has been said
        LDG     x14, g_wd_limit
        cmp     x12, x14
        b.hi    3f
        mov     x15, #LOOP_TIMES
        mul     x14, x14, x15
        cmp     x13, x14
        b.ls    8f
3:      ADRL    x12, g_wd_owned
        mov     w13, #1
        swpal   w13, w14, [x12]
        cbnz    w14, 6f                         // a core has not come back from the last time
        mov     x12, #WDS_FIRING
        STG     x12, g_wd_state
        STG     x9, g_wd_fired
        stlr    wzr, [x17]
        ADRL    x9, wd_stack + WD_STACK         // only the core that owns the stack gets here
        mov     x10, sp
        stp     x10, x30, [x9, #-160]!
        mov     sp, x9
        stp     x0, x1, [sp, #16]
        stp     x2, x3, [sp, #32]
        stp     x4, x5, [sp, #48]
        stp     x6, x7, [sp, #64]
        str     x8, [sp, #80]
        bl      wd_fire
        ldp     x0, x1, [sp, #16]
        ldp     x2, x3, [sp, #32]
        ldp     x4, x5, [sp, #48]
        ldp     x6, x7, [sp, #64]
        ldr     x8, [sp, #80]
        ldp     x10, x30, [sp]
        mov     sp, x10
        ADRL    x9, g_wd_owned
        stlr    wzr, [x9]
        ret
2:      STG     x13, g_wd_seen
        STG     xzr, g_wd_turn
        STG     xzr, g_wd_still
        STG     xzr, g_wd_state                 // WDS_WATCH
        b       8f
5:      LDG     x12, g_wd_fired                 // the core that restarts it hangs in the firmware
        sub     x12, x9, x12
        mov     x13, #FW_WAIT_S
        mul     x13, x13, x11
        cmp     x12, x13
        b.ls    8f
6:      mrs     x11, cntfrq_el0
        LDG     x12, g_wd_since
        sub     x12, x9, x12
        udiv    x12, x12, x11
        cmp     x12, #WD_HOUR
        b.hs    plat_reset
        mov     x12, #WDS_LEFT
        STG     x12, g_wd_state
        stp     x0, x30, [sp, #-32]!
        str     x17, [sp, #16]
        KPUTS   "watchdog: the firmware has not come back from the last call: no restart in the first hour\n"
        ldr     x17, [sp, #16]
        ldp     x0, x30, [sp], #32
8:      stlr    wzr, [x17]
9:      ret
        .size wd_look, . - wd_look

// wd_served() -> x0 = seconds since wd_start. Clobbers x9, x10.
wd_served:
        mrs     x9, cntvct_el0
        LDG     x10, g_wd_since
        sub     x9, x9, x10
        mrs     x10, cntfrq_el0
        udiv    x0, x9, x10
        ret

// wd_fire(): say it, remember it, restart. Returns only when the machine is
// to be left as it is, before any firmware call.
        .type wd_fire, %function
wd_fire:
        ENTER
        LDG     x9, g_wd_lost
        cbnz    x9, 0f                          // (wd_lost has said it)
        KPUTS   "\nwatchdog: the engine has made no step for "
        LDG     x0, g_wd_turn
        mrs     x9, cntfrq_el0
        udiv    x0, x0, x9
        bl      kputu
        KPUTS   " s\n"
0:      bl      wd_served
        mov     x20, x0
        LDG     x21, g_wd_nv
        LDG     x19, g_wd_count
        cmp     x20, #WD_HOUR
        b.lo    1f
        mov     x19, #0                         // it had served: a new count
        b       2f
1:      cmp     x19, #WD_MAX
        b.hs    6f
        cbz     x21, 7f
2:      add     x19, x19, #1
        cbz     x21, 5f
        ADRL    x22, g_wd_var
        ldr     x9, wd_magic
        stp     x9, x19, [x22]                  // WV_MAGIC, WV_COUNT
        bl      plat_unix_time
        stp     x0, x20, [x22, #WV_TIME]        // and WV_SERVED
        bl      mmu_fw_exec                     // the firmware's code may run now, on this core
        LDG     x9, g_efi_systab
        ldr     x9, [x9, #ST_RUNTIME]
        ldr     x9, [x9, #RT_SETVAR]
        ADRL    x0, wd_name
        ADRL    x1, wd_guid
        mov     x2, #WD_ATTR
        mov     x3, #WV_SIZE
        mov     x4, x22
        blr     x9
        LDG     x9, g_wd_state
        cbz     x9, 41f                         // WDS_WATCH: the loop turns again
        cbz     x0, 5f
        mov     x23, x0
        KPUTS   "watchdog: the firmware did not keep the count of restarts: status "
        mov     x0, x23
        bl      kputx
        KPUTS   "\n"
        cmp     x20, #WD_HOUR
        b.hs    5f
        KPUTS   "watchdog: no restart without it in the first hour\n"
        mov     x9, #WDS_LEFT
        STG     x9, g_wd_state
4:      wfi                                     // this core has let the firmware's code run: it is
        b       4b                              // not used again
41:     KPUTS   "watchdog: the engine works again: not restarted\n"
        b       4b
5:      mov     x9, #1
        STG     x9, g_wd_go
        KPUTS   "watchdog: restarting the machine, restart in a row: "
        mov     x0, x19
        bl      kputu
        KPUTS   "\n"
        bl      plat_clock_ns                   // the UART's last bytes
        mov     x19, x0
51:     bl      plat_clock_ns
        sub     x0, x0, x19
        ldr     x9, =20000000
        cmp     x0, x9
        b.lo    51b
        b       plat_reset
6:      KPUTS   "watchdog: not restarted: it was already restarted "
        mov     x0, x19
        bl      kputu
        KPUTS   " times in a row\n"
        b       8f
7:      KPUTS   "watchdog: not restarted: this machine cannot count its restarts, and it has served for less than an hour\n"
8:      mov     x9, #WDS_LEFT
        STG     x9, g_wd_state
        LEAVE
        .size wd_fire, . - wd_fire
        .ltorg

// wd_fault(): plat_exit asks: a fault while the machine was being restarted?
// Then it restarts, if that is counted or the machine had served an hour.
        .type wd_fault, %function
wd_fault:
        LDG     x9, g_wd_state
        cmp     x9, #WDS_FIRING
        b.ne    wd_stop
        LDG     x9, g_wd_go
        cbnz    x9, plat_reset
        stp     x29, x30, [sp, #-16]!
        bl      wd_served
        ldp     x29, x30, [sp], #16
        cmp     x0, #WD_HOUR
        b.hs    plat_reset
        b       wd_stop
        .size wd_fault, . - wd_fault

        .section .rodata
        .balign 8
wd_guid:        .word 0x7d3c54a1                // TIE's own
                .hword 0x9b0e, 0x4f6a
                .byte 0x8c, 0x21, 0x5e, 0x93, 0xd7, 0x40, 0x1b, 0x6f
wd_name:        .hword 'T', 'i', 'e', 'W', 'a', 't', 'c', 'h', 'd', 'o', 'g', 0
s_efi:          .asciz "watchdog: the last start ended because the engine stood still, or was lost\n"
s_lost_ended:   .asciz "watchdog: the engine has ended: every request gets an error\n"
s_j_sec:        .asciz "{\"seconds\":"
s_j_count:      .asciz ",\"restarts_in_a_row\":"
s_j_at:         .asciz ",\"restarted_at\":"
s_j_served:     .asciz ",\"served_s\":"
s_j_end:        .asciz "}"

        .bss
        .balign 64
g_wd_beat:      .skip 64                        // the loop's turns (http.s), on a line of its own
g_wd_next:      .quad 0                         // time of the next look
g_wd_armed:     .quad 0
g_wd_may:       .quad 0                         // 1: watchdog= allows restarts (armed: and another core watches the loop)
g_wd_lost:      .quad 0                         // when the machine restarts because the engine is lost (wd_lost), or 0
g_wd_last:      .quad 0                         // and of the last one
g_wd_since:     .quad 0                         // armed at
g_wd_limit:     .quad 0                         // watchdog=, in ticks
g_wd_seconds:   .quad 0
g_wd_seen:      .quad 0                         // the two counters at the last look
g_wd_eseen:     .quad 0
g_wd_still:     .quad 0                         // ticks without either
g_wd_turn:      .quad 0                         // ticks without a turn of the loop
g_wd_state:     .quad 0
g_wd_fired:     .quad 0
g_wd_go:        .quad 0                         // 1: the restart is counted, or may go without
g_wd_owned:     .quad 0                         // 1: a core is on wd_stack
g_wd_count:     .quad 0                         // restarts in a row before this start
g_wd_nv:        .quad 0                         // 1: the firmware keeps variables
g_wd_size:      .quad 0
g_wd_var:       .skip WV_SIZE
g_wd_lock:      .quad 0
        .balign 16
wd_stack:       .skip WD_STACK
