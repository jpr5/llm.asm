// ============================================================================
// cfg.s -- \LLM.CFG: "key=value" lines, '#' comments. Values stay in the file
// buffer (NUL-terminated in place); g_cfg holds one pointer per known key.
//
//   mode=server|console   default server (console is also the fallback when
//                         no network comes up)
//   model=FILE            payload file in the volume root (default MODEL.BIN)
//   threads=N             0 or absent: the engine's own default
//   ctx=N                 context length, 0 or absent: the engine's default
//   port=N                HTTP listen port (default 8080)
//   token=SECRET          require "Authorization: Bearer SECRET" on /v1/*
//                         (TIE_TOKEN in the cloud's user data wins, metadata.s)
//   name=ID               model id reported by the API (default: engine's)
//   prompt=TEXT           console mode: answer this prompt once and exit
//   max_tokens=N          default completion length
//   engine=TEXT           passed to the engine untouched
//   onexit=poweroff|halt|reboot   default poweroff
//   ip=A.B.C.D/LEN        static address instead of DHCP;  gw=A.B.C.D
//   trace=1               print every step of network card bring-up
//   uart=KIND:HEXADDR     console UART instead of the ACPI SPCR's:
//                         pl011, 8250 (byte registers), 8250w (32-bit
//                         registers), or pciserial:<PCI I/O window base>
//                         for a 16550 PCI card (QEMU pci-serial)
//   power=off|ged:HEXADDR|pl061:HEXADDR,PIN[,SLEEPPIN]
//                         stop signal source instead of the ACPI scan (power.s)
//   stop_ms=N             a request in flight at a stop request is cut short
//                         after N milliseconds (default 2000)
//   sleep_button=off|reboot|ignore   what the sleep button does (power.s)
//   gvnic=gqi-qpl|gqi-rda|dqo-qpl|dqo-rda
//                         gVNIC queue format instead of the driver's choice
//   metadata=auto|off|aws|azure|gcp
//                         where to look for TIE_TOKEN (metadata.s); auto: the
//                         cloud of the network card, none for virtio-net
//   metadata_addr=A.B.C.D[:PORT]
//                         metadata service address instead of 169.254.169.254:80
//   slots=N               requests the engine runs at once, 1..16 (default 4;
//                         engines without batched decode run one)
//   queue=N               requests that may wait for a slot (default 16);
//                         one more is answered 503
//   allow_unprotected_memory=1
//                         serve even without memory protection (no page
//                         tables of our own; x86: no NX), with a warning;
//                         TIE_ALLOW_UNPROTECTED_MEMORY in the user data wins (main.s)
//   tcp_peer_conns=N      the TCP per-peer cap: connections (and handshakes)
//                         one client address may hold, 1..32 (default 16,
//                         TCP_PEER_MAX); TIE_TCP_PEER_CONNS in the user data
//                         wins (tcp.s)
//   allow_unprotected_tcp=1
//                         no TCP per-peer cap, with a warning;
//                         TIE_ALLOW_UNPROTECTED_TCP in the user data wins
//   verify=0            no model check: the payload file is not compared with
//                         its check file (MODEL.CRC beside MODEL.BIN; verify.s)
//   model_sha256=HEX, model_crc=HEX, engine_version=V, engine_commit=C
//                         what a replay receipt says of the image (receipt.s),
//                         written by scripts/dist/raw-image.sh: the payload
//                         file's sha256, and the CRC at offset 28 of the
//                         MODEL.CRC made with it
// ============================================================================

        .include "bm.inc"

        .text
        .global cfg_parse, cfg_defaults, cfg_check

// cfg_parse(x0 = buffer, x1 = length); the buffer has room for one more byte
        .type cfg_parse, %function
cfg_parse:
        ENTER
        mov     x19, x0
        add     x20, x0, x1                     // end
        strb    wzr, [x20]
.Lline:
        cmp     x19, x20
        b.hs    .Ldone
        mov     x21, x19                        // line start
1:      cmp     x19, x20                        // find the end of the line
        b.hs    2f
        ldrb    w9, [x19]
        cmp     w9, #'\n'
        b.eq    2f
        cmp     w9, #'\r'
        b.eq    2f
        add     x19, x19, #1
        b       1b
2:      mov     x22, x19                        // line end
        cmp     x19, x20
        b.hs    3f
        strb    wzr, [x19], #1
3:      ldrb    w9, [x21]
        cbz     w9, .Lline
        cmp     w9, #'#'
        b.eq    .Lline
        mov     x23, x21                        // find '='
4:      ldrb    w9, [x23]
        cbz     w9, .Lline
        cmp     w9, #'='
        b.eq    5f
        add     x23, x23, #1
        b       4b
5:      strb    wzr, [x23], #1                  // x21 = key, x23 = value
        ADRL    x24, cfg_keys
        mov     x25, #0
6:      cmp     x25, #CFG_COUNT
        b.hs    .Lline
        mov     x0, x21
        mov     x1, x24
        bl      k_streq
        cbnz    x0, 7f
        mov     x0, x24
        bl      k_strlen
        add     x24, x24, x0
        add     x24, x24, #1
        add     x25, x25, #1
        b       6b
7:      ADRL    x9, g_cfg
        str     x23, [x9, x25, lsl #3]
        b       .Lline
.Ldone:
        LEAVE
        .size cfg_parse, . - cfg_parse

        .type cfg_defaults, %function
cfg_defaults:
        ADRL    x9, g_cfg
        ldr     x10, [x9, #CFG_MODEL]
        cbnz    x10, 1f
        ADRL    x10, s_def_model
        str     x10, [x9, #CFG_MODEL]
1:      ldr     x10, [x9, #CFG_MODE]
        cbnz    x10, 2f
        ADRL    x10, s_def_mode
        str     x10, [x9, #CFG_MODE]
2:      ldr     x10, [x9, #CFG_PORT]
        cbnz    x10, 3f
        ADRL    x10, s_def_port
        str     x10, [x9, #CFG_PORT]
3:      ret
        .size cfg_defaults, . - cfg_defaults

// cfg_check() -> x0 = 0, or the message (NUL-terminated): a key that takes a
// number has something else, "8k" for example, which k_atou would read as 8.
// Digits are a number, up to 18 of them; "auto" is the engine's or the
// platform's own choice where 0 is that (cfg_nums). watchdog= and
// tcp_peer_conns= say so themselves and keep their default. (A leaf but for
// put, which leaves x10 to x15 alone.)
        .type cfg_check, %function
cfg_check:
        ADRL    x10, cfg_nums
1:      ldrb    w11, [x10]                      // the key's place
        cmp     w11, #0xFF
        b.eq    6f
        ldrb    w12, [x10, #1]                  // whether "auto" is one
        ADRL    x9, g_cfg
        ldr     x13, [x9, x11, lsl #3]
        cbz     x13, 5f
        cbz     w12, 2f
        ldrb    w9, [x13]
        cmp     w9, #'a'
        b.ne    2f
        ldrb    w9, [x13, #1]
        cmp     w9, #'u'
        b.ne    7f
        ldrb    w9, [x13, #2]
        cmp     w9, #'t'
        b.ne    7f
        ldrb    w9, [x13, #3]
        cmp     w9, #'o'
        b.ne    7f
        ldrb    w9, [x13, #4]
        cbz     w9, 5f
        b       7f
2:      mov     x14, #0
3:      ldrb    w9, [x13, x14]
        cbz     w9, 4f
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    7f
        add     x14, x14, #1
        cmp     x14, #18
        b.ls    3b
        b       7f
4:      cbz     x14, 7f                         // nothing after the =
5:      add     x10, x10, #2
        b       1b
6:      mov     x0, #0
        ret
7:      mov     x15, x30
        ADRL    x0, cfg_msg
        ADRL    x1, s_bad_line
        mov     x2, #64
        bl      put
        ADRL    x1, cfg_keys                    // the key's name
8:      cbz     x11, 10f
9:      ldrb    w9, [x1], #1
        cbnz    w9, 9b
        sub     x11, x11, #1
        b       8b
10:     mov     x2, #64
        bl      put
        mov     w9, #'='
        strb    w9, [x0], #1
        mov     x1, x13
        mov     x2, #40                         // as much of the value as says which line it is
        bl      put
        ADRL    x1, s_bad_num
        ADRL    x9, s_bad_auto
        cmp     w12, #0
        csel    x1, x9, x1, ne
        mov     x2, #128
        bl      put
        ADRL    x0, cfg_msg
        ret     x15
        .size cfg_check, . - cfg_check

// put(x0 = where, x1 = text, x2 = at most) -> x0 behind it, NUL-terminated
        .type put, %function
put:
1:      ldrb    w9, [x1], #1
        cbz     w9, 2f
        strb    w9, [x0], #1
        subs    x2, x2, #1
        b.ne    1b
2:      strb    wzr, [x0]
        ret
        .size put, . - put

        .section .rodata
cfg_nums:                                       // the keys that take a number: place, whether "auto" is one
        .byte   CFG_CTX / 8, 1
        .byte   CFG_THREADS / 8, 1
        .byte   CFG_SLOTS / 8, 1
        .byte   CFG_MAXTOK / 8, 1
        .byte   CFG_QUEUE / 8, 0
        .byte   CFG_PORT / 8, 0
        .byte   CFG_STOP_MS / 8, 0
        .byte   0xFF
s_bad_line:     .asciz "error: this line of LLM.CFG is unclear: \""
s_bad_num:      .asciz "\": digits alone\n"
s_bad_auto:     .asciz "\": digits alone, or auto\n"
cfg_keys:                                       // order = CFG_* offsets
        .asciz  "mode"
        .asciz  "model"
        .asciz  "threads"
        .asciz  "ctx"
        .asciz  "port"
        .asciz  "token"
        .asciz  "name"
        .asciz  "prompt"
        .asciz  "engine"
        .asciz  "onexit"
        .asciz  "ip"
        .asciz  "gw"
        .asciz  "max_tokens"
        .asciz  "trace"
        .asciz  "uart"
        .asciz  "power"
        .asciz  "stop_ms"
        .asciz  "sleep_button"
        .asciz  "gvnic"
        .asciz  "metadata"
        .asciz  "metadata_addr"
        .asciz  "slots"
        .asciz  "queue"
        .asciz  "allow_unprotected_memory"
        .asciz  "tcp_peer_conns"
        .asciz  "allow_unprotected_tcp"
        .asciz  "verify"
        .asciz  "model_sha256"
        .asciz  "model_crc"
        .asciz  "engine_version"
        .asciz  "engine_commit"
        .asciz  "watchdog"
        .asciz  "attest_open"
.ifdef BM_SELFTEST
        .asciz  "selftest"
.endif
s_def_model:    .asciz "MODEL.BIN"
s_def_mode:     .asciz "server"
s_def_port:     .asciz "8080"

        .bss
        .balign 8
        .global g_cfg
g_cfg:  .skip   8 * CFG_COUNT
cfg_msg: .skip  256
