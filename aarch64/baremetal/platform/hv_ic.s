// ============================================================================
// hv_ic.s -- the Hyper-V shutdown channel: how a stop or restart request
// reaches a Hyper-V (Azure) guest. A generation 2 VM has no ACPI power
// button; the host sends a message on a small VMBus channel and the guest
// answers it.
//
// Written from [linux] drivers/hv/hv_util.c (shutdown_onchannelcallback),
// drivers/hv/channel_mgmt.c (vmbus_prep_negotiate_resp) and the structures
// of include/linux/hyperv.h (v6.6).
//
// A message is an in-band packet: {u32 flags, u32 msgsize} (pipe header),
// then {u16 framework major, minor; u16 icmsgtype; u16 message major, minor;
// u16 icmsgsize; u32 status; u8 transaction id; u8 icflags; u8[2]} (28 bytes
// with the pipe header), then the body:
//   NEGOTIATE (0)  {u16 framework versions, u16 message versions, u32, then
//                  that many {u16 major, u16 minor}}. The answer keeps one
//                  of each: framework 3.0 (else 1.0), message 3.2, 3.1, 3.0
//                  or 1.0, whichever the host lists first in that order.
//   SHUTDOWN (3)   {u32 reason, u32 timeout, u32 flags, text}. Flags 0 and 1
//                  ask for power-off, 2 and 3 for a restart.
// The answer is the same packet sent back with status and icflags set
// (transaction | response), under the transaction id of the request.
// The host may take a channel back and offer it again once the guest runs:
// every offered channel of the shutdown type is opened (up to IC_MAX) and
// polled, and channel messages that arrive after start are read on every
// poll, as in hv_ic.asm.
// ============================================================================

        .include "bm.inc"
        .include "hv.inc"

        .equ    IC_RING_PAGES,  4
        .equ    IC_BUF,         4096
        .equ    IC_HDR,         28
        .equ    HV_E_FAIL,      0x80004005
        .equ    IC_MAX,         4               // shutdown channels followed
        .equ    MSG_OFFER,      1
        .equ    MSG_RESCIND,    2
        .equ    MSG_BYTES,      240

        .text
        .global hv_ic_init, hv_ic_poll

// hv_ic_init() -> x0 = 0 when at least one shutdown channel is open
        .type hv_ic_init, %function
hv_ic_init:
        ENTER
        bl      vmbus_init
        cbnz    x0, 8f
        ADRL    x9, g_cfg
        ldr     x0, [x9, #CFG_TRACE]
        bl      cfg_num
        STG     x0, g_ic_trace
        mov     x19, #0                         // offer index
1:      mov     x0, x19
        bl      vmbus_offer_at
        cbz     x0, 2f
        bl      ic_try
        add     x19, x19, #1
        b       1b
2:      LDG     x9, g_ic_n
        cmp     x9, #0
        cset    x0, eq
        b       9f
8:      mov     x0, #1
9:      LEAVE
        .size hv_ic_init, . - hv_ic_init

// ic_try(x0 = offer): opened in a free slot when it is a primary channel of
// the shutdown type that is not open yet
ic_try:
        ENTER
        mov     x19, x0
        ldr     w9, [x19, #OF_SUB]
        cbnz    w9, 9f
        ADRL    x1, ic_guid
        mov     x2, #16
        bl      k_memeq
        cbz     x0, 9f
        ADRL    x20, g_ics
        ADRL    x21, g_ic_on
        mov     x22, #-1                        // first free slot
        mov     x23, #0
        ldr     w11, [x19, #OF_RELID]
        mov     x12, #CH_SIZE
1:      ldr     x9, [x21, x23, lsl #3]
        cbz     x9, 2f
        madd    x9, x23, x12, x20
        ldr     x9, [x9, #CH_RELID]
        cmp     x9, x11                         // this channel is open already
        b.eq    9f
        b       3f
2:      cmp     x22, #0
        csel    x22, x23, x22, lt
3:      add     x23, x23, #1
        cmp     x23, #IC_MAX
        b.lo    1b
        tbnz    x22, #63, 9f
        madd    x0, x22, x12, x20
        mov     x1, x19
        mov     x2, #IC_RING_PAGES
        mov     x3, #IC_RING_PAGES
        bl      vmbus_open
        cbnz    x0, 4f
        mov     x9, #1
        str     x9, [x21, x22, lsl #3]
        LDG     x9, g_ic_n
        add     x9, x9, #1
        STG     x9, g_ic_n
        KPUTS   "hv_ic: shutdown channel open, relid "
        ldr     w0, [x19, #OF_RELID]
        bl      kputu
        KPUTS   "\n"
        b       9f
4:      KPUTS   "hv_ic: shutdown channel relid "
        ldr     w0, [x19, #OF_RELID]
        bl      kputu
        KPUTS   " did not open\n"
9:      LEAVE

// ic_rescind(w0 = child relid): the host took that channel back. One of ours
// is dropped and the relid released; any other is only reported.
ic_rescind:
        ENTER
        mov     w19, w0
        ADRL    x20, g_ics
        ADRL    x21, g_ic_on
        mov     x22, #0
1:      ldr     x9, [x21, x22, lsl #3]
        cbz     x9, 2f
        ldr     x9, [x20, #CH_RELID]
        cmp     x9, x19
        b.eq    3f
2:      add     x20, x20, #CH_SIZE
        add     x22, x22, #1
        cmp     x22, #IC_MAX
        b.lo    1b
        KPUTS   "vmbus: channel "
        mov     x0, x19
        bl      kputu
        KPUTS   " rescinded by the host\n"
        b       9f
3:      str     xzr, [x21, x22, lsl #3]
        LDG     x9, g_ic_n
        sub     x9, x9, #1
        STG     x9, g_ic_n
        KPUTS   "hv_ic: shutdown channel relid "
        mov     x0, x19
        bl      kputu
        KPUTS   " rescinded, released\n"
        mov     w0, w19
        bl      vmbus_release
9:      LEAVE

// ic_pick(x0 = versions offered, x1 = how many, x2 = versions wanted, best
// first, ending in 0; each a u32 {u16 major, u16 minor}) -> x0 = the first
// wanted one that is offered, or 0. Clobbers x9-x12.
ic_pick:
1:      ldr     w9, [x2], #4
        cbz     w9, 3f
        mov     x10, #0
2:      cmp     x10, x1
        b.hs    1b
        ldr     w11, [x0, x10, lsl #2]
        add     x10, x10, #1
        cmp     w11, w9
        b.ne    2b
3:      mov     x0, x9
        ret

// hv_ic_poll() -> x0 = 0 nothing asked, 1 power off, 2 restart. Answers
// whatever the host has sent.
        .type hv_ic_poll, %function
hv_ic_poll:
        ENTER
        mov     x19, #0                         // result: the first request counts
        mov     x20, #4                         // channel messages per call
1:      ADRL    x0, g_ic_msg
        bl      vmbus_late
        cbz     x0, 4f
        cmp     x0, #MSG_RESCIND
        b.eq    2f
        cmp     x0, #MSG_OFFER
        b.ne    3f
        cbz     x1, 3f
        mov     x0, x1
        bl      ic_try
        b       3f
2:      ADRL    x9, g_ic_msg
        ldr     w0, [x9, #8]                    // child_relid
        bl      ic_rescind
3:      subs    x20, x20, #1
        b.ne    1b
4:      ADRL    x21, g_ics
        ADRL    x22, g_ic_on
        mov     x23, #0
5:      ldr     x9, [x22, x23, lsl #3]
        cbz     x9, 6f
        mov     x0, x21
        bl      ic_chan_poll
        cmp     x19, #0
        csel    x19, x0, x19, eq
6:      add     x21, x21, #CH_SIZE
        add     x23, x23, #1
        cmp     x23, #IC_MAX
        b.lo    5b
        mov     x0, x19
        LEAVE
        .size hv_ic_poll, . - hv_ic_poll

// ic_trace(x0 = channel, w1 = message type, w2 = flags or -1), trace=1 only
ic_trace:
        LDG     x9, g_ic_trace
        cbz     x9, 1f
        ENTER
        mov     x19, x0
        mov     w20, w1
        mov     w21, w2
        KPUTS   "hv_ic: relid "
        ldr     x0, [x19, #CH_RELID]
        bl      kputu
        KPUTS   " message "
        mov     x0, x20
        bl      kputu
        cmn     w21, #1
        b.eq    2f
        KPUTS   " flags "
        mov     x0, x21
        bl      kputu
2:      KPUTS   "\n"
        LEAVE
1:      ret

// ic_chan_poll(x0 = channel) -> x0 as hv_ic_poll, for that channel
ic_chan_poll:
        ENTER   16
        mov     x28, #0                         // result
        mov     x19, x0
        ADRL    x20, g_ic_buf
        mov     x27, #4                         // packets per call
.Lic_next:
        mov     x0, x19
        mov     x1, x20
        mov     x2, #IC_BUF
        bl      vmbus_peek
        cbz     x0, .Lic_ret
        mov     x21, x0
        ldrh    w9, [x20]
        cmp     w9, #PKT_INBAND
        b.ne    .Lic_drop
        cmp     x21, #IC_BUF
        b.hi    .Lic_drop
        ldrh    w22, [x20, #2]
        lsl     x22, x22, #3                    // where the message starts
        cmp     x22, #16
        b.lo    .Lic_drop
        ldr     x9, [x20, #8]                   // the request's transaction id
        str     x9, [sp, #104]
        add     x9, x22, #IC_HDR
        cmp     x9, x21
        b.hi    .Lic_drop
        sub     x23, x21, x22                   // its length
        add     x24, x20, x22                   // the message
        mov     x0, x19
        ldrh    w1, [x24, #12]                  // icmsgtype
        mov     w2, #-1
        cmp     w1, #3
        b.ne    1f
        cmp     x23, #IC_HDR + 12
        b.lo    1f
        ldr     w2, [x24, #IC_HDR + 8]
1:      bl      ic_trace
        ldrh    w9, [x24, #12]
        cbz     w9, .Lic_nego
        cmp     w9, #3
        b.ne    .Lic_bad
        cmp     x23, #IC_HDR + 12
        b.lo    .Lic_bad
        ldr     w9, [x24, #IC_HDR + 8]          // flags
        cmp     w9, #3
        b.hi    .Lic_bad
        str     wzr, [x24, #20]                 // status: accepted
        mov     x10, #1
        cmp     w9, #2
        cinc    x10, x10, hs
        cbnz    x28, .Lic_send                  // the first request counts
        mov     x28, x10
        b       .Lic_send
.Lic_nego:
        cmp     x23, #IC_HDR + 16
        b.lo    .Lic_bad
        ldrh    w25, [x24, #IC_HDR]             // framework versions
        ldrh    w26, [x24, #IC_HDR + 2]         // message versions
        add     x9, x25, x26
        lsl     x9, x9, #2
        add     x9, x9, #IC_HDR + 8
        cmp     x9, x23
        b.hi    .Lic_bad
        add     x0, x24, #IC_HDR + 8
        mov     x1, x25
        ADRL    x2, ic_fw
        bl      ic_pick
        str     w0, [sp, #96]
        add     x0, x24, #IC_HDR + 8
        add     x0, x0, x25, lsl #2
        mov     x1, x26
        ADRL    x2, ic_sd
        bl      ic_pick
        ldr     w9, [sp, #96]
        mov     w10, #0x10
        strh    w10, [x24, #18]                 // icmsgsize
        cmp     w9, #0
        ccmp    w0, #0, #4, ne
        cset    w10, ne                         // 1: both found
        strh    w10, [x24, #IC_HDR]
        strh    w10, [x24, #IC_HDR + 2]
        stp     w9, w0, [x24, #IC_HDR + 8]
        b       .Lic_send
.Lic_bad:
        ldr     w9, =HV_E_FAIL
        str     w9, [x24, #20]
.Lic_send:
        mov     w9, #5                          // transaction | response
        strb    w9, [x24, #25]
        // the descriptor of the answer in front of the message
        sub     x1, x24, #16
        mov     w9, #PKT_INBAND
        strh    w9, [x1]
        mov     w9, #2
        strh    w9, [x1, #2]
        add     x9, x23, #16 + 7
        lsr     x9, x9, #3
        strh    w9, [x1, #4]
        strh    wzr, [x1, #6]
        ldr     x9, [sp, #104]
        str     x9, [x1, #8]
        mov     x0, x19
        mov     x2, #16
        mov     x3, x24
        mov     x4, x23
        bl      vmbus_write
.Lic_drop:
        mov     x0, x19
        bl      vmbus_next
        subs    x27, x27, #1
        b.ne    .Lic_next
.Lic_ret:
        mov     x0, x28
        LEAVE   16
        .ltorg

        .section .rodata
        .balign 4
// interface type 0e0b6031-5213-4934-818b-38d90ced39db ([linux] HV_SHUTDOWN_GUID)
ic_guid:        .byte 0x31, 0x60, 0x0b, 0x0e, 0x13, 0x52, 0x34, 0x49
                .byte 0x81, 0x8b, 0x38, 0xd9, 0x0c, 0xed, 0x39, 0xdb
ic_fw:          .long 0x00000003, 0x00000001, 0         // 3.0, 1.0 (major in the low half)
ic_sd:          .long 0x00020003, 0x00010003, 0x00000003, 0x00000001, 0

        .bss
        .balign 8
g_ics:          .skip CH_SIZE * IC_MAX          // the shutdown channels
g_ic_on:        .skip 8 * IC_MAX                // 1: that slot's channel is open
g_ic_n:         .quad 0
g_ic_trace:     .quad 0
g_ic_msg:       .skip MSG_BYTES                 // a channel message after start
g_ic_buf:       .skip IC_BUF
