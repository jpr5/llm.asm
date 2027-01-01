// ============================================================================
// tcp.s -- TCP for a server: passive open only, a handful of connections.
//
// What is there: three-way handshake (MSS option), in-order receive into a
// per-connection buffer, cumulative ACKs, send buffer with retransmission
// (timeout with exponential backoff, go-back-N), peer window respected with
// a zero-window probe, FIN in both directions, RST in and out.
// What is not: out-of-order reassembly (such segments are dropped and
// re-ACKed), congestion control, window scaling, SACK, timestamps, delayed
// ACK, Nagle, urgent data, active open, simultaneous open.
//
// The application polls: it looks at T_RX / T_RX_LEN and the TF_* flags,
// queues bytes with tcp_write / tcp_send_all and ends with tcp_close or
// tcp_abort. A record is reused once the application has let go of it and the
// connection is finished. A record still in its handshake belongs to nobody
// yet: it is freed here when it dies. A SYN for a peer and port that have a
// record, and a SYN that finds every record in use, are handled in tcp_input.
// One peer address holds at most the TCP per-peer cap's records (16 by
// default, see tcp_cap_parse), in whatever state; its next SYN, and a SYN
// cookie of its coming back, are dropped until one of them ends, so one host
// cannot hold every record and leave the others to cookies. The last TCP_KEEP
// records go to addresses that hold none.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    F_FIN,          1
        .equ    F_SYN,          2
        .equ    F_RST,          4
        .equ    F_PSH,          8
        .equ    F_ACK,          16
        .equ    RTO_NS,         500000000
        .equ    MAX_BACKOFF,    8
        .equ    SYN_RETRIES,    4               // SYN-ACK sent again after 0.5, 1, 2, 4 s; given up 8 s later
        .equ    LATE_SYN,       0x100000        // a SYN this far or less behind T_RCV_NXT is a copy of the first
        .equ    LINGER_NS,      1000000000      // a closed connection silent this long gives way to a new SYN
        .equ    IP_TCP_HDR,     40              // segment size = g_nic_mtu (nic.s) less this
        .equ    SEND_STALL_NS,  10000000000     // tcp_send_all waits this long in all for one peer's window
        .equ    CLOSE_MAX_NS,   10000000000     // a closed connection has this long to take what is queued
        .equ    COOKIE_SHIFT,   36              // a SYN cookie's time slot: 2^36 ns, 69 s; this one and the last are good
        .equ    MSS_ENTRIES,    6
        .equ    RST_LINES,      16              // resets that the console tells of after a start: nobody gets more out of it

        .text
        .global big_init, big_of, big_take, big_drop
        .global tcp_init, tcp_input, tcp_timers, tcp_write, tcp_send_all
        .global tcp_close, tcp_abort, tcp_flush, g_tcbs, g_tcp_port, g_tcp_why, g_steps_ns
        .ifdef BM_TLS
        .global tcp_reset
        .endif

// tcp_init() -> x0 = 0; buffers for every connection record
        .type tcp_init, %function
tcp_init:
        ENTER
        ADRL    x19, g_cfg                      // the per-peer cap from LLM.CFG; the
        mov     x0, #TCP_PEER_MAX               // user data may change it (tcp_cap_note)
        STG     x0, g_tcp_cap
        ldr     x20, [x19, #CFG_PEERS]
        cbz     x20, 2f
        mov     x0, x20
        bl      k_strlen
        mov     x1, x0
        mov     x0, x20
        bl      tcp_cap_parse
        cmn     x0, #1
        b.ne    1f
        KPUTS   "tcp: tcp_peer_conns= in LLM.CFG is not 1 to 32: the default is kept\n"
        b       2f
1:      STG     x0, g_tcp_cap
2:      ldr     x0, [x19, #CFG_TCP_OFF]
        cbz     x0, 3f
        ADRL    x1, s_tcp_one
        bl      k_streq
3:      STG     x0, g_tcp_cap_off
        bl      tcp_cap_apply
        ADRL    x19, g_tcbs
        mov     x20, #0
1:      mov     x0, #TCP_RAW_SIZE
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x19, #T_RX]
        mov     x0, #TCP_TX_SIZE
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x19, #T_TX]
        add     x19, x19, #T_SIZE
        add     x20, x20, #1
        cmp     x20, #TCP_MAX_CONN
        b.lo    1b
        mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      LEAVE
        .size tcp_init, . - tcp_init

// ----------------------------------------------------------------------------
// tcp_isn(x0 = tcb, peer and ports filled in) -> w0 = initial sequence number
// as RFC 6528 has it: a clock that ticks every 4 us plus SipHash-2-4 of the
// local address, the peer's address and both ports under the ISN key
// (siphash.s). A peer cannot tell from its own connections what another
// peer's numbers are; the same peer and ports get numbers that move on with
// the clock, so segments of an old connection do not fit a new one.
// Clobbers x1-x2, x9-x17.
// ----------------------------------------------------------------------------
        .type tcp_isn, %function
tcp_isn:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        LDG     w9, g_net_ip
        ldr     w10, [x0, #T_PEER_IP]
        ldr     w11, [x0, #T_PEER_PORT]         // and the local port
        stp     w9, w10, [sp, #16]
        str     w11, [sp, #24]
        ADRL    x0, g_net_key                   // the ISN key
        add     x1, sp, #16
        mov     x2, #12
        bl      siphash24
        str     x0, [sp, #16]
        bl      plat_clock_ns
        mov     x9, #4000
        udiv    x0, x0, x9                      // 4 us ticks
        ldr     x9, [sp, #16]
        add     w0, w0, w9
        ldp     x29, x30, [sp], #32
        ret
        .size tcp_isn, . - tcp_isn

// ----------------------------------------------------------------------------
// tcp_xmit(x0 = tcb, w1 = flags, x2 = data, x3 = length, w4 = sequence number)
// One segment with the current acknowledgement and window.
// ----------------------------------------------------------------------------
        .type tcp_xmit, %function
tcp_xmit:
        ENTER
        mov     x19, x0
        mov     w20, w1
        mov     x21, x3
        ADRL    x22, g_net_tx
        add     x23, x22, #34                   // TCP header
        ldrh    w9, [x19, #T_LOCAL_PORT]
        strh    w9, [x23]
        ldrh    w9, [x19, #T_PEER_PORT]
        strh    w9, [x23, #2]
        rev     w9, w4
        str     w9, [x23, #4]
        ldr     w9, [x19, #T_RCV_NXT]
        rev     w9, w9
        str     w9, [x23, #8]
        mov     x24, #20                        // header length
        tbz     w20, #1, 1f
        mov     x24, #24                        // SYN carries the MSS option:
        LDG     x9, g_nic_mtu                   // kind 2, length 4, the card's MTU less
        sub     w9, w9, #IP_TCP_HDR             // the two headers
        rev16   w9, w9
        mov     w10, #0x0402
        orr     w9, w10, w9, lsl #16
        str     w9, [x23, #20]
1:      lsl     w9, w24, #2                     // data offset in the high nibble
        strb    w9, [x23, #12]
        strb    w20, [x23, #13]
        mov     x0, x19                         // window: room left for the request
        bl      tcp_room
        ldr     x9, [x19, #T_RX_LEN]
        sub     x9, x0, x9
        mov     x10, #0xFFFF
        cmp     x9, x10
        csel    x9, x9, x10, lo
        rev16   w9, w9
        strh    w9, [x23, #14]
        str     wzr, [x23, #16]                 // checksum, urgent pointer
        cbz     x21, 2f
        add     x0, x23, x24
        mov     x1, x2
        mov     x2, x21
        bl      k_memcpy
2:      add     x25, x24, x21                   // TCP length
        LDG     w26, g_net_ip
        ldr     w27, [x19, #T_PEER_IP]
        // pseudo header: both addresses, protocol 6, TCP length
        and     x2, x26, #0xFFFF
        add     x2, x2, x26, lsr #16
        and     x9, x27, #0xFFFF
        add     x2, x2, x9
        add     x2, x2, x27, lsr #16
        add     x2, x2, #0x0600
        rev16   w9, w25
        and     x9, x9, #0xFFFF
        add     x2, x2, x9
        mov     x0, x23
        mov     x1, x25
        bl      inet_sum
        mvn     w0, w0
        strh    w0, [x23, #16]
        add     x0, x19, #T_MAC
        mov     w1, w27
        mov     w2, #6
        mov     x3, x25
        mov     w4, w26
        bl      ip_send
        ldr     w9, [x19, #T_FLAGS]
        and     w9, w9, #~TF_ACK_NOW
        str     w9, [x19, #T_FLAGS]
        tbz     w20, #2, 3f
        mov     x0, x19
        bl      tcp_tell
3:      LEAVE
        .size tcp_xmit, . - tcp_xmit

// tcp_tell(x0 = tcb): a line on the console about the reset just sent, for the first
// RST_LINES of them after a start: the client's port, how far its connection was, and
// why (g_tcp_why, set by whoever ends it). Not its address: the cloud keeps the console.
        .type tcp_tell, %function
tcp_tell:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        LDG     w9, g_tcp_told
        cmp     w9, #RST_LINES
        b.hs    1f
        add     w9, w9, #1
        STG     w9, g_tcp_told
        KPUTS   "tcp: reset sent: client port "
        ldrh    w0, [x19, #T_PEER_PORT]
        rev16   w0, w0
        bl      kputu
        KPUTS   ", connection "
        ldr     w9, [x19, #T_STATE]
        ADRL    x10, tcp_states
        ldr     x0, [x10, x9, lsl #3]
        bl      kputs
        KPUTS   ", "
        LDG     w9, g_tcp_why
        ADRL    x10, tcp_whys
        ldr     x0, [x10, x9, lsl #3]
        bl      kputs
        KPUTS   "\n"
1:      STG     wzr, g_tcp_why
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size tcp_tell, . - tcp_tell
        .ltorg

// tcp_syn_numbers(x19 = tcb, x22 = the SYN's TCP header, w26 = its sequence number, x24 = its header's length): what
// the record takes from a SYN, and our own first sequence number. Clobbers x0-x2, x9-x17.
tcp_syn_numbers:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        add     w9, w26, #1
        str     w9, [x19, #T_RCV_NXT]
        ldrh    w9, [x22, #14]
        rev16   w9, w9
        str     w9, [x19, #T_SND_WND]
        mov     x0, x22
        mov     x1, x24
        bl      tcp_syn_mss
        str     w0, [x19, #T_MSS]
        mov     x0, x19
        bl      tcp_isn
        str     w0, [x19, #T_SND_UNA]
        ldp     x29, x30, [sp], #16
        ret

// tcp_arm(x19 = tcb): (re)start the retransmission timer. Clobbers x0, x9-x12.
tcp_arm:
        stp     x29, x30, [sp, #-16]!
        bl      plat_clock_ns
        ldr     w9, [x19, #T_BACKOFF]
        mov     w10, #4
        cmp     w9, w10
        csel    w9, w9, w10, lo
        ldr     x10, =RTO_NS
        lsl     x10, x10, x9
        add     x0, x0, x10
        str     x0, [x19, #T_RTO_AT]
        ldp     x29, x30, [sp], #16
        ret
        .ltorg

// ----------------------------------------------------------------------------
// tcp_flush(x0 = tcb): send what the peer's window allows, then FIN if it is
// due, or a bare ACK if one is owed.
// ----------------------------------------------------------------------------
        .type tcp_flush, %function
tcp_flush:
        ENTER
        mov     x19, x0
        ldr     w9, [x19, #T_STATE]
        cmp     w9, #TS_OPEN
        b.ne    9f
        ldr     w9, [x19, #T_FLAGS]
        tbnz    w9, #4, 9f                      // dead
1:      ldr     x20, [x19, #T_TX_LEN]
        ldr     w21, [x19, #T_SENT]
        subs    x22, x20, x21                   // not yet sent
        b.eq    3f
        ldr     w9, [x19, #T_SND_WND]
        subs    x9, x9, x21                     // window left
        b.ls    3f
        cmp     x22, x9
        csel    x22, x22, x9, lo
        ldr     w9, [x19, #T_MSS]
        cmp     x22, x9
        csel    x22, x22, x9, lo
        ldr     w4, [x19, #T_SND_UNA]
        add     w4, w4, w21
        mov     x0, x19
        mov     w1, #(F_ACK | F_PSH)
        ldr     x2, [x19, #T_TX]
        add     x2, x2, x21
        mov     x3, x22
        bl      tcp_xmit
        add     w21, w21, w22
        str     w21, [x19, #T_SENT]
        ldr     x9, [x19, #T_RTO_AT]
        cbnz    x9, 1b
        bl      tcp_arm
        b       1b
3:      cmp     x20, x21                        // data held back by a closed window:
        b.eq    31f                             // keep a timer running to probe it
        ldr     x9, [x19, #T_RTO_AT]
        cbnz    x9, 31f
        bl      tcp_arm
31:     ldr     w9, [x19, #T_FLAGS]
        and     w10, w9, #(TF_FIN_QUEUED | TF_FIN_SENT)
        cmp     w10, #TF_FIN_QUEUED
        b.ne    4f
        cmp     x20, x21                        // everything before it is out
        b.ne    4f
        orr     w9, w9, #TF_FIN_SENT
        str     w9, [x19, #T_FLAGS]
        ldr     w4, [x19, #T_SND_UNA]
        add     w4, w4, w21
        mov     x0, x19
        mov     w1, #(F_ACK | F_FIN)
        mov     x3, #0
        bl      tcp_xmit
        ldr     x9, [x19, #T_RTO_AT]
        cbnz    x9, 9f
        bl      tcp_arm
        b       9f
4:      tbz     w9, #3, 9f                      // TF_ACK_NOW
        ldr     w4, [x19, #T_SND_UNA]
        add     w4, w4, w21
        ubfx    w10, w9, #2, #1                 // our FIN takes one number
        add     w4, w4, w10
        mov     x0, x19
        mov     w1, #F_ACK
        mov     x3, #0
        bl      tcp_xmit
9:      LEAVE
        .size tcp_flush, . - tcp_flush

// tcp_kill(x19 = tcb): the connection is over; free the record if the
// application is done with it.
tcp_kill:
        ldr     w9, [x19, #T_FLAGS]
        orr     w9, w9, #TF_DEAD
        str     w9, [x19, #T_FLAGS]
        str     xzr, [x19, #T_RTO_AT]
        ldr     w10, [x19, #T_STATE]            // still in its handshake: the application
        cmp     w10, #TS_SYN_RCVD               // never saw it and will not let go of it
        b.eq    0f
        tbz     w9, #5, 1f
0:      str     wzr, [x19, #T_STATE]
1:      ret

// ----------------------------------------------------------------------------
// tcp_input(x0 = frame, x1 = IP header, x2 = TCP header, x3 = TCP length)
// ----------------------------------------------------------------------------
        .type tcp_input, %function
tcp_input:
        ENTER   16
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        cmp     x23, #20
        b.lo    .Lti_ret
        // checksum over the pseudo header and the segment
        ldr     w9, [x21, #12]
        ldr     w10, [x21, #16]
        and     x2, x9, #0xFFFF
        add     x2, x2, x9, lsr #16
        and     x11, x10, #0xFFFF
        add     x2, x2, x11
        add     x2, x2, x10, lsr #16
        add     x2, x2, #0x0600
        rev16   w11, w23
        and     x11, x11, #0xFFFF
        add     x2, x2, x11
        mov     x0, x22
        mov     x1, x23
        bl      inet_sum
        mov     w9, #0xFFFF
        cmp     w0, w9
        b.eq    0f
        NSTAT   NS_TCP_SUM
        b       .Lti_ret
0:
        ldrb    w24, [x22, #12]
        lsr     w24, w24, #4
        lsl     w24, w24, #2                    // header length
        cmp     w24, #20
        b.lo    .Lti_ret
        cmp     x24, x23
        b.hi    .Lti_ret
        ldrb    w25, [x22, #13]                 // flags
        ldr     w26, [x22, #4]
        rev     w26, w26                        // sequence number
        ldr     w27, [x22, #8]
        rev     w27, w27                        // acknowledgement
        sub     x28, x23, x24                   // data length

        // find the connection
        ADRL    x19, g_tcbs
        mov     x9, #0
        ldr     w10, [x21, #12]
        ldr     w11, [x22]                      // both ports, as on the wire
1:      ldr     w12, [x19, #T_STATE]
        cbz     w12, 2f
        ldr     w12, [x19, #T_PEER_IP]
        cmp     w12, w10
        b.ne    2f
        ldr     w12, [x19, #T_PEER_PORT]        // peer port, local port
        cmp     w12, w11
        b.eq    .Lti_have
2:      add     x19, x19, #T_SIZE
        add     x9, x9, #1
        cmp     x9, #TCP_MAX_CONN
        b.lo    1b

        // ---- no connection ----
        tbnz    w25, #2, .Lti_ret               // RST: nothing to say
        mov     w9, #(F_SYN | F_ACK)
        and     w9, w25, w9
        cmp     w9, #F_ACK
        b.eq    .Lti_cookie_ack                 // the end of a handshake answered with a cookie?
        cmp     w9, #F_SYN
        b.ne    .Lti_refuse
        LDG     x9, g_power_at                  // stopping: no new connections
        cbnz    x9, .Lti_refuse
        ldrh    w9, [x22, #2]
        LDG     w10, g_tcp_port
        cmp     w9, w10
        b.ne    .Lti_refuse
        NSTAT   NS_TCP_SYN
        ldr     w0, [x21, #12]
        bl      tcp_take_record
        tbnz    x0, #63, .Lti_peer_full
        cbz     x0, .Lti_cookie_syn             // table full: answer with a cookie
        mov     x19, x0
.Lti_new:                                       // x19 = the record this SYN gets
        NSTAT   NS_TCP_ACCEPT
        mov     x0, x19
        bl      big_drop
        ldp     x13, x14, [x19, #T_RX]          // keep the buffers
        ldr     x15, [x19, #T_TX]
        stp     xzr, xzr, [x19, #0]
        stp     xzr, xzr, [x19, #16]
        stp     xzr, xzr, [x19, #32]
        stp     xzr, xzr, [x19, #48]
        stp     xzr, xzr, [x19, #64]
        stp     xzr, xzr, [x19, #80]
        stp     xzr, xzr, [x19, #96]
        stp     xzr, xzr, [x19, #112]
        str     x13, [x19, #T_RX]
        str     x15, [x19, #T_TX]
        mov     w9, #TS_SYN_RCVD
        str     w9, [x19, #T_STATE]
        ldr     w9, [x21, #12]
        str     w9, [x19, #T_PEER_IP]
        ldr     w9, [x22]
        str     w9, [x19, #T_PEER_PORT]         // and T_LOCAL_PORT
        ldr     w9, [x20, #6]
        ldrh    w10, [x20, #10]
        str     w9, [x19, #T_MAC]
        strh    w10, [x19, #T_MAC + 4]
        bl      tcp_syn_numbers
        bl      plat_clock_ns
        str     x0, [x19, #T_SEEN_AT]
.Lti_synack:
        mov     x0, x19
        mov     w1, #(F_SYN | F_ACK)
        mov     x3, #0
        ldr     w4, [x19, #T_SND_UNA]
        bl      tcp_xmit
        bl      tcp_arm
        b       .Lti_ret

        // ---- SYN cookies ----
        // Every record holds a connection the application is working on, or a
        // handshake too young to give way: the SYN is answered without a
        // record. The SYN-ACK's sequence number is the cookie: 28 bits of
        // tcp_cookie, the last bit of the time slot and the peer's MSS as an
        // index into mss_table (3 bits). The ACK that ends the handshake brings
        // it back; only then is a record taken. When no cookie was sent in this
        // slot or the one before, none is looked at: whoever brings one has
        // made it up, and with enough of them would hit upon a good one.
.Lti_cookie_syn:
        NSTAT   NS_TCP_FULL
        NSTAT   NS_TCP_COOKIE_SENT
        mov     x0, x22
        mov     x1, x24
        bl      tcp_syn_mss
        ADRL    x9, mss_table                   // the largest entry it allows
        mov     x10, #MSS_ENTRIES - 1
51:     cbz     x10, 52f
        ldrh    w11, [x9, x10, lsl #1]
        cmp     w11, w0
        b.ls    52f
        sub     x10, x10, #1
        b       51b
52:     str     x10, [x29, #96]
        bl      plat_clock_ns
        lsr     x3, x0, #COOKIE_SHIFT           // the time slot
        str     x3, [x29, #104]
        ldr     w0, [x21, #12]
        ldr     w1, [x22]
        mov     w2, w26
        bl      tcp_cookie
        ldr     x9, [x29, #104]
        add     x10, x9, #1
        STG     x10, g_cookie_slot              // one was sent: good in this slot and the next
        and     x9, x9, #1
        ldr     x10, [x29, #96]
        orr     w10, w10, w9, lsl #3
        orr     w27, w10, w0, lsl #4            // the cookie
        ADRL    x19, g_tcp_scratch              // a throwaway record for tcp_xmit
        ldr     w9, [x21, #12]
        str     w9, [x19, #T_PEER_IP]
        ldr     w9, [x22]
        str     w9, [x19, #T_PEER_PORT]
        ldr     w9, [x20, #6]
        ldrh    w10, [x20, #10]
        str     w9, [x19, #T_MAC]
        strh    w10, [x19, #T_MAC + 4]
        add     w9, w26, #1
        str     w9, [x19, #T_RCV_NXT]
        str     xzr, [x19, #T_RX_LEN]           // the whole window
        mov     x0, x19
        mov     w1, #(F_SYN | F_ACK)
        mov     x3, #0
        mov     w4, w27
        bl      tcp_xmit
        b       .Lti_ret

.Lti_cookie_ack:                                // an ACK for no connection
        LDG     x9, g_power_at
        cbnz    x9, .Lti_refuse
        ldrh    w9, [x22, #2]
        LDG     w10, g_tcp_port
        cmp     w9, w10
        b.ne    .Lti_refuse
        sub     w9, w27, #1                     // the cookie
        str     x9, [x29, #96]
        and     w10, w9, #7
        cmp     w10, #MSS_ENTRIES
        b.hs    .Lti_refuse
        bl      plat_clock_ns
        lsr     x3, x0, #COOKIE_SHIFT
        ldr     x9, [x29, #96]
        eor     x10, x3, x9, lsr #3
        and     x10, x10, #1                    // it was made in this slot, or in the one before
        sub     x3, x3, x10
        LDG     x10, g_cookie_slot              // none was sent then or since
        cmp     x3, x10
        b.hs    .Lti_refuse
        ldr     w0, [x21, #12]
        ldr     w1, [x22]
        sub     w2, w26, #1                     // the SYN's sequence number
        bl      tcp_cookie
        ldr     x9, [x29, #96]
        cmp     w0, w9, lsr #4
        b.ne    54f
        ldr     w0, [x21, #12]                  // a good cookie, but not past the peer's share
        bl      tcp_take_record
        tbnz    x0, #63, .Lti_peer_full
        cbnz    x0, 53f
        b       55f                             // still full: the peer sends again
54:     // Not made with this sequence number. A bare ACK is a stray: RST. A segment
        // with data or FIN may be a cookie peer's later one: its ACK and first data
        // came while no record was free, and a client sends the rest at once
        // (Python sends a POST's header block and body as two segments). RST would
        // end a connection that has done nothing wrong; dropped, it comes back
        // from the first byte once the client sends again, and that one checks.
        cbnz    x28, 55f
        tbz     w25, #0, .Lti_refuse            // FIN
55:     NSTAT   NS_TCP_COOKIE_WAIT
        b       .Lti_ret
53:     mov     x19, x0
        NSTAT   NS_TCP_COOKIE_OK
        NSTAT   NS_TCP_ACCEPT
        mov     x0, x19
        bl      big_drop
        ldp     x13, x14, [x19, #T_RX]          // keep the buffers
        ldr     x15, [x19, #T_TX]
        stp     xzr, xzr, [x19, #0]
        stp     xzr, xzr, [x19, #16]
        stp     xzr, xzr, [x19, #32]
        stp     xzr, xzr, [x19, #48]
        stp     xzr, xzr, [x19, #64]
        stp     xzr, xzr, [x19, #80]
        stp     xzr, xzr, [x19, #96]
        stp     xzr, xzr, [x19, #112]
        str     x13, [x19, #T_RX]
        str     x15, [x19, #T_TX]
        mov     w9, #TS_OPEN
        str     w9, [x19, #T_STATE]
        ldr     w9, [x21, #12]
        str     w9, [x19, #T_PEER_IP]
        ldr     w9, [x22]
        str     w9, [x19, #T_PEER_PORT]         // and T_LOCAL_PORT
        ldr     w9, [x20, #6]
        ldrh    w10, [x20, #10]
        str     w9, [x19, #T_MAC]
        strh    w10, [x19, #T_MAC + 4]
        str     w26, [x19, #T_RCV_NXT]
        str     w27, [x19, #T_SND_UNA]          // our SYN is acknowledged
        ldrh    w9, [x22, #14]
        rev16   w9, w9
        str     w9, [x19, #T_SND_WND]
        ldr     x9, [x29, #96]
        and     x9, x9, #7
        ADRL    x10, mss_table
        ldrh    w9, [x10, x9, lsl #1]
        LDG     x10, g_nic_mtu                  // no more than our own network carries
        sub     w10, w10, #IP_TCP_HDR
        cmp     w9, w10
        csel    w9, w9, w10, lo
        str     w9, [x19, #T_MSS]
        bl      plat_clock_ns
        str     x0, [x19, #T_SEEN_AT]
        b       .Lti_open                       // and the segment itself (data, FIN)

.Lti_peer_full:                                 // the peer has its share: dropped, it may
        NSTAT   NS_TCP_PEER_FULL                // send again once one of its connections ends
        b       .Lti_ret

.Lti_refuse_number:
        mov     w9, #WHY_NUMBER
        b       .Lti_refuse_as
.Lti_refuse:                                    // RST for a segment nobody owns
        mov     w9, #WHY_UNKNOWN
.Lti_refuse_as:
        STG     w9, g_tcp_why
        NSTAT   NS_TCP_NOCONN
        ADRL    x19, g_tcp_scratch              // a throwaway record for tcp_xmit
        ldr     w9, [x21, #12]
        str     w9, [x19, #T_PEER_IP]
        ldr     w9, [x22]
        str     w9, [x19, #T_PEER_PORT]
        ldr     w9, [x20, #6]
        ldrh    w10, [x20, #10]
        str     w9, [x19, #T_MAC]
        strh    w10, [x19, #T_MAC + 4]
        mov     x9, #TCP_RAW_SIZE
        str     x9, [x19, #T_RX_LEN]            // window 0
        tbz     w25, #4, 8f
        str     wzr, [x19, #T_RCV_NXT]
        mov     x0, x19
        mov     w1, #F_RST
        mov     x3, #0
        mov     w4, w27                         // sequence = their acknowledgement
        bl      tcp_xmit
        b       .Lti_ret
8:      add     w9, w26, w28
        ubfx    w10, w25, #1, #1                // SYN counts
        add     w9, w9, w10
        and     w10, w25, #1                    // FIN counts
        add     w9, w9, w10
        str     w9, [x19, #T_RCV_NXT]
        mov     x0, x19
        mov     w1, #(F_RST | F_ACK)
        mov     x3, #0
        mov     w4, #0
        bl      tcp_xmit
        b       .Lti_ret

        // ---- segment for a known connection (x19) ----
.Lti_have:
        tbz     w25, #2, 1f                     // RST
        ldr     w9, [x19, #T_RCV_NXT]           // only if it is in sequence
        cmp     w26, w9
        b.eq    0f
        NSTAT   NS_TCP_RST_STRAY
        b       .Lti_ret
0:      NSTAT   NS_TCP_RST_IN
        bl      tcp_kill
        b       .Lti_ret
1:      tbz     w25, #1, 10f
        // ---- SYN from a peer and port we have a record for ----
        NSTAT   NS_TCP_SYN
        ldr     w9, [x19, #T_RCV_NXT]
        sub     w9, w9, w26                     // how far behind what we expect
        ldr     w10, [x19, #T_STATE]
        cmp     w10, #TS_SYN_RCVD
        b.ne    12f
        cmp     w9, #1
        b.ne    11f
        NSTAT   NS_TCP_SYN_AGAIN                // the same SYN: answer again
14:                                             // but keep the record's age and timer, so a
        mov     x0, x19                         // peer sending SYNs again and again, the same
        mov     w1, #(F_SYN | F_ACK)            // or others, cannot keep a half-open record
        mov     x3, #0                          // from giving way
        ldr     w4, [x19, #T_SND_UNA]
        bl      tcp_xmit
        b       .Lti_ret
11:     LDG     x9, g_power_at                  // another one: the peer started over,
        cbnz    x9, .Lti_ret                    // and so do we, with its numbers
        NSTAT   NS_TCP_REUSED
        bl      tcp_syn_numbers
        b       14b
12:     sub     w9, w9, #1
        ldr     w11, =LATE_SYN
        cmp     w9, w11
        b.lo    13f                             // a late copy of the SYN that opened this one
        ldr     w12, [x19, #T_FLAGS]
        tbz     w12, #5, 13f                    // the application is still working on it
        // The peer has forgotten the connection we answered and are closing
        // (its last segments were lost, or it reset and that was lost) and
        // uses the port again: the record goes to the new connection.
        LDG     x9, g_power_at
        cbnz    x9, .Lti_ret
        NSTAT   NS_TCP_REUSED
        b       .Lti_new
13:     ldr     w12, [x19, #T_FLAGS]
        tbnz    w12, #4, .Lti_ret               // dead, about to be let go: the client's retry
        NSTAT   NS_TCP_SYN_OPEN                 // in use: say where the old connection stands;
        b       .Lti_ack                        // a peer that forgot it answers with RST
10:     ldr     w9, [x19, #T_STATE]
        cmp     w9, #TS_SYN_RCVD
        b.ne    15f
        tbz     w25, #4, .Lti_ret
        ldr     w9, [x19, #T_SND_UNA]
        add     w9, w9, #1
        cmp     w27, w9
        b.ne    .Lti_refuse_number              // acknowledges a SYN-ACK we never sent: RST
        str     w9, [x19, #T_SND_UNA]           // our SYN is acknowledged
        mov     w9, #TS_OPEN
        str     w9, [x19, #T_STATE]
        str     xzr, [x19, #T_RTO_AT]
        str     wzr, [x19, #T_BACKOFF]
15:     bl      plat_clock_ns                   // (a handshake's age counts from its SYN)
        str     x0, [x19, #T_SEEN_AT]

.Lti_open:
        ldr     w9, [x19, #T_FLAGS]
        tbnz    w9, #4, .Lti_ret                // dead: ignore
        // ---- acknowledgement ----
        tbz     w25, #4, .Lti_data
        ldrh    w9, [x22, #14]
        rev16   w9, w9
        str     w9, [x19, #T_SND_WND]
        ldr     w9, [x19, #T_SND_UNA]
        subs    w10, w27, w9                    // newly acknowledged
        b.eq    .Lti_data
        ldr     x11, [x19, #T_TX_LEN]
        ldr     w12, [x19, #T_FLAGS]
        ubfx    w13, w12, #2, #1                // FIN sent: one more number
        add     x13, x11, x13
        cmp     x10, x13
        b.hi    .Lti_data                       // acknowledges nothing we sent
        cmp     x10, x11
        b.ls    3f
        orr     w12, w12, #TF_FIN_ACKED
        str     w12, [x19, #T_FLAGS]
        mov     x10, x11                        // data part
3:      str     w27, [x19, #T_SND_UNA]
        sub     x11, x11, x10
        str     x11, [x19, #T_TX_LEN]
        ldr     w13, [x19, #T_SENT]
        subs    w13, w13, w10
        csel    w13, wzr, w13, lo
        str     w13, [x19, #T_SENT]
        str     wzr, [x19, #T_BACKOFF]
        cbz     x11, 4f
        ldr     x0, [x19, #T_TX]                // drop the acknowledged bytes
        add     x1, x0, x10
        mov     x2, x11
        bl      k_memcpy
4:      str     xzr, [x19, #T_RTO_AT]
        ldr     w13, [x19, #T_SENT]
        ldr     w12, [x19, #T_FLAGS]
        mov     w14, #(TF_FIN_SENT | TF_FIN_ACKED)
        and     w14, w12, w14
        cmp     w14, #TF_FIN_SENT
        ccmp    w13, #0, #0, ne
        b.eq    .Lti_data                       // nothing in flight
        bl      tcp_arm

        // ---- data ----
.Lti_data:
        cbz     x28, .Lti_fin
        ldr     w9, [x19, #T_RCV_NXT]
        sub     w10, w9, w26                    // bytes of this segment we already have
        cmp     x10, x28
        b.hs    .Lti_ack                        // old data, or a gap before it
        sub     x11, x28, x10                   // new bytes
        mov     x0, x19
        bl      tcp_room
        mov     x13, x0
        ldr     x12, [x19, #T_RX_LEN]
        sub     x13, x13, x12                   // room
        cmp     x11, x13
        csel    x11, x11, x13, lo
        str     x11, [x29, #96]
        ldr     x0, [x19, #T_RX]
        add     x0, x0, x12
        add     x1, x22, x24
        add     x1, x1, x10
        mov     x2, x11
        bl      k_memcpy
        ldr     x11, [x29, #96]
        ldr     x12, [x19, #T_RX_LEN]
        add     x12, x12, x11
        str     x12, [x19, #T_RX_LEN]
        ldr     w9, [x19, #T_RCV_NXT]
        add     w9, w9, w11
        str     w9, [x19, #T_RCV_NXT]
.Lti_fin:
        tbz     w25, #0, .Lti_ack0
        add     w9, w26, w28                    // FIN's sequence number
        ldr     w10, [x19, #T_RCV_NXT]
        cmp     w9, w10
        b.ne    .Lti_ack
        add     w10, w10, #1
        str     w10, [x19, #T_RCV_NXT]
        ldr     w9, [x19, #T_FLAGS]
        orr     w9, w9, #TF_FIN_RCVD
        str     w9, [x19, #T_FLAGS]
        b       .Lti_ack
.Lti_ack0:
        cbz     x28, .Lti_out
.Lti_ack:
        ldr     w9, [x19, #T_FLAGS]
        orr     w9, w9, #TF_ACK_NOW
        str     w9, [x19, #T_FLAGS]
.Lti_out:
        mov     x0, x19
        bl      tcp_flush
        // both directions closed and the application is done: free the record
        ldr     w9, [x19, #T_FLAGS]
        mov     w10, #(TF_FIN_RCVD | TF_FIN_ACKED | TF_APP_DONE)
        and     w11, w9, w10
        cmp     w11, w10
        b.ne    .Lti_ret
        str     wzr, [x19, #T_STATE]
.Lti_ret:
        LEAVE   16
        .size tcp_input, . - tcp_input
        .ltorg

// ----------------------------------------------------------------------------
// The TCP per-peer cap. Its size: TIE_TCP_PEER_CONNS=N in the cloud's user
// data, else tcp_peer_conns=N in LLM.CFG, else TCP_PEER_MAX (16); N is 1 to
// 32, anything else is ignored with a console note. It is off with
// TIE_ALLOW_UNPROTECTED_TCP=1 in the user data (any other value there keeps
// it on), else allow_unprotected_tcp=1 in LLM.CFG. The user data is read by
// metadata.s (md_tcp) before the HTTP server starts; tcp_cap_note applies it
// and says what is in force. /readyz carries it (g_tcp_hdr, http.s).
// ----------------------------------------------------------------------------

// tcp_cap_parse(x0 = text, x1 = length) -> x0 = N (1..TCP_MAX_CONN), or -1.
// Clobbers x9-x12.
        .global tcp_cap_parse
        .type tcp_cap_parse, %function
tcp_cap_parse:
        cbz     x1, 8f
        cmp     x1, #2
        b.hi    8f
        mov     x9, #0
        mov     x10, #0
1:      ldrb    w11, [x0, x10]
        sub     w11, w11, #'0'
        cmp     w11, #9
        b.hi    8f
        mov     x12, #10
        madd    x9, x9, x12, x11
        add     x10, x10, #1
        cmp     x10, x1
        b.lo    1b
        cbz     x9, 8f
        cmp     x9, #TCP_MAX_CONN
        b.hi    8f
        mov     x0, x9
        ret
8:      mov     x0, #-1
        ret
        .size tcp_cap_parse, . - tcp_cap_parse

// tcp_cap_apply(): g_tcp_peer_max and the /readyz header from g_tcp_cap and
// g_tcp_cap_off. Clobbers x9-x15.
        .type tcp_cap_apply, %function
tcp_cap_apply:
        LDG     x9, g_tcp_cap
        LDG     x10, g_tcp_cap_off
        mov     x11, #TCP_MAX_CONN + 1          // off, or a cap of every record: more
        cmp     x9, #TCP_MAX_CONN               // than can be held (a peer holding all
        ccmp    x10, #0, #0, lo                 // 32 still gets a cookie, as without)
        csel    x11, x9, x11, eq
        STG     x11, g_tcp_peer_max
        ADRL    x12, g_tcp_hdr
        ADRL    x13, s_tcp_hdr
1:      ldrb    w14, [x13], #1
        cbz     w14, 2f
        strb    w14, [x12], #1
        b       1b
2:      cbz     x10, 3f
        mov     w14, #'o'
        strb    w14, [x12], #1
        mov     w14, #'f'
        strb    w14, [x12], #1
        strb    w14, [x12], #1
        b       4f
3:      cmp     x9, #10
        b.lo    31f
        mov     x15, #10
        udiv    x14, x9, x15
        msub    x9, x14, x15, x9
        add     w14, w14, #'0'
        strb    w14, [x12], #1
31:     add     w9, w9, #'0'
        strb    w9, [x12], #1
4:      strb    wzr, [x12]
        ret
        .size tcp_cap_apply, . - tcp_cap_apply

// tcp_cap_note(): after the user data is read (metadata.s, md_tcp): apply
// TIE_TCP_PEER_CONNS and TIE_ALLOW_UNPROTECTED_TCP, and say what is in force.
        .global tcp_cap_note
        .type tcp_cap_note, %function
tcp_cap_note:
        ENTER
        LDG     x19, g_md_tcp_cap               // N, -1 not a number, 0 no line
        cmp     x19, #0
        b.le    1f
        STG     x19, g_tcp_cap
1:      cmn     x19, #1
        b.ne    2f
        KPUTS   "tcp: TIE_TCP_PEER_CONNS in the user data is not 1 to 32: ignored\n"
2:      LDG     x9, g_md_tcp_off                // 1 off, 2 on, 0 no line
        cbz     x9, 3f
        cmp     x9, #1
        cset    x9, eq
        STG     x9, g_tcp_cap_off
3:      bl      tcp_cap_apply
        LDG     x9, g_tcp_cap_off
        cbnz    x9, 4f
        KPUTS   "tcp: per-peer cap "
        LDG     x0, g_tcp_cap
        bl      kputu
        KPUTS   " connections per client address\n"
        b       9f
4:      KPUTS   "WARNING: TCP PER-PEER CAP OFF: TIE_ALLOW_UNPROTECTED_TCP is set; one client address\n"
        KPUTS   "can hold every connection. /readyz reports it.\n"
9:      LEAVE
        .size tcp_cap_note, . - tcp_cap_note

// ----------------------------------------------------------------------------
// A request of more than TCP_RX_SIZE, which only a context of more than 65,536 tokens has room for (g_more), goes into one
// of BIGS buffers for such ones, and stays there for as long as its connection has its place.  Everybody else's place has
// the buffers it always had, so what they take together doesn't grow with the context by 32 times.  As x86's tcp.asm.
// big_init(): get them, once g_more is known; no memory for all of them: fewer, or none
// big_take(x0 = record) -> x0 = a buffer of its own, x1 = its size; or x0 = 0: others have them all, or its peer has
// its share: of the buffers as much as the per-peer cap gives it of the connections. Leaf
// big_of(x0) -> x0, x1 = the one it has, or x0 = 0. Leaf; clobbers x13, x14 too
// big_drop(x0): it has none any more, and its T_RX is its place's again. Leaf; clobbers x13-x15
// tcp_room(x0) -> x0 = bytes that its T_RX has room for. Leaf; clobbers x1, x13, x14
// ----------------------------------------------------------------------------
        .equ    BIGS, 8                         // {the buffer, whose it is or 0, that record's T_RX of before}
        .equ    BIG_ENTRY, 24
big_init:
        LDG     x9, g_more
        cbz     x9, 9f
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        SIZE_OF x9, TCP_RX_SIZE, 0
        STG     x9, g_big_size
        ADRL    x19, g_bigs
        mov     x20, #BIGS
1:      LDG     x0, g_big_size
        bl      plat_alloc
        cbz     x0, 2f
        str     x0, [x19], #BIG_ENTRY
        subs    x20, x20, #1
        b.ne    1b
2:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
9:      ret

big_of:
        LDG     x1, g_big_size
        cbz     x1, 8f
        ADRL    x13, g_bigs
        add     x14, x13, #(BIGS * BIG_ENTRY)
1:      ldr     x16, [x13, #8]
        cmp     x16, x0
        b.eq    2f
        add     x13, x13, #BIG_ENTRY
        cmp     x13, x14
        b.lo    1b
8:      mov     x0, #0
        ret
2:      ldr     x0, [x13]
        ret

big_take:
        ADRL    x13, g_bigs
        add     x14, x13, #(BIGS * BIG_ENTRY)
        ldr     w11, [x0, #T_PEER_IP]
        mov     x12, #0                         // the peer's
4:      ldr     x9, [x13, #8]
        cbz     x9, 5f
        ldr     w10, [x9, #T_STATE]
        cmp     w10, #TS_FREE
        b.eq    5f
        ldr     w10, [x9, #T_PEER_IP]
        cmp     w10, w11
        b.ne    5f
        add     x12, x12, #(TCP_MAX_CONN / BIGS)
5:      add     x13, x13, #BIG_ENTRY
        cmp     x13, x14
        b.lo    4b
        ADRL    x13, g_bigs
        LDG     x9, g_tcp_peer_max
        cmp     x12, x9
        b.hs    6f
1:      ldr     x15, [x13]
        cbz     x15, 3f
        ldr     x9, [x13, #8]
        cbz     x9, 2f
        ldr     w10, [x9, #T_STATE]             // its connection is over, and nobody has the place yet
        cmp     w10, #TS_FREE
        b.ne    3f
        ldr     x10, [x13, #16]
        str     x10, [x9, #T_RX]
2:      ldr     x10, [x0, #T_RX]
        stp     x0, x10, [x13, #8]
        mov     x0, x15
        LDG     x1, g_big_size
        ret
3:      add     x13, x13, #BIG_ENTRY
        cmp     x13, x14
        b.lo    1b
6:      mov     x0, #0
        ret

big_drop:
        ADRL    x13, g_bigs
        add     x14, x13, #(BIGS * BIG_ENTRY)
1:      ldp     x15, x16, [x13, #8]
        cmp     x15, x0
        b.ne    2f
        str     xzr, [x13, #8]
        str     x16, [x0, #T_RX]
2:      add     x13, x13, #BIG_ENTRY
        cmp     x13, x14
        b.lo    1b
        ret

tcp_room:
        .ifndef BM_TLS                          // (there the request is a copy, tls_room)
        str     x30, [sp, #-16]!
        bl      big_of
        ldr     x30, [sp], #16
        cbz     x0, 1f
        mov     x0, x1
        ret
        .endif
1:      mov     x0, #TCP_RAW_SIZE
        ret

// ----------------------------------------------------------------------------
// tcp_take_record(w0 = peer address, raw) -> x0 = a record for that peer, 0:
// none can be had, or -1: the peer holds its share (g_tcp_peer_max, the
// per-peer cap) already. Every record of the peer counts, whatever its state:
// a closed connection keeps its record until the peer has finished too. With a
// cap in force the last TCP_KEEP free ones go only to a peer that holds none,
// so that a few busy addresses leave room for a new one (a health check).
// When the peer gets no free one, a record the application is not working on
// gives way, one of the peer's own if it holds its share: the oldest handshake
// whose SYN-ACK has gone unanswered once already (a SYN nobody followed up;
// not one whose SYN-ACK is still on its way: that peer's ACK would get RST),
// then the answered connection whose close has waited longest, if the peer has
// acknowledged everything or been silent for LINGER_NS. That one is reset.
// ----------------------------------------------------------------------------
        .type tcp_take_record, %function
tcp_take_record:
        ENTER
        mov     w21, w0
        mov     x22, #0                         // 1: only the peer's own may give way
        ADRL    x19, g_tcbs
        mov     x9, #0
        mov     x10, #0                         // the peer's
        mov     x11, #0                         // free ones
        mov     x13, #0                         // the first of them
1:      ldr     w12, [x19, #T_STATE]
        cbnz    w12, 2f
        add     x11, x11, #1
        cmp     x13, #0
        csel    x13, x19, x13, eq
        b       3f
2:      ldr     w12, [x19, #T_PEER_IP]
        cmp     w12, w21
        cinc    x10, x10, eq
3:      add     x19, x19, #T_SIZE
        add     x9, x9, #1
        cmp     x9, #TCP_MAX_CONN
        b.lo    1b
        LDG     x12, g_tcp_peer_max
        cmp     x12, #TCP_MAX_CONN              // no cap: any free one
        b.hi    5f
        cmp     x10, x12
        b.lo    4f
        mov     x22, #1
        b       6f
4:      cbz     x10, 5f
        cmp     x11, #TCP_KEEP
        b.ls    6f
5:      mov     x19, x13
        cbnz    x13, 8f
6:      bl      plat_clock_ns
        mov     x20, x0                         // now
        mov     x13, #0                         // candidate
        mov     x14, #-1                        // its T_SEEN_AT
        ADRL    x19, g_tcbs
        mov     x9, #0
31:     ldr     w12, [x19, #T_STATE]
        cmp     w12, #TS_SYN_RCVD
        b.ne    32f
        ldr     w10, [x19, #T_BACKOFF]          // not one whose first SYN-ACK is still
        cbz     w10, 32f                        // on its way (RTO_NS)
        ldr     w10, [x19, #T_PEER_IP]
        cmp     w10, w21
        ccmp    x22, #0, #4, ne
        b.ne    32f
        ldr     x10, [x19, #T_SEEN_AT]
        cmp     x10, x14
        b.hs    32f
        mov     x14, x10
        mov     x13, x19
32:     add     x19, x19, #T_SIZE
        add     x9, x9, #1
        cmp     x9, #TCP_MAX_CONN
        b.lo    31b
        cbnz    x13, 36f
        ADRL    x19, g_tcbs
        mov     x9, #0
33:     ldr     w12, [x19, #T_STATE]
        cmp     w12, #TS_OPEN
        b.ne    35f
        ldr     w12, [x19, #T_FLAGS]
        tbz     w12, #5, 35f                    // the application still has it
        ldr     w10, [x19, #T_PEER_IP]
        cmp     w10, w21
        ccmp    x22, #0, #4, ne
        b.ne    35f
        ldr     x10, [x19, #T_SEEN_AT]
        tbnz    w12, #6, 34f                    // everything acknowledged
        sub     x11, x20, x10
        ldr     x15, =LINGER_NS
        cmp     x11, x15
        b.lo    35f
34:     cmp     x10, x14
        b.hs    35f
        mov     x14, x10
        mov     x13, x19
35:     add     x19, x19, #T_SIZE
        add     x9, x9, #1
        cmp     x9, #TCP_MAX_CONN
        b.lo    33b
        neg     x0, x22                         // none: 0, or -1
        cbz     x13, 9f
36:     NSTAT   NS_TCP_EVICTED
        mov     w9, #WHY_FULL
        STG     w9, g_tcp_why
        mov     x19, x13
        mov     x0, x19
        bl      tcp_reset                       // (says nothing for a handshake)
        str     wzr, [x19, #T_STATE]
8:      mov     x0, x19
9:      LEAVE
        .size tcp_take_record, . - tcp_take_record
        .ltorg

// ----------------------------------------------------------------------------
// tcp_syn_mss(x0 = TCP header, x1 = its length) -> w0 = the MSS option of a
// SYN (536 if absent), no more than our own network carries, at least 64.
// Clobbers x9-x14.
// ----------------------------------------------------------------------------
tcp_syn_mss:
        mov     w13, #536
        add     x9, x0, #20
        add     x10, x0, x1
5:      cmp     x9, x10
        b.hs    7f
        ldrb    w11, [x9]
        cbz     w11, 7f                         // end of options
        cmp     w11, #1
        b.ne    6f
        add     x9, x9, #1
        b       5b
6:      add     x12, x9, #2
        cmp     x12, x10
        b.hi    7f
        ldrb    w12, [x9, #1]
        cmp     w12, #2
        b.lo    7f
        cmp     w11, #2
        b.ne    61f
        cmp     w12, #4
        b.ne    61f
        add     x14, x9, #4                     // the option lies inside the header
        cmp     x14, x10
        b.hi    7f
        ldrh    w13, [x9, #2]
        rev16   w13, w13
61:     add     x9, x9, x12
        b       5b
7:      LDG     x9, g_nic_mtu                   // and no more than our own network carries
        sub     w9, w9, #IP_TCP_HDR
        cmp     w13, w9
        csel    w13, w13, w9, lo
        cmp     w13, #64
        mov     w9, #64
        csel    w0, w13, w9, hs
        ret

// ----------------------------------------------------------------------------
// tcp_cookie(w0 = peer address, w1 = both ports as on the wire, w2 = the
// SYN's sequence number, x3 = time slot) -> w0 = 24 bits of SipHash-2-4 of
// those and our address under the cookie key (siphash.s).
// Clobbers x1-x2, x9-x17.
// ----------------------------------------------------------------------------
tcp_cookie:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        LDG     w9, g_net_ip
        stp     w9, w0, [sp, #16]
        stp     w1, w2, [sp, #24]
        str     x3, [sp, #32]
        ADRL    x0, g_net_key + 16              // the cookie key
        add     x1, sp, #16
        mov     x2, #24
        bl      siphash24
        and     w0, w0, #0xFFFFFFF
        ldp     x29, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
// tcp_timers(): retransmission, lingering closes, idle connections
// ----------------------------------------------------------------------------
        .type tcp_timers, %function
tcp_timers:
        ENTER
        bl      plat_clock_ns
        mov     x20, x0
        ADRL    x19, g_tcbs
        mov     x21, #0
1:      ldr     w22, [x19, #T_STATE]
        cbz     w22, .Ltt_next
        ldr     w23, [x19, #T_FLAGS]
        tbnz    w23, #4, .Ltt_dead
        // the peer has been silent too long
        ldr     x9, [x19, #T_SEEN_AT]
        sub     x9, x20, x9
        tbz     w23, #5, 3f                     // (the application times out its own waits)
        ldr     x10, =5000000000                // closed by us, peer silent for 5 s
        cmp     x9, x10
        b.hs    2f
        ldr     x9, [x19, #T_CLOSED_AT]         // or still not done CLOSE_MAX_NS after the
        cbz     x9, 3f                          // close, however often it acknowledges
        sub     x9, x20, x9
        LDG     x10, g_steps_ns
        sub     x9, x9, x10
        ldr     x10, =CLOSE_MAX_NS
        cmp     x9, x10
        b.lo    3f
2:      NSTAT   NS_TCP_GIVEN_UP
        mov     w9, #WHY_TIMEOUT
        STG     w9, g_tcp_why
        mov     x0, x19
        bl      tcp_reset
        b       .Ltt_next
3:      ldr     x9, [x19, #T_RTO_AT]
        cbz     x9, .Ltt_next
        cmp     x20, x9
        b.lo    .Ltt_next
        ldr     w9, [x19, #T_BACKOFF]
        add     w9, w9, #1
        str     w9, [x19, #T_BACKOFF]
        cmp     w9, #MAX_BACKOFF
        b.ls    4f
        NSTAT   NS_TCP_GIVEN_UP
        mov     w9, #WHY_TIMEOUT
        STG     w9, g_tcp_why
        mov     x0, x19
        bl      tcp_reset
        b       .Ltt_next
4:      cmp     w22, #TS_SYN_RCVD
        b.ne    5f
        cmp     w9, #SYN_RETRIES
        b.ls    41f
        NSTAT   NS_TCP_GIVEN_UP
        mov     w9, #WHY_TIMEOUT
        STG     w9, g_tcp_why
        mov     x0, x19
        bl      tcp_reset
        b       .Ltt_next
41:     NSTAT   NS_TCP_SYNACK_AGAIN
        mov     x0, x19
        mov     w1, #(F_SYN | F_ACK)
        mov     x3, #0
        ldr     w4, [x19, #T_SND_UNA]
        bl      tcp_xmit
        bl      tcp_arm
        b       .Ltt_next
5:      // go back to the first unacknowledged byte
        NSTAT   NS_TCP_RESENT
        str     wzr, [x19, #T_SENT]
        tbnz    w23, #6, 6f
        and     w23, w23, #~TF_FIN_SENT
        str     w23, [x19, #T_FLAGS]
6:      ldr     w9, [x19, #T_SND_WND]
        cbnz    w9, 7f
        mov     w9, #1                          // zero window: probe with one byte
        str     w9, [x19, #T_SND_WND]
7:      str     xzr, [x19, #T_RTO_AT]
        mov     x0, x19
        bl      tcp_flush
        ldr     x9, [x19, #T_RTO_AT]
        cbnz    x9, .Ltt_next
        ldr     x9, [x19, #T_TX_LEN]
        cbz     x9, .Ltt_next
        bl      tcp_arm
        b       .Ltt_next
.Ltt_dead:
        tbz     w23, #5, .Ltt_next
        str     wzr, [x19, #T_STATE]
.Ltt_next:
        add     x19, x19, #T_SIZE
        add     x21, x21, #1
        cmp     x21, #TCP_MAX_CONN
        b.lo    1b
        LEAVE
        .size tcp_timers, . - tcp_timers
        .ltorg

// tcp_reset(x0 = tcb): send RST and mark the connection dead. g_tcp_why: why, for the
// console; 0 again after it
        .type tcp_reset, %function
tcp_reset:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        ldr     w9, [x19, #T_STATE]
        cmp     w9, #TS_OPEN
        b.ne    1f
        ldr     w9, [x19, #T_FLAGS]
        tbnz    w9, #4, 1f
        ldr     w4, [x19, #T_SND_UNA]
        ldr     w9, [x19, #T_SENT]
        add     w4, w4, w9
        mov     w1, #(F_RST | F_ACK)
        mov     x3, #0
        bl      tcp_xmit
1:      STG     wzr, g_tcp_why                  // (nothing was sent: nor is it the next one's)
        bl      tcp_kill
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size tcp_reset, . - tcp_reset

        .ifdef BM_TLS
// plat_client_ns() -> x0 = CLIENT_NS, for shared/tls, which begins a request's time anew (H_START)
        .global plat_client_ns
        .type plat_client_ns, %function
plat_client_ns:
        stp     x29, x30, [sp, #-16]!
        CLIENT_NS
        ldp     x29, x30, [sp], #16
        ret
        .size plat_client_ns, . - plat_client_ns
        .endif

// tcp_abort(x0 = tcb): reset the connection; the application is done with it
        .type tcp_abort, %function
tcp_abort:
        ldr     w9, [x0, #T_FLAGS]
        orr     w9, w9, #TF_APP_DONE
        str     w9, [x0, #T_FLAGS]
        .ifdef BM_TLS
        stp     x0, x30, [sp, #-16]!
        bl      tls_forget
        ldp     x0, x30, [sp], #16
        .endif
        b       tcp_reset
        .size tcp_abort, . - tcp_abort

// tcp_close(x0 = tcb): send what is queued, then FIN; the application is done
        .type tcp_close, %function
tcp_close:
        .ifdef BM_TLS
        stp     x0, x30, [sp, #-16]!
        bl      tls_bye
        ldp     x0, x30, [sp], #16
        .endif
        ldr     w9, [x0, #T_FLAGS]
        mov     w10, #(TF_FIN_QUEUED | TF_APP_DONE)
        orr     w9, w9, w10
        str     w9, [x0, #T_FLAGS]
        tbz     w9, #4, 1f
        str     wzr, [x0, #T_STATE]             // already dead: free it now
        ret
1:      stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        bl      plat_clock_ns
        str     x0, [x19, #T_SEEN_AT]           // the peer's silence counts from here: a
        LDG     x9, g_steps_ns                  // request that waited its turn was quiet
        sub     x0, x0, x9
        str     x0, [x19, #T_CLOSED_AT]         // (CLIENT_NS)
        mov     x0, x19
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        b       tcp_flush
        .size tcp_close, . - tcp_close

// tcp_write(x0 = tcb, x1 = data, x2 = length) -> x0 = bytes queued (maybe 0)
        .type tcp_write, %function
tcp_write:
        .ifdef BM_TLS
        b       tls_tx                          // nothing goes out in the clear
        .endif
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ldr     x9, [x19, #T_TX_LEN]
        mov     x10, #TCP_TX_SIZE
        sub     x10, x10, x9
        cmp     x2, x10
        csel    x20, x2, x10, lo
        cbz     x20, 1f
        ldr     x0, [x19, #T_TX]
        add     x0, x0, x9
        mov     x2, x20
        bl      k_memcpy
        ldr     x9, [x19, #T_TX_LEN]
        add     x9, x9, x20
        str     x9, [x19, #T_TX_LEN]
        mov     x0, x19
        bl      tcp_flush
1:      mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size tcp_write, . - tcp_write

// tcp_send_all(x0 = tcb, x1 = data, x2 = length) -> x0 = 0, or 1 if the
// connection died or a stop request is overdue (power.s). Polls the network
// while the send buffer is full; a peer that has kept it full for
// SEND_STALL_NS in all is reset.
        .type tcp_send_all, %function
tcp_send_all:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, #0                         // time of the last look while waiting
1:      ldr     w9, [x19, #T_FLAGS]
        tbnz    w9, #4, 8f
        cbz     x21, 7f
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        bl      tcp_write
        add     x20, x20, x0
        sub     x21, x21, x0
        cbz     x21, 7f
        // The send buffer is full and everything else waits with us. A peer
        // gets SEND_STALL_NS of that over the life of its connection, however
        // it spends them (a window it opens a byte at a time counts too).
        bl      plat_clock_ns
        cbz     x22, 2f
        sub     x9, x0, x22
        ldr     x10, [x19, #T_STALL_NS]
        add     x10, x10, x9
        str     x10, [x19, #T_STALL_NS]
        ldr     x11, =SEND_STALL_NS
        cmp     x10, x11
        b.lo    2f
        NSTAT   NS_TCP_GIVEN_UP
        mov     w9, #WHY_TIMEOUT
        STG     w9, g_tcp_why
        mov     x0, x19
        bl      tcp_reset
        b       8f
2:      mov     x22, x0
        bl      net_poll
        bl      power_late                      // stopping and the client stalls
        cbz     x0, 1b
        b       8f
7:      mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size tcp_send_all, . - tcp_send_all
        .ltorg

        .section .rodata
        .balign 2
mss_table:      .hword 536, 1220, 1360, 1440, 1460, 8960   // the MSS a cookie can say
s_tcp_hdr:      .asciz "\r\nX-TIE-TCP-Peer-Cap: "
s_tcp_one:      .asciz "1"
s_state0:       .asciz "none"
s_state1:       .asciz "in its handshake"
s_state2:       .asciz "open"
s_why0:         .asciz "ended by the server: a stop, or an answer that nobody read"
s_why1:         .asciz "timeout"
s_why2:         .asciz "table full"
s_why3:         .asciz "unknown connection"
s_why4:         .asciz "a wrong number in the handshake"
s_why5:         .asciz "the TLS code gave up in the handshake: no memory"
s_why6:         .asciz "the TLS code gave up in the handshake: no random number"
s_why7:         .asciz "the TLS code gave up in the handshake: other"
s_why8:         .asciz "the TLS code gave up after the handshake: no memory"
s_why9:         .asciz "the TLS code gave up after the handshake: no random number"
s_why10:        .asciz "the TLS code gave up after the handshake: other"
s_why11:        .asciz "its client did not take the answer in time"
s_why12:        .asciz "its request did not come to its end in time"

        .data
        .balign 8
tcp_states:     .quad s_state0, s_state1, s_state2      // TS_*
tcp_whys:       .quad s_why0, s_why1, s_why2, s_why3, s_why4, s_why5, s_why6, s_why7, s_why8, s_why9, s_why10, s_why11, s_why12

        .bss
        .balign 16
g_steps_ns:     .quad 0                         // the engine's steps, without the first STEP_COUNTS_NS of each (CLIENT_NS)
g_tcp_port:     .quad 0                         // listen port, network byte order
g_tcp_why:      .word 0                         // WHY_*, for the next reset
g_tcp_told:     .word 0                         // lines about resets so far
g_cookie_slot:  .quad 0                         // the last time slot in which a SYN cookie was sent, + 1
g_tcp_scratch:  .skip T_SIZE
g_tcbs:         .skip TCP_MAX_CONN * T_SIZE
g_big_size:     .quad 0                         // 0: there are none
g_bigs:         .skip BIGS * BIG_ENTRY
g_tcp_peer_max: .quad 0                         // records per peer, the cap in force
g_tcp_cap:      .quad 0                         // its size, 1..TCP_MAX_CONN
g_tcp_cap_off:  .quad 0                         // 1: no cap
        .global g_tcp_cap_off, g_tcp_hdr
g_tcp_hdr:      .skip 40                        // extra header of /readyz
