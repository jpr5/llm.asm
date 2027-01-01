// ============================================================================
// split.inc -- a model's matrix products split over several machines, in the
// ARM engine; included by threads.s. shared/split.inc (x86-64) has the
// description: the rows of each machine, the messages, what ends the engine.
// split_open.s has the options and the greeting.
//
//   tp_matmul_q8_0 -> sp_matmul          where sp_n is not 0
//   sp_rows(x0 = M) -> x0 = this machine's first row of a product, x1 = how many (all: not
//                                        split, or M below SP_MIN)
//   sp_gather_at(x0 = out, x1 = M, x2 = bytes from one output to the next, x3 = outputs):
//                                        the exchange after a family's own jobs (gptoss.inc);
//                                        x2 = 0: x0 = the outputs' addresses
// Through SP_CALL (constants.inc), where the model is split:
//   sp_agree(w0) -> w0 = what machine 0 has there. Keeps x1-x7
//   sp_least(x0) -> x0 = the least that any machine has there (64 bits): where each one's memory would decide. Keeps x1-x7
//   sp_fed_rows(x0 = token ids, x1 = their positions, 64 bits each, x2 = n): sp_fed of several sequences. Keeps x0-x8
//   sp_fed(x0 = token ids, x1 = n, x2 = position of the first), sp_fed1(w0 = id, x1 = position): they are
//                                        read now. Keep x0-x8
//   sp_report                            one line on stderr (tp_shutdown)
// ============================================================================
        .arch_extension crc
        // for split_open.s
        .global sp_fd
        .global sp_me
        .global sp_n
        .global sp_false
        .global sp_seq
        .global sp_iov
        .global sp_hdr
        .global sp_in
        .global sp_io

        .global sp_agree
        .global sp_least
        .global sp_fed_rows
        .global sp_fed
        .global sp_fed1
        .global sp_report
        .global sp_rows
        .global sp_gather_at

        .equ    SP_SMALL,       32768           // up to here all write first, then all read
        .equ    SP_MARK,        0x53454954      // "TIES", in front of a message's rows
        .equ    SP_ASK,         0x41454954      // "TIEA", in place of it: a word of machine 0's
        .equ    SP_WORD,        0x57454954      // "TIEW": a number of each machine's (sp_least)
        .equ    SYS_sendmsg,    211             // in place of writev: a closed line is an error, and no signal
        .equ    MSG_NOSIGNAL,   0x4000
        .equ    SYS_readv,      65
        .equ    SYS_writev,     66

        .bss
        .balign 8
sp_n:           .skip   8                       // machines; 0: not split
sp_me:          .skip   8
sp_seq:         .skip   8
sp_cnt:         .skip   8                       // the exchange: outputs, bytes from one to the next
sp_str:         .skip   8
sp_ns:          .skip   8                       // time in sp_gather
sp_bytes:       .skip   8                       // sent
sp_false:       .skip   8                       // the machines, a bit each, that gave the first rows that can't be right, until a known prompt is (prove.inc)
sp_read:        .skip   8                       // CRC-32C of the tokens read so far, with their positions
sp_fd:          .skip   4 * SP_MAX
sp_hdr:         .skip   SP_HELLO                // the message sent
sp_in:          .skip   SP_HELLO                // the message read
        .equ    SP_IOV_CALL,    1024            // pieces a call takes: the kernel's limit
sp_msg:         .skip   56                      // struct msghdr: name, its length, pieces, how many, 3 more
sp_iov:         .skip   16 * (1 + 2 * TFB_PF_MAX * 16) // gate and up of each expert of each token

        .section .rodata
sp_e_still:     .asciz  "error: --split: nothing has moved for a while (--split-wait) between this machine and machine "
sp_e_sum:       .asciz  "error: --split: numbers changed on their way from machine "
sp_e_false1:    .asciz  "error: --split: machine "
sp_e_false2:    .asciz  " gave numbers that aren't finite or are far too large, so it computes wrongly: all start over\n"
sp_e_own:       .asciz  "error: --split: numbers of this machine aren't finite or are far too large, for a known prompt too: it computes wrongly, or another one that it took numbers from: all start over\n"
sp_e_all:       .asciz  "error: --split: a known prompt gives no finite result either, and not by one machine's numbers alone: all start over\n"
sp_e_end:       .asciz  "; the answer cannot be finished\n"
sp_e_lost:      .asciz  "error: --split: the connection to machine "
sp_e_lost2:     .asciz  " ended, or it is out of step; the answer cannot be finished\n"
sp_e_read:      .asciz  "error: --split: other tokens than here, or in other portions, are read by machine "
sp_m_1:         .asciz  "[asm-llm] split  : machine "
sp_m_2:         .asciz  " of "
sp_m_3:         .asciz  ", "
sp_m_4:         .asciz  " exchanges, "
sp_m_5:         .asciz  " bytes sent, "
sp_m_6:         .asciz  " us in them\n"
        .balign 8
sp_words:       .quad   sp_m_1, sp_me, sp_m_2, sp_n, sp_m_3, sp_seq, sp_m_4, sp_bytes, sp_m_5, sp_ns, sp_m_6, 0

        .text

// SPQ reg, var: a 64-bit variable (reg an x register)
.macro  SPQ     reg, var
        adrp    \reg, \var
        ldr     \reg, [\reg, :lo12:\var]
.endm

// sp_io(x0 = machine, x1 = SYS_writev or SYS_readv, x2 = pieces): sp_iov whole, in
// as many calls as it takes. The end on an error or a closed socket. x3-x9 clobbered
sp_io:
        mov     x9, x0
        ADDR    x3, sp_fd
        ldr     w3, [x3, x0, lsl #2]
        mov     x8, x1
        ADDR    x4, sp_iov
        mov     x5, x2                          // pieces left
1:
        mov     w0, w3
        mov     x1, x4
        mov     x2, #SP_IOV_CALL
        cmp     x5, x2
        csel    x2, x5, x2, lo
        cmp     x8, #SYS_readv
        b.eq    5f
        ADDR    x6, sp_msg
        stp     x1, x2, [x6, #16]
        mov     x1, x6
        mov     x2, #MSG_NOSIGNAL
        mov     x8, #SYS_sendmsg
5:
        svc     #0
        cmn     x0, #4                          // EINTR
        b.eq    1b
        ADDR    x1, sp_e_still
        cmn     x0, #11                         // EAGAIN: the limit
        b.eq    sp_end
        cmp     x0, #0
        b.le    sp_lost
2:
        ldp     x6, x7, [x4]
        cmp     x0, x7
        b.lo    3f
        sub     x0, x0, x7
        add     x4, x4, #16
        subs    x5, x5, #1
        b.eq    4f
        cbnz    x0, 2b                          // (a call takes no more than SP_IOV_CALL)
        b       1b
4:
        ret
3:
        add     x6, x6, x0
        sub     x7, x7, x0
        stp     x6, x7, [x4]
        b       1b

// the connection to machine x9 is gone; sp_end: x1 = the line, up to its number
sp_lost:
        ADDR    x1, sp_e_lost
        ADDR    x20, sp_e_lost2
        b       1f
sp_end:
        ADDR    x20, sp_e_end
1:
        mov     x19, x9
        SPQ     x9, sp_false                    // it's one other machine that computes wrongly: that is why, whoever
        cbz     x9, 2f                          // went first
        sub     x10, x9, #1
        tst     x9, x10
        b.ne    2f
        rbit    x9, x9
        clz     x9, x9
        SPQ     x10, sp_me
        cmp     x9, x10
        b.eq    2f
        bl      sp_blame
        b       3f
2:
        mov     w0, #2
        bl      write_cstr
        mov     w0, #2
        add     x1, x19, #1                     // (people count from 1)
        bl      write_u64
        mov     w0, #2
        mov     x1, x20
        bl      write_cstr
3:
        mov     x0, #1
        b       sys_exit_group

// sp_first(x0 = machine, x1 = M) -> x0 = its first row. x2, x3 clobbered
sp_first:
        SPQ     x2, sp_n
        SP_FIRST x0, x1, x2, x3
        ret

// tp_matmul_q8_0 where the model is split (same arguments)
sp_matmul:
        cmp     x3, #SP_MIN
        b.lo    .Ltp_whole
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2                         // out
        mov     x22, x3                         // M
        mov     x23, x4
        SPQ     x25, sp_me
        mov     x0, x25
        mov     x1, x22
        bl      sp_first
        mov     x24, x0
        add     x0, x25, #1
        mov     x1, x22
        bl      sp_first
        sub     x3, x0, x24                     // this machine's rows
        ADDR    x9, tp_row0
        str     x24, [x9]
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x4, x23
        bl      .Ltp_whole
        ADDR    x9, tp_row0
        str     xzr, [x9]
        mov     x0, x21
        mov     x1, x22
        mov     x2, #4                          // (one output)
        mov     x3, #1
        SPQ     x9, q8b_n
        cbz     x9, 1f
        mov     x3, x9
        mov     x2, #0
        ADDR    x0, q8b_out
1:
        bl      sp_gather_at
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

        .type sp_rows, %function
sp_rows:
        mov     x1, x0
        mov     x0, #0
        SPQ     x2, sp_n
        cbz     x2, 1f
        cmp     x1, #SP_MIN
        b.lo    1f
        SPQ     x0, sp_me
        add     x4, x0, #1
        SP_FIRST x0, x1, x2, x3
        SP_FIRST x4, x1, x2, x3
        sub     x1, x4, x0
1:
        ret
        .size sp_rows, . - sp_rows

// this machine's rows of each output to the others, theirs into it
        .type sp_gather_at, %function
sp_gather_at:
        SPQ     x9, sp_n
        cbz     x9, 1f
        cmp     x1, #SP_MIN
        b.hs    2f
1:
        ret
2:
        ADDR    x9, sp_cnt
        str     x3, [x9]
        ADDR    x9, sp_str
        str     x2, [x9]
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x19, x0
        mov     x20, x1
        bl      sys_clock_ns
        mov     x25, x0
        SPQ     x21, sp_n
        SPQ     x22, sp_me
        // the longest message, the last machine's, decides the order, on every machine alike
        sub     x0, x21, #1
        mov     x1, x20
        bl      sp_first
        sub     x24, x20, x0
        SPQ     x9, sp_cnt
        mul     x24, x24, x9
        lsl     x24, x24, #2
        mov     x23, #0
        cmp     x24, #SP_SMALL
        b.hi    .Lspg_pairs
1:                                              // short: to all, then from all
        cmp     x23, x22
        b.eq    2f
        mov     x0, x23
        bl      sp_send
2:
        add     x23, x23, #1
        cmp     x23, x21
        b.lo    1b
        mov     x23, #0
3:
        cmp     x23, x22
        b.eq    4f
        mov     x0, x23
        bl      sp_recv
4:
        add     x23, x23, #1
        cmp     x23, x21
        b.lo    3b
        b       .Lspg_done
.Lspg_pairs:                                    // long: pair by pair, in the order (0 1), (0 2), .., (1 2), ..;
        cmp     x23, x22                        // the lower one of a pair writes first
        b.eq    6f
        b.lo    5f
        mov     x0, x23
        bl      sp_send
        mov     x0, x23
        bl      sp_recv
        b       6f
5:
        mov     x0, x23
        bl      sp_recv
        mov     x0, x23
        bl      sp_send
6:
        add     x23, x23, #1
        cmp     x23, x21
        b.lo    .Lspg_pairs
.Lspg_done:
        SPQ     x9, sp_false
        cbnz    x9, 7f
        bl      sp_find
7:
        ADDR    x9, sp_seq
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        bl      sys_clock_ns
        sub     x0, x0, x25
        ADDR    x9, sp_ns
        ldr     x10, [x9]
        add     x10, x10, x0
        str     x10, [x9]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
        .size sp_gather_at, . - sp_gather_at

// sp_find(), in sp_gather_at's registers, when all rows are there: sp_false. What went into this product was right as far as anybody
// can see, as nobody had been found before it, so whose rows aren't has computed them wrongly: not finite, or 2^64 and more, which no
// model's product comes near (from such numbers another machine's next ones would overflow, and it would look like that one's fault).
// Says who it was, and decides nothing about an answer. v0-v4 clobbered
        .equ    SP_HUGE, 0x5F800000 << 1        // 2^64, without its sign
sp_find:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x23, #0
        mov     x24, #0
1:
        mov     x0, x23
        ADDR    x4, sp_in
        bl      sp_pieces
        ADDR    x3, sp_iov
        movi    v4.4s, #0                       // the largest, turned left by one: without its sign
2:
        subs    x2, x2, #1
        b.eq    4f
        ldp     x6, x7, [x3, #16]!
        lsr     x7, x7, #2
3:
        subs    x7, x7, #8
        b.lo    5f
        ldp     q0, q1, [x6], #32
        shl     v0.4s, v0.4s, #1
        shl     v1.4s, v1.4s, #1
        umax    v0.4s, v0.4s, v1.4s
        umax    v4.4s, v4.4s, v0.4s
        b       3b
5:
        adds    x7, x7, #8
        b.eq    2b
6:
        ldr     s0, [x6], #4
        shl     v0.4s, v0.4s, #1
        umax    v4.4s, v4.4s, v0.4s
        subs    x7, x7, #1
        b.ne    6b
        b       2b
4:
        umaxv   s4, v4.4s
        fmov    w8, s4
        ldr     w9, =SP_HUGE
        cmp     w8, w9
        b.lo    7f
        mov     x9, #1
        lsl     x9, x9, x23
        orr     x24, x24, x9
7:
        add     x23, x23, #1
        cmp     x23, x21
        b.lo    1b
        ADDR    x9, sp_false
        str     x24, [x9]
        ldp     x29, x30, [sp], #16
        ret
        .ltorg

// sp_blame(): the line that says who computes wrongly
        .global sp_blame
        .type sp_blame, %function
sp_blame:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        SPQ     x9, sp_false
        ADDR    x1, sp_e_all
        cbz     x9, 1f
        sub     x10, x9, #1
        tst     x9, x10
        b.ne    1f
        rbit    x9, x9
        clz     x19, x9
        ADDR    x1, sp_e_own
        SPQ     x10, sp_me
        cmp     x19, x10
        b.eq    1f
        mov     x0, #2
        ADDR    x1, sp_e_false1
        bl      write_cstr
        mov     x0, #2
        add     x1, x19, #1                     // (people count from 1)
        bl      write_u64
        ADDR    x1, sp_e_false2
1:
        mov     x0, #2
        bl      write_cstr
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size sp_blame, . - sp_blame

// sp_send / sp_recv(x0 = machine), in sp_gather_at's registers: x19 = out, x20 = M, x22 = this machine
sp_send:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x0, [sp, #16]
        mov     x0, x22
        ADDR    x4, sp_hdr
        bl      sp_pieces
        ADDR    x9, sp_hdr
        str     x5, [x9]
        ADDR    x9, sp_bytes
        ldr     x10, [x9]
        add     x10, x10, w5, uxtw
        str     x10, [x9]
        bl      sp_sum
        ADDR    x9, sp_hdr
        str     x5, [x9, #8]
        ldr     x0, [sp, #16]
        mov     x1, #SYS_writev
        bl      sp_io
        ldp     x29, x30, [sp], #32
        ret
sp_recv:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x0, [sp, #16]
        ADDR    x4, sp_in
        bl      sp_pieces
        str     x5, [sp, #24]
        ldr     x0, [sp, #16]
        mov     x1, #SYS_readv
        bl      sp_io
        ldp     x9, x5, [sp, #16]
        ldp     x29, x30, [sp], #32
        ADDR    x10, sp_in
        ldp     x11, x12, [x10]
        movz    w13, #SP_MARK & 0xffff
        movk    w13, #SP_MARK >> 16, lsl #16
        SPQ     x1, sp_read
        eor     w13, w13, w1
        lsr     x14, x12, #32
        cmp     x11, x5
        b.ne    sp_lost
        ADDR    x1, sp_e_read
        cmp     x14, x13
        b.ne    sp_end
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x9, [sp, #16]
        mov     x0, x9                          // (sp_io has moved the pieces' starts)
        ADDR    x4, sp_in
        bl      sp_pieces
        bl      sp_sum
        ldr     x9, [sp, #16]
        ldp     x29, x30, [sp], #32
        ADDR    x10, sp_in
        ldr     x12, [x10, #8]
        ADDR    x1, sp_e_sum
        cmp     x12, x5
        b.ne    sp_end
        ret

// sp_sum(x5 = a header's first word, sp_iov, x2 = pieces) -> x5 = its second: SP_MARK << 32 | CRC-32C of
// those 8 bytes and the rows. Keeps x2. Leaf; x3, x4, x6-x9 clobbered
sp_sum:
        mov     w9, #0
        crc32cx w9, w9, x5
        ADDR    x3, sp_iov
        mov     x4, x2
1:
        subs    x4, x4, #1
        b.eq    4f
        ldp     x6, x7, [x3, #16]!
        lsr     x7, x7, #2                      // float32 values
        tbz     x7, #0, 2f
        ldr     w8, [x6], #4
        crc32cw w9, w9, w8
2:
        lsr     x7, x7, #1
        cbz     x7, 1b
3:
        ldr     x8, [x6], #8
        crc32cx w9, w9, x8
        subs    x7, x7, #1
        b.ne    3b
        b       1b
4:
        movz    w5, #SP_MARK & 0xffff
        movk    w5, #SP_MARK >> 16, lsl #16
        SPQ     x8, sp_read
        eor     w5, w5, w8
        orr     x5, x9, x5, lsl #32
        ret

        .type sp_agree, %function
sp_agree:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x1, x2, [sp, #16]
        stp     x3, x4, [sp, #32]
        stp     x5, x6, [sp, #48]
        stp     x7, x8, [sp, #64]
        stp     x19, x20, [sp, #80]
        str     x21, [sp, #96]
        SPQ     x20, sp_n
        ADDR    x9, sp_seq                      // {the word, sequence number; CRC-32C of these, SP_ASK}
        ldr     x21, [x9]
        add     x10, x21, #1
        str     x10, [x9]
        mov     w0, w0
        orr     x0, x0, x21, lsl #32
        bl      5f
        ADDR    x9, sp_hdr
        stp     x0, x1, [x9]
        SPQ     x9, sp_me
        cbnz    x9, 3f
        mov     x19, #1
2:
        mov     x0, x19
        mov     x1, #SYS_writev
        ADDR    x3, sp_hdr
        bl      6f
        add     x19, x19, #1
        cmp     x19, x20
        b.lo    2b
        b       4f
3:
        mov     x0, #0
        mov     x1, #SYS_readv
        ADDR    x3, sp_in
        bl      6f
        ADDR    x19, sp_in
        ldp     x0, x19, [x19]
        bl      5f
        mov     x9, #0                          // machine 0
        lsr     x10, x0, #32
        cmp     w10, w21
        ccmp    x1, x19, #0, eq
        b.ne    sp_lost
        ADDR    x9, sp_hdr
        str     w0, [x9]
4:
        ADDR    x9, sp_hdr
        ldr     w0, [x9]
        ldp     x1, x2, [sp, #16]
        ldp     x3, x4, [sp, #32]
        ldp     x5, x6, [sp, #48]
        ldp     x7, x8, [sp, #64]
        ldp     x19, x20, [sp, #80]
        ldr     x21, [sp, #96]
        ldp     x29, x30, [sp], #112
        ret
5:                                              // x0 = a word's first 8 bytes -> x1 = its second
        mov     w1, #0
        crc32cx w1, w1, x0
        movz    w9, #SP_ASK & 0xffff
        movk    w9, #SP_ASK >> 16, lsl #16
        orr     x1, x1, x9, lsl #32
        ret
6:                                              // 16 bytes at x3
        ADDR    x4, sp_iov
        mov     x5, #16
        stp     x3, x5, [x4]
        mov     x2, #1
        b       sp_io
        .size sp_agree, . - sp_agree

        .type sp_least, %function
sp_least:
        stp     x29, x30, [sp, #-128]!
        mov     x29, sp
        stp     x1, x2, [sp, #16]
        stp     x3, x4, [sp, #32]
        stp     x5, x6, [sp, #48]
        stp     x7, x8, [sp, #64]
        stp     x19, x20, [sp, #80]
        stp     x21, x22, [sp, #96]
        SPQ     x20, sp_n
        SPQ     x21, sp_me
        mov     x22, x0
        bl      5f                              // {the number; CRC-32C of the sequence number and it, SP_WORD}: to all,
        ADDR    x9, sp_hdr                      // then from all
        stp     x0, x1, [x9]
        mov     x19, #0
1:
        cmp     x19, x21
        b.eq    2f
        mov     x0, x19
        mov     x1, #SYS_writev
        ADDR    x3, sp_hdr
        bl      6f
2:
        add     x19, x19, #1
        cmp     x19, x20
        b.lo    1b
        mov     x19, #0
3:
        cmp     x19, x21
        b.eq    4f
        mov     x0, x19
        mov     x1, #SYS_readv
        ADDR    x3, sp_in
        bl      6f
        ADDR    x9, sp_in
        ldp     x0, x2, [x9]
        bl      5f
        mov     x9, x19
        cmp     x1, x2
        b.ne    sp_lost
        cmp     x0, x22
        csel    x22, x0, x22, lo
4:
        add     x19, x19, #1
        cmp     x19, x20
        b.lo    3b
        ADDR    x9, sp_seq
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        mov     x0, x22
        ldp     x1, x2, [sp, #16]
        ldp     x3, x4, [sp, #32]
        ldp     x5, x6, [sp, #48]
        ldp     x7, x8, [sp, #64]
        ldp     x19, x20, [sp, #80]
        ldp     x21, x22, [sp, #96]
        ldp     x29, x30, [sp], #128
        ret
5:                                              // x0 = a number -> x1 = its message's second half (x9, x10)
        ADDR    x9, sp_seq
        ldr     w1, [x9]
        crc32cx w1, w1, x0
        movz    w10, #SP_WORD & 0xffff
        movk    w10, #SP_WORD >> 16, lsl #16
        orr     x1, x1, x10, lsl #32
        ret
6:                                              // 16 bytes at x3
        ADDR    x4, sp_iov
        mov     x5, #16
        stp     x3, x5, [x4]
        mov     x2, #1
        b       sp_io
        .size sp_least, . - sp_least

        .type sp_fed_rows, %function
sp_fed_rows:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        str     x2, [sp, #32]
        mov     x1, x2
        mov     x2, #0
        bl      sp_fed
        ldr     x0, [sp, #24]                   // the positions' halves
        lsl     x1, x1, #1
        bl      sp_fed
        ldp     x0, x1, [sp, #16]
        ldr     x2, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size sp_fed_rows, . - sp_fed_rows

        .type sp_fed1, %function
sp_fed1:
        ADDR    x9, sp_read
        ldr     w10, [x9]
        crc32cw w10, w10, w0
        crc32cw w10, w10, w1
        str     w10, [x9]
        ret
        .size sp_fed1, . - sp_fed1
        .type sp_fed, %function
sp_fed:
        ADDR    x9, sp_read
        ldr     w10, [x9]
        crc32cw w10, w10, w2
        mov     x11, #0
1:
        cmp     x11, x1
        b.hs    2f
        ldr     w12, [x0, x11, lsl #2]
        crc32cw w10, w10, w12
        add     x11, x11, #1
        b       1b
2:
        str     w10, [x9]
        ret
        .size sp_fed, . - sp_fed

// sp_pieces(x0 = whose rows, x4 = header) -> sp_iov, x2 = pieces, x5 = the
// header's first word: sequence number << 32 | bytes after the header
sp_pieces:
        mov     x15, x30
        mov     x6, x0
        mov     x1, x20
        bl      sp_first
        mov     x7, x0                          // the first row
        add     x0, x6, #1
        bl      sp_first
        sub     x6, x0, x7
        lsl     x6, x6, #2                      // bytes a token
        ADDR    x3, sp_iov
        mov     x9, #16
        stp     x4, x9, [x3], #16
        SPQ     x9, sp_cnt
        SPQ     x12, sp_str
        SPQ     x5, sp_seq
        lsl     x5, x5, #32
        mov     x2, #1
        mov     x11, x19                        // the outputs: side by side, or their addresses
2:
        mov     x10, x11
        add     x11, x11, x12
        cbnz    x12, 1f
        ldr     x10, [x11], #8
1:
        add     x10, x10, x7, lsl #2
        stp     x10, x6, [x3], #16
        add     x5, x5, x6
        add     x2, x2, #1
        subs    x9, x9, #1
        b.ne    2b
        ret     x15

        .type sp_report, %function
sp_report:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x9, sp_seq                      // (the greeting was none)
        ldr     x10, [x9]
        sub     x10, x10, #1
        str     x10, [x9]
        ADDR    x9, sp_me                       // (people count from 1)
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        ADDR    x9, sp_ns
        ldr     x10, [x9]
        mov     x11, #1000
        udiv    x10, x10, x11
        str     x10, [x9]
        ADDR    x19, sp_words
1:
        ldr     x1, [x19], #8
        cbz     x1, 2f
        mov     w0, #2
        bl      write_cstr
        ldr     x9, [x19], #8
        cbz     x9, 2f
        ldr     x1, [x9]
        mov     w0, #2
        bl      write_u64
        b       1b
2:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size sp_report, . - sp_report
