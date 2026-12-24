// ============================================================================
// main.s -- the ARM64 engine for NVIDIA GPUs, token ids in and out:
//
//   tie-nv MODEL.gguf IDS N CONTEXT SECONDS [SCORES [SHADER-MODEL]]
//
// IDS: a file of numbers, the prompt.  N tokens are written after it, each the
// one with the highest score.  SCORES ("-": none): a file that gets the scores
// after the prompt and after each step, f32, a row each.  SECONDS: how long it
// may take; then the kernel ends it (0: no limit, on a graph neither).  Exact
// mode.
//
// Status: 0 done, 1 refused (said where), 3 too little free memory.
// ============================================================================
        .include "spark.inc"
        .equ    M_CTX, 64                       // (gpu/metal/metal.inc)
        .equ    M_FBYTES, 160
        .equ    IDS_BYTES, 1 << 20
        .equ    IDS_MAX, 65536

        .bss
        .balign 16
g_text:         .skip   IDS_BYTES + 8
g_ids:          .skip   IDS_MAX * 4
        .balign 8
g_scores:       .skip   8                       // its file, or 0

        .section .rodata
        .balign 16
program:        .incbin "qwen3.opb"
        .balign 256
kernels:        .incbin "kernels120.bin"
kernels_end:

        .text
        .globl  _start
_start:
        ldr     x9, [sp]
        cmp     x9, #6
        b.lo    usage
        add     x28, sp, #16                    // x28: the arguments
        ldr     x0, [x28]
        bl      gguf_load
        la      x9, g_m                         // free memory: what every program here leaves, three times the
        ldr     x9, [x9, #M_FBYTES]             // file (its rows, exact mode's rows, what a context takes)
        lsr     x9, x9, #10
        add     x9, x9, x9, lsl #1
        ldg     x10, g_need_kib
        add     x10, x10, x9
        stg     x10, g_need_kib
        ldr     x0, [x28, #32]
        bl      parse_u64
        mov     x19, x0
        cbnz    x0, 0f
        mov32   x9, 1000000000
        stg     x9, g_run_ms
0:      mov     x1, #0
        ldr     x9, [sp]
        cmp     x9, #8
        b.lo    1f
        ldr     x1, [x28, #48]
1:      mov     x0, x19
        bl      begin

        ldr     x0, [x28, #8]                   // the prompt
        bl      read_ids
        mov     w20, w0                         // w20: its length
        ldr     x0, [x28, #16]
        bl      parse_u64
        mov     w21, w0                         // w21: N
        ldr     x9, [sp]
        cmp     x9, #7
        b.lo    3f
        ldr     x1, [x28, #40]
        ldrh    w9, [x1]
        cmp     w9, #'-'
        b.eq    3f
        mov     x0, #-100
        mov     x2, #0x241                      // O_WRONLY | O_CREAT | O_TRUNC
        mov     x3, #0644
        os      SYS_openat
        tbz     x0, #63, 2f
        la      x0, s_scores
        bl      die
2:      stg     x0, g_scores

3:      step    "the kernels and the model"
        mrs     x22, cntvct_el0
        bl      enc_init
        cbnz    w0, stopped
        la      x0, kernels
        la      x1, kernels_end
        sub     x1, x1, x0
        bl      enc_code
        cbnz    w0, stopped
        ldr     x0, [x28, #24]
        bl      parse_u64
        mov     w1, w0
        la      x0, program
        bl      nv_setup
        puts    "model: ready in "
        mov     x0, x22
        bl      ms_since
        puts    " ms, context "
        la      x9, g_m
        ldr     x0, [x9, #M_CTX]
        bl      out_dec
        puts    "\n"

        step    "the prompt"
        isb
        mrs     x22, cntvct_el0
        la      x0, g_ids
        mov     w1, w20
        bl      nv_prefill
        mov     w23, w0
        puts    "prompt: "
        mov     w0, w20
        bl      out_dec
        puts    " tokens in "
        mov     x0, x22
        bl      ms_since
        puts    " ms\n"
        bl      scores

        step    "the answer"
        la      x24, g_ids                      // what is written, where the prompt was
        mov     w25, #0
        isb
        mrs     x22, cntvct_el0
4:      cmp     w25, w21
        b.hs    5f
        str     w23, [x24, w25, uxtw #2]
        add     w25, w25, #1
        cmp     w25, w21
        b.eq    5f
        mov     w0, w23
        bl      nv_step
        mov     w23, w0
        bl      scores
        b       4b
5:      puts    "answer: "
        mov     w0, w21
        bl      out_dec
        puts    " tokens in "
        mov     x0, x22
        bl      ms_since
        puts    " ms\ntokens:"
        mov     w25, #0
6:      cmp     w25, w21
        b.hs    7f
        puts    " "
        ldr     w0, [x24, w25, uxtw #2]
        bl      out_dec
        add     w25, w25, #1
        b       6b
7:      puts    "\n"
        bl      gpu_state
        mov     w0, #0
        b       quit

usage:  puts    "tie-nv MODEL.gguf IDS N CONTEXT SECONDS [SCORES|- [SHADER-MODEL]]\n"
        mov     w0, #1
        b       quit

// ms_since(x0 = a time of cntvct_el0): printed in ms
ms_since:
        stp     x29, x30, [sp, #-16]!
        isb
        mrs     x9, cntvct_el0
        sub     x0, x9, x0
        mov     x10, #1000
        mul     x0, x0, x10
        mrs     x9, cntfrq_el0
        udiv    x0, x0, x9
        bl      out_dec
        ldp     x29, x30, [sp], #16
        ret

// scores(): the last ones to their file
scores:
        enter
        ldg     x19, g_scores
        cbz     x19, 9f
        bl      nv_logits
        mov     x20, x0
        lsl     x21, x1, #2
1:      mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        os      SYS_write
        cmp     x0, #0
        b.le    8f
        add     x20, x20, x0
        subs    x21, x21, x0
        b.ne    1b
9:      leave
8:      la      x0, s_scores
        bl      die

// read_ids(x0 = path) -> w0 = how many are in g_ids
read_ids:
        enter
        mov     x1, x0
        mov     x0, #-100
        mov     x2, #0
        mov     x3, #0
        os      SYS_openat
        tbnz    x0, #63, 8f
        mov     x19, x0
        mov     x20, #0
1:      mov     x0, x19
        la      x1, g_text
        add     x1, x1, x20
        mov     x2, #IDS_BYTES
        subs    x2, x2, x20
        b.eq    2f
        os      SYS_read
        cmp     x0, #0
        b.lt    8f
        add     x20, x20, x0
        cbnz    x0, 1b
2:      mov     x0, x19
        os      SYS_close
        la      x21, g_text                     // (its end: zeros)
        la      x22, g_ids
        mov     w23, #0
3:      ldrb    w9, [x21]
        cbz     w9, 5f
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.ls    4f
        add     x21, x21, #1
        b       3b
4:      cmp     w23, #IDS_MAX
        b.hs    8f
        mov     x0, x21
        bl      parse_u64
        mov     x21, x1
        str     w0, [x22, w23, uxtw #2]
        add     w23, w23, #1
        b       3b
5:      cbz     w23, 8f
        mov     w0, w23
        leave
8:      la      x0, s_ids
        bl      die

        .section .rodata
s_ids:          .asciz  "no token ids in the file for the prompt"
s_scores:       .asciz  "the scores can't be written"
        .section .note.GNU-stack, "", %progbits
