
// ============================================================================
// gpu/metal/cpuglue.s -- what the CPU engine's tokenizer and sampler code
// (aarch64/gguf.s, tokenizer.s, pretok.s, arch.s, math.s, assembled for
// Mach-O by scripts/metal/macho.py) expects of the rest of that engine: its
// context (g_ctx) and loader state (g_ld), the loader's memory and read
// functions over tie-metal's own mapping of the file, and the symbols of the
// parts that are not linked (weights, other families), which the tokenizer
// path never reads.
//
//   tok_load(x0 = mapped GGUF, x1 = its length in bytes) -> x0 0, or a
//       NUL-terminated message: the CPU engine's gg_parse and gg_tokenizer,
//       as its loader runs them for a GGUF file; then tok_encode_bpe,
//       tok_build_chat_prompt and the token bytes (g_ctx) work as there.
// ============================================================================
        .include "constants.inc"

.macro GADR reg, sym
        adrp    \reg, \sym\()@PAGE
        add     \reg, \reg, \sym\()@PAGEOFF
.endm

        .text
        .p2align 2

// file_why(x0 = mapped GGUF, x1 = its length in bytes) -> x0 what the file is, if it is none that any engine runs, or 0: a line
//       without "error: " and its end, for a file that is refused (aarch64/gguf_what.s, in the CPU engines' words)
        .globl file_why
file_why:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        bl      tok_file
        bl      gguf_why
        cbz     x0, 9f
        add     x0, x0, #7
        mov     x9, x0
1:      ldrb    w10, [x9], #1
        cmp     w10, #' '
        b.hs    1b
        strb    wzr, [x9, #-1]                  // (gg_msg's own memory)
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// the file that the loader reads, x19 = g_ld
tok_file:
        GADR    x9, g_tokfile
        str     x0, [x9]
        GADR    x19, g_ld
        str     x1, [x19, #LD_SIZE]
        mov     x9, #1
        str     x9, [x19, #LD_GGUF]
        ret

        .globl tok_load
tok_load:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        bl      tok_file
        bl      gg_parse
        cmp     x0, #1
        b.ne    1f
        GADR    x0, s_notgguf
1:      cbnz    x0, 9f
        // the header copy gg_parse wrote -> the context fields the tokenizer
        // reads (as loader.s model_load for a GGUF file)
        GADR    x20, g_ctx
        add     x9, x19, #LD_HDR
        ldr     w10, [x9, #HDR_VOCAB_SIZE]
        str     x10, [x20, #CTX_VOCAB_SIZE]
        str     x10, [x20, #CTX_SAMPLE_N]
        ldr     w10, [x9, #HDR_HT_MASK]
        str     x10, [x20, #CTX_HT_MASK]
        ldr     w10, [x9, #HDR_EOS_1]
        str     x10, [x20, #CTX_EOS_1]
        ldr     w10, [x9, #HDR_EOS_2]
        str     x10, [x20, #CTX_EOS_2]
        str     xzr, [x20, #CTX_TOK_WHOLE]
        GADR    x9, g_tok_num3                  // Qwen's pre-tokenizer (pretok.s)
        str     xzr, [x9]
        GADR    x9, g_tok_gpt2
        str     xzr, [x9]
        GADR    x9, g_tok_gpt4o
        str     xzr, [x9]
        GADR    x9, g_tok_marks
        str     xzr, [x9]
        GADR    x9, g_tok_tpl                   // the built-in Qwen template (tokenizer.s)
        str     xzr, [x9]
        GADR    x9, g_bpe_bos
        str     xzr, [x9]
        add     x13, x19, #LD_HDR               // a Qwen3.5 / Qwen4 file: a v3 header, its
        ldr     w14, [x13, #HDR_VERSION]        // template ids where gg_parse found the texts
        str     x14, [x20, #CTX_VERSION]        // (as loader.s model_load)
        GADR    x9, tok_qwen3                   // the Qwen3 template ids (a v2 header's)
        add     x15, x13, #HDR_TOK_IM_START
        cmp     w14, #ASMBIN_VERSION_V3
        cset    x12, eq
        GADR    x11, g_tok_marks                // Qwen3.5's pre-tokenizer takes combining marks
        str     x12, [x11]                      // as letters (pretok.s)
        add     x10, x20, #CTX_TOK_IM_START
        mov     x11, #8
2:      ldr     w12, [x9], #4
        cmp     w14, #ASMBIN_VERSION_V3
        b.ne    3f
        ldr     w16, [x15]
        cmp     w16, #0
        csel    w12, w12, w16, eq
3:      add     x15, x15, #4
        str     x12, [x10], #8
        subs    x11, x11, #1
        b.ne    2b
        cmp     w14, #ASMBIN_VERSION_V3
        b.ne    4f
        ldr     w9, [x13, #HDR_ARGMAX_LIMIT]
        cbz     w9, 5f
        str     x9, [x20, #CTX_SAMPLE_N]
5:      ldr     w9, [x13, #HDR_TOK_IM_START]
        cmp     w9, #0
        cset    x9, ne
        ldr     w10, [x13, #HDR_FLAGS2]         // 2: the template opens no think block
        tst     w10, #HDR_FLAG2_THINK_Q3        // (0: Qwen3's, --think appends nothing)
        csel    x9, xzr, x9, ne
        tst     w10, #HDR_FLAG2_NO_THINK
        mov     x10, #2
        csel    x9, x10, x9, ne
        ldr     w10, [x13, #HDR_FLAGS2]         // 3: earlier answers keep their think block,
        tst     w10, #HDR_FLAG2_KEEP_THINK      // 4: and the system turn names the reasoning effort
        ubfx    x10, x10, #6, #1
        add     x10, x10, #3
        csel    x9, x10, x9, ne
        GADR    x10, g_tpl_calls                // 5, 6: 2, and calls as Qwen3-Coder writes them (as main.s)
        ldr     x10, [x10]
        add     x11, x9, #2
        add     x11, x11, x10
        cmp     x10, #0
        csel    x9, x9, x11, eq
        str     x9, [x20, #CTX_TPL_THINK_NL]
4:      bl      gg_tokflags                     // the file's pre-tokenizer, as gg_plan
        bl      gg_tokenizer
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ---- the loader's functions (loader.s), over tie-metal's mapping ------------
// ld_read(x0 offset, x1 length, x2 dst) -> 0, or -1 outside the file
// rope_yarn(x0 = binary64 inverse frequencies, x1 = rotary dims, w2 = theta,
// w3 = factor, w4 = original context: f32 bits, u32) -> w0 what cos and sin
// are multiplied by (f32 bits): YaRN in place, by the CPU engine's arch.s
        .globl rope_yarn
rope_yarn:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        GADR    x9, g_ctx
        str     x0, [x9, #CTX_BUF_INV_FREQ]
        str     x1, [x9, #CTX_ROT_DIM]
        str     w2, [x9, #CTX_ROPE_THETA]
        str     w3, [x9, #CTX_YARN_S]
        str     w4, [x9, #CTX_YARN_OCTX]
        bl      arch_rope_yarn
        GADR    x9, g_ctx
        ldr     w0, [x9, #CTX_ROPE_AF]
        ldp     x29, x30, [sp], #16
        ret

        .globl ld_read
ld_read:
        GADR    x9, g_ld
        ldr     x10, [x9, #LD_SIZE]
        cmp     x0, x10
        b.hi    8f
        sub     x10, x10, x0
        cmp     x1, x10
        b.hi    8f
        cbz     x1, 7f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        GADR    x9, g_tokfile
        ldr     x9, [x9]
        add     x3, x9, x0
        mov     x0, x2
        mov     x2, x1
        mov     x1, x3
        bl      _memcpy
        ldp     x29, x30, [sp], #16
7:      mov     x0, #0
        ret
8:      mov     x0, #-1
        ret

// ld_alloc(x0 bytes, x1 flags) -> block (zeroed) or 0
        .globl ld_alloc
ld_alloc:
        cbz     x0, 9f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x1, x0
        mov     x0, #0
        mov     w2, #3                          // PROT_READ | PROT_WRITE
        mov     w3, #0x1002                     // MAP_PRIVATE | MAP_ANON
        mov     w4, #-1
        mov     x5, #0
        bl      _mmap
        cmn     x0, #1
        csel    x0, xzr, x0, eq
        ldp     x29, x30, [sp], #16
9:      ret

// ld_free(x0 block or 0, x1 bytes)
        .globl ld_free
ld_free:
        cbz     x0, 9f
        b       _munmap
9:      ret

// ld_scratch() -> x0 the scratch buffer (allocated on first use), or 0
        .globl ld_scratch
ld_scratch:
        GADR    x9, g_ld
        ldr     x0, [x9, #LD_SCR]
        cbnz    x0, 1f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x0, #LD_SCRATCH_BYTES
        mov     x1, #0
        bl      ld_alloc
        GADR    x9, g_ld
        str     x0, [x9, #LD_SCR]
        ldp     x29, x30, [sp], #16
1:      ret

// the weight loader's entries: gg_plan's business, never reached from here
        .globl ld_add_item, ld_add_citem, q8_layout, ld_rp_keep
ld_add_item:
ld_add_citem:
q8_layout:
ld_rp_keep:
        GADR    x0, s_unreach
        b       die

// ---- syscalls.s's -------------------------------------------------------------
// str_len(x0) -> x0
        .globl str_len
str_len:
        mov     x9, x0
        mov     x0, #0
1:      ldrb    w10, [x9, x0]
        cbz     w10, 2f
        add     x0, x0, #1
        b       1b
2:      ret

// sys_write_all(w0 fd, x1 buf, x2 n) -> x0 0, or negative
        .globl sys_write_all
sys_write_all:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     w19, w0
        mov     x20, x1
        mov     x21, x2
1:      cbz     x21, 3f
        mov     w0, w19
        mov     x1, x20
        mov     x2, x21
        bl      _write
        cmp     x0, #0
        b.gt    5f
        b.eq    2f
        bl      ___error
        ldr     w0, [x0]
        cmp     w0, #4                          // EINTR
        b.eq    1b
        b       2f
5:      add     x20, x20, x0
        sub     x21, x21, x0
        b       1b
2:      mov     x0, #-1
        b       4f
3:      mov     x0, #0
4:      ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// sys_clock_real_s() -> x0 seconds since 1970 (0 on failure)
        .globl sys_clock_real_s
sys_clock_real_s:
        mov     x0, #0
        b       _time

// ----------------------------------------------------------------------------
        .section __TEXT,__const
        .p2align 2
tok_qwen3:      // <|im_start|> .. "\n\n", the loader's defaults for v1 / v2 headers
        .long   TOK_IM_START, TOK_IM_END, TOK_THINK_START, TOK_THINK_END
        .long   TOK_USER, TOK_ASSISTANT, TOK_NL, TOK_NL2

        .section __TEXT,__cstring
s_notgguf:  .asciz "not a GGUF version 3 file"
s_unreach:  .asciz "the CPU engine's weight loader was reached"
        .globl me_lin, me_range
me_lin:     .asciz "error: a linear-attention model in the tokenizer path\n"
me_range:   .asciz "error: a value out of range\n"

// the CPU engine's state: its context, its loader, and data of the parts not
// linked here (other families' settings, the weight tables)
        .globl g_ctx, g_ld, g_chat_pos, ld_desc, ld_layer_tab, ld_mats, ld_msg
        .globl g_gm_on, g_gm_hdg, g_gm_win, g_gm_ropeff, g_gm_softcap, g_gm_thetag
        .globl g_gm_emb, g_gm_embq4, g_gm_ready, g_gm_s, g_gm_plemb, g_gm_plprj
        .globl g_mu_on, g_gm_lmq4
        .globl g_gm_plnrm, g_gm_plwt, g_go_win, g_go_yarn, g_go_ready, g_q4_on
        .globl g_ik_lt, g_ik_h, g_ik_en, g_ik_oq, g_ik_lm, g_ik_ready
        .zerofill __DATA,__bss,g_ctx,CTX_SIZE,6
        .zerofill __DATA,__bss,g_ld,LD_END,6
        .zerofill __DATA,__bss,g_tokfile,8,3
        .zerofill __DATA,__bss,g_chat_pos,8,3
        .zerofill __DATA,__bss,ld_desc,(MODEL_MAX_LAYERS * DESC_STRIDE),6
        .zerofill __DATA,__bss,ld_layer_tab,(MODEL_MAX_LAYERS * LT_STRIDE),6
        .zerofill __DATA,__bss,ld_mats,(LD_MAX_MATS * 256),6
        .zerofill __DATA,__bss,ld_msg,256,6
        .zerofill __DATA,__bss,g_gm_on,8,3
        .zerofill __DATA,__bss,g_mu_on,8,3
        .zerofill __DATA,__bss,g_gm_lmq4,4,2
        .zerofill __DATA,__bss,g_gm_hdg,16,3
        .zerofill __DATA,__bss,g_gm_win,8,3
        .zerofill __DATA,__bss,g_gm_ropeff,8,3
        .zerofill __DATA,__bss,g_gm_softcap,4,2
        .zerofill __DATA,__bss,g_gm_thetag,4,2
        .zerofill __DATA,__bss,g_gm_emb,4,2
        .zerofill __DATA,__bss,g_gm_embq4,4,2
        .zerofill __DATA,__bss,g_gm_ready,4,2
        .zerofill __DATA,__bss,g_gm_s,48,3
        .zerofill __DATA,__bss,g_gm_plemb,8,3
        .zerofill __DATA,__bss,g_gm_plprj,8,3
        .zerofill __DATA,__bss,g_gm_plnrm,8,3
        .zerofill __DATA,__bss,g_gm_plwt,8,3
        .zerofill __DATA,__bss,g_go_win,8,3
        .zerofill __DATA,__bss,g_go_yarn,40,3
        .zerofill __DATA,__bss,g_go_ready,4,2
        .zerofill __DATA,__bss,g_ik_lt,8,3
        .zerofill __DATA,__bss,g_ik_h,144,3
        .zerofill __DATA,__bss,g_ik_en,8,3
        .zerofill __DATA,__bss,g_ik_oq,8,3
        .zerofill __DATA,__bss,g_ik_lm,8,3
        .zerofill __DATA,__bss,g_ik_ready,4,2
        .zerofill __DATA,__bss,g_q4_on,8,3
