// ============================================================================
// gpu/metal/gguf.s -- map a GGUF file and read what the Qwen3 dense graph
// needs: the hyperparameters and each tensor's file offset and type.
// The file is mapped once (read-only) and later wrapped in one MTLBuffer;
// kernels read the tensors' blocks where they lie in the file.
// ============================================================================
        .include "metal.inc"

        .text
        .p2align 2

// ----------------------------------------------------------------------------
// gguf_load(x0 = path): fills g_m. Dies on anything it cannot run.
// Register use: x19 cursor, x20 base, x21 count, x22..x28 scratch.
// ----------------------------------------------------------------------------
        .globl gguf_load
gguf_load:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        // every pair's type = -1 (absent)
        LADR    x22, g_m
        mov     x0, #-1
        str     x0, [x22, #(M_EMB + 8)]
        str     x0, [x22, #(M_ONORM + 8)]
        str     x0, [x22, #(M_OUT + 8)]
        add     x1, x22, #M_LAYERS
        mov     x2, #(MAXL * LR_NPAIRS)
        mov     x3, #0
0:      str     x0, [x1, #8]
        add     x1, x1, #16
        add     x3, x3, #1
        cmp     x3, #LR_NPAIRS
        b.lo    1f
        add     x1, x1, #(LR_SIZE - 16 * LR_NPAIRS)
        mov     x3, #0
1:      subs    x2, x2, #1
        b.ne    0b
        mov     x0, #32
        str     x0, [x22, #M_ALIGN]
        mov     x0, #128
        str     x0, [x22, #M_HD]
        str     x0, [x22, #M_HDV]
        movz    w0, #0x37bd                     // 1e-6f
        movk    w0, #0x3586, lsl #16
        str     w0, [x22, #M_EPS]
        movz    w0, #0x4000                     // 10000.0f
        movk    w0, #0x461c, lsl #16
        str     w0, [x22, #M_THETA]

        // open, size, map
        mov     x0, x19
        mov     w1, #0                          // O_RDONLY
        bl      _open
        cmp     w0, #0
        b.ge    2f
        LADR    x0, s_open
        bl      die
2:      mov     w23, w0
        mov     w0, w23
        mov     x1, #0
        mov     w2, #2                          // SEEK_END
        bl      _lseek
        mov     x24, x0                         // file size
        cmp     x24, #64
        b.ge    3f
        LADR    x0, s_short
        bl      die
3:      mov     x1, #0x3FFF                     // length: 16 KiB pages
        add     x1, x24, x1
        and     x1, x1, #~0x3FFF
        str     x1, [x22, #M_FSIZE]
        mov     x0, #0
        mov     w2, #1                          // PROT_READ
        mov     w3, #1                          // MAP_SHARED
        mov     w4, w23
        mov     x5, #0
        bl      _mmap
        cmn     x0, #1
        b.ne    4f
        LADR    x0, s_mmap
        bl      die
4:      mov     x20, x0
        str     x0, [x22, #M_FILE]
        mov     w0, w23
        bl      _close
        add     x25, x20, x24                   // end of file
        ldr     w0, [x20]
        movz    w1, #0x4747                     // "GGUF"
        movk    w1, #0x4655, lsl #16
        cmp     w0, w1
        b.eq    5f
        LADR    x0, s_magic
        bl      die
5:      ldr     x26, [x20, #8]                  // tensor count
        ldr     x21, [x20, #16]                 // kv count
        add     x19, x20, #24

        // ---- key/value pairs ------------------------------------------------
6:      cbz     x21, 20f
        ldr     x27, [x19]                      // key length
        add     x28, x19, #8                    // key bytes
        add     x19, x28, x27
        ldr     w23, [x19]                      // value type
        add     x19, x19, #4
        // match the key against kv_table: {u64 name, u64 len, u32 kind, u32 dest}
        LADR    x24, kv_table
7:      ldr     x0, [x24]
        cbz     x0, 12f                         // not a key we read: skip
        ldr     x2, [x24, #8]
        cmp     x2, x27
        b.ne    11f
        mov     x1, x28
        bl      memeq
        cbz     x0, 11f
        ldr     w0, [x24, #16]                  // kind
        ldr     w1, [x24, #20]                  // dest
        cmp     w0, #1
        b.eq    9f
        cmp     w0, #2
        b.eq    10f
        // kind 0: integer
        mov     w0, w23
        mov     x1, x19
        bl      read_int
        ldr     w1, [x24, #20]
        str     x0, [x22, x1]
        b       12f
9:      // kind 1: f32
        cmp     w23, #6
        b.ne    12f
        ldr     w0, [x19]
        str     w0, [x22, x1]
        b       12f
10:     // kind 2: general.architecture must be "qwen3"
        cmp     w23, #8
        b.ne    90f
        ldr     x2, [x19]
        cmp     x2, #5
        b.ne    90f
        add     x0, x19, #8
        LADR    x1, s_qwen3
        bl      memeq
        cbz     x0, 90f
        b       12f
11:     add     x24, x24, #24
        b       7b
12:     mov     w0, w23
        mov     x1, x19
        bl      skip_val
        mov     x19, x1
        cmp     x19, x25
        b.hi    91f
        sub     x21, x21, #1
        b       6b

        // ---- tensor infos ---------------------------------------------------
20:     cbz     x26, 40f
        ldr     x27, [x19]                      // name length
        add     x28, x19, #8                    // name
        add     x19, x28, x27
        ldr     w0, [x19]                       // n_dims
        add     x1, x19, #4                     // dims
        ldr     x2, [x1]                        // dims[0]
        ldr     x3, [x1, #8]                    // dims[1] (garbage if n_dims == 1)
        add     x19, x1, x0, lsl #3
        ldr     w23, [x19]                      // type
        ldr     x24, [x19, #4]                  // offset (relative to data)
        add     x19, x19, #12
        stp     x2, x3, [sp, #96]
        // token_embd / output_norm / output
        LADR    x0, s_temb
        mov     x1, x28
        mov     x2, x27
        mov     x3, #M_EMB
        bl      tname
        cbz     x0, 21f
        ldp     x2, x3, [sp, #96]
        str     x2, [x22, #M_EMBDIM]
        str     x3, [x22, #M_VOCAB]
        b       30f
21:     LADR    x0, s_onorm
        mov     x1, x28
        mov     x2, x27
        mov     x3, #M_ONORM
        bl      tname
        cbnz    x0, 30f
        LADR    x0, s_out
        mov     x1, x28
        mov     x2, x27
        mov     x3, #M_OUT
        bl      tname
        cbnz    x0, 30f
        // "blk.N.suffix"
        cmp     x27, #6
        b.lo    30f
        ldr     w0, [x28]
        movz    w1, #0x6c62                     // "blk."
        movk    w1, #0x2e6b, lsl #16
        cmp     w0, w1
        b.ne    30f
        add     x0, x28, #4
        bl      parse_u64                       // x0 layer, x1 -> '.'
        cmp     x0, #MAXL
        b.hs    92f
        ldrb    w2, [x1]
        cmp     w2, #'.'
        b.ne    30f
        mov     x4, #LR_SIZE
        mul     x4, x0, x4
        add     x4, x4, #M_LAYERS               // layer record offset in g_m
        add     x1, x1, #1                      // suffix
        add     x2, x28, x27
        sub     x2, x2, x1                      // suffix length
        stp     x1, x2, [sp, #96]
        mov     x5, x4
        LADR    x6, sfx_table                   // {u64 name, u64 len, u64 pair}
22:     ldr     x0, [x6]
        cbz     x0, 30f
        ldr     x7, [x6, #8]
        ldp     x1, x2, [sp, #96]
        cmp     x2, x7
        b.ne    23f
        stp     x5, x6, [sp, #-16]!
        bl      memeq
        ldp     x5, x6, [sp], #16
        cbz     x0, 23f
        ldr     x7, [x6, #16]
        add     x7, x7, x5
        str     x24, [x22, x7]
        add     x7, x7, #8
        str     x23, [x22, x7]
        b       30f
23:     add     x6, x6, #24
        b       22b
30:     sub     x26, x26, #1
        b       20b

        // ---- data start, absolute offsets -------------------------------------
40:     sub     x0, x19, x20
        ldr     x1, [x22, #M_ALIGN]
        sub     x2, x1, #1
        add     x0, x0, x2
        udiv    x0, x0, x1
        mul     x0, x0, x1
        str     x0, [x22, #M_DATA]
        mov     x26, x0
        ldr     x0, [x22, #(M_EMB + 8)]
        cmn     x0, #1
        b.ne    41f
        LADR    x0, s_noemb
        bl      die
41:     ldr     x0, [x22, #M_EMB]
        add     x0, x0, x26
        str     x0, [x22, #M_EMB]
        ldr     x0, [x22, #(M_ONORM + 8)]
        cmn     x0, #1
        b.eq    93f
        ldr     x0, [x22, #M_ONORM]
        add     x0, x0, x26
        str     x0, [x22, #M_ONORM]
        ldr     x0, [x22, #(M_OUT + 8)]
        cmn     x0, #1
        b.ne    42f
        ldp     x0, x1, [x22, #M_EMB]           // tied: output = token_embd
        stp     x0, x1, [x22, #M_OUT]
        b       43f
42:     ldr     x0, [x22, #M_OUT]
        add     x0, x0, x26
        str     x0, [x22, #M_OUT]
43:     ldr     x21, [x22, #M_NL]
        cbz     x21, 93f
        cmp     x21, #MAXL
        b.hi    92f
        add     x1, x22, #M_LAYERS
44:     mov     x3, #0
45:     ldr     x0, [x1, #8]
        cmn     x0, #1
        b.eq    93f
        ldr     x0, [x1]
        add     x0, x0, x26
        str     x0, [x1], #16
        add     x3, x3, #1
        cmp     x3, #LR_NPAIRS
        b.lo    45b
        add     x1, x1, #(LR_SIZE - 16 * LR_NPAIRS)
        subs    x21, x21, #1
        b.ne    44b
        // shapes this engine's kernels take
        ldr     x0, [x22, #M_HD]
        cmp     x0, #128
        b.ne    94f
        ldr     x0, [x22, #M_HDV]
        cmp     x0, #128
        b.ne    94f
        ldr     x0, [x22, #M_NH]
        ldr     x1, [x22, #M_NKV]
        cbz     x1, 94f
        udiv    x2, x0, x1
        msub    x3, x2, x1, x0
        cbnz    x3, 94f
        cmp     x2, #8
        b.hi    94f
        ldr     x0, [x22, #M_DIM]
        ldr     x1, [x22, #M_EMBDIM]
        cmp     x0, x1
        b.ne    94f
        tst     x0, #255
        b.ne    94f
        ldr     x0, [x22, #M_FFN]
        tst     x0, #255
        b.ne    94f

        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #112
        ret

90:     LADR    x0, s_arch
        bl      die
91:     LADR    x0, s_trunc
        bl      die
92:     LADR    x0, s_layers
        bl      die
93:     LADR    x0, s_missing
        bl      die
94:     LADR    x0, s_shape
        bl      die

// tname(x0 = NUL-terminated name, x1 = tensor name, x2 = its length, x3 =
// pair offset in g_m) -> x0 1 and the pair stored (x24 offset, w23 type)
// when the names match. Uses gguf_load's x22..x24.
tname:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x3, [sp, #16]
        mov     x4, x0
1:      ldrb    w5, [x4]
        cbz     w5, 2f
        add     x4, x4, #1
        b       1b
2:      sub     x4, x4, x0
        cmp     x4, x2
        b.ne    3f
        bl      memeq
        cbz     x0, 3f
        ldr     x3, [sp, #16]
        add     x3, x3, x22
        str     x24, [x3]
        str     x23, [x3, #8]
        mov     x0, #1
        ldp     x29, x30, [sp], #32
        ret
3:      mov     x0, #0
        ldp     x29, x30, [sp], #32
        ret

// read_int(w0 = GGUF type, x1 = value) -> x0 (zero / sign extended)
read_int:
        cmp     w0, #0
        b.eq    1f
        cmp     w0, #1
        b.eq    2f
        cmp     w0, #2
        b.eq    3f
        cmp     w0, #3
        b.eq    4f
        cmp     w0, #4
        b.eq    5f
        cmp     w0, #5
        b.eq    6f
        cmp     w0, #7
        b.eq    1f
        ldr     x0, [x1]                        // 10, 11 (and 12: bits)
        ret
1:      ldrb    w0, [x1]
        ret
2:      ldrsb   x0, [x1]
        ret
3:      ldrh    w0, [x1]
        ret
4:      ldrsh   x0, [x1]
        ret
5:      ldr     w0, [x1]
        ret
6:      ldrsw   x0, [x1]
        ret

// skip_val(w0 = GGUF type, x1 = value) -> x1 past it
skip_val:
        cmp     w0, #8
        b.eq    3f
        cmp     w0, #9
        b.eq    4f
        LADR    x2, type_size
        cmp     w0, #12
        b.hi    9f
        ldrb    w3, [x2, w0, uxtw]
        add     x1, x1, x3
        ret
3:      ldr     x2, [x1]
        add     x1, x1, #8
        add     x1, x1, x2
        ret
4:      ldr     w4, [x1]                        // element type
        ldr     x5, [x1, #4]                    // count
        add     x1, x1, #12
        cmp     w4, #8
        b.eq    6f
        cmp     w4, #9
        b.eq    9f                              // arrays of arrays: not in GGUF files we read
        LADR    x2, type_size
        cmp     w4, #12
        b.hi    9f
        ldrb    w3, [x2, w4, uxtw]
        madd    x1, x3, x5, x1
        ret
6:      cbz     x5, 7f
        ldr     x2, [x1]
        add     x1, x1, #8
        add     x1, x1, x2
        sub     x5, x5, #1
        b       6b
7:      ret
9:      LADR    x0, s_trunc
        b       die

// ----------------------------------------------------------------------------
        .section __TEXT,__const
type_size:
        .byte   1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8

        .section __DATA,__const
        .p2align 3
kv_table:       // name, length, kind (0 int, 1 f32, 2 arch), destination in g_m
        .quad   k_arch, 20
        .long   2, 0
        .quad   k_nl, 17
        .long   0, M_NL
        .quad   k_dim, 22
        .long   0, M_DIM
        .quad   k_ffn, 25
        .long   0, M_FFN
        .quad   k_nh, 26
        .long   0, M_NH
        .quad   k_nkv, 29
        .long   0, M_NKV
        .quad   k_hd, 26
        .long   0, M_HD
        .quad   k_hdv, 28
        .long   0, M_HDV
        .quad   k_theta, 20
        .long   1, M_THETA
        .quad   k_eps, 38
        .long   1, M_EPS
        .quad   k_ctx, 20
        .long   0, M_MCTX
        .quad   k_eos, 27
        .long   0, M_EOS
        .quad   k_align, 17
        .long   0, M_ALIGN
        .quad   0, 0, 0

sfx_table:      // suffix, length, pair offset in the layer record
        .quad   x_q, 13, LR_Q
        .quad   x_k, 13, LR_K
        .quad   x_v, 13, LR_V
        .quad   x_o, 18, LR_O
        .quad   x_g, 15, LR_G
        .quad   x_u, 13, LR_U
        .quad   x_d, 15, LR_D
        .quad   x_an, 16, LR_ANORM
        .quad   x_fn, 15, LR_FNORM
        .quad   x_qn, 18, LR_QN
        .quad   x_kn, 18, LR_KN
        .quad   0, 0, 0

        .section __TEXT,__cstring
k_arch:   .asciz "general.architecture"
k_nl:     .asciz "qwen3.block_count"
k_dim:    .asciz "qwen3.embedding_length"
k_ffn:    .asciz "qwen3.feed_forward_length"
k_nh:     .asciz "qwen3.attention.head_count"
k_nkv:    .asciz "qwen3.attention.head_count_kv"
k_hd:     .asciz "qwen3.attention.key_length"
k_hdv:    .asciz "qwen3.attention.value_length"
k_theta:  .asciz "qwen3.rope.freq_base"
k_eps:    .asciz "qwen3.attention.layer_norm_rms_epsilon"
k_ctx:    .asciz "qwen3.context_length"
k_eos:    .asciz "tokenizer.ggml.eos_token_id"
k_align:  .asciz "general.alignment"
s_qwen3:  .asciz "qwen3"
s_temb:   .asciz "token_embd.weight"
s_onorm:  .asciz "output_norm.weight"
s_out:    .asciz "output.weight"
x_q:      .asciz "attn_q.weight"
x_k:      .asciz "attn_k.weight"
x_v:      .asciz "attn_v.weight"
x_o:      .asciz "attn_output.weight"
x_g:      .asciz "ffn_gate.weight"
x_u:      .asciz "ffn_up.weight"
x_d:      .asciz "ffn_down.weight"
x_an:     .asciz "attn_norm.weight"
x_fn:     .asciz "ffn_norm.weight"
x_qn:     .asciz "attn_q_norm.weight"
x_kn:     .asciz "attn_k_norm.weight"
s_open:   .asciz "cannot open the model file"
s_short:  .asciz "model file too short"
s_mmap:   .asciz "cannot map the model file"
s_magic:  .asciz "not a GGUF file"
s_arch:   .asciz "this engine runs Qwen3 dense GGUF files (general.architecture qwen3)"
s_trunc:  .asciz "GGUF metadata unreadable"
s_layers: .asciz "too many layers"
s_missing: .asciz "a tensor the Qwen3 graph needs is missing"
s_shape:  .asciz "model shape not supported (head_dim 128, n_heads a multiple of n_kv_heads up to 8x, dims multiples of 256)"
s_noemb:  .asciz "token_embd.weight missing"

        .globl g_m
        .zerofill __DATA,__bss,g_m,M_SIZE,4
