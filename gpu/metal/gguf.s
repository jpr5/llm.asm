
// ============================================================================
// gpu/metal/gguf.s -- map a GGUF file and index it: every metadata key
// (name, type, where its value lies) and every tensor (name, dims, type,
// file offset). The graph program (prog.s) reads both by name. The file is
// mapped once (read-only) and later wrapped in one MTLBuffer; kernels read
// the tensors' blocks where they lie in the file.  Nothing is read through a
// length, count or offset of the file's before gguf_whole has held every one
// of them against its end; whether a tensor's shape is the model's, prog.s
// asks (check_file).  A key that is there twice is refused, so that whoever else reads
// the file (the tokenizer: cpuglue.s) can't take the other one.
// ============================================================================
        .include "metal.inc"

.equ MAXKV,     1024
.equ MAXT,      8192

        .text
        .p2align 2

// ----------------------------------------------------------------------------
// gguf_load(x0 = path): maps the file, indexes it, fills g_m's general
// fields. Dies on a file it cannot read.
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
        LADR    x22, g_m
        mov     x0, #-1
        str     x0, [x22, #M_EOS]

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
        str     x24, [x22, #M_FBYTES]
        LDRG    x0, g_plepath                   // a second file (--ple): both in one range
        cbz     x0, 31f
        mov     w1, w23
        mov     x2, x24
        bl      ple_reserve
        b       4f
31:     mov     x0, #0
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
        mov     x0, x20
        mov     x1, x24
        bl      gguf_whole
        str     x1, [x22, #M_ALIGN]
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
        cmp     x26, #MAXT
        b.hi    91f
        cmp     x21, #MAXKV
        b.hi    91f
        str     x26, [x22, #M_NT]
        str     x21, [x22, #M_NKVS]
        add     x19, x20, #24

        // ---- key/value pairs: {key, key length, type, value} ----------------
        LADR    x27, g_kv
6:      cbz     x21, 20f
        ldr     x0, [x19]                       // key length
        add     x1, x19, #8                     // key bytes
        add     x19, x1, x0
        ldr     w2, [x19]                       // value type
        add     x19, x19, #4
        stp     x1, x0, [x27]
        stp     x2, x19, [x27, #16]
        add     x27, x27, #32
        mov     w0, w2
        mov     x1, x19
        bl      skip_val
        mov     x19, x1
        cmp     x19, x25
        b.hi    91f
        sub     x21, x21, #1
        b       6b

        // no key twice: the program would take the first, the tokenizer the last (cpuglue.s)
20:     LADR    x27, g_kv
        ldr     x21, [x22, #M_NKVS]
11:     cbz     x21, 14f
        sub     x21, x21, #1
        add     x23, x27, #32                   // the keys after it
        mov     x28, x21
12:     cbz     x28, 13f
        ldp     x0, x2, [x27]
        ldp     x1, x3, [x23], #32
        sub     x28, x28, #1
        cmp     x2, x3
        b.ne    12b
        bl      memeq
        cbz     x0, 12b
        LADR    x0, s_twice
        bl      die
13:     add     x27, x27, #32
        b       11b

        // ---- tensor infos: {name, length, ne0, ne1, type, offset} -------------
14:     LADR    x27, g_t
        mov     x28, x26
21:     cbz     x28, 40f
        ldr     x0, [x19]                       // name length
        add     x1, x19, #8                     // name
        add     x19, x1, x0
        stp     x1, x0, [x27]
        ldr     w0, [x19]                       // n_dims
        add     x1, x19, #4                     // dims
        ldr     x2, [x1]                        // dims[0]
        mov     x3, #1
        cmp     w0, #2
        b.lo    22f
        ldr     x3, [x1, #8]                    // dims[1]
22:     cmp     w0, #3                          // dims beyond 2 fold into ne1
        b.lo    23f
        ldr     x4, [x1, #16]
        mul     x3, x3, x4
        cmp     w0, #4
        b.lo    23f
        ldr     x4, [x1, #24]
        mul     x3, x3, x4
23:     stp     x2, x3, [x27, #16]
        add     x19, x1, x0, lsl #3
        ldr     w0, [x19]                       // type
        ldr     x1, [x19, #4]                   // offset (relative to data)
        add     x19, x19, #12
        stp     x0, x1, [x27, #32]
        add     x27, x27, #48
        cmp     x19, x25
        b.hi    91f
        sub     x28, x28, #1
        b       21b

        // ---- data start, absolute offsets -----------------------------------
40:     sub     x0, x19, x20                    // (M_ALIGN: gguf_whole's)
        ldr     x1, [x22, #M_ALIGN]
        sub     x2, x1, #1
        add     x0, x0, x2
        udiv    x0, x0, x1
        mul     x0, x0, x1
        str     x0, [x22, #M_DATA]
        LADR    x27, g_t
        mov     x28, x26
42:     cbz     x28, 43f
        ldr     x1, [x27, #40]
        add     x1, x1, x0
        str     x1, [x27, #40]
        add     x27, x27, #48
        sub     x28, x28, #1
        b       42b

        // ---- general fields -----------------------------------------------------
43:     LADR    x0, k_arch
        mov     x1, #20
        bl      gguf_kv
        cbz     x0, 90f
        cmp     w1, #8
        b.ne    90f
        ldr     x1, [x0]
        add     x0, x0, #8
        cmp     x1, #48
        b.hi    90f
        stp     x0, x1, [x22, #M_ARCH]
        LADR    x0, k_eos
        mov     x1, #27
        bl      gguf_kv
        cbz     x0, 44f
        bl      gguf_val
        str     x0, [x22, #M_EOS]
44:     LADR    x0, k_nl
        bl      gguf_meta_at
        str     x0, [x22, #M_NL]
        LADR    x0, k_dim
        bl      gguf_meta_at
        str     x0, [x22, #M_DIM]
        LADR    x0, k_nh
        bl      gguf_meta_at
        str     x0, [x22, #M_NH]
        LADR    x0, k_nkv
        bl      gguf_meta_at
        cbnz    x0, 45f
        ldr     x0, [x22, #M_NH]
45:     str     x0, [x22, #M_NKV]
        LADR    x0, k_ffn
        bl      gguf_meta_at
        str     x0, [x22, #M_FFN]
        LADR    x0, k_ctx
        bl      gguf_meta_at
        str     x0, [x22, #M_MCTX]
        LADR    x0, k_temb
        mov     x1, #17
        bl      gguf_tensor
        cbz     x0, 46f
        ldr     x0, [x0, #24]
46:     str     x0, [x22, #M_VOCAB]
        LDRG    x0, g_plepath
        cbz     x0, 47f
        bl      gguf_ple
47:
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

// gguf_whole(x0 = a file in memory, x1 = its bytes) -> x1 the alignment of its
// data.  Every key, value, name and tensor lies inside the file, or this dies
// (gpu/bm/gguf_whole.inc, the no-OS engine's, takes the same files): 24 bytes
// and "GGUF"; no array of arrays; an alignment that is a UINT32 a power of two;
// tensors of 1 to 4 dimensions, whose bytes end before the file does (one of a
// type no kernel reads counts from its offset alone).  Leaf.
//   x9 file, x10 its end, x11 cursor, x12 alignment, x13 left to read
.macro W_SKIP n                                 // n bytes (a register but x8)
        sub     x8, x10, x11
        cmp     x8, \n
        b.lo    .Lwbad
        add     x11, x11, \n
.endm
.macro W_INT r, n                               // a number of n bytes
        sub     x8, x10, x11
        cmp     x8, #\n
        b.lo    .Lwbad
        ldr     \r, [x11], #\n
.endm
gguf_whole:
        cmp     x1, #24
        b.lo    .Lwbad
        mov     x9, x0
        add     x10, x0, x1
        ldr     w2, [x9]
        movz    w3, #0x4747                     // "GGUF"
        movk    w3, #0x4655, lsl #16
        cmp     w2, w3
        b.ne    .Lwmagic
        add     x11, x9, #24
        mov     x12, #32
        LADR    x7, type_size
        ldr     x13, [x9, #16]                  // keys
.Lwkv:  cbz     x13, .Lwkvd
        sub     x13, x13, #1
        W_INT   x3, 8                           // its name
        mov     x2, x11
        W_SKIP  x3
        W_INT   w14, 4                          // its value's type
        cmp     w14, #4                         // general.alignment, a UINT32
        ccmp    x3, #17, #0, eq
        b.ne    .Lwval
        LADR    x4, k_align
        ldp     x5, x6, [x4]
        ldp     x3, x15, [x2]
        cmp     x3, x5
        ccmp    x15, x6, #0, eq
        ldrb    w5, [x4, #16]
        ldrb    w6, [x2, #16]
        ccmp    w5, w6, #0, eq
        b.ne    .Lwval
        W_INT   w12, 4
        cbz     w12, .Lwbad
        sub     w3, w12, #1
        tst     w3, w12
        b.ne    .Lwbad
        b       .Lwkv
.Lwval: cmp     w14, #8
        b.eq    .Lwstr
        cmp     w14, #9
        b.eq    .Lwarr
        cmp     w14, #12
        b.hi    .Lwbad
        ldrb    w3, [x7, w14, uxtw]
        W_SKIP  x3
        b       .Lwkv
.Lwstr: W_INT   x3, 8
        W_SKIP  x3
        b       .Lwkv
.Lwarr: W_INT   w14, 4                          // its elements' type, how many
        W_INT   x15, 8
        cmp     w14, #8
        b.eq    .Lwstrs
        cmp     w14, #12
        b.hi    .Lwbad
        ldrb    w3, [x7, w14, uxtw]
        cbz     w3, .Lwbad                      // arrays of arrays
        umulh   x4, x3, x15
        cbnz    x4, .Lwbad
        mul     x3, x3, x15
        W_SKIP  x3
        b       .Lwkv
.Lwstrs:
        cbz     x15, .Lwkv
        sub     x15, x15, #1
        W_INT   x3, 8
        W_SKIP  x3
        b       .Lwstrs
        // the tensors, twice: to their end, where the data begins after the
        // alignment, then each against the file's end
.Lwkvd: mov     x16, x11
        mov     x17, #0                         // the data's bytes + 1 (0: the first time)
.Lwpass:
        mov     x11, x16
        ldr     x13, [x9, #8]
.Lwt:   cbz     x13, .Lwtd
        sub     x13, x13, #1
        W_INT   x3, 8                           // its name
        W_SKIP  x3
        W_INT   w14, 4                          // dimensions
        sub     w3, w14, #1
        cmp     w3, #3
        b.hi    .Lwbad
        W_INT   x4, 8                           // the first, the others' product
        mov     x5, #1
.Lwd:   subs    w14, w14, #1
        b.eq    .Lwdd
        W_INT   x3, 8
        umulh   x6, x5, x3
        cbnz    x6, .Lwbad
        mul     x5, x5, x3
        b       .Lwd
.Lwdd:  W_INT   w14, 4                          // type, offset in the data
        W_INT   x15, 8
        cbz     x17, .Lwt
        sub     x2, x17, #1
        cmp     x15, x2
        b.hi    .Lwbad
        sub     x2, x2, x15                     // what is left after it
        LADR    x3, whole_types
.Lwty:  ldr     w6, [x3]
        cmn     w6, #1
        b.eq    .Lwt
        cmp     w6, w14
        b.eq    .Lwsz
        add     x3, x3, #12
        b       .Lwty
.Lwsz:  ldp     w6, w3, [x3, #4]                // values, bytes of a block
        udiv    x8, x4, x6
        msub    x6, x8, x6, x4
        cbnz    x6, .Lwt                        // (not whole blocks: refused by its shape)
        umulh   x6, x8, x3
        cbnz    x6, .Lwbad
        mul     x8, x8, x3
        umulh   x6, x8, x5
        cbnz    x6, .Lwbad
        mul     x8, x8, x5
        cmp     x8, x2
        b.hi    .Lwbad
        b       .Lwt
.Lwtd:  cbnz    x17, .Lwok
        sub     x2, x11, x9                     // the data's offset
        sub     x3, x12, #1
        add     x2, x2, x3
        bic     x2, x2, x3
        sub     x3, x10, x9
        subs    x3, x3, x2
        b.lo    .Lwbad
        add     x17, x3, #1
        b       .Lwpass
.Lwok:  mov     x1, x12
        ret
.Lwmagic:
        LADR    x0, s_magic
        b       die
.Lwbad: LADR    x0, s_trunc
        b       die

// gguf_kv(x0 = key, x1 = its length) -> x0 the value (0: absent), w1 its type
        .globl gguf_kv
gguf_kv:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        LADR    x21, g_kv
        LADR    x22, g_m
        ldr     x22, [x22, #M_NKVS]
1:      cbz     x22, 8f
        ldr     x2, [x21, #8]
        cmp     x2, x20
        b.ne    2f
        ldr     x0, [x21]
        mov     x1, x19
        bl      memeq
        cbz     x0, 2f
        ldp     x1, x0, [x21, #16]
        b       9f
2:      add     x21, x21, #32
        sub     x22, x22, #1
        b       1b
8:      mov     x0, #0
        mov     w1, #-1
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// gguf_val(x0 = value, w1 = type) -> x0: integers zero / sign extended,
// f32 as its bits, f64 as f32 bits, bool as 0 / 1; leaf
        .globl gguf_val
gguf_val:
        mov     x2, x0
        cmp     w1, #12
        b.ne    1f
        ldr     d0, [x2]
        fcvt    s0, d0
        fmov    w0, s0
        ret
1:      cmp     w1, #6
        b.ne    2f
        ldr     w0, [x2]
        ret
2:      mov     w0, w1
        mov     x1, x2
        b       read_int

// gguf_meta_at(x0 = NUL-terminated key after "<arch>.") -> x0 its value (0:
// absent)
        .globl gguf_meta_at
gguf_meta_at:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      gguf_archkey
        bl      gguf_kv
        cbz     x0, 1f
        bl      gguf_val
1:      ldp     x29, x30, [sp], #16
        ret

// gguf_archkey(x0 = NUL-terminated suffix) -> x0 "<arch>.<suffix>" (a
// buffer), x1 its length; leaf
        .globl gguf_archkey
gguf_archkey:
        LADR    x9, g_m
        ldp     x10, x11, [x9, #M_ARCH]
        LADR    x12, g_keybuf
        mov     x13, #0
1:      cmp     x13, x11
        b.hs    2f
        ldrb    w14, [x10, x13]
        strb    w14, [x12, x13]
        add     x13, x13, #1
        b       1b
2:      mov     w14, #'.'
        strb    w14, [x12, x13]
        add     x13, x13, #1
3:      ldrb    w14, [x0], #1
        cbz     w14, 4f
        cmp     x13, #250
        b.hs    4f
        strb    w14, [x12, x13]
        add     x13, x13, #1
        b       3b
4:      mov     x0, x12
        mov     x1, x13
        ret

// gguf_arch_text() -> x0 general.architecture for a message, NUL-terminated
// (a buffer): what is no printable ASCII in the file is '?'; leaf
        .globl gguf_arch_text
gguf_arch_text:
        LADR    x9, g_m
        ldp     x10, x11, [x9, #M_ARCH]         // (no more than 48 bytes)
        LADR    x0, g_keybuf
        mov     x13, #0
        mov     w15, #'?'
1:      cmp     x13, x11
        b.hs    2f
        ldrb    w14, [x10, x13]
        sub     w12, w14, #' '
        cmp     w12, #('~' - ' ')
        csel    w14, w14, w15, ls
        strb    w14, [x0, x13]
        add     x13, x13, #1
        b       1b
2:      strb    wzr, [x0, x13]
        ret

// gguf_tensor(x0 = name, x1 = its length) -> x0 its record (0: absent):
// {u64 name, u64 length, u64 ne0, u64 ne1 (rows), u64 type, u64 file offset}
        .globl gguf_tensor
gguf_tensor:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        LADR    x21, g_t
        LADR    x22, g_m
        ldr     x22, [x22, #M_NT]
1:      cbz     x22, 8f
        ldr     x2, [x21, #8]
        cmp     x2, x20
        b.ne    2f
        ldr     x0, [x21]
        mov     x1, x19
        bl      memeq
        cbz     x0, 2f
        mov     x0, x21
        b       9f
2:      add     x21, x21, #48
        sub     x22, x22, #1
        b       1b
8:      mov     x0, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// ple_reserve(x0 = second file's path, w1 = the model file's descriptor,
// x2 = its bytes) -> x0 the base of one read-only range holding the model
// file (M_FSIZE bytes) and then the second file, each mapped where it lies
// (no copies), so that one MTLBuffer covers both; M_FSIZE becomes the whole
// range, g_pleoff the second file's offset in it
ple_reserve:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     w19, w1
        mov     x20, x2
        mov     w1, #0                          // O_RDONLY
        bl      _open
        cmp     w0, #0
        b.ge    1f
        LADR    x0, s_pleopen
        bl      die
1:      mov     w21, w0
        mov     x1, #0
        mov     w2, #2                          // SEEK_END
        bl      _lseek
        mov     x22, x0                         // the second file's bytes
        cmp     x22, #64
        b.lt    9f
        LADR    x9, g_m
        ldr     x23, [x9, #M_FSIZE]             // the model file, in whole pages
        mov     x1, #0x3FFF
        add     x1, x22, x1
        and     x1, x1, #~0x3FFF
        add     x24, x23, x1                    // the range
        mov     x0, #0
        mov     x1, x24
        mov     w2, #1                          // PROT_READ
        mov     w3, #0x1002                     // MAP_ANON | MAP_PRIVATE: the reservation
        mov     w4, #-1
        mov     x5, #0
        bl      _mmap
        cmn     x0, #1
        b.eq    9f
        mov     x25, x0
        mov     x1, x23
        mov     w2, #1
        mov     w3, #0x11                       // MAP_SHARED | MAP_FIXED
        mov     w4, w19
        mov     x5, #0
        bl      _mmap
        cmp     x0, x25
        b.ne    9f
        add     x0, x25, x23
        mov     x26, x0
        mov     x1, x22
        mov     w2, #1
        mov     w3, #0x11
        mov     w4, w21
        mov     x5, #0
        bl      _mmap
        cmp     x0, x26
        b.ne    9f
        mov     w0, w21
        bl      _close
        LADR    x9, g_m
        str     x24, [x9, #M_FSIZE]
        adrp    x9, g_pleoff@PAGE
        str     x23, [x9, g_pleoff@PAGEOFF]
        adrp    x9, g_plebytes@PAGE
        str     x22, [x9, g_plebytes@PAGEOFF]
        mov     x0, x25
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
9:      LADR    x0, s_plemap
        bl      die

// gguf_ple(): the second file's table, per_layer_token_embd.weight, into the index after
// the model's tensors, its offset in the range.  The CPU reads its rows there, so nothing
// else of the file is taken: another tensor would be a weight that the GPU doesn't have
// (its own keys are not kept)
gguf_ple:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        str     x25, [sp, #64]
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        LADR    x22, g_m
        ldr     x20, [x22, #M_FILE]
        LDRG    x23, g_pleoff
        add     x20, x20, x23                   // its first byte
        LDRG    x24, g_plebytes
        mov     x0, x20
        mov     x1, x24
        bl      gguf_whole
        sub     x25, x1, #1                     // its alignment - 1
        add     x24, x20, x24                   // its end
        ldr     w0, [x20]
        movz    w1, #0x4747                     // "GGUF"
        movk    w1, #0x4655, lsl #16
        cmp     w0, w1
        b.ne    9f
        ldr     x21, [x20, #16]                 // keys: skipped
        add     x19, x20, #24
1:      cbz     x21, 2f
        ldr     x0, [x19]
        add     x19, x19, #8
        add     x19, x19, x0
        ldr     w0, [x19]
        add     x1, x19, #4
        bl      skip_val
        mov     x19, x1
        cmp     x19, x24
        b.hi    9f
        sub     x21, x21, #1
        b       1b
2:      ldr     x21, [x20, #8]                  // its tensors
        mov     x9, #0                          // the table's record
3:      cbz     x21, 5f
        sub     x21, x21, #1
        ldr     x0, [x19]
        add     x1, x19, #8                     // name
        add     x19, x1, x0
        ldr     w3, [x19]                       // dimensions
        add     x4, x19, #4
        add     x19, x4, x3, lsl #3
        ldr     w5, [x19]                       // type, offset
        ldur    x6, [x19, #4]
        add     x19, x19, #12
        cmp     x19, x24
        b.hi    9f
        cmp     x0, #27                         // the table: nothing else of this file is a weight
        b.ne    3b
        LADR    x2, k_table
        ldp     x7, x8, [x1]
        ldp     x10, x11, [x2]
        cmp     x7, x10
        ccmp    x8, x11, #0, eq
        ldr     x7, [x1, #16]
        ldr     x10, [x2, #16]
        ccmp    x7, x10, #0, eq
        ldur    w7, [x1, #23]
        ldur    w10, [x2, #23]
        ccmp    w7, w10, #0, eq
        b.ne    3b
        cbnz    x9, 8f                          // once, and rows of values: two dimensions, neither of them 0
        cmp     w3, #2
        b.ne    8f
        ldp     x7, x8, [x4]
        cbz     x7, 8f
        cbz     x8, 8f
        ldr     x10, [x22, #M_NT]               // its record: after the model's
        cmp     x10, #MAXT
        b.hs    9f
        LADR    x9, g_t
        mov     x11, #48
        madd    x9, x10, x11, x9
        add     x10, x10, #1
        str     x10, [x22, #M_NT]
        stp     x1, x0, [x9]
        stp     x7, x8, [x9, #16]
        stp     x5, x6, [x9, #32]
        b       3b
5:      cbz     x9, 7f                          // (none: the program misses it)
        sub     x0, x19, x20                    // its data
        add     x0, x0, x25
        bic     x0, x0, x25
        add     x0, x0, x23
        ldr     x1, [x9, #40]
        add     x1, x1, x0
        str     x1, [x9, #40]
7:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
8:      LADR    x0, s_plesh
        bl      die
9:      LADR    x0, s_pletr
        bl      die

        .globl g_plepath, g_pleoff
        .zerofill __DATA,__bss,g_plepath,8,3
        .zerofill __DATA,__bss,g_pleoff,8,3
        .zerofill __DATA,__bss,g_plebytes,8,3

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
        cmp     w0, #10
        b.lo    7f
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
7:      mov     x0, #0                          // strings, arrays: no number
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
        .p2align 2
whole_types:                                    // ggml types: the values and the bytes of a block
        .word   0, 1, 4,  1, 1, 2,  2, 32, 18,  3, 32, 20,  6, 32, 22,  7, 32, 24,  8, 32, 34
        .word   10, 256, 84,  11, 256, 110,  12, 256, 144,  13, 256, 176,  14, 256, 210
        .word   20, 32, 18,  21, 256, 110,  23, 256, 136,  30, 1, 2,  39, 32, 17,  40, 64, 36,  -1, 0, 0

        .section __TEXT,__cstring
k_arch:   .asciz "general.architecture"
k_align:  .asciz "general.alignment"
k_eos:    .asciz "tokenizer.ggml.eos_token_id"
k_nl:     .asciz "block_count"
k_dim:    .asciz "embedding_length"
k_nh:     .asciz "attention.head_count"
k_nkv:    .asciz "attention.head_count_kv"
k_ffn:    .asciz "feed_forward_length"
k_ctx:    .asciz "context_length"
k_temb:   .asciz "token_embd.weight"
s_open:   .asciz "cannot open the model file"
s_short:  .asciz "model file too short"
s_mmap:   .asciz "cannot map the model file"
s_magic:  .asciz "not a GGUF file"
s_arch:   .asciz "GGUF without general.architecture"
s_trunc:  .asciz "the GGUF file is cut short, or its header is damaged"
s_pleopen: .asciz "cannot open the --ple file"
s_plemap: .asciz "cannot map the --ple file beside the model file"
s_twice:  .asciz "the GGUF file has a key twice"
s_pletr:  .asciz "the --ple file is not a GGUF file we can read"
s_plesh:  .asciz "the --ple file's per_layer_token_embd.weight is not one table of rows"
k_table:  .asciz "per_layer_token_embd.weight"

        .globl g_m
        .zerofill __DATA,__bss,g_m,M_SIZE,4
        .zerofill __DATA,__bss,g_kv,(MAXKV * 32),4
.ifdef NVOPS
        .globl g_t                              // (gpu/arm64/prog_nv.inc)
.endif
        .zerofill __DATA,__bss,g_t,(MAXT * 48),4
        .zerofill __DATA,__bss,g_keybuf,256,4
