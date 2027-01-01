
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
3:
.ifndef NVOPS
        mov     x0, x19                         // one of several files? all of them then (cpuparts.s)
        mov     w1, w23
        mov     x2, x24
        LDRG    x3, g_plepath
        bl      parts_open
        cbz     x0, 30f
        bl      die
30:     mov     x24, x1
        adrp    x9, g_front@PAGE
        str     x2, [x9, g_front@PAGEOFF]
        adrp    x9, g_plepath@PAGE
        str     x3, [x9, g_plepath@PAGEOFF]
.endif
        mov     x1, #0x3FFF                     // length: 16 KiB pages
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
31:     mov     x0, x1
        bl      map_room
        mov     w1, w23
        bl      map_model
4:      mov     x20, x0
        str     x0, [x22, #M_FILE]
        adrp    x9, g_refused@PAGE              // from here on a refusal says what the file is (util.s)
        add     x9, x9, g_refused@PAGEOFF
        stp     x0, x24, [x9]
        mov     w0, w23
        bl      _close
        mov     x0, x20
        mov     x1, x24
        LDRG    x2, g_front                     // (several files: the first one's data starts at a page)
        cmp     x2, #0
        mov     x3, #0x4000
        csel    x2, x3, xzr, ne
        bl      gguf_whole
        str     x1, [x22, #M_ALIGN]
        add     x25, x20, x24                   // end of file
        ldr     x26, [x20, #8]                  // tensor count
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

        // ---- the tensors, {name, length, ne0, the others' product, type, place}: the gate's records ----
20:     LADR    x27, g_t
        LADR    x9, g_gate_rec
        mov     x28, x26
21:     cbz     x28, 40f
        ldp     x0, x1, [x9, #8]                // the name's place, its length and (above it) the type
        add     x0, x0, x20
        lsr     x5, x1, #32
        mov     w1, w1
        stp     x0, x1, [x27]
        ldp     x2, x3, [x9, #32]
        ldp     x0, x1, [x9, #48]
        mul     x3, x3, x0                      // (the gate has multiplied them all)
        mul     x3, x3, x1
        stp     x2, x3, [x27, #16]
        ldr     x6, [x9, #64]
        stp     x5, x6, [x27, #32]
        add     x9, x9, #80
        add     x27, x27, #48
        sub     x28, x28, #1
        b       21b
40:     LADR    x0, g_gate
        ldr     x0, [x0]
        str     x0, [x22, #M_DATA]

        // ---- general fields -----------------------------------------------------
        LADR    x0, k_arch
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
        ldp     x9, x10, [x22, #M_ARCH]         // Qwen4 alone reads one: whoever names it for another model is told
        cmp     x10, #8
        b.ne    45f
        ldr     x9, [x9]
        ldr     x10, =0x707865346E657771        // "qwen4exp"
        cmp     x9, x10
        b.eq    47f
45:     mov     x0, #1
        adrp    x9, g_pleidle@PAGE
        str     x0, [x9, g_pleidle@PAGEOFF]
        LADR    x0, s_plenone
        bl      ob_str
        mov     w0, #2
        bl      ob_flush
47:
        // no weight that is an infinity or a NaN: every tensor of a type that a kernel reads (aarch64/gguf.s)
        ldr     x28, [x22, #M_NT]               // (with the second file's table)
        adrp    x9, g_unsound@PAGE
        str     x28, [x9, g_unsound@PAGEOFF]
.ifndef NVOPS
        mov     x0, x28                         // on all cores: it reads the whole file
        mov     x1, #0                          // DISPATCH_APPLY_AUTO
        mov     x2, x20
        LADR    x3, look_at
        bl      _dispatch_apply_f
.else
        mov     x27, #0
48:     cmp     x27, x28
        b.hs    49f
        mov     x0, x20
        mov     x1, x27
        bl      ask_at
        mov     x0, x20
        mov     x1, x27
        bl      look_at
        add     x27, x27, #1
        b       48b
49:
.endif
        LDRG    x27, g_unsound
        cmp     x27, x28
        b.hs    50f
        mov     x9, #48
        mul     x27, x27, x9
        LADR    x9, g_t
        add     x27, x27, x9
        LADR    x9, g_fin                       // the CPU engines' line
        LADR    x1, s_fin1
        mov     x2, #12
        bl      481f
        ldp     x1, x2, [x27]
        cmp     x2, #120
        mov     x3, #120
        csel    x2, x2, x3, lo
        bl      481f
        LADR    x1, s_fin2
        mov     x2, #54
        bl      481f
        LADR    x0, g_fin
        bl      die
481:    cbz     x2, 482f                        // x2 bytes from x1 to x9, which is behind them then
        ldrb    w3, [x1], #1
        strb    w3, [x9], #1
        sub     x2, x2, #1
        b       481b
482:    ret
50:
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

.ifdef NVOPS
// ask_at(x0 = the file in memory, x1 = a tensor's index): it is the first to read a tensor: one that lies on a disk is asked for as a whole (libc.s file_ahead)
ask_at:
        LADR    x9, g_t
        mov     x10, #48
        madd    x9, x1, x10, x9
        LADR    x10, g_m
        ldr     x11, [x10, #M_FSIZE]            // the last one's end, or the end of its page
        ldr     x10, [x10, #M_NT]
        add     x1, x1, #1
        cmp     x1, x10
        b.hs    1f
        ldr     x11, [x9, #(48 + 40)]           // the next one's place (in front of this one: not asked for)
1:      ldr     x10, [x9, #40]
        add     x0, x0, x10
        subs    x1, x11, x10
        b.hi    file_ahead
        ret
.endif
// look_at(x0 = the file in memory, x1 = a tensor's index): g_unsound becomes its index, if a weight of it is an infinity or a
// NaN and no tensor before it has one
look_at:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x1, [sp, #16]
        LADR    x9, g_t
        mov     x10, #48
        madd    x9, x1, x10, x9
        ldp     x1, x2, [x9, #16]
        ldp     x3, x10, [x9, #32]
        add     x0, x0, x10
        bl      gg_look_tensor
        cbz     x0, 2f
        ldr     x1, [sp, #16]
        LADR    x9, g_unsound
1:      ldaxr   x10, [x9]
        cmp     x1, x10
        csel    x10, x1, x10, lo
        stlxr   w11, x10, [x9]
        cbnz    w11, 1b
2:      ldp     x29, x30, [sp], #32
        ret

// gguf_whole(x0 = a file in memory, x1 = its bytes, x2 = its data's least alignment, or 0) -> x1 the alignment of its
// data.  The one gate has looked at all of its header (aarch64/model_gate.s), or this dies with the gate's line
gguf_whole:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      gate_memory
        cbz     x0, 1f
        add     x0, x0, #7                      // without its "error: " and the end of the line: die has its own
        mov     x9, x0
2:      ldrb    w10, [x9], #1
        cmp     w10, #10
        b.ne    2b
        sturb   wzr, [x9, #-1]
        bl      die
1:      LADR    x1, g_gate
        ldr     x1, [x1, #8]
        ldp     x29, x30, [sp], #16
        ret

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

// map_room(x0 = bytes that files take, whole pages) -> x0 a range of addresses for them, and behind them room for matrices that
// are rewritten (standin.s): nothing is there yet, and it costs no memory.  g_room: where it ends, from its start
.equ ROOM,      10                              // times the files' bytes: 1-bit rows as Q8_0 take five
map_room:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x1, #ROOM
        mul     x1, x0, x1
        adrp    x9, g_room@PAGE
        str     x1, [x9, g_room@PAGEOFF]
        mov     x0, #0
        mov     w2, #0                          // PROT_NONE
        mov     w3, #0x1002                     // MAP_ANON | MAP_PRIVATE
        mov     w4, #-1
        mov     x5, #0
        bl      _mmap
        cmn     x0, #1
        b.eq    1f
        ldp     x29, x30, [sp], #16
        ret
1:      LADR    x0, s_mmap
        bl      die

// map_model(x0 = the range, w1 = the model file's descriptor) -> x0 the range, with the model's M_FSIZE bytes at its start where
// they lie (no copy): the file, or several (cpuparts.s)
map_model:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x0, [sp, #16]
        mov     w4, w1
        LADR    x9, g_m
        ldr     x1, [x9, #M_FSIZE]
        mov     w2, #1                          // PROT_READ
        mov     w3, #0x11                       // MAP_SHARED | MAP_FIXED
        mov     x5, #0
.ifndef NVOPS
        LDRG    x9, g_front
        cbz     x9, 1f
        mov     w3, #0x1012                     // MAP_ANON | MAP_PRIVATE | MAP_FIXED: zeros between the files
        mov     w4, #-1
        bl      _mmap
        cmn     x0, #1
        b.eq    2f
        bl      parts_map
        cbz     x0, 3f
        bl      die
1:
.endif
        bl      _mmap
        cmn     x0, #1
        b.ne    3f
2:      LADR    x0, s_mmap
        bl      die
3:      ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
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
        mov     x0, x24
        bl      map_room
        mov     w1, w19
        bl      map_model
        mov     x25, x0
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
        LADR    x0, k_table                     // the table is there once in both files together: another reader could take the
        mov     x1, #27                         // other one
        bl      gguf_tensor
        cbnz    x0, 6f
        LADR    x22, g_m
        ldr     x20, [x22, #M_FILE]
        LDRG    x23, g_pleoff
        add     x20, x20, x23                   // its first byte
        LDRG    x24, g_plebytes
        mov     x0, x20
        mov     x1, x24
        mov     x2, #0
        bl      gguf_whole
        LADR    x0, k_table                     // the table: nothing else of this file is a weight
        mov     x1, #27
        bl      gate_find
        cbz     x0, 7f                          // (none: the program misses it)
        ldr     w3, [x0, #24]                   // rows of values: two dimensions
        cmp     w3, #2
        b.ne    8f
        ldr     x10, [x22, #M_NT]               // its record: after the model's
        cmp     x10, #MAXT
        b.hs    9f
        LADR    x9, g_t
        mov     x11, #48
        madd    x9, x10, x11, x9
        add     x10, x10, #1
        str     x10, [x22, #M_NT]
        ldp     x1, x2, [x0, #8]                // name, its length and (above it) the type
        add     x1, x1, x20
        lsr     x5, x2, #32
        mov     w2, w2
        stp     x1, x2, [x9]
        ldp     x7, x8, [x0, #32]
        stp     x7, x8, [x9, #16]
        ldr     x6, [x0, #64]                   // its data, in the range of both
        add     x6, x6, x23
        stp     x5, x6, [x9, #32]
7:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
6:      LADR    x0, s_pletwo
        bl      die
8:      LADR    x0, s_plesh
        bl      die
9:      LADR    x0, s_pletr
        bl      die

        .globl g_plepath, g_pleoff, g_pleidle
        .zerofill __DATA,__bss,g_pleidle,8,3    // 1: --ple's file is there and this model reads no such table
        .zerofill __DATA,__bss,g_plepath,8,3
        .zerofill __DATA,__bss,g_fin,192,3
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
        .globl whole_types
whole_types:                                    // ggml types: the values and the bytes of a block (the frequent ones first: rowbytes)
        .word   12, 256, 144,  0, 1, 4,  14, 256, 210,  8, 32, 34,  13, 256, 176,  2, 32, 18
        .word   1, 1, 2,  3, 32, 20,  6, 32, 22,  7, 32, 24,  10, 256, 84,  11, 256, 110
        .word   20, 32, 18,  21, 256, 110,  23, 256, 136,  30, 1, 2,  39, 32, 17,  40, 64, 36
        .word   16, 256, 66,  17, 256, 74,  18, 256, 98,  19, 256, 50,  22, 256, 82,  29, 256, 56,  41, 128, 18,  42, 64, 18,  -1, 0, 0

        .section __TEXT,__cstring
k_arch:   .asciz "general.architecture"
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
s_fin1:   .asciz "GGUF tensor "
s_fin2:   .asciz " has a number that is not finite: the file is damaged"
s_arch:   .asciz "GGUF without general.architecture"
s_trunc:  .asciz "the GGUF file is cut short, or its header is damaged"
s_pleopen: .asciz "cannot open the --ple file"
s_plenone: .asciz "--ple does nothing here: this model has no table of n-gram rows, so that file isn't read\n"
s_plemap: .asciz "cannot map the --ple file beside the model file"
s_twice:  .asciz "the GGUF file has a key twice"
s_pletr:  .asciz "the --ple file is not a GGUF file we can read"
s_pletwo: .asciz "the model file has per_layer_token_embd.weight, and the --ple file, too: it belongs into one of them"
s_plesh:  .asciz "the --ple file's per_layer_token_embd.weight is not one table of rows"
k_table:  .asciz "per_layer_token_embd.weight"

        .globl g_m
        .zerofill __DATA,__bss,g_m,M_SIZE,4
        .zerofill __DATA,__bss,g_kv,(MAXKV * 32),4
.ifdef NVOPS
        .globl g_t                              // (gpu/arm64/prog_nv.inc)
.endif
        .globl g_room
        .zerofill __DATA,__bss,g_front,8,3
        .zerofill __DATA,__bss,g_room,8,3
        .zerofill __DATA,__bss,g_unsound,8,3    // the first tensor with a number that isn't finite; how many there are: none has
        .zerofill __DATA,__bss,g_t,(MAXT * 48),4
        .zerofill __DATA,__bss,g_keybuf,256,4
