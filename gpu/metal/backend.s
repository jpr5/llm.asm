// ============================================================================
// gpu/metal/backend.s -- the Metal backend table of the GPU op layer
// (OPLAYER-INTERFACE.md, "The backend interface"), over mtl.s.
//
// Memory: device addresses are byte offsets in one arena (an MTLBuffer of
// shared storage: CPU and GPU see the same pages). alloc bumps an offset
// while the model loads; bk_realize then makes the arena, once, and wraps
// the mapped model file as the weights buffer (weights keep the GGUF layout,
// addressed by their offset in the file). upload/download/map work on the
// arena's CPU address.
//
// Graphs: one command buffer with one concurrent compute encoder; launch
// runs a pack row's descriptors, with a barrier before the first unless the
// runtime found the launch independent of everything since the last one.
// graph_end submits; graph_run waits (so a caller may queue graphs before
// waiting on the first).
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

        .section __DATA,__const
        .p2align 3
        .globl metal_backend
metal_backend:
        .quad   bk_alloc, bk_upload, bk_download, bk_map
        .quad   pack_rows, pack_rows_end, 0, 0
        .quad   bk_gbegin, bk_launch, bk_gend, bk_grun

        .text
        .p2align 2

// bk_alloc(x0 = bytes, w1 = kind) -> x0 arena offset (256-byte aligned)
bk_alloc:
.ifdef GUARD                                    // (tests/guard.c: a strip on both sides, the arena's list)
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      _guard_alloc
        str     x0, [sp, #-16]!
        bl      _guard_top
        adrp    x4, g_asize@PAGE
        str     x0, [x4, g_asize@PAGEOFF]
        ldr     x0, [sp], #16
        ldp     x29, x30, [sp], #16
        ret
.endif
        LDRG    x2, g_asize
        add     x2, x2, #255
        and     x2, x2, #~255
        add     x3, x2, x0
        adrp    x4, g_asize@PAGE
        str     x3, [x4, g_asize@PAGEOFF]
        mov     x0, x2
        ret

// bk_realize(x0 = model mapping, x1 = its length): the arena and the
// weights buffer. Before it, alloc only plans; after it, map works.
        .globl bk_realize
bk_realize:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        bl      mtl_maxbuf
        cmp     x20, x0
        b.ls    1f
        LADR    x0, s_big
        bl      die
1:      LDRG    x0, g_asize
        mov     x1, #0x3FFF
        add     x0, x0, x1
        and     x0, x0, #~0x3FFF
        adrp    x1, g_asize@PAGE
        str     x0, [x1, g_asize@PAGEOFF]
        bl      mtl_memory                      // more than there is: said with both figures
        LDRG    x0, g_asize
        cmp     x0, x1
        b.ls    2f
        mov     x19, x1
        LADR    x0, s_needs
        bl      ob_str
        LDRG    x0, g_asize
        lsr     x0, x0, #20
        bl      ob_u64
        LADR    x0, s_there
        bl      ob_str
        lsr     x0, x19, #20
        bl      ob_u64
        LADR    x0, s_mib
        bl      ob_str
        mov     w0, #2
        bl      ob_flush
        LADR    x0, s_fewer
        bl      die
2:      LDRG    x0, g_asize
        bl      mtl_new
        adrp    x2, g_abuf@PAGE
        str     x0, [x2, g_abuf@PAGEOFF]
        adrp    x2, g_acpu@PAGE
        str     x1, [x2, g_acpu@PAGEOFF]
.ifdef GUARD
        mov     x0, x1
        LDRG    x1, g_asize
        bl      _guard_real
.endif
        mov     x0, x19
        mov     x1, x20
        bl      mtl_wrap
        adrp    x2, g_wbuf@PAGE
        str     x0, [x2, g_wbuf@PAGEOFF]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// bk_arena_size() -> x0 bytes
        .globl bk_arena_size
bk_arena_size:
        LDRG    x0, g_asize
        ret

// bk_map(x0 = arena offset) -> x0 CPU pointer
bk_map:
        LDRG    x1, g_acpu
        add     x0, x0, x1
        ret

// bk_upload(x0 = dst offset, x1 = src, x2 = bytes); bk_download(x0 = dst,
// x1 = src offset, x2 = bytes)
bk_upload:
        LDRG    x3, g_acpu
        add     x0, x0, x3
        b       _memcpy
bk_download:
        LDRG    x3, g_acpu
        add     x1, x1, x3
        b       _memcpy

// bk_look, not 0: a graph is described, not run (prog.s look)
// bk_gbegin(w0 = kind)
bk_gbegin:
        LDRG    x9, bk_look
        cbnz    x9, 1f
        LDRG    x0, g_wbuf
        LDRG    x1, g_abuf
        b       mtl_begin
1:      ret

bk_gend:
        LDRG    x9, bk_look
        cbnz    x9, 1f
        stp     x29, x30, [sp, #-16]!
        bl      bk_go
        ldp     x29, x30, [sp], #16
        b       mtl_commit
1:      mov     x0, #0
        ret

// bk_grun(x0 = graph) -> w0 1
bk_grun:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDRG    x9, bk_look
        cbnz    x9, 1f
        bl      mtl_wait
1:      mov     w0, #1
        ldp     x29, x30, [sp], #16
        ret

// bk_go(): the launch that was held back (fuse.s) goes
        .globl bk_go, bk_put
bk_go:
        LDRG    x0, g_held
        cbz     x0, 9f
        adrp    x1, g_held@PAGE
        str     xzr, [x1, g_held@PAGEOFF]
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        tbz     x0, #1, 1f
        bl      bk_bar
1:      LADR    x0, g_held_ld
        bl      bk_put
        ldp     x29, x30, [sp], #16
9:      ret
// bk_bar(): what comes next waits for what ran.  bk_put(x0 = a launch)
bk_bar:
        LDRG    x9, ll_on
        cbnz    x9, 1f
        b       mtl_barrier
1:      mov     x9, #1
        adrp    x10, ll_bar@PAGE
        str     x9, [x10, ll_bar@PAGEOFF]
        ret
bk_put:
        LDRG    x9, ll_on
        cbz     x9, 1f
        b       ll_put
1:
        ldp     w2, w3, [x0, #LD_BYTES]         // (after the kernel: bytes, groups x, y, threads, threadgroup memory)
        ldp     w4, w5, [x0, #LD_GY]
        ldr     w6, [x0, #LD_TGM]
        add     x1, x0, #LD_ARGS
        ldr     w0, [x0, #LD_KERNEL]
        b       mtl_dispatch

// bk_launch(x0 = pack row, x1 = OPA, x2 = run context) -> w0 its launches; the last one may be held back until the next call
bk_launch:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x2
        ldr     x9, [x0, #PE_ARGS]
        mov     x10, x0
        mov     x0, x1
        mov     x1, x19
        mov     x2, x10
        LADR    x3, g_ld
        blr     x9
        mov     x20, x0                         // launches
        mov     x21, #0
        LADR    x22, g_ld
        LDRG    x9, bk_look
        cbnz    x9, 3f
        bl      bk_go
1:      cmp     x21, x20
        b.hs    3f
        add     x9, x21, #1                     // the last of one written token's in fast mode: held, if a call can go into it
        cmp     x9, x20
        b.ne    4f
        ldr     w9, [x19, #OC_ROWS]
        LDRG    x10, ops_mode
        cmp     w9, #1
        ccmp    x10, #PM_FAST, #0, eq
        b.ne    4f
        ldr     w0, [x22, #LD_KERNEL]
        add     x1, x22, #LD_ARGS
        bl      fuse_can
        cbz     w0, 4f
        LADR    x9, g_held_ld
        mov     x10, #0
5:      ldr     x11, [x22, x10]
        str     x11, [x9, x10]
        add     x10, x10, #8
        cmp     x10, #LD_SIZE
        b.lo    5b
        ldr     w0, [x19, #OC_NOBAR]            // 1, and 2 where it waits for those before it
        cmp     x21, #0
        ccmp    w0, #0, #4, eq
        mov     x0, #1
        mov     x1, #3
        csel    x0, x0, x1, ne
        cbz     x21, 6f
        mov     x0, #3
6:      adrp    x1, g_held@PAGE
        str     x0, [x1, g_held@PAGEOFF]
        b       3f
4:      cbnz    x21, 2f                         // a second launch waits for the first
        ldr     w0, [x19, #OC_NOBAR]
        cbnz    w0, 21f
2:      bl      bk_bar
21:     mov     x0, x22
        bl      bk_put
        add     x22, x22, #LD_SIZE
        add     x21, x21, #1
        b       1b
3:      mov     w0, w20
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

        .section __TEXT,__cstring
s_needs:  .asciz "tie-metal: the context and a chunk of the prompt take "
s_there:  .asciz " MiB beside the model, the most that this Mac gives is "
s_mib:    .asciz " MiB\n"
s_fewer:  .asciz "not enough memory for this context: a shorter one, -c N"
s_big:    .asciz "the model file is larger than one Metal buffer may be"

        .globl  bk_look
        .zerofill __DATA,__bss,bk_look,8,3
        .zerofill __DATA,__bss,g_asize,8,3
        .zerofill __DATA,__bss,g_abuf,8,3
        .zerofill __DATA,__bss,g_acpu,8,3
        .zerofill __DATA,__bss,g_wbuf,8,3
        .zerofill __DATA,__bss,g_ld,(8 * LD_SIZE),4
        .globl  g_held, g_held_ld
        .zerofill __DATA,__bss,g_held,8,3       // not 0: g_held_ld waits for the next call (bit 1: behind a barrier)
        .zerofill __DATA,__bss,g_held_ld,LD_SIZE,4
