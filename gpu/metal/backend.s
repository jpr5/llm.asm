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
        bl      mtl_new
        adrp    x2, g_abuf@PAGE
        str     x0, [x2, g_abuf@PAGEOFF]
        adrp    x2, g_acpu@PAGE
        str     x1, [x2, g_acpu@PAGEOFF]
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

// bk_gbegin(w0 = kind)
bk_gbegin:
        LDRG    x0, g_wbuf
        LDRG    x1, g_abuf
        b       mtl_begin

bk_gend:
        b       mtl_commit

// bk_grun(x0 = graph) -> w0 1
bk_grun:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      mtl_wait
        mov     w0, #1
        ldp     x29, x30, [sp], #16
        ret

// bk_launch(x0 = pack row, x1 = OPA, x2 = run context) -> w0 0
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
1:      cmp     x21, x20
        b.hs    3f
        cbnz    x21, 2f                         // a second launch waits for the first
        ldr     w0, [x19, #OC_NOBAR]
        cbnz    w0, 21f
2:      bl      mtl_barrier
21:     ldr     w0, [x22, #LD_KERNEL]
        add     x1, x22, #LD_ARGS
        ldr     w2, [x22, #LD_BYTES]
        ldr     w3, [x22, #LD_GX]
        ldr     w4, [x22, #LD_GY]
        ldr     w5, [x22, #LD_TPT]
        ldr     w6, [x22, #LD_TGM]
        bl      mtl_dispatch
        add     x22, x22, #LD_SIZE
        add     x21, x21, #1
        b       1b
3:      mov     w0, #0
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

        .section __TEXT,__cstring
s_big:    .asciz "the model file is larger than one Metal buffer may be"

        .zerofill __DATA,__bss,g_asize,8,3
        .zerofill __DATA,__bss,g_abuf,8,3
        .zerofill __DATA,__bss,g_acpu,8,3
        .zerofill __DATA,__bss,g_wbuf,8,3
        .zerofill __DATA,__bss,g_ld,(2 * LD_SIZE),4
