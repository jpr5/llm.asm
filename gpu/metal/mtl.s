// ============================================================================
// gpu/metal/mtl.s -- the Metal API from assembly, through the Objective-C
// runtime (objc_msgSend with selectors registered at start). No Objective-C,
// Swift or C in the program: Metal's objects are driven by sending them
// messages, exactly what compiled Objective-C does.
//
// The kernels are a precompiled metallib linked into the program's __TEXT
// (kernels.metal -> tie.metallib, .incbin below), so the program is one file.
//
// One command encoder per command buffer, concurrent dispatch: the
// forward pass says where it needs ordering (mtl_barrier). Buffers are
// bound once per encoder: W (index 0) the model file, A (index 1) the arena.
// ============================================================================
        .include "metal.inc"

// selectors, in the order of sel_names
.equ S_newCommandQueue,         0
.equ S_newLibraryWithData,      1
.equ S_newFunctionWithName,     2
.equ S_newPipeline,             3
.equ S_newBufferNoCopy,         4
.equ S_newBufferWithLength,     5
.equ S_contents,                6
.equ S_commandBuffer,           7
.equ S_computeEncoder,          8
.equ S_setPipeline,             9
.equ S_setBuffer,               10
.equ S_setBytes,                11
.equ S_setTgMem,                12
.equ S_dispatch,                13
.equ S_barrier,                 14
.equ S_endEncoding,             15
.equ S_commit,                  16
.equ S_wait,                    17
.equ S_localizedDescription,    18
.equ S_UTF8String,              19
.equ S_status,                  20
.equ S_error,                   21
.equ S_maxBufferLength,         22
.equ S_name,                    23
.equ S_GPUStartTime,            24
.equ S_GPUEndTime,              25
.equ S_alloc,                   26
.equ S_init,                    27
.equ S_newResidencySet,         28
.equ S_addResidencySet,         29
.equ S_addAllocation,           30
.equ S_requestResidency,        31
.equ S_workingSet,              32
.equ NSEL,                      33

        .text
        .p2align 2

// ----------------------------------------------------------------------------
// mtl_init(): selectors, device, queue, library, every pipeline. Dies with
// Metal's own message on any failure.
// ----------------------------------------------------------------------------
        .globl mtl_init
mtl_init:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     xzr, [sp, #64]                  // NSError *
        LADR    x19, sel_names
        LADR    x20, g_sel
        mov     x21, #NSEL
1:      mov     x0, x19
        bl      _sel_registerName
        str     x0, [x20], #8
2:      ldrb    w1, [x19], #1
        cbnz    w1, 2b
        subs    x21, x21, #1
        b.ne    1b

        bl      _MTLCreateSystemDefaultDevice
        cbnz    x0, 3f
        LADR    x0, s_nodev
        bl      die
3:      mov     x19, x0
        adrp    x1, g_dev@PAGE
        str     x0, [x1, g_dev@PAGEOFF]
        SEL     x1, S_newCommandQueue
        bl      _objc_msgSend
        adrp    x1, g_queue@PAGE
        str     x0, [x1, g_queue@PAGEOFF]
        cbnz    x0, 30f
        LADR    x0, s_noqueue
        bl      die
30:

        // a residency set on the queue, for the model and the arena (mtl_resident).  A Mac in a
        // virtual machine may have none: then g_rset stays 0, and nothing is asked for beforehand
        LADR    x0, s_rsdesc
        bl      _objc_getClass
        SEL     x1, S_alloc
        bl      _objc_msgSend
        SEL     x1, S_init
        bl      _objc_msgSend
        mov     x22, x0
        mov     x2, x0
        mov     x0, x19
        SEL     x1, S_newResidencySet
        add     x3, sp, #64
        bl      _objc_msgSend
        str     xzr, [sp, #64]                  // (its error isn't one)
        cbz     x0, 31f
        adrp    x1, g_rset@PAGE
        str     x0, [x1, g_rset@PAGEOFF]
        mov     x2, x0
        LDRG    x0, g_queue
        SEL     x1, S_addResidencySet
        bl      _objc_msgSend
31:     mov     x0, x22
        bl      _objc_release

        // the library: dispatch_data over the embedded metallib (copied by
        // libdispatch, it is small), then newLibraryWithData:error:
        LADR    x0, metallib_start
        LADR    x1, metallib_end
        sub     x1, x1, x0
        mov     x2, #0
        mov     x3, #0
        bl      _dispatch_data_create
        mov     x2, x0
        mov     x0, x19
        SEL     x1, S_newLibraryWithData
        add     x3, sp, #64
        bl      _objc_msgSend
        cbnz    x0, 4f
        LADR    x0, s_nolib
        b       mtl_fail
4:      mov     x22, x0                         // library

        // pipelines
        LADR    x20, kernel_names
        LADR    x23, g_pso
        mov     x21, #0
5:      mov     x0, #0
        mov     x1, x20
        movz    w2, #0x0100
        movk    w2, #0x0800, lsl #16            // kCFStringEncodingUTF8
        bl      _CFStringCreateWithCString
        mov     x24, x0
        mov     x2, x0
        mov     x0, x22
        SEL     x1, S_newFunctionWithName
        bl      _objc_msgSend
        cbnz    x0, 6f
        LADR    x0, s_nofn
        bl      ob_str
        mov     x0, x20
        bl      die
6:      mov     x2, x0
        mov     x0, x19
        SEL     x1, S_newPipeline
        add     x3, sp, #64
        bl      _objc_msgSend
        cbnz    x0, 7f
        LADR    x0, s_nopso
        b       mtl_fail
7:      str     x0, [x23, x21, lsl #3]
        mov     x0, x24
        bl      _CFRelease
8:      ldrb    w1, [x20], #1
        cbnz    w1, 8b
        add     x21, x21, #1
        cmp     x21, #NKERNELS
        b.lo    5b

        LADR    x0, s_prof                      // TIE_PROF: every launch its own
        bl      _getenv                         // command buffer, timed (mtl_prof_report)
        cbz     x0, 9f
        ldrb    w1, [x0]
        cmp     w1, #'0'
        cset    x1, ne
        adrp    x2, g_prof@PAGE
        str     x1, [x2, g_prof@PAGEOFF]
9:
.ifdef GUARD                                    // a launch at a time (tests/guard.c)
        bl      _guard_single
        mov     x1, x0
        adrp    x2, g_prof@PAGE
        str     x1, [x2, g_prof@PAGEOFF]
.endif
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #80
        ret

// mtl_fail(x0 = what): what Metal says (the NSError at [x29+64]), then what,
// as the last line; exit as die does.
mtl_fail:
        mov     x19, x0
        ldr     x20, [x29, #64]
        cbz     x20, 1f
        LADR    x0, s_says
        bl      ob_str
        mov     x0, x20
        SEL     x1, S_localizedDescription
        bl      _objc_msgSend
        SEL     x1, S_UTF8String
        bl      _objc_msgSend
        bl      ob_str
        mov     w0, #10
        bl      ob_ch
1:      mov     x0, x19
        bl      die

// mtl_resident(x0 = MTLBuffer) -> x0: the buffer in the queue's residency set, and
// its memory asked for now.  Left to the first command buffer, the GPU is on, most of
// the time at its highest clock, while the system maps the model's file for it.
mtl_resident:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        LDRG    x20, g_rset
        cbz     x20, 1f
        mov     x2, x0
        mov     x0, x20
        SEL     x1, S_addAllocation
        bl      _objc_msgSend
        mov     x0, x20
        SEL     x1, S_commit
        bl      _objc_msgSend
        mov     x0, x20
        SEL     x1, S_requestResidency
        bl      _objc_msgSend
1:      mov     x0, x19
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// mtl_wrap(x0 = page-aligned pointer, x1 = length, page multiple) -> x0
// MTLBuffer over that memory, no copy (storage mode shared).
// ----------------------------------------------------------------------------
        .globl mtl_wrap
mtl_wrap:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x2, x0
        mov     x3, x1
        mov     x4, #0                          // MTLResourceStorageModeShared
        mov     x5, #0                          // no deallocator
        LDRG    x0, g_dev
        SEL     x1, S_newBufferNoCopy
        bl      _objc_msgSend
        cbnz    x0, 1f
        LADR    x0, s_nowrap
        bl      die
1:      bl      mtl_resident
        ldp     x29, x30, [sp], #16
        ret

// mtl_new(x0 = length) -> x0 MTLBuffer (shared, zeroed), x1 its CPU address
        .globl mtl_new
mtl_new:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x2, x0
        mov     x3, #0
        LDRG    x0, g_dev
        SEL     x1, S_newBufferWithLength
        bl      _objc_msgSend
        cbnz    x0, 1f
        LADR    x0, s_noarena
        bl      die
1:      bl      mtl_resident
        mov     x19, x0
        SEL     x1, S_contents
        bl      _objc_msgSend
        cbnz    x0, 2f
        LADR    x0, s_noarena
        bl      die
2:      mov     x1, x0
        mov     x0, x19
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// mtl_memory() -> x0 bytes that the GPU takes at once (iogpu.wired_limit_mb moves it), 0: nothing says; x1 the most that the arena
// can have: one buffer, and no more than the Mac's memory
        .globl mtl_memory
mtl_memory:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     xzr, xzr, [sp, #16]
        mov     x0, #8
        str     x0, [sp, #24]
        LADR    x0, s_memsize
        add     x1, sp, #16
        add     x2, sp, #24
        mov     x3, #0
        mov     x4, #0
        bl      _sysctlbyname
        LDRG    x0, g_dev
        SEL     x1, S_workingSet
        bl      _objc_msgSend
        str     x0, [sp, #24]
        bl      mtl_maxbuf
        ldp     x2, x3, [sp, #16]
        cmp     x2, #0                          // (no word about the memory: the buffer's limit alone)
        ccmp    x2, x0, #2, ne
        csel    x1, x2, x0, lo
        mov     x0, x3
        ldp     x29, x30, [sp], #32
        ret

// mtl_maxbuf() -> x0 device maxBufferLength
        .globl mtl_maxbuf
mtl_maxbuf:
        LDRG    x0, g_dev
        SEL     x1, S_maxBufferLength
        b       _objc_msgSend

// ----------------------------------------------------------------------------
// mtl_open(): the next command buffer and its concurrent compute encoder, both
// buffers bound.  A message to nil does nothing and says nothing: a pass whose
// launches went to one would count as done, with the answer of the pass before it
// in its place.  So without them the engine ends here
// ----------------------------------------------------------------------------
mtl_open:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x21, [sp, #16]
.ifdef GUARD                                    // (as nil: not asked for, or Metal itself would say that
        mov     w0, #1                          // the one it gave was dropped)
        bl      _guard_nil
        cbz     x0, 1f
.endif
        LDRG    x0, g_queue
        SEL     x1, S_commandBuffer
        bl      _objc_msgSend
1:
        adrp    x1, g_cb@PAGE
        str     x0, [x1, g_cb@PAGEOFF]
        cbz     x0, 9f
.ifdef GUARD
        mov     w0, #2
        bl      _guard_nil
        cbz     x0, 2f
        LDRG    x0, g_cb
.endif
        mov     x2, #1                          // MTLDispatchTypeConcurrent
        SEL     x1, S_computeEncoder
        bl      _objc_msgSend
2:      mov     x21, x0
        adrp    x1, g_enc@PAGE
        str     x0, [x1, g_enc@PAGEOFF]
        cbz     x0, 9f
        adrp    x1, g_lastpso@PAGE
        str     xzr, [x1, g_lastpso@PAGEOFF]
        SEL     x1, S_setBuffer
        LDRG    x2, g_wbuf
        mov     x3, #0
        mov     x4, #0
        bl      _objc_msgSend
        mov     x0, x21
        SEL     x1, S_setBuffer
        LDRG    x2, g_abuf
        mov     x3, #0
        mov     x4, #1
        bl      _objc_msgSend
        ldr     x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
9:      LADR    x0, s_noenc
        bl      die

// ----------------------------------------------------------------------------
// mtl_begin(x0 = W buffer, x1 = A buffer): autorelease pool, command buffer,
// concurrent compute encoder, both buffers bound.
// ----------------------------------------------------------------------------
        .globl mtl_begin
mtl_begin:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        adrp    x1, g_wbuf@PAGE
        str     x19, [x1, g_wbuf@PAGEOFF]
        adrp    x1, g_abuf@PAGE
        str     x20, [x1, g_abuf@PAGEOFF]
        bl      _objc_autoreleasePoolPush
        adrp    x1, g_pool@PAGE
        str     x0, [x1, g_pool@PAGEOFF]
        bl      mtl_open
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// mtl_commit() -> x0 the command buffer, retained (mtl_wait releases it)
        .globl mtl_commit
mtl_commit:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        LDRG    x0, g_enc
        SEL     x1, S_endEncoding
        bl      _objc_msgSend
        LDRG    x19, g_cb
        mov     x0, x19
        SEL     x1, S_commit
        bl      _objc_msgSend
        mov     x0, x19
        bl      _objc_retain
        LDRG    x0, g_pool
        bl      _objc_autoreleasePoolPop
        mov     x0, x19
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// mtl_wait(x0 = command buffer from mtl_commit): wait, check, release.
        .globl mtl_wait
mtl_wait:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        SEL     x1, S_wait
        bl      _objc_msgSend
        mov     x0, x19
        SEL     x1, S_status
        bl      _objc_msgSend
.ifdef GUARD
        mov     x9, x0
        mov     w0, #3
        str     x9, [sp, #-16]!
        bl      _guard_nil
        ldr     x9, [sp], #16
        cmp     x0, #0
        csel    x0, x9, x0, ne
.endif
        cmp     x0, #4                          // MTLCommandBufferStatusCompleted
        b.eq    1f
        LADR    x0, s_cbfail
        bl      ob_str
        mov     x0, x19
        SEL     x1, S_error
        bl      _objc_msgSend
        cbz     x0, 2f
        SEL     x1, S_localizedDescription
        bl      _objc_msgSend
        SEL     x1, S_UTF8String
        bl      _objc_msgSend
        bl      ob_str
2:      LADR    x0, s_empty
        bl      die
1:      mov     x0, x19                         // GPU time into g_gpu_ns
        SEL     x1, S_GPUStartTime
        bl      _objc_msgSend
        str     d0, [sp, #24]
        mov     x0, x19
        SEL     x1, S_GPUEndTime
        bl      _objc_msgSend
        ldr     d1, [sp, #24]
        fsub    d0, d0, d1
        movz    x0, #0xca00                     // 1e9
        movk    x0, #0x3b9a, lsl #16
        ucvtf   d1, x0
        fmul    d0, d0, d1
        fcvtzu  x0, d0
        LDRG    x1, g_gpu_ns
        add     x1, x1, x0
        adrp    x2, g_gpu_ns@PAGE
        str     x1, [x2, g_gpu_ns@PAGEOFF]
        mov     x0, x19
        bl      _objc_release
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// mtl_gputime(x0 = command buffer) -> d0 seconds of GPU time (end - start)
        .globl mtl_gputime
mtl_gputime:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        SEL     x1, S_GPUStartTime
        bl      _objc_msgSend
        fmov    x20, d0
        mov     x0, x19
        SEL     x1, S_GPUEndTime
        bl      _objc_msgSend
        fmov    d1, x20
        fsub    d0, d0, d1
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// mtl_dispatch(w0 = kernel, x1 = argument block, x2 = its bytes, w3 = groups
// x, w4 = groups y, w5 = threads per group, w6 = threadgroup memory bytes)
// ----------------------------------------------------------------------------
        .globl mtl_dispatch
mtl_dispatch:
        stp     x29, x30, [sp, #-128]!
        mov     x29, sp
        LDRG    x9, g_ndisp
        add     x9, x9, #1
        adrp    x10, g_ndisp@PAGE
        str     x9, [x10, g_ndisp@PAGEOFF]
        str     x25, [sp, #112]
        mov     w25, w0
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     w19, w3
        mov     w20, w4
        mov     w21, w5
        mov     w22, w6
        mov     x23, x1
        mov     x24, x2
.ifdef GUARD
        bl      _guard_skip
        cbnz    w0, 3f
        mov     w0, w25
.endif
        LDRG    x9, g_enc
        LADR    x10, g_pso
        ldr     x2, [x10, w0, uxtw #3]
        LDRG    x11, g_lastpso
        cmp     x2, x11
        b.eq    1f
        adrp    x11, g_lastpso@PAGE
        str     x2, [x11, g_lastpso@PAGEOFF]
        mov     x0, x9
        SEL     x1, S_setPipeline
        bl      _objc_msgSend
1:      LDRG    x0, g_enc
        SEL     x1, S_setBytes
        mov     x2, x23
        mov     x3, x24
        mov     x4, #2
        bl      _objc_msgSend
        cbz     w22, 2f
        LDRG    x0, g_enc
        SEL     x1, S_setTgMem
        mov     w2, w22
        mov     x3, #0
        bl      _objc_msgSend
2:      mov     w9, w19                         // MTLSize grid {x, y, 1}
        mov     w10, w20
        mov     x11, #1
        stp     x9, x10, [sp, #64]
        str     x11, [sp, #80]
        mov     w9, w21                         // MTLSize threads {n, 1, 1}
        stp     x9, x11, [sp, #88]
        str     x11, [sp, #104]
        LDRG    x0, g_enc
        SEL     x1, S_dispatch
        add     x2, sp, #64
        add     x3, sp, #88
        bl      _objc_msgSend
        LDRG    x9, g_prof
        cbz     x9, 3f
        mov     w0, w25
        mov     w1, w19
.ifdef GUARD
        bl      prof_split
        mov     w0, w25
        mov     x1, x23
        mov     x2, x24
        mov     w3, w19
        mov     w4, w20
        mov     w5, w21
        mov     w6, w22
        bl      _guard_after
        b       3f
.endif
        bl      prof_split
3:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #112]
        ldp     x29, x30, [sp], #128
        ret

// ----------------------------------------------------------------------------
// TIE_PROF: prof_split(w0 = kernel, w1 = groups x) ends the launch's command
// buffer, runs it alone, adds its GPU time to the (kernel, groups x) entry,
// and opens the next command buffer and encoder (buffers bound again). Each
// launch so runs by itself, ramp and drain included; the token's own time
// is the bench's. mtl_prof_report prints the table and clears it.
// ----------------------------------------------------------------------------
.equ PROF_MAX, 128
prof_split:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     w19, w0
        mov     w20, w1
        LDRG    x0, g_enc
        SEL     x1, S_endEncoding
        bl      _objc_msgSend
        LDRG    x21, g_cb
        mov     x0, x21
        SEL     x1, S_commit
        bl      _objc_msgSend
        mov     x0, x21                         // (a failed launch ends the run, with Metal's words)
        bl      _objc_retain
        bl      mtl_wait
        mov     x0, x21
        bl      mtl_gputime
        movz    x0, #0xca00                     // 1e9
        movk    x0, #0x3b9a, lsl #16
        ucvtf   d1, x0
        fmul    d0, d0, d1
        fcvtzu  x21, d0
        LADR    x0, g_ptab
        LDRG    x1, g_pn
        mov     x2, #0
1:      cmp     x2, x1
        b.hs    2f
        add     x3, x0, x2, lsl #5
        ldp     w4, w5, [x3]
        cmp     w4, w19
        ccmp    w5, w20, #0, eq
        b.eq    3f
        add     x2, x2, #1
        b       1b
2:      cmp     x1, #PROF_MAX
        b.hs    4f
        add     x3, x0, x1, lsl #5
        stp     w19, w20, [x3]
        stp     xzr, xzr, [x3, #8]
        add     x1, x1, #1
        adrp    x4, g_pn@PAGE
        str     x1, [x4, g_pn@PAGEOFF]
3:      ldp     x4, x5, [x3, #8]
        add     x4, x4, #1
        add     x5, x5, x21
        stp     x4, x5, [x3, #8]
4:      bl      mtl_open
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// mtl_prof_report(): "kernel gx G n N us T per P" lines to stderr (TIE_PROF)
        .globl mtl_prof_report
mtl_prof_report:
        LDRG    x0, g_prof
        cbnz    x0, 1f
        ret
1:      stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, #0
2:      LDRG    x0, g_pn
        cmp     x19, x0
        b.hs    9f
        LADR    x20, g_ptab
        add     x20, x20, x19, lsl #5
        ldr     w21, [x20]                      // kernel: its name
        LADR    x22, kernel_names
3:      cbz     w21, 5f
4:      ldrb    w0, [x22], #1
        cbnz    w0, 4b
        sub     w21, w21, #1
        b       3b
5:      LADR    x0, s_pk
        bl      ob_str
        mov     x0, x22
        bl      ob_str
        LADR    x0, s_pgx
        bl      ob_str
        ldr     w0, [x20, #4]
        bl      ob_u64
        LADR    x0, s_pn
        bl      ob_str
        ldr     x0, [x20, #8]
        bl      ob_u64
        LADR    x0, s_pus
        bl      ob_str
        ldr     x0, [x20, #16]
        ucvtf   d0, x0
        mov     x0, #1000
        ucvtf   d1, x0
        fdiv    d0, d0, d1
        bl      ob_f2
        LADR    x0, s_pper
        bl      ob_str
        ldr     x0, [x20, #16]
        ucvtf   d0, x0
        ldr     x0, [x20, #8]
        mov     x1, #1000
        mul     x0, x0, x1
        ucvtf   d1, x0
        fdiv    d0, d0, d1
        bl      ob_f2
        mov     w0, #10
        bl      ob_ch
        mov     w0, #2
        bl      ob_flush
        add     x19, x19, #1
        b       2b
9:      adrp    x0, g_pn@PAGE
        str     xzr, [x0, g_pn@PAGEOFF]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// mtl_barrier(): every later dispatch of this encoder sees the earlier ones'
// buffer writes.
        .globl mtl_barrier
mtl_barrier:
        LDRG    x0, g_prof
        cbz     x0, 1f
        ret
1:      LDRG    x0, g_nbar
        add     x0, x0, #1
        adrp    x1, g_nbar@PAGE
        str     x0, [x1, g_nbar@PAGEOFF]
        LDRG    x0, g_enc
        SEL     x1, S_barrier
        mov     x2, #1                          // MTLBarrierScopeBuffers
        b       _objc_msgSend

// ----------------------------------------------------------------------------
        // name lists are read in order: not __cstring, whose strings the
        // linker may merge and reorder
        .section __TEXT,__const
sel_names:
        .asciz  "newCommandQueue"
        .asciz  "newLibraryWithData:error:"
        .asciz  "newFunctionWithName:"
        .asciz  "newComputePipelineStateWithFunction:error:"
        .asciz  "newBufferWithBytesNoCopy:length:options:deallocator:"
        .asciz  "newBufferWithLength:options:"
        .asciz  "contents"
        .asciz  "commandBufferWithUnretainedReferences"
        .asciz  "computeCommandEncoderWithDispatchType:"
        .asciz  "setComputePipelineState:"
        .asciz  "setBuffer:offset:atIndex:"
        .asciz  "setBytes:length:atIndex:"
        .asciz  "setThreadgroupMemoryLength:atIndex:"
        .asciz  "dispatchThreadgroups:threadsPerThreadgroup:"
        .asciz  "memoryBarrierWithScope:"
        .asciz  "endEncoding"
        .asciz  "commit"
        .asciz  "waitUntilCompleted"
        .asciz  "localizedDescription"
        .asciz  "UTF8String"
        .asciz  "status"
        .asciz  "error"
        .asciz  "maxBufferLength"
        .asciz  "name"
        .asciz  "GPUStartTime"
        .asciz  "GPUEndTime"
        .asciz  "alloc"
        .asciz  "init"
        .asciz  "newResidencySetWithDescriptor:error:"
        .asciz  "addResidencySet:"
        .asciz  "addAllocation:"
        .asciz  "requestResidency"
        .asciz  "recommendedMaxWorkingSetSize"

kernel_names:
        .asciz  "k_embed"
        .asciz  "k_norm"
        .asciz  "k_mv_q4k"
        .asciz  "k_mv_q5k"
        .asciz  "k_mv_q6k"
        .asciz  "k_mv_q80"
        .asciz  "k_mv_rest"
        .asciz  "k_mv_bf16"
        .asciz  "k_mv_q4k_h"
        .asciz  "k_mv_q5k_h"
        .asciz  "k_mv_q6k_h"
        .asciz  "k_mv_q80_h"
        .asciz  "k_mv_rest_h"
        .asciz  "k_mm_q4k"
        .asciz  "k_mm_q6k"
        .asciz  "k_mm_q80"
        .asciz  "k_swiglu"
        .asciz  "k_argmax"
        .asciz  "k_mmf_q4k"
        .asciz  "k_mmf_q6k"
        .asciz  "k_mmf_q80"
        .asciz  "k_lastrow"
        .asciz  "k_argmax1"
        .asciz  "kx_embed"
        .asciz  "kx_norm_q"
        .asciz  "kx_rope"
        .asciz  "kx_attn"
        .asciz  "kx_swiglu"
        .asciz  "kx_mv_q4k"
        .asciz  "kx_mv_q6k"
        .asciz  "kx_mv_q80"
        .asciz  "kx_mm_q4k"
        .asciz  "kx_mm_q6k"
        .asciz  "kx_mm_q80"
        .asciz  "kx_g_q4k"
        .asciz  "kx_g_q6k"
        .asciz  "kx_t_q4k"
        .asciz  "kx_t_q6k"
        .asciz  "kx_t_q80"
        .asciz  "kx_attn2"
        .asciz  "kx_attn1"
        .asciz  "k_mm_q5k"
        .asciz  "k_mmf_q5k"
        .asciz  "x35_conv"
        .asciz  "x35_l2"
        .asciz  "x35_delta"
        .asciz  "x35_gnorm"
        .asciz  "x35_rope_h"
        .asciz  "x35_rope_f"
        .asciz  "x35_attn_h"
        .asciz  "x35_attn_f"
        .asciz  "k_moe_route"
        .asciz  "k_moe_gu"
        .asciz  "k_moe_down"
        .asciz  "k_gate_add"
        .asciz  "k_moe_map"
        .asciz  "k_moe_mgu_q4k"
        .asciz  "k_moe_mgu_q5k"
        .asciz  "k_moe_mgu_q6k"
        .asciz  "k_moe_mgu_q80"
        .asciz  "k_moe_mdown_q4k"
        .asciz  "k_moe_mdown_q5k"
        .asciz  "k_moe_mdown_q6k"
        .asciz  "k_moe_mdown_q80"
        .asciz  "k_moe_comb"
        .asciz  "k_hc_pre"
        .asciz  "k_hc_act"
        .asciz  "k_hc_mix"
        .asciz  "k_hc_add"
        .asciz  "k_ple_rows"
        .asciz  "k_ple_tok"
        .asciz  "k_ple_gate"
        .asciz  "k_ple_conv"
        .asciz  "k_mm_bf16"
        .asciz  "k_mmf_bf16"
        .asciz  "k_qsa_prep"
        .asciz  "k_qsa_score"
        .asciz  "k_qsa_sel"
        .asciz  "x35_dngate"
        .asciz  "x35_ab"
        .asciz  "xm_route"
        .asciz  "xm_gu"
        .asciz  "xm_h"
        .asciz  "xm_down"
        .asciz  "xm_comb"
        .asciz  "xg_add"
        .asciz  "kx_quant"
        .asciz  "xh_pre"
        .asciz  "xh_act"
        .asciz  "xh_mix"
        .asciz  "xh_add"
        .asciz  "xp_rows"
        .asciz  "xp_gate"
        .asciz  "xp_conv"
        .asciz  "xq_prep"
        .asciz  "xq_score"
        .asciz  "k_moe_mgu_mx"
        .asciz  "ko_rope"
        .asciz  "ko_fa"
        .asciz  "ko_attn"
        .asciz  "k_moe_mdown_mx"
        .asciz  "ko_attn_red"
        .asciz  "xo_rope"
        .asciz  "xo_attn"
        .asciz  "xo_bias"
        .asciz  "ke_gu_mx"
        .asciz  "ke_down_mx"
        .asciz  "k_moe_gath"
        .asciz  "k_moe_route_t"
        .asciz  "ko_bias"
        .asciz  "k_moe_route_l"
        .asciz  "k_moe_route_k"
        .asciz  "kf_rope32"
        .asciz  "kf_rope64"
        .asciz  "kf_rope128"
        .asciz  "kf_rope256"
        .asciz  "kf_rope512"
        .asciz  "kf_fa32"
        .asciz  "kf_fa64"
        .asciz  "kf_fa128"
        .asciz  "kf_fa256"
        .asciz  "kf_fa512"
        .asciz  "kf_attn32"
        .asciz  "kf_attn64"
        .asciz  "kf_attn128"
        .asciz  "kf_attn256"
        .asciz  "kf_attn512"
        .asciz  "kf_red32"
        .asciz  "kf_red64"
        .asciz  "kf_red128"
        .asciz  "kf_red256"
        .asciz  "kf_red512"
        .asciz  "xf_rope32"
        .asciz  "xf_rope64"
        .asciz  "xf_rope128"
        .asciz  "xf_rope256"
        .asciz  "xf_rope512"
        .asciz  "xf_attn32"
        .asciz  "xf_attn64"
        .asciz  "xf_attn128"
        .asciz  "xf_attn256"
        .asciz  "xf_attn512"
        .asciz  "kd_conv"
        .asciz  "kd_conv_st"
        .asciz  "kd_delta"
        .asciz  "k_mf32"
        .asciz  "ke_gu_q4k"
        .asciz  "ke_gu_q5k"
        .asciz  "ke_gu_q6k"
        .asciz  "ke_gu_q80"
        .asciz  "ke_down_q4k"
        .asciz  "ke_down_q5k"
        .asciz  "ke_down_q6k"
        .asciz  "ke_down_q80"
        .asciz  "ke_topk"
        .asciz  "ke_map"
        .asciz  "kr_scale"
        .asciz  "kr_softcap"
        .asciz  "kr_norm_add"
        .asciz  "kr_norm_mul"
        .asciz  "kr_geglu"
        .asciz  "xr_scale"
        .asciz  "xr_softcap"
        .asciz  "xr_norm_add"
        .asciz  "xr_norm_mul"
        .asciz  "xr_geglu"
        .asciz  "k_mm_rest"
        .asciz  "k_mmf_rest"
        .asciz  "k_moe_mgu_rest"
        .asciz  "ke_gu_rest"
        .asciz  "ke_down_rest"
        .asciz  "kr_ple_in"
        .asciz  "k_moe_mdown_rest"
        .asciz  "kr_ple_gate"
        .asciz  "xr_ple_in"
        .asciz  "xr_ple_gate"
        .asciz  "k_mmf_f32"
        .asciz  "k_mm_f32"
        .asciz  "kd_conv1"
        .asciz  "kd_delta1"
        .asciz  "kd_gnorm"
        .asciz  "kr_norm_mix"
        .asciz  "kr_swiglu1"
        .asciz  "kr_geglu1"
        .asciz  "ke_down_q50"
        .asciz  "ke_down_q51"
        .asciz  "k_glu_q4k"
        .asciz  "k_glu_q5k"
        .asciz  "k_glu_q6k"
        .asciz  "k_glu_q80"
        .asciz  "k_glu_rest"
.if STEERING
        .asciz  "x_steer"
.else
        .asciz  "k_glu_rest"                    // (its place, which nothing asks for)
.endif
        .asciz  "kf_attn32x2"
        .asciz  "kf_attn64x2"
        .asciz  "kf_attn128x2"
        .asciz  "kf_attn256x2"
        .asciz  "kf_attn512x2"
        .asciz  "kf_attn32x4"
        .asciz  "kf_attn64x4"
        .asciz  "kf_attn128x4"
        .asciz  "kf_attn256x4"
        .asciz  "kf_attn32x5"
        .asciz  "kf_attn64x5"
        .asciz  "kf_attn128x5"
        .asciz  "k_finite"
        .asciz  "k_mv_q4k_n2"
        .asciz  "k_mv_q5k_n2"
        .asciz  "k_mv_q6k_n2"
        .asciz  "k_mv_q80_n2"
        .asciz  "k_mv_rest_n2"
        .asciz  "k_mv_bf16_n2"
        .asciz  "k_mv_q4k_h_n2"
        .asciz  "k_mv_q5k_h_n2"
        .asciz  "k_mv_q6k_h_n2"
        .asciz  "k_mv_q80_h_n2"
        .asciz  "k_mv_rest_h_n2"
        .asciz  "k_mv_q4k_n4"
        .asciz  "k_mv_q5k_n4"
        .asciz  "k_mv_q6k_n4"
        .asciz  "k_mv_q80_n4"
        .asciz  "k_mv_rest_n4"
        .asciz  "k_mv_bf16_n4"
        .asciz  "k_mv_q4k_h_n4"
        .asciz  "k_mv_q5k_h_n4"
        .asciz  "k_mv_q6k_h_n4"
        .asciz  "k_mv_q80_h_n4"
        .asciz  "k_mv_rest_h_n4"
        .asciz  "k_glu_q4k_n2"
        .asciz  "k_glu_q5k_n2"
        .asciz  "k_glu_q6k_n2"
        .asciz  "k_glu_q80_n2"
        .asciz  "k_glu_rest_n2"
        .asciz  "k_glu_q4k_n4"
        .asciz  "k_glu_q5k_n4"
        .asciz  "k_glu_q6k_n4"
        .asciz  "k_glu_q80_n4"
        .asciz  "k_glu_rest_n4"
        .asciz  "k_hc_cat"
        .asciz  "ks_conv"
        .asciz  "ks_conv_st"
        .asciz  "ks_scan"
        .asciz  "ks_norm"
        .asciz  "xs_conv"
        .asciz  "xs_dt"
        .asciz  "xs_scan"
        .asciz  "xs_norm"
        .asciz  "kr_relu2"
        .asciz  "xr_relu2"
        .asciz  "xr_addto"
        .asciz  "ks_scan1"
        .asciz  "ks_scanb"
        .asciz  "k_mv_q50"
        .asciz  "k_mv_q50_h"

        .section __TEXT,__cstring
s_nodev:   .asciz "no Metal device"
s_nolib:   .asciz "this macOS cannot load the kernels: macOS 26 or newer is needed (docs/METAL.md, \"Which Macs\")"
s_nofn:    .asciz "kernel missing from the metallib: "
s_nopso:   .asciz "this Mac's GPU cannot run the kernels (docs/METAL.md, \"Which Macs\")"
s_says:    .asciz "tie-metal: Metal says: "
s_nowrap:  .asciz "could not wrap the model file in a Metal buffer"
s_memsize: .asciz "hw.memsize"
s_noarena: .asciz "could not allocate the arena"
s_rsdesc: .asciz "MTLResidencySetDescriptor"
s_cbfail:  .asciz "command buffer failed: "
s_noqueue: .asciz "Metal gives no command queue"
s_noenc:   .asciz "Metal gives no command buffer or encoder: the GPU can't be used any more"
s_empty:   .asciz ""
s_prof:    .asciz "TIE_PROF"
s_pk:      .asciz "prof "
s_pgx:     .asciz " gx "
s_pn:      .asciz " n "
s_pus:     .asciz " us "
s_pper:    .asciz " per "

        .section __TEXT,__const
        .p2align 4
metallib_start:
        .incbin "tie.metallib"                  // from the build directory (-I)
metallib_end:

        .zerofill __DATA,__bss,g_sel,(NSEL*8),3
        .zerofill __DATA,__bss,g_pso,(NKERNELS*8),3
        .zerofill __DATA,__bss,g_dev,8,3
        .zerofill __DATA,__bss,g_queue,8,3
        .zerofill __DATA,__bss,g_rset,8,3
        .zerofill __DATA,__bss,g_cb,8,3
        .zerofill __DATA,__bss,g_enc,8,3
        .zerofill __DATA,__bss,g_pool,8,3
        .zerofill __DATA,__bss,g_lastpso,8,3
        .zerofill __DATA,__bss,g_wbuf,8,3
        .zerofill __DATA,__bss,g_abuf,8,3
        .zerofill __DATA,__bss,g_prof,8,3
        .zerofill __DATA,__bss,g_pn,8,3
        .zerofill __DATA,__bss,g_ptab,(PROF_MAX*32),3
        .globl g_gpu_ns, g_nbar, g_ndisp
        .zerofill __DATA,__bss,g_gpu_ns,8,3
        .zerofill __DATA,__bss,g_nbar,8,3
        .zerofill __DATA,__bss,g_ndisp,8,3
