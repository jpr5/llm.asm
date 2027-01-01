// ============================================================================
// nvrm.s -- a client of NVIDIA's kernel driver for the DGX Spark (GB10), in
// ARM64: no libcuda, no libc.  A port of upstream's nvrm.asm (00-engine/
// kernels/sm86/dense, x86-64) for a GPU that has no memory of its own:
//
//   - every buffer is system memory, cached by the CPU and coherent with the
//     GPU, at one address for both
//   - the clocks stay as they are, and there is no copy channel: nothing has
//     to be moved
//   - every wait ends, and a failure says at which step and with which status
//
// Where memory is, is this file's business alone: g_membar and the functions
// mem_* are what a card with its own memory would need others of (buffers there,
// a staging buffer and the copy engine).
//
// Nothing outlives the process: the driver frees all of it when the files
// close.  Every function keeps x19-x28; the others are free to change.
//
//   gpu_open()                                -> w0 = 0, or g_err's value
//   mem_new(x0 = bytes)                       -> x0 = address or 0, w1 = handle
//   mem_at(x0 = bytes, x1 = address on 2 MiB) -> the same, at that address
//                                             (a large one is several of the driver's, at addresses without a gap:
//                                             the handle is the first one's)
//   mem_both(x0 = bytes)                      mem_new for what the CPU reads or writes while the GPU works, too
//   g_mem_how                                 how mem_new asks from then on: HOW_* bits (spark.inc)
//   g_coherent                                1: the CPU's accesses look into the GPU's L2 cache, so buffers may be
//                                             in it.  Otherwise mem_new leaves HOW_L2 out: the driver would take it
//                                             without a word, and the CPU would read old bytes
//   mem_put(x0 = to, x1 = from, x2 = bytes)   what the GPU will read
//   mem_stage(x0 = to, x1 = a row's bytes, x2 = rows) -> x0 = where the CPU
//           writes them, x1 = how many rows fit there
//   mem_sent(x0 = to, x1 = the end of what was written) -> x0 = where the next go
//   gpu_submit(x0 = commands, x1 = words)
//   gpu_wait(x0 = address, x1 = value, x2 = ms) -> w0 = 0, 1 = not in time
//   gpu_launch(x0 = a v03_00 descriptor, x1 = ms) -> w0 = 0, 1 = not in time
//   gpu_state()                               prints the queue and its error, and with one where the large buffers are
//   out_addr(x0)                              prints an address as the driver's messages have it: 0x11_065f0000
//   qmd_new(x0 = descriptor, x1 = code, x2 = its bytes, x3 = constants,
//           w4 = registers, w5 = bytes of shared memory)
//   qmd_base(the same)                        without the windows in the constants
//   qmd_v5(x0 = the v03_00 descriptor, x1 = where its v05_00 goes)
// ============================================================================
        .include "spark.inc"

        .bss
        .balign 16
        .globl  g_err, g_sass, g_sm, g_sms, g_taken, g_chip, g_mem_how, g_huge, g_coherent, g_mem_piece
g_uuid:         .skip   16              // never printed
g_va:           .skip   8               // the next free address
g_door:         .skip   8               // the doorbell's page
g_ring:         .skip   8
g_put:          .skip   8               // submissions made, and those whose number came back
g_ended:        .skip   8
g_taken:        .skip   8               // bytes of memory that buffers have
g_huge:         .skip   8               // those of them in pages of 2 MiB
g_notifier:     .skip   8
g_seq:          .skip   8               // the last number that a launch writes at its end
g_local:        .skip   8
g_init:         .skip   8
g_err:          .skip   4
g_ctl:          .skip   4               // files
g_dev:          .skip   4
g_uvm:          .skip   4
g_uvm2:         .skip   4
g_root:         .skip   4               // the driver's objects
g_device:       .skip   4
g_subdev:       .skip   4
g_virt:         .skip   4
g_vaspace:      .skip   4
g_group:        .skip   4
g_ctxshare:     .skip   4
g_ringmem:      .skip   4
g_notifmem:     .skip   4
g_channel:      .skip   4
g_token:        .skip   4
g_gpuid:        .skip   4
g_minor:        .skip   4
g_inst:         .skip   4
g_sm:           .skip   4               // the shader model, as the driver gives it
g_sass:         .skip   4               // the same as a launch descriptor wants it (or what the caller set)
g_sms:          .skip   4               // cores
        .balign 8
g_chip:         .skip   8               // architecture, implementation (0, 0: the driver didn't say)
g_dmamap_said:  .skip   4
g_mem_how:      .skip   4
g_coherent:     .skip   4
g_nown:         .skip   4               // buffers that the GPU gets for its own at the next doorbell
g_nlarge:       .skip   4
        .balign 16
g_refused:      .skip   8                       // how often there were no pages of 2 MiB
g_large:        .skip   LARGES * 16     // the first large buffers, for a failure's report: address, bytes
g_owns:         .skip   OWNS * 16       // address, bytes
        .balign 16
g_cards:        .skip   72 * 64
g_mapext:       .skip   9264
        .balign 16
g_p:            .skip   512             // a request's parameters

        .data
        .balign 4
        .globl  g_membar
g_membar:       .word   0x44010000              // at a launch's end: a barrier for system memory (all of it is)

        .balign 8
g_mem_piece:    .quad   MEM_PIECE               // (big.s can ask for one piece, as it was)

        .equ    OWNS, 1024
        .equ    LARGES, 16

        .section .rodata
s_ctl:          .asciz  "/dev/nvidiactl"
s_uvm:          .asciz  "/dev/nvidia-uvm"

        .text
// ----------------------------------------------------------------------------
// zero(x0, x1 = bytes, a multiple of 4)
zero:
1:      cbz     x1, 2f
        str     wzr, [x0], #4
        sub     x1, x1, #4
        b       1b
2:      ret

// params() -> x0 = g_p, 512 bytes of zeros.  All of it each time: the driver
// reads as many bytes as its own version of a class's structure has, whatever
// size the request names (R621's queue group and context share have grown).
params:
        stp     x29, x30, [sp, #-16]!
        la      x0, g_p
        mov     x1, #512
        bl      zero
        la      x0, g_p
        ldp     x29, x30, [sp], #16
        ret

// failed(x0 = -errno) -> w0 = g_err
failed:
        neg     w0, w0
        orr     w0, w0, #E_SYSTEM
        stg     w0, g_err
        ret

// open_rw(x0 = path) -> x0 = file or -errno
open_rw:
        stp     x29, x30, [sp, #-16]!
        mov     x1, x0
        mov     x0, #-100
        mov32   w2, O_RDWR_CLOEXEC
        mov     x3, #0
        os      SYS_openat
        ldp     x29, x30, [sp], #16
        ret

// open_gpu() -> x0 = /dev/nvidiaN registered with the control file, or -errno
open_gpu:
        enter   32
        ldr     x9, ='/' | 'd' << 8 | 'e' << 16 | 'v' << 24 | '/' << 32 | 'n' << 40 | 'v' << 48 | 'i' << 56
        ldr     x10, ='d' | 'i' << 8 | 'a' << 16
        stp     x9, x10, [sp]
        ldg     w9, g_minor
        add     x11, sp, #11
        cmp     w9, #10
        b.lo    1f
        mov     w12, #10
        udiv    w13, w9, w12
        msub    w9, w13, w12, w9
        add     w13, w13, #'0'
        strb    w13, [x11], #1
1:      add     w9, w9, #'0'
        strb    w9, [x11], #1
        strb    wzr, [x11]
        mov     x0, sp
        bl      open_rw
        tbnz    x0, #63, 2f
        mov     x19, x0
        ldg     w9, g_ctl
        str     w9, [sp]
        mov32   w1, NV_REGISTER_FD
        mov     x2, sp
        mov     x3, #4
        os      SYS_ioctl
        tbnz    x0, #63, 2f
        mov     x0, x19
2:      leave

// rm_alloc(w0 = parent, w1 = class, x2 = parameters or 0, w3 = their bytes)
//   -> w0 = the new object, or 0 with g_err
rm_alloc:
        enter   32
        ldg     w9, g_root
        stp     w9, w0, [sp]                    // client, parent
        stp     wzr, w1, [sp, #8]               // new, class
        str     x2, [sp, #16]
        stp     w3, wzr, [sp, #24]              // bytes, status
        ldg     w0, g_ctl
        mov32   w1, NV_RM_ALLOC
        mov     x2, sp
        mov     x3, #32
        os      SYS_ioctl
        tbz     x0, #63, 1f
        bl      failed
        mov     w0, #0
        leave
1:      ldr     w1, [sp, #28]
        stg     w1, g_err
        ldr     w0, [sp, #8]
        cmp     w1, #0
        csel    w0, w0, wzr, eq
        leave

// rm_ask(w0 = object, w1 = command, x2 = parameters, w3 = their bytes)
//   -> w0 = 0 or g_err
rm_ask:
        enter   32
        ldg     w9, g_root
        stp     w9, w0, [sp]
        stp     w1, wzr, [sp, #8]
        str     x2, [sp, #16]
        stp     w3, wzr, [sp, #24]
        ldg     w0, g_ctl
        mov32   w1, NV_RM_CONTROL
        mov     x2, sp
        mov     x3, #32
        os      SYS_ioctl
        tbz     x0, #63, 1f
        bl      failed
        leave
1:      ldr     w0, [sp, #28]
        stg     w0, g_err
        leave

// uvm_ask(w1 = request, x2 = parameters, w3 = their bytes, w4 = where the
//   status is in them) -> w0 = 0 or g_err
uvm_ask:
        enter
        add     x19, x2, w4, uxtw
        ldg     w0, g_uvm
        os      SYS_ioctl
        tbz     x0, #63, 1f
        bl      failed
        leave
1:      ldr     w0, [x19]
        stg     w0, g_err
        leave

// uuid_to(x0): the GPU's UUID, as the memory half names a GPU
uuid_to:
        la      x9, g_uuid
        ldp     x10, x11, [x9]
        stp     x10, x11, [x0]
        ret

// map_cpu(w0 = object, x1 = bytes, x2 = address or 0, w3 = 1: the GPU's
//   registers, 0: system memory) -> x0 = address, or 0 with g_err
map_cpu:
        enter   64
        mov     w19, w0
        mov     x20, x1
        mov     x21, x2
        cbz     w3, 1f
        bl      open_gpu
        b       2f
1:      la      x0, s_ctl
        bl      open_rw
2:      tbnz    x0, #63, 8f
        mov     x22, x0                         // the file that will carry the mapping
        mov     x0, sp
        mov     x1, #56
        bl      zero
        ldg     w9, g_root
        ldg     w10, g_device
        stp     w9, w10, [sp]
        str     w19, [sp, #8]
        str     x20, [sp, #24]                  // bytes (offset 0 at 16)
        str     w22, [sp, #48]
        ldg     w0, g_ctl
        mov32   w1, NV_RM_MAP_MEMORY
        mov     x2, sp
        mov     x3, #56
        os      SYS_ioctl
        tbnz    x0, #63, 8f
        ldr     w9, [sp, #40]
        stg     w9, g_err
        cbnz    w9, 9f
        mov     x0, x21
        mov     x1, x20
        mov     x2, #3                          // read, write
        mov     x3, #MAP_SHARED
        cbz     x21, 3f
        mov32   w3, (MAP_SHARED | MAP_FIXED_NOREPLACE)
3:      mov     x4, x22
        mov     x5, #0
        os      SYS_mmap
        tbnz    x0, #63, 8f
        mov     x23, x0
        mov     x0, x22                         // the mapping keeps what it needs
        os      SYS_close
        mov     x0, x23
        cbz     x21, 7f
        cmp     x23, x21                        // an old kernel may ignore NOREPLACE's address
        b.eq    7f
        mov     x0, #-17                        // EEXIST
        b       8f
7:      leave
8:      bl      failed
9:      mov     x0, #0
        leave

// ----------------------------------------------------------------------------
// mem_new(x0 = bytes) -> x0 = address (the CPU's and the GPU's) or 0 with
//   g_err, w1 = the driver's handle.  Rounded up to 64 KiB; zeroed by the driver.
//
// Large buffers.  No request asks the driver for more than MEM_PIECE.  Its open
// source maps system memory for the GPU's bus in parts of at most 4 GiB less
// 64 KiB, because a length in Linux's scatter lists has 32 bits, and each part
// may get bus addresses of its own.  A page of 2 MiB has one address for all of
// it, so then the page that such a part ends in is wrong at its end.  A DGX
// Spark stopped with Xid 31 at exactly that place in a buffer of 12 GB.  (That
// this is why: likely, not proven.  big.py tests it.)  Pieces that are
// smaller and end on 2 MiB have no such page.
// ----------------------------------------------------------------------------
        .globl  mem_new, mem_at, mem_both
mem_both:
        stp     x29, x30, [sp, #-32]!
        ldg     w9, g_mem_how
        str     w9, [sp, #16]
        and     w9, w9, #~HOW_OWN
        stg     w9, g_mem_how
        bl      mem_new
        ldr     w9, [sp, #16]
        stg     w9, g_mem_how
        ldp     x29, x30, [sp], #32
        ret
mem_new:
        ldg     x1, g_va                        // on 2 MiB, whatever the page size
        add     x9, x1, x0
        add     x9, x9, #0x1ff, lsl #12
        add     x9, x9, #0xfff
        and     x9, x9, #~0x1fffff
        .ifdef  VA_GAP                          // (for a test: nothing lies behind a buffer, so a launch that goes past its end shows)
        add     x9, x9, #0x200, lsl #12
        .endif
        stg     x9, g_va
mem_at:
        enter
        mov     x19, x1                         // x19: its start, x20: the next piece's, x21: bytes left
        mov     x20, x1
        mov     x21, x0
        mov     x23, x0
        mov     w22, #0                         // w22: the first one's handle
        ldg     x24, g_mem_piece
        cmp     x0, x24
        b.ls    1f
        add     x21, x21, #0x1ff, lsl #12       // (so that the last one has whole pages of 2 MiB, too)
        add     x21, x21, #0xfff
        and     x21, x21, #~0x1fffff
1:      cmp     x21, x24
        csel    x25, x21, x24, ls
        mov     x0, x25
        mov     x1, x20
        bl      mem_piece
        cbnz    x0, 3f
        cmn     w1, #1                          // no pages of 2 MiB for so much at once: in smaller pieces, so that
        b.ne    9f                              // one without them doesn't cost the others theirs
        add     x21, x21, #0x1ff, lsl #12
        add     x21, x21, #0xfff
        and     x21, x21, #~0x1fffff
        lsr     x24, x25, #22
        lsl     x24, x24, #21
        mov     x9, #PIECE_LEAST
        cmp     x24, x9
        csel    x24, x24, x9, hi
        b       1b
3:
        cmp     w22, #0
        csel    w22, w1, w22, eq
        add     x20, x20, x25
        subs    x21, x21, x25
        b.ne    1b
        ldg     w9, g_nlarge
        cmp     w9, #LARGES
        b.hs    2f
        lsr     x10, x23, #28                   // (256 MiB)
        cbz     x10, 2f
        la      x10, g_large
        add     x10, x10, x9, lsl #4
        stp     x19, x23, [x10]
        add     w9, w9, #1
        stg     w9, g_nlarge
2:      mov     x0, x19
        mov     w1, w22
9:      leave

// mem_piece(x0 = bytes, x1 = address) -> the same: one request to the driver.  x0 = 0 and w1 = -1: it has no pages of 2 MiB
//   for all of it, and it is more than PIECE_LEAST
mem_piece:
        enter   128
        lsr     x9, x0, #25                     // under 32 MiB a buffer is asked for as a notifier: the driver maps
        cmp     x9, #1
        mov     w22, #13                        // it for itself too.  A large one is not, unless that is refused
        csel    w22, wzr, w22, hs
        ldg     w23, g_mem_how
        ldg     w9, g_coherent
        cmp     w9, #1
        and     w10, w23, #~HOW_L2
        csel    w23, w10, w23, ne
        lsr     x9, x0, #21                     // pages of 2 MiB: for buffers that have one, until too many were refused
        ldg     w10, g_refused
        cmp     w10, #REFUSALS
        csel    x9, x9, xzr, lo
        cmp     x9, #0
        and     w10, w23, #~HOW_HUGE
        csel    w23, w10, w23, eq
        ldg     w9, g_nown                      // (no more room in the list: memory for both)
        cmp     w9, #OWNS
        and     w10, w23, #~HOW_OWN
        csel    w23, w10, w23, hs
.Lkind:
        add     x19, x0, #0xf, lsl #12
        add     x19, x19, #0xfff
        and     x19, x19, #~0xffff
        mov     x25, #0x10000                   // x25: the alignment
        tbz     w23, #0, 1f
        mov     x25, #0x200000
        add     x19, x0, #0x1ff, lsl #12
        add     x19, x19, #0xfff
        and     x19, x19, #~0x1fffff
1:      mov     x20, x1

        mov     x0, sp                          // NV_MEMORY_ALLOCATION_PARAMS
        mov     x1, #128
        bl      zero
        ldg     w9, g_root
        stp     w9, w22, [sp]                   // owner, type
        mov32   w9, 0xc101                      // ignore the bank, force the alignment, handle given, no mapping needed
        str     w9, [sp, #8]
        mov32   w9, 0x3a000000                  // system memory, cached by the CPU, pages need not be contiguous
        mov     w10, #9                         // not in the GPU's L2; no zero-bandwidth clears
        tbz     w23, #0, 1f
        orr     w9, w9, #(3 << 23)              // pages of 2 MiB (what the driver takes by itself is 64 KiB at most)
1:      tbz     w23, #1, 1f
        orr     w9, w9, #(2 << 8)               // in the GPU's L2, which the CPU's accesses look into
        mov     w10, #5
        tbz     w23, #5, 1f
        tbz     w23, #0, 1f
        eor     w9, w9, #(3 << 8)               // or don't: the GPU's own
1:      stp     w9, w10, [sp, #24]
        mov     w9, #6
        str     w9, [sp, #32]
        stp     x19, x25, [sp, #64]             // size, alignment
        sub     x9, x19, #1
        str     x9, [sp, #88]                   // limit
        ldg     w0, g_device
        mov     w1, #0x3e                       // NV01_MEMORY_SYSTEM
        mov     x2, sp
        mov     w3, #128
        bl      rm_alloc
        cbnz    w0, 1f
        tbz     w23, #0, 2f
        ldg     w9, g_refused
        add     w9, w9, #1
        stg     w9, g_refused
        mov     x10, #PIECE_LEAST
        cmp     x19, x10
        b.ls    3f
        mov     x0, #0                          // mem_at asks for less at a time
        mov     w1, #-1
        leave
3:      puts    "# no pages of 2 MiB for a buffer: 0x"
        ldg     w0, g_err
        bl      out_hex
        puts    "\n"
        and     w23, w23, #~HOW_HUGE
        mov     x0, x19
        mov     x1, x20
        b       .Lkind
2:      cbnz    w22, 9f
        puts    "# a large buffer as an image was refused: 0x"
        ldg     w0, g_err
        bl      out_hex
        puts    "\n"
        mov     w22, #13
        mov     x0, x19
        mov     x1, x20
        b       .Lkind
1:      mov     w21, w0
        mov     w24, w23
        tbz     w23, #0, 1f
        ldg     x9, g_huge
        add     x9, x9, x19
        stg     x9, g_huge
1:
        mov     x1, x19                         // the CPU's mapping, at the address the GPU will use
        mov     x2, x20
        mov     w3, #0
        bl      map_cpu
        cbz     x0, 9f

        mov     x0, sp                          // UVM_CREATE_EXTERNAL_RANGE
        mov     x1, #64
        bl      zero
        stp     x20, x19, [sp]
        mov     w1, #UVM_CREATE_EXTERNAL_RANGE
        mov     x2, sp
        mov     w3, #24
        mov     w4, #16
        bl      uvm_ask
        cbnz    w0, 9f

        mov     x0, sp                          // NVOS46: the same address in the client's own space
        mov     x1, #64
        bl      zero
        ldg     w9, g_root
        ldg     w10, g_device
        stp     w9, w10, [sp]
        ldg     w9, g_virt
        stp     w9, w21, [sp, #8]
        str     x19, [sp, #24]
        mov32   w9, 0x8110                      // at this address, snooped, pages of 4 KiB
        str     w9, [sp, #32]
        str     x20, [sp, #48]
        ldg     w0, g_ctl
        mov32   w1, NV_RM_MAP_MEMORY_DMA
        mov     x2, sp
        mov     x3, #64
        os      SYS_ioctl
        tbz     x0, #63, 1f
        neg     w0, w0
        orr     w0, w0, #E_SYSTEM
        b       2f
1:      ldr     w0, [sp, #56]
2:      cbz     w0, 3f                          // the queue uses the other space: a refusal is noted, not fatal
        ldg     w9, g_dmamap_said
        cbnz    w9, 3f
        stg     w0, g_dmamap_said
        mov     w22, w0
        puts    "# the client's own address space took no mapping: 0x"
        mov     w0, w22
        bl      out_hex
        puts    "\n"

3:      la      x0, g_mapext                    // UVM_MAP_EXTERNAL_ALLOCATION: the space the queue uses
        mov     x1, #9264
        bl      zero
        la      x23, g_mapext
        stp     x20, x19, [x23]
        add     x0, x23, #24
        bl      uuid_to
        mov     w9, #1                          // read and write
        str     w9, [x23, #40]
        mov     x9, #9240
        mov     x10, #1                         // one GPU
        str     x10, [x23, x9]
        mov     x9, #9248
        add     x9, x23, x9
        ldg     w10, g_ctl
        ldg     w11, g_root
        stp     w10, w11, [x9]
        str     w21, [x9, #8]
        mov     w1, #UVM_MAP_EXTERNAL_ALLOCATION
        mov     x2, x23
        mov     w3, #9264
        mov     w4, #9260
        bl      uvm_ask
        cbnz    w0, 9f
        ldg     x9, g_taken
        add     x9, x9, x19
        stg     x9, g_taken
        mov     w9, #(HOW_HUGE | HOW_L2 | HOW_OWN)
        bics    wzr, w9, w24
        b.ne    4f
        ldg     w9, g_nown
        la      x10, g_owns
        add     x10, x10, x9, lsl #4
        stp     x20, x19, [x10]
        add     w9, w9, #1
        stg     w9, g_nown
4:      mov     x0, x20
        mov     w1, w21
        leave
9:      mov     x0, #0
        mov     w1, #0
        leave

// ----------------------------------------------------------------------------
// The CPU writes where the GPU reads.  Both see one memory, coherent; what is
// still on its way when a launch is submitted waits for gpu_submit's barrier.
// ----------------------------------------------------------------------------
        .globl  mem_put, mem_stage, mem_sent
mem_put:
        cmp     x2, #16
        b.lo    2f
1:      ldp     x9, x10, [x1], #16
        stp     x9, x10, [x0], #16
        sub     x2, x2, #16
        cmp     x2, #16
        b.hs    1b
2:      cbz     x2, 4f
3:      ldrb    w9, [x1], #1
        strb    w9, [x0], #1
        subs    x2, x2, #1
        b.ne    3b
4:      ret
mem_stage:
        mov     x1, x2
        ret
mem_sent:
        mov     x0, x1
        ret

// ----------------------------------------------------------------------------
// The GPU's own memory (HOW_OWN).  The GPU reads and writes it by way of its L2
// cache, and the CPU's accesses don't look into that cache.  They would find old
// bytes, or be lost.  So each buffer has one hand-over, from the CPU to the GPU,
// and never one back:
//
//   - Before it the GPU has nothing of the buffer in its cache.  The driver drops
//     the lines of such memory when it is freed, before the system gets the pages.
//   - Until the first doorbell after mem_new the CPU writes what it likes there:
//     weights, tables.  own_given takes its mapping's rights away and gpu_submit's
//     barrier stands before the doorbell, so all of it is there for the GPU, whose
//     reads look into the CPU's caches (cached, snooped memory, as all of ours).
//   - From then on an access by the CPU ends the program at once.
//
// What the CPU reads or writes later comes from mem_both: a run's ids and state,
// the token, the scores, descriptors, and states that it sets back to zeros.
// ----------------------------------------------------------------------------
own_given:
        enter
        ldg     w19, g_nown
        la      x20, g_owns
        stg     wzr, g_nown
        dsb     sy
1:      ldp     x0, x1, [x20], #16
        mov     x2, #0                          // PROT_NONE
        os      SYS_mprotect
        cbnz    x0, 2f
        subs    w19, w19, #1
        b.ne    1b
        leave
2:      bl      failed                          // it can't happen, and without it nobody would notice a wrong access
        step    "giving the GPU its own memory"
        b       stopped

// new_channel() -> w0 = the queue, or 0 with g_err.  Drivers up to R595 take
// 368 bytes of parameters, from R610 on 376: the shorter is tried first (a
// 580 driver takes the longer one without a word and then never runs it).
new_channel:
        enter
        mov     x20, #0                         // how far the later fields move
1:      bl      params
        ldg     w9, g_notifmem
        ldg     w10, g_ringmem
        stp     w9, w10, [x0]                   // error notifier, buffer
        ldg     x9, g_ring
        str     x9, [x0, #8]
        mov     w9, #RING_ENTRIES
        str     w9, [x0, #16]
        ldg     w9, g_ctxshare
        str     w9, [x0, #24]
        cbz     x20, 2f
        str     w10, [x0, #36]                  // R610: hUserdMemory, userdOffset
        mov     x9, #RING_USERD
        str     x9, [x0, #72]
        b       3f
2:      str     w10, [x0, #32]
        mov     x9, #RING_USERD
        str     x9, [x0, #64]
3:      mov     x2, x0
        ldg     w0, g_group
        mov32   w1, 0xc56f                      // AMPERE_CHANNEL_GPFIFO_A
        add     w3, w20, #368
        bl      rm_alloc
        cbnz    w0, 4f
        cbnz    x20, 4f
        ldg     w9, g_err
        sub     w9, w9, #NV_ERR_INVALID_ARGUMENT        // it or the next, INVALID_PARAM_STRUCT
        cmp     w9, #1
        b.hi    4f
        mov     x20, #8
        b       1b
4:      leave

// ----------------------------------------------------------------------------
// gpu_open() -> w0 = 0 when a queue takes work, else g_err (g_step says where)
// ----------------------------------------------------------------------------
        .globl  gpu_open
gpu_open:
        enter
        mov     x9, #VA_BASE
        stg     x9, g_va

        step    "opening the driver"
        la      x0, s_ctl
        bl      open_rw
        tbnz    x0, #63, .Lsys
        stg     w0, g_ctl
        step    "opening the driver's memory half"
        la      x0, s_uvm
        bl      open_rw
        tbnz    x0, #63, .Lsys
        stg     w0, g_uvm
        la      x0, s_uvm
        bl      open_rw
        tbnz    x0, #63, .Lsys
        stg     w0, g_uvm2

        step    "a client"
        mov     w0, #0
        mov     w1, #0x41                       // NV01_ROOT_CLIENT
        mov     x2, #0
        mov     w3, #0
        bl      rm_alloc
        cbz     w0, .Lbad
        stg     w0, g_root

        step    "the memory half's start"
        bl      params
        mov     x2, x0
        mov32   w1, UVM_INITIALIZE
        mov     w3, #16
        mov     w4, #8
        bl      uvm_ask
        cbnz    w0, .Lbad
        bl      params                          // (as CUDA does; it may be refused)
        ldg     w9, g_uvm
        str     w9, [x0]
        mov     x2, x0
        ldg     w0, g_uvm2
        mov     w1, #UVM_MM_INITIALIZE
        mov     x3, #8
        os      SYS_ioctl

        step    "which GPU"
        ldg     w0, g_ctl
        mov32   w1, NV_CARD_INFO
        la      x2, g_cards
        mov     x3, #(72 * 64)
        os      SYS_ioctl
        tbnz    x0, #63, .Lsys
        la      x9, g_cards                     // a Spark has one: the first valid record
        mov     w10, #64
1:      ldrb    w11, [x9]
        cbnz    w11, 2f
        add     x9, x9, #72
        subs    w10, w10, #1
        b.ne    1b
        mov     x0, #-19                        // ENODEV
        b       .Lsys
2:      ldr     w10, [x9, #16]
        stg     w10, g_gpuid
        ldr     w10, [x9, #56]
        stg     w10, g_minor
        step    "opening the GPU"
        bl      open_gpu
        tbnz    x0, #63, .Lsys
        stg     w0, g_dev
        bl      params
        ldg     w9, g_gpuid
        str     w9, [x0]
        mov     x2, x0
        ldg     w0, g_root
        mov     w1, #0x205                      // GPU_GET_ID_INFO_V2
        mov     w3, #32
        bl      rm_ask
        cbnz    w0, .Lbad
        la      x9, g_p
        ldr     w9, [x9, #8]
        stg     w9, g_inst

        step    "the GPU's objects"
        bl      params
        ldg     w9, g_inst
        ldg     w10, g_root
        stp     w9, w10, [x0]
        mov     x2, x0
        mov     w0, w10
        mov     w1, #0x80                       // NV01_DEVICE_0
        mov     w3, #56
        bl      rm_alloc
        cbz     w0, .Lbad
        stg     w0, g_device
        bl      params
        mov     x2, x0
        ldg     w0, g_device
        mov     w1, #0x2080                     // NV20_SUBDEVICE_0
        mov     w3, #4
        bl      rm_alloc
        cbz     w0, .Lbad
        stg     w0, g_subdev
        bl      params
        mov     x9, #0x1ffffffffffff
        str     x9, [x0, #8]
        mov     x2, x0
        ldg     w0, g_device
        mov     w1, #0x70                       // NV01_MEMORY_VIRTUAL
        mov     w3, #24
        bl      rm_alloc
        cbz     w0, .Lbad
        stg     w0, g_virt

        step    "the doorbell"
        bl      params
        mov     w9, #1                          // the page that kicks this GPU's queues
        strb    w9, [x0]
        mov     x2, x0
        ldg     w0, g_subdev
        mov32   w1, 0xc661                      // HOPPER_USERMODE_A
        mov     w3, #2
        bl      rm_alloc
        cbz     w0, .Lbad
        mov     x1, #0x10000
        mov     x2, #0
        mov     w3, #1
        bl      map_cpu
        cbz     x0, .Lbad
        stg     x0, g_door

        step    "its shader model and cores"
        bl      params                         // GR_GET_INFO: a count, a list {index, value}
        mov     w9, #3
        str     w9, [x0]
        add     x9, x0, #64
        str     x9, [x0, #8]
        mov     w10, #0x0c                      // the shader model
        str     w10, [x9]
        mov     w10, #0x09                      // TPCs
        str     w10, [x9, #8]
        mov     w10, #0x20                      // SMs in each
        str     w10, [x9, #16]
        mov     x2, x0
        ldg     w0, g_subdev
        mov32   w1, 0x20801201
        mov     w3, #32
        bl      rm_ask
        cbnz    w0, .Lbad
        la      x9, g_p + 64
        ldr     w10, [x9, #4]
        stg     w10, g_sm
        ldr     w11, [x9, #12]
        ldr     w12, [x9, #20]
        mul     w11, w11, w12
        stg     w11, g_sms
        ldg     w11, g_sass
        cbnz    w11, 3f                         // the caller said which
        and     w11, w10, #0xf00                // 0xa04 -> 0xa4
        and     w12, w10, #0xf
        orr     w11, w12, w11, lsr #4
        stg     w11, g_sass

3:      bl      params                          // MC_GET_ARCH_INFO: the chip.  Good to know, no reason to stop
        mov     x2, x0
        ldg     w0, g_subdev
        mov32   w1, 0x20801701
        mov     w3, #16
        bl      rm_ask
        cbnz    w0, 4f
        la      x9, g_p
        ldr     x9, [x9]
        stg     x9, g_chip
4:      la      x0, g_mapext                    // FB_GET_INFO_V2, its COHERENCE_INFO: a count, a list of 128 {index, value}
        mov     x1, #1028
        bl      zero
        la      x2, g_mapext
        mov     w9, #1
        mov     w10, #0x3a
        stp     w9, w10, [x2]
        ldg     w0, g_subdev
        mov32   w1, 0x20801303
        mov     w3, #1028
        bl      rm_ask
        cbnz    w0, 5f                          // no answer: not coherent, as far as we know
        la      x9, g_mapext
        ldr     w9, [x9, #8]
        stg     w9, g_coherent
5:      step    "an address space"
        bl      params
        mov     w9, #0x48                       // the memory half manages it, page faults allowed
        str     w9, [x0, #4]
        movz    x9, #0xfb00, lsl #16            // 0x1fffffb000000 bytes, from 4 KiB on
        movk    x9, #0xffff, lsl #32
        movk    x9, #0x1, lsl #48
        str     x9, [x0, #8]
        mov     x9, #0x1000
        str     x9, [x0, #40]
        mov     x2, x0
        ldg     w0, g_device
        mov32   w1, 0x90f1                      // FERMI_VASPACE_A
        mov     w3, #56
        bl      rm_alloc
        cbz     w0, .Lbad
        stg     w0, g_vaspace
        bl      params
        mov     w9, #2                          // the GPU's name in 16 bytes: the memory half asks for it
        mov     w10, #16
        stp     w9, w10, [x0, #4]
        mov     x2, x0
        ldg     w0, g_subdev
        mov32   w1, 0x2080014a
        mov     w3, #268
        bl      rm_ask
        cbnz    w0, .Lbad
        la      x9, g_p + 12
        la      x10, g_uuid
        ldp     w11, w12, [x9]
        stp     w11, w12, [x10]
        ldp     w11, w12, [x9, #8]
        stp     w11, w12, [x10, #8]

        step    "the GPU at the memory half"
        bl      params
        mov     x2, x0
        bl      uuid_to
        mov     w9, #-1
        str     w9, [x2, #24]
        mov     w1, #UVM_REGISTER_GPU
        mov     w3, #40
        mov     w4, #36
        bl      uvm_ask
        cbnz    w0, .Lbad
        step    "the address space at the memory half"
        bl      params
        mov     x2, x0
        bl      uuid_to
        ldg     w9, g_ctl
        ldg     w10, g_root
        stp     w9, w10, [x2, #16]
        ldg     w9, g_vaspace
        str     w9, [x2, #24]
        mov     w1, #UVM_REGISTER_GPU_VASPACE
        mov     w3, #32
        mov     w4, #28
        bl      uvm_ask
        cbnz    w0, .Lbad

        step    "a group of queues"
        bl      params
        mov     w9, #1                          // graphics and compute
        str     w9, [x0, #12]
        mov     x2, x0
        ldg     w0, g_device
        mov32   w1, 0xa06c                      // KEPLER_CHANNEL_GROUP_A
        mov     w3, #20
        bl      rm_alloc
        cbz     w0, .Lbad
        stg     w0, g_group
        bl      params
        ldg     w9, g_vaspace
        mov     w10, #1                         // asynchronous
        stp     w9, w10, [x0]
        mov     x2, x0
        ldg     w0, g_group
        mov32   w1, 0x9067                      // FERMI_CONTEXT_SHARE_A
        mov     w3, #12
        bl      rm_alloc
        cbz     w0, .Lbad
        stg     w0, g_ctxshare

        step    "memory"
        mov     x0, #RING_BYTES
        bl      mem_new
        cbz     x0, .Lbad
        stg     x0, g_ring
        stg     w1, g_ringmem
        mov     x0, #(4 << 20)
        bl      mem_new
        cbz     x0, .Lbad
        stg     x0, g_notifier
        stg     w1, g_notifmem

        step    "a queue"
        bl      new_channel
        cbz     w0, .Lbad
        stg     w0, g_channel
        step    "the compute class CEC0"
        ldg     w0, g_channel
        mov32   w1, 0xcec0                      // BLACKWELL_COMPUTE_B
        mov     x2, #0
        mov     w3, #0
        bl      rm_alloc
        cbz     w0, .Lbad
        step    "the queue's token"
        bl      params
        mov     w9, #-1
        str     w9, [x0]
        mov     x2, x0
        ldg     w0, g_channel
        mov32   w1, 0xc36f0108
        mov     w3, #4
        bl      rm_ask
        cbnz    w0, .Lbad
        la      x9, g_p
        ldr     w9, [x9]
        stg     w9, g_token

        step    "the queue at the memory half"
        bl      params
        mov     x2, x0
        bl      uuid_to
        ldg     w9, g_ctl
        ldg     w10, g_root
        stp     w9, w10, [x2, #16]
        ldg     w9, g_channel
        str     w9, [x2, #24]
        ldg     x9, g_va                        // 64 MiB of addresses for the queue's own state
        mov     x10, #0x4000000
        stp     x9, x10, [x2, #32]
        add     x9, x9, x10
        stg     x9, g_va
        mov     w1, #UVM_REGISTER_CHANNEL
        mov     w3, #56
        mov     w4, #48
        bl      uvm_ask
        cbnz    w0, .Lbad

        step    "the queue's turn on the GPU"
        bl      params
        mov     w9, #1
        strb    w9, [x0]
        mov     x2, x0
        ldg     w0, g_group
        mov32   w1, 0xa06c0101                  // GPFIFO_SCHEDULE
        mov     w3, #3
        bl      rm_ask
        cbnz    w0, .Lbad

        step    "more memory"
        mov     x0, #(16 << 20)
        bl      mem_new
        cbz     x0, .Lbad
        stg     x0, g_local
        mov     x0, #0x10000
        bl      mem_new
        cbz     x0, .Lbad
        stg     x0, g_init

        step    "the first commands"
        ldg     x19, g_init
        mov     x20, x19
        pm      x20, 1, 0x0000, 1               // SET_OBJECT
        pw      x20, 0xcec0
        pm      x20, 1, 0x07b0, 2               // the window for a thread's own memory
        pw      x20, LOCAL_WINDOW_HI
        pr      x20, wzr
        pm      x20, 1, 0x02a0, 2               // the window for shared memory
        pw      x20, SHARED_WINDOW_HI
        pr      x20, wzr
        ldg     x10, g_local
        lsr     x11, x10, #32
        pm      x20, 1, 0x0790, 2               // the threads' own memory
        pr      x20, w11
        pr      x20, w10
        pm      x20, 1, 0x02e4, 3               // 256 KiB of it for each TPC
        pr      x20, wzr
        pw      x20, 0x40000
        pw      x20, 0xff
        add     x10, x19, #0x8000               // then write 1 there
        lsr     x11, x10, #32
        pm      x20, 0, 0x005c, 5
        pr      x20, w10
        pr      x20, w11
        pw      x20, 1
        pr      x20, wzr
        pw      x20, 0x01100001                 // release, after what came before, 64 bits
        pm      x20, 0, 0x0020, 1
        pr      x20, wzr
        mov     x0, x19
        sub     x1, x20, x19
        lsr     x1, x1, #2
        bl      gpu_submit
        add     x0, x19, #0x8000
        mov     x1, #1
        mov     x2, #5000
        bl      gpu_wait
        cbz     w0, 4f
        mov     x0, #-110                       // ETIMEDOUT
        b       .Lsys
4:      mov     x9, #1
        stg     x9, g_seq
        mov     w0, #0
        leave
.Lsys:  bl      failed
        leave
.Lbad:  ldg     w0, g_err
        cbnz    w0, 5f
        mov     w0, #0xffff                     // a refusal without a reason
        stg     w0, g_err
5:      leave
        .ltorg

// ----------------------------------------------------------------------------
        .globl  gpu_submit
gpu_submit:
        ldg     w9, g_nown
        cbz     w9, 1f
        stp     x29, x30, [sp, #-32]!
        stp     x0, x1, [sp, #16]
        bl      own_given
        ldp     x0, x1, [sp, #16]
        ldp     x29, x30, [sp], #32
1:      ldg     x9, g_put
        ldg     x10, g_ring
        and     x11, x9, #(RING_ENTRIES - 1)
        lsl     x12, x1, #42
        orr     x12, x12, #(1 << 41)
        orr     x12, x12, x0
        str     x12, [x10, x11, lsl #3]
        add     x9, x9, #1
        stg     x9, g_put
        and     w9, w9, #(RING_ENTRIES - 1)
        add     x10, x10, #RING_USERD
        dsb     sy                              // the commands and the entry, before the pointer
        str     w9, [x10, #USERD_GPPUT]
        dsb     sy                              // the pointer, before the doorbell
        ldg     x10, g_door
        ldg     w9, g_token
        str     w9, [x10, #DOORBELL]
        dsb     sy
        ret

// ----------------------------------------------------------------------------
// gpu_launch(x0 = a descriptor in version 3, anywhere; x1 = ms) -> w0 = 0, or
//   1 when the GPU did not end it in time.  One launch, waited for: whatever
//   the descriptor said about what follows it is left out, and at its end all
//   it wrote is in memory for the CPU.  The caches are dropped before it.
// ----------------------------------------------------------------------------
        .equ    L_QMD, 0x1000                   // in g_init's buffer: a copy, version 5, commands
        .equ    L_QMD5, 0x2000
        .equ    L_PB, 0x3000
        .equ    L_SEM, 0x8000
        .globl  gpu_launch
gpu_launch:
        enter
        mov     x20, x1
        ldg     x19, g_init
        add     x9, x19, #L_QMD
        mov     x10, #QMD3_BYTES
1:      ldp     x11, x12, [x0], #16
        stp     x11, x12, [x9], #16
        subs    x10, x10, #16
        b.ne    1b
        add     x0, x19, #L_QMD
        ldg     w9, g_membar
        str     w9, [x0, #(11 * 4)]
        stp     wzr, wzr, [x0, #(15 * 4)]       // no launch after this one
        ldg     w9, g_sass
        strb    w9, [x0, #(51 * 4 + 3)]
        ldg     x21, g_seq                      // the first release: the next number; no second one
        add     x21, x21, #1
        stg     x21, g_seq
        add     x9, x19, #L_SEM
        lsr     x10, x9, #32
        mov32   w11, QMD_REL0_FLAGS
        orr     w10, w10, w11
        stp     w9, w10, [x0, #(24 * 4)]
        str     x21, [x0, #(26 * 4)]
        stp     xzr, xzr, [x0, #(28 * 4)]
        add     x1, x19, #L_QMD5
        bl      qmd_v5
        add     x9, x19, #L_PB
        mov     x11, x9
        pm      x11, 1, 0x1698, 1               // drop the caches for code, data and constants
        pw      x11, 0x1011
        add     x10, x19, #L_QMD5
        lsr     x10, x10, #8
        pm      x11, 1, 0x02b4, 1               // the descriptor
        pr      x11, w10
        pm      x11, 1, 0x02c0, 1               // go
        pw      x11, 9
        add     x0, x19, #L_PB
        mov     x1, #6
        bl      gpu_submit
        add     x0, x19, #L_SEM
        mov     x1, x21
        mov     x2, x20
        bl      gpu_wait
        leave

        .globl  gpu_wait
gpu_wait:
        mrs     x9, cntfrq_el0
        mul     x9, x9, x2
        mov     x10, #1000
        udiv    x9, x9, x10
        isb
        mrs     x10, cntvct_el0
        add     x9, x9, x10
1:      ldar    x10, [x0]
        cmp     x10, x1
        b.eq    2f
        yield
        isb
        mrs     x10, cntvct_el0
        cmp     x10, x9
        b.lo    1b
        mov     w0, #1
        ret
2:      ldg     x10, g_ended
        add     x10, x10, #1
        stg     x10, g_ended
        mov     w0, #0
        ret

// gpu_state(): how far the queue got, and the error the driver put beside it.
// What counts is the numbers that launches write at their end.  The GPU's own
// read pointer is told for the log and nothing goes by it: on a DGX Spark it was
// still 0 after 101 submissions had ended (NVIDIA's own clients do not read it).
        .globl  gpu_state
gpu_state:
        enter
        ldg     x19, g_ring
        cbz     x19, 9f
        ldg     x20, g_notifier
        cbz     x20, 9f
        add     x19, x19, #RING_USERD
        puts    "queue: "
        ldg     x0, g_put
        bl      out_dec
        puts    " given, "
        ldg     x0, g_ended
        bl      out_dec
        puts    " ended, read pointer "
        ldr     w0, [x19, #USERD_GPGET]
        bl      out_dec
        puts    "\nerror: "
        ldrh    w9, [x20, #14]
        ldr     w21, [x20, #8]
        orr     w9, w9, w21
        cbnz    w9, 1f
        puts    "none reported\n"
        leave
1:      puts    "Xid "
        mov     w0, w21
        bl      out_dec
        puts    ", status 0x"
        ldrh    w0, [x20, #14]
        bl      out_hex
        puts    "\n"
        ldg     w21, g_nlarge                   // the driver's message in the system's log has the address
        la      x22, g_large
2:      cbz     w21, 9f
        ldp     x23, x24, [x22], #16
        puts    "a large buffer: "
        mov     x0, x23
        bl      out_addr
        puts    " to "
        add     x0, x23, x24
        bl      out_addr
        puts    ", "
        lsr     x0, x24, #20
        bl      out_dec
        puts    " MiB\n"
        sub     w21, w21, #1
        b       2b
9:      leave

        .globl  out_addr
out_addr:
        enter
        mov     x19, x0
        puts    "0x"
        lsr     x0, x19, #32
        bl      out_hex
        puts    "_"
        mov     w20, #32
1:      sub     w20, w20, #4
        lsr     x0, x19, x20
        and     w0, w0, #15
        add     w9, w0, #'0'
        add     w10, w0, #('a' - 10)
        cmp     w0, #10
        csel    w0, w9, w10, lo
        bl      out_ch
        cbnz    w20, 1b
        leave

// ----------------------------------------------------------------------------
// The launch descriptor: upstream's gpu_fill_qmd_base and gpu_qmd_to_v5.
// ----------------------------------------------------------------------------
        .globl  qmd_new, qmd_base
qmd_new:
        mov     x9, #(SHARED_WINDOW_HI << 32 & 0xffff00000000)
        str     x9, [x3, #0x18]                 // the windows, where the code looks for them
        mov     x9, #(LOCAL_WINDOW_HI << 32 & 0xffff00000000)
        str     x9, [x3, #0x20]
        mov32   x9, 0xfffdc0
        str     x9, [x3, #0x28]
qmd_base:
        enter
        mov     x19, x0
        mov     x20, x3
        mov     x21, x1
        mov     x1, #QMD3_BYTES
        bl      zero
        mov     w9, #0x7f                       // group 63, the cores' caches on
        str     w9, [x19, #(4 * 4)]
        mov32   w9, 0x20000000                  // drop the data cache first
        str     w9, [x19, #(5 * 4)]
        ldg     w9, g_membar
        str     w9, [x19, #(11 * 4)]
        mov     w9, #1                          // a grid of one block
        stp     w9, w9, [x19, #(12 * 4)]
        str     w9, [x19, #(14 * 4)]
        mov     w9, #0x400                      // shared memory: 1 KiB or more; the cache split at its
        cmp     w5, w9                          // ninth setting, up to 0x1a
        csel    w9, w5, w9, hs
        and     w9, w9, #0x3ffff
        mov32   w10, (9 << 18 | 0x1a << 25)
        orr     w9, w9, w10
        str     w9, [x19, #(17 * 4)]
        mov32   w9, 0x00010030                  // version 3; a block of one thread
        mov32   w10, 0x00010001
        stp     w9, w10, [x19, #(18 * 4)]
        and     w9, w4, #0x1ff                  // registers, the split again, constants 0 valid
        lsl     w9, w9, #8
        mov32   w10, (9 << 17 | 1)
        orr     w9, w9, w10
        str     w9, [x19, #(20 * 4)]
        mov     w9, #(1 << 27)                  // one barrier
        str     w9, [x19, #(23 * 4)]
        lsr     x9, x20, #32                    // constants 0: 768 bytes
        and     w9, w9, #0x1ffff
        orr     w9, w9, #(0x30 << 19)
        stp     w20, w9, [x19, #(32 * 4)]
        lsr     x9, x21, #32                    // the code
        and     w9, w9, #0x1ffff
        stp     w21, w9, [x19, #(48 * 4)]
        lsr     x9, x21, #8                     // and what to fetch of it ahead, in 256 bytes
        str     w9, [x19, #(8 * 4)]
        lsr     x9, x9, #32
        and     w9, w9, #0x1ff
        lsr     x10, x2, #8
        cmp     x10, #1
        csinc   x10, x10, xzr, hs
        mov     x11, #0x1ff
        cmp     x10, x11
        csel    x10, x10, x11, ls
        orr     w9, w9, w10, lsl #9
        ldg     w10, g_sass                     // the shader model the code is for
        orr     w9, w9, w10, lsl #24
        str     w9, [x19, #(51 * 4)]
        leave

// qmd_v5: a row of qmd5_rows moves one field (at most 56 bits): from bit, to
// bit, width, shift.  This GPU keeps two registers of a thread for itself.
        .globl  qmd_v5
qmd_v5:
        mov     x2, x1
        mov     x3, #QMD5_BYTES
1:      str     xzr, [x2], #8
        subs    x3, x3, #8
        b.ne    1b
        la      x2, qmd5_rows
        la      x3, qmd5_rows_end
2:      ldrh    w4, [x2]
        ldrh    w5, [x2, #2]
        ldrb    w6, [x2, #4]
        ldrb    w7, [x2, #5]
        add     x2, x2, #6
        lsr     w8, w4, #3
        cmp     w8, #(QMD3_BYTES - 8)           // no byte behind the descriptor is read
        mov     w9, #(QMD3_BYTES - 8)
        csel    w8, w8, w9, ls
        ldr     x10, [x0, w8, uxtw]
        sub     w9, w4, w8, lsl #3
        lsr     x10, x10, x9
        mov     x11, #-1
        lsl     x11, x11, x6
        bic     x10, x10, x11
        lsr     x10, x10, x7
        lsr     w8, w5, #3
        cmp     w8, #(QMD5_BYTES - 8)
        mov     w9, #(QMD5_BYTES - 8)
        csel    w8, w8, w9, ls
        sub     w9, w5, w8, lsl #3
        lsl     x10, x10, x9
        ldr     x11, [x1, w8, uxtw]
        orr     x11, x11, x10
        str     x11, [x1, w8, uxtw]
        cmp     x2, x3
        b.lo    2b
        ldr     w9, [x1, #56]                   // bits 468-471: version 5
        mov32   w10, (5 << 20)
        orr     w9, w9, w10
        str     w9, [x1, #56]
        ldr     w9, [x1, #16]                   // bits 151-153: a grid
        orr     w9, w9, #(2 << 23)
        str     w9, [x1, #16]
        ldrh    w10, [x1, #141]                 // bits 1128-1136: registers
        and     w11, w10, #0x1ff
        add     w11, w11, #2
        mov     w12, #255
        cmp     w11, w12
        csel    w11, w11, w12, ls
        and     w10, w10, #~0x1ff
        orr     w10, w10, w11
        strh    w10, [x1, #141]
        ret

        .section .note.GNU-stack, "", %progbits
