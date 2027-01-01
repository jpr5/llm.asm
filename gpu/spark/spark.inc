// spark.inc -- macros and numbers the DGX Spark client shares (GNU as, ARM64).
// Requests, layouts and classes are NVIDIA's open-gpu-kernel-modules', the
// same from 580.126.09 to 621.73.07; what each step is for: nvrm.s.
        .arch   armv8-a

// --- Linux on ARM64
        .equ    SYS_openat, 56
        .equ    SYS_close, 57
        .equ    SYS_read, 63
        .equ    SYS_write, 64
        .equ    SYS_ioctl, 29
        .equ    SYS_exit_group, 94
        .equ    SYS_setitimer, 103
        .equ    SYS_mmap, 222
        .equ    SYS_mprotect, 226
        .equ    O_RDWR_CLOEXEC, 0x80002
        .equ    MAP_SHARED, 1
        .equ    MAP_FIXED_NOREPLACE, 0x100000

// --- requests to the kernel driver (/dev/nvidiactl, /dev/nvidia0)
        .equ    NV_CARD_INFO, 0xd20046c8        // nv_ioctl_card_info_t[64], 72 bytes each
        .equ    NV_REGISTER_FD, 0xc00446c9
        .equ    NV_RM_CONTROL, 0xc020462a       // NVOS54_PARAMETERS
        .equ    NV_RM_ALLOC, 0xc020462b         // NVOS21_PARAMETERS
        .equ    NV_RM_MAP_MEMORY, 0xc038464e    // nv_ioctl_nvos33_parameters_with_fd
        .equ    NV_RM_MAP_MEMORY_DMA, 0xc0404657 // NVOS46_PARAMETERS
// --- requests to its memory half (/dev/nvidia-uvm)
        .equ    UVM_INITIALIZE, 0x30000001
        .equ    UVM_MM_INITIALIZE, 0x4b
        .equ    UVM_REGISTER_GPU, 0x25
        .equ    UVM_REGISTER_GPU_VASPACE, 0x19
        .equ    UVM_REGISTER_CHANNEL, 0x1b
        .equ    UVM_CREATE_EXTERNAL_RANGE, 0x49
        .equ    UVM_MAP_EXTERNAL_ALLOCATION, 0x21

        .equ    NV_ERR_INVALID_ARGUMENT, 0x1f
        .equ    E_SYSTEM, 0x80000000            // g_err: this bit and an errno, else a status of the driver's

// --- the GPU's addresses (the CPU maps the same memory at the same address)
        .ifndef VA_BASE                         // (a test that looks for addresses among a launch's numbers has them elsewhere)
        .equ    VA_BASE, 0x1000000000           // 64 GiB: under the 40 bits a semaphore's address has
        .endif
        .equ    LOCAL_WINDOW_HI, 0x7293         // 0x7293_0000_0000 and 0x7294_0000_0000
        .equ    SHARED_WINDOW_HI, 0x7294

        .equ    PIECE_LEAST, 64 << 20           // how small the pieces get when pages of 2 MiB are short, and how many refusals
        .equ    REFUSALS, 64                    // a program takes before it goes on with small pages alone
        .equ    MEM_PIECE, 2 << 30              // the most that one request to the driver asks for (nvrm.s, "Large buffers")

// --- the queue: 1,024 entries, then its two pointers (USERD)
        .equ    RING_ENTRIES, 1024
        .equ    RING_USERD, 0x10000
        .equ    RING_BYTES, 0x20000
        .equ    USERD_GPGET, 136
        .equ    USERD_GPPUT, 140
        .equ    DOORBELL, 0x90

// --- launch descriptor (QMD)
        .equ    QMD3_BYTES, 256                 // written as v03_00, launched as v05_00
        .equ    QMD5_BYTES, 384
        .equ    QMD_REL_STAMP, 1 << 23          // release: four words, the GPU's time (ns) in the last two
        .equ    HOW_HUGE, 1                     // g_mem_how: buffers of 2 MiB and more in pages of 2 MiB
        .equ    HOW_L2, 2                       // in the GPU's L2 cache, coherent with the CPU (where the driver says so)
        .equ    HOW_NEW, 8                      // (gpu/arm64: in fast mode the x86-64 engine's kernels and tiles alone, fast.s; in exact mode what a dense Qwen takes anyway, new120_rows.inc)
        .equ    HOW_FAST, 3                     // both: memory for the CPU and the GPU
        .equ    HOW_ROUND, 16                   // (gpu/arm64: fast mode, which may round as it likes, in place of exact mode)
        .equ    HOW_OWN, 32                     // with both: what mem_new gives in pages of 2 MiB is the GPU's own (nvrm.s, "The GPU's own memory")
        .equ    HOW_ENGINE, HOW_FAST + HOW_OWN  // the engine's way
        .equ    HOW_NEXT, 64                    // (gpu/arm64: in fast mode, a prompt's attention with att.asm's kernels, its delta rule 32 tokens at a time, without HOW_INT8;
                                                // Qwen's mixtures, under test: that attention, k_fx_q80, and Qwen4's other matrices in 8 bits, cards.s)
        .equ    HOW_INT8, 128                   // (gpu/arm64: in fast mode, a prompt's matrices in 8 bits, fast.s)
        .equ    HOW_BEFORE, 512                 // (gpu/arm64: the dense Qwens as before December 28, 2026: without HOW_NEXT, HOW_INT8 and k_x_attn_p, which they take by themselves; gpt-oss's fast mode without its own programs, moe.s)
        .equ    HOW_FEW6, 1024                  // (gpu/arm64: under test in fast mode, a prompt's Q6_K matrices of 1,024 rows or fewer in 16 bits, fast.s)
        .equ    HOW_AHEAD, 256                  // (gpu/arm64: under test, Nemotron's experts' rows fetched ahead into the L2 cache, moe.s)
        .equ    HOW_KEEP, 4096                  // (gpu/arm64: the Q8_0 rows of a mixture's Q5_K, Q6_K and IQ4_XS experts kept beside the model: under test in exact mode, in fast mode by itself on a DGX Spark, moe.s)
        .equ    HOW_EXPERTS, 8192               // (gpu/arm64: under test in fast mode, own programs for a prompt's experts in Q4_K and Q5_K, of Gemma 4 and Qwen3.5 and 3.6, moe.s)
        .equ    HOW_LONG, 16384                 // (gpu/arm64: under test, a mixture's prompt in chunks of up to 2,048 tokens, main.s)
        .equ    HOW_FEW, 32768                  // (gpu/arm64: under test in fast mode, a mixture's own programs for prompts of 16 to 127 tokens too, cards.s)
        .equ    HOW_ONE, 65536                  // (gpu/arm64: a written token of Qwen's mixtures, by itself on a DGX Spark: matrices in even shares of the rows, gate and up in one launch, cards.s)
        .equ    HOW_LANES, 131072               // (gpu/arm64: two branches of a layer side by side for a written token of Qwen's mixtures, by itself on a DGX Spark, rec.s)
        .equ    HOW_TILES, 262144               // (gpu/arm64: a prompt of Qwen's mixtures, by itself on a DGX Spark: the router, alpha, beta and the 8-bit rows by kernels that read a row once for many products, moe.s)
        .equ    HOW_LOOK, 524288                // (gpu/arm64: under test, a prompt's rows are looked at before the last layer: is one not finite?  look_cards.inc, prog_nv.inc finite)
        .equ    HOW_LIGHT, 4                    // (gpu/arm64: between launches a barrier for the GPU alone)
        .equ    QMD_REL0_FLAGS, 0xa0880000      // release: two words, 64 bits, with a system barrier

.macro  la      r, sym
        adrp    \r, \sym
        add     \r, \r, :lo12:\sym
.endm
.macro  ldg     r, sym                          // load a global; the register's width is the variable's
        adrp    x16, \sym
        ldr     \r, [x16, :lo12:\sym]
.endm
.macro  stg     r, sym
        adrp    x16, \sym
        str     \r, [x16, :lo12:\sym]
.endm
.macro  mov32   r, v
        movz    \r, #((\v) & 0xffff)
        movk    \r, #(((\v) >> 16) & 0xffff), lsl #16
.endm
.macro  str_of  r, text:vararg                  // the address of a string
        .pushsection .rodata.str, "a"
9998:   .asciz  \text
        .popsection
        adrp    \r, 9998b
        add     \r, \r, :lo12:9998b
.endm
.macro  os      n
        mov     x8, #\n
        bl      sys_call
.endm
.macro  step    text:vararg                     // what comes next, for the log and for a failure's report
        str_of  x0, \text
        bl      step_is
.endm
.macro  puts    text:vararg
        str_of  x0, \text
        bl      out_str
.endm
.macro  enter   bytes=0                         // x19-x26 and a frame of BYTES at sp
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
  .if \bytes
        sub     sp, sp, #((\bytes) + 15) & ~15
  .endif
.endm
.macro  leave
        mov     sp, x29
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
.endm
// a method's header: COUNT words for METHOD on, on subchannel SUBC
.macro  pm      cur, subc, method, count
        mov32   w9, ((2 << 28) | ((\count) << 16) | ((\subc) << 13) | ((\method) >> 2))
        str     w9, [\cur], #4
.endm
.macro  pw      cur, value
        mov32   w9, (\value)
        str     w9, [\cur], #4
.endm
.macro  pr      cur, r
        str     \r, [\cur], #4
.endm
