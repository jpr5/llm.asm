// spread.inc: the model's memory on every node where the kernel refuses the
// memory policy (loader.s, Linux; shared/numa.inc has the x86-64 one).
// Docker's default rights leave set_mempolicy out, and the loader's thread then
// puts the whole model on its own node.  Moving that thread is allowed: it goes
// to a CPU of each node in turn and touches that node's share of the pages
// first, 64 KB in turn (every page size goes into that), on small pages.

        .equ    NUMA_STRIPE_SHIFT,  16
        .equ    NUMA_MIN,           12 << 20    // the weights, not the loader's buffers (8 MB, never all in use)
        .equ    NUMA_MADVISE,       233         // include/uapi/asm-generic/unistd.h
        .equ    NUMA_SETAFFINITY,   122
        .equ    NUMA_NOHUGEPAGE,    15          // include/uapi/asm-generic/mman-common.h
        .equ    NS_CPUS,            96          // frame: the thread's CPUs
        .equ    NS_ONE,             NS_CPUS + CPUMASK_BYTES     // ... one of them
        .equ    NS_FRAME,           NS_ONE + CPUMASK_BYTES

// numa_map(x0 bytes): sys_mmap_anon for the model.  Where the kernel refused the
// policy the memory is mapped shared: its automatic balancing
// (kernel.numa_balancing) leaves that alone, and it moves private pages to the
// loader's node after a second
        .type numa_map, %function
numa_map:
        ADDR    x9, numa_refused
        ldr     x9, [x9]
        cbz     x9, 2f
        cmp     x0, #NUMA_MIN
        b.hi    3f
2:
        b       sys_mmap_anon
3:
        mov     x10, x0
        mov     x1, x0
        mov     x0, #0
        mov     x2, #PROT_RW
        mov     x3, #0x21                       // MAP_SHARED | MAP_ANONYMOUS
        mov     x4, #-1
        mov     x5, #0
        mov     x8, #SYS_mmap
        svc     #0
        cmn     x0, #4096
        b.hi    1f
        ret
1:
        mov     x0, x10
        b       sys_mmap_anon
        .size numa_map, . - numa_map

// numa_spread(x0 new memory, x1 bytes): nothing where the policy holds
        .type numa_spread, %function
numa_spread:
        ADDR    x9, numa_refused
        ldr     x9, [x9]
        cbz     x9, 9f
        cmp     x1, #NUMA_MIN
        b.hi    1f
9:
        ret
1:
        sub     sp, sp, #NS_FRAME
        stp     x29, x30, [sp]
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0
        add     x20, x0, x1                     // end
        ADDR    x9, numa_nodes
        ldr     x21, [x9]                       // nodes online
        mov     x2, #NUMA_NOHUGEPAGE
        mov     x8, #NUMA_MADVISE
        svc     #0
        mov     x22, #0                         // how many
        mov     x9, x21
2:
        sub     x10, x9, #1
        add     x22, x22, #1
        ands    x9, x9, x10
        b.ne    2b
        add     x9, sp, #NS_CPUS
        mov     x10, #CPUMASK_BYTES
3:
        stp     xzr, xzr, [x9], #16
        subs    x10, x10, #16
        b.ne    3b
        mov     x0, #0
        mov     x1, #CPUMASK_BYTES
        add     x2, sp, #NS_CPUS
        mov     x8, #SYS_sched_getaffinity
        svc     #0
        tbnz    x0, #63, 9f
        mov     x23, #0                         // node
        mov     x24, #0                         // its place among the online ones
4:
        lsr     x9, x21, x23
        tbz     x9, #0, 8f
        mov     x0, x23
        add     x1, sp, #NS_CPUS
        bl      numa_cpu
        tbnz    x0, #63, 7f                     // none of its CPUs is ours
        add     x9, sp, #NS_ONE
        mov     x10, #CPUMASK_BYTES
5:
        stp     xzr, xzr, [x9], #16
        subs    x10, x10, #16
        b.ne    5b
        add     x2, sp, #NS_ONE
        lsr     x9, x0, #6
        mov     x10, #1
        lsl     x10, x10, x0
        str     x10, [x2, x9, lsl #3]
        mov     x0, #0
        mov     x1, #CPUMASK_BYTES
        mov     x8, #NUMA_SETAFFINITY           // there before the call returns
        svc     #0
        tbnz    x0, #63, 7f
        lsr     x25, x19, #NUMA_STRIPE_SHIFT
        add     x25, x25, x24
        lsl     x25, x25, #NUMA_STRIPE_SHIFT    // this node's first stripe
        lsl     x26, x22, #NUMA_STRIPE_SHIFT    // from one to the next
6:
        cmp     x25, x20
        b.hs    7f
        add     x10, x25, #(1 << NUMA_STRIPE_SHIFT)
        cmp     x10, x20
        csel    x10, x10, x20, lo
        cmp     x25, x19
        csel    x9, x25, x19, hs
61:
        strb    wzr, [x9]
        add     x9, x9, #4096
        cmp     x9, x10
        b.lo    61b
        add     x25, x25, x26
        b       6b
7:
        add     x24, x24, #1
8:
        add     x23, x23, #1
        cmp     x23, #64
        b.lo    4b
        mov     x0, #0
        mov     x1, #CPUMASK_BYTES
        add     x2, sp, #NS_CPUS
        mov     x8, #NUMA_SETAFFINITY
        svc     #0
9:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp]
        add     sp, sp, #NS_FRAME
        ret
        .size numa_spread, . - numa_spread

// int64 numa_cpu(x0 node 0..63, x1 CPU mask of CPUMASK_BYTES): the first CPU of the
// node that is in the mask, or -1
        .type numa_cpu, %function
numa_cpu:
        stp     x29, x30, [sp, #-304]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x1
        add     x9, sp, #32                     // the path, then the list
        ADDR    x10, numa_dir
        bl      numa_text
        mov     x11, #10
        udiv    x12, x0, x11
        msub    x11, x12, x11, x0
        cbz     x12, 1f
        add     w12, w12, #'0'
        strb    w12, [x9], #1
1:
        add     w11, w11, #'0'
        strb    w11, [x9], #1
        ADDR    x10, numa_cpus
        bl      numa_text
        strb    wzr, [x9]
        add     x0, sp, #32
        bl      sys_openat_ro
        tbnz    x0, #63, 8f
        mov     x20, x0
        add     x1, sp, #32
        mov     x2, #255
        mov     x8, #SYS_read
        svc     #0
        add     x9, sp, #32
        cmp     x0, #0
        csel    x10, x0, xzr, gt
        strb    wzr, [x9, x10]
        mov     x0, x20
        bl      sys_close
        add     x9, sp, #32
2:
        bl      numa_num                        // -> x10; x12: digits
        cbz     x12, 8f
        mov     x14, x10                        // first
        ldrb    w11, [x9]
        cmp     w11, #'-'
        b.ne    3f
        add     x9, x9, #1
        bl      numa_num
        cbz     x12, 8f
3:                                              // x14 .. x10
        cmp     x14, x10
        b.hi    4f
        cmp     x14, #(CPUMASK_BYTES * 8)
        b.hs    8f
        lsr     x11, x14, #6
        ldr     x11, [x19, x11, lsl #3]
        lsr     x11, x11, x14
        tbnz    x11, #0, 7f
        add     x14, x14, #1
        b       3b
4:
        ldrb    w11, [x9], #1
        cmp     w11, #','
        b.eq    2b
8:
        mov     x14, #-1
7:
        mov     x0, x14
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #304
        ret
        .size numa_cpu, . - numa_cpu

numa_text:                                      // the text at x10 to x9, without its end
        ldrb    w11, [x10], #1
        cbz     w11, 1f
        strb    w11, [x9], #1
        b       numa_text
1:
        ret
numa_num:                                       // the number at x9 -> x10, x12 its digits
        mov     x10, #0
        mov     x12, #0
1:
        ldrb    w11, [x9]
        sub     w11, w11, #'0'
        cmp     w11, #9
        b.hi    2f
        add     x10, x10, x10, lsl #2
        add     x10, x11, x10, lsl #1
        add     x9, x9, #1
        add     x12, x12, #1
        b       1b
2:
        ret

        .section .rodata
numa_dir:       .asciz "/sys/devices/system/node/node"
numa_cpus:      .asciz "/cpulist"
        .bss
        .balign 8
numa_nodes:     .skip 8                         // the nodes to spread over while a model loads, or 0
numa_refused:   .skip 8                         // 1: the kernel refused the policy (after numa_nodes)
        .text
