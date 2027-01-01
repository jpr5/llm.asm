// sm120.s -- written by gen_sm120.py; do not edit.  Kernels for sm_120 as bytes, and
// the launch descriptor's fields, from 00-engine/kernels/sm86/dense.
        .section .rodata

// hello_kernel.inc: out[thread] = thread * 3 + add; constants 0x160: out (8 bytes), add (4)
        .balign 256
        .globl  k_hello, k_hello_end
k_hello:
        .quad   0x0000000000007919, 0x000e240000002100
        .quad   0x00005800ff027b82, 0x000f640000000800
        .quad   0x0000000000007918, 0x020fe40000000000
        .quad   0x00005900ff037b82, 0x000f640000000800
        .quad   0x0000000000007918, 0x020fe40000000000
        .quad   0x00005a00ff047b82, 0x000f640000000800
        .quad   0x0000000000007918, 0x020fe80000000000
        .quad   0x0000000400067825, 0x001fec00078e0002
        .quad   0x0000000300057824, 0x000fec00078e0004
        .quad   0x0000000506007986, 0x000fec000c1019ff
        .quad   0x000000000000794d, 0x000fea0003800000
        .quad   0xfffffffc00fc7947, 0x000fc0000383ffff
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
k_hello_end:

// the pack's (moe_kernels.inc): 16 bytes a thread; constants 0x160: from (8 bytes), to (8), how many 16 bytes (4)
        .balign 256
        .globl  k_copy16, k_copy16_end
k_copy16:
        .quad   0x0000000000007919, 0x000e240000002100
        .quad   0x0000000000017919, 0x000e640000002500
        .quad   0x00005800ff027b82, 0x000f640000000800
        .quad   0x0000000000007918, 0x020fe20000000000
        .quad   0x00005900ff037b82, 0x000f640000000800
        .quad   0x0000000000007918, 0x020fe20000000000
        .quad   0x00005a00ff047b82, 0x000f640000000800
        .quad   0x0000000000007918, 0x020fe20000000000
        .quad   0x00005b00ff057b82, 0x000f640000000800
        .quad   0x0000000000007918, 0x020fe20000000000
        .quad   0x00005c00ff067b82, 0x000f640000000800
        .quad   0x0000000000007918, 0x020fe40000000000
        .quad   0x0000000000007918, 0x003fec0000000000
        .quad   0x0000010001077824, 0x000fec00078e0000
        .quad   0x000000060700720c, 0x000fda0003f06070
        .quad   0x0000001007027825, 0x000fe200078e0002
        .quad   0x0000001007047825, 0x000fe800078e0004
        .quad   0x000000000000094d, 0x000fea0003800000
        .quad   0x000000ff02087981, 0x000ea4000c1e1d00
        .quad   0x0000000804007986, 0x004fe2000c101dff
        .quad   0x000000000000794d, 0x000fea0003800000
        .quad   0xfffffffc00fc7947, 0x000fc0000383ffff
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
        .quad   0x0000000000007918, 0x000fc00000000000
k_copy16_end:

// from bit (v03_00), to bit (v05_00); width, shift
        .balign 8
        .globl  qmd5_rows, qmd5_rows_end
qmd5_rows:
        .hword  128, 144
        .byte   6, 0        // QMD_GROUP_ID -> QMD_GROUP_ID
        .hword  186, 472
        .byte   1, 0        // INVALIDATE_TEXTURE_HEADER_CACHE -> INVALIDATE_TEXTURE_HEADER_CACHE
        .hword  187, 473
        .byte   1, 0        // INVALIDATE_TEXTURE_SAMPLER_CACHE -> INVALIDATE_TEXTURE_SAMPLER_CACHE
        .hword  188, 474
        .byte   1, 0        // INVALIDATE_TEXTURE_DATA_CACHE -> INVALIDATE_TEXTURE_DATA_CACHE
        .hword  189, 475
        .byte   1, 0        // INVALIDATE_SHADER_DATA_CACHE -> INVALIDATE_SHADER_DATA_CACHE
        .hword  190, 476
        .byte   1, 0        // INVALIDATE_INSTRUCTION_CACHE -> INVALIDATE_INSTRUCTION_CACHE
        .hword  191, 477
        .byte   1, 0        // INVALIDATE_SHADER_CONSTANT_CACHE -> INVALIDATE_SHADER_CONSTANT_CACHE
        .hword  352, 616
        .byte   6, 0        // CWD_REFERENCE_COUNT_ID -> CWD_REFERENCE_COUNT_ID
        .hword  358, 608
        .byte   8, 0        // CWD_REFERENCE_COUNT_DELTA_MINUS_ONE -> CWD_REFERENCE_COUNT_DELTA_MINUS_ONE
        .hword  367, 622
        .byte   1, 0        // CWD_REFERENCE_COUNT_INCR_ENABLE -> CWD_REFERENCE_COUNT_INCR_ENABLE
        .hword  371, 623
        .byte   1, 0        // CWD_REFERENCE_COUNT_DECR_ENABLE -> CWD_REFERENCE_COUNT_DECR_ENABLE
        .hword  368, 624
        .byte   2, 0        // CWD_MEMBAR_TYPE -> CWD_MEMBAR_TYPE
        .hword  378, 456
        .byte   1, 0        // API_VISIBLE_CALL_LIMIT -> API_VISIBLE_CALL_LIMIT
        .hword  382, 457
        .byte   1, 0        // SAMPLER_INDEX -> SAMPLER_INDEX
        .hword  480, 384
        .byte   32, 0        // DEPENDENT_QMD0_POINTER -> DEPENDENT_QMD0_POINTER
        .hword  512, 336
        .byte   1, 0        // DEPENDENT_QMD0_ENABLE -> DEPENDENT_QMD0_ENABLE
        .hword  513, 337
        .byte   3, 0        // DEPENDENT_QMD0_ACTION -> DEPENDENT_QMD0_ACTION
        .hword  516, 340
        .byte   1, 0        // DEPENDENT_QMD0_PREFETCH -> DEPENDENT_QMD0_PREFETCH
        .hword  562, 1163
        .byte   6, 0        // MIN_SM_CONFIG_SHARED_MEM_SIZE -> MIN_SM_CONFIG_SHARED_MEM_SIZE
        .hword  569, 1169
        .byte   6, 0        // MAX_SM_CONFIG_SHARED_MEM_SIZE -> MAX_SM_CONFIG_SHARED_MEM_SIZE
        .hword  657, 1175
        .byte   6, 0        // TARGET_SM_CONFIG_SHARED_MEM_SIZE -> TARGET_SM_CONFIG_SHARED_MEM_SIZE
        .hword  592, 1088
        .byte   16, 0        // CTA_THREAD_DIMENSION0 -> CTA_THREAD_DIMENSION0
        .hword  608, 1104
        .byte   16, 0        // CTA_THREAD_DIMENSION1 -> CTA_THREAD_DIMENSION1
        .hword  763, 1137
        .byte   5, 0        // BARRIER_COUNT -> BARRIER_COUNT
        .hword  1641, 1077
        .byte   9, 0        // PROGRAM_PREFETCH_SIZE -> PROGRAM_PREFETCH_SIZE
        .hword  1650, 1086
        .byte   2, 0        // PROGRAM_PREFETCH_TYPE -> PROGRAM_PREFETCH_TYPE
        .hword  1656, 448
        .byte   8, 0        // SASS_VERSION -> SASS_VERSION
        .hword  624, 1120
        .byte   8, 0        // CTA_THREAD_DIMENSION2 -> CTA_THREAD_DIMENSION2
        .hword  384, 1248
        .byte   32, 0        // CTA_RASTER_WIDTH -> GRID_WIDTH
        .hword  416, 1280
        .byte   16, 0        // CTA_RASTER_HEIGHT -> GRID_HEIGHT
        .hword  448, 1312
        .byte   16, 0        // CTA_RASTER_DEPTH -> GRID_DEPTH
        .hword  648, 1128
        .byte   9, 0        // REGISTER_COUNT_V -> REGISTER_COUNT
        .hword  544, 1152
        .byte   18, 7        // SHARED_MEMORY_SIZE -> SHARED_MEMORY_SIZE_SHIFTED7
        .hword  736, 1184
        .byte   20, 4        // SHADER_LOCAL_MEMORY_LOW_SIZE -> SHADER_LOCAL_MEMORY_LOW_SIZE_SHIFTED4
        .hword  1600, 1200
        .byte   20, 4        // SHADER_LOCAL_MEMORY_HIGH_SIZE -> SHADER_LOCAL_MEMORY_HIGH_SIZE_SHIFTED4
        .hword  256, 1888
        .byte   32, 0        // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED -> PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
        .hword  1632, 1920
        .byte   9, 0        // PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED -> PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED
        .hword  823, 288
        .byte   1, 0        // RELEASE0_ENABLE -> RELEASE_ENABLE(0)
        .hword  830, 289
        .byte   2, 0        // RELEASE0_STRUCTURE_SIZE -> RELEASE_STRUCTURE_SIZE(0)
        .hword  819, 291
        .byte   1, 0        // RELEASE0_MEMBAR_TYPE -> RELEASE_MEMBAR_TYPE(0)
        .hword  826, 292
        .byte   1, 0        // RELEASE0_REDUCTION_ENABLE -> RELEASE_REDUCTION_ENABLE(0)
        .hword  820, 293
        .byte   3, 0        // RELEASE0_REDUCTION_OP -> RELEASE_REDUCTION_OP(0)
        .hword  824, 296
        .byte   2, 0        // RELEASE0_REDUCTION_FORMAT -> RELEASE_REDUCTION_FORMAT(0)
        .hword  829, 300
        .byte   1, 0        // RELEASE0_PAYLOAD64B -> RELEASE_PAYLOAD64B(0)
        .hword  768, 480
        .byte   40, 0        // RELEASE0_ADDRESS -> RELEASE_SEMAPHORE0_ADDR
        .hword  832, 544
        .byte   32, 0        // RELEASE0_PAYLOAD_LOWER -> RELEASE_SEMAPHORE0_PAYLOAD_LOWER
        .hword  864, 576
        .byte   32, 0        // RELEASE0_PAYLOAD_UPPER -> RELEASE_SEMAPHORE0_PAYLOAD_UPPER
        .hword  951, 304
        .byte   1, 0        // RELEASE1_ENABLE -> RELEASE_ENABLE(1)
        .hword  958, 305
        .byte   2, 0        // RELEASE1_STRUCTURE_SIZE -> RELEASE_STRUCTURE_SIZE(1)
        .hword  947, 307
        .byte   1, 0        // RELEASE1_MEMBAR_TYPE -> RELEASE_MEMBAR_TYPE(1)
        .hword  954, 308
        .byte   1, 0        // RELEASE1_REDUCTION_ENABLE -> RELEASE_REDUCTION_ENABLE(1)
        .hword  948, 309
        .byte   3, 0        // RELEASE1_REDUCTION_OP -> RELEASE_REDUCTION_OP(1)
        .hword  952, 312
        .byte   2, 0        // RELEASE1_REDUCTION_FORMAT -> RELEASE_REDUCTION_FORMAT(1)
        .hword  957, 316
        .byte   1, 0        // RELEASE1_PAYLOAD64B -> RELEASE_PAYLOAD64B(1)
        .hword  896, 768
        .byte   40, 0        // RELEASE1_ADDRESS -> RELEASE_SEMAPHORE1_ADDR
        .hword  960, 832
        .byte   32, 0        // RELEASE1_PAYLOAD_LOWER -> RELEASE_SEMAPHORE1_PAYLOAD_LOWER
        .hword  992, 864
        .byte   32, 0        // RELEASE1_PAYLOAD_UPPER -> RELEASE_SEMAPHORE1_PAYLOAD_UPPER
        .hword  1536, 1024
        .byte   49, 4        // PROGRAM_ADDRESS -> PROGRAM_ADDRESS_SHIFTED4
        .hword  640, 1856
        .byte   1, 0        // CONSTANT_BUFFER_VALID(0) -> CONSTANT_BUFFER_VALID
        .hword  1074, 1859
        .byte   1, 0        // CONSTANT_BUFFER_INVALIDATE(0) -> CONSTANT_BUFFER_INVALIDATE
        .hword  1075, 1395
        .byte   13, 0        // CONSTANT_BUFFER_SIZE_SHIFTED4(0) -> CONSTANT_BUFFER_SIZE_SHIFTED4
        .hword  1024, 1344
        .byte   49, 6        // CONSTANT_BUFFER_ADDR(0) -> _SHIFTED6
        .hword  641, 1860
        .byte   1, 0        // CONSTANT_BUFFER_VALID(1) -> CONSTANT_BUFFER_VALID
        .hword  1138, 1863
        .byte   1, 0        // CONSTANT_BUFFER_INVALIDATE(1) -> CONSTANT_BUFFER_INVALIDATE
        .hword  1139, 1459
        .byte   13, 0        // CONSTANT_BUFFER_SIZE_SHIFTED4(1) -> CONSTANT_BUFFER_SIZE_SHIFTED4
        .hword  1088, 1408
        .byte   49, 6        // CONSTANT_BUFFER_ADDR(1) -> _SHIFTED6
        .hword  642, 1864
        .byte   1, 0        // CONSTANT_BUFFER_VALID(2) -> CONSTANT_BUFFER_VALID
        .hword  1202, 1867
        .byte   1, 0        // CONSTANT_BUFFER_INVALIDATE(2) -> CONSTANT_BUFFER_INVALIDATE
        .hword  1203, 1523
        .byte   13, 0        // CONSTANT_BUFFER_SIZE_SHIFTED4(2) -> CONSTANT_BUFFER_SIZE_SHIFTED4
        .hword  1152, 1472
        .byte   49, 6        // CONSTANT_BUFFER_ADDR(2) -> _SHIFTED6
        .hword  643, 1868
        .byte   1, 0        // CONSTANT_BUFFER_VALID(3) -> CONSTANT_BUFFER_VALID
        .hword  1266, 1871
        .byte   1, 0        // CONSTANT_BUFFER_INVALIDATE(3) -> CONSTANT_BUFFER_INVALIDATE
        .hword  1267, 1587
        .byte   13, 0        // CONSTANT_BUFFER_SIZE_SHIFTED4(3) -> CONSTANT_BUFFER_SIZE_SHIFTED4
        .hword  1216, 1536
        .byte   49, 6        // CONSTANT_BUFFER_ADDR(3) -> _SHIFTED6
        .hword  644, 1872
        .byte   1, 0        // CONSTANT_BUFFER_VALID(4) -> CONSTANT_BUFFER_VALID
        .hword  1330, 1875
        .byte   1, 0        // CONSTANT_BUFFER_INVALIDATE(4) -> CONSTANT_BUFFER_INVALIDATE
        .hword  1331, 1651
        .byte   13, 0        // CONSTANT_BUFFER_SIZE_SHIFTED4(4) -> CONSTANT_BUFFER_SIZE_SHIFTED4
        .hword  1280, 1600
        .byte   49, 6        // CONSTANT_BUFFER_ADDR(4) -> _SHIFTED6
        .hword  645, 1876
        .byte   1, 0        // CONSTANT_BUFFER_VALID(5) -> CONSTANT_BUFFER_VALID
        .hword  1394, 1879
        .byte   1, 0        // CONSTANT_BUFFER_INVALIDATE(5) -> CONSTANT_BUFFER_INVALIDATE
        .hword  1395, 1715
        .byte   13, 0        // CONSTANT_BUFFER_SIZE_SHIFTED4(5) -> CONSTANT_BUFFER_SIZE_SHIFTED4
        .hword  1344, 1664
        .byte   49, 6        // CONSTANT_BUFFER_ADDR(5) -> _SHIFTED6
        .hword  646, 1880
        .byte   1, 0        // CONSTANT_BUFFER_VALID(6) -> CONSTANT_BUFFER_VALID
        .hword  1458, 1883
        .byte   1, 0        // CONSTANT_BUFFER_INVALIDATE(6) -> CONSTANT_BUFFER_INVALIDATE
        .hword  1459, 1779
        .byte   13, 0        // CONSTANT_BUFFER_SIZE_SHIFTED4(6) -> CONSTANT_BUFFER_SIZE_SHIFTED4
        .hword  1408, 1728
        .byte   49, 6        // CONSTANT_BUFFER_ADDR(6) -> _SHIFTED6
        .hword  647, 1884
        .byte   1, 0        // CONSTANT_BUFFER_VALID(7) -> CONSTANT_BUFFER_VALID
        .hword  1522, 1887
        .byte   1, 0        // CONSTANT_BUFFER_INVALIDATE(7) -> CONSTANT_BUFFER_INVALIDATE
        .hword  1523, 1843
        .byte   13, 0        // CONSTANT_BUFFER_SIZE_SHIFTED4(7) -> CONSTANT_BUFFER_SIZE_SHIFTED4
        .hword  1472, 1792
        .byte   49, 6        // CONSTANT_BUFFER_ADDR(7) -> _SHIFTED6
qmd5_rows_end:
        .section .note.GNU-stack, "", %progbits
