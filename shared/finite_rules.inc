FN_NOTE Where a number of a GGUF tensor lies that can be an infinity or a NaN: both CPU loaders are assembled from this, NASM
FN_NOTE (gguf.asm gg_look) and GAS (gguf.s gg_look), with a macro each. Everything else in a block is codes, which are numbers.
FN_NOTE
FN_NOTE A block type: GGUF number, bytes of a block, weights in it, the places of its fp16 numbers in it (twice the same: it has one)
FN_BLOCK 2,  18,  32,  0,   0
FN_BLOCK 3,  20,  32,  0,   2
FN_BLOCK 6,  22,  32,  0,   0
FN_BLOCK 7,  24,  32,  0,   2
FN_BLOCK 8,  34,  32,  0,   0
FN_BLOCK 10, 84,  256, 80,  82
FN_BLOCK 11, 110, 256, 108, 108
FN_BLOCK 12, 144, 256, 0,   2
FN_BLOCK 13, 176, 256, 0,   2
FN_BLOCK 14, 210, 256, 208, 208
FN_BLOCK 16, 66,  256, 0,   0
FN_BLOCK 17, 74,  256, 0,   0
FN_BLOCK 18, 98,  256, 0,   0
FN_BLOCK 19, 50,  256, 0,   0
FN_BLOCK 20, 18,  32,  0,   0
FN_BLOCK 21, 110, 256, 0,   0
FN_BLOCK 22, 82,  256, 0,   0
FN_BLOCK 23, 136, 256, 0,   0
FN_BLOCK 41, 18,  128, 0,   0
FN_BLOCK 42, 18,  64,  0,   0
FN_NOTE
FN_NOTE F32 (0), F16 (1) and BF16 (30): each value, by its exponent. MXFP4 (39): 17 bytes, the first a power of two, 255 a NaN.
FN_NOTE IQ1_M (29): 56 bytes, the fp16 number in the highest four bits of the last four words, the lowest bits first: its exponent
FN_NOTE is ones where the words at 52 and 54 have bits 14 and 15, and 12 to 14.
FN_NOTE NVFP4 (40) has none: its scale 127, which would be a NaN, is read as 0 (docs/EXACT.md, NVFP4 rows)
