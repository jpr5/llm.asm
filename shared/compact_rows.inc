CR_NOTE Compact rows: 4-, 5- and 6-bit matrices as fast mode keeps them, in groups of 16 rows. This file is the layout
CR_NOTE for both engines: every line is a macro call that NASM and GAS read (no quotes, no semicolons in a note).
CR_NOTE x86-64: gguf_cr.inc writes them, matmul_cr.inc multiplies. Same bytes in memory on ARM64.
CR_NOTE
CR_NOTE A matrix of M rows (a multiple of 16) of K weights (a multiple of 256) is M / 16 groups, one after the other. A group
CR_NOTE is K / 256 super-blocks of BYTES bytes: a header, then four parts of 64 weights a row. All in lines of 64 bytes, and
CR_NOTE dword r of a line belongs to row r of the group (0 to 15), byte i of it is bits 8 i to 8 i + 7.
CR_NOTE
CR_NOTE A part (weights 64 g to 64 g + 63 of the super-block): 8 lines of nibbles, then EXTRA lines of the bits above them for
CR_NOTE the low nibbles, then EXTRA lines for the high ones.
CR_NOTE Line q of the nibbles, byte i: the low nibble is weight 64 g + 4 q + i, the high one weight 64 g + 32 + 4 q + i.
CR_NOTE EXTRA 1: bit q of byte i is bit 4 of the code whose nibble is in line q, byte i.
CR_NOTE EXTRA 2: line k (0, 1), bits 2 p and 2 p + 1 of byte i: bits 4 and 5 of the code in line 4 k + p, byte i.
CR_NOTE
CR_NOTE A weight is scale times code minus offset, by sub-blocks of 32 weights (Q6_K: of 16).
CR_NOTE CR_C4 (Q4_K) and CR_C5 (Q5_K): header 4 lines. Line 0: fp16 d, fp16 dmin. Line 1, 2: bytes j = 0 to 3 and 4 to 7, the low
CR_NOTE four bits of sc_j and m_j. Line 3: bits 2 j, 2 j + 1 the high ones of sc_j, bits 16 + 2 j, 17 + 2 j those of m_j.
CR_NOTE Weight d sc_j code - dmin m_j.
CR_NOTE CR_C6 (Q6_K): header 5 lines. Line 0 to 3: int8 sc_h, h = 0 to 15, for 16 weights each. Line 4: fp16 d, 16 bits 0.
CR_NOTE Weight d sc_h (code - 32).
CR_NOTE CR_X4 (IQ4_XS): header 2 lines. Line 0: fp16 d, then bits 16 + 2 j, 17 + 2 j the high ones of l_j. Line 1: bits 4 j to
CR_NOTE 4 j + 3 the low ones. Weight d (l_j - 32) (table[code] - 128), the table below.
CR_NOTE CR_N4 (IQ4_NL): header 4 lines. Line h: fp16 d_2h, fp16 d_2h+1, one for each 32 weights. Weight d_j (table[code] - 128).
CR_NOTE Q3_K and IQ3_S go into CR_C6 as they are: d theirs, sc_h = the scale less 32, or 2 scale + 1, code = 32 + the integer
CR_NOTE between -15 and 15 that the file has.
CR_NOTE
CR_NOTE Q5_1 has no super-blocks and K is a multiple of 32: a group is K / 32 blocks. CR_B5: line 0: fp16 d, fp16 m. Then 4 lines
CR_NOTE of nibbles: line q, byte i: the low nibble is weight 4 q + i of the block, the high one weight 16 + 4 q + i. Then a line of
CR_NOTE the fifth bits: bit q of byte i for the low nibble of line q, byte i, bit 4 + q for the high one. Weight d code + m.
CR_NOTE
CR_NOTE The numbers of the kinds are weight types of the engine (x86: LT_WT, matmul_set_wq4). CR_TYPE: kind, type in the file, header
CR_NOTE lines, EXTRA, bytes of a super-block of 16 rows
CR_NUM CR_FIRST,  12
CR_NUM CR_C4,     12
CR_NUM CR_C5,     13
CR_NUM CR_C6,     14
CR_NUM CR_X4,     15
CR_NUM CR_N4,     16
CR_NUM CR_LAST,   16
CR_NUM CR_B5,     17
CR_TYPE CR_C4,    12, 4, 0, 2304
CR_TYPE CR_C5,    13, 4, 1, 2816
CR_TYPE CR_C6,    14, 5, 2, 3392
CR_TYPE CR_X4,    23, 2, 0, 2176
CR_TYPE CR_N4,    20, 4, 0, 2304
CR_NOTE CR_BLOCK: the same for a block of 32 weights
CR_BLOCK CR_B5,   7,  1, 1, 384
CR_NOTE IQ4_XS, IQ4_NL: the value of a code, plus 128
CR_TAB16 1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
