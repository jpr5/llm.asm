// pack.inc -- what the pack's functions share (pack.s, fast.s): x0 the constant bank, x1 the call,
// x2 the context, x3 the descriptor.
        .equ    ATF_NOT_PLAIN, ATF_BIAS | ATF_QGATE | ATF_GATE | ATF_PAIRS

        .equ    Q35_STATE, 64
        .equ    XGE_WARPS, 16                   // warps a core holds of a kernel with 90 to 118 registers (xge_warps)
// a launch that asks for more registers than a core has: the card would stop with Xid 13 (enc.s, ops_qmd)
.macro  FITS    regs, threads
  .if ((\regs + 9) & ~7) * (\threads) > 65536
        .error  "more registers than a core has"
  .endif
.endm
.macro  CQ      off, field                      // a pointer from the call
        ldr     x9, [x1, #\field]
        str     x9, [x0, #\off]
.endm
.macro  CD      off, field                      // a number from the call
        ldr     w9, [x1, #\field]
        str     w9, [x0, #\off]
.endm
.macro  OQ      off, field                      // a pointer from the context
        ldr     x9, [x2, #\field]
        str     x9, [x0, #\off]
.endm
.macro  GRID    x, y, z
        str     \x, [x3, #GRID_X]
        strh    \y, [x3, #GRID_Y]
        strh    \z, [x3, #GRID_Z]
.endm
.macro  OA      off, slot                       // an activation from the call: IN, IN2, OUT, A3 ..
        CQ      \off, OPA_\slot\()_VA
.endm
.macro  QNEW    k, split=0, regs=0              // -> x0 = one more launch's slot, or 0
        IMM     w0, KO_\k
  .if \regs
        FITS    \regs, KB_\k
        mov     w1, #\regs
  .else
        FITS    KR_\k, KB_\k
        mov     w1, #KR_\k
  .endif
        IMM     w2, KS_\k
        mov     w3, #KB_\k
        mov     w4, #\split
        mov     w5, #0                          // (fetched ahead: as the graph has it)
        bl      q_new
.endm
.macro  LDB     r                               // FMT_Q8E's row stride: the rows, to 32
        add     \r, \r, #31
        and     \r, \r, #~31
.endm
