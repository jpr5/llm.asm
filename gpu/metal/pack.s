// ============================================================================
// gpu/metal/pack.s -- TIE's Metal kernel pack: one table, op x weight type x
// input form x rows -> pipeline and argument writer (gpu/metal/kernels.metal
// holds the kernels). The op runtime (opsrt.s) takes the first row whose op,
// weight type, form of A0, rows and mode match. Every weight type's layout
// is the GGUF file's own: kernels read the blocks where they lie.
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

.macro ROW op, wt, fin, fout, cond, kernel, flags, args
        .long   \op, \wt, \fin, \fout, PM_FAST, \cond, \kernel, \flags
        .quad   \args, 0
.endm
// exact mode's rows (kernels_exact.metal; docs/EXACT.md), and rows whose
// kernels keep the contract in both modes (integer compares, a copy)
.macro EROW op, wt, fin, fout, cond, kernel, flags, args
        .long   \op, \wt, \fin, \fout, PM_EXACT, \cond, \kernel, \flags
        .quad   \args, 0
.endm
.macro BROW op, wt, fin, fout, cond, kernel, flags, args
        .long   \op, \wt, \fin, \fout, (PM_FAST | PM_EXACT), \cond, \kernel, \flags
        .quad   \args, 0
.endm

        .section __DATA,__const
        .p2align 3
        .globl pack_rows, pack_rows_end
pack_rows:
        // fam.h's attention: all families in fast mode but gpt-oss and Qwen4 (one token: ROPE_KV is done by the attention)
        ROW  OP_ROPE_KV,    WT_ANY, FMT_F32,   FMT_MROPE, PC_ONE,  -1,       PF_FAM, 0
        ROW  OP_ROPE_KV,    WT_ANY, FMT_F32,   FMT_MH,    PC_MANY, K_FROPE,  PF_FAM, args_fam
        ROW  OP_ATTENTION,  WT_ANY, FMT_MROPE, FMT_F32,   PC_ONE,  K_FATTN,  PF_FAM, args_famd
        ROW  OP_ATTENTION,  WT_ANY, FMT_MH,    FMT_F32,   PC_MANY, K_FFA,    PF_FAM, args_fam
        EROW OP_ROPE_KV,    WT_ANY, FMT_F32,   FMT_F32,   PC_ANY,  K_FXROPE, PF_FAM, args_fam
        EROW OP_ATTENTION,  WT_ANY, FMT_F32,   FMT_Q8E,   PC_ANY,  K_FXATTN, PF_FAM, args_fam
        // gpt-oss: biases, heads of 64, a window, sinks
        ROW  OP_ROPE_KV,    WT_ANY, FMT_F32, FMT_MH,  PC_ANY,  K_OROPE, PF_OSS, args_orope
        ROW  OP_ATTENTION,  WT_ANY, FMT_MH,  FMT_MH,  PC_ONE,  K_OATTN, PF_OSS, args_oattn
        ROW  OP_ATTENTION,  WT_ANY, FMT_MH,  FMT_F32, PC_MANY, K_OFA,   PF_OSS, args_oattn
        EROW OP_ROPE_KV,    WT_ANY, FMT_F32, FMT_F32, PC_ANY,  K_XOROPE, PF_OSS, args_orope
        EROW OP_ATTENTION,  WT_ANY, FMT_F32, FMT_Q8E, PC_ANY,  K_XOATTN, PF_OSS, args_xoattn
        ROW  OP_ADD_BIAS,   WT_ANY, FMT_F32, FMT_F32, PC_ONE,  K_OBIAS1, PF_SSQN, args_obias
        BROW OP_ADD_BIAS,   WT_ANY, FMT_F32, FMT_F32, PC_ANY,  K_OBIAS, 0, args_obias
.if STEERING
        BROW OP_STEER,      WT_ANY, (FMT_F32 | FMT_MADD), FMT_F32, PC_ANY, K_XSTEER, PF_FOLD, args_steer
.endif
        // Qwen3.5 (the qwen35 program): the DeltaNet steps and the gated
        // attention in kernels_exact.metal, f32 rows; exact mode: the
        // contract's decay and RoPE (the writers), FMT_Q8E rows into the
        // matrix products
        BROW OP_ROPE_KV,    WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_X35ROPE, PF_Q35, args_x35rope
        ROW  OP_ATTENTION,  WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_X35ATTN, PF_Q35, args_x35attn
        EROW OP_ATTENTION,  WT_ANY, FMT_F32, FMT_Q8E, PC_ANY, K_X35ATTN, PF_Q35, args_x35attn
        BROW OP_CONV_L2,    WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_X35CONV, 0, args_x35conv
        BROW OP_DELTA,      WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_X35DELTA, 0, args_x35delta
        ROW  OP_GATED_NORM, WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_DGNORM, 0, args_x35gn
        EROW OP_GATED_NORM, WT_ANY, FMT_F32, FMT_Q8E, PC_ANY, K_X35GN, 0, args_x35gn
        // mixture of experts, exact mode (kernels_exact.metal xm_*, xg_add)
        EROW OP_MOE_ROUTE, WT_ANY, FMT_Q8E, FMT_F32, PC_ANY, K_XMROUTE, 0, args_xmroute
        EROW OP_MOE_GLU,   WT_ANY, FMT_Q8E, FMT_F32, PC_ANY, K_XMGU, 0, args_xmglu
        EROW OP_GATE_ADD,  WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_XGADD, 0, args_xgadd
        // mixture of experts (kernels.metal), fast mode
        ROW OP_MOE_ROUTE, WT_ANY, (FMT_F32 | FMT_MH | FMT_MNORM), FMT_F32, PC_ANY, K_MOE_ROUTE, 0, args_moeroute
        ROW OP_MOE_GLU,   WT_ANY, (FMT_F32 | FMT_MH | FMT_MNORM), FMT_F32, PC_ANY, K_MOE_GU, PF_SSQN, args_moeglu
        ROW OP_GATE_ADD,  WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_GATE_ADD, PF_SSQN, args_gateadd
        // Qwen4 (the qwen4 program), exact mode: the fast rows' writers with the
        // exact kernels (xremap); a MATMUL, MOE_ROUTE, MOE_GLU of f32 rows
        EROW OP_HC_PRE,    WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_HC_PRE, 0, args_xhcpre
        EROW OP_HC_ACT,    WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_HC_ACT, 0, args_xhcact
        EROW OP_HC_MIX,    WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_HC_MIX, 0, args_xhcmix
        EROW OP_HC_ADD,    WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_HC_ADD, 0, args_xhcadd
        EROW OP_PLE_ROWS,  WT_ANY, 0,       FMT_F32, PC_ANY, K_PLE_ROWS, 0, args_xplerows
        EROW OP_PLE_MIX,   WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_PLE_GATE, 0, args_xplemix
        EROW OP_QSA_INDEX, WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_QSA_PREP, 0, args_xqsa
        EROW OP_MOE_ROUTE, WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_XMROUTE, 0, args_xmroute
        EROW OP_MOE_GLU,   WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_XMGU, 0, args_xmgluf
        EROW OP_MATMUL,    WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_XQUANT, 0, args_xmvf
        // Qwen4 (the qwen4 program): hyper-connections and the PLE table, fast mode
        ROW OP_HC_PRE,    WT_ANY, FMT_F32, FMT_F32, PC_ANY,  K_HC_PRE, 0, args_hcpre
        ROW OP_HC_ACT,    WT_ANY, FMT_F32, FMT_F32, PC_ANY,  K_HC_ACT, 0, args_hcact
        ROW OP_HC_MIX,    WT_ANY, FMT_F32, FMT_F32, PC_ONE,  K_HC_MIX, 0, args_hcmix
        ROW OP_HC_MIX,    WT_ANY, FMT_F32, FMT_MH,  PC_MANY, K_HC_MIX, 0, args_hcmix
        ROW OP_HC_ADD,    WT_ANY, FMT_F32, FMT_F32, PC_ANY,  K_HC_ADD, 0, args_hcadd
        ROW OP_PLE_ROWS,  WT_ANY, 0,       FMT_F32, PC_ANY,  K_PLE_ROWS, 0, args_plerows
        ROW OP_PLE_MIX,   WT_ANY, FMT_F32, FMT_F32, PC_ANY,  K_PLE_GATE, 0, args_plemix
        ROW OP_QSA_INDEX, WT_ANY, FMT_F32, FMT_F32, PC_ANY,  K_QSA_PREP, 0, args_qsa
        ROW OP_MATMUL,    WT_BF16, FMT_F32, FMT_F32, PC_ONE,  (K_MV + 5), 0, args_mv
        ROW OP_MATMUL,    WT_BF16, FMT_MH,  FMT_F32, PC_MANY, K_MM_BF16, PF_ADDT, args_mm
        ROW OP_MATMUL,    WT_BF16, FMT_F32, FMT_F32, PC_MANY, K_MMF_BF16, PF_ADDT, args_mm
        ROW OP_MATMUL,    WT_F32, FMT_F32, FMT_F32, PC_MANY, K_MMF_F32, 0, args_mmf32
        ROW OP_MATMUL,    WT_F32, (FMT_F32 | FMT_MH | FMT_MNORM), FMT_F32, PC_ANY, K_MF32, 0, args_mf32
        ROW OP_EMBED,     WT_ANY, 0, FMT_F32, PC_ONE,  K_EMBED, PF_SSQ, args_embed
        ROW OP_EMBED,     WT_ANY, 0, FMT_F32, PC_MANY, K_EMBED, 0, args_embed
        ROW OP_NORM,      WT_ANY, FMT_F32, FMT_MNORM, PC_ONE, -1, PF_NEEDSSQ, 0
        ROW OP_NORM,      WT_ANY, FMT_F32, FMT_F32, PC_ONE, K_NORM, 0, args_norm
        ROW OP_NORM,      WT_ANY, FMT_MADD, FMT_F32, PC_ONE, K_NORM, 0, args_norm      // a head norm over a prompt's last row (no last_row first)
        ROW OP_NORM,      WT_ANY, (FMT_F32 | FMT_MADD), FMT_MH, PC_MANY, K_NORM, PF_FOLD, args_norm
        ROW OP_MATMUL,    WT_Q4_K, FMT_F32,   FMT_F32, PC_ONE, (K_MV + 0), PF_RESID, args_mv
        ROW OP_MATMUL,    WT_Q4_K, FMT_MH,    FMT_F32, PC_ONE, (K_MV_H + 0), PF_RESID, args_mv
        ROW OP_MATMUL,    WT_Q4_K, FMT_MNORM, FMT_F32, PC_ONE, (K_MV_H + 0), 0, args_mvn
        ROW OP_MATMUL,    WT_Q5_K, FMT_F32,   FMT_F32, PC_ONE, (K_MV + 1), PF_RESID, args_mv
        ROW OP_MATMUL,    WT_Q5_K, FMT_MH,    FMT_F32, PC_ONE, (K_MV_H + 1), PF_RESID, args_mv
        ROW OP_MATMUL,    WT_Q5_K, FMT_MNORM, FMT_F32, PC_ONE, (K_MV_H + 1), 0, args_mvn
        ROW OP_MATMUL,    WT_Q6_K, FMT_F32,   FMT_F32, PC_ONE, (K_MV + 2), PF_RESID, args_mv
        ROW OP_MATMUL,    WT_Q6_K, FMT_MH,    FMT_F32, PC_ONE, (K_MV_H + 2), PF_RESID, args_mv
        ROW OP_MATMUL,    WT_Q6_K, FMT_MNORM, FMT_F32, PC_ONE, (K_MV_H + 2), 0, args_mvn
        ROW OP_MATMUL,    WT_Q8_0, FMT_F32,   FMT_F32, PC_ONE, (K_MV + 3), PF_RESID, args_mv
        ROW OP_MATMUL,    WT_Q8_0, FMT_MH,    FMT_F32, PC_ONE, (K_MV_H + 3), PF_RESID, args_mv
        ROW OP_MATMUL,    WT_Q8_0, FMT_MNORM, FMT_F32, PC_ONE, (K_MV_H + 3), 0, args_mvn
        ROW OP_MATMUL,    WT_REST, FMT_F32,   FMT_F32, PC_ONE, (K_MV + 4), PF_RESID, args_mv
        ROW OP_MATMUL,    WT_REST, FMT_MH,    FMT_F32, PC_ONE, (K_MV_H + 4), PF_RESID, args_mv
        ROW OP_MATMUL,    WT_REST, FMT_MNORM, FMT_F32, PC_ONE, (K_MV_H + 4), 0, args_mvn
        ROW OP_MATMUL,    WT_REST, FMT_MH,  FMT_F32, PC_MANY, K_MM_REST,  PF_ADDT, args_mm
        ROW OP_MATMUL,    WT_REST, FMT_F32, FMT_F32, PC_MANY, K_MMF_REST, PF_ADDT, args_mm
        ROW OP_MATMUL,    WT_Q4_K, FMT_MH,  FMT_F32, PC_MANY, K_MM_Q4K,  PF_ADDT, args_mm
        ROW OP_MATMUL,    WT_Q4_K, FMT_F32, FMT_F32, PC_MANY, K_MMF_Q4K, PF_ADDT, args_mm
        ROW OP_MATMUL,    WT_Q6_K, FMT_MH,  FMT_F32, PC_MANY, K_MM_Q6K,  PF_ADDT, args_mm
        ROW OP_MATMUL,    WT_Q6_K, FMT_F32, FMT_F32, PC_MANY, K_MMF_Q6K, PF_ADDT, args_mm
        ROW OP_MATMUL,    WT_Q5_K, FMT_MH,  FMT_F32, PC_MANY, K_MM_Q5K,  PF_ADDT, args_mm
        ROW OP_MATMUL,    WT_Q5_K, FMT_F32, FMT_F32, PC_MANY, K_MMF_Q5K, PF_ADDT, args_mm
        ROW OP_MATMUL,    WT_Q8_0, FMT_MH,  FMT_F32, PC_MANY, K_MM_Q80,  PF_ADDT, args_mm
        ROW OP_MATMUL,    WT_Q8_0, FMT_F32, FMT_F32, PC_MANY, K_MMF_Q80, PF_ADDT, args_mm
        ROW OP_SWIGLU,    WT_ANY, FMT_F32, FMT_F32, PC_ONE, K_RSWI1, 0, args_swi1
        // Gemma 4, Muse Glimmer, Granite (rows.h)
        ROW OP_GEGLU,     WT_ANY, FMT_F32, FMT_F32, PC_ONE, K_RGEG1, 0, args_swi1
        ROW OP_GEGLU,     WT_ANY, FMT_F32, FMT_MH, PC_MANY, K_RGEGLU, 0, args_swi
        ROW OP_SCALE,     WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_RSCALE, PF_SSQN, args_rowel
        ROW OP_SOFTCAP,   WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_RCAP, 0, args_rowel
        ROW OP_NORM_ADD,  WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_RNADD, PF_SSQN, args_normadd
        ROW OP_NORM_MUL,  WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_RNMUL, PF_SSQN, args_rownorm
        ROW OP_NORM_MIX,  WT_ANY, FMT_F32, FMT_MH,  PC_ANY, K_RNMIX, PF_A345, args_normmix
        ROW OP_PLE_IN,    WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_RPLEIN, 0, args_plein
        ROW OP_PLE_GATE,  WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_RPLEGATE, 0, args_plegate
        EROW OP_PLE_IN,   WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_XRPLEIN, 0, args_plein
        EROW OP_PLE_GATE, WT_ANY, FMT_F32, FMT_Q8E, PC_ANY, K_XRPLEGATE, 0, args_plegate
        EROW OP_GEGLU,    WT_ANY, FMT_F32, FMT_Q8E, PC_ANY, K_XRGEGLU, 0, args_xswiglu
        EROW OP_SCALE,    WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_XRSCALE, 0, args_rowel
        EROW OP_SOFTCAP,  WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_XRCAP, 0, args_rowel
        EROW OP_NORM_ADD, WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_XRNADD, 0, args_rownorm
        EROW OP_NORM_MUL, WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_XRNMUL, 0, args_rownorm
        ROW OP_SWIGLU,    WT_ANY, FMT_F32, FMT_MH, PC_MANY, K_SWIGLU, 0, args_swi
        // Nemotron 3: the Mamba-2 mixer (ssm.s), relu(x)^2
        ROW OP_CONV_SSM,  WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_SCONV, 0, args_ssmconv
        ROW OP_SSM_SCAN,  WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_SSCAN, 0, args_ssmscan
        ROW OP_SSM_NORM,  WT_ANY, FMT_F32, FMT_MH,  PC_ANY, K_SNORM, 0, args_ssmnorm
        ROW OP_RELU2,     WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_RRELU2, 0, args_rowel
        EROW OP_CONV_SSM, WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_XSCONV, 0, args_ssmconv
        EROW OP_SSM_SCAN, WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_XSSCAN, 0, args_ssmscan
        EROW OP_SSM_NORM, WT_ANY, FMT_F32, FMT_Q8E, PC_ANY, K_XSNORM, 0, args_ssmnorm
        EROW OP_RELU2,    WT_ANY, FMT_F32, FMT_Q8E, PC_ANY, K_XRRELU2, 0, args_xswiglu
        EROW OP_ADDTO,    WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_XRADDTO, 0, args_rowel
        BROW OP_FINITE,   WT_ANY, (FMT_F32 | FMT_MADD), FMT_F32, PC_ANY, K_FINITE, 0, args_finite
        BROW OP_ARGMAX,   WT_ANY, FMT_F32, FMT_F32, PC_ANY, K_ARGMAX, 0, args_argmax
        BROW OP_LAST_ROW, WT_ANY, (FMT_F32 | FMT_MADD), FMT_F32, PC_ANY, K_LASTROW, PF_SSQ, args_last
        // exact mode: f32 activations, FMT_Q8E into every matrix product, the
        // f32 KV cache (the program's EXACT); prompt rows of a layer's Q6_K
        // matrices and of Q4_K q / k beside a Q6_K v are those matrices' Q8_0
        // rows, made in the kernels from the file's blocks (OPA_XCV)
        EROW OP_EMBED,     WT_ANY,  0,       FMT_F32, PC_ANY, K_XEMBED,  0, args_xembed
        EROW OP_NORM,      WT_ANY,  FMT_F32, FMT_F32, PC_ANY, K_NORM,    PF_DRAFT, args_norm     // (the guessing layer norms a normed row, and joins two)
        BROW OP_HC_CAT,    WT_ANY,  FMT_F32, FMT_F32, PC_ANY, K_HCCAT,   0, args_hccat
        EROW OP_NORM,      WT_ANY,  FMT_F32, FMT_Q8E, PC_ANY, K_XNORM,   0, args_xnorm
        EROW OP_MATMUL,    WT_Q4_K, FMT_Q8E, FMT_F32, PC_ANY, K_XMV_Q4K, 0, args_xmv
        EROW OP_MATMUL,    WT_Q6_K, FMT_Q8E, FMT_F32, PC_ANY, K_XMV_Q6K, 0, args_xmv
        EROW OP_MATMUL,    WT_Q8_0, FMT_Q8E, FMT_F32, PC_ANY, K_XMV_Q80, 0, args_xmv
        EROW OP_MATMUL,    WT_Q5_K, FMT_Q8E, FMT_F32, PC_ANY, K_XMV_Q80, 0, args_xmv      // its Q8_0 rows (float route)
        EROW OP_MATMUL,    WT_REST, FMT_Q8E, FMT_F32, PC_ANY, K_XMV_Q80, 0, args_xmv      // ... types_exact.h's
        EROW OP_MATMUL,    WT_F32,  FMT_Q8E, FMT_F32, PC_ANY, K_X35AB,   0, args_xmv      // Qwen3.5's alpha / beta only
        EROW OP_ROPE_KV,   WT_ANY,  FMT_F32, FMT_F32, PC_ANY, K_XROPE,   0, args_xrope
        EROW OP_ATTENTION, WT_ANY,  FMT_F32, FMT_Q8E, PC_ANY, K_XATTN,   0, args_xattn
        EROW OP_SWIGLU,    WT_ANY,  FMT_F32, FMT_Q8E, PC_ANY, K_XSWIGLU, 0, args_xswiglu
pack_rows_end:

        .text
        .p2align 2

// rowbytes(w0 = type, x1 = K) -> x0 bytes per row of a weight matrix
        .globl rowbytes
rowbytes:
        LADR    x2, whole_types                 // (gguf.s) {type, a block's values, its bytes}
1:      ldp     w3, w4, [x2], #12
        cmp     w3, w0
        b.eq    2f
        cmn     w3, #1
        b.ne    1b
        mov     x0, #0
        ret
2:      ldur    w3, [x2, #-4]
        udiv    x0, x1, x4
        mul     x0, x0, x3
        ret

// Every argument writer: x0 = OPA, x1 = run context, x2 = row, x3 = launch
// descriptors (up to eight of LD_SIZE) -> x0 launches filled.

// common entry: x19 OPA, x20 ctx, x21 row, x22 descriptor, x23 its arguments
.macro AW_ENTER
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        add     x23, x3, #LD_ARGS
        ldr     w0, [x21, #PE_KERNEL]
        str     w0, [x22, #LD_KERNEL]
        str     wzr, [x22, #LD_TGM]
        mov     w0, #1
        str     w0, [x22, #LD_GY]
.endm
.macro AW_LEAVE n
        mov     x0, #\n
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
.endm
// \xd = record of the handle in OPA slot \slot
.macro AREC xd, slot
        ldr     w0, [x19, #\slot]
        bl      ops_actrec
        mov     \xd, x0
.endm

// XNSRC: an input's f32 rows and the RMSNorm behind them, as x / g / eps / ldx
// of the argument block: a FMT_Q8E input's norm (args_xnorm keeps its source,
// weight and eps in the record), or f32 rows as they are (g = 0)
.macro XNSRC slot, ox, og, oe, ol
        AREC    x24, \slot
        ldr     w0, [x24, #AR_FMT]
        cmp     w0, #FMT_F32
        b.ne    .Lxn\@
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #\ox]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #\ol]
        str     xzr, [x23, #\og]
        str     wzr, [x23, #\oe]
        b       .Lxe\@
.Lxn\@:
        ldr     x0, [x24, #AR_W]
        str     x0, [x23, #\og]
        ldr     w0, [x24, #AR_EPS]
        str     w0, [x23, #\oe]
        ldr     w0, [x24, #AR_SRC]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        str     x1, [x23, #\ox]
        ldr     w1, [x0, #AR_LD]
        str     w1, [x23, #\ol]
.Lxe\@:
.endm

// stacked(): MvArgs / MmArgs fields w1, w2, b1, b2 at x23 + \o (MV_W1 /
// MM_W1): rows [M0, M0 + M1) from W1, the rest from W2; one matrix: b1 = b2 = M
.macro STACKED o
        ldr     w0, [x19, #OPA_M]
        mov     w1, w0
        mov     w2, w0
        ldr     x3, [x19, #OPA_W1]
        cbz     x3, 1f
        ldr     w1, [x19, #OPA_M0]
        ldr     w4, [x19, #OPA_M1]
        add     w2, w1, w4
1:      ldr     x3, [x19, #OPA_W1]
        ldr     x4, [x19, #OPA_W2]
        stp     x3, x4, [x23, #\o]
        stp     w1, w2, [x23, #(\o + 16)]
.endm

args_embed:
        AW_ENTER
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #EA_W]
        ldr     x0, [x20, #OC_IDS]
        str     x0, [x23, #EA_IDS]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #EA_Y]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #EA_DIM]
        ldr     w0, [x19, #OPA_WT]
        str     w0, [x23, #EA_TYPE]
        ldr     w0, [x19, #OPA_WSTRIDE]
        str     w0, [x23, #EA_LDW]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #EA_N]
        str     w0, [x22, #LD_GX]
        ldr     w1, [x21, #PE_FLAGS]
        mov     x0, #0
        tst     w1, #PF_SSQ
        b.eq    1f
        ldr     x0, [x24, #AR_SSQ]
1:      str     x0, [x23, #EA_SSQ]
        mov     w0, #EA_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// NORM: rows of IN (the last of the chunk's B with NRF_LAST) -> OUT; folds a
// pending `+ t` (written back unless only the last row is taken)
args_norm:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #NA_X]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #NA_LDX]
        mov     w3, #0                          // first row
        ldr     w1, [x19, #NRA_FLAGS]
        tst     w1, #NRF_LAST
        b.eq    1f
        ldr     w3, [x20, #OC_B]
        sub     w3, w3, #1
1:      str     w3, [x23, #NA_ROW0]
        mov     x0, #0
        mov     w2, #0
        ldr     w1, [x24, #AR_FMT]
        cmp     w1, #FMT_MADD
        b.ne    2f
        ldr     w0, [x24, #AR_SRC]
        bl      ops_actrec
        ldr     x0, [x0, #AR_OFF]
        mov     w2, #2
        ldr     w3, [x23, #NA_ROW0]
        cbz     w3, 2f
        mov     w2, #6                          // t added, x not written back
2:      str     x0, [x23, #NA_T]
        str     w2, [x23, #NA_FLAGS]
        AREC    x24, OPA_OUT
        ldr     w4, [x24, #AR_LD]
        ldr     w2, [x23, #NA_FLAGS]
        ldr     w1, [x21, #PE_OUT]
        cmp     w1, #FMT_MH
        b.ne    3f
        orr     w2, w2, #1
        lsl     w4, w4, #1                      // half rows: in halfs
3:      str     w2, [x23, #NA_FLAGS]
        str     w4, [x23, #NA_LDY]
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #NA_Y]
        ldr     x0, [x19, #NRA_W]
        str     x0, [x23, #NA_W]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #NA_N]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #NA_ROWS]
        str     w0, [x22, #LD_GX]
        ldr     w0, [x19, #NRA_EPS]
        str     w0, [x23, #NA_EPS]
        mov     w0, #NA_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// norm_first(x19 = the call, x22 = a launch) -> x23 = IN's record: the launch makes IN's deferred norm, as half values in
// its own row
norm_first:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     w0, [x19, #OPA_IN]
        bl      ops_actrec
        mov     x23, x0
        ldr     w0, [x23, #AR_SRC]
        bl      ops_actrec
        add     x9, x22, #LD_ARGS
        ldr     x1, [x0, #AR_OFF]
        str     x1, [x9, #NA_X]
        str     x1, [x9, #NA_T]
        ldr     w1, [x0, #AR_LD]
        str     w1, [x9, #NA_LDX]
        ldr     x1, [x23, #AR_OFF]
        str     x1, [x9, #NA_Y]
        ldr     w1, [x23, #AR_LD]
        lsl     w1, w1, #1
        str     w1, [x9, #NA_LDY]
        ldr     x1, [x23, #AR_W]
        str     x1, [x9, #NA_W]
        ldr     w1, [x19, #OPA_K]
        str     w1, [x9, #NA_N]
        mov     w1, #1
        str     w1, [x9, #NA_ROWS]
        str     w1, [x9, #NA_FLAGS]             // y in half
        str     w1, [x22, #LD_GX]
        str     w1, [x22, #LD_GY]
        ldr     w1, [x23, #AR_EPS]
        str     w1, [x9, #NA_EPS]
        str     wzr, [x9, #NA_ROW0]
        mov     w1, #K_NORM
        str     w1, [x22, #LD_KERNEL]
        str     wzr, [x22, #LD_TGM]
        mov     w1, #NA_SIZE
        str     w1, [x22, #LD_BYTES]
        mov     w1, #256
        str     w1, [x22, #LD_TPT]
        ldp     x29, x30, [sp], #16
        ret

// one token's product of a deferred norm: the normed row first, as half values, in the activation's own row, then the
// product, which reads that row.  (A product that makes the norm itself reads x, the norm's weights and the partial sums of
// x^2 in f32 for every four rows: more bytes than these have.)
args_mvn:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        bl      norm_first
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        add     x3, x22, #LD_SIZE
        bl      args_mv
        ldr     x1, [x23, #AR_OFF]
        str     x1, [x22, #(LD_SIZE + LD_ARGS + MV_X)]
        mov     w1, #FMT_MH                     // (and so do all that read it after this one)
        str     w1, [x23, #AR_FMT]
        mov     x0, #2
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

args_mv:
        AW_ENTER
        ldr     w0, [x19, #OPA_WT]
        str     w0, [x23, #MV_TYPE]
        ldr     x1, [x19, #OPA_W1]              // Q5_0 has kernels that know it (gate | up: fuse.s wants types.h's, and passes with
        LDRG    x9, dr_on                       // guesses the ones that take several tokens)
        orr     x1, x1, x9
        cmp     w0, #WT_Q5_0
        ccmp    x1, #0, #0, eq
        b.ne    10f
        ldr     w0, [x22, #LD_KERNEL]
        cmp     w0, #(K_MV_H + 4)
        mov     w0, #K_MV_Q50
        cinc    w0, w0, eq
        str     w0, [x22, #LD_KERNEL]
10:
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #MV_W]
        ldr     w0, [x19, #OPA_M]
        str     w0, [x23, #MV_M]
        mov     w1, #MV_NR                      // a threadgroup every NR rows
        str     w1, [x20, #OC_MVNR]
        add     w0, w0, #(MV_NR - 1)
        udiv    w0, w0, w1
        str     w0, [x22, #LD_GX]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #MV_K]
        ldr     w0, [x19, #OPA_WSTRIDE]
        str     w0, [x23, #MV_LDW]
        ldr     w0, [x19, #OPA_WT]              // what its simdgroups share a row's columns out in
        mov     x1, #32
        bl      rowbytes
        mov     w1, #32
        cbnz    w0, 11f
        ldr     w0, [x19, #OPA_WT]              // (a block of 256)
        mov     x1, #256
        bl      rowbytes
        mov     w1, #256
11:     str     w1, [x23, #MV_GW]
        str     w0, [x23, #MV_GB]
        ldr     w0, [x19, #OPA_K]
        udiv    w0, w0, w1
        str     w0, [x23, #MV_NG]
        mov     w1, #1                          // (1, 2 or 4 simdgroups)
        mov     w2, #2
        cmp     w0, #2
        csel    w1, w2, w1, hs
        mov     w2, #4
        cmp     w0, #4
        csel    w0, w2, w1, hs
        lsl     w0, w0, #5
        str     w0, [x22, #LD_TPT]
        STACKED MV_W1
        AREC    x24, OPA_IN                     // (a deferred norm: args_mvn puts the row's place here)
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MV_X]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MV_Y]
        mov     w1, #0
        ldr     w0, [x19, #OPA_ADD]
        cbz     w0, 4f
        mov     w1, #10                         // y += W x, and the partial sums of y^2
        ldr     x0, [x24, #AR_SSQ]
        str     x0, [x23, #MV_SSQ]
4:      str     w1, [x23, #MV_FLAGS]
        mov     w0, #MV_SIZE
        str     w0, [x22, #LD_BYTES]
        AW_LEAVE 1

args_mm:
        ldr     w9, [x0, #OPA_K]                // (a tile takes 64 values of a row at a time)
        tst     w9, #63
        b.eq    1f
        LADR    x0, s_mm64
        b       die
1:      AW_ENTER
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #MM_W]
        STACKED MM_W1
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MM_X]
        ldr     w0, [x24, #AR_LD]               // row stride: half rows in halfs
        ldr     w1, [x24, #AR_FMT]
        cmp     w1, #FMT_MH
        b.ne    1f
        lsl     w0, w0, #1
1:      str     w0, [x23, #MM_LDX]
        ldr     w0, [x19, #OPA_ADD]             // ADD: the product goes to t
        cbz     w0, 2f
        ldr     w0, [x20, #OC_T]
        bl      ops_actrec
        b       3f
2:      ldr     w0, [x19, #OPA_OUT]
        bl      ops_actrec
3:      ldr     x1, [x0, #AR_OFF]
        str     x1, [x23, #MM_Y]
        ldr     w1, [x0, #AR_LD]
        str     w1, [x23, #MM_LDY]
        ldr     w0, [x19, #OPA_M]
        str     w0, [x23, #MM_M]
        add     w1, w0, #63
        lsr     w1, w1, #6
        str     w1, [x22, #LD_GY]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #MM_K]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #MM_B]
        add     w1, w0, #127
        lsr     w1, w1, #7
        str     w1, [x22, #LD_GX]
        str     wzr, [x23, #MM_FLAGS]
        ldr     w0, [x19, #OPA_WT]
        str     w0, [x23, #MM_TYPE]
        ldr     w0, [x19, #OPA_WSTRIDE]
        str     w0, [x23, #MM_LDW]
        mov     w0, #MM_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #128
        str     w0, [x22, #LD_TPT]
        mov     w0, #(64 * 64 * 2)
        str     w0, [x22, #LD_TGM]
        AW_LEAVE 1

// one token: silu(IN) * IN2 (GEGLU: gelu), f32, into OUT (may be IN's own row)
args_swi1:
        AW_ENTER
        bl      args_swi_as
        ldr     w0, [x19, #OPA_M]
        add     w0, w0, #1023
        lsr     w0, w0, #10
        str     w0, [x22, #LD_GX]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// prompt rows: h = half(silu(IN) * IN2) into OUT (may be IN's own rows)
args_swi:
        AW_ENTER
        bl      args_swi_as
        AW_LEAVE 1
args_swi_as:                                    // (x19 .. x23 as AW_ENTER leaves them)
        stp     x29, x30, [sp, #-16]!
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #SW_G]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #SW_LDG]
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #SW_U]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #SW_H]
        ldr     w0, [x24, #AR_LD]
        lsl     w0, w0, #1
        str     w0, [x23, #SW_LDH]
        ldr     w0, [x19, #OPA_M]
        str     w0, [x23, #SW_N]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #SW_ROWS]
        str     w0, [x22, #LD_GX]
        mov     w0, #SW_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #1024
        str     w0, [x22, #LD_TPT]
        ldp     x29, x30, [sp], #16
        ret

// two launches: k_argmax1, a threadgroup per AM_SPAN logits -> (value,
// index) pairs in the scratch; k_argmax, one threadgroup, over the pairs
args_argmax:
        AW_ENTER
        mov     w0, #K_ARGMAX1
        str     w0, [x22, #LD_KERNEL]
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #A1_X]
        ldr     x0, [x20, #OC_SCRATCH]
        str     x0, [x23, #A1_PART]
        ldr     w0, [x19, #OPA_M]
        str     w0, [x23, #A1_N]
        add     w0, w0, #(AM_SPAN - 1)
        lsr     w0, w0, #11
        str     w0, [x22, #LD_GX]
        mov     w0, #A1_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        add     x9, x22, #LD_SIZE
        add     x10, x9, #LD_ARGS
        mov     w0, #K_ARGMAX
        str     w0, [x9, #LD_KERNEL]
        str     wzr, [x9, #LD_TGM]
        mov     w0, #1
        str     w0, [x9, #LD_GX]
        str     w0, [x9, #LD_GY]
        ldr     x0, [x20, #OC_SCRATCH]
        str     x0, [x10, #AM_X]
        ldr     x0, [x20, #OC_STATE]
        str     x0, [x10, #AM_TOK]
        ldr     x0, [x20, #OC_OUTS]
        str     x0, [x10, #AM_OUTS]
        ldr     w0, [x22, #LD_GX]               // the pairs
        str     w0, [x10, #AM_N]
        ldr     w0, [x20, #OC_STEP]
        str     w0, [x10, #AM_STEP]
        mov     w0, #AM_SIZE
        str     w0, [x9, #LD_BYTES]
        mov     w0, #256
        str     w0, [x9, #LD_TPT]
        AW_LEAVE 2

// the last of the chunk's B rows of IN (+ t when it still owes it) -> OUT
args_last:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #LA_X]
        mov     x0, #0
        mov     w2, #0
        ldr     w1, [x24, #AR_FMT]
        cmp     w1, #FMT_MADD
        b.ne    1f
        ldr     w0, [x24, #AR_SRC]
        bl      ops_actrec
        ldr     x0, [x0, #AR_OFF]
        mov     w2, #1
1:      str     x0, [x23, #LA_T]
        str     w2, [x23, #LA_ADD]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #LA_Y]
        ldr     x0, [x24, #AR_SSQ]
        str     x0, [x23, #LA_SSQ]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #LA_N]
        ldr     w0, [x20, #OC_B]
        sub     w0, w0, #1
        str     w0, [x23, #LA_ROW]
        mov     w0, #1
        str     w0, [x22, #LD_GX]
        mov     w0, #LA_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// FINITE: IN's rows (+ t when it still owes it), a threadgroup each
args_finite:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #FI_X]
        ldr     w0, [x24, #AR_LD]               // (the whole row: Qwen4's has several streams)
        str     w0, [x23, #FI_N]
        str     w0, [x23, #FI_LDX]
        str     xzr, [x23, #FI_T]
        stp     wzr, wzr, [x23, #FI_LDT]
        ldr     w1, [x24, #AR_FMT]
        cmp     w1, #FMT_MADD
        b.ne    1f
        ldr     w0, [x24, #AR_SRC]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        str     x1, [x23, #FI_T]
        ldr     w1, [x0, #AR_LD]
        mov     w2, #1
        stp     w1, w2, [x23, #FI_LDT]
1:      ldr     x0, [x20, #OC_STATE]
        add     x0, x0, #ST_BAD
        str     x0, [x23, #FI_S]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x22, #LD_GX]
        mov     w0, #FI_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// ---- exact mode's argument writers -------------------------------------------
// EMBED: Q8_0 rows, or those that the CPU loaders make of the file's type
args_xembed:
        AW_ENTER
        ldr     w0, [x19, #OPA_WT]
        ldr     w1, [x19, #OPA_XCV]             // a Q4_K row as it is (the program's word)
        cmp     w0, #WT_Q4_K
        ccmp    w1, #1, #0, eq
        mov     w1, #0x100
        csel    w1, w1, wzr, eq
        orr     w0, w0, w1
        str     w0, [x23, #XE_TYPE]
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #XE_W]
        ldr     x0, [x20, #OC_IDS]
        str     x0, [x23, #XE_IDS]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XE_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XE_LDY]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #XE_DIM]
        ldr     w0, [x19, #OPA_WSTRIDE]
        str     w0, [x23, #XE_LDW]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x22, #LD_GX]
        mov     w0, #XE_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// NORM -> FMT_Q8E rows (the last of B with NRF_LAST)
args_xnorm:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        ldr     w1, [x24, #AR_LD]
        str     w1, [x23, #XN_LDX]
        ldr     w2, [x19, #NRA_FLAGS]
        tst     w2, #NRF_LAST
        b.eq    1f
        ldr     w2, [x20, #OC_B]
        sub     w2, w2, #1
        umull   x2, w2, w1
        add     x0, x0, x2, lsl #2
1:      str     x0, [x23, #XN_X]
        AREC    x24, OPA_OUT
        ldr     w0, [x19, #OPA_IN]              // OUT's record keeps the norm (x35_ab reads it)
        str     w0, [x24, #AR_SRC]
        ldr     x0, [x19, #NRA_W]
        str     x0, [x24, #AR_W]
        ldr     w0, [x19, #NRA_EPS]
        str     w0, [x24, #AR_EPS]
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XN_Y]
        ldr     w0, [x24, #AR_LD]
        lsl     w0, w0, #2
        str     w0, [x23, #XN_LDY]
        ldr     x0, [x19, #NRA_W]
        str     x0, [x23, #XN_W]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #XN_N]
        ldr     w0, [x19, #NRA_EPS]
        str     w0, [x23, #XN_EPS]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #XN_ROWS]
        str     w0, [x22, #LD_GX]
        mov     w0, #XN_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #1024
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// MATMUL from FMT_Q8E rows: kx_mv_* (one token) or kx_mm_* (tiles of XM_TB);
// OPA_XCV 4 (a Q4_K q / k read as its Q8_0 rows) and a Q5_K matrix (always
// its Q8_0 rows, flags 8) take the Q8_0 kernel. Qwen3.5's alpha (the MATMUL
// with A3; FFN_GLU's has none, prog.s) and the beta after it, of any type: f32
// dots (x35_ab), as the CPU engines keep those matrices
args_xmv:
        ldr     w10, [x0, #OPA_IN]
        add     w10, w10, #1
        adrp    x12, g_abin@PAGE
        ldr     x11, [x12, g_abin@PAGEOFF]
        str     xzr, [x12, g_abin@PAGEOFF]
        ldr     w9, [x0, #OPA_A3]
        add     w9, w9, #1
        cmp     w9, #1
        b.hi    1f
        cmp     x10, x11
        b.eq    args_x35ab
        b       2f
1:      str     x10, [x12, g_abin@PAGEOFF]
        b       args_x35ab
2:      ldr     w9, [x0, #OPA_WT]               // (the CPU engines make 8-bit rows of the others)
        cbnz    w9, 3f
        ldr     w9, [x0, #OPA_XCV]              // ... as here where the program says so
        cbnz    w9, 3f
        LADR    x0, s_xf32
        b       die
3:      AW_ENTER
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #XM_W]
        ldr     w0, [x19, #OPA_M]
        str     w0, [x23, #XM_M]
        add     w1, w0, #(XM_ROWS - 1)
        lsr     w1, w1, #4
        str     w1, [x22, #LD_GX]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #XM_K]
        ldr     w0, [x19, #OPA_WSTRIDE]
        str     w0, [x23, #XM_LDW]
        STACKED XM_W1
        ldr     w1, [x19, #OPA_XCV]
        ldr     w0, [x19, #OPA_WT]
        cmp     w0, #WT_Q5_K
        b.ne    51f
        orr     w1, w1, #8
51:     cmp     w0, #31                         // a type of types_exact.h: flags 32, the type above bit 8
        b.hs    52f
        mov     w2, #WT_REST_LO
        movk    w2, #WT_REST_HI, lsl #16
        lsr     w2, w2, w0
        tbz     w2, #0, 52f
        lsl     w1, w0, #8
        orr     w1, w1, #32
52:     cmp     w0, #0                          // F32: the same (type 0)
        mov     w2, #32
        csel    w1, w2, w1, eq
        ldr     w0, [x19, #OPA_ADD]
        cmp     w0, #0
        cset    w0, ne
        orr     w0, w0, w1
        str     w0, [x23, #XM_FLAGS]
        ldr     w2, [x22, #LD_KERNEL]
        tst     w1, #60
        b.eq    1f
        mov     w2, #K_XMV_Q80
1:      ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #XM_B]
        mov     w1, #1
        cmp     w0, #1
        b.eq    2f
        mov     w3, #K_XT_Q80                   // the tensor units: XT_NR rows x XT_NT tokens
        cmp     w2, #K_XMV_Q80
        b.eq    11f
        mov     w3, #K_XT_Q4K
        cmp     w2, #K_XMV_Q4K
        b.eq    11f
        mov     w3, #K_XT_Q6K
        ldr     w4, [x23, #XM_FLAGS]
        tst     w4, #2
        b.ne    11f
        add     w2, w2, #3                      // kx_mm_*: XM_TB tokens a threadgroup
        add     w1, w0, #(XM_TB - 1)
        lsr     w1, w1, #3
        b       3f
11:     mov     w2, w3
        add     w1, w0, #(XT_NT - 1)            // groups x: tokens, y: rows
        lsr     w1, w1, #XT_NTL
        str     w1, [x22, #LD_GX]
        ldr     w1, [x23, #XM_M]
        add     w1, w1, #(XT_NR - 1)
        lsr     w1, w1, #6
        mov     w0, #XT_TH
        b       4f
2:      ldr     w0, [x23, #XM_M]                // one token: a simdgroup a row, XV_NSG a group
        add     w0, w0, #3
        lsr     w0, w0, #2
        str     w0, [x22, #LD_GX]
        ldr     w3, [x23, #XM_FLAGS]            // the file's Q4_K / Q6_K rows: 16 rows a group
        tst     w3, #6
        b.ne    21f
        cmp     w2, #K_XMV_Q80
        b.eq    21f
        sub     w2, w2, #K_XMV_Q4K
        add     w2, w2, #K_XG_Q4K
        ldr     w0, [x23, #XM_M]
        add     w0, w0, #15
        lsr     w0, w0, #4
        str     w0, [x22, #LD_GX]
21:     mov     w0, #128
        b       4f
3:      mov     w0, #64
4:      str     w0, [x22, #LD_TPT]
        str     w2, [x22, #LD_KERNEL]
        str     w1, [x22, #LD_GY]
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XM_X]
        ldr     w0, [x24, #AR_LD]
        lsl     w0, w0, #2
        str     w0, [x23, #XM_LDX]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XM_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XM_LDY]
        mov     w0, #XM_SIZE
        str     w0, [x22, #LD_BYTES]
        AW_LEAVE 1

// a MATMUL with F32 rows in fast mode (Qwen3.5's alpha and beta): a threadgroup per row
args_mmf32:                                     // (the tiles where they fit)
        ldp     w9, w10, [x0, #OPA_M]
        orr     w9, w9, w10
        tst     w9, #63
        b.eq    args_mm
args_mf32:
        AW_ENTER
        mov     w0, #K_MF32
        str     w0, [x22, #LD_KERNEL]
        ldr     w0, [x19, #OPA_ADD]
        cbnz    w0, 9f
        ldr     w0, [x19, #OPA_WT2]
        ldr     w1, [x19, #OPA_M1]
        orr     w0, w0, w1
        cbnz    w0, 9f
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #MF_W]
        ldr     w0, [x19, #OPA_M]
        str     w0, [x23, #MF_M]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MF_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #MF_LDY]
        ldr     w0, [x19, #OPA_IN]
        add     x1, x23, #MF_IN
        ldr     w2, [x19, #OPA_K]
        bl      moe_in
        ldr     w0, [x19, #OPA_M]
        add     w0, w0, #7
        lsr     w0, w0, #3
        str     w0, [x22, #LD_GX]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x22, #LD_GY]
        mov     w0, #MF_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1
9:      LADR    x0, s_nof32
        b       die

// Qwen3.5's alpha / beta in exact mode: a threadgroup per row, the norm of
// the layer's input again (IN's record: its source, weight and eps)
args_x35ab:
        AW_ENTER
        XNSRC   OPA_IN, X35B_X, X35B_G, X35B_EPS, X35B_LDX
        ldr     w0, [x19, #OPA_WT]              // the file's F32 rows, or the f32 rows that the loader makes of the others
        str     w0, [x23, #X35B_WT]
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #X35B_W]
        ldr     w0, [x19, #OPA_WSTRIDE]
        str     w0, [x23, #X35B_LDW]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #X35B_K]
        ldr     w0, [x19, #OPA_M]
        str     w0, [x23, #X35B_M]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #X35B_B]
        str     w0, [x22, #LD_GX]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35B_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35B_LDY]
        mov     w0, #K_X35AB
        str     w0, [x22, #LD_KERNEL]
        mov     w0, #X35B_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// xkv(x0 = OPA) -> w0 cache positions of the f32 cache; dies on a shape the
// kernels do not take (head dim 128, q/k norms)
xkv:
        ldr     w1, [x0, #ATA_HDIM]
        cmp     w1, #128
        b.ne    1f
        ldr     w1, [x0, #ATA_FLAGS]
        tst     w1, #ATF_QKNORM
        b.eq    1f
        ldr     w2, [x0, #ATA_KVSTRIDE]
        lsr     w0, w2, #9                      // / (128 * 4)
        ret
1:      LADR    x0, s_xatt
        b       die

// ROPE_KV: q/k norm and RoPE in place (the host's tables), K and V to the f32 cache
args_xrope:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XR_QKV]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XR_LD]
        ldp     x0, x1, [x19, #ATA_QNORM]
        stp     x0, x1, [x23, #XR_QN]
        ldp     x0, x1, [x19, #ATA_KCACHE]
        stp     x0, x1, [x23, #XR_KC]
        LDRG    x0, prog_xcs
        str     x0, [x23, #XR_CS]
        ldr     w0, [x20, #OC_SP]
        str     w0, [x23, #XR_SP]
        ldp     w0, w1, [x19, #ATA_NH]
        stp     w0, w1, [x23, #XR_NH]
        mov     x0, x19
        bl      xkv
        str     w0, [x23, #XR_CTX]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #XR_B]
        str     w0, [x22, #LD_GX]
        ldr     w0, [x19, #ATA_EPS]
        str     w0, [x23, #XR_EPS]
        mov     w0, #XR_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #128
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// ATTENTION: a threadgroup per (query head, token), the output as FMT_Q8E
args_xattn:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XA_Q]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XA_LDQ]
        ldp     x0, x1, [x19, #ATA_KCACHE]
        stp     x0, x1, [x23, #XA_KC]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XA_O]
        ldr     w0, [x24, #AR_LD]
        lsl     w0, w0, #2
        str     w0, [x23, #XA_LDO]
        ldr     w0, [x20, #OC_SP]
        str     w0, [x23, #XA_SP]
        ldp     w0, w1, [x19, #ATA_NH]
        stp     w0, w1, [x23, #XA_NH]
        udiv    w2, w0, w1                      // G: query heads a kv head; a threadgroup
        LADR    x3, g_m                         // (past 327,680 positions four heads' chunks have no room)
        ldr     x3, [x3, #M_CTX]
        mov     w4, #0x50000
        cmp     x3, x4
        csinc   w2, w2, wzr, ls
        mov     w3, #K_XATTN                    // takes GQ of them, 128 threads each: 4, 2
        mov     w5, #4                          // or 1, the largest dividing G (Qwen3-14B:
        tst     w2, #3                          // G = 5)
        b.eq    1f
        mov     w3, #K_XATTN2
        mov     w5, #2
        tst     w2, #1
        b.eq    1f
        mov     w3, #K_XATTN1
        mov     w5, #1
1:      str     w3, [x22, #LD_KERNEL]
        mov     w2, w5
        udiv    w0, w0, w2
        str     w0, [x22, #LD_GX]
        CHUNKTG w2
2:      lsl     w2, w2, #7
        str     w2, [x22, #LD_TPT]
        mov     x0, x19
        bl      xkv
        str     w0, [x23, #XA_CTX]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x22, #LD_GY]
        mov     w0, #XA_SIZE
        str     w0, [x22, #LD_BYTES]
        AW_LEAVE 1

// SWIGLU -> FMT_Q8E rows over the gate's (in place)
args_xswiglu:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XS_G]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XS_LDG]
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XS_U]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XS_H]
        ldr     w0, [x24, #AR_LD]
        lsl     w0, w0, #2
        str     w0, [x23, #XS_LDH]
        ldr     w0, [x19, #OPA_M]
        mov     w1, #52416
        cmp     w0, w1
        b.ls    1f
        LADR    x0, s_xglu
        bl      die
1:      str     w0, [x23, #XS_N]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #XS_ROWS]
        str     w0, [x22, #LD_GX]
        mov     w0, #XS_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #1024
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// ---- Qwen3.5 -------------------------------------------------------------------
.macro DLT_MANY no                              // go on in fast mode with eight rows or more, else to `no`
        LDRG    x1, ops_mode
        tbnz    x1, #1, \no
        ldr     w1, [x20, #OC_ROWS]
        cmp     w1, #8
        b.lo    \no
.endm
.macro DLT_ONE no                               // go on in fast mode with one row, else to `no`
        LDRG    x1, ops_mode
        tbnz    x1, #1, \no
        ldr     w1, [x20, #OC_ROWS]
        cmp     w1, #1
        b.ne    \no
.endm
// CONV_L2: the conv + SiLU (a thread per channel), then the q / k L2 norms
args_x35conv:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35C_X]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35C_LDX]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35C_Q]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35C_LDQ]
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35C_K]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35C_LDK]
        AREC    x24, OPA_A3
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35C_V]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35C_LDV]
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #X35C_W]
        ldr     x0, [x19, #CVA_STATE]
        str     x0, [x23, #X35C_ST]
        LDRG    x0, g_st_to
        str     x0, [x23, #X35C_TO]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #X35C_B]
        ldr     w1, [x19, #OPA_M]
        str     w1, [x23, #X35C_C]
        add     w1, w1, #255
        lsr     w1, w1, #8
        str     w1, [x22, #LD_GX]
        ldr     w0, [x19, #CVA_NQK]
        str     w0, [x23, #X35C_NQK]
        ldr     w1, [x19, #CVA_DK]
        mul     w1, w0, w1
        str     w1, [x23, #X35C_KD]
        ldr     w1, [x19, #CVA_EPS]
        str     w1, [x23, #X35C_EPS]
        ldr     w1, [x20, #OC_SP]
        str     w1, [x23, #X35C_SP]
        DLT_ONE 4f                              // one token in fast mode: all of it in one launch
        mov     w1, #K_DCONV1
        str     w1, [x22, #LD_KERNEL]
        ldr     w1, [x23, #X35C_C]
        lsr     w1, w1, #7
        str     w1, [x22, #LD_GX]
        mov     w1, #X35C_SIZE
        str     w1, [x22, #LD_BYTES]
        mov     w1, #32
        str     w1, [x22, #LD_TPT]
        AW_LEAVE 1
4:      DLT_MANY 2f
        ldp     w2, w3, [x23, #X35C_C]          // a prompt in fast mode (delta.h): a simdgroup per (128 channels, row)
        lsr     w2, w2, #7
        mov     w3, #K_DCONV
        str     w3, [x22, #LD_KERNEL]
        str     w2, [x22, #LD_GX]
        ldr     w3, [x20, #OC_ROWS]
        add     w3, w3, #7
        lsr     w3, w3, #3
        str     w3, [x22, #LD_GY]
2:      mov     w1, #X35C_SIZE
        str     w1, [x22, #LD_BYTES]
        mov     w1, #256
        str     w1, [x22, #LD_TPT]
        add     x9, x22, #LD_SIZE               // the L2 norms: a simdgroup per (head, row)
        add     x10, x9, #LD_ARGS
        mov     x11, #0
1:      ldr     x12, [x23, x11]
        str     x12, [x10, x11]
        add     x11, x11, #8
        cmp     x11, #X35C_SIZE
        b.lo    1b
        mov     w1, #K_X35L2
        str     w1, [x9, #LD_KERNEL]
        str     wzr, [x9, #LD_TGM]
        lsl     w1, w0, #1
        str     w1, [x9, #LD_GX]
        ldr     w1, [x20, #OC_ROWS]
        str     w1, [x9, #LD_GY]
        mov     w1, #X35C_SIZE
        str     w1, [x9, #LD_BYTES]
        mov     w1, #32
        str     w1, [x9, #LD_TPT]
        DLT_MANY 3f                             // ... and then the state
        mov     w1, #K_DCONVS
        str     w1, [x9, #LD_KERNEL]
        ldr     w1, [x23, #X35C_C]
        add     w1, w1, #255
        lsr     w1, w1, #8
        str     w1, [x9, #LD_GX]
        mov     w1, #1
        str     w1, [x9, #LD_GY]
        mov     w1, #256
        str     w1, [x9, #LD_TPT]
3:      AW_LEAVE 2

// DELTA: a threadgroup per value head, a thread per value column
args_x35delta:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35D_Q]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35D_LDQ]
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35D_K]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35D_LDK]
        AREC    x24, OPA_A3
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35D_V]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35D_LDV]
        AREC    x24, (OPA_A3 + 4)
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35D_AL]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35D_LDA]
        AREC    x24, (OPA_A3 + 8)
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35D_BE]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35D_LDB]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35D_O]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35D_LDO]
        str     xzr, [x23, #X35D_OG]
        ldr     x0, [x19, #DTA_STATE]
        str     x0, [x23, #X35D_ST]
        LDRG    x0, g_st_to
        str     x0, [x23, #X35D_TO]
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #X35D_ALOG]
        ldr     x0, [x19, #OPA_W2]              // (the program's w2)
        str     x0, [x23, #X35D_DTB]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #X35D_B]
        ldp     w0, w1, [x19, #DTA_NQK]
        str     w0, [x23, #X35D_NQK]
        str     w1, [x23, #X35D_H]
        str     w1, [x22, #LD_GX]
        ldr     w0, [x20, #OC_SP]
        str     w0, [x23, #X35D_SP]
        mov     w0, #X35D_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #128
        str     w0, [x22, #LD_TPT]
        LDRG    x0, ops_mode
        ubfx    w0, w0, #1, #1                  // PM_EXACT: dec, beta first (x35_dngate)
        str     w0, [x23, #X35D_FLAGS]
        cbz     w0, 9f
        add     x9, x22, #LD_SIZE               // the delta rule second
        mov     x10, #0
1:      ldr     x11, [x22, x10]
        str     x11, [x9, x10]
        add     x10, x10, #8
        cmp     x10, #LD_SIZE
        b.lo    1b
        mov     w0, #K_X35DNGATE
        str     w0, [x22, #LD_KERNEL]
        ldr     w0, [x23, #X35D_H]
        add     w0, w0, #31
        lsr     w0, w0, #5
        str     w0, [x22, #LD_GX]
        ldr     w0, [x23, #X35D_B]
        str     w0, [x22, #LD_GY]
        mov     w0, #32
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 2
9:      DLT_ONE 11f
        mov     w0, #K_DDELTA1
        str     w0, [x22, #LD_KERNEL]
        AW_LEAVE 1
11:     DLT_MANY 10f                            // a prompt in fast mode: a threadgroup per (head, 64 columns)
        mov     w0, #K_DDELTA
        str     w0, [x22, #LD_KERNEL]
        mov     w0, #2
        str     w0, [x22, #LD_GY]
        mov     w0, #64
        str     w0, [x22, #LD_TPT]
10:     AW_LEAVE 1

// GATED_NORM: a simdgroup per (head, row)
args_x35gn:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35G_X]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35G_LDX]
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35G_Z]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35G_LDZ]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35G_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35G_LDY]
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #X35G_W]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #X35G_B]
        str     w0, [x22, #LD_GY]
        ldr     w0, [x19, #OPA_M]
        ldr     w1, [x19, #GNA_HDIM]
        cmp     w1, #128
        b.ne    9f
        udiv    w0, w0, w1
        str     w0, [x23, #X35G_H]
        str     w0, [x22, #LD_GX]
        ldr     w0, [x19, #GNA_EPS]
        str     w0, [x23, #X35G_EPS]
        ldr     w0, [x19, #GNA_FLAGS]
        LDRG    x1, ops_mode                    // exact mode: FMT_Q8E rows (flags 2)
        ubfx    w1, w1, #1, #1
        orr     w0, w0, w1, lsl #1
        str     w0, [x23, #X35G_FLAGS]
        mov     w0, #X35G_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #32
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1
9:      LADR    x0, s_x35hd
        bl      die

// x35_kv(x22 launch, w0 = kernel) -> w0 the cache's positions (the program's
// MAXSEQ); the kernel + 1 (the f32 cache) in exact mode
x35_kv:
        LDRG    x1, ops_mode
        ubfx    w1, w1, #1, #1                  // PM_EXACT
        add     w0, w0, w1
        str     w0, [x22, #LD_KERNEL]
        LADR    x1, g_m
        ldr     x0, [x1, #M_CTX]
        ret

// ROPE_KV, q and its gate interleaved: a threadgroup per row
args_x35rope:
        AW_ENTER
        ldr     w0, [x19, #ATA_HDIM]
        cmp     w0, #256
        b.ne    9f
        str     w0, [x23, #X35R_HD]
        ldr     w1, [x19, #ATA_ROT]
        cmp     w1, #0
        csel    w1, w0, w1, eq
        tst     w1, #63
        b.ne    9f
        str     w1, [x23, #X35R_ROT]
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35R_QG]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35R_LDQG]
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35R_K]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35R_LDK]
        AREC    x24, OPA_A3
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35R_V]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35R_LDV]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35R_Q]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35R_LDQ]
        ldp     x0, x1, [x19, #ATA_QNORM]
        stp     x0, x1, [x23, #X35R_QN]
        ldp     x0, x1, [x19, #ATA_KCACHE]
        stp     x0, x1, [x23, #X35R_KC]
        ldp     w0, w1, [x19, #ATA_NH]
        stp     w0, w1, [x23, #X35R_NH]
        ldr     w0, [x19, #ATA_EPS]
        str     w0, [x23, #X35R_EPS]
        ldr     w0, [x19, #ATA_COS]
        str     w0, [x23, #X35R_THETA]
        ldr     w0, [x20, #OC_SP]
        str     w0, [x23, #X35R_SP]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #X35R_B]
        str     w0, [x22, #LD_GX]
        mov     w0, #K_X35ROPE
        bl      x35_kv
        str     w0, [x23, #X35R_CTX]
        mov     x0, #0                          // exact mode: the host's tables
        LDRG    x1, ops_mode
        tbz     x1, #1, 1f
        LDRG    x0, prog_xcs
1:      str     x0, [x23, #X35R_CS]
        mov     w0, #X35R_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1
9:      LADR    x0, s_x35hd
        bl      die

// ATTENTION, gated: a threadgroup per (head, row), a thread per dim
args_x35attn:
        AW_ENTER
        ldr     w0, [x19, #ATA_HDIM]
        cmp     w0, #256
        b.ne    9f
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35A_Q]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35A_LDQ]
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35A_G]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35A_LDG]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35A_O]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35A_LDO]
        ldp     x0, x1, [x19, #ATA_KCACHE]
        stp     x0, x1, [x23, #X35A_KC]
        ldp     w0, w1, [x19, #ATA_NH]
        stp     w0, w1, [x23, #X35A_NH]
        str     w0, [x22, #LD_GX]
        ldr     w0, [x20, #OC_SP]
        str     w0, [x23, #X35A_SP]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #X35A_B]
        str     w0, [x22, #LD_GY]
        str     xzr, [x23, #X35A_SEL]           // Qwen4's QSA selection (A4), if any
        ldr     w0, [x19, #(OPA_A3 + 4)]
        add     w1, w0, #1
        cmp     w1, #1
        b.ls    1f
        AREC    x24, (OPA_A3 + 4)
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #X35A_SEL]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #X35A_LDSEL]
        ldr     w0, [x19, #ATA_KPOOL]
        str     w0, [x23, #X35A_KP]
1:      mov     w0, #K_X35ATTN
        bl      x35_kv
        str     w0, [x23, #X35A_CTX]
        LDRG    x0, ops_mode                    // exact mode: FMT_Q8E rows (flags 1)
        ubfx    w0, w0, #1, #1
        str     w0, [x23, #X35A_FLAGS]
        mov     w0, #X35A_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        mov     w0, #1
        CHUNKTG w0
        AW_LEAVE 1
9:      LADR    x0, s_x35hd
        bl      die

// ---- gpt-oss ---------------------------------------------------------------------
// o_ctx(x0 = OPA) -> w0 cache positions; dies on a shape the kernels do not take
o_ctx:
        ldr     w1, [x0, #ATA_HDIM]
        cmp     w1, #64
        b.ne    1f
        ldr     w1, [x0, #ATA_NH]
        cmp     w1, #64
        b.hi    1f
        LADR    x1, g_m
        ldr     x0, [x1, #M_CTX]
        ret
1:      LADR    x0, s_ohd
        b       die

// ROPE_KV with biases, a threadgroup per row: K and V to the cache, q back over its row (half rows,
// scaled; exact mode: f32)
args_orope:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #OR_QKV]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #OR_LD]
        ldp     x0, x1, [x19, #ATA_BIAS]
        stp     x0, x1, [x23, #OR_BQ]
        ldr     x0, [x19, #(ATA_BIAS + 16)]
        str     x0, [x23, #OR_BV]
        ldp     x0, x1, [x19, #ATA_KCACHE]
        stp     x0, x1, [x23, #OR_KC]
        LDRG    x0, prog_xcs
        str     x0, [x23, #OR_CS]
        ldr     w0, [x20, #OC_SP]
        str     w0, [x23, #OR_SP]
        ldp     w0, w1, [x19, #ATA_NH]
        stp     w0, w1, [x23, #OR_NH]
        mov     x0, x19
        bl      o_ctx
        str     w0, [x23, #OR_CTX]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #OR_B]
        str     w0, [x22, #LD_GX]
        ldr     w0, [x19, #ATA_SCALE]
        str     w0, [x23, #OR_SCALE]
        mov     w0, #OR_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// ATTENTION, fast mode: prompt rows (a threadgroup per head and 32 rows), or one token (a threadgroup
// per head and OA_CHUNK positions of the window, then their sum when there are more than one)
args_oattn:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #OA_Q]
        ldr     w0, [x24, #AR_LD]               // half rows, in halfs
        lsl     w0, w0, #1
        str     w0, [x23, #OA_LDQ]
        ldp     x0, x1, [x19, #ATA_KCACHE]
        stp     x0, x1, [x23, #OA_KC]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #OA_O]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #OA_LDO]
        ldr     x0, [x19, #ATA_SINK]
        str     x0, [x23, #OA_SNK]
        ldr     x0, [x20, #OC_SCRATCH]
        str     x0, [x23, #OA_PART]
        ldp     w0, w1, [x19, #ATA_NH]
        stp     w0, w1, [x23, #OA_NH]
        str     w0, [x22, #LD_GX]
        mov     x0, x19
        bl      o_ctx
        str     w0, [x23, #OA_CTX]
        ldr     w9, [x19, #ATA_WINDOW]
        str     w9, [x23, #OA_WIN]
        ldr     w10, [x20, #OC_SP]
        str     w10, [x23, #OA_SP]
        mov     w0, #OA_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #128
        str     w0, [x22, #LD_TPT]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #OA_B]
        cmp     w0, #1
        b.eq    1f
        add     w0, w0, #((1 << FA_QLOG) - 1)
        lsr     w0, w0, #FA_QLOG
        str     w0, [x22, #LD_GY]
        mov     w0, #FA_TPT
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1
1:      add     w11, w10, #1                    // the first position the token sees
        subs    w12, w11, w9
        csel    w12, w12, wzr, hi
        cmp     w9, #0
        csel    w12, wzr, w12, eq
        lsr     w12, w12, #8                    // its chunk (ACHUNK = OA_CHUNK = 256), the last one
        lsr     w10, w10, #8
        str     w12, [x23, #OA_C0]
        sub     w10, w10, w12
        add     w10, w10, #1
        str     w10, [x23, #OA_NCH]
        str     w10, [x22, #LD_GY]
        cmp     w10, #1
        b.ne    2f
        AW_LEAVE 1
2:      add     x9, x22, #LD_SIZE
        add     x10, x9, #LD_ARGS
        mov     x11, #0
3:      ldr     x12, [x23, x11]
        str     x12, [x10, x11]
        add     x11, x11, #8
        cmp     x11, #OA_SIZE
        b.lo    3b
        mov     w0, #K_OATTNRED
        str     w0, [x9, #LD_KERNEL]
        str     wzr, [x9, #LD_TGM]
        mov     w0, #OA_SIZE
        str     w0, [x9, #LD_BYTES]
        ldr     w0, [x23, #OA_NH]
        str     w0, [x9, #LD_GX]
        mov     w0, #1
        str     w0, [x9, #LD_GY]
        mov     w0, #64
        str     w0, [x9, #LD_TPT]
        AW_LEAVE 2

// ATTENTION, exact mode: a threadgroup per (head, row), a thread per dim
args_xoattn:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XO_Q]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XO_LDQ]
        ldp     x0, x1, [x19, #ATA_KCACHE]
        stp     x0, x1, [x23, #XO_KC]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XO_O]
        ldr     w0, [x24, #AR_LD]
        lsl     w0, w0, #2
        str     w0, [x23, #XO_LDO]
        ldr     x0, [x19, #ATA_SINK]
        str     x0, [x23, #XO_SNK]
        ldr     w0, [x20, #OC_SP]
        str     w0, [x23, #XO_SP]
        ldp     w0, w1, [x19, #ATA_NH]
        stp     w0, w1, [x23, #XO_NH]
        str     w0, [x22, #LD_GX]
        mov     x0, x19
        bl      o_ctx
        str     w0, [x23, #XO_CTX]
        ldr     w0, [x19, #ATA_WINDOW]
        str     w0, [x23, #XO_WIN]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x22, #LD_GY]
        mov     w0, #XO_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #64
        str     w0, [x22, #LD_TPT]
        mov     w0, #1
        CHUNKTG w0
        AW_LEAVE 1

// ADD_BIAS: a thread per value
args_obias:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #OB_X]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #OB_LDX]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #OB_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #OB_LDY]
        ldr     x0, [x24, #AR_SSQ]
        str     x0, [x23, #OB_SSQ]
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #OB_W]
        ldr     w0, [x19, #OPA_ADD]
        str     w0, [x23, #OB_ADD]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #OB_K]
        add     w0, w0, #255
        lsr     w0, w0, #8
        str     w0, [x22, #LD_GX]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #OB_B]
        str     w0, [x22, #LD_GY]
        mov     w0, #OB_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        ldr     w1, [x22, #LD_KERNEL]           // ko_bias: 1,024 values a threadgroup of 8 simdgroups
        cmp     w1, #K_OBIAS1
        b.ne    1f
        ldr     w0, [x23, #OB_K]
        add     w0, w0, #1023
        lsr     w0, w0, #10
        str     w0, [x22, #LD_GX]
        lsl     w0, w0, #3
        str     w0, [x20, #OC_NSSN]
1:      AW_LEAVE 1

.if STEERING
// STEER: a threadgroup a row
args_steer:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #ST_X]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #ST_LDX]
        ldr     w24, [x24, #AR_SRC]
        ldr     w1, [x19, #STA_FLAGS]
        ldr     w0, [x19, #OPA_ADD]
        orr     w1, w1, w0, lsl #4
        str     w1, [x23, #ST_FLAGS]
        ldr     w0, [x19, #OPA_IN]
        bl      ops_actrec
        ldr     w0, [x0, #AR_FMT]
        cmp     w0, #FMT_MADD                   // IN still owes t
        b.ne    1f
        mov     w0, w24
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        str     x1, [x23, #ST_T]
        ldr     w1, [x0, #AR_LD]
        str     w1, [x23, #ST_LDT]
        ldr     w1, [x23, #ST_FLAGS]
        orr     w1, w1, #8
        str     w1, [x23, #ST_FLAGS]
1:      AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #ST_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #ST_LDY]
        ldp     x0, x1, [x19, #STA_READ]
        stp     x0, x1, [x23, #ST_R]
        ldr     x0, [x19, #STA_COEF]
        str     x0, [x23, #ST_C]
        ldr     x0, [x19, #STA_SCALE]
        str     x0, [x23, #ST_S]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #ST_K]
        ldr     w0, [x19, #STA_N]
        str     w0, [x23, #ST_N]
        mov     w0, #1
        str     w0, [x22, #LD_GX]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x22, #LD_GY]
        mov     w0, #ST_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1
.endif

// ---- mixture of experts ----------------------------------------------------------
// moe_in(w0 = activation handle, x1 = a MoeIn block, w2 = K): f32 rows, half
// rows (ld in halfs) or the deferred rmsnorm of a decode step
moe_in:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x1
        mov     w20, w2
        bl      ops_actrec
        str     w20, [x19, #MI_K]
        ldr     w1, [x0, #AR_FMT]
        cmp     w1, #FMT_MNORM
        b.ne    1f
        ldr     x2, [x0, #AR_W]
        str     x2, [x19, #MI_NW]
        ldr     w2, [x0, #AR_EPS]
        str     w2, [x19, #MI_EPS]
        mov     w2, #2
        str     w2, [x19, #MI_MODE]
        ldr     w0, [x0, #AR_SRC]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        str     x1, [x19, #MI_X]
        ldr     x1, [x0, #AR_SSQ]
        str     x1, [x19, #MI_SSQ]
        ldr     w1, [x0, #AR_NSS]
        str     w1, [x19, #MI_NSS]
        ldr     w1, [x0, #AR_LD]
        str     w1, [x19, #MI_LD]
        b       9f
1:      ldr     x2, [x0, #AR_OFF]
        str     x2, [x19, #MI_X]
        ldr     w2, [x0, #AR_LD]
        mov     w3, #0
        cmp     w1, #FMT_MH
        b.ne    2f
        lsl     w2, w2, #1
        mov     w3, #1
2:      str     w2, [x19, #MI_LD]
        str     w3, [x19, #MI_MODE]
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// MOE_ROUTE: a threadgroup per row
args_moeroute:
        AW_ENTER
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #MR_WR]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MR_RT]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #MR_LDRT]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #MR_B]
        str     w0, [x22, #LD_GX]
        ldr     w0, [x19, #OPA_M]
        cmp     w0, #512
        b.hi    8f
        str     w0, [x23, #MR_E]
        ldp     w0, w1, [x19, #MOA_USED]
        stp     w0, w1, [x23, #MR_USED]
        ldr     x0, [x19, #MOA_BIAS]
        str     x0, [x23, #MR_BR]
        ldr     w0, [x19, #MOA_SCALE]
        str     w0, [x23, #MR_SCALE]
        ldr     w0, [x19, #OPA_IN]
        add     x1, x23, #MR_IN
        ldr     w2, [x19, #OPA_K]
        cmp     w2, #4096
        b.hi    8f
        bl      moe_in
        str     xzr, [x23, #MR_XH]              // one token: the router leaves x (a deferred
        ldr     w0, [x23, #(MR_IN + MI_MODE)]   // norm) as half values in the activation's own row,
        cmp     w0, #2                          // and the experts read that
        b.eq    20f
        ldr     w0, [x20, #OC_ROWS]             // (one row as it is: read where it lies)
        cmp     w0, #1
        b.ne    2f
        b       22f
20:     AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MR_XH]
        mov     w0, #FMT_MH
        str     w0, [x24, #AR_FMT]
22:     ldp     w0, w1, [x23, #MR_E]            // experts, taken
        cmp     w1, #16
        b.hi    2f
        ldr     x1, [x20, #OC_SCRATCH]
        str     x1, [x23, #MR_LG]
        add     w0, w0, #7                      // a threadgroup for x, one every four experts
        lsr     w0, w0, #2
        str     w0, [x22, #LD_GX]
        mov     w0, #K_ROUTEL
        str     w0, [x22, #LD_KERNEL]
        mov     w0, #MR_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #128
        str     w0, [x22, #LD_TPT]
        add     x9, x22, #LD_SIZE
        add     x10, x9, #LD_ARGS
        mov     x11, #0
21:     ldr     x12, [x23, x11]
        str     x12, [x10, x11]
        add     x11, x11, #8
        cmp     x11, #MR_SIZE
        b.lo    21b
        mov     w0, #K_ROUTEK
        str     w0, [x9, #LD_KERNEL]
        str     wzr, [x9, #LD_TGM]
        mov     w0, #MR_SIZE
        str     w0, [x9, #LD_BYTES]
        mov     w0, #1
        str     w0, [x9, #LD_GX]
        str     w0, [x9, #LD_GY]
        mov     w0, #32
        str     w0, [x9, #LD_TPT]
        AW_LEAVE 2
2:
        mov     w0, #MR_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #1024
        str     w0, [x22, #LD_TPT]
        ldr     w3, [x23, #(MR_IN + MI_MODE)]   // 0: f32 rows, 1: half
        cmp     w3, #1
        b.hi    1f
        ldp     w0, w1, [x23, #MR_B]            // rows, experts
        ldr     w4, [x23, #MR_FLAGS]            // (sigmoids: ke_topk's alone)
        and     w4, w4, #MOF_SIGMOID
        cmp     w0, #8
        ccmp    w4, #0, #0, lo
        b.eq    1f
        ldr     w2, [x23, #MR_USED]
        cmp     w2, #16
        b.hi    1f
        ldr     w2, [x19, #OPA_K]               // (they read a row 64 values at a time)
        tst     w2, #63
        b.ne    1f
        cbnz    w4, 13f
        cmp     w1, #64
        ccmp    w3, #1, #0, ls
        b.eq    11f
13:     cmp     w1, #256
        b.hi    1f
        add     x9, x22, #LD_SIZE               // up to 256 experts: the logits, then the choice (moe.h)
        add     x10, x9, #LD_ARGS
        ldr     x1, [x20, #OC_SCRATCH]
        str     x1, [x23, #MR_LG]
        mov     x11, #0
12:     ldr     x12, [x23, x11]
        str     x12, [x10, x11]
        add     x11, x11, #8
        cmp     x11, #MR_SIZE
        b.lo    12b
        mov     w0, #K_ETOPK
        str     w0, [x9, #LD_KERNEL]
        str     wzr, [x9, #LD_TGM]
        mov     w0, #MR_SIZE
        str     w0, [x9, #LD_BYTES]
        ldr     w0, [x20, #OC_ROWS]
        add     w0, w0, #3
        lsr     w0, w0, #2
        str     w0, [x9, #LD_GX]
        mov     w0, #1
        str     w0, [x9, #LD_GY]
        mov     w0, #128
        str     w0, [x9, #LD_TPT]
        mov     w0, #K_MM_F32
        mov     w1, #K_MMF_F32
        cmp     w3, #0
        csel    w0, w1, w0, eq
        str     w0, [x22, #LD_KERNEL]
        ldr     x5, [x10, #(MR_IN + MI_X)]      // k_mm's arguments
        ldr     w6, [x10, #(MR_IN + MI_LD)]
        ldr     x7, [x10, #MR_WR]
        ldr     w4, [x10, #MR_E]
        ldr     w2, [x10, #(MR_IN + MI_K)]
        stp     xzr, xzr, [x23, #MM_FLAGS]
        stp     xzr, xzr, [x23, #(MM_FLAGS + 16)]
        str     xzr, [x23, #(MM_FLAGS + 32)]
        stp     x7, x5, [x23, #MM_W]
        ldr     x1, [x20, #OC_SCRATCH]
        str     x1, [x23, #MM_Y]
        stp     w4, w2, [x23, #MM_M]
        lsl     w2, w2, #2
        ldr     w0, [x20, #OC_ROWS]
        stp     w2, w0, [x23, #MM_LDW]
        stp     w6, w4, [x23, #MM_LDX]
        mov     w1, #0x7fffffff
        stp     w1, w1, [x23, #MM_B1]
        add     w0, w0, #127
        lsr     w0, w0, #7
        str     w0, [x22, #LD_GX]
        add     w0, w4, #63
        lsr     w0, w0, #6
        str     w0, [x22, #LD_GY]
        mov     w0, #MM_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #128
        str     w0, [x22, #LD_TPT]
        mov     w0, #(64 * 64 * 2)
        str     w0, [x22, #LD_TGM]
        AW_LEAVE 2
11:
        add     w0, w0, #31
        lsr     w0, w0, #5
        str     w0, [x22, #LD_GX]
        mov     w0, #K_MOE_ROUTET
        str     w0, [x22, #LD_KERNEL]
        mov     w0, #128
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1
1:      ldr     w4, [x23, #MR_FLAGS]
        tbnz    w4, #1, 8f                      // MOF_SIGMOID
        AW_LEAVE 1
8:      LADR    x0, s_moe
        bl      die

// MOE_GLU: the experts' gate | up (a simdgroup per (row, b, j)), then down
// (a simdgroup per (output row, b), the k experts in order)
args_moeglu:
        ldr     w9, [x1, #OC_ROWS]              // one row whose norm waits: that first, then the experts read its half row
        cmp     w9, #1
        b.ne    moeglu_1
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        ldr     w0, [x19, #OPA_IN]
        bl      ops_actrec
        ldr     w1, [x0, #AR_FMT]
        mov     x3, x22
        mov     w23, #0
        cmp     w1, #FMT_MNORM
        b.ne    1f
        bl      norm_first
        mov     w1, #FMT_MH
        str     w1, [x23, #AR_FMT]
        add     x3, x22, #LD_SIZE
        mov     w23, #1
1:      mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        bl      moeglu_1
        add     x0, x0, x23
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
moeglu_1:
        AW_ENTER
        str     wzr, [x20, #OC_NSSN]
        str     xzr, [x23, #MG_SSQ]
        ldr     w0, [x20, #OC_ROWS]             // a prompt of MX_MINB rows or more, with
        cmp     w0, #MX_MINB                    // the expert count, A4 and A5: grouped
        b.lo    1f
        ldr     w0, [x19, #MOA_NEXP]
        cbz     w0, 1f
        ldr     w0, [x19, #(OPA_A3 + 4)]
        add     w0, w0, #1
        cmp     w0, #1
        b.ls    1f
        ldr     w0, [x19, #(OPA_A3 + 8)]
        add     w0, w0, #1
        cmp     w0, #1
        b.ls    1f
        b       moeglu_x
1:
        ldp     x0, x1, [x19, #MOA_BG]          // biases, the experts' gate function
        stp     x0, x1, [x23, #MG_BG]
        ldr     x0, [x19, #MOA_BD]
        str     x0, [x23, #MG_BD]
        ldr     w0, [x19, #MOA_ACT]
        str     w0, [x23, #MG_ACT]
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #MG_WG]
        ldr     x0, [x19, #OPA_W1]
        str     x0, [x23, #MG_WU]
        ldr     x0, [x19, #OPA_W2]
        str     x0, [x23, #MG_WD]
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MG_RT]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #MG_LDRT]
        AREC    x24, OPA_A3
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MG_H]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #MG_LDH]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MG_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #MG_LDY]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #MG_B]
        ldr     w0, [x19, #OPA_M]
        str     w0, [x23, #MG_M]
        ldr     w0, [x19, #MOA_USED]
        str     w0, [x23, #MG_USED]
        ldr     w0, [x19, #OPA_ADD]
        str     w0, [x23, #MG_ADD]
        ldr     w0, [x19, #OPA_WT]
        str     w0, [x23, #MG_TGU]
        ldr     w0, [x19, #OPA_WT2]
        str     w0, [x23, #MG_TD]
        ldr     w0, [x19, #OPA_WSTRIDE]         // gate / up rows: K long
        str     w0, [x23, #MG_LDGU]
        ldr     w1, [x19, #OPA_M]
        mul     x0, x0, x1
        str     x0, [x23, #MG_SGU]
        ldr     w0, [x19, #OPA_WT2]             // down rows: M long, K of them
        ldr     w1, [x19, #OPA_M]
        bl      rowbytes
        str     w0, [x23, #MG_LDD]
        ldr     w1, [x19, #OPA_K]
        mul     x0, x0, x1
        str     x0, [x23, #MG_SD]
        ldr     x0, [x19, #MOA_DS]              // each expert's scale
        str     x0, [x23, #MG_DS]
        ldr     w0, [x19, #MOA_FLAGS]           // gate and up in one matrix: up's rows after the gate's
        tbz     w0, #2, 77f
        ldr     x0, [x23, #MG_SGU]
        ldr     x1, [x23, #MG_WG]
        add     x1, x1, x0
        str     x1, [x23, #MG_WU]
        lsl     x0, x0, #1
        str     x0, [x23, #MG_SGU]
77:
        ldr     w0, [x19, #OPA_IN]
        add     x1, x23, #MG_IN
        ldr     w2, [x19, #OPA_K]
        bl      moe_in
        ldr     w0, [x19, #OPA_M]
        add     w0, w0, #7
        lsr     w0, w0, #3
        str     w0, [x22, #LD_GX]
        ldr     w0, [x20, #OC_ROWS]
        ldr     w1, [x19, #MOA_USED]
        mul     w0, w0, w1
        str     w0, [x22, #LD_GY]
        mov     w0, #MG_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        add     x9, x22, #LD_SIZE
        add     x10, x9, #LD_ARGS
        mov     x11, #0
1:      ldr     x12, [x23, x11]
        str     x12, [x10, x11]
        add     x11, x11, #8
        cmp     x11, #MG_SIZE
        b.lo    1b
        mov     w0, #K_MOE_DOWN
        str     w0, [x9, #LD_KERNEL]
        str     wzr, [x9, #LD_TGM]
        ldr     w0, [x19, #OPA_K]
        add     w0, w0, #7
        lsr     w0, w0, #3
        str     w0, [x9, #LD_GX]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x9, #LD_GY]
        mov     w0, #MG_SIZE
        str     w0, [x9, #LD_BYTES]
        mov     w0, #256
        str     w0, [x9, #LD_TPT]
        ldr     w2, [x23, #(MG_IN + MI_MODE)]   // half rows of x: moe.h's
        cmp     w2, #1
        b.ne    2f
        ldr     w0, [x19, #OPA_WT]
        bl      mx_tix
        mov     w1, #K_EGU
        mov     w2, #K_EGU_REST
        mov     w3, #K_EGU_MX
        bl      ke_of
        str     w0, [x22, #LD_KERNEL]
        ldr     w0, [x19, #OPA_WT2]
        bl      mx_tix
        mov     w1, #K_EDOWN
        mov     w2, #K_EDN_REST
        mov     w3, #K_EDN_MX
        bl      ke_of
        ldr     w1, [x19, #OPA_WT2]
        cmp     w1, #WT_Q5_0
        mov     w2, #K_EDN_Q50
        csel    w0, w2, w0, eq
        cmp     w1, #WT_Q5_1
        mov     w2, #K_EDN_Q51
        csel    w0, w2, w0, eq
        add     x9, x22, #LD_SIZE
        str     w0, [x9, #LD_KERNEL]
        ldr     w0, [x19, #OPA_M]               // both: four rows a threadgroup
        add     w0, w0, #3
        lsr     w0, w0, #2
        str     w0, [x22, #LD_GX]
        ldr     w0, [x19, #OPA_K]
        add     w0, w0, #3
        lsr     w0, w0, #2
        str     w0, [x9, #LD_GX]
        ldr     w0, [x19, #OPA_K]               // gate | up: two simdgroups
        cmp     w0, #512
        mov     w0, #64
        mov     w1, #32
        csel    w0, w0, w1, hs
        str     w0, [x22, #LD_TPT]
        ldr     w0, [x19, #MOA_USED]            // down: a simdgroup a slot, up to 8; 4 slots: two each, as wide rows allow
        ldr     w1, [x19, #OPA_M]
        lsr     w1, w1, #8
        cmp     w0, #4
        ccmp    w1, #2, #0, ls
        lsl     w2, w0, #1
        csel    w0, w2, w0, hs
        cmp     w0, #8
        mov     w1, #8
        csel    w0, w0, w1, lo
        lsl     w0, w0, #5
        str     w0, [x9, #LD_TPT]
        ldr     w0, [x20, #OC_ROWS]             // one row: its squares, a sum a threadgroup
        cmp     w0, #1
        b.ne    2f
        ldr     w0, [x9, #LD_GX]
        str     w0, [x20, #OC_NSSN]
        ldr     w0, [x19, #OPA_OUT]
        bl      ops_actrec
        ldr     x0, [x0, #AR_SSQ]
        add     x9, x22, #LD_SIZE
        str     x0, [x9, #(LD_ARGS + MG_SSQ)]
2:
        AW_LEAVE 2

// MOE_GLU over a prompt's rows, grouped by expert (kernels.metal k_moe_map,
// k_moe_gath, k_moe_mgu_*, k_moe_mdown_*, k_moe_comb): five launches, each after the last
moeglu_x:
        ldp     x0, x1, [x19, #MOA_BG]          // biases, the experts' gate function
        stp     x0, x1, [x23, #MX_BG]
        ldr     x0, [x19, #MOA_BD]
        str     x0, [x23, #MX_BD]
        ldr     w0, [x19, #MOA_ACT]
        str     w0, [x23, #MX_ACT]
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #MX_WG]
        ldr     x0, [x19, #OPA_W1]
        str     x0, [x23, #MX_WU]
        ldr     x0, [x19, #OPA_W2]
        str     x0, [x23, #MX_WD]
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MX_RT]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #MX_LDRT]
        AREC    x24, OPA_A3
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MX_H]
        AREC    x24, (OPA_A3 + 4)
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MX_ED]
        AREC    x24, (OPA_A3 + 8)
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MX_MP]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #MX_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #MX_LDY]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #MX_B]
        ldr     w1, [x19, #MOA_USED]
        str     w1, [x23, #MX_USED]
        mul     w2, w0, w1                      // entries: at most 4096 with more than 256 experts
        ldr     w3, [x19, #MOA_NEXP]
        cmp     w3, #256
        b.ls    76f
        cmp     w2, #4096
        b.hi    8f
        cmp     w3, #512
        b.hi    8f
76:
        str     w3, [x23, #MX_E]
        add     w2, w2, #(MX_NT - 1)            // tiles: at most entries / MX_NT + experts
        lsr     w2, w2, #MX_NTL
        add     w2, w2, w3
        str     w2, [x23, #MX_TMAX]
        ldr     w0, [x19, #OPA_M]
        str     w0, [x23, #MX_M]
        ldr     w0, [x19, #OPA_ADD]
        str     w0, [x23, #MX_ADD]
        ldr     w0, [x19, #OPA_WT]
        str     w0, [x23, #MX_TGU]
        ldr     w0, [x19, #OPA_WT2]
        str     w0, [x23, #MX_TD]
        ldr     w0, [x19, #OPA_WSTRIDE]         // gate / up rows: K long
        str     w0, [x23, #MX_LDGU]
        ldr     w1, [x19, #OPA_M]
        mul     x0, x0, x1
        str     x0, [x23, #MX_SGU]
        ldr     w0, [x19, #OPA_WT2]             // down rows: M long, K of them
        ldr     w1, [x19, #OPA_M]
        bl      rowbytes
        str     w0, [x23, #MX_LDD]
        ldr     w1, [x19, #OPA_K]
        mul     x0, x0, x1
        str     x0, [x23, #MX_SD]
        ldr     x0, [x19, #MOA_DS]              // each expert's scale
        str     x0, [x23, #MX_DS]
        ldr     w0, [x19, #MOA_FLAGS]           // gate and up in one matrix: up's rows after the gate's
        tbz     w0, #2, 77f
        ldr     x0, [x23, #MX_SGU]
        ldr     x1, [x23, #MX_WG]
        add     x1, x1, x0
        str     x1, [x23, #MX_WU]
        lsl     x0, x0, #1
        str     x0, [x23, #MX_SGU]
77:
        ldr     w0, [x19, #OPA_IN]
        add     x1, x23, #MX_IN
        ldr     w2, [x19, #OPA_K]
        bl      moe_in
        ldr     w0, [x23, #(MX_IN + MI_MODE)]   // f32 or half rows (not a deferred norm)
        cmp     w0, #2
        b.eq    8f
        // the same arguments in the other three descriptors
        mov     x9, #1
2:      mov     x10, #LD_SIZE
        mul     x10, x10, x9
        add     x10, x10, x22
        add     x10, x10, #LD_ARGS
        mov     x11, #0
3:      ldr     x12, [x23, x11]
        str     x12, [x10, x11]
        add     x11, x11, #8
        cmp     x11, #MX_SIZE
        b.lo    3b
        add     x9, x9, #1
        cmp     x9, #5
        b.lo    2b
        // 0: the map, one threadgroup
        mov     w0, #K_MOE_MAP
        str     w0, [x22, #LD_KERNEL]
        mov     w0, #1
        str     w0, [x22, #LD_GX]
        str     w0, [x22, #LD_GY]
        ldr     w0, [x23, #MX_E]                // a thread per expert and part of the entries: 8 parts, or
        add     w0, w0, #31                     // as many as 1,024 threads hold
        and     w0, w0, #~31
        mov     w1, #1024
        udiv    w1, w1, w0
        cmp     w1, #8
        mov     w2, #8
        csel    w1, w1, w2, lo
        mul     w0, w0, w1
        str     w0, [x22, #LD_TPT]
        mov     w0, #MX_SIZE
        str     w0, [x22, #LD_BYTES]
        ldr     w0, [x23, #MX_E]                // up to 256 experts: moe.h's
        cmp     w0, #256
        b.hi    7f
        mov     w0, #K_EMAP
        str     w0, [x22, #LD_KERNEL]
        mov     w0, #1024
        str     w0, [x22, #LD_TPT]
7:
        // 1: the entries' input rows in the map's order, a threadgroup per entry
        add     x9, x22, #LD_SIZE
        mov     w0, #K_MOE_GATH
        str     w0, [x9, #LD_KERNEL]
        ldr     w0, [x23, #MX_B]
        ldr     w1, [x23, #MX_USED]
        mul     w0, w0, w1
        str     w0, [x9, #LD_GX]
        mov     w0, #1
        str     w0, [x9, #LD_GY]
        mov     w0, #128
        str     w0, [x9, #LD_TPT]
        str     wzr, [x9, #LD_TGM]
        mov     w0, #MX_SIZE
        str     w0, [x9, #LD_BYTES]
        // 2: gate | up, a threadgroup per (tile, 64 rows)
        add     x9, x9, #LD_SIZE
        ldr     w0, [x19, #OPA_WT]
        bl      mx_tix
        add     w0, w0, #K_MOE_MGU
        str     w0, [x9, #LD_KERNEL]
        ldr     w0, [x23, #MX_TMAX]
        str     w0, [x9, #LD_GX]
        ldr     w0, [x19, #OPA_M]
        add     w0, w0, #63
        lsr     w0, w0, #6
        str     w0, [x9, #LD_GY]
        mov     w0, #128
        str     w0, [x9, #LD_TPT]
        str     wzr, [x9, #LD_TGM]
        mov     w0, #MX_SIZE
        str     w0, [x9, #LD_BYTES]
        // 3: down, a threadgroup per (tile, 64 output rows)
        add     x9, x9, #LD_SIZE
        ldr     w0, [x19, #OPA_WT2]
        bl      mx_tix
        add     w0, w0, #K_MOE_MDN
        str     w0, [x9, #LD_KERNEL]
        ldr     w0, [x23, #MX_TMAX]
        str     w0, [x9, #LD_GX]
        ldr     w0, [x19, #OPA_K]
        add     w0, w0, #63
        lsr     w0, w0, #6
        str     w0, [x9, #LD_GY]
        mov     w0, #128
        str     w0, [x9, #LD_TPT]
        str     wzr, [x9, #LD_TGM]
        mov     w0, #MX_SIZE
        str     w0, [x9, #LD_BYTES]
        // 4: each row's sum over its slots
        add     x9, x9, #LD_SIZE
        mov     w0, #K_MOE_COMB
        str     w0, [x9, #LD_KERNEL]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x9, #LD_GX]
        mov     w0, #1
        str     w0, [x9, #LD_GY]
        mov     w0, #256
        str     w0, [x9, #LD_TPT]
        str     wzr, [x9, #LD_TGM]
        mov     w0, #MX_SIZE
        str     w0, [x9, #LD_BYTES]
        AW_LEAVE 5
8:      LADR    x0, s_moex
        bl      die

// mx_tix(w0 = weight type) -> w0 0 q4k, 1 q5k, 2 q6k, 3 q80, MXFP4's place past them; dies on others; leaf
// ke_of(w0 = mx_tix's index, w1 = moe.h's first kernel, w2 = its one for types.h's types, w3 = MXFP4's) -> w0 the kernel; leaf
ke_of:
        add     w4, w0, w1
        cmp     w0, #3
        csel    w4, w4, w3, ls
        cmp     w0, #(K_MGU_REST - K_MOE_MGU)
        csel    w0, w2, w4, eq
        ret
mx_tix:
        cmp     w0, #WT_Q4_K
        b.ne    1f
        mov     w0, #0
        ret
1:      cmp     w0, #WT_Q5_K
        b.ne    2f
        mov     w0, #1
        ret
2:      cmp     w0, #WT_Q6_K
        b.ne    3f
        mov     w0, #2
        ret
3:      cmp     w0, #WT_Q8_0
        b.ne    4f
        mov     w0, #3
        ret
4:      cmp     w0, #WT_MXFP4
        b.ne    5f
        mov     w0, #(K_MOE_MGU_MX - K_MOE_MGU)
        ret
5:      mov     w3, #WT_REST_LO
        movk    w3, #WT_REST_HI, lsl #16
        cmp     w0, #31
        b.hs    6f
        lsr     w3, w3, w0
        tbz     w3, #0, 6f
        mov     w0, #(K_MGU_REST - K_MOE_MGU)
        ret
6:      LADR    x0, s_moet
        b       die

// GATE_ADD: a threadgroup per row
args_gateadd:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #GA_X]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #GA_LDX]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #GA_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #GA_LDY]
        str     xzr, [x23, #GA_R]
        str     xzr, [x23, #GA_XN]
        str     xzr, [x23, #GA_NW]
        ldr     w0, [x19, #OPA_A3]
        cmn     w0, #1
        b.eq    1f
        AREC    x24, OPA_A3
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #GA_R]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #GA_LDR]
1:      ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #GA_W]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #GA_B]
        str     w0, [x22, #LD_GX]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #GA_K]
        ldr     w0, [x19, #OPA_IN2]
        add     x1, x23, #GA_IN
        ldr     w2, [x19, #OPA_K]
        bl      moe_in
        str     xzr, [x23, #GA_SSQ]             // one row: the sums of squares that the norm after it wants
        str     wzr, [x20, #OC_NSSN]
        ldr     w0, [x20, #OC_ROWS]
        cmp     w0, #1
        b.ne    2f
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_SSQ]
        str     x0, [x23, #GA_SSQ]
        mov     w0, #8
        str     w0, [x20, #OC_NSSN]
2:      mov     w0, #GA_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// ---- mixture of experts, exact mode ------------------------------------------------

// MOE_ROUTE: a threadgroup per row
args_xmroute:
        AW_ENTER
        XNSRC   OPA_IN, XMR_X, XMR_G, XMR_EPS, XMR_LDX
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #XMR_WR]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #XMR_K]
        ldr     w0, [x19, #OPA_M]
        cmp     w0, #512
        b.hi    8f
        str     w0, [x23, #XMR_E]
        ldr     w0, [x19, #MOA_USED]
        cmp     w0, #16
        b.hi    8f
        str     w0, [x23, #XMR_USED]
        ldr     w0, [x19, #MOA_FLAGS]
        str     w0, [x23, #XMR_FLAGS]
        ldr     w0, [x19, #MOA_SCALE]
        str     w0, [x23, #XMR_SCALE]
        ldr     x0, [x19, #MOA_BIAS]
        str     x0, [x23, #XMR_BR]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XMR_RT]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XMR_LDRT]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #XMR_B]
        str     w0, [x22, #LD_GX]
        mov     w0, #XMR_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1
8:      LADR    x0, s_moe
        bl      die

// MOE_GLU: gate | up (a simdgroup per (row, b, j)) into A4, h_j quantized
// into A3, down into A4, the sum in ascending expert id: four launches
args_xmglu:
        AW_ENTER
        ldp     x0, x1, [x19, #MOA_BG]          // biases, the experts' gate function
        stp     x0, x1, [x23, #XME_BG]
        ldr     x0, [x19, #MOA_BD]
        str     x0, [x23, #XME_BD]
        ldr     w0, [x19, #MOA_ACT]
        str     w0, [x23, #XME_ACT]
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #XME_WG]
        ldr     x0, [x19, #OPA_W1]
        str     x0, [x23, #XME_WU]
        ldr     x0, [x19, #OPA_W2]
        str     x0, [x23, #XME_WD]
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XME_X]
        ldr     w0, [x24, #AR_LD]
        lsl     w0, w0, #2
        str     w0, [x23, #XME_LDX]
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XME_RT]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XME_LDRT]
        ldr     w0, [x19, #(OPA_A3 + 4)]        // A3 and A4: the scratch rows
        add     w0, w0, #1
        cmp     w0, #1
        b.ls    8f
        AREC    x24, (OPA_A3 + 4)
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XME_ED]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XME_LDED]
        AREC    x24, OPA_A3
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XME_EH]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XME_LDEH]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XME_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XME_LDY]
        ldr     w0, [x19, #OPA_M]
        str     w0, [x23, #XME_M]
        ldr     w1, [x19, #OPA_K]
        str     w1, [x23, #XME_K]
        ldr     w2, [x19, #MOA_USED]            // A4 holds the routes' gate | up (or up alone), then their down rows
        ldr     w4, [x19, #MOA_ACT]
        lsl     w3, w0, #1
        cmp     w4, #3
        csel    w3, w0, w3, eq
        cmp     w3, w1
        csel    w3, w3, w1, hi
        mul     w3, w3, w2
        ldr     w2, [x23, #XME_LDED]
        cmp     w2, w3
        b.lo    8f
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #XME_B]
        ldr     w0, [x19, #MOA_USED]
        cmp     w0, #16
        b.hi    8f
        str     w0, [x23, #XME_USED]
        ldr     w0, [x19, #OPA_ADD]
        str     w0, [x23, #XME_ADD]
        ldr     w0, [x19, #OPA_WT]
        str     w0, [x23, #XME_TG]
        ldr     w1, [x19, #OPA_K]
        bl      rowbytes
        str     w0, [x23, #XME_LDG]
        ldr     w0, [x19, #OPA_WT1]
        str     w0, [x23, #XME_TU]
        ldr     w1, [x19, #OPA_K]
        bl      rowbytes
        str     w0, [x23, #XME_LDU]
        ldr     w0, [x19, #OPA_WT2]
        str     w0, [x23, #XME_TD]
        ldr     w1, [x19, #OPA_M]
        bl      rowbytes
        str     w0, [x23, #XME_LDD]
        ldr     x0, [x19, #MOA_DS]
        str     x0, [x23, #XME_DS]
        str     wzr, [x23, #XME_PK]
        ldr     w0, [x19, #MOA_FLAGS]           // gate and up in one matrix
        tbz     w0, #2, 77f
        mov     w0, #1
        str     w0, [x23, #XME_PK]
        ldr     w0, [x23, #XME_TG]
        str     w0, [x23, #XME_TU]
        ldr     w0, [x23, #XME_LDG]
        str     w0, [x23, #XME_LDU]
        ldr     w1, [x23, #XME_M]
        ldr     x2, [x23, #XME_WG]
        umaddl  x2, w0, w1, x2
        str     x2, [x23, #XME_WU]
77:
        mov     x9, #1                          // the same arguments in descriptors 1 .. 3
2:      mov     x10, #LD_SIZE
        mul     x10, x10, x9
        add     x10, x10, x22
        add     x10, x10, #LD_ARGS
        mov     x11, #0
3:      ldr     x12, [x23, x11]
        str     x12, [x10, x11]
        add     x11, x11, #8
        cmp     x11, #XME_SIZE
        b.lo    3b
        add     x9, x9, #1
        cmp     x9, #4
        b.lo    2b
        ldr     w1, [x23, #XME_B]
        ldr     w2, [x23, #XME_USED]
        mul     w2, w1, w2                      // (b, j) pairs
        mov     x9, x22                         // 0: gate | up
        ldr     w0, [x23, #XME_M]
        add     w0, w0, #3
        lsr     w0, w0, #2
        str     w0, [x9, #LD_GX]
        str     w2, [x9, #LD_GY]
        mov     w0, #128
        str     w0, [x9, #LD_TPT]
        mov     w0, #XME_SIZE
        str     w0, [x9, #LD_BYTES]
        add     x9, x9, #LD_SIZE                // 1: h
        mov     w0, #K_XMH
        str     w0, [x9, #LD_KERNEL]
        str     wzr, [x9, #LD_TGM]
        str     w2, [x9, #LD_GX]
        mov     w0, #1
        str     w0, [x9, #LD_GY]
        mov     w0, #256
        str     w0, [x9, #LD_TPT]
        mov     w0, #XME_SIZE
        str     w0, [x9, #LD_BYTES]
        add     x9, x9, #LD_SIZE                // 2: down
        mov     w0, #K_XMDOWN
        str     w0, [x9, #LD_KERNEL]
        str     wzr, [x9, #LD_TGM]
        ldr     w0, [x23, #XME_K]
        add     w0, w0, #3
        lsr     w0, w0, #2
        str     w0, [x9, #LD_GX]
        str     w2, [x9, #LD_GY]
        mov     w0, #128
        str     w0, [x9, #LD_TPT]
        mov     w0, #XME_SIZE
        str     w0, [x9, #LD_BYTES]
        add     x9, x9, #LD_SIZE                // 3: the sum
        mov     w0, #K_XMCOMB
        str     w0, [x9, #LD_KERNEL]
        str     wzr, [x9, #LD_TGM]
        str     w1, [x9, #LD_GX]
        mov     w0, #1
        str     w0, [x9, #LD_GY]
        mov     w0, #256
        str     w0, [x9, #LD_TPT]
        mov     w0, #XME_SIZE
        str     w0, [x9, #LD_BYTES]
        AW_LEAVE 4
8:      LADR    x0, s_moe
        bl      die

// GATE_ADD: a threadgroup per row
args_xgadd:
        AW_ENTER
        XNSRC   OPA_IN2, XGA_X, XGA_G, XGA_EPS, XGA_LDX
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #XGA_W]
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XGA_S]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XGA_LDS]
        str     xzr, [x23, #XGA_R]
        ldr     w0, [x19, #OPA_A3]
        cmn     w0, #1
        b.eq    1f
        AREC    x24, OPA_A3
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XGA_R]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XGA_LDR]
1:      AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #XGA_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #XGA_LDY]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #XGA_K]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #XGA_B]
        str     w0, [x22, #LD_GX]
        mov     w0, #XGA_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        AW_LEAVE 1

// ---- exact mode: products of f32 rows; Qwen4's ops ------------------------------
// xquant(x0 = OPA, x1 ctx, x3 descriptor): a launch of kx_quant over IN's rows
// into the scratch g_xq (FMT_Q8E rows at IN's row stride), and a barrier
// before the launch after it (the scratch is the runtime's blind spot). Leaf
// but for ops_actrec; clobbers x0-x15.
xquant:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x3
        str     wzr, [x20, #OC_NOBAR]
        ldr     w0, [x19, #OPA_IN]
        bl      ops_actrec
        add     x9, x21, #LD_ARGS
        ldr     x1, [x0, #AR_OFF]
        str     x1, [x9, #XQ_X]
        ldr     w1, [x0, #AR_LD]
        str     w1, [x9, #XQ_LDX]
        lsl     w1, w1, #2
        str     w1, [x9, #XQ_LDY]
        LDRG    x1, g_xq
        str     x1, [x9, #XQ_Y]
        ldr     w1, [x19, #OPA_K]
        str     w1, [x9, #XQ_K]
        ldr     w1, [x20, #OC_ROWS]
        str     w1, [x9, #XQ_B]
        str     w1, [x21, #LD_GX]
        mov     w1, #1
        str     w1, [x21, #LD_GY]
        mov     w1, #K_XQUANT
        str     w1, [x21, #LD_KERNEL]
        str     wzr, [x21, #LD_TGM]
        mov     w1, #256
        str     w1, [x21, #LD_TPT]
        mov     w1, #XQ_SIZE
        str     w1, [x21, #LD_BYTES]
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// MATMUL of f32 rows in exact mode: with A3 (a hint the program gives Qwen4's
// beta | alpha) the loader's f32 rows (x35_ab); else the rows quantized into
// the scratch, then args_xmv's product reading it
args_xmvf:
        ldr     w9, [x0, #OPA_A3]
        add     w9, w9, #1
        cmp     w9, #1
        b.hi    args_x35ab
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x3
        bl      xquant
        ldr     w9, [x19, #OPA_WT]              // the product's row: its kernel by type
        LADR    x2, xrow_q80
        cmp     w9, #WT_Q4_K
        b.ne    1f
        LADR    x2, xrow_q4k
1:      cmp     w9, #WT_Q6_K
        b.ne    2f
        LADR    x2, xrow_q6k
2:      mov     x0, x19
        mov     x1, x20
        add     x3, x21, #LD_SIZE
        bl      args_xmv
        add     x22, x0, #1
        LDRG    x1, g_xq                        // it reads the scratch
        mov     x9, #1
3:      mov     x10, #LD_SIZE
        madd    x10, x9, x10, x21
        str     x1, [x10, #(LD_ARGS + XM_X)]
        add     x9, x9, #1
        cmp     x9, x22
        b.lo    3b
        mov     x0, x22
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// MOE_GLU of f32 rows: quantized into the scratch, then args_xmglu reading it
args_xmgluf:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x22, x2
        mov     x21, x3
        bl      xquant
        mov     x0, x19
        mov     x1, x20
        mov     x2, x22
        add     x3, x21, #LD_SIZE
        bl      args_xmglu
        add     x22, x0, #1
        LDRG    x1, g_xq
        mov     x9, #1
3:      mov     x10, #LD_SIZE
        madd    x10, x9, x10, x21
        str     x1, [x10, #(LD_ARGS + XME_X)]
        add     x9, x9, #1
        cmp     x9, x22
        b.lo    3b
        mov     x0, x22
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// XWRAP: the fast writer \w, then its launches' kernels mapped to exact mode's
// (xremap); n launches in x0
.macro XWRAP name, w
\name:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x3, x1, [sp, #16]
        bl      \w
        ldr     x1, [sp, #16]
        bl      xremap
        ldp     x29, x30, [sp], #32
        ret
.endm
        XWRAP   args_xhcpre, args_hcpre
        XWRAP   args_xhcact, args_hcact
        XWRAP   args_xhcmix, args_hcmix
        XWRAP   args_xhcadd, args_hcadd
        XWRAP   args_xplerows, args_plerows
        XWRAP   args_xplemix, args_plemix

// QSA_INDEX in exact mode: f32 key stores (the program's), the host's RoPE tables
args_xqsa:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x3, x1, [sp, #16]
        bl      args_qsa
        ldr     x1, [sp, #16]
        bl      xremap
        ldr     x1, [sp, #16]
        LDRG    x2, prog_xcs
        LADR    x3, g_m
        ldr     x3, [x3, #M_CTX]
        mov     x9, #0
1:      mov     x10, #LD_SIZE
        madd    x10, x9, x10, x1
        str     x2, [x10, #(LD_ARGS + QA_CS)]
        str     w3, [x10, #(LD_ARGS + QA_TCTX)]
        mov     w11, #QA_XSIZE
        str     w11, [x10, #LD_BYTES]
        add     x9, x9, #1
        cmp     x9, x0
        b.lo    1b
        ldp     x29, x30, [sp], #32
        ret

// xremap(x0 = launches, x1 = their descriptors) -> x0: each kernel of the
// table replaced by its exact form. Leaf; clobbers x9-x14.
xremap:
        mov     x9, #0
1:      cmp     x9, x0
        b.hs    9f
        mov     x10, #LD_SIZE
        madd    x10, x9, x10, x1
        ldr     w11, [x10, #LD_KERNEL]
        LADR    x12, xremap_tab
2:      ldp     w13, w14, [x12], #8
        cmn     w13, #1
        b.eq    3f
        cmp     w13, w11
        b.ne    2b
        str     w14, [x10, #LD_KERNEL]
3:      add     x9, x9, #1
        b       1b
9:      ret

// ---- Qwen4: hyper-connections, the PLE table ---------------------------------------
// hc_io(x0 = HcArgs, slot of the input, slot of the output): x / ldx, y / ldy;
// within an argument writer (x19 OPA)
.macro HC_IO xin, xout
        AREC    x24, \xin
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #HC_X]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #HC_LDX]
        AREC    x24, \xout
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #HC_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #HC_LDY]
        ldr     w0, [x19, #HCA_HC]
        str     w0, [x23, #HC_HC]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #HC_K]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #HC_B]
        str     wzr, [x23, #HC_FLAGS]
        str     wzr, [x23, #HC_ROW0]
        str     xzr, [x23, #HC_Z]
        mov     w0, #HC_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
.endm

// HC_PRE: a threadgroup per (row, stream); flags 1: the chunk's last row
args_hcpre:
        AW_ENTER
        HC_IO   OPA_IN, OPA_OUT
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #HC_W]
        ldr     w0, [x19, #HCA_EPS]
        str     w0, [x23, #HC_EPS]
        ldr     w1, [x19, #HCA_FLAGS]
        tst     w1, #1
        b.eq    1f
        ldr     w0, [x20, #OC_B]
        sub     w0, w0, #1
        str     w0, [x23, #HC_ROW0]
1:      ldr     w0, [x20, #OC_ROWS]
        str     w0, [x22, #LD_GX]
        ldr     w0, [x19, #HCA_HC]
        str     w0, [x22, #LD_GY]
        AW_LEAVE 1

// HC_ACT: a threadgroup per row
args_hcact:
        AW_ENTER
        HC_IO   OPA_IN, OPA_OUT
        ldr     w0, [x19, #OPA_M]
        str     w0, [x23, #HC_M]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x22, #LD_GX]
        AW_LEAVE 1

// HC_MIX: a thread per (column, row); half rows out for a prompt (FMT_MH)
args_hcmix:
        AW_ENTER
        HC_IO   OPA_IN, OPA_OUT
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #HC_Z]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #HC_LDZ]
        ldr     w1, [x21, #PE_OUT]
        cmp     w1, #FMT_MH
        b.ne    1f
        mov     w0, #2
        str     w0, [x23, #HC_FLAGS]
        ldr     w0, [x23, #HC_LDY]
        lsl     w0, w0, #1
        str     w0, [x23, #HC_LDY]
1:      ldr     w0, [x19, #OPA_K]
        add     w0, w0, #255
        lsr     w0, w0, #8
        str     w0, [x22, #LD_GX]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x22, #LD_GY]
        AW_LEAVE 1

// HC_CAT: a threadgroup per (row, stream)
args_hccat:
        AW_ENTER
        HC_IO   OPA_IN, OPA_OUT
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #HC_Z]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #HC_LDZ]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x22, #LD_GX]
        ldr     w0, [x19, #HCA_HC]
        str     w0, [x22, #LD_GY]
        AW_LEAVE 1

// HC_ADD: a thread per (column, row), every stream
args_hcadd:
        AW_ENTER
        HC_IO   OPA_IN, OPA_OUT
        ldr     w0, [x19, #HCA_FLAGS]
        str     w0, [x23, #HC_FLAGS]
        ldr     w0, [x19, #HCA_COL]
        str     w0, [x23, #HC_M]
        ldr     w0, [x19, #OPA_IN2]
        cbz     w0, 1f
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #HC_Z]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #HC_LDZ]
1:      ldr     w0, [x19, #OPA_K]
        add     w0, w0, #255
        lsr     w0, w0, #8
        str     w0, [x22, #LD_GX]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x22, #LD_GY]
        AW_LEAVE 1

// ple_arr(x0 = key after "<arch>.", w1 = entries the kernel reads) -> x0 the file
// offset of the u64 array's first element; dies when the key is absent, not an
// array of 64-bit values or shorter than that
ple_arr:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x1, [sp, #16]
        bl      gguf_archkey
        bl      gguf_kv
        cbz     x0, 9f
        cmp     w1, #9                          // an array
        b.ne    9f
        ldr     w1, [x0]                        // of u64 / i64
        cmp     w1, #10
        b.lo    9f
        cmp     w1, #11
        b.hi    9f
        ldur    x1, [x0, #4]                    // its entries
        ldr     w2, [sp, #16]
        cmp     x1, x2
        b.lo    9f
        add     x0, x0, #12
        LADR    x1, g_m
        ldr     x1, [x1, #M_FILE]
        sub     x0, x0, x1
        ldp     x29, x30, [sp], #32
        ret
9:      LADR    x0, s_plekey
        bl      die

// PLE_ROWS: k_ple_rows (a threadgroup per row, a thread per column of a
// head), then k_ple_tok (the last three tokens, for the next run)
args_plerows:
        AW_ENTER
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #PL_W]
        ldr     w0, [x19, #OPA_WSTRIDE]
        str     w0, [x23, #PL_LDW]
        ldr     x0, [x20, #OC_IDS]
        str     x0, [x23, #PL_IDS]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #PL_Y]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #PL_LDY]
        ldr     x0, [x19, #PLA_STATE]
        str     x0, [x23, #PL_ST]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #PL_B]
        str     w0, [x22, #LD_GX]
        ldr     w0, [x20, #OC_SP]
        str     w0, [x23, #PL_SP]
        ldp     w0, w1, [x19, #PLA_N]
        cmp     w0, #4                          // n-grams of at most 4, 32 hash heads
        b.hi    8f
        cmp     w0, #2
        b.lo    8f
        stp     w0, w1, [x23, #PL_N]
        sub     w2, w0, #1
        mul     w2, w2, w1
        cmp     w2, #32
        b.hi    8f
        ldr     w0, [x19, #PLA_EOS]
        str     w0, [x23, #PL_EOS]
        ldr     w0, [x19, #OPA_K]               // a head's width: 128 (a thread each)
        cmp     w0, #128
        b.ne    8f
        str     w0, [x23, #PL_PD]
        str     w0, [x22, #LD_TPT]
        ldr     w0, [x19, #OPA_WT]
        cmp     w0, #WT_IQ4_NL
        b.ne    8f
        LDRG    x0, g_plemul                    // the hash keys: looked up once
        cbnz    x0, 1f
        LADR    x0, k_plemul
        ldr     w1, [x23, #PL_N]                // one a token of the longest n-gram
        bl      ple_arr
        adrp    x1, g_plemul@PAGE
        str     x0, [x1, g_plemul@PAGEOFF]
        LADR    x0, k_pleoff
        ldp     w2, w1, [x23, #PL_N]            // a head an entry
        sub     w2, w2, #1
        mul     w1, w1, w2
        bl      ple_arr
        adrp    x1, g_pleoffs@PAGE
        str     x0, [x1, g_pleoffs@PAGEOFF]
        LADR    x0, k_plevoc
        ldp     w2, w1, [x23, #PL_N]            // a head an entry
        sub     w2, w2, #1
        mul     w1, w1, w2
        bl      ple_arr
        adrp    x1, g_plevoc@PAGE
        str     x0, [x1, g_plevoc@PAGEOFF]
1:      LDRG    x0, g_plemul
        str     x0, [x23, #PL_MUL]
        LDRG    x0, g_pleoffs
        str     x0, [x23, #PL_OFF]
        LDRG    x0, g_plevoc
        str     x0, [x23, #PL_VOC]
        mov     w0, #PL_SIZE
        str     w0, [x22, #LD_BYTES]
        add     x9, x22, #LD_SIZE
        add     x10, x9, #LD_ARGS
        mov     x11, #0
2:      ldr     x12, [x23, x11]
        str     x12, [x10, x11]
        add     x11, x11, #8
        cmp     x11, #PL_SIZE
        b.lo    2b
        mov     w0, #K_PLE_TOK
        str     w0, [x9, #LD_KERNEL]
        str     wzr, [x9, #LD_TGM]
        mov     w0, #1
        str     w0, [x9, #LD_GX]
        str     w0, [x9, #LD_GY]
        mov     w0, #32
        str     w0, [x9, #LD_TPT]
        mov     w0, #PL_SIZE
        str     w0, [x9, #LD_BYTES]
        AW_LEAVE 2
8:      LADR    x0, s_plerows
        bl      die

// PLE_MIX: k_ple_gate (a threadgroup per (row, stream)), then k_ple_conv (a
// thread per channel, the rows in order)
args_plemix:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #PM_PK]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #PM_LDK]
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #PM_PV]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #PM_LDV]
        AREC    x24, OPA_A3
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #PM_RES]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #PM_LDR]
        AREC    x24, (OPA_A3 + 4)
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #PM_NRM]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #PM_LDN]
        AREC    x24, (OPA_A3 + 8)
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #PM_GATE]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #PM_LDG]
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #PM_NK]
        ldr     x0, [x19, #OPA_W1]
        str     x0, [x23, #PM_NQ]
        ldr     x0, [x19, #OPA_W2]
        str     x0, [x23, #PM_NC]
        ldr     x0, [x19, #PMA_CONV]
        str     x0, [x23, #PM_CW]
        ldr     x0, [x19, #PMA_STATE]
        str     x0, [x23, #PM_HIST]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #PM_B]
        str     w0, [x22, #LD_GX]
        ldr     w0, [x19, #OPA_K]
        str     w0, [x23, #PM_K]
        ldr     w1, [x19, #PMA_HC]
        str     w1, [x23, #PM_HC]
        str     w1, [x22, #LD_GY]
        mul     w9, w0, w1                      // channels
        ldr     w0, [x20, #OC_SP]
        str     w0, [x23, #PM_SP]
        ldp     w0, w1, [x19, #PMA_N]           // n, taps: (taps - 1) n <= 16, taps <= 8
        str     w0, [x23, #PM_N]
        str     w1, [x23, #PM_KERN]
        cmp     w1, #8
        b.hi    8f
        cbz     w1, 8f
        sub     w2, w1, #1
        mul     w2, w2, w0
        cmp     w2, #16
        b.hi    8f
        ldr     w0, [x19, #PMA_EPS]
        str     w0, [x23, #PM_EPS]
        mov     w0, #PM_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        add     x10, x22, #LD_SIZE
        add     x11, x10, #LD_ARGS
        mov     x12, #0
2:      ldr     x13, [x23, x12]
        str     x13, [x11, x12]
        add     x12, x12, #8
        cmp     x12, #PM_SIZE
        b.lo    2b
        mov     w0, #K_PLE_CONV
        str     w0, [x10, #LD_KERNEL]
        str     wzr, [x10, #LD_TGM]
        add     w0, w9, #255
        lsr     w0, w0, #8
        str     w0, [x10, #LD_GX]
        mov     w0, #1
        str     w0, [x10, #LD_GY]
        mov     w0, #256
        str     w0, [x10, #LD_TPT]
        mov     w0, #PM_SIZE
        str     w0, [x10, #LD_BYTES]
        AW_LEAVE 2
8:      LADR    x0, s_plemix
        bl      die

// QSA_INDEX: k_qsa_prep (a threadgroup per row, then per block the run
// completes), k_qsa_score (a simdgroup per (block, row)), k_qsa_sel (a
// threadgroup per row)
args_qsa:
        AW_ENTER
        AREC    x24, OPA_IN
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #QA_Q]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #QA_LDQ]
        AREC    x24, OPA_IN2
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #QA_K]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #QA_LDK]
        AREC    x24, OPA_A3
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #QA_SC]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #QA_LDSC]
        AREC    x24, OPA_OUT
        ldr     x0, [x24, #AR_OFF]
        str     x0, [x23, #QA_SEL]
        ldr     w0, [x24, #AR_LD]
        str     w0, [x23, #QA_LDSEL]
        ldp     x0, x1, [x19, #QSA_RAW]
        stp     x0, x1, [x23, #QA_RAW]
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #QA_QN]
        ldr     x0, [x19, #OPA_W1]
        str     x0, [x23, #QA_KN]
        ldp     w0, w1, [x19, #QSA_NH]          // heads, width 128 (a thread each)
        stp     w0, w1, [x23, #QA_NH]
        cmp     w1, #128
        b.ne    8f
        ldp     w0, w1, [x19, #QSA_TOP]         // top, kp: kp from 1, top a multiple
        stp     w0, w1, [x23, #QA_TOP]
        cbz     w1, 8f
        udiv    w2, w0, w1
        msub    w2, w2, w1, w0
        cbnz    w2, 8f
        ldr     w0, [x19, #QSA_EPS]
        str     w0, [x23, #QA_EPS]
        ldr     w0, [x19, #QSA_ROT]
        str     w0, [x23, #QA_ROT]
        cmp     w0, #128
        b.hi    8f
        ldr     w0, [x19, #QSA_THETA]
        str     w0, [x23, #QA_THETA]
        ldr     w9, [x20, #OC_ROWS]
        str     w9, [x23, #QA_B]
        ldr     w10, [x20, #OC_SP]
        str     w10, [x23, #QA_SP]
        ldr     w1, [x23, #QA_KP]
        udiv    w11, w10, w1                    // the blocks the run completes: [sp / kp, (sp + B) / kp)
        add     w12, w10, w9
        udiv    w12, w12, w1
        str     w11, [x23, #QA_J0]
        sub     w13, w12, w11
        str     w13, [x23, #QA_NBLK]
        mov     w0, #QA_SIZE
        str     w0, [x22, #LD_BYTES]
        add     w0, w9, w13
        str     w0, [x22, #LD_GX]
        mov     w0, #128
        str     w0, [x22, #LD_TPT]
        add     x10, x22, #LD_SIZE              // the same arguments twice more
        add     x11, x10, #LD_ARGS
        add     x14, x10, #LD_SIZE
        add     x15, x14, #LD_ARGS
        mov     x0, #0
1:      ldr     x1, [x23, x0]
        str     x1, [x11, x0]
        str     x1, [x15, x0]
        add     x0, x0, #8
        cmp     x0, #QA_SIZE
        b.lo    1b
        mov     w0, #K_QSA_SCORE                // a simdgroup per (block, row)
        str     w0, [x10, #LD_KERNEL]
        str     wzr, [x10, #LD_TGM]
        add     w0, w12, #7
        lsr     w0, w0, #3
        cmp     w0, #0
        csinc   w0, w0, wzr, ne
        str     w0, [x10, #LD_GX]
        str     w9, [x10, #LD_GY]
        mov     w0, #256
        str     w0, [x10, #LD_TPT]
        mov     w0, #QA_SIZE
        str     w0, [x10, #LD_BYTES]
        mov     w0, #K_QSA_SEL                  // a threadgroup per row
        str     w0, [x14, #LD_KERNEL]
        str     wzr, [x14, #LD_TGM]
        str     w9, [x14, #LD_GX]
        mov     w0, #1
        str     w0, [x14, #LD_GY]
        mov     w0, #1024
        str     w0, [x14, #LD_TPT]
        mov     w0, #QA_SIZE
        str     w0, [x14, #LD_BYTES]
        AW_LEAVE 3
8:      LADR    x0, s_qsa
        bl      die

        .zerofill __DATA,__bss,g_plemul,8,3
        .zerofill __DATA,__bss,g_pleoffs,8,3
        .zerofill __DATA,__bss,g_plevoc,8,3
        .zerofill __DATA,__bss,g_abin,8,3       // args_xmv: Qwen3.5's alpha's IN + 1 (its beta follows)

        .section __DATA,__const
        .p2align 3
// args_xmvf's product rows (only PE_KERNEL is read)
xrow_q4k: .long OP_MATMUL, WT_Q4_K, FMT_Q8E, FMT_F32, PM_EXACT, PC_ANY, K_XMV_Q4K, 0
        .quad   args_xmv, 0
xrow_q6k: .long OP_MATMUL, WT_Q6_K, FMT_Q8E, FMT_F32, PM_EXACT, PC_ANY, K_XMV_Q6K, 0
        .quad   args_xmv, 0
xrow_q80: .long OP_MATMUL, WT_Q8_0, FMT_Q8E, FMT_F32, PM_EXACT, PC_ANY, K_XMV_Q80, 0
        .quad   args_xmv, 0
// xremap: fast kernel -> exact kernel (Qwen4's ops); -1 ends
xremap_tab:
        .long   K_HC_PRE, K_XH_PRE, K_HC_ACT, K_XH_ACT, K_HC_MIX, K_XH_MIX, K_HC_ADD, K_XH_ADD
        .long   K_PLE_ROWS, K_XP_ROWS, K_PLE_GATE, K_XP_GATE, K_PLE_CONV, K_XP_CONV
        .long   K_QSA_PREP, K_XQ_PREP, K_QSA_SCORE, K_XQ_SCORE, -1, -1

        .section __TEXT,__cstring
k_plemul: .asciz "ple.layer_multipliers"
k_pleoff: .asciz "ple.head_offsets"
k_plevoc: .asciz "ple.head_vocab_sizes"
s_plekey: .asciz "PLE: the GGUF lacks ple.layer_multipliers, ple.head_offsets or ple.head_vocab_sizes (u64 arrays, an entry a head)"
s_plerows: .asciz "PLE: needs IQ4_NL rows of 128, n-grams of 2 to 4 and at most 32 hash heads"
s_qsa:    .asciz "QSA: needs indexer heads of 128, rotary dims up to 128 and a budget a multiple of the block"
s_plemix: .asciz "PLE: conv of at most 8 taps and a history of at most 16 rows"
s_moe:    .asciz "mixture of experts: more than 512 experts or a row wider than 4096"
s_moex:   .asciz "mixture of experts, grouped: more than 4096 entries or 512 experts, or a deferred-norm input"
s_moet:   .asciz "mixture of experts, grouped: expert weights not Q4_K, Q5_K, Q6_K, Q8_0 or MXFP4"
s_ohd:    .asciz "gpt-oss: attention shape not supported (needs head dim 64, at most 64 query heads)"
s_x35hd:  .asciz "Qwen3.5: needs head dim 256 (rotary dims a multiple of 64) for attention, 128 for the DeltaNet heads"
s_xf32:   .asciz "exact mode: no kernels for the type of a matrix: F32"
s_nof32:  .asciz "fast mode: a matrix of F32 rows that adds to its output, or beside another one, is not supported"
s_xatt:   .asciz "exact mode: attention shape not supported (head dim 128, q/k norms)"
s_xglu:   .asciz "exact mode: feed-forward width above 52416"
s_mm64:   .asciz "fast mode: matrix rows that are no multiple of 64 values are not supported: use --exact"
s_hd:     .asciz "attention shape not supported (head dim 128, at most 64 query heads)"
