// ============================================================================
// gpu/metal/metal.inc -- shared constants of TIE's Metal engine (arm64,
// Mach-O, Apple's assembler syntax).
// ============================================================================

// ---- address helpers -------------------------------------------------------
.macro LADR reg, sym
        adrp    \reg, \sym\()@PAGE
        add     \reg, \reg, \sym\()@PAGEOFF
.endm

.macro LDRG reg, sym
        adrp    \reg, \sym\()@PAGE
        ldr     \reg, [\reg, \sym\()@PAGEOFF]
.endm

// x1 = selector number \idx (g_sel table, filled by mtl_init)
.macro SEL reg, idx
        adrp    \reg, g_sel@PAGE
        add     \reg, \reg, g_sel@PAGEOFF
        ldr     \reg, [\reg, #((\idx) * 8)]
.endm

        .include "modules_a64.inc"

// ---- GGML weight types -----------------------------------------------------
.equ WT_F32,    0
.equ WT_F16,    1
.equ WT_Q8_0,   8
.equ WT_Q4_K,   12
.equ WT_Q5_K,   13
.equ WT_Q6_K,   14
.equ WT_Q4_0,   2
.equ WT_Q4_1,   3
.equ WT_Q5_0,   6
.equ WT_Q5_1,   7
.equ WT_Q2_K,   10
.equ WT_Q3_K,   11
.equ WT_IQ4_NL, 20
.equ WT_IQ3_S,  21
.equ WT_IQ4_XS, 23
.equ WT_REST_LO, ((1 << WT_Q4_0) | (1 << WT_Q5_0) | (1 << WT_Q5_1) | (1 << WT_Q3_K) | (1 << WT_F16) | (1 << WT_Q4_1) | (1 << WT_Q2_K))   // types.h's, a bit each
.equ WT_REST_HI, ((1 << (WT_IQ4_NL - 16)) | (1 << (WT_IQ3_S - 16)) | (1 << (WT_IQ4_XS - 16)) | (1 << (WT_BF16 - 16)))
.equ WT_BF16,   30
.equ WT_MXFP4,  39

// ---- kernels (order of kernel_names in mtl.s) ------------------------------
.equ K_EMBED,    0
.equ K_NORM,     1
.equ K_MV,       2       // one token's products: + 0 q4k, 1 q5k, 2 q6k, 3 q80, 4 types.h's, 5 bf16
.equ K_MV_H,     8       // ... of a half row, the same order without bf16
.equ K_MM_Q4K,   13
.equ K_MM_Q6K,   14
.equ K_MM_Q80,   15
.equ K_SWIGLU,   16
.equ K_ARGMAX,   17
.equ K_MMF_Q4K,  18
.equ K_MMF_Q6K,  19
.equ K_MMF_Q80,  20
.equ K_LASTROW,  21
.equ K_ARGMAX1,  22
// exact mode (kernels_exact.metal)
.equ K_XEMBED,   23
.equ K_XNORM,    24
.equ K_XROPE,    25
.equ K_XATTN,    26
.equ K_XSWIGLU,  27
.equ K_XMV_Q4K,  28      // one token: q4k, q6k, q80; a tile of 8 tokens: + 3
.equ K_XMV_Q6K,  29
.equ K_XMV_Q80,  30
.equ K_XMM_Q4K,  31
.equ K_XG_Q4K,   34      // one token, the generating rows of Q4_K / Q6_K: 16 rows a group
.equ K_XG_Q6K,   35
.equ K_XT_Q4K,   36      // a prompt's rows on the tensor units: q4k, q6k (as Q8_0), q80
.equ K_XT_Q6K,   37
.equ K_XT_Q80,   38
.equ K_XATTN2,   39      // kx_attn for two / one query heads a kv head
.equ K_XATTN1,   40
.equ K_MM_Q5K,   41
.equ K_MMF_Q5K,  42
.equ K_X35CONV,  43      // Qwen3.5 (kernels_exact.metal)
.equ K_X35L2,    44
.equ K_X35DELTA, 45
.equ K_X35GN,    46
.equ K_X35ROPE,  47      // + 0 the half cache, + 1 f32
.equ K_X35ATTN,  49      // + 0 half, + 1 f32
.equ K_MOE_ROUTE, 51     // mixture of experts (kernels.metal)
.equ K_MOE_GU,   52
.equ K_MOE_DOWN, 53
.equ K_GATE_ADD, 54
.equ K_MOE_MAP,  55      // a prompt's experts grouped (kernels.metal)
.equ K_MOE_MGU,  56      // + 0 q4k, 1 q5k, 2 q6k, 3 q80
.equ K_MOE_MDN,  60      // + the same
.equ K_MOE_COMB, 64
.equ K_HC_PRE,   65      // Qwen4 (kernels.metal)
.equ K_HC_ACT,   66
.equ K_HC_MIX,   67
.equ K_HC_ADD,   68
.equ K_PLE_ROWS, 69
.equ K_PLE_TOK,  70
.equ K_PLE_GATE, 71
.equ K_PLE_CONV, 72
.equ K_MM_BF16,  73
.equ K_MMF_BF16, 74
.equ K_QSA_PREP, 75      // Qwen4's QSA indexer
.equ K_QSA_SCORE, 76
.equ K_QSA_SEL,  77
.equ K_X35DNGATE, 78     // Qwen3.5 exact: dec / beta in binary64; alpha / beta dots
.equ K_X35AB,    79
.equ K_XMROUTE,  80     // mixture of experts, exact mode: route, gate | up, h, down, sum
.equ K_XMGU,     81
.equ K_XMH,      82
.equ K_XMDOWN,   83
.equ K_XMCOMB,   84
.equ K_XGADD,    85
.equ K_XQUANT,   86    // exact: f32 rows -> FMT_Q8E (a MATMUL's input)
.equ K_XH_PRE,   87    // Qwen4 exact: hc_pre, hc_act, hc_mix, hc_add, ple rows / gate / conv, qsa prep / score
.equ K_XH_ACT,   88
.equ K_XH_MIX,   89
.equ K_XH_ADD,   90
.equ K_XP_ROWS,  91
.equ K_XP_GATE,  92
.equ K_XP_CONV,  93
.equ K_XQ_PREP,  94
.equ K_XQ_SCORE, 95
.equ EXIT_REFUSED, 78                      // EX_CONFIG
.equ K_MOE_MGU_MX, 96  // the grouped experts of MXFP4 rows; K_MOE_MDN_MX = this + 4, as K_MOE_MDN and K_MOE_MGU
.equ K_OROPE,    97    // gpt-oss: heads of 64, biases, a window, a sink a head
.equ K_OFA,      98
.equ K_OATTN,    99
.equ K_MOE_MDN_MX, 100
.equ K_OATTNRED, 101
.equ K_XOROPE,   102    // ... and in exact mode
.equ K_XOATTN,   103
.equ K_OBIAS,    104    // ADD_BIAS, both modes
.equ K_EGU_MX,   105    // moe.h: one token's experts, MXFP4 rows
.equ K_EDN_MX,   106
.equ K_MOE_GATH, 107    // the grouped experts' input rows in order
.equ K_MOE_ROUTET, 108  // a prompt's router, up to 64 experts
.equ K_OBIAS1,   109    // ADD_BIAS of one row, fast mode, with its sums of squares
.equ K_ROUTEL,   110     // gpt-oss's router, one token: the logits, the choice
.equ K_ROUTEK,   111
.equ K_FROPE,    112     // the families of fam.h: heads of 32, 64, 128, 256, 512 (+ 0 .. 4)
.equ K_FFA,      117
.equ K_FATTN,    122
.equ K_FRED,     127
.equ K_FXROPE,   132     // ... in exact mode
.equ K_FXATTN,   137
.equ K_DCONV,    142     // Qwen3.5's DeltaNet over a prompt's rows (delta.h)
.equ K_DCONVS,   143
.equ K_DDELTA,   144
.equ K_MF32,     145     // a product with a few F32 rows
.equ K_EGU,      146     // moe.h: one token's experts, + 0 q4k, 1 q5k, 2 q6k, 3 q80
.equ K_EDOWN,    150
.equ K_ETOPK,    154     // a prompt's choice of experts, up to 256
.equ K_EMAP,     155     // ... and its map
.equ K_RSCALE,   156     // rows.h
.equ K_RCAP,     157
.equ K_RNADD,    158
.equ K_RNMUL,    159
.equ K_RGEGLU,   160
.equ K_XRSCALE,  161     // ... in exact mode
.equ K_XRCAP,    162
.equ K_XRNADD,   163
.equ K_XRNMUL,   164
.equ K_XRGEGLU,  165
.equ K_MM_REST,  166     // the weight types of types.h
.equ K_MMF_REST, 167
.equ K_MGU_REST, 168     // (K_MDN_REST = this + 4, as K_MOE_MDN and K_MOE_MGU)
.equ K_EGU_REST, 169
.equ K_EDN_REST, 170
.equ K_RPLEIN,   171     // rows.h
.equ K_MDN_REST, 172
.equ K_RPLEGATE, 173
.equ K_XRPLEIN,  174
.equ K_XRPLEGATE, 175
.equ K_MMF_F32,  176
.equ K_MM_F32,   177
.equ K_DCONV1,   178     // delta.h's for one token
.equ K_DDELTA1,  179
.equ K_DGNORM,   180
.equ K_RNMIX,    181     // rows.h
.equ K_RSWI1,    182     // one token's gate times up
.equ K_RGEG1,    183
.equ K_EDN_Q50,  184
.equ K_EDN_Q51,  185
.equ K_GLU,      186     // one token's act(gate) up, two products in one: K_MV_H's order
.equ K_XSTEER,   191     // STEER, both modes
.equ K_FATTN2,   192     // kf_attn for two heads at a time (+ 0 .. 4), four (+ 0 .. 3), five (+ 0 .. 2)
.equ K_FATTN4,   197
.equ K_FATTN5,   201
.equ K_FINITE,   204     // FINITE, both modes
.equ K_MVN2,     205     // a pass with guesses (draft.s): K_MV's eleven for two tokens at once, then for four, and K_GLU's five the same way
.equ K_MVN4,     216
.equ K_GLUN2,    227
.equ K_GLUN4,    232
.equ K_HCCAT,    237     // HC_CAT
.equ K_SCONV,    238     // ssm.h: the Mamba-2 mixer
.equ K_SCONVST,  239
.equ K_SSCAN,    240
.equ K_SNORM,    241
.equ K_XSCONV,   242     // ... in exact mode (ssm_exact.h)
.equ K_XSDT,     243
.equ K_XSSCAN,   244
.equ K_XSNORM,   245
.equ K_RRELU2,   246     // rows.h, rows_exact.h
.equ K_XRRELU2,  247
.equ K_XRADDTO,  248
.equ K_SSCAN1,   249     // ssm.h: one row, a prompt's
.equ K_SSCANB,   250
.equ K_MV_Q50,   251     // K_MV and K_MV_H for Q5_0
.equ NKERNELS,   253

// ---- model record g_m (gguf.s fills the general fields; main.s M_CTX) ------
.equ MAXT,       8192    // tensors of a model file at most (gguf.s refuses more)
.equ M_DIM,      0       // <arch>.embedding_length (shown; the program reads its own)
.equ M_NL,       8       // <arch>.block_count
.equ M_NH,       16
.equ M_NKV,      24
.equ M_FFN,      40
.equ M_VOCAB,    48      // rows of token_embd.weight
.equ M_CTX,      64      // context the engine runs with (the program's MAXSEQ)
.equ M_MCTX,     72      // the model's context_length
.equ M_EOS,      80
.equ M_FILE,     88      // mapping base
.equ M_FSIZE,    96      // mapped length (page multiple)
.equ M_DATA,     104     // tensor data start (file offset)
.equ M_ALIGN,    112
.equ M_ARCH,     128     // u64 general.architecture bytes, u64 length
.equ M_NT,       144     // tensors
.equ M_NKVS,     152     // metadata keys
.equ M_FBYTES,   160     // the file's length in bytes
.equ M_SIZE,     256

// ---- sizes ------------------------------------------------------------------
.equ MAXB,       2048    // prompt tokens per chunk (the bytes of an answer don't depend on it, in fast mode either: docs/METAL.md)
.equ FA_QLOG,    4       // a prompt's attention: rows a threadgroup (kernels.metal's FA_Q, log2), and its threads (32 FA_NSG)
.equ FA_TPT,     64
.equ STATE_STEP, 512     // fast mode: a running state is copied at multiples of so many tokens (each copy ends a chunk)
.equ MAXCTX,     0x100000 // positions at most, with -c N (bounded by the model's own; more than there is memory for is refused)
.equ AUTOCTX,    65536   // ... with -c auto, and no more than fit beside the model (prog.s ctx_room)
.equ MINIDS,     65536   // room for so many ids at least, whatever the context (the ARM64 engine for NVIDIA GPUs counts on it)
.equ ACHUNK,     256     // decode attention: positions per threadgroup
.equ MV_NR,      4       // one token's products: rows a threadgroup (kernels.metal MV_NR)
.equ SSQN,       8192    // partial sums of squares of a row: one a simdgroup of 4 rows, rows up to 32,768 wide
.ifndef STACK_MINROWS
.equ STACK_MINROWS, 4096 // stacked matmuls when the first matrix has at least this many rows
.endif

// ---- argument block offsets (kernels.metal structs) ------------------------
// MvArgs
.equ MV_W, 0
.equ MV_X, 8
.equ MV_Y, 16
.equ MV_M, 24
.equ MV_K, 28
.equ MV_LDW, 32
.equ MV_FLAGS, 36
.equ MV_SSQ, 40
.equ MV_W1, 48
.equ MV_W2, 56
.equ MV_B1, 64
.equ MV_B2, 68
.equ MV_GW, 72
.equ MV_GB, 76
.equ MV_NG, 80
.equ MV_TYPE, 84
.equ MV_SIZE, 88
.equ MVN_DX, 88          // MvnArgs: from one token's to the next one's, bytes
.equ MVN_DY, 92
.equ MVN_DS, 96
.equ MVN_SIZE, 104
// FmArgs (fam.h)
.equ FM_QKV, 0
.equ FM_O, 8
.equ FM_PART, 16
.equ FM_BQ, 24
.equ FM_BK, 32
.equ FM_BV, 40
.equ FM_QN, 48
.equ FM_KN, 56
.equ FM_KC, 64
.equ FM_VC, 72
.equ FM_CS, 80
.equ FM_SP, 88
.equ FM_NH, 92
.equ FM_NKV, 96
.equ FM_ROWS, 100
.equ FM_MASK, 104
.equ FM_WIN, 108
.equ FM_B, 112
.equ FM_LD, 116
.equ FM_LDO, 120
.equ FM_ROT, 124
.equ FM_TAB, 128
.equ FM_FLAGS, 132
.equ FM_C0, 136
.equ FM_NCH, 140
.equ FM_SCALE, 144
.equ FM_EPS, 148
.equ FM_Q, 152                  // (fast mode's kernels alone read these six)
.equ FM_K, 160
.equ FM_V, 168
.equ FM_LDQ, 176
.equ FM_LDK, 180
.equ FM_LDV, 184
.equ FM_LDG, 188
.equ FM_G, 192
.equ FM_SIZE, 200
.equ FM_F_PAIRS, 1
.equ FM_F_VNORM, 2
.equ FM_F_VISK, 4
.equ FM_F_QALONE, 8
.equ FM_F_QGATE, 16
.equ FM_F_GATE, 32
// MmArgs
.equ MM_W, 0
.equ MM_X, 8
.equ MM_Y, 16
.equ MM_M, 24
.equ MM_K, 28
.equ MM_LDW, 32
.equ MM_B, 36
.equ MM_LDX, 40
.equ MM_LDY, 44
.equ MM_FLAGS, 48
.equ MM_TYPE, 52
.equ MM_W1, 56
.equ MM_W2, 64
.equ MM_B1, 72
.equ MM_B2, 76
.equ MM_SIZE, 88
// NormArgs
.equ NA_X, 0
.equ NA_Y, 8
.equ NA_W, 16
.equ NA_T, 24
.equ NA_N, 32
.equ NA_ROWS, 36
.equ NA_EPS, 40
.equ NA_FLAGS, 44
.equ NA_LDX, 48
.equ NA_LDY, 52
.equ NA_ROW0, 56
.equ NA_SIZE, 64
// EmbArgs
.equ EA_W, 0
.equ EA_IDS, 8
.equ EA_Y, 16
.equ EA_DIM, 24
.equ EA_LDW, 28
.equ EA_TYPE, 32
.equ EA_N, 36
.equ EA_SSQ, 40
.equ EA_SIZE, 48
// ArgmaxArgs
.equ AM_X, 0
.equ AM_TOK, 8
.equ AM_OUTS, 16
.equ AM_N, 24
.equ AM_STEP, 28
.equ AM_SIZE, 32
// Am1Args (k_argmax1: AM_SPAN logits a threadgroup)
.equ A1_X, 0
.equ A1_PART, 8
.equ A1_N, 16
.equ A1_SIZE, 24
.equ AM_SPAN, 2048
// LastArgs
.equ LA_X, 0
.equ LA_T, 8
.equ LA_Y, 16
.equ LA_SSQ, 24
.equ LA_N, 32
.equ LA_ROW, 36
.equ LA_ADD, 40
.equ LA_SIZE, 48

.equ FI_X, 0                    // k_finite
.equ FI_T, 8
.equ FI_S, 16
.equ FI_N, 24
.equ FI_LDX, 28
.equ FI_LDT, 32
.equ FI_ADD, 36
.equ FI_SIZE, 40
// SwiArgs
.equ SW_G, 0
.equ SW_U, 8
.equ SW_H, 16
.equ SW_N, 24
.equ SW_ROWS, 28
.equ SW_LDG, 32
.equ SW_LDH, 36
.equ SW_SIZE, 40
// ---- exact mode's argument blocks (kernels_exact.metal) ---------------------
// XmvArgs
.equ XM_W, 0
.equ XM_X, 8
.equ XM_Y, 16
.equ XM_M, 24
.equ XM_K, 28
.equ XM_LDW, 32
.equ XM_FLAGS, 36
.equ XM_W1, 40
.equ XM_W2, 48
.equ XM_B1, 56
.equ XM_B2, 60
.equ XM_B, 64
.equ XM_LDX, 68
.equ XM_LDY, 72
.equ XM_SIZE, 88
.equ XM_TB, 8           // tokens a threadgroup of kx_mm_*
.equ XM_ROWS, 16        // rows a threadgroup (2 simdgroups of 8)
.equ XT_NR, 64          // kx_t_*: rows x tokens a threadgroup
.equ XT_NT, 64          // (XT_NTL its log2), XT_TH threads
.equ XT_NTL, 6
.equ XT_TH, 256
// XnArgs
.equ XN_X, 0
.equ XN_Y, 8
.equ XN_W, 16
.equ XN_N, 24
.equ XN_ROWS, 28
.equ XN_EPS, 32
.equ XN_LDX, 36
.equ XN_LDY, 40
.equ XN_SIZE, 56
// XeArgs
.equ XE_W, 0
.equ XE_IDS, 8
.equ XE_Y, 16
.equ XE_DIM, 24
.equ XE_LDW, 28
.equ XE_TYPE, 32
.equ XE_LDY, 36
.equ XE_SIZE, 40
// XrArgs
.equ XR_QKV, 0
.equ XR_QN, 8
.equ XR_KN, 16
.equ XR_KC, 24
.equ XR_VC, 32
.equ XR_CS, 40
.equ XR_SP, 48
.equ XR_NH, 52
.equ XR_NKV, 56
.equ XR_CTX, 60
.equ XR_B, 64
.equ XR_LD, 68
.equ XR_EPS, 72
.equ XR_SIZE, 80
// XaArgs
.equ XA_Q, 0
.equ XA_KC, 8
.equ XA_VC, 16
.equ XA_O, 24
.equ XA_SP, 32
.equ XA_NH, 36
.equ XA_NKV, 40
.equ XA_CTX, 44
.equ XA_LDQ, 48
.equ XA_LDO, 52
.equ XA_SIZE, 64
// Qwen3.5's argument blocks (kernels_exact.metal X35*Args)
.equ X35C_X, 0
.equ X35C_Q, 8
.equ X35C_K, 16
.equ X35C_V, 24
.equ X35C_W, 32
.equ X35C_ST, 40
.equ X35C_B, 48
.equ X35C_C, 52
.equ X35C_KD, 56
.equ X35C_NQK, 60
.equ X35C_LDX, 64
.equ X35C_LDQ, 68
.equ X35C_LDK, 72
.equ X35C_LDV, 76
.equ X35C_EPS, 80
.equ X35C_SP, 84
.equ X35C_TO, 88         // where the state goes on: X35C_ST, or the next token's (draft.s)
.equ X35C_SIZE, 96
.equ X35D_Q, 0
.equ X35D_K, 8
.equ X35D_V, 16
.equ X35D_AL, 24
.equ X35D_BE, 32
.equ X35D_O, 40
.equ X35D_ST, 48
.equ X35D_ALOG, 56
.equ X35D_DTB, 64
.equ X35D_B, 72
.equ X35D_H, 76
.equ X35D_NQK, 80
.equ X35D_LDQ, 84
.equ X35D_LDK, 88
.equ X35D_LDV, 92
.equ X35D_LDA, 96
.equ X35D_LDB, 100
.equ X35D_LDO, 104
.equ X35D_SP, 108
.equ X35D_FLAGS, 112
.equ X35D_Z, 120         // GATED_NORM after it (fuse.s): the gate, weights, the row (0: none), eps, flags
.equ X35D_NW, 128
.equ X35D_OG, 136
.equ X35D_NEPS, 144
.equ X35D_GF, 148
.equ X35D_TO, 152
.equ X35D_SIZE, 160
.equ SC_X, 0             // SscArgs, SshArgs, SsnArgs (ssm.h)
.equ SC_W, 8
.equ SC_BIAS, 16
.equ SC_Y, 24
.equ SC_ST, 32
.equ SC_TO, 40
.equ SC_B, 48
.equ SC_C, 52
.equ SC_LDX, 56
.equ SC_LDY, 60
.equ SC_SP, 64
.equ SC_SIZE, 72
.equ SH_X, 0
.equ SH_Z, 8
.equ SH_A, 16
.equ SH_BIAS, 24
.equ SH_D, 32
.equ SH_S, 40
.equ SH_Y, 48
.equ SH_ST, 56
.equ SH_TO, 64
.equ SH_B, 72
.equ SH_H, 76
.equ SH_P, 80
.equ SH_N, 84
.equ SH_G, 88
.equ SH_LDX, 92
.equ SH_LDZ, 96
.equ SH_LDS, 100
.equ SH_LDY, 104
.equ SH_SP, 108
.equ SH_SIZE, 112
.equ SN_Z, 0
.equ SN_Y, 8
.equ SN_W, 16
.equ SN_O, 24
.equ SN_B, 32
.equ SN_G, 36
.equ SN_N, 40
.equ SN_LDZ, 44
.equ SN_LDY, 48
.equ SN_LDO, 52
.equ SN_EPS, 56
.equ SN_SIZE, 64
.equ X35G_X, 0
.equ X35G_Z, 8
.equ X35G_Y, 16
.equ X35G_W, 24
.equ X35G_B, 32
.equ X35G_H, 36
.equ X35G_LDX, 40
.equ X35G_LDZ, 44
.equ X35G_LDY, 48
.equ X35G_EPS, 52
.equ X35G_FLAGS, 56
.equ X35G_SIZE, 64
.equ X35R_QG, 0
.equ X35R_K, 8
.equ X35R_V, 16
.equ X35R_Q, 24
.equ X35R_QN, 32
.equ X35R_KN, 40
.equ X35R_KC, 48
.equ X35R_VC, 56
.equ X35R_SP, 64
.equ X35R_NH, 68
.equ X35R_NKV, 72
.equ X35R_CTX, 76
.equ X35R_B, 80
.equ X35R_HD, 84
.equ X35R_ROT, 88
.equ X35R_LDQG, 92
.equ X35R_LDK, 96
.equ X35R_LDV, 100
.equ X35R_LDQ, 104
.equ X35R_EPS, 108
.equ X35R_THETA, 112
.equ X35R_CS, 128
.equ X35R_SIZE, 136
.equ X35A_Q, 0
.equ X35A_G, 8
.equ X35A_KC, 16
.equ X35A_VC, 24
.equ X35A_O, 32
.equ X35A_SP, 40
.equ X35A_NH, 44
.equ X35A_NKV, 48
.equ X35A_CTX, 52
.equ X35A_B, 56
.equ X35A_LDQ, 60
.equ X35A_LDG, 64
.equ X35A_LDO, 68
.equ X35A_SEL, 72
.equ X35A_LDSEL, 80
.equ X35A_KP, 84
.equ X35A_FLAGS, 88
.equ X35A_SIZE, 96
.equ X35B_X, 0          // x35_ab (exact mode's alpha / beta)
.equ X35B_W, 8
.equ X35B_G, 16
.equ X35B_Y, 24
.equ X35B_K, 32
.equ X35B_M, 36
.equ X35B_B, 40
.equ X35B_LDX, 44
.equ X35B_LDW, 48
.equ X35B_LDY, 52
.equ X35B_EPS, 56
.equ X35B_WT, 60
.equ X35B_SIZE, 64
.equ XQ_X, 0            // kx_quant
.equ XQ_Y, 8
.equ XQ_K, 16
.equ XQ_B, 20
.equ XQ_LDX, 24
.equ XQ_LDY, 28
.equ XQ_SIZE, 32
.equ XMR_X, 0           // xm_route
.equ XMR_G, 8
.equ XMR_WR, 16
.equ XMR_RT, 24
.equ XMR_K, 32
.equ XMR_E, 36
.equ XMR_B, 40
.equ XMR_USED, 44
.equ XMR_LDX, 48
.equ XMR_LDRT, 52
.equ XMR_EPS, 56
.equ XMR_FLAGS, 60
.equ XMR_BR, 64
.equ XMR_SCALE, 72
.equ XMR_SIZE, 80
.equ XME_WG, 0          // xm_gu, xm_h, xm_down, xm_comb
.equ XME_WU, 8
.equ XME_WD, 16
.equ XME_X, 24
.equ XME_RT, 32
.equ XME_ED, 40
.equ XME_EH, 48
.equ XME_Y, 56
.equ XME_M, 64
.equ XME_K, 68
.equ XME_B, 72
.equ XME_USED, 76
.equ XME_LDX, 80
.equ XME_LDRT, 84
.equ XME_LDED, 88
.equ XME_LDEH, 92
.equ XME_LDY, 96
.equ XME_TG, 100
.equ XME_TU, 104
.equ XME_TD, 108
.equ XME_LDG, 112
.equ XME_LDU, 116
.equ XME_LDD, 120
.equ XME_ADD, 124
.equ XME_BG, 128
.equ XME_BU, 136
.equ XME_BD, 144
.equ XME_ACT, 152
.equ XME_PK, 156
.equ XME_DS, 160
.equ XME_SIZE, 168
.equ XGA_X, 0           // xg_add
.equ XGA_G, 8
.equ XGA_W, 16
.equ XGA_S, 24
.equ XGA_R, 32
.equ XGA_Y, 40
.equ XGA_K, 48
.equ XGA_B, 52
.equ XGA_LDX, 56
.equ XGA_LDS, 60
.equ XGA_LDR, 64
.equ XGA_LDY, 68
.equ XGA_EPS, 72
.equ XGA_SIZE, 80
// mixture of experts (kernels.metal MoeIn, MoeRArgs, MoeGArgs, GateArgs)
// RowArgs (rows.h)
.equ RW_X, 0
.equ RW_Y, 8
.equ RW_W, 16
.equ RW_S, 24
.equ RW_SSQ, 32
.equ RW_B, 40
.equ RW_K, 44
.equ RW_LDX, 48
.equ RW_LDY, 52
.equ RW_EPS, 56
.equ RW_C, 60
.equ RW_X2, 64
.equ RW_LDX2, 72
.equ RW_N, 76
.equ RW_C2, 80
.equ RW_SIZE, 88
.equ RM_Y, 0            // kr_norm_mix
.equ RM_Y2, 8
.equ RM_X, 16
.equ RM_XN, 24
.equ RM_XR, 32
.equ RM_XE, 40
.equ RM_W1, 48
.equ RM_W2, 56
.equ RM_WF, 64
.equ RM_WN, 72
.equ RM_WR, 80
.equ RM_WE, 88
.equ RM_S, 96
.equ RM_SSQ, 104
.equ RM_B, 112
.equ RM_K, 116
.equ RM_LDY, 120
.equ RM_LDY2, 124
.equ RM_LDX, 128
.equ RM_LDXN, 132
.equ RM_LDXR, 136
.equ RM_LDXE, 140
.equ RM_EPS, 144
.equ RM_C, 148
.equ RM_SIZE, 152
// Mf32Args
.equ MF_W, 0
.equ MF_Y, 8
.equ MF_M, 16
.equ MF_LDY, 20
.equ MF_IN, 24
.equ MF_SIZE, 80
.equ MI_X, 0
.equ MI_NW, 8
.equ MI_SSQ, 16
.equ MI_MODE, 24
.equ MI_LD, 28
.equ MI_NSS, 32
.equ MI_K, 36
.equ MI_EPS, 40
.equ MR_WR, 0
.equ MR_RT, 8
.equ MR_B, 16
.equ MR_E, 20
.equ MR_USED, 24
.equ MR_FLAGS, 28
.equ MR_LDRT, 32
.equ MR_SCALE, 36
.equ MR_BR, 40
.equ MR_IN, 48
.equ MR_XH, 104
.equ MR_LG, 112
.equ MR_SIZE, 120
.equ MG_WG, 0
.equ MG_WU, 8
.equ MG_WD, 16
.equ MG_RT, 24
.equ MG_H, 32
.equ MG_Y, 40
.equ MG_SGU, 48
.equ MG_SD, 56
.equ MG_B, 64
.equ MG_M, 68
.equ MG_USED, 72
.equ MG_LDRT, 76
.equ MG_LDH, 80
.equ MG_LDY, 84
.equ MG_TGU, 88
.equ MG_TD, 92
.equ MG_LDGU, 96
.equ MG_LDD, 100
.equ MG_ADD, 104
.equ MG_IN, 112
.equ MG_BG, 168
.equ MG_BU, 176
.equ MG_BD, 184
.equ MG_ACT, 192
.equ MG_SSQ, 200
.equ MG_DS, 208
.equ MG_SIZE, 216
.equ MX_WG, 0            // MoeXArgs (the grouped experts)
.equ MX_WU, 8
.equ MX_WD, 16
.equ MX_RT, 24
.equ MX_H, 32
.equ MX_ED, 40
.equ MX_MP, 48
.equ MX_Y, 56
.equ MX_SGU, 64
.equ MX_SD, 72
.equ MX_B, 80
.equ MX_M, 84
.equ MX_USED, 88
.equ MX_LDRT, 92
.equ MX_E, 96
.equ MX_TMAX, 100
.equ MX_LDY, 104
.equ MX_ADD, 108
.equ MX_LDGU, 112
.equ MX_LDD, 116
.equ MX_TGU, 120
.equ MX_TD, 124
.equ MX_IN, 128
.equ MX_BG, 184
.equ MX_BU, 192
.equ MX_BD, 200
.equ MX_ACT, 208
.equ MX_DS, 216
.equ MX_SIZE, 224
.ifndef MX_NTL
.equ MX_NTL, 6           // log2 of the entries a tile (kernels.metal MX_NT)
.endif
.equ MX_NT, (1 << MX_NTL)
.ifndef MX_MINB
.equ MX_MINB, 32         // prompt rows from which MOE_GLU groups by expert
.endif
.equ HC_X, 0             // HcArgs (Qwen4's hyper-connections)
.equ HC_Y, 8
.equ HC_W, 16
.equ HC_Z, 24
.equ HC_B, 32
.equ HC_K, 36
.equ HC_HC, 40
.equ HC_LDX, 44
.equ HC_LDY, 48
.equ HC_LDZ, 52
.equ HC_M, 56
.equ HC_FLAGS, 60
.equ HC_EPS, 64
.equ HC_ROW0, 68
.equ HC_SIZE, 80
.equ PL_W, 0             // PleArgs
.equ PL_IDS, 8
.equ PL_Y, 16
.equ PL_ST, 24
.equ PL_MUL, 32
.equ PL_OFF, 40
.equ PL_VOC, 48
.equ PL_B, 56
.equ PL_SP, 60
.equ PL_N, 64
.equ PL_PER, 68
.equ PL_EOS, 72
.equ PL_PD, 76
.equ PL_LDY, 80
.equ PL_LDW, 84
.equ PL_SIZE, 88
.equ PM_PK, 0            // PmArgs
.equ PM_PV, 8
.equ PM_RES, 16
.equ PM_NRM, 24
.equ PM_GATE, 32
.equ PM_NK, 40
.equ PM_NQ, 48
.equ PM_NC, 56
.equ PM_CW, 64
.equ PM_HIST, 72
.equ PM_B, 80
.equ PM_K, 84
.equ PM_HC, 88
.equ PM_SP, 92
.equ PM_LDK, 96
.equ PM_LDV, 100
.equ PM_LDR, 104
.equ PM_LDN, 108
.equ PM_LDG, 112
.equ PM_N, 116
.equ PM_KERN, 120
.equ PM_EPS, 128
.equ PM_SIZE, 144
.equ QA_Q, 0             // QsaArgs
.equ QA_K, 8
.equ QA_RAW, 16
.equ QA_POOL, 24
.equ QA_SC, 32
.equ QA_SEL, 40
.equ QA_QN, 48
.equ QA_KN, 56
.equ QA_B, 64
.equ QA_SP, 68
.equ QA_NH, 72
.equ QA_HD, 76
.equ QA_TOP, 80
.equ QA_KP, 84
.equ QA_ROT, 88
.equ QA_LDQ, 92
.equ QA_LDK, 96
.equ QA_LDSC, 100
.equ QA_LDSEL, 104
.equ QA_J0, 108
.equ QA_EPS, 112
.equ QA_THETA, 116
.equ QA_NBLK, 120
.equ QA_SIZE, 128
.equ QA_CS, 128         // exact mode (xq_*): the RoPE tables, their positions
.equ QA_TCTX, 136
.equ QA_XSIZE, 144
.equ GA_X, 0
.equ GA_Y, 8
.equ GA_W, 16
.equ GA_R, 24
.equ GA_B, 32
.equ GA_K, 36
.equ GA_LDX, 40
.equ GA_LDY, 44
.equ GA_LDR, 48
.equ GA_IN, 56
.equ GA_SSQ, 112
.equ GA_NW, 120          // the norm after it (fuse.s): weights, the row (0: none), eps
.equ GA_XN, 128
.equ GA_NEPS, 136
.equ GA_SIZE, 144
// XsArgs
.equ XS_G, 0
.equ XS_U, 8
.equ XS_H, 16
.equ XS_N, 24
.equ XS_ROWS, 28
.equ XS_LDG, 32
.equ XS_LDH, 36
.equ XS_SIZE, 40
// gpt-oss: OrArgs and XorArgs (one layout), OaArgs, XoaArgs, XobArgs
.equ OR_QKV, 0
.equ OR_BQ, 8
.equ OR_BK, 16
.equ OR_BV, 24
.equ OR_KC, 32
.equ OR_VC, 40
.equ OR_CS, 48
.equ OR_SP, 56
.equ OR_NH, 60
.equ OR_NKV, 64
.equ OR_CTX, 68
.equ OR_B, 72
.equ OR_LD, 76
.equ OR_SCALE, 80
.equ OR_SIZE, 88
.equ OA_Q, 0
.equ OA_KC, 8
.equ OA_VC, 16
.equ OA_O, 24
.equ OA_SNK, 32
.equ OA_PART, 40
.equ OA_SP, 48
.equ OA_NH, 52
.equ OA_NKV, 56
.equ OA_CTX, 60
.equ OA_B, 64
.equ OA_LDQ, 68
.equ OA_LDO, 72
.equ OA_WIN, 76
.equ OA_C0, 80
.equ OA_NCH, 84
.equ OA_SIZE, 88
.equ XO_Q, 0
.equ XO_KC, 8
.equ XO_VC, 16
.equ XO_O, 24
.equ XO_SNK, 32
.equ XO_SP, 40
.equ XO_NH, 44
.equ XO_NKV, 48
.equ XO_CTX, 52
.equ XO_LDQ, 56
.equ XO_LDO, 60
.equ XO_WIN, 64
.equ XO_SIZE, 72
.equ OB_X, 0
.equ OB_W, 8
.equ OB_Y, 16
.equ OB_K, 24
.equ OB_B, 28
.equ OB_LDX, 32
.equ OB_LDY, 36
.equ OB_ADD, 40
.equ OB_SSQ, 48
.equ OB_SIZE, 56
.equ ST_X, 0            // x_steer
.equ ST_Y, 8
.equ ST_T, 16
.equ ST_R, 24
.equ ST_W, 32
.equ ST_C, 40
.equ ST_K, 48
.equ ST_N, 52
.equ ST_LDX, 56
.equ ST_LDY, 60
.equ ST_LDT, 64
.equ ST_FLAGS, 68       // the plan's, 8: + t, 16: added to y
.equ ST_S, 72           // the factor, or 0
.equ ST_SIZE, 80

// chunk_tg(w2 = heads of a threadgroup, x22 = its launch): exact mode's attention, room for M and S of the context's chunks of 512
.macro CHUNKTG heads
        LADR    x9, g_m
        ldr     x9, [x9, #M_CTX]
        add     x9, x9, #511
        lsr     x9, x9, #9
        lsl     w9, w9, #3
        mul     w9, w9, \heads
        add     w9, w9, #15
        and     w9, w9, #~15
        str     w9, [x22, #LD_TGM]
.endm
