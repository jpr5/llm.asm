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

// ---- GGML weight types -----------------------------------------------------
.equ WT_F32,    0
.equ WT_F16,    1
.equ WT_Q8_0,   8
.equ WT_Q4_K,   12
.equ WT_Q5_K,   13
.equ WT_Q6_K,   14
.equ WT_IQ4_NL, 20
.equ WT_BF16,   30
.equ WT_MXFP4,  39

// ---- kernels (order of kernel_names in mtl.s) ------------------------------
.equ K_EMBED,    0
.equ K_NORM,     1
.equ K_MV_Q4K,   2       // + 0 plain, + 1 silu(x)*x2, + 2 rmsnorm(x)*nw
.equ K_MV_Q6K,   5
.equ K_MV_Q80,   8
.equ K_MM_Q4K,   11
.equ K_MM_Q6K,   12
.equ K_MM_Q80,   13
.equ K_ATTN_DEC, 14
.equ K_ATTN_RED, 15
.equ K_ROPE_B,   16
.equ K_FA,       17
.equ K_SWIGLU,   18
.equ K_ARGMAX,   19
.equ K_MMF_Q4K,  20
.equ K_MMF_Q6K,  21
.equ K_MMF_Q80,  22
.equ K_LASTROW,  23
.equ K_MV2,      24      // the GEMVs with 2 rows per simdgroup, K_MV_Q4K's order
.equ K_ARGMAX1,  33
// exact mode (kernels_exact.metal)
.equ K_XEMBED,   34
.equ K_XNORM,    35
.equ K_XROPE,    36
.equ K_XATTN,    37
.equ K_XSWIGLU,  38
.equ K_XMV_Q4K,  39      // one token: q4k, q6k, q80; a tile of 8 tokens: + 3
.equ K_XMV_Q6K,  40
.equ K_XMV_Q80,  41
.equ K_XMM_Q4K,  42
.equ K_XG_Q4K,   45      // one token, the generating rows of Q4_K / Q6_K: 16 rows a group
.equ K_XG_Q6K,   46
.equ K_XT_Q4K,   47      // a prompt's rows on the tensor units: q4k, q6k (as Q8_0), q80
.equ K_XT_Q6K,   48
.equ K_XT_Q80,   49
.equ K_XATTN2,   50      // kx_attn for two / one query heads a kv head
.equ K_XATTN1,   51
.equ K_MV_Q5K,   52      // + 0, 1, 2 as K_MV_Q4K; + 3, 4, 5 the two-row ones
.equ K_MM_Q5K,   58
.equ K_MMF_Q5K,  59
.equ K_X35CONV,  60      // Qwen3.5 (kernels_exact.metal)
.equ K_X35L2,    61
.equ K_X35DELTA, 62
.equ K_X35GN,    63
.equ K_X35ROPE,  64      // + 0 the half cache, + 1 f32
.equ K_X35ATTN,  66      // + 0 half, + 1 f32
.equ K_MOE_ROUTE, 68     // mixture of experts (kernels.metal)
.equ K_MOE_GU,   69
.equ K_MOE_DOWN, 70
.equ K_GATE_ADD, 71
.equ K_MOE_MAP,  72      // a prompt's experts grouped (kernels.metal)
.equ K_MOE_MGU,  73      // + 0 q4k, 1 q5k, 2 q6k, 3 q80
.equ K_MOE_MDN,  77      // + the same
.equ K_MOE_COMB, 81
.equ K_HC_PRE,   82      // Qwen4 (kernels.metal)
.equ K_HC_ACT,   83
.equ K_HC_MIX,   84
.equ K_HC_ADD,   85
.equ K_PLE_ROWS, 86
.equ K_PLE_TOK,  87
.equ K_PLE_GATE, 88
.equ K_PLE_CONV, 89
.equ K_MV_BF16,  90      // Qwen4's indexer projections (BF16)
.equ K_MM_BF16,  91
.equ K_MMF_BF16, 92
.equ K_QSA_PREP, 93      // Qwen4's QSA indexer
.equ K_QSA_SCORE, 94
.equ K_QSA_SEL,  95
.equ K_X35DNGATE, 96     // Qwen3.5 exact: dec / beta in binary64; alpha / beta dots
.equ K_X35AB,    97
.equ K_XMROUTE,  98     // mixture of experts, exact mode: route, gate | up, h, down, sum
.equ K_XMGU,     99
.equ K_XMH,      100
.equ K_XMDOWN,   101
.equ K_XMCOMB,   102
.equ K_XGADD,    103
.equ K_XQUANT,   104    // exact: f32 rows -> FMT_Q8E (a MATMUL's input)
.equ K_XH_PRE,   105    // Qwen4 exact: hc_pre, hc_act, hc_mix, hc_add, ple rows / gate / conv, qsa prep / score
.equ K_XH_ACT,   106
.equ K_XH_MIX,   107
.equ K_XH_ADD,   108
.equ K_XP_ROWS,  109
.equ K_XP_GATE,  110
.equ K_XP_CONV,  111
.equ K_XQ_PREP,  112
.equ K_XQ_SCORE, 113
.equ EXIT_REFUSED, 78                      // EX_CONFIG
.equ K_MOE_MGU_MX, 114  // the grouped experts of MXFP4 rows; K_MOE_MDN_MX = this + 4, as K_MOE_MDN and K_MOE_MGU
.equ K_OROPE,    115    // gpt-oss: heads of 64, biases, a window, a sink a head
.equ K_OFA,      116
.equ K_OATTN,    117
.equ K_MOE_MDN_MX, 118
.equ K_OATTNRED, 119
.equ K_XOROPE,   120    // ... and in exact mode
.equ K_XOATTN,   121
.equ K_OBIAS,    122    // ADD_BIAS, both modes
.equ K_OGU,      123    // one token's experts of MXFP4 rows
.equ K_ODOWN,    124
.equ K_MOE_GATH, 125    // the grouped experts' input rows in order
.equ K_MOE_ROUTET, 126  // a prompt's router, up to 64 experts
.equ K_OBIAS1,   127    // ADD_BIAS of one row, fast mode, with its sums of squares
.equ K_MV_Q80H,  128     // one token's Q8_0 product of a half row
.equ K_ROUTEL,   129     // gpt-oss's router, one token: the logits, the choice
.equ K_ROUTEK,   130
.equ K_FROPE,    131     // the families of fam.h: heads of 32, 64, 128, 256, 512 (+ 0 .. 4)
.equ K_FFA,      136
.equ K_FATTN,    141
.equ K_FRED,     146
.equ K_FXROPE,   151     // ... in exact mode
.equ K_FXATTN,   156
.equ K_DCONV,    161     // Qwen3.5's DeltaNet over a prompt's rows (delta.h)
.equ K_DCONVS,   162
.equ K_DDELTA,   163
.equ K_MF32,     164     // a product with a few F32 rows
.equ K_MV_KH,    165     // one token's Q4_K, Q5_K, Q6_K products of a half row
.equ K_EGU,      168     // moe.h: one token's experts, + 0 q4k, 1 q5k, 2 q6k, 3 q80
.equ K_EDOWN,    172
.equ K_EROUTE,   176     // a prompt's router, up to 256 experts
.equ K_EMAP,     177     // ... and its map
.equ NKERNELS,   178

// ---- model record g_m (gguf.s fills the general fields; main.s M_CTX) ------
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
.equ MAXB,       512     // prompt tokens per chunk
.equ MAXGEN,     65536   // generated ids kept in the arena
.equ MAXPROMPT,  65536
.equ ACHUNK,     256     // decode attention: positions per threadgroup
.equ MAXCHUNKS,  256
.equ SSQN,       8192    // partial sums of squares of a row: one a simdgroup of 4 rows, rows up to 32,768 wide
.ifndef MV_NSG
.equ MV_NSG,     2       // GEMV simdgroups per threadgroup (kernels.metal MV_NSG)
.endif
.ifndef MV2_MAXM
.equ MV2_MAXM,   0       // GEMVs of at most this many rows take 2 rows per simdgroup (0: none)
.endif
.ifndef STACK_MINROWS
.equ STACK_MINROWS, 4096 // stacked matmuls when the first matrix has at least this many rows
.endif
.ifndef MV_NR
.equ MV_NR,      4       // GEMV rows per simdgroup (kernels.metal MV_NR)
.endif

// ---- argument block offsets (kernels.metal structs) ------------------------
// MvArgs
.ifndef MVN_MINM
.equ MVN_MINM,   4096    // a product of a deferred norm with at least this many rows: the norm written first
.endif
.equ MV_W, 0
.equ MV_X, 8
.equ MV_Y, 16
.equ MV_X2, 24
.equ MV_M, 32
.equ MV_K, 36
.equ MV_LDW, 40
.equ MV_FLAGS, 44
.equ MV_NW, 48
.equ MV_EPS, 56
.equ MV_SSQ, 64
.equ MV_NSS, 72
.equ MV_W1, 80
.equ MV_W2, 88
.equ MV_B1, 96
.equ MV_B2, 100
.equ MV_SIZE, 112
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
.equ FM_Q, 152                  // (fast mode's kernels alone read from here on)
.equ FM_K, 160
.equ FM_V, 168
.equ FM_LDQ, 176
.equ FM_LDK, 180
.equ FM_LDV, 184
.equ FM_SIZE, 192
.equ FM_F_PAIRS, 1
.equ FM_F_VNORM, 2
.equ FM_F_VISK, 4
.equ FM_F_QALONE, 8
.equ FM_F_QGATE, 16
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
// AttnArgs
.equ AT_Q, 0
.equ AT_K, 8
.equ AT_V, 16
.equ AT_QN, 24
.equ AT_KN, 32
.equ AT_KC, 40
.equ AT_VC, 48
.equ AT_OUT, 56
.equ AT_PART, 64
.equ AT_POS, 72
.equ AT_NH, 76
.equ AT_NKV, 80
.equ AT_CTX, 84
.equ AT_CHUNK, 88
.equ AT_NCH, 92
.equ AT_SCALE, 96
.equ AT_EPS, 100
.equ AT_THETA, 104
.equ AT_SIZE, 112
// RopeArgs
.equ RA_QKV, 0
.equ RA_QN, 8
.equ RA_KN, 16
.equ RA_KC, 24
.equ RA_VC, 32
.equ RA_SP, 40
.equ RA_NH, 44
.equ RA_NKV, 48
.equ RA_CTX, 52
.equ RA_B, 56
.equ RA_LD, 60
.equ RA_SCALE, 64
.equ RA_EPS, 68
.equ RA_THETA, 72
.equ RA_SIZE, 80
// FaArgs
.equ FA_Q, 0
.equ FA_KC, 8
.equ FA_VC, 16
.equ FA_O, 24
.equ FA_SP, 32
.equ FA_NH, 36
.equ FA_NKV, 40
.equ FA_CTX, 44
.equ FA_B, 48
.equ FA_LDQ, 52
.equ FA_LDO, 56
.equ FA_SIZE, 64
// RedArgs
.equ RD_PART, 0
.equ RD_OUT, 8
.equ RD_NH, 16
.equ RD_NCH, 20
.equ RD_SIZE, 32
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
.equ X35D_SIZE, 120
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
.equ XMR_BR, 64
.equ XMR_SIZE, 72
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
.equ XME_SIZE, 160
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
.equ MR_LDRT, 32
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
.equ MG_SIZE, 208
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
.equ MX_SIZE, 216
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
.equ GA_SIZE, 120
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
