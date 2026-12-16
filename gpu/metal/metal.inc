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
.equ WT_Q6_K,   14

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
.equ NKERNELS,   24

// ---- model record g_m (gguf.s fills it) ------------------------------------
.equ M_DIM,      0
.equ M_NL,       8
.equ M_NH,       16
.equ M_NKV,      24
.equ M_HD,       32
.equ M_FFN,      40
.equ M_VOCAB,    48
.equ M_EPS,      56      // f32
.equ M_THETA,    60      // f32
.equ M_CTX,      64      // context the engine runs with
.equ M_MCTX,     72      // the model's context_length
.equ M_EOS,      80
.equ M_FILE,     88      // mapping base
.equ M_FSIZE,    96      // mapped length (page multiple)
.equ M_DATA,     104     // tensor data start (file offset)
.equ M_ALIGN,    112
.equ M_HDV,      120     // value_length
.equ M_EMB,      128     // pair: file offset, type
.equ M_ONORM,    144     // pair
.equ M_OUT,      160     // pair (output.weight; = M_EMB when tied)
.equ M_EMBDIM,   176     // token_embd dims[0]
.equ M_LAYERS,   256     // per layer: LR_SIZE bytes
.equ LR_SIZE,    192
.equ MAXL,       96
.equ M_SIZE,     (256 + 96 * 192)

// pairs (file offset, type) inside a layer record
.equ LR_Q,       0
.equ LR_K,       16
.equ LR_V,       32
.equ LR_O,       48
.equ LR_G,       64
.equ LR_U,       80
.equ LR_D,       96
.equ LR_ANORM,   112
.equ LR_FNORM,   128
.equ LR_QN,      144
.equ LR_KN,      160
.equ LR_NPAIRS,  11

// ---- arena layout g_a (qwen3.s fills it): byte offsets in the arena --------
.equ A_TOK,      0
.equ A_OUTS,     8
.equ A_PIDS,     16
.equ A_X,        24
.equ A_XN,       32      // f32 [dim] (decode)
.equ A_XNH,      40      // half [B][dim]
.equ A_Q,        48
.equ A_K,        56
.equ A_V,        64
.equ A_QH,       72      // half [B+32][q_dim]
.equ A_ATT,      80      // f32 [q_dim]
.equ A_ATTH,     88      // half [B][q_dim]
.equ A_T,        96      // f32 [B][dim]
.equ A_G,        104
.equ A_U,        112
.equ A_H,        120     // half [B][ffn]
.equ A_LOGITS,   128
.equ A_PART,     136
.equ A_KC,       144
.equ A_VC,       152
.equ A_SSQ,      232     // f32 [2][SSQN]: partial sums of squares (decode)
.equ A_SIZE,     160     // arena bytes
.equ A_LKV,      168     // bytes of one layer's K (or V) cache
.equ A_CPU,      176     // arena CPU address
.equ A_BUF,      184     // arena MTLBuffer
.equ A_WBUF,     192     // weights MTLBuffer
.equ A_QD,       200     // nh * hd
.equ A_KVD,      208     // nkv * hd
.equ A_LDE,      216     // token_embd row bytes
.equ A_LDO,      224     // output row bytes
.equ A_REC,      256

.equ MAXB,       512     // prompt tokens per chunk
.equ MAXGEN,     65536   // generated ids kept in the arena
.equ MAXPROMPT,  65536
.equ ACHUNK,     256     // decode attention: positions per threadgroup
.equ MAXCHUNKS,  256
.equ SSQN,       2048

// ---- argument block offsets (kernels.metal structs) ------------------------
// MvArgs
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
.equ MV_SIZE, 80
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
.equ MM_SIZE, 56
// NormArgs
.equ NA_X, 0
.equ NA_Y, 8
.equ NA_W, 16
.equ NA_T, 24
.equ NA_N, 32
.equ NA_ROWS, 36
.equ NA_EPS, 40
.equ NA_FLAGS, 44
.equ NA_SIZE, 48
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
.equ RA_Q, 0
.equ RA_K, 8
.equ RA_V, 16
.equ RA_QN, 24
.equ RA_KN, 32
.equ RA_KC, 40
.equ RA_VC, 48
.equ RA_QH, 56
.equ RA_SP, 64
.equ RA_NH, 68
.equ RA_NKV, 72
.equ RA_CTX, 76
.equ RA_B, 80
.equ RA_SCALE, 84
.equ RA_EPS, 88
.equ RA_THETA, 92
.equ RA_SIZE, 96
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
