; ============================================================================
; runtime/ops/ops.inc - the op interface (runtime/ops/README.md).
;
; Four parts meet here:
;
;   graph program   runtime/ops/families/<family>.asm: a model family as data
;                   (its tensors, activations, per-layer state and forward
;                   pass as op calls), written as program bytes by the
;                   macros of opg.inc. It knows tensor shapes and weight
;                   types, never kernels or GPUs.
;   op runtime      runtime/ops/prog.asm (runs a program: GGUF, tensors,
;                   activations, state, the llm_ops entry points) and
;                   graph.asm (records op calls into graphs: picks each
;                   op's row in the kernel pack, settles activation formats
;                   between producer and consumer, fuses the op pairs the
;                   pack has one kernel for).
;   kernel pack     kernels/<isa>/ops_pack.asm: one table per ISA, op x
;                   weight type x layout (x condition) -> kernel, registers,
;                   shared memory, block, its argument writer and launch
;                   shape; plus the device layout of each weight type.
;   encoder         runtime/ops/encoders/<hw>.asm (NVIDIA: qmd3.asm, QMD v3
;                   chains): launch descriptors, chains, submit and wait,
;                   through the host's GPU calls (bm_env).
;
; A model family is a program; a kernel is a pack row (no model code
; changes); new hardware is an encoder and a pack.
; ============================================================================
%ifndef OPS_INC
%define OPS_INC

%include "../../../../shared/modules.inc"

; ---------------------------------------------------------------------------
; Weight types: GGML's type numbers (the GGUF file's), or WT_NONE.
; ---------------------------------------------------------------------------
%define WT_F32          0
%define WT_F16          1
%define WT_Q4_0         2
%define WT_Q5_0         6               ; (files only: its device rows are Q8_0's, PL_AS)
%define WT_Q5_1         7               ; (the same)
%define WT_Q8_0         8
%define WT_Q3_K         11
%define WT_Q4_K         12
%define WT_Q5_K         13
%define WT_Q6_K         14
%define WT_BF16         30
%define WT_IQ4_NL       20
%define WT_IQ3_S        21
%define WT_IQ4_XS       23
%define WT_MXFP4        39
%define WT_NVFP4        40
%define WT_EXPERTS      0x80            ; pack_layouts only: | a type: its rows in a stack of experts
                                        ;  (perm experts): Q4_K the file's blocks, others Q8_0 rows
%define WT_NONE         0xffffffff
%define WT_ANY          0xfffffffe      ; pack rows only: any weight type

; weight layouts in device memory (OPA_WLAY, PE_LAYOUT, TR_LAY)
%define LAY_PACK        0               ; the pack's own converted layout (PL_*)
%define LAY_GGUF        1               ; the file's bytes, uploaded in place
%define LAY_Q8PLANAR    2               ; Q8_0 rows as int8 planes + scales, made
                                        ; on the GPU from the file's (pack_derive)
%define LAY_Q8ROWS      3               ; Q8_0 rows (K int8, then K/32 fp16 scales),
                                        ; exact mode's prompt rows of a matrix the
                                        ; file has in Q6_K or Q4_K (pack_derive_alt)
%define LAY_HOST        4               ; not uploaded: a tensor of a second GGUF
                                        ; (Qwen4's PLE table, ops_ple_base) read in
                                        ; host memory; its VA is the host address
%define LAY_Q4ROWS      5               ; the pack's Q4_K rows made on the GPU from the
                                        ; file's blocks: exact mode of a family whose
                                        ; weights are the GGUF's (pack_derive_alt)
%define LAY_Q5ROWS      6               ; Q5_0 rows in five bits a weight, made on the GPU
                                        ; from its Q8_0 device rows (PL_AS): one token's
                                        ; products read them (pack_derive_alt)
%define LAY_ANY         0xffffffff

; ---------------------------------------------------------------------------
; Activation formats (bit flags). An activation is f32 unless a producer
; wrote another form for the consumer that asked for it.
; ---------------------------------------------------------------------------
%define FMT_F32         1       ; f32 rows
%define FMT_Q8_1        2       ; int8 + {f32 d, f32 d * the codes' sum / 8} per 32 (one row)
%define FMT_F16P        4       ; FP16 in the HMMA B-fragment order (B rows)
%define FMT_Q8          8       ; int8 + f32 scale per 32 (B rows)
%define FMT_Q8S         16      ; FMT_Q8 plus per-32 sums (q8_1-style, B rows)
%define FMT_Q8XS        32      ; int8 + f32 scale per 32 + per-256 sums (B rows,
                                ; the GGUF-block IMMA GEMMs' form)
%define FMT_Q8E         64      ; exact mode's: int8 + f32 xs + f32 xsum per 32
                                ; (docs/EXACT.md "Activations"; B rows); only
                                ; exact rows write or read it
%define PF_SHARE_Q81    0x80000000      ; pack_forms: FMT_Q8_1 kept in FMT_Q8's storage
; PE_OUT_FMT of a fused row (PE_FUSE): bits 0-7 the form it writes to the
; first call's OUT, bits 8-15 the form it writes to the second's (0: FMT_F32)
%define FMT_PAIR2(f)    ((f) << 8)

; ---------------------------------------------------------------------------
; Ops: one id, one meaning, over the B token rows of the graph being
; recorded (B = 1: a decode step). Operand slots: A0 (IN), A1 (IN2), A2
; (OUT), A3..A7 activations; W0 (W), W1, W2 weights; AUX op parameters.
; README.md gives each op's semantics.
; ---------------------------------------------------------------------------
%define OP_EMBED        1       ; A2[B, K] = rows ids[b] of W0
%define OP_NORM         2       ; A2 = rmsnorm(A0) * NRA_W (K, NRA_EPS)
%define OP_MATMUL       3       ; A2[B, M] (+)= A0[B, K] W0[M, K]^T (ADD, LDY)
%define OP_ROPE_KV      4       ; q/k norm + RoPE, K/V stored (ATA_*)
%define OP_ATTENTION    5       ; causal GQA over the cache (ATA_*)
%define OP_SWIGLU       6       ; A2 = silu(A0) * A1 (M, LDY)
%define OP_ARGMAX       7       ; state.out_tok = argmax A0[M]
%define OP_LAST_ROW     8       ; A2[K] = A0[B-1, K]
%define OP_QUANT        9       ; runtime only: A0 f32 -> the form a consumer reads
%define OP_CONV_L2      10      ; causal conv4 + SiLU, q/k L2-normalized (CVA_*)
%define OP_DELTA        11      ; gated delta rule (DTA_*)
%define OP_GATED_NORM   12      ; A2 = rmsnorm_head(A0) * W0 * silu(A1)
%define OP_FFN_GLU      13      ; A2 = silu(A0 W0^T) * (A0 W1^T); A3: scratch [B, 2M]
%define OP_MOE_ROUTE    14      ; A2[b] = top MOA_USED of softmax(A0 W0^T) over M experts:
                                ;  ids (u32) then weights; MOA_FLAGS 1: renormalized
%define OP_MOE_GLU      15      ; A2 (+)= sum_j w_j W2[e_j] (silu(W0[e_j] A0) * (W1[e_j] A0)),
                                ;  A1 the routes, A3 a scratch [B, MOA_USED * M]
%define OP_GATE_ADD     16      ; A2 += sigmoid(W0 . A1) * A0 + A3 (W0 f32 [K]; A3
                                ;  optional: the routed experts' sum)
; Qwen4 (qwen4exp): hyper-connections (HCA_HC streams of K) and the PLE n-gram
; table (Metal; sm86 in fast mode; numbers from 20, past the dense families' own)
%define OP_HC_PRE       20      ; A2[b][s] = rmsnorm(A0[b][s]) * W0[s] per stream s
                                ;  (HCA_FLAGS 1: row B-1 of A0 only, a head)
%define OP_HC_ACT       21      ; A2[b][i] = silu(A0[b][i] / HCA_HC), i < M
%define OP_HC_MIX       22      ; A2[b][i] = sum_s A0[b][s][i] sigmoid(A1[b][s][i]) / HCA_HC
%define OP_HC_ADD       23      ; A2[b][s] += 2 sigmoid(A1[b][HCA_COL + s] / HCA_HC) A0[b]
                                ;  (HCA_FLAGS 1: A2[b][s] = A0[b], every stream)
%define OP_PLE_ROWS     24      ; A2[b] = W0's rows of token b's n-gram hashes
                                ;  (PLA_*; the hash keys from the GGUF's ple.*)
%define OP_PLE_MIX      25      ; A2 (= A3, the residual streams) += A1 gate_s +
                                ;  silu(dilated conv of rmsnorm(A1 gate_s)), gate_s
                                ;  from A0 (keys) and A3 per stream (PMA_*); W0 W1
                                ;  W2 the key, query and conv norms; A4 A5 scratch
%define OP_SCALE        17      ; A2[B, K] = A0[B, K] * SCA_C (each value fl(x c))
; Gemma 4
%define OP_NORM_ADD     18      ; A2[B, K] = (A2 + rmsnorm(A0) * NRA_W) * NAA_SCALE[0]
%define OP_SOFTCAP      19      ; A2[B, K] = c tanh(A0 / c), c = SCA_C
%define OP_NORM_MUL     29      ; A2[B, K] = rmsnorm(A0) * NMA_C * NRA_W (0: no weights)
%define OP_GEGLU        27      ; A2 = gelu(A0) * A1 (M, LDY; gelu's tanh form)
; Mamba-2 (docs/EXACT.md "Mamba-2")
%define OP_CONV_SSM     32      ; A2[B, M] = silu(causal conv4 of A0's M columns from CSA_COL
                                ;  (rows CSA_LDX apart; W0 the taps [M][4], the layer's last
                                ;  three rows before) + W1 [M])
%define OP_SSM_SCAN     33      ; A2[B, SSA_H SSA_P] = the state-space heads over A0 = [X | B | C]
                                ;  rows (M values), their steps from A1's columns SSA_COL .. (rows
                                ;  SSA_LDZ apart); W0 A [H], W1 the steps' bias [H], W2 D [H];
                                ;  A3 a scratch of 2 H a row (SSA_*)
%define OP_SSM_NORM     34      ; A2[B, M] = rmsnorm per group of SNA_HDIM (silu(A0) * A1) * SNA_W
                                ;  (A0's rows SNA_LDX apart)
%define OP_RELU2        35      ; A2[B, K] = max(A0, 0)^2
%define OP_ADDTO        36      ; A2[B, K] += A0[B, K]; with A1 (routes, M a row) and A3 (their rows): += sum + A0
%define OP_COPY         37      ; runtime only: A2[K] = A0[K], 32-bit words (a state kept, or put back)
%define OP_HC_CAT       38      ; A2[b][s] = [A0[b] | A1[b][s]], HCA_HC streams of K after a row of K
                                ;  (Qwen4's draft block: the token's embedding beside each stream)
; Inkling 2 (docs/EXACT.md "Inkling 2"): states are rows of K values, RXA_SLOTS a token
%define OP_RES_MIX      31      ; A1[b][RXA_FIRST + RXA_N - 1] = rmsnorm(A0[b]) without weights (no A0: as it is);
                                ;  then, with W0, for each of its M rows q (at most 4) A2, A3, A4, A5 [b][K] =
                                ;  sum_s w_s A1[b][RXA_FIRST + s], w the softmax over RXA_N states of A1 . q / sqrt(K)
%define OP_RES_CTL      41      ; A2 = A0 - f A0 + g A1, u = W0 [M][2 K] [n(A0) | n(A1)], f = tanh(W1 u), g = tanh(W2 u)
                                ;  (W1, W2 [K][M]; n: rmsnorm without weights); A3 [M] a row, u
%define OP_CONV_RES     42      ; A2 (+)= (A0 + causal conv4 of its rows (W0 the taps [M][4]) + with A1 four more taps a
                                ;  head and row, the newest row's first) c; the layer's last three rows before (CRA_*)
%define OP_HEADS        43      ; A2, or a cache's rows, = each head's values of A0 times HDA_W's, cut to a length of HDA_MAX
                                ;  (0: rmsnorm without weights instead), times the position's value of HDA_TAU (HDA_*)
%define OP_ATTN_REL     44      ; attention without RoPE over q = A0 and the caches: a score plus sum_j A3[b][h][j] W0[d][j]
                                ;  at distance d < M, 0 beyond; A1 a sink a head and row (ATA_*, ATA_RING)
; Gemma 4's norms between two matrix products (docs/EXACT.md "Gemma 4"), n(v) = rmsnorm(v):
%define OP_PLE_IN       45      ; A2[B, K] = rmsnorm(A0) per group of PIA_N * (W PIA_C) + A1 * PIA_C2 (PIA_*)
%define OP_PLE_GATE     46      ; A2[B, M] = gelu(A0[B, M]) * A1[b][PGA_COL + i] (PGA_*)
%define OP_NORM_MIX     39      ; A3[B, K] = (A3 + t) * NXA_S[0], t = n(A0) * NXA_W1, or with A1:
                                ;  n(n(A0) * NXA_W1 + n(A1) * NXA_W2) * NXA_WF; then, of the new
                                ;  A3: A2 = n(A3) * NRA_W, A4 = n(A3) * NXA_C * NXA_WR, A5 =
                                ;  n(A3) * NXA_WE, each where the call names it
%define OP_LANE         40      ; no launch: the calls after it are in lane M (graph.asm "Lanes")
%define OP_STEER        47      ; A2[B, K] = v, or with ADD A2 + v: v = A0 with the layer's directions taken out (STA_*)
%define OP_FINITE       48      ; runtime only (finite.inc): ST_FIN = 1 + n for a group n of four values of A0's rows FNA_ROW .. that
                                ;  isn't finite, any one of them (K a multiple of four), and nothing there when all are finite; ST_LOOKS[FNA_LOOK] = 1
%define OP_COUNT        49      ; (graph.asm out_slots: ops 0 .. 48)
%define OP_ADD_BIAS     28      ; A2[B, K] (+)= A0[B, K] + W0 [K] f32 (ADD: the sum is rounded first)
%define OP_SGATE        30      ; A2 = A0 * sigmoid(A1) (M values a row, the stride of all three)
%define OP_QSA_INDEX    26      ; Qwen4's QSA indexer: A0 (queries, nh x hd) normed by W0
                                ;  and rotated, A1 (raw keys) kept, the blocks of kpool
                                ;  keys pooled (mean, W1 norm, rotated), each row's top
                                ;  top/kpool blocks by sum_h relu(q_h . key) into A2 as
                                ;  [count | blocks ascending] (count ~0: all cells); A3 a
                                ;  scratch of MAXSEQ / kpool scores a row (QSA_*)

; ---------------------------------------------------------------------------
; One op call (the program fills it; ops_record reads it).
; ---------------------------------------------------------------------------
%define OPA_OP          0       ; u32 OP_*
%define OPA_WT          4       ; u32 WT_* of W0
%define OPA_W           8       ; u64 device VA of W0
%define OPA_WSTRIDE     16      ; u32 W0 row stride in bytes (device layout)
%define OPA_M           20      ; u32
%define OPA_K           24      ; u32
%define OPA_ADD         28      ; u32 1: accumulate into OUT
%define OPA_IN          32      ; u32 A0 activation handle (ops_act)
%define OPA_IN2         36      ; u32 A1
%define OPA_OUT         40      ; u32 A2
%define OPA_LDY         44      ; u32 OUT row stride in elements (0: M)
%define OPA_AUX         48      ; u64 x 16, op-specific
%define FNA_ROW         OPA_AUX ; u32 (OP_FINITE) the first row that is looked at
%define FNA_LOOK        (OPA_AUX+4) ; u32 which of ST_LOOKS it writes 1 into when it has run
%define OPA_IN_VA       176     ; runtime: A0's VA (filled by ops_record)
%define OPA_IN2_VA      184     ; A1's
%define OPA_OUT_VA      192     ; A2's
%define OPA_FMT         200     ; runtime: the format this record writes
%define OPA_WLAY        204     ; u32 LAY_* of W0
%define OPA_A3          208     ; u32 x 5: A3..A7 handles
%define OPA_A3_VA       232     ; u64 x 5: their VAs (runtime)
%define OPA_W1          272     ; u64 W1 VA
%define OPA_WT1         280     ; u32
%define OPA_M1          284     ; u32 W1 rows
%define OPA_W2          288     ; u64 W2 VA
%define OPA_WT2         296     ; u32
%define OPA_ROWS        300     ; u32 runtime: B of the graph being recorded
%define OPA_LANE        304     ; u32 runtime: the lane it was called in (OP_LANE)
%define OPA_STATE       308     ; u32 runtime: what its kernels' state block is past OC_STATE (HEAD_STATE, for a
                                ;  head's attention, which stands at the last row's position)
%define OPA_SIZE        320
%define ST_FIN          96      ; in the state block, behind what pack_state writes: OP_FINITE's answer
%define ST_LOOKS        128     ; and a word for each of a graph's launches of it, which says that it ran (pass.inc)
%define ST_LOOKS_N      224     ; so many of them at most: up to the blocks of a pass of several (slots.inc SL_STATE, draft.inc DR_STATE1)
%define HEAD_STATE      32      ; the dense families' second state block: the last row's, as one token's
%define OPA_NACT        8       ; activation slots: IN, IN2, OUT, A3..A7

%define NO_ACT          0xffffffff

; OP_ROPE_KV / OP_ATTENTION auxiliaries
%define ATA_QNORM       (OPA_AUX + 0)   ; q norm weights VA
%define ATA_KNORM       (OPA_AUX + 8)   ; k norm weights VA
%define ATA_KCACHE      (OPA_AUX + 16)  ; this layer's K cache VA
%define ATA_VCACHE      (OPA_AUX + 24)  ; this layer's V cache VA
%define ATA_COS         (OPA_AUX + 32)  ; RoPE tables [max_seq][rot/2] (or angles)
%define ATA_SIN         (OPA_AUX + 40)
%define ATA_NH          (OPA_AUX + 48)  ; u32 n_heads
%define ATA_NKV         (OPA_AUX + 52)  ; u32 n_kv_heads
%define ATA_HDIM        (OPA_AUX + 56)  ; u32 head_dim
%define ATA_KVSTRIDE    (OPA_AUX + 60)  ; u32 KV head stride in bytes
%define ATA_SCALE       (OPA_AUX + 64)  ; f32 1/sqrt(head_dim)
%define ATA_EPS         (OPA_AUX + 68)  ; f32 rms eps
%define ATA_FLAGS       (OPA_AUX + 72)  ; u32 ATF_*
%define ATA_ROT         (OPA_AUX + 76)  ; u32 rotary dims (0: head_dim)
%define ATA_BIAS        (OPA_AUX + 80)  ; q, k, v bias VAs (ATF_BIAS)
%define ATA_MAXSEQ      (OPA_AUX + 104) ; u32 cache positions
%define ATA_KPOOL       (OPA_AUX + 108) ; u32 ATTENTION with A4 (Qwen4's QSA selection): its block size
%define ATA_WINDOW      (OPA_AUX + 112) ; u32 ATTENTION: a sliding window, the positions a row sees,
                                        ;  its own among them (position p: max(p + 1 - window, 0)
                                        ;  .. p); 0: all. Rows with PM_WINDOW alone take it
%define ATA_SINK        (OPA_AUX + 120) ; u64 ATTENTION: a sink a query head (f32 [heads]), a score
                                        ;  without a value; 0: none. Rows with PM_SINK alone take it
%define ATA_RING        (OPA_AUX + 116) ; u32 OP_ATTN_REL: position p is in row p & (this - 1) of the caches
%define ATA_KVOF        (OPA_AUX + 116) ; u32 ROPE_KV, ATTENTION, before their caches: these are another layer's, its
                                        ;  number + 1 (0: this layer's)
%define NRA_W           (OPA_AUX + 0)   ; OP_NORM: weights VA
%define NRA_EPS         (OPA_AUX + 8)   ; OP_NORM: f32 eps
%define NRA_FLAGS       (OPA_AUX + 12)  ; OP_NORM: NRF_*
%define NRF_LAST        1               ; only the last of the B rows
%define NAA_SCALE       (OPA_AUX + 16)  ; OP_NORM_ADD: VA of one f32 (0: none, times 1)
%define NMA_C           (OPA_AUX + 16)  ; OP_NORM_MUL: f32, beside NRA_W and NRA_EPS
%define NXA_C           (OPA_AUX + 12)  ; OP_NORM_MIX: f32, beside NRA_W and NRA_EPS
%define NXA_S           (OPA_AUX + 16)  ;  VA of one f32 (0: none, times 1)
%define NXA_W1          (OPA_AUX + 24)  ;  weights' VAs
%define NXA_W2          (OPA_AUX + 32)
%define NXA_WF          (OPA_AUX + 40)
%define NXA_WR          (OPA_AUX + 48)
%define NXA_WE          (OPA_AUX + 56)

%define ATF_QKNORM      1
%define ATF_F16KV       2
%define ATF_BIAS        4
%define ATF_QGATE       8               ; q and its gate interleaved per head
%define ATF_GATE        16              ; ATTENTION: out *= sigmoid(gate)
%define ATF_PAIRS       32              ; RoPE on adjacent pairs (2i, 2i+1): the
                                        ; rows as llama.cpp's llama files have them
                                        ; (a program that permutes them at upload,
                                        ; perm pairs, asks for halves instead)
%define ATF_VNORM       64              ; ROPE_KV: v through an RMSNorm per head with weights 1
%define ATF_VISK        128             ; ROPE_KV, Gemma 4's ATTENTION: no v rows: v is k before its norm and RoPE
%define ATF_QALONE      256             ; ROPE_KV, ATTENTION (Gemma 4): the rows are q alone, K and V are in the caches already
%define ATF_NOT_PLAIN   (ATF_BIAS | ATF_QGATE | ATF_GATE | ATF_PAIRS | ATF_VNORM | ATF_VISK | ATF_QALONE)
                                        ; what a kernel for the plain form (Qwen3's, Llama's) knows nothing of

; OP_STEER: filled in by the runtime (steer.inc)
%define STA_SETS        (OPA_AUX + 0)   ; the layer's sets VA, STS_BYTES each; set 0 has no directions
%define STA_ROWS        (OPA_AUX + 8)   ; u32 [B] VA: each row's set (0: set 1 for all)
%define STA_SCALE       (OPA_AUX + 16)  ; VA of one f32, a factor for the rows that come out (0: none)
%define STA_PLACE       (OPA_AUX + 24)  ; u32 the call's place: 1 after the layer, 2 the FFN, 3 the attention
%define STA_COPIES      (OPA_AUX + 28)  ; u32 4: the rows are the four copies of each token's stream, one after the other; 0
%define STS_READ        0               ; a set: f32 [STS_N][K] VA: what each direction reads
%define STS_WRITE       8               ; ... and writes
%define STS_COEF        16              ; {f32 -alpha, f32 -bias} [STS_N] VA; STF_ADD: alpha
%define STS_N           24              ; u32 directions, 0 to 32
%define STS_FLAGS       28              ; u32 STF_*
%define STS_BYTES       32
%define STF_RELU        1               ; (the plan's bits: shared/steercheck.inc)
%define STF_ADD         4
%define STF_COPIES      0xc00           ; how the copies of a stream are taken: 0x400 each, 0x800 their mean, 0xc00 the first
; OP_PLE_IN, OP_PLE_GATE: Gemma 4's per-layer inputs, PIA_N values a layer
%define PIA_W           (OPA_AUX + 0)   ; f32 [PIA_N] VA
%define PIA_EPS         (OPA_AUX + 8)   ; f32
%define PIA_C           (OPA_AUX + 12)  ; f32
%define PIA_C2          (OPA_AUX + 16)  ; f32
%define PIA_N           (OPA_AUX + 20)  ; u32
%define PGA_COL         (OPA_AUX + 0)   ; u32 A1's first column
%define PGA_LDX         (OPA_AUX + 4)   ; u32 A1's row stride in floats
; OP_CONV_L2: A0 qkv in, A2 q out, A1 k out, A3 v out, W0 conv weights
%define CVA_STATE       (OPA_AUX + 0)   ; this layer's conv state VA
%define CVA_NQK         (OPA_AUX + 8)   ; u32 q/k heads
%define CVA_NV          (OPA_AUX + 12)  ; u32 v heads
%define CVA_DK          (OPA_AUX + 16)  ; u32 q/k head dim
%define CVA_DV          (OPA_AUX + 20)  ; u32 v head dim
%define CVA_EPS         (OPA_AUX + 24)  ; f32 L2 eps
%define CVA_LDX         (OPA_AUX + 28)  ; u32 A0's row stride in floats (0: M)
; OP_DELTA: A0 q, A1 k, A3 v, A4 alpha, A5 beta in; A2 out; W0 A_log, W1 dt_bias;
; A6 (optional): a scratch of 2 DTA_NV a row, where a pack may keep a chunk's
; gates (Qwen4: beta and alpha interleaved in one row, A5 = beta | alpha)
%define DTA_STATE       (OPA_AUX + 0)   ; this layer's recurrent state VA
%define DTA_NQK         (OPA_AUX + 8)
%define DTA_NV          (OPA_AUX + 12)
%define DTA_DK          (OPA_AUX + 16)
%define DTA_DV          (OPA_AUX + 20)
; OP_SCALE: A0 in, A2 out, K values a row
%define SCA_C           (OPA_AUX + 0)   ; f32 the factor
; OP_CONV_SSM
%define CSA_STATE       (OPA_AUX + 0)   ; the layer's last three input rows [3][M] VA
%define CSA_LDX         (OPA_AUX + 8)   ; u32 A0's row stride in floats (0: M)
%define CSA_COL         (OPA_AUX + 12)  ; u32 its first column
; OP_SSM_SCAN
%define SSA_STATE       (OPA_AUX + 0)   ; the layer's state VA: SSA_H heads of ceil(P / 32) x N x 32
%define SSA_H           (OPA_AUX + 8)   ; u32 heads
%define SSA_P           (OPA_AUX + 12)  ; u32 channels a head
%define SSA_N           (OPA_AUX + 16)  ; u32 states a channel
%define SSA_G           (OPA_AUX + 20)  ; u32 groups (B and C rows of N a group)
%define SSA_LDZ         (OPA_AUX + 24)  ; u32 A1's row stride in floats
%define SSA_COL         (OPA_AUX + 28)  ; u32 its first step column
; OP_SSM_NORM
%define SNA_W           (OPA_AUX + 0)   ; the norm's weights [M] VA
%define SNA_EPS         (OPA_AUX + 8)   ; f32
%define SNA_HDIM        (OPA_AUX + 12)  ; u32 a group's values
%define SNA_LDX         (OPA_AUX + 16)  ; u32 A0's row stride in floats (0: M)
; OP_GATED_NORM: A0 in, A1 z, A2 out, W0 weights [head dim]
%define GNA_EPS         (OPA_AUX + 8)
%define GNA_HDIM        (OPA_AUX + 12)
; OP_MOE_ROUTE, OP_MOE_GLU
%define MOA_USED        (OPA_AUX + 0)   ; u32 experts a row
%define MOA_FLAGS       (OPA_AUX + 4)   ; u32 1: the top weights renormalized
%define MOA_NEXP        (OPA_AUX + 8)   ; u32 OP_MOE_GLU: experts; with A4 (a scratch
                                        ;  [B, MOA_USED * K]) and A5 (the expert map) a
                                        ;  backend may group a prompt's rows by expert
%define MOA_BIAS        (OPA_AUX + 16)  ; u64 OP_MOE_ROUTE: the router's bias (f32 [M]), 0: none
; OP_MOE_GLU's further choices (rows with PM_MOEX alone take a call that makes one):
%define MOA_BG          (OPA_AUX + 16)  ; u64 biases of gate, up and down (f32, expert-major),
%define MOA_BU          (OPA_AUX + 24)  ;  0: none
%define MOA_BD          (OPA_AUX + 32)
%define MOA_ACT         (OPA_AUX + 40)  ; u32 h of g = gate . x + bg, u = up . x + bu:
%define MOA_ACT_SILU    0               ;  silu(g) u
%define MOA_ACT_OAI     1               ;  gpt-oss's: X sigmoid(1.702 X) (Y + 1), X = min(g, 7),
                                        ;  Y = u held to -7 .. 7
%define MOA_ACT_GELU    2               ;  gelu(g) u
%define MOA_ACT_RELU2   3               ;  relu(u)^2, no gate
%define MOA_SCALE       (OPA_AUX + 44)  ; f32 (OP_MOE_ROUTE) a factor on the weights
%define MOA_DS          (OPA_AUX + 48)  ; u64 a scale an expert on its output (f32 [experts]), 0: none
%define MOA_SUM         (OPA_AUX + 56)  ; u32 0: ascending expert id by fma; 1: rank order, each product
                                        ;  rounded, the first term as it is; 2: none yet (OP_ADDTO has it):
                                        ;  the rows stay in A4, and A2 = max(A2, 0)^2 beside them
%define MOA_ACT_SITU    4               ;  b tanh(g / b) sigmoid(g) b2 tanh(u / b2) (MOA_BETA, MOA_BETA2)
%define MOA_GS          (OPA_AUX + 64)  ; u64 OP_MOE_GLU: a scale an expert on g and u (f32 [experts]), 0: none
%define MOA_BETA        (OPA_AUX + 72)  ; f32
%define MOA_BETA2       (OPA_AUX + 76)  ; f32
%define MOF_TINY        8               ; MOA_FLAGS, OP_MOE_ROUTE: the weights are over their sum + 1e-20
%define MOF_SIGMOID     2               ; MOA_FLAGS, OP_MOE_ROUTE: sigmoid scores, the bias in the choice alone
%define MOF_FUSED       4               ; MOA_FLAGS, OP_MOE_GLU: W0 has each expert's M gate rows, then its M
                                        ;  up rows; W1 is none. Without it and without W1: up alone, no gate
%define GNA_FLAGS       (OPA_AUX + 16)  ; u32 OP_GATED_NORM 1: sigmoid(A1), not silu (Qwen4)
%define GNA_LDZ         (OPA_AUX + 20)  ; u32 A1's row stride in floats (0: M)
; OP_RES_MIX, OP_RES_CTL, OP_CONV_RES, OP_HEADS
%define RXA_N           (OPA_AUX + 0)   ; u32 states
%define RXA_FIRST       (OPA_AUX + 4)   ; u32 the first one's slot
%define RXA_SLOTS       (OPA_AUX + 8)   ; u32 slots a token
%define RXA_EPS         (OPA_AUX + 12)  ; f32
%define RCA_EPS         (OPA_AUX + 0)   ; f32
%define CRA_STATE       (OPA_AUX + 0)   ; the last three input rows [3][M] VA
%define CRA_C           (OPA_AUX + 8)   ; f32
%define CRA_HDIM        (OPA_AUX + 12)  ; u32 a head's channels (with A1)
%define HDA_W           (OPA_AUX + 0)   ; f32 [heads][HDA_HDIM] VA, 0: none
%define HDA_TAU         (OPA_AUX + 8)   ; f32 [positions] VA, 0: none
%define HDA_CACHE       (OPA_AUX + 16)  ; VA of f32 [heads][HDA_RING][HDA_HDIM], 0: A2
%define HDA_NH          (OPA_AUX + 24)  ; u32
%define HDA_HDIM        (OPA_AUX + 28)  ; u32
%define HDA_RING        (OPA_AUX + 32)  ; u32 a power of two
%define HDA_MAX         (OPA_AUX + 36)  ; f32
%define HDA_EPS         (OPA_AUX + 40)  ; f32
; OP_HC_PRE .. OP_HC_ADD
%define HCA_HC          (OPA_AUX + 0)   ; u32 streams
%define HCA_EPS         (OPA_AUX + 4)   ; f32
%define HCA_FLAGS       (OPA_AUX + 8)   ; u32
%define HCA_COL         (OPA_AUX + 12)  ; u32 OP_HC_ADD: A1's first inject column
%define HCA_LDX         (OPA_AUX + 16)  ; u32 OP_HC_ACT: A0's, OP_HC_ADD: A1's row
                                        ;  stride in floats (0: OP_HC_ACT's M,
                                        ;  OP_HC_ADD's HCA_COL + HCA_HC)
; OP_PLE_ROWS
%define PLA_STATE       (OPA_AUX + 0)   ; u64 the last two tokens before the run
%define PLA_N           (OPA_AUX + 8)   ; u32 n-gram size
%define PLA_PER         (OPA_AUX + 12)  ; u32 hash heads per n-gram
%define PLA_EOS         (OPA_AUX + 16)  ; u32 the token that cuts an n-gram
; OP_PLE_MIX
%define PMA_CONV        (OPA_AUX + 0)   ; u64 the conv weights [hc K][kern] VA
%define PMA_STATE       (OPA_AUX + 8)   ; u64 the conv history VA
%define PMA_HC          (OPA_AUX + 16)  ; u32 streams
%define PMA_EPS         (OPA_AUX + 20)  ; f32
%define PMA_N           (OPA_AUX + 24)  ; u32 dilation (the n-gram size)
%define PMA_KERN        (OPA_AUX + 28)  ; u32 conv taps
; OP_QSA_INDEX
%define QSA_RAW         (OPA_AUX + 0)   ; u64 the raw keys [MAXSEQ][hd] (f32) VA
%define QSA_POOL        (OPA_AUX + 8)   ; u64 the pooled keys [MAXSEQ / kpool][hd] (f32) VA
%define QSA_NH          (OPA_AUX + 16)  ; u32 indexer heads
%define QSA_HD          (OPA_AUX + 20)  ; u32 their width
%define QSA_TOP         (OPA_AUX + 24)  ; u32 cells kept (top_k)
%define QSA_KPOOL       (OPA_AUX + 28)  ; u32 cells a block
%define QSA_EPS         (OPA_AUX + 32)  ; f32
%define QSA_ROT         (OPA_AUX + 36)  ; u32 rotary dims
%define QSA_THETA       (OPA_AUX + 40)  ; f32 RoPE base

; ---------------------------------------------------------------------------
; Kernel pack rows (pack_table .. pack_table_end). The first row whose OP,
; WT, LAYOUT, MODE, B class, family, condition and predicate match is used.
; ---------------------------------------------------------------------------
%define PE_OP           0       ; u32 OP_*
%define PE_WT           4       ; u32 WT_*, WT_ANY or WT_NONE
%define PE_IN_FMT       8       ; u32 FMT_* the row reads from IN (0: none)
%define PE_OUT_FMT      12      ; u32 FMT_* bits it writes to OUT
%define PE_MODE         16      ; u32 PM_* bits: the modes the row serves
%define PE_COND         20      ; u32 PC_* condition on M / K
%define PE_KERNEL       24      ; u64 kernel (CPU address in a code image)
%define PE_REGS         32      ; u32
%define PE_SMEM         36      ; u32 shared memory bytes
%define PE_BLOCK        40      ; u32 threads per CTA
%define PE_SLOTS        44      ; u32 launches the row records (1 or more)
%define PE_ARGS         48      ; u64 fn(rdi = cbuf, rsi = OPA, rdx = OPS ctx,
                                ;   rcx = QMD, r8 = second OPA of a fused row):
                                ;   constant bank and grid
%define PE_SHAPE        56      ; u64 fn(rdi = QMD, rsi = OPA, edx = B, rcx = ctx)
                                ;   after the args: grid / kernel for B; 0: none
%define PE_PRED         64      ; u64 fn(rdi = OPA, rsi = ctx, rdx = the next call
                                ;   for a fused row) -> eax 1 match; 0: none
%define PE_FUSE         72      ; u32 0, or the op this row fuses with the next
%define PE_LAYOUT       76      ; u32 LAY_* W0 must have (LAY_ANY)
%define PE_BCLASS       80      ; u32 PB_*: the B the row serves
%define PE_FAM          84      ; u32 0 any, else the family id (numerics profile)
%define PE_CFG          88      ; u32 shared carveout config (0: the graph's default)
%define PE_PF           92      ; u32 program prefetch bytes (0: the graph's default)
%define PE_SIZE         96

; modes (PE_MODE, ops_mode): the runtime records a run's graphs in one mode
; and takes only the rows that serve it
%define PM_FAST         1
%define PM_EXACT        2
%define PM_XTEST        4
%define PM_FTEST        8               ; fast rows that no card has run (TIE_FAST=t)
%define PM_GMF          0x10            ; beside PM_FAST: a Gemma file and a GPU that has run it with the
%define PM_GMX          0x20            ; newer kernels (prog.asm gm_mode); beside PM_EXACT
%define PM_GMQ          0x40            ; beside PM_GMF: ... and its experts' Q5_1 rows as the file has them
%define PM_XATT         0x80            ; beside PM_EXACT: a GPU that has run k_x_attn_p, with room for its chunks (prog.asm xatt_fit)
%define PM_R8           0x800           ; beside PM_FAST: a dense Qwen3 or Qwen3.5 on a Blackwell card that reads prompts in 8 bits (read120_args.inc)
; ... and what a row can do that a call may ask for (graph.asm feat_ok): a call
; that asks takes only rows with the bit, one that does not takes any.
; Never set in ops_mode
%define PM_WINDOW       0x100           ; ATTENTION with ATA_WINDOW
%define PM_SINK         0x200           ; ATTENTION with ATA_SINK
%define PM_MOEX         0x400           ; MOE_ROUTE, MOE_GLU with a bias, or a choice past Qwen's (MOA_*)

%define PB_ANY          3
%define PB_ONE          1       ; B == 1 (decode)
%define PB_MANY         2       ; B > 1 (a prefill chunk)

; conditions on M / K
%define PC_ANY          0
%define PC_K_GE_4096    1       ; K >= 4096
%define PC_K_LT_4096    2
%define PC_KSB_EVEN     3       ; K / 256 even
%define PC_KSB_ODD      4

; ---------------------------------------------------------------------------
; Weight layouts (pack_layouts .. pack_layouts_end): how the pack's kernels
; want each weight type in device memory when a tensor's layout is LAY_PACK.
; ---------------------------------------------------------------------------
%define PL_WT           0       ; u32 WT_*
%define PL_BLK_ELEMS    4       ; u32 elements per source block
%define PL_SRC_BYTES    8       ; u32 GGUF bytes per block
%define PL_DST_BYTES    12      ; u32 device bytes per block
%define PL_ROW_ALIGN    16      ; u32 device row stride alignment
%define PL_AS           20      ; u32 the weight type its device rows are, when not PL_WT (0)
%define PL_CONVERT      24      ; u64 fn(rdi = dst row, rsi = src row, rdx = cols)
%define PL_SIZE         32

; ---------------------------------------------------------------------------
; The runtime's record of a GGUF tensor (what pack_derive reads)
; ---------------------------------------------------------------------------
%define TR_NAME         0               ; u64 name bytes
%define TR_NLEN         8               ; u32
%define TR_TYPE         12              ; u32
%define TR_NE0          16              ; u64 cols
%define TR_NE1          24              ; u64 rows (product of the rest)
%define TR_OFF          32              ; u64 file offset in the data region
%define TR_VA           40              ; u64 device VA (0: not uploaded)
%define TR_STRIDE       48              ; u32 device row stride
%define TR_LAY          52              ; u32 LAY_*
%define TR_SRCSTR       56              ; u32 file row stride
%define TR_NEXT         60              ; u32 hash chain (index + 1)
%define TR_VA2          64              ; u64 exact mode's prompt rows (0: none;
                                        ;   pack_derive_alt): VA, layout, stride
%define TR_LAY2         72              ; u32
%define TR_STRIDE2      76              ; u32
%define TR_PERM         80              ; u32 the device rows' order (the program's
                                        ;   perm: 0 the file's, 1 pairs, 2 partial;
                                        ;   3 pad: the file's TR_PROWS rows, then zeros)
%define TR_PHD          84              ; u32 its group of rows (the head dim)
%define TR_PROT         88              ; u32 partial: the rotary dims
%define TR_PROWS        92              ; u32 partial: the rows it applies to
%define TR_ONLY2        96              ; u32 1: exact mode reads its Q8_0 rows alone
                                        ; (mark_groups), as if it were a Q8_0 tensor
%define TR_USED         100             ; u32 1: a tensor the program reads
%define TR_FTYPE        104             ; u32 the file's type, where the device rows are of
                                        ;   another (PL_AS; 0: TR_TYPE)
%define TR_SRCT         108             ; u32 the file's type of a rewritten tensor, with RC_MARK (recode.inc), or 0
%define TR_SIZE         112

%define KQ_FX_BYTES     (256 * 128 * 64 * 4)    ; stream-K partial tiles (<= 256 CTAs)

; ---------------------------------------------------------------------------
; The run-time context the pack's functions see (rdx / rcx above).
; ---------------------------------------------------------------------------
%define OC_STATE        0       ; u64 state block VA (its layout: pack_state)
%define OC_IDS          8       ; u64 prompt ids VA (u32 [OC_MAX_CHUNK])
%define OC_Q81          16      ; u64 Q8_1 scratch: int8 [max K]
%define OC_Q81_DS       24      ; u64 {d, s} per 32
%define OC_F16P         32      ; u64 packed FP16 scratch [OC_MAX_CHUNK][max K]
%define OC_Q8B          40      ; u64 batched int8 [OC_MAX_CHUNK][max K]
%define OC_Q8B_SC       48      ; u64 batched scales
%define OC_Q8B_SS       56      ; u64 batched per-32 sums
%define OC_FX           64      ; u64 stream-K partial tiles
%define OC_SCRATCH      72      ; u64 argmax scratch
%define OC_ROPE         80      ; u64 host-written RoPE angle table (rows of the chunk)
%define OC_GQA_RECIP    88      ; u32 ceil(65536 / (n_heads / n_kv_heads))
%define OC_GQA_GROUP    92      ; u32 n_heads / n_kv_heads
%define OC_INV_DIM      96      ; f32 1/dim
%define OC_INV_HDIM     100     ; f32 1/head_dim
%define OC_DIM          104     ; u32 model dim (norms)
%define OC_GQA_PAIR     108     ; u32 2 when the group size is even, else 1
%define OC_MAX_CHUNK    112     ; u32
%define OC_B            116     ; u32 B of the graph being recorded
%define OC_START        120     ; u32 its first position (decode: the current one)
%define OC_FAM          124     ; u32 the program's family id
%define OC_SMS          128     ; u32 the GPU's SMs (0: unknown)
%define OC_CHUNK        132     ; u32 rows of the chunk (the head's B: its last row)
%define OC_Q8X          136     ; u64 FMT_Q8XS int8 rows
%define OC_Q8X_SC       144     ; u64 its scales
%define OC_Q8X_SS       152     ; u64 its per-256 sums
%define OC_KQ_FX        160     ; u64 stream-K partial tiles (GGUF-block GEMMs)
%define OC_Q8E          168     ; u64 FMT_Q8E int8 rows [OC_MAX_CHUNK][max K]
%define OC_Q8E_XS       176     ; u64 its xs [max K / 32][ldb]
%define OC_Q8E_XSUM     184     ; u64 its xsum [max K / 32][ldb]
%define OC_SEQ          192     ; u32 positions of the context
%define OC_XATT_N       196     ; u32 slots there are at OC_XATT (prog.asm xatt_fit)
%define OC_XATT         200     ; u64 a prompt's attention, chunk by chunk (k_x_attn_p)
%define OC_SIZE         208
%define XATT_SLOT       2304    ; bytes of a slot (exact_attnp.inc's XP_SLOT)
%define XATT_MOST       116508  ; slots at most: 256 MiB

%define MAX_CHUNK       512     ; tokens per prefill chunk
%ifdef OPS_DRAFT
%define OPS_MTP                         ; drafting with the model's own layer (draft.inc): the sm86 build, and Blackwell's and gfx11's, which set it alone
%endif
%define DR_LANES        4       ; tokens that a pass takes side by side at most (draft.inc)
%ifdef AMD_OPS                         ; the argmax's scratch of a lane: 512 waves' {f32, u32} (gfx11's k_argmax1)
%define LANE_SCRATCH    4096
%else
%define LANE_SCRATCH    2048
%endif
; what of fast mode's own programs a Blackwell card takes by itself (cards120.inc)
%define CARD_OSS        1               ; gpt-oss's programs for a prompt's experts and Q8_0 matrices (moe_fast_args.inc)
%define CARD_EXPERTS    2               ; those for experts in 4 and 5 bits: Gemma 4, Qwen3.5, 3.6 and Qwen4 (the same)
%define CARD_ATT8       4               ; the mixtures' attention and delta rule on 8-bit products (read120_args.inc); on a DGX Spark cards.s's g_next
%define CARD_TOKEN      8               ; one token's Q4_K products (gemv120_args.inc)
%define CARD_KEEP       16              ; a DGX Spark's: the experts' converted rows kept beside the model (gpu/arm64/moe.s)
%define CARD_KEEP_FAST  32768           ; a DGX Spark's: ... in fast mode, where they are the Q6_K ones alone
%define CARD_LONG       32              ; the longer chunks for gpt-oss and Qwen4's fast mode too: all but Lightning, which no DGX Spark has read so (cards.s)
%define CARD_LONG_ALL   64              ; the longer chunks for every mixture.  Without it not for gpt-oss, Lightning and Qwen4's fast mode (gpu/arm64/cards.s)
%define CARD_NEXT       256             ; a DGX Spark's CARD_ATT8: the newer attention of Qwen's mixtures, k_fx_q80 for their Q8_0 matrices, Qwen4's others in 8 bits
%define CARD_WIDE       4096            ; Gemma 4's attention for a prompt with a group's heads together (gemma_args.inc, p_gw); not a DGX Spark's
%define CARD_SHARE      16384           ; one token after a long prompt: its positions shared out among CTAs (heads_args.inc hl_card); not a DGX Spark's
%define CARD_FEW4       2048            ; CARD_FEW for Qwen4 alone
%define CARD_ONE        512             ; a DGX Spark's: one written token of Qwen's mixtures in even shares of the rows (gpu/arm64/moe.s, ONE_TOKEN)
%define CARD_LANES      1024            ; a DGX Spark's: ... with branches of a layer side by side (gpu/arm64/rec.s, "Lanes")
%define CARD_TILES      8192            ; a DGX Spark's: a prompt's router, F32 alpha and beta and 8-bit rows of Qwen's mixtures by the kernels that read a row once for many products (gpu/arm64/moe.s, IN_TILES)
%define CARD_GUESS      65536           ; a DGX Spark's: guesses with the model's own layer by themselves; without it where --guess or --guess-layer asks (gpu/arm64/draft_nv.inc)
%define CARD_FEW        128             ; fast mode's own programs for a prompt of 16 tokens on, not of 128 (gpu/arm64/moe.s)
%define BIG_CHUNK       2048    ; ... of a file that OC_MAX_CHUNK is larger for (prog.asm rows_max)
%ifdef OPS_DRAFT
%define OPS_BIG                    ; a build that has such chunks: sm86, and sm120 (ops_sm120.sh)
%define OPS_KEEP                   ; ... and that keeps the experts' rows of exact mode (prog.asm keep_rows): the same two
%endif

; graph kinds (ops_begin): carveout and prefetch defaults of their launches
%define GK_DECODE       0
%define GK_BATCH        1

; family ids (PE_FAM; the program header's)
%define FAM_QWEN3       1
%define FAM_QWEN35      2

%endif
