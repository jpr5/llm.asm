; ============================================================================
; gpu/bm/ops/ops.inc -- the op interface of TIE's GPU engine.
;
; Four layers meet here (decision 52):
;
;   model family    gpu/bm/families/<family>.asm: the forward pass written as
;                   ops on weights and activations (OP_*, below). It knows
;                   tensor shapes and weight types, never kernels or GPUs.
;   op runtime      gpu/bm/ops/graph.asm: records ops into graphs (one per
;                   entry point: a decoded token, a prefill chunk), picks the
;                   kernel for each from the kernel pack, converts activation
;                   formats between producer and consumer, chains the
;                   launches and runs a graph with one submit.
;   kernel pack     gpu/bm/packs/<isa>.asm: ONE table per ISA, op x weight
;                   type (x condition) -> kernel, registers, shared memory,
;                   block, its argument writer and its launch shape; plus the
;                   device layout of each weight type. sm86 today.
;   family adapter  gpu/bm/family.inc: memory, copies, launch descriptors,
;                   submit and wait (GA10x, the null family, Linux NVRM).
;
; A family adds a model by writing its graph in ops; a pack adds or
; replaces a kernel by adding a table row (no model code changes); an
; adapter adds hardware without touching either. Fast and exact are two
; modes of the same table (PE_MODE): a pack may register an exact kernel
; for an op; the runtime picks rows of the mode it was built for.
; ============================================================================
%ifndef TIE_OPS_INC
%define TIE_OPS_INC

; ---------------------------------------------------------------------------
; Weight types: GGML's type numbers (the GGUF file's), or WT_NONE for ops
; without a weight.
; ---------------------------------------------------------------------------
%define WT_F32          0
%define WT_F16          1
%define WT_Q8_0         8
%define WT_Q4_K         12
%define WT_Q6_K         14
%define WT_NONE         0xffffffff
%define WT_ANY          0xfffffffe      ; pack rows only: any weight type

; ---------------------------------------------------------------------------
; Activation formats (bit flags). An activation is f32 unless a producer
; wrote another form for the consumer that asked for it.
; ---------------------------------------------------------------------------
%define FMT_F32         1       ; f32 rows
%define FMT_Q8_1        2       ; int8 + {f32 d, f32 sum/8} per 32 (one row)
%define FMT_F16P        4       ; FP16 in the HMMA B-fragment order (B rows)
%define FMT_Q8          8       ; int8 + f32 scale per 32 (B rows)
%define FMT_Q8S         16      ; FMT_Q8 plus per-32 sums (q8_1-style, B rows)

; ---------------------------------------------------------------------------
; Ops. "Decode" ops act on one token; "_B" ops on the B tokens of a prefill
; chunk (B is a run-time value: the pack's shape functions size the grids).
; Arguments (struct OPA below) are listed per op as
;   W (weight), IN, IN2, OUT (activations), M, K, ADD, LDY, AUX[0..]
; ---------------------------------------------------------------------------
%define OP_EMBED        1       ; OUT[dim] = row state.tok of W            (K = dim)
%define OP_EMBED_B      2       ; OUT[B, dim] = rows ids[0..B) of W        (K = dim)
%define OP_NORM         3       ; OUT = rmsnorm(IN) * AUX0 (weights VA)    (K = dim)
%define OP_NORM_B       4       ; the same over B rows
%define OP_MATVEC       5       ; OUT[M] (+)= W[M,K] IN[K]                 (ADD)
%define OP_GEMM         6       ; OUT[B,M] (+)= IN[B,K] W[M,K]^T           (ADD, LDY)
%define OP_ATTN         7       ; decode attention: IN = q|k|v of the token;
                                ; q/k norm, RoPE, KV store at state.pos,
                                ; GQA over [0, pos]; OUT[q_dim]. AUX: see ATA_*
%define OP_ROPE_KV_B    8       ; IN = PQKV[B, q|k|v]: q/k norm + RoPE in place,
                                ; k/v stored at start_pos + b. AUX: ATA_*
%define OP_ATTN_B       9       ; causal GQA of the chunk: IN = PQKV, OUT[B, q_dim]
%define OP_SWIGLU       10      ; OUT[M] = silu(IN[M]) * IN2[M]            (M)
%define OP_SWIGLU_B     11      ; OUT[B,M] = silu(IN) * IN2, rows LDY apart (M, LDY)
%define OP_ARGMAX       12      ; state.out_tok = argmax IN[M]             (M)
%define OP_LAST_ROW     13      ; OUT[K] = IN[B-1, K]                      (K)
%define OP_QUANT        14      ; runtime only: IN f32 -> the format a consumer reads
%define OP_COUNT        15

; ---------------------------------------------------------------------------
; One op call (the model fills it; ops_record reads it).
; ---------------------------------------------------------------------------
%define OPA_OP          0       ; u32 OP_*
%define OPA_WT          4       ; u32 WT_* of W
%define OPA_W           8       ; u64 device VA of W (its device layout: pack)
%define OPA_WSTRIDE     16      ; u32 W row stride in bytes (device layout)
%define OPA_M           20      ; u32
%define OPA_K           24      ; u32
%define OPA_ADD         28      ; u32 1: accumulate into OUT
%define OPA_IN          32      ; u32 activation handle (ops_act)
%define OPA_IN2         36      ; u32
%define OPA_OUT         40      ; u32
%define OPA_LDY         44      ; u32 OUT row stride in elements (0: M)
%define OPA_AUX         48      ; u64 x 16, op-specific
%define OPA_IN_VA       176     ; runtime: IN's f32 VA (filled by ops_record)
%define OPA_IN2_VA      184
%define OPA_OUT_VA      192
%define OPA_FMT         200     ; runtime: the format this record reads / writes
%define OPA_SIZE        208

; OP_ATTN / OP_ROPE_KV_B / OP_ATTN_B auxiliaries
%define ATA_QNORM       (OPA_AUX + 0)   ; q norm weights VA
%define ATA_KNORM       (OPA_AUX + 8)   ; k norm weights VA
%define ATA_KCACHE      (OPA_AUX + 16)  ; this layer's K cache VA
%define ATA_VCACHE      (OPA_AUX + 24)  ; this layer's V cache VA
%define ATA_COS         (OPA_AUX + 32)  ; RoPE tables [max_seq][head_dim/2]
%define ATA_SIN         (OPA_AUX + 40)
%define ATA_NH          (OPA_AUX + 48)  ; u32 n_heads
%define ATA_NKV         (OPA_AUX + 52)  ; u32 n_kv_heads
%define ATA_HDIM        (OPA_AUX + 56)  ; u32 head_dim
%define ATA_KVSTRIDE    (OPA_AUX + 60)  ; u32 KV head stride in bytes
%define ATA_SCALE       (OPA_AUX + 64)  ; f32 1/sqrt(head_dim)
%define ATA_EPS         (OPA_AUX + 68)  ; f32 rms eps
%define ATA_FLAGS       (OPA_AUX + 72)  ; u32 bit0 q/k norm, bit1 FP16 KV, bit2 bias
%define ATA_BIAS        (OPA_AUX + 80)  ; q, k, v bias VAs (bit2)
%define NRA_W           (OPA_AUX + 0)   ; OP_NORM*: weights VA
%define NRA_EPS         (OPA_AUX + 8)   ; OP_NORM*: f32 eps

%define ATF_QKNORM      1
%define ATF_F16KV       2
%define ATF_BIAS        4

; ---------------------------------------------------------------------------
; Kernel pack rows (gpu/bm/packs/<isa>.asm, pack_table .. pack_table_end).
; The first row whose OP, WT, MODE and condition match is used.
; ---------------------------------------------------------------------------
%define PE_OP           0       ; u32 OP_*
%define PE_WT           4       ; u32 WT_*, WT_ANY or WT_NONE
%define PE_IN_FMT       8       ; u32 FMT_* the row reads from IN (0: none)
%define PE_OUT_FMT      12      ; u32 FMT_* bits it writes to OUT
%define PE_MODE         16      ; u32 bit0 fast, bit1 exact
%define PE_COND         20      ; u32 PC_* condition on M / K
%define PE_KERNEL       24      ; u64 kernel (CPU address in the pack's code)
%define PE_REGS         32      ; u32
%define PE_SMEM         36      ; u32 shared memory bytes
%define PE_BLOCK        40      ; u32 threads per CTA
%define PE_SLOTS        44      ; u32 launches the row records (1 or 2)
%define PE_ARGS         48      ; u64 fn(rdi = cbuf, rsi = OPA, rdx = OPS ctx,
                                ;   rcx = QMD): constant bank and static grid
%define PE_SHAPE        56      ; u64 fn(rdi = QMD, rsi = OPA, rdx = B, rcx = OPS
                                ;   ctx), at each run of a batched graph: grid
                                ;   and kernel for this B; 0: none
%define PE_SIZE         64

%define PM_FAST         1
%define PM_EXACT        2

; conditions
%define PC_ANY          0
%define PC_K_GE_4096    1       ; K >= 4096
%define PC_K_LT_4096    2
%define PC_KSB_EVEN     3       ; K / 256 even
%define PC_KSB_ODD      4

; ---------------------------------------------------------------------------
; Weight layouts (pack_layouts .. pack_layouts_end): how the pack's kernels
; want each weight type in device memory.
; ---------------------------------------------------------------------------
%define PL_WT           0       ; u32 WT_*
%define PL_BLK_ELEMS    4       ; u32 elements per source block
%define PL_SRC_BYTES    8       ; u32 GGUF bytes per block
%define PL_DST_BYTES    12      ; u32 device bytes per block
%define PL_ROW_ALIGN    16      ; u32 device row stride alignment
%define PL_CONVERT      24      ; u64 fn(rdi = dst row, rsi = src row, rdx = cols)
%define PL_SIZE         32

; ---------------------------------------------------------------------------
; The run-time context the pack's functions see (rdx / rcx above).
; ---------------------------------------------------------------------------
%define OC_STATE        0       ; u64 state block VA: +0 tok, +4 pos, +8 out_tok,
                                ;   +16 B, +20 start_pos, +24 B_pad
%define OC_IDS          8       ; u64 prompt ids VA (u32 [MAX_CHUNK])
%define OC_Q81          16      ; u64 Q8_1 scratch: int8 [max K]
%define OC_Q81_DS       24      ; u64 {d, s} per 32
%define OC_F16P         32      ; u64 packed FP16 scratch [MAX_CHUNK][max K]
%define OC_Q8B          40      ; u64 batched int8 [MAX_CHUNK][max K]
%define OC_Q8B_SC       48      ; u64 batched scales
%define OC_Q8B_SS       56      ; u64 batched per-32 sums
%define OC_FX           64      ; u64 stream-K partial tiles
%define OC_SCRATCH      72      ; u64 argmax scratch
%define OC_CODE_VA      80      ; u64 upstream kernel image VA (sass_kernels_start)
%define OC_PACK_VA      88      ; u64 the pack's own kernels VA (pack_code_start)
%define OC_GQA_RECIP    96      ; u32 ceil(65536 / (n_heads / n_kv_heads))
%define OC_GQA_GROUP    100     ; u32 n_heads / n_kv_heads
%define OC_INV_DIM      104     ; f32 1/dim
%define OC_INV_HDIM     108     ; f32 1/head_dim
%define OC_DIM          112     ; u32 model dim (norms)
%define OC_GQA_PAIR     116     ; u32 2 when the group size is even, else 1
%define OC_MAX_CHUNK    120     ; u32
%define OC_SIZE         128

%define MAX_CHUNK       512     ; tokens per prefill chunk

; graph kinds (ops_begin): carveout and prefetch of their launches
%define GK_DECODE       0
%define GK_BATCH        1

%endif
