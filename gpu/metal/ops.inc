// ============================================================================
// gpu/metal/ops.inc -- the GPU op layer as TIE's Metal engine implements it
// (OPLAYER-INTERFACE.md v2, roadmap item 7): op numbers, the op call record
// and their semantics are the shared ones; the program interpreter
// (gpu/metal/prog.s) and the op runtime (gpu/metal/opsrt.s) are the arm64
// ones; the backend table and its pack (gpu/metal/backend.s,
// gpu/metal/pack.s) are Metal's.
//
//   family    a shared graph program (.opb, qwen3.opb built in), run by
//             prog.s; knows tensor shapes and weight types, never kernels
//   runtime   picks each op's pack row, settles activation forms between
//             producer and consumer, orders launches (barriers only where a
//             launch reads or overwrites what an earlier one wrote)
//   pack      one table, op x weight type x input form x rows -> pipeline,
//             argument writer, grid
//   backend   memory, graphs (command buffers), launch, submit, wait
// ============================================================================

// ---- ops (shared numbers) ---------------------------------------------------
.equ OP_EMBED,      1
.equ OP_NORM,       2
.equ OP_MATMUL,     3
.equ OP_ROPE_KV,    4
.equ OP_ATTENTION,  5
.equ OP_SWIGLU,     6
.equ OP_ARGMAX,     7
.equ OP_LAST_ROW,   8
.equ OP_QUANT,      9
.equ OP_CONV_L2,    10      // Qwen3.5: causal conv4 + SiLU, q / k L2-normalized (CVA_*)
.equ OP_DELTA,      11      // the gated delta rule (DTA_*)
.equ OP_GATED_NORM, 12      // A2 = rmsnorm per head(A0) * W0 * silu(A1)
.equ OP_FFN_GLU,    13      // A2 = silu(A0 W0^T) * (A0 W1^T); A3 a scratch of 2M a row
.equ OP_MOE_ROUTE,  14      // routes: top MOA_USED experts' ids | weights
.equ OP_MOE_GLU,    15      // the routed experts' GLU, weighted
.equ OP_GATE_ADD,   16      // A2 += sigmoid(W0 . A1) * A0 + A3
.equ MOA_USED,      48      // u32
.equ MOA_FLAGS,     52      // u32 1: renormalized
.equ MOA_NEXP,      56      // u32 MOE_GLU: experts (0: not given; the grouped form needs it, A4 and A5)
.equ MOA_BIAS,      64      // u64 MOE_ROUTE: the router's bias (0: none)
.equ MOA_BG,        64      // u64 MOE_GLU: biases of gate, up and down (0: none)
.equ MOA_BU,        72
.equ MOA_BD,        80
.equ MOA_ACT,       88      // u32 MOE_GLU: 0 silu(g) u, 1 gpt-oss's, 2 gelu(g) u, 3 relu(up)^2: W is up, W1 none
.equ MOA_SCALE,     92      // f32 MOE_ROUTE with MOF_SIGMOID: a factor on the weights
.equ MOA_DS,        96      // u64 MOE_GLU: each expert's scale; the sum then goes in rank order (0: none)
.equ MOF_SIGMOID,   2       // MOA_FLAGS, MOE_ROUTE: sigmoid scores, the bias in the choice alone
.equ MOF_PACKED,    4       // MOA_FLAGS, MOE_GLU: W has an expert's gate rows, then its up rows
.equ OP_PLE_IN,     45      // Gemma 4 E: each layer's inputs of a row
.equ OP_PLE_GATE,   46      // A2 = gelu(A0) * A1's columns from PGA_COL
.equ PIA_C,         60      // f32 x 2, u32
.equ PIA_C2,        64
.equ PIA_N,         68
.equ PGA_COL,       48      // u32
.equ OP_SCALE,      17      // A2 = A0 * c
.equ OP_NORM_ADD,   18      // A2 = (A2 + rmsnorm(A0) * W) * the value at RWA_S (0: 1)
.equ OP_SOFTCAP,    19      // A2 = c tanh(A0 / c)
.equ OP_GEGLU,      27      // A2 = gelu(A0) * A1
.equ OP_NORM_MIX,   39      // Gemma 4's norms between two products, in one launch (gpu/bm/runtime/ops/ops.inc)
.equ OP_NORM_MUL,   29      // A2 = rmsnorm(A0) * c * W (0: 1)
.equ RWA_C,         48      // f32 SCALE, SOFTCAP
.equ RWA_S,         64      // NORM_ADD: u64, a weight; NORM_MUL: f32, c.  Weights and eps: NRA_W, NRA_EPS
.equ NXA_C,         60      // f32 NORM_MIX, beside NRA_W and NRA_EPS
.equ NXA_S,         64      // u64 x 6: a value to scale by (0: none), weights
.equ NXA_W1,        72
.equ NXA_W2,        80
.equ NXA_WF,        88
.equ NXA_WR,        96
.equ NXA_WE,        104
.equ OP_ADD_BIAS,   28      // A2 (+)= A0 + W0 (the sum rounded first)
.equ OP_HC_PRE,     20      // Qwen4: rmsnorm of each hyper-connection stream
.equ OP_HC_ACT,     21      // silu(A0 / hc), M columns
.equ OP_HC_MIX,     22      // the streams' mean of A0 sigmoid(A1)
.equ OP_HC_ADD,     23      // A2[s] += 2 sigmoid(A1[col + s] / hc) A0 (flags 1: A2[s] = A0)
.equ OP_HC_CAT,     38      // A2[s] = [A0 | A1[s]], a row of 2 K for each stream (the guessing layer's input)
.equ OP_PLE_ROWS,   24      // the PLE table's n-gram rows
.equ OP_PLE_MIX,    25      // the PLE gate, dilated conv and residual add
.equ OP_FINITE,     48      // are A0's rows finite?  The engine's own (prog.s, finite), in no program: OC_STATE + ST_BAD has a row that isn't, + 1
.equ OP_STEER,      47      // A2 = A0 with a layer's directions taken out, or with ADD A2 + that (steer.s fills it in)
.equ STA_READ,      48      // u64 what they read, K values each (arena)
.equ STA_WRITE,     56      // u64 what they write
.equ STA_SCALE,     64      // u64 the program's: one f32, a factor for the rows that come out (weights), or 0
.equ STA_PLACE,     72      // u32 the program's: 1 after the layer, 2 the FFN, 3 the attention
.equ STA_N,         76      // u32 directions
.equ STA_FLAGS,     80      // u32 the plan's: 1 relu, 4 a vector to add, 0xc00 how several copies are taken
.equ STA_COEF,      88      // u64 a strength and a bias for each, f32
.equ HCA_HC,        48      // u32
.equ HCA_EPS,       52      // f32
.equ HCA_FLAGS,     56      // u32 HC_PRE 1: row B-1 only; HC_ADD 1: set
.equ HCA_COL,       60      // u32 HC_ADD: the first inject column of A1
.equ PLA_STATE,     48      // u64
.equ PLA_N,         56
.equ PLA_PER,       60
.equ PLA_EOS,       64
.equ PMA_CONV,      48      // u64 (file offset)
.equ PMA_STATE,     56      // u64
.equ PMA_HC,        64
.equ PMA_EPS,       68      // f32
.equ PMA_N,         72
.equ PMA_KERN,      76
.equ OP_QSA_INDEX,  26      // Qwen4's QSA indexer: keys kept and pooled, each row's top blocks
.equ QSA_RAW,       48      // u64
.equ QSA_POOL,      56      // u64
.equ QSA_NH,        64
.equ QSA_HD,        68
.equ QSA_TOP,       72
.equ QSA_KPOOL,     76
.equ QSA_EPS,       80      // f32
.equ QSA_ROT,       84
.equ QSA_THETA,     88      // f32

// ---- one op call (OPA): the shared 304-byte record (OPLAYER-INTERFACE v2;
// gpu/bm/runtime/ops/ops.inc on the oplayer branch). The program interpreter
// (prog.s) fills it from a .opb op instruction; ops_rec reads it.
.equ OPA_OP,        0       // u32 OP_*
.equ OPA_WT,        4       // u32 GGML type of W
.equ OPA_W,         8       // u64 W: byte offset in the model file (the weights buffer)
.equ OPA_WSTRIDE,   16      // u32 W row stride in bytes
.equ OPA_M,         20      // u32 output columns (a stacked call: all its matrices' rows)
.equ OPA_K,         24      // u32 input columns
.equ OPA_ADD,       28      // u32 1: accumulate into OUT
.equ OPA_IN,        32      // u32 activation handles (ops_act; 0: none)
.equ OPA_IN2,       36
.equ OPA_OUT,       40
.equ OPA_LDY,       44      // u32 OUT row stride in elements (0: M)
.equ OPA_AUX,       48      // op parameters (below)
.equ OPA_IN_VA,     176     // runtime: the activations' arena offsets
.equ OPA_IN2_VA,    184
.equ OPA_OUT_VA,    192
.equ OPA_FMT,       200     // runtime: the form this call leaves in OUT
.equ OPA_WLAY,      204     // u32 weight layout (Metal: 1, the GGUF's own)
.equ OPA_XCV,       160     // u32 (Metal, MATMUL) exact mode's prompt rows: 2 a layer's Q6_K
                            //   matrix as its Q8_0 rows by the integer route, 4 a Q4_K q / k
                            //   beside a Q6_K v as Q8_0 rows by the float route (prog.s)
.equ OPA_A3,        208     // u32 x 5: A3 .. A7
.equ OPA_M0,        228     // u32 (Metal, in the record's pad) a stacked call: W's rows
.equ OPA_A3_VA,     232
.equ OPA_W1,        272     // u64 stacked: the second matrix
.equ OPA_WT1,       280     // u32
.equ OPA_M1,        284     // u32 its rows
.equ OPA_W2,        288     // u64 the third
.equ OPA_WT2,       296     // u32
.equ OPA_ROWS,      300     // u32 rows of this call (the interpreter: B, or 1 in a head)
.equ OPA_SIZE,      304
.equ NO_ACT,        0xffffffff

// AUX of ROPE_KV and ATTENTION
.equ ATA_QNORM,     48      // u64 q norm weights (file offset)
.equ ATA_KNORM,     56      // u64 k norm weights
.equ ATA_KCACHE,    64      // u64 this layer's K cache (arena)
.equ ATA_VCACHE,    72      // u64 V cache
.equ ATA_COS,       80      // u64 Metal: the rope's theta (f32, low word); angles are
.equ ATA_SIN,       88      //   computed in the kernels, no tables
.equ ATA_NH,        96      // u32 query heads
.equ ATA_NKV,       100     // u32 kv heads
.equ ATA_HDIM,      104     // u32 head dim
.equ ATA_KVSTRIDE,  108     // u32 bytes per kv head in the cache (positions = this / (hd * 2))
.equ ATA_SCALE,     112     // f32
.equ ATA_EPS,       116     // f32
.equ ATA_FLAGS,     120     // u32 ATF_*
.equ ATA_ROT,       124     // u32 rotary dims (0: head dim)
.equ ATA_BIAS,      128     // u64 x 3: q, k, v biases (ATF_BIAS)
.equ ATA_MAXSEQ,    152     // u32
.equ ATA_KPOOL,     156     // u32 ATTENTION with A4 (Qwen4's QSA selection): its block size
.equ ATA_KVOF,      164     // u32 ROPE_KV, ATTENTION, before their caches: layer this - 1's caches (0: its own)
.equ ATA_WINDOW,    160     // u32 ATTENTION: the positions a row sees, its own among them (0: all)
.equ ATA_SINK,      168     // u64 ATTENTION: a sink a head, a score without a value (0: none)
.equ ATF_QKNORM,    1
.equ ATF_BIAS,      4
.equ ATF_F16KV,     2
.equ ATF_QGATE,     8       // q and its gate interleaved per head (Qwen3.5)
.equ ATF_GATE,      16      // ATTENTION: out *= sigmoid(gate)
.equ ATF_PAIRS,     32      // RoPE on adjacent pairs, the file's order (Metal: in both modes)
.equ ATF_VNORM,     64      // ROPE_KV: v through an RMSNorm per head without weights
.equ ATF_VISK,      128     // no v rows: v is k before its norm and RoPE
.equ ATF_QALONE,    256     // the rows are q alone, K and V are in the caches already
// AUX of CONV_L2, DELTA, GATED_NORM (gpu/bm/runtime/ops/ops.inc)
.equ CVA_STATE,     48      // u64 this layer's conv state (arena)
.equ CVA_NQK,       56      // u32 q / k heads
.equ CVA_NV,        60      // u32 v heads
.equ CVA_DK,        64      // u32 q / k head dim
.equ CVA_DV,        68      // u32 v head dim
.equ CVA_EPS,       72      // f32 L2 eps
.equ DTA_STATE,     48      // u64 this layer's recurrent state (arena)
.equ DTA_NQK,       56
.equ DTA_NV,        60
.equ GNA_EPS,       56      // f32
.equ GNA_HDIM,      60      // u32
.equ GNA_FLAGS,     64      // u32 1: sigmoid gate (Qwen4)
.equ OP_CONV_SSM,   32      // Mamba-2: causal conv4 with a bias + SiLU over M columns of A0
.equ CSA_STATE,     48      // u64
.equ CSA_LDX,       56
.equ CSA_COL,       60      // u32 A0's first column
.equ OP_SSM_SCAN,   33      // the state-space heads: A0 = [X | B | C], their steps in A1; W, W1, W2: A, bias, D; A3 a scratch
.equ SSA_STATE,     48      // u64
.equ SSA_H,         56      // u32 heads, channels a head, states a channel, groups
.equ SSA_P,         60
.equ SSA_N,         64
.equ SSA_G,         68
.equ SSA_LDZ,       72
.equ SSA_COL,       76      // u32 A1's first step column
.equ OP_SSM_NORM,   34      // A2 = rmsnorm a group (silu(A0) * A1) * w
.equ SNA_W,         48      // u64
.equ SNA_EPS,       56      // f32
.equ SNA_HDIM,      60      // u32 a group's values
.equ OP_RELU2,      35      // A2 = max(A0, 0)^2
.equ OP_ADDTO,      36      // A2 += A0
// AUX of NORM
.equ NRA_W,         48      // u64 weights (file offset)
.equ NRA_EPS,       56      // f32
.equ NRA_FLAGS,     60      // u32 NRF_*
.equ NRF_LAST,      1       // only the last of the B rows

// ---- activation forms (FMT_F32 shared; the rest are this backend's own) ----
.equ FMT_F32,       1       // f32 rows
.equ FMT_MH,        64      // half rows (the tensor-unit GEMMs' operand)
.equ FMT_MNORM,     128     // not written: rmsnorm(src) * w, computed by the reader
.equ FMT_MADD,      512     // f32 rows still owed `+ t` (a prompt GEMM's residual)
.equ FMT_MROPE,     1024    // not written: q/k norm + RoPE, done by the attention
.equ FMT_Q8E,       2048    // exact mode's matrix input (docs/EXACT.md "Activations"), per row in
                            //   its f32 row's bytes: K int8 codes, K/32 f32 xs, K/32 f32 xsum

// ---- activation table (opsrt.s): one record per handle ---------------------
.equ AR_OFF,        0       // u64 arena offset (of row 0, column AR_COL of the base)
.equ AR_SSQ,        8       // u64 partial sums of squares of row 0 (arena)
.equ AR_W,          16      // u64 MNORM weights (file offset)
.equ AR_LD,         24      // u32 row stride in f32 elements (the base's row)
.equ AR_FMT,        28      // u32 current form
.equ AR_SRC,        32      // u32 MNORM's source; MADD: the handle of t
.equ AR_NSS,        40      // u32 partial sums written for row 0 (0: none)
.equ AR_EPS,        44      // f32 MNORM eps
.equ AR_OPA,        48      // u64 MROPE: the deferred ROPE_KV call (a copy)
.equ AR_BASE,       56      // u32 the handle whose memory this is (itself, or a view's base)
.equ AR_COL,        60      // u32 first column in the base's rows
.equ AR_SIZE,       64
.equ MAXACT,        96

// ---- run context the pack's functions see -----------------------------------
.equ OC_B,          0       // u32 rows of this run (prompt chunk; 1 in decode)
.equ OC_SP,         4       // u32 position of row 0
.equ OC_STEP,       8       // u32 decode step (ARGMAX's output slot)
.equ OC_NOBAR,      12      // u32 1: this launch needs no barrier before it
.equ OC_IDS,        16      // u64 token ids of the run (arena)
.equ OC_STATE,      24      // u64 state block (arena): +0 token, +4 start_pos, +8 B, +12 out_tok
.equ ST_BAD,        32      // u32 in the state block: a row that isn't finite, + 1 (k_finite)
.equ ST_LOOKS,      36      // u32 behind it: how many launches of k_finite have run
.equ OC_OUTS,       32      // u64 generated ids, one per step (arena)
.equ OC_T,          40      // u32 handle of the runtime's residual scratch
.equ OC_ROWS,       44      // u32 rows of the op being launched
.equ OC_SCRATCH,    48      // u64 the pack's scratch (arena)
.equ OC_MVNR,       56      // u32 rows per simdgroup of the GEMV just launched (its partial sums)
.equ OC_NSSN,       60      // u32 PF_SSQN: the partial sums of squares the launch leaves of OUT
.equ OC_SIZE,       64
.equ DR_LANES,      4       // the tokens that a pass takes side by side at most: one and the guesses behind it (draft.s)
.equ STATE_BYTES,   64      // a token's state block

// ---- pack rows (pack.s) -------------------------------------------------------
.equ PE_OP,         0       // u32
.equ PE_WT,         4       // u32 weight type, WT_ANY or WT_NONE
.equ PE_IN,         8       // u32 forms of A0 it reads
.equ PE_OUT,        12      // u32 form it leaves in A2
.equ PE_MODE,       16      // u32 bit 0 fast, bit 1 exact
.equ PE_COND,       20      // u32 PC_*
.equ PE_KERNEL,     24      // u32 pipeline (K_*), or -1: no launch (deferred form)
.equ PE_FLAGS,      28      // u32 PF_*
.equ PE_ARGS,       32      // u64 fn(x0 = OPA, x1 = ctx, x2 = row, x3 = argument buffer)
                            //   -> x0 bytes, w1 groups x, w2 groups y, w3 threads,
                            //   w4 threadgroup memory, w5 second kernel or -1
.equ PE_SIZE,       48

.equ WT_ANY,        0xfffffffe
.equ WT_NONE,       0xffffffff
.equ WT_REST,       0xfffffffd      // a type of types.h
.equ PM_FAST,       1
.equ PM_EXACT,      2
.equ PC_ANY,        0
.equ PC_ONE,        1       // one row
.equ PC_MANY,       2       // more than one row
.equ PF_RESID,      1       // MATMUL ADD with one row: also leaves partial sums of squares
.equ PF_SSQ,        2       // writes partial sums of squares of row 0 (EMBED, LAST_ROW)
.equ PF_ADDT,       4       // MATMUL ADD over rows: writes t, A2 becomes MADD
.equ PF_FOLD,       8       // reads A0 in form MADD and leaves it f32 (adds t in place)
.equ PF_NEEDSSQ,    16      // only when A0 has partial sums of squares
.equ PF_Q35,        32      // ROPE_KV / ATTENTION: only with ATF_QGATE (Qwen3.5's gated attention)
.equ PF_SSQN,       128     // the writer says in OC_NSSN how many partial sums of squares of OUT's row it leaves (0: none)
.equ PF_FAM,        256     // only in a program of fam.h's families (prog_fam)
.equ PF_A345,       512     // writes A3, A4 and A5 beside A2, those that the call names
.equ PF_DRAFT,      1024    // only in the guessing layer (draft.s)
.equ PF_OSS,        64      // ROPE_KV only with biases, ATTENTION only with sinks (gpt-oss)

// ---- launch descriptors: a row's argument writer fills one or two ----------
// (the backend runs them in order, with a barrier between)
.equ LD_KERNEL,     0       // u32 pipeline
.equ LD_BYTES,      4       // u32 argument bytes
.equ LD_GX,         8       // u32 threadgroups x
.equ LD_GY,         12      // u32 threadgroups y
.equ LD_TPT,        16      // u32 threads per threadgroup
.equ LD_TGM,        20      // u32 threadgroup memory bytes
.equ LD_BAR,        24      // u32 1: it waits for what ran before it (a lane's list: lanes.s)
.equ LD_ARGS,       32      // the argument block
.equ LD_SIZE,       256

// ---- backend table (backend.s) ------------------------------------------------
.equ BK_ALLOC,      0       // (bytes, kind) -> u64 device address (arena offset)
.equ BK_UPLOAD,     8       // (dst, src, bytes)
.equ BK_DOWNLOAD,   16      // (dst, src, bytes)
.equ BK_MAP,        24      // (addr) -> CPU pointer
.equ BK_ROWS,       32      // pack rows
.equ BK_ROWS_END,   40
.equ BK_LAYOUTS,    48      // weight layouts (all GGUF: in place)
.equ BK_LAYOUTS_END, 56
.equ BK_GBEGIN,     64      // (kind)
.equ BK_LAUNCH,     72      // (row, OPA, ctx) -> 0 ok
.equ BK_GEND,       80      // () -> graph handle (committed)
.equ BK_GRUN,       88      // (graph) -> 1 done (waits)
.equ BK_SIZE,       96
