// ============================================================================
// gpu/metal/ops.inc -- the GPU op layer as TIE's Metal engine implements it
// (OPLAYER-INTERFACE.md v1, roadmap item 7): op numbers and semantics are
// the shared ones; the op runtime (gpu/metal/opsrt.s) is the arm64 one; the
// backend table and its pack (gpu/metal/backend.s, gpu/metal/pack.s) are
// Metal's.
//
//   family    gpu/metal/qwen3.s: the forward pass as op calls (OPA records);
//             knows tensor shapes and weight types, never kernels or GPUs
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

// ---- one op call (OPA): the family fills it, ops_rec reads it ---------------
.equ OPA_OP,        0       // u32 OP_*
.equ OPA_WT,        4       // u32 W0's GGML type
.equ OPA_W0,        8       // u64 W0: byte offset in the model file
.equ OPA_W1,        16      // u64
.equ OPA_W2,        24      // u64
.equ OPA_M,         32      // u32 output columns
.equ OPA_K,         36      // u32 input columns
.equ OPA_ADD,       40      // u32 1: accumulate into A2
.equ OPA_ROWS,      44      // u32 rows: 0 = the run's B, else this many (the head: 1)
.equ OPA_A0,        48      // u32 activation handles A0 .. A3
.equ OPA_A1,        52
.equ OPA_A2,        56      // out
.equ OPA_A3,        60
.equ OPA_AUX,       64      // op parameters (below)
.equ OPA_SIZE,      160

// AUX of ROPE_KV and ATTENTION (one layer's attention)
.equ AX_QN,         64      // u64 q norm weights (file offset; 0: none)
.equ AX_KN,         72      // u64 k norm weights
.equ AX_KC,         80      // u64 this layer's K cache (arena offset)
.equ AX_VC,         88      // u64 V cache
.equ AX_NH,         96      // u32 query heads
.equ AX_NKV,        100     // u32 kv heads
.equ AX_HD,         104     // u32 head dim
.equ AX_CTX,        108     // u32 cache rows per head
.equ AX_THETA,      112     // f32 RoPE base
.equ AX_EPS,        116     // f32 (NORM too)
.equ AX_SCALE,      120     // f32 1/sqrt(head dim)
.equ AX_FLAGS,      124     // u32 bit 0 q/k RMS norm, bit 1 f16 KV

// ---- activation forms (FMT_F32 shared; the rest are this backend's own) ----
.equ FMT_F32,       1       // f32 rows
.equ FMT_MH,        64      // half rows (the tensor-unit GEMMs' operand)
.equ FMT_MNORM,     128     // not written: rmsnorm(src) * w, computed by the reader
.equ FMT_MSWI,      256     // not written: silu(src) * src2, computed by the reader
.equ FMT_MADD,      512     // f32 rows still owed `+ t` (a prompt GEMM's residual)
.equ FMT_MROPE,     1024    // not written: q/k norm + RoPE, done by the attention

// ---- activation table (opsrt.s): one record per handle ---------------------
.equ AR_OFF,        0       // u64 arena offset
.equ AR_SSQ,        8       // u64 partial sums of squares of row 0 (arena)
.equ AR_W,          16      // u64 MNORM weights (file offset)
.equ AR_ROWB,       24      // u32 bytes per f32 row
.equ AR_FMT,        28      // u32 current form
.equ AR_SRC,        32      // u32 MNORM / MSWI source; MADD: the handle of t
.equ AR_SRC2,       36      // u32 MSWI: up
.equ AR_NSS,        40      // u32 partial sums written for row 0 (0: none)
.equ AR_EPS,        44      // f32 MNORM eps
.equ AR_OPA,        48      // u64 MROPE: the deferred ROPE_KV call (a copy, below)
.equ AR_SIZE,       64
.equ MAXACT,        32

// ---- run context the pack's functions see -----------------------------------
.equ OC_B,          0       // u32 rows of this run (prompt chunk; 1 in decode)
.equ OC_SP,         4       // u32 position of row 0
.equ OC_STEP,       8       // u32 decode step (ARGMAX's output slot)
.equ OC_NOBAR,      12      // u32 1: this launch needs no barrier before it
.equ OC_IDS,        16      // u64 token ids of the run (arena)
.equ OC_STATE,      24      // u64 state block (arena): +0 token, +4 start_pos, +8 B, +12 out_tok
.equ OC_OUTS,       32      // u64 generated ids, one per step (arena)
.equ OC_T,          40      // u32 handle of the runtime's residual scratch
.equ OC_ROWS,       44      // u32 rows of the op being launched
.equ OC_SCRATCH,    48      // u64 the pack's scratch (arena)
.equ OC_SIZE,       64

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

// ---- launch descriptors: a row's argument writer fills one or two ----------
// (the backend runs them in order, with a barrier between)
.equ LD_KERNEL,     0       // u32 pipeline
.equ LD_BYTES,      4       // u32 argument bytes
.equ LD_GX,         8       // u32 threadgroups x
.equ LD_GY,         12      // u32 threadgroups y
.equ LD_TPT,        16      // u32 threads per threadgroup
.equ LD_TGM,        20      // u32 threadgroup memory bytes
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
