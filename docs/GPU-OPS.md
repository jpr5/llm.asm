# The GPU op layer

TIE's GPU engine runs every model family it serves on one op layer: a family
is data (a graph program), the op runtime runs any program, a kernel pack says
which kernel serves each op on one ISA, and a backend encodes and submits the
graphs on one kind of hardware. A new family is a new program, a new kernel a
new pack row, a new GPU or backend a new encoder and pack; none of them edits
the engine.

| piece | where | knows |
|---|---|---|
| graph programs | `gpu/bm/runtime/ops/families/<family>.asm`, NASM source that the macros of `gpu/bm/runtime/ops/opg.inc` write as `.opb` bytes | GGUF metadata keys, tensor names and types, the forward pass as op calls; never kernels or GPUs |
| op runtime | `gpu/bm/runtime/ops/prog.asm` (runs a program), `graph.asm` (records graphs), `tok.asm` (tokenizers), `ops.inc` (the vocabulary) | ops, formats, layouts; picks rows from the pack; never a kernel's arguments |
| kernel pack | `gpu/bm/kernels/<isa>/ops_pack.asm` (+ `kernels/<isa>/*.inc`) | one table per ISA: op x weight type x layout x B class x family (x condition, predicate) -> kernel and its argument writer; each weight type's device layout |
| backend | encoder `gpu/bm/runtime/ops/encoders/qmd3.asm`; family adapter `gpu/bm/<family>/` through `gpu/bm/family.inc` / `bm_env` | launch descriptors, chains, submit, wait, memory |
| host | `gpu/bm/engine.asm` (bare metal and the container's `tie-gpu`, on VFIO or, with `gpu/bm/linux/family.asm`, on NVIDIA's kernel driver), `gpu/bm/linux/main.asm` (`tieops`, a Linux test harness on NVIDIA's driver) | the engine interface: chat template, requests, sampling |

The files have upstream's layout (`00-engine/runtime/ops`, `kernels/sm86/
ops_pack.asm`; "Layout" below). The runtime, the programs, the NVIDIA encoder
and the sm86 pack link into one relocatable blob (`scripts/gpu/ops.sh`: `build/gpu/ops/tops.blob`), which
`gpu/bm/engine.asm` loads below 2 GiB and calls through upstream's `bm_env`
(GPU calls in) and `hal/llm_ops.inc` (reset, encode, piece, prefill, head,
step, commit, info out). The same objects make `tieops` for a Linux GPU box.

Apple's Metal backend implements the same interface on arm64 from the same
`.opb` programs; its contract is in `OPLAYER-INTERFACE.md` beside the work
trees (the C-ABI form of "Backends" below).

## Layout

Upstream's op runtime (#509: `00-engine/runtime/ops`, `kernels/sm86/
ops_pack.asm`) is this one ported into upstream's tree. TIE keeps the same
files, with the same names and structure, under its own GPU paths, so that
once #509 is in upstream, TIE's files differ from upstream's only by TIE's
own additions on top:

| upstream (#509) | TIE |
|---|---|
| `00-engine/runtime/ops/` `ops.inc`, `opg.inc`, `prog.asm`, `graph.asm`, `tok.asm` | `gpu/bm/runtime/ops/`, the same files |
| `runtime/ops/encoders/qmd3.asm` | `gpu/bm/runtime/ops/encoders/qmd3.asm` |
| `runtime/ops/families/programs.asm`, `qwen3.asm` | `gpu/bm/runtime/ops/families/`, and `qwen35.asm` |
| `runtime/ops/tests/` `opdump.py`, `sample.asm`, `sample.dump`, `test_programs.sh` | `gpu/bm/runtime/ops/tests/`, the same files |
| `kernels/sm86/ops_pack.asm` | `gpu/bm/kernels/sm86/ops_pack.asm`, and its includes |
| `runtime/ops/main.asm` (`asm-llm-ops`) | none: TIE's hosts are `gpu/bm/engine.asm` and `gpu/bm/linux/main.asm` (`tieops`) |

Not upstream's files themselves, from the staged tree: #509 is not in
upstream's main, so the tree TIE merges has none of them, and TIE's code
stays out of `00-engine` (`make test-gpu-separation`). The comments in the
shared files name paths as upstream's tree has them (`runtime/ops/...`,
`kernels/sm86/...`): under `gpu/bm/` here.

What TIE has on top, as a few lines in the shared files or in includes of
its own:

- exact mode ("Exact mode" below): `PM_EXACT` / `PM_XTEST`, `FMT_Q8E`,
  `LAY_Q8ROWS`, the `EXACT` expression (byte code 13; upstream's `CHUNK` is
  14), the tensor record's prompt rows (`TR_VA2`, `TR_LAY2`, `TR_STRIDE2`)
  and the run context's `OC_Q8E*` after upstream's fields; the rows, their
  argument writers and kernels in `kernels/sm86/exact_rows.inc`,
  `exact_args.inc`, `exact_code.inc` and `exact_*.inc`;
- Qwen3.5: its program, `FMT_Q8XS`, `LAY_Q8PLANAR`, `OC_Q8X*` and
  `OC_KQ_FX`, the qwen35 tokenizer in `tok.asm`, a head's norm of the last
  row reading the forward's rows, the rows and argument writers in
  `kernels/sm86/qwen35_rows.inc` and `qwen35_args.inc`; the pack's hooks
  (`pack_regime`, `pack_state`, `pack_out_tok`, `pack_tail_batch`,
  `pack_forms`, `pack_derive`) go there for `FAM_QWEN35`;
- `TIE_PROF` in the encoder, the debugging knobs (`TIE_XSTOP`, `TIE_XN`,
  `TIE_CHUNK`), `ops_dump_logits`, the symbols the engine's sampler reads;
- the decode step's gate and up as one GEMV: #509's `qwen3` program reads
  them with two GEMVs in a decode step (`if CHUNK`, the launches
  `asm-llm-gpu` makes), TIE's with one over both in every graph (the runtime
  merges the two adjacent matrices into one call of the same kernel): a
  launch fewer per layer, nothing else changes.

## Ops

One id, one meaning, over the B token rows of the graph being recorded
(B = 1: a decode step). Operand slots: IN (A0), IN2 (A1), OUT (A2), A3..A7
activations; W0 (`w`), W1, W2 weights; op parameters in AUX (`ops.inc`
`OPA_*`, `ATA_*`, `NRA_*`, `CVA_*`, `DTA_*`, `GNA_*`).

| id | op | semantics |
|---|---|---|
| 1 | `embed` | OUT[b] = row `ids[b]` of W0 (dequantized), K columns |
| 2 | `norm` | OUT = rmsnorm(IN) * weight (eps); flag 1: only the last of the B rows |
| 3 | `matmul` | OUT[b, 0..M) (+)= IN[b] W0^T (ADD), row stride LDY. Stacked: W1, W2 (rows M1, ..) continue W0's output columns (q|k|v) |
| 4 | `rope_kv` | per-head q/k RMS norm (flag 1), RoPE on `rot` dims (static cos/sin tables or per-run angles), K and V stored to the layer's cache (flag 2: FP16), q written out (flag 8: q and its gate interleaved per head) |
| 5 | `attention` | causal GQA of q over the cache up to each row's position; flag 16: OUT *= sigmoid(gate); `window` (0: none): a sliding window, below; `sink`: gpt-oss's attention sinks, below |
| 6 | `swiglu` | OUT = silu(IN) * IN2 (M, LDY) |
| 7 | `argmax` | state.out_token = argmax of IN[0..M) |
| 8 | `last_row` | OUT = IN[B-1] (in a head: the forward's rows) |
| 9 | `quant` | runtime only: an activation's f32 rows into the form a consumer reads (`OP_QUANT` rows; also the load-time relayout of a derived weight layout) |
| 10 | `conv_l2` | DeltaNet's causal conv (kernel 4, rolling state) + SiLU on q|k|v, q and k L2-normalized per head; outputs q (OUT), k (IN2), v (A3) |
| 11 | `delta` | the gated delta rule over the recurrent state: q, k, v, alpha (A4), beta (A5); W0 A_log, W1 dt bias |
| 12 | `gated_norm` | OUT = rmsnorm per head(IN) * W0 * silu(IN2) |
| 13 | `ffn_glu` | OUT = silu(IN W0^T) * (IN W1^T); A3 a scratch of 2M per row |
| 17 | `scale` | OUT = IN * c |
| 29 | `norm_mul` | OUT = rmsnorm(IN) * c, times `weight` where the call gives one: a norm without weights, or the router's input of Gemma 4 26B-A4B |
| 18 | `norm_add` | OUT += rmsnorm(IN) * weight (eps), then OUT *= the one value of `scale` where the call gives one: a norm on a sub-layer's output |
| 19 | `softcap` | OUT = c tanh(IN / c), by the steps of docs/EXACT.md "Gemma 4" in both modes |
| 27 | `geglu` | OUT = gelu(IN) * IN2 (M, LDY), the tanh form |
| 30 | `sgate` | OUT = IN * sigmoid(IN2) (M values a row) |
| 37 | `copy` | runtime only: K words a row, IN to OUT (a recurrent state kept aside and put back: [drafting](#drafting-on-sm86)) |
| 38 | `hc_cat` | OUT[b, s] = [IN[b] | IN2[b, s]] for the HC streams s: K values and K values, a row of 2K a stream (Qwen4's draft block) |
| 39 | `norm_mix` | Gemma 4's norms between two matrix products in one launch: A3 = (A3 + rmsnorm(IN) * `wa`) * `scale`, or with IN2 the two normed rows summed and normed with `wf` first; then of the new A3 the norms that the call names (OUT, A4, A5) |
| 40 | `lane` | no launch: the calls after it are in lane `m` ("Branches side by side") |
| 47 | `steer` | OUT = v, or with `add=1` OUT + v: v = IN with the layer's directions taken out ([below](#steering-op-47)) |
| 48 | `finite` | runtime only: 1 + the number of a group of four values of IN's rows that isn't finite into the state block's word 24, nothing when all are (a prompt's rows where they go into the last layer: runtime/ops/finite.inc; and 1 into the word that says that it ran, runtime/ops/pass.inc) |
| 28 | `add_bias` | OUT[b, 0..K) (+)= IN[b] + W0 (F32 [K]); with `add=1` the sum in brackets is rounded first |

*Sliding windows.* `attention`'s key `window=E` (`ATA_WINDOW`) is the number
of positions a row sees, its own among them: the row at position p attends to
`max(p + 1 - window, 0) .. p`, and 0 means all of them. It is an expression of
the layer, so any layers can have one, each its own (`window=(L % 2) ? 0 :
win`). The KV cache keeps every position, or, where every kernel of the layer
can read a ring, only those it needs ("Shorter caches"). In exact mode the chunks
of 512 end where they do without a window, so a row's first one may be short
(docs/EXACT.md). Only rows with `PM_WINDOW` in `PE_MODE` take such a call: the
runtime checks it (`graph.asm`, `feat_ok`), no predicate has to. The rows with
it are written with `ROWF`, `TROWF`, `EROWF`, `XROWF` or `BROWF` (`tie_rows.inc`). The
sm86 pack has them for heads of 64 in exact mode, under test
(`k_x_attn_w_h64`, `k_x_attn_tw_h64`, and for groups of 4 and 8 `k_x_attn_bw_h64`,
a prompt's, and `k_x_attn_cw_h64` with `k_x_attn_mw_h64`, one token's). They take sinks too (`sink=`, `ATA_SINK`, `PM_SINK`): one
f32 a query head, a score without a value.

<a id="branches-side-by-side"></a>*Branches side by side.*  A graph is one chain: a launch starts when the one before it
ends.  Where two parts of a layer need nothing of each other, a program can say so: `lane m=1`
before the calls of one, `lane m=2` before the other's, `lane m=0` after both.  The recorder
(`graph.asm`, "Lanes") marks each launch with its call's lane, also a launch that goes out
later than its call.  The encoder (`encoders/qmd3_forks.inc`) links each lane's launches into a
chain of its own.  The channel starts both chains, and waits for both before it goes on.  Small
launches of one then run while the other's matrix product reads memory.  The int8 scratch of
exact mode's form (`FMT_Q8E`) is there twice for it, and lane 2 has the second half.
Drafting's lanes (`qmd3_lanes.inc`) are another thing: the same launches for two tokens.
The sm86 pack's engines have this (`OPS_LANES`), and Blackwell's for written tokens alone, on an RTX PRO 4500 and not in confidential mode.  On the others `lane` does nothing.
`lane m=3` and `lane m=4` are lanes 1 and 2 on Blackwell alone.  A program asks with `if serves(lane)`: the pack's `OP_LANE` row names the files whose branches have run on such a card.
On Blackwell the graph stays one submit (`encoders/qmd3_dag.inc`).  A launch descriptor there can start two others, and one can wait until two have counted it down.  So the card's scheduler does what the channel
does elsewhere.  The two counters for it, `DEPENDENCE_COUNTER` and `HW_ONLY_DEPENDENCE_COUNTER`, are both set to 2: without the second one the card stops the channel with
`SKEDCHECK36_DEPENDENCE_COUNTER_UNDERFLOW`.  A graph can't begin or end with two branches there.
`TIE_LANES=0` turns it off in `tieops`, and `TIE_LANES=1` leaves it on for written tokens
alone.  `TIE_PROF` turns it off, because it times one launch after the other.  `replay.py`
fails when a launch touches what the chain beside it wrote, and with `--last-first` it runs the
second chain first.

A pack may serve a pair of consecutive calls with one kernel (`PE_FUSE`: the
row names the second op, its predicate sees both): the dense decode's
`rope_kv` + `attention`, Qwen3.5's decode alpha+beta GEMV and prompt
alpha|beta GEMM. The runtime holds a fusable call until the next one arrives.

### Steering (op 47)

A [steering file](STEERING.md) names a place in the layer.  Every family's program but Inkling's has a `steer` call at each place that its layers have: after the layer, in place, or on
what the FFN or the attention adds, which then goes to a buffer of its own first (`families/steered.inc`).  The calls stand behind `STEER`, the places where the layer that is being recorded has directions:
1 after the layer, 2 the FFN, 4 the attention, their sum, or 0.  So the choice is made when a graph is recorded, and without a file every launch is what it was.  Gemma 4's combined norms are apart in a layer whose
FFN or attention is steered, and Qwen3.5's experts take Qwen4's form of `gate_add` there.

- `runtime/ops/steer.inc` gets the plan from the host (`tie-gpu --steer`, `tieops`' `TIE_STEER_PLAN`), has `shared/steercheck.inc` check it, as the CPU engines do, and puts the
  directions on the card.  A plan that isn't one, a program without a `steer` call, or a GPU without the kernel ends the start: one line, `ops: --steer: ..`, and status 78.
- A list of plans in place of one: each request has one of them, at strengths of its own, or none (`ops_steer_set`, for a slot, between two passes).  The container's worker takes the choice off the request's frame (`shared/steer_rules.inc`), and sets it for every request that starts, also none: nothing of the one before stays in the slot.
  For each place and layer the card has a record of 32 bytes for each slot (addresses, how many directions, flags), and record 0 without directions.
  Before a pass the host writes each row's record number, like the ids.  All rows of a pass are one launch.  A graph has launches only where a file of one of its requests has
  directions, so it's recorded again when those files are others, and a pass in which nobody is steered has none.
- `k_x_steer` (`kernels/sm86/exact_steer.inc`) is one kernel for both modes, with the steps of [EXACT.md](EXACT.md#steering): sixteen warps for a token's row.  Warp w reads the directions
  w and w + 16, 32 lanes for the 32 sums; the coefficients meet in shared memory; behind the barrier each warp writes its blocks.  Qwen4's four copies of the stream are four rows of a token (`copies=`): the record's flags say whether each is taken by itself, the first alone, or all by their mean, which the first one's workgroup then does for the four.  A call takes up to 32 directions, and leaves out one whose strength is 0.
- With one plan the rows of several requests have the same steering, and so has a prompt that is kept.  With a list a kept prompt has to be of the same steering too: the owner that the server names covers it.
- `x_steer_ran` (`dense_args.inc`) lists the models and GPUs that have run it.  Everything else refuses, unless a test asks (`TIE_EXACT=t`, `TIE_FAST=t`).  The V710's pack (gfx11) has `k_steer`, the same steps in a workgroup of eight waves, and a row for tests alone: it is right on the emulator, and no card has run it.  The other AMD packs and Volta's have no row for it.

`make test-gpu-steer-kernel` has the kernel on the emulator against the contract's arithmetic, `make test-gpu-steer` a small model against the CPU engine with the same plan, several
requests in a pass, a kept prompt and refused plans, `make test-gpu-builds` whether every GPU's engine assembles and links with the module and without it, `make test-gpu-steer-sm120` the Blackwell build, `make test-gpu-steer-gfx11` the V710's kernel and a small model with it on the emulator, and `make test-gpu-steer-worker` the container's worker and server.

### Mixture of experts (ops 14-16)

Three ops serve every mixture-of-experts family on every backend: Qwen3.5 /
Qwen3.6 (`qwen35moe.asm`, a shared expert), Qwen3 (`qwen3moe.asm`:
Qwen3-30B-A3B, no shared expert) and Qwen4 (`qwen4.asm`, `qwen4exp`). A
program names the experts' stacked GGUF tensors (`ffn_gate_exps`,
`ffn_up_exps`, `ffn_down_exps`, expert-major) and the router; how a pack
groups the tokens by expert is the pack's (activations it keeps as its own
forms, as the matmuls' Q8 forms), never the program's.

| id | op | semantics | exact mode (the CPU engines' bytes, `aarch64/moe.inc`) |
|---|---|---|---|
| 14 | `moe_route` | per row b: `l_e = A0[b] . W0[e]` for the M experts (W0 F32 [K, M]); the top `used` by (larger logit, then lower id; -0 as +0, NaN as -inf), in that rank order; their weights `exp(l_j - l_0)` renormalized (`flags` 1: softmax over all then the chosen renormalized, the same values). OUT[b] = the `used` ids (u32), then their weights (f32) | each `l_e` one f32 dot in the order of `dot_f32_avx2`; `e_j = (float)exp_f64((double)(l_j - l_0))`, S their f32 sum in rank order, `w_j = e_j / S` (correctly rounded) |
| 15 | `moe_glu` | per row b and route j: `h_j = silu(gate_e . A0[b]) * (up_e . A0[b])` (W0, W1: the experts' gate and up rows, M of K each), `y_j = down_e . h_j` (W2: K rows of M); OUT[b] = `sum_j w_j y_j`, or with `add=1` OUT[b] += that sum (the sum rounded first). A3 a scratch [B, used * M]; `nexp` with A4 / A5: Qwen4's expert map | the inputs quantized as the matmuls' (`FMT_Q8E` blocks of 32); every row one integer dot per block then the block's fma; `h_j` quantized on its own; the sum `fma(w_e, y_e, ... fma(w_e0, y_e0, 0))` over the routes in ascending expert id (not rank), then `+ OUT` when adding |
| 16 | `gate_add` | OUT += sigmoid(W0 . A1) * A0 + A3 (W0 F32 [K]: the shared expert's gate; A0 its output; A3 the routed sum, optional) | `gs = (float)(1 / (1 + exp_f64(-(W0 . A1))))`; `t = fma(gs, A0, A3)` (A3 the ascending-id chain above, computed into it without add), then OUT + t |

No op adds into the residual in another order: the experts' sum is one
f32 chain from zero, rounded, then added (qwen3moe: `moe_glu ... out=x
add=1`), or joined with the shared expert by `gate_add`'s single fma first
(qwen35moe). A pack is free to group tokens by expert (upstream's three-pass
router: counts per expert, a scan, a scatter into compact (expert, token,
rank) descriptors; then one grouped GEMM per matrix over each expert's tokens,
gate and up with SwiGLU in shared memory, down with the route's weight), as
long as each output row's chain keeps that order in exact mode; in fast mode
the order of the chain is the pack's (upstream adds in rank order).

On NVIDIA (sm86) the three ops run in fast mode on upstream's own kernels
(`00-engine/kernels/sm86/qwen35-moe/host_graph.asm`, the MoE section, as
`q35_*`; the multi-arch engine's `kernels_sm86.o` / `kernels_moe.o` as `ma_*`,
`multi-arch/moe_graph.inc` for Qwen3-30B-A3B's Q6_K down and its attention),
with three small kernels of the pack's own (`kernels/sm86/moe_kernels.inc`).
The rows are in `qwen35_rows.inc`, their writers in `moe_args.inc`:

| op | B | fast mode |
|---|---|---|
| `moe_route` | 1, K 2048 | `k_router_gemv2048`, `k_moe_router_topk_256` straight into the routes |
| `moe_route` | 16 or more | `k_gemm_f32_hmma_sm86` (the logits), `k_moe_router_topk_256` |
| `moe_route` | other | `k_gemv_f32_4w`, `k_moe_router_topk_256` |
| `moe_glu` | 1 | `k_moe_gate_up_dp4a` on the Q8_1 row, `k_moe_down_q5k_accum` / `_q4k_accum` (Q6_K down: `ma_k_moe_down_q6k`, `ma_k_moe_scatter_add`) |
| `moe_glu` | 16 or more | the bucketing `k_moe_bucket_p1_cnt`, `_p2_scan`, `_p3_scatter`; `k_moe_grouped_q4k_hmma` (gate \| up, SwiGLU); `k_moe_grouped_q5k_hmma` / `_q4k_down_hmma` with the route's weight; `k_moe_scatter_add` (writes, or adds when `add=1`). Q6_K down (some of Qwen3-30B-A3B's, Qwen3.5's, 3.6's and Qwen4's layers): the same bucketing and gate \| up, then `ma_k_grouped_q6k` on those rows, by expert, with the route's weight, and `ma_k_moe_scatter_add` (`q_mg6_lists`) |
| `moe_glu` | other | `k_moe_gate_up_swiglu_q4k`, the down accumulators per row (Q6_K: `ma_k_moe_down_q6k`, `ma_k_moe_scatter_add`) |
| `gate_add` | any | `k_gate_add` (the pack's: one block per row, the gate's dot, `sigmoid`, `OUT += gs * A0 + A3`) |

**Mixes of types.**  A file in 4, 5 or 6 bits has its experts in several types, by layer: gates and ups in Q4_K, Q5_K, Q6_K, Q8_0 or (Qwen4) IQ4_XS, the down
matrix beside them in Q4_K, Q5_K, Q6_K or Q8_0.  Where the table above has no kernels for a pair, and in exact mode, `mixes_rows.inc`'s rows
take it: exact mode's launches (`x_mg_grp`, `x_mg` in `exact_moe_args.inc`), which look at the type of each matrix by itself.  A chunk's go by lists of
tokens, Q5_K and Q6_K rows made into Q8_0 rows for the launch that reads them, as many experts at a time as 64 MiB hold; a few tokens' go on the file's blocks, or on
Q8_0 rows as they are.  Fast mode on sm86 has upstream's grouped kernels for a chunk with gates in Q5_K or Q6_K and a Q6_K down.  Unsloth's Qwen4 UD-Q4_K_M and
Qwen3.6-35B-A3B UD-Q5_K_M ran on an L40S and an RTX PRO 4500, its UD-Q6_K on the L40S, December 31, 2026; gates in Q8_0, IQ4_XS beside a Q6_K down and Q4_K
beside a Q8_0 one have run on no card and are under test.  The shared expert's matrices are Q8_0 rows made at load, in exact mode, and on Blackwell in fast mode where they are Q5_K or Q6_K.

| Qwen3.6-35B-A3B, tokens/s | Reads 512 | 2,048 | 8,000 | Writes |
|---|---|---|---|---|
| UD-Q5_K_M on an L40S | 8,054 | 12,032 | 11,436 | 163.8 |
| UD-Q6_K on an L40S | 7,364 | 10,410 | 9,949 | 160.6 |
| llama.cpp v1.2.0, the same file | | 12,556 | 12,448 | |
| UD-Q5_K_M on an RTX PRO 4500 | 3,029 | 6,056 | 5,739 | 147.6 |
| llama.cpp v1.2.0, the same file | 6,285 | 8,425 | 8,071 | 176.1 |

On Blackwell two thirds of a chunk's time there are the rows being made and the exact GEMM that reads them; `moe_fast.inc`'s kernels for Q5_K blocks take the
gates and ups under test (`p_fx_q35`, `fx_lists`).

The routes' layout is the ops' (per row the `used` ids, then their
weights). Upstream's kernels read and write them split (ids [B, used],
weights [B, used]); for one row the two forms are the same bytes. For a
chunk the pack keeps the split form as a pack form of the routes in its own
scratch (`moe_alloc`: one allocation for the router's logits, the split
routes, the bucketing's counts, offsets and descriptors), owned by the
routes' activation: `moe_route` writes it and converts to the ops' rows
(`k_moe_rt_rows`); a `moe_glu` whose routes the pack does not own converts
the other way first (`k_moe_rt_split`). No op's semantics changed.

The shared expert (`ffn_glu` on Q8_0: `k_shared_gu_q8_dp4a` for one row;
the IMMA GEMMs for a chunk, gate and up adjacent as one GEMM, then
`k_swiglu_quant_q8_xs`) and the Q8_0 matmuls (`k_gemv_q8_dp4a` on the Q8_1
row, two of one input as one multi-projection launch; the IMMA GEMMs
64x128 / 64x64 / 16x16sk4 on the `FMT_Q8XS` rows, by upstream's tile
rule) are rows of the same file. qwen3moe's attention is the dense
program's form (q | k | v in one row, static RoPE tables) on the
multi-arch kernels: `k_fused_qk_rope_gqa_f16` (decode: norm, RoPE, the
cache and attention in one launch), `k_qk_norm_rope_kv_batch_f16`, then
`k_causal_gqa_batch_f16_outf32` / `_hmma_batch_f16_outf32` (more than 32
rows). `programs.asm` lists `qwen35moe` and `qwen3moe` for NVIDIA.

On Ada a prompt's Q8_0 matmuls take `k_k80_imma_128`, whose tiles have
128 rows by 128 tokens (`kq128.inc`).  A launch is whole tiles where their rounds leave few SMs idle.
Else its tiles are split between CTAs along K, and `k_kq_fixup_128w` adds up the parts (`kg80_ctas` in
`kq128_args.inc`).  The shared expert's gate and up go the same way when they aren't adjacent in the file
(`q_sgu80`).  F32 rows of 2,048 values, those of the router, `ssm_alpha` and `ssm_beta`, take `k_dot_f32_4` (`fast35.inc`):
four rows by eight tokens a CTA, with the bytes of `k_gemv_f32_4w`.

The experts' prompt GEMMs are upstream's, with one change that `scripts/gpu/moe_ahead.py` makes at the
build: each workgroup has the rows of a later one come into the L2 cache, as
[Nemotron's](#mamba-2-on-sm86-nemotron-3-nemotron-35-granite-40-h) do.  Qwen3-30B-A3B's kernels get it
too.  The answers are the same bytes, and no load leaves the matrix: `make test-gpu-iq4xs` checks both
(`test_moe_ahead.py`).  `q_mg_ahead` in `moe_args.inc` says how much later: half as many workgroups as the L4 or the L40S
runs at once (`MG_GU`, `MG_DN`).  Twice that was no faster.  An A10G has none, its L2 cache doesn't hold them.

One token's gate and up, and the Q6_K down, have a second form that `scripts/gpu/row_ahead.py` makes at the build: a warp first has
its rows come into the caches in one piece, since memory gives the 144 or 210 bytes that they load at a time far below its rate.
An L4 takes them.  The Q4_K down (`k_moe_down_q4k_accum`), whose warps read a short row of each expert, was slower that way.  The
answers are the same bytes: `make test-gpu-row-ahead` compares them with the kernels without those loads, and checks that no load
leaves a row, here and for [Nemotron's rows](#mamba-2-on-sm86-nemotron-3-nemotron-35-granite-40-h).

Upstream's `prepare_imma_weights` planar Q8_0 copies (`LAY_Q8PLANAR`) are
made in place: the pack's `pack_derive` says so (`ecx` 1), the runtime
relayouts each matrix into a scratch (the largest activation buffer if it
is big enough, else one allocation the size of the largest matrix) and
copies it back over the GGUF bytes (`k_copy16`), so a file of Q8_0 layers
needs no second copy (Qwen3.5-35B-A3B: 21278 MiB allocated in all,
against 22706 with copies).

On the GPUs (Sat Dec 19, 2026; session tie-moegpu-gpu1: an A10G g5.xlarge
and an L4 g6.xlarge, NVIDIA 610.43.02; Qwen's Qwen3-30B-A3B-Q4_K_M and
Unsloth's Qwen3.5-35B-A3B-Q4_K_M from Hugging Face, sha256 checked;
llama.cpp's latest release built with CUDA 12.8). Fast mode: the P86
prompt as 36 raw ids, 16 greedy tokens. Qwen3-30B-A3B writes the CPU
engine's exact tokens on both GPUs, its prompt logits at cosine 0.99992
(A10G) / 0.99981 (L4) from the CPU's exact ones, the same argmax and top
10; Qwen3.5-35B-A3B writes the same 16 tokens on both GPUs (a coherent
answer; the x86 CPU engine refuses Unsloth's template and upstream's own
qwen35 engine did not start beside it, so no reference logits). Device
memory at most 20,903 MiB (Qwen3-30B-A3B) and 21,251 MiB (Qwen3.5-35B-A3B).
`tieops MODEL lbench 512 128 1`, three runs (they agree within 1%),
against `llama-bench -p 512 -n 128 -r 3` with flash attention off / on
(tok/s):

| GPU | model | TIE pp512 | llama.cpp pp512 (fa 0 / 1) | TIE tg128 | llama.cpp tg128 (fa 0 / 1) |
|---|---|---|---|---|---|
| A10G | Qwen3-30B-A3B | 4,333 | 2,506 / 2,792 | 168.8 | 149.2 / 158.2 |
| A10G | Qwen3.5-35B-A3B | 4,580 | 1,536 / 1,536 | 135.9 | 119.7 / 120.1 |
| L4 | Qwen3-30B-A3B | 3,050 | 2,057 / 2,285 | 101.2 | 96.1 / 103.4 |
| L4 | Qwen3.5-35B-A3B | 2,958 | 1,362 / 1,362 | 78.7 | 74.1 / 74.6 |

The one shortfall: Qwen3-30B-A3B's tg128 on the L4, 101.2 against
llama.cpp's 103.4 with flash attention (above its 96.1 without); it is ahead with its rows in one piece ([below](#mixture-of-experts-ops-14-16)). The
emulator (`replay.py`, the synthetic files of `moegpu-run/gen.py` at the
real shapes) gives the CPU engine's argmax at cosine 0.99975 or more for
prompts of 1 and 17 ids (Qwen3-30B-A3B's shapes) and 1, 17, 40 (Qwen3.5's).

Exact mode on sm86 (both families, `EROW`: `TIE_EXACT=1`;
`kernels/sm86/exact_moe.inc`, `exact_gemmg.inc`, `exact_gemvg.inc`, writers
in `exact_moe_args.inc`) follows the CPU engines' Qwen3.5 loaders
(`shared/gguf.asm` `gg_et35`): Q4_K matrices are Q4_K rows, every other type
Q8_0 rows (Q5_K and Q6_K by the integer route, a Q4_K embedding by the float
route). The file stays on the device as it is (`weights gguf`), without a
second copy of any weight: a Q5_K or Q6_K matrix (attn_v, the experts' down
rows, the LM head) becomes Q8_0 rows as it is read, by the integer route's
steps (`XQ6G`, the dense pack's `XQ6W` on the GGUF block, its two divisions
by reciprocals that give the same bytes), and qwen35moe's Q8_0 matrices are
put into the exact GEMMs' row format in place at load (`k_x_ip_q80`).

Up to 15 tokens a matrix product is a GEMV with eight lanes a row
(`k_x_gv_q4kg`, gate and up in one launch; `k_x_gv_q5kg`, `k_x_gv_q6kg`).
From 16 on it is a GEMM of 64 rows by 32 tokens a CTA (`k_x_gm_q4kg`; Q5_K
and Q6_K rows first become Q8_0 rows in 64 MB of scratch, `k_x_cvf_q5kg`,
`k_x_cvf_q6kg`, as many experts at a time as fit, then `k_x_gm_q80`), and the
experts' products run by expert: `k_x_bucket` lists each expert's (token,
route) pairs, and the GEMM reads an expert's rows once for 32 of them. Every
kernel takes the contract's float steps block by block for each output, so
its bytes do not depend on B, the chunking or the tile.

An L40S and an RTX PRO 4500 Blackwell have room for more than the model.  There the experts' Q8_0 rows are made once, at load, and kept beside it: those
of the Q5_K and Q6_K down matrices, and of Qwen4's IQ4_XS gate and up ones (`keep_rows` in `prog.asm`, `x_keep_on` in
`exact_moe_args.inc`).  The context, the rows of the larger chunks and the program's reserve come first, and 1 GiB stays
free.  The matrices that fit into the rest are taken in the file's order; the others' rows are made for each chunk, as
before.  The engine says how much it keeps: `ops: 10880 MiB of the experts' rows for exact mode are kept beside the model`
for Qwen3.5-35B-A3B.  If several containers share the card, `TIE_KEEP_MB=N` limits it to N MiB, 0 to none.  A few tokens at a time, and writing, read the file's rows.  Only on an RTX PRO 4500 writing takes the kept rows of the down matrices.

On an L40S (AWS g6e.xlarge, December 25, 2026) the logits after 40, 600 and 2,048 tokens of Qwen3.6-35B-A3B, and after 40, 600 and 2,040 of
Qwen4-35B-A3B, were the CPU engine's bytes with it.  Qwen3.5-35B-A3B's were the same bytes as without it, also after 32,000 tokens in a context of
32,768.  The ops:

| op | exact row |
|---|---|
| `moe_route` | `k_x_rdots`: `dot_f32`'s 32 lanes and tree, a warp a token and 8 experts, 8 steps in flight; `k_x_route`: the top `used` (NaN as -inf, -0 as +0, larger then lower id), `e_j = (float)exp_f64(l_j - l_0)` in binary64 (`DFMA` / `DMUL`, `FRND.F64`, the exponent field built from the integer as `exp_f64` does), S in rank order, `w_j = e_j / S` by the exact division |
| `moe_glu` | the gate and the up products of each (token, route) into A4 (`[B used][gate \| up]`), `k_x_swiglu` into the experts' FMT_Q8E rows (`x_moe_alloc`), the down products into A4, `k_x_moe_sum`: `acc = fma(w_e, y_e, acc)` from +0 over the routes in ascending expert id, then `fl(OUT + acc)` |
| `gate_add` | `k_x_gate_add`: `dot_f32` with the shared expert's gate, its sigmoid in binary64 (`XD_SIGMOID`, the steps of `moe_sig`), one fma |
| embed, norm (also a chunk's last row), quant, RoPE, attention, argmax, last row | the dense families' exact kernels, attention with 8 query heads to a KV head as two CTAs of 4 (`x_group48`: in these two families only); `k_x_embed_q4kg`, `k_x_embed_q6kg`, `k_x_embed_q80g` for a GGUF embedding |
| the DeltaNet's steps, gated attention (qwen35moe) | Qwen3.5 dense's exact kernels ("Exact mode for Qwen3.5 dense" below) |

Each kernel matches the contract's reference on the SASS emulator
(`exact_ref.c`'s `ref_row_dot`, `ref_dot_f32`, `ref_quant_q8`,
`gguf_to_asmbin.py`'s widenings; the router's steps as `shared/moe.inc`
writes them) byte for byte (the binary64 encodings are ptxas's for
sm_86: `DFMA`, `DMUL`, `DADD`, `FRND.F64`, `F2F` both ways, each with a
write scoreboard as ptxas sets one).

On the GPUs (December 23, 2026, session tie-moex2: an L4 g6.2xlarge and an
A10G g5.xlarge, NVIDIA 610.43.02; Qwen's Qwen3-30B-A3B-Q4_K_M and Unsloth's
Qwen3.5-35B-A3B-Q4_K_M), against the x86 CPU engine with `--exact`, both
models on both GPUs:

- every logit the sampler is given (151,669 a token, 248,077 for the 35B) at
  each of 24 generated tokens after a 48-id chat prompt, and at each of 16
  after a 1,016-id prompt, whose answer passes position 1,024: the same bytes;
- five conversations through the Go server and `tie-gpu`, twice: the same
  answers.

On an L40S (g6e.2xlarge, the same day and driver), against the same engine,
both models: every logit at each of 104 generated tokens after a 930-id prompt,
past position 1,024, and at each of up to 104 after a 40-id one
(`tests/exact/gpu/gen_test.py`); the reference answers, 5 of 5.  The merged
code again on an L4: 24 tokens after both prompts, and the five conversations.

`tieops MODEL lbench 512 128 3`, tok/s, the median of three with `TIE_PROF`
recording; fast mode's from the table above, the L40S's all from its own run
of December 24, 2026 without `TIE_PROF`, with the newer kernels for experts (`x_newe_q3`,
`x_newe_q35`):

| GPU | model | exact pp512 | fast pp512 | exact tg128 | fast tg128 |
|---|---|---|---|---|---|
| A10G | Qwen3-30B-A3B | 2,246 | 4,333 | 107.5 | 168.8 |
| A10G | Qwen3.5-35B-A3B | 1,807 | 4,580 | 75.8 | 135.9 |
| L4 | Qwen3-30B-A3B | 1,582 | 3,050 | 80.0 | 101.2 |
| L4 | Qwen3.5-35B-A3B | 1,311 | 2,958 | 56.5 | 78.7 |
| L40S | Qwen3-30B-A3B | 6,991 | 8,454 | 161.3 | 238.4 |
| L40S | Qwen3.5-35B-A3B | 5,237 | 7,656 | 143.0 | 191.8 |

On that L40S both models' logits after each of 2,000 tokens, and after chunks of 3 to 1,999
tokens of the same text, were the same bytes with the newer kernels as with the older ones, and the
five recorded answers came out.

*Qwen3-30B-A3B* takes prompts in chunks of up to 2,048 tokens in fast mode, if their buffers fit beside the model and
the context (`rows_max`, `rows_fit`), else in shorter ones; exact mode's have 512. Beside llama.cpp v1.2.0
(`-ngl 99 -fa 1`) on the same machines, Qwen's Q4_K_M file, December 25, 2026, tokens/s:

| card | mode | prompt of 512 | of 1,920 | of 4,000 | writing |
|---|---|---|---|---|---|
| A10G | fast | 4,903 | 6,057 | 5,452 | 172.9 |
| | llama.cpp | 4,156 ± 392 | 4,411 | 4,208 | 163.1 |
| L4 | fast | 3,251 | 4,062 | 3,819 | 105.1 |
| | llama.cpp | 2,997 ± 194 | 3,020 | 2,909 | 103.4 |
| | exact | 1,950 | 1,411 | | 84.8 |
| L40S | fast | 10,981 | 13,938 | 12,721 | 248.8 |
| | llama.cpp | 10,779 ± 554 | 10,229 | 9,961 | 239.3 |
| | exact | 7,201 | 5,054 | | 174.1 |

The L4's writing, both lines, is from a session of its own, with the rows in one piece. The five recorded answers came out in exact mode on all three.

*Qwen3.6-35B-A3B* is a `qwen35moe` file with F32 `ssm_alpha`.  It starts on an A10G, an L4, an L40S
and [an RTX PRO 4500](#experts-in-4-bits-on-blackwell) (`q36_ran` in `prog.asm`), in fast and exact mode.  Unsloth's UD-Q4_K_M file ran on the first three on
December 25, 2026 (AWS g5.xlarge, g6.xlarge and g6e.xlarge, driver 595.112.07), and exact mode gave the five
recorded answers on all three.  `lbench` at the context that
`TIE_CTX_LEN=auto` finds, 128 tokens written, beside llama.cpp v1.2.0 (`-ngl 99 -fa 1`) on the
same machine, tokens/s:

| card | mode | prompt of 512 | of 1,920 | of 4,000 | writing |
|---|---|---|---|---|---|
| A10G | fast | 4,619 | 6,234 | 5,913 | 134.8 |
| | llama.cpp | 3,046 ± 261 | 4,118 | 4,192 | 127.9 |
| | exact | 2,391 | 2,616 | | 95.5 |
| | exact, share of fast | 52% | 42% | | 71% |
| L4 | fast | 2,935 | 3,760 | 3,663 | 78.5 |
| | llama.cpp | 2,549 ± 168 | 3,034 | 3,047 | 76.9 |
| | exact | 1,671 | 2,160 | | 66.8 |
| | exact, share of fast | 57% | 57% | | 85% |
| L40S | fast | 10,024 | 13,446 | | 191.2 |
| | llama.cpp | 9,891 ± 480 | 9,415 | | 178.6 |
| | exact | 8,110 | 10,970 | | 144.2 |

On the L40S a second session gave 9,958 for a prompt of 512, and 9,982 ± 146 for llama.cpp: the two are level there.
Its exact mode there is of December 25, 2026, with the experts' rows kept beside the model (above).  The model doesn't start with this engine on other cards yet.

Fast mode's distance from exact mode, KL after the same text of 2,000 tokens: a token at a time the
median is 0.008 and the mean 0.061, in chunks of 16 the mean is 0.029, in chunks of 512 0.007, and
after one chunk of 1,999 0.003.

A prompt goes in chunks of up to 2,048 tokens if their buffers fit beside the model and the
context, else in shorter ones; the engine prints which.  The file takes most of a 24 GB card.  A
context that `TIE_CTX_LEN=auto` finds leaves room for larger chunks ([how](#the-context-by-itself)),
one that you ask for gives up nothing (`rows_fit` in `prog.asm`).  The engine found these at the time:

| card | mode | context | chunks of up to |
|---|---|---|---|
| A10G | fast | 15,360 | 2,048 |
| A10G | exact | 8,192 | 1,024 |
| L4 | fast | 8,192 | 2,048 |
| L4 | exact | 3,584 | 2,048 |

A larger context than these costs reading speed, because the chunks get shorter.  In chunks of 512
fast mode reads a prompt of 1,920 tokens at 4,418 tokens/s on the A10G and at 2,793 on the L4,
where llama.cpp is faster than that.

`ma_k_grouped_q6k`, the GEMM for the experts with Q6_K down matrices, knows lists of 512 tokens an expert.
`scripts/gpu/moe_ahead.py` gives it a second form at the build, which takes the lists of any length that
`k_moe_bucket_p3_scatter` makes, and the rows as gate and up leave them, by expert.  `make test-gpu-prompts-q35moe` gives a few experts 600 tokens
each.

*Qwen3.5-35B-A3B* takes the same chunks.  In the same sessions, tokens/s:

| card | mode | context found | prompt of 512 | of 1,920 | of 4,000 | writing |
|---|---|---|---|---|---|---|
| A10G | fast | 16,384 | 4,917 | 6,706 | 6,336 | 136.4 |
| | llama.cpp | | 3,006 ± 242 | 4,071 | 4,132 | 128.5 |
| | exact | 7,168 | 2,426 | 3,020 | | 96.2 |
| L4 | fast | 16,384 | 3,075 | 3,954 | 3,828 | 79.0 |
| | llama.cpp | | 2,532 ± 163 | 3,012 | 3,030 | 77.2 |
| | exact | 8,192 | 1,695 | 1,926 | | 66.9 |
| L40S | fast | | 10,050 | 13,590 | | 196.1 |
| | exact | 32,768 | 8,240 | 11,210 | | 144.2 |

The L40S's are from December 25, 2026, the exact ones with the experts' rows kept beside the model.

Most of a written token is the GEMVs (Qwen3-30B-A3B on the L4: 76% of 12 ms),
which read the same rows as fast mode's and do more arithmetic for each.

Exact mode of these two families, of Qwen4 and of Nemotron 3 Nano 4B
is for the GPUs it has run on: `x_ran`
(`exact_moe_args.inc`) lists architecture, Ada or not, and SM count (L4 58,
A10G 80, L40S 142). On any other GPU `TIE_EXACT=1` does not start,
with a line that says why; `TIE_EXACT=t` runs it for a check there, and an
entry follows only from one. The list goes by the file's architecture: another
file of these families (Qwen3.6-35B-A3B is a `qwen35moe`) starts if the pack
has rows for its tensor types.

The context.  A `qwen35moe` file has eight query heads to a KV head of 256, and
of the exact attention kernels only `k_x_attn35_b` and `k_x_attn35_c` read
groups of 8: up to 65,024 positions, in caches of whole tiles of 32.  An L40S
has room for more, so `pack_ctx_max` ends exact mode's context at 32,768, the
longest cache compared with the CPU engine, and the engine says so at its start
(`ops: context 32768, the most this model runs with in this mode on this GPU`).
The kernels read a cache differently by its length, so on the L40S prompts of
made-up ids were compared at several contexts, all the prompt's last logits and
eight tokens, the CPU engine's bytes each time:

| model | prompt | contexts |
|---|---|---|
| Qwen3.5-35B-A3B | 6,000 | 8,192, 32,768 |
| Qwen3.5-35B-A3B | 31,000 | 31,488, 32,768 |
| Qwen3.5-4B | 1,500 | 8,192, 65,536 |
| Qwen3.5-4B | 3,000, 6,000 | 8,192, 32,768, 65,536, 131,072, 262,144 |
| Qwen3-4B | 6,000 | 8,192, 32,768, 40,960 |

`gen_test.py --prompt N --contexts C,...` is that check with every step's logits.
`tieops` sizes a context by the card's free memory, as the container does (`TIE_MAX_SEQ`
sets it), and refuses a prompt that does not fit.
`make test-gpu-contexts` records the graphs of every family's small file at
contexts from 512 to 262,144, without a GPU: a context without a kernel fails.

`make test-exact-gpu-prompts-groups` runs a file with YaRN scaling (`prog.asm`
`rope_yarn`, the CPU engine's `shared/yarn.inc`) and one whose layers mix types
(`mark_groups`: q, k and v, or gate and up, that the CPU engines read as Q8_0 rows).
`make test-exact-gpu-prompts-q3moe` and `-q35moe` run whole prompts of small
files of these types (`gen_fam_gguf.py`'s `synth-q3moe-g4.gguf`,
`synth-q35moe-g4.gguf`) on the emulator against the CPU engine, a decode step
included.  `test_xregs.py` checks the register count of every exact row and of
every launch an exact row's writer adds (`QNEW`): the two top registers must
stay free, and a launch without that ends in `ops: GPU timeout`.

Metal
serves the three ops in fast mode (docs/METAL.md) and builds `qwen35moe.opb`
and `qwen4.opb`;
`qwen3moe.asm` is not yet in Metal's build (`scripts/metal/build.sh`,
`prog.s`'s choice by architecture). Its program now reads q, k and v as one
stacked matmul into a `qkv` row (as `qwen3.asm`), keeps the KV cache in
`2 + 2 * EXACT` bytes, and gives `moe_glu` A4 (the experts' outputs, by
slot) and `nexp`; without A5 Metal's `moe_glu` keeps its per-row form.

### One token after a long prompt on sm86 (fast mode)

The heads of a group read the same keys and values. Upstream's one-token kernels give each
query head a workgroup, so after a long prompt the same rows are read a group's times over, and
most of the step goes into that. `k_h_attn_l` (`heads_long.inc`; `_h64` for heads of 64) shares the
positions out instead: a KV head has as many workgroups as there are SMs for (32 at most), each
does all the heads of its group for its share, and the last one to come joins their sums, as
gpt-oss's attention does ([below](#gpt-oss-on-sm86)). It also does the norms or biases, the RoPE and the
caches' new row, in one launch. Llama, Mistral, Qwen2, Qwen3, Phi, Granite and
Qwen3-30B-A3B take it. `k_h_attn_l256_4` and `_2` (`heads_long256.inc`) are the same for the gated heads of 256 of Qwen3.5,
3.6 and 3.8 with 4 or 2 KV heads, after a launch for the RoPE; a workgroup has at most four
heads, so a group of 6 or 8 is two halves.

Nemotron 3.5 Lightning has 16 heads a KV head: two parts of eight, with workgroups of their own (`heads_long.inc` `c0[0x19c]`), from 512 positions on (`HL_TWO`), on the A10G, the L4 and the L40S since December 30, 2026.
On the L40S its attention after 8,192 tokens took 26 us a layer instead of 208.  Writing 128 tokens after a prompt, tokens/s, Q4_0, fast mode; llama.cpp v1.2.0 (CUDA, flash attention) on the A10G and the L4 in the same session, on the L40S in another one the same day:

| | after 2,048 | before | after 8,192 | before | llama.cpp |
|---|---|---|---|---|---|
| L4 | 78.4 | 76.8 | 77.5 | 70.4 | 77.0 |
| A10G | 136.6 | 130.8 | 135.0 | 112.2 | 135.8 |
| L40S | 193 | 186 | 191 | 159 | 186 |

`k_g_attn_l512` (`gemma_long.inc`) is the same for Gemma 4's layers that see every position, with heads of 512: S workgroups a KV head and up to four of its query heads.  `k_g_attn1_512` before it
was one workgroup a query head, 8 or 16 for the whole card, and each read its KV head's cache for itself.  The sliding layers keep `k_g_attn1_256`, whose window is 1,024 positions at most.

The decode graph is recorded again when an answer reaches the position from which on they are taken
(`pack_regime`; `heads_args.inc`):

| heads | from |
|---|---|
| 128, a group of g | 1,536 / (g - 1): 512 for groups of 4 |
| 64, a group of g | 4,608 / (g - 1): 1,536 for groups of 4 |
| 64, a head alone (SmolLM2) | 3,072 with two workgroups a head (A10G), 8,192 with more (L40S), never with one (L4) |
| 256 with the gate | 256 |
| 512 (Gemma 4) | 1,024 |

An A10G (g5.xlarge), an L4 (g6.xlarge) and an L40S (g6e.xlarge) have run them (driver 595.112.07, December 24 and 25,
2026). With real text the logits of 48 tokens after prompts of 700 to 7,000 were as close to exact mode's on the L40S as
with the kernels before (Qwen3.5-4B, Qwen3.5-35B-A3B and Qwen3.8-27B), and twice the same bytes. The dense
models' top token after prompts of made-up ids was exact mode's, or one within 0.12 of it.

Written tokens a second, 64 of them after a prompt, TIE's fast mode / llama.cpp v1.2.0 with flash attention on the same kind
of card and file (Phi-4-mini, whose context was 4,096 tokens then: after 4,000 in place of 8,000):

| | A10G, after 2,048 | 8,000 | L4, after 2,048 | 8,000 | L40S, after 2,048 | 8,000 |
|---|---|---|---|---|---|---|
| Qwen3-4B Q4_K_M | 145.3 / 137.4 | 116.1 / 110.8 | 81.1 / 77.9 | 63.4 / 60.9 | 205.5 / 204.3 | 165.3 / 163.9 |
| Qwen3-8B Q4_K_M | 92.7 / 88.0 | 79.9 / 76.4 | 49.1 / 46.9 | 42.0 / 40.3 | 129.9 / 127.1 | 113.0 / 110.3 |
| Llama 3.1 8B Q4_K_M | 95.7 / 91.3 | 83.4 / 80.0 | 50.3 / 48.2 | 43.6 / 42.0 | 133.9 / 131.6 | 117.7 / 115.6 |
| Qwen2.5-7B Q4_K_M | 98.1 / 98.1 | 92.0 / 91.6 |  |  |  |  |
| Granite 4.1 8B Q4_K_M | 84.1 / 79.0 | 72.4 / 68.4 |  |  |  |  |
| Phi-4-mini Q4_K_M | 151.6 / 149.9 | 140.9 / 139.4 | 83.9 / 83.4 | 77.3 / 77.6 |  |  |
| SmolLM2-1.7B Q4_K_M | 266.2 / 265.5 | 165.6 / 160.8 | 153.2 / 148.9 | 90.8 / 86.1 | 390.4 / 374.8 | 234.3 / 227.6 |
| Llama-3.2-1B Q4_K_M | 428.3 / 428.0 | 368.5 / 358.9 | 252.7 / 251.6 | 211.8 / 208.3 | 602.2 / 609.5 | 524.3 / 521.0 |
| Qwen2.5-0.5B Q8_0 | 497.7 / 490.7 | 464.2 / 437.2 | 323.0 / 335.3 | 297.4 / 296.7 | 697.1 / 691.5 | 660.2 / 605.3 |
| Qwen3-30B-A3B Q4_K_M | 147.8 / 153.6 | 127.8 / 128.4 | 92.6 / 92.4 | 76.1 / 78.8 |  |  |
| Qwen3.5-4B Q4_K_M | 140.4 / 138.4 | 132.7 / 131.2 | 78.5 / 77.6 | 73.9 / 73.3 | 200.7 / 201.4 | 190.9 / 190.4 |
| Qwen3.5-35B-A3B Q4_K_M | 134.4 / 124.7 | 129.9 / 121.8 | 78.2 / 76.0 | 74.9 / 73.8 | 186.9 / 177.6 | 182.5 / 171.1 |
| Qwen3.8-27B Q4_K_M |  |  |  |  | 40.9 / 40.9 | 40.0 / 39.9 |

llama.cpp is ahead with Qwen3-30B-A3B at some lengths on the A10G and the L4, with Qwen2.5-0.5B on the L4 after 2,048, and by 1%
with Llama-3.2-1B on the L40S after 2,048.

<a id="long-writing"></a>
Longer prompts, one session on each card on December 29, 2026 (driver 595.112.13): 128 tokens written behind a prompt, tokens/s, TIE's fast mode / llama.cpp v1.2.0 with flash attention.  Gemma 4 with `k_g_attn_l512`; in brackets TIE before it:

| | L4, after 8,000 | 32,000 | A10G, after 8,000 | 32,000 | L40S, after 8,000 | 32,000 |
|---|---|---|---|---|---|---|
| Gemma 4 12B Q4_K_M | 32.0 / 30.1 | 30.4 / 28.8 | 59.2 (53.0) / 55.0 | (38.2) / 52.5 | (76.0) / 79.4 | (54.7) / 75.7 |
| Gemma 4 26B-A4B UD-Q4_K_M | 58.4 (55.8) / 55.3 | 52.4 (43.9) / 49.9 | 101.3 (92.0) / 93.2 | (64.6) / 85.3 | 147.2 (132.2) / 135.4 | 134.4 (92.0) / 123.3 |
| gpt-oss-20b MXFP4 |  |  | 150.6 / 143.8 | 127.7 / 121.6 | 217.4 / 205.1 | 184.1 / 173.9 |
| Qwen3-4B Q4_K_M |  |  | 118.0 / 111.0 | 65.2 / 62.2 | 175.5 / 164.4 | 95.3 / 91.2 |
| Qwen3.6-35B-A3B UD-Q4_K_M |  |  | 126.9 / 121.8 |  | 179.1 / 170.8 | 160.3 / 152.1 |
| Qwen3.8-27B Q4_K_M |  |  |  |  | 40.2 / 39.9 | 36.9 / 36.7 |
| Llama 3.2 1B Q4_K_M |  |  |  |  | 572.6 / 522.0 |  |
| Nemotron 3 Nano 4B Q4_K_M |  |  |  |  | 212.4 / 211.5 |  |

Where only the number in brackets stands, the new kernel wasn't timed.  On the A10G it has run once for each number, on the other two in turns with the engine before.  Those runs took it from 128 positions on; the table's 1,024 is
where it starts to pay: 26B-A4B wrote as fast as before after 1,024 tokens on the L40S and the L4, and 1% to 2% faster after 2,048.

On the L40S Llama 3.2 1B is ahead after 512 and 2,048 tokens as well (701.2 / 643.5 and 676.8 / 610.4), and Nemotron 3 Nano 4B is behind there (220.6 / 221.8 and 218.5 / 220.0).
On the L4 Phi-4-mini writes 90.7 / 89.2 after 512 tokens, 86.6 / 83.4 after 2,048 and 81.5 / 78.6 after 3,500, and Qwen2.5-0.5B (Q8_0) 339.9 / 348.8 after 512, 332.0 / 333.7 after 2,048 and 303.1 / 298.1 after 8,000.

After 7,000 made-up tokens and 12 more, 26B-A4B's logits on the L4 had a mean KL of 0.17 from exact mode's, 0.16 with the kernel before: such text leaves this model as unsure as [plain text](#l4-gemma-kl) does.
On the emulator the kernel is within 1e-5 of binary64, and a small Gemma 4's logits after 300 tokens and a generated one are as near to exact mode's as the CPU engine's fast mode (`make test-gpu-gemma-kernels`, `test-gpu-gemma-fast`).

`make test-gpu-prompts-long` and `test-gpu-prompts-long35` hold the logits after 1,030 tokens close to the CPU
engine's, the first one across a change of kernels too; `test_xheads.py long long256` has the kernels alone.

### The state block in the card's memory

A graph is recorded with a pointer to the state block, which holds the rows of the chunk, its first
position and one token's id.  The CPU writes the block and a chunk's ids for every run, and each warp of a kernel that
wants the number of rows loads it.  In a chunk of 512 the kernels that take one row per
workgroup do that 4,096 times a launch, and the prompt GEMMs eight times a tile.

On sm86, sm120 and sm70 both are in the card's memory, and the CPU writes them there through the BAR, as it does with the
launch descriptors and the RoPE angles (`STATE_VRAM`: `ops.sh`, `ops_sm120.sh`, `ops_sm70.sh`, `alloc_forms` in `prog.asm`).
So no kernel reads the computer's memory, but for the one that copies the rows of Qwen4's second file.
The container and the no-OS image have the same runtime.

- The CPU reads one thing back, the token that the argmax writes into the block.  That memory is
  write-combined, so an `lfence` comes before the load (`out_token`).  Qwen4's second file is looked up
  with the caller's ids, not with those in the block.
- A Blackwell card in confidential mode keeps the block in the computer's memory, where the server copies it
  (`gpu/bm/cc`): the CPU can't write such a card's memory.  AMD keeps it there too.
- `STATE_HOST=1 sh scripts/gpu/ops.sh` (or `ops_sm120.sh`) builds sm86 or sm120 with the block in the computer's memory, to compare.
- `make test-gpu-state` runs each family in both modes with the two builds on the emulator: the same logits, and
  `replay.py --host-reads` counts the loads from the computer's memory.  `make test-gpu-state-requests` has the
  engine give the GPU what a new engine does after a request that was ended, after several, and with drafts.

### A prompt that begins like the last one

`runtime/ops/prefix.inc` can start a request behind the tokens that it shares with the one before, whose K and V are still in the
cache.  The container uses it for requests that say whose they are ([server](../server/README.md#the-next-message-of-a-chat)); `tieops
MODEL again FILE N ..` tries it.  The no-OS image reads every prompt from its start.

- Each slot's record has an owner, 32 bytes that the server makes.  `ops_keep` compares them first, all of them however many differ.
  Without an owner, or with another one, it does what `lo_reset` does, the same launches, and returns 0.  What a request without an owner reads is not
  written down.  A pass that fails drops the records of all slots.
- `ops_keep` compares the ids itself, sets the position and says how many tokens the caller leaves out.  At least the prompt's last one is read.
- In exact mode every byte of the logits is a fresh start's.  It goes on from any multiple of 128 positions that was read as a prompt, but not from one of the
  answer: a file's Q6_K matrices have another form for those (`wsel`).  It could go on from any position.  The step makes a guess at somebody's prompt show nothing until
  128 tokens are right (`ops_keep_step`).  Fast mode goes on from the same places.  The chunks behind them are cut otherwise than a fresh start's, so
  the logits round differently.
- Muse and Gemma keep their sliding layers in rings.  They go back as long as the window's positions haven't been written over.
- Qwen3.5, 3.6, 3.8, Qwen4, Nemotron, Granite 4 and Inkling have a running state that can't go back.  On sm86 the card copies it (`runtime/ops/copies.inc`)
  while a prompt is read, and the next one goes on from the last copy before the place where they part.  Copies are taken after the last two chunks that end
  at a multiple of 128, and at the last multiple of 128 before the place where the last two prompts parted, counted from the end.  That place is taken as the end of
  the last whole 128 tokens that they share, and as 32 tokens from the end where they share none and the prompt is longer than a chunk, so what is kept of the next prompt doesn't show more of the last one.  There are four, or as many as fit
  beside the context, and two at least, in the computer's memory if need be.  With drafts (`TIE_DRAFT=1`) a copy has the last token's output, too, which the draft layer reads with the token that comes next.  Without a copy, and on Volta and Blackwell, these models start afresh.

An L4 (g6.xlarge, December 27, 2026) has run it with `tieops again`: a history of 8,000 tokens, a next message of about 200, one more, then prompts that part
in the middle and come back.  The logits of the first eight tokens after each had the bytes of a fresh start, also with the models that go on from copies.
Milliseconds to read the second prompt (8,200 tokens) and the third (8,390), the median of three:

| | mode | second: kept | from the start | third: kept | from the start |
|---|---|---|---|---|---|
| Qwen3-4B Q4_K_M | fast | 232 | 1,932 | 208 | 1,910 |
| | exact | 333 | 5,653 | 408 | 5,854 |
| Qwen3.5-4B Q4_K_M | fast | 479 | 1,668 | 482 | 1,673 |
| | exact | 259 | 2,860 | 175 | 2,913 |
| Nemotron 3 Nano 4B Q4_K_M | fast | 458 | 1,692 | 481 | 1,712 |
| | exact | 781 | 2,601 | 153 | 2,666 |
| Gemma 4 26B-A4B UD-Q4_K_M | fast | 758 | 2,486 | 815 | 2,545 |

In fast mode only the ends of whole chunks counted then, with chunks of 2,048 tokens 6,144 of the 8,000.  Beside the context that the engine takes by itself, 262,144 tokens for
Qwen3.5-4B and Nemotron 3 Nano 4B in fast mode, there was room for the copies too.  Qwen3-8B and gpt-oss-20b had a fresh start's bytes in both modes on December 25, with
an engine whose exact mode went on from any position.  Not run: Gemma 4 in exact mode, the copies on an A10G or an L40S, and the
container with a `prompt_cache_key` on a card.  `make test-gpu-prefix` compares the logits on the emulator, for each family, and finds seven builds that have one
rule left out.  `make test-gpu-state-requests` has the container's engine give the GPU what a new engine does when the last prompt was another
owner's or nobody's.

### A chunk's attention after a long prompt on sm86 (fast mode)

Each row of a chunk reads the keys and values of all positions before it. An A10G waits for its
memory there: with 16 rows of one or two heads in a workgroup, a chunk of 512 reads the cache again and again.
`heads_wide.inc` has kernels whose workgroups take four heads of a group together:

- `k_h_attn_q`, heads of 128: 32 rows of each. With one or two heads in a group, 128 or 64 rows.
- `k_h_attn_q16`: 16 rows, for a GPU with as many SMs as the first one has workgroups.
- `k_h_attn_q256`, Qwen3.5's gated heads of 256: 16 rows, tiles of 16 keys.
- `k_h_attn_qw`, `k_h_attn_qw16`: the first two with a sliding window over a ring of rows and groups
  of up to 16, for Muse Glimmer. `k_g_attn_128` has its chunks of up to 32 rows: it shares the cache among as many,
  but computes each score twice.

The next tile of keys and values is on its way while the warps compute. `k_h_attn_q` and `_q16` write f32 rows; where
the next product reads int8 rows, `k_quant_q8_batch` follows in a second launch. That costs an L4 more than it gains
while there are few positions, so on Ada the first 512 tokens of a prompt stay with `k_atk_q8`, and Qwen3.5's with
`k_flash256_half_4w` (`hw_early`), but for the files under "Prompts on an L4, an A10G and an L40S" below, and there `k_atk_q8` stays for a chunk of 512 at most. Qwen3-30B-A3B's products read f32 rows, so it takes the new kernel from the start.

Reading 8,000 tokens (Phi-4-mini: 4,000), tokens/s, TIE's fast mode / llama.cpp v1.2.0 with `-ngl 99 -fa 1`, each pair on
one machine (AWS g5.xlarge, g6.xlarge and g6e.xlarge, NVIDIA's driver 595.112.07, December 25, 2026), the dense files before their [longer chunks](#l4-chunks):

| Q4_K_M | A10G | L4 | L40S |
|---|---|---|---|
| Qwen3-4B | 5,946 / 5,544 | 4,438 / 4,437 | 14,294 / 13,480 |
| Qwen3-8B | 3,587 / 3,576 | 2,898 / 2,549 | 8,672 / 9,346 |
| Llama 3.1 8B | 3,875 / 3,693 | 2,953 / 2,615 | 9,011 / 9,640 |
| Qwen2.5-7B | 4,424 / 4,096 | | |
| Granite 4.1 8B | 3,357 / 3,152 | | |
| Phi-4-mini | 7,704 / 6,925 | 5,713 / 5,573 | |
| Qwen3.5-4B | 6,762 / 6,036 | 4,655 / 4,482 | 14,980 / 14,450 |
| Qwen3.8-27B | | | 2,912 / 2,900 |
| Muse Glimmer 1.5 30B, Q4_K | 1,324 / 1,283 | 910 / 850 | 3,353 / 3,299 |
| Qwen3-30B-A3B | 3,421 / 3,699 | 2,497 / 2,759 | 7,247 / 8,993 |

On the A10G all but Qwen3-8B and Qwen3-30B-A3B had the state block on the card, as it is now; so had Qwen3-8B, Llama 3.1 8B,
Qwen3.5-4B and Muse Glimmer on the L4, and Qwen3-4B, Qwen3.5-4B and Muse Glimmer on the L40S. The others had it in the
computer's memory. On the L40S, Muse Glimmer was ahead in each of five rounds, by 0.4 to 2.6%.

An A10G takes the 128 x 128 tiles for the Q4_K and Q6_K matrices of Qwen3, Qwen2.5, Llama, Mistral, Granite and Phi files, Muse
Glimmer and Gemma 4 (`kh_tiles`), as Ada does for every dense model. Its numbers above for these are with them, but for Qwen3-8B's.

After prompts of 300, 1,020, 4,000 and 7,000 made-up tokens the logits were as near to exact mode's as with the kernels before,
KL 1e-4 to 9e-4, for Phi-4-mini up to 3e-3 and for the mixtures up to 7e-3. After 1,500 and 6,000 tokens of text Qwen3.5-4B's was below 1e-4.

<a id="l4-chunks"></a>
*Prompts on an L4, an A10G and an L40S.*  An L4's 58 SMs take 512 tokens of a product with 4,096 rows, 128 tiles of 128 x 128, in three waves, and the third has
twelve tiles.  An L40S has 142 SMs, more than there are tiles.  For dense files fast mode does three things on these cards, by a rule from the model's width and the GPU's SMs (`gpu/bm/runtime/ops/dense.inc`), so a new model
needs no line of its own.  The architectures are Llama and Mistral, Granite, Phi, Qwen2, Qwen3 and Qwen3.5, and with `TIE_FAST=t` alone Granite 4.0-H and Muse Glimmer (`DN_TEST`: no card has run them by it):

- a chunk has 512, 1,024 or 2,048 tokens: the fewest that make five waves of a matrix of the model's width, and fewer if the buffers
  don't fit beside the model and the context (`rows_fit`).  So the 27B files' have 1,024 on an L4: 2,048 read Qwen3.5-27B's prompts no faster and take more of the context;
- the tiles of an uneven last wave are split between the SMs (`kh_sk` and `p_kg` in `kq128_args.inc`), for short prompts too.  That
  rounds the sums in another order;
- `k_h_attn_q256` takes a chunk's attention from the prompt's start, and `k_h_attn_q` that of a chunk of more than 512 tokens.

Gemma 4 has the split too: the 12B's 3,840 rows are 120 tiles, a third wave for four of them.  Its chunks have 2,048 tokens on every card.

The L4, the A10G, the L40S, the RTX PRO 4500 and the RTX PRO 6000 run by the rule (`cards.tsv`, the row `chunks`; the two Blackwell cards have the chunks alone, not the split), other cards with `TIE_FAST=t`; `dn_except` is for models that it's wrong for: the 27B files on an A10G keep 1,024 tokens, since 2,048 are no faster and
take a seventh of the context, and Gemma 4 12B on an L40S does without the split.  `test_dense_rule.py` (`make test-gpu-contexts`) runs the rule itself.

Fast mode on an L4 (AWS g6.xlarge, driver 595.112.13, December 29, 2026), tokens/s, TIE / llama.cpp v1.2.0 as it comes / with `-ub 2048`:

| Q4_K_M | prompt of 512 | of 2,048 | of 8,000 (27B: 4,096) | writing |
|---|---|---|---|---|
| Granite 4.1 8B | 2,826 / 2,758 / 2,756 | 3,019 / 2,670 / 2,698 | 2,692 / 2,380 / 2,399 | 48.2 / 45.6 |
| Qwen2.5-7B | 3,386 / 3,267 / 3,339 | 3,509 / 3,161 / 3,225 | 3,182 / 2,845 / 2,941 | 56.7 / 53.5 |
| Qwen2.5-3B | 8,202 / 7,203 / 7,241 | 8,389 / 6,952 / 6,976 | 7,203 / 6,094 / 6,238 | 115.9 / 114.6 |
| Mistral-7B v0.3 | 3,161 / 3,127 / 3,145 | 3,398 / 2,991 / 3,113 | 3,055 / 2,689 / 2,789 | 57.5 / 54.8 |
| Llama 3.1 8B | 3,228 / 3,139 / 3,134 | 3,421 / 3,031 / 3,119 | 3,099 / 2,727 / 2,808 | 53.7 / 51.3 |
| Qwen3-8B | 3,126 / 3,108 / 3,063 | 3,414 / 2,994 / 3,000 | 3,038 / 2,661 / 2,670 | 52.8 / 50.0 |
| Qwen3-4B | 5,952 / 5,546 / 5,521 | 6,211 / 5,247 / 5,186 | 4,986 / 4,318 / 4,341 | 94.1 / 86.7 |
| Qwen3.5-4B | 5,157 / 4,929 / 4,932 | 5,234 / 4,902 / 4,625 | 4,907 / 4,675 / 4,522 | 80.6 / 78.5 |
| Qwen3.5-27B | 867 / 822 / 807 | 902 / 863 / 845 | 883 / 846 / 834 | 15.0 / 14.8 |
| Qwen3.6-27B | 893 / 828 / 815 | 917 / 863 / 854 | 905 / 847 / 844 | 15.1 / 14.9 |
| Qwen3.8-27B | 913 / 816 / 809 | 932 / 857 / 851 | 926 / 841 / 845 | 15.2 / 14.9 |
| Qwen3-14B | 1,744 / 1,697 / 1,692 | 1,810 / 1,647 / 1,626 | 1,605 / 1,441 / 1,442 | 29.6 / 27.8 |
| Phi-4-mini (3,500 for 8,000) | 7,165 / 6,282 / 6,308 | 6,989 / 6,021 / 5,577 | 6,512 / 5,714 / 5,355 | 96.0 / 91.6 |
| Llama 3.2 1B | 25,337 / 19,188 / 19,792 | 23,988 / 19,121 / 17,826 | 19,977 / 16,191 / 16,296 | 279.9 / 270.8 |
| SmolLM2 1.7B | 14,543 / 11,606 / 11,548 | 13,357 / 10,910 / 10,130 | 9,825 / 7,755 / 8,006 | 204.7 / 198.3 |
| Qwen2.5-0.5B (Q8_0) | 50,693 / 32,437 / 33,067 | 42,146 / 29,877 / 35,315 | 32,710 / 24,848 / 31,015 | 356.6 / 351.8 |
| Gemma 4 12B | 2,040 / 1,955 / 1,920 | 2,153 / 1,909 / 1,926 | 2,023 / 1,808 / 1,813 | 34.2 / 32.4 |
| Gemma 4 26B-A4B (UD-Q4_K_M) | 3,539 / 3,134 / 2,641 | 4,302 / 3,106 / 3,514 | 4,049 / 2,963 / 3,420 | 64.2 / 61.7 |

These are medians of the runs after the first, each model's on one machine, in turns but for the 27B files, whose TIE numbers are from later in the session.
Both Qwen2.5 rows, and the writing of Qwen3-4B, Phi-4-mini and Gemma 4 12B, are from two later sessions of that day, with [the kernels for short rows](#l4-c4).  An earlier one had Qwen2.5-7B at 3,412 against 3,435 with 512 tokens, one after it at 3,475 against 3,407.  The card holds its 72 W and slows down
as it warms, so a few percent between two numbers can be its temperature.

*Gemma 4's attention for a chunk* (`gemma_wide.inc`, on the same three cards).  `k_g_attn_256` and `_512` split a head's output between four or eight warps, and each of them computes all of the
head's scores for itself.  With heads of 512 that is eight ninths of the tensor cores' work, and each of the 16 query heads reads the
cache again.  `k_g_attn_w256` and `k_g_attn_w512` compute a score once and share a tile of keys and values among up to four heads.  With heads of 512 two warps have half of a score each and
add them up over shared memory.  At 8,000 tokens `_w512` takes a third of the time.  `make test-gpu-gemma-kernels` compares both with binary64.

Fast mode on an A10G (AWS g5.xlarge) in the same way, the same day:

| | prompt of 512 | of 2,048 | of 8,000 (Phi-4-mini: 3,500; 27B: 4,096) | writing |
|---|---|---|---|---|
| Llama 3.1 8B | 4,718 / 4,307 / 4,307 | 4,819 / 4,174 / 4,442 | 4,239 / 3,689 / 4,044 | 103.0 / 96.4 |
| Mistral-7B v0.3 | 4,747 / 4,328 / 4,325 | 4,862 / 4,178 / 4,449 | 4,246 / 3,693 / 4,049 | 109.6 / 103.0 |
| Granite 4.1 8B | 4,186 / 3,738 / 3,740 | 4,183 / 3,602 / 3,764 | 3,625 / 3,151 / 3,392 | 91.3 / 84.1 |
| Phi-4-mini | 9,314 / 7,799 / 7,801 | 9,436 / 7,466 / 7,944 | 8,588 / 7,045 / 7,354 | 173.2 / 163.6 |
| Qwen2.5-7B | 5,389 / 4,743 / 4,748 | 5,294 / 4,614 / 4,837 | 4,665 / 4,096 / 4,408 | 108.5 / 101.3 |
| Qwen2.5-3B | 10,998 / 9,019 / 9,020 | 11,171 / 8,679 / 9,376 | 9,317 / 7,506 / 8,423 | 201.1 / 195.9 |
| Qwen3-4B | 8,646 / 7,266 / 7,273 | 8,534 / 6,882 / 7,358 | 6,600 / 5,540 / 6,178 | 164.7 / 151.1 |
| Qwen3-8B | 4,699 / 4,243 / 4,246 | 4,760 / 4,098 / 4,339 | 4,123 / 3,575 / 3,909 | 100.6 / 93.4 |
| Qwen3-14B | 2,685 / 2,502 / 2,501 | 2,592 / 2,405 / 2,487 | 2,213 / 2,062 / 2,145 | 56.9 / 52.6 |
| Qwen3.5-4B | 7,482 / 6,296 / 6,350 | 7,816 / 6,335 / 6,719 | 7,271 / 6,033 / 6,595 | 144.7 / 141.0 |
| Qwen3.8-27B | 1,366 / 1,127 / 1,125 | 1,364 / 1,246 / 1,280 | 1,340 / 1,236 / 1,285 | 28.8 / 28.5 |
| Llama 3.2 1B | 28,629 / 22,291 / 22,319 | 30,387 / 22,109 / 22,974 | 24,934 / 18,790 / 21,389 | 487.5 / 465.7 |
| SmolLM2 1.7B | 17,051 / 13,524 / 13,539 | 17,420 / 12,474 / 13,687 | 13,150 / 9,451 / 10,490 | 350.1 / 344.5 |
| Qwen2.5-0.5B (Q8_0) | 48,688 / 36,170 / 36,272 | 57,307 / 34,571 / 38,545 | 41,174 / 28,328 / 34,764 | 580.9 / 507.4 |
| Qwen3-0.6B (Q8_0) | 41,310 / 26,563 / 26,584 | 39,943 / 24,443 / 30,581 | 25,861 / 18,370 / 24,023 | 520.9 / 435.0 |
| Gemma 4 12B | 3,096 / 2,786 / 2,787 | 3,097 / 2,684 / 2,813 | 2,869 / 2,508 / 2,627 | 64.0 / 59.3 |
| Gemma 4 26B-A4B (UD-Q4_K_M) | 5,192 / 4,080 / 3,890 | 6,607 / 4,105 / 4,943 | 6,045 / 3,871 / 4,746 | 113.2 / 103.9 |

And on an L40S (AWS g6e.xlarge):

| | prompt of 512 | of 2,048 | of 8,000 (Phi-4-mini: 3,500) | writing |
|---|---|---|---|---|
| Llama 3.1 8B | 12,880 / 11,087 / 11,096 | 13,182 / 10,751 / 11,180 | 11,400 / 9,646 / 10,175 | 147.9 / 139.3 |
| Granite 4.1 8B | 11,130 / 9,529 / 9,345 | 11,052 / 9,039 / 9,480 | 9,483 / 8,057 / 8,445 | 131.9 / 121.1 |
| Phi-4-mini | 23,708 / 19,507 / 19,142 | 25,178 / 18,732 / 18,574 | 22,652 / 17,684 / 18,094 | 252.5 / 237.2 |
| Qwen2.5-7B | 13,820 / 11,863 / 11,863 | 14,562 / 11,600 / 12,158 | 12,731 / 10,507 / 11,220 | 156.5 / 147.7 |
| Qwen2.5-3B | 29,254 / 21,976 / 21,972 | 32,005 / 21,762 / 23,259 | 26,631 / 19,307 / 21,921 | 307.3 / 285.1 |
| Qwen3-4B | 21,110 / 16,653 / 16,608 | 22,809 / 15,827 / 17,819 | 17,960 / 13,319 / 15,252 | 250.9 / 225.4 |
| Qwen3-8B | 12,805 / 10,983 / 10,848 | 13,183 / 10,508 / 11,023 | 11,184 / 9,326 / 9,914 | 144.8 / 135.1 |
| Qwen3-14B | 6,629 / 5,980 / 5,950 | 6,717 / 5,710 / 5,853 | 5,810 / 4,962 / 5,105 | 81.9 / 76.7 |
| Qwen3.5-4B | 17,771 / 15,213 / 15,026 | 19,405 / 15,141 / 15,880 | 17,862 / 14,585 / 16,214 | 209.3 / 204.6 |
| Qwen3.8-27B | 3,233 / 3,066 / 2,945 | 3,349 / 3,018 / 2,978 | 3,160 / 2,924 / 2,889 | 41.5 / 41.2 |
| Llama 3.2 1B | 73,685 / 50,583 / 50,491 | 87,971 / 54,285 / 52,770 | 69,805 / 47,800 / 53,342 | 741.7 / 658.5 |
| SmolLM2 1.7B | 46,649 / 33,260 / 33,184 | 48,376 / 32,577 / 33,600 | 35,056 / 25,639 / 29,195 | 542.9 / 488.0 |
| Qwen2.5-0.5B (Q8_0) | 103,487 / 68,297 / 68,376 | 146,437 / 66,687 / 86,053 | 107,145 / 59,166 / 84,754 | 826.6 / 726.2 |
| Qwen3-0.6B (Q8_0) | 98,975 / 59,412 / 59,321 | 112,595 / 56,043 / 74,638 | 72,606 / 44,593 / 60,623 | 756.1 / 623.3 |
| Gemma 4 12B | 8,130 / 7,017 / 6,984 | 8,105 / 6,794 / 6,929 | 7,462 / 6,440 / 6,657 | 91.9 / 85.2 |
| Gemma 4 26B-A4B (UD-Q4_K_M) | 12,473 / 10,519 / 10,456 | 15,141 / 10,175 / 12,145 | 13,986 / 9,745 / 12,006 | 164.4 / 149.5 |
| Gemma 4 31B | 2,903 / 2,767 / 2,697 | 2,999 / 2,640 / 2,682 | 2,771 / 2,488 / 2,489 | 37.9 / 35.8 |

A longer chunk's buffers take memory, so the context that the engine takes by itself can be a few percent shorter: 123,392 tokens instead of 126,464 with Llama 3.1 8B on an A10G.

<a id="l4-c4"></a>
*A token's rows on these cards.*  `k_mv_q4k_c4` reads 144 bytes for 256 weights of Q4_K, as the file has them, and `k_mv_q4k_v4` 160, with the scales unpacked.  A card waits for its memory while it writes, so the
first takes shorter rows too, not of 4,096 columns or more alone: of 2,560 or more on an L4, 3,072 on an A10G and 2,048 on an L40S (`p_c4` in `kq128_args.inc`).  An L4 takes it from 2,048 columns if the matrix has 20 Mi weights or more:
with all rows of 2,048 Llama 3.2 1B and SmolLM2 1.7B wrote up to 1% more slowly.  The sums are the same, bit for bit (`make test-gpu-kq128`).

`k_mv_q6k_w4` takes Q6_K rows of 8,192 columns and more with an odd number of super-blocks as well (`p_w6`), not `k_matvec_q6_k_q8_1_4w`: rows are padded to 32 bytes here, so they start where the kernel needs them.  Qwen2.5-3B's
`ffn_down` has 43.  That adds the same numbers in another order, so fast mode's logits move in their last bits with such a file; shorter rows stay as they were, since Gemma 4 12B's (15 super-blocks) gained nothing on an A10G.  An L4 writes 115.9 tokens/s with both changes,
113.9 before, and llama.cpp 114.6.

The logits after 600 to 7,000 tokens of made-up ids and of text had a KL of at most 3e-3 from exact mode's right after the prompt, as with the engine before.
<a id="l4-gemma-kl"></a>
Gemma 4 12B on plain text, outside its chat format, is further from its exact mode, and so is llama.cpp: the model is unstable there, and any rounding moves it.  So fast mode's limit of 0.05 is checked in the chat format.  There the
furthest of 72 texts had 0.02 on an L4, 0.04 on an A10G and 0.03 on an L40S; the 31B's had 0.03 on an L40S.  26B-A4B had at most 0.03 after 48 texts on an L4 and 0.02 after 24 on an A10G, but on an L40S 2 of 72 are over the limit, both with 0.08.
With the attention before there were 2 as well, with 0.20 and 0.63.  llama.cpp with flash attention is over the limit at the same two texts on that card, with 0.05 and 0.06 (its mean over the 72 is 0.0036, TIE's 0.0047), and without it at none (0.04 at most).
With the prompt in chunks of 128 or 64 tokens, the same sums rounded otherwise, TIE has 0.17 and 0.04 there, or 0.02 and 0.11: the first choice is nearly a tie, and any rounding moves it.  The KL from exact mode's logits, after 40 pieces of 512 tokens and
24 of 1,536 of plain text, and after 72 of 200 to 320 tokens in the chat format, on an L4:

**Who sees another first token on plain text looks first whether llama.cpp has one there, too.**  With one such text 26B-A4B's fast mode on an L4 had another first token than exact mode after 196 tokens, 201 and 203 to 212, whether the prompt
was read whole or went on from a kept start.  TIE's fast mode on a CPU and llama.cpp changed theirs in the same stretch, so it was the text and no fault of the card's kernels.  The check for fast mode is the chat format: 60 questions there, read whole and
from a kept start, had a mean KL of 0.0054 and 0.0038 from exact mode's, and 0.07 at most.

| | plain text: median | more than 0.05 | chat format: median | mean | most |
|---|---|---|---|---|---|
| fast mode | 0.027 | 26 of 64 | 0.0002 | 0.0014 | 0.02 |
| fast mode with the attention before | 0.022 | 22 of 64 | 0.0001 | 0.0019 | 0.04 |
| llama.cpp v1.2.0, flash attention | 0.023 | 23 of 64 | 0.0002 | 0.0015 | 0.03 |
| llama.cpp without it | 0.017 | 23 of 64 | 0.0001 | 0.0015 | 0.02 |

llama.cpp's logits with and without flash attention are more than 0.05 apart after 19 of the 64.  In the chat format every engine had exact mode's first choice each time.

Exact mode gave the same bytes as before (the 27B files have no room for it on this card).

In the table further up, the L4's numbers for Llama 3.1 8B, Qwen3-8B and Qwen3.5-4B are with the first of the three alone; with `-ub 2048` llama.cpp read 2,687 tokens/s with
Llama 3.1 8B, 2,606 with Qwen3-8B and 4,368 with Qwen3.5-4B there. After 600, 2,100, 4,000 and 7,000 made-up tokens the logits
of the files as they run now had a KL of 1e-4 to 9e-4 from exact mode's and the same first token. A context of 65,536 fits beside
the larger chunks on this card with each of the three.

`TIE_FAST=t` does the same for dense Llama, Granite, Phi, Qwen2, Qwen3 and Qwen3.5 files on any card.

Without a GPU: `test_xheads.py attnq attnq256 attnqw` runs the kernels against binary64, with chunks of up to 2,048 rows, and
`test-gpu-prompts-long`, `-long35`, `-dense` and `test-gpu-muse-fast` whole small models.

### gpt-oss on sm86

`gptoss.asm` runs gpt-oss (docs/EXACT.md "gpt-oss"). What it adds to the ops:
`attention`'s window and sinks; `moe_route bias=`, a bias on the router's
logits; `moe_glu bg= bu= bd=`, biases on the experts' gate, up and down rows,
and `act=1`, the model's own activation in SwiGLU's place; and
`add_bias`, for the bias on the attention's output. `prog.asm` `rope_yarn.go` is
its YaRN, as `shared/gptoss.inc` `go_setup` has it.

`moe_glu` runs on lists of tokens (`moe_lists_args.inc`), which other families
can use too: the weights' type, a gate or none, gate and up in one tensor, the
activation and the form of the sum are fields of the call (`ops.inc` `MOA_*`),
and a row that takes any of them has `PM_MOEX`. Today there are kernels for
MXFP4, Q4_0 and Q8_0 experts, SwiGLU, gpt-oss's activation and Nemotron's
squared ReLU, and the sum in ascending expert id.

The experts stay in 4 bits. `cv_mxfp4` (`gptoss_args.inc`) lays an MXFP4 row out
so that a kernel gets 8 weights of a block of 32 from one word: 32 bytes per 64
weights, then the scale bytes. Bits 2 and 3 of a nibble change places on the way,
so that two `PRMT`s, each with a table of eight, and one `LOP3` give four of them as
int8 (`exact_gptoss.inc`, above `XGO_TABLES`).

A row of 2,880 values has two blocks of 32 past the last whole four, which the
contract adds up apart. A prompt's matrices take `k_x_gs_mx` (MXFP4) and
`k_x_gs_q80` (`exact_gemms.inc`): 64 rows by 64 tokens in one workgroup, whose
eight warps each load and unpack a share of the operands into shared memory, a
chunk of 256 weights ahead of the products.  In their predecessors, `k_x_gt_*`
(`exact_gemmt.inc`), each warp read its own operands one step ahead.  On an L4
those took about 98,000 cycles for two tiles of 32 tokens, most of them spent
waiting for memory.  A few tokens, and the one of a decode step, take GEMVs
(`exact_gemvr.inc`, below: `k_x_gr_mx`, `k_x_gr_q80`; `XGV_MX` and `XGV_Q80` in
`tie_rows.inc` choose the experts'): each of a token's experts by itself, without
the lists, gate and up in one launch (`x_ml_few`).

The norms write the matrices' int8 form too, in one launch: `k_x_norm_qf` gives the
bytes of `k_x_norm_q` for rows of up to 3,072 values.  Its sixteen warps hold the
whole row in registers and shared memory, one of them adds up the squares, and the
divisions and the square root are Newton steps with one fused correction.  A row
whose values leave the range those are exact in takes the steps of `k_x_norm_q`.
`k_x_norm_qf22` is the same with 22 warps, for rows of up to 4,224 values (Qwen3.5-9B, Qwen3-8B, Llama 3.1 8B), on an
L4 and an A10G (`x_norm22_ran`).  On those two the small gates of Qwen3.5's layers take eight tokens in two workgroups
(`k_x_g4y_q80`): four tokens in one take 3.9 µs on an L4, eight in one 24.5.
The router's dots of up to 16 tokens are `k_x_go_rdots2`: two experts a warp, and 36
steps of a row's chain loaded ahead.

In fast mode the experts and a few tokens' Q8_0 matrices run on the exact rows'
kernels. Attention has kernels of its own for the window and the sinks
(`heads_fast.inc` `k_h_attn_w`, `k_h_attn_1bw`), on the FP16 cache.

One token's attention, `k_h_attn_1bw`, has two ways.  Up to 255 positions a
workgroup does one query head.  Eight heads read the same keys and values, so
after a long prompt that was eight times the reading, and most of the time went
into waiting for it.  From 256 positions on (`HF_SPLIT_MIN` in `gptoss_args.inc`) the
workgroups of a KV head share the positions, as many as there are SMs for (16 at
most), and each does all eight heads for its share.  Their sums go to device
memory, and the workgroup that comes last joins them, as upstream's
`k_fused_qk_rope_gqa` does on SM120.  The kernel writes its output as int8 too, so the
matrix after it runs on `k_x_gr_q80`.

The atomic that counts the workgroups is `S_ATOMG_INC_GPU` (`exact_ext.inc`).
Upstream's `S_ATOMG_E_INC_STRONG_GPU` and `S_CGAERRBAR` are SM120's: an L4 stops at the
atomic with "Illegal Instruction Encoding" (Xid 13).  The address words of that
message aren't the instruction's.  It was found with copies of the engine that
have an `EXIT` at one place after another.

An A10G, an L4 and an L40S have run ggml-org's MXFP4 file (AWS g5.xlarge, g6.xlarge and
g6e.xlarge, driver 595.112.07, December 24, 2026). In exact mode the five recorded answers were the CPU
engine's, and so was every logit after 36 prompts of 1 to 1,700 tokens on three small
files; the real file's logits after four prompts were the same on all three cards. The L4
also ran the small files with a context of 60,000 tokens, whose prompts take
`k_x_attn_tw_h64`. In fast
mode the most likely token was exact mode's after the same four prompts, with a KL
divergence of at most 0.0012. Other GPUs refuse the model in both modes (`p_go_ran`,
`x_ran`).

Tokens a second in fast mode, beside llama.cpp v1.2.0 with flash attention on the same card
and file.  The L4 is one of Google's.  llama.cpp's reading of 512 and 8,000 there, and of 2,048 and
8,000 on the L40S, is from an earlier session.

| | A10G fast | llama.cpp | L4 fast | llama.cpp | L40S fast | llama.cpp |
|---|---|---|---|---|---|---|
| prompt of 512 | 5,551 | 4,972 | 3,630 | 3,605 | 13,190 | 12,575 |
| prompt of 2,048 | 5,544 | 4,970 | 3,630 | 3,395 | 12,960 | 12,668 |
| prompt of 8,000 | 5,163 | 4,742 | 3,450 | 3,404 | 12,060 | 12,102 |
| writing | 157.4 | 154.8 | 87.8 | 85.5 | 226.2 | 225.4 |
| writing after 2,048 | 155.1 | 151.0 | 85.9 | 82.7 | 221.4 | 217.9 |
| writing after 8,000 | 148.2 | 143.6 | 81.9 | 79.3 | 213.4 | 205.4 |

Exact mode, and its share of fast mode's speed:

| | A10G | L4 | L40S |
|---|---|---|---|
| prompt of 512 | 4,902 (88%) | 3,230 (89%) | 12,000 (91%) |
| prompt of 2,048 | 4,102 (74%) | 2,730 (75%) | 9,850 (76%) |
| prompt of 8,000 | 2,567 (50%) | 1,690 (49%) | 6,070 (50%) |
| writing | 145.0 (92%) | 84.6 (96%) | 206.8 (91%) |
| writing after 2,048 | 138.6 (89%) | 81.4 (95%) | 193.1 (87%) |
| writing after 8,000 | 127.9 (86%) | 73.1 (89%) | 183.4 (86%) |

`make test-exact-gpu-prompts-gptoss` checks the kernels one by one
(`test_xgptoss.py`), then whole prompts and generated tokens of three small files
against the CPU engine. Those prompts are at most 20 tokens. One of 520, which
crosses a chunk of 512 positions, was run once by hand (December 23, 2026,
`synth-gptoss-e.gguf`) and gave the CPU's logits too; the test for that edge is
the kernels' (`test_xattn.py attnw_h64`). `make test-gpu-prompts-gptoss` holds fast
mode's logits close to the CPU's.

#### How a prompt is cut up

In fast mode a prompt goes in chunks of up to 2,048 tokens on the L4, the A10G and the L40S (`prog.asm` `rows_max`), if their buffers fit beside the context, as for Qwen3.5's mixtures; exact mode's have 512.
An expert of a chunk of 512 has 64 tokens on average, and its rows are read once for however many there are.  A chunk's time on an L40S, ms, for all its layers:

| tokens a chunk | the experts' products (`k_x_gs_mx`) | the attention's matrices | attention | the activation | all | a token, us |
|---|---|---|---|---|---|---|
| 512 | 26.6 | 4.8 | 3.5 | 2.3 | 40.8 | 80 |
| 1,024 | 46.0 | 7.6 | 5.3 | 4.8 | 70.5 | 69 |
| 2,048 | 84.0 | 14.6 | 10.3 | 10.0 | 133.1 | 65 |

Tokens/s on December 30, 2026, medians of three rounds in turns with llama.cpp v1.2.0 (CUDA, flash attention, the `-ub` that was fastest for it), `scripts/bench/best.py`; before: chunks of 512, the same day:

| | reading 512 | 2,048 | before | 8,192 | before | writing | after 8,192 |
|---|---|---|---|---|---|---|---|
| L4 | 3,765, llama.cpp 3,489 | 4,324, 4,114 | 3,641 | 4,171, 3,898 | 3,498 | 87.3, 85.0 | 81.8, 79.5 |
| A10G | 5,558, 4,842 | 6,472, 6,079 | 5,560 | 6,071, 6,001 | 5,192 | 159.9, 152.1 | 150.7, 142.6 |
| L40S | 13,544, 12,255 | 16,622, 14,792 | 13,499 | 15,629, 14,738 | 12,761 | 231, 220 | 217, 201 |

On another L4 the same day llama.cpp read 2,048 tokens at 4,352 and 8,192 at 4,145 with `-ub 2048`, so there the two are level.  Fast mode's logits at 13 places after 2,100 and after 7,000 made-up tokens were the same bytes with chunks of 512 and of 2,048 on the L40S,
at most 3.6e-04 (KL) from exact mode's.

#### gpt-oss-20b in long contexts

On an L4 (g6.xlarge, December 27, 2026): ten made-up numbers all along a text that doesn't repeat, the files in `docs/`, then the question for all ten, in the model's
chat format with low reasoning effort and at most 700 tokens to answer.  llama.cpp v1.2.0 had the same ids.  How many of the ten were right:

| tokens | fast mode | llama.cpp | exact mode |
|---|---|---|---|
| 8,000 | 10 | 10 | 10 |
| 16,000 | 8 | 9 | 9 |
| 32,000 | 9 | 9 | 9 |
| 64,000 | 9 | 9 |  |
| 100,000 | 7 | 8 |  |
| 130,300 | 8 | 9 |  |

At 64,000 tokens fast mode's first 200 tokens were llama.cpp's.  With a passage of 2,500 tokens repeated 52 times, and no chat format, the model makes the numbers up after 130,922
tokens: fast mode and llama.cpp wrote the same ten wrong ones.

Which kernels read exact mode's cache goes by the context, not by the prompt.  Up to 49,152 tokens a CTA reads for eight tokens (`k_x_attn_bw_h64`), past that for one
(`k_x_attn_tw_h64`), and the L4 gets slower at every length.  So that's where the engine's own context ends.  Reading, tokens/s, then writing:

| tokens | in a context of 49,152 | in 65,536 |
|---|---|---|
| 8,000 | 1,743, 74.0 | 820, 26.2 |
| 16,000 | 1,149, 65.8 | 425, 15.4 |
| 32,000 | 668, 53.6 | 193, 8.4 |
| 48,000 | 471, 45.1 |  |
| 64,000 |  | 95, 4.4 |

The 64,000 took 11 minutes.  The most likely token after them, and the twelve written, were fast mode's.
`make test-gpu-slots-memory` holds the engine's own context to a shorter one's kernels.

### Mamba-2 on sm86: Nemotron 3, Nemotron 3.5, Granite 4.0-H

Three programs. `nemotronh.asm` runs `nemotron_h` (Nemotron 3 Nano 4B): a layer
is a Mamba-2 mixer, or attention without positions, or a feed-forward block with
squared ReLU, and its tensors say which. `nemotronmoe.asm` is the same source
with experts (`nemotron_h_moe`: Nemotron 3 Nano 30B-A3B, Nemotron 3.5 Lightning).
`graniteh.asm` runs `granitehybrid` files without experts.

| Op | Name | What it computes |
| --- | --- | --- |
| 32 | `conv_ssm` | OUT[b, m] = silu(the causal convolution of kernel 4 over IN's columns `col ..`, W0 the taps [M][4]) after W1 is added; the state is the layer's last three rows |
| 33 | `ssm_scan` | the state-space heads: `nh` heads of `hdim` channels with `n` states each, over IN = [X, B, C]; the steps from IN2's columns `col ..` and W1, W0 the decays, W2 the skip; A3 a scratch of 2 `nh` a row |
| 34 | `ssm_norm` | OUT = rmsnorm per group of `hdim` values of silu(IN) * IN2, times `weight` |
| 35 | `relu2` | OUT = max(IN, 0)^2 |
| 36 | `addto` | OUT += IN; with routes in IN2 and the experts' rows in A3, OUT += (their sum) + IN |

docs/EXACT.md "Mamba-2" and "Nemotron's experts" have the steps. The kernels are
in `exact_mamba.inc` and `exact_nmoe.inc`, and both modes run them. A layer has
two states, both zero at the start: the convolution's rows, and the heads'
`nh x hdim x n` floats. The scan is sequential, so a prompt chunk goes through a
head's rows one after another; the heads run side by side, one CTA each. The
steps and decays (softplus, exp) are computed in binary64 first
(`k_x_ssm_dt`).

*Rows of 128 k + 64 values.* The 4B is 3,136 wide. K-quants can't hold that, so
llama.cpp's Q4_K_M files have Q5_0 there. The pack stores Q5_0 as Q8_0 rows,
which loses nothing: the codes minus 16 and the file's own scales
(`q5_conv.inc`; `PL_AS` says that a layout's device rows are of another type).
Unsloth's 30B-A3B file has a Q5_1 matrix in each layer with experts; it becomes
Q8_0 rows by the float route, as on the CPU.
For one token's products the pack also makes rows of five bits a weight from those at
load (`exact_q5r.inc`: 22 bytes for 32 weights, as in the file, against 34), which
`k_x_gr_q50` reads (`exact_gemvr.inc`); prompts keep the Q8_0 rows (`q5r_args.inc`,
`LAY_Q5ROWS`).
`ssm_in` has a number of rows that is no multiple of 128, the largest GEMM tile, so the
program pads it with rows of zeros (`perm pad to=128`; Granite's to 64).

*Attention with 16 query heads a KV head.* The 30B-A3Bs have 32 heads on 2. In
exact mode a group of 16 runs as four CTAs of four heads (`x_att_groups`).

*Experts.* `moe_route flags=2` scores with a sigmoid; `bias=` counts for the
choice alone and `scale=` multiplies the weights. `moe_glu act=3` without a gate
is the squared ReLU of `up`. The experts run on `moe_lists_args.inc`. Nemotron
3.5's file has them in Q4_0, and they stay in 4 bits: `cv_q40` lays a row out as
the pack's Q4_K rows. A prompt's tokens go through `k_x_gd_q40`, with its operands in shared
memory; up to 15 tokens through `k_x_ge_q40`, a product a route. `k_x_nm_tiles` turns the
experts' lists of tokens into a list of tiles of 64, so the product has a CTA for each tile
that has tokens, and not for each that could have. Such a CTA takes two groups of 64 rows in
turn (`XGS_ROWS`): it loads the first weights of the second while it computes the last products of
the first. It would stand still at the start of every group otherwise, and it's alone on its SM. Both
prompt kernels load whole cache lines of 128 bytes, the tokens' codes and the Q8_0 weights alike.

*The next rows into the L2 cache* (`moe_ahead.inc`). With 512 tokens an expert gets a few dozen, and
their products are done before its weights come. A CTA loads them in pieces of 128 bytes a row, which
memory gives at two thirds of its rate. So while it computes, it has the rows of another CTA
come into the L2 cache, in the order they lie in memory: those of the one that starts about when it
ends, as many CTAs later as the card runs at once (`ml_ahead`). The loads go to no register and
nothing waits for them, so an answer can't depend on them; they stay inside the matrix, which
`test_xnmoe.py ahead` checks. It's on for the L40S and the L4. An A10G's L2 cache of 6 MB is too
small for it. Any GEMM over the experts' lists can take these macros: it needs a grid
with the rows first and the tiles second, eight registers at the start, three to keep, and a scoreboard.

*The router.* A prompt's logits come from `k_x_nm_rdotsc`, Gemma's `k_x_rdots_c`
(`gemma_route.inc`) for rows of 128 k values: a warp reads 8 tokens' rows and 16 experts' for 128
products.

*Chunks of 2,048 tokens.* A chunk of 512 tokens already goes to nearly all 128 experts of a
layer, so most of what it reads from memory is their weights. A longer chunk reads them once
too. So files with experts take prompts in chunks of up to 2,048 tokens (`rows_max`, `BIG_CHUNK`).
The 4B takes them too: a launch of a longer chunk leaves fewer SMs without a tile at its end.

*Fewer launches a token.* A launch costs about a microsecond before it does anything. For one
token the convolution writes its own state and has the heads' steps beside it (`k_x_conv_dt`), the
gate, the state-space norm and the int8 rows of the next product are one launch
(`k_x_norm_gqf`). A decode step's graph has the experts' steps in another order, with the same
results: one launch squares the experts' rows and the shared expert's (`moe_glu sum=2`,
`k_x_nm_act2`), and one adds up the experts, the shared expert and `x` (`addto in2= a3=`,
`k_x_moe_sums`).

*Rows shared out evenly.* A one-token product is as slow as its last warp, so the kernels
`k_x_ge_*` and `k_x_gr_q50` take the number of rows a warp from the launch
(`a_xwv_even`, `xge_rows`): as many as give every warp the card can hold at once the same
share, in as many waves as leave a warp 8 at most.

*A row in one piece.* On an L4, a warp of `k_x_ge_q80` or `k_x_ge_q40` has a row come into the caches whole when it starts
on it (`XGR_AHEAD` in `exact_gemvr.inc`, `xge_ahead`): a word of each 32 bytes, side by side, to no register.  The codes and the
scales of 1,024 weights are two pieces that start and end inside a cache line, and memory gives such pieces below its rate.  The
row after that one as well was slower.  Both modes have it, with the same bytes.  Rows that the loads don't cover whole, those of
the 4B, stay without, and so do the other cards, where it hasn't been measured.

*Q8_0 rows of a prompt in fast mode.* On Ada they take `k_k80_imma_128`, tiles of 128 rows by 128
tokens, split between the SMs where whole ones would leave many idle (`p_nh80` in `kq128_args.inc`).
In the 4B these are the Q5_0 matrices, whose rows the pack stores as Q8_0.

*Which files start.* An A10G, an L4 and an L40S have run Nemotron 3 Nano 4B and Nemotron 3.5
Lightning with Q4_0 experts. So those files start in fast mode on the cards of this pack, and in
exact mode on those three (`x_ran`). Their rows are in `mamba_rows.inc`, `nemotron_rows.inc`, `nmoe_rows.inc` and
`q5r_rows.inc`, and `p_nh` keeps every other file out of them. Files with experts of other types
and Granite's start in neither mode. `tie build` has no GPU form for a file of yours of any of these models;
`scripts/gpu/container.sh` makes the container ([gpu/README.md](../gpu/README.md#the-gpu-container)).
3.5 Lightning's has [an image of its own](../gpu/README.md#images-that-download-their-model).

On an A10G, an L4 and an L40S (AWS g5, g6 and g6e.xlarge, driver 595.112.07, December 24 and 25, 2026),
against the CPU engine with `--exact` on the same machine:

- NVIDIA's `NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf`: all logits after prompts of 1, 20, 106
  and 600 tokens and of 2,000 in one chunk, the same bytes; the five recorded requests
  ([EXACT.md](EXACT.md#reference-answers)) through the server and `tie-gpu`, the recorded
  tokens. The matrices' kernels before these (`k_x_mv_*`, `k_x_mm_*`, `k_x_gt_q80`) gave
  the same, and all logits of 48 written tokens after two prompts were the same with both.
- The five small files below, two shaped as Nemotron 3.5 and two as Granite 4.0-H: all
  logits after eight prompts each, of 1 to 600 tokens, two of them in chunks of 4 and of 64,
  the same bytes.
- Fast mode, the 4B: KL to exact mode's logits 0.9e-3 to 1.3e-3 after prompts of 100, 106
  and 700 tokens, with the same top token.
- ggml-org's `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf`: all logits after prompts of 1, 3, 130,
  600 and 2,000 tokens and one of real text, the same bytes as the CPU engines'; the five recorded
  requests, the recorded tokens. Here the CPU engines ran elsewhere
  ([VERIFICATION.md](VERIFICATION.md#nemotron-35-lightning-30b-a3b-q4_0-real-file)), and the context was 4,096 tokens.
- Fast mode, 3.5 Lightning: KL to exact mode's logits at most 7.3e-3 after the same prompts, with
  the same top token.

Speed with `lbench` (medians; 128 tokens written).  Nemotron 3 Nano 4B in fast mode, beside llama.cpp
v1.2.0 (`-ngl 99 -fa 1`) on the same card and file:

| tokens/s | prompt of 512 | llama.cpp | prompt of 2,048 | llama.cpp | writing | llama.cpp |
|---|---|---|---|---|---|---|
| A10G | 7,235 | 5,949 ± 125 | 7,599 | 6,001 | 156.6 | 155.7 |
| L4 | 5,027 | 4,742 ± 74 | 4,962 | 4,741 | 85.1 | 85.1 |
| L40S | 15,827 | 16,036 ± 691 | 17,449 | 16,294 | 221.1 | 222.0 |

Its exact mode, and what it costs against fast mode:

| tokens/s | prompt of 512 | prompt of 2,048 | writing |
|---|---|---|---|
| A10G | 5,064 (30%) | 4,190 (45%) | 153.0 (2%) |
| L4 | 3,860 (23%) | 3,179 (36%) | 83.0 (2%) |
| L40S | 13,394 (15%) | 11,679 (33%) | 216.7 (2%) |

Nemotron 3.5 Lightning in fast mode, beside llama.cpp v1.2.0 (`-ngl 99 -fa 1`) on the same card and file:

| tokens/s | prompt of 512 | llama.cpp | prompt of 2,048 | llama.cpp | writing | llama.cpp |
|---|---|---|---|---|---|---|
| A10G | 4,691 | 3,184 ± 316 | 6,633 | 4,309 | 138.4 | 137.4 |
| L4 | 3,094 | 2,637 ± 206 | 4,421 | 3,113 | 78.9 | 77.8 |
| L40S | 10,486 | 9,710 ± 604 | 15,777 | 10,037 | 197.6 | 194.7 |

The L4's writing, here and in exact mode, is from a later session, with the rows in one piece.

Its exact mode, and what it costs against fast mode:

| tokens/s | prompt of 512 | prompt of 2,048 | writing |
|---|---|---|---|
| A10G | 4,135 (12%) | 5,034 (24%) | 135.5 (2%) |
| L4 | 2,823 (9%) | 3,454 (22%) | 78.2 (1%) |
| L40S | 9,852 (6%) | 12,865 (18%) | 192.9 (2%) |

Of a written token of the 4B on the L4 in fast mode, the matrices are 91%: the Q5_0 ones 47%, the
Q4_K ones 18%, the LM head and the other Q8_0 ones 15%, the Q6_K ones 11%.

`make test-exact-gpu-prompts-mamba` and
`test-exact-gpu-prompts-nmoe` check the kernels one by one (`test_xmamba.py`,
`test_xnmoe.py`), then prompts of up to 20 tokens on five small files against the
CPU engine. One of 520, which crosses a chunk of 512, and a generated token
after it were run once by hand (December 23, 2026, `synth-nl-g4.gguf`) and gave
the CPU's logits too. `make test-gpu-prompts-mamba` and `test-gpu-prompts-nmoe` hold fast
mode's logits close to the CPU's. `make test-gpu-mamba-server` starts the
container's engine with the five files. `test_real_files.py`, a part of `make
test-gpu-contexts`, records the graphs of the files people download from their
headers alone, both modes: NVIDIA's 4B, 3.5 Lightning in Q4_0 and Q8_0, a 3 Nano
30B-A3B and three of IBM's Granite 4.0-H.

### Inkling 2 on sm86

`inkling.asm` runs `inkling2_loop` files ([MODELS.md](MODELS.md#inkling-2-gguf)).  It is
under test: it starts with `TIE_FAST=t` or `TIE_EXACT=t` alone, and `tie build` has no GPU form for it.
docs/EXACT.md "Inkling 2" has the steps.

Layers 6 to 17 of Inkling 2 Mini run three times: 48 visits of 24 layers (`visits`).  Each visit has KV
caches and convolution rows of its own.  A sliding layer's cache is a ring.  The cache is f32 in both modes.

| Op | Name | What it computes |
| --- | --- | --- |
| 31 | `res_mix` | the row's state: IN2[b, first + n - 1] = rmsnorm(IN[b]) without weights (without `in`: as it is); then, with W0, for each of its rows q (four at most) OUT, A3, A4, A5 = the n states from `first` on, summed by the softmax of state . q / sqrt(K) |
| 41 | `res_ctl` | OUT = IN - f IN + g IN2, u = W0 [rmsnorm(IN), rmsnorm(IN2)], f = tanh(W1 u), g = tanh(W2 u); A3: u's rows |
| 42 | `conv_res` | OUT (+)= (IN + the causal convolution of kernel 4 over IN's rows, W0 the taps [M][4]) `c`; IN2: four more taps a head and row; the state is the layer's last three rows |
| 43 | `heads` | each head's `hdim` values of IN times `scale`'s, cut to a length of `max` (without it: rmsnorm), times `tau`'s value for the position; into OUT, or into a `cache` at the position's row |
| 44 | `attn_rel` | attention without RoPE: a score plus the sum of A3's 16 factors times W0's row for the distance; IN2 a sink a head and row; `window`, `ring` |

The experts are NVFP4, or Q8_0 rows (Q5_K becomes Q8_0), on `moe_lists_args.inc`: gate and up are one
matrix (`flags=4`), `act=4` is SiTU, `gs` and the router's `ds` the file's scales per expert.  `cv_nvfp4`
(`ink_args.inc`) lays a row out as nibbles in order, then the scale bytes.

Kernels of the contract's steps are in `exact_ink.inc`:

- `res_mix` `k_x_ink_mix`, `conv_res` `k_x_ink_conv`, `heads` `k_x_ink_heads`, the router's choice `k_x_ink_route`, the
  activation `k_x_ink_act`.
- `res_ctl` is two launches, u and then the rest: `k_x_ink_dn1` and `_up1` for one token, `_dn8` and `_up8` in tiles of
  eight tokens.
- `attn_rel` is `k_x_attn_i` (`exact_attn.inc`) for one token.  For a chunk it is `k_x_attn_ic` (`exact_attnc.inc`), which
  takes 32 queries a workgroup and reads K and V once for all of them.  Caches of more than 32,768 positions keep `k_x_attn_i`.
- A token's experts take `k_x_ge_nv`, a chunk's `k_x_gl_nv` (`exact_gemmn.inc`): 64 rows by 64 tokens a workgroup, and a
  workgroup for each tile of 64 tokens that the lists fill (`k_x_nm_tiles`).  NVFP4 rows have a scale for 16 weights and
  eight chains.  So two warps share a piece of 32 rows by 32 tokens, each has four of the chains, and at the end one takes
  the other's over.

Fast mode has kernels of its own, in `ink_fast.inc` but for the first:

- `k_g_ink_tile8` (`gemma_tile.inc`), a chunk's products with NVFP4 rows, in tiles of 128 rows by 64 tokens.  It makes the
  weights int8 as it loads them, with one scale for 32 of them where the file has one for 16.  The rounding is half a step of
  1/127 of the 32 weights' largest possible value at most.  The products are then `IMMA`'s, as with Q8_0 rows.  On the L40S
  and the L4 it has the next rows come into the L2 cache (`moe_ahead.inc`).
- `k_g_attn_i`, a chunk's attention in tiles of 32 queries by 32 keys, and `k_g_attn1_i`, one token's with 16 warps a query
  head.  Both are Gemma 4's (`GF_ATTN`, `GF_ATTN1` in `gemma_fast.inc`) with the bias, the sinks and an f32 cache.
- `k_g_ink_mix`, `k_g_ink_act` and `k_g_ink_route`, near the exact ones, and `k_g_ink_dn1` and `k_g_ink_up1` for one token's
  `res_ctl`.

For one token fast mode takes exact mode's kernels for the Q8_0 matrices, the norms before them and the gate.  A prompt goes in
chunks of up to 2,048 tokens (`rows_max`), as with other files of 128 experts.  k and v are one lane, and q, the bias's
factors, the sinks and the gate another.  A chunk in fast mode has no lanes, because its int8 rows have one place.

`test_xregs.py` also checks that a workgroup's threads times its registers fit an SM's 65,536.  A launch past that
gives an exception on a card, and the emulator doesn't notice.

Without a GPU: `make test-exact-gpu-prompts-ink` runs each kernel on the emulator against the contract's
reference and compares the logits of two small files with the CPU engine's, byte for byte, the first 256 of them:
prompts of 1 to 20 tokens, in chunks of 4 and 8 too, and generated tokens, past the window, the table's last
distance and `log_scale_floor`.  `make test-gpu-prompts-ink` holds fast mode's logits close to the CPU's, on a file
that uses all its experts.  In the others a rounding can pick another expert.  `make test-gpu-ink-server` starts the
container's engine with a small file, and records the graphs of the real model's shape in both modes, with
contexts of 4,096 and 32,768.

On an L4, an A10G and an L40S (AWS g6, g5 and g6e.xlarge, driver 595.112.07, December 25, 2026) with Unsloth's UD-Q4_K_M
file ([MODELS.md](MODELS.md#inkling-2-gguf)), the same on all three:

- Exact mode: the CPU engine's logits, byte for byte, after chat prompts of 1,536 and 3,000 tokens and of 16 fewer, and
  after 8 and 16 tokens more.  On the L4 also at 1,536 places of six other chats, one token at a time, and at 96 places 16
  at a time, and three greedy answers are the CPU's; on the A10G at 768 and 48 places of three of the chats.
- Fast mode, mean KL from llama.cpp v1.2.0's logits (its CPU backend, F32 cache, flash attention off), one token at a time:
  0.0021 at 3,840 places of the model's own answers, exact mode 0.0021.  At 1,536 places of documents in a question: 0.068
  and 0.079.  With the prompt's tiles, 16 tokens at a time, at 240 places of the answers: 0.0026 and 0.0023.

Seven questions through the server in fast mode: two answers are the CPU's, two have its text after other thinking, and three
are worded another way.  All seven are right.

| Tokens a second | prompt of 512 | 2,048 | 4,096 | 8,192 | writing |
| --- | --- | --- | --- | --- | --- |
| L4, fast mode | 1,852 | 2,091 | 2,008 | 1,934 | 49.9 |
| L4, exact mode | 1,353 | 1,442 | 1,333 | 1,235 | 45.2 |
| L4, llama.cpp v1.2.0 | 1,306 | 1,346 | 1,306 | 1,244 | 49.0 |
| A10G, fast mode | 2,569 | 3,081 | 2,977 | 2,838 | 81.9 |
| A10G, exact mode | 1,872 | 2,028 | 1,915 | 1,776 | 67.8 |
| A10G, llama.cpp v1.2.0 | 1,709 | 1,870 | 1,831 | 1,774 | 71.2 |
| L40S, fast mode | 5,961 | 7,377 | 7,099 | 6,835 | 116.3 |
| L40S, exact mode | 4,596 | 5,138 | 4,818 | 4,467 | 96.9 |
| L40S, llama.cpp v1.2.0 | 5,046 | 4,588 | 4,517 | 4,345 | 106.7 |

TIE's numbers are medians of four or six runs, from the evening of that day; llama.cpp's are from sessions earlier that day.

In a prompt of 2,048 tokens on the L40S `k_g_ink_tile8` takes 34% of fast mode's time.  In exact mode, on the L4,
`k_x_gl_nv` takes 39% and `k_x_attn_ic` 22%.

Not run on a card: exact mode through the server.

### Qwen4 on sm86 (ops 20-26, fast mode)

`families/qwen4.asm` is family 2 (Qwen3.5's numerics), so the sm86 pack's
Qwen3.5 rows serve its matrices, DeltaNet, gated attention and (with the
MoE rows) its experts; `kernels/sm86/qwen4_rows.inc` / `qwen4_args.inc` add
the rest, ahead of `qwen35_rows.inc`, as upstream's Qwen4 engine
(`00-engine/kernels/sm86/qwen35-moe/host_qwen4.asm`) launches its kernels
(`kernels_qwen4.asm`, `q35_k_hc_*`, `q35_k_ple_*`) where the op layer's
layout allows, and the pack's own (`kernels/sm86/qwen4_kernels.inc`, in the
pack's code image) where an op reads part of a wider row:

| op | sm86 (fast) |
|---|---|
| `hc_pre` 20 | `k_hc_norm4` (a CTA per (stream, row); `flags=1`: the chunk's last row, read from the forward's rows as a head's `NRF_LAST` norm is) |
| `hc_act` 21 | `k_q4_hc_act` (the low-rank half of the 260-wide down \| inject rows: `ldx=`) |
| `hc_mix` 22 | `k_hc_gate_mean` |
| `hc_add` 23 | `k_q4_hc_add` (the inject at column 256 of those rows), `flags=1` `k_hc_broadcast` |
| `ple_rows` 24 | the host: each token's 2- and 3-gram hashes, the table's 16 IQ4_NL rows decoded to f32 into a host-visible buffer when the state block is written (`q4_ple_stage`, from `pack_state`, in `qwen4_ple.inc`; [below](#the-tables-rows-on-a-host-with-little-memory)), then `k_vram_copy_128` to the GPU |
| `ple_mix` 25 | five launches: `k_hc_norm4` (keys, in place), `k_hc_norm4` (the streams into A4), `k_ple_gate_bcast` (the gated value into the keys' rows), `k_hc_norm4` (its norm into A4), `k_ple_conv_add` (conv over the 9-row history, SiLU, both into the streams) |
| `qsa_index` 26 | while every cell is attended (positions below `top + kpool - 1` = 2,051): `k_q4_fill` writes each row's count ~0 and the attention rows read all cells; the decode graph's regime changes there (`pack_regime`).  Longer contexts: below.  A context of no more than those positions leaves the indexer out, its two matrices too (`dense` in `families/qwen4.asm`, on every GPU) |
| `matmul` BF16 | `k_q4_mv_bf16` (the indexer's q_proj / k_proj: a warp a row, any B) |
| `matmul` M = 64 n + 4 | a chunk of 16 or more: the Q8_0 IMMA GEMM on the first M - 4 rows, the B-row GEMV on the last 4 (upstream's lo and inject slices of `hc_*_down_inject`) |
| `matmul` BF16, a chunk of 16 or more | the Q8_0 GEMMs, on Q8_0 rows made once at the start (`pack_derive_alt`), as exact mode has them |
| `conv_l2` on q\|k\|v\|z rows | `k_conv4_l2_fused` with the row stride `ldx=` (its `convwidth`, which it uses for nothing else) |
| `gated_norm` `flags=1` | `k_q4_gnorm_sig` (upstream's `k_rmsnorm_sigmoid_heads` with z's row stride `ldz=`) |
| `delta`, a chunk, A6 given | `k_q4_delta_gates` (upstream's gate pass on Qwen4's [beta \| alpha] rows) into the scratch A6, then `k_delta128_prefill` |

The runtime's part: `TIE_PLE_PATH=FILE` (tieops; llama.cpp's `--ple`) maps a
second GGUF, whose table `gguf_index` lists after the model's tensors with layout
`LAY_HOST` (not uploaded; the VA is the host address of the mapping; anything else
in that file is left alone, so a weight that is only there is a missing one);
`ops.inc`'s out slots for ops 20-26; the keys `ldx=` (`conv_l2`, `hc_act`,
`hc_add`) and `ldz=` (`gated_norm`) and `delta`'s A6. Metal reads each
activation's row stride itself and ignores them. The GPU container maps the
table with `--ple` (the server's `TIE_PLE_PATH`); the no-OS image has it on its disk
as `PLE.GGUF` and keeps it in memory (`x86/baremetal/platform/ple.asm`).

The experts take Q4_K or IQ4_XS gates and ups (IQ4_XS: upstream's
`k_moe_gate_up_swiglu_iq4xs` for one token and up to 15 rows,
`k_moe_grouped_iq4xs_hmma` for a chunk of 16 or more) with Q4_K or Q5_K downs,
and Q4_K ones with Q6_K downs. The PLE key and value matrices may be BF16.
`pack_ctx_max` caps the context at the positions the rows serve (`top_k + 3`),
which `size_context` rounds down to 2,048 by itself.

##### The table's rows on a host with little memory

The table has 11.5 GB, and a token's 16 rows lie anywhere in it.  On a host that has no room for it beside the model file they come from the disk.  Up to v0.9.3 the engine fetched one after the other and waited for each: a prompt's first
2,048 tokens took 8 s on an L40S (g6e.xlarge, 32 GB), with 25,085 waits for a page.  Four things now; the first and the third are in `shared/`, for every engine, their numbers in `ple_nums.inc`:

- **All addresses of a run first** (`ple_rows.inc`).  When a row turns out not to have been in memory (it took longer than 20 us), the kernel is asked for the pages of the next 2,048, which the disk reads side by side (`host_ahead.inc`, `madvise`), and the row behind those is looked at again: a
  host whose memory is full may give such pages away before they are read, and then no more than that many come one by one.  Rows in memory cost no call; each is fetched into the cache while the twelve before it are read (5.2 ms became 3.1 for 2,048 tokens on an AWS m7a).
- **The next chunk's rows while the GPU works** (`q4_ple_next`, called by the encoder between a graph's start and its end: `ops_while`).  They go to the host's own memory; `q4_ple_stage` looks whether the run that comes is the one that was looked at.
- **The whole table before the first prompt** (`table_ahead.inc`, in the container's engine).  Once the model is loaded the file is read from its start to its end and mapped, 1 MiB at a time, and only then the engine says that it's ready; a file that is in memory already
  costs a second.  The model's file, whose weights are on the GPU by then, is the first to give its memory back (`MADV_COLD`).  Where the host has less than the table and 1 GiB to give (`MemAvailable`, or the container's limit), it's left alone, and a line at the start says so.  Nothing is read beside a prompt.
- **A short first chunk while the table is cold** (`ops_look`: 64 rows spread over the table are timed before a prompt, and 16 slow ones say so): a quarter of it, for chunks of 1,024 tokens and more, so that the disk and the GPU work side by side from then on.  Exact mode's bytes don't depend on the chunks.

The first prompts after a start with nothing of the two files in memory, made-up tokens, tokens a second, UD-IQ4_XS, fast mode, on machines with 16 GB of memory (g5.xlarge and g6.xlarge, their own disks), December 31, 2026:

| | | 512 | 2,048 | 8,192 |
|---|---|---|---|---|
| A10G | TIE | 3,338, 3,351, 3,351 | 4,439, 4,442, 4,446 | 4,247, 4,253, 4,252 |
| L4 | TIE | 2,441, 2,489, 2,474 | 2,722, 2,722, 2,726 | 2,585, 2,577, 2,572 |
| | llama.cpp | 2,254 | 2,588 | 2,609 |

*A host whose memory is full:* the L4's machine, the engine in a container of 5 GB.  With all rows of a chunk asked for at once the kernel sometimes gave them away again before they were read: prompts of 8,192 tokens came at 709 to 2,020 tokens a second,
the slowest with 27,015 pages fetched one after the other.  With 2,048 at a time it was 911 such pages at most, in six prompts.

`make test-gpu-ple-rows` compares the rows with NumPy's and counts what is asked for; `gpu/vfio/table_ahead_test.py` (in `make test-gpu-hostile-files`) looks in the kernel's books whether the file is mapped, and that one too large for the host is left alone.

*Past them:* the A10G, the L4, the L40S and the RTX PRO 4500 take contexts of up to 32,768 tokens in both modes (`q4_sms` in `ops_pack.asm`).
Any other card ends at 2,048; `TIE_FAST=t` and `TIE_EXACT=t` let it try.
That goes for files of Qwen4-35B-A3B's shapes, for which there are kernels (`q4_long`); any other file with an indexer keeps
the cap of `top_k + 3`.  A context past the cap is a multiple of four: `size_context` rounds down what `TIE_CTX_LEN` asks for.
Both modes share the indexer (`exact_q4i.inc`), all of it in f32: `k_x_iq` writes
the queries and keys, `k_x_ipool` the key of each block of four cells, `k_x_iscore` a token's scores and `k_x_isel` the
512 best blocks in their order.  The attention then reads those blocks and the last, incomplete one as if they
stood side by side: `k_x_attn35_l` in exact mode.  In fast mode a prompt's tokens take `k_q4_attn_p` (`q4_attn.inc`: a warp
for a token and KV head, scores and sums on the matrix units), and one token `k_q4_attn_l2` (`heads_long256.inc`), whose
cells several CTAs share.  An attention row that reads
every cell refuses a call that needs the lists (`q4_lists`), so a shape without a row for them stops there too.
With drafts the second token's indexer waits for the first one's (`qmd3_lanes.inc` `ln_dep`), whose keys it reads, and each
of the two has its own rows of angles.  The draft block attends every cell, however long the context is: it's a guess.
`make test-gpu-prompts-q4idx` and `make test-exact-gpu-prompts-q4idx` run small files past the limit on the emulator.

The rows of a chunk that fill whole sixteens of positions take the flash attention (`k_flash256_half*`), those before
and after them `k_attn_gate_256_prefill_half`, as launches of their own (`q_flash_ends`).  That goes for every file with gated
heads of 256: Qwen3.5's, 3.6's and 3.8's too.  `scripts/gpu/test_fast_lists.sh ends` runs such chunks on the emulator.

A prompt goes through in chunks of up to 2,048 tokens in fast mode (`rows_max` in
`prog.asm`), not 512 as elsewhere: a chunk reads nearly all of a layer's 256 experts, and a
larger one reads them for more tokens.  `size_context` counts the larger buffers.  A matrix
of 256 long rows, in fewer tiles of 64 x 64 than the card has SMs, takes tiles of 16 x 16
(`q8g`).  A tile of 512 values or fewer is never split between CTAs (`KQ_FEW`, for
every model): on an L40S, 384 tiles of 256 values took 2.1 ms split, the partial sums and
all, which the last chunk of a prompt could run into.

Memory (Unsloth's UD-IQ4_XS): the weights 19.1 GiB (the GGUF's data region
uploaded whole, with the MTP block that only drafts use), 19,917 MiB in use on an A10G;
the 11.5 GB table stays in host memory (the mapping; the page cache holds the
rows read), 16 rows of 72 bytes a token.

Checked without a GPU (Sat Dec 19, 2026): the kernels on the SASS emulator
against NumPy (the pack's hc_act, hc_add, gnorm_sig, delta_gates, mv_bf16,
fill under its audit, and upstream's hc_norm4 in place too, gate_mean,
broadcast, ple_gate_bcast, ple_conv_add with its history, conv4_l2 at a
row stride: relative error at most 3e-7). On an r7i.2xlarge: existing programs'
launch streams the same as fork main's (cmp.py: qwen3 fast and exact,
qwen35, llama, phi3 synthetic files, 9 and 600 ids: 0 differences); that
file's header (the rest zeros) records and runs every launch of the
chat prompt and of 600 ids (a 512-row chunk). Then the Qwen4 program with
its experts replaced by one matmul (before the MoE rows were on main), on a
small qwen4exp file at the rows' shapes (head 256, DeltaNet heads of 128,
PLE rows of 128), the prompt's logits on the emulator (replay.py, the LM
head's first 256) against upstream's NumPy reference (`qwen4_ref.py`,
float64, its experts replaced the same way): 1 id (the decode graph), 5,
20 in chunks of 15, 33 in chunks of 8 (its last a decode step after the
chunks): max difference 0.68%, 0.31%, 0.26% and 0.47% of the logits' spread, the same argmax and top 5 each time. With
UD-IQ4_XS's tensor types and the experts in (Dec 23, 2026; a generated file, 64
experts, layers of half the real width): 1, 5 and 20 ids, the last one chunk
through the grouped experts and the IMMA GEMMs, max difference 0.37%, 0.34% and
0.60% of the spread; 1 id at the full width 0.34%. `make test-gpu-iq4xs` runs the two
IQ4_XS kernels alone. The flash attention is not in these checks.

On an A10G: [QWEN4.md](QWEN4.md#on-an-nvidia-gpu).

Where fast mode rounds, beside the CPU engine:

| step | GPU, a chunk of 16 or more | GPU, one token | CPU, fast and exact |
|---|---|---|---|
| matrix inputs | int8, a scale per 32 | the same | the same |
| `hc_*_down_inject` | int8 | int8 | int8 |
| PLE key and value | int8, Q8_0 rows | f32 | int8, Q8_0 rows |
| router | fp16 | f32 | int8 |
| experts | fp16 | f32 | int8 |
| weights not Q8_0 or Q4_K | as in the file | as in the file | requantized to Q8_0 rows |
| K and V | fp16 | fp16 | f32 |

So the GPU rounds more than the CPU only in K and V, and that is the smallest of them. On a
34-token prompt, each alone against the float32 run (error of the logits,
standard deviation; the logits' own is 2.2): int8 inputs 0.73, the CPU's router
0.53, its weights 0.48, its experts 0.36, the GPU's fp16 experts 0.08, fp16
router 0.015, fp16 K and V 0.001. Nearly all of it is the expert choice: with the float32
run's experts, all the GPU's roundings together leave 0.14. The A10G's own
outputs, op by op at that prompt (`tieops probe`), are as far from the float32
run as the same roundings simulated in NumPy (median ratio 1.00).

Not yet: gates and ups in other types (UD-Q4_K_M has Q5_K ones), a Q8_0 output
matrix (UD-Q4_K_M), an IQ4_NL embedding (UD-Q4_K_S).

#### Qwen4 in exact mode

The rows are `kernels/sm86/exact_q4_rows.inc`, their writers `exact_q4_args.inc`, the
kernels `exact_q4.inc`: the arithmetic of [EXACT.md](EXACT.md) ("Qwen4") for the tensor
types of Unsloth's UD-IQ4_XS.  They have run on an L4, an A10G and an L40S, so `x_ran` lists those; on any
other GPU `TIE_EXACT=1` refuses a Qwen4 file, and `TIE_EXACT=t` runs it for a check.

| op | exact row |
|---|---|
| `hc_pre` | `k_x_norm4`: the exact norm, a weight row a stream; for up to 16 tokens `k_x_norm4f`, which loads a stream's values and weights at once and keeps them |
| `hc_act`, `hc_mix`, `hc_add` | `k_x_hc_act` (SiLU), `k_x_hc_mix`, `k_x_hc_add`: the logistic function in binary64, as the CPU engines compute it |
| `ple_mix` | `k_x_norm4` for the keys, the streams and the gated value, `k_x_ple_gate` (the dot in 32 lanes), `k_x_ple_conv` and `k_x_ple_hist` |
| `conv_l2`, `delta`, `gated_norm` | Qwen3.5's exact kernels with a row stride (`k_x_conv4`, `k_x_gate4`, `k_x_gnorm4`); the output gate is a sigmoid |
| `gate_add` | `k_x_gate_fma`: one fma onto the experts' sum |
| `matmul` M = 64 n + 4 | the GEMM on the first M - 4 rows, `k_x_mv_q80n` a token on the last 4 |
| `embed` Q5_K | `k_x_embed_q5kg` |
| `quant` BF16 | `k_x_cv_bf16`: Q8_0 rows made once, after the upload |
| `moe_glu` IQ4_XS | `k_x_cvf_iq4xs` makes the Q8_0 rows of the experts a chunk needs in a scratch buffer, as many at a time as fit, and the Q8_0 products read them |
| `matmul` of `ssm_beta_alpha`, Q8_0 | `k_x_dot_q8f`: Qwen3.5's `k_x_dot_q8g` with sixteen blocks' loads at once |
| the rest | Qwen3.5's exact rows and those of the experts; the n-gram rows' copy and the "every cell" index are fast mode's |

A prompt goes through in chunks of up to 2,048 tokens here too (`OC_MAX_CHUNK`), so the rows
of IQ4_XS experts are made once for all of it.

On the L40S the context ends at `top_k` (2,048), not at `top_k + 3`: one token's attention has a faster
kernel for caches of whole tiles of 32 positions.  One that `TIE_MAX_SEQ` sets can be any
length up to that.

On an L4 (Google g2-standard-4, December 24, 2026), UD-IQ4_XS and its table, 2,040 tokens
of text from this repository's docs, all 248,320 logits after each of 2,605 calls against
the CPU engine's (the same on x86-64 and ARM64): the same bytes each time.  The calls:

| calls | |
|---|---|
| one token at a time | 2,040 |
| 3 tokens, then 5 at a time | 409 |
| 16 at a time | 128 |
| 17, then 100 at a time | 22 |
| 512 at a time | 4 |
| 2,039, then one | 2 |

The five recorded requests ([EXACT.md](EXACT.md#reference-answers)) through the server and
`tie-gpu` gave the recorded texts, and the small file below its prompts' logits at contexts
of 64 and 50.  An A10G, an L4 and an L40S (AWS g5.xlarge, g6.xlarge and g6e.xlarge, driver
595, December 24, 2026) gave the CPU engine's bytes after the same 2,605 calls too, and the
recorded texts.  Speed there, with `lbench` (512 or 1,920 tokens; 128 written), tokens/s:

| card | mode | prompt of 512 | prompt of 1,920 | writing |
|---|---|---|---|---|
| A10G | fast | 3,433 | 4,329 | 109.6 |
| | exact | 1,630 | 2,242 | 78.9 |
| | exact, share of fast | 47% | 52% | 72% |
| L4 | fast | 2,349 | 2,581 | 68.7 |
| | exact | 1,170 | 1,571 | 58.5 |
| | exact, share of fast | 50% | 61% | 85% |
| L40S | fast | 7,290 | 9,250 | 160.8 |
| | exact | 5,560 | 7,570 | 121.5 |
| | exact, share of fast | 76% | 82% | 76% |

The L40S's are from December 25, 2026, the exact ones with the experts' rows kept beside the model
([above](#mixture-of-experts-ops-14-16)).

Fast mode beside llama.cpp v1.2.0 (`-ngl 99 -ot per_layer_token_embd=CPU`) on the same card
and files, tokens/s:

| card | prompt of 512 | prompt of 1,920 | writing |
|---|---|---|---|
| A10G | 2,412 | 2,888 | 97.7 |
| L4 (AWS; the long prompt on Google's g2-standard-4) | 2,089 ± 156 | 2,469 | 66.4 |
| L40S | 6,279 ± 339 | 7,722 | 138.8 |

*Longer contexts* (December 25, 2026; AWS g5.xlarge and g6.xlarge, driver 595).  Exact mode's 248,320 logits after 2,051,
2,052, 2,100, 4,000 and 8,000 tokens were the CPU engine's bytes on both cards, in chunks that end at position 2,051, cross
it or begin behind it, and with the last tokens one at a time: eleven runs on each.  So were the tokens written after 2,040
and after 4,000.  Tokens/s, from the second run on:

| card | after | fast: reading | writing | llama.cpp v1.2.0: reading | writing | exact: reading | writing |
|---|---|---|---|---|---|---|---|
| L4 | 512 | 2,483 | 69.0 | 1,965 ± 163 | 66.0 | 1,167 | 57.9 |
| | 1,900 | 2,681 | 69.0 | 2,577 | 64.9 | 1,564 | 57.9 |
| | 4,000 | 2,666 | 68.9 | 2,620 | 64.3 | 1,515 | 57.6 |
| | 8,000 | 2,622 | 68.8 | 2,594 | 64.3 | 1,480 | 57.5 |
| | 32,000 | 1,666 | 69.1 | | | 1,147 | 57.8 |
| A10G | 512 | 3,555 | 109.8 | 2,477 ± 188 | 93.8 | 1,626 | 77.6 |
| | 1,900 | 4,471 | 109.7 | 3,212 | 94.6 | 2,240 | 77.5 |
| | 4,000 | 4,486 | 109.8 | 3,302 | 93.4 | 2,163 | 77.6 |
| | 8,000 | 4,432 | 109.8 | 3,283 | 94.2 | 2,127 | 77.5 |
| | 32,000 | 2,702 | 110.2 | | | 1,547 | 77.7 |

The contexts were 32,768 in fast mode and 16,384 in exact mode (32,768 for the last line, one run, before `k_q4_attn_p`, whose
prompt is read faster now).  Fast mode's logits, on 6,000 tokens of [USAGE.md](USAGE.md), were as near to exact mode's past the
limit as before it: a KL of 0.013 in the mean from there on, 0.024 to 0.026 before, the first choice the same at 119 (L4, before
`k_q4_attn_p`) and 120 (A10G, with it) of 123 places.  At 32,768 tokens the card had 21,423 MiB in use in fast mode and 22,159 MiB in exact mode.

On an L40S (g6e.xlarge, December 27, 2026) exact mode's logits after 2,051, 2,052, 2,100, 4,000 and 8,000 tokens were the CPU
engine's bytes in a context of 32,768.  They were the same in other chunk sizes (512 for 8,000 tokens, 100 for 4,000),
in a context of 8,192, and with the last tokens of 2,100 and 4,000 one at a time.  Fast mode's KL from exact mode, on the same text as above, was 0.011
in the mean past the limit and 0.018 before, the first choice the same at 120 of 123 places.  Tokens/s in a context of 32,768,
the median from the second run on (after 32,000 tokens: one run):

| after | fast: reading | writing | exact: reading | writing |
|---|---|---|---|---|
| 512 | 7,285 | 156.5 | 5,500 | 116.6 |
| 1,920 | 9,318 | 155.0 | 7,570 | 115.9 |
| 4,000 | 8,928 | 150.0 | 6,981 | 113.6 |
| 8,000 | 8,710 | 149.9 | 6,605 | 113.5 |
| 32,000 | 5,868 | 148.8 | 6,208 |  |

Past 2,051 tokens a token's attention in exact mode is `k_x_attn35_cl` on the L40S: a CTA for each 512 of the chosen cells, then a merge, as `k_x_attn35_c` has it
for every cell.  `k_x_attn35_l`, a CTA a KV head, took 780 us a layer there and held up all the rest (`TIE_PROF`).  The new one takes 46.  60 tokens' logits after 4,000
were its bytes.  The A10G and the L4 keep `k_x_attn35_l`: they don't write more slowly past 2,051 tokens, and they haven't run the other.
The first prompts after a start are read more slowly, because the second file's rows come from the disk: the first one of 32,618 tokens in fast mode took 32 s.
With 32,768 tokens the card had 21,691 MiB in use in fast mode and 43,656 MiB in exact mode, the experts' kept rows among them.

Fast mode's distance from exact mode on an L4, KL after the same text: a token at a time
(2,040 places) the median is 0.045 and the mean 0.218, in chunks of 16 (899 places) the mean
is 0.186.  A few places make most of the means.

All three cards take the experts' newer kernels with this model (`x_newe_q4` in
`exact_moe_args.inc`: `k_x_gr_iq4xs`, `k_x_cvg_iq4xs`, `k_x_gr_q4kg`, `k_x_gs_q4kg`), which
gave the CPU engine's bytes there after the same calls, and the recorded texts.  So did
`k_x_norm4f`, `k_x_dot_q8f` (`x_newn_ran`) and the larger chunks (2,607 calls, two of them of
1,024 and 1,016 tokens).

TIE's are from the second run on: the first prompt after a start is slower (512 tokens in
0.89 s and 0.59 s on an L4).  Exact mode took at most 20,110 MiB on the card.  The machine
had 16 GB of memory, and the table is 11.5: these runs held it there.  Left on the disk, the
first 512 tokens took 6 s, while their rows were read.

Checked without a GPU:

- `tests/exact/gpu/test_x4.py` runs each new kernel but the embedding's on the SASS
  emulator against the contract's reference, byte for byte, under the audit (`make
  test-exact-gpu-audit`).
- A generated file of those types with its table (`tests/exact/models_test.py`'s
  `qwen4-ud`: rows of 512, eight query heads on one KV head, 16 experts), whole prompts on
  the emulator against the CPU engine: one id, three and a decode step, five in chunks of
  four, 20 in one chunk, 20 in chunks of 16 and a decode step.  The first 512 logits are
  the CPU engine's bytes each time, also with a scratch buffer that holds five experts'
  rows.  `make test-exact-gpu-prompts-q4` runs the second and the last.
- A file with the real one's matrix shapes and types and four layers: every launch of
  prompts of 1, 15, 16, 512, 600 and 2,040 ids and of three decode steps is recorded, not
  run.  (It doesn't show how many launches 40 layers take.)

#### Drafting on sm86

What drafting does and what stays the same: [QWEN4.md](QWEN4.md#drafting).  The container
does it by itself; `TIE_DRAFT=0` turns it off, and `TIE_DRAFT=1` turns it on in `tieops`.  It has run on an L4: there two tokens side by side took about 1.4 decode steps, worked out from
the speeds in both modes, and the draft layer with the whole output matrix 2.7 ms, 1.8 of them that matrix.

- `runtime/ops/draft.inc` (in `prog.asm`, with `OPS_DRAFT`) does it below `lo_step`, whose interface stays
  the same.  It records the passes over two and over four tokens (`DR_LANES`), the copies back for each number of tokens
  that stay, and the draft block, once for each place its streams can be in: a decode step's buffer and the later
  tokens'.  Four are recorded only where `TIE_DRAFT_ROWS=4` asks: in fast mode they were slower than two on an L40S and an RTX PRO 4500, and
  with Qwen3.6-35B-A3B 7 of 16 runs on the L40S ended with an MMU fault, a read behind the one-row buffer of the experts' outputs.  The loop
  over a token's experts read its flag 8 cycles after the comparison, where 13 are needed ([more](#reads-that-come-too-early)); that is mended.  Passes of two ran 75,000 tokens there without one.
- `dr_plan` says how many tokens the next pass takes, from the times of a step and of either pass and from how often
  guesses were right, by their place.  Its numbers are the CPU engines' (`shared/guess_rules.inc`, `GR_L*`).  `TIE_DRAFT_ROWS=2` or `4` (`tieops`) fixes it: a test's switch.
- The draft block is the `if DRAFT` part of `families/qwen4.asm`, and of `qwen35.asm` and `qwen35moe.asm`, whose common part is
  `families/drafts35.inc`.  It is recorded with exact mode's rows in both modes.  Its cache is f32.  In fast mode its matrices get the
  forms that these rows read (`draft_args.inc` `of_drafts`), and no others.
- The block's tensors are placed only when drafts are asked for (`prog.asm` `lay_trunk`).  Without drafts no file is refused for their types,
  and with them a type that no row reads means a start without drafts.
- The draft block chooses among the vocabulary's first 98,304 tokens while the text needs no others: at most one of
  its last 64 tokens was past them, not counting the last 512 ids (turns and the like).  Else it chooses among
  all.  The output matrix is most of the block's time, and its rows are in the order of how common the tokens
  are.  The guess can be another one for it, never an answer.
- The pass (`encoders/qmd3_lanes.inc`): the launches of a decode step for each token, each token a chain of its
  own, one launch waiting for the one before, as in any graph.  The chains are cut before the ops in which
  a token reads what the one before wrote (`rope_kv`, `conv_l2`, `delta`, `ple_mix`).  A recurrent state is
  copied aside before the next token goes on with it.  Each token is a piece behind the one before.  The last launch of
  each piece releases a semaphore, and the channel waits for all of them before it starts the next pieces.
  The emulator runs one launch at a time, so it can't show a race.  `replay.py` looks for one instead: when a
  launch touches a word that the piece beside it wrote, it fails.  `test_draft.py` runs the pieces in both
  orders (`second`: the second token's first), because a read before the other's write shows only in one of them.
- A pack takes part with `pack_run_keep` and `pack_run_back` (its own history on the host's side),
  `pack_state_plain`, `pack_draft_alloc` and `pack_lane` (`kernels/sm86/draft_args.inc`).
- `TIE_DRAFT_MISS=N` makes every Nth guess another token: a test's switch.
- `TIE_PROF` leaves the lanes' launches out.
- **Blackwell** (`ops_sm120.sh`, `OPS_MTP`) has the same for the layer of a Qwen3.5 file: the same recorder, the same pieces and semaphores.  The pass is laid out
  as on the other cards, and `enc_end_lanes` then writes each launch's v05 descriptor (`qmd_to_v5`), which the channel and the links start.  A run that drafts has
  16,384 slots for graphs that stay recorded, any other one 4,096.  Copies of a running state for kept prompts (`copies.inc`) are a part of the sm86 build alone
  (`OPS_DRAFT`), so a prompt is read from its start there.  In confidential mode there are no drafts, because a graph runs as one chain.
  `make test-gpu-draft-blackwell` is `test_draft.py` on that build's launches, `CASES` as above.

## Weights and activations

Weight types are GGML's numbers (`WT_F32` 0, `F16` 1, `Q8_0` 8, `Q4_K` 12,
`Q5_K` 13, `Q6_K` 14, `BF16` 30). A tensor's device layout is one of:

- `LAY_PACK`: converted at upload to the pack's layout for its type
  (`pack_layouts`: block elements, GGUF and device bytes, row alignment,
  converter). sm86's dense rows read Q4_K with a header plane and Q6_K
  repacked, as upstream's dense engine does.
- `LAY_GGUF`: the file's bytes, the data region uploaded whole, in place.
- a derived layout the pack makes on the GPU after the upload
  (`pack_derive`; `LAY_Q8PLANAR`: Qwen3.5's Q8_0 alpha/beta as int8 planes
  plus scales, upstream's `prepare_imma_weights`), run once as `OP_QUANT`
  graphs on the weights.

The program says which (`weights pack|gguf`).

Activations are f32 rows unless a producer writes another form for the
consumer that asked for it (`FMT_Q8_1`, `FMT_F16P`, `FMT_Q8`, `FMT_Q8S`,
`FMT_Q8XS`). Format settling: the producers a pack may write in several
forms (`pack_hold_ops`: norm, attention, swiglu, ffn_glu) are held until
their consumer's row is chosen; the consumer's `PE_IN_FMT` then picks the
producer's row that writes that form, or a chain of `OP_QUANT` conversion
rows from a form it has (`FMT_Q8` -> `FMT_Q8S` is the dense IMMA GEMMs' block
sums). One scratch per form; writing a form disowns the activation that held
it. A held producer is emitted before any call that writes what it reads.

### How near fast mode is to the unrounded model

Fast mode is about as near to the unrounded model as exact mode.  Measured on an L4 on December 30, 2026: 600 written tokens of three texts for each
model, each after the same tokens in both modes, 400 of them read at once and 200 one at a time.  The distance is the KL divergence from the same
model with its matrices as they are in the file and no 8-bit rounding of the activations:

| Q4_K_M file | mode | mean | median | first choice as the unrounded model's | a written token |
|---|---|---|---|---|---|
| Qwen3-8B (Qwen's) | fast | 9.6e-4 | 4.9e-4 | 591 of 600 | 19.0 ms |
| | exact | 8.8e-4 | 4.4e-4 | 593 of 600 | 22.5 ms |
| Gemma 4 12B (Unsloth's) | fast | 6.3e-2 | 1.1e-2 | 556 of 600 | 29.7 ms |
| | exact | 5.2e-2 | 8.4e-3 | 553 of 600 | 35.6 ms |

Token by token fast mode's distance is 1.08 times exact mode's with Qwen3-8B and 1.04 times with Gemma (geometric means, each ± 0.05).  The times are
of short runs, 256 tokens after 18, three of each.

An RTX PRO 4500, in the night to December 31: 200 written tokens in each of three texts, the times taken in the same way.

| 4-bit file | mode | mean | median | first choice as the unrounded model's | a written token |
|---|---|---|---|---|---|
| Qwen3-8B Q4_K_M | fast | 8.9e-4 | 5.2e-4 | 590 of 600 | 7.19 ms |
| | exact | 8.8e-4 | 4.4e-4 | 593 of 600 | 9.06 ms |
| Qwen3.6-35B-A3B UD-Q4_K_M | fast | 3.1e-2 | 3.3e-3 | 577 of 600 | 5.48 ms |
| | exact | 3.0e-2 | 3.0e-3 | 583 of 600 | 6.50 ms |

## Graph programs

A family's source is NASM (`gpu/bm/runtime/ops/families/qwen3.asm`, `qwen35.asm`):
after `%include "opg.inc"`, one statement a line from `family NAME ID` to
`endfamily`, comments after `;`. The macros of `gpu/bm/runtime/ops/opg.inc` (the
syntax in its header) read each statement and, at `endfamily`, write the
program's bytes into the section being assembled, with nothing but NASM:
`programs.asm` includes each family after its label
(`scripts/gpu/ops.sh`), and `nasm -f bin -I gpu/bm/runtime/ops/ -o qwen3.opb
gpu/bm/runtime/ops/families/qwen3.asm` makes the file alone (tie-metal's
build). A
source declares:

- `family NAME ID`, `arch` (GGUF `general.architecture` values; a name
  that is not one word in quotes), `tokenizer dense|qwen35`, `weights
  pack|gguf`, `flags` (llm_info), `shortname "Name"`, `scratch E` (largest
  K of a matmul input).
- scalars: `u32` / `f32 NAME = E` over `meta(@key)`, `meta_or(@key, E)`,
  `metamax(@key)` / `metasum(@key)` (a per-layer key's largest value, its sum),
  `rows(t)`, `cols(t)`, `has(t)`, arithmetic, `min`/`max`/`sqrt`, `c ? a : b`.
- `context cap=E per_pos=E reserve=E`: positions, from free VRAM.
- `tensor` / `ltensor NAME "gguf name"` (`%d`: the layer) `[optional]
  [types T...] shape k=E [m=E]`: the GGUF types the program and its pack serve. A file with
  another type, a missing tensor or an unknown architecture is not served
  (`ops_probe`), and the host may run another engine for it. Types after the
  word `test` have only rows that no card has run: without `TIE_FAST=t` or
  `TIE_EXACT=t` they count as another type. `shape` is the
  length of a row and the number of rows (1 without `m`), worked out from the file's
  keys. Every tensor has to have one: NASM stops without it. The kernels size their work by the keys, so
  a file whose tensor has another shape is refused, by every engine.
- `check E`: what else the keys must satisfy, before a tensor is placed: heads that divide,
  sizes the kernels and the runtime's tables have room for, tables that end inside their tensor. A
  file is somebody else's: anything a kernel or a loop takes from a key needs its limit here.
  `count(@key)` is the number of entries of an array, `ends(@a, @b)` the largest
  `a[i] + b[i]` of two arrays (2^63, past any limit, where a `b[i]` is 0 or the lengths differ).
- `act NAME E [rows]` (f32 scratch; `rows`: per token of a chunk), `view`,
  `state NAME E [when E] [zero]` (per layer: KV caches, DeltaNet's conv and
  recurrent state; `zero`: cleared at reset), `rope NAME static|angles|logscale`
  (logscale: a value a position, 1 up to position `dims`, then `1 + theta ln((pos + 1) / dims)`).
- `visits count=E layer=E`: `for` runs over so many visits, `V`, and the second expression
  gives the layer of each, so a layer can run more than once ([Inkling 2](#inkling-2-on-sm86)).
  `L`, the weights and the expressions go by the layer.  A state has a part for every visit.
- `graph forward` (the B rows of a chunk, or a decode step) and `graph head`
  (last row -> logits -> token): op calls (`norm in=x out=xn weight=w[L]
  eps=eps ...`; a value runs to the next `key=`), `for L in E`, `if E ...
  else ... end`. `B` is the graph's rows, `CHUNK` 1 in a prompt chunk's
  graphs (its forward and the head after it) and 0 in a decode step's,
  `EXACT` 1 in exact mode, `DRAFT` 1 while a runtime that drafts records
  the draft block ([below](#drafting-on-sm86)) and 0 everywhere else.  A
  call's `rows=E` makes it one over E rows, whatever the graph's.

Write `%` with a space after it: NASM reads `%name` as its own.

`.opb` (little-endian): the magic `TIEOPG1\0`, then 35 u32 (version, family
id, tokenizer, layout, then count / offset pairs of the string table,
expressions, scalars, tensor declarations, tensor references, activations,
states, RoPE tables, architectures, forward and head code with their lengths,
context cap / per-position / reserve expressions, flags, short name, scratch
expression, tensor type masks), sections 8-aligned. Expressions are RPN byte
code (listed in `opg.inc`; `E_*` in `prog.asm`). Graph code is records: op
(1, op id, n fields, then per field: OPA offset u16, kind u8, value u32 —
an expression, activation, state, RoPE table or tensor reference), for (2,
count expression, body length, body), if (3, condition, then and else
lengths, bodies).

Reviewing a program: `gpu/bm/runtime/ops/tests/opdump.py PROGRAM.opb` prints one
(header, strings, scalars `s<i>`, tensors `t<i>`, activations `a<i>`,
states, RoPE tables, both graphs with each expression written out; the
bytes keep no names) and checks every count, offset, reference and length
on the way, so the dumps of a program before and after a change diff line
by line. A mistake in a source stops nasm with an `opg:` message and the
statement. `make test-gpu-programs` (in the GPU workflow;
`gpu/bm/runtime/ops/tests/test_programs.sh`) assembles every family and
`tests/sample.asm` beside it (each statement and expression form),
reads them back whole, compares the sample's dump with `sample.dump`, and
gives the macros sources with errors, which they must refuse. Before the
Python compiler they replaced (`opc.py`) was removed, the macros gave its
bytes for both families, the sample and 900 random programs, with NASM
3.02 and 2.16.01.

## The runtime

`ops_entry(bm_env)` (`ops_probe(bm_env)` asks first, without the GPU):

1. index the GGUF; pick the program whose `arch` names the file's;
   tokenizer; scalars.
2. plan the tensors (types checked, layouts placed: the pack's in
   declaration order, layer-major; GGUF's in place), size the context (a
   host's, `bm_env` `QE_MAX_SEQ`, as asked, bounded by the program's cap:
   `tieops` `TIE_MAX_SEQ=N` gives N positions, not rounded; else the most
   that fit, in steps of 512 ([the context](#the-context-by-itself))),
   upload, derive layouts.
3. allocate activations, states, RoPE tables, the forms the family's rows
   read (`pack_forms`; the dense rows keep the one-row Q8_1 form in the
   prompt rows' storage, `PF_SHARE_Q81`, as the dense engine does), the
   state block. An activation with `rows` has two buffers: MAX_CHUNK = 512
   rows for a prompt chunk's forward, and one row for a decode step's
   forward and for every head (`acts_mode`: the runtime settles held calls,
   `ops_settle`, before it switches). A head's `last_row` reads its
   forward's rows (the chunk buffer after a prompt chunk), as does a head's
   norm of the last row (`NRF_LAST`, Qwen3.5's head).
4. record the decode graph (forward(1) + head) for the current pack regime
   (`pack_regime`: Qwen3.5's attention kernels change at position 1024); a
   regime change records it again.
5. fill `llm_ops`.

`prefill(ids, n)`: chunks of at most 512 rows (2,048 for Qwen4 on sm86, for Gemma 4 on the GPUs that have run it, and for Qwen3.5's mixtures and gpt-oss's fast mode if they fit). A chunk is recorded at each
run (its kernels and grids depend on B and the start position) into the
encoder's dynamic graph: forward(B), plus head for the last chunk. The
state block is written first, so the encoder may submit the chunk's first
launches as a segment of their own while the host records the rest
(`enc_maybe_split`, 24 launches; the rest waits for it): the host's
recording, about 0.6 us a launch, hides behind the GPU. In fast mode a
one-token call is a decode step; a one-token tail after other chunks, and in
exact mode any one-token prompt (a call of one token too: the CPU engines
read every prompt token with their prompt rows), is a decode step or a B = 1
chunk graph as the pack says (`pack_tail_batch`: the dense engine runs its
chunk graph). `step(token)` runs the regime's decode
graph. When a graph can't be recorded (no kernel for a call) or doesn't end,
`ops_failed` is set until the next `reset`: the engine reads it after every
call (`graph_failed`) and ends the request with error 16, status 500 and
`engine_error` at the API, without a token, a score or a receipt from it
(`make test-gpu-fail`). The host writes only the state block (token, position, B and what
the family's kernels read: `pack_state`) and, for RoPE `angles` tables, the
rows of the chunk's positions (an x87 copy of upstream qwen35's, 1024
positions cached).

Interpreting a call: fields are evaluated (weights resolve to device VA,
type, stride, layout, M and K; activations to handles), `OPA_ROWS` = B, and
`ops_record` selects the row: first in table order whose op, weight type,
layout, mode, B class, family, condition and predicate match. Adjacent
stacked matmuls of one type merge into one call (q|k, gate|up) when their
rows are adjacent in device memory.

### Which card this is

What a card has run right, and which kernels it gains by, stands in tables by the card's name.  `runtime/ops/cards.inc` is the one list that gives a card its name: by the chip,
as the driver says it (architecture and implementation, as in [`gpu/chips.tsv`](../gpu/chips.tsv)), its SMs and its memory, all three.  `card_name` (`prog.asm`) looks once, at the start, and
everything that asks for the card reads `g_card`; what a launch divides among the SMs goes by their number, as before (`OC_SMS`).  The DGX Spark's engine has the same list (`gpu/arm64/gen.py`).

The number of SMs alone is no name: a GeForce RTX 4080 SUPER has 80 like an A10G and is another chip, an RTX 3080 Ti is the A10G's chip with 80 SMs and half the memory, and an RTX 5070 has 48 like a DGX Spark.  A
card that isn't in the list has no name.  It starts every model that a card of its generation with as many SMs starts, takes the settings that all of the generation take, and the log says so at the start; `TIE_SLOTS=auto` is one
request at a time.  So the tables that say what may start at all (`x_ran`, `x_new*_ran`, `gm_ran`, `gm_sms`, `x_steer_ran`, `q36_ran`, `q35_ran`, `q4_sms`) go by the SMs, and those that say what a card gains by go by its name.

The memory is the driver's own number, the total that `nvidia-smi` shows: 23,028 MiB on an A10G, 23,034 on an L4, 46,068 on an L40S.  It counts only where another card is the same chip with as many SMs, and then as a line between the two (20,000 MiB between an A10G and an RTX 3080 Ti's 12 GB), not as a number that has to match.

| Where | Who says the chip |
|---|---|
| the container, `tieops` | NVIDIA's driver (`linux/arch.asm`) |
| images without an operating system | an A10G's, L4's or L40S's own register (`nvidia/gsp.inc`); a Blackwell card's PCI id (`gb20x/family.asm`) |
| a card in confidential mode behind the Go server | nobody: it has no name (`cc/family.asm`).  None of the cards in the list has run anything there that a table names |

`make test-gpu-card-key` has the seven cards and the strangers, without a GPU: an L4, an A10G and an L40S with what the driver answered there, the others with what `cards.inc` asks.  `TIE_CARD=1` makes `tieops` say the name's number.

### Several requests in one pass (`tieops slots`)

`runtime/ops/slots.inc` records a pass of the model over one row from each of up to 16 requests, and with them a piece of one new prompt.  Two
programs use it, for the architectures in `s_sl_archs`: `tieops MODEL slots START P FILE [START P FILE ..]`, and the container's worker when it's started with `--slots N` (`gpu/bm/many.inc`, below).
The container leaves it to the engine (`TIE_SLOTS=auto`, `--slots auto`): four with a model on a card that have run so, by `sl_ran` (Qwen3-4B and 8B, gpt-oss-20b, Gemma 4 12B and 26B-A4B on an A10G, an L4 and an L40S; Qwen3-4B, gpt-oss-20b and Gemma 4 26B-A4B on an RTX PRO 4500; Llama 3.1 8B on an A10G) and `sl_ran_state` (Qwen3.5-4B and 9B and Qwen3.6-35B-A3B on the same three, Qwen3.8-27B on an L40S, all four on an RTX PRO 4500), else one, and the engine's log says which and why.  A number in `TIE_SLOTS` wins.  With another model
or another Blackwell card several run there when a number asks for them, with Qwen3, gpt-oss, Gemma 4 and, in fast mode, Llama; by itself it's one.  The engine for Volta cards has no such passes and takes one, whatever `TIE_SLOTS` says.

- The pass is recorded like a prompt's chunk of so many rows.  Ops that only see rows are one launch for all of them.
- An op with a state field (`K_STATE`: RoPE with its caches, attention) is recorded once a request: on its rows, on its part of the caches (`g_st_bytes` apart), and with a
  state block of its own, `SL_BLOCK` bytes each from 0x400 on (`OPA_STATE`).  A request that writes takes the kernels for one token; RoPE and attention follow each other, so
  fast mode's fused kernel takes them.  A piece takes a chunk's.
- The writers' own calls run side by side (`encoders/qmd3_side.inc`): a lane a request, each lane's launches a chain with a semaphore, and the channel goes on when all have
  released theirs.  What such a kernel keeps in scratch memory until it is done is a part of its own for each lane.  Where an attention can need more than that (`sl_part_holds`, by the kernels' sums), the requests take turns at it, each with the whole scratch.  A part is the scratch
  divided by the requests that there can be (`sl_n`), so with four of them it lasts for about 15,000 tokens of context with gpt-oss-20b, and for more with Qwen3.  `TIE_LANES=0` leaves them one after the other.
- The head runs once, on a row of each request that has a token to choose (`sl_head`).  Each token is then chosen on its own.
- Matrix products take `exact_gemmf.inc`'s tiles of 64 matrix rows by 16 tokens, or by 8, for Q4_K, Q6_K and Q8_0: with so few tokens the time goes into reading the matrix, and a tile
  reads each weight once.  Fast mode takes them too, with exact mode's norm, SwiGLU and int8 rows (`ops_rows_x`).  So only attention is fast mode's own there, and what a request gets from the
  other ops doesn't depend on who runs beside it.  The A10G, the L4 and the L40S, which have run them, take them by themselves
  (`x_newf_ran`, `exact_moe_args.inc`); another GPU does with `TIE_EXACT=t` or `TIE_FAST=t`.  On an L4 ten requests of Qwen3-4B, gpt-oss-20b, Gemma 4 12B and 26B-A4B,
  their prompts read in pieces, had in exact mode the bytes that each has alone.
- A matrix that no tile takes, for example the head's when the vocabulary isn't a multiple of 64, is read once a token.
- How far apart an activation's rows are goes by the op that wrote them last (`sl_now`), not by the size that the program declares: Gemma 4's q | k | v has another width in each kind of layer.
- A mixture's experts are read by lists from 4 rows on, on an RTX PRO 4500 from 5 on (`TIE_LISTS=N`), an expert's weights once for all the rows that go to it.  With fewer rows each token's own product reads them.
- Qwen3.5, 3.6 and 3.8 have a running state, a request's own, zeroed when a new one comes (`sl_states`), RoPE by angles (`sl_angles`, `sl_rope`) and an activation without rows (`sl_whole`).  Without a test's
  switch they have several requests only as a file and on a card that ran them with random requests and cancels (`sl_ran_state`: the width, the SMs); any other gets one at a time, whatever `TIE_SLOTS` says, and
  the log says so.  Nemotron-H and Granite 4.0-H have one at a time everywhere.
- Their planar Q8_0 matrices are read once for all requests in fast mode (`slots35_rows.inc`, by the tiles of 2, 3, 4 and 8 rows), and so is the head in Q6_K: the file's blocks aren't aligned for the kernel that does it,
  so `sl_head_rows` has the upload write the pack's rows into the head's own place.  They are as long, so it takes no memory.  A head whose rows don't divide so stays as it is and is read once a request, and so
  does exact mode's: it's the Q8_0 rows that the CPU engines make of the file's, which `k_x_gv_q6kg` makes on the way.
- In fast mode a call that no exact row takes, for example a planar Q8_0 matrix, goes to fast mode's own rows, and so does a product whose input a prompt's kernels wrote in their int8 form alone (`FMT_Q8XS`, `ops_by_row`).
- The same family's matrices that stay the file's own blocks (Q4_K, Q5_K and Q6_K in dense files, `LAY_GGUF`) are read once for all requests in fast mode, too: `fast35n.inc`, `fast35n_args.inc`, for two, four or eight tokens.  A warp takes whole rows, two at once, because with
  eight tokens an L4 waited for the cache lines of their codes and scales, not for the weights.  Before, each token's own product read such a matrix, and fast mode was slower than exact mode from two requests on.  Blackwell's build has the same kernels.  There they go ahead of a prompt's [8-bit tiles](#prompts-in-8-bits-on-blackwell) (`r8_p_shape`): a tile takes 128 tokens, and a pass of four with Qwen3.5-9B took 24 ms in the place of 11.  A tile's kernel also writes as many rows as the pass has, and the head's place has room for the rows that choose a token alone.
- Before the engine is ready, `sl_check` (`slots_check.inc`) records a few hundred passes without running them: as many writers as there can be, and a piece of each length beside one of them and beside all but one.  What has
  no kernel isn't used: prompts are read alone, or there are fewer requests, and the log says so.  `make test-gpu-slots-kernels` looks at all of them for real files on the three cards.
- Before the engine is ready, `pc_check` (`prompt_check.inc`; `kernels` in the ARM64 engine) records a prompt's chunks without running them, at the context's start and at its end: every length up to 17, both sides of the
  multiples of 16, and behind 512 tokens of 128.  Prompts are read in chunks no longer than the longest that has its kernels (`g_chunk_run`), and the log says so.  So it does with a written token where the pack changes its
  kernels (`pack_regime`).  A file is refused, with the reason, where a chunk of two tokens or a written token has none.  About a tenth of a second.
- Which rows of a matrix are read goes by what a token is, not by how many there are (`wsel`, `sl_kind`).  In exact mode a prompt's tokens read the Q8_0 rows of a layer that has Q6_K
  matrices, a generated one the file's own rows, also beside others.
  In a pass with both kinds such a matrix is two products (`sl_mat2`).  Its input is made for each when the op before it writes int8 rows alone, as exact mode's SwiGLU does.
- So a request's logits in exact mode are the bytes that it has alone.
- A prompt that comes while others write is read beside them, `TIE_PIECE` tokens a pass (64; 0: alone, before the others go on), one prompt at a time.  In fast mode a piece has at least 33 tokens:
  attention's kernels for fewer don't write float32 rows.  A shorter prompt is read alone there.
- While the same requests write and nobody's prompt is read, the graph stays.  Only state blocks and ids change.  `enc_again` first makes one graph of its two segments.  It's recorded again
  when a request comes or ends, when attention's kernels change (`pack_regime`), or after any other graph recorded per run, which takes its place.
- A request that is alone in a pass takes the ordinary decode graph.
- `sl_ask` says no before anything runs, and the engine starts for one request at a time: for an architecture that isn't in `s_sl_archs`, and for Gemma's E2B and E4B, whose last layers, with attention, are in the head's
  graph.
- In fast mode a request's logits beside others aren't the bytes that it has alone, but they are as near to exact mode's ([below](#fast-mode-beside-others)).
- A request can have more rows in a pass, its token's and guesses behind it ([guess-ahead](USAGE.md#guess-ahead), `slots_guess.inc`): `sl_row` names it again for each.  To everything above such a row is a request of the pass, with a state block, a head and a token of its own, so it takes the kernels of one token.
  Only its position is the next one, and its attention is in the lane of the row before, behind it, whose keys and values it reads.  `sl_back` takes back the rows that were no tokens of the request.
  A running state (Qwen3.5's family) is copied behind each row that a guess follows, in the same lane.  All requests share up to 12 copies.  After a wrong guess the last right row's copy goes back into that request's place, and nobody else's changes.
- **The model's own layer guesses for all who write** (`TIE_DRAFT=1`, `runtime/ops/slots_draft.inc`), one token each.  A pass leaves each request's outputs, one or two, in a buffer of its own.  Before the next pass one graph reads them all, each with its own keys and values, and chooses.
  The guesses are second rows of the pass.  They run with up to 8 requests, where a pass has room for them, and only while they give more tokens for the time: a pass with and one without are timed for each number of writers, and each text says how often its guesses were right (`mt_plan`).
  Where they don't pay the layer rests, reads nothing, and they are weighed again later.  Beside a prompt's piece nobody guesses, and the layer reads without its output matrix.  A request that is alone goes [the way above](#drafting-on-sm86).
- A pass that doesn't fit is refused before anything is written (`sl_fits`): more than 16 rows with a head, more than 512 rows, a request twice but for its guesses, one that isn't there, a position past the context.

`make test-gpu-slots` checks the bytes on the emulator against each request alone and against the contract's own model: several rows of a request in a pass with a wrong one behind them (`TIE_GUESS=2x`), requests that come and end at different passes, prompts that join in the middle and end
inside a piece or on a piece of one token, a graph that is run again.  The lanes run in both orders, and a launch that touches what one beside it wrote is an error.  It also builds the runtime with the
choice of rows made by their number, and has to find that; and it asks for passes that don't fit.
`make fuzz-gpu-slots` does it at random, for every family: requests that come, write and end at any pass, and take each other's places (`TIE_SLOTS`), with what the last one left there or without (`X:FILE`, whose prompt it is).

`gpu/bm/many.inc` keeps a record for each slot: its prompt, how much of it is read, who chooses its tokens, its counts.  `many_step` sends what each request chose, ends those that are done and runs one pass.
A prompt that still has more than 64 tokens while others write is read in turns: the prompt alone, 512 tokens (in fast mode a whole chunk, up to 2,048), then one pass for those who write.  They wait for that long, and
nobody waits behind a prompt that is read 64 tokens at a time.  A shorter rest is a piece beside them.
With `--guess auto` a pass that reads no prompt gets rows for guesses (`gpu/bm/many_guess.inc`), and each row's token is chosen and sent before the next one's.  With several who write, a pass with a row for each is weighed against one with more.  What passes take by their rows is a table by model, card and mode (`runtime/ops/guess_costs.inc`), which also says where guesses are on without `--guess`; `scripts/gpu/guess_costs.py` measures a row on a card, `scripts/bench/by_task.py --tie-only` whether a text gets slower, and `tests/guess/test_same.py` whether the same request gets the same answer, on a busy machine too.
The worker looks for frames between two passes, so a request comes, or is cancelled, within one pass.  A SCORE or a POINT runs alone, when no slot has a request; else it gets ERROR 13, as a GENERATE for a busy slot does.
When a pass fails, each request in it ends with ERROR 16.
Each slot keeps the start of its last prompt for that prompt's owner ([above](#a-prompt-that-begins-like-the-last-one)), also when it was read in turns or in pieces.
Models with a running state go on from copies of it, each request from its own (`copies.inc`).  There are up to four for each where the card has room beside the contexts, and two at least: those that the card has no
room for are in the computer's memory (`CK_HOST`), where the card writes and reads them itself.  So copies take nothing from the contexts.  Without one a chat's next message is read from the start.  The log says how many there are:

```
ops: places of its last prompt that a request can go on from: 4 at most
```

A copy is made while a prompt is read alone, not behind a piece of up to 64 tokens beside others.
`make test-gpu-slots-worker` checks the frames without a GPU, `make test-gpu-slots-again` that no submit starts a launch twice, also when a prompt was read alone between two runs of the same graph.

#### The container as it comes

December 29, 2026, on the three cards, the image that `scripts/gpu/container.sh` builds, with nothing set: 1, 2, 4 and 8 users who ask one question after the other, prompts of 512 tokens, answers of 128, greedy, fast mode, one run each.
Tokens a second for all of them together:

| | L4: 1, 2, 4, 8 users | A10G | L40S |
|---|---|---|---|
| Qwen3-4B Q4_K_M | 83, 126, 218, 219 | 148, 204, 351, 351 | 221, 301, 535, 534 |
| Qwen3-8B Q4_K_M | 4 users: 128 | 90, 126, 218, 218 | 134, 191, 342, 342 |
| gpt-oss-20b MXFP4 | 79, 106, 137, 137 | 144, 181, 230, 221 | 217, 302, 383, 392 |
| Gemma 4 12B Q4_K_M | 30, 45, 78, 78 | 55, 82, 141, 141 | 81, 126, 223, 222 |
| Gemma 4 26B-A4B UD-Q4_K_M | 58, 80, 111, 114 | 101, 137, 181, 183 | 150, 213, 291, 293 |

The L4's lines for Qwen3-4B and gpt-oss-20b are medians of three runs in the image of v0.9.1 with this engine.  In exact mode every answer had the text that it has alone: 62 of 62 with each model on each card, 16 of 16 with Qwen3-8B on the L4.  Memory
decides how many run: in exact mode Gemma 4 12B has three at a time on an L4 and an A10G, and 26B-A4B one, so there its answers came one after the other.

On an RTX PRO 4500 Blackwell (g7.2xlarge), fast mode, `TIE_SLOTS=4` and, for 8 users, `TIE_SLOTS=8`, beside llama.cpp v1.2.0, the faster of its default and `--parallel 8`, December 29 and 30, 2026, means of two rounds, TIE / llama.cpp:

| | 1 user | 2 | 4 | 8 |
|---|---|---|---|---|
| Qwen3-4B Q4_K_M | 212 / 164 | 303 / 239 | 535 / 451 | |
| gpt-oss-20b MXFP4 | 210 / 175 | 284 / 258 | 297 / 341 | 424 / 395 |

**llama.cpp is faster there with four users of gpt-oss-20b.**  In exact mode every answer had the text that it has alone, 30 of 30 with each, and requests at random with cancels ran in both modes.

The same card with Qwen3.5's family, as a user starts it (nothing set but fast mode), in turns with llama.cpp v1.2.0 as it comes, December 31, 2026, TIE / llama.cpp (the 27B one round, the others two):

| | 1 user | 2 | 4 |
|---|---|---|---|
| Qwen3.5-4B Q4_K_M | 183 / 150 | 304 / 216 | 476 / 385 |
| Qwen3.5-9B Q4_K_M | 111 / 101 | 179 / 148 | 284 / 269 |
| Qwen3.6-35B-A3B UD-Q4_K_M | 170 / 134 | 232 / 210 | 311 / 280 |
| Qwen3.8-27B Q4_K_M | 37 / 34 | 58 / 47 | 92 / 91 |

In exact mode every answer had the text that it has alone, 30 of 30 with each of the first three.  The 27B has no exact mode there: it needs more memory than the card has.  Requests at random with cancels ran in every mode that there is.  The 9B's prompt of 512 tokens takes 86 ms
with the 8-bit tiles, 150 without them; its answers' scores were 0.0013 from exact mode's on average and 0.031 at most (KL divergence, 356 tokens of 56 chats).

Qwen3.5's family on the three others, the same prompts and answers, fast mode, in turns with llama.cpp v1.2.0's `llama-server --parallel 8` (Qwen3.6: 4), December 30, 2026, means of two rounds (Qwen3.8: one).  Tokens a second for all together, TIE / llama.cpp:

| | users | L4 | A10G | L40S |
|---|---|---|---|---|
| Qwen3.5-4B Q4_K_M | 1 | 75 / | 133 / | 196 / |
| | 2 | 125 / 118 | 203 / 179 | 304 / 263 |
| | 4 | 203 / | 327 / | 511 / |
| | 8 | 273 / 251 | 428 / 315 | 740 / 477 |
| Qwen3.5-9B Q4_K_M | 1 | 43 / 41 | 80 / 72 | 118 / 106 |
| | 2 | 74 / 72 | 132 / 119 | 179 / 178 |
| | 4 | 120 / 114 | 195 / 172 | 314 / 269 |
| | 8 | 168 / 169 | 274 / 235 | 490 / 370 |
| Qwen3.6-35B-A3B UD-Q4_K_M | 1 | 72 / 66 | 120 / 99 | 174 / 143 |
| | 2 | 103 / 97 | 153 / 144 | 227 / 212 |
| | 4 | 148 / 143 | 221 / 192 | 359 / 306 |
| Qwen3.8-27B Q4_K_M | 1 | | | 40 / 35 |
| | 2 | | | 65 / 60 |
| | 4 | | | 110 / 90 |
| | 8 | | | 168 / 124 |

Qwen3.5-9B's numbers for 1, 2 and 8 users on the L4 and the A10G are from the afternoon, with the norm for rows of 4,096 values; the rest of its rows are the morning's.  With two users on the A10G
each one's answer is written at 73 tokens a second, llama.cpp's at 74; TIE's first word comes earlier (0.19 s against 0.44).

Where nothing stands behind the stroke, llama.cpp wasn't measured.  In exact mode each answer had the text that it has alone.  With `TIE_SLOTS=4` an L4 has room for four requests of Qwen3.6-35B-A3B with 4,608 tokens each in fast mode, and for two in exact mode: its cache has 32-bit numbers.

What each of them has on an L4 with nothing set (`TIE_SLOTS=auto`, `TIE_CTX_LEN=auto`), tokens:

| | mode | requests at a time | each | one alone (`TIE_SLOTS=1`) |
|---|---|---|---|---|
| Qwen3.5-4B Q4_K_M | fast | 4 | 141,824 | 262,144 |
| | exact | 4 | 58,368 | 65,536 |
| Qwen3.5-9B Q4_K_M | fast | 4 | 118,784 | 262,144 |
| | exact | 4 | 33,280 | 65,536 |
| Qwen3.6-35B-A3B UD-Q4_K_M | fast | 4 | 4,608 | 14,336 |

Conversations of several questions in fast mode, `TIE_SLOTS=4`, llama.cpp with four slots, flash attention and `-ub 512`, both with their prompt caches: llama.cpp's time over TIE's, so more than 1 is TIE ahead (December 30, 2026; Qwen3.5-9B with the
engine of that morning; the L4 two rounds, Qwen3.5-9B and the other cards one):

| | | people | L4: first word, whole answers | A10G | L40S |
|---|---|---|---|---|---|
| Qwen3.5-4B Q4_K_M | a chat | 1 | 2.66, 1.17 | 3.99, 1.45 | 5.92, 1.35 |
| | | 4 | 3.64, 1.36 | 6.39, 1.93 | 6.45, 2.01 |
| | about a document | 1 | 1.38, 1.16 | 1.80, 1.37 | 2.33, 1.42 |
| | | 4 | 1.50, 1.21 | 1.83, 1.50 | 2.11, 1.61 |
| Qwen3.5-9B Q4_K_M | a chat | 1 | 1.86, 0.85 | | |
| | | 4 | 2.58, 1.12 | | |
| | about a document | 1 | 1.19, 1.08 | | |
| | | 4 | 1.42, 1.08 | | |
| Qwen3.6-35B-A3B UD-Q4_K_M | a chat | 1 | 1.32, 1.00 | 2.19, 1.34 | 2.70, 1.24 |
| | | 4 | 1.61, 1.20 | 3.06, 1.47 | 3.49, 1.46 |

The one 0.85: Qwen3.5-9B's answers to one person were longer than llama.cpp's; by the token it was 1.08.

Four people with Qwen3.6-35B-A3B on an L4 write 149 tokens a second in all, behind prompts of 512 tokens, and have the first word after 0.4 s.  When the engine took two of them at a time, with 9,216 tokens each, that was 105, and 2.7 s.  Their copies are in the computer's memory:
the card's copy engine writes and reads them, and a next message of about 5,000 tokens has its first word after 250 ms in the place of 1,494.

A prompt that shares nothing with the last one and is no longer than a chunk isn't cut for a copy.  With the cut a single question of 512 tokens waited for 215 ms for its first word there, without it 169.

In exact mode on the L4 the next messages had the tokens of a fresh start, the first after 224 ms in the place of 1,627 (4B, prompts of 4,800 to 5,600 tokens), 351 in the place of 2,643 (9B).

#### Fast mode beside others

On an L4, December 27, 2026: ten questions in the chat format, each with the answer that exact mode writes, all tokens given.  The logits after the prompt and after every token, in fast mode, each request alone and all
ten together, against exact mode's: the mean KL divergence, and how often the first choice is the same.  The longer prompts were read in pieces of 40 tokens beside the other requests.

| | prompt, tokens | places | alone | together |
|---|---|---|---|---|
| Gemma 4 26B-A4B UD-Q4_K_M | 20 to 30 | 1,386 | 0.0056, 99.1% | 0.0041, 99.3% |
| Gemma 4 26B-A4B UD-Q4_K_M | 100 to 140 | 1,089 | 0.0041, 98.1% | 0.0044, 98.3% |
| Gemma 4 12B Q4_K_M, answers of up to 300 tokens | 100 to 140 | 661 | 0.0041, 98.0% | 0.0018, 98.8% |
| gpt-oss-20b MXFP4 | 150 to 190 | 1,110 | 0.0017, 98.4% | 0.0016, 98.4% |
| Qwen3-4B Q4_K_M | about 100 | 1,085 | 0.0035, 98.3% | 0.0012, 99.0% |
| Qwen3-8B Q4_K_M | about 100 | 548 | 0.0028, 98.5% | 0.0007, 98.7% |

In exact mode all of these places had the same bytes together as alone.  Qwen3-4B and gpt-oss-20b had them on an A10G and an L40S too, and in fast mode a mean of 0.0011 to 0.0016 together.  Gemma 4 beside others has run
on the L4 alone, and the 31B not at all.

What requests write together, tokens a second, 128 tokens each behind a prompt of 512, the median of three runs of `tieops slots` (December 27, 2026).
The A10G and the L40S ran with `TIE_FAST=t` and `TIE_EXACT=t`, before they took the tiles by themselves; gpt-oss-20b's exact mode isn't in the table there, since other rows under test slow it down:

| | requests | L4, fast | L4, exact | A10G, fast | A10G, exact | L40S, fast | L40S, exact |
|---|---|---|---|---|---|---|---|
| Qwen3-4B Q4_K_M | 1 | 88 | 74 | | | | |
| | 4 | 263 | 211 | | | | |
| | 8 | 456 | 323 | 770 | 431 | 1,091 | 589 |
| | 16 | 748 | 434 | 1,227 | 537 | 1,765 | 732 |
| gpt-oss-20b MXFP4 | 1 | 87 | 83 | | | | |
| | 4 | 194 | 179 | | | | |
| | 8 | 321 | 280 | 516 | | 877 | |
| | 16 | 518 | 423 | 846 | | 1,447 | |

#### Where a pass's time goes

`scripts/gpu/prof_slots.sh`, Qwen3-8B Q4_K_M in fast mode on an L4, ms a pass, December 29, 2026 (one and two requests: launch by launch; more: by the
clock, 25.9 for three, 26.2 for four, 28.6 for eight):

| | one request | two |
|---|---|---|
| Q4_K products | 13.0 (`k_mv_q4k_c4`) | 15.1 (`k_x_gf8_q4k`) |
| Q6_K products | 5.2 (`k_mv_q6k_w4`) | 7.6 (`k_x_gf8_q6k`) |
| RoPE and attention | 0.6 | 1.2 |
| norms and the products' form | 0.4 | 1.4 (`k_x_norm_q`) |
| all | 19.3 | 25.5 |

So the second request cost 6.1 ms and the third and fourth together less than one: the tiles for a few tokens read a matrix slower than one token's
kernels do, and a tile's 64 rows leave SMs idle: 1,024 rows are 16 tiles for 58 SMs, and 4,096 are 64, two for some.

`exact_gemvn.inc` reads whole rows for two to four tokens at once, spread evenly over the SMs like `k_x_ge_*`, with exact mode's steps and chains for each token,
so the bytes are the same.  Its launches with Qwen3-4B on that L4, us:

| | one token (`k_x_gr_*`) | two | three | four |
|---|---|---|---|---|
| Q6_K, the head of 151,936 rows | 1,295 | 1,309 | 1,310 | 1,318 |
| Q4_K, gate and up, 19,456 rows | 126 | 125 | 153 | 201 |

With Q4_K the sums, not the memory, set the time from three tokens on, and the tiles are faster there; so Q4_K has the kernel for two alone.  All tokens' scales come with one load.
Each lane's block has its scales in a cache line of its own, and a load for each token cost 70 us more a token in the second row of the table.

The container on that machine, tokens a second for all users together, beside the program before it: medians.  Qwen3-4B with two users: four runs of the new one and seven of
the old; with three and four: one and four; gpt-oss-20b: one of each:

| | users | tiles | whole rows |
|---|---|---|---|
| Qwen3-4B Q4_K_M | 1 | 84 | 84 |
| | 2 | 130 | 137 |
| | 3 | 181 | 187 |
| | 4 | 225 | 231 |
| gpt-oss-20b MXFP4 | 1 | 80 | 80 |
| | 2 | 106 | 112 |
| | 3 | 123 | 128 |
| | 4 | 139 | 144 |

Exact mode's answers were the same texts as alone with the program before.

**One request with guesses** ([guess-ahead](USAGE.md#guess-ahead)) has the same passes: its own row, and one for each guess.  On December 30, 2026 the A10G and the L40S ran `exact_gemvn.inc` too, and take it now (`x_newg_ran`).
In exact mode the logits of 100 tokens had the same bytes with 2, 3, 4 and 8 rows as with one, and those of four requests at once the same as with the tiles, on all three cards with Qwen3-4B, Qwen3-8B and gpt-oss-20b.

In fast mode two to four tokens on the pack's Q4_K rows have a product of their own since then, `k_f2_q4k` and `k_f4_q4k` (`fast35n.inc`, which has it for Qwen3.5's own blocks as well; `gemvn_args.inc` `p_pk2`, `p_pk4`).
It reads the matrix as `k_x_g2_q4k` does, but a lane adds up what it has, without exact mode's order.  A launch, us, Qwen3-4B's 126 Q4_K products on average, and Qwen3-8B's:

| | one token (`k_mv_q4k_c4`) | two: `k_x_g2_q4k`, `k_f2_q4k` | four: the tiles, `k_f4_q4k` |
|---|---|---|---|
| L4 | 55.8 | 66.0, 62.5 | 69.4, 65.4 |
| A10G | 32.2 | 36.0, 34.3 | 39.6, 36.5 |
| L40S | 19.9 | 22.6, 22.6 | 28.1, 23.3 |
| A10G, Qwen3-8B | | 63.8, 59.1 | 63.8, 61.4 |
| L40S, Qwen3-8B | | 40.8, 40.2 | 43.3, 40.9 |

Eight tokens took longer so than by the tiles on the L4 and the A10G (on the L40S a pass of eight took 1 to 6% less), and so did Q6_K matrices with two and four tokens on the A10G and the L40S against `k_x_g2_q6k` and `k_x_g4_q6k`, so neither has such a kernel.

A pass of one request with 512 tokens of context, ms, by its rows, and what it took with exact mode's products in the same place:

| | one | two | three | four | eight |
|---|---|---|---|---|---|
| A10G, Qwen3-4B | 6.36 | 7.38, before 7.60 | 8.02, before 8.43 | 8.50, before 8.89 | 11.39, before 11.40 |
| A10G, Qwen3-8B | 10.25 | 12.63, before 13.30 | 13.33, before 13.64 | 13.92, before 14.23 | 16.82, before 16.83 |
| L40S, Qwen3-4B | 4.22 | 4.99, before 4.99 | 5.35, before 5.97 | 5.67, before 6.29 | 7.95, before 7.95 |
| L40S, Qwen3-8B | 7.19 | 8.74, before 8.83 | 9.14, before 9.45 | 9.49, before 9.81 | 11.67, before 11.68 |

What is left of a guess's cost is mostly the attention: each row has one of its own, one after the other, since it reads the key that the row before writes.  Reading such a pass's rows as a prompt's chunk instead took longer
(an L4, two rows: 98 us a layer, not twice 20).  Side by side, on kernels that would have to write all keys first, they'd save at most 1%, 5% and 8% of a pass of 2, 4 and 8 rows on an A10G and 1%, 7% and 14% on an L40S (Qwen3-4B).

### The context by itself

Without `TIE_MAX_SEQ` (the container: `TIE_CTX_LEN=auto`) `size_context` takes the most positions that fit the card's
free memory beside the model, its buffers and the rows that the pack makes, in steps of 512 (`ctx_best`), 2,048 at
least, and says how many (`ops: context N`).  It takes no more than

- the model's own context, and 262,144 (`CTX_OWN`).  A Phi file without long factors stays at 4,096, its original context;
- in exact mode what the kernels for shorter caches read: 40,960 (`CTX_X`), 32,768 for Gemma 4, 48,128 for Muse Glimmer and
  Nemotron 3.5 Lightning, which have none past it, and 49,152 for gpt-oss (`CTX_X_GO`).  Inkling 2, Qwen3.5-4B and Qwen3.8-27B have 65,536, which older kernels
  read.  `TIE_CTX_LEN` can ask for more, up to `pack_ctx_max`, and the engine's line says how many;
- 32,768 for Qwen4, and for Qwen3.5's and 3.6's mixtures in exact mode.

Fast mode's kernels are the same at every length.  A file that can have larger chunks (`g_rows_fit`) gets the largest
that leave seven eighths of the power of two that fits beside the whole reserve with chunks of 512, so that a longer
context makes no chunk of fast mode's smaller.  In exact mode they also have to leave 16,384
positions, or 8,192 with chunks below the largest (`CTX_WANT`, `CTX_LEAST`).  Exact mode's kept experts'
rows take what's free after the context.  `make test-gpu-contexts` records the graphs.

*A number of your own.*  The container's `TIE_CTX_LEN=N` goes to `size_context` as `QE_MAX_SEQ` with bit 62 (`QE_SEQ_FIT`; `tieops`: `TIE_CTX_LEN=N`).
The engine makes a context for N tokens, in whole steps of 512, if it fits, and no longer one: what a short context leaves goes to larger
chunks and to exact mode's kept rows.  A long one gives up nothing for large chunks.  Where it doesn't fit beside them, they get
shorter, down to 512 tokens, for Qwen4, Gemma 4 and Nemotron too.  If it still doesn't fit, the engine takes the longest that does and says
so: `ops: context 23040, the most that fits into the GPU's free memory (60000 asked for)`.  It goes by the estimate that its own choice goes by, which
is more than what it allocates, so a number that just fits can be refused.  `tieops`' `TIE_MAX_SEQ` doesn't ask whether it fits.

The no-OS image takes `ctx_len=N` from its `LLM.CFG` in the same way (`gpu/bm/engine.asm`, `ctx_cfg`).  Without the line, which is how every image is built, the engine chooses by itself.  When there are fewer tokens than
asked for, the console says why: they are the model file's own (`gpu engine: ctx_len=300000: the context is 262144, the model file's own`), or the most that fit.  `/v1/models` and a receipt's `settings.context` have the
context that there is.  `sh scripts/gpu/test_receipt.sh ctx` holds the image to the container under QEMU, without a GPU.

With several requests at a time (`sl_n`) it's the most positions that each of them can have: `ctx_bytes` counts everybody's caches and
recurrent states, and the copies of what has no rows (`sl_states`).  Each has 4,096 at least, whether somebody set the number (`TIE_SLOTS=4`) or the engine chose it.
With `TIE_CTX_LEN=N` and no number there are as many requests as fit with N tokens each, down to one.
Where somebody set it, prompt chunks are shorter, too, down to 512 tokens, before there are fewer requests: they take memory themselves, and so does the room for one in each request's
sliding-window caches (Gemma 4).  `TIE_SLOTS=8` with Gemma 4 26B-A4B on an L4 gives eight, with chunks of 1,024 tokens and 11,776 tokens of context each.  Where even that doesn't fit there are fewer slots; the model's own context or `TIE_CTX_LEN` may be shorter
(`sl_floor`, `sl_fewer`).  The engine says at the start what came of it, and what one request alone would get (`sl_tell`, `sl_alone`):

```
ops: 4 requests at a time, as TIE_SLOTS asks, 4096 tokens each; TIE_SLOTS=1 gives 17920 to one
ops: 4 requests at a time, 4096 tokens each: not 16, there's no room for them with 4096; TIE_SLOTS=1 gives 16896 to one
```

`make test-gpu-slots-memory` checks that what is chosen fits, also a context that was asked for, and `make test-gpu-slots-again` these lines on a small card.

#### Contexts that ran

On AWS's g6.xlarge (L4), g5.xlarge (A10G) and g6e.xlarge (L40S), December 27, 2026, driver 595, one request at a time and nothing else on the card: the context that the engine takes
by itself.  The bold ones were filled: a text with ten numbers all along it, the last one near its end, then the question for all ten.

| | L4, fast | exact | A10G, fast | exact | L40S, fast | exact |
|---|---|---|---|---|---|---|
| Qwen3.5-4B Q4_K_M | **262,144** | **65,536** | **262,144** | **65,536** | **262,144** | **65,536** |
| Llama 3.1 8B Q4_K_M | **123,392** | **40,960** | **126,464** | **40,960** | **131,072** | **40,960** |
| gpt-oss-20b MXFP4 | **131,072** | 49,152 |  |  |  |  |
| Qwen4-35B-A3B UD-IQ4_XS | 27,648 | 14,336 | 28,672 | 14,848 | **32,768** | **32,768** |
| Qwen3-4B Q4_K_M | 40,960 | 40,960 | 40,960 | 40,960 | 40,960 | 40,960 |
| Qwen3.8-27B Q4_K_M | 86,016 | refused | 86,528 | refused | 262,144 | 65,024 |
| Qwen3.5-35B-A3B Q4_K_M | 19,968 | 12,800 | 20,992 | 13,312 | 262,144 | 32,768 |
| Gemma 4 26B-A4B UD-Q4_K_M |  |  | 175,616 | 19,968 | 262,144 | 32,768 |
| Muse Glimmer 1.5 30B Q4_K | 210,432 | 48,128 | 212,480 | 48,128 | 262,144 | 48,128 |
| Nemotron 3.5 Lightning Q4_0 | 262,144 | 48,128 |  |  | 262,144 | 48,128 |

The others started with the file's header and zeros for its weights.  That shows the size and that it's allocated, not the answers.

- *The RTX PRO 4500* takes 32,768 tokens with Qwen4 in both modes ([more](#qwen4-on-blackwell)).
- *The answers.*  Qwen4 had all ten numbers right in both modes.  Qwen3.5-4B had all ten in fast mode on each card.  In exact mode it had nine, and the same wrong digits in the tenth on all three cards.
  Llama 3.1 8B had all ten in exact mode.  In fast mode, at two to three times the length, it had eight or nine, the one near the end among them, and it repeated some cities.
  gpt-oss-20b: [below](#gpt-oss-20b-in-long-contexts).
- *Asked for.*  Llama 3.1 8B in exact mode on the L4, with `TIE_CTX_LEN=100000`: the engine made 56,832, the most that fit, and all ten numbers were right.
- *Other chunk sizes.*  Exact mode's logits after 20,000 tokens were the same bytes in the engine's own chunks and in chunks of 512 and 300 on the L4, with Qwen3.5-4B and gpt-oss-20b: the CPU engine's.
- *Memory.*  In use with a full context, fast / exact: Qwen3.5-4B 11,656 / 10,661 MiB on the L4, Llama 3.1 8B 21,479 / 17,296 on the L4 and 22,095 / 17,380 on the L40S.  An empty context takes as much: all of it is allocated at the start.
- *A longer context costs no speed by itself.*  Fast mode read 512 and 4,000 tokens, and wrote, as quickly in the engine's own context as in one of 32,768.  What costs is a long prompt.  Reading it whole, tokens/s:

| | tokens | mode | L4 | A10G | L40S |
|---|---|---|---|---|---|
| Qwen3.5-4B | 261,994 | fast | 1,492 | 1,602 | 4,458 |
| | 65,386 | exact | 732 | 1,047 | 2,651 |
| Llama 3.1 8B | 123,242 / 126,314 / 130,922 | fast | 1,036 | 1,013 | 2,851 |
| | 40,810 | exact | 332 | 500 | 1,169 |

## Kernel packs

A pack row (`ops.inc` `PE_*`, 96 bytes): op, weight type, input form, output
forms, mode (fast / exact), condition on M/K, kernel (an address in a code
image the encoder uploads), registers, shared memory, block, launch slots,
argument writer, per-chunk shape function, predicate, fused op, layout, B
class (one / many), family (0: any; else the family whose reference engine's
numerics the row reproduces), carveout and prefetch. Its argument writer
fills the launch's constant bank and grid from the call (VAs resolved) and
the run context (`OC_*`: state block, scratch forms, SM count, chunk). A row
may emit more launches than one (`q_new`: a GEMM and its stream-K fixup,
the FFN's GEMM and SwiGLU).

sm86 today:

- dense family (Qwen3): upstream's dense image (its decode GEMVs, fused
  decode attention, prompt GEMMs as int8 IMMA on the repacked Q4_K / Q6_K
  rows with block sums and stream-K, the dense engine's
  `pack_prefill_gemm_tab`), the FP16 HMMA GEMMs as the fallback for shapes
  the IMMA tiles do not take: `ops_pack.asm`'s rows, upstream's (#509).
- Qwen3.5: upstream qwen35's kernels (`kernels/sm86/qwen35_rows.inc`,
  `qwen35_args.inc`): its decode GEMVs (Q4_K/Q5_K grouped, Q6_K, Q8_0
  planar), the GGUF-block IMMA GEMMs with stream-K, the gate|up GEMM + SwiGLU
  quantizer, conv, delta (prefill gates + chunked rule, decode), gated norm,
  RoPE, flash / prefill / striped / vector attention, argmax.

sm70 (Volta GV100, Tesla V100; `gpu/bm/kernels/sm70/ops_pack.asm`, built by
`scripts/gpu/ops_sm70.sh` into `build/gpu/ops_sm70/tieops`): the Volta dense
image's kernels (`00-engine/kernels/sm70/dense`) as that engine chooses
them: the dp4a decode GEMVs `k_matvec_q4_k_q8_1` / `k_matvec_q6_k_q8_1` (the
four-warp form up to 2048 rows), the fused decode attention, the FP16
HMMA.884 prompt GEMMs on packed FP16 activations (Volta has no int8 IMMA),
the HMMA FlashAttention-2 prompt attention when the GQA pair is 2. A Q4_K
chunk of more than 64 tokens takes the pack's own 64 x 128 tile
(`kernels/sm70/gemm_q4k.inc`, k_g70_gemm_q4k: four warps of 32 rows x 64
tokens, two 12 KB stages, three CTAs an SM) when its waves cost less than
the 64 x 64 kernel's (`s_gemm_q4k`: a CTA of it taken as 6/5 of one of
those): the same HMMA.884 steps in the same order on the same FP16
operands, so the 64 x 64 kernel's bytes (`kernels/sm70/tests/
test_gemm.py` on the emulator). At 512 tokens Qwen3-4B / 8B's q|k|v and
gate|up take it, their o-proj and down projection the 64 x 64 kernel (on a
V100 the 64 x 128 tile there too cost Qwen3-8B 3%). Its Q4_K rows are the
Volta engine's (nibbles, then the groups: 160 bytes a block).
The encoder is `qmd3.asm` assembled with `-DQMD_V02` (QMD v02_02: the
dependent QMD in DW15 / DW4, RELEASE0 in DW23-25 with a 32-bit payload, the
C3C0 / C36F methods), and the host is `tieops` on upstream's Volta `nvrm.o`
(NVIDIA's 580 driver): Volta has no GSP-RM, so no bare-metal image. The
null command form runs every host path on a synthetic file. Exact mode's
rows (`kernels/sm70/exact_rows.inc`, EROW: `TIE_EXACT=1`) are the sm86
exact kernels assembled with the Volta macros, IMMA's k-step as a
shared-memory IDP4A one (`kernels/sm70/exact_ext.inc` XG_MMAS), and a
full-range I2F where XDIV / XSQRT need one (Volta's `S_I2F_S32` is exact to
2^22 only). What a V100 needs beyond the emulator's model, all in
`exact_ext.inc`: two registers past a kernel's highest in the QMD's count
(XG_MMAS's temps end at R243 of 248; R247 was Xid 13, Out Of Range
Register), HADD2.F32 (`S_F16_TO_F32_H0` / `H1`) with a stall of 10 (the
sm86 kernels' 6 read the old value), the F2F of `S_F32_TO_F16_PACK` two or
more cycles before the wait on its scoreboard (`scripts/gpu/xemu/sbscan.py`
lists such waits), and k_x_mv_q4k's fold SHFL six cycles after the FADD it
reads (`XG8_FOLD_STALL`; `scripts/gpu/xemu/mioscan.py` lists any SHFL or
memory op reading a fixed-latency result sooner). `k_x_mv_q6k`'s block totals
hold the block's scale and pass 2^22, so they take the full-range I2F too
(`XG8_I2F`). `make test-gpu-sm70` builds the pack, runs both scans on its own
kernels (`scripts/gpu/check_sm70.sh`) and compares its exact kernels with the
contract's reference (`kernels/sm70/tests/test_exact.py`), so these are caught
before a V100. On a V100 the prompt logits are the x86 CPU engine's `--exact`
bytes for synth-g4-mix (1, 3, 5:4 and 9 tokens) and Qwen3-4B Q4_K_M (1 to 110
tokens). So are, to the bit, the gaps between the 20 likeliest tokens at each
of the first 40 generated tokens, and the greedy tokens of four answers of
Qwen3-4B (160 and three of 400) and two of Qwen3-8B (300).
Greedy tokens alone are a weak check: before `XG8_I2F` every generated step's
logits were wrong, and three of those six answers were the CPU's all the same. `TIE_DUMP_STEPS` is not usable on sm70 past
position 64: from there the dump changes the run (without it the run is right).

All that was tie-exact/0.1. What 0.2 ran on a V100: "tie-exact/0.2 on the cards".

The pack's attention kernels read heads of 128 values and no q, k, v biases:
`p_rope_plain` refuses a model with others, so Qwen2 files and 64-wide heads
find no row and do not start. The same objects also link as a blob (`build/gpu/ops_sm70/tops.blob`),
the third one in the GPU container's `tie-gpu` (`scripts/gpu/bm.sh
nvidia-linux`, `BLOB70_*`). `gpu/bm/linux/family.asm` tells the cards apart
by the driver's answer: `gpu_init` of the sm86 `nvrm.o` stops at step 13 on a
GPU without a Turing usermode class, before it has mapped anything, and the
Volta `nvrm.o` (symbols `v70_*`) is tried on it. `make test-gpu-volta` checks
that path without a card (`gpu/vfio/volta_test.py`): the program linked against
the tracing NVRM (`trace/link.sh gpu70`), its launches against `tieops`', the
refusals, and the logits on the emulator.

The state block (and the ids) sits in the card's memory
([above](#the-state-block-in-the-cards-memory)), as upstream's Volta engine mirrors its state there. A decode
step is the Volta engine's launches (the attention writes the o-proj's Q8_1,
gate|up and SwiGLU in one GEMV). On a V100 (Dec 19), Qwen's Qwen3-4B /
Qwen3-8B Q4_K_M, pp512 / tg128 tok/s: TIE 5,729 / 227 and 3,105 / 128
(with the 64 x 64 GEMM alone, the same box: 5,594 / 227 and 2,997 / 128);
upstream's Volta engine 4,692 / 193 and 2,633 / 117; llama.cpp b13269 CUDA
5,075 / 185 and 3,060 / 123.

A new ISA is a new pack file with its own table and layouts, or, where upstream
re-encodes the same kernels (sm120), a build of the sm86 pack; rows of a pack
can be added or reordered without touching a program.

### Reads that come too early

An instruction of fixed latency sets no scoreboard, and the GPU doesn't wait for its result: whoever reads the register or the predicate has to be issued
late enough.  A predicate takes longest, 13 cycles to a branch.  Upstream's `k_moe_scatter_add`, the sum over a token's experts, branched on one 8 cycles after the
comparison.  A wait for a load stood between the two and mostly took longer.  When the row was in the cache already it didn't, and the loop ran by the
comparison of the round before, once more than there are experts: it added a row of another token, or read behind the buffer (Xid 31).

`scripts/gpu/early_reads.py` walks every path from every such instruction, in every pack as it is linked.  The builds run it on upstream's objects, and it adds the
missing cycles to the control word in front of the early reader: 14 places in the sm86 objects, 42 in Volta's, none in Blackwell's.  Ours are mended in the source.
`make test-gpu-early-reads` holds the linked objects to it, takes a stall out of a kernel of ours to see that it is missed, and stops at an instruction that it can't read.
It counts as waiting only what waits for something that began after the instruction and takes longer.

On an L40S (AWS g6e.xlarge, December 31, 2026), Qwen3.6-35B-A3B UD-Q4_K_M in fast mode, [four tokens side by side](QWEN4.md#drafting): without the mending 3 of 4 runs ended
with that fault and the fourth wrote another text.  With it 16 runs of 4,000 tokens each had no fault, and each text was the same in all its runs, and the same as without drafts.
The speed is the same: 187.7 and 187.6 tokens a second.

### An image for one model

A no-OS image is built for one model file, and has what that file can reach and nothing else: `scripts/gpu/image.sh`, and so `tie build --row ROW --form gpu`, gives the file to `scripts/gpu/bm.sh` as `MODEL`.  There is nothing to choose.  A boot file built without `MODEL`, as a release's parts are, takes any model, and leaves out only what no model reaches.

The same goes for the NVIDIA container of a row (`tie build --row ROW --form container --gpu nvidia-linux`): `scripts/gpu/vfio.sh` with `MODEL`.  Its program still has the kernels for every card that it runs on, each with this model's rows alone.  The rows that no card has run stay in it, for `TIE_FAST=t` and `TIE_EXACT=t`.  An image that downloads its model is built without the file.  Then `MODEL=row:NAME` takes the header of the row's pinned file from `tests/real-headers.json.xz`, which `scripts/record_real_headers.py` records.  If the record has another file than the row pins, the build stops and says so.

`scripts/gpu/cut.py` works it out from the file:

- **The graph program** is the one that serves the file's `general.architecture`.
- **The kernel pack's rows.**  The runtime compares a call's operation, weight type, numerics family and mode with a row's before anything else.  A row whose operation the program doesn't have, whose type none of the matrices has or is made into, that is for the other family, or that no card has run, is never chosen.  Neither is one whose predicate says no to every call of the model: a kernel for heads of 256 in a model with heads of 128.  Those predicates are in `ASKS`, each with what it asks.  A width that isn't known before the engine runs keeps the row.
- **Everything else is the linker's work.**  Every function, kernel and row is in a section of its own (`scripts/nasm_split.py`, `OPS_PARTS=1` of `ops.sh`), and what nothing refers to is dropped.  A few functions of the runtime are behind a test that only other models pass; they are listed in `DORMANT`, and a call to one stops the machine with a line.
- **One front end** (tokenizer and chat templates) of the two, and no second model engine: upstream's Qwen3.5 engine stays only where the op runtime doesn't serve the file.

What makes sure of it, at every build:

- A kernel that a row or a function names and that isn't there is an undefined symbol, and the link stops.
- `cut.py starts` lets the runtime with the cut and the whole one take the model's header and record their graphs, in both modes, and compares what they say.
- `cut.py check` searches the finished boot file.  What stayed has to be in it byte for byte, and no piece of a kernel, graph program or function that went may be.

`scripts/gpu/test_cut.py` compares the launches of both runtimes on the tracing driver, kernel by kernel and argument by argument, for a small file of every family, and checks that a missing row and a file with too much are found.  `scripts/gpu/test_cut_image.sh` compares the image's answers and receipts with the container's under QEMU.  `scripts/gpu/test_cut_container.sh` compares the container's program for one model with the one for every model on the tracing driver: frames, refusals and launches.  A V100's runtime is in it only for a model that a V100 starts.

`make test-gpu-rows` (`tests/exact/gpu/test_rows.py`; `PACK=sm86`, `sm120`, `sm70`, `gfx11`, `gfx10` or `gfx12`, `CARD=l4` for Ada's rows) calls each row of a kernel pack's table by itself, with the least and the greatest sizes that the row's condition takes, and runs its launches on the emulator, without a GPU.  A launch may touch nothing outside its tensors, every row and value has to count, and all of the result has to be written, whatever the scratch held before.  A condition that lets a size through for which the kernel isn't made is found that way.  Rows for which it knows no call are named.

### The SM120 build (Blackwell)

`scripts/gpu/ops_sm120.sh` builds the sm86 pack, its kernels and the encoder
with `-DSASS_SM120`: `build/gpu/ops_sm120/tieops`, a Linux test program on
NVIDIA's driver, and `tops.blob`, the fourth one in the GPU container's
`tie-gpu` (`BLOB120_*`). `gpu/bm/linux/family.asm` tries a GPU as a Blackwell
one when the sm86 `nvrm.o` stops at step 24 on it, with neither Ada's nor
Ampere's compute class: it unmaps and closes what that one opened, and starts
the SM120 `nvrm.o` (symbols `v120_*`). `make test-gpu-blackwell` checks that
path without a card (`gpu/vfio/blackwell_test.py`): the program linked against
the tracing NVRM (`trace/link.sh gpu120`), its launches against `tieops`', the
refusals, and that the other cards' `nvrm.o` is upstream's code unchanged. What
differs from sm86:

- Launch descriptors are QMD v05, written beside each v03 slot
  (`encoders/qmd3.asm` `qmd_to_v5`), so a launch slot is 2,048 bytes (`QSLOT`).
- Upstream has no SM120 form of some kernels (`sm120_absent.inc`): their rows
  are left out and the next row serves the call. The pack's 128 x 128 prompt
  tiles have rows of their own ([below](#prompts-in-8-bits-on-blackwell)). A row whose second kernel is missing fails the
  request (`ops_err` 12).
- `k_norm_quant256` writes its Q8_1 copy at 2,048 and 1,024 values alone;
  another width takes the norm and the quantizer as two launches.
- Exact kernels start with an L1 invalidate (`X_ENTRY`).
- A launch can ask for two registers a thread fewer.  The card adds two of its own to each thread's and rounds up to
  eight, and an SM has 65,536 in all.  On an RTX PRO 4500 a launch of 512 threads started with 126 registers, and
  stopped with Xid 13 at 127.  Older cards start it with 128.  NVIDIA names the 65,536 in its
  [tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html), but not the two.  Both encoders
  refuse a launch that asks for more, before the card has it (`ops_qmd` in `encoders/qmd3.asm` and `gpu/arm64/enc.s`,
  `ops_err` 14).  `make test-gpu-packregs` checks every launch of the packs as they are built against that, and against
  the registers that its kernel names, and so the launches that are written out in the source, in the ARM64 engine and
  `gpu/spark/gemm.py` too.
- A launch has at most 65,535 workgroups in y and in z, on every card: it reads 16 bits of each, and 32 of x.  `grids` in
  `encoders/qmd3.asm` refuses a graph with a larger one (`ops_err` 16); `test_weights_apart.py` sees that it does.
- The experts' prompts go in the tiles that have work (`k_x_tiles`, then `k_x_gw_*`, 128 rows by 64 tokens; for Gemma 4 and Qwen's two 35Bs
  [`k_x_gl_*`](#exact-prompts-of-experts-on-blackwell)) on an RTX
  PRO 4500.  Elsewhere they are under test (`x_tiled`, `exact_moe_args.inc`).  A DGX Spark's engine doesn't have them.
- On an RTX PRO 4500 gpt-oss, Gemma 4, Nemotron, Qwen4 and the mixtures of Qwen3.5 and 3.6 read a prompt in chunks of up to 2,048 tokens
  (`big120`, `prog.asm`; dense files in fast mode by [the rule](#l4-chunks) of the L4, the A10G and the L40S, on an RTX PRO 6000 too: `dense.inc`), and the experts' rows of the next tiles are on their way into the card's L2 cache while one is computed (`ah_gpu`).  In
  confidential mode the chunks have 512.  A DGX Spark's engine reads all of these but Lightning in chunks of 2,048 tokens too.  A card's chunk, and which of fast mode's own programs it takes by itself, is its row in `cards120.inc`.
- `k_x_gr_*` and `k_x_gs_*` ([below](#exact-gemvs-that-read-a-row-in-one-piece)) serve
  the dense Qwen3 and Qwen3.5 rows here too (`new120_rows.inc`): on a DGX Spark and an RTX PRO 4500, whose GPUs
  have run them, and elsewhere only under test.  `k_x_attn_p`, the prompt attention that
  reads the keys once ([below](#exact-attention-for-long-prompts)), serves Qwen3's exact mode on an RTX PRO 4500 where its memory, up to
  256 MB, fits beside the context.
  `audit_exact.py --int-lat 5` checks their timing
  against SM120's longer integer latency.
- The doorbell page is class C661's, mapped through BAR1, as NVIDIA's own
  clients map it from Hopper on. `scripts/gpu/nvrm_sm120.py` changes the build
  tree's copy of `nvrm.asm`, and stops the build if upstream's lines are not the
  ones it knows. `NVRM120_DOORBELL=bar0` builds upstream's code as it is, and
  `=read` the BAR0 doorbell after a read through BAR1, for comparisons on a card.

| model (Q4_K_M) | fast mode | exact mode |
|---|---|---|
| Qwen3-4B | runs | runs |
| Qwen3.5-4B | runs | runs |
| other dense Qwen3, Qwen3.5 | starts (the 4B's rows; not run on a card) | starts; run: Qwen3-0.6B, Qwen3.5-0.8B |
| Llama, Mistral, SmolLM2, Qwen2.5, Granite 3 and 4, Phi-4-mini | run on an RTX PRO 4500: Llama 3.1 8B, 3.2 1B and 3B, SmolLM2-1.7B, Qwen2.5-0.5B, 3B and 7B, Granite 3.1 2B, 4.1 3B and 4.2 3B; on another card heads of 64 need `TIE_FAST=t` | run on an RTX PRO 4500: Llama 3.2 1B and 3B, SmolLM2-1.7B, Qwen2.5-0.5B and 3B, Granite 3.1 2B, 4.1 3B and 4.2 3B gave the recorded answers (December 31, 2026), Phi-4-mini the CPU engine's bytes; on another card `TIE_EXACT=t` |
| Granite 4.0-H micro | `TIE_FAST=t` | `TIE_EXACT=t` |
| Qwen3.5-35B-A3B | runs | runs on an RTX PRO 4500; on another card `TIE_EXACT=t` |
| Qwen3-30B-A3B | does not start: its kernels are SM86 code | does not start |
| Nemotron 3.5 Lightning (Q4_0), Nemotron 3 Nano 4B (Q4_K_M), Gemma 4 26B-A4B (UD-Q4_K_M), gpt-oss-20b (MXFP4), Qwen3.6-35B-A3B (UD-Q4_K_M), Qwen4-35B-A3B (UD-IQ4_XS) | run on an RTX PRO 4500; on another card `TIE_FAST=t` | run on an RTX PRO 4500; on another card `TIE_EXACT=t` |

Measured on an RTX PRO 4500 Blackwell (g7.2xlarge, driver 610.43.02 where the row names no other), prompt of
512 / 128 decoded tokens, median of three or more:

| | prompt tok/s | decode tok/s |
|---|---|---|
| Qwen3-4B, fast, Dec 29, 2026, driver 595.112.13 | 11,951 | 235 |
| Qwen3-4B, llama.cpp v1.2.0, the same day and machine | 10,958 | 209 |
| Qwen3.5-4B, fast, Dec 29, 2026, driver 595.112.13 | 11,401 | 202 |
| Qwen3.5-4B, llama.cpp v1.2.0, the same day and machine | 9,802 | 197 |
| Qwen3-4B, exact, Dec 25, driver 595.112.07 | 6,735 | 179 |
| Qwen3.5-4B, exact, Dec 25, driver 595.112.07 | 5,520 | 120 |

Fast Qwen3.5-4B, on Dec 22: its logits against the CPU engine's exact ones
correlate at 0.9996 to 0.9998 with the same top token for six prompts (1 to 832
tokens), 64 greedy tokens gave exact mode's text, and 20 of 20 starts finished.

<a id="prompts-in-8-bits-on-blackwell"></a>
**Prompts in 8 bits.**  In fast mode Qwen3-4B and Qwen3.5-4B read a prompt on an RTX PRO 4500 or 6000 with the kernels that a DGX Spark ran first
(`read120_rows.inc`), and on an RTX PRO 4500 also Qwen3.5-9B, Qwen3-8B, Llama 3.1 8B, 3.2 1B and 3B, SmolLM2-1.7B, Qwen2.5-0.5B, 3B and 7B, Granite 3.1 2B, 4.1 3B and 4.2 3B, and Phi-4-mini, whose Q5_K matrices take the tiles of Qwen3.5's.  `r8_ran120` names the architectures,
widths and cards.  Other files of Qwen3's, Llama's, Qwen2.5's, Phi's and Granite 4.1's kind take them with `TIE_FAST=t`:

- The matrices' products are of 8-bit numbers, in tiles of 128 rows by 128 tokens (`kq128.inc`), split between the SMs where whole tiles would
  leave some idle.  Gate, up and their SwiGLU are one launch.  Each SM's share is two steps of 64 values or more: a share without a step writes no part of a tile, and
  the kernel that joins the parts then adds what an older launch left.  An RTX PRO 6000 found that with Qwen3-4B, whose prompts of 513 tokens and more came out wrong until
  the shares were made fewer.
- The attention takes 128 tokens a group of threads and reads each key and value once for all of them (`gpu/arm64/att.asm`).
- Qwen3.5's delta rule goes 32 tokens at a time (upstream's `k_delta_chunk_*`).

`r8_ran120` (`read120_args.inc`) has the files' architecture and width and the cards that take them.  The gate and up
matrices have to be in Q4_K for all of it, as in a Q4_K_M file (`r8_scan`).  Every other dense Qwen3 or Qwen3.5 file, and every
other Blackwell card, reads as before, and takes them with `TIE_FAST=t`.  No card in confidential mode
has run them, and none takes them.  Exact mode doesn't change.  Since December 29 an RTX PRO 4500 reads these two files in chunks of 2,048 tokens, and [writes](#one-token-on-blackwell) with kernels of its own.

Tokens read a second on a g7.2xlarge (RTX PRO 4500, driver 595.112.13), December 28, 2026.  Ours are medians of 3 to 6 runs after a first one, in
fast mode at 512 and 4,096 the mean of two such medians.  llama.cpp v1.2.0's (`-ngl 99 -fa 1`) are means of five.  The engine ran by itself (`tieops`, these
kernels by `TIE_FAST=t`), not in the container or in an image without an operating system:

| model | tokens | fast mode | fast mode with the older kernels | exact mode | llama.cpp | `-ub 2048` |
|---|---|---|---|---|---|---|
| Qwen3-4B | 512 | 12,241 | 10,473 | 6,898 | 11,077 | 11,028 |
| | 4,096 | 10,851 | 8,796 | 3,805 | 9,807 | 9,995 |
| | 8,000 | 9,378 | 7,326 | | 8,756 | 8,939 |
| Qwen3.5-4B | 512 | 10,768 | 6,266 | 5,521 | 9,463 | 9,462 |
| | 4,096 | 10,558 | 5,616 | 4,245 | 9,221 | 9,770 |
| | 8,000 | 10,179 | 4,997 | | 8,949 | 9,523 |

How far fast mode's scores are from exact mode's there, as KL divergence:

| | after 96 prompts of 40 to 1,523 tokens: mean | largest | after four recorded questions | while it writes their answers, at most |
|---|---|---|---|---|
| Qwen3-4B | 1.2e-04 | 6.6e-03 | 2.4e-02 at most | 5.3e-02 |
| with the older kernels | 8.6e-05 | 6.4e-03 | 1.4e-02 at most | 2.5e-02 |
| Qwen3.5-4B | 5.7e-05 | 1.7e-03 | 1.8e-03 at most | 5.5e-03 |
| with the older kernels | 6.4e-05 | 1.5e-03 | 1.8e-03 at most | 3.1e-03 |

The first choice was exact mode's after all 96 prompts, in both ways and with both models.  The 5.3e-02 is one written token, the 39th of an answer.
There fast mode chose another one than exact mode.

The same on a g7e.2xlarge (RTX PRO 6000 Blackwell Server Edition, driver 595.112.13), that day:

| model | tokens | fast mode | fast mode with the older kernels | exact mode | llama.cpp | `-ub 2048` |
|---|---|---|---|---|---|---|
| Qwen3-4B | 512 | 25,745 | 23,281 | 9,107 | 20,622 | 20,687 |
| | 4,096 | 23,483 | 20,089 | 5,340 | 20,483 | 25,525 |
| | 8,000 | 20,592 | 16,610 | | 18,951 | 23,662 |
| Qwen3.5-4B | 512 | 24,709 | 13,400 | 6,893 | 18,435 | 18,510 |
| | 4,096 | 23,447 | 11,858 | 6,046 | 19,245 | 22,735 |
| | 8,000 | 22,021 | 10,490 | | 18,824 | 22,687 |

| | after the 96 prompts: mean | largest | after four recorded questions | while it writes their answers, at most |
|---|---|---|---|---|
| Qwen3-4B | 1.0e-04 | 4.0e-03 | 4.4e-04 at most | 1.0e-02 |
| with the older kernels | 8.6e-05 | 6.4e-03 | 1.4e-02 at most | 2.5e-02 |
| Qwen3.5-4B | 7.2e-05 | 1.3e-03 | 4.7e-03 at most | 4.8e-03 |
| with the older kernels | 6.4e-05 | 1.5e-03 | 1.8e-03 at most | 3.1e-03 |

The first choice was exact mode's after all 96 prompts here too.

`make test-arm64-engine` compares these launches with the DGX Spark's engine, one by one.

<a id="one-token-on-blackwell"></a>
**One token.**  Writing is bound by the card's memory: a token of Qwen3-4B reads all its weights once.  Upstream's GEMV for Q4_K got about 580 GB/s out of an RTX PRO 4500, whose memory
gives 760.  `k_fg_q4k` (`gemv120.inc`) gives a warp whole rows, reads a row in one piece and has the next super-blocks on the way while it adds up the last ones.  It has the
steps of upstream's kernel for a super-block and adds in another order, so fast mode's answers can differ from earlier ones.  `k_fg_q4kp` is the same for the file's own rows, as Qwen3.5
has them.  There a norm and its int8 row are one launch too (`k_fg_norm`), and the SwiGLU after gate and up (`k_fg_swiglu`).

They start by themselves on an RTX PRO 4500 (`fg_on`, `gemv120_args.inc`), and on another card with `TIE_FAST=t`.  A DGX Spark doesn't have them, and no card in confidential mode takes them.
Exact mode never does.

On a g7.2xlarge (driver 595.112.13), December 29, 2026, tokens a second.  Ours are medians after a first run, before (main of that morning) and after in turns on one machine.  llama.cpp
v1.2.0's are medians too, of its default and `-ub 2048` the faster:

| model | | read 512 | read 4,096 | read 8,000 | write |
|---|---|---|---|---|---|
| Qwen3-4B | before | 11,977 | 10,616 | 9,258 | 204.4 |
| | now | 11,951 | 11,430 | 10,097 | 234.7 |
| | llama.cpp | 10,958 | 9,943 | 8,857 | 209.3 |
| Qwen3.5-4B | before | 11,183 | 10,958 | 10,539 | 193.9 |
| | now | 11,401 | 11,444 | 11,067 | 202.2 |
| | llama.cpp | 9,802 | 10,031 | 9,751 | 197.3 |

The KL divergence from exact mode's scores was 2.1e-02 at most with Qwen3-4B while it wrote the four recorded answers, and 9.1e-03 with Qwen3.5-4B; 7.2e-04 and 4.2e-03 at most after and behind nine
prompts of 40 to 8,000 tokens.  Exact mode of the same engine gave the recorded answers.

`make test-exact-gpu-moe120` has the kernels' sums (`test_gemv120.py`), and `make test-gpu-prompts-blackwell` whole small files against the CPU engine.  The prompts' chunks of 2,048 tokens are
`dn_chunks`'s (`dense.inc`).  An RTX PRO 6000 has them for dense files; it keeps upstream's GEMVs: none has run the new ones by itself, and `TIE_FAST=t` takes them there.

Dense files in fast mode with chunks of so many tokens (`TIE_CHUNK=N`), tokens/s, beside llama.cpp v1.2.0 with `-ub 2048` (`-fa 1`), on AWS g7.2xlarge and g7e.2xlarge, December 31, 2026;
Q4_K_M but for the first; on the RTX PRO 6000 with the rows under test (`TIE_FAST=t`):

| card | file | prompt | 512 | 1,024 | 2,048 | llama.cpp |
|---|---|---|---|---|---|---|
| RTX PRO 4500 | Qwen2.5-0.5B Q8_0 | 4,096 | 57,751 | 71,902 | 77,114 | 72,462 |
| RTX PRO 4500 | SmolLM2-1.7B | 4,096 | 20,706 | 22,727 | 23,743 | 20,114 |
| RTX PRO 4500 | Llama 3.2 1B | 8,000 | 31,579 | 34,058 | 36,373 | 33,666 |
| RTX PRO 4500 | Granite 3.1 2B | 8,000 | 12,594 | 13,612 | 14,513 | 13,328 |
| RTX PRO 4500 | Qwen2.5-3B | 8,000 | 12,787 | 13,669 | 14,179 | 12,669 |
| RTX PRO 4500 | Granite 4.1 3B | 8,000 | 10,046 | 10,649 | 11,245 | 9,380 |
| RTX PRO 4500 | Llama 3.2 3B | 8,000 | 11,866 | 13,016 | 13,720 | 11,544 |
| RTX PRO 4500 | Phi-4-mini | 3,500 | 11,649 | 12,520 | 13,177 | 10,673 |
| RTX PRO 4500 | Qwen2.5-7B | 8,000 | 6,418 | 6,786 | 6,866 | 6,146 |
| RTX PRO 4500 | Llama 3.1 8B | 8,000 | 5,978 | 6,147 | 6,286 | 5,740 |
| RTX PRO 6000 | Qwen2.5-0.5B Q8_0 | 4,096 | 67,710 | 111,489 | 141,144 | 115,799 |
| RTX PRO 6000 | SmolLM2-1.7B | 4,096 | 40,214 | 51,314 | 56,727 | 44,364 |
| RTX PRO 6000 | Qwen3-4B | 4,096 | 22,478 | 26,956 | 30,509 | 25,263 |
| RTX PRO 6000 | Qwen3.5-4B | 4,096 | 23,314 | 27,750 | 29,247 | 22,686 |
| RTX PRO 6000 | Llama 3.1 8B | 8,000 | 14,774 | 16,083 | 17,426 | 15,475 |

With 512 tokens a narrow file's products are fewer tiles than the card has SMs: 28 of 82 for Qwen2.5-0.5B.  On the RTX PRO 6000 the answers of Qwen2.5-0.5B, SmolLM2, Qwen3-4B and Qwen3.5-4B
in chunks of 2,048 tokens agreed with exact mode's at 19 lengths from 79 to 3,052 tokens.

<a id="mixtures-on-blackwell"></a>
**Mixtures of experts.** The pack has exact kernels for gpt-oss-20b, Qwen3.5-35B-A3B, Qwen3.6-35B-A3B and
Qwen4-35B-A3B (`moe120_rows.inc`), and fast ones for all four, which start by themselves on an RTX PRO 4500 (`gpu/bm/runtime/ops/ran.inc`) and on
another card with `TIE_FAST=t` or `TIE_EXACT=t` alone, but for Qwen3.5-35B-A3B's fast mode.  Upstream's kernels for Q6_K experts are SM86 code, so in Qwen3.6-35B-A3B's fast mode
the layers that have such experts run them on exact mode's kernels.  They pass on the emulator under Blackwell's distances (`make test-exact-gpu-moe120`).  The engine for a DGX Spark reads the same models with them in both
modes, under the same two switches ([gpu/arm64](../gpu/arm64/README.md)).

**Nemotron and Gemma 4.** Three files have kernels here in both modes: Nemotron 3.5 Lightning's Q4_0 file, Nemotron 3
Nano 4B's Q4_K_M (`nemo120_rows.inc`) and Gemma 4 26B-A4B's UD-Q4_K_M from Unsloth (`gemma120_rows.inc`).  Lightning's and Gemma's start by themselves
on an RTX PRO 4500, the card that has run them (`gpu/bm/runtime/ops/ran.inc`).  Nano 4B's, and all three on another card, start
with `TIE_EXACT=t` or `TIE_FAST=t` alone.  Five more have kernels in both modes and no card has run them, so they start with those two switches alone, too:
Nemotron 3 Nano 30B-A3B (Q4_K_M, whose experts are Q8_0 rows on the card), Granite 4.0-H micro, and Gemma 4 E2B, E4B and 26B-A4B in Q8_0.  A dense Gemma in fast mode has its gate, up and
down matrices all in Q8_0, or in the types that the 8-bit tiles take (`gm_reads`).  The engine for a DGX Spark reads the first three files.  The kernels pass on the emulator under Blackwell's distances, and
`PACK=sm120 sh scripts/gpu/test_exact_prompts.sh nmoe` (or `mamba`; `GEMMA=a4q` with `gemma`) compares this build's
launches with the CPU engine there on small files.  Gemma's are for the types of Unsloth's UD-Q4_K_M file; a small file
with Q5_0 and Q6_K experts is refused at the start.  Nemotron's fast mode takes a prompt's rows as packed FP16 from a kernel of its own
(`gpu/arm64/f16p.asm`), because upstream's has no Blackwell form.

**On an RTX PRO 4500 Blackwell** (AWS g7.2xlarge, driver 595.112.07), December 25, 2026, all seven models gave their
five recorded answers in exact mode, and small files of the same families gave the CPU engine's logits, byte for byte.  In
exact mode a prompt gave the same logits in chunks of 512 and of 2,048 tokens.  Tokens a second, the median of three or four runs after a first one; llama.cpp v1.2.0,
built for this card, as it comes and with 2,048 tokens at once (`-ub 2048`):
Two of Gemma 4's kernels, `k_x_rdots_1` and `k_x_softcap`, have been others since; with them the 26B-A4B gave its five answers again on December 30 (driver 595.112.13).

| model | tokens read | reading: fast | exact | llama.cpp | `-ub 2048` | writing: fast | exact | llama.cpp |
|---|---|---|---|---|---|---|---|---|
| Nemotron 3.5 Lightning, Q4_0 | 512 | 6,956 | 6,264 | 6,593 | 6,629 | 200 | 197 | 196 |
| | 2,048 | 8,968 | 7,087 | 6,595 | 8,738 | | | |
| | 8,000 | 8,358 | 4,957 | 6,402 | 8,578 | | | |
| Gemma 4 26B-A4B, UD-Q4_K_M | 512 | 6,719 | 5,821 | 6,643 | 6,574 | 151 | 138 | 151 |
| | 2,048 | 7,824 | 4,823 | 6,321 | 7,582 | | | |
| | 8,000 | 6,454 | 3,246 | 6,013 | 7,238 | | | |
| gpt-oss-20b, MXFP4 | 512 | 8,100 | 7,568 | 10,680 | 10,834 | 232 | 216 | 215 |
| | 2,048 | 9,415 | 7,018 | 10,551 | 12,107 | | | |
| | 8,000 | 8,722 | 3,967 | 9,910 | 11,821 | | | |
| Nemotron 3 Nano 4B, Q4_K_M | 512 | 9,270 | 7,581 | 10,265 | 10,196 | 218 | 210 | 223 |
| | 2,048 | 9,691 | 6,248 | 9,998 | 9,602 | | | |
| | 8,000 | 8,938 | 3,791 | 9,604 | 9,376 | | | |
| Qwen3.6-35B-A3B, UD-Q4_K_M | 512 | 6,160 | 3,695 | 6,682 | 6,947 | 187 | 129 | 182 |
| | 2,048 | 5,716 | 3,310 | 6,715 | 8,756 | | | |
| | 8,000 | 4,648 | 2,442 | 6,376 | 8,437 | | | |
| Qwen4-35B-A3B, UD-IQ4_XS | 512 | 4,400 | 2,623 | 4,705 | 5,284 | 142 | 104 | 144 |
| | 1,920 | 4,969 | 3,356 | 5,205 | 6,284 | | | |
| Qwen3.5-35B-A3B, Q4_K_M (that morning, without the experts' tiles above) | 512 | 6,488 | 3,302 | 6,815 | 6,870 | 193 | 127 | 181 |
| | 8,000 | 4,916 | 2,277 | 6,351 | 8,452 | | | |

So Lightning and Gemma 4 26B-A4B start by themselves on this card, in both modes: they read as fast as llama.cpp as it comes, or faster, and
write level with it.  With `-ub 2048` llama.cpp reads 8,000 tokens faster than TIE with both.
This table is older than fast mode's own kernels for [gpt-oss's prompts](#gpt-oss-prompts-on-blackwell) and for [the experts of Gemma and of Qwen's two 35Bs](#experts-in-4-bits-on-blackwell).  With them
those four read faster, and as fast as llama.cpp or faster, so gpt-oss-20b, Qwen3.6-35B-A3B and Qwen3.5-35B-A3B start by themselves there in both modes too.
So does Qwen4-35B-A3B with [its own](#qwen4-on-blackwell), and Nemotron 3 Nano 4B, which [reads and writes faster than llama.cpp now](#nemotron-prompts-on-blackwell).  llama.cpp's readings of 512 tokens
of gpt-oss and Qwen3.6 spread by 7 to 8%.

An RTX PRO 6000 read gpt-oss-20b with exact mode's kernels for the experts on December 28, 2026, driver 595.112.13: 16,310 tokens/s at 512, 21,332 at 4,096 and 20,351 at 8,000, and
wrote 378, llama.cpp 20,149, 21,716, 21,040 and 367, with `-ub 2048` 20,171, 26,269 and 26,725.
By itself the engine doesn't start gpt-oss-20b on that card, in either mode.

<a id="nemotron-prompts-on-blackwell"></a>
**Nemotron's prompts and tokens in fast mode.**  On an RTX PRO 4500 Nemotron 3.5 Lightning (Q4_0) reads a prompt with the attention that Qwen's 4B files have ([above](#prompts-in-8-bits-on-blackwell)), and its
experts, in chunks of 1,536 tokens or more, with a kernel that keeps one sum for each result (`k_fx_q40`, `moe_fast.inc`).  Smaller chunks leave most of its tiles half empty, and keep exact mode's kernels.
Nemotron 3 Nano 4B has the 8-bit products too, and for its matrices of 128 k + 64 rows a tile of half the height (`KH_HALVES`, `kq128.inc`); a prompt's norm and its int8 rows are
one launch (`k_fx_norm`).

A written token's norms are short launches between the matrices, 64 of them with Nano and 76 with Lightning.  `k_fx_norm1` and `k_fx_norm1g` (`moe_fast.inc`) give a thread four values and load the whole row at
once, where exact mode's kernels add the squares in the contract's order.  A norm with its int8 row takes 2.4 us and not 4.0, and the mixer's norm by groups 1.9 and not 4.7.  Both models start by themselves on this card.

Tokens read a second on g7.2xlarge machines (driver 595.112.13), December 29, 2026, each row on one machine in turns, medians after a first run.  llama.cpp v1.2.0 is the faster of its default and `-ub 2048`:

| model | tokens | before | now | llama.cpp |
|---|---|---|---|---|
| Lightning | 512 | 6,816 | 6,977 | 6,637 |
| | 2,048 | | 10,236 | 8,780 |
| | 8,000 | 8,233 | 9,956 | 8,651 |
| Nemotron 3 Nano 4B | 512 | 9,242 | 10,540 | 9,974 |
| | 2,048 | 9,605 | 10,199 | 9,974 |
| | 8,000 | 8,890 | 9,865 | 9,627 |

And tokens written a second, 128 after a prompt of 512, all in one session:

| model | without the new norms | now | llama.cpp |
|---|---|---|---|
| Lightning | 200.2 | 205.7 | 201.5 |
| Nemotron 3 Nano 4B | 222.7 | 229.3 | 227.1 |

llama.cpp is the faster of `-ub 512`, 1,024 and 2,048 with Nano's prompts.  87% of a token of Nano's goes into its matrices, over 90 small launches with the card's memory near its limit (about 700 of 760 GB/s).

One thing didn't help: a launch that brings the next matrix's rows into the L2 cache while the mixer runs.  With all 16 MiB of them Nano wrote 216.3 and not 222.6, with half 223.7, and then it read the next prompt 2% more slowly.
In exact mode it wrote 194 and not 208.

The card's limit of 165 W counts too.  Right after 128 written tokens Nano read 512 tokens at 9,654 a second when its Q5_0 matrices were on `k_x_gr_q50` in between (llama.cpp 9,961), and at 10,541 as the first thing.  With `k_fg_q50`
(`gemv120_q5.inc`) the clock stays near 2,380 MHz while it writes, not 2,190, and the next prompt is as fast as the first.

The KL divergence from exact mode's scores was 1.8e-02 at most with Lightning, and 4.6e-03 with Nano, over the recorded answers and the nine prompts [above](#one-token-on-blackwell).  Exact mode of the same engines gave the recorded answers.

<a id="experts-rows-ahead"></a>
*Experts' rows ahead on Blackwell.*  With 512 tokens nearly every tile waits for weights that aren't in the card's L2 cache yet.  Which card takes the kernels that fetch a later tile's rows, and for
which files, is the rows `ahead` of `server/internal/cards/cards.tsv` (`ah_ran`, `moe_args.inc`).  Tokens read a second without and with it, `tieops` with `TIE_FAST=t`, December 31, 2026, AWS g7e.2xlarge
(RTX PRO 6000) and g7.2xlarge (RTX PRO 4500), beside llama.cpp v1.2.0 (`-fa 1`, the better of `-ub 512` and `2048`):

| card | file | 512 tokens | 2,048 tokens | 4,096 tokens | llama.cpp |
|---|---|---|---|---|---|
| RTX PRO 6000 | gpt-oss-20b | 19,299 / 22,966 | 32,820 / 32,830 | 31,819 / 32,276 | 20,324 / 22,758 / 24,701 |
| RTX PRO 6000 | Gemma 4 26B-A4B | 15,693 / 17,681 | 24,598 / 24,915 | | |
| RTX PRO 6000 | Qwen3.6-35B-A3B | 12,241 / 13,547 | 21,826 / 22,371 | | |
| RTX PRO 6000 | Qwen4-35B-A3B UD-IQ4_XS | 9,297 / 9,753 | 14,859 / 12,503 | | |
| RTX PRO 4500 | gpt-oss-20b | 10,724 / 10,990 | 13,245 / 13,390 | 12,686 / 12,828 | 11,097 / 12,318 / 12,288 |

So Qwen4 goes without it on an RTX PRO 6000.  With 512 tokens there gpt-oss's gate and up took 382 us a layer, 524 before, and the down matrix 204, 239 before (`TIE_PROF`).  On both cards gpt-oss's
fast answers agreed with exact mode's at 19 lengths from 134 to 2,806 tokens.

<a id="gpt-oss-prompts-on-blackwell"></a>
**gpt-oss-20b's prompts in fast mode.**  Two thirds of a prompt's time went into the experts' products, on kernels that fast mode shared with exact mode.  Exact
mode keeps four sums for each result, in the contract's order.  Fast mode has kernels of its own now, with one sum
(`moe_fast.inc`; `moe_fast_args.inc` says when).  On an RTX PRO 4500 a prompt's chunk of 128 tokens or more takes them, on another card with `TIE_FAST=t` alone.  Exact mode never does:

- `k_fx_glu_mx`: gate, up and the activation in one launch.  Only the int8 rows for the down matrix leave the core.
- `k_fx_mx`: the down matrix.  `k_fx_q80`: attention's Q8_0 matrices.  `k_fx_glu_mxa` and `k_fx_mxa` are the same two and fetch the rows of a later tile into the card's cache
  while they compute (`moe_ahead.inc`), as the kernels for Gemma 4, Qwen's mixtures and Qwen4 do ([what it brings](#experts-rows-ahead)).  There are Q8_0 forms of the experts' too, which only small test files have used: `TIE_FAST=t` everywhere.
- `k_fx_quant` and `k_fx_sum`: a prompt's rows as int8, and the sum of a token's four experts.

An expert gets 64 of 512 tokens on average, so a tile is 128 rows by 64 tokens.  It takes half of a core's registers, and two run side by side.  A tile with 32 tokens or fewer does half of the
products.  A core's memory is split into 64 KiB shared and 64 KiB of cache for them.  With 100 KiB shared, an RTX PRO 4500 read a fifth more slowly: the weights
on their way wait in the cache.

Tokens read a second on a g7.2xlarge (RTX PRO 4500, driver 595.112.13), December 28, 2026, with the engine by itself (`tieops`).  At 512 and 4,096 ours are means of four medians, or of
two for the older kernels.  llama.cpp v1.2.0's are means of two runs of five:

| tokens | fast mode | fast mode with exact mode's kernels | exact mode | llama.cpp | `-ub 2048` |
|---|---|---|---|---|---|
| 512 | 10,842 | 7,833 | 7,403 | 10,728 | 10,687 |
| 4,096 | 12,762 | 9,016 | 5,324 | 10,236 | 12,094 |
| 8,000 | 11,966 | 8,496 | | 9,743 | 11,661 |

It wrote 232 tokens a second, llama.cpp 213.  At 100 tokens the older kernels were 5% faster, so shorter chunks keep them.  That limit of 128 was set after the session: there
every prompt from 8 tokens on took the new ones.

How far fast mode's scores were from exact mode's there, as KL divergence.  Exact mode wrote the recorded tokens each time:

| | four recorded questions, while it writes their answers, at most | 96 pieces of a text, cut anywhere: median | mean | largest |
|---|---|---|---|---|
| with these kernels | 3.3e-02 | 2.5e-02 | 0.21 | 2.8 |
| with exact mode's kernels | 5.7e-03 | 3.0e-02 | 0.20 | 1.9 |

After the prompt of a recorded question it was 1e-12 or less.  The pieces have no chat format, and there gpt-oss's choice of experts turns a rounding into another choice, with either set of kernels:
the first token was another one than exact mode's after 20 and 18 of the 96.  Use exact mode where that matters.

So gpt-oss-20b starts by itself on an RTX PRO 4500, in both modes.  The speeds are the engine's by itself, with `TIE_FAST=t` and `TIE_EXACT=t`.  The
[container has run it there](#the-container-on-an-rtx-pro-4500) too, an image without an operating system hasn't.  `make test-gpu-blackwell` checks that it starts there with the launches of
those two switches, and that it's refused on another Blackwell card and in confidential mode.  An RTX PRO 6000 hasn't run these kernels.

A DGX Spark ran them the same day with its own engine (driver 580.196.07, chunks of 512 tokens), which takes them in fast mode since.  `versus.py`, tokens read a second:

| tokens | fast mode | fast mode with exact mode's kernels | exact mode | llama.cpp |
|---|---|---|---|---|
| 512 | 4,931 | 3,969 | 3,757 | 5,063 |
| 4,096 | 5,394 | 4,075 | 2,733 | 5,291 |

It wrote 81 to 84 tokens a second, as before and as llama.cpp did.  The KL divergence was at most 8.4e-03 on the four recorded questions.  Attention's matrices ran at 31 to
32 T products/s, the experts' at 17 to 19.
`make test-exact-gpu-moe120` has them on the emulator (`test_moe_fast.py`), and `PACK=sm120 sh scripts/gpu/test_fast_prompts.sh` small gpt-oss files.

<a id="experts-in-4-bits-on-blackwell"></a>
**Gemma 4's and Qwen's experts in fast mode.**  The same way of working for a prompt's experts in the file's own Q4_K and Q5_K blocks (`moe_fast.inc`), for chunks of 128 tokens or more:

- `k_fx_glu_q4g_ge` and `k_fx_glu_q4g_si`: gate, up and the activation in one launch, GELU for Gemma 4, SiLU for Qwen3.5 and 3.6.
- `k_fx_q4g`, `k_fx_q5g`: a down matrix in Q4_K or Q5_K, read as it is in the file.  Gemma's, which are Q8_0 rows on the card, take `k_fx_q80a`.
- The blocks of both formats have a minimum besides their scale.  What it takes off a sum goes through the tensor cores as numbers with 11 bits of precision, for two steps of 64 weights at a time.  Each
  factor is rounded to that first.
- While a tile is computed, the rows of the one that runs about 80 tiles later come into the L2 cache, as [on the L40S](#mixture-of-experts-ops-14-16).

All three models take them by themselves on an RTX PRO 4500, on another Blackwell card with `TIE_FAST=t` alone, and not in confidential mode.  Exact
mode never does.  Dense Q8_0 matrices keep their kernel in this engine.  Qwen's two also take the attention and the delta rule of [the 4B models](#prompts-in-8-bits-on-blackwell).

Tokens read a second with Gemma 4 26B-A4B (UD-Q4_K_M) on a g7.2xlarge (RTX PRO 4500, driver 595.112.13), December 28, 2026, with the engine by itself (`tieops`, `TIE_FAST=t`).  At 512 and 4,096 ours are
means of two medians.  llama.cpp v1.2.0's are means of five:

| tokens | fast mode | fast mode with exact mode's kernels | exact mode | llama.cpp | `-ub 2048` |
|---|---|---|---|---|---|
| 512 | 8,453 | 6,748 | 5,828 | 6,531 | 6,539 |
| 4,096 | 8,710 | 7,236 | 4,019 | 6,206 | 7,421 |
| 8,000 | 7,579 | 6,383 | | 5,998 | 7,200 |

It wrote 151 tokens a second, as before and as llama.cpp did.  With 130 tokens at once it read 3,877, and 3,221 with the older kernels.  Without `TIE_FAST=t` it read 4,096 tokens at 8,696.  Exact mode wrote the recorded tokens of the four
questions.  Fast mode's scores were at most 2.2e-02 from exact mode's there, as KL divergence, with either set of kernels.  But one question alone, the long one, is of 128 tokens or more and takes the new ones:
5.5e-06 at most with them, 7.9e-07 without.  After 96 pieces of a text, cut anywhere and without a chat format, the median was 2.0e-03 and the mean 0.53, with the older
kernels 1.3e-03 and 0.33, and the first token was another one than exact mode's after 13 and 10 of them.  With Qwen3.6-35B-A3B it was exact mode's after all 96, with either set.  Gate, up and the activation took 16.6 of the
61.3 ms of a chunk of 512 tokens, and the down matrices 11.3.  With the older kernels it was 28.6 and 16.8 of 79.1.

Qwen's two on the same machine, told that the card has 31,000 MiB (`TIE_FREE_MB=31000`), so that they read chunks of up to 2,048 tokens:

| model | tokens | fast mode | fast mode with the older kernels | exact mode | llama.cpp | `-ub 2048` |
|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B, UD-Q4_K_M | 512 | 7,651 | 6,215 | 3,702 | 6,952 | 6,893 |
| | 4,096 | 9,752 | 6,735 | 4,015 | 6,610 | 8,683 |
| | 8,000 | 9,308 | 5,855 | | 6,377 | 8,449 |
| Qwen3.5-35B-A3B, Q4_K_M | 512 | 8,268 | 6,627 | 3,734 | 6,754 | 6,806 |
| | 4,096 | 10,304 | 6,922 | 4,037 | 6,553 | 8,640 |
| | 8,000 | 9,823 | 6,009 | | 6,297 | 8,381 |

Exact mode's numbers in this table and the one before are older than its kernels of [the next part](#exact-prompts-of-experts-on-blackwell).  With 130 tokens at once they read 3,490 and 3,832, and 3,101 and 3,466 with the older kernels.  Without `TIE_FAST=t` they read 512 and 4,096 tokens at 7,672 and 9,830, and at 8,232 and 10,171.  They wrote 187 to 189 and 194 to 196 tokens a second, llama.cpp 182 and 181.  Exact mode wrote the recorded
tokens of all their questions.  Fast mode wrote the same ones.  Its KL divergence from exact mode there was at most 2.4e-02 with Qwen3.6, and 1.2e-02 with three of Qwen3.5's four questions.  With the fourth, the long one, it was
8.2e-03 after the prompt and up to 0.93 at one of the 24 tokens written; with the older kernels it was 1.0e-02 and up to 1.4.  Use exact mode where that matters.

The speeds are the engine's by itself.  The [container](#the-container-on-an-rtx-pro-4500) has run Qwen's two with these kernels there too.  No RTX PRO 6000 has run them.  A DGX Spark ran
them on December 29, 2026, with every token exact mode's, and its engine takes them by itself ([speeds](BENCHMARKS.md#nvidia-blackwell-gpus-december-28-2026)).  `make test-exact-gpu-moe120` has these kernels on the emulator, and `make test-gpu-blackwell` checks which cards start with them.

<a id="exact-prompts-of-experts-on-blackwell"></a>
**The same three models in exact mode.**  On an RTX PRO 4500 exact mode reads their prompts with these kernels.  They give the bytes of the older ones, step by step as
[EXACT.md](EXACT.md) has it:

- The kernels that the A10G, the L4 and the L40S had first: matrices in tiles of 128 rows by 64 tokens that load whole cache lines (`k_x_gl_*`), the attention that reads each key and value once for
  32 queries (`k_x_attn35_r`, `k_x_attn_gc*`), and the delta rule in one pass (`k_x_delta35p`).  [More about them](#exact-attention-for-long-prompts).
- `k_x_gl_q4ka`, `k_x_gl_q80a` (`exact_gemml.inc`): the experts' tiles, with the rows of a later tile on their way into the L2 cache while one is computed.
- `k_x_gl_q5a`: a down matrix in Q5_K as it is in the file.  Its blocks become Q8_0 rows while they are read, with the same steps as before.
- `k_x_quant_l`, `k_x_swiglu_l`, `k_x_geglu_l` (`exact_elem.inc`): the quantizer and the gates with 32 values a lane.  With one value a lane, the wait for each step was most of their time.
- `k_x_conv35_4`, `k_x_gnorm35_4`: four heads a group of threads.  `k_x_rdots_c` (`gemma_route.inc`) takes the router, and the F32 matrices of the delta rule's gates.

The card also has room for the down matrices of Qwen's two as Q8_0 rows ([above](#mixture-of-experts-ops-14-16)): 7,072 MiB for Qwen3.5-35B-A3B's Q4_K_M file, 6,800 MiB for Qwen3.6's.  They are worth 2 to 3% of
the reading speed.  `TIE_KEEP_MB=0` leaves that memory free.

`x_newb_ran` (`exact_moe_args.inc`) names the files and the card.  Another Blackwell card takes them under test alone (`TIE_EXACT=t`), and a DGX Spark's engine doesn't have the new ones.  `XGL_OFF`, `X5D_OFF`, `XAC_OFF`,
`XE_OFF`, `XRC_OFF`, `XQ5_OFF` and `AH120_OFF` in `PACK_DEFS` build without one part each, to compare.

Tokens read a second on a g7.2xlarge (RTX PRO 4500, driver 595.112.13), December 28, 2026, with the engine by itself (`tieops`, `TIE_EXACT=1`, `TIE_FREE_MB=31000`), medians of three to five runs after a
first one, fast mode in the same session:

| model | tokens | exact mode | fast mode |
|---|---|---|---|
| Gemma 4 26B-A4B, UD-Q4_K_M | 512 | 7,614 | 8,467 |
| | 4,096 | 6,879 | 8,798 |
| | 8,000 | 5,865 | 7,672 |
| Qwen3.6-35B-A3B, UD-Q4_K_M | 512 | 6,314 | 7,633 |
| | 4,096 | 7,327 | 9,759 |
| | 8,000 | 6,062 | 9,347 |
| Qwen3.5-35B-A3B, Q4_K_M | 512 | 6,408 | 8,281 |
| | 4,096 | 7,153 | 10,355 |
| | 8,000 | 5,935 | 9,891 |

Written tokens are [the next part](#exact-writing-of-experts-on-blackwell).

**Qwen4-35B-A3B and gpt-oss-20b** take these kernels too, since December 29, 2026.  After the recorded questions, after pieces of a text of 1 to 8,000 tokens and after each written token their scores were the
older kernels', byte for byte, and the answers the recorded ones.  Tokens read a second, medians, before and after in turns:

| model | tokens | exact mode before | now |
|---|---|---|---|
| Qwen4-35B-A3B, UD-IQ4_XS | 512 | 2,628 | 3,266 |
| | 1,920 | 3,378 | 4,802 |
| | 8,000 | 3,054 | 4,084 |
| gpt-oss-20b, MXFP4 | 512 | 7,453 | 7,589 |
| | 4,096 | 5,329 | 5,401 |

Qwen4 keeps no converted rows here: they would take 6,256 MiB, and it read no faster with them.  Neither has run so in the container, in an image without an operating system or in confidential mode.

All three wrote their recorded answers there.  After each of those questions, after pieces of a text of 1 to 8,000 tokens, and after each token written, the logits were the older kernels', byte for byte.  On the
emulator every kernel gives the older one's values (`make test-exact-gpu-moe120`), and small files of both families the CPU engine's logits (`PACK=sm120 sh scripts/gpu/test_exact_prompts.sh q35moe`, and
`gemma` with `GEMMA=a4q`).  The NVIDIA container has run them there in exact mode with all three, 5 of 5 recorded answers each.  An image without an operating system hasn't, and nothing has in confidential mode.  An RTX PRO 6000 and a DGX Spark haven't run them either.

<a id="exact-writing-of-experts-on-blackwell"></a>
**A written token of these mixtures in exact mode.**  Most of a token's time is the wait for the matrices to come from memory, and the rest goes to about 900 launches.  An RTX PRO 4500 takes these for Gemma 4 26B-A4B,
Qwen3.5-35B-A3B, Qwen3.6-35B-A3B and Qwen4-35B-A3B.  The bytes are the older kernels':

- `k_x_ge_q80`, `k_x_ge_q4kg`, `k_x_ge_iq4xs` (`exact_gemvr.inc`): a matrix's rows in even shares, so that no warp has more than another when all of them run at once (`x_even`, `exact_moe_args.inc`).  `xev_warps88`,
  `xev_warps96` and `xev_rows` say how many warps an SM takes and how many rows one has at most.
- Gate and up of the shared expert are one launch, and the experts' down matrices are read as the Q8_0 rows that the card keeps, where they are there.
- `k_x_norm_qf`: the norm and the int8 codes behind it with sixteen warps a row.  `k_x_rdots_1` takes the router.
- `k_x_gate_add1`, `k_x_gate_fma1` (`gate120.inc`): the shared expert's gate for rows of 2,048 values.  All loads are under way before the first sum.
- [Branches side by side](#branches-side-by-side): the experts beside the shared expert, q, k and v beside alpha and beta, the delta rule beside z's product, and q beside k and v in the attention layers.  Qwen4 has the first two.

Gemma's written tokens have the branches and `k_x_ge_*` in fast mode too.  `x_neww_ran` names the files and the card.  Another Blackwell card takes all this under test alone.  `XEV_OFF`, `XNQ_OFF` and `XGA_OFF` in `PACK_DEFS`
build without one part each, `TIE_LANES=0` runs without the branches.

Tokens written a second, 128 after a prompt of 511, on a g7.2xlarge (RTX PRO 4500, driver 595.112.13), December 29, 2026, with the engine by itself (`tieops`), all in one session, medians of three runs after a first one:

| model | exact mode | exact mode with the older kernels | fast mode |
|---|---|---|---|
| Gemma 4 26B-A4B, UD-Q4_K_M | 147 | 138 | 161 |
| Qwen3.6-35B-A3B, UD-Q4_K_M | 157 | 129 | 187 |
| Qwen3.5-35B-A3B, Q4_K_M | 158 | 129 | 194 |
| Qwen4-35B-A3B, UD-IQ4_XS | 116 | 103 | 150 |

Gemma's fast mode wrote 151 with the older kernels.  Reading is as fast as before.

Gemma and Qwen's two 35Bs wrote their recorded answers there.  After each of those questions, after pieces of a text of 1 to 8,000 tokens (Qwen4: 1 to 1,900), and after each token written, the logits were the older kernels',
byte for byte.  With Gemma, Qwen3.6 and Qwen4 they also were after each of 200 tokens written in a row.  In fast mode Gemma's logits were the same with the branches as without them.  The NVIDIA container ran Qwen3.6-35B-A3B in exact mode with this engine: a chat, a stream, a function's call and 5 of 5 recorded answers.
On the emulator every new kernel gives the older one's values, and small files of the three families the CPU engine's logits, whichever of two branches runs first (`EMU_LAST=1`).  No other Blackwell card
has run any of this, and no card in confidential mode has.

<a id="qwen4-on-blackwell"></a>
**Qwen4-35B-A3B's fast mode.**  On an RTX PRO 4500 a prompt of Unsloth's UD-IQ4_XS file takes the same kernels as Qwen's two above, where its matrices have the same types, and:

- `k_fx_glu_iq4_si` (`moe_fast.inc`): gate, up and SiLU in one launch, on the file's IQ4_XS blocks.  Each 4-bit code is a place in a table of 16 weights.  `PRMT` looks up four at a time in two
  tables of eight.  These blocks have no minimum.
- `k_fx_q4_lgates`: the gates for the delta rule that goes 32 tokens at a time, from Qwen4's rows.
- Its two BF16 matrices, and the 80 in Q6_K, are read as the Q8_0 rows that exact mode has of them, made once at the start.  The BF16 products alone took 6 of the 114 ms of a prompt of 512 tokens before.

One token's experts take exact mode's kernel for the IQ4_XS rows (`k_x_gr_iq4xs`), then `k_fx_q4_act` for SiLU, and upstream's for the down matrix.

An RTX PRO 4500 takes all of this by itself, in fast mode, and exact mode starts there too.  Another Blackwell card and one in confidential mode refuse the model in both modes, because none has run it: `TIE_FAST=t` and
`TIE_EXACT=t` let it try.  Exact mode's kernels don't change.

Tokens a second on a g7.2xlarge (RTX PRO 4500, driver 595.112.13), December 28, 2026, with the engine by itself (`tieops`).  Ours are means of two medians, in exact mode one median, llama.cpp v1.2.0's
(`-ngl 99 -fa 1 -ot per_layer_token_embd=CPU`) of two runs of five.  Its readings of 512 tokens spread by 3%:

| | fast mode | fast mode with the older kernels | exact mode | llama.cpp | `-ub 2048` |
|---|---|---|---|---|---|
| reading 512 | 6,447 | 4,450 | 2,637 | 5,115 | 5,447 |
| reading 1,920 | 8,033 | 5,056 | 3,390 | 5,425 | 6,467 |
| writing | 150 | 141 | 103 ([116 since](#exact-writing-of-experts-on-blackwell)) | 145 | 147 |

With 130 tokens at once it read 3,081, with 256 4,868, and 2,379 and 3,476 with the older kernels.

Exact mode wrote the recorded tokens of the four questions.  Fast mode's KL divergence from it was at most 4.8e-02 after the questions.  While it wrote their answers, 65 tokens compared, it was above 5e-02 at two of them, 5.5e-02 and 6.2e-02.  At one,
the 15th of the long question's answer, it chose another token than exact mode; the comparison of that answer ends there.  With the older kernels it was up to 0.65.  After 96 pieces of a text, cut anywhere and without a chat format, the median was 6.2e-05 and the mean 0.11, and the first
choice was another one after 4, with the older kernels 7.1e-05, 0.12 and 2.  One token at a time, after 40 shorter pieces, the mean was 4.3e-03 and the largest 2.8e-02.  [Small roundings](QWEN4.md#on-an-nvidia-gpu) change this model's choice of experts
more than other models'.  Use exact mode where that matters.

The NVIDIA container has run the model there as well, that day, with this engine and v0.9.1's server: a chat, a stream and a function's call in fast mode and in exact mode, and the CPU engine's recorded answers in exact mode, 5 of 5.  It found the two files in its volume and checked them.  `make test-exact-gpu-moe120` has the new kernels on the emulator, `sh scripts/gpu/test_fast_lists.sh q4` whole prompts of a small file, and `make test-gpu-blackwell` checks which cards start with them.
A DGX Spark has `k_fx_glu_iq4_si` and `k_fx_q4g`, too, and read 1,682 tokens at 1,741 a second with them and at 881 without.  With long chunks and the newer kernels for its other matrices and attention it read them at 2,554.

*Past 2,048 tokens* the RTX PRO 4500 takes the kernels of the A10G, the L4 and the L40S for the indexer and the attention over the cells that it chooses ([above](#qwen4-on-sm86-ops-20-26-fast-mode)), with one written token's attention
in exact mode shared out among several CTAs, as on the L40S.  By itself the engine takes 32,768 tokens in both modes.  It had 21,939 MiB of the card in use in fast mode and 24,199 in exact mode.  Of ten numbers along a text of 32,618 tokens it had all ten right in both modes.

*The same bytes.*  On December 29, 2026, on a g7.2xlarge (driver 595.112.13), exact mode's logits after 2,051, 2,052, 2,100, 4,000, 8,000 and 32,000 tokens were the CPU engine's (ARM64, run for all six that day) and the L40S's.  So were they after 8,000 tokens in chunks of 512 and 4,000 in chunks of 100,
in a context of 8,192, and where the last 60 of 2,100 and the last 10 of 4,000 were read one at a time.

*Speed.*  Tokens a second on that machine, with the engine by itself in a context of 32,768: medians of four runs after the first, in fast mode of six at 8,000 and 32,000.  llama.cpp v1.2.0's are from the same day (`-ngl 99 -fa 1 -ot per_layer_token_embd=CPU`, three runs):

| | fast mode | exact mode | llama.cpp | `-ub 2048` |
|---|---|---|---|---|
| reading 512 | 6,135 | 2,579 | | |
| reading 1,920 | 7,629 | 3,285 | 5,288 | 5,607 |
| reading 4,000 | 7,049 | 3,149 | 5,344 | 6,026 |
| reading 8,000 | 6,760 | 3,044 | 5,277 | 6,131 |
| reading 32,000 | 6,411 | 2,922 | 5,038 | 6,001 |
| writing after 1,920 | 148 | 115 | 139 | |
| writing after 32,000 | 148 | 115 | 134 | |

The first prompt after a start is slower, because the token table comes from the disk then.

*Fast mode against exact mode.*  Along 6,000 tokens of a manual, 123 places compared, the mean KL divergence was 0.012 and the median 0.007, and the first choice was the same at 118.  From about 2,500 tokens on the mean was 0.010.

*In the container*, with this engine: `TIE_CTX_LEN` unset, it took 32,768 tokens in both modes.  In exact mode it gave the CPU engine's recorded answers, 5 of 5, and in both modes a chat, the same as a stream, and a function's call and what came of it.  A chat with a prompt of 29,105 tokens had
ten of ten numbers right in both modes.  Gemma 4 26B-A4B and Qwen3.5-35B-A3B did the same with this engine, without the long chat.

Drafts are in this build for the layer of Qwen4's files and of Qwen3.5's, 3.6's and 3.8's ([above](#drafting-on-sm86)).  Both have run on an RTX PRO 4500 ([speeds](QWEN4.md#drafting)).  In confidential mode the engine doesn't draft.

<a id="the-container-on-an-rtx-pro-4500"></a>
**The container on an RTX PRO 4500.**  On December 28, 2026 the NVIDIA container ran gpt-oss-20b (MXFP4), Qwen3.6-35B-A3B (UD-Q4_K_M) and Qwen3.5-35B-A3B (Q4_K_M) on a g7.2xlarge (driver 595.112.13, Docker 29.1.3, `--gpus all`), built from the commit 95eb616b: it downloaded the models at the first start, answered a chat, the same as a stream, and called a function and used its result, in fast mode.  Started again from the volume with `TIE_EXACT=1`, read-only and without capabilities, it did the same, and gave the CPU engine's recorded answers, 5 of 5 for each.
The context was 65,536 tokens for each, and none needed a setting of its own.

Gemma's fast mode against its exact mode, on chat answers and articles, one token at a time: a mean KL divergence of 0.003 and 0.007.  llama.cpp's float
logits are 0.002 and 0.007 from the exact ones there.

**Exact mode** starts for the architectures that have run in it on such a card,
`qwen3` (with the embedding and the reranking model) and `qwen35`, on an RTX PRO 4500 also Nemotron 3.5 Lightning, Gemma 4 26B-A4B and 12B, gpt-oss-20b, Qwen3.5-35B-A3B, Qwen3.6-35B-A3B and Qwen4-35B-A3B, and refuses
every other file (`p_x_k256` in `kernels/sm86/exact_args.inc`; `TIE_EXACT=t`
takes them all).  tie-exact/0.2 ran on one card, an RTX PRO 6000 Blackwell Server
Edition in an ordinary Google Cloud g4-standard-48, driver 610.43.02 (the open
kernel module), on December 23, 2026 ([what was compared](#tie-exact02-on-the-cards)).
Beside that table: the logits of both 4B files after prompts of 1, 9, 513 and 832
tokens, and of 600 read one at a time, were the CPU engine's bytes.  Two exact
programs side by side, Qwen3-4B and Qwen3.5-4B, 600 tokens each, made 201 runs,
none of them bad.

On December 25 Qwen3-4B and Qwen3.5-4B ran with tie-exact/0.2 on an RTX PRO 4500 Blackwell: after prompts of 1 to 5,000
tokens the older and the newer kernels wrote the same logits, byte for byte.  Qwen3-4B gave its five recorded answers with the older ones.  Qwen3.5-4B's logits
weren't compared with the CPU engine's that day.

What follows ran with tie-exact/0.1's kernels on an RTX PRO 4500 Blackwell.  With the GPU to itself, on Dec 22, Qwen3-4B's and Qwen3.5-4B's logits were the CPU
engine's bytes for prompts of 1, 9, 513 and 832 tokens and for 600 read one at a
time, and 64 greedy tokens gave the same text. With a second process on the
GPU, runs hang and some give wrong logits, with no Xid in the kernel log:

| two processes at once, on Dec 22 | pairs | runs that hung | runs with wrong output |
|---|---|---|---|
| exact Qwen3-4B and exact Qwen3.5-4B, 40 tokens each | 120 | 4 of 240 | 1 of 240 |
| the same, 600 tokens each | 20 | 2 of 40 | 1 of 40 |
| the same, 40 tokens, without the last row's and argmax's L1 invalidate | 120 | 3 of 240 | 1 of 240 |
| upstream's own SM120 engine, fast mode | 60 | 3 of 120 | 0 of 120 |

The wrong outputs in the table are Qwen3.5-4B's; a Qwen3-4B run had one earlier
that day. These runs had upstream's doorbell, through BAR0.

On December 23 the same two exact models ran side by side again, 600 tokens
each, with the doorbell in three forms (`NVRM120_DOORBELL`; the same card and
driver, one machine):

| doorbell | runs | bad runs |
|---|---|---|
| `bar0`: through BAR0, upstream's | 131 | 9 |
| `bar1`: through BAR1, what the build uses | 202 | 0 |
| `read`: through BAR0, after a read through BAR1 | 101 | 0 |

In the `bar0` runs at least 12 launches or copies stalled.  11 of them were looked
at while they waited: six on the copy queue while a model loaded, five on the
compute queue between tokens. Each time the end pointer in GPU memory was the
one written, one piece of work was missing, and its doorbell rung once more
brought the answer. (A watcher rang for the six, and one of those runs then
ended right, so 9 is a low count.) The four of the nine bad
runs with wrong tokens were such stalls too: `tieops` gave up on the step after
30 s and wrote on. It ends with status 5 now. Whether the wrong outputs of
December 22 were the same is not known, and neither is whether the doorbell came
before the pointer or was lost. The queue entries, the pointer and the launch
descriptors reach the GPU through BAR1; from Hopper on NVIDIA's driver and its
clients ring through BAR1 too, or flush it first.

On the RTX PRO 6000, the same day, upstream's own engine (bd20cdf, fast mode) ran in
pairs, `asm-llm-gpu` with Qwen3-4B beside `qwen35` with Qwen3.5-4B, 600 tokens each:

| its doorbell | runs | runs that hung | runs with other text |
|---|---|---|---|
| through BAR0, as it is | 198 | 10 | 0 |
| through BAR1 | 163 | 0 | 0 |

Not run: two of our programs in fast mode or two containers with the BAR1 doorbell, and
two programs with other prompt lengths. Give the card to one program.

`tests/exact/gpu/share_test.py --keep-going` is the test. On an SM120 build
`tieops` says where its compute queue stood when nothing came for 30 s, and
whether a second ring helped; a copy that never ends has no such limit.

#### Confidential mode

`tieops` does not start on a card in confidential mode. Tried on an RTX PRO 6000
Blackwell in a Google Cloud Confidential VM (driver 595.112.07), Dec 23, 2026:

| what was tried | where it stopped |
|---|---|
| `tieops` as it is | `gpu_init` step 10: mapping the 3 MiB of GPU memory with the work queues to the CPU, status 0x56 (not supported). The driver logs "BAR1 mapping to CPR vidmem not supported" |
| work queues in system memory, asked for as unprotected | the compute channel and compute class are given; the copy engine's class is not, status 0x40 (invalid state) |
| the same with the copy channel asked for as a confidential one | the copy channel is not given, status 0x1 |
| the same with no copy channel | everything is given, but the first submission to the compute channel never completes, and the GPU has to be reset |

The last three are changed builds, not run on a card without confidential mode.
By the comments in NVIDIA's kernel driver, the hardware keeps the work queues of
every channel but the security engine's in protected GPU memory in this mode, and
what crosses to it is encrypted. A Go program that
owns the card and runs `tieops` does start work under these rules, and Qwen3-4B
gave the right answers that way ([GPU-CC.md](GPU-CC.md#the-engine-on-a-card)).

Off a GPU: `tests/exact/gpu/audit_sm120.py` (upstream's SM120 latency and
scoreboard checks on the pack's kernels; needs nvdisasm) and
`scripts/gpu/trace/link120.sh` with `cmp.py` (launch streams against sm86's).

### The SM90 build (Hopper)

For NVIDIA's H100 and H200.  **An H100 has run it, and not all of it is proven.**  On December 29, 2026, with [the card job](#trying-it-on-a-card) all 15,100 launches of the small Qwen3 models wrote the
right bytes, in short and long prompts.  Of a small Qwen3.5 model 72 of 257 did, from
`k_x_gate35` on the others didn't: [binary64](#binary64-on-hopper).  With the repair Qwen3.5-4B gave the CPU engine's tokens and log-probabilities on December 30, on an H100 in [confidential
mode](GPU-CC.md#hopper-h100-and-h200).  The card job hasn't run again.  So the containers that we ship don't have it: they refuse such a
GPU and say why, with `TIE_HOPPER=t` too.  `HOPPER=1 sh scripts/gpu/vfio.sh nvidia-linux` builds the engine with it, for a
test, and `TIE_HOPPER=t` starts that one.  With `BM_FAMFLAGS=-DHOPPER_START` beside it the engine needs no switch, as in a container that somebody just runs
(`HOPPER=1 BM_FAMFLAGS=-DHOPPER_START WEIGHTS=FILE sh scripts/gpu/container.sh nvidia-linux TAG`): for a test, too, and the release's check stops it as well.  Its answers are unproven until all of it passes
[the card job](#trying-it-on-a-card) below.  A release's check (`scripts/gpu/check_container.py`) stops a container that has it.

`scripts/gpu/ops_sm90.sh` builds the SM120 pack once more, from the same sources, with `-DSASS_SM90` on top.  The result
is `build/gpu/ops_sm90/tieops`, a Linux test program, and `tops.blob`, with `HOPPER=1` one more pack in `tie-gpu`
(`PACK_SM90`).  `gpu/bm/linux/family.asm` asks the driver for the chip's architecture (`gpu_arch`, `linux/arch.asm`) when a
GPU has none of the compute classes that the other packs use.

**What the driver calls it**, read in NVIDIA's sources, not seen on a card:

| | Hopper | where it stands |
|---|---|---|
| compute class | CBC0 | [class list](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/620.85.02/src/nvidia/generated/g_gpu_class_list.c), GH100 |
| copy class | C8B5 | the same |
| channel | C56F (C86F is there too) | the same |
| doorbell page | C661, through BAR1 as on Blackwell | the same |
| launch descriptor | QMD v04_00, 384 bytes (v03_00 is defined too) | [clcbc0qmd.h](https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/compute/clcbc0qmd.h) |
| shader model | 9.0 | [ctrl2080gr.h](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/620.85.02/src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gr.h) |
| architecture | 0x180 | [ctrl2080mc.h](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/620.85.02/src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080mc.h) |
| registers, shared memory | 65,536 registers a core, up to 255 a thread; up to 227 KB of shared memory a block | [tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) |

The classes are the same in the open drivers 535.309.01, 550.163.01, 570.211.01, 580.196.11, 595.112.13, 610.57.04 and
620.85.02.  By their structures, 550 and later should work.  535 doesn't: its call that maps memory for the GPU
(`UVM_MAP_EXTERNAL_ALLOCATION`) has a shorter structure than the one we send.  80 GB of memory needs nothing new: a
Blackwell card with 96 GB goes the same way, in pages of 2 MiB.

**What differs from SM120.**  Code for SM86 doesn't run on Hopper as it is, and Blackwell's nearly does:

- `scripts/gpu/sass_sm90.py` edits the build's copy of the kernels, and stops if a line isn't the one it knows.  The zero
  uniform register is 63, not 255.  The atomic counter has another form.  There is no 256-bit load.
- Blackwell's hints for its L2 cache are plain loads and stores here.  What they would do on Hopper isn't known, so a
  prompt may be slower than it could be.
- `encoders/qmd3.asm` writes QMD v04 from the table `qmd_v4_table.inc`, which `scripts/gpu/qmd_v4_table.py` makes from
  NVIDIA's header.
- The register limit is Blackwell's, two registers of the card's own a thread included.  NVIDIA's compiler counts them for
  Hopper the same way.
- The timing between instructions is Blackwell's.  On December 30, 2026, we had NVIDIA's compiler (`ptxas` 13.5.79) schedule 50 kinds of instructions, each with three to seven kinds of readers, for SM86, Hopper and
  Blackwell: the pack's, but for barriers, cache instructions, stores, the wider loads and `HMMA` in TF32.  Where the two differ in who waits by a scoreboard it's binary64 alone, and no reader has to come later on Hopper than on Blackwell but
  for that.

<a id="binary64-on-hopper"></a>**Binary64 on Hopper.**  `DMUL`, `DADD` and `DFMA` set a scoreboard on the A10G, L4, L40S and Blackwell cards, and what reads the result waits for it.  An H100
does them in a pipe of fixed length, and NVIDIA's compiler gives them no scoreboard there: the reader comes 7 cycles later, 8 if it computes in binary64 too, and 10 for all else.  Ours came after 4,
and read what stood in the register before.  `XDF` (`exact_moe.inc`) puts 10 cycles behind each of them in this build.  `FRND.F64` and `F2F` keep their scoreboards.  The emulator knows the rule (`XEMU_ARCH=sm90`)
and stops at the old kernels.  An H100 ran the new ones on December 30, 2026.

| model (Q4_K_M) | built with `HOPPER=1`, and `TIE_HOPPER=t` |
|---|---|
| dense Qwen3 and Qwen3.5 | start, in fast and exact mode |
| all others | as on a Blackwell card that hasn't run them ([above](#the-sm120-build-blackwell)); not checked for Hopper, but that the engine refuses Qwen3.5-35B-A3B's kind in exact mode |

**What was checked without a card:**

- `make test-gpu-hopper`: every kernel is Blackwell's, instruction by instruction, but for the forms above.  Every form is one
  that Hopper has.  Each launch descriptor of a small Qwen3 file has its values in NVIDIA's fields for v04.  The
  container's engine refuses the GPU without the switch, and with it makes the launches that `tieops` makes.
- `make test-exact-gpu-hopper`: small Qwen3 and Qwen3.5 files on the emulator, which reads Hopper's own bytes here.  Exact
  mode's logits are the CPU engine's, byte for byte.  Qwen3's fast mode is as near to them as on SM86.
- The checks for registers that are read too early (`audit_sm120.py`) find the same in this pack as in Blackwell's.
- NVIDIA's disassembler (`nvdisasm` 13.5.76, `-b SM90`) reads each instruction of the pack, some 314,000, as a form of
  Hopper's.  It found one that our emulator had let pass, the atomic counter's.  `ptxas` 13.5.79 made the small programs for the
  distances and the register counts.  Both are NVIDIA's, under the CUDA licence.  They ran on a build machine as checking
  tools, and nothing of theirs is in this repository or in our images.

The emulator is our reading of NVIDIA's documents and compiler.  It can't show what the hardware does with a launch, how
long an instruction really takes, or how fast anything is.  Not covered at all: MIG, more than one GPU, NVLink, confidential
mode ([what ran there](GPU-CC.md#hopper-h100-and-h200)) and an H200's larger memory.

#### Trying it on a card

After `HOPPER=1 sh scripts/gpu/vfio.sh nvidia-linux`, `python3 scripts/gpu/hopper_card.py` writes one file, `build/gpu/hopper-card.pyz`.  It needs an x86-64 Linux machine with an H100
or H200, NVIDIA's driver from 550 on and Python 3.8.  No root, no CUDA, no container:

```
python3 hopper-card.pyz                  # everything; it stops itself before 20 minutes
python3 hopper-card.pyz --model FILE     # with Qwen3-4B-Q4_K_M.gguf already there (2.5 GB, else from Hugging Face)
python3 hopper-card.pyz --no-model       # the kernels alone, no download
```

It starts with one launch.  Then it plays three small models launch by launch and compares every byte that comes back.
After that Qwen3-4B has to give its five recorded answers in exact mode, and the speed of both modes is measured.  At the
first launch without an answer it stops, and says which kernel it was.  At the end there is one file to send back,
`hopper-card-DATE.tgz`, with the logs, the card's name and the driver's version, and without host name, address or serial number.

`--rehearse` builds the same file for a machine without a card: a stand-in takes the launches, reads the descriptors at the
bits of NVIDIA's header, and runs the kernels on the emulator (`gpu/hopper/tests/`).  It can also refuse QMD v04, leave a
launch without an answer or change one bit, to see that the job notices.

## Backends

What an encoder gives the runtime (NVIDIA: `encoders/qmd3.asm`; it uploads
the code images the pack lists, `pack_images`: the dense image, the pack's
own exact kernels and upstream's qwen35 kernels):

| call | does |
|---|---|
| `enc_init(staging)` | the control page and the launch-slot pool |
| `enc_upload_code()` | the code images to device memory; `enc_kernel_va(cpu address)` -> device address |
| `enc_reset()` | the persistent graphs recorded again from the pool's start |
| `enc_begin(graph, kind, dynamic)` | a graph: persistent (decode, kept) or dynamic (a chunk, rewritten per run) |
| `enc_slot(n)` | n launch slots (descriptor + constant bank) of the graph |
| `ops_qmd` / `ops_qmd_x` | a slot's descriptor for a kernel (registers, shared memory, threads, carveout, prefetch) |
| `enc_end()` | the graph closed: launches chained in order, the tail signals completion |
| `enc_submit(graph)` / `enc_run(graph)` | one submit (caches invalidated as the graph needs; after a wait for idle when a segment of it is in flight); `enc_run` also waits |
| `enc_maybe_split()` | (called after each recorded row) a dynamic graph's first launches go to the GPU as a segment of their own |
| `enc_flush()` | every cache invalidated after code uploads |

and the family adapter (`bm_env`): allocate (VRAM, system, CPU-mapped),
copy, submit, wait, fill a launch descriptor, free VRAM. A pack's argument
writers are the only code that knows a kernel's constant-bank layout; the
encoder knows only descriptors and chains.

A new GPU family is a new adapter and, if its ISA differs,
a new pack; a new backend (Metal) is a new encoder, pack and host, and runs
the same programs.

## The gfx11 backend (AMD RDNA3)

The same runtime, programs and host as sm86 with an AMD encoder and pack, for
the Radeon PRO V710 (Navi 32, gfx1101: Azure NVads V710 v5) and gfx1100. Its
kernels are written in NASM: nothing from LLVM or C is in the build.

| piece | file | does |
|---|---|---|
| instruction forms | `kernels/gfx11/isa.inc`, `isa_ops.inc` (generated by `tools/gen_isa.py`) | macros that emit gfx11 machine code (SOP*, SMEM, VOP1/2/3/3P/C, DPP16, VOP3 DPP, DS, GLOBAL, WMMA, VOPD dual issue), each recording itself for the checker under `-DISA_LIST`; `KD` / `KEND`: a 64-byte kernel descriptor (RSRC1 FLOAT_MODE 0xF0: f32 denormals kept, wave32) and the code 256-aligned |
| exact math | `kernels/gfx11/kmath.inc` | correctly rounded division and square root (LLVM's `v_div_scale` / `v_div_fmas` / `v_div_fixup` and correct-sqrt sequences), the contract's exp polynomial, the quantizer's max tree, codes and block sums |
| kernels | `kernels/gfx11/k_*.inc` (`kernels.inc`) | quant, norm (and norm with the reader's FMT_Q8E), GEMVs for Q8_0 / Q4_K / Q6_K rows, WMMA prompt GEMMs for Q8_0 / Q4_K rows (and Q6_K rows in fast mode), fast mode's 64 x 128 WMMA prompt GEMMs for Q8_0 / Q4_K / Q6_K rows (`k_mm_f.inc`; Q8_0 and Q4_K in llama.cpp's MMQ structure, `k_mm_l.inc`), SwiGLU (and with FMT_Q8E), argmax (two launches), copy, embedding (Q8_0 / Q4_K / Q6_K, and the load-time Q8_0 prompt rows), q/k norm + RoPE + KV store, attention (chunks of 512 and the merge; a decode step split across workgroups; fast mode's prompt chunks on WMMA, `k_attn_f.inc`) |
| pack | `kernels/gfx11/ops_pack.asm` | the rows (dense family, Qwen3), the device layouts (the GGUF blocks with the codes first: Q4_K rows are the K/2 code bytes, then the 16-byte headers; Q6_K the ql, qh, scale and d planes), the argument writers, the hooks (`pack_forms_alloc`: FMT_Q8E rows and the attention partials; `pack_derive_alt`: exact mode's Q8_0 prompt rows for Q6_K matrices and for Q4_K q/k beside a Q6_K v) |
| encoder | `runtime/ops/encoders/pm4.asm` | a graph is one PM4 indirect buffer: per launch SET_SH_REG (program, RSRC1-3, threads, kernel argument pointer in user SGPRs 0-1), DISPATCH_DIRECT, then CS_PARTIAL_FLUSH and ACQUIRE_MEM (K$, V$, GL1 invalidated) unless the next launch is independent; the tail a RELEASE_MEM of the graph's sequence number. `TIE_PROF`: after every launch a CS partial flush and an end-of-pipe RELEASE_MEM of the GPU's timestamp (100 MHz) to the launch's stamp, the records qmd3's (`scripts/gpu/prof.py`) |
| driver interface | `gpu/bm/amd/gpu_if.inc` | the five calls a driver gives (`gpu_init`, `gpu_alloc`, `gpu_dma_copy`, `gpu_submit_compute`: one INDIRECT_BUFFER on the compute queue, `gpu_wait_u64`) and what the kernels assume of the queue |
| build | `scripts/gpu/ops_gfx11.sh` | `build/gpu/ops_gfx11/tieops-null` (no GPU: `null...` commands), `tieops` with `DRIVER_OBJ=`, `tops.blob` |

The rows are `PM_FAST | PM_EXACT` (`GROW`): on the V710 through TIE's own driver
they gave the CPU engine's exact logits byte for byte ("On the GPU"
below, and "tie-exact/0.2 on the cards"). No card has run the gfx10 and gfx12
packs: there the embedding rows' predicate (`p_ran32`, `p_ran256`, which
gfx10's `tools/pack.py` adds) refuses exact mode with a reason, but
under `TIE_EXACT=t` and in a build with `GFX_EXACT=1`. Fast mode differs from exact only in the KV
cache (fp16) and in the prompt rows: exact mode's prompts read the Q8_0
rows `pack_derive_alt` made (Q6_K matrices; Q4_K q/k beside a Q6_K v),
fast mode the file's, with the one fast-only row (`FROW`): the Q6_K
prompt GEMM `k_mm_q6k`, which keeps the Q6_K GEMV's steps, so a fast
prompt's Q6_K products are the decode step's bytes, and for chunks of 64
tokens or more the 64 x 128 GEMMs `k_mm_*f` ("Fast mode's prompt GEMMs on
llama.cpp's tile" below). sm86's fast mode
reads Q6_K prompts the same way (its IMMA GEMM on the repacked Q6_K
rows); exact mode's Q8_0 prompt rows stay exact mode's.

**Qwen3.5, dense files, and drafts with their own layer.**  A V710 has run them ([results](GPU-AMD.md#qwen35-on-the-v710)).  The 27B's shape
has run on the emulator only.  gfx10 and gfx12 have no rows for them.

- Kernels: `k_q35.inc` (`ssm_alpha` and `ssm_beta`, the convolution, the state, the gate, the gated norm, RoPE) and `k_attn35.inc` (gated
  attention; a written token's is split over workgroups, two launches).  The contract's steps in binary64 are in `kmath64.inc`.
- Rows and argument writers: `q35_rows.inc`, `q35_args.inc`.  A Q5_K matrix becomes Q8_0 rows when the file is loaded, on the CPU (`cv_q5k`).  In exact mode the Q6_K
  matrices, and a Q4_K embedding or output matrix, are read as Q8_0 rows that the GPU makes at load.  Gate and up with their SwiGLU are
  two launches, because the pack has no `ffn_glu` row (`prog.asm` `rec_glu`).
- Drafts (`TIE_DRAFT=1`, [above](#drafting-on-sm86)): `ops_gfx11.sh` builds with `OPS_MTP`.  The launches of a pass's tokens go side by
  side, launch j of every token before launch j + 1 of any.  `conv_l2` and `delta` go token by token, with the state's copy between them (`pm4.asm` `enc_end_lanes`).
- `make test-gfx11-q35` runs small files with the types of Qwen3.5-4B, of a Q4_K_S file and of Qwen3.8-27B: exact mode gives the CPU engine's
  bytes (the first 256 scores of each step), and with drafts, right and wrong ones, each token has the bytes it has without, in both modes.

How the kernels keep the contract (docs/EXACT.md), wave32:

- Matrix-vector products: eight lanes a row; the integer totals of a
  32-block by `v_dot4_i32_iu8` (Q4_K and Q6_K codes unsigned, activations
  signed), the four residue chains `F[b mod 4]` (and `G` for Q4_K) in fixed
  lanes, the other blocks' terms moved in by DPP, the final tree by
  quad_perm. Grid y: the token (a chunk's rows, or a few tokens).
- Prompt GEMMs (`k_mm_q80`, `k_mm_q4k`, and fast mode's `k_mm_q6k`): a workgroup per 32 rows x 32
  tokens, four waves; wave p runs the blocks `b = p (mod 4)` in order, so it
  holds chain `F[p]` of every (row, token) of the tile. A block's totals by
  two `v_wmma_i32_16x16x16_iu8` (A: the activations, B: the weights; the
  accumulator cleared each block, so the total is exact); a row's scale is
  per lane and a token's `xs` per VGPR, given by DPP row_share. The chains
  meet in LDS and the contract's tree sums them. Taken for B >= 8 tokens
  (`p_mm*`); fewer tokens take the GEMVs. `k_mm_q6k` runs the Q6_K
  GEMV's integer steps per block (each 16-weight half by a WMMA from a
  cleared accumulator, codes as `4 (code - 32)`, `T_b = (sc0 D0 + sc1
  D1) >> 2`), its loads a block ahead (two operand sets). The grid's x
  is the token tile.
- Norm, quant, softmax, SwiGLU, the attention merge: the contract's trees
  by DPP row_xmask / row_share and `v_permlanex16_b32`; division and square
  root correctly rounded; exp the contract's polynomial.

### Checks without a GPU

    make test-gfx11-isa        # every form and kernel against llvm-mc, gfx1100 and gfx1101
    make test-gfx11-kernels    # each kernel on the emulator against tests/exact/ref
    make test-gfx11-programs   # tieops + blob build, cases through the runner and PM4, replayed
    make test-gfx11-prompts    # exact prompts (1, 3, 5 in chunks of 4, 9 tokens) through tieops on cosim.py against the CPU engine
    make test-gfx-hazards      # every gfx11 and gfx10 kernel through LLVM's hazard recognizer (LLVM 20 or newer)
    make test-gfx-waits        # every way through every gfx11, gfx10 and gfx12 kernel: no register is touched while a load into it is in flight

`tests/emu.py` is a wave32 emulator of the forms the kernels use, with
audits (a VMEM / LGKM result read before its `s_waitcnt`, LDS read before
the barrier, out-of-bounds addresses, and on gfx11 a transcendental's result
read by a VALU too soon after it without `s_waitcnt_depctr`: LLVM's
VALUTransUseHazard). `tests/test_kernels.py` runs each
kernel's cases (tails, ADD forms, several tokens) in both wave orders and
again with `v_rcp_f32` / `v_sqrt_f32` perturbed by an ulp (the division and
square root must not depend on them), and compares byte for byte with the
exact reference (`tests/ref.py` on `tests/exact/ref/exact_ref.c`).

A whole model on the emulated GPU: `tests/hw/fakeamd.asm` assembled with
`-DCOSIM` (`build/gpu/g11run/emuamd.o`, `scripts/gpu/g11run.sh`) is a
`gpu_*` driver whose submits go to `tests/hw/cosim.py`, which decodes each
IB as the CP reads it, runs its launches on the emulator and hands the
memory back; `tieops` linked with it (`DRIVER_OBJ=build/gpu/g11run/emuamd.o
sh scripts/gpu/ops_gfx11.sh`) runs every host path, row, argument writer,
the encoder and the kernels:

    cd SCRATCH && TIE_MAX_SEQ=64 TIE_EXACT=t TIE_DUMP_LOGITS=x.f32 \
        python3 .../tests/hw/cosim.py -- .../build/gpu/ops_gfx11/tieops synth-g4-mix.gguf ids IDS 2
    asm-llm -m synth-g4-mix.gguf --tokens ID,ID,... -n 1 --dump-logits cpu.f32

On December 17, 2026 (`aarch64/tests/gen_gguf.py`'s files, a 16-token
prompt, `TIE_EXACT=t`): `synth-g4-mix.gguf` (a Q4_K_M file's types: Q4_K,
Q6_K `attn_v` / `ffn_down` in one layer, a tied Q6_K head) gives the arm64
CPU engine's exact logits, all 151,936 of them byte for byte (md5 `3cf6d8c7`),
through the prompt GEMMs, the Q8_0 prompt rows made on the emulated GPU at
load, attention over the chunk and the Q6_K head; `synth-g2-q4k`,
`synth-g3-q6k` and `synth-u3-q6k` (an untied Q6_K head) the same in the
first 2,048 logits
(`cosim.py --max-groups 64`: the head's first 64 workgroups). Fast mode
gives the same top token. `--dump DIR` keeps what every launch's
arguments point at, and `tests/hw/fwd_ref.py MODEL IDS --dump DIR` the
reference's steps, to find the first launch that leaves the contract (how
the attention's query stride was found).

A one-token prompt: in exact mode the runtime runs it as a B = 1 chunk
graph where the pack says (`pack_tail_batch`; the gfx11 pack always does),
so its matrix products read the Q8_0 prompt rows (`wsel`, `ops_many`; at
B = 1 the GEMVs, `k_mv_q80`), as the CPU engines read a one-token prompt.
Before that change (December 17, 2026; the runtime's, shared with sm86) a
one-token call was a decode step, which reads a layer's Q6_K matrices as
the file has them. On `synth-g4-mix`, one-token prompt 1313, `TIE_EXACT=1`,
the head's first 2,048 logits on the emulated GPU: the arm64 CPU engine's
`d4f8ab84` byte for byte; with the decode step (the gfx11 branch before
the change), `2271d244`, all 2,048 different. `make test-gfx11-prompts`
runs this case and the other prompts the runtime treats apart, as
`test-exact-gpu-prompts` does for sm86 (`scripts/gpu/exact_prompts.sh
--cosim`; GPU workflow, job `gfx11`): three tokens (`ec111ae0`), five in
chunks of four (a one-token tail, `f3fdbef0`) and nine (`0034c918`), the
CPU engine's bytes.

### Mixtures of experts on gfx11

`moe_rows.inc`, `moe_args.inc`: `OP_MOE_ROUTE`, `OP_MOE_GLU` and `OP_GATE_ADD` for the
Qwen mixtures (docs/EXACT.md, "Experts").  A V710 has run Qwen3.6-35B-A3B with them
([results](GPU-AMD.md#qwen35-on-the-v710)).

- **Weights.** The experts' stacks (`perm experts` in `families/qwen35moe.asm`)
  have layouts of their own (`moe_layouts.inc`): the file's bits, codes first, on
  rows of 16 bytes, not 256, since a down matrix's rows are 512 values
  long. Nothing is widened at load: exact mode's Q8_0 rows of a Q5_K or Q6_K
  matrix are made in the product, a lane a row (`moe_wide.inc`).
- **The router:** `k_dot35`, then `k_moe_route`, a wave a token. It writes a
  token's routes by ascending id, the order of the contract's sum.
- **A token, or a few:** a launch each for gate and up (`k_moe_gv_*`, grid z the
  token, y its route), for `silu(gate) up` in 8 bits (`k_swiglu`), for down, and for the
  sum (`k_moe_sum`).
- **A chunk whose experts have two routes each or more, if all are taken
  alike** (`p_moe_lists`): `k_moe_lists` sorts the routes by expert into tiles of 32, and
  `k_moe_mm_*` multiplies a tile with 32 of its expert's rows by WMMA. These are
  `k_mm_*`'s bodies (`mm_body.inc`), as `k_moe_gv_*` are `k_mv_*`'s (`mv_body.inc`).
- **Fast mode** takes the same rows, but reads Q5_K and Q6_K as the file has them
  (`moe_args.inc`, `moe_kernels`).
- The logits, `h` and the lists lie in the attention's scratch (`OC_KQ_FX`).

`tests/test_moe.py` (part of `make test-gfx11-kernels`) holds each kernel, and the
whole chain, against `tests/exact/ref/model.py`. `make test-gfx11-moe` runs whole
small files through `tieops` on the emulator against the CPU engine: prompts of
1 to 40 tokens, written tokens, and the layer that guesses.

### On the GPU

`tests/hw/g11run.asm` runs the kernel cases (`test_kernels.py --write DIR`)
through the PM4 encoder on a driver's `gpu_*` calls and checks every
expected byte (`scripts/gpu/g11run.sh` with `DRIVER_OBJ=`). What only a GPU
can settle: the WMMA operand and result layouts and the DPP / permlane lane
maps as the emulator models them; `v_div_scale` / `v_div_fmas` at the
edges; the hazards the ISA leaves to software (`s_nop` after VALU writes of
SGPRs read by VMEM, WMMA dependencies); the PM4 packets' fields (LDS_SIZE,
the ACQUIRE_MEM GCR bits); and speed.

On December 17, 2026, on an Azure NVads V710 v5 (Standard_NV24ads_V710_v5,
the whole Radeon PRO V710, gfx1101) through TIE's own VF driver
(`gpu/vfio/amd/gpu_amdvf.asm`, docs/GPU-AMD.md; `make amdvf-ops` links
`g11run` and `tieops` with it), before the rows were promoted
(`TIE_EXACT=t`, the same rows):

| check | result |
|---|---|
| `g11run` on `test_kernels.py --write`'s 45 cases (quant, norm, the Q8_0 / Q4_K / Q6_K GEMVs and ADD forms, the WMMA prompt GEMMs, SwiGLU, argmax, copy, embedding, RoPE, attention split and not) | 45 passed, 0 failed |
| `synth-g4-mix.gguf`, the 16-token prompt above, all 151,936 logits | md5 `3cf6d8c7...`, the CPU engine's |
| Qwen3-4B Q4_K_M, the same 16 ids | md5 `06da22c5...`, the CPU engine's |
| Qwen3-4B Q8_0 | md5 `40724f93...`, the CPU engine's |
| Qwen3-8B Q4_K_M | md5 `04aeb62e...`, the CPU engine's |

After the promotion, `TIE_EXACT=1` (exact rows only) on another NV24, with
the 16 ids and with 600 ids (prefill crosses the attention's 512-token
chunk):

| model | 16 ids | 600 ids |
|---|---|---|
| synth-g4-mix | `3cf6d8c7...`, the CPU's | not comparable: the file's context is 512 and the CPU engine stops its prompt there |
| Qwen3-4B Q4_K_M | `06da22c5...`, the CPU's | `027db1c2...`, the CPU's |
| Qwen3-4B Q8_0 | `40724f93...`, the CPU's | `78a0415e...`, the CPU's |
| Qwen3-8B Q4_K_M | `04aeb62e...`, the CPU's | `df7b653c...`, the CPU's |

The 600-token exact prompts take 0.62 s, 0.68 s and 1.13 s on the GPU
against 2.62 s, 1.46 s and 2.41 s on the 24-thread CPU engine.

Speed (`tieops MODEL lbench 512 128`, fast mode) against llama.cpp on the
same V710 (session 1's bar):

| model | prompt, 512 tokens | decode, 128 tokens | llama.cpp pp512 / tg128 |
|---|---|---|---|
| Qwen3-4B Q4_K_M | 627 tok/s | 97.3 tok/s | 3252 / 103.0 |
| Qwen3-4B Q8_0 | 1065 tok/s | 72.2 tok/s | 3326 / 71.4 |
| Qwen3-8B Q4_K_M | 318 tok/s | 48.1 tok/s | 1763 / 63.2 |

Load (weights through the driver's BAR0 into VRAM, the op runtime's
staging copied by the GPU): 0.38 s, 0.61 s and 0.64 s. Decode is at the bar
for the 4B files; the 8B file's GEMVs reach ~225 GB/s where upstream's
gfx1100 engine reaches ~275 on the same driver, and the prompts are 3-5x
short of llama.cpp (no Q6_K prompt GEMM in fast mode, the WMMA GEMMs and
prefill attention untuned). "Speed work" below has what changed since.

### Speed work (December 17, 2026, sessions 9 and 10)

`TIE_PROF` (the PM4 encoder's launch profile) showed where the time went:
a 512-token chunk of Qwen3-4B Q4_K_M was 813 ms, most of it the Q6_K
products read by the GEMV once per token; a Qwen3-8B decode step's GEMVs
read at about 256 GB/s. What changed, and fast mode against fork main
342dccac on the same NV24 host (session 10; `rdna-run/s10`), lbench 512 /
128:

| model | prompt, 512 tokens: before / after | decode, 128 tokens: before / after | llama.cpp pp512 / tg128 |
|---|---|---|---|
| Qwen3-4B Q4_K_M | 602 / 1,023 tok/s (850 / 501 ms) | 97.8 / 98.2 tok/s | 3252 / 103.0 |
| Qwen3-4B Q8_0 | 1,024 / 1,026 tok/s | 71.2 / 72.2 tok/s | 3326 / 71.4 |
| Qwen3-8B Q4_K_M | 306 / 529 tok/s (1,673 / 968 ms) | 48.9 / 50.6 tok/s | 1763 / 63.2 |

- The Q6_K prompt GEMM `k_mm_q6k` (fast mode's `FROW`, the GEMV's steps)
  in place of 512 GEMV passes: session 9 measured it alone, 813 to 487 ms
  (Qwen3-4B) and 1,594 to 968 ms (Qwen3-8B); its operand loads now run
  a block ahead (two operand sets), Qwen3-4B's Q6_K GEMMs 127 to 114 ms.
- The prompt GEMMs' grid has the token tiles first (x), so the workgroups
  on the GPU at one time share a row tile; on the V710 the order made
  no difference (row tiles first / token tiles first, the GEMMs below
  that were not kept: Q4_K 336 / 339 ms, Q8_0 445 / 441 ms).
- The decode GEMVs ask for a row's four super-blocks at once (Q4_K: its
  512 code bytes; Q6_K: ql, then qh): Qwen3-8B's 12.5 and 4.9 ms a step,
  269 and 268 GB/s (session 9: 13.1 and 5.3 ms).
- The norm's loads 32 blocks at a time (a decode step's norm is one
  workgroup): Qwen3-8B 1.15 to 0.75 ms a step.
- Prefill attention: a fp16 K row's 16 loads at once, f32 two 32-dim
  chunks in flight, and 32 V rows a step for `o`: 63 to 60-63 ms a chunk
  (within the runs' spread).

Tried and not kept (session 10, the same host): the Q4_K and Q8_0 GEMMs
with two operand sets a block ahead were slower (Q4_K 299 to 339 ms,
VGPRs 192 to 232 even with the combine in 16 KiB of LDS; Q8_0 412 to
441 ms); the GEMVs with a rotating four-deep pipeline were slower (6.68
to 6.88 ms, Qwen3-4B Q4_K); eight super-blocks a loop gave nothing.

Every result keeps exact mode: the changed kernels run the same steps
in the same order (the kernel cases pass byte for byte on the emulator
and through TIE's driver on the V710), and `TIE_EXACT=1` gives the CPU
engine's bytes on Qwen3-4B Q4_K_M, Q8_0 and Qwen3-8B Q4_K_M with 16 and
600 ids (`5e2e2380` / `027db1c2`, `c44f2032` / `78a0415e`, `d921a584` /
`df7b653c`; the 600-id md5s are the table's above). Fast mode's prompt
logits are fork main's bytes (Qwen3-4B and 8B Q4_K_M, 16 and 600 ids:
`64edc8c2`, `e68336cf`, `a7296d54`, `fd45af81`).

Where the time goes now (`TIE_PROF`): a Qwen3-4B Q4_K_M chunk (506 ms)
is the Q4_K GEMMs 303 ms, the Q6_K GEMMs 114 ms, attention 63 ms,
SwiGLU 14 ms; Qwen3-4B Q8_0 (505 ms) the Q8_0 GEMMs 412 ms; Qwen3-8B
(978 ms) 621, 254 and 66 ms. The GEMMs reach about 4.5 TMAC/s (int8),
a fraction of WMMA's rate; neither the grid order nor running the loads
ahead moved them; session 11 found their loads bound them (below). A Qwen3-8B
decode step (19.1 ms profiled, 19.7 ms a token unprofiled) is the
GEMVs' 17.4 ms; upstream's gfx1100 Q4_K GEMV reads 336.6 GB/s on TIE's
driver (32768 x 4096, session 9), so its row layout (a wave's 32 lanes
over 512 contiguous bytes of one row) is the next thing to try there.

### Against llama.cpp's prompt kernels (the gap)

llama.cpp 3f4c934 (the build of the bar: `rdna-run/s1/06-bench`) on
gfx1101, read from `ggml/src/ggml-cuda` (`mmq.cu`
`ggml_cuda_should_use_mmq`, `mmq.cuh`, `mmq-config-rdna3.cuh`,
`mmq-load-tiles.cuh`, `mmq-vec-dot.cuh`, `quantize.cu`, `fattn.cu`),
against TIE's gfx11 kernels of the table above. Bytes a MAC are the bytes
a workgroup reads from memory (L2 and below) for its multiply-adds;
TIE's times are `TIE_PROF`'s for a 512-token chunk (session 10),
llama.cpp's the whole pp512 (FA on; per-kernel times are to be measured).

| | TIE gfx11 (amdp3 b29d1312) | llama.cpp 3f4c934, RDNA3 |
|---|---|---|
| Q4_K GEMM | `k_mm_q4k`: 32 rows x 32 tokens a workgroup, 128 threads; wave p takes the sub-blocks j = p (mod 4) of the whole tile (the exact chains), its operands from memory straight to VGPRs; LDS (32 KiB) only for the four chains' final sum; 192 VGPRs, at most 4 workgroups a WGP (LDS); 0.057 B/MAC (a wave's 32-deep step: codes 512 B, activations 1,024 B, xs and xsum 256 B, headers 64 B for 32 x 32 x 32 MACs) | `mul_mat_q<Q4_K, J=128>`: I = 64 rows x J = 128 tokens, 128 threads, `__launch_bounds__(128, 1)`, stream-k off (every RDNA3 case), grid (B / 128, M / 64) with the token tiles innermost; a K step of 256: the workgroup unpacks its 64 rows' nibbles to int8 and `d sc`, `-dmin m` (half2 a 32-block) into LDS, then the 128 tokens' q8_1 (int8, `{d, d sum(q)}` a 32-block) in two halves; wave w owns rows 16w..16w+15 against all 128 tokens: eight 16 x 16 tiles, 64 f32 accumulators a lane, `sum += dA dB C + mA sB`; LDS 38.4 KiB (at most 3 workgroups a WGP); 0.022 B/MAC (rows 64 x 144 B, tokens 128 x 288 B a 256 step) |
| Q8_0 GEMM | `k_mm_q80`: the same tile and split, 152 VGPRs, LDS 16 KiB; 0.068 B/MAC | the same kernel with Q8_0 rows in LDS (int8 + f32 d a block): 0.026 B/MAC |
| Q6_K GEMM | `k_mm_q6k` (fast mode): the same tile, the GEMV's integer steps, 208 VGPRs, LDS 16 KiB; 0.061 B/MAC | no MMQ for B > 128 on RDNA3_0 (`should_use_mmq`: Q6_K only for ne11 <= 128): dequantize to f16, then hipBLAS's f16 GEMM |
| activations | `k_quant` / the norm's FMT_Q8E: int8 rows (token-major), `xs` and `xsum` per 32-block (block-major) | `quantize_mmq_q8_1`: block_q8_1_mmq, 128 values a token with their four scales, K-block-major, so a step's 128 tokens are one contiguous run |
| attention | `k_attn`: f32 / f16 VALU, 208 VGPRs | `fattn-mma-f16` (WMMA f16) for GQA with head 128 (`fattn.cu`: AMD WMMA, `gqa_opt_applies`) |
| measured, Qwen3-4B Q4_K_M chunk | 506 ms: Q4_K GEMMs 303, Q6_K 114, attention 63, SwiGLU 14 | 157 ms the whole pp512 (FA off: 176 ms) |
| Qwen3-4B Q8_0 | 505 ms: Q8_0 GEMMs 412 | 154 ms |
| Qwen3-8B Q4_K_M | 978 ms: 621, 254, attention 66 | 290 ms |

What it comes to. A Qwen3-4B chunk is 1.86 T multiply-adds in its
matrices (36 layers of 100.9 M weights, 512 tokens); TIE's GEMMs do them
in 417 ms, 4.5 TMAC/s, while llama.cpp's whole pp512 is 157 ms, so its
GEMMs run at 11.8 TMAC/s or more. WMMA's int8 rate on the V710 is 34.6
TMAC/s (108 SIMDs, a 16x16x16 product in 32 clocks, 2.5 GHz): TIE's GEMMs
are at 13% of it, llama.cpp's at 34% or more. Session 11 found what
bounds TIE's (Qwen3-4B Q8_0, `k_mm_q80`, one host): the kernel 354 ms,
without its loads 127 ms, its loads alone 299 ms, without the epilogue
310 ms, CU mode 348 ms. So it is the loads: a 32 x 32 tile per wave
reads 2.6x llama.cpp's bytes per multiply-add, every workgroup reading
its own copy of the activations, where llama.cpp's four waves share one
copy of 128 tokens in LDS and each wave reuses its 16 rows across all 128
tokens. The rest is smaller: llama.cpp's Q6_K takes hipBLAS's f16 GEMM
(the f16 and int8 WMMA rates are the same on RDNA3), its attention WMMA
(FA on saves 19 ms of 176). sm86's fast mode already has this design
(`k_gemm_kq4_imma_64x128`, `k_gemm_kq6_imma_64x128`: 64 x 128 tiles,
the activations through shared memory); gfx11's fast mode does not.

In order of expected gain, for fast mode (exact mode keeps its rows and
the CPU's bytes):

1. The Q4_K and Q8_0 prompt GEMMs at 64 rows x 128 tokens, llama.cpp's
   split (a wave's 16 rows against the workgroup's 128 tokens, the
   tokens through LDS once for all four waves), its arithmetic per
   32-block (`acc += float(T) (d sc xs) - (dmin m) (xs sum q)`): 2.6x
   fewer bytes a multiply-add, Qwen3-4B's 303 + 114 ms of GEMMs toward
   the 100 ms llama.cpp's rate gives.
2. The Q6_K GEMM on the same tile (int8 codes - 32, the two 16-blocks'
   scales combined in int32 as sm86's `kq6`), measured against
   dequantize + f16.
3. Prefill attention on WMMA (f16 Q K^T and P V): 63 ms against
   llama.cpp's under 20.

### Fast mode's prompt GEMMs on llama.cpp's tile (sessions 12 and 13)

Items 1 and 2: `k_mm_q4kf`, `k_mm_q80f`, `k_mm_q6kf` (`k_mm_f.inc`), fast
mode's rows (`FROW`, `p_mmf`: 64-row tiles, K in super-blocks, chunks of
64 tokens or more; fewer take the 32 x 32 kernels). A workgroup is 64 rows
x 128 tokens on 128 threads; wave w owns 16 rows against all 128 tokens
(eight 16 x 16 tiles); the tokens' codes and scales go through LDS once
for the four waves, 64 deep a step in two stages, so the next step's loads
are in flight while this one computes; a wave's row scales come from a
table it makes once a super-block. Per 32-block `T` is exact (two
16-deep WMMAs), then `acc = fma(float(T), fl(sd xs), acc)` (Q4_K: and
`fma(md, -xsum, acc)`; Q6_K: `T = sc0 D0 + sc1 D1` first, exact): one
chain per output, not exact mode's four; the kernel cases check these
steps byte for byte against a NumPy model of them.

Session 12 measured where the Q4_K kernel's time went (Qwen3-4B, 159 ms
of the chunk): without the element steps 90 ms, without the WMMAs 96 ms,
without the B operands' LDS reads 147 ms, without the global staging 134
ms. The VALU steps and the WMMAs add up rather than overlap, so the
element steps now issue two rows at a time (VOPD `v_dual`, `isa.inc`: the
ISA's bank and parity rules checked when assembling, llvm-mc's bytes in
`isa_check`, the emulator reading both halves' sources before writing),
and int-to-float is an add: the WMMAs start from 0x4B400000, so a total
comes out as float(1.5 2^23 + T) and one dual-issued subtract makes it
exact (Q6_K's scales are floats in its table: `sc0 D0 + sc1 D1` in f32 is
exact below 2^24). The outputs are the same bytes as before the dual
issue.

Fast mode against fork main 342dccac on one NV24 host (session 13,
`rdna-run/s13`), lbench 512 / 128; llama.cpp's bar from the table above:

| model | prompt, 512 tokens: main / amdp3 | decode, 128 tokens: main / amdp3 | llama.cpp pp512 / tg128 |
|---|---|---|---|
| Qwen3-4B Q4_K_M | 620 / 2,348 tok/s (825 / 218 ms) | 99.5 / 102.6 tok/s | 3,252 / 103.0 |
| Qwen3-4B Q8_0 | 1,063 / 2,393 tok/s (482 / 214 ms) | 71.3 / 72.3 tok/s | 3,326 / 71.4 |
| Qwen3-8B Q4_K_M | 316 / 1,409 tok/s (1,622 / 363 ms) | 49.9 / 53.6 tok/s | 1,763 / 63.2 |

Session 12, before the dual issue: 261, 240 and 455 ms. Where a chunk's
time goes now (`TIE_PROF`): Qwen3-4B Q4_K_M the Q4_K GEMMs 118 ms (were
303), attention 53, the Q6_K GEMMs 26 (were 114), SwiGLU 11, the norms 4.5,
quant 3.2; Qwen3-4B Q8_0 the Q8_0 GEMMs 132 (were 412), attention 54;
Qwen3-8B the Q4_K GEMMs 223 (621), Q6_K 55 (254), attention 54. The GEMMs
now run at about 14 TMAC/s.

Fast mode's prompt logits against the CPU engine's (600 ids, the last
row): Qwen3-4B Q4_K_M max |d| 0.133 (fork main's fast mode: 0.111), Q8_0
0.110 (0.086), Qwen3-8B 0.172 (0.176), the logits' largest about 12; the
top token and the top ten the CPU's on all three, the top five in the
CPU's order on the 4B models (on the 8B, as with fork main, not). With 16
ids (fewer than 64 tokens) fast mode's bytes are fork main's. Exact mode
is untouched (its rows are the same `GROW`s) and its logits are still the
CPU engine's bytes (session 12: all three models, 16 and 600 ids; session
13 again Qwen3-4B 16 and 600 ids, Q8_0 and 8B 600: the md5s above).

### Prefill attention on WMMA (session 14)

Item 3: `k_attn_f` (`k_attn_f.inc`), fast mode's attention for chunks of
16 rows or more (`FROW`, `p_attf`: the fp16 cache, four query heads a kv
head, head dim 128; others keep `k_attn`). A workgroup is one kv head's
four query heads (a wave each) for 16 rows; the waves share each block of
16 cache positions through LDS, two stages, V stored transposed so a
dimension's 16 keys are one operand row. Per block: `S^T = K Q'^T` by
eight f16 WMMAs (q' = q scale log2 e in f16, so the softmax is exp2),
the causal mask on the blocks that reach the rows' positions, the online
max and sum in-lane plus the other half-wave (`v_permlanex16`), `o = a o`
only when some row's max moved, P in f16 (the upper half-wave's pairs
rotated so both halves hold the same operand), `O^T += V^T P^T` by eight
more; the end divides by the sum. Its kernel cases run on the emulator
against float64 attention within a tolerance (`kcase` `tol`: v_exp_f32's
result is the hardware's, so they are not byte cases and the GPU runner
skips them); gfx11's wait after a transcendental before a VALU reads its
result (`s_waitcnt_depctr`, `isa.inc`) sits after the exp and rcp steps.

Session 14, the same lbench against fork main on one host (`rdna-run/s14`):

| model | prompt, 512 tokens: main / amdp3 | decode, 128 tokens: main / amdp3 | llama.cpp pp512 / tg128 |
|---|---|---|---|
| Qwen3-4B Q4_K_M | 588 / 2,804 tok/s (871 / 183 ms) | 96.5 / 100.8 tok/s | 3,252 / 103.0 |
| Qwen3-4B Q8_0 | 1,020 / 2,947 tok/s (502 / 174 ms) | 72.0 / 73.3 tok/s | 3,326 / 71.4 |
| Qwen3-8B Q4_K_M | 295 / 1,597 tok/s (1,738 / 321 ms) | 46.1 / 48.8 tok/s | 1,763 / 63.2 |

Attention went from 53 to 8.1 ms a Qwen3-4B chunk (8.4 on the 8B). A
chunk now (`TIE_PROF`): Qwen3-4B Q4_K_M the Q4_K GEMMs 124 ms, Q6_K 27,
SwiGLU 11.5, attention 8.1, the norms 4.8, quant 3.3; Q8_0 the Q8_0 GEMMs
140, SwiGLU 12.9, attention 8.4; Qwen3-8B the Q4_K GEMMs 231, Q6_K 52,
SwiGLU 14.7, attention 8.4, the norms 7.8. Fast mode's logits against the
CPU engine's: Qwen3-4B Q4_K_M max |d| 0.154 with 16 ids (fork main's fast
mode 0.172), 0.133 with 600; Q8_0 0.172 (0.182) and 0.113; Qwen3-8B 0.162
(0.152) and 0.175; the top token and the top ten the CPU's in every case,
the top five in order but for the 8B's 600 ids (as with fork main). Exact
mode's logits are the CPU engine's bytes on all three models with 16 and
600 ids.

Tried and not kept (session 15, one host): the same GEMMs on 64 x 64
tiles for matrices of 4,096 rows or fewer, so the o and down projections
fill the GPU's last round of workgroups: slower (the 512-token prompt 182
to 190 ms; down 1,436 to 1,729 us, o 594 to 657 us), the halved token
reuse costing more than the idle tail. The launches one by one
(`TIE_PROF`, Qwen3-4B, a chunk's second layer): q|k 538 us, v (Q6_K) 181,
o 395, gate|up 1,597, down (Q6_K) 997, that is 13 to 16 TMAC/s on the
large ones; the first layer runs at about two thirds of that (the clocks
coming up), a millisecond or two of the chunk.

What is left against llama.cpp's pp512 (Qwen3-4B Q4_K_M: 183 ms against
157): the GEMMs at 13 to 16 TMAC/s where WMMA and the dual-issued steps
allow about 27 (the K step's barrier and LDS waits are the next thing to
measure); SwiGLU, the norms and quant at 20 ms, which keep exact mode's
steps (correctly rounded division and the contract's exp) and one element
a lane, where fast-mode forms with four elements a lane and hardware
reciprocals would take a third of it.

### Decode against llama.cpp's and upstream's GEMVs (the gap)

The bar's decode numbers are llama.cpp's Vulkan backend (`rdna-run/s1/
06-bench`, tg128 with FA on: 103.0, 71.4 and 63.2 tok/s); its ROCm backend
gives 101.6, 65.1 and 61.6 (the bar's prompt numbers are ROCm's). A Qwen3-8B
Q4_K_M decode step reads 4.67 GB of weights: 3.36 GB of Q4_K rows, 1.32 GB
of Q6_K (half the layers' `attn_v` and `ffn_down`, and the head). Session
14's profile of TIE's step: 20.0 ms, the GEMVs 18.3 of it (Q4_K 13.0 ms,
258 GB/s; Q6_K 5.3 ms, 250 GB/s), the other 256 launches 1.7 ms; 20.5 ms
a token unprofiled. llama.cpp's 15.8 ms a token is 296 GB/s over the whole
step. Read from `mmvq.cu` / `vecdotq.cuh` (ROCm), `ggml-vulkan.cpp` and
`mul_mat_vecq.comp` / `mul_mat_vec_q6_k.comp` (Vulkan) at 3f4c934, and
upstream's `gemv_q4k_kernel.s` / `gemv_q6k_kernel.s` (`00-engine/kernels/
gfx1100`), against TIE's `k_mv_q4k` / `k_mv_q6k`:

| | TIE (de39ceed) | upstream gfx1100 | llama.cpp ROCm, RDNA3_0 | llama.cpp Vulkan, RDNA3 |
|---|---|---|---|---|
| workgroup | 256 threads, 32 rows | 256 threads, 32 rows | Q4_K: one wave, one row (`calc_nwarps` 1, `calc_rows_per_block` 1); Q6_K: two waves on one row, K split between them | Q4_K (K >= 2048): `mul_mat_vecq`, one row a workgroup of one subgroup; Q6_K: the dequantizing shader, 2 rows a workgroup |
| a row's lanes | 8; a wave holds 4 rows | 32; a wave holds 4 rows, interleaved instruction by instruction | 32 (16 a super-block, 2 super-blocks a step) | the whole subgroup (16 weights a lane, a step 16 x the subgroup) |
| one load instruction reads | 128 B of each of 4 rows | 512 contiguous bytes of one row (a lane: one 32-block's 16 code bytes) | 4 B a lane, two pieces 16 B apart (`q4[0]`, `q4[4]`) | 4 B a lane |
| activations | FMT_Q8E: int8, `xs` and `xsum` a 32-block; each of a wave's four row groups loads its own copy (a lane: 8 b128 and 16 b32 loads per 4 super-blocks) | f32, 8 b128 loads a lane a step, held in VGPRs and used for all 4 rows | q8_1: int8 and `{d, d sum}` a 32-block | q8_1 (Q4_K), f32 (Q6_K) |
| in flight a wave | 4 rows x 4 super-blocks (2,304 B of Q4_K) | 4 rows x 1,024 K (the same bytes) | 1 row x 2 super-blocks | 1 row x 4 steps (the loop unrolled 4) |
| reduction | each super-block's pair and quad lanes by DPP in the loop | once a row at the end (`ds_swizzle` butterfly) | once at the end (`warp_reduce_sum`, LDS across waves) | once at the end (subgroup add) |
| VGPRs | 136 / 168 | 96 / 112 | compiler's | compiler's |
| measured on the V710 | 258 / 250 GB/s over a Qwen3-8B step | 336.6 / 342.7 GB/s, 32768 x 4096, through TIE's driver (session 9) | 61.6 tok/s on Qwen3-8B (amdgpu + KFD) | 63.2 tok/s |

What the three share and TIE's GEMVs do not: a row's K is spread over a
whole wave, so a load instruction reads one contiguous run of a row, and
a lane holds its activations once for every row it computes, reducing a
row once at the end. TIE's eight lanes a row make every load four 128-byte
pieces of four rows and fetch the activations four times over (32 loads
a lane per step against upstream's 20). Exact mode needs those eight
lanes (a 32-block's residue chain lives in fixed lanes); fast mode does
not.

The rest of the step is not where llama.cpp wins: TIE's 419 launches a
step are fewer than llama.cpp's ROCm graph's (which quantizes each
product's input in a launch of its own; TIE's norm and SwiGLU write
FMT_Q8E in theirs, and the KV store is in the RoPE launch, as llama.cpp
fuses `rope + set_rows`). llama.cpp fuses gate, up and the GLU into one
GEMV (`fusion.cu`), where TIE runs gate|up then SwiGLU: 36 launches of
about 4 us. Both replay a recorded step (HIP graphs are on in the bar's
build; TIE's step is one indirect buffer). The smallest launches in TIE's
step (quant 3.4 us, the attention merge 3.5, SwiGLU 4.3) bound the launch
cost at about 3.5 us: at most 0.9 ms of the 256 non-GEMV launches' 1.7.

So the work is the GEMVs, in fast mode (FROW rows; exact mode keeps its
rows): upstream's layout (a lane takes 16 contiguous code bytes of a
row, 32 lanes cover 1,024 K; the activations loaded once a lane, int8 as
FMT_Q8E already is, used for the wave's R rows; one reduction a row at
the end), with R rows a wave and U steps in flight: upstream's 4 x 1,
llama.cpp ROCm's and Vulkan's one row (1 x 4), and 2 x 2 between, chosen
by measuring them on the V710.

### Fast mode's decode GEMVs on that layout (sessions 16 to 18)

`k_mv_q4kf`, `k_mv_q6kf` (`k_mv_f.inc`; FROW, `p_mvf`): a lane takes 16
contiguous code bytes of each of the wave's rows (Q4_K: half of 32-blocks
2 g and 2 g + 1; Q6_K: 16 ql bytes, their qh bits, two 16-weight groups),
32 lanes four super-blocks a step; its activations (FMT_Q8E) are loaded
once and used for every row; per lane `acc = fma(float(T), fl(sc d xs),
acc)` (Q4_K: `fma(m dmin, -xsum, acc)` for its own 32-block; Q6_K: `T` of
`code - 32` from the lane's activation sums, times the int8 scale), and a
row's 32 lanes are summed once, by xor butterfly. The kernel cases check
these steps byte for byte against a NumPy model, on the emulator (every
rows x steps build: `G11_DEFINES`) and through TIE's driver (82 of 82).

Rows a wave (R) x steps in flight (U), Qwen3-8B Q4_K_M, lbench 512 / 128,
decode ms a token on one host (session 17; fork main 19.7 to 20.4 there):

| R x U | 1 x 2 | 1 x 4 | 2 x 1 | 2 x 2 | 4 x 1 (upstream) | 4 x 2 | 8 x 1 | 8 x 2 |
|---|---|---|---|---|---|---|---|---|
| ms | 24.6 | 30.1 | 20.0 | 21.3 | 17.9, 18.1 | 19.2 | 17.0, 17.1 | 17.9 |

The more rows share a lane's activations the better; more steps in
flight only cost VGPRs (llama.cpp's one row a wave leans on the compiler's
scheduling, which these kernels do not have). 8 x 1 is the build. Its
launches against fork main's (`TIE_PROF`, median us; session 17):

| Qwen3-8B | fork main | k_mv_*f | | Qwen3-4B | fork main | k_mv_*f |
|---|---|---|---|---|---|---|
| q\|k\|v 6144 x 4096 | 50.4 | 41.7 | | q\|k\|v 6144 x 2560 | 33.4 | 33.2 |
| o 4096 x 4096 | 42.0 | 39.4 | | o 2560 x 4096 | 22.6 | 27.6 |
| gate\|up 24576 x 4096 | 217.1 | 185.7 (305 GB/s) | | gate\|up 19456 x 2560 | 96.0 | 103.8 |
| down Q6_K 4096 x 12288 | 164.6 | 139.1 (297 GB/s) | | down Q6_K 2560 x 9728 | 74.2 | 71.1 |
| down Q4_K 4096 x 12288 | 128.8 | 101.7 | | v Q6_K 1024 x 2560 | 13.9 | 14.6 |

Qwen3-4B's products lose: K = 2560 is two and a half steps (the last
with half the lanes idle) and 2,560 rows are 40 workgroups. So `p_mvf`
takes the new GEMVs only for K in whole steps of 1,024 and 4,096 rows or
more; the rest keep exact mode's GEMVs (in Qwen3-8B: the 1024-row v, 3
us a layer it would have won). Session 18, the rows as committed, against
fork main on one host (`rdna-run/s18`):

| model | prompt, 512 tokens: main / amdp4 | decode, 128 tokens: main / amdp4 | llama.cpp pp512 / tg128 |
|---|---|---|---|
| Qwen3-4B Q4_K_M | 2,913 / 2,887 tok/s | 101.9 / 101.8 tok/s | 3,252 / 103.0 |
| Qwen3-4B Q8_0 | 3,026 / 3,037 tok/s | 72.3 / 72.2 tok/s | 3,326 / 71.4 |
| Qwen3-8B Q4_K_M | 1,641 / 1,647 tok/s | 51.9 / 59.0 tok/s | 1,763 / 63.2 |

(4B and Q8_0 run the same kernels in both trees: their differences are
the runs' spread.) Upstream's gfx1100 engine on the same driver (session
17's host) decodes Qwen3-8B at 58.5 tok/s. A Qwen3-8B step is now 17.4 ms
profiled: the GEMVs 16.0 ms (4.67 GB, 292 GB/s), the other 256 launches
1.4 ms. Exact mode's rows are untouched and `TIE_EXACT=1` still gives
the CPU engine's bytes (5e2e2380 / 027db1c2, c44f2032 / 78a0415e,
d921a584 / df7b653c with 16 and 600 ids; and with 5 ids, session 17).
Fast mode's logits against the CPU engine's: Qwen3-8B 0.162 (16 ids),
0.175 (600), 0.281 (5 ids, every product a GEMV; session 17), the top
token and the top ten the CPU's; session 17's 32 greedy tokens of
Qwen3-8B are exact mode's for the first 24.

What is left of decode against llama.cpp's 63.2 (Vulkan; ROCm 61.6):
4.2 tok/s, 1.1 ms a token. The GEMVs' largest launches read at 297-305
GB/s where `test_bw` streams 380 and upstream's GEMV reads 328 GB/s (a
32768 x 4096 Q4_K matrix, session 17) through TIE's driver; under amdgpu
+ KFD the same upstream kernels read 4-5% more (sessions 3 and 4: the
open VMID 0 caching question). Launch costs are at most about 0.7 ms of
the step (2.8 us the smallest launch). Qwen3-4B is at 99% of the bar
with exact mode's GEMVs.

### The prompt against llama.cpp's, instruction by instruction

Session 18 left the 512-token prompts at 2,887, 3,037 and 1,647 tok/s
(Qwen3-4B Q4_K_M, Q8_0, Qwen3-8B Q4_K_M) against llama.cpp's 3,252,
3,326 and 1,763: Qwen3-4B Q4_K_M's 177 ms against 157. Its chunk
(`TIE_PROF`, session 14, 181 ms profiled): the Q4_K GEMMs 124 ms, Q6_K
27, SwiGLU 11.5, attention 8.1, the norms 4.8, quant 3.3, RoPE and the
KV store 1.6.

To compare the GEMMs' inner loops instruction by instruction, llama.cpp
3f4c934's MMQ instances (`template-instances/mmq-instance-{q4_k,q8_0,
q6_k}.cu`) were compiled for gfx1101 (`clang++ -x hip
--offload-arch=gfx1101 --cuda-device-only -O3`: Homebrew LLVM 23.1.7
with ROCm's HIP headers; the bar's binary came from ROCm 10.0's AMD
clang 23.0.0git, the same LLVM generation, but these are this compile's
instructions, not the bar's code objects) and the kernel the bar runs
at 512 tokens, `mul_mat_q<type, J = 128, fallback = false>` (128
threads, I = 64, J = 128, occupancy 1, no stream-k on RDNA3), read from
the listing. Per 32-deep block and wave (16 rows x 128 tokens x 32,
65,536 multiply-adds):

| | TIE `k_mm_q4kf` (1c8da6cf) | llama.cpp `mul_mat_q<Q4_K>` | TIE `k_mm_q80f` | llama.cpp `mul_mat_q<Q8_0>` |
|---|---|---|---|---|
| WMMA (`v_wmma_i32_16x16x16_iu8`) | 16 | 16 | 16 | 16 |
| element steps | 128 dual issues (VOPD, 256 operations) + 12 code unpacks | 264 single: 128 `v_fma_mix_f32` (the half2 scales' products), 64 `v_cvt_f32_i32`, 64 FMAs, 8 more | 96 dual issues | about 205: a convert, a multiply and an FMA an element |
| LDS reads | 28 of 16 B (B 16, token scales 8, row scales 4) | 18 of 16 B (B 16, A 2) and 8 of 8 B (scales) | 26 | 26 of 16 B and of 8 B |
| where a WMMA's result is first read | the very next instruction, twice a tile: the second half's C, then the element steps | Q4_K: the 8 tiles' first halves, then their second halves (each C 8 WMMAs after it was written), then the scale products, then the steps that read the totals | as `k_mm_q4kf` | as TIE's (the compiler's schedule): per tile |
| A (the weights) | global to VGPRs, a wave's 16 rows' codes, unpacked in registers, a step ahead | global to LDS once a 256-deep step, unpacked there (int8, and a 32-block's `d sc`, `-dmin m` as half2) | the same | the same, Q8_0's `d` as f32 |
| B (the tokens) | global to LDS 64 deep a step, two stages, the next step's loads in flight; 16-byte loads | global to LDS 128 deep at a time, one stage; 4-byte loads (90 a 256 step a lane) | the same | the same |
| barriers | one a 64-deep step | four a 256-deep step | the same | the same |
| VGPRs, LDS, workgroups a WGP | 232, 32 KiB, 4 | 244, 37.5 KiB, 3 | 232, 32 KiB, 4 | 195, 37.5 KiB, 3 |
| bound by VALU issue alone (a WMMA 32 clocks, a VALU or dual issue 1, the whole loop) | about 26 TMAC/s | about 22 TMAC/s | about 28 | about 25 |

So by instruction count TIE's loop is the leaner one: the same WMMAs,
half the element-step issues (VOPD), 16-byte global loads, a stage of
loads in flight. Where it differs is when a WMMA's result is read: gfx11
stalls a VALU that reads a WMMA's D, and a WMMA whose C is the D of the
one before, until that WMMA is done (LLVM's GFX11 WMMA hazard notes,
#76143); TIE's per-tile order does both right after the WMMA, 16 times
a 32-block, where llama.cpp's Q4_K order reads no total until eight
WMMAs later. (Its Q8_0 instance's schedule reads them per tile as TIE
does, and its Q8_0 prompt is still 9% faster than TIE's, so the stalls
are not the whole story: the per-launch times of llama.cpp's own
kernels on the V710 have to settle it.)

The other launches keep exact mode's steps in fast mode, where llama.cpp
uses its fast forms:

| a chunk's | TIE (1c8da6cf) | llama.cpp 3f4c934 |
|---|---|---|
| SwiGLU and the down projection's quant (11.5 ms) | `k_swiglu`: one value a lane, the contract's exp (19 instructions) and correctly rounded division (11), then the quantizer's max tree, a correctly rounded division and a byte store per value | `swiglu` (unary.cu: a value a thread), then `quantize_mmq_q8_1`: four values a thread (float4 loads), the 32-block's max across 8 lanes by shuffles, `127 / amax`, `roundf`, four codes in one 4-byte store |
| the norm and its quant (4.8 ms) | `k_norm`: eight waves a row, each computing the row's whole sum of squares, a correctly rounded square root and two divisions, then a value a lane, each 32-block quantized as above | `rms_norm_f32`'s vector path: a block a row, four values a thread held in registers, one block reduction, `rsqrtf`; then `quantize_mmq_q8_1` |
| quant of attention's output (3.3 ms) | `k_quant`: a wave a 32-block, a value a lane | `quantize_mmq_q8_1` |

Q6_K: at 512 tokens llama.cpp does not run MMQ for Q6_K on RDNA3_0
(`ggml_cuda_should_use_mmq`: Q6_K only for 128 tokens or fewer there);
it dequantizes the matrix to f16 (writing two bytes a weight, then
reading them again) and runs hipBLAS's f16 GEMM (f16 and iu8 WMMA have
the same rate on RDNA3). TIE's `k_mm_q6kf` builds the int8 codes from
ql and qh in registers and reads 0.82 bytes a weight; 27 ms a Qwen3-4B
chunk (half the layers' v and down, 9.5 TMAC/s, the 1,024-row v
products filling the GPU poorly). Which route is faster is a measurement:
llama.cpp's dequantize and GEMM launches on the same V710.

What to take from llama.cpp, for fast mode (exact mode keeps its rows):

1. The element steps in its forms (four values a lane, the hardware's
   reciprocal, reciprocal square root and exp, a 32-block across eight
   lanes): `k_normf`, `k_swigluf`, `k_quantf`.
2. The WMMAs of a 32-block issued before their totals are read: a pair
   of tiles at a time (both first halves, both second halves, then the
   two tiles' element steps, the next pair's operands loading meanwhile;
   248 VGPRs, all eight tiles do not fit beside the staging), the same
   operations on every accumulator in the same order.
3. llama.cpp's per-kernel times on the V710 (rocprofv3 on the bar's
   build) to place what is left, Q6_K's route among it.

### llama.cpp's kernels on the V710, and what changed (sessions 19 and 20)

Session 19 (one NV24 host, `rdna-run/s19`) ran TIE's trees through
TIE's driver, then gave the VF to amdgpu + KFD (the instrument, VCN
and JPEG masked) and ran llama.cpp 3f4c934 built there with ROCm 10.0
for gfx1101, as the bar was: `llama-bench` and `rocprofv3 --kernel-trace`
of pp512 (FA on). On that host llama.cpp's prompts were 3,341, 3,611
and 1,859 tok/s (the bar's host: 3,252, 3,326, 1,763), decode 102.0,
65.3, 62.3 (ROCm). The ROCm compiler's MMQ loops are the Homebrew
compile's above: Q4_K the same 264 VALU and 16 WMMA a 32-block, 241
VGPRs; Q8_0 134 VALU, 37 dual issues and 16 WMMA, 230 VGPRs. A 512-token
prompt, kernel by kernel (llama.cpp: the trace's three prompts averaged;
TIE: `TIE_PROF`'s chunk with the element rows below, its GEMMs from fork
main's profile on the same host, the same kernels):

| Qwen3-4B Q4_K_M | llama.cpp (ms) | TIE (ms) |
|---|---|---|
| Q4_K matrices | 103.3 (`mul_mat_q<Q4_K>`, 213 launches: q, k, v, gate, up apart) | 119.1 (`k_mm_q4kf`, 126: q\|k, gate\|up fused) |
| Q6_K matrices | 18.4: dequantize to f16 2.5, activations to f16 2.2, hipBLAS's f16 GEMM 13.7 | 25.8 (`k_mm_q6kf`) |
| attention | 7.7 (`flash_attn_ext_f16`) | 8.4 (`k_attn_f`) |
| SwiGLU | 3.7 | 4.7 (with the down projection's quant) |
| the norms (with RoPE in llama.cpp's) and quant | 2.9 + 1.2 + 2.8 (`quantize_mmq_q8_1`, 213 launches) | 2.0 + 1.3 |
| RoPE and the KV store | in the norm; `set_rows` 0.5 | 1.6 |
| residual adds | 1.8 (`k_bin_bcast`) | in the GEMMs |
| the head (last row) | 1.0 | 1.0 |
| kernels in all | 143 | about 165 |

| | llama.cpp (ms) | TIE (ms) |
|---|---|---|
| Qwen3-4B Q8_0: Q8_0 matrices | 109.8 | 136.9 |
| Qwen3-8B Q4_K_M: Q4_K matrices | 202.7 | 224.3 |
| Qwen3-8B Q4_K_M: Q6_K matrices | 34.1: dequantize 5.8, convert 3.3, hipBLAS 25.0 | 51.1 |

So the gap is the GEMMs and only the GEMMs: llama.cpp's MMQ, with more
VALU issues than TIE's and the same WMMAs, does Q4_K in 10-13% less time
and Q8_0 in 20% less, and its Q6_K route (dequantize, then hipBLAS's f16
GEMM) beats TIE's int8 tile by 1.4-1.5x at 512 tokens, as
`should_use_mmq`'s choice for RDNA3_0 says it would. Everything else in
TIE's chunk is now shorter than llama.cpp's.

What changed, and what was ruled out:

- Fast mode's element steps in llama.cpp's forms (`k_elt_f.inc`:
  `k_normf`, `k_swigluf`, `k_quantf`; FROW, both prompt and decode):
  a Qwen3-4B Q4_K_M chunk's SwiGLU 11.4 to 4.7 ms, the norms 4.5 to 2.0,
  quant 3.2 to 1.3 (Qwen3-8B: 14.1 to 7.6, 7.3 to 3.1, 3.2 to 1.1); a
  decode step's norms 512 to 282 us (4B), 634 to 320 (8B). Kept.
- The fast GEMMs' WMMAs a pair of tiles at a time (both first halves,
  both second halves, then the element steps; the same bytes): Qwen3-4B's
  Q4_K GEMMs 119.1 to 122.2 ms, Qwen3-8B's 224.3 to 225.5. The read-after-
  WMMA stalls are not what separates TIE's GEMMs from llama.cpp's (four
  workgroups a WGP hide them); not kept.
- VMID 0's VRAM cached non-coherently in GL2 (`TIE_AMDVF_MTYPE=nc`, as KFD
  maps VRAM for llama.cpp's queues; session 20): prompts 170.0 / 169.7 ms
  (Qwen3-4B Q4_K_M, uc / nc), 162.5 / 162.8 (Q8_0), 308.5 / 309.0
  (Qwen3-8B), decode the same: the aperture's caching is not it either.

`lbench 512 128` (fast mode) on session 19's host, fork main 1c8da6cf
against the element rows (two runs of fork main, one of the element
rows; session 20's host for the element rows again):

| model | prompt: main / element rows (s20) | decode: main / element rows (s20) | llama.cpp on that host, pp512 / tg128 (ROCm) | the bar |
|---|---|---|---|---|
| Qwen3-4B Q4_K_M | 2,941, 2,898 / 2,968 (3,012) tok/s | 102.1 / 104.5 (102.4) | 3,341 / 102.0 | 3,252 / 103.0 |
| Qwen3-4B Q8_0 | 3,051, 3,047 / 3,240\* (3,150) | 73.2 / 74.7\* (73.7) | 3,611 / 65.3 | 3,326 / 71.4 |
| Qwen3-8B Q4_K_M | 1,675, 1,655 / 1,691 (1,660) | 58.8 / 59.8 (58.9) | 1,859 / 62.3 | 1,763 / 63.2 |

(\* the element rows with the pair order, the same bytes.) The runs move
by 1-2% between runs and hosts; the profiles above are
the per-kernel measure. Exact mode is untouched (the new rows are fast
rows) and `TIE_EXACT=1` still gives the CPU engine's bytes on all three
models with 5, 16 and 600 ids (session 19; these 16 ids give `06da22c5`,
`40724f93`, `04aeb62e`, the 600 `027db1c2`, `78a0415e`, `df7b653c`).
Fast mode's logits against the CPU engine's are as fork main's (600
ids: max |d| 0.125 / 0.082 / 0.184 against 0.133 / 0.113 / 0.175; 16
ids 0.40 / 0.48 / 0.53 against 0.51 / 0.37 / 0.45, the largest logit
about 28); the top token the CPU's in every case.

What is left, in order of size: the Q4_K and Q8_0 GEMMs (16 and 27 ms a
Qwen3-4B chunk, 22 on Qwen3-8B) and Q6_K's route (7 and 17 ms). For
Q6_K, llama.cpp's route needs an f16 GEMM at hipBLAS's rate (13.7 ms
for Qwen3-4B's 18 down and v products, about 18 TMAC/s) and a dequantize
launch; TIE has no f16 GEMM to put there yet. For the MMQ rate, the
differences left in the table above are structural: A through LDS, one
256-deep stage with four barriers, three workgroups a WGP, 4-byte loads;
each is a rewrite of `k_mm_f.inc` to measure, not a switch.

### llama.cpp's MMQ structure, ported (session 21)

`k_mm_q4kl`, `k_mm_q80l` (`k_mm_l.inc`; FROW rows ahead of `k_mm_*f`,
`MML_ROWS`) are the 64 x 128 GEMMs in `mul_mat_q_process_tile`'s
structure: per 256-deep step the workgroup's 64 weight rows go through
LDS as `load_tiles_q4_K` / `load_tiles_q8_0` put them in the mma layout
(a wave per row, its 32 lanes on the row's contiguous bytes, 4 bytes a
lane; Q4_K's nibbles unpacked to int8 when stored, the row's 32-block
scales as f32), then the 128 tokens' codes 128 deep at a time in two
halves, the same 4-byte loads, xs beside them; load, barrier, compute,
barrier, twice a step; nothing in flight across the compute; 41 KiB /
37 KiB of LDS, three workgroups a WGP, 128 threads. A wave's arithmetic
is `k_mm_*f`'s in its order, so the outputs are their bytes: the kernel
cases pass byte for byte on the emulator and through TIE's driver, and
Qwen3-4B Q8_0's fast logits are the base tree's bytes (16 and 600 ids).

One NV24 host (`rdna-run/s21`), `TIE_PROF`, one 512-token chunk, ms
(llama.cpp: session 19's rocprofv3 on another host; this session's
llama.cpp build failed, so no same-host bar):

| matrices | `k_mm_*f` (05701fdf) | `k_mm_*l` (MMQ structure) | f16 WMMA (below) | llama.cpp |
|---|---|---|---|---|
| Qwen3-4B Q4_K | 127.0 | 123.7 | 129.7 | 103.3 |
| Qwen3-4B Q8_0 | 141.1 | 139.4 | 151.2 | 109.8 |
| Qwen3-8B Q4_K | 231.1 | 229.7 | 235.1 | 202.7 |
| Qwen3-4B Q6_K | 27.6 (`k_mm_q6kf`) | | 22.0 | 18.4 |
| Qwen3-8B Q6_K | 51.4 | | 45.7 | 34.1 |

`lbench 512 128` on Qwen3-4B Q8_0 (no Q6_K matrices, so the rows as
committed): 164.7 / 166.9 ms against 158.6 / 162.0 (3,088 to 3,194
tok/s, two runs each). So the structure is worth 1-3% on these GEMMs,
not the 16-27% between TIE's and llama.cpp's: the weight tile through
LDS, the single 256-deep stage, the 4-byte loads and three workgroups a
WGP do not explain the gap. What is left between the two loops is the
per-32-block float work (TIE: 16 dual issues a tile; llama.cpp: 264 VALU
a 32-block with `v_fma_mix`), the order of the WMMAs against it, and the
compiler's scheduling; and the one effect seen in this session that no
instruction count shows: the same Q6_K kernel took 22.0 ms beside the
`k_mm_q4kl` launches and 27.5 ms beside the f16 Q4_K launches (8B: 45.7
and 53.3), which points at clocks under sustained load (power), not at
the kernels' own instructions. The shader clock during the GEMMs, under
TIE's driver and under amdgpu + KFD, is the next measurement.

The f16 route (`k_mm_q6kh`, and the same GEMM on Q4_K and Q8_0 rows:
128 x 128 tiles, 256 threads, the weights dequantized into LDS as
`dequantize_block_q6_K` does into its buffer, the f32 activations rounded
to f16, one `v_wmma_f32_16x16x16_f16` per tile and 16-deep chunk, no
per-block float steps) is faster for Q6_K than `k_mm_q6kf` (above) but
not committed: on the V710 its outputs are wrong (fast logits max |d|
20-28), while the emulator gives its NumPy model's bytes. Its integer
cases (every sum exact) fail through TIE's driver with the WMMAs fully
serialized too, so it is not a hazard; six diagnostic cases (identity
and all-ones weights or activations) show both the weight and the
activation tiles wrong as the WMMA reads them, matching no transposition
or half-swap of the operands the emulator models. The emulator's f16
WMMA has only been checked within a tolerance before (`k_attn_f`), so
its f16 operand model, or the gfx11 16-bit conversions as `k_mm_h` uses
them (`v_cvt_f16_f32`, `v_pack_b32_f16`; `k_attn_f` packs with
`v_cvt_pk_rtz_f16_f32`), is what a runner that dumps the GPU's output
buffer has to settle first (`rdna-run/s21`: the kernel and the cases;
settled in session 22, below: the GEMM was right, its input stride
wrong).

Exact mode is untouched (the new rows are fast rows); on this host
`TIE_EXACT=1` gives the CPU engine's bytes on all three models with 16
and 600 ids (`5e2e2380` / `027db1c2`, `c44f2032` / `78a0415e`,
`d921a584` / `df7b653c`).

### Clocks, the f16 WMMA, and the bar on one host (session 22)

Measurement kernels (no op uses them): `k_clk` (`k_clk.inc`: one wave
reads the 100 MHz reference clock, `s_sendmsg_rtn_b64`, and the shader
cycle counter, `s_getreg_b32 HW_REG_SHADER_CYCLES`, around a spin) and
`k_wt_f16` / `k_wt_cvt` (`k_wt.inc`: one f16 WMMA with its operands
straight from memory, and the f16 conversions). `g11run DIR GPU dump`
writes every buffer a case flags (`kcase.py` `dump=True`) as the GPU
left it, pass or fail, so cases can be decoded offline
(`rdna-run/scripts-vf/probes22.py`, `decode22.py`).

The clocks. The shader clock measured by `k_clk` between 160
back-to-back launches of a GEMM on a Qwen3-4B gate|up shape (Q6_K: the
down shape; random weights and activations), MHz once the load has
settled (one NV24 host, `rdna-run/s22`):

| launches | MHz |
|---|---|
| idle | 1,260 |
| `k_mm_q4kf` / `k_mm_q4kl` | 1,850-1,910 / 1,850-1,880 |
| `k_mm_q80f` / `k_mm_q80l` | 1,200-1,320 / 1,680-1,720 |
| `k_mm_q6kf` / `k_mm_q6kh` (f16) | 1,760-1,800 / 1,600-1,620 |
| `k_mm_q4kh` (f16, not in the pack) | 1,250-1,330 |

Each run starts at 2.0-2.3 GHz and settles within 20-50 launches. On
the same host under amdgpu + KFD, amdgpu's own report (`amdgpu_pm_info`,
sampled every 20 ms while `llama-bench -p 512 -r 30` ran Qwen3-8B)
puts llama.cpp's prompt at 2,160-2,240 MHz (median 2,223; the DPM
state the same) and 124-131 W (the VF's PPT sensor; up to 158 W). The
methods differ (a probe after each launch against the SMU's reading),
but the ratio is the gap: `k_mm_q4kl`'s 117.9 ms at 1,850 MHz would be
98 ms at 2,220 against llama.cpp's 102.3, `k_mm_q80l`'s 132.8 ms 103
against 108.2. amdgpu itself sets nothing for this on a VF:
`amdgpu_dpm_switch_power_profile` returns at once for SR-IOV (so KFD's
COMPUTE workload profile is never sent), the VF has no
`pp_power_profile_mode`, and its trace (session 1) sends the SMU no
workload or clock message; there is no driver setting to copy. What
sets the clock under load is the power and current limits against what
the kernels draw, and the same kernel's clock moves with its neighbours
(session 21's Q6_K). Whether TIE's kernels draw more than llama.cpp's
for the same work, or TIE's driver leaves something on the VF that
amdgpu does not, is the next measurement: TIE's GEMMs under amdgpu +
KFD with the same sampling.

The f16 WMMA. One `v_wmma_f32_16x16x16_f16` with one-hot operands (32
cases) gives the emulator's operand and result layout exactly (A: lane m
row m, VGPR j halves k = 2 j, 2 j + 1; B: lane n column n; D: VGPR i,
lane l = (2 i + l / 16, l % 16); lanes 16-31 must repeat 0-15: with
other values there the result changes), and `v_cvt_f16_f32` +
`v_pack_b32_f16` round to nearest even as the emulator's. But the
V710's WMMA does not sum exactly: sixteen products of small integers
come out a few f32 ulps of the largest product off (-13 as
-13.0000038, 6 as 5.9999952), and a value carried through further WMMAs
as C moves too (3 as 2.9999998). The emulator's sum is exact, so f16
WMMA kernels are held within a tolerance on the emulator and dumped and
compared offline on a GPU (`kcase.py`: a buffer with `tol` and `dump`).
Session 21's wrong f16 GEMM outputs were not this: its GEMM was right
(within 2e-5 of the model on the GPU) but read the f32 activations at a
row stride of K, and the down projection's input (SwiGLU writes `gu` in
place, rows 2 ff apart) is not K apart. `k_mm_q6kh` (`k_mm_h.inc`) now
reads FMT_Q8E rows like every other prompt GEMM (x = fl(q xs), then
f16): fast logits as fork main's (600 ids: max |d| 0.127 / 0.156,
top token the CPU's), exact mode's bytes unchanged on all three models
with 16 and 600 ids. On this host it is not faster: Qwen3-4B's Q6_K
GEMMs 21.3 ms against `k_mm_q6kf`'s 23.0, Qwen3-8B's 46.2 against 46.0,
`lbench` within the runs' spread; its row is off (`MMH_ROWS`).

The bar on the same host (llama.cpp 3f4c934 built there with ROCm 10.0,
`llama-bench -fa 1`; TIE fork main 7ea53ed9, `lbench 512 128`):

| model | TIE prompt | llama.cpp pp512 | TIE decode | llama.cpp tg128 |
|---|---|---|---|---|
| Qwen3-4B Q4_K_M | 3,210-3,222 tok/s | 3,365 | 106.1 tok/s | 102.6 |
| Qwen3-4B Q8_0 | 3,373 | 3,639 | 73.9 | 65.4 |
| Qwen3-8B Q4_K_M | 1,804-1,818 | 1,878 | 60.2-60.5 | 62.7 |

| a 512-token prompt (ms) | TIE | llama.cpp (rocprofv3) |
|---|---|---|
| Qwen3-4B Q4_K | 117.9 (`k_mm_q4kl`) | 102.3 |
| Qwen3-4B Q6_K | 23.0 (`k_mm_q6kf`) | 18.5 (dequantize 2.6, convert 2.2, hipBLAS 13.7) |
| Qwen3-4B Q8_0 | 132.8 (`k_mm_q80l`) | 108.2 |
| Qwen3-8B Q4_K | 214.6 | 198.0 |
| Qwen3-8B Q6_K | 46.0 | 33.6 (5.8, 3.1, 24.7) |

### TIE's kernels under amdgpu + KFD: the clock is the memory type (sessions 24-26)

Two instruments (no op and no build uses them; amdgpu stays out of
TIE's path): `tests/hw/kfdrun.py` runs g11run's cases (`kcase.py`'s
files and `image.bin`) under amdgpu + KFD through ROCm's HIP runtime.
`image.bin` becomes an amdgcn code object as LLVM lays one out (the
image as `.text` with a symbol at each launched kernel's code, each
launched descriptor copied into `.rodata` as its `.kd`, metadata naming
the kernarg size); each launch gets the case's grid, block and LDS. It
compares the expected bytes as g11run does, dumps what a case flags
(`--dump`), and with `--secs S` loops a case for S seconds and prints the
window. `tests/hw/gpumetrics.py` samples amdgpu's `gpu_metrics` (v1.3:
gfx clock, socket power, VDDGFX, UMC activity, temperatures, throttler
bits) every 20 ms and summarises windows. Under KFD all 79 kernel cases
and session 23's 15 probe cases pass byte for byte (`rdna-run/s26`).

The probe cases (`rdna-run/scripts-vf/probes23.py`): 640 back-to-back
GEMMs (512 tokens, random weights) or 960 GEMVs (each over three to
twelve copies of the matrix, more bytes than the infinity cache) with
`k_clk` every 32 or 48 launches; the realtime stamps give the us a launch.
One NV24 host (session 26), the same cases on TIE's driver and on KFD,
and llama.cpp's MUL_MAT on the same shapes (`test-backend-ops perf`
with a test file; Q6_K past 128 tokens is its dequantize + hipBLAS
route):

| a launch (us) at MHz | TIE's driver | KFD, TIE's kernel | KFD, its buffers uncached | llama.cpp (KFD) |
|---|---|---|---|---|
| 4B gate 9728 x 2560, `k_mm_q4kl` | 1,132 at 1,649 | 825 at 2,123 | 1,124 at 1,662 | 894 at 2,113 |
| 4B gate, `k_mm_q80l` (Q8_0) | 1,120 at 1,484 | 772 at 2,019 | | 835 at 1,970 |
| 4B gate, `k_mm_q80f` | 1,214 at 1,262 | 736 at 1,981 | 1,135 at 1,353 | |
| 4B down 2560 x 9728, `k_mm_q6kf` / `k_mm_q6kh` | 1,394 / 1,420 at 1,664 / 1,513 | 999 / 813 at 2,201 / 2,049 | | 1,322 at 1,544 |
| 8B gate 12288 x 4096, `k_mm_q4kl` | 2,215 at 1,649 | 1,658 at 2,071 | | 1,818 at 2,103 |
| 8B down 4096 x 12288, `k_mm_q6kf` / `k_mm_q6kh` | 2,899 / 2,941 at 1,637 / 1,631 | 2,108 / 1,688 at 2,111 / 2,026 | `k_mm_q6kh` 2,681 at 1,306 | 2,540 at 1,356 |
| 8B gate\|up GEMV 24576 x 4096 | 173.3 (327 GB/s) | 161.9 (350 GB/s) | 220.5 (257 GB/s) | |
| 8B o GEMV 4096 x 4096 | 32.4 (291 GB/s) | 35.2 (268 GB/s) | 37.7 (250 GB/s) | |
| 8B down GEMV, Q4_K / Q6_K | 89.9 / 126.8 | 91.0 / 124.1 | | |

(TIE's driver: the shader clock by `k_clk`; KFD: `gpu_metrics`' median
over the second half of a 4-5 s loop, `k_clk` within 30 MHz of it.)
Under KFD every GEMM, TIE's and llama.cpp's, runs at the VF's power
limit: 127-131 W with the PPT0 throttler bit set in every sample, so the
clock is what the limit leaves. TIE's kernels at that clock are faster
than llama.cpp's on every shape (Q4_K 8-9%, Q8_0 8%, Q6_K through
`k_mm_q6kh` 39-50%). The same kernels on TIE's driver run 25-40%
slower, nearly all of it clock: cycles a launch agree within 7%
(`k_mm_q4kl` 1.87 M cycles on TIE's driver against 1.75 M under KFD).

What costs the power is the memory type. The same kernels under KFD on
buffers allocated uncached (`KFDRUN_MALLOC_FLAGS=3`, MTYPE UC) reproduce
TIE's driver: `k_mm_q4kl` 1,124 us at 1,662 MHz (TIE's driver 1,132 at
1,649), `k_mm_q80f` 1,135 at 1,353 (1,214 at 1,262), at the same 130 W,
with the memory controllers 26-27% busy against 7-8% cached (UMC
activity): every reuse a GEMM gets from GL2 goes to DRAM instead, and
DRAM traffic costs power the shader clock then does not get. That is
also why `k_mm_q80f` (more global loads, its reuse in GL2) settled
lowest on TIE's driver and why the GEMVs read 6% less (gate|up 327 GB/s
against 350). Fine-grained buffers (`=1`) behave as the default. So
TIE's VMID 0 VRAM, reached through the system aperture whose MTYPE the
driver sets to UC as amdgpu does for its own kernel mappings
(`GCMC_VM_MX_L1_TLB_CNTL` 0x1859), is uncached for the shaders; session
20's `TIE_AMDVF_MTYPE=nc` (0x0059) read back but changed nothing
measurable, so on the VF that register is not what reaches GL2 for
these accesses, or not alone. The fix is in TIE's driver: VRAM mapped
cacheable for the kernels, either by the MTYPE that does reach GL2 for
system-aperture accesses, or by VMID 0's page table (PTE MTYPE NC, as
KFD maps VRAM) in place of the aperture. (Done: the next section.)

Decode: llama.cpp's tg128 on this host is 99.96 / 64.6 / 61.0 tok/s
(Qwen3-4B Q4_K_M, Q8_0, Qwen3-8B), TIE 98.2 / 74.7 / 55.9-57.7. The
GEMV half of the gap is the same uncached memory (above); four or two
waves a workgroup for `k_mv_q4kf` / `k_mv_q6kf` (session 24, the same
bytes) moved Qwen3-8B's decode by -2% to +2% across two hosts, within
the runs' spread, and are not kept. The k_mm_h row (`MMH_ROWS 1`)
passes `test-gfx11-prompts` and the other no-GPU tests (session 24) and
is within the spread end to end on TIE's driver; under KFD
`k_mm_q6kh` is 19-20% faster than `k_mm_q6kf`, so it is the Q6_K row to
turn on once VRAM is cached.

### TIE's VRAM cached for its kernels (sessions 27-28)

How amdgpu and KFD map VRAM: amdgpu's own kernel mappings in VMID 0 go
through the system aperture (physical, `GCMC_VM_MX_L1_TLB_CNTL` MTYPE UC,
`gfxhub_v3_0_init_tlb_regs`), and the GART's PTEs are UC too; KFD's
buffers go through the process VMID's page tables, whose VRAM PTEs carry
MTYPE NC (`gmc_v11_0_get_vm_pte`: AMDGPU_VM_MTYPE_DEFAULT is NC), and GL2
caches NC. SH_MEM_CONFIG has no MTYPE on gfx11 (address mode, alignment,
instruction prefetch, ICACHE_USE_GL1), and nothing in the MQD or the
COMPUTE_* registers sets the data's cache policy. On the VF the host owns
GCVM_L2_CNTL* and the identity aperture (`if (amdgpu_sriov_vf) return`);
the system aperture registers are VF copies amdgpu writes once, but for
TIE after bring-up the RLC refuses `GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR`
(error 0x810028ee, session 27), so the aperture, which covers the whole
framebuffer, cannot shrink; and its MTYPE register reads back what TIE
writes (session 20) without changing what reaches GL2.

So TIE's VRAM gets a second, cached view, as KFD's: VMID 0's page table
(`gfx_vm0_pt`, `gpu/amd/gfx.inc`; the process queue's 4-level tables with
2 MB pages, `uq_page_tables`, now at a chosen VA) maps VA 0x4000_0000_0000
+ x onto VRAM x with MTYPE NC, and the shim maps BAR0 for the CPU at the
same VA, so CPU VA == GPU VA still holds. Every `kfd_alloc` buffer, the
code, the kernel arguments and the IBs live in that view; the driver's
own rings, MQDs, fences, EOPs and firmware keep their MC addresses
(`vmc`, below VO_CODE) and stay in the aperture, uncached, as before.
Coherence is the encoder's existing protocol: each IB starts with a full
acquire (GL2 written back and invalidated: what the CPU or a DMA wrote is
seen), launches inside an IB share GL2, and the IB's fence is a
RELEASE_MEM that writes GL2 back first (gfx_v11_0_ring_emit_fence's
GL2_WB) with the fence value itself past GL2 (CACHE_POLICY 3), so results,
logits and the CPU's polling see memory. This is the shim's default;
`TIE_AMDVF_VRAM=uc` keeps the aperture for comparison.

The GL2 hit probe (one 2.4 MB Q4_K matrix reread by `k_mv_q4kf`, 960
launches) reads 450 GB/s through the aperture and 626-628 through the
cached view. The probe cases on TIE's driver, one host (session 28,
`TIE_AMDVF_VRAM=uc` against the default; session 27's host within 3%),
us a launch at the settled MHz:

| launch | aperture (uc) | cached | under KFD (session 26) |
|---|---|---|---|
| 4B gate `k_mm_q4kl` | 1,126 at 1,651 | 788 at 2,263 | 825 at 2,123 |
| 4B gate `k_mm_q80l` | 1,096 at 1,501 | 737 at 2,156 | 772 at 2,019 |
| 4B gate `k_mm_q80f` | 1,186 at 1,267 | 730 at 2,037 | 736 at 1,981 |
| 4B down `k_mm_q6kf` / `k_mm_q6kh` | 1,398 / 1,401 | 984 / 782 | 999 / 813 |
| 8B gate `k_mm_q4kl` | 2,221 at 1,641 | 1,560 at 2,258 | 1,658 at 2,071 |
| 8B down `k_mm_q6kf` / `k_mm_q6kh` | 2,900 / 2,963 | 2,017 / 1,623 | 2,108 / 1,688 |
| 8B gate\|up GEMV | 171.9 (329 GB/s) | 156.9 (361) | 161.9 (350) |
| 8B down GEMV Q4_K / Q6_K | 89.9 / 126.8 | 84.7 / 119.1 | 91.0 / 124.1 |

The clock comes back (1.3-1.7 GHz to 2.0-2.3) and TIE's kernels are now a
little faster on its own driver than under KFD. With the cache on,
`k_mm_q6kh` beats `k_mm_q6kf` by about 20%, so its row is on (`MMH_ROWS 1`;
`test-gfx11-prompts` passes with it, sessions 24 and 28), and two waves a
workgroup for `k_mv_q4kf` / `k_mv_q6kf` (`MVF_W 2`, the same bytes) take
Qwen3-8B's decode from 1,927 to 1,873 ms for 128 tokens in both rounds,
so that is the build too (it was within the spread uncached, session 24).

Exact mode: the kernel cases pass 79 of 79 cached and uncached, and
`TIE_EXACT=1` gives the CPU engine's bytes on all three models with 16 and
600 ids, cached (5e2e2380 / 027db1c2, c44f2032 / 78a0415e, d921a584 /
df7b653c; sessions 27 and 28). Fast mode's logits against the CPU
engine's (600 ids): max |d| 0.127 / 0.082 / 0.156, the top token and the
top ten the CPU's.

The bar on one host (session 28: fork main 6e64d937 before, this tree
after but for `MVF_W 2`, whose decode is its own row; llama.cpp 3f4c934
`llama-bench -fa 1` on the same host under amdgpu + KFD), tok/s:

| model | prompt before / after | llama.cpp pp512 | decode before / after | llama.cpp tg128 |
|---|---|---|---|---|
| Qwen3-4B Q4_K_M | 3,008-3,068 / 4,100-4,113 | 3,261 | 100.0-102.0 / 113.5-113.6 | 102.0 |
| Qwen3-4B Q8_0 | 3,241-3,247 / 4,355-4,397 | 3,458 | 73.9 / 75.7 | 64.9 |
| Qwen3-8B Q4_K_M | 1,745-1,755 / 2,266-2,269 | 1,797 | 58.6-59.1 / 66.4 (68.3-68.4 with `MVF_W 2`) | 62.1 |

A 512-token prompt's GEMMs (`TIE_PROF`, session 28) against llama.cpp's
(rocprofv3, session 22's host): Qwen3-4B Q4_K 97.0 ms against 102.3, Q6_K
15.5 (`k_mm_q6kh`) against 18.5; Qwen3-8B Q4_K 179.1 against 198.0, Q6_K
30.6 against 33.6.

### Exact mode's prompt, faster with the same bytes (sessions 29-32)

Exact mode with the cache on (session 29, fork main 6be149ef; lbench
512 / 128 against fast mode and the CPU engine, `threads=24 vnni-avx2`):
a Qwen3-4B Q4_K_M chunk 244 ms (fast 125), the CPU engine's 1,142 ms;
of it `k_mm_q4k` 154 ms, `k_attn` 45 (fast's WMMA attention: 4.4),
`k_mm_q80` 30 (`TIE_PROF`). Exact decode is within 3-5% of fast's (the
same GEMVs' bandwidth), so the work went to the prompt:

- `k_attn_g` (new, `k_attn_g.inc`): exact mode's prompt attention with a
  workgroup per (kv head, row) for the kv head's four query heads (nh =
  4 nkv, the f32 cache): each K row and V element is loaded once for the
  four instead of four times, the softmax steps run per head in the
  same order, and wave w sums head w's S. k_attn's steps, so its bytes
  (the kernel cases `attng_*` against the same reference, one to two
  chunks, 1 to 40 rows); a GROW row ahead of k_attn's, which keeps the
  decode step's split form and the other shapes. The old form re-read
  4.3 GB of K and V a layer from L2 for a 512-token chunk.
- `k_mm_q4k`: the weights are the WMMAs' A operand and the tokens' B, so
  a token's xs / xsum are per lane and a row's fl(float(sc) d), M per
  VGPR from a table in LDS (lane r writes row r's once a sub-block, one
  header load a lane instead of two); the element steps run as dual
  issues two rows at a time, int-to-float is an add (the WMMAs start
  from 0x4B400000, as `k_mm_f`); the next sub-block's loads are in flight
  across this one's steps; and F, then G, meet in 16 KiB of LDS (was 32:
  four workgroups a WGP, now eight).
- `k_mm_q80`: the same rewrite was 2-10% slower (and a form with the old
  layout and dual-issue F steps 1-7%), so it stays as it was. Neither the
  GEMMs' rewrite nor a p table in LDS for k_attn (2-9% slower) is kept.

Variants on one host (session 32; fork main 3171a804 as tie0), the best
of two `TIE_PROF` chunks, ms:

| kernel | 4B Q4_K_M | 4B Q8_0 | 8B Q4_K_M |
|---|---|---|---|
| `k_mm_q4k`: main / 16 KiB combine only / the rewrite | 151.3 / 145.8 / 126.6 | - | 307.6 / 298.7 / 264.0 |
| `k_mm_q80`: main / rewrite / dual-issue F | 29.4 / 31.5 / 31.1 | 145.3 / 161.5 / 155.8 | 65.5 / 67.1 / 71.4 |
| attention: `k_attn` / `k_attn_g` | 44.2 / 17.3 | 47.6 / 18.7 | 46.2 / 18.3 |

The tree as committed (tie4: `k_attn_g`, the Q4_K rewrite, `k_mm_q80` as
main) against main on the same host, lbench 512 / 128, two rounds, ms:

| model | exact prompt before / after | tok/s | fast prompt | CPU engine (session 29) | exact 128 tokens |
|---|---|---|---|---|---|
| Qwen3-4B Q4_K_M | 240.1-241.3 / 192.9-193.7 (-20%) | 2,128 / 2,650 | 124.1 | 1,142 | 1,159 / 1,159 |
| Qwen3-4B Q8_0 | 210.0-211.1 / 184.7-185.1 (-12%) | 2,430 / 2,770 | 117.7 | 1,213 | 1,724 / 1,725 |
| Qwen3-8B Q4_K_M | 440.6-443.0 / 386.3-389.2 (-12%) | 1,159 / 1,320 | 224.1 | 2,016 | 1,946-1,951 / 1,950 |

Exact's prompt is now 1.6x fast's (4B, Q8_0) and 1.7x (8B), from 1.9x,
1.8x and 2.0x, and 5.2-6.6x the CPU engine's (its prompt rate on this
VM's 24 vCPUs). Where a 4B Q4_K_M chunk's 195 ms go now: `k_mm_q4k` 128,
`k_mm_q80` 30, `k_attn_g` 18, the rest 19. Fast mode's prompt and both
modes' decode are main's (fast 124 / 118 / 224 ms, both trees). The
Q8_0 GEMM's time moves with what runs next to it (8B: 65.5 ms under
main, 73.3 in the new tree, the same kernel). Every tree's
`TIE_EXACT=1` logits are the CPU engine's (5e2e2380 / 027db1c2,
c44f2032 / 78a0415e, d921a584 / df7b653c, 16 / 600 ids; sessions 30 to
32, the 16-id ones checked against the CPU engine on the VM), and fast
mode's md5s are main's (6b8cdbc6 / 6df11547, f2cef892 / 6eddf9a2,
13a7b51c / 4264c578).

The VF's mailbox: in one bring-up of four to six the host leaves
REQ_GPU_INIT_ACCESS (msg 1) unanswered (`mbox_poll` -1 after 15 s) once
to three times; the next try is answered at once (READY_TO_ACCESS,
0xfffffe0d00000001 or 0xffffe00100000001 by host) and the run goes on
with the same messages after (sessions 24-32: 6 of 21 bring-ups, 2 of
8, 10 of 43, 9 of 33, 7 of 25, 8 of 45, 11 of 57; 1 to 3 unanswered
tries each). Each costs 15 s at start-up and nothing after; amdgpu after
TIE's driver failed only once (session 24, MES KIQ ring test -110).

A one-token exact prompt on the V710 (session 33, fork main 33436a74)
costs what a decode step does, unlike sm86's before 33436a74: the gfx11
GEMMs want 8 rows or more (`MM_MIN_ROWS`), so a one-row chunk already
runs the GEMVs, `k_mv_q80` on the Q8_0 prompt rows. Three runs a model,
and `TIE_PROF`'s chunk against its decode step:

| model | one-token exact prompt | its chunk (`TIE_PROF`) | a decode step |
|---|---|---|---|
| Qwen3-4B Q4_K_M | 9.3-10.1 ms | 10.6 ms | 9.5 ms |
| Qwen3-4B Q8_0 | 13.9 ms | 14.4 ms | 13.9 ms |
| Qwen3-8B Q4_K_M | 15.8 ms | 16.4 ms | 15.6 ms |

The exact prompts on the GPU against the x86 CPU engine, every logit
(`exact_prompts.sh`): `synth-g4-mix` 1, 3, 5 in chunks of 4, 9 tokens and
Unsloth's Qwen3-4B 1, 3, 5:4, 9, 513, the CPU's bytes (`ad8dfba0` for the
one-token prompt, the A10G's too).

`k_mm_q80` again (sessions 33-34, the best of two `TIE_PROF` chunks,
summed over the three models): the combine in two 8 KiB halves (sixteen
workgroups a WGP) 254 ms against main's 248; that with 128 VGPRs (twelve
waves a SIMD) 263; a 64 x 64 tile (session 34), a wave a 32 x 32
quarter over the whole K loop with its four chains in registers and no
LDS, 272 against 250. All
gave the same bytes on the emulator; none is kept: more waves and a
larger tile both cost time, so the Q8_0 GEMM is not held back by its
occupancy or its combine.

## The gfx10 and gfx12 packs (AMD RDNA2, RDNA4)

Two more kernel packs for the same runtime, programs, host and PM4 encoder:
`gpu/bm/kernels/gfx10` (RDNA2, gfx1030: the Radeon PRO V620, RX 6800/6900,
W6800) and `gpu/bm/kernels/gfx12` (RDNA4, gfx1201: the Radeon AI PRO R9700).
Neither has run on a GPU: the V620s Azure rents refuse every firmware image a
Linux guest loads (docs/GPU-AMD.md, "The Radeon PRO V620"), and no RDNA4 is
rentable. What they are checked against: llvm-mc, the emulator, and the CPU
engine's exact logits through tieops on the emulated GPU.

| piece | gfx10 | gfx12 |
|---|---|---|
| instruction forms | `isa.inc`, `isa_ops.inc` (`tools/gen_isa.py`): the gfx11 pack's macro names, operands and operand numbers, gfx10's machine code; gfx10's software hazards (LLVM's GCNHazardRecognizer for GFX10: VMEM-to-scalar write, SMEM-to-vector write, v_cmpx and EXEC, v_cmpx and permlane, LDS and VMEM across a branch) resolved as the instructions are written | the same, gfx12's machine code: SMEM and 96-bit VGLOBAL formats, s_waitcnt written as s_wait_loadcnt / dscnt / kmcnt, s_barrier as signal + wait, `*_num_f32` min / max, the workgroup ids moved from TTMP9 / TTMP7 to s2..s4 by the descriptor's prologue |
| kernels | gfx11's sources for every kernel RDNA2 can run (GEMVs both modes, norms, quant, SwiGLU, RoPE, attention, embedding, argmax, copy, fast mode's element rows); `k_norm`, `k_attn`, `k_attn_g` re-based for gfx10's 12-bit global offsets (`tools/far.py`); `k_mm_q80`, `k_mm_q4k` by `v_dot4_i32_i8` (RDNA2 has no WMMA) | gfx11's sources as they are, and gfx10's dot4 GEMMs (gfx12's WMMAs take other operand layouts than gfx11's) |
| pack | `ops_pack.asm` (`tools/pack.py`): gfx11's argument writers, predicates, layouts and hooks with the gfx10 table | the same table (`tools/pack.py`) |
| build | `scripts/gpu/ops_gfx10.sh` | `scripts/gpu/ops_gfx12.sh` |

The dot4 GEMMs keep docs/EXACT.md's steps, so they are rows of both modes, as
gfx11's exact GEMMs: a 32 x 32 tile (rows x tokens) a workgroup of four
waves, wave p the 32-blocks b = p (mod 4) in order (chain F[p], and G[p] for
Q4_K); lane l is row l and VGPR i token i; a lane reads its row's block
itself, the 32 tokens' blocks go through the wave's 1,280 bytes of LDS and
come back a token ahead at one address (broadcast); the chains meet in LDS
as in gfx11's. Every prompt GEMM and the fast rows' WMMA forms that gfx11 has
and these packs lack (fast mode's 64 x 128 GEMMs, the f16 Q6_K GEMM, fast
prompt attention on WMMA) fall to the next matching row: the dot4 GEMMs, the
GEMVs (fast mode's Q6_K prompts), `k_attn_g`.

Checks (`make test-gfx10-isa test-gfx10-kernels test-gfx10-prompts`, and the
`gfx12` three; the prompts on x86-64 Linux), December 18, 2026:

| check | gfx10 | gfx12 |
|---|---|---|
| every form (self-test) and every kernel of the image against llvm-mc | the self-test and 16 kernel sources, LLVM 23 (Homebrew) and LLVM 18 (Ubuntu 24.04) | the self-test and 16 kernel sources, LLVM 23 and LLVM 18 |
| gfx11's kernel cases on the image, both wave orders, perturbed rcp / sqrt | 84 cases, 168 runs, all the reference's bytes | 84 cases, 168 runs, the same |
| exact prompts through tieops on the emulated GPU against the x86 CPU engine (`synth-g4-mix`, the LM head's first 2,048 logits) | 1, 3, 5 in chunks of 4, 9 tokens: `d4f8ab84`, `ec111ae0`, `f3fdbef0`, `0034c918`, the CPU's bytes (the 9-token prompt through the dot4 GEMMs) | the same four prompts, the same four md5s: the CPU's bytes |

LLVM 20's hazard recognizer (`tests/hazards.py`) adds nothing to gfx10's
kernels. It adds waits to every gfx12 kernel: `s_wait_alu` where an SGPR that a
VALU has read is written by a SALU and read again. The gfx12 pack lacks them,
so don't run it on a card yet.

What only a GPU can settle is gfx11's list ("On the GPU" above) for these
ISAs, the gfx10 hazard rules as written here, and speed: the GEMMs are a
first port of the design, not tuned against llama.cpp's RDNA2 MMQ (dp4a)
kernels on hardware.

## The engine

`gpu/bm/engine.asm` loads the op runtime's blob and asks `ops_probe`
whether a program serves the GGUF (architecture, every tensor present, types
in the program's lists, layouts in the pack). If none does, the same memory
takes upstream's bare-metal Qwen3.5 engine (`00-engine/baremetal/qwen35`),
which serves the Qwen3.5 files the op runtime does not yet: `qwen35moe`, and
Q8_0 / F16 / BF16 / IQ4_XS projections. Sampling above temperature 0 reads
the logits from either blob (`logits_va`, `vocab`; the build passes each
blob's symbol offsets).

## Exact mode

Exact mode on the GPU is the CPU's: the same model and input give the bytes
`docs/EXACT.md` defines, on every GPU and every CPU. That file is the
contract; a GPU kernel keeps every floating-point step it writes down and
may change everything else. Fast and exact are two kernel choices behind the
same op: a pack row's `PE_MODE` says which modes it serves, and the runtime
records a run's graphs in one mode (`ops_mode`: `PM_FAST` 1, `PM_EXACT` 2).
The sm86 pack's exact rows for the dense family (Qwen3:
`gpu/bm/kernels/sm86/exact_rows.inc`, kernels `exact_*.inc`) are `PM_EXACT` (`EROW`): `TIE_EXACT=1
tieops ...` records with them; `TIE_EXACT=t` also takes the rows still
under test (`PM_XTEST`: the Q8_0 one-token GEMV, which no Q4_K_M file
runs). An op without an exact row stops the runtime with `no kernel for an
op (ops_err 0x00000102 ...)` (op 1, cause 2): an exact request never gets
fast bytes. Fast mode's rows, graphs and bytes are unchanged. In exact mode the
program's KV cache is f32 (`EXACT`, 1 in exact mode, in a program's
expressions), and the scratch forms are `FMT_Q8E` only.

*Rows that no card has run.* A kernel that only the emulator has run is not
taken by a normal start. Its fast row is a `TROW` (`PM_FTEST`), its exact row an
`XROW` (`PM_XTEST`), both in `tie_rows.inc`. A model that needs such a row does
not start. The engine's last line says: "fast mode is switched off for this model:
no card has run its kernels right yet (the CPU engines run it)", and the Go
server stops with it. For a test, `TIE_FAST=t` takes the fast ones and
`TIE_EXACT=t` the exact ones: tieops reads both, tie-gpu the first. When a card
has run a row, it becomes a `ROW` or an `EROW`. Today these are the Mamba-2 models'
fast rows but Nemotron 3 Nano 4B's. `GROW` and `GXROW` are such rows too, which some GPUs
take with some of Gemma 4's models ([there](#gemma-4-12b-31b-26b-a4b)). Gemma 4's other rows have run, but not with every
model of the family: `gpu/bm/runtime/ops/ran.inc` lists the ones that start,
`gpuRan` in `server/internal/imagebuild/gpu.go` the ones that it builds.
A model that ran on some GPUs only is kept to them by `x_ran`
(`exact_moe_args.inc`): the mixtures of experts and Nemotron 3 Nano 4B in exact
mode, Muse Glimmer and gpt-oss in both.

The bare-metal image takes the mode from the user data (`TIE_EXACT=1`) or
`LLM.CFG` (`engine_args=--exact`), the VFIO worker from `--exact`:
`gpu/bm/engine.asm` writes `PM_EXACT` to the blob's `ops_mode` before it
probes the file (gpu/README.md).

The rows' kernels are checked byte for byte against the contract's reference
(`tests/exact/ref/exact_ref.c`, `scripts/gguf_to_asmbin.py`'s widening) on a
SASS emulator, without a GPU: `tests/exact/gpu/test_xmath.py` (division,
square root, exp), `test_xrows.py` (quantization, RMSNorm, the GEMVs and
GEMMs), `test_xmoe.py` (the same on GGUF blocks, and the experts'),
`test_xk64.py` (Q8_0 rows of 128 k + 64 values, such as gpt-oss's 2,880),
`test_xattn.py` (q/k norm + RoPE + KV store, attention with chunks
of 512 and the merge, the Q6_K embedding, SwiGLU, the load-time Q8_0 rows),
each instruction under a scoreboard and latency audit
(`scripts/gpu/xemu`): among its rules, a register a memory op or shuffle
reads (address or data) is overwritten only after a wait on that op's
read or write scoreboard, since the LSU reads it when it serves the op,
which under load can be any time later. A whole model's launches run on the emulator too:
link `tieops` against the tracing NVRM with `TRACE_DATA=1`
(`scripts/gpu/trace/link.sh`), run it, and `scripts/gpu/xemu/replay.py`
runs the trace's launches and writes the prompt's logits, to compare with
the CPU engine's `--dump-logits` on a small file (`aarch64/tests/gen_gguf.py`'s
`synth-g4-mix.gguf`: the tensor types of a Q4_K_M file).
`scripts/gpu/exact_prompts.sh` makes that comparison for a list of prompts,
on the emulator (`--emu`, the LM head's first rows) or on a GPU box (every
logit), and `make test-exact-gpu-prompts` (in the GPU workflow) runs it on
the emulator for the prompts the runtime treats apart: one token, three
(B < 8: the GEMVs), a one-token tail after a chunk of four, and nine.

One-token prompts (Thu Dec 17, 2026; an A10G and an L4, fork main
b59ba5b1 against the fix, `exact_prompts.sh` against the x86 CPU engine,
every logit): before, a one-token prompt's exact logits were not the
CPU's on files with Q6_K projections (Unsloth's Qwen3-4B Q4_K_M `7caa66e3`
against `ad8dfba0`, `synth-g4-mix` `b2d983ef` against `63414fa5`, on both
GPUs); after, they are, as are prompts of 2, 3, 7 and 9 tokens and
one-token tails (513 tokens in chunks of 512 on Qwen3-4B, 257 in chunks of
256, 9 in chunks of 8 and 2 in chunks of 1 on `synth-g4-mix`), which were
already. Qwen's Qwen3-4B and 8B keep the md5s above (`6e143fd2` /
`0e7ea3d5`, `6cb8bbda` / `3bb34be3`, the 832 ids also in chunks of 100).
Fast mode is unchanged: the same tokens and lbench times, and fast launch
traces equal main's. `synth-g4-mix` has 512 positions: a longer prompt
(513 ids) gives other logits than the CPU engine's before and after the
fix alike, since the runtime stops reading a prompt at the context's end
(`lo_prefill`).

A one-token exact prompt then took the chunk graph's time (Unsloth's
Qwen3-4B: 8.7 ms before, 29.9 ms after on the A10G; 15.0 / 31.9 ms on the
L4): at B = 1 its matrix products ran the GEMMs (`k_x_mm_q4k`,
`k_x_mm_q80`: a CTA a 64-row tile for 32 tokens, one of them real; 95% of
the chunk, `TIE_PROF`). Since December 18 an exact one-row chunk takes the
one-row rows where the table lists them first (`bclass_fam_ok`): the
GEMVs on the chunk's own weights, the Q8_0 prompt rows included
(`k_x_mv_q80`, an exact row now), the same steps per (row, token) as the
GEMMs. On the A10G (fork main 5d6c33b3 against the change, three runs):

| one-token exact prompt | before | after |
|---|---|---|
| Unsloth Qwen3-4B Q4_K_M | 29.7-29.8 ms | 9.60-9.75 ms |
| Qwen Qwen3-4B Q4_K_M | 29.8-29.9 ms | 9.61 ms |
| Qwen Qwen3-8B Q4_K_M | 52.6-53.1 ms | 16.2-16.3 ms |

The 4B chunk's matrix products 28.4 ms to 8.1 (`k_x_mv_q4k` 5.0 ms, the
Q8_0 prompt rows' `k_x_mv_q80` 2.4, the head 0.74). Every prompt's exact
logits are the CPU engine's before and after (`exact_prompts.sh`, every
logit: `synth-g4-mix` 1, 3, 5 in chunks of 4, 9, 2 in chunks of 1;
Unsloth's 4B 1, 2, 7, 513; Qwen's 4B and 8B one token; their standard and
832-id prompts the published md5s), fast mode's launch traces and tokens
are main's, and exact launch traces differ only in a one-row chunk's
matrix products.

On the GPUs (Wed Dec 16, 2026; gpuexact 3b6d9aa0 to d2bc2df7, the standard prompt's
32 tokens and an 832-token prompt's 64, the prompt's logits): Qwen3-4B,
Qwen3-8B and Qwen3-14B Q4_K_M give the CPU engines' exact bytes on the
A10G (sm86) and the L4 (sm89, the same pack), every run: five of each
prompt per model and GPU, and the long prompt once more in chunks of 100
tokens (logits md5 `6e143fd2` / `0e7ea3d5`, `6cb8bbda` / `3bb34be3`,
`2432fd7c` / `7cc95547`, the same from the x86 and the arm64 CPU
engines). lbench 512 / 128 on the A10G, exact against fast: prompt 340 /
66 ms (4B), 640 / 117 ms (8B), 1,270 / 207 ms (14B); 128 tokens 1.70 /
0.78 s, 2.99 / 1.28 s, 5.11 / 2.26 s. On the L4: 288 / 88, 709 / 172,
1,454 / 328 ms; 2.75 / 1.40, 4.62 / 2.42, 8.37 / 4.33 s.

### Exact mode over HTTP

Tue Dec 22, 2026: the no-OS images of Unsloth's Qwen3-4B Q4_K_M
(`nvidia-ga10x`, `nvidia-ad10x`) on AWS, booted with `TIE_EXACT=1` in the
user data, against `server/` with the x86 CPU engine and `TIE_EXACT=1` (a
Xeon 8488C) sent the same `/v1/chat/completions` requests. Compared: the
whole text, the prompt and generated token counts, the finish reason.

| GPU | requests | the CPU server's answer |
|---|---|---|
| A10G (g5.xlarge) | 13 | 13 |
| L4 (g6.xlarge) | 13 | 13 |
| L40S (g6e.xlarge) | 13 | 13 |

The 10: prompts of 23 to 4,507 tokens, up to 160 tokens written, thinking
off; seven greedy and three sampled with a seed (temperature 0.7 or 0.8), two
of them with a history. The other three: greedy prompts of 513, 1,025 and
1,537 tokens, each ending in a chunk of one token. The CPU server gave the
same 13 answers at 3 and at 8 threads. One boot per GPU: the L4's image from
the code of ee41af20, the A10G's and the L40S's from before Qwen3.5's exact
rows.

Exact mode reads long prompts slowly. Whole requests, one run each:

| request (prompt tokens) | | A10G | L4 | L40S |
|---|---|---|---|---|
| 28, 128 written | exact | 1.45 s | 2.19 s | 1.00 s |
| | fast | 0.91 s | 1.56 s | 0.77 s |
| 2,040, 128 written | exact | 7.15 s | 7.35 s | 4.21 s |
| | fast | 1.58 s | 2.37 s | 1.08 s |
| 4,507, 160 written | exact | 20.02 s | 19.16 s | 10.74 s |
| | fast | 3.13 s | 3.10 s (104 written) | 1.90 s |

Qwen3.5-4B Q4_K_M (Unsloth's, main 65c8da5c), the same day and the same way
(the CPU server at 8 threads): 18 of 18 answers the CPU server's on the A10G,
the L4 and the L40S, one boot each. The 18: the 13 requests above (up to 4,552
prompt tokens with this model's template), three more greedy ones that write
past position 1,024 (up to 400 tokens written), and one with thinking on, greedy
and seeded. Whole exact requests, one run each:

| request (prompt tokens) | A10G | L4 | L40S |
|---|---|---|---|
| 516, 35 written | 0.93 s | 1.22 s | 0.59 s |
| 2,072, 128 written | 4.45 s | 5.18 s | 2.76 s |
| 4,552, 160 written | 9.41 s | 10.07 s | 5.96 s |

The GPU container (`container.sh nvidia-ga10x`, ee41af20) of Qwen3-4B under
Docker 29.1.3 on a g5.xlarge, exact mode (now `-e TIE_EXACT=1`): 13 of 13 answers the
CPU server's. Its program (`tie-gpu` on VFIO) on another g5's host behind the
Go server, not inside Docker: 13 of 13 too, and in fast mode the no-OS
image's 13 answers on that card. Given Qwen3.5-4B before its exact rows were in
the pack, the program did not start (`no kernel for an op`, exit 2).

Where a long prompt's time goes (`tieops bench`, Qwen3-4B, the A10G, 3 runs
within 0.3% of each other):

| prompt tokens | exact | fast |
|---|---|---|
| 512 | 169 ms | 66 ms |
| 1,024 | 471 ms | 139 ms |
| 2,048 | 1,492 ms | 316 ms |
| 4,096 | 5,035 ms | 781 ms |

`TIE_PROF`: at 4,096 tokens attention (`k_x_attn_t`) is 79% of the exact
prompt's time and the matrix products 18%; at 512 tokens 23% and 69%. A token
written after 4,096 takes 75 ms, 89% of it attention (`k_x_attn`).

Not run: `engine_args=--exact` in `LLM.CFG`.  Every model with exact rows, in the
container on an A10G, an L4 and, but for the mixtures of experts, an L40S: [gpu/README.md](../gpu/README.md#what-the-images-serve).

How the exact rows map the CPU engines' choices:

- Decode graphs (generating) read the file's Q4_K and Q6_K rows (GEMVs, eight lanes
  a row: each lane's integer totals of 16 bytes of weights a step, the four
  residue chains in lanes 0 and 2 of the row, which take the other lanes'
  totals by shuffles in block order); prompt chunks read the Q4_K rows
  and, for a layer's Q6_K matrices and for the Q4_K `attn_q` and `attn_k` of
  a layer whose `attn_v` is Q6_K, Q8_0 rows made at load on the GPU
  (`LAY_Q8ROWS`, `pack_derive_alt`, `k_x_cv_q6k` by the integer route,
  `k_x_cv_q4k` by the float route); a prompt is read through chunk graphs
  only, one-token prompts and one-token tails too (before December 17,
  2026 a one-token call ran the decode graph, which reads the file's Q6_K
  rows: on files with Q6_K projections its logits were not the CPU's). The
  LM head reads the file's rows.
- Attention: a CTA per (kv head, token), a warp per query head; scores a
  lane per position, `o` lanes over head_dim; with more than one chunk of
  512 a first pass keeps each chunk's max and sum and a second runs the
  merge in chunk order (`k_x_attn`). Groups of 4 run other layouts of the
  same steps ("Exact attention for long prompts" below); a chunk's rows with
  a larger group (`k_x_attn_t`) read K through a shared tile of 32 rows that
  warps 0 .. 3 fill with coalesced loads, so the group reads each row once.
- Norm and quant: a held norm whose reader takes `FMT_Q8E` (every matrix
  product) runs `k_x_norm_q` for up to 16 rows: sixteen warps a row, each
  with the sum of squares' same steps, then the row's 32-blocks quantized
  in parallel, so a decode step's norms need no quant launch. A chunk's
  rows run `k_x_norm`, then `k_x_quant`.
- Prompt GEMMs (`k_x_mm_*`): a CTA tile of 64 rows x 32 tokens, the grid
  token tiles first (the CTAs on the GPU at one time share row tiles, so a
  tile's weights come from DRAM once); each k-step's operands in one of two
  register sets, the next step's loads issued before the step's IMMAs.
- `TIE_DUMP_LOGITS=PATH tieops MODEL ids FILE N` writes the prompt's logits
  (float32, the CPU engine's `--dump-logits`).

### Exact mode for Qwen3.5 dense (December 22, 2026)

`qwen35.asm`'s exact rows on sm86 (`exact_q35_rows.inc`; kernels
`exact_q35.inc`, writers and predicates `exact_q35_args.inc`) serve a file
with Q4_K, Q5_K and Q6_K matrices and Q8_0, F32 or Q4_K `ssm_alpha` /
`ssm_beta` (Unsloth's Qwen3.5-4B Q4_K_M). The matrices are read from rows made on the
GPU at load (`x35_derive`), beside the file's blocks: Q4_K as the dense
pack's rows (`LAY_Q4ROWS`), Q6_K and Q5_K as Q8_0 rows (`LAY_Q8ROWS`; the
CPU loaders' integer and float routes). Prompts, decode and the LM head all
read them (`wsel`), so the dense family's exact GEMMs and GEMVs serve every
matrix. This costs about the weights' size again in device memory, which
the context's size counts (`alt_bytes`). The steps the dense family does not
have:

| op | exact row |
|---|---|
| `matmul` (`ssm_alpha`, `ssm_beta`) | `k_x_dot_q8g`, `k_x_dot_f32g`, `k_x_dot_q4kg`: f32 dots over the file's Q8_0, F32 or Q4_K blocks as floats, 32 lanes and the tree; at most 64 rows. A file with another type there is refused in exact mode |
| `conv_l2` | `k_x_conv35`: a warp a head and token, the 4-tap fma chain, silu, the q / k norms; then `k_x_cstate35`, the state after the chunk |
| `delta` | `k_x_gate35`: decay and beta in binary64 as the CPU's; then `k_x_delta35`: a CTA a value head, its 128 x 128 state in registers, the chunk's tokens one after another. Under test (`TIE_EXACT=t`), not on a card yet: `k_x_delta35p` (`exact_delta35.inc`) for 8 tokens or more, a warp for 32 of a head's columns, which goes over the keys once a token and not twice, with the tokens' inputs loaded ahead |
| `gated_norm` | `k_x_gnorm35` |
| `rope_kv`, `attention` | `k_x_rope35`, `k_x_attn35` and (a group of 4, a prompt) `k_x_attn35_t`; for groups of 4, 6, 7 and 8 `k_x_attn35_b` (a prompt) and `k_x_attn35_c` (one token): heads of 256, 64 rotary dims, the output gate; the attention steps are `k_x_attn`'s |
| `ffn_glu` | gate and up by the Q4_K GEMM or GEMV, `k_x_swiglu` |

The per-run RoPE rows (`rope_angles`) are the CPU engines' binary64
frequencies, sines and cosines in exact mode, x87's as before in fast mode.
`k_x_gate35`'s reciprocal (an f32 seed, three Newton steps) equals the
correctly rounded one on 700 million divisors but for the mantissa of all
ones, one binary64 ulp low; that cannot change beta, and no case of it in the
decay's logarithm has been seen.

`tests/exact/gpu/test_x35.py` checks each kernel on the SASS emulator
against `exact_ref.c`; `make test-exact-gpu-audit` runs them
under the hazard audit (the binary64 kernel under `XEMU_COLLECT=1` instead:
upstream's emulator does not have its instructions). `gen_fam_gguf.py`'s
`synth-q35-g4.gguf` is a whole small model of these types: `make
test-exact-gpu-prompts-q35` compares its logits on the emulator with the CPU
engine's for prompts of 1, 5 (a one-token tail) and 9 ids and for the decode
step after 3.

In the SASS emulator, and in the one for Radeon cards, a launch's registers, predicates
and shared memory start as noise, one word in eight an infinity or a NaN, because a
card's hold what an earlier launch left there.  A kernel that uses a place it has not
written gives a wrong answer in every such test.  `XEMU_POISON=0` starts them as zeros.

The 27B files (Qwen3.5, Qwen3.6, Qwen3.8) have 24 query heads on 4 KV heads and
48 value heads on 16 key heads.  In a group of 6, two CTAs of `k_x_attn35_b`
and `_c` take query heads 0 to 3 and 2 to 5: both write the same bytes for
heads 2 and 3, and chunk records that don't fit in shared memory go to rows
that the other one doesn't write.  Fast mode runs upstream's gated attention,
whose kernels take a query head's KV head by a shift: `scripts/gpu/kv_group.py`
rewrites that in the build tree as a multiplication by the group's reciprocal,
and `make test-gpu-gated` runs the five kernels on the emulator for groups of 1
to 8.  A chunk's gates come from `k_x_gate35` when the value heads are no power
of two.  `make test-exact-gpu-prompts-q35-27b` compares a small file of this
shape, `synth-q35-27b.gguf`, with the CPU engine.  The engine starts with a 27B
file where one has run, fast mode on the A10G, L4, L40S and RTX PRO 4500 and exact mode on the
L40S, and only if its `ssm_alpha` is quantized (`q35_untried` and `q35_ran` in
`runtime/ops/prog.asm`).  Other files with an MTP block start on the cards that have run one (`mtp_dense`, `mtp_moe`: the L40S in fast mode, the RTX PRO 4500 in both), and `tie build --gpu` refuses what no card starts with.  For a
test, `TIE_FAST=t` starts fast mode (tieops, tie-gpu) and `TIE_EXACT=t` exact mode
(tieops).  F32 `ssm_alpha` and
`ssm_beta` run by `TROW`s and `XROW`s, rows that only these switches take; without
them a file of another shape goes to upstream's Qwen3.5 engine, as before.

Unsloth's UD files keep each matrix in a type of its own.  Fast mode reads those of
Qwen3.8-27B's UD-Q4_K_M and UD-Q4_K_XL, all by `TROW`s (exact mode has no rows
for them):

- IQ4_XS and IQ4_NL matrices stay in the GGUF's blocks.  `kernels/sm86/iq4.inc`
  has a GEMV for one token and upstream's prompt GEMM with loaders of its own; a
  prompt's last chunk takes the GEMM too, however short it is.  The codes come out
  of registers: a permutation with the nibbles as its selector.
- Q3_K and IQ3_S matrices are rewritten as Q6_K blocks while they are uploaded
  (`runtime/ops/recode.inc`).  Every weight stays the same; a row takes 210 bytes
  for 256 weights in place of 110, beside the file's.
- `ffn_gate` and `ffn_up` of two types, or in a type that has no launch for both,
  take a launch each (`q_glu_two`).

`make test-gpu-iq4` compares the kernels and the rewriting with the CPU engines'
reference decoder.  Whole prompts of `synth-q35-ud.gguf`, a small file with these
types and the 27B's shape, are on the emulator as close to the CPU engine's as the
plain file's.

<a id="qwen38-27b"></a>
Qwen3.8-27B on the cards (Thu Dec 24, 2026; NVIDIA 595.112.07; sessions q38-card on
an L4, g2-standard-4, tie-q38-l40s and tie-q38-a10g, g6e.xlarge and g5.xlarge, and for
speed tie-q38-a10gc, tie-q38-l4b, tie-q38-l4c and tie-q38-l40se, g5.xlarge, g6.xlarge and g6e.xlarge),
LM Studio's Q4_K_M file, sha256 `e00082f7`, 16,810,714,336 bytes.

Exact mode, on the L40S: the CPU engine's bytes in the logits after prompts of 1,536
and 1,520 tokens and after 8 and 16 tokens written, and its text for the five
recorded requests, one of them sampled, one a conversation and one a long prompt.

Fast mode against the CPU engine's exact logits, over the whole vocabulary; the
most likely token is the same everywhere.  KL divergence / largest difference:

| after | A10G | L4 | L40S |
|---|---|---|---|
| a prompt of 1,536 tokens | 6.0e-6 / 0.23 | 2.0e-5 / 0.19 | 2.3e-6 / 0.22 |
| a prompt of 1,520 tokens | 6.9e-4 / 0.27 | 5.5e-4 / 0.27 | 6.6e-4 / 0.24 |
| 8 tokens written after it | 2.3e-4 / 0.32 | 1.1e-4 / 0.31 | 4.3e-5 / 0.55 |
| 16 tokens written after it | 1.1e-5 / 0.25 | 1.9e-5 / 0.20 | 7.8e-6 / 0.26 |

The five requests gave the CPU engine's text on the L40S.  On the A10G and the L4 the
sampled one left it after 195 characters.

<a id="fast-split-products"></a>
That is allowed in fast mode.  A prompt's large products are split between the card's
shader modules (SMs), some of them inside a value's sum: two SMs add up a part each,
and a fixup adds the parts.  The parts are 32-bit floats, so another split rounds in
another order, and the last bits of the logits differ from the CPU engine's and
between cards with other numbers of SMs.  The most likely token was the same in every
check above, but a sampled token is drawn by a random number from all the
probabilities, and one that falls close to the border of two tokens can take the other
one.  From there on the text is another one.  Exact mode adds in one fixed order on
every card.

Two more files on the L4 (g6.xlarge, session tie-q38-l4d), fast mode, the same checks:

| | Qwen3.5-27B | Qwen3.6-27B |
|---|---|---|
| file, Q4_K_M | Unsloth's, `84b5f7f1` | LM Studio's, `33625d8d` |
| a prompt of 1,536 tokens | 3.9e-4 / 0.32 | 2.3e-4 / 0.24 |
| a prompt of 1,520 tokens | 4.5e-6 / 0.23 | 1.4e-5 / 0.42 |
| 8 tokens written after it | 7.7e-5 / 0.58 | 1.1e-4 / 0.39 |
| 16 tokens written after it | 2.8e-4 / 0.20 | 2.3e-4 / 0.23 |
| the CPU engine's text | 4 of 5 | 5 of 5 |
| 512-token prompt, tok/s, llama.cpp's ([now](#l4-chunks)) | 870, 817 | 904, 817 |
| 4,096-token prompt | 840, 863 | 870, 865 |
| 128 tokens written | 15.0, 14.9 | 15.1, 15.0 |

The request with another text is the sampled one.  The most likely token is the same
everywhere.  llama.cpp ran in turns with the engine, with flash attention.

Fast mode in tok/s, with llama.cpp v1.2.0's on the same card and file, flash attention
off / on (`tieops lbench`, `llama-bench`):

| | 512-token prompt | 4,096-token prompt | 128 tokens written |
|---|---|---|---|
| L40S | 3,201 | 2,978 | 41.4 |
| L40S, llama.cpp | - / 2,987 | - / 2,887 | - / 41.2 |
| A10G | 1,352 | 1,295 | 28.8 |
| A10G, llama.cpp | - / 1,091 | - / 1,234 | - / 28.5 |
| L4 | 900 | 861 | 15.1 |
| L4, llama.cpp | 828 / 786 | 796 / 859 | 14.9 / 15.0 |

What exactness costs, on the L40S (session tie-q38-l40se):

| | 512-token prompt | 4,096-token prompt | 128 tokens written |
|---|---|---|---|
| exact mode, tok/s | 1,889 | 1,670 | 32.9 |
| of fast mode's | 59% | 56% | 79% |

Its matrices take `k_x_gs_*` and `k_x_gr_*`
([below](#exact-gemvs-that-read-a-row-in-one-piece)).  On the L40S a chunk's attention, `ssm_alpha` and
`ssm_beta`, and norms of 512 k values take `k_x_attn35_q`, `k_x_dot_q4kg_4` and `k_x_norm_16`
(`x35_new` in `exact_args.inc`); elsewhere `TIE_EXACT=t` takes them.

Of a 512-token chunk of the long prompt on the L4, the matrix products take 85% in
fast mode, the delta rule 6% and the attention 6%.

On Ada and the A10G, three rows run the Q4_K and Q6_K products of such a chunk on the dense
families' 128 x 128 tiles, whose loaders read the GGUF's blocks in place
(`k_kq4g_imma_128`, `k_kq6g_imma_128`, `k_kq4g_glu_128` in `kq128.inc`).  The last
one takes `ffn_gate` and `ffn_up` together and writes the down projection's int8
rows itself, into the scratch that gate and up have otherwise.  They serve what the
64 x 128 kernels would launch as whole tiles, so every value stays the same to the
bit (`make test-gpu-kq128`), and the 27B's logits on the L4 and the L40S too.  Dense files take
them on Ada alone.

On the GPUs in `f35_ran` (`qwen35_args.inc`: the A10G, L4 and L40S), Qwen3.5 files take the kernels of
`kernels/sm86/fast35.inc` too, which give the bytes of the ones that they replace (`make
test-gpu-fast35`): `k_delta128_h` (a chunk's delta rule), `k_dot_q4kg_4` (`ssm_alpha`
and `ssm_beta` for four tokens or more), `k_mv_q6kg_4` (a token's Q6_K products) and
`k_quant_q8xs_a` (a chunk's int8 rows).  There a 27B file's Q4_K and Q6_K products that
whole tiles of 128 x 128 would leave SMs idle for are split between all of them
(`kg_split` in `kq128_args.inc`, `k_kq_fixup_128w` and `_128e`): on the L4 all three
files above, on the A10G and the L40S Qwen3.8-27B alone, which is told from the two others by its MTP
block.  That rounds [in another order](#fast-split-products), so files whose logits were
not compared with it on that card keep upstream's split.  Elsewhere `TIE_FAST=t` takes
all of them.

A chunk of more than 32 tokens has a row of its own there, for the gated attention with
heads of 256: upstream's `k_flash256_half_4w`, which it builds for Blackwell alone
(`scripts/gpu/flash_tiles.py` takes it into the pack).  Four tiles of 16 tokens share
the keys and values through shared memory, and the next ones are fetched meanwhile.
It gives the bytes of the kernel it replaces (`make test-gpu-gated`), on the L4 and
the L40S too.

On hardware (December 22, 2026, sessions tie-q35exact-gpu1 to gpu4; Unsloth's
Qwen3.5-4B Q4_K_M, sha256 `00fe7986`; NVIDIA's driver 610.43.02) every run
gave the bytes of the x86 CPU engine's `--exact`:

| | A10G (g5.xlarge) | L4 (g6.xlarge) | L40S (g6e.xlarge) |
|---|---|---|---|
| prompt logits, `synth-q35-g4.gguf`, 1 to 1,500 ids, chunks of 4, 32, 300 and 512 | 12 of 12 | 12 of 12 | 12 of 12 |
| prompt logits, the 4B, 1 to 1,200 ids, chunks of 16, 32, 128 and 512 | 15 of 15 | 10 of 10 | 10 of 10 |
| prompt logits, the 4B, 4,000 ids | not run | the same | the same |
| 128 greedy tokens after prompts of 7, 33, 43, 700 and 3,068 ids | 5 of 5 | 5 of 5 | 5 of 5 |

(The CPU engine ends the 7-id one at its end token, the 122nd; the GPU's are
the same up to there.) Speed, `lbench 512 128`, ms, exact / fast:

| GPU | 512-token prompt | 128 tokens written |
|---|---|---|
| A10G | 176 / 78 | 1,654 / 896 |
| L4 | 227 / 113 | 2,702 / 1,601 |
| L40S | 83.5 / 36.6 | 1,220 / 618 |

Of the other sizes, [Qwen3.8-27B](#qwen38-27b) has run in exact mode on a GPU.

### tie-exact/0.2 on the cards

December 23, 2026.  "Answers": the recorded answers of 0.2 that x86-64 and ARM64
machines of GitHub's gave ([EXACT.md](EXACT.md#reference-answers)), through the
Go server and the GPU container's engine, token ids, text and counts.
"Files": the golden suite's small model files (`tests/exact/models_test.py
--save`) that the card serves, `tieops` against the CPU engine on the same
machine, every prompt logit bit for bit, in one chunk and in chunks of 4.
"Decide": `/v1/decide`, five questions over two inputs, every number
against the CPU engine's.  "Not finite": `tests/exact/finite_test.py --gpu`.

| card | commit | answers | files | decide | not finite |
|---|---|---|---|---|---|
| A10G (g5.xlarge) | 7544828b | see below | 12 the same, 3 not | Qwen3-4B, Qwen3.5-4B: the same | exact, fast: error |
| L4 (g6.xlarge) | 5c6728e7 | Qwen3-4B, Qwen3.5-4B: 10 of 10 | 15 of 15 | both: the same | exact, fast: error |
| L40S (g6e.xlarge) | 5c6728e7 | Qwen3-4B, Qwen3.5-4B, Qwen3.5-35B-A3B: 15 of 15 | 15 of 15 | both 4B files: the same | exact, fast: error |
| Tesla V100 (Google n1) | 5c6728e7 | Qwen3-4B: 5 of 5 | 4 of 4 | Qwen3-4B: the same | exact: error, on a Q4_K_M file |
| Radeon PRO V710 (Azure NV24ads V710 v5) | f59a20db | Qwen3-4B: 5 of 5 | 10 of 10 | Qwen3-4B Q4_K_M and Q8_0, Qwen3-8B Q4_K_M: the same | exact: error, on a Q4_K_M file |
| RTX PRO 6000 Blackwell (Google g4-standard-48) | see below | Qwen3-4B, Qwen3.5-4B: 10 of 10; five smaller files: 20 of 20 | 15 of 15 | both 4B files: the same | exact, fast: error |

The A10G ran before two faults were fixed that it showed: YaRN scaling left out,
and layers of mixed types read by the wrong rows (its three files).  The L4 ran
those files after the fix.  The A10G's answers (Qwen3-4B, Qwen3.5-4B, Qwen3.5-35B-A3B,
15 of 15) were compared with 0.1's recordings, before 0.2's existed; 0.2's turned
out to be the same bytes.  The Blackwell card ran 51c13662 with exact mode allowed
for `qwen3` and `qwen35` files, driver 610.43.02; its smaller files are
Qwen3-0.6B (Q4_K_M and Q8_0), Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B and
Qwen3.5-0.8B.  The V100's program was built with exact mode allowed
(it was refused there until this run); the kernels are the shipped ones.

The V710's program was built with exact mode allowed too, on TIE's own driver and in
the container ([GPU-AMD.md](GPU-AMD.md#the-container)).  It also gave the CPU engine's
answers for ten chats with each of the three model files (prompts of 13 to 4,135
tokens, up to 200 written, two sampled, one with thinking), and
the CPU's receipts for Qwen3-4B Q4_K_M, which replay both ways
(`gpu/vfio/receipt_test.py --same`).  The kernels' own cases
(`tests/hw/g11run.asm`, with values around 2^-64) passed there, 103 of 103.
Of the 30 small files of the dense families it refuses 20: Llama, Granite, Qwen2 and
Phi files, F32, BF16, F16, Q2_K, Q3_K and Q5_K matrices, and Qwen3 rows that are no
multiple of 256.

**A damaged file in fast mode.**  Exact mode's kernels carry an infinity or a NaN
from the file to the logits, where the argmax finds it.  Fast mode's make activation rows
8-bit, and there it is gone: with a token whose embedding is infinite, in a file
of Q4_K and Q6_K tensors, the L4, the V100 and the V710 gave an answer and no error.
So fast mode looks at the file's values while it uploads them
(`gpu/bm/runtime/ops/finite.inc`): the scales of each Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL
and IQ4_XS block, an MXFP4 block's scale byte (0xff is that format's NaN), and every F32,
F16 and BF16 value, of the tensors the model reads.

- A damaged row of the token embedding: a request that reads that token ends with
  `output_not_finite`, and the others are answered.
- Any other damaged weight, or an embedding that is the LM head too: every request
  ends with it.  In a mixture of experts that holds for a damaged expert too, though a
  request might not have reached it.
- The console names the first damaged tensor.

No kernel changes, a whole file's launches are the same ones, and the look costs
2 ms a GiB of Q4_K and 17 ms a GiB of Q8_0 (one CPU core, the rows in its cache).
Not looked at: the numbers in the file's metadata, Qwen4's second file, and Qwen3.5 files
that the no-OS image runs on upstream's engine.  `make test-gpu-finite`
(`FINITE_OPTS=--amd`: AMD's packs, on the emulator) is the test; no card has run it.

Finite weights aren't all: a kernel that reads what it shouldn't, or a product that overflows, makes an infinity or a NaN of them, and the 8-bit
rows turn that row into zeros.  In a prompt's last row all logits are 0 then; in an earlier one they look like any others.  The row itself
stays what it is, since each layer adds to it.  So in both modes all rows of a prompt's chunk are looked at where they go into the last layer that
keeps something of them for later tokens (op 48, `fin_layer`; Inkling 2, whose sums begin anew with each block: before every layer).  One that isn't
finite ends the request with `output_not_finite`; its rows, and those it had taken from a kept prompt, aren't there for the next one.  It is a launch
a chunk that reads each row once; a token that is written has none (its row goes to the head).  `make test-gpu-lost-rows` puts such values into
prompts of eleven models on the emulator; `make test-gpu-early-end` and `FINITE_OPTS=--amd` follow one to the request's end.
Every pack has the row (`make test-gpu-packregs`), and no program is linked without it (`scripts/gpu/cut.py`).  The ARM64 engine for NVIDIA has the same look at the same place (`gpu/arm64/prog_nv.inc`, `finite`).
Which cards look is one table for all engines, `runtime/ops/look_cards.inc`: the L4, the A10G, the L40S, the RTX PRO 4500, the RTX PRO 6000 and the Radeon PRO V710, which have run it.  On December 30,
2026 the L4 (Qwen3.5-9B, Gemma 4 12B) and the L40S (Qwen3.8-27B) found nothing in good prompts and all that was planted, in both modes; the A10G (Qwen3-4B, Qwen3.5-4B) answered 48 good prompts, nothing was
planted there.  The RTX PRO 6000 (Qwen3-8B) found what was planted in both modes, too, the RTX PRO 4500 in fast mode with Llama 3.1 8B and in exact mode with Qwen4; Qwen3.5-4B gave its five recorded answers on both.
The Radeon PRO V710 (Qwen3-4B, December 31, 2026) found all that was planted, and gave every logit of three good prompts (20, 600 and 2,000 tokens) the same with the look and without it, in both modes.
The kernel took 2 to 14 microseconds a chunk, under 0.03 % of a prompt's time.  **On a DGX Spark, an H100, a V100, AMD's RDNA 2 cards and AMD's RDNA 4 cards, and on any other card, a prompt's rows are not looked at**, since none has run it: there a row that isn't finite may still give a wrong answer in fast mode.  A test looks on any card
(`TIE_FAST=t`, `TIE_EXACT=t`; `HOW_LOOK` of `tie-nv`, `gpu/spark/spark.inc`).
`engine_test.py lost` puts such values into eight models' prompts there, and into a written token's row, whose scores then aren't finite or are all one number.  In Qwen4 the look goes
by the half of the program that runs, the model's own; the block that drafts has none.

**What a run has to write.**  The GPU writes the token into the state block, and the look above writes there only when it finds something.
Neither tells whether it ran: an answer that stays behind on the card leaves what the pass before wrote.  So before each run the host
puts `-2` ("nobody has written this", `gpu/bm/runtime/ops/pass.inc`) into the word of each token that the run chooses, one for each request of a
pass and each lane of a draft, and into one word for each look, which the look's first group sets to 1.  A word that still says `-2` behind the
run ends its request with an error, and nothing of it is kept.  The ARM64 engine does so for its token and its look.

On December 30, 2026 an RTX PRO 6000 on AWS (g7e.2xlarge, driver 595.112.13) gave Qwen3.5-4B's five recorded answers (Q4_K_M) in exact mode.  It
answered twelve prompts of 29 to 593 tokens in both modes, with Qwen3.5-4B one request at a time and with Qwen3-8B (Q4_K_M) four at a time
(`TIE_SLOTS=4`; the default there is one).  Qwen3-8B has no recorded answers, so that one was not compared.

### Exact speed (December 17, 2026)

The same models and boxes as above (A10G: g5.xlarge; L4: g6.xlarge), gpuexact
f849abfe: exact bytes still the CPU's on both GPUs, every run (the
standard prompt and the 832-id one three times each per model and GPU,
the long one once more in chunks of 100; the same md5s as above), and
`TIE_EXACT=1` with the rows promoted to `PM_EXACT` gives them too
(Qwen3-4B, both GPUs). lbench 512 / 128, ms (mean of 3 in one process;
before: 69271cac, the session-3 kernels, one run):

| GPU, model | exact prompt before / after / fast | exact 128 tokens before / after / fast |
|---|---|---|
| A10G 4B | 340.2 / 169.6 / 65.8 | 1,727 / 1,201 / 779 |
| A10G 8B | 640.3 / 292.0 / 116.4 | 3,025 / 1,963 / 1,281 |
| A10G 14B | 1,273.0 / 573.8 / 206.6 | 5,130 / 3,490 / 2,262 |
| L4 4B | 286.6 / 238.8 / 96.6 | 2,785 / 2,012 / 1,398 |
| L4 8B | 710.0 / 412.8 / 181.2 | 4,664 / 3,525 / 2,421 |
| L4 14B | 1,456.5 / 688.9 / 343.4 | 8,433 / 6,452 / 4,331 |

Exact against fast, after: prompt 2.6x (A10G 4B), 2.5x (8B), 2.8x
(14B); 2.5x, 2.3x, 2.0x on the L4; 128 tokens 1.5x on both. Where the
time goes (`TIE_PROF`, A10G, Qwen3-4B): a 512-token chunk 169 ms, of it
the Q4_K GEMMs 93 ms (fast's IMMA GEMMs: 41), attention 38 ms (fast: 5.6),
the Q8_0 GEMMs 23 ms; a decode step 9.4 ms (fast: 6.1), of it the GEMVs
7.2 ms (fast's: 5.4), attention 0.91 ms (fast's fused rope + attention:
0.25), the fused norms 0.82 ms (fast: 0.20). Fast mode is unchanged: its
launch traces on Qwen3-4B (832 ids + 16 tokens) are fork main's launch for
launch, and its times equal main's.

Fast mode's prompt on the L4 (Qwen3-8B: 2,826 tok/s, mean of 3, against
llama.cpp b13269's 3,191; 4B 5,300 / 5,667; 14B 1,491 / 1,706): the L4
holds its 72 W cap by lowering the clock, and TIE's prompt runs slower
under it. A tieops process's first 512-token chunk is 170 ms (8B), the
ones after it 184 to 193 ms; sampled every 100 ms, the SM clock in TIE's
chunks is 1,140 to 1,215 MHz, in llama.cpp's 1,215 to 1,305 MHz, both at
the cap. 88% of the chunk is the IMMA GEMMs (`k_gemm_kq4_imma_64x128`
71%, `kq6` 17%; `TIE_PROF`): they take 1.55x (Q4_K) and 1.76x (Q6_K) their
A10G time, the rest of the chunk less. On the A10G neither is held back
(1,695 to 1,710 MHz throughout, TIE 116 ms a chunk every run, 4,410 tok/s against
llama.cpp's 4,198). So TIE's GEMMs spend more energy per chunk than
llama.cpp's MMQ ([the 7B and 8B files](#l4-prompts)).

### Exact GEMVs that read a row in one piece

`exact_gemvr.inc` has the exact GEMVs of one token for the pack's Q8_0, Q4_K and Q6_K
rows, the file's Q4_K rows and MXFP4 rows (`k_x_gr_q80`, `_q4k`, `_q6k`, `_q4kg`,
`_mx`), with the bytes of those before them.  A warp has four rows, one after another.
It asks for 1,024 weights of a row at once, a 32-block a lane, with the next 1,024 on
the way, and the four chains of the contract go through the lanes, eight steps a chunk.

`k_x_gr_iq4xs` reads a file's IQ4_XS rows with the bytes of the Q8_0 rows that the
contract makes of them, without making them: a block of 32 has at most 16 different
weights, so the lane works out the new scale and 16 codes and picks each weight's code
by its four bits.  Qwen4's experts take it for a few tokens.  For a chunk the rows are
made first, by the same steps in `k_x_cvg_iq4xs`, with the next super-block on the way.
An A10G, an L4 and an L40S have run both, with Qwen4; other cards make the rows with `k_x_cvf_iq4xs`.

The kernels before them give a row eight lanes, or a warp 128 weights at a time, so
the memory sees many short pieces of many rows.  An L4 (300 GB/s, December 24, 2026)
read weights at these rates while a model wrote:

| kernel | mode | file | GB/s |
|---|---|---|---|
| `k_x_mv_q4k` | exact | Muse Glimmer 30B Q4_K_S | about 166 |
| `k_x_mv_q80` | exact | Nemotron 3 Nano 4B's LM head | 204 |
| `k_x_gv_q80` | exact | gpt-oss-20b's LM head | 234 |
| `k_x_gv_mx` | exact | gpt-oss-20b's experts | 217 |
| `k_mv_q4k_c4` | fast | Muse Glimmer 30B Q4_K_S | about 260 |

`k_mv_q4k_c4` reads long pieces of a row, as the new ones do.  `k_x_gr_q80` read
gpt-oss-20b's LM head at about 250 GB/s on an L4.

An A10G, an L4 and an L40S have run `k_x_gr_q80`, `_q4k`, `_q6k` and `_mx`, with
gpt-oss-20b, Qwen3-4B and Qwen3.5-4B, so exact mode takes them there: their rows
(`newx_rows.inc`) stand ahead of the older ones, with predicates (`p_.._n`) that ask for a
GPU of `x_new_ran` (`exact_moe_args.inc`).  Other GPUs keep the older kernels.  `_q4kg`
and `_iq4xs` have lists of their own: an L4 takes them for every model (`x_newe_ran`), an
A10G and an L40S for Qwen4 (`x_newe_q4`) and for Qwen3.5-35B-A3B and Qwen3.6-35B-A3B
(`x_newe_q35`), an L40S for Qwen3-30B-A3B (`x_newe_q3`), and an A10G and an L40S for Gemma 4 26B-A4B (`gm_mode`): those they have run with them.  Nemotron 3 Nano
4B's rows are its own (`q5r_rows.inc`), and `k_x_gr_q50` is its alone.

### Exact prompt matrices through shared memory

`exact_gemms.inc` has the exact prompt GEMMs of every family in tiles of 64 rows by 64
tokens (`k_x_gs_q80`, `_q4k`, `_q4kg`, `_mx`), with the bytes of `k_x_mm_*`, `k_x_gm_*`
and `k_x_gt_*`.  A workgroup fills an SM.  Its eight warps each load and unpack a share
of a chunk of 256 weights into one half of shared memory while they compute on the
other, so a weight is loaded and unpacked once for 64 tokens and no warp waits for
global memory.  Q4_K's second chains, the ones with the block minimums, run in a second
pass over the headers alone.

A model of one SM, fitted to the old kernels' times on an L4, gives for 64 rows by 64
tokens, against two tiles of 32 tokens before: MXFP4 and Q8_0 rows at K = 2,880 31,000
cycles against 98,000, Q4_K rows at K = 2,560 33,000 against about 70,000.
The L4 took about twice the cycles of that model, so something it leaves out holds the
kernels back.  Beside the older ones, exact mode, 512 tokens of prompt / 128 written
(December 24, 2026, tokens a second; fast mode's from sessions of December 16 to 22):

| | older kernels | `k_x_gs_*`, `k_x_gr_*` | our fast mode |
|---|---|---|---|
| Qwen3-4B Q4_K_M, A10G | 3,539 / 107.5 | 4,524 / 126.5 | 7,776 / 164.5 |
| Qwen3.5-4B Q4_K_M, A10G | 2,941 / 77.6 | 3,588 / 89.0 | 6,564 / 142.9 |
| Qwen3-4B Q4_K_M, L4 | 2,403 / 63.7 | 3,220 / 75.3 | 5,300 / 91.6 |
| Qwen3.5-4B Q4_K_M, L4 | 2,178 / 46.8 | 2,900 / 57.0 | 4,531 / 80.0 |
| Qwen3-4B Q4_K_M, L40S | 7,729 / 151.5 | 10,840 / 178.5 | not measured |
| Qwen3.5-4B Q4_K_M, L40S | 6,214 / 111.0 | 8,231 / 129.0 | 13,989 / 207.1 |

The L4's logits of both files were the CPU engine's after seven prompts of 1 to 300
tokens, and Nemotron 3 Nano 4B, whose matrices take these kernels too, gave its five
recorded answers there.

The A10G, the L4 and the L40S take them, as the GEMVs above.  `_q4kg` and the experts' choice of
these kernels (`x_gm_q80`, `x_gm_q4kg`) ran on an A10G, an L4 and an L40S with Qwen4, and go by lists of their own
(`x_newe`: `x_newe_ran`, `x_newe_q4`, `x_newe_q3`, `x_newe_q35`).

### Exact attention for long prompts

Groups of 4 query heads (Qwen3-4B and 8B; Qwen3.5's heads of 256 with their
gate) have their own exact kernels (`exact_attnb.inc`, `exact_attn35b.inc`).
The rounding steps and their order are `docs/EXACT.md`'s; what differs is
which thread holds what:

- Prompts (`k_x_attn_b`, `k_x_attn35_b`): a CTA takes 8 tokens (heads of 256:
  4), a warp a token's 4 queries, and loads each K and V row once, through a
  shared tile of 32 rows. A dot's 32 lanes are spread over 8 threads, 4 a
  thread, for 4 queries and 8 rows at a time, so one K value loaded serves 4
  fmas; the queries stay in registers (heads of 256: in shared memory). The
  tree's last three steps go across the threads, each halving the rows a
  thread holds. Past one chunk the scores are still computed twice.
  `k_x_attn_bw_h64` is the same with a window and sinks: a CTA's tiles go from
  its first token's first position to its last token's last, and each token
  takes the positions of its own window from them. Its tiles take turns in two
  places, the next one's rows on the way while the warps read this one.
- `k_x_attn_p` (`exact_attnp.inc`) is `k_x_attn_b` for prompts of more than one chunk.  An A10G, an L40S
  and an RTX PRO 4500 have run it, with the bytes of the kernel they had.  Qwen3's exact mode takes it on the A10G and
  the RTX PRO 4500 (`xatt_fit`, `prog.asm`) where its memory fits beside the context; on the L40S it was no quicker. Its memory ends at about
  14,000 positions with Qwen3-4B, and that is 256 MiB. It reads the keys once. Each chunk's outputs, `M_c` and
  `S_c` go to GPU memory (`OC_XATT`, up to 256 MiB), and the merge comes after the last chunk. Its tiles take turns as
  `k_x_attn_bw_h64`'s do, and the first tile of the values, and of the next chunk's keys, is
  on its way as well before the warps need it. It takes a context that is a multiple of 32.
- `k_x_attn35_q` (`exact_attn35q.inc`; an L40S has run it) takes a prompt's
  chunk with heads of 256 for groups of 2 to 8.  A warp has eight queries, one after
  another through the tokens' heads, so a group of 6 has no head twice, and each query
  ends at its own position.  K and V rows come straight from the cache, four at a time
  with the next four on their way.  Caches of up to 32,768 positions.
- `k_x_attn35_r`, `k_x_attn_gc256`, `k_x_attn_gc512` (`exact_attnc.inc`; the A10G, the L4, the L40S and the RTX PRO 4500 have run them): the
  same bytes as `k_x_attn35_q`, and for Gemma 4 as `k_x_attn_gb256` and `_gb512`, with fewer loads.  On the emulator's
  count those wait for the unit that loads: `k_x_attn35_q` loads K and V once a warp, and `k_x_attn_gb*` read K 32
  bytes of a cache line at a time.  Here a CTA has 32 queries of a KV head, eight a warp, and loads every row of K and V once, in
  whole lines, a tile of 16 KB at a time into one of two places in shared memory.  A prompt of several
  chunks takes one pass, with the chunks' outputs in memory as `k_x_attn_bk` has them: 32 KiB a chunk of 512 positions
  and SM for Qwen3.5, 64 KiB for Gemma 4, for 64 chunks at most.  Without that memory, or past it, two passes.  The
  gate's division is a reciprocal and two corrections by multiply-add, eight at a time, where that is the
  nearest float for certain (`GC_DIV8`), and `XDIV` elsewhere.
- One token (`k_x_attn_c`, `k_x_attn35_c`, then `k_x_attn_m`,
  `k_x_attn35_m`): a CTA a chunk of 512 positions, then a launch that merges
  the chunks in order. Their outputs lie in `FMT_Q8E`'s int8 rows, which
  nothing reads at that point: no more device memory. `k_x_attn_cw_h64` and
  `k_x_attn_mw_h64` are the same with a window and sinks.

A10G (g5.xlarge), December 22, 2026, session tie-xattn-gpu1, Q4_K_M files,
exact mode, main ee41af20 / these kernels:

| | Qwen3-4B | Qwen3.5-4B |
|---|---|---|
| prompt of 512 tokens | 169.7 / 144.8 ms | 176.5 / 174.3 ms |
| 1,024 | 469 / 331 ms | |
| 2,048 | 1,494 / 817 ms | |
| 4,096 | 5,038 / 2,236 ms | 2,003 / 1,705 ms |
| one token after 512 | 16.2 / 9.9 ms | 15.5 / 13.1 ms |
| one token after 4,096 | 74.7 / 11.6 ms | 38.1 / 13.4 ms |

The prompt logits equal the x86 CPU engine's: Qwen3-4B's for prompts of 2 to
4,096 ids and, one token at a time, of 40, 600 and 1,100; Qwen3.5-4B's for 3
and 1,100 ids and, one token at a time, 40 and 600. On an L4 and an L40S
(December 23): both models' for prompts of 7, 40, 600 and 1,200 ids, with the
eight tokens after them. At 4,096 tokens attention is still 53% of Qwen3-4B's prompt.

**Other groups, and one pass over the chunks.** The A10G, the L4 and the L40S take `k_x_attn_o`,
`k_x_attn_bk`, `k_x_attn_d` and their `_h64`, the cards that have run them (`x_newa_ran` in
`exact_moe_args.inc`). On other GPUs these are under test (`TIE_EXACT=t`).

- `k_x_attn_o`, `k_x_attn_o_h64`: a prompt with any number of query heads a KV head. A CTA
  takes 32 tokens of one query head, a warp four tokens one after the other, and reads each K and
  V row once. The four tokens end at up to four different positions, so each has its own
  count in the max, the sum and the output. Until now such a file (SmolLM2 and
  Qwen3-1.7B, Phi-4-mini, Qwen2.5) read the cache anew for each token.
- `k_x_attn_d` (`exact_attnd.inc`), `k_x_attn_ma` and their `_h64`: one token with a group of any
  size, a CTA a chunk of 512 positions, then the merge. A group of 1 to 3 fills a CTA's four places
  with its last head again; 5 to 8 heads take two CTAs. Eight warps share the scores and the
  softmax, and a warp's next reads are on their way while it computes. Groups of 4 go back to
  `k_x_attn_c` from 4,096 positions on (`X_D_END`): on the L40S Qwen3-4B wrote 2% more slowly
  with `k_x_attn_d` after 8,000.
- `k_x_attn_bk`, `k_x_attn_bk_h64`, `k_x_attn_bwk_h64`, and `k_x_attn_o*` too: a chunk's output needs its own max and sum
  alone, so it waits in device memory until all are known, and the scores are computed once,
  not twice. A CTA takes a place there with an atomic and gives it back. The SM's number does not
  name one: on an A10G two CTAs met in one place, and the logits were wrong.
- `k_x_gl_q4k`, `k_x_gl_q80` (`exact_gemml.inc`): a prompt's matrices in
  tiles of 128 rows by 64 tokens that load whole cache lines. With parts of `k_x_gw_*` cut out, the largest
  part of its time on an L40S was its loads of weights and codes, and after them shared memory and the pass over the
  blocks' minimums. A load costs by the lines it touches, and `k_x_gw_*` reads each line twice, half of it
  each time, because it holds two of the contract's four chains. These hold all four, with the
  weights in shared memory as they are packed.
- `k_x_gl_q4ke`, `k_x_gl_q80e` (the same file): those tiles for an expert's list of
  tokens, on the file's Q4_K blocks and on Q8_0 rows.  `x_gl_on` in `exact_moe_args.inc` says which cards take them by default:
  the A10G, the L4 and the L40S for Gemma 4 26B-A4B, Qwen3.5-35B-A3B, Qwen3.6-35B-A3B and Qwen4, the L4 and the L40S for Qwen3-30B-A3B.
  Elsewhere they're under test (`TIE_EXACT=t`).  They have the bank and the words of
  `k_x_gw_*` (`k_x_tiles`).  A list's tokens are anywhere in the chunk, so their scales, which lie block after block, would cost a
  line for each token and block: `k_x_xst` puts a token's blocks side by side first.  Counted on the emulator, a tile of
  128 rows by 64 tokens of Gemma's experts touches 8,400 lines where two of `k_x_gs_q4kg` touch 19,700, and 3,200 for 5,600 on the down
  rows, with as many instructions.
- `k_x_gl_q80h` (the same file): Q8_0 rows of 128 k + 64 values without a list, such as the 2,112 of Gemma 4
  26B-A4B's dense feed-forward, by default for that model on the A10G, the L4 and the L40S.  The last two blocks have a chain of their own
  ([EXACT.md](EXACT.md)).
- These three ran under test on AWS's g5, g6 and g6e.xlarge (December 25, 2026).  After 40, 600 and 2,048 tokens Gemma 4 26B-A4B's logits
  were the CPU engine's bytes on all three cards.  Qwen3.5-35B-A3B's, and Qwen3-30B-A3B's on the L4 and the L40S, were the bytes of the older
  tiles, and the same on every card.  Qwen4's (UD-IQ4_XS), after 40, 600 and 2,040 tokens, were the CPU engine's bytes on all three.
- `k_x_delta35p` (`exact_delta35.inc`): the gated delta rule of a prompt's chunk with the state in registers, in one pass
  where `k_x_delta35` takes two, by four CTAs a value head.

The A10G, the L4 and the L40S take `k_x_gl_q4k`, `k_x_gl_q80` and `k_x_delta35p` by default (`x_new`), an RTX PRO 4500 for [three mixtures](#exact-prompts-of-experts-on-blackwell). `XGL_OFF` and `X5D_OFF` build without them, to compare. On those three
cards (AWS g5, g6 and g6e.xlarge, driver 595.112.07, December 25, 2026) the logits after 40, 600 and 1,900 tokens were the
bytes of the kernels before, and the same on every card that ran the file. Milliseconds for a prompt in exact mode / in our fast mode, in the same session:

| | A10G, 512 | L4, 512 | L40S, 512 |
|---|---|---|---|
| Qwen3-8B Q4_K_M |  |  | 54 / 40 |
| Muse Glimmer 1.5 30B Q4_K | 483 / 383 | 667 / 520 | 182 / 143 |
| Qwen3.8-27B Q4_K_M |  |  | 195 / 156 |

An L4 (Google's g2-standard-4, December 24, 2026), exact mode, Q4_K_M files, the kernels before /
these, beside our fast mode:

| prompt | SmolLM2-1.7B | fast | Llama-3.2-1B | fast |
|---|---|---|---|---|
| 512 tokens | 147 / 67 ms | 37 ms | 40 / 40 ms | 22 ms |
| 2,048 | 2,090 / 364 ms | | 266 / 219 ms | 101 ms |
| 7,000 | 34.4 / 2.37 s | | 1.83 / 1.31 s | |
| 8,000 | 2.97 s (new) | 0.93 s | 2.34 / 1.65 s | 0.49 s |

The logits after 1,700 and 7,000 tokens were the bytes of the kernels before for both files, on that L4 and
on an A10G. SmolLM2's after 3, 20, 130 and 300 were the CPU engine's.

An A10G (g5.xlarge) and an L40S (g6e.xlarge), December 24, 2026, exact mode, milliseconds for a prompt, the
kernels before / these, and our fast mode. These ran with the matrix tiles of 128 rows (`exact_gemmw.inc`, under
test); with the official ones of 64 a prompt of 512 tokens took up to 5% longer on the A10G, and between 3% less
and 2% more on the L40S.

| | A10G, 2,048 tokens | fast | 8,000 | fast | L40S, 2,048 | fast | 8,000 | fast |
|---|---|---|---|---|---|---|---|---|
| SmolLM2-1.7B Q4_K_M | 2,848 / 268 | 147 | 2,003 (new) | 812 | 722 / 105 | 66 | 801 (new) | 340 |
| Llama-3.2-1B Q4_K_M | 203 / 166 | 86 | 1,839 / 1,275 | 429 | 80 / 66 | 41 | 706 / 495 | 198 |
| Qwen2.5-0.5B Q8_0 | 265 / 112 | 53 | 3,581 / 854 | 349 | 112 / 46 | 30 | 1,371 / 359 | 188 |
| Phi-4-mini Q4_K_M | 1,720 / 452 | 313 | | | 585 / 193 | 115 | | |
| Qwen3-4B Q4_K_M | 692 / 555 | 318 | 6,058 / 4,104 | 2,082 | 288 / 240 | 132 | 2,475 / 1,730 | 670 |

On an L4 (g6.xlarge) the same day Qwen3-4B took 973 / 781 (fast 390) at 2,048 tokens and 8,335 / 5,874 (1,981)
at 8,000, and Phi-4-mini 1,819 / 629 (352) at 2,048. There the logits of each of 40 written tokens were the bytes of the
kernels before too, after prompts of 1 to 7,000 tokens.

Written tokens a second in exact mode with `k_x_attn_d` and the norm in sixteen warps (`k_x_norm_qf`, `k_x_norm_f`: each
reads its two rows once, for up to 3,072 values), and the share of [fast mode](#one-token-after-a-long-prompt-on-sm86-fast-mode)'s
speed (December 25, 2026). First 128 tokens from an empty context, then 64 after a prompt of 2,048:

| | A10G | after 2,048 | L4 | after 2,048 | L40S | after 2,048 |
|---|---|---|---|---|---|---|
| Qwen3-4B Q4_K_M | 138 (85%) | 117 (80%) | 79 (87%) | 66 (81%) | 193 (82%) | 163 (79%) |
| Phi-4-mini Q4_K_M | 138 (82%) | 119 (78%) | 78 (84%) | 66 (79%) |  |  |
| SmolLM2-1.7B Q4_K_M | 282 (83%) | 189 (71%) | 180 (89%) | 110 (70%) | 385 (77%) | 262 (67%) |
| Llama-3.2-1B Q4_K_M | 409 (86%) | 358 (83%) | 252 (92%) | 222 (87%) | 560 (81%) | 502 (82%) |
| Qwen2.5-0.5B Q8_0 | 489 (86%) | 416 (84%) | 343 (98%) | 307 (94%) | 658 (82%) | 577 (82%) |

On all three cards the logits of 40 written tokens after each prompt were the same bytes with both (prompts of 1, 20, 300,
500, 1,020, 4,000 and 7,000 tokens; Phi-4-mini to 1,020, SmolLM2 to 4,000), and the prompts' of 1, 20 and 300 the CPU
engine's.

The logits after prompts of 700, 1,700, 4,000 and 7,000 tokens (Phi-4-mini: to 4,000) were the bytes of the kernels before for every file
on both cards, and after 3, 20, 130 and 300 tokens the CPU engine's.

### Two programs on one card

On Blackwell a second program on the GPU made runs hang with upstream's doorbell,
and none of 202 with the one the build has now ("The SM120 build", above).  The A10G, the L4 and the L40S don't show it:

| card | runs side by side | hung | not the CPU engine's bytes |
|---|---|---|---|
| A10G (g5.2xlarge), Dec 22, 2026 | 240 | 0 | 0 |
| L4 (g6.xlarge), Dec 23 | 242 | 0 | 0 |
| L40S (g6e.xlarge), Dec 23 | 121 | 0 | 0 |

Two loops of `tieops`, Qwen3-4B's and Qwen3.5-4B's (Q4_K_M, exact mode), at the
same time; every run loads its model, reads a prompt and ends, and all its
logits after the prompt are compared.  On the L4 and the L40S the prompts are 7,
40, 600 and 1,200 tokens in turn, and eight written tokens are compared too; on
the A10G they were 40 tokens.  `tests/exact/gpu/share_test.py` runs it:

```sh
python3 tests/exact/gpu/share_test.py --tieops build/gpu/ops/tieops --cpu build/asm-llm --cpu35 build/asm-llm-qwen35 \
  Qwen3-4B-Q4_K_M.gguf Qwen3.5-4B-Q4_K_M.gguf
```

Both models have to fit: at the contexts `tieops` picks by itself these two
need 22.6 GiB together, an L4 has 22.5, and the second one stops at its start
with `ops: out of GPU memory` and the sizes.  The test sets 2,048 tokens.  The
container's engine sizes its context by what is free when it starts.
Fast mode and the container were not run in pairs on the L4 or the L40S.

### What every exact row keeps

- Integer arithmetic in any order, with any instructions: int8 IMMA
  (`mma.m16n8k32`: one k step is one 32-block), DP4A, IMAD. Every float step
  as written: IEEE binary32 `FADD`/`FMUL`/`FFMA` rounded to nearest even,
  never `.FTZ` (subnormals kept), an `FFMA` only where the contract fuses.
  Division and square root correctly rounded (a `MUFU.RCP`/`MUFU.RSQ` seed
  is fine only inside a sequence that gives `div.rn` / `sqrt.rn`); no
  `MUFU.EX2` or other approximation as a value: exp is the contract's
  polynomial. No HMMA or other tensor-core float math (its products and
  accumulation order are not the contract's). Hand-written SASS emits each
  step as written; a CUDA C kernel would need `-fmad=false -ftz=false
  -prec-div=true -prec-sqrt=true` and explicit `fmaf`.
- Work splits by output rows and tokens. A float chain the contract writes
  as one sequence is never split across threads or CTAs, except where the
  contract itself splits: the four residue accumulators of a matrix row
  (`F[b mod 4]`, `G[j mod 4]`), attention's 512-position chunks. Stream-K
  and split-K pass integer totals or whole chains, never float partial sums
  of one chain.
- Batch invariance: each (row, token) takes exactly the steps of one token,
  so B, the chunking of a prompt, one-token tails, graph segments and the
  decode regime never change a byte.
- The same weight rows as the CPU's exact mode, tensor by tensor
  (`docs/EXACT.md`, "Load-time conversions" and the loader's choice): Q4_K
  rows as the file has them; a dense family's Q6_K projections and LM head
  as the file has them while generating and as Q8_0 rows widened by the
  integer route for prompts; Qwen3.5's Q6_K matrices as widened Q8_0 rows
  always; F16, BF16, F32, Q5_K, Q2_K as Q8_0 rows by the float route. On
  the GPU these are derived layouts (`pack_derive`, as `LAY_Q8PLANAR` is
  today) made by exact conversion rows at load, or made by the host.
- The same KV cache as the CPU run being matched: 32-bit floats (exact
  mode's default), or `--kv f16` rounded to nearest even when written.

### Each op's exact steps

| op | contract (`docs/EXACT.md`) | an sm86 exact row |
|---|---|---|
| `quant` | "Activations": per 32 values the max tree, `xs = fl(m * fl(1/127))`, `inv = fl(127 / m)`, codes `clamp(cvt(fl(x * inv)), -127, 127)`, `xsum` | writes `FMT_Q8E` (int8 per 32, f32 `xs`, f32 `xsum`); one warp per block row; `cvt` of NaN or out of range gives `INT32_MIN` (so -127), not `F2I`'s saturation (gap 1) |
| `matmul` (Q8_0, Q4_K, Q6_K) | "Matrix-vector products": exact integer block totals `T_b`, then per block `s_b` rounded once and one `fma` into `F[b mod 4]` in order of `b`, the tail chain, the fixed tree; Q4_K's `G` chain of `M_j * xsum_j`; `ADD`: `fl(x + out)` after | prompts: r443's IMMA tiles with the accumulator cleared every k step, so each step yields `T_b` per (row, token); the K loop split by residue class: a CTA runs the chain of blocks `b = p (mod 4)` in order for its tile (one `F` and one `G` accumulator per output), Q8_0's tail blocks a fifth chain, a fixup applies the tree (the stream-K fixup's place). Decode: DP4A totals across eight lanes a row, two lanes run the four chains. Q6_K generating: per-16 sums times the int8 scale as integers |
| `ffn_glu` | a matmul, then SwiGLU | fused is fine: the same steps |
| `norm` | "RMSNorm": accumulator `i mod 32` is lane `i mod 32` of a warp, sequential `fma`; the written lane tree by shuffles; `sqrt.rn`, `div.rn`; `fl(fl(x * inv) * g)` | one warp per row (q/k norm: per head) |
| `rope_kv` | "RoPE": frequencies and per-position sin/cos in binary64 with the contract's `log`, `exp`, `fast_sincos_f64`, then `(float)`; two `fma` per pair | the host computes the cos/sin rows of a chunk's positions with the CPU engine's routines (as `angles` tables are written today) and uploads them; K, V stored f32 or f16 RN |
| `attention` | "Attention": `scale = fl(1 / fl(sqrt(hd)))`, scores by the 32-lane dot tree, softmax (max tree, contract exp, 8-lane sums, reciprocal then multiply), `o` by `fma` over positions ascending, chunks of 512 from 0, merge | per (head, query, chunk): a warp for scores, lanes over `head_dim` for `o` (serial over positions), then the merge; FFMA only, no HMMA; Qwen3.5's output gate as the CPU's sigmoid |
| `swiglu` | "SwiGLU": `e = exp(-abs(g))`, the sign select, `fl(fl(fl(num * g) / fl(e + 1)) * up)` | elementwise; `div.rn` |
| `argmax` | the first index of the largest value | any tree that keeps the smaller index on ties gives it (NaN-free inputs). Metal's and the gfx packs' do. Upstream's dense `k_argmax_p1` / `_p2` do not always (equal values at 64 and 65,536 give 65,536), so the NVIDIA packs' exact rows take `k_x_argmax_p1` / `_p2` (`exact_tail.inc`); fast mode keeps upstream's |
| `embed` | `fl(float(w) * ws)` per value; a Q6_K embedding widened to Q8_0 first | elementwise |
| `last_row` | a copy | fast's row serves both modes |
| `conv_l2`, `delta`, `gated_norm` | "Gated DeltaNet (Qwen3.5)" | the delta rule token by token in prompts too (the CPU reads a chunk with the arithmetic of one token at a time; fast's chunked prefill form is another rounding), a CTA a value head: "Exact mode for Qwen3.5 dense" above |
| sampling | "LM head, argmax, sampling": `sample_top_p` on the host | the host's sampler, on the exact logits |

### How it plugs in

- `PE_MODE`: `PM_FAST` 1, `PM_EXACT` 2 (certified exact on the pack's
  GPUs), `PM_FTEST` 8 (a fast row that no card has run, `TROW`, taken with `TIE_FAST=t`),
  `PM_XTEST` 4 (an exact row under test, taken only when a test
  harness sets that bit in `ops_mode`). A row whose kernel already keeps the
  contract (copies, integer-only steps) carries `PM_FAST | PM_EXACT`. Fast
  and exact rows of one op sit in one table; the row order within a mode is
  the preference, as in fast. The bits from 0x100 up say what a row can do
  that only some calls ask for (`PM_WINDOW`).
- Forms: exact rows read and write `FMT_Q8E` (and f32); fast forms
  (`FMT_Q8_1`, `FMT_Q8XS`, ...) are never read in exact mode, so format
  settling cannot mix them: an exact `OP_QUANT` row is the only producer of
  `FMT_Q8E`.
- The host asks for a mode before the runtime starts (`tieops`:
  `TIE_EXACT=1`; `gpu/bm/engine.asm`: the blob's `ops_mode`). In exact mode
  a GGUF is served only if every call finds an exact row; otherwise the
  engine does not start.
- Certification is per row and per GPU, as on the CPU (`XC_CERT`): a row
  gets `PM_EXACT` once `tests/exact`'s golden groups for its op pass on the
  GPUs its pack targets (sm86's: A10G; L4, sm89, runs the same SASS), through
  a GPU driver for `run_exact.py --driver gpu=<cmd>` (`tieops exact GROUP`:
  exc_proto records in, one one-op graph per record with the row under
  test, the output regions out), and once a whole model's exact logits and
  ids equal the CPU's on real files.

### What it takes to reach the CPU's bytes on A10G and L4

1. The rows above for the dense family: `quant` (`FMT_Q8E`), the IMMA
   prompt GEMMs with the residue split and its fixup (Q4_K, Q8_0 for the
   widened Q6_K rows), decode GEMVs (Q4_K, Q6_K, Q8_0), `norm`, `rope_kv`
   with host cos/sin, `attention` (32-bit and 16-bit caches), `swiglu`,
   `embed`; the integer-route Q6_K -> Q8_0 layout at load. The integer work
   of a GEMM is fast's; the float work is one `FMUL` and two `FFMA` per
   output per 32-block, and one more chain per residue class to reduce.
2. Qwen3.5: done for dense files ("Exact mode for Qwen3.5 dense" above).
3. The GPU golden driver and an end-to-end check against the CPU's exact
   mode (`--dump-all-logits`, ids), on A10G and L4 in the same session as
   the speed runs.

Where it costs speed (to be measured): attention without tensor cores on
long prompts, the token-by-token delta rule in Qwen3.5 prompts, the 32-bit
cache's bandwidth in decode, and the GEMMs' float epilogue.

## Verification

`scripts/gpu/trace/` records an engine's launch stream without a GPU:
`link.sh ops|qwen35|dense OUT` links the op runtime, upstream's Qwen3.5
engine or upstream's dense engine against `trace_nvrm.asm` (a fake NVRM:
host memory at fixed addresses, every allocation, copy, submit and launch
recorded, launch descriptors walked along their chain) and `cmp.py`
compares two traces launch by launch: kernel, grid, block, registers, shared
memory, carveout, prefetch, every constant-bank dword, pointers mapped one
to one between the traces (weights by offset). Synthetic GGUFs (a real
file's header, any tensor bytes) trace the same as the real files. A
trace does not check buffer sizes: the first A10G run of the op layer
faulted (Xid 31, a write past the end of the IMMA GEMMs' block-sum
buffer, sized for 4 bytes a 32-block where the kernels write 16 bytes a
64-block) for prompts over about 200 tokens, which no trace could show.
`TIE_ALLOC_LOG=1 tieops ...` lists every GPU allocation to map such a
fault address.

What moved, and the evidence (traces on Qwen3.5-4B and Qwen3-4B Q4_K_M
headers):

- Qwen3.5 (was upstream's qwen35 engine as its own blob): prompts of 1 to
  1030 tokens (small-B GEMVs, IMMA tiles and stream-K, flash vs prefill
  attention, 512-row chunks, one-token tails, decode past position 1024),
  Unsloth's type mix (Q5_K qkv, Q8_0 alpha/beta) and llama-quantize's
  (Q4_K/Q6_K qkv, Q4_K alpha/beta: the alpha|beta GEMM): the same
  launches with the same arguments, load-time relayouts included; the only
  differences are arguments upstream leaves stale and does not read.
- Qwen3 dense (was the op layer's first program, `families/qwen3.asm`):
  prompt chunks the same launches as upstream's dense engine with FP16 KV
  (`asm-llm-gpu --kv-fp16`: IMMA GEMMs, block sums, stream-K fixups, the B
  = 1 tail chunk); decode the same kernels, with gate and up as one GEMV
  (one launch per layer fewer, each row computed as before).

### Profiling (`TIE_PROF`)

`TIE_PROF=PATH tieops MODEL lbench 512 128 1` (or `ids`, `bench`) times
every launch on the GPU: the encoder sets each launch descriptor's second
semaphore (QMD `RELEASE1`, four words: payload and the GPU's timestamp) to
a per-slot stamp written when the launch ends, and each submit releases a
channel semaphore with a timestamp (after a wait for idle) when its first
launch may start. After a graph is done, `enc_run` appends a record per
launch (kernel, op, graph class, nanoseconds from the end of the launch
before it in its chain, or its segment's start, to its end), and tieops
writes the records to `PATH` at exit. `scripts/gpu/prof.py TIEOPS PATH`
reports time per kernel and per op for prompt chunks, decode steps and the
load-time one-row graphs. A launch's time includes its own start-up (the
chain's dependent launch), so small kernels read a microsecond or two
high. Without `TIE_PROF` the descriptors and pushbuffers are the same
bytes (launch traces compared on synth-g4-mix and on Qwen3-4B). It works on
Blackwell too, and not on the V100.

### On an A10G (December 16, 2026)

AWS g5.xlarge (A10G, 24 GB), NVIDIA's driver; the op layer's `tieops`
against the engines it replaces (`qwen35` and `asm-llm-gpu --kv-fp16` built
from fork main, and main's `tieq3`, the op layer's first form) and llama.cpp
467be7e23 (`llama-bench`, CUDA, `-p 512 -n 128 -r 3`, the better of flash
attention on and off: on, for every model). Prompt: 512 tokens; decode: 128
tokens from an empty context; mean of 3 runs. Files: Qwen3.5-4B Q4_K_M
(Unsloth), Qwen3-4B, 8B and 14B Q4_K_M.

| model | prompt tok/s: op layer / before / llama.cpp | decode tok/s: op layer / before / llama.cpp |
|---|---|---|
| Qwen3.5-4B | 6,539 / 6,528 (`qwen35`) / 6,305 | 143.04 / 143.11 / 139.82 |
| Qwen3-4B | 7,776 / 6,726 (`tieq3`) / 7,131 | 164.53 / 155.63 / 149.31 |
| Qwen3-8B | 4,398 / 3,635 / 4,195 | 100.09 / 96.75 / 93.01 |
| Qwen3-14B | 2,497 / 2,109 / 2,474 | 56.63 / 55.45 (1 run) / 52.43 |

Upstream's dense engine (`asm-llm-gpu --kv-fp16`, prompt without the LM
head) reads the same prompts at 7,754, 4,420 and 2,504 tok/s: the op layer
runs its prompt kernels. Splitting a chunk's graph (`TIE_PARTS=0` turns it
off) is worth 0.6 to 1% of prompt time. Qwen3.5's decode is 0.05% slower
than `qwen35`'s (894.8 against 894.4 ms for 128 tokens, every run).

Output, 4 prompts of 12 to 1,517 tokens, 64 generated: Qwen3.5-4B
(Unsloth's; the llama-quantize mix in an earlier run) the same text as
`qwen35` up to the end-of-sequence token, where `tieops` stops (8 to 92
bytes). Qwen3-4B: the same 64 ids as `asm-llm-gpu --kv-fp16` (the engine
whose prompt kernels the op layer now runs) on all 4 prompts. Qwen3-8B: the
same on the two short prompts; on the two long ones (921 and 1,489 tokens)
`asm-llm-gpu`'s ids part from the op layer's, while the op layer's equal
`tieq3`'s on the longest: a decode difference between the two engines that
was there before this change. `tieq3` and the op layer's first commit
give the same ids on every prompt.

## Gemma 4 (12B, 31B, 26B-A4B)

`families/gemma4.asm`, on the dense rows (family id 1).  In both modes, 26B-A4B
and the 12B have run on an A10G, an L4 and an L40S, and the 31B on an L40S ("On the
cards", below).  On an RTX PRO 4500 Blackwell 26B-A4B and the 12B run in both modes and the 31B in fast mode
([below](#the-12b-on-an-rtx-pro-4500)).  What differs from Qwen3:

- Two kinds of layer.  Five of six slide over a window of 1,024 positions, with
  heads of 256.  The sixth sees every position, with heads of 512, fewer KV
  heads and RoPE frequencies of its own.  The program reads a layer's kind off
  the rows of `attn_q`: heads times head width.
- Each kind has its own KV cache, a sliding layer's only as long as its window
  needs ("Shorter caches", below).
- `v` goes through an RMSNorm without weights (`rope_kv` flag 64).  A global
  layer has no `attn_v`: its `v` is `k` before the norm and RoPE (flag 128).  In
  fast mode the rows between the product and RoPE are then q and k alone, because
  the Q8_0 prompt GEMMs write rows of M values and no wider ones.
- The outputs of attention and of the feed-forward are normed before they are
  added (`norm_add`), the gate is GELU (`geglu`), and the logits have a soft cap
  (`softcap`).
- The embedding is the LM head.  A Q4_K one is read as the file's values, times
  sqrt(dim), as the CPU engines do.
- 26B-A4B has 128 experts beside the dense feed-forward, 8 for a token.  The
  router reads the residual stream through a norm of its own (`norm_mul`), the
  experts through another.  `moe_glu` runs them by lists of tokens
  (`moe_lists_args.inc`), with GELU (`act=2`), gate and up in one tensor
  (`flags=4`), a scale an expert (`ds=`), and the sum in rank order (`sum=1`:
  `k_x_moe_sum_r`, `gemma_moe.inc`).  Both outputs are normed, added, and normed
  again.

- E2B and E4B, which no card has run yet, have per-layer inputs: `ple_in` makes 256 values a layer and token
  of the embedding's projection and a row of their table, and at a layer's end `ple_gate`
  lets some of them through to the stream.
- The last layers of E2B and E4B, 20 of 35 and 18 of 42, have a `q` alone (flag 256) and read the caches of the last sliding and the
  last global layer before them (`kvof`).  Nothing reads what they compute for a prompt's
  earlier tokens.  So they are in the `head` graph, which runs once a prompt, for its last token.  There a layer's
  attention stands at the prompt's last position (`HEAD_STATE`).
  In exact mode their `q` goes by its own type, whatever types the file's `k` and `v` of such a layer have (`gm_reads`,
  `prog.asm`), and a prompt's last token reads the Q8_0 rows of a Q6_K `ffn_down` there, as in every other layer (`wsel`).
  `synth-gm-e4b.gguf` has the mixture of E4B's Q4_K_M file, where both happen.

Its rows are in `kernels/sm86/gemma_rows.inc`, before the dense ones, with their
writers in `gemma_args.inc`.  The matrix products, norms and quantizers are the
dense family's: the widths of the 12B and the 31B are multiples of 256.  In the
26B-A4B the dense feed-forward is 2,112 wide and an expert 704, both 128 k + 64.
No K-quant holds such a row, so a 4-bit file has Q5_0, Q5_1 or Q8_0 there.  The
host makes Q8_0 rows of them as they load (`q5_conv.inc`), and `k_x_gt_q80` and
`k_x_mv_q80` read those in both modes.  The experts' gate and up rows stay the
file's blocks when they are Q4_K (`perm experts`, a tensor's row order in the
program), and become Q8_0 rows when they are Q5_K or Q6_K.

| kernels | file | what |
|---|---|---|
| `k_x_norm_add`, `_b`, `k_x_softcap` | `gemma_kernels.inc` | both modes |
| `k_x_embed_q4f`, `k_x_geglu`, `k_x_rope_g256`, `_g512` | `gemma_kernels.inc` | exact mode, KV in 32 bits |
| `k_g_rope_256`, `_512` | `gemma_kernels.inc` | fast mode, KV in FP16 |
| `k_x_gm_pin`, `k_x_gm_pgate` | `gemma_kernels.inc` | both modes, E2B's and E4B's per-layer inputs and their gate |
| `k_x_attn_g256`, `_g512` | `gemma_attn.inc` | exact attention of a prompt chunk: a warp a (token, query head) |
| `k_x_attn_gb256`, `_gb512` | `gemma_attnb.inc` | the same bytes with four queries a warp and K and V a part ahead in shared memory |
| `k_x_attn_gc256`, `_gc512` | `exact_attnc.inc` | the same bytes with eight queries a warp, K and V loaded once for 32 queries, one pass over several chunks |
| `k_x_attn_gd256`, `_gd512_8`, `_gd512_16`, `k_x_attn_gm256`, `_gm512` | `gemma_attn.inc` | exact attention of one token: a CTA a chunk of 512 positions, then the chunks joined |
| `k_g_attn_256`, `_512` | `gemma_fast.inc` | fast attention of a prompt chunk on HMMA.16816, 32 queries by 32 keys a tile |
| `k_g_attn1_256`, `_512` | `gemma_fast.inc` | fast attention of one token |
| `k_g_attn_i`, `k_g_attn1_i` | `ink_fast.inc` | the two above for Inkling 2: an f32 cache, a bias by distance, sinks |
| `k_g_ink_tile8` | `gemma_tile.inc` | fast mode's prompt GEMM on NVFP4 rows by expert, made int8 as they're loaded, 128 rows by 64 tokens a tile |
| `k_g_geglu`, `_q8` | `gemma_fast.inc` | the GELU gate, as f32 in place or as the down GEMM's int8 rows |
| `k_x_norm_mix1`, `_mix2`, `_mix1_120`, `_mix1_168` | `gemma_mix.inc` | both modes, `norm_mix`: one product's rows in or two, and rows of the 12B's and 31B's lengths |
| `k_x_rdots_1`, `k_x_rdots_c` | `gemma_route.inc` | both modes, the router's logits for a few tokens, and in tiles of 32 tokens by 16 experts |
| `k_gm_tile_q4kg`, `_q80`, `_q51`, `k_gm_tiles`, `k_gm_gr_q51` | `gemma_tile.inc` | fast mode: a prompt's experts in tiles of 128 rows by 64 tokens |
| `k_kq4_gelu_128`, `k_kq6_gelu_128` | `kq128.inc` | fast mode: gate and up with GELU in one 128 x 128 tile |
| `k_k80_gelu_128`, `k_k80_imma_128` | `kq128.inc` | fast mode on Ada: the same for Q8_0, and the other Q8_0 products in such tiles |
| `k_kq6r_imma_128` | `kq6r.inc` | fast mode: Q6_K products in such tiles, with one scale for 32 weights |

The cards that have run a model take the newer ones of these for it: `k_x_norm_mix*`,
`k_x_rdots_1` and `_c`, `k_x_attn_gb*`, the 128 x 128 tiles and the experts' tiles.  With them come the experts'
`k_x_gs_q4kg` and `k_x_gr_q4kg` in exact mode, one token's Q8_0 products on `k_x_gr_q80` in
fast mode too, the experts beside the dense feed-forward (`lane`), and prompt chunks of up to
2,048 tokens (`rows_max`).  A chunk of 512 tokens goes to nearly all of 26B-A4B's 128 experts a layer,
and a larger one reads their weights once for more tokens.  The dense models read long prompts
faster in such chunks too.  `gm_sms` in `prog.asm` lists the
GPUs by the model's width, and `gm_mode` sets `PM_GMF` or `PM_GMX` there, which the rows
`GROW` and `GXROW` ask for.  On other GPUs the rows stand under test
(`TIE_FAST=t`, `TIE_EXACT=t`), and the older kernels run.

**The experts' tiles in fast mode** (`gemma_tile.inc`).  `k_x_gs_q4kg` and `k_x_gs_q80`
get a grid of every expert by the tiles that all of a chunk's tokens would fill.  With 512 tokens and 128
experts that is eight tiles an expert, and most of them have no token: such a workgroup takes
a whole SM, reads a count and ends.  `k_gm_tile_*` take a list of the tiles that there are,
as exact mode's 128-row tiles do (`k_x_tiles`, `exact_gemmw.inc`).  Those keep
four chains an output, so they read a row in two passes, and Q4_K's minimums in two more.
Fast mode adds the blocks up as they come, in one pass, and has two chunks of a row
on the way at a time.  `k_gm_tiles` makes the list for chunks of more than 512 tokens.
`tests/exact/gpu/test_gemma_tile.py` checks all three on the emulator.

**The experts' Q5_1 rows in fast mode.**  Unsloth's UD-Q4_K_M has the experts' down matrices in Q5_1.  Exact mode reads them as
Q8_0 rows, 34 bytes for 32 weights (`cv_q51`).  Fast mode keeps the file's weights, 24 bytes for 32 (`cv_q51r`), in an order that the
kernels unpack quickly: `k_gm_tile_q51` for a chunk, `k_gm_gr_q51` for a few tokens.  With 512 tokens a prompt chunk reads
nearly every expert once, and that waits for the card's memory.  `gm_sms`' third column (`PM_GMQ`) turns these rows on.

**Q6_K with one scale for 32 weights** (`kq6r.inc`).  In a Q4_K_M file the 12B and the 31B have half of
their down matrices, and of `attn_v`, in Q6_K.  It has a scale for each 16 weights, and the tokens' int8 rows
have one for each 32, so a product needs two sums for 32 weights and multiplies each by its scale, for every token.
`k_kq6r_imma_128` scales the weights once for the 128 tokens of a tile, as it puts them into shared memory: the 16 with the
larger scale stay as they are, the others are rounded to a quarter of that scale's step.  Then a product is one sum, as with Q8_0.
`make test-gpu-kq128` compares it with the sums in binary64 and says how far off a weight can be.  Accuracy with it: below.

### The 12B on an RTX PRO 4500

Unsloth's Q4_K_M file (7.1 GB) starts there in exact mode, with a context of 32,768 tokens in 14.9 of the card's 32 GB.  Two rows were missing
in that build's table (`gemma120_rows.inc`): the norm between two products for rows of 3,840 values, and the Q4_K embedding that is the LM head
too, which was read as Q8_0 rows and gave other logits.  On December 29, 2026 (AWS g7.2xlarge, driver 595.112.13) it gave its five recorded
answers and the L40S's and the CPU engine's answers to 16 requests with functions.  Through the server, with one user, it read a prompt of 1,944 tokens at 2,616
tokens/s and one of 6,764 at 2,322, and wrote 76 tokens/s.  llama.cpp v1.2.0 on that card: 2,544, 3,172 and 85.

Fast mode reads a prompt of the 12B and the 31B in 8 bits (`read120_rows.inc`): gate and up in one product with its GELU, and the norms between two
products write the next one's int8 rows.  A chunk's attention has a group's heads together (`gemma_wide.inc`).  On December 30, 2026 (AWS g7.2xlarge,
driver 595.112.13) the 12B wrote exact mode's tokens after the four recorded questions, with a KL divergence of 5.9e-3 at most.  Tokens a second, one
request, beside llama.cpp v1.2.0 at the best of flash attention on and off and -ub 512, 1,024 and 2,048, the median of three rounds in turns
(`scripts/bench/best.py`; writing: 64 tokens after 512 and after 8,192):

| RTX PRO 4500, fast mode / llama.cpp | reading 512 | 2,048 | 8,192 | writing | after 8,192 |
|---|---|---|---|---|---|
| Gemma 4 12B Q4_K_M | 4,338 / 3,867 | 4,255 / 3,887 | 3,990 / 3,752 | 85.4 / 84.0 | 81.5 / 80.1 |
| Gemma 4 31B Q4_K_M | 1,583 / 1,505 | 1,597 / 1,468 | 1,507 / 1,405 | 35.3 / 35.3 | 33.7 / 33.3 |
| Qwen3.8-27B Q4_K_M (LM Studio) | 1,684 / 1,718 | 1,743 / 1,718 | 1,711 / 1,679 | 40.8 / 41.4 | 39.6 / 40.2 |
| Llama 3.1 8B Q4_K_M | 7,203 / 6,516 | 6,471 / 6,241 | 5,831 / 5,722 | 138.6 / 136.5 | 117.1 / 112.8 |
| gpt-oss-20b MXFP4 (another machine, earlier that day) | 10,747 / 10,402 | 13,166 / 12,116 | 11,689 / 11,695 | 228 / 213 | 213 / 200 |

One token after a long prompt shares each layer's positions out among several CTAs there too, as on the older cards (`heads_long.inc`, `heads_long256.inc` and
`gemma_long.inc`; `long120_rows.inc`; `CARD_SHARE` in `cards120.inc`).  Before, after 8,192 tokens, the 12B wrote 72.1 tokens/s, the 31B 31.6 and Qwen3.8-27B 37.5.  After
prompts of 1,025, 4,000 and 8,000 tokens the 12B and Qwen3-4B wrote exact mode's six tokens.  The 31B's and Qwen3.8-27B's scores after 8 tokens written behind a prompt of
1,672 and 1,520 had the CPU engine's first choice, with a KL divergence of 2.7e-4 at most.

The 31B's exact mode asks for 34 GB, more than the card has, and says so.

The A10G takes the 128 x 128 tiles for the 12B's Q4_K and Q6_K matrices too (`kh_tiles`).  For Q8_0, as in 26B-A4B's
attention and dense feed-forward, it keeps the older ones, which are faster there.

All three start in fast mode on every GPU of this pack that has the memory, and in exact mode on
the cards named above (`gpu/bm/runtime/ops/ran.inc`, by the model's width).  Of the 12B and the 31B, Q4_K_M files
have run on the cards, Q8_0 files haven't.
26B-A4B needs Q4_K experts, as Unsloth's UD-Q4_K_M has.  Files with Q5_K, Q6_K or Q8_0
ones use rows that no card has run with this model's size, and are refused too.
`TIE_FAST=t` and `TIE_EXACT=t` run it for a test.

### On the cards

Unsloth's UD-Q4_K_M of 26B-A4B on an L4 (Google g2-standard-8, AWS g6.xlarge), an A10G
(AWS g5.xlarge) and an L40S (AWS g6e.xlarge), Unsloth's Q4_K_M of the 12B on the same three, and
that of the 31B on the L40S, December 24 and 25, 2026.

Exact mode, against the CPU engine, 26B-A4B and the 31B with the older kernels:

- All logits after prompts of 1, 40, 700 and 2,600 made-up token ids, after 40, 600 and
  2,048 tokens of text, and after a prompt of the recorded answers' tokens: the same
  bytes.
- The five recorded requests ([EXACT.md](EXACT.md#reference-answers)) through the server
  and `tie-gpu`: the recorded texts.  The logits of generated tokens weren't compared
  there.
- Small files, prompts of 1 to 600 tokens: the same bytes.  They have the heads of the 12B
  and of the 31B too.  The one with Q8_0 and Q6_K experts ran on the L4 alone: exact
  mode's rows for those still need `TIE_EXACT=t`.

With the newer kernels, all three models on each of their cards: all logits after 1, 3, 40, 600 and
2,048 tokens of text, the last in one chunk, the same bytes.  The five recorded requests
through the server and `tie-gpu` gave the recorded texts on each of those cards too.

**How near fast mode is.**  26B-A4B, against the logits that llama.cpp v1.2.0 computes in float32
on a CPU from the same file, for the same tokens.  16 questions in the chat format with
llama.cpp's own greedy answers, and 8 passages of wikitext-2 as the model's answer, 320 tokens
each, the last 256 places compared, one token at a time (an L4, December 24, 2026):

| | answers: same first choice | KL, mean | perplexity | articles: same first choice | KL, mean | perplexity |
|---|---|---|---|---|---|---|
| llama.cpp | | | 1.086 | | | 17.233 |
| exact mode | 99.0% | 0.0023 | 1.086 | 97.7% | 0.0068 | 17.224 |
| fast mode, older kernels | 99.1% | 0.0024 | 1.085 | 97.6% | 0.0074 | 17.282 |
| fast mode, newer kernels | 99.0% | 0.0025 | 1.084 | 97.9% | 0.0065 | 17.186 |

The A10G and the L40S give the last row to the digit.  The CPU engine's exact mode gives the same row as the GPU's, and its fast mode 99.1% and 0.0023
for the answers, 97.5% and 0.0068 for the articles.  How near is near enough: with ggml-org's
Q8_0 file in llama.cpp as the reference, this 4-bit file is off by a KL of 0.0128 in llama.cpp
and 0.0127 in exact mode for the answers, by 0.036 and 0.035 for the articles.  So the
difference between the engines is a fifth of what the 4 bits cost.

The 12B and the 31B, the same way, with the kernels that they take:

| | answers: same first choice | KL, mean | perplexity | articles: same first choice | KL, mean | perplexity |
|---|---|---|---|---|---|---|
| 12B, exact mode | 97.2% | 0.0122 | 1.122 | 96.4% | 0.0166 | 12.997 |
| 12B, fast mode, L4 | 96.9% | 0.0137 | 1.126 | 95.2% | 0.0213 | 13.069 |
| 12B, fast mode, A10G | 97.0% | 0.0139 | 1.126 | 96.0% | 0.0215 | 13.068 |
| 31B, exact mode | 99.0% | 0.0030 | 1.082 | 96.7% | 0.0098 | 18.518 |
| 31B, fast mode, L40S | 98.9% | 0.0035 | 1.084 | 96.4% | 0.0116 | 18.562 |

One token at a time runs few of a prompt's kernels, so the same places were read 8 and 16 tokens at a time too: there the mean KL
with one scale for 32 weights of Q6_K doesn't differ from that with two by more than its standard error allows.

Is that near enough?  On an ARM CPU (Graviton4), against the Q8_0 file of the same model in llama.cpp, the 4-bit file is nearer in TIE than
in llama.cpp, in both modes:

| KL from the Q8_0 file, mean | llama.cpp | exact mode | fast mode |
|---|---|---|---|
| 12B, answers | 0.089 | 0.075 | 0.075 |
| 12B, articles | 0.091 | 0.075 | 0.076 |
| E2B, answers | 0.091 | 0.084 | 0.083 |
| E2B, articles | 0.127 | 0.118 | 0.117 |

That is the CPU engine's fast mode, not a card's, and the 31B hasn't been measured this way.

**Compare on text in the chat format.**  Fast mode's limit, a KL of at most 0.05 from exact mode right after the prompt, is checked there for Gemma 4, as people use it.  On raw text these instruct models are noise in every
engine: on wikitext-2 without the format llama.cpp itself has a perplexity of 15,430 with this
file, and any two engines, or two modes, choose another word in a quarter of the places.  One
prompt's KL then moves by a factor of ten or more, up or down, with a last bit.  With the 12B on an L4 after 64 pieces of plain text, 26
of TIE's fast mode were over 0.05 and 23 of llama.cpp's; after 72 in the chat format none was, of either ([the table, and the other cards](#l4-gemma-kl)).  For the record,
fast mode against exact mode on the A10G, 26B-A4B after 14 such prompts:

| tokens | 120 | 210 | 330 | 450 | 560 | 600 | 760 | 900 | 1,100 | 1,300 | 1,500 | 1,700 | 1,900 | 2,040 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| older | 0.080 | 0.012 | 0.091 | 0.30 | 0.0026* | 0.0009 | 0.066 | 0.102 | 0.165 | 0.0006 | 0.38 | 0.0010 | 3.36* | 0.0025 |
| newer | 1.31* | 0.0025 | 0.0073 | 0.018 | 0.010* | 0.033 | 0.038 | 0.109 | 0.050 | 0.0045 | 1.39* | 0.0009 | 0.40 | 0.0033 |

(*: another first choice than exact mode's.  Near ties are the ones after 560 tokens, 0.02 between
the two words, and after 1,500, 0.26.)

Long prompts in the chat format are not like that.  On the L4, 16 prompts of 1,904 tokens, six answers and articles in a
row, gave 26B-A4B's fast mode a mean KL of 0.0005 from exact mode, 0.007 at most, and the same first choice each time; the 256 tokens
written after them 0.0032, with the same first choice in 99.6%.  Chunks of 512 tokens instead of one of 2,048 gave the same picture.

Of the five recorded requests ([EXACT.md](EXACT.md#reference-answers)), 26B-A4B in fast mode with
the older kernels gives four recorded texts word for word, and the sampled one goes on differently
after a sentence and a half.  The 31B gives all five.

26B-A4B:

| tokens/s | | prompt of 512 | prompt of 2,048 | writing |
|---|---|---|---|---|
| L4 | fast | 3,539 | 4,302 | 64.2 |
| | exact | 3,330 | 3,490 | 60.4 |
| | llama.cpp v1.2.0 | 3,134 | 3,106 | 61.7 |
| A10G | fast | 5,192 | 6,607 | 113.2 |
| | exact | 4,170 | 5,150 | 104.0 |
| | llama.cpp v1.2.0 | 4,080 | 4,105 | 103.9 |
| L40S | fast | 12,473 | 15,141 | 164.4 |
| | exact | 10,280 | 12,230 | 146.9 |
| | llama.cpp v1.2.0 | 10,519 | 10,175 | 149.5 |

TIE's are the medians of sessions on December 25, 2026, llama.cpp's are from an earlier one; all lines but exact mode's are from December 29 ([more](#l4-chunks)).  Exact mode's 512 tokens on the A10G are
from before the experts' tiles for lists (`k_x_gl_q4ke`, `k_x_gl_q80e`).

The 12B:

| tokens/s | | prompt of 512 | prompt of 2,048 | writing |
|---|---|---|---|---|
| L4 | fast | 2,040 | 2,153 | 34.2 |
| | exact | 1,630 | 1,510 | 29.8 |
| | llama.cpp v1.2.0 | 1,955 | 1,909 | 32.4 |
| A10G | fast | 3,096 | 3,097 | 64.0 |
| | exact | 2,450 | 2,215 | 54.3 |
| | llama.cpp v1.2.0 | 2,786 | 2,684 | 59.3 |
| L40S | fast | 8,130 | 8,105 | 91.9 |
| | exact | 6,220 | 5,790 | 78.8 |
| | llama.cpp v1.2.0 | 7,017 | 6,794 | 85.2 |

All lines but exact mode's are from December 29, 2026 ([more](#l4-chunks)).  An L4 draws its 72 W there, so its clock falls with
either engine.  Keeping the state block, which every kernel reads, in the card's memory instead of the computer's made no difference there.

The 31B:

| tokens/s | | prompt of 512 | prompt of 2,048 | writing |
|---|---|---|---|---|
| L40S | fast | 2,903 | 2,999 | 37.9 |
| | exact | 2,420 | 2,220 | 32.7 |
| | llama.cpp v1.2.0 | 2,767 | 2,640 | 35.8 |

**Where exact mode's time goes.**  A prompt of 512 tokens, milliseconds in each kind of kernel (`TIE_PROF`, which slows
both modes a little), exact / fast.  Exact mode took the matrices in tiles of 64 rows in these runs:

| | 12B, L4 | 12B, A10G | 12B, L40S | 31B, L40S |
|---|---|---|---|---|
| Q4_K matrices | 289 / 193 | 201 / 129 | 81 / 49 | 210 / 133 |
| Q6_K matrices, and `attn_v` beside them, as Q8_0 rows | 64 / 45 | 44 / 22 | 18 / 10 | 48 / 26 |
| GELU | 20 / 0 | 12 / 0 | 5 / 0 | 9 / 0 |
| attention and RoPE | 36 / 16 | 24 / 16 | 11 / 6 | 25 / 12 |
| norms and the rest | 16 / 15 | 12 / 11 | 5 / 6 | 10 / 10 |
| together | 425 / 269 | 293 / 178 | 120 / 71 | 302 / 182 |

- Six tenths of the difference is in the Q4_K matrices.  For 64 rows by 64 tokens and 256 weights a row, a warp of exact mode
  issues 5,940 instructions in tiles of 64 rows and 5,690 in tiles of 128, fast mode 4,270 (counted on the emulator).
  1,024 of them are the block minimums, a multiply-add for each output and block of 32, which the contract adds up in chains of their
  own.  Fast mode has the tensor cores do them in TF32, whose 10 bits of mantissa exact mode can't take.
- Fast mode has the GELU in the tile that makes gate and up.  Exact mode writes both to memory and reads them again.
- Exact attention keeps K and V in 32 bits and adds each score up in the contract's order.
- The exact reading speeds of the 12B and the 31B above are from `exact_gemml.inc`'s tiles of 128 rows and `exact_attnc.inc`'s attention
  (December 25, 2026).  Left to gain without another contract: the GELU in the tile.
- A longer prompt gives attention more of it: at 2,048 tokens 28% for the 31B on the L40S and 27% for the 12B on the A10G.
- Loads that tell the L2 cache to give up the weights' lines first (`L2::evict_first`) changed nothing in fast mode for the 12B on the L4.

TIE's are `lbench` runs at a context of 4,096 tokens, llama.cpp's `llama-bench` with flash attention, its faster setting, on the
same machine and file, one after the other.  Each is the median of the runs after the first: of a few rounds of ours their mean, of
llama.cpp's the best round but for the 12B on the L4, whose rounds are averaged on both sides, because that card slows down as it warms up.  On all three cards 26B-A4B
took at most 21,236 MiB.

E2B and E4B are refused at the start, because no card has run them.  `TIE_FAST=t` and `TIE_EXACT=t` start them for a test.  On the
emulator small files with their layers give the CPU engine's bytes in exact mode, and files with the
real models' shapes set up and record in both modes, at 4,096 and 32,768 tokens.  The V100's pack has none of these kernels, so Gemma 4 does not start there either; on Blackwell
26B-A4B, the 12B and the 31B run on an RTX PRO 4500 ([above](#mixtures-on-blackwell)), and E2B and E4B have kernels, under test.

Memory: a tieops without a GPU was given files with the models' shapes and
an assumed Q4_K_M mix of types.  It asked for this much:

| | fast, 4,096 tokens | fast, 32,768 | exact, 4,096 | exact, 32,768 |
|---|---|---|---|---|
| 12B | 8.7 GiB | 9.2 GiB | 11.3 GiB | 12.2 GiB |
| 31B | 22.4 GiB | 24.6 GiB | 30.0 GiB | 34.5 GiB |
| 26B-A4B | 18.0 GiB | 18.6 GiB | 18.6 GiB | 19.8 GiB |
| 26B-A4B, Unsloth's UD-Q4_K_M file | 18.7 GiB | 19.4 GiB | 19.2 GiB | 20.4 GiB |

The last row is the real file.  Its attention, dense feed-forward and embedding
are Q8_0, the experts' gate and up Q4_K, their down matrices Q5_1.  26B-A4B fits
a 24 GB card.

The 31B's weights take 20.2 GiB in the form the kernels read.  With the caches
and buffers that is about all a 24 GB card has, even at 4,096 tokens, so plan on
an L40S (48 GB) for it.  In fast mode it runs on an RTX PRO 4500 (32 GB) too.

### Shorter caches

A layer with a sliding window never reads a position from before the window, so
its KV cache can be a ring: position p in row p mod the ring's rows.  Any program
can have one, for some layers or all:

- `ring(W)`, in an expression, is the rows such a cache needs: W - 1 and the
  tokens of a prompt chunk (512), up to a power of two.  A chunk writes all its
  rows before it reads the first.  Where the context is shorter, or W is 0, it is
  the context.
- A `state`'s size may use the layer (`L`), and so may the ring:
  `state ks rows(wk[L]) * ring(win) * kvb`.  `kvstride` has to say the same.
- `context`'s key `cache=E` is what layer `L`'s cache takes at MAXSEQ positions.
  The runtime adds the layers up when it picks a context.  `per_pos` is then
  what a position takes besides.
- The kernels keep the real positions, for RoPE, the window and exact mode's
  chunks of 512.  Only a row's address is masked, with the rows less one.  The
  writer finds the rows from `kvstride` (`gm_mask`, `gemma_args.inc`).  A layer
  may only have a ring if every kernel that serves it does this: today those for
  heads of 256 and 512, and Muse Glimmer's for heads of 128.

Nothing else changes: the engine never goes back to an earlier position but to
the first (`lo_reset`).

Checked without a GPU:

- `make test-gpu-gemma-kernels`: the exact kernels against the reference
  (`tests/exact/ref`), byte for byte, the fast ones against binary64, with every
  hazard collected.  And the Q8_0 rows that the host makes as a file loads, against
  `scripts/gguf_to_asmbin.py`.
- `make test-exact-gpu-prompts-gemma`: exact mode's logits of whole prompts and of
  generated tokens on the SASS emulator, on small files with the models' head
  groupings, a window of 6, and in one of them experts.  A prompt's are the CPU
  engine's bytes.  A generated token's are the bytes of the contract's model (`ref_steps.py`).  One
  prompt goes on past the ring's end.
- `make test-gpu-gemma-fast`: fast mode's logits of such a prompt and of a
  generated token, near the exact ones.  The test allows 0.005 of the logits'
  spread for a prompt and 0.03 for a generated token, or 8 times what the CPU's
  own fast mode is off.
- `make test-gpu-gemma-server`: behind the Go server, the engine's prompt ids are
  the CPU engine's and its launches are tieops'.  What it cannot serve is
  refused, and so are models of other widths than those that have run, without `TIE_FAST=t`.  Files with the real models' shapes have a kernel for every
  operation, in both modes.

## Muse Glimmer

`families/muse.asm`, on the dense rows (family id 1): Meta's Muse Glimmer 1.5
30B, text.  An A10G, an L4 and an L40S have run it with Meta's Q4_K file, in both
modes, so it starts there and with that type of matrix alone.  On any other GPU
`p_mu_rope` (`muse_args.inc`) refuses it by the list `x_ran`, and types that didn't
run stand after `test` in the program.  `TIE_FAST=t` and `TIE_EXACT=t` start both for
a test.  What differs from Qwen3:

- Three of four layers slide over a window of 2,048 positions, with RoPE on
  adjacent pairs.  The fourth sees every position and has no RoPE.  The program
  reads which is which from the file: `meta()` of a BOOL array of at most 64
  entries is its bits, entry `i` as bit `i`.
- A layer without RoPE reads a table with `rot=0`: every cos 1 and every sin 0.
- The embedding goes through a norm without weights (`norm_mul`).
- 16 query heads read one KV head of 128 values.
- Before the output projection the attention's output is multiplied by the
  sigmoid of a gate made from the layer's input (`sgate`).
- The norms after attention and feed-forward (`norm_add`) have an epsilon of
  their own.  The output matrix isn't the embedding, and the logits are scaled,
  then capped (`scale`, `softcap`).
- `q`, `k`, `v` and the gate are one matrix to the CPU engines: exact mode reads
  the file's Q4_K rows where all four are Q4_K, else the Q8_0 rows of each
  (`prog.asm`, `mark_muse`).

Its rows are in `kernels/sm86/muse_rows.inc`, their writers in `muse_args.inc`
and Gemma 4's `gemma_args.inc`.

| kernels | file | what |
|---|---|---|
| `k_x_rope_pn`, `k_g_rope_pn` | `muse_kernels.inc` | the q and k norms, RoPE on adjacent pairs, the KV store; exact and fast |
| `k_x_sgate`, `k_g_sgate`, `k_g_sgate_q8` | `muse_kernels.inc` | the gate; exact, fast, and a chunk's in fast mode straight into the next product's int8 rows |
| `k_x_attn_g128`, `k_x_attn_gd128`, `k_x_attn_gm128`, `k_g_attn_128`, `k_g_attn1_128` | `muse_kernels.inc` | Gemma 4's attention kernels at heads of 128 |
| `k_x_attn_q128` | `muse_attn.inc` | a prompt's exact attention with four query heads a warp |
| `k_g_norm_add13` | `muse_kernels.inc` | a chunk's norm after attention and feed-forward, added to the residual: the row in registers from one round of loads |
| `k_h_attn_qw`, `k_h_attn_qw16` | `heads_wide.inc` | a chunk's fast attention ([above](#a-chunks-attention-after-a-long-prompt-on-sm86-fast-mode)) |
| `k_x_norm_q13` | `muse_norm.inc` | the exact norm that quantizes too, for the model's rows of 6,656 values |

The sliding layers' caches are rings of 4,096 rows ("Shorter caches"); the RoPE and
attention kernels here mask a row's address.  Memory, computed from the file's sizes
and the program's reserve: Meta's 4-bit file and its cache take 16.7 GB at 4,096
tokens in fast mode and 17.6 GB at 32,768 in exact mode, so it fits a card of 24 GB.

The container and the no-OS image take it.  The no-OS image ran on an A10G (g5.xlarge) and an L4
(g6.xlarge) in exact mode on December 24, 2026: the CPU engine's five answers, 400 tokens at most.  The V100's pack and the Blackwell build don't have all its kernels.

On an A10G, an L4 and an L40S (AWS g5.xlarge, g6.xlarge and g6e.xlarge, NVIDIA's driver
595.112.07, December 24, 2026), with `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (sha256
`ded20b3b`):

- Exact mode through the Go server and `tie-gpu`: the five recorded requests
  ([EXACT.md](EXACT.md#reference-answers)) gave the recorded tokens, all 184, on each
  card.  The longest prompt has 1,599.
- Exact mode's logits, all 202,048, after prompts of 1, 40, 700 and 2,600 made-up
  tokens and of 184 tokens of text: the CPU engine's bytes on each card.  On the L4 and
  the L40S after 5,000 tokens too, where the sliding layers' rings have gone round.  So
  were those of two small files with random weights, after eight prompts of 1 to 600
  tokens each.
- Fast mode's logits after these prompts, against exact mode's: the same first choice
  each time, KL 1.9e-4 to 5.0e-4.  Its answers to three questions were sensible and
  ended by themselves.

Speed, with `lbench` at a context of 4,096 tokens, llama.cpp v1.2.0 with `-ngl 99
-fa 1` on the same file:

| tokens/s | prompt of 512 | prompt of 2,048 | writing |
|---|---|---|---|
| A10G, exact | 785 | 689 | 25.3 |
| A10G, fast | 1,402 | 1,377 | 31.6 |
| A10G, llama.cpp v1.2.0 | 1,159 ± 52 | 1,309 ± 2 | 30.3 |
| L4, exact | 577 | 502 | 14.2 |
| L4, fast | 941 | 935 | 16.6 |
| L4, llama.cpp v1.2.0 | 802 ± 7 | 877 ± 10 | 16.0 |
| L40S, exact | 2,070 | 1,760 | 39.2 |
| L40S, fast | 3,718 | 3,499 | 44.5 |
| L40S, llama.cpp v1.2.0 | 3,493 ± 19 | 3,409 ± 23 | 44.1 |

Fast mode's and llama.cpp's are from December 25: in turns on one machine at a context of 8,704 tokens, five rounds on the A10G
and the L40S and three on the L4, writing in two on those.  Prompts of 8,000 tokens are in [the table
above](#a-chunks-attention-after-a-long-prompt-on-sm86-fast-mode).  The three cards take the 128 x 128 tiles for this model's
Q4_K products (`kh_tiles`), with the SwiGLU in the gate and up matrices' launch.

TIE's are from the second run on.  Most of the time goes to the Q4_K products: 89 to 94%
of a written token in exact mode, 86 to 88% of an exact prompt of 512.  Attention is 15 to
18% of an exact prompt of 2,048.  The L4 is held back by its 72 W.

Exact mode's kernels for this model:

- The Q4_K products are `k_x_gr_q4k` ([Exact GEMVs that read a row in one
  piece](#exact-gemvs-that-read-a-row-in-one-piece)) and `k_x_gs_q4k` ([Exact prompt
  matrices through shared memory](#exact-prompt-matrices-through-shared-memory)).
- `k_x_attn_q128`: a warp is one token with four query heads.  The queries stay in
  registers and each K and V row comes straight from the cache, eight at a time with the
  next eight on their way, so a loaded value serves four multiply-adds.
  `k_x_attn_g128` reads a value of K and one of the query from shared memory for each.
- `k_x_norm_q13`: sixteen warps hold the whole row in registers from one round of loads.
  `k_x_norm_q`'s warps each read the whole row for its sum of squares.

The container that downloads the model ran on the three cards as well, on December 25 ([what was checked](../gpu/README.md#images-that-download-their-model)).

Not run on a card: more than 5,000 tokens.

Checked without a GPU:

- `make test-gpu-muse-kernels`: the exact kernels against the reference, byte for
  byte, the fast ones against binary64, with every hazard collected.
- `make test-exact-gpu-prompts-muse`: exact mode's logits of whole prompts and of
  generated tokens on the SASS emulator, on small files with a window of 6; one
  prompt goes on past the ring's end.
- `make test-gpu-muse-fast`: fast mode's logits near the CPU engine's.
- `make test-gpu-muse-server`: the engine behind the Go server gives the CPU
  engine's prompt ids, and files with the real model's shapes have a kernel for
  every operation, in both modes.

## The dense families after Qwen3 (roadmap item 9)

Programs on the dense rows (family id 1, `PE_FAM` 1: every dense row and
hook applies), each its own file in `gpu/bm/runtime/ops/families/`, as the
CPU engines' `gg_*` / `arch_*` handling of each architecture
(`shared/gguf.asm`, `shared/arch.asm`) describes it:

| program | files | what differs from qwen3.asm |
|---|---|---|
| `qwen2.asm` | Qwen2 / Qwen2.5 | no q/k norm; q, k, v biases (`bq bk bv`, `ATF_BIAS`) added before RoPE |
| `llama.asm` | Llama 3.x, Mistral v0.3 | no q/k norm; RoPE on adjacent pairs; `rope_freqs.weight` divides the inverse frequencies (Llama 3.1+) |
| `granite.asm` | Granite (dense) | llama's, on the residual stream y = x / residual_scale: the embedding times embedding_scale / residual_scale, eps / residual_scale^2 (`fdiv64`, rounded once), the file's attention.scale, the logits times 1 / logit_scale (`scale` op) |
| `phi3.asm` | Phi-4-mini | fused attn_qkv and ffn_up (gate &#124; up); RoPE on the first rope.dimension_count (96) dims; the short LongRoPE factors divide the frequencies, the long ones those of a text of more than original_context_length tokens (`longrope.inc`: a second table; a text that grows past it is read again); cos / sin times rope.scaling.attn_factor; without long factors the context is capped at original_context_length; attn_qkv is Q5_K; every matrix of a Q8_0 file in Q8_0, the embedding too, under test |
| `qwen3e.asm` | Qwen3-Embedding | qwen3's forward; the head is the last row's final norm, the embedding before its L2 norm (`requires`: a qwen3 file with pooling_type 3). Vectors of 16,380 values at most, what a result of the worker protocol holds: the containers and the no-OS images refuse a wider model before they touch the GPU |

Qwen3-Reranker (ggml-org's Q8_0 GGUF: a qwen3 file, pooling_type 4) runs
`qwen3.asm`; its score is the host's, from the prompt's yes / no logits.

The dense kernels read 128 floats at the q / k norm addresses even when the
flags say there is no q / k norm (upstream's dense engine reserves a head of
them), so these programs pass a vector of the layer there.

Format additions (old programs keep their bytes; `opdump.py` reads them):

- the header's dword at 148: the offset of an extension table (0: none),
  `dd n, rx, tx[, req[, tt[, cache, check, shapes]]]`: per RoPE table its `rot` (cos 1 and sin 0 past rot / 2),
  `freqs` (a tensor whose values divide the inverse frequencies, in double,
  as `arch_rope_freqs`) and `factor` (cos and sin times it); per tensor a
  row order at upload (`perm pad to=E`: rows of zeros up to a multiple of E;
  `perm pairs hd=E`: a head's adjacent pairs as
  halves; `perm partial hd=E rot=E rows=E`: the first rot dims' halves where
  the halves of the head turn, the rest where cos is 1; `perm floats`: a BF16 matrix's
  values as f32); with n = 3 the
  `requires E` expression: the program serves its arch only where E is not
  0, and is picked before a program of the same arch listed after it.
  Every program TIE has is written with n = 7: the offset of the masks of the types after `test` (0: none),
  the `context` line's `cache` expression, the `check` expression and the offset of two expressions a
  tensor, k and m; `req`, `cache` and `check` are -1 where the program has none.  With `visits`
  n = 9: then its two expressions.
- the expression function `fdiv64(a, b, c)`: a / (b c) in double, rounded
  once; the op `scale` (op 17): each value times `c`; the attention keys
  `bq bk bv` (bias VAs) and `rot`.

Fast mode turns llama's pairs (and phi3's halves of the first 96 dims) into
the dense kernels' halves of the head by reordering the q and k rows of each
head at upload, as upstream's dense engine does for llama; q k is the same
dot product. Exact mode keeps the file's rows: its
RoPE kernels (`exact_rope.inc`) are the CPU's steps on them (`k_x_rope_b`:
the biases, then halves; `k_x_rope_p`: pairs, `fl(fl(a c) - fl(b s))`,
`fl(fl(a s) + fl(b c))`; `k_x_rope_r`: halves of the first 96 dims, the
rest as they are), and `k_x_scale` is one multiply.

Heads of 64 values (Llama-3.2-1B, Granite 3.1-2B, 4.1-3B and 4.2-3B,
SmolLM2-1.7B, Qwen2.5-0.5B), with one to eight query heads a KV head, have rows
of their own on sm86 (`heads_rows.inc`, writers in `heads_args.inc`):

- exact mode: the kernels of heads of 128, assembled at 64.  `XROPE_B`,
  `XROPE_P` (`exact_rope.inc`), `XATTN` (`exact_attn.inc`), `XATTNB`,
  `XATTNC` and `XATTNM` (`exact_attnb.inc`) take the width;
  `exact_heads.inc` is the list at 64.  The steps are the same, on 2 values of
  a row a lane instead of 4.
- fast mode (`heads_fast.inc`): `k_h_attn`, a prompt chunk's attention on
  HMMA.16816, 32 queries by 32 keys a tile, a warp a query head, so the heads
  that share a KV head load its rows once; `k_h_attn_1` (`_1b`: with biases),
  one token's RoPE, KV store and attention in one launch.

Another width is another list and, in fast mode, another tile: no file of the
families above has one.  A file with other heads has no row and is refused, as
is one whose heads have a q / k norm at 64.

Rows of 128 k values that are no multiple of 256 (Qwen2.5-0.5B: 896) are
served from a Q8_0 file: the exact GEMMs and GEMVs go by 128 already;
`k_h_embed_q80` and fast mode's `k_h_mv_q80` do too, and `k_h_quant_q8` writes
a chunk's int8 rows for the GEMMs without running over the next row, as
upstream's kernels do there (they write 256 values at a time).  Such a file's
4-bit versions have Q5_0 tensors, which no GPU kernel reads.

Rows (`kernels/sm86/dense_rows.inc`, writers in `dense_args.inc`): in fast
mode upstream's dense engine's Qwen2 bias kernels
(`k_fused_qk_rope_gqa_bias_f16`, `k_qk_norm_rope_kv_batch_bias_f16`) beside
the plain dense rows; in exact mode the rows above.

Q5_K (Phi-4-mini's attn_qkv): the pack's rows are the GGUF blocks
(`pack_layouts`, no copy beyond the file's bytes). Fast mode reads them with
upstream qwen35's GGUF-block Q5_K kernels and their FMT_Q8XS forms
(`q35_k_mv_q5kg`, the `kq5g` IMMA GEMM, `q35_k_gemv_q5k_1w`; their f32 norm
for a chunk), FMT_Q8XS allocated only for a file with Q5_K matrices
(`dense_forms`). Exact mode reads a Q5_K matrix only as the Q8_0 rows made
at load by the float route (`pack_derive_alt`, `k_x_cv_q5k`; `wsel`: decode
too), as the CPU engines' loaders do; its Q5_K rows stay on the device
beside them (0.35 GB for Phi-4-mini).  A phi3 file's Q6_K matrices are read as
Q8_0 rows while generating too: the CPU engines' loader keeps no Q6_K rows of
them (`test_exact_prompts.sh phi3` compares a generated token's logits).

Q8_0 (Qwen3 Q8_0 files: Qwen3-Embedding, Qwen3-Reranker, Qwen3-0.6B Q8_0):
the pack's rows are the dense engine's (`pack_q8_row`: K int8, then K / 32
fp16), read in fast mode by its Q8_0 kernels with its launch choices
(`k_embed_dequant` / `k_embed_batch`; `k_matvec_q8_0`, `_4w` when it adds
and K % 1024 is 0; the 16 x 16 split-K, 64 x 128 and 64 x 64 IMMA GEMMs on
FMT_Q8 by `.p_gemm_q8`'s rule), and in exact mode by the exact Q8_0 kernels
in place (`k_x_mv_q80`, `k_x_mm_q80`, `k_x_embed_q80`). sm86 now serves a
Qwen3 Q8_0 file itself (before, `ops_probe` refused it and the host ran
the dense engine).

`tieops` `TIE_EMBED=PATH` (ids mode, an embedding program): the head's
output written there L2-normalised as the CPU engines' `--embed` does it
(the squares summed in order, the root, its reciprocal, each value times
it); the ids end with `<|endoftext|>`, the token `--embed` appends.

Tokenizers: a file `gg_parse` does not take (Mistral's SentencePiece,
Granite's and Phi's vocabularies) is served with its vocabulary alone
(`tok_vocab_init`): ids in, pieces out; the host tokenizes. That is `tieops`:
the images' engine makes every family's ids itself, with the CPU engine's own
tokenizers and chat templates (`gpu/bm/front.asm`; gpu/README.md, "What the
images serve").

On an A10G (g5.xlarge) and an L4 (g6.xlarge), Fri Dec 18, 2026 (session
gpu1; NVIDIA 610.43.02; llama.cpp's latest release, v1.2.0, built there with
CUDA 12.8). Exact: `TIE_EXACT=1` against the x86 CPU engine's `--exact`
(c7i), the prompt's logits md5 (the standard chat prompt; a 3,000-byte raw
one, in chunks of 512 and of 100) and the ids written (up to the end of
turn, where the CPU engine stops), the same on both GPUs;
`exact_prompts.sh` (1, 7 and 513 ids, 513 in chunks of 100 too) the same for
the five files it ran on (all but granite-4.1). Speed: `tieops lbench 512
128 1` (fast mode) against `llama-bench -p 512 -n 128 -r 1`, the better of
flash attention off and on, prompt / decode tok/s:

| file (Q4_K_M) | exact md5 std / long | A10G TIE | A10G llama.cpp | L4 TIE | L4 llama.cpp |
|---|---|---|---|---|---|
| Llama-3.2-3B-Instruct | `ed05397f` / `61e718f2` | 9,613 / 205.5 | 8,345 / 193.2 | 8,673 / 113.8 | 7,380 / 111.5 |
| Qwen2.5-3B-Instruct | `e0b66906` / `24180c01` | 9,265 / 199.2 | 8,733 / 192.6 | 7,659 / 114.7 | 7,436 / 115.8 |
| Mistral-7B-Instruct-v0.3 | `71710951` / `e5bbd90d` | 4,484 / 109.1 | 4,240 / 102.2 | below | |
| Llama-3.1-8B-Instruct | `34eba4b6` / `adb1964b` | 4,471 / 102.5 | 4,217 / 95.7 | below | |
| Qwen2.5-7B-Instruct | `da025a75` / `a778ae6a` | 4,813 / 103.4 | 4,607 / 100.1 | below | |
| granite-4.1-8b | `f0c4a119` / `318ad6ca` | 3,919 / 90.5 | 3,682 / 83.4 | 2,638 / 48.2 | 2,849 / 45.8 |

The L4 figures of the two 3B files and granite in this table are from before
the L4's present prompt kernels (`kq128.inc`); Qwen2.5-3B's and granite's now are [above](#l4-chunks), and so are those of the files in the next table.

<a id="l4-prompts"></a>
The 7B and 8B files on an L4 (g6.xlarge, Wed Dec 23, 2026, session 3 of
tie-l4prompts; NVIDIA 595.112.07 for both programs; llama.cpp v1.2.0,
7b923e60, built with CUDA 13.5, flash attention on, its faster setting there),
fast mode, prompts of 512 and of 2,048 tokens, tok/s:

| file (Q4_K_M) | TIE pp512 | llama.cpp pp512 | | TIE pp2048 | llama.cpp pp2048 | |
|---|---|---|---|---|---|---|
| Mistral-7B-Instruct-v0.3 | 3,122 | 3,144 | 0.99x | 2,864 | 3,000 | 0.95x |
| Llama-3.1-8B-Instruct | 2,986 | 3,016 | 0.99x | 2,844 | 2,970 | 0.96x |
| Qwen2.5-7B-Instruct | 3,300 | 3,328 | 0.99x | 3,101 | 3,259 | 0.95x |

The card holds its 72 W cap by lowering the clock, and reads more slowly as it
warms.  So the programs take turns in an order that gives both the same share
of the warming: four runs each of 512 tokens, two of 2,048, a run the mean of
the last two thirds of 30 or 12 prompts.

Decode after 512 tokens (`tieops lbench 512 128 3`, `llama-bench -p 512 -n 128
-r 3`, the same day, driver and builds of llama.cpp): 57.3 against 54.9, 53.4
against 51.1 and 54.0 against 54.0 tok/s.

What holds the 512-token prompt back is energy, not cycles.  Mistral-7B's take
TIE 202 million cycles and 11.9 J, llama.cpp 205 million and 11.6 J.  Fetching
from memory is about 3 J of a prompt, writing to shared memory about 1.5 J.
Marking the fetches not to fill the L1 cache, or to leave it first, costs 5%
and 2%.

On the L4 and L40S, a chunk of more than 32 tokens runs attention kernels that
fetch the next keys and values while they compute (`attn_kv.inc`).  On an L4 they
gave the logits of the kernels the A10G runs, bit for bit: Qwen3-8B Q4_K_M after
700 tokens, and a small made-up file with the attention of Qwen3-30B-A3B.  That
model itself has not been timed with them, and neither has the L40S.

Phi-4-mini-instruct Q4_K_M (session gpu2; llama.cpp's numbers from session
gpu3, the same release): exact, the standard chat prompt's logits `89ad9012`
and the ids written, the CPU's (the CPU engine run on each box), on both
GPUs; fast mode writes the same first ten ids. Prompt / decode tok/s: A10G
8,538 / 168.6 against llama.cpp's 7,579 / 163.2; L4 6,675 / 92.8 against 6,131 / 92.5.
Qwen3 Q8_0 files (session gpu2; llama.cpp's numbers from session gpu4, the
same release built with GGML_NATIVE=OFF): exact on both GPUs, the CPU
engine's bytes (run on each box): Qwen3-Reranker-0.6B (ggml-org), the
standard prompt in raw form, logits `4bd71501` and the 16 ids written;
Qwen3-Embedding-0.6B, "Paris is the capital of France." (8 ids with
`<|endoftext|>`), `TIE_EMBED` `d790460d`, the CPU's `--exact --embed`. Fast
mode: the reranker writes the exact ids; the embedding's cosine to the
exact one 0.99955. Prompt / decode tok/s, fast (the embedding: prompt only,
llama-bench `-embd 1`):

| file | A10G TIE | A10G llama.cpp | L4 TIE | L4 llama.cpp |
|---|---|---|---|---|
| Qwen3-Reranker-0.6B Q8_0 | 34,457 / 518 | 23,654 / 427 | 37,531 / 320 | 28,243 / 302 |
| Qwen3-Embedding-0.6B Q8_0 | 35,283 | 22,745 | 39,903 | 28,375 |

Files with heads of 64 on an A10G (g5.xlarge, NVIDIA 610.43.02, Wed Dec 23,
2026), `tieops lbench 512 128 5` against `llama-bench -p 512 -n 128 -r 5`
with flash attention, its faster setting (llama.cpp b580dc116, the project's
`full-cuda` container image).  Prompt / decode tok/s:

| file | TIE, fast | llama.cpp | TIE, exact |
|---|---|---|---|
| Llama-3.2-1B-Instruct Q4_K_M | 25,540 / 478.1 | 21,678 / 456.0 | 11,009 / 327.8 |
| Qwen2.5-0.5B-Instruct Q8_0 | 46,105 / 573.1 | 34,807 / 515.4 | 17,412 / 369.0 |
| granite-3.1-2b-instruct Q4_K_M | 10,462 / 229.9 | 9,254 / 215.1 | 4,458 / 152.9 |
| granite-4.1-3b Q4_K_M | 8,884 / 183.8 | 7,898 / 166.4 | 3,476 / 120.2 |
| SmolLM2-1.7B-Instruct Q4_K_M | 15,686 / 344.7 | 13,241 / 339.7 | 3,229 / 232.9 |

Exact mode there: the CPU engine's bytes (`asm-llm --exact` on the same
machine) in every logit of the prompt and of each generated token, for made-up
prompts of 1 to 1,700 ids, and the reference answers ([EXACT.md](EXACT.md)).
Fast mode's prompt logits against exact mode's: correlation 0.9986 or more.

## Next (roadmap item 8)

Exact mode's speed, by what `TIE_PROF` shows on the A10G (Qwen3-4B): the
prompt GEMMs (93 + 23 of 169 ms: a CTA tile of 64 x 32 with no shared
memory; tiles through shared memory with `cp.async` and the float epilogue
overlapped with the next tile's IMMAs), prompt attention (38 ms: K and V
tiles across a CTA's tokens, not only its query heads), the decode GEMVs
(7.2 of 9.4 ms; fast's take 5.4: a lane reads 16 bytes of a row at a
time, and loading two steps ahead did not help; longer runs of a row per
lane), decode attention (0.9 ms: eight
CTAs for the whole GPU; q/k norm, RoPE and attention in one launch as
fast's), and the fused norms (0.82 ms: one CTA a row).

Exact mode's rows come first ("Exact mode" above: the dense family's, then
Qwen3.5's), so each GPU is measured once, for speed against llama.cpp and
for the CPU's bytes in the same session. Then:

- Qwen2.5, Llama 3.x, Mistral, Granite dense, Phi, Qwen3-Embedding and the
  reranker: done ("The dense families after Qwen3" above). Left there:
  sliding-window attention, F16 / BF16 projections, Q5_K rows
  in exact mode without the Q5_K copy beside them.
- Mixtures of experts: fast and exact mode are in (above); left:
  Qwen3-30B-A3B's fast decode on the L4 (2% under llama.cpp with flash
  attention), exact mode on GPUs other than the A10G, the L4 and the L40S, the exact
  GEMVs' speed (`k_x_mv_q80`, 44% of the 35B's token on the L4).
- Exact attention for the dense files with 8 query heads to a KV head
  (Qwen2.5-3B, Qwen3-32B) on the mixtures' faster kernels: after a run on a GPU.
- dense family rows with `PE_FAM` 0 once a second dense family shares them.
