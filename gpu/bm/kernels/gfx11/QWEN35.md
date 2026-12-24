# Qwen3.5 on the gfx11 pack: where it stands

Parked on December 23, 2026.  **No kernel is written yet.**  The gfx11 pack and
the V710 container serve Qwen3 only.  This is the design, for whoever goes on:
first Qwen3.5-0.8B, then Qwen3.5-4B Q4_K_M, in fast and exact mode.

Rules agreed for it: exact mode gives the CPU engine's bytes on the emulator
with small generated files before anything else.  The container refuses Qwen3.5
until it has run on a card: one build switch in `gpu/bm/amd/family.asm`, off,
and on in the tests.

## What is missing

| piece | what it needs |
|---|---|
| binary64 | the assembler, the llvm-mc check and the emulator know no f64 instruction |
| the Gated DeltaNet mixer | short convolution and its state, the gates (binary64 exp and log), the delta recurrence, the gated norm |
| attention | heads of 256 with a sigmoid gate on the output, RoPE on the first 64 dims, q and gate interleaved |
| weights | Q5_K, and an embedding and a head read as Q8_0 rows |
| the graph program | `families/qwen35.asm` says `weights gguf`; this pack needs `weights pack` |

## Order

1. **binary64.**  `tools/gen_isa.py`: VOP1 `v_cvt_i32_f64` 0x03, `v_cvt_f64_i32`
   0x04, `v_cvt_f32_f64` 0x0f, `v_cvt_f64_f32` 0x10, `v_rndne_f64` 0x19,
   `v_rcp_f64` 0x2f; VOP3 `v_fma_f64` 0x214, `v_div_fixup_f64` 0x228,
   `v_div_fmas_f64` 0x238, `v_add_f64` 0x327, `v_mul_f64` 0x328, `v_min_f64`
   0x329, `v_max_f64` 0x32a, `v_ldexp_f64` 0x32b; VOP3B `v_div_scale_f64` 0x2fd;
   `v_cmp_*_f64` from 0x20.  Regenerate, then `make test-gfx11-isa` judges the
   opcodes: they are from the ISA guide and have not been assembled here.  In
   `emu.py`: f64 sources (inline constants as f64, a literal is the high word),
   fma with one rounding, the division's helpers, an inexact `v_rcp_f64`.
   FLOAT_MODE 0xF0 keeps f64 denormals already.  Division: LLVM's sequence, with
   `s_waitcnt_depctr` after `v_rcp_f64`.
2. **Kernels, with cases against `tests/exact/ref`,** in new files `k_*35.inc`:
   - the dots for `ssm_alpha` and `ssm_beta` over Q8_0 rows (32-lane tree);
   - the convolution, a wave for each 128 channels and token, and its state;
   - the gates: `ref_exp` and `ref_log` of `exact_ref.c`, step by step.  Clamp
     exp's argument to [-100, 100] by compare and select, so that a NaN stays;
   - the delta recurrence: a workgroup of four waves a value head, a lane a
     value column, the 128 state values in VGPRs;
   - the gated norm; RoPE and the cache for heads of 256; the gated attention,
     built as `k_attn` is (a lane a position, 32 accumulators, chunks of 512);
   - the feed-forward's gate and up through the existing products, `k_swiglu`.
3. **Pack.**  Rows and argument writers in `q35_rows.inc` and `q35_args.inc`,
   under a define, so that `gfx10/tools/pack.py` and gfx12's leave them out.
   Q5_K matrices as Q8_0 rows by the float route at upload; Q6_K rows by the
   integer route; `token_embd` and `output` as Q8_0 rows whatever the file has
   (`docs/EXACT.md`).
4. **Whole small files** through `scripts/gpu/exact_prompts.sh --cosim` against
   `build/asm-llm-qwen35`: `tests/exact/models_test.py`'s qwen35 files and
   `gen_fam_gguf.py --only synth-q35-g4.gguf`.
5. **Fast mode,** then the container behind the switch, CI and the docs.

## Not settled

- Q5_K read as Q8_0 rows costs fast mode bandwidth when it writes.  How much,
  only a card can say.
- NVIDIA's `x35_derive` gives a Q4_K embedding or head Q4_K rows, where the CPU
  engine reads Q8_0 rows.  If that is so, exact mode could differ there for such
  a file.  Read in the source, not tested.
