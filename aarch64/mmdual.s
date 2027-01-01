// ============================================================================
// mmdual.s -- one engine with every mode: matmul.s assembled with A64_EXACT=0
// and its globals renamed mf_*. Its kernels compute the exact arithmetic (A5 /
// Q4-A5, docs/VERIFICATION.md "What exact means"), so every mode runs on them
// (run-time kernel selection, interleaved copies, NUMA copy):
//
//   --exact        (the default) no q4kb: the bytes of the x86 recordings
//   --fast         q4kb for Q4_K prompt chunks (activations per 256 values)
//   --fast-prompt  the same as --fast (q4kb only ever reads prompts)
//
// Every symbol the rest of the engine takes from matmul.o goes through a stub
// here. The stubs clobber x16 only (AAPCS64 lets a call clobber x16 / x17).
//
// The data the engine reads from matmul.o directly lives here: with A64_DUAL
// matmul.s leaves it undefined.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .equ    Q8K_R2PF512, 2                  // q8sel.inc kernel ids
        .equ    Q8K_IL16SDOT, 3
        .equ    Q4K_R1, 0

        .global q8b_n
        .global q8b_out
        .global q8_prefer_mmla
        .global q4kb_off
        .global q8_exact
        .global mm_mode_set
        .global mm_prompt
        .global mm_mode

        .bss
        .balign 64
q8b_n:          .skip   8
q8b_out:        .skip   TFB_PF_MAX * 8          // = Q8B_MAX of both builds
q8_prefer_mmla: .skip   8
q4kb_off:       .skip   8
q8_exact:       .skip   8                       // 1: exact output asked for (main.s; q8sel.inc)
mm_mode:        .skip   8                       // 0 --exact, 1 --fast, 2 --fast-prompt
        .text

        .macro  STUB name
        .global \name
        .type   \name, %function
\name:
        b       mf_\name
        .size   \name, . - \name
        .endm

        STUB    matmul_q8_0_range
        STUB    quantize_x_q8_0
        STUB    q8b_quant
        STUB    dequant_row_q8_0
        STUB    dequant_row_q4_0
        STUB    dot_f32_avx2
        STUB    saxpy_f32_avx2
        STUB    dot_f32h_avx2
        STUB    saxpy_f32h_avx2
        STUB    q8_emb_row
        STUB    q6_emb_row
        STUB    q8_quant_to
        STUB    q8_xfn
        STUB    nvf4_rows
        STUB    q4kb_hold
        STUB    q4kb_used
        STUB    q8b_pf_supported
        STUB    q8b_pf_q4
        STUB    q8b_pf_batched
        STUB    q8_kernel_name
        STUB    q4_kernel_name
        STUB    q8_kernel_lookup
        STUB    q8_kernel_name_of
        STUB    q4_kernel_lookup
        STUB    q4_kernel_name_of
        STUB    q8_sel_why
        STUB    q8_sel_hold
        STUB    q8b_supported
        STUB    q8_layout
        STUB    q8_layout_id
        STUB    q8_tab_add
        STUB    q8_load_policy
        STUB    q8_numa_init
        STUB    matmul_set_fp16
        STUB    matmul_set_wq4

// int64 q8_rt_init(x0 hwcap2, x1 threads, x2 forced Q8 kernel or -1, x3 MIDR
// override or 0, x4 forced Q4 kernel or -1, x5 flags): the same in every mode.
        .global q8_rt_init
        .type   q8_rt_init, %function
q8_rt_init:
        b       mf_q8_rt_init
        .size   q8_rt_init, . - q8_rt_init

// int64 mm_mode_set(x0 mode: -1 default (exact), 0 --exact, 1 --fast,
// 2 --fast-prompt) -> x0 the mode in effect (0, 1 or 2), or -1 for an unknown
// mode. Before q8_rt_init and model_init. (--fast-native: main.s.)
        .type   mm_mode_set, %function
mm_mode_set:
        cmn     x0, #1
        csel    x0, xzr, x0, eq
        cmp     x0, #2
        b.hi    9f
        adrp    x9, mm_mode
        str     x0, [x9, :lo12:mm_mode]
        mov     x10, #1
        cbnz    x0, 1f
        adrp    x9, q4kb_off                    // --exact: no q4kb (per-256 activations)
        str     x10, [x9, :lo12:q4kb_off]
1:      ret
9:      mov     x0, #-1
        ret
        .size   mm_mode_set, . - mm_mode_set

// uint64 mm_prompt(x0 on) -> x0 = 0: x86 changes kernels between a prompt and the
// answer here (q8_prompt); this engine has nothing to change.
        .type   mm_prompt, %function
mm_prompt:
        mov     x0, #0
        ret
        .size   mm_prompt, . - mm_prompt
// --fast-native's matmul state (q6k.inc): defined in transformer.s (g_q6pf
// is tfb_nolm there); common symbols for links without it
        .comm   g_q6w, 8, 8
        .comm   g_q6nq8, 8, 8
        .comm   g_q6pf, 8, 8
        .comm   g_q4mw, 8, 8
        .comm   g_q6split, 8, 8
