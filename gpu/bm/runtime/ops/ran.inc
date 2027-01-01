; made by scripts/gpu/cards.py --write from server/internal/cards/cards.tsv, which says what has run on which card: change it there.
; The kernels' tables ask the rows (kernels/sm86/exact_moe_args.inc x_ran_here, x_ran_width, exact_args.inc x_dense_ran), and whoever wants them
; defines RAN_ROWS.  A family that isn't here at all for the A10G, the L4 or the L40S starts there without being asked for (the dense ones).  On a
; Blackwell card exact mode starts with nothing that isn't here.  A row with RAN_OPEN holds without confidential mode alone.
;   RAN general.architecture (15 letters at most), its width where only that size has run, else 0, the kind of card, its SMs (0: every
;   card of the kind, in confidential mode too), modes
%ifndef RAN_FAST
%define RAN_FAST    1
%define RAN_EXACT   2
%define RAN_BOTH    3
%define RAN_H64     4                   ; with heads of 64, too (kernels/sm86/heads120_rows.inc)
%define RAN_OPEN    8                   ; not in confidential mode, in which no Blackwell card has run it
%define SMS_OPEN    0x10000             ; the same beside the SMs of the lists below
%define MTP_EXACT   0x20000             ; beside those of RAN_MTP: in exact mode, too
%define GA10X       0                   ; kinds: an A10G has 80 SMs
%define AD10X       1                   ; an L4 58, an L40S 142
%define GB20X       2                   ; an RTX PRO 4500 82, an RTX PRO 6000 188
; a row: 16 bytes of name, width, kind, SMs, modes
%define RAN_WIDTH   16
%define RAN_KIND    20
%define RAN_SMS     24
%define RAN_MODES   28
%define RAN_ROW     32
%macro RAN 5
%ifdef SASS_SM120
%if %3 == GB20X
    RAN_LINE %1, %2, %3, %4, %5
%endif
%elif %3 != GB20X
    RAN_LINE %1, %2, %3, %4, %5
%endif
%endmacro
%macro RAN_LINE 5
%%name:
    db %1
    times 16 - ($ - %%name) db 0
    dd %2, %3, %4, %5
%endmacro
; a mixture of Qwen3.5's kind with F32 ssm_alpha, in either mode
%macro RAN_ALPHA 0
    dd 58, 80, 142, 0
%endmacro
; a dense Qwen3.5 file with six query heads a KV head, in fast mode
%macro RAN_SIX_FAST 0
    dd 58, 80, 142, 0
%endmacro
; ... in exact mode
%macro RAN_SIX_EXACT 0
    dd 142, 0
%endmacro
; Qwen3.5's dense files with a layer for drafts, in fast mode, MTP_EXACT in exact mode, too
%macro RAN_MTP 0
    dd 142, 0
%endmacro
; Qwen3.5's mixtures with a layer for drafts, in fast mode, MTP_EXACT in exact mode, too
%macro RAN_MTP_MOE 0
    dd 80, 142, 0
%endmacro
; Qwen4 past its indexer's reach
%macro RAN_QSA 0
    dd 58, 80, 142, 0
%endmacro
; Granite 4.0-H
%macro RAN_GRANITE_H 0
    dd 0
%endmacro
; Nemotron-H's mixtures with experts in other types than Q4_0
%macro RAN_NANO 0
    dd 0
%endmacro
; steering: 1 Ada, 2 Blackwell, 0 before them; SMs; the width or 0; 0 both modes, 1 exact alone, 2 fast alone; general.architecture
%macro RAN_STEER 1
    %1 1, 58, 0, 0, 'qwen3'
    %1 0, 80, 0, 0, 'qwen3'
    %1 1, 142, 0, 0, 'qwen3'
    %1 1, 58, 0, 0, 'qwen35'
    %1 0, 80, 0, 0, 'qwen35'
    %1 1, 142, 0, 0, 'qwen35'
    %1 1, 58, 0, 0, 'qwen35moe'
    %1 0, 80, 0, 0, 'qwen35moe'
    %1 1, 142, 0, 0, 'qwen35moe'
    %1 1, 58, 0, 0, 'qwen4exp'
    %1 0, 80, 0, 0, 'qwen4exp'
    %1 1, 142, 0, 0, 'qwen4exp'
    %1 1, 58, 0, 0, 'llama'
    %1 0, 80, 0, 0, 'llama'
    %1 1, 142, 0, 0, 'llama'
    %1 1, 58, 0, 0, 'qwen2'
    %1 0, 80, 0, 0, 'qwen2'
    %1 1, 142, 0, 0, 'qwen2'
    %1 1, 58, 0, 0, 'phi3'
    %1 0, 80, 0, 0, 'phi3'
    %1 1, 142, 0, 0, 'phi3'
    %1 1, 58, 0, 0, 'granite'
    %1 0, 80, 0, 0, 'granite'
    %1 1, 142, 0, 0, 'granite'
    %1 1, 58, 2816, 0, 'gemma4'
    %1 0, 80, 2816, 0, 'gemma4'
    %1 1, 142, 2816, 0, 'gemma4'
    %1 1, 58, 3840, 0, 'gemma4'
    %1 0, 80, 3840, 0, 'gemma4'
    %1 1, 142, 3840, 0, 'gemma4'
    %1 1, 142, 5376, 0, 'gemma4'
    %1 1, 58, 0, 0, 'gpt-oss'
    %1 0, 80, 0, 0, 'gpt-oss'
    %1 1, 142, 0, 0, 'gpt-oss'
    %1 1, 58, 0, 0, 'nemotron_h'
    %1 0, 80, 0, 0, 'nemotron_h'
    %1 1, 142, 0, 0, 'nemotron_h'
    %1 1, 58, 0, 0, 'nemotron_h_moe'
    %1 0, 80, 0, 0, 'nemotron_h_moe'
    %1 1, 142, 0, 0, 'nemotron_h_moe'
%endmacro
; a mixture of Qwen3.5's kind with F32 ssm_alpha, in either mode
%macro RAN_ALPHA120 0
    dd 82 | SMS_OPEN, 0
%endmacro
; a dense Qwen3.5 file with six query heads a KV head, in fast mode
%macro RAN_SIX_FAST120 0
    dd 82 | SMS_OPEN, 0
%endmacro
; ... in exact mode
%macro RAN_SIX_EXACT120 0
    dd 0
%endmacro
; Qwen3.5's dense files with a layer for drafts, in fast mode, MTP_EXACT in exact mode, too
%macro RAN_MTP120 0
    dd 82 | MTP_EXACT, 0
%endmacro
; Qwen3.5's mixtures with a layer for drafts, in fast mode, MTP_EXACT in exact mode, too
%macro RAN_MTP_MOE120 0
    dd 82 | MTP_EXACT, 0
%endmacro
; Qwen4 past its indexer's reach
%macro RAN_QSA120 0
    dd 82 | SMS_OPEN, 0
%endmacro
; Granite 4.0-H
%macro RAN_GRANITE_H120 0
    dd 0
%endmacro
; Nemotron-H's mixtures with experts in other types than Q4_0
%macro RAN_NANO120 0
    dd 0
%endmacro
; steering: 1 Ada, 2 Blackwell, 0 before them; SMs; the width or 0; 0 both modes, 1 exact alone, 2 fast alone; general.architecture
%macro RAN_STEER120 1
    %1 2, 82, 0, 0, 'qwen3'
    %1 2, 82, 0, 0, 'qwen35'
    %1 2, 82, 0, 0, 'qwen35moe'
    %1 2, 82, 0, 0, 'qwen4exp'
    %1 2, 82, 0, 2, 'llama'
    %1 2, 82, 0, 2, 'qwen2'
    %1 2, 82, 0, 2, 'phi3'
    %1 2, 82, 2816, 0, 'gemma4'
    %1 2, 82, 3840, 1, 'gemma4'
    %1 2, 82, 0, 0, 'gpt-oss'
    %1 2, 82, 0, 0, 'nemotron_h'
    %1 2, 82, 0, 0, 'nemotron_h_moe'
%endmacro
; several requests at a time, as many as the card takes by itself: the architecture, the width, SMs
%macro RAN_SEVERAL 0
    dd '3', 2560, 58
    dd '3', 2560, 80
    dd '3', 2560, 142
    dd '3', 2560, 82
    dd '3', 4096, 58
    dd '3', 4096, 80
    dd '3', 4096, 142
    dd 'gpt-', 2880, 58
    dd 'gpt-', 2880, 80
    dd 'gpt-', 2880, 142
    dd 'gpt-', 2880, 82
    dd 'gemm', 2816, 58
    dd 'gemm', 2816, 80
    dd 'gemm', 2816, 142
    dd 'gemm', 2816, 82
    dd 'gemm', 3840, 58
    dd 'gemm', 3840, 80
    dd 'gemm', 3840, 142
    dd 'llam', 4096, 80
    dd 0
%endmacro
; the same for the families whose state every token changes: these alone take several
%macro RAN_SEVERAL_STATE 0
    dd '35', 2560, 58
    dd '35', 2560, 80
    dd '35', 2560, 142
    dd '35', 2560, 82
    dd '35', 4096, 58
    dd '35', 4096, 80
    dd '35', 4096, 142
    dd '35', 4096, 82
    dd '35', 5120, 142
    dd '35', 5120, 82
    dd '35mo', 2048, 58
    dd '35mo', 2048, 80
    dd '35mo', 2048, 142
    dd '35mo', 2048, 82
    dd 0
%endmacro
; a dense file's prompt in chunks by the rule of its width and the SMs, in fast mode (dense.inc)
%macro RAN_CHUNKS 0
    dd 58, 80, 142, 0
%endmacro
; a prompt's products of experts have the rows of a later tile come into the L2 cache (moe_args.inc ah_ran); the first row for a card and a file holds:
; general.architecture's first eight letters, or 0 for any; SMs; 1 fast mode, 2 exact mode, 4: it ran in fast mode there and was slower
%macro RAN_AHEAD 0
    dq 'qwen4exp'
    dd 58, 3
    dq 'qwen4exp'
    dd 80, 4
    dq 'qwen4exp'
    dd 142, 3
    dq 0
    dd 58, 3
    dq 0
    dd 80, 4
    dq 0
    dd 142, 3
    dq 0, 0
%endmacro
; a dense file's prompt in chunks by the rule of its width and the SMs, in fast mode (dense.inc)
%macro RAN_CHUNKS120 0
    dd 82, 188, 0
%endmacro
; a prompt's products of experts have the rows of a later tile come into the L2 cache (moe_args.inc ah_ran); the first row for a card and a file holds:
; general.architecture's first eight letters, or 0 for any; SMs; 1 fast mode, 2 exact mode, 4: it ran in fast mode there and was slower
%macro RAN_AHEAD120 0
    dq 'qwen4exp'
    dd 82, 3
    dq 'qwen4exp'
    dd 188, 4
    dq 0
    dd 82, 3
    dq 0
    dd 188, 1
    dq 0, 0
%endmacro
%endif
%ifdef RAN_ROWS                         ; (the rows go where the kernels' data are; the names come first)
section .data
align 8
x_ran:
RAN 'qwen3', 0, GB20X, 0, RAN_BOTH
RAN 'qwen35', 0, GB20X, 0, RAN_BOTH
RAN 'qwen35moe', 0, AD10X, 58, RAN_BOTH
RAN 'qwen35moe', 0, GA10X, 80, RAN_BOTH
RAN 'qwen35moe', 0, AD10X, 142, RAN_BOTH
RAN 'qwen35moe', 0, GB20X, 82, RAN_BOTH | RAN_OPEN
RAN 'qwen3moe', 0, AD10X, 58, RAN_BOTH
RAN 'qwen3moe', 0, GA10X, 80, RAN_BOTH
RAN 'qwen3moe', 0, AD10X, 142, RAN_BOTH
RAN 'qwen4exp', 0, AD10X, 58, RAN_BOTH
RAN 'qwen4exp', 0, GA10X, 80, RAN_BOTH
RAN 'qwen4exp', 0, AD10X, 142, RAN_BOTH
RAN 'qwen4exp', 0, GB20X, 82, RAN_BOTH | RAN_OPEN
RAN 'llama', 0, GB20X, 82, RAN_BOTH | RAN_H64 | RAN_OPEN
RAN 'qwen2', 0, GB20X, 82, RAN_BOTH | RAN_H64 | RAN_OPEN
RAN 'phi3', 0, GB20X, 82, RAN_BOTH | RAN_OPEN
RAN 'granite', 0, GB20X, 82, RAN_BOTH | RAN_H64 | RAN_OPEN
RAN 'gemma4', 2816, AD10X, 58, RAN_BOTH
RAN 'gemma4', 2816, GA10X, 80, RAN_BOTH
RAN 'gemma4', 2816, AD10X, 142, RAN_BOTH
RAN 'gemma4', 2816, GB20X, 82, RAN_BOTH
RAN 'gemma4', 3840, AD10X, 58, RAN_BOTH
RAN 'gemma4', 3840, GA10X, 80, RAN_BOTH
RAN 'gemma4', 3840, AD10X, 142, RAN_BOTH
RAN 'gemma4', 3840, GB20X, 82, RAN_BOTH
RAN 'gemma4', 5376, AD10X, 58, RAN_FAST
RAN 'gemma4', 5376, GA10X, 80, RAN_FAST
RAN 'gemma4', 5376, AD10X, 142, RAN_BOTH
RAN 'gemma4', 5376, GB20X, 82, RAN_BOTH
RAN 'gpt-oss', 0, AD10X, 58, RAN_BOTH
RAN 'gpt-oss', 0, GA10X, 80, RAN_BOTH
RAN 'gpt-oss', 0, AD10X, 142, RAN_BOTH
RAN 'gpt-oss', 0, GB20X, 82, RAN_BOTH
RAN 'nemotron_h', 0, AD10X, 58, RAN_BOTH
RAN 'nemotron_h', 0, GA10X, 80, RAN_BOTH
RAN 'nemotron_h', 0, AD10X, 142, RAN_BOTH
RAN 'nemotron_h', 0, GB20X, 82, RAN_BOTH | RAN_OPEN
RAN 'nemotron_h_moe', 0, AD10X, 58, RAN_BOTH
RAN 'nemotron_h_moe', 0, GA10X, 80, RAN_BOTH
RAN 'nemotron_h_moe', 0, AD10X, 142, RAN_BOTH
RAN 'nemotron_h_moe', 0, GB20X, 82, RAN_BOTH | RAN_OPEN
RAN 'muse-glimmer', 0, AD10X, 58, RAN_BOTH
RAN 'muse-glimmer', 0, GA10X, 80, RAN_BOTH
RAN 'muse-glimmer', 0, AD10X, 142, RAN_BOTH
    dq 0, 0
section .text
%endif
