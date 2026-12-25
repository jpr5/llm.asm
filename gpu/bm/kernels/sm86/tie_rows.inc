; ============================================================================
; kernels/sm86/tie_rows.inc - TIE's row kinds on top of ops_pack.asm's ROW
; (fast mode): exact mode's rows (docs/GPU-OPS.md "Exact mode") and fast
; rows whose kernels keep the exact contract too.
; ============================================================================
; XROW: an exact row under test (PM_XTEST: taken only when a harness asks,
; TIE_EXACT=t); BROW: a fast row whose kernel keeps the contract too
; SM120 (Blackwell): the same rows; the files they have run with there are
; Qwen3's and Qwen3.5's, and p_x_k256 (exact_args.inc) refuses the others
%define PM_CERT PM_EXACT | PM_XTEST
%define PM_BOTH PM_FAST | PM_EXACT | PM_XTEST
%macro XROW 19
%ifndef SM86ONLY_%[%11]
    dd %1, %2, %6, %7, PM_XTEST, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endif
%endmacro
; EROW: an exact row (PM_EXACT: TIE_EXACT=1 takes it; the harness's t too),
; certified on the pack's GPUs: the dense family's rows gave the CPU's
; exact bytes on Qwen3-4B / 8B / 14B Q4_K_M on an A10G and an L4
%macro EROW 19
%ifndef SM86ONLY_%[%11]
    dd %1, %2, %6, %7, PM_CERT, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endif
%endmacro
%macro BROW 19
%ifndef SM86ONLY_%[%11]
    dd %1, %2, %6, %7, PM_BOTH, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endif
%endmacro
; TROW: a fast row that no card has run yet (PM_FTEST: taken with TIE_FAST=t alone, so a
; model that needs one does not start otherwise). When a card has run it: ROW
%macro TROW 19
    FROW_ %{1:19}, PM_FTEST
%endmacro
%define LQ8 LAY_Q8ROWS
; ROWF, TROWF, XROWF, EROWF, BROWF: ROW, TROW, XROW, EROW, BROW of a kernel that does more than the op
; asks of every row (argument 20: the PM_* feature bits, ops.inc)
%macro FROW_ 20
%ifndef SM86ONLY_%[%11]
    dd %1, %2, %6, %7, %20, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endif
%endmacro
%macro ROWF 20
    FROW_ %{1:19}, (PM_FAST | %20)
%endmacro
%macro TROWF 20
    FROW_ %{1:19}, (PM_FTEST | %20)
%endmacro
%macro XROWF 20
    FROW_ %{1:19}, (PM_XTEST | %20)
%endmacro
%macro EROWF 20
    FROW_ %{1:19}, (PM_CERT | %20)
%endmacro
; GROW, GROWF; GXROW, GXROWF: a TROW, a TROWF; an XROW, an XROWF that the GPUs take which
; have run it with this Gemma model (PM_GMF, PM_GMX: prog.asm gm_mode)
%macro GROW 19
    FROW_ %{1:19}, (PM_FTEST | PM_GMF)
%endmacro
%macro GROWF 20
    FROW_ %{1:19}, (PM_FTEST | PM_GMF | %20)
%endmacro
%macro GXROW 19
    FROW_ %{1:19}, (PM_XTEST | PM_GMX)
%endmacro
%macro GXROWF 20
    FROW_ %{1:19}, (PM_XTEST | PM_GMX | %20)
%endmacro
; MROW, MROWF: a TROW and an XROW in one, for a kernel that serves both modes
%macro MROW 19
    FROW_ %{1:19}, (PM_FTEST | PM_XTEST)
%endmacro
%macro MROWF 20
    FROW_ %{1:19}, (PM_FTEST | PM_XTEST | %20)
%endmacro
%macro BROWF 20
    FROW_ %{1:19}, (PM_BOTH | %20)
%endmacro

; the modes that take a kernel no card has run where an argument writer chooses it, as XROW's
; rows do (one that some GPUs have run: x_new, x_newe, exact_moe_args.inc)
%define PM_NEW      PM_XTEST
; X_TILES -> ZF clear: an expert's prompt goes in tiles of 128 rows (exact_gemmw.inc): under test; on
; Blackwell also on the cards that have run them (x_tiled, exact_moe_args.inc). Keeps the registers
%macro X_TILES 0
%ifdef SASS_SM120
    call x_tiled
%else
    test dword [rel ops_mode],PM_NEW
%endif
%endmacro

; a prompt GEMM's tiles of so many values or fewer are never split between CTAs (kq_ctas)
%define KQ_FEW      512

; the GEMVs on rows of 64 k values (exact_gemvr.inc) and their registers
%define XGV_Q80     k_x_gr_q80
%define XGV_MX      k_x_gr_mx
%define XGV_REGS    88
%define XGV_MANY    120             ; SMs from which on k_x_gr_mxs (three pieces on the way, 104) is faster
