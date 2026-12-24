; ============================================================================
; kernels/sm86/tie_rows.inc - TIE's row kinds on top of ops_pack.asm's ROW
; (fast mode): exact mode's rows (docs/GPU-OPS.md "Exact mode") and fast
; rows whose kernels keep the exact contract too.
; ============================================================================
; XROW: an exact row under test (PM_XTEST: taken only when a harness asks,
; TIE_EXACT=t); BROW: a fast row whose kernel keeps the contract too
; SM120 (Blackwell): no exact row has run on such a card, so an SM120 build
; takes them under TIE_EXACT=t alone and TIE_EXACT=1 stops at the first op;
; -DSM120_EXACT builds them in as on SM86
%ifdef SASS_SM120
%ifndef SM120_EXACT
%define PM_CERT PM_XTEST
%define PM_BOTH PM_FAST | PM_XTEST
%endif
%endif
%ifndef PM_CERT
%define PM_CERT PM_EXACT | PM_XTEST
%define PM_BOTH PM_FAST | PM_EXACT | PM_XTEST
%endif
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
%define LQ8 LAY_Q8ROWS
; ROWF, XROWF, EROWF, BROWF: ROW, XROW, EROW, BROW of a kernel that does more than the op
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
%macro XROWF 20
    FROW_ %{1:19}, (PM_XTEST | %20)
%endmacro
%macro EROWF 20
    FROW_ %{1:19}, (PM_CERT | %20)
%endmacro
%macro BROWF 20
    FROW_ %{1:19}, (PM_BOTH | %20)
%endmacro
