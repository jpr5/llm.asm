; cr_names.inc -- the numbers of compact_rows.inc for NASM (CR_C4 ..), and its macros, of which gguf_cr.inc and
; matmul_cr.inc make others for its tables
%ifndef CR_NAMES
%define CR_NAMES
%macro CR_NOTE 0-1+
%endmacro
%macro CR_NUM 2
%define %1 %2
%endmacro
%macro CR_TYPE 5
%endmacro
%macro CR_BLOCK 5
%endmacro
%macro CR_TAB16 16
%endmacro
%include "compact_rows.inc"
%unmacro CR_NUM 2
%macro CR_NUM 2                                 ; (once: a second %include would see their values)
%endmacro
%unmacro CR_TYPE 5
%unmacro CR_TAB16 16
; CR_KF weight type, no: on to no unless a prompt chunk's inputs for it are q4kf's: Q4_K rows, compact ones but IQ4_NL's
%macro CR_KF 2
    cmp     %1, 2
    je      %%is
    cmp     %1, CR_FIRST
    jb      %2
    cmp     %1, CR_N4
    je      %2
%%is:
%endmacro
%endif
