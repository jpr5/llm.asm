; ============================================================================
; gpu/bm/request_mac.inc -- reader_rules.inc's numbers, ahead of the code: RQ_LEFT is what a request leaves behind.  Where a
; program has its record, it gives its own fields' macro another meaning and includes the list once more.
; ============================================================================
%macro RQ_NOTE 0-1+
%endmacro
%macro RQ_RULE 2
%define %1 %2
%endmacro
%macro RQ_FIELD 2
%endmacro
%macro RQ_FRONT 2
%endmacro
%macro RQ_WORKER 2
%endmacro
%include "reader_rules.inc"
%unmacro RQ_RULE 2                      ; (once is enough)
%macro RQ_RULE 2
%endmacro
%ifdef RQ_TEST
%define RQ_PLANTED 1
%endif
%if RQ_PLANTED
%define RQ_LEFT         0xA5            ; (tokens of 0xA5A5A5A5: no vocabulary has them)
%else
%define RQ_LEFT         0
%endif
