; scoresnone.inc -- in place of scores.inc in an engine without scores (SCORING=0): a SCORE and a POINT are refused.  aarch64/scoresnone.inc
; is the same.
%if SC_PART == 1
%define SC_UNKNOWN "unknown frame type; this engine was built without scores (make SCORING=1)"
rs_check:                               ; -> eax: the WE_* code that refuses it
rp_check:
run_score:
run_point:
rs_snap_map:
    mov     eax, WE_TYPE
    ret
%elif SC_PART == 3
ws_dbegin:                              ; (no slot ever has one)
wd_step:
    ret
%endif
