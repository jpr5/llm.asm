// scoresnone.inc -- in place of scores.inc in an engine without scores (SCORING=0): a SCORE and a POINT are refused.  shared/scoresnone.inc
// is the same.
        .if     SC_PART == 1
        .macro  SC_UNKNOWN
        .asciz  "unknown frame type; this engine was built without scores (make SCORING=1)"
        .endm
rs_check:                                       // -> x0: the WE_* code that refuses it
rp_check:
run_score:
run_point:
rs_snap_map:
        mov     x0, #WE_TYPE
        ret
ws_dbegin:                                      // (no slot ever has one)
wd_step:
        ret
        .endif
