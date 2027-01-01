// keepnone.inc -- in place of keep_calls.inc and keep.inc in an engine without the module that keeps the start of a prompt (KEPT=0;
// docs/build-your-own.md): READY doesn't offer it, a request with an owner is refused as one with an unknown flag, each prompt is read whole, and
// --keep-mem and its like end the engine with a line. shared/keepnone.inc is the same.
        .equ    WF_KEPT, 0
.macro  KEPT_ASKED
        mov     x0, x22
        bl      kept_none
.endm
.macro  KEPT_FROM
        mov     x19, #0
.endm
.macro  KEPT_READY
        bl      kept_state
.endm
.macro  KEPT_FEATURES
        mov     w10, w12
.endm
.macro  KEPT_BEGIN
        mov     x0, x26                         // which rotary factors it is read with
        bl      lr_start
.endm
.macro  KEPT_SLOT_BEGIN
        mov     x0, x21
        bl      lr_start
        mov     x0, #0
.endm
.macro  KEPT_SLOT_SAID
        mov     w0, #WT_DONE
        mov     x1, #40
.endm
.macro  KEPT_SLOT_END
        bl      tfb_kv_release
.endm
.macro  KEPT_BSS
kc_bytes:         .skip 8                       // one copy of a running state, 0: the model has none (guess_rows.inc)
.endm
.macro  KEPT_SETTINGS
.endm
.macro  KEPT_COPIES
.endm
.macro  KEPT_IF_RUNS to
.endm
.macro  KEPT_COPY read
.endm
.macro  KEPT_SLICE
.endm
.macro  KEPT_TRIM
.endm
.macro  KEPT_OWNER
.endm
.macro  KEPT_IF_OWNER to
.endm
.macro  KEPT_RAN
.endm
.macro  KEPT_END
.endm
.macro  KEPT_SAID
.endm
.macro  KEPT_OTHER
.endm
.macro  KEPT_WROTE
.endm
.macro  KEPT_SLOT_ENDS
.endm
.macro  KEPT_SLOT_OTHER
.endm
.macro  KEPT_SLOT_IN
.endm
.macro  KEPT_SLOT_SLICE
.endm
.macro  KEPT_FLAGS
.endm
.macro  KEPT_BSS_READY
.endm
