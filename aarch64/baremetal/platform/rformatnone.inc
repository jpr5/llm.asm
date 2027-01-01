// rformatnone.inc -- in place of rformat.inc in an image without the module that writes answers in JSON (STRUCTURED=0; docs/STRUCTURED.md): a request
// for more than text is refused.
.if AF_PART == 1
.Lrf_js:
        bl      js_skip
        cbnz    x0, .Lbad_json
        b       .Lrf_next
.elseif AF_PART == 2
7:      bl      rf_check
        cbz     x0, 78f
        FAIL    "unsupported_parameter", "response_format", "response_format must be text: built without structured output (make STRUCTURED=1)"
78:     ADRL    x22, g_gen
        str     wzr, [x22, #GR_GKIND]
.elseif AF_PART == 3
// rf_check() -> x0 = 1: response_format asks for more than text
rf_check:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        LDG     x9, c_rf_on
        cbz     x9, 1f
        LDG     x9, c_rf_bad
        cbnz    x9, 2f
        LDG     x20, c_rf_type
        cbz     x20, 2f
        LDG     x21, c_rf_type_len
        KEY     "text", 1f
2:      mov     x0, #1
        b       3f
1:      mov     x0, #0
3:      ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
.endif
