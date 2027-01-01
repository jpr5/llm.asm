// rformat.inc -- the module that writes answers in JSON (docs/STRUCTURED.md), in an image: response_format's json_schema, read and checked as
// server/structured.go does it. api.s includes it once for each AF_PART. Without the module (STRUCTURED=0) rformatnone.inc is in its place.
.if STRUCTURED == 0
        .include "rformatnone.inc"
.elseif AF_PART == 1                                // (api_chat) response_format's "json_schema"
.Lrf_js:                                        // {"name": "...", "schema": {...}, "strict": b}
        bl      js_null
        cbnz    x0, .Lrf_next
        STG     xzr, c_rf_schema
        STG     xzr, c_rf_js_ok
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'{'
        b.eq    4f
        bl      js_skip
        cbnz    x0, .Lbad_json
        b       .Lrf_next
4:      mov     x9, #1
        STG     x9, c_rf_js_ok
        add     x26, x26, #1
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Ljs_key
        add     x26, x26, #1
        b       .Lrf_next
.Ljs_key:
        WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        bl      js_null
        cbnz    x0, .Ljs_null
        KEY     "name", .Ljs_name
        KEY     "strict", .Ljs_strict
        KEY     "schema", .Ljs_schema
.Ljs_skip:
        bl      js_skip
        cbnz    x0, .Lbad_json
.Ljs_next:
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Ljs_key
        cmp     w9, #'}'
        b.ne    .Lbad_json
        b       .Lrf_next
.Ljs_null:                                      // "schema": null is no schema
        KEY     "schema", 5f
        b       .Ljs_next
5:      STG     xzr, c_rf_schema
        b       .Ljs_next
.Ljs_name:
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.eq    .Ljs_skip
6:      STG     xzr, c_rf_js_ok
        b       .Ljs_skip
.Ljs_strict:
        bl      js_bool
        cbz     x1, 6b
        b       .Ljs_next
.Ljs_schema:                                    // kept as it is: escapes stay escaped
        mov     x20, x26
        bl      js_raw
        cbnz    x0, .Lbad_json
        STG     x20, c_rf_schema
        sub     x9, x26, x20
        STG     x9, c_rf_schema_len
        b       .Ljs_next
.elseif AF_PART == 2                            // (api_chat) the refusals, and what the answer has to be
7:      bl      rf_check                        // x0 = 0 or a FAIL below, x1 grammar kind
        cbz     x0, 76f
        cmp     x0, #2
        b.eq    72f
        cmp     x0, #3
        b.eq    73f
        cmp     x0, #4
        b.eq    74f
        cmp     x0, #5
        b.eq    75f
        FAIL    "invalid_value", "response_format", "response_format must be an object with a type"
72:     FAIL    "invalid_value", "response_format.type", "response_format.type must be text, json_object or json_schema"
73:     FAIL    "invalid_value", "response_format.json_schema", "response_format.json_schema must be an object with a schema"
74:     FAIL    "invalid_value", "response_format.json_schema.schema", "response_format.json_schema.schema is required"
75:     FAIL    "invalid_schema", "response_format", "response_format: schema too large (at most 131072 bytes)"
77:     FAIL    "unsupported_parameter", "response_format", "response_format cannot be combined with thinking (think / enable_thinking)"
76:     ADRL    x22, g_gen
        str     w1, [x22, #GR_GKIND]
        cbz     w1, 78f
        LDG     x9, c_tools
        cbz     x9, 79f
        FAIL    "unsupported_parameter", "response_format", "response_format cannot be combined with tools"
79:     LDG     x9, c_think                     // (asked for: without the switch it is off here)
        cmp     x9, #1
        b.eq    77b
        ldr     x9, [x28, #EI_THINK]
        tbz     x9, #1, 78f
        STG     xzr, c_think
78:     LDG     x9, c_rf_schema_len
        str     w9, [x22, #GR_SCHEMA_LEN]
        LDG     x9, c_rf_schema
        str     x9, [x22, #GR_SCHEMA]
.elseif AF_PART == 3
// rf_check() -> x0 = 0, or which response_format refusal (1 .. 5, api_chat);
// x1 = GR_GKIND. A schema is compacted in place (as json.Compact).
rf_check:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        mov     x1, #0
        mov     x0, #0
        LDG     x9, c_rf_on
        cbz     x9, 9f
        mov     x0, #1
        LDG     x9, c_rf_bad
        cbnz    x9, 9f
        mov     x0, #2
        LDG     x20, c_rf_type
        cbz     x20, 9f
        LDG     x21, c_rf_type_len
        KEY     "text", 7f
        KEY     "json_object", 6f
        KEY     "json_schema", 1f
        mov     x0, #2
        b       9f
7:      mov     x0, #0
        mov     x1, #0
        b       9f
6:      mov     x0, #0
        mov     x1, #1
        b       9f
1:      mov     x0, #3
        LDG     x9, c_rf_js_ok
        cbz     x9, 9f
        mov     x0, #4
        LDG     x10, c_rf_schema
        cbz     x10, 9f
        LDG     x11, c_rf_schema_len
        add     x11, x11, x10                   // end
        mov     x12, x10                        // write
        mov     w13, #0                         // in a string
2:      cmp     x10, x11
        b.hs    5f
        ldrb    w9, [x10], #1
        cbnz    w13, 3f
        cmp     w9, #' '
        b.ls    2b                              // blanks between tokens
        cmp     w9, #'"'
        cset    w13, eq
        strb    w9, [x12], #1
        b       2b
3:      strb    w9, [x12], #1
        cmp     w9, #'"'
        b.eq    4f
        cmp     w9, #'\\'
        b.ne    2b
        cmp     x10, x11
        b.hs    5f
        ldrb    w9, [x10], #1
        strb    w9, [x12], #1
        b       2b
4:      mov     w13, #0
        b       2b
5:      LDG     x10, c_rf_schema
        sub     x12, x12, x10
        STG     x12, c_rf_schema_len
        mov     x0, #5
        cmp     x12, #131072
        b.hi    9f
        mov     x0, #0
        mov     x1, #2
9:      ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
.endif
