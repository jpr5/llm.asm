// aarch64/keep_cache.inc -- which cache a slot's request gets, for keep.inc.  Included by main.s where it stands between the slots' other functions

// ws_cache(x0 slot, x1 prompt tokens in CTX_BUF_PROMPT; the slot's buffers in g_ctx) -> x0 = the cache for its request, kp_begin's and
// kp_drop's slot: km_start's, whose K and V g_ctx and the slot have then; or the slot's own, where there are no others
        .type ws_cache, %function
ws_cache:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        LDQ     w10, km_n
        cmp     w10, #1
        b.ls    1f
        mov     x0, x1
        bl      km_start
        LDQ     w0, km_cur
        bl      km_in
        mov     x0, x19
        bl      ws_slot_ptr
        ldr     w0, [x0, #SL_DESC]
        bl      tfb_save
        LDQ     w20, km_cur
        b       2f
1:
        mov     x20, x19
2:
        mov     x0, x19
        bl      ws_slot_ptr
        str     w20, [x0, #SL_KM]
        mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ws_cache, . - ws_cache
