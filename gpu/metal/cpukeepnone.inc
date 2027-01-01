// cpukeepnone.inc -- cpukeep.s in an engine without the module that keeps the start of a prompt for its owner's next one (KEPT=0;
// docs/build-your-own.md): READY doesn't offer it, a request with an owner is refused, and each prompt is read whole
keep_ready:                                     // (x0 = the end of READY) -> x0 = bytes put there
        mov     w10, #1
        mov     w11, #W_FEAT_NODRAFT
        stp     w10, w11, [x0]
        mov     x0, #8
        ret
keep_owner:                                     // (x1 = a payload's bytes, w2 = its flags) -> x0: the same, or -1
        tst     w2, #(WF_OWNER | WF_KEYED)
        csinv   x0, x1, xzr, eq
        ret
keep_begin:                                     // (x0 = the prompt's tokens) -> x0 = 0 of them are there
        stp     x29, x30, [sp, #-16]!
        bl      lr_start
        ldp     x29, x30, [sp], #16
keep_told:                                      // -> x0 = 0 bytes more in DONE
        mov     x0, #0
        ret
keep_next:                                      // (x1 = all of them) -> x0 = the end of the next piece
        mov     x0, x1
keep_end:
keep_drop:
        ret
