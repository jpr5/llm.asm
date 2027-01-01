// keep_none.inc -- keep.s in an image without the module that keeps the start of a prompt for its owner's next one (KEPT=0;
// docs/build-your-own.md): nothing is kept, and a setting that wants it ends the start with a line. x86/baremetal/platform/keep_none.inc is the same.
        .text
        .global keep_owner, keep_slot, keep_ran, keep_note, keep_models, g_anew

        .type keep_note, %function
keep_note:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADRL    x9, g_cfg
        ldr     x9, [x9, #CFG_PROMPT_CACHE]
        cbz     x9, 1f
        bl      cfg_keep
        cmp     x0, #KEEP_OFF
        b.ne    2f
1:      LDG     x9, g_md_keep                   // (none of the words: as off)
        sub     x9, x9, #1
        cmp     x9, #(KEEP_OFF - 1)
        b.lo    2f
        ldp     x29, x30, [sp], #16
        ret
2:      ADRL    x0, s_kept_none
        b       plat_fatal
        .size keep_note, . - keep_note

        .type keep_owner, %function
keep_owner:                                     // (x0 = gen_req)
        str     xzr, [x0, #GR_OWNER]
        ldr     x9, [x0, #GR_FLAGS]
        and     x9, x9, #~GRF_KEYED
        str     x9, [x0, #GR_FLAGS]
        mov     x9, #-1
        str     x9, [x0, #GR_CACHED]
keep_models:
keep_ran:
        ret
        .size keep_owner, . - keep_owner

        .type keep_slot, %function
keep_slot:                                      // -> x0 = the first free slot, or -1
        ADRL    x9, g_slot_job
        LDG     x10, g_api_slots
        mov     x0, #0
1:      cmp     x0, x10
        b.hs    2f
        ldr     x11, [x9, x0, lsl #3]
        cbz     x11, 3f
        add     x0, x0, #1
        b       1b
2:      mov     x0, #-1
3:      ret
        .size keep_slot, . - keep_slot

        .section .rodata
s_kept_none:    .asciz "prompt_cache= in LLM.CFG or TIE_PROMPT_CACHE in the user data is not off, and this image was built without kept prompts (make KEPT=1)"

        .section request, "aw", %nobits
        .balign 16
g_anew: .skip   8                               // the request's Cache-Control (api.s): every prompt is read whole
