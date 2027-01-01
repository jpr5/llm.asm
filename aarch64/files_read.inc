// files_read.inc -- main.s: what READY says of the files beside the model (shared/file_rules.inc). shared/files_read.inc is the same.

// files_read() -> w0: the bits for READY's feature word; 0 without --mtp and --ple
        .type files_read, %function
files_read:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     w19, #0
        LDQ     x10, g_ple_path
        cbz     x10, 1f
        LDQ     x10, ple_tab
        mov     w19, #(FR_USED * W_FEAT_TABLE)
        mov     w11, #(FR_NO_READER * W_FEAT_TABLE)
        cmp     x10, #0
        csel    w19, w19, w11, ne
1:
        LDQ     x10, g_mtp_path
        cbz     x10, 2f
        bl      files_layer
        orr     w19, w19, w0
2:
        mov     w0, w19
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size files_read, . - files_read

// files_layer() -> w0: the bits of --mtp's file.  It counts as used only when what guesses with it is there: the memory that a request's
// first guess would ask for is asked for here.  A function of its own: the images take no such file (scripts/image_parts.tsv)
        .type files_layer, %function
files_layer:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDQ     x10, g_gg_mtpw                  // (not wanted: guessing is off)
        cbz     x10, 2f
        LDQ     x10, gmm_mem
        cbz     x10, 4f
        LDQ     x10, tfb_pf_max                 // (Gemma 4's: no state to go back to, but passes of several rows, as gr_start asks)
        cmp     x10, #GR_ROWS
        b.lo    1f
        b       5f
4:
        LDQ     x10, g_gg_mtp
        cbz     x10, 1f
        bl      gr_snap_ok
        cbz     x0, 1f
5:
        GL      ready
        cbz     w0, 1f
        mov     w0, #(FR_USED * W_FEAT_LAYER)
        b       3f
1:
        mov     w0, #(FR_CANNOT * W_FEAT_LAYER)
        b       3f
2:
        mov     w0, #(FR_OFF * W_FEAT_LAYER)
3:
        ldp     x29, x30, [sp], #16
        ret
        .size files_layer, . - files_layer
