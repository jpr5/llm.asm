// ============================================================================
// gpu/metal/cpuparts.s -- a model in several files (NAME-00001-of-00009.gguf ...) as one, for gguf.s: the CPU engine's own
// reader of them (aarch64/parts.inc: which files, what they say, their tensors' entries in one front), and then the pages of
// each file in one range of addresses behind the front, so that one MTLBuffer covers all of them and nothing is copied.
// Assembled as the CPU engine's sources are (scripts/metal/macho.py).
//
// So does the file with the model's guessing layer (--mtp FILE: g_mtp_path, parts_mtp.inc), behind a model in one file or several.
//
//   parts_open(x0 = path, x1 = its descriptor, x2 = its size, x3 = --ple's path or 0) -> x0 0: x1 the one file's size, x2 the
//       front's (0: one file, as it is), x3 the table's path or 0; or x0 an error line
//   parts_map(x0 = the first page of the range) -> x0 0, or an error line.  Closes the files but the first
// ============================================================================
        .include "constants.inc"
        .equ    PART_STEP, 16384                // a page
        .equ    PART_MTP, 1
        .equ    PROT_R, 1
        .equ    MAP_PLACE, 0x11                 // MAP_SHARED | MAP_FIXED
.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

        .global parts_open, parts_map
        .text
        .balign 4
        .include "gskip.inc"
        .include "parts.inc"

parts_open:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, g_ple_path
        str     x3, [x9]
        bl      files_open
        ADDR    x9, g_ple_path
        ldr     x3, [x9]
        mov     x2, #0
        ADDR    x9, pt_v
        ldr     x10, [x9, #PV_NFILES]
        cbz     x10, 1f
        ldr     x2, [x9, #PV_FLEN]
1:      cbz     x0, 2f
        bl      line
2:      ldp     x29, x30, [sp], #16
        ret

// line(x0 = one of parts.inc's: "error: ... \n") -> x0 the same as die wants it: without the first word and the line's end.  Leaf
line:   add     x9, x0, #7
        ADDR    x0, g_line
        mov     x10, x0
1:      ldrb    w11, [x9], #1
        cmp     w11, #10
        csel    w11, wzr, w11, eq
        strb    w11, [x10], #1
        cbnz    w11, 1b
        ret

parts_map:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        ADDR    x20, pt_v
        ldr     x1, [x20, #PV_FLEN]             // the front, whole pages
        mov     w2, #3                          // PROT_READ | PROT_WRITE
        mov     w3, #0x1012                     // MAP_ANON | MAP_PRIVATE | MAP_FIXED
        mov     w4, #-1
        mov     x5, #0
        bl      _mmap
        cmn     x0, #1
        b.eq    8f
        ldr     x1, [x20, #PV_FRONT]
        ldr     x2, [x20, #PV_FLEN]
        ldr     x9, [x20, #PV_FCAP]
        cmp     x2, x9
        csel    x2, x2, x9, ls
        bl      _memcpy
        ADDR    x21, pt_tab
        ldr     x22, [x20, #PV_NFILES]
1:      ldr     x1, [x21, #PT_LEN]
        cbz     x1, 2f                          // (keys alone, or the table's file)
        ldr     x9, [x21, #PT_OWN]
        and     x10, x9, #(PART_STEP - 1)       // where its data starts in a page: here as there
        ldr     x0, [x21, #PT_AT]
        add     x0, x19, x0
        sub     x0, x0, x10
        add     x1, x1, x10
        sub     x5, x9, x10
        mov     w2, #PROT_R
        mov     w3, #MAP_PLACE
        ldr     x4, [x21, #PT_FD]
        sub     x4, x4, #1
        bl      _mmap
        cmn     x0, #1
        b.eq    8f
2:      add     x21, x21, #PT_N
        subs    x22, x22, #1
        b.ne    1b
        bl      files_close
        mov     x0, #0
        b       9f
8:      ADDR    x0, pt_e_mem
        bl      line
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// what parts_mtp.inc calls of gemma_mtp.inc: the small model that guesses for a Gemma 4 model isn't run here.  Its file is one all the same (the
// gate), stays out of the model, and READY says that it isn't used (draft.s files_read)
        .macro  SM_NOTE text:vararg
        .endm
        .macro  SM_ARCH id, text
gmm_a_\id: .asciz "\text"
        .endm
        .macro  SM_KEY id, text
        .endm
        .macro  SM_SAY id, text
        .endm
        .macro  SM_NUM name, value
        .endm
        .macro  SM_SAME text
        .endm
        .macro  SM_SIZE text:vararg
        .endm
        .macro  SM_TOP text:vararg
        .endm
        .macro  SM_LAY text:vararg
        .endm
        .section .rodata
        .include "gemma_mtp_rules.inc"
        .text
        .balign 4
// gmm_is(x0 = a name, x1 = its length) -> x0 = 1: that of the family whose models have such a file.  Leaf
gmm_is: ADDR    x9, gmm_a_MODEL
1:      ldrb    w3, [x9], #1
        cbz     x1, 2f
        ldrb    w4, [x0], #1
        sub     x1, x1, #1
        cmp     w3, w4                          // (behind the family's name: a zero, which is no letter)
        b.eq    1b
        mov     w3, #1
2:      cmp     w3, #0
        cset    x0, eq
        ret
gmm_look:
        mov     x0, #0
        ret

// what parts.inc calls of the CPU engine's system calls: a negative number is an error there
sys_openat_ro:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     w1, #0                          // O_RDONLY
        bl      _open
        sxtw    x0, w0
        ldp     x29, x30, [sp], #16
        ret
sys_close:
        b       _close
sys_fstat:                                      // (its size alone)
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x1, [sp, #16]
        mov     x1, #0
        mov     w2, #2                          // SEEK_END
        bl      _lseek
        ldr     x1, [sp, #16]
        str     x0, [x1, #STAT_ST_SIZE]
        ldp     x29, x30, [sp], #32
        ret
sys_mmap_file:
        mov     x4, x1
        mov     x1, x0
        mov     x0, #0
        mov     w2, #PROT_R
        mov     w3, #2                          // MAP_PRIVATE
        mov     x5, #0
        b       _mmap
sys_mmap_anon:
        mov     x1, x0
        mov     x0, #0
        mov     w2, #3                          // PROT_READ | PROT_WRITE
        mov     w3, #0x1002                     // MAP_ANON | MAP_PRIVATE
        mov     w4, #-1
        mov     x5, #0
        b       _mmap
sys_munmap:
        b       _munmap

        .bss
        .balign 8
g_ple_path:     .skip 8
gmm_file:       .skip 16                        // (where that file is mapped)
g_line:         .skip 512                       // (mf_msg's 320 and its first words)
ld_parts:       .skip 8                         // (loader.s asks there; nobody here)
