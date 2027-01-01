// The rows of 4, 5 and 6 bits that fast mode keeps in groups of 16 (shared/compact_rows.inc): the kinds are
// engine weight types; lines of 64 bytes before the codes, bytes of a block of 16 rows
        .ifndef CR_FIRST                        // (once for a file that includes others)
.macro  CR_NOTE text:vararg
.endm
.macro  CR_NUM  name, value
        .equ    \name, \value
.endm
.macro  CR_TYPE kind, type, head, extra, bytes
        .equ    CR_H_\kind, \head
        .equ    CR_N_\kind, \bytes
.endm
.macro  CR_BLOCK kind, type, head, extra, bytes
        .equ    CR_H_\kind, \head
        .equ    CR_N_\kind, \bytes
.endm
.macro  CR_TAB16 values:vararg
.endm
        .include "compact_rows.inc"
        .endif
