// ============================================================================
// trial.s -- where what the recorder, the pack and the program runner keep begins and ends in the engine's memory.  build.sh assembles this
// file twice, TO=0 and TO=1, and links one in front of their files and one behind them: prog_nv.inc (trial) puts all of it aside before it
// records chunks that never run, and back after them, so no such chunk leaves a mark as if its work had been done
// ============================================================================
        .data
        .balign 16
.if TO
        .globl  trial_data_to
trial_data_to:
.else
        .globl  trial_data
trial_data:
.endif
        .skip   16
        .bss
        .balign 16
.if TO
        .globl  trial_bss_to
trial_bss_to:
.else
        .globl  trial_bss
trial_bss:
.endif
        .skip   16
        .section .note.GNU-stack, "", %progbits
