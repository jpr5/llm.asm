// ============================================================================
// guess.inc -- a request's record in guess.s (gs), and guess_rules.inc's numbers
// (shared/guess.inc has the same for x86-64)
// ============================================================================
.macro  GR_NOTE text:vararg
.endm
.macro  GR_NUM name, value
        .equ    \name, \value
.endm
        .include "guess_rules.inc"
        .equ    GS_IDS, 0                       // its token ids, room for GS_CAP
        .equ    GS_PREV, 8                      // by token: the end of the place before with the same last two (0: none)
        .equ    GS_TAB, 16                      // the newest such place, by the two tokens; behind them by the last one alone
        .equ    GS_N, 24
        .equ    GS_CAP, 32
        .equ    GS_ACCT, 40                     // i64 ns won (or lost) against passes without guesses
        .equ    GS_USED, 48                     // ns its passes took
        .equ    GS_K, 56                        // u32 guesses that its pass runs
        .equ    GS_CLASS, 60                    // u32 the class of the match
        .equ    GS_PN, 64                       // u32 guesses that no pass ran and that wait for their tokens
        .equ    GS_P, 68                        // u32 by class: how often one is right, of 65536
        .equ    GS_OUT, 104                     // u32 the guesses (GR_ROWS - 1)
        .equ    GS_ONE, 164                     // u32 the end of the place before with the same last token (0: none)
        .equ    GS_PI, 168                      // u32 how many of those were right so far
        .equ    GS_AT, 172                      // u32 the place that goes along with the text (0: none)
        .equ    GS_LOST, 176                    // u32 tokens in a row that fitted nowhere there
        .equ    GS_ON, 180                      // u32 1: the last one was there
        .equ    GS_PCOST, 184                   // i64 ns their pass would have taken (-1: they were not worth one)
        .equ    GS_PT, 192                      // ns of a plain pass then
        .equ    GS_WORTH, 200                   // i64 ns that guesses are worth in this text
        .equ    GS_SZ, 208
