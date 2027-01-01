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
        .equ    GS_OUT, 112                     // u32 the guesses (GR_ROWS - 1)
        .equ    GS_ONE, 172                     // u32 the end of the place before with the same last token (0: none)
        .equ    GS_PI, 176                      // u32 how many of those were right so far
        .equ    GS_AT, 180                      // u32 the place that goes along with the text (0: none)
        .equ    GS_LOST, 184                    // u32 tokens in a row that fitted nowhere there
        .equ    GS_ON, 188                      // u32 1: the last one was there
        .equ    GS_LO, 192                      // u32 the outline: the tokens before it, and those up to its end (0: none)
        .equ    GS_HI, 196
        .equ    GS_CALL, 200                    // u32 1: the text is a call, whose place is in the outline
        .equ    GS_INN, 204                     // u32 so many tokens of a value that stands for a HOLE there
        .equ    GS_SHOWN, 208                   // u32 1: no place in the outline was found so far
        .equ    GS_PCOST, 216                   // i64 ns their pass would have taken (-1: they were not worth one)
        .equ    GS_PT, 224                      // ns of a plain pass then
        .equ    GS_WORTH, 232                   // i64 ns that guesses are worth in this text
        .equ    GS_WHICH, 248                   // u32 where the pass's guesses are in here: GS_OUT, or GS_LOUT.  (240: shared/guess.inc's GS_SUM)
        .equ    GS_LK, 252                      // u32 so many of them are the layer's
        .equ    GS_LOUT, 256                    // u32 the layer's guesses (GR_LMOST)
        .equ    GS_LREST, 284                   // u32 tokens until it's asked again
        .equ    GS_PK, 288                      // u32 GS_PN's number at first
        .equ    GS_LWAIT, 292                   // u32 how long the next rest is
        .equ    GS_LNS, 296                     // ns that the layer took for this pass
        .equ    GS_LQ, 304                      // u32 by how sure it is: how often one is right, of 65536 (GR_LCLASSES)
        .equ    GS_LC, 352                      // u32 the classes of its guesses (GR_LMOST)
        .equ    GS_LNEXT, 380                   // u32 how often one behind the first is right
        .equ    GS_LRATE, 384                   // u32 the tokens for the time with it, of 65536 for those without
        .equ    GS_LI, 388                      // u32 of its guesses so many have had their tokens,
        .equ    GS_LM, 392                      // u32 of so many that it made
        .equ    GS_SZ, 400
