; ============================================================================
; guess.inc -- a request's record in guess.asm (gs), and guess_rules.inc's numbers
; ============================================================================
%macro GR_NOTE 0+
%endmacro
%macro GR_NUM 2                         ; (no equ: %if asks for them, and the splitter runs the preprocessor alone)
%xdefine %1 %2
%endmacro
%include "guess_rules.inc"
%define GS_IDS      0                   ; its token ids, room for GS_CAP
%define GS_PREV     8                   ; by token: the end of the place before with the same last two (0: none)
%define GS_TAB      16                  ; the newest such place, by the two tokens; behind them by the last one alone
%define GS_N        24
%define GS_CAP      32
%define GS_ACCT     40                  ; i64 ns won (or lost) against passes without guesses
%define GS_USED     48                  ; ns its passes took
%define GS_K        56                  ; u32 guesses that its pass runs
%define GS_CLASS    60                  ; u32 the class of the match
%define GS_PN       64                  ; u32 guesses that no pass ran and that wait for their tokens
%define GS_P        68                  ; u32 by class: how often one is right, of 65536
%define GS_OUT      104                 ; u32 the guesses (GR_ROWS - 1)
%define GS_ONE      164                 ; u32 the end of the place before with the same last token (0: none)
%define GS_PI       168                 ; u32 how many of those were right so far
%define GS_AT       172                 ; u32 the place that goes along with the text (0: none)
%define GS_LOST     176                 ; u32 tokens in a row that fitted nowhere there
%define GS_ON       180                 ; u32 1: the last one was there
%define GS_PCOST    184                 ; i64 ns their pass would have taken (-1: they were not worth one)
%define GS_PT       192                 ; ns of a plain pass then
%define GS_WORTH    200                 ; i64 ns that guesses are worth in this text
%define GS_SZ       208
