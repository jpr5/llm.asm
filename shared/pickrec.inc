; ============================================================================
; pickrec.inc -- what belongs to one request in the choice of its tokens
; (shared/pick.inc): its sampler and generator, bias, grammar and
; log-probabilities, and where its logits are. Several requests at once are
; several of these. All zero but PK_LOGITS, PK_PROBS, PK_TOPP and PK_RNG: the
; most likely token.
; ============================================================================
%define PK_LOGITS       0               ; -> f32s, the logits of its last position (the bias is added there)
%define PK_PROBS        8               ; -> room for as many
%define PK_RNG          16              ; u64 the generator's state, not 0
%define PK_TEMP         24              ; f32 temperature, 0: the most likely token
%define PK_TOPP         28              ; f32
%define PK_BIAS         32              ; -> {u32 token id, f32 bias} ...
%define PK_NBIAS        40              ; u32 how many
%define PK_LP           44              ; u32 top_n + 1 log-probabilities a token, 0: none
%define PK_GRAM         48              ; its grammar (jgram.asm arena), or 0
%define PK_ARENA        56              ; the arena pick_fields compiles into; 0: it makes one
%define PK_LOGZ         64              ; pick_lp_prep's: f64 ln of the largest's probability
%define PK_LMAX         72              ; f32 the largest logit
%define PK_SIZE         80
