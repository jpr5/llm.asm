; ============================================================================
; text.inc -- what one text sets in the op runtime: where it is, whether a graph of it failed, which rotary factors it has,
; whether it read a damaged weight, and what its drafts came to.  Every text begins with text_new, in an empty cache
; (lo_reset) and behind a kept prompt (ops_keep), and nobody takes one of these back alone: a new one goes into the record,
; and then the next request doesn't find it.  With several slots the position and the finding are the slot's (slots.inc sl_get).
; What a prompt says of itself to what keeps it (prefix.inc pfx_tail, pfx_any, pfx_end) ops_keep sets, all three, at its start.
; ============================================================================
section .bss
alignb 8
global ops_failed, fin_hit, text_rec, text_end
text_rec:
g_pos:          resd 1                  ; the next token's position
ops_failed:     resd 1                  ; 1: a graph could not be made or run (ops_failed_once: since the start)
fin_hit:        resd 1                  ; 1: it read a weight that isn't finite (finite.inc)
lr_long:        resd 1                  ; 1: it has the long factors (longrope.inc)
lr_want:        resd 1                  ; 1: it is to have them, whatever its first piece is
%ifdef OPS_MTP
text_dr:                                ; (from here on each request's own where there are several: slots_draft.inc)
dr_have:        resd 1                  ; 1 + the place of the streams whose next token the draft block has not read; 0 none
dr_fed:         resd 1                  ; and it has not read those from this place on either (their next tokens: dr_tok)
dr_n:           resd 1                  ; the pass's tokens
dr_at:          resd 1                  ; so many of them are the host's; fewer than dr_n: the next one waits for the host's token
dr_next:        resd 1                  ; plain steps until drafts are tried again
dr_rest:        resd 1                  ; and so many the next time
dr_tries:       resd 1                  ; passes of two that run without a look at how often drafts were right
dr_trying:      resd 1                  ; 1: the pass at hand is one of them
dr_lag:         resd 1                  ; tokens that the draft block has not read, for a rest was on: its positions are so many less
dr_dep:         resd 4                  ; how often a draft is right when those before it are, of DR_ONE, by its place
alignb 8
dr_seen:        resq 1                  ; the last 64 tokens, a bit each: 1 past the first rows
%endif
alignb 8
text_end:

section .text
; text_new(): nothing is known of the text that begins.  Keeps all but rax, rcx and rdi
text_new:
    lea rdi,[rel text_rec]
    mov ecx,(text_end - text_rec) / 4
    xor eax,eax
    rep stosd
    mov eax,[rel fin_all]               ; (a file whose damaged weights every text reads)
    mov [rel fin_hit],eax
%ifdef OPS_MTP
%ifdef OPS_SLOTS
    mov eax,[rel sl_cur]
    lea rcx,[rel mt_n]
    mov dword [rcx+rax*4],0
%endif
    mov dword [rel dr_tries],DR_TRIES
    mov dword [rel dr_rest],GR_LREST    ; (a new text: drafts are tried, and rest so long where they don't pay)
    mov rax,[rel dr_dep0]
    mov [rel dr_dep],rax
    mov rax,[rel dr_dep0+8]
    mov [rel dr_dep+8],rax
%endif
    ret
