; ============================================================================
; gpu/bm/cc/state.inc -- the state block's first part (what one token's launch reads, and where its answer stands), and what
; the other side of a card in confidential mode takes of it.  The engine (runtime/ops/prog.asm) and the image without an operating
; system (gb20x/cc/gb20x_cc_work.inc) are assembled from these; the server's copy of the two limits (server/internal/gpucc/worker/block.go
; Align, StateMax) is held to them by scripts/check_copies.py.
; ============================================================================
%ifndef CC_STATE_INC
%define CC_STATE_INC
%define CC_ALIGN        32              ; what the copy engine takes by itself: a range begins on such a boundary, and is whole ones
%define CC_TURN_MAX     256             ; the longest message of a token's short way
%define STATE_BYTES     128             ; what pack_state writes at most (96: Qwen3.5's two blocks, at 0 and 64) and a head answers in, and ST_FIN
%if STATE_BYTES % CC_ALIGN || STATE_BYTES > CC_TURN_MAX
%error "STATE_BYTES: a card in confidential mode takes whole CC_ALIGNs, CC_TURN_MAX at most"
%endif
%endif
