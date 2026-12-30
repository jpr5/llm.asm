; ============================================================================
; runtime/ops/cards120.inc - Blackwell's cards, a row each: how long a mixture's prompt chunk is there, and which of fast mode's own
; programs the card takes by itself, because it has run them right and gains by them.  The programs are one set for all cards.  A card
; that isn't here, or whose row says no, takes them under test alone (TIE_FAST=t).  gpu/arm64/gen.py makes the DGX Spark's engine's
; table from these lines, so what a card has run is written down here and nowhere else
; ============================================================================
section .data
align 4
cards120:                               ; SMs, tokens of a mixture's prompt at once, CARD_*
    dd 82, 2048, CARD_OSS | CARD_EXPERTS | CARD_ATT8 | CARD_TOKEN | CARD_LONG_ALL   ; RTX PRO 4500
    dd 48, 2048, CARD_OSS | CARD_EXPERTS | CARD_LONG | CARD_NEXT | CARD_FEW4 | CARD_ONE | CARD_LANES    ; DGX Spark
    dd 0, 0, 0
section .text
; card120() -> rdx = this card's row, or one of zeros.  Keeps the others
global card120
card120:
    push rax
    lea rdx,[rel cards120]
    mov eax,[rel gpu_sm_count]
    cmp dword [rel pack_name],'sm12'    ; (Hopper's build has the same rows of kernels, and none of these cards)
    je .l
    xor eax,eax
.l: cmp dword [rdx],0
    je .r
    cmp [rdx],eax
    je .r
    add rdx,12
    jmp .l
.r: pop rax
    ret
; card120_has(edx = CARD_*) -> ZF clear: its row says so.  Keeps the registers
global card120_has
card120_has:
    push rdx
    push rax
    mov eax,edx
    call card120
    test [rdx+8],eax
    pop rax
    pop rdx
    ret
