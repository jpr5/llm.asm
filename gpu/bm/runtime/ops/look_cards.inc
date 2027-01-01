; ============================================================================
; runtime/ops/look_cards.inc - on which cards every prompt's rows are looked at before the last layer: is one not finite (finite.inc)?  One
; line a card, for every engine: gpu/arm64/gen.py makes the ARM64 engine's list of these lines.  1 is for a card of whose kind one has run the look
; and given its recorded answers with it.  Where it is 0, or the card isn't here, nobody looks, and a prompt's row that isn't finite may give a wrong
; answer in fast mode; a test looks on any card (TIE_FAST=t, TIE_EXACT=t; HOW_LOOK of tie-nv)
; ============================================================================
section .rodata
align 4
look_cards:                             ; the pack's name, its first four letters; the card (cards.inc; AMD: the generation, the number in the pack's name), 0: any; 1: looks
    dd 'sm86', 58, 1                    ; L4 (ran it on December 30, 2026)
    dd 'sm86', 80, 1                    ; A10G (ran it on December 30, 2026)
    dd 'sm86', 142, 1                   ; L40S (ran it on December 30, 2026)
    dd 'sm12', 82, 1                    ; RTX PRO 4500 (ran it on December 30, 2026)
    dd 'sm12', 48, 0                    ; DGX Spark
    dd 'sm12', 188, 1                   ; RTX PRO 6000 (ran it on December 30, 2026)
; (an H100 has no line, so it doesn't look: a program with the name of Hopper's pack in it is taken for one with its kernels, scripts/gpu/check_container.py)
    dd 'sm70', 0, 0                     ; V100: only the emulator has run it
    dd 'gfx1', 11, 1                    ; Radeon PRO V710 (ran it on December 31, 2026: a prompt's logits the same with it and without it, and its recorded answers)
    dd 'gfx1', 10, 0                    ; AMD's RDNA 2: only the emulator has run it
    dd 'gfx1', 12, 0                    ; AMD's RDNA 4: only the emulator has run it
    dd 0, 0, 0
section .text
