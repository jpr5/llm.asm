; ============================================================================
; runtime/ops/cards.inc - which card this is.  The engine's tables name the cards that have run a model or gain by a kernel; a card gets
; its name here and nowhere else: by the chip (what the driver or the card's own register says: architecture | implementation, as in
; gpu/chips.tsv), its SMs and its memory.  The SMs alone are no name: an RTX 4080 Super has as many as an A10G, an RTX 5070 as a DGX Spark.
; A card that isn't here has the name 0, which is in no table: it takes what every card of its generation takes, and is told
; that a model hasn't run on it.  How large a card is, the kernels ask gpu_sm_count (OC_SMS).
; What may start at all goes by the SMs, and the generation where the table has it, as in v0.9.3 (x_ran, x_new*_ran, gm_ran, gm_sms,
; x_steer_ran, q36_ran, q35_ran, q4_sms): a stranger starts what it has started before, with its generation's settings and a line that says so (card_say)
; The names are the numbers that stood in the tables before: a card's SMs, where only one card here has so many
; ============================================================================
%define CARD_NONE       0
%define CARD_L4         58
%define CARD_A10G       80
%define CARD_L40S       142
%define CARD_PRO4500    82
%define CARD_PRO6000    188
%define CARD_SPARK      48
%define CARD_V100       0x10000 | 80
%define CARD_V710       54              ; AMD's, by its compute units
; CARDS M: M name, chip, SMs, MiB of memory at least, for each.  The memory is a line between a card and another
; that is the same chip with as many SMs; 1: there is none, 0: the computer's own.  scripts/gpu/test_card_key.py has what the driver answered
%macro CARDS 1
    %1 CARD_L4,      0x194, 58,  20000  ; AD104 (an RTX 4080 for laptops is the same chip with as many SMs, and 12 GB)
    %1 CARD_A10G,    0x172, 80,  20000  ; GA102 (an RTX 3080 Ti is the same chip with as many SMs, and 12 GB)
    %1 CARD_L40S,    0x192, 142, 1      ; AD102 (an L40 and an RTX 6000 Ada are the same chip with as many SMs and as much memory)
    %1 CARD_PRO4500, 0x1b3, 82,  1      ; GB203
    %1 CARD_PRO6000, 0x1b2, 188, 1      ; GB202
    %1 CARD_SPARK,   0x1bb, 48,  0      ; GB20B
    %1 CARD_V100,    0x140, 80,  14000  ; GV100 (a TITAN V: the same, and 12 GB)
    %1 CARD_V710,    0x7461, 54, 1      ; Navi 32, by its PCI number (gpu/bm/amd/family.asm says it: its driver takes no other card)
%endmacro
; For what stands in for a card in a test: CARD_POSED, the answer of the card here that has POSE_SMS SMs and is of that kind (POSE_KIND: 0x140 a Volta,
; 0x1b0 a Blackwell, 0x170 any older one), 0 for none
%macro CARD_POSE 4
%if POSE_SMS == (%3)
%assign %%kind (%2) & 0xff0
%if %%kind == 0x190
%assign %%kind 0x170
%endif
%if %%kind == POSE_KIND
%assign CARD_POSED (%2) | ((%4) << 32)
%endif
%endif
%endmacro
