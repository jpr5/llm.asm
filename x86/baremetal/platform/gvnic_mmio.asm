; ============================================================================
; gvnic_mmio.asm -- the three ways gvnic.asm touches the device. Kept apart so
; the off-hardware test (tests/gvnic_mock.asm) can stand in for the card. The
; counterpart of aarch64/baremetal/platform/gvnic_mmio.s. The BARs are
; uncacheable; x86 keeps stores in order, so no fence is needed here.
; ============================================================================

%include "bm.inc"

section .text
global gv_rd32, gv_wr32, gv_wr16

; gv_rd32(rdi = address) -> eax
gv_rd32:
    mov     eax, [rdi]
    ret

; gv_wr32(rdi = address, esi = value)
gv_wr32:
    mov     [rdi], esi
    ret

; gv_wr16(rdi = address, esi = value)
gv_wr16:
    mov     [rdi], si
    ret
