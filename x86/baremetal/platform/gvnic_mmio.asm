; ============================================================================
; gvnic_mmio.asm -- the three ways gvnic.asm touches the device. Kept apart so
; a device model can stand in for the card. The
; counterpart of aarch64/baremetal/platform/gvnic_mmio.s. The BARs are
; uncacheable; x86 keeps stores in order, so no fence is needed here.
; ============================================================================

%include "bm.inc"

section .text
global gv_rd32, gv_wr32, gv_wr16
%ifdef BM_CVM
extern g_tdx, tdx_mmio_rd32, tdx_mmio_wr32, tdx_mmio_wr16
%endif

; gv_rd32(rdi = address) -> eax
gv_rd32:
%ifdef BM_CVM
    cmp     qword [rel g_tdx], 0        ; a TDX guest: tdx.asm
    jne     tdx_mmio_rd32
%endif
    mov     eax, [rdi]
    ret

; gv_wr32(rdi = address, esi = value)
gv_wr32:
%ifdef BM_CVM
    cmp     qword [rel g_tdx], 0
    jne     tdx_mmio_wr32
%endif
    mov     [rdi], esi
    ret

; gv_wr16(rdi = address, esi = value)
gv_wr16:
%ifdef BM_CVM
    cmp     qword [rel g_tdx], 0
    jne     tdx_mmio_wr16
%endif
    mov     [rdi], si
    ret
