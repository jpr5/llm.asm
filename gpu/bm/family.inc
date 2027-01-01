; ============================================================================
; gpu/bm/family.inc -- the GPU family interface of TIE's bare-metal image
; (BM_GPU). One table per family adapter (gpu/bm/<family>/family.asm, e.g.
; ga10x for NVIDIA Ampere; the null family for machines without a GPU); the
; GPU engine (gpu/bm/engine.asm) knows only this table. System V calls.
;
; The data-path entries (alloc .. fill_qmd) are the contract upstream's
; engines already have with a GPU driver: nvrm.asm's gpu_alloc /
; gpu_dma_copy / gpu_submit_compute / gpu_wait_u64 / gpu_fill_qmd_base on
; Linux, the bm_env table of upstream's bare-metal loader (hal/gpu_ops.inc)
; on bare metal. A family adapter implements them; the engine passes them on.
; ============================================================================
%define GF_NAME         0       ; -> NUL-terminated family name ("nvidia-ga10x")
%define GF_ISA          8       ; -> NUL-terminated kernel ISA ("sm86")
%define GF_PRELOAD      16      ; () -> 0 | negative. Before ExitBootServices:
                                ;   read the family's firmware files (UEFI)
%define GF_BOOT         24      ; () -> 0 | negative: find the GPU, boot its
                                ;   firmware, MMU, channels; ready to launch
%define GF_ALLOC        32      ; (bytes, flags) -> GPU VA or 0. flags & 2:
                                ;   CPU+GPU coherent system memory, VA == PA
%define GF_DMA_COPY     40      ; (dst VA, src VA, bytes) -> eax 1 ok
%define GF_SUBMIT       48      ; (pushbuffer VA, dwords): compute channel
%define GF_WAIT         56      ; (semaphore CPU pointer, target) -> eax 1, 0 timeout
%define GF_FILL_QMD     64      ; (qmd, prog VA, prog bytes, cbuf0 VA, regs,
                                ;   shared bytes; r10 = cbuf0 CPU pointer)
%define GF_VRAM_FREE    72      ; () -> device memory bytes not yet handed out
%define GF_SM_COUNT     80      ; () -> eax = the GPU's enabled SMs after
                                ;   GF_BOOT, 0 if unknown (the kernel pack's
                                ;   stream-K GEMMs size their grids by it)
%define GF_PACK         88      ; () -> eax = the kernel pack the GPU takes, a
                                ;   PACK_*, after GF_BOOT. The family of
                                ;   NVIDIA's own driver alone (gpu/bm/linux)
%define PACK_SM86       0       ; Ampere, Ada
%define PACK_SM70       1       ; Volta
%define PACK_SM120      2       ; Blackwell
%define PACK_SM90       3       ; Hopper
%define GF_CARD         96      ; () -> rax = the chip and the card's memory after GF_BOOT, as gpu/bm/linux/arch.asm's gpu_card; 0 if unknown
%define GF_SIZE         104
