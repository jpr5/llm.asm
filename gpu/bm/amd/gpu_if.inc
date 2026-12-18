; ============================================================================
; gpu/bm/amd/gpu_if.inc - what the op layer's AMD backend (gfx11: the PM4
; encoder runtime/ops/encoders/pm4.asm and the pack kernels/gfx11) needs
; from an AMD GPU driver: the same five calls TIE's NVIDIA hosts take from
; upstream's nvrm.o, with AMD meanings. A driver that implements them links
; tieops (scripts/gpu/ops_gfx11.sh, DRIVER_OBJ=its object), the kernel test
; runner (kernels/gfx11/tests/hw/g11run.asm) and, through bm_env, the
; bare-metal engine. System V calls; nothing else of the driver is used.
;
;   gpu_init(edi = GPU ordinal) -> rax 0 | negative
;       The GPU up, with one compute queue the calls below feed (a PM4
;       queue: a MEC HQD through KIQ, or a MES user queue). gpu_sm_count
;       (u32, global) = its compute units (the V710: 54).
;
;   gpu_alloc(rdi = bytes, esi = flags) -> rax = address (0: none), rdx =
;   a handle
;       flags (TIE's GPU_ALLOC_*): bit 0 SYSMEM: system memory the GPU
;       reads coherently (snooped); bit 1 CPU: the CPU reads and writes it
;       AT THE SAME ADDRESS the GPU uses (the driver maps it so: a CPU
;       mapping at the GPU VA, or GPU page tables at the CPU VA); bit 3
;       LOW_VA: ignored; bit 4 BARVRAM: VRAM the CPU writes through the BAR
;       (write-combined), same-address rule as bit 1. flags 0: VRAM for the
;       GPU only. Every address 256-byte aligned (kernel code, IBs).
;       The kernels take these addresses as 64-bit flat pointers in their
;       arguments: whatever the queue's VMID translates must be them.
;       A driver that gives the GPU no system memory (TIE's V710 VF driver:
;       bus mastering off, VMID 0 over the framebuffer) answers SYSMEM with
;       BAR-mapped VRAM at its MC address (the same-address rule holds:
;       the CPU maps BAR0 there); the IBs and the fence then live in VRAM
;       the CPU writes and polls uncached.
;
;   gpu_dma_copy(rdi = device address, rsi = CPU address, rdx = bytes) -> eax 1
;       A copy into any allocation (weights, code), done when it returns.
;
;   gpu_submit_compute(rdi = IB address, esi = dwords)
;       Run a PM4 indirect buffer on the compute queue: append
;       INDIRECT_BUFFER (PKT3 0x3F: the IB's address, its dwords, valid) to
;       the queue's ring and write the doorbell. Does not wait. The IB is
;       in a CPU-visible allocation (flags 1|2 or 2|16). Its packets:
;       SET_SH_REG (COMPUTE_PGM_LO/HI, COMPUTE_PGM_RSRC1/2/3,
;       COMPUTE_NUM_THREAD_X/Y/Z, COMPUTE_USER_DATA_0/1, COMPUTE_START_X/Y/Z,
;       COMPUTE_TMPRING_SIZE, COMPUTE_RESOURCE_LIMITS), DISPATCH_DIRECT
;       (wave32, FORCE_START_AT_000), EVENT_WRITE (CS_PARTIAL_FLUSH),
;       ACQUIRE_MEM (cache invalidates), RELEASE_MEM (end of pipe, L2
;       written back, a 64-bit value to memory). IBs follow one another in
;       the order submitted. No scratch, no HSA signals, no interrupts.
;       CPU writes through the BAR pass HDP: the driver flushes it on the
;       ring before the INDIRECT_BUFFER (WAIT_REG_MEM on
;       GPU_HDP_FLUSH_REQ / _DONE, as gpu/amd/dispatch.inc's kd_dispatch
;       does before each kernel), so the GPU sees the IB, the arguments
;       and every host write made before the call.
;
;   gpu_wait_u64(rdi = CPU address, rsi = target) -> eax 1 | 0
;       Until the u64 there is >= target (a RELEASE_MEM of an IB wrote it),
;       by polling; 0 after a timeout (seconds). After it the CPU reads
;       what the IB wrote (the state block, the logits) through the BAR.
;
;   gpu_fill_qmd_base: NVIDIA's; an AMD driver defines it as a ret.
;
; What the kernels assume of the queue: wave32 (rsrc1/2 from each kernel's
; descriptor, FLOAT_MODE 0xF0: f32 denormals kept), user SGPRs 0-1 the
; kernarg pointer, then workgroup ids x, y, z as rsrc2 enables them,
; work-item ids in v0 (gfx11 packs x, y, z there; blocks are 1-D), LDS up
; to 32 KiB a workgroup (the prompt GEMMs; RSRC2's LDS_SIZE from the
; launch), no scratch. The fence is the IB's own RELEASE_MEM: the driver need
; not add one.
;
; Replays: a shared VF's world switch can run the work in flight again (the
; driver's notes, docs/GPU-AMD.md on the amdvf branch). A launch that reads
; what it writes is wrong when replayed: the ADD forms of the matrix
; products (k_mv_*, k_mm_*: out = out + W x, the residual) add twice, and so
; would any launch whose output buffer is its input. Exact runs and
; benchmarks belong on a whole-GPU VF (NV24: nothing to switch with).
; ============================================================================
%ifndef GPU_IF_INC
%define GPU_IF_INC

%define GPU_ALLOC_SYSMEM        1
%define GPU_ALLOC_CPU           2
%define GPU_ALLOC_LOW_VA        8
%define GPU_ALLOC_BARVRAM       16

%define PKT3_INDIRECT_BUFFER    0x3F

%endif
