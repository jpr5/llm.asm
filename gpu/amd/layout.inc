; ============================================================================
; gpu/amd/layout.inc -- where TIE's V710 VF driver keeps what the GPU reads
; and writes: all of it in the VF's own VRAM, from 256 MB up (amdgpu's own
; allocations sit low and at the top; the top 64 KB is the host's critical
; region). The GPU sees VRAM offset X at MC address av_fb_mc + X (VMID 0's
; system aperture covers the whole framebuffer, the host set it up; uncached
; for the shaders) and, in the shim, also at VRAM_ALIAS + X (cached, below);
; the CPU sees it at av_vram + X through BAR0. No host memory is given to the GPU.
; ============================================================================
%define VO_BASE         0x10000000
; PSP (GPCOM ring of 4 KB, one 1 KB command buffer, a fence)
%define VO_PSP_RING     (VO_BASE + 0x0000)
%define VO_PSP_CMD      (VO_BASE + 0x1000)
%define VO_PSP_FENCE    (VO_BASE + 0x2000)
%define VO_GART         (VO_BASE + 0x3000)  ; VMID 0's page table: one empty 4 KB page
%define VO_FW           (VO_BASE + 0x10000) ; the firmware images the PSP loads, 4 KB aligned
%define VO_FW_END       (VO_BASE + 0x200000)
; MES (scheduler pipe 0) and its KIQ (pipe 1)
%define VO_MES          (VO_BASE + 0x200000)
%define VO_KIQ_RING     (VO_MES + 0x0000)
%define VO_KIQ_MQD      (VO_MES + 0x1000)
%define VO_KIQ_EOP      (VO_MES + 0x2000)
%define VO_MES_RING     (VO_MES + 0x3000)
%define VO_MES_MQD      (VO_MES + 0x4000)
%define VO_MES_EOP      (VO_MES + 0x5000)
%define VO_WB           (VO_MES + 0x6000)   ; read/write pointers and fences, below
%define VO_SCH_CTX      (VO_MES + 0x7000)
%define VO_QUERY_FENCE  (VO_MES + 0x8000)
%define VO_RES1         (VO_MES + 0x10000)  ; SET_HW_RSRC_1: 128 pages
; slots in VO_WB (bytes)
%define WB_KIQ_RPTR     0x00
%define WB_KIQ_WPTR     0x08
%define WB_MES_RPTR     0x10
%define WB_MES_WPTR     0x18
%define WB_KCQ_RPTR     0x20
%define WB_KCQ_WPTR     0x28
%define WB_MES_FENCE    0x40
%define WB_KIQ_FENCE    0x48
%define WB_KCQ_FENCE    0x50
%define WB_SCRATCH      0x60
; the compute queue (MEC1 pipe 0 queue 0, VMID 0, PM4)
%define VO_KCQ          (VO_BASE + 0x300000)
%define VO_KCQ_RING     (VO_BASE + 0x3C0000)    ; 256 KB: a decode step's launches with room to spare
%define KCQ_RING_BYTES  0x40000
%define VO_KCQ_MQD      (VO_KCQ + 0x10000)
%define VO_KCQ_EOP      (VO_KCQ + 0x11000)
; a process queue scheduled by MES (its own VMID): page tables, MES process and gang contexts,
; the queue's ring, MQD and EOP
%define VO_PT           (VO_BASE + 0x1400000)   ; PDB2, PDB1, PDB0 x PT_GB: up to 34 pages (in VO_DATA, past the tests' buffers)
%define VO_PROC_CTX     (VO_BASE + 0x390000)
%define VO_GANG_CTX     (VO_BASE + 0x391000)
%define VO_UQ_RING      (VO_BASE + 0x1440000)   ; 256 KB, as the compute queue's
%define UQ_RING_BYTES   0x40000
%define VO_UQ_MQD       (VO_BASE + 0x3B0000)
%define VO_UQ_EOP       (VO_BASE + 0x3B1000)
%define WB_UQ_RPTR      0x70
%define WB_UQ_WPTR      0x78
%define WB_UQ_FENCE     0x80
%define DB_UQ_DW        0x20                    ; doorbell dword offset, inside the MEC range
; kernels and their data
%define VO_CODE         (VO_BASE + 0x400000)
%define VO_DATA         (VO_BASE + 0x800000)
%define VO_END          (VO_BASE + 0x8000000)
; The shim's cached view (gfx_vm0_pt): VRAM offset X also at GPU VA (and CPU VA) VRAM_ALIAS + X, through VMID 0's
; page table, outside the system aperture (which the VF cannot move: the RLC refuses the write)
%define VRAM_ALIAS      0x400000000000

; ring sizes
%define KIQ_RING_BYTES  4096
%define MES_RING_BYTES  4096
%define MES_EOP_BYTES   2048
%define MEC_HPD_BYTES   2048

; doorbells (64-bit slots, amdgpu's Navi10 layout); the HQD takes the dword offset (slot * 2)
%define DB_MEC_RING0    0x003
%define DB_MES_RING0    0x00B
%define DB_MES_RING1    0x00C
