# TIE's own driver for the AMD Radeon PRO V710 (Azure SR-IOV VF)

Azure's NVads V710 v5 VMs give the guest an SR-IOV virtual function of a
Radeon PRO V710 (Navi 32, gfx1101: GC 11.0.3, PSP/MP0 13.0.10, NBIF 4.3.0,
MMHUB 3.0.0, SDMA 6.0.3). `tie-amdvf` drives that VF with no amdgpu: one
static Linux program over VFIO (noiommu), pure NASM, no libc, no LLVM in the
build. amdgpu is not in TIE's trust base; on the test VMs it is only an
instrument (session 1's mmiotrace, which the driver's sequence was read
from) and the recovery check after TIE's driver lets the VF go.

| piece | file | does |
|---|---|---|
| registers | `gpu/amd/regs.inc` | absolute BAR5 dword indices, generated from Linux 7.0's `asic_reg` headers and the VF's IP discovery table; checked against discovery at run time |
| structures | `gpu/amd/structs.inc` | MQD v11, MES v11 API frames, PF2VF/VF2PF offsets, generated from amdgpu's headers |
| core | `gpu/amd/core.inc` | MMIO, the SR-IOV mailbox (INIT_DATA, INIT_ACCESS, REL_INIT, REQ_FINI, REL_FINI; host events acknowledged), RLCG indirect GC access, IP discovery |
| layout | `gpu/amd/layout.inc` | the driver's VRAM: PSP ring, GART, firmware, MES/KIQ, the compute queue, page tables, code and data |
| PSP | `gpu/amd/psp.inc` | the PSP v13 SR-IOV GPCOM ring; LOAD_IP_FW for PFP, ME, MEC (RS64, code + stacks), MES and MES KIQ (code + data); AUTOLOAD_RLC |
| virt | `gpu/amd/virt.inc` | PF2VF (read, checksum), VF2PF (written, heartbeat while the driver waits) |
| GFX | `gpu/amd/gfx.inc` | RS64 CP config, VMID 0 (system aperture + GART), doorbells, MES and KIQ bring-up, SET_HW_RSRC(_1), ADD_QUEUE of the compute queue, ring tests, fini |
| process VMIDs | `gpu/amd/uq.inc` | VMIDs 8-15, a 4-level page table, a MES process queue (`run ... uq`) |
| dispatch | `gpu/amd/dispatch.inc` | a 64-byte kernel descriptor (upstream's AMD_KD) to PM4: HDP flush, CS_PARTIAL_FLUSH, ACQUIRE_MEM, SET_SH_REG, DISPATCH_DIRECT, RELEASE_MEM fence |
| kernels | `gpu/amd/kernels/vadd_kernel.inc` (+ `.s`) | TIE's own gfx11 kernel, upstream's `rdna3.inc` macros; `make amdvf-verify-isa` checks it byte for byte against llvm-mc |
| program | `gpu/vfio/amd/amdvf.asm`, `vfio.inc`, `sys.inc`, `tests.inc` | `tie-amdvf probe` and `tie-amdvf run` |
| kfd shim | `gpu/vfio/amd/kfd_shim.asm`, `upstream_test.asm` | upstream's `kfd.asm` interface on this driver: upstream's gfx1100 test programs link against it unchanged |

## Build, firmware, test

    make amdvf               # build/gpu/amdvf/tie-amdvf and build/gpu/amdvf/upstream/test_*
    make amdvf-verify-isa    # TIE's kernels against llvm-mc (a checker only)
    make gpu-firmware-amd    # linux-firmware files, sha256-pinned, with LICENSE.amdgpu
    sudo make test-amdvf     # on a V710 VM: probe, run (hold and released), test_hello, amdgpu rebind

The firmware is never committed. `gpu/firmware.pins` pins linux-firmware at
commit `af1629cc577b2c04e16fffe5b930ae9a6a0b0a83` and five files by size and
sha256 (`gc_11_0_3_{pfp,me,mec,mes_2,mes1}.bin`) plus
`LICENSES/LICENSE.amdgpu` (AMD's redistribution licence, "LICENSE.amdgpu" in
linux-firmware's WHENCE). They are the bytes amdgpu loaded on the VF in
session 1 (ucode versions PFP 0xa96, ME 0x9ec, MEC 0xae6; MES 0x96, MES KIQ
0x113 as their run-time version registers report). The PSP's own firmware
(SOS, TOC, TA) and the RLC are loaded by the host; `psp_13_0_10_cap.bin` is
not in linux-firmware and the VF works without it (amdgpu: "cap microcode
does not exist, skip"). `TIE_FIRMWARE` points the driver at another
directory (default `/firmware`).

## What the driver does

1. VFIO: BAR0 (VRAM, 4448 MB on NV4), BAR2 (doorbells), BAR5 (registers),
   memory decode on, bus mastering off (the GPU only reaches its own VRAM).
2. Mailbox `REQ_GPU_INIT_DATA` (critical region v1), IP discovery from the
   top 64 KB of VRAM, checked against `regs.inc`.
3. `REQ_GPU_INIT_ACCESS`: full access. GC registers go through the RLC
   (RLCG scratch registers + `RLC_SPARE_INT_0`); direct GC reads return
   0xffffffff on the VF.
4. PSP GPCOM ring (C2PMSG_101-103), 15 LOAD_IP_FW commands, AUTOLOAD_RLC.
5. RS64 CP, VMID 0 (the framebuffer through the system aperture, a GART
   page table for other VAs), SH_MEM, doorbells, MEC and MES enabled.
6. KIQ (MEC 3 pipe 1) programmed directly; its MAP_QUEUES maps the MES
   scheduler queue; SET_HW_RSRC, SET_HW_RSRC_1, QUERY_SCHEDULER_STATUS;
   ADD_QUEUE maps the compute queue (legacy kernel queue, MEC 1 pipe 0).
7. PF2VF read, VF2PF written (`TIE amdvf`, firmware versions).
8. `REL_GPU_INIT_ACCESS` (as amdgpu does), unless `hold`.
9. Kernels: PM4 on the compute queue, fence in the writeback page.
10. `fini`: `REQ_GPU_FINI_ACCESS`, REMOVE_QUEUE, dequeue, MEC/MES halted,
    `REL_GPU_FINI_ACCESS`; `reset`: VFIO FLR.

## Running on a shared VF

After `REL_GPU_INIT_ACCESS` the host world-switches the VF with the other
VFs on the GPU (NV4 is 1/6 of a V710). Two things follow, both measured on
the NV4 VF:

- A queue comes back after a world switch from its MQD in VRAM as
  ADD_QUEUE gave it: read pointer and all. Nothing writes the queue's
  progress back to the MQD, so the CP ran the whole ring again from
  `rptr 0` (TIE's vadd read inputs that replayed hello kernels had
  overwritten: c = a + b exactly, for the wrong a and b). The driver moves
  the MQD's read and write pointers up to the last retired packet whenever
  a fence comes back (`q_retire`; `run ... noretire` turns it off for
  comparison); with it, every test passes after the release. Only the work
  in flight at a switch can run twice, so a kernel that is not idempotent
  (accumulating into its output) can be wrong if a switch lands inside it.
- The host resets the VF (FLR_NOTIFICATION, then FLR_NOTIFICATION_CMPL in
  the mailbox) when the VF holds full access for more than a few seconds,
  and when a dispatch runs so long that the world switch cannot preempt it
  (the driver sets up no compute wave save/restore: no trap handler, no
  context save area). Upstream's `test_bw` (1.6 GB per pass) hits the
  second on NV4. A whole-GPU VM (NV24: one VF, nothing to switch with) is
  where long kernels and bandwidth are measured.

The CPU writes upstream's "host" buffers through BAR0, which vfio-pci maps
uncached: the GPU sees them, but the tests' CPU reference loops (reading W
back through the BAR) are slow. `KA_USERPTR` (host pages for the GPU) is
refused: no host memory is given to the GPU.

## Upstream's gfx1100 tests through TIE's driver

`kfd_shim.asm` gives upstream's test programs `kfd_init`, `kfd_alloc`
(VRAM, at the CPU address equal to the VF's framebuffer MC address, so CPU
VA == GPU VA as kfd's contract has it), `kfd_dispatch` (AQL-style launch to
PM4), `kfd_wait`, `g_kfd`. `upstream_test.asm` includes a test source with
its `syscall` routed through the shim, so that the test's own exit lets the
VF go (fini, FLR). Environment: `TIE_AMDVF_GROUP` (default
`/dev/vfio/noiommu-0`), `TIE_GPU` (default `0002:00:00.0`), `TIE_FIRMWARE`,
`TIE_AMDVF_HOLD=1` (stay in full access: short runs only).
