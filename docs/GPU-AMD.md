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
| kernels | `gpu/amd/kernels/clk_kernel.inc` (+ `.s`) | the shader clock against the 100 MHz reference clock (`run ... clk`) |
| program | `gpu/vfio/amd/amdvf.asm`, `vfio.inc`, `sys.inc`, `tests.inc` | `tie-amdvf probe`, `tie-amdvf run` |
| model load | `gpu/vfio/amd/load.inc` | `tie-amdvf load`: a model file into VRAM through BAR0, and TIE's model check on what landed there |
| kfd shim | `gpu/vfio/amd/kfd_shim.asm`, `upstream_test.asm` | upstream's `kfd.asm` interface on this driver: upstream's gfx1100 test programs and its dense engine link against it unchanged |
| op layer interface | `gpu/vfio/amd/gpu_amdvf.asm` | the gfx11 op layer's `gpu_*` calls (`gpu/bm/amd/gpu_if.inc`) on this driver, for `tieops`, the kernel runner and the container's engine |
| container | `gpu/bm/amd/family.asm` | the GPU engine's family `amd-v710`: which files and modes it takes, and the driver under the Go server's engine worker (`scripts/gpu/vfio.sh amd-v710`) |

## Build, firmware, test

    make amdvf               # build/gpu/amdvf/tie-amdvf and build/gpu/amdvf/upstream/test_*
    make amdvf-verify-isa    # TIE's kernels against llvm-mc (a checker only)
    make gpu-firmware-amd    # linux-firmware files, sha256-pinned, with LICENSE.amdgpu
    sudo make test-amdvf     # on a V710 VM: probe, run (hold and released), test_hello, amdgpu rebind
    make amdvf-engine        # upstream's gfx1100 engines (/dev/kfd) from 00-engine; in no image, and for your own model files only
    make amdvf-engine-vf     # upstream's dense engine on TIE's driver: build/gpu/amdvf/engine-vf/asm-llm-rdna3-vf

On NV24 the recovery check needs `TIE_AMDVF_AMDGPU_ARGS=ip_block_mask=0xfffffe7f`
(VCN and JPEG off): the host refuses linux-firmware's `vcn_4_0_0.bin`
(LOAD_IP_FW status 0xFFFF3041) whether or not TIE's driver ran first, so
in-tree amdgpu fails its init there on VCN alone; with VCN off it brings up
GFX, SDMA, MES and SMU on the VF TIE's driver let go.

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

## The container

TIE's server with this driver behind it, for Azure's V710 machines.  It serves
the same API as every other TIE container.  Releases later than v0.8.6 have it
ready-made with Qwen3-4B Q4_K_M, signed, as
`ghcr.io/jpr5/tie:gpu-amd-v710-qwen3-4b-q4_k_m-vVERSION`.  v0.8.6 itself doesn't:
until a newer release is out, and for the other models, build it.

**Which machine.**  Standard_NV24ads_V710_v5, which has a whole V710.  The smaller
sizes share one card between machines, and long prompts can be cut off there
([why](#running-on-a-shared-vf)).

**Which models.**  Qwen3 as Q4_K_M or Q8_0, and Qwen3.5, 3.6 and 3.8 as Q4_K_M, dense or with experts.
These files have run on a card:

- Qwen3-4B as Q4_K_M or Q8_0, and Qwen3-8B as Q4_K_M
- Qwen3.5-4B as Q4_K_M, and Ornith 1.5 9B as Q4_K_M
- Qwen3.6-35B-A3B as UD-Q4_K_M, out of Unsloth's `Qwen3.6-35B-A3B-MTP-GGUF` (the file without the
  guessing layer starts too)

Other sizes without experts start too: a test runs files of many shapes and looks at every memory access of every
launch (`make test-amd-left`), but no card has run them.  Mixtures of experts start in Qwen3.6-35B-A3B's size alone,
fine-tunes included.  With a file of another kind, or one that asks for something the card's programs don't have, the
container stops and says so.

**The model's own guesses.**  Ornith's file and Qwen3.6's have a layer that guesses the next
tokens ([what it is](USAGE.md#the-models-own-guessing-layer)).  The container uses it in each text for as long as it
pays; `-e TIE_DRAFT=0` leaves it out.  The answers stay the same, and most come sooner ([how much](#qwen35-on-the-v710)).

**Which mode.**  Fast mode, unless you give `-e TIE_EXACT=1`: then the answers are
the CPU engines' byte for byte, and the receipts replay on a CPU and the other way
round ([what was compared](GPU-OPS.md#tie-exact02-on-the-cards)).

Build the image if you need to, on x86-64 Linux with nasm, binutils, make, python3, git, curl and Docker:

```sh
WEIGHTS=Qwen3-4B-Q4_K_M.gguf TIE_MODEL_NAME=qwen3-4b sh scripts/gpu/container.sh amd-v710 IMAGE
```

`tie build ... --form container --gpu amd-v710` adds the licences and the
build manifest.

Prepare the machine (Ubuntu, as root, at every boot).  This takes the card from
amdgpu and gives it to `vfio-pci`, and prints docker's options:

```sh
sh scripts/gpu/v710-host.sh
```

Run it:

```sh
export TIE_API_KEY=$(openssl rand -hex 32)     # the bearer token
docker run -d --name tie -p 127.0.0.1:8080:8080 -e TIE_API_KEY --read-only --cap-drop ALL --cap-add SYS_RAWIO \
  --device /dev/vfio/vfio --device /dev/vfio/noiommu-0 \
  --mount type=bind,source=/sys/bus/pci/devices/0002:00:00.0/resource0_wc,target=/bar0 IMAGE
```

It answers on this machine only.  For others to reach it, give it a certificate (`TIE_TLS_CERT`, `TIE_TLS_KEY`:
[server/README.md](../server/README.md#tls)) and use `-p 8443:8080`: over plain HTTP the token can be read on the way.

`IMAGE` is the one you built, or a release's.  With the newest release, from a
machine without this repository:

```sh
V=$(basename "$(curl -sLo /dev/null -w '%{url_effective}' https://github.com/jpr5/llm.asm/releases/latest)")   # has to be later than v0.8.6
curl -fsSLO https://raw.githubusercontent.com/jpr5/llm.asm/$V/scripts/gpu/v710-host.sh && sudo sh v710-host.sh
IMAGE=ghcr.io/jpr5/tie:gpu-amd-v710-qwen3-4b-q4_k_m-$V
```

It runs as root inside the container, because Linux gives a device in this VFIO
mode to root with CAP_SYS_RAWIO alone.  It needs no other capability.  Leave
`/bar0` out and it still works, but starts more slowly (4.3 s, not 2) and writes
sampled answers at less than half the speed.  One request at a time; the server
queues the rest.

What the container's log says when it stops or doesn't start:

| The log | What to do |
|---|---|
| `this host does not let the card load AMD's firmware` | nothing on this machine helps: get another one ([more](#when-the-host-refuses-the-firmware)) |
| `cannot open /dev/vfio/vfio`, or the group | run `v710-host.sh`, and give the container both devices |
| `waiting for the card's host` | nothing: the engine goes on as soon as the host hands the card over |
| `hasn't handed the card over in` | the server starts another engine, which waits again; if that gets no answer either, stop the machine and start it again |
| `another program has the card` | stop the other container: a card serves one |
| `this file is another` | use one of the models above |
| `no answer from the GPU in time`, `the host has reset the GPU` | the request fails, and the server resets the card and starts the engine again |

**AMD's firmware is in the image**, in `/firmware`: five files from linux-firmware,
unchanged, pinned in `gpu/firmware.pins`.  AMD's licence (`/licenses/AMD-FIRMWARE.TXT`)
lets anyone pass them on in binary form with the licence beside them.  It doesn't
allow reverse engineering, and export laws apply.

**Two processes.**  Once the card is up, the engine runs in a child process.  Its
parent waits, and gives the card back to the host when the engine ends, however it
ends.  If both are killed, Linux resets the card when the device closes.

**Run on a card** on December 23, 2026: Standard_NV24ads_V710_v5 (westus), Ubuntu
24.04 with Linux 7.0.0-1027-azure, Docker 29.1.3.  Ready 2 s after the start, with a context
of 32,768 tokens.  In fast mode Qwen3-4B Q4_K_M wrote 300 tokens in 2.7 s, and read
26,798 tokens and wrote 71 in 16 s.  Streaming, seeded sampling, a cancelled
stream, a full queue and a prompt that is too long did what they do on the other
containers.  It served again after `docker stop`, after either process or the
whole container was killed in the middle of an answer, and after 10 minutes
without a request.  Qwen3-4B Q8_0 and Qwen3-8B Q4_K_M ran in both modes, a few
requests each in fast mode.

- The first machine's host refused the firmware, the second took it.
- Once, after 60 starts of the driver in 13 minutes, the host took 30 s to hand
  the card over.  The engine asks again by itself.
- On December 31, 2026 the engine was killed 16 times, eight in each mode: while it
  started, read a prompt, wrote, or waited.  Each of the 16 starts after that gave the same
  first answers as before.  Eleven were ready within 4 s, five after 47 to 62 s, since the
  host took so long to hand the card over; earlier that day it once took about 5 minutes.
  An engine that starts waits up to 10 minutes for the host, says so in the log each minute,
  and until it is ready `/readyz` and every request get 503.
- Not run: the smaller sizes, more than one card, Kubernetes, days of service.

<a id="qwen35-on-the-v710"></a>
**Qwen3.5 and its mixtures, December 31, 2026**, on the same size of machine: the container's engine, one request at a time.  In exact mode each
answer had the CPU engine's tokens: five kinds of text of 160 tokens (the mixture: 100), and one after a prompt of 3,024.  Qwen3.5-4B gave its five recorded answers
through the server.  With the model's own guesses the tokens were the same as without, in both modes.  Tokens written a second:

| File | Exact | with guesses | Fast | with guesses |
|---|---|---|---|---|
| Qwen3.5-4B Q4_K_M | 86 to 87 | no layer in the file | 92 to 93 | no layer in the file |
| Ornith 1.5 9B Q4_K_M | 55 | 54 to 65 | 60 | 60 to 74 |
| Qwen3.6-35B-A3B UD-Q4_K_M | 81 | 89 to 106 | 98 to 99 | 112 to 131 |

The lower numbers with guesses are a story's, the higher ones JSON's.  The prompt of 3,024 tokens took 1.5 s on the 4B, 2.3 s on the 9B and 2.0 s on the
mixture in fast mode, and 2.3, 3.6 and 2.8 s in exact mode.
- The kernels have changed since the first run.  They wait for a reciprocal or a square
  root before they use it, as LLVM does for this card.  That version ran on the card on
  December 31, 2026 with Qwen3-4B Q4_K_M: the five recorded answers in exact mode, and a
  receipt that replays on the CPU.  So did answers with a schema,
  `logprobs` and `logit_bias` ([STRUCTURED.md](STRUCTURED.md)).

`make test-gpu-v710` checks all of this that can be checked without a card
(`V710_OPTS="--emulate --images"`: also the program and the container on the
emulator).

## What the driver does

1. VFIO: BAR0 (VRAM, 4448 MB on NV4, all 32 GB on NV24), BAR2
   (doorbells), BAR5 (registers), memory decode on, bus mastering off (the
   GPU only reaches its own VRAM). BAR0 is mapped write-combined from the
   kernel's `resource0_wc` when there is one (before VFIO maps it: the
   kernel refuses a second mapping of a claimed range), else uncached as
   vfio-pci maps it (`TIE_AMDVF_WC=0` forces that).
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
   Launches go in batches, with what AQL's barrier bit and agent-scope
   acquire and release give a KFD queue: a batch starts with the HDP flush
   and GL2 written back and invalidated (the CPU wrote arguments, inputs
   and the ring through BAR0, behind GL2), each launch waits for the one
   before (CS_PARTIAL_FLUSH) and invalidates the scalar, vector L0 and GL1
   caches, and a fenced launch ends the batch with GL2 written back and
   invalidated. `TIE_AMDVF_SYNC=full` puts amdgpu's full flushes around
   every launch instead (for comparison).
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
  and when a kernel is still running at a moment the host takes the GPU
  back: the driver sets up no compute wave save/restore (no trap handler,
  no context save area), so a running wave cannot be preempted. On NV24
  (the whole GPU, one VF) this happens once, shortly after the release: a
  1.5 GB pass as the queue's first work hung and was reset every time, and
  ran at full bandwidth once the driver waited 300 ms after the release
  (`rel_settle`). On NV4 the host switches between six VFs all the time,
  so long kernels (upstream's `test_bw`, the timing loops of `test_gemv`
  and `test_gemv_k`) can still be cut or reset there; whole-GPU VMs are
  the ones to run long kernels on until the driver has wave save/restore.

The CPU writes upstream's "host" buffers through BAR0: the GPU sees them,
but the tests' CPU reference loops (reading W back through the BAR, one
load at a time) are slow even write-combined. `KA_USERPTR` (host pages for
the GPU) is refused: no host memory is given to the GPU.

## Upstream's gfx1100 tests through TIE's driver

`kfd_shim.asm` gives upstream's test programs `kfd_init`, `kfd_alloc`
(VRAM, at the CPU address equal to the VF's framebuffer MC address, so CPU
VA == GPU VA as kfd's contract has it), `kfd_dispatch` (AQL-style launch to
PM4), `kfd_wait`, `g_kfd`. `upstream_test.asm` includes a test source with
its `syscall` routed through the shim, so that the test's own exit lets the
VF go (fini, FLR). Upstream's dense engine (`make amdvf-engine-vf`) links
with the shim assembled with `-DSHIM_FORK`: once the VF is up the process
forks, the child runs the engine, and the parent lets the VF go when the
child ends, however it ends. The engine's decode step queues its 347
launches with `kfd_enqueue` and rings the doorbell once (`kfd_submit`). Environment: `TIE_AMDVF_GROUP` (default
`/dev/vfio/noiommu-0`), `TIE_GPU` (default `0002:00:00.0`), `TIE_FIRMWARE`,
`TIE_AMDVF_HOLD=1` (stay in full access: short runs only).

## Results (Thu Dec 17, 2026)

Session 2 (NV4, 1/6 of a V710) brought the driver up; session 3 (NV24, the
whole V710) ran upstream's tests through it. Evidence: `rdna-run/s2`,
`rdna-run/s3` beside the work trees.

| test (through TIE's driver) | NV4 | NV24 | session 1 (amdgpu + KFD, NV24) |
|---|---|---|---|
| `tie-amdvf run ... hold` (hello M1/M2, copy, vadd, GART) | pass | pass | |
| `tie-amdvf run` (the same after REL_GPU_INIT_ACCESS) | pass (with `q_retire`) | pass | |
| `test_hello` | pass | pass | pass |
| `test_gemv` (Q8_0, A/C/D/E/B) | A-E pass, B cut by a world switch | all pass | all pass |
| `test_gemv_k` (Q4_K, Q6_K, Q5_K, IQ4_XS) | Q4_K, Q6_K pass, then reset by the host | all pass | all pass |
| `test_bw` VRAM read, 1536 MB | reset by the host | 379.2 GB/s | 380.7 GB/s |
| `tie-amdvf run ... bw` (the same kernel), 1536 MB | | 380.9 GB/s | |
| GEMV Q8_0 151936 x 1024 (lm_head) | | 336.2 GB/s | 362.1 GB/s |
| GEMV Q4_K / Q6_K / Q5_K / IQ4_XS 32768 x 4096 | 328 / 344 / - / - GB/s | 292 / 311 / 304 / 297 GB/s | 347 / 357 / 348 / 346 GB/s |

`test_bw`'s GTT row reads VRAM here (the shim has no host memory for the
GPU), and its USERPTR row fails by design. The streaming kernel matches
session 1; the GEMVs run 7-16% slower than under amdgpu + KFD, and why is
open. Fence polling is ruled out (the same numbers with a 1 ms service
interval, and a 9 us hello launch to fence); the candidates are the full
L2 write-back and invalidate around every launch (ACQUIRE_MEM, RELEASE_MEM
with CACHE_FLUSH_AND_INV_TS) and clocks (nothing here sets a power profile).

## Model weights into VRAM, and upstream's engine on TIE's driver (Dec 17, sessions 4 and 5, NV24)

Evidence: `rdna-run/s4`, `rdna-run/s5` beside the work trees.

### The model check on VRAM

`tie-amdvf load GROUP BDF MODEL` copies the file into VRAM from the CPU
through BAR0 (no GPU work, no host memory for the GPU), reads all of it
back through BAR0 and checks it against `MODEL.crc` (TIE's check file: one
CRC32C per 64 KiB, written by `tie-crc`):

| Qwen3-8B Q4_K_M, 5,027,784,512 bytes, 76,718 blocks | |
|---|---|
| written through BAR0 (write-combined, 32-byte non-temporal stores) | 463 ms, 10.8 GB/s (the file from the page cache: 274 ms more) |
| read back through BAR0 (streaming loads) and CRC32C per block | 7,752 ms, 648 MB/s |
| blocks that differ from the check file | 0: model check passed on VRAM |

Reading VRAM back through the BAR is the slow direction: whatever reads
weights back (an op runtime's staging buffer, which is VRAM here) should
let the GPU copy them instead (`gpu_dma_copy` does).

### Upstream's dense engine, Qwen3-8B Q4_K_M

`asm-llm-rdna3-vf` (upstream's engine, unchanged, linked with the shim)
against the same engine on amdgpu + KFD (session 1, and session 4 on the
same VM after amdgpu took the VF back):

| | TIE's driver | amdgpu + KFD (s4) | amdgpu + KFD (s1) |
|---|---|---|---|
| "The capital of France is", 32 tokens: text | " Paris. The capital of Italy is Rome. ..." | the same | the same |
| prompt (5 tokens, one by one) | 62.6 tok/s | | 68.5 tok/s |
| decode | 58.6 tok/s | | 63.6 tok/s |
| 1013-token prompt, 128 tokens: text | byte for byte the KFD runs' | | |
| prompt | 61.0 tok/s | 68.0 tok/s | 68.0 tok/s |
| decode | 53.1 tok/s | 59.6 tok/s | 59.4 tok/s |
| load + bake | 3.67 s | 2.55 s | 2.54 s |

The engine's weights reach VRAM the way the upstream engine stages them
(repacked by the CPU into a staging buffer, here VRAM written through
BAR0, then the GPU's copy kernel). TIE's `00-engine` snapshot refuses
Qwen3-4B (`gpu_model_init` err 25: its dim, 2560, is not a multiple of
1024), so the 4B files ran only on the op layer (docs/GPU-OPS.md).

### The GEMV gap

| | session 3 | session 4 (lean launches, BAR0 WC) | amdgpu + KFD (s1) |
|---|---|---|---|
| `test_bw` / `run ... bw`, 1536 MB | 379.2 / 380.9 GB/s | 381.2 GB/s | 380.7 GB/s |
| GEMV Q8_0 151936 x 1024 | 336.2 GB/s | 345.0 GB/s | 362.1 GB/s |
| GEMV Q4_K / Q6_K 32768 x 4096 | 292 / 311 GB/s | 334.2 / 341.3 GB/s | 347 / 357 GB/s |

What was ruled out, with the engine's decode (short prompt) as the
measure: the launches themselves (lean 58.6, `full` 58.5, without the
per-launch ACQUIRE_MEM 58.5, without any wait between launches 58.5 tok/s:
the text stays the same, so the time is in the kernels); VMID 0's MTYPE
(`TIE_AMDVF_MTYPE=nc`: GCMC_VM_MX_L1_TLB_CNTL reads back 0x59, decode 58.6
tok/s); the clocks: `clk_kernel` measures 1265 MHz idle and 2530 MHz right
after the bandwidth passes (`run ... clk bw`), and amdgpu's `pp_dpm_sclk`
shows 2500 MHz under the KFD engine. amdgpu's trace sends the SMU only
GetSmuVersion, GetDriverIfVersion, SetDriverDramAddr,
GetRunningSmuFeatures and GetDpmFreqByIndex on this VF: no workload
profile or clock message, so there is nothing to copy there. The gap is
larger with the long prompt (attention over 1000+ positions), which points
at caching of VMID 0's VRAM (the system aperture) against KFD's page-table
mappings; the process queue in its own VMID (`TIE_AMDVF_QUEUE=uq`, TIE's
page tables, VRAM non-coherent cached) would test that, but its ring test
fails on NV24 (at b59ba5b1 too). Answered in sessions 26-28 (docs/GPU-OPS.md,
"TIE's VRAM cached for its kernels"): the aperture is uncached for the shaders
and the VF cannot move it or change its MTYPE, so the shim now gives the
kernels a cached view of VRAM through VMID 0's page table (MTYPE NC, as KFD's
PTEs) at VA 0x4000_0000_0000, BAR0 mapped there for the CPU; `TIE_AMDVF_VRAM=uc`
keeps the aperture.

### The process queue on NV24 (session 9)

`tie-amdvf run ... uq` adds the process queue after the release;
`uqpre` adds it in full access and tests it again after the release,
`uqkick` sends MES SUSPEND and RESUME of every gang after ADD_QUEUE,
`uqwait` gives the ring test 10 s (in the shim: `TIE_AMDVF_QUEUE=uqk`,
`uqw`). A failed ring test prints what the MQD holds afterwards. On
an NV24 host that accepted the firmware (`rdna-run/s9`):

| run | MES | the MQD afterwards | ring test |
|---|---|---|---|
| `uq` | ADD_QUEUE 0 | `cp_hqd_vmid` 0x808 (MES gave VMID 8), pq_rptr 0, pq_wptr 0, hq_status0 0x4000 | rptr 0 after 1 s; the wptr poll slot holds 5 |
| `uq uqwait` | ADD_QUEUE 0 | the same | rptr 0 after 10 s |
| `uq uqkick` | ADD_QUEUE, SUSPEND, RESUME 0 (the suspend fence stays 0) | saved by the CP: hq_status0 0x400040c0, pq_control bit 15 set; pq_rptr and pq_wptr 0 | rptr 0 |
| `uq`, doorbell 0x800 (past the MEC range) | ADD_QUEUE 0 | as `uq` | rptr 0 |
| `uqpre uqwait` | ADD_QUEUE 0 | | 10 s in full access: the host reset the VF (VRAM 0xffffffff) |

So MES takes the queue and maps it (it fills the VMID; after SUSPEND
the CP writes the HQD's state back to the MQD), but the CP never reads
a packet from it: the rptr stays 0 with 5 dwords written, the wptr in
its poll slot and the doorbell rung, in or past the MEC doorbell range.
On NV4 (session 2) the same queue ran, 15-35 ms from doorbell to fence,
which is the host's world-switch interval there; on NV24, where the
host does not switch the only VF, nothing ever moves it. The wptr
reaches the HQD only when the host restores the VF's queues: a doorbell
of a MES process queue does not wake it on this VF. KFD's queues on the
same VF run under amdgpu (session 1), so what is missing is in how
MES is told about the doorbell (amdgpu's process doorbell pages, the
CWSR trap handler KFD always gives with `trap_en`), not in the page
tables (`vram_base_offset` is 0 for a VF in amdgpu too). The VMID 0
caching question stays open, and CWSR waits on this.

### The op layer's kernels and Qwen3 on TIE's driver

`gpu/vfio/amd/gpu_amdvf.asm` gives the gfx11 op layer (docs/GPU-OPS.md,
"The gfx11 backend") its `gpu_*` calls on this driver (`make amdvf-ops`).
On NV24 its 45 kernel cases pass through the PM4 encoder, and `tieops`
gives the CPU engine's exact logits byte for byte on synth-g4-mix, Qwen3-4B
Q4_K_M, Qwen3-4B Q8_0 and Qwen3-8B Q4_K_M (GPU-OPS.md has the table and the
speeds against llama.cpp on the V710). The op runtime stages weights in a
SYSMEM buffer, which is VRAM here; copying out of it by the CPU read VRAM
back through the BAR (136 s to load Qwen3-4B Q4_K_M), so `gpu_dma_copy`
has the GPU copy from VRAM sources (0.42 s).

### When the host refuses the firmware

Two later NV24 VMs (sessions 6 and 7, `rdna-run/s6`, `s7`) refused
linux-firmware's CP images: PSP LOAD_IP_FW answered 0xFFFF3041 for the MES
image (session 6) and for RS64 PFP, the first image (session 7), with
TIE's driver at this commit, at b59ba5b1 (which ran on sessions 2-5), with
the write-combined BAR or without, and for in-tree amdgpu with the same
files ("failed to load ucode RS64_PFP"); linux-firmware's main branch has
the same images. The host decides which images a VF may load; on those
hosts none of the pinned CP images, so no driver on the VF comes up. After
a refused bring-up that kept full access the VF stopped answering the
mailbox altogether (amdgpu: "Doesn't get msg:1 from pf"): `kfd_init` now
gives full access back and resets the VF when a step fails.

### Not done yet

Compute wave save/restore (a trap handler and context save area, as
amdgpu's `cwsr_trap_handler_gfx10.asm` and the MQD's save-area fields for
gfx11): without it, long kernels on a shared VF (NV4) can still be cut or
reset by the host; run long kernels on NV24.

## The Radeon PRO V620 (Azure NGads V620), December 18, 2026

Azure's NGads V620 sizes give the guest an SR-IOV VF of a Radeon PRO V620
(Navi 21, gfx1030: GC 10.3.0, PSP 11.0.7, SDMA 5.2, VCN 3.0): PCI
`1002:73ae` ("Radeon Pro V620 MxGPU", subsystem `1002:0e34`) at
`0002:00:00.0`, BAR0 32 GB (VRAM, of which 7,568 MB belong to an NG8 VF),
BAR2 2 MB (doorbells), BAR5 1 MB (registers), reset by FLR; vfio-pci
(noiommu) takes it and resets it. The mailbox is the NV one (mxgpu_nv:
REQ_GPU_INIT_DATA, REQ_GPU_INIT_ACCESS answered at once), the PF2VF block sits
at VRAM 0x10000 (feature flags 0x69: no GIM_LOAD_UCODES; register access
flags 7: IH through PSP, MMHUB and GC through the RLC).

No Linux driver brings GFX up on these hosts. amdgpu (in-tree, Linux 7.0, and
AMD's amdgpu-dkms 7.2.3; only an instrument) gets through the mailbox, IP
discovery and the PSP ring, and then the host's PSP refuses every image the
guest loads with LOAD_IP_FW:

| sessions (`rdna-run/v620-s1` .. `s3`) | size | refused |
|---|---|---|
| linux-firmware af1629cc (AMD's 31.70.1 `sienna_cichlid_*` are the same bytes) | NG8 (two sessions), NG32 | SDMA0, status 0xFFFF0007 |
| the same with SDMA and VCN masked off (`ip_block_mask=0xfffffe7f`) | NG8, NG32 | CP_CE, 0xFFFF0007 |
| CP images at linux-firmware 2023-09, 2022-07, 2021-08 | NG8 | CP_CE, 0xFFFF0007 |
| AMD's `sienna_cichlid_cap.bin` (31.70.1) | NG8 | CAP, 0x80000101 |
| every load skipped (amdgpu-dkms patched to skip LOAD_IP_FW on MP0 11.0.7) | NG8 | none; then "rlc autoload: gc ucode autoload timeout": the host has not loaded the CP for the VF |

Microsoft documents only Windows drivers (AMD Software: Cloud Edition) for
NGads V620; its Linux guide covers the V710 alone. Without CP firmware the
host takes, no driver on the VF can run a kernel, TIE's included, so TIE's
driver has no V620 family adapter and there is no llama.cpp bar on Azure.
What a V620 adapter needs once a host takes the firmware (or on a V620 or
RX 6800-class board outside Azure): the NV mailbox and PF2VF as the V710
driver has them, PSP v11's SR-IOV ring (C2PMSG_101..103, as v13's) with
LOAD_IP_FW for CE, PFP, ME, MEC (and its jump table), RLCG for the GC
registers, gfx10's KIQ mapping the compute queue (MQD v10; no MES on
gfx10.3), VMID 0's page table for a cached view of VRAM as the V710's shim
makes, and the PM4 encoder as it is. The kernels are ready for it: the gfx10
pack (docs/GPU-OPS.md, "The gfx10 and gfx12 packs").
