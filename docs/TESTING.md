# Testing

The tests compare the engines with each other: ARM exact mode against the x86 engine byte for byte, and ARM fast mode against exact mode. Comparisons against Python and PyTorch references are upstream's and are documented upstream.

Needed: `python3` and `numpy`; Go for the front-end tests; on x86-64, `aarch64-linux-gnu-` binutils and `qemu-aarch64` for the A64 targets (see [USAGE.md](USAGE.md#requirements)).

What has been run on which hardware: [VERIFICATION.md](VERIFICATION.md).

## A64 targets

Run as `make <target>`. On x86-64 they run the A64 binaries under `qemu-aarch64` and record the x86 references first.

| Target | Covers |
|---|---|
| `test-kernels-a64` | exact mode kernels, byte comparison with the x86 engine |
| `test-e2e-a64` | exact mode, whole binary, byte comparison with the x86 engine |
| `test-fast-a64` | fast kernels against the exact one |
| `test-rt-a64` | every selectable kernel and the startup table |
| `test-cpu-line` | the startup line of both engines ([USAGE.md](USAGE.md#the-cpu-line)) against one grammar: the table's chips, unknown ones and the i8mm fallback through `--midr` (and `qemu-aarch64 -cpu neoverse-n1`), the exact build, x86 maker, model and features against `/proc/cpuinfo`, `--kernel avx2` / `vnni` (and `vnni` on a CPU without it, under `qemu-x86_64 -cpu Haswell-noTSX`), `--cpu-info`, the line's kernels on the statistics line |
| `test-tie-chip` | `scripts/tie chip` and `scripts/tie chip --bench` on a small GGUF file, and the compiled `tie chip` the same way: the x86 engine natively, the ARM64 one under `A64_RUN` |
| `test-numa-a64` | the NUMA placement of the weights |
| `test-rss-a64` | one copy of the weights in memory, whatever the kernel |
| `test-cpus-a64` | the usable-CPU rule and quota parsing |
| `test-tune-a64` | the tunable build's configurations (see [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Tunable build") |
| `test-repack-e2e-a64` | the interleaved repack on the e2e matrix (see [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Interleaved repack") |
| `test-tp-stress-a64-all` | the thread pool |
| `test-worker-a64` | the worker protocol, with the scoring requests (`SCORE`, log-probabilities and logit bias of `GENERATE`) against the CLI's logits |
| `test-batch-a64` | batched decode (`--batch B`) against single runs of each sequence, and prompts read in chunks against one token at a time (fast build) |
| `test-slots-a64` | worker slots (`--slots N`): requests sent side by side, together and staggered, against the same requests one at a time (TOKEN and LOGPROBS bytes, stop, counts); SCORE and POINT in slots beside generating ones against the same requests on a worker without slots (SCORED and HIDDEN bytes, DONE counts); CANCEL of one slot during its prompt, while it generates and during a SCORE or POINT; busy slot, slot out of range, EOF; one slot for Q4 and Qwen3.5 models; the fast build with `il8mmla`, and `--exact` and `--fast` with the default kernel |
| `test-slots-x86` | the same against the x86 engine (default build), with prompts and replies past 512 positions, 16 slots at once, joins while others read long prompts, SCORE and POINT on a slot other than 0, a fuzz pass of frames for random slots; `REAL_MODEL=` adds a real Qwen3 model |
| `test-server` | the HTTP front end with the A64 engine |
| `test-jgram-a64` | structured output: the ARM grammar code (`aarch64/jgram.s`) against the reference model, as `test-jgram-x86` |
| `fuzz-jgram-a64` | the ARM grammar code fuzzed against the reference model, as `fuzz-jgram-x86` |
| `check-a64-clang` | every A64 source assembles with clang |
| `test-bigfile` | a model file larger than 4 GiB (sparse) on the x86 engine, exact mode and every fast kernel |
| `test-export` | the exporter on fabricated single-file and sharded checkpoints, byte-identical to upstream's exporter (Qwen3 and Qwen3.5); a shallow clone fetches its history first |

## ARMv8.0 build

These targets build the `A64_PORTABLE=1` engine in `build/portable` (`PORTABLE_BUILD`) and, on x86-64, run it under `qemu-aarch64 -cpu cortex-a72` (`PORTABLE_RUN`): that CPU model has neither dotprod nor LSE, so an instruction of a later architecture ends the process with SIGILL. On an aarch64 host they run natively.

| Target | Covers |
|---|---|
| `test-portable-a64` | both builds on Q8_0, Q4_0 and Q4_K models, `.asmbin` and GGUF, Qwen3-shaped and Qwen3.5-shaped (with Qwen3.5 Q4_0 slots when the Qwen3.5 fixtures are there), at one and three threads: both builds run all of them, and the exact build gives the default exact build's stdout, stderr and logits byte for byte (`PORTABLE_REF`, run under `A64_RUN`; `PORTABLE_REF=` leaves the comparison out on a CPU without dotprod). The objects of both builds hold no dotprod, i8mm or LSE instruction. Runs `test-portable-guard-a64` first |
| `test-portable-guard-a64` | `matmul.s` assembles as variants 1, 2 and 15 and refuses variants 16 and 19, the run-time selection build and a tunable build with `Q8T_R=4` |
| `test-portable-kernels-a64` | the exact kernels against the x86 recordings, byte for byte: every group of `test-kernels-a64` |
| `test-portable-e2e-a64` | the exact build on the e2e matrix, Q4 models included, byte for byte against the x86 recordings (`PORTABLE_E2E_EXACT` filters the cases) |
| `test-portable-q35-e2e-a64` | the exact build on the Qwen3.5 matrix, Q4_0 slots included, byte for byte against the x86 recordings |
| `test-portable-math-a64` | `test-math-a64` with the exact ARMv8.0 kernels |
| `test-portable-fast-a64` | the fast build gives the bytes of the default build's same variant (1, 2, 15): the kernel drivers on the recorded inputs and on random matrices, where variant 1 also equals the exact kernel (`fast_kernels.py --tuned-run`), and the engines on the e2e matrix with the Q4 models (`same_bytes.py --run-b`). The default build runs under `A64_RUN`, so this target needs a CPU or an emulator with dotprod |
| `test-portable-pool-a64` | the thread pool with LL/SC: the configurations of `test-tp-stress-a64-all`, `test-cpus-a64`, `test-worker-a64` |

Any other A64 target takes the build with `A64_PORTABLE=1 BUILD=build/portable A64_RUN="qemu-aarch64 -cpu cortex-a72"`; a fast target needs `Q8_VARIANT=15` (or `FAST_VARIANTS="1 2 15"`). `make test-a64-native` runs `test-portable-a64` (suite `portable`) and the kernels and e2e targets above (suite `portable-e2e`). `rock-4d/test.sh` runs the suites that fit on the board itself, from a golden pack recorded on x86-64.

## Bare-metal image

Needs `qemu-system-aarch64`, AArch64 UEFI firmware (`qemu-efi-aarch64`), `mtools`, `dosfstools` and `gdisk`; Go for the HTTP comparison. Each test boots the image under QEMU (emulation: behaviour, not speed). See [BAREMETAL.md](BAREMETAL.md).

| Target | Covers |
|---|---|
| `test-baremetal-console-a64` | console output of the image against the Linux binary's stdout, exact and fast builds, 1 and 4 cores, GICv2 / GICv3 / EL2; the 16550 console on a `pci-serial` card |
| `test-baremetal-server-a64` | the image's HTTP API against `server/` driving the Linux binary, request by request, `/v1/embeddings` and `/v1/rerank` included (44 requests and errors, and requests of 600 inputs and 300 documents that take two engine frames; on x86 those two with `BMX_VEC_SPLIT=--vec-split`); then the HTTP server alone (large and split bodies, parallel clients, a client that goes away, bearer token, boot and load-step figures) |
| `test-baremetal-models-a64` | Q4_K, Q4_0 and Qwen3.5 models on the image: console output, and the HTTP comparison on the Qwen3.5 model |
| `test-baremetal-load-a64` | the load step: six models (Q8_0, Q4_K, a Q4_0 embedding, Qwen3.5, a GGUF file with Q8_0 tensors and one with Q4_K and Q6_K tensors changing by layer) streamed into the layouts of the table's kernel and of three forced kernel pairs, generated bytes against the Linux binary, the file not kept in memory; a truncated file and a file that is no model give the Linux binary's error line and `[exit 2]`; an unknown kernel name is left to the engine, which gets the whole file; the prompt is one the pre-tokenizer cuts differently and one kernel set runs with `engine=--no-pretok`, so the image's default and the switch are compared with the Linux binary's |
| `test-baremetal-verify-a64` | the model check (`platform/verify.s`, `MODEL.CRC`): first the two check-file writers against each other (`scripts/test_tiecrc.py`: `scripts/tiecrc.py` and `build/tie-crc` give the same bytes); then Q8_0, Q4_K and GGUF models with their check files boot and give the Linux binary's bytes, with the table's kernels and a forced interleaved layout, at 4 KiB and 8 MiB blocks; the last 75% zeroed, one byte flipped, the check file cut short, changed or made for another model, and the model cut short each stop the boot with their own line and `[exit 2]`; no check file boots `unverified`; `verify=0` boots a damaged file unchecked; the state in `/v1/internal/boot` |
| `test-baremetal-parts-a64`, `-x86` | a model stored in parts (`platform/parts.s`, `parts.asm`), as one of 4 GiB or more is, with small parts: 2, 3 and 20 of them give the Linux binary's bytes, and a GGUF file in 3 loads through its own path (its vocabulary writes no text); each part missing, short by one byte, one too many, two swapped (of one length and of two), a byte changed in each part, no check file, a check file of the first part alone: refused, the part named; `verify=0` boots, and is refused with a part missing; `model_parts` in `/v1/internal/boot`, a receipt with the whole file's sha256 |
| `test-baremetal-bigfile-a64`, `-x86` | not in the suites: a sparse model file over 4 GiB (that of `test-bigfile`) in two parts of the real size, against the Linux binary on the small model it was made from; a byte changed in the second part. About 9 GB of disk; on x86 an 8 GiB guest |
| `test-baremetal-measured-x86` | the confidential VM image with a software TPM (swtpm): what goes into PCR 15 for a model in three parts is the whole file's SHA-256, and another when the last byte is changed, also with `MODEL.CRC` made to match; for a GGUF file it is that file's |
| `test-baremetal-echo-a64` | the model-free engine: platform, HTTP and the parallel-for pool without a model; answers larger than the TCP send buffer |
| `test-baremetal-sec-a64` | the image against a hostile peer on the wire of the TCP test (`aarch64/baremetal/tests/sec_test.py`): an empty `token=` (own boot: the API and the power routes stay closed), request paths with control characters (refused, nothing of them on the console), eight requests sent a byte at a time (reset at the 30 s read deadline), an answer taken a byte per window probe (reset after 10 s of a full send buffer, another request answered then), eight closed connections acknowledged a byte at a time (given up 10 s after the close), 76 malformed Ethernet, ARP, IPv4, ICMP, UDP and TCP frames, stray segments on an open connection, a header block larger than the receive buffer, 34 malformed requests, 54 odd JSON bodies, then a seeded fuzz pass of mutated frames, segments, requests and bodies (`BM_SEC_SECONDS`, 20; `BM_SEC_SEED`); no fault on the console and an ordinary request answered after every group |
| `test-baremetal-wx-a64` | memory protection, on a test image built with `BM_SELFTEST` (`aarch64/baremetal/tests/wx_test.py`, `platform/selftest.s`), EL1 and EL2: a store into the code and into the constants, a branch into bss, into `plat_alloc` memory and into the stack each fault at the address the case names (permission fault, write or instruction fetch); recursion on the main stack and on a second core stops in the guard page and is reported as a stack overflow; a control case reads code and constants and writes data, heap and stack without a fault. Then the image without memory protection (`selftest=no_page_tables`): refused (`[exit 3]`) without an override, served with `allow_unprotected_memory=1` or `TIE_ALLOW_UNPROTECTED_MEMORY=1` from a stand-in metadata service with a console warning and `/readyz` naming what is missing, refused when the user data has another value or no such line. `test-baremetal-wx-x86` runs the same cases on the x86 image (page faults, error codes 0x3, 0x11 and 0x2), plus `selftest=no_nx` and a CPU without NX (`-cpu max,-nx`) |
| `test-baremetal-net-a64` | the network stack's keyed numbers (`aarch64/baremetal/tests/net_test.py`): SipHash-2-4 of the 64 reference vectors printed by the test image against the script's own SipHash (which reproduces the paper's example); initial sequence numbers of 64 connections from one peer, ports in a row, all different with no constant step and every bit set in about half, and the same peer and port again a little ahead (the 4 us clock); with `RNDR` and on QEMU's Neoverse N1 model without it, where two boots must give unrelated numbers; a SYN flood: 40 handshakes nobody finishes and then a client, which must get in through a SYN cookie, made-up cookies and a cookie brought back on another port refused with RST, the peer's MSS carried in the cookie, 3000 SYNs from as many ports and then a client; the TCP per-peer cap at its default (16) and with `tcp_peer_conns=8`: one address holding 4 more than the cap gets the cap's worth answered and the other SYNs dropped without a cookie, another address answered at once, the first address answered again once one of its connections ends, and with every record held one more address gets in through a cookie; DHCP from this script as the server, where OFFERs with another xid, another `chaddr` or no server identifier get no REQUEST and an ACK or NAK from another server changes nothing; the metadata client's ARP for the gateway, where replies naming someone else as target, gratuitous ones, replies from another address or naming a group address, and replies after the real one, are not taken. `test-baremetal-net-x86` on the x86 image (`RDSEED`, and the SandyBridge model without `RDSEED` or `RDRAND`) |
| `test-baremetal-md-a64` | the bearer token from the instance metadata (`aarch64/baremetal/tests/md_test.py`): stand-ins for the AWS (IMDSv2, IMDSv1), Azure and Google metadata services on the host, reached through QEMU's user network; `TIE_TOKEN` in the user data against `token=` of `LLM.CFG`, no user data, an invalid token, a refused, silent or unreachable service, oversized, chunked, non-base64 and error answers, `metadata=off`; which token the API takes, `/healthz` open, the console line, no token on the console. Then the TCP per-peer cap from `TIE_TCP_PEER_CONNS` and `TIE_ALLOW_UNPROTECTED_TCP` in the user data and from `LLM.CFG` (invalid values included): the console line, `/readyz` and its `X-TIE-TCP-Peer-Cap` header, and what a cap of 8 and no cap do to connections held from one address |
| `test-baremetal-power-a64` | stop and reboot requests: QEMU's power button (QMP `system_powerdown`) on the ACPI event register and on a PL061 event pin, EL1 / EL2, GICv2 / GICv3, idle, at the console prompt, in the middle of an answer (cut after `stop_ms`) and with a stalled client; the sleep button; the power-off, reboot, power and event routes; the `power=` and `sleep_button=` settings; a failed start, which powers off at once, and after a minute on a machine whose ACPI tables say Google; runs `test-power-scan-a64` first |
| `test-baremetal-multi-a64` | more than one request at a time (`aarch64/baremetal/tests/multi_test.py`), the shipped image with `slots=4`, `queue=4`: eight requests (plain and streamed, sampled, history, thinking, UTF-8) one at a time, then all at once, staggered and doubled, each against its own answer alone with only `id` and `created` taken out, chunk for chunk; four streams whose first tokens all come before any end; `/healthz`, `/readyz` and `/v1/models` during a long answer (bounded latency); eleven requests at once: eight answered, three refused with 503 `queue_full` and `Retry-After`; clients gone while waiting and while running, every slot free again; a Q4_K model with one slot, its requests in turn; with the echo engine, a client that never reads (the others unaffected, it is reset after 10 s, `tcp_given_up`) and one that reads slowly (every byte). `test-baremetal-multi-x86` runs the same on the x86 image with shorter answers. Without `mkfs.fat` (a Mac with Homebrew's QEMU) the rigs boot the volume from a directory (QEMU vvfat) and Homebrew's edk2 firmware |
| `test-power-scan-a64` | the scan of the ACPI tables for the stop signal source, as a Linux program, on tables built by the test (QEMU's layouts, a Google Cloud C4A's, an AWS Graviton's two-button layout and variations); `power_test.py --table FILE` scans a real DSDT |
| `test-baremetal-big-q4k-a64` | the Qwen3-0.6B shape with Q4_K projections (424 MB) on the image |
| `test-baremetal-big-a64` | a synthetic model of Qwen3-0.6B's shape and size (644 MB) on the image |
| `test-hyperv-a64` | the Hyper-V code (VMBus, netvsc, shutdown channel, the Hyper-V source of `power.s`) linked against a hypercall entry that forwards to a model of the host (`aarch64/baremetal/tests/hv_mock.s`, `hv_test.py`): synthetic registers, channel messages, GPADLs, both ring buffers over several wraps, NVSP and RNDIS, back pressure, malformed input, stop and restart requests, in 6 host variants; then a seeded fuzz pass (`HV_FUZZ_ITERS`, default 20000, `HV_SEED`): random NVSP packets and payload offsets, completions nobody asked for, transfer-page packets with any ranges, counts, page sets and NVSP types, RNDIS messages with fields changed, shutdown-channel messages with any header and body, ring indexes outside the ring, any `pending_send_sz`, channel messages after start, and at bring-up offers no driver wants and messages nobody waits for; every 50 inputs a frame must still arrive and go out, and at the end a stop request must still reach `power_poll`; runs under `qemu-aarch64` or natively, needs no Hyper-V |
| `test-ena-a64` | the ENA driver linked against a device model (`aarch64/baremetal/tests/ena_mock.s`): admin commands, descriptors and rings checked against the reference layouts; runs under `qemu-aarch64` or natively |
| `test-fmt-a64`, `test-fmt-x86` | `platform/fmt.s` and `x86/baremetal/platform/fmt.asm` (the float32 embedding values as strconv prints them, encoding/json's float64, `server/`'s exactExp) linked into a Linux driver and compared line for line with the Go server's own output (`server/fmtref_test.go`) on edge cases and random values (`FMT_N`, default 100000 of each kind); first `scripts/gen_pow10.py --check` (the table of powers of ten). Needs Go |
| `test-vec-attack-a64`, `test-vec-attack-x86` | the images' JSON routes (`platform/` api, vec, http) linked into a Linux program (`x86/baremetal/tests/vec_attack.c`): malformed lists, answers longer than their buffer, and `VEC_ATTACK_N` random bodies, with every buffer at the edge of its memory; no QEMU |
| `test-nic-attack-x86` | what a hostile host offers: virtio's rings, and on a confidential VM the cards, ACPI tables and user data the image takes |
| `python3 scripts/check_attack_surface.py` | [ATTACK-SURFACE.md](ATTACK-SURFACE.md) against the source: every route, setting, platform file, client, download and signing job is listed with a test that exists; also the rules for workflows that can write or sign.  In CI |
| `test-chat-a64`, `test-chat-x86` | the images' chat templates (`shared/chat_rules.inc`, `aarch64/chat.inc`, `shared/chat.inc`) linked into a Linux driver, against the Go server's (`server/chat_asm_test.go`): the same prompt, segment for segment, for 60,000 random conversations over every template, the same refusals, and the same text for 5,000 random replies of gpt-oss, Muse Glimmer, Inkling 2 and Mistral. Needs Go |
| `test-baremetal-chat-a64`, `test-baremetal-chat-x86` | a small generated file of each family (Gemma 4, Muse Glimmer, gpt-oss, Inkling 2, Granite 3 and 4, Nemotron 3, Phi-4-mini, Mistral, SmolLM2, Qwen3, Qwen3.5, Qwen3.8, Qwen3-Next, Qwen3-MoE) behind the image's API and behind `server/` with the Linux binary: system messages, several turns, thinking, streaming, `json_object`; answers and token counts agree. On x86-64 the Qwen3.5 image serves the last three |
| `test-sha256-a64`, `test-sha256-x86`, `test-receipt-text-a64`, `test-receipt-text-x86`, `test-receipt-a64`, `test-receipt-x86`, `test-baremetal-receipt-a64`, `test-baremetal-receipt-x86` | replay receipts: the bare-metal SHA-256, the server with a real engine and `scripts/tie replay`, the bare-metal images against the server ([RECEIPTS.md](RECEIPTS.md#tests)) |
| `test-gpu-receipt` | the same for the NVIDIA container and the no-OS GPU image, without a GPU: the `null` family against the CPU engine, and under QEMU (root, a 1 GiB hugepage) |
| `test-gpu-fail` | the same two: a request that the GPU has no kernel for, or doesn't finish, ends in an error, without a GPU |
| `test-gpu-expert-tiles` | a prompt's chunk of 512 tokens takes tiles, not a GEMV a token, in exact and fast mode for each family with experts, as an A10G, an L4 and an L40S: the launches are counted, none runs, so it needs no GPU (`scripts/gpu/test_expert_tiles.sh`) |
| `test-gpu-prompts-dense` | fast mode on the NVIDIA engine for Qwen3, Llama, Mistral, Qwen2, Phi and Granite, without a GPU: small files' logits after prompts and a generated token, near the CPU engine's exact ones (`scripts/gpu/test_fast_dense.sh`; `CARD=l4` or `l40s`: as that card) |
| `test-gpu-gemma-kernels`, `test-gpu-gemma-server`, `test-gpu-gemma-fast`, `test-exact-gpu-prompts-gemma` | Gemma 4 on the NVIDIA engine without a GPU: its kernels on the SASS emulator, the Go server's engine, fast and exact logits of whole prompts ([GPU-OPS.md](GPU-OPS.md#gemma-4-12b-31b-26b-a4b)) |
| `test-gvnic-a64` | the gVNIC driver linked against a device model (`aarch64/baremetal/tests/gvnic_mock.s`): PCI probe and MSI-X, admin commands, descriptors and rings in all four queue formats checked against the reference layouts; a format that does not start, a reset by the host, bad completions and frames; runs under `qemu-aarch64` or natively |
| `test-baremetal-a64` | all of the above except the two models of Qwen3-0.6B's size |

The x86-64 image ([BAREMETAL-X86.md](BAREMETAL-X86.md)) needs `nasm`, `qemu-system-x86` and `ovmf` instead of the AArch64 tools:

| Target | Covers |
|---|---|
| `test-hyperv-x86` | the x86 Hyper-V code (`vmbus.asm`, `netvsc.asm`, `hv_ic.asm`, the Hyper-V side of `power.asm`) against the same host model (`x86/baremetal/tests/hv_mock.asm`, `hv_test.py --arch x86`): the mock traps the drivers' rdmsr / wrmsr and sends them to the model with the hypercalls; the checks of `test-hyperv-a64` (x86 has no SINT polling mode, so its own NVSP 1 variant) and the fuzz pass; a Linux x86-64 program, needs no Hyper-V |
| `test-hyperv-cvm-x86` | the same with the confidential VM image's objects (`BM_CVM`, dormant outside an isolated guest), plus two shutdown channels (both opened, the stop arriving on the second) and the shutdown channel rescinded after start and another offered (its relid released, the new one opened and carrying the stop) |
| `test-hyperv-tdx-x86` | those objects as an Azure guest on Intel TDX under a paravisor: the model lets the host reach only pages the image made visible, a page made visible faults at its own address, and the SynIC, posted messages and signals have to come by `TDCALL`, not through the paravisor |
| `test-baremetal-azure-x86` | the confidential VM image under QEMU with a vTPM like that of Azure's Intel TDX machines (the TCG reference TPM with an HCL report made anew when read) and a stand-in for the host's quoting service (`image_azure_qemu_test.go`): its evidence passes `tie`'s checks; five requests are answered in the order they came while chats go on; an old HCL report is read again; a host that answers late, in pieces, with 429 once, with something else, or not at all |
| `test-baremetal-nitro-x86` | the no-OS GPU image's attestation on AWS under QEMU: its platform with a test engine, and a stand-in for NitroTPM (the TCG reference TPM, AWS's command, a test root). Evidence and receipts pass the verifier; a changed image, model, GPU firmware or `LLM.CFG` fails ([ATTESTATION.md](ATTESTATION.md#on-awss-gpu-instances)) |
| `test-baremetal-tdx-x86` | the confidential VM image's Intel TDX paths without a paravisor, with stand-ins for the TDX module, the host and the firmware ([BAREMETAL-X86.md](BAREMETAL-X86.md#intel-tdx-on-google-cloud)) |
| `test-baremetal-cvm-x86` | the confidential VM image under QEMU: `token=` in `LLM.CFG` stops the boot before boot services end; without it the echo answer |
| `test-baremetal-boot-x86` | `BOOTX64.EFI` with the model-free engine under QEMU (q35, OVMF): 1, 2 and 4 cores started into the pool, `x2apic=1` (skipped where the CPU has no x2APIC), a payload read whole, 5 GiB of RAM, `clock=` overrides and the clock references compared with `trace=1`, `max_tokens`, server mode falling back to the console prompt with a typed line and Ctrl-D; DHCP under QEMU's user network (transitional and modern-only virtio-net); ARP and echo requests from a peer on a QEMU socket network (four sizes, a broken checksum, ARP for another address); serial console checked line by line, no exception, the machine powers itself off |
| `test-clock-x86` | which figure for the TSC's frequency the image uses (`clock_pick.asm`), linked into a Linux driver: the figures that machines of Google Cloud, AWS and Azure and an emulator printed, claims that are wrong, and measurements that disagree |
| `test-baremetal-load-x86` | the load step of the x86 image (`engine_load` on a GGUF file): three files with the types of a Q4_K_M file, an untied head and one type per projection, in exact mode, `--fast-prompt` and `--fast-native`, against the Linux binary's bytes; nothing of the file in memory beside the image, the load step's peak within 64 MiB of what it keeps; a truncated file, a file that is no model, every file `gen_gguf.py` lists as bad, and too little memory for the weights or for the KV cache, each with its line and `[exit 2]` |
| `test-baremetal-verify-x86` | the model check of the x86 image (`verify.asm`), the cases of `test-baremetal-verify-a64`; an `.asmbin` file is read whole in order, so the zeroed tail is refused at the first block that differs; then the same cases on a GGUF file, read tensor by tensor (so is `test-baremetal-parts-x86`) |
| `test-baremetal-gguf-x86` | GGUF files through the x86 image against `build/asm-llm`'s console bytes: one with the tensor types of a Q4_K_M file, an untied one and an F32 one (generated, `aarch64/tests/gen_gguf.py`) |
| `test-baremetal-q35-x86` | the Qwen3.5 image (`BMX_ENGINE=asmllm-qwen35`, the engine's `QWEN35` build) against `build/asm-llm-qwen35`'s console bytes: a v3 `.asmbin`, a Qwen3.5 GGUF file and one with the types of a Q4_K_M file |

## GGUF targets

| Target | Covers |
|---|---|
| `test-gguf-a64` | generated GGUF files (`aarch64/tests/gen_gguf.py`), Qwen3-shaped and Qwen3.5-shaped: the engine prints for the GGUF what it prints for the `.asmbin` that `scripts/gguf_to_asmbin.py` makes of it (stdout with token ids, stderr, all logits). Exact build and fast build with every kernel, several prompts and thread counts: a Q8_0 file, a file with Q4_K projections, a file of Q6_K tensors, two Qwen3.5 files (`ssm_alpha` / `ssm_beta` Q8_0 and F32). One prompt, exact build and two kernels of the fast build: eight files of the types converted at load (Q5_K, Q3_K, Q2_K, F32, F16, BF16, each alone and mixed; one Qwen3.5-shaped). Two files whose types in the engine change from layer to layer (as Q4_K_M and Q4_K_S files) against the numpy forward pass of `scripts/gguf_ref.py --act-quant`, with each build's KV cache (`--kv f16` for the fast build). Four Qwen3.5-shaped files with Q4_K matrices, which have no `.asmbin` (all projections Q4_K; as a Q4_K_M file; one type per tensor kind; W_proj split two and three ways, ffn_gate and ffn_up of two types), against the Qwen3.5 forward pass of the same script: five prompts of 1 to 8 tokens, exact build, fast build and fast build with the interleaved kernels, all within 5% of the logit spread and at least three within 1e-5 (a rounding that falls the other way stays in the recurrent state, so the longer prompts are not held to the tight bound). Three files with the chat templates of Unsloth's Qwen3 files and of ggml-org's Qwen3-0.6B files: accepted, with the output of the file that has Qwen's template. A SmolLM2-shaped and a Granite-shaped file (`synth-sm1`, `synth-gr1`: the real files' templates, a vocabulary in which every piece of eight short texts is one token, Granite with a vocabulary of 4099 and scales that make the logits show each of them) through `arch_test.py --synth`, as in `test-arch-tok-a64`. Untied LM heads (`output.weight`): a random Q8_0 head, a Q6_K head beside Q4_K_M types and a head on rows of 25,600 values against the numpy forward pass, and the first and last against the `.asmbin` with the head at offset 112; the embedding's bytes as the head gives the output of the file without it. Rows longer than 16,384 values (hidden 18,944 and 25,600, `n_heads * head_dim` 17,408, Q4_K and Q6_K among them): against the `.asmbin`, the prompt read in chunks gives the tokens and logits of one token at a time, and `--batch 3` with `il8mmla` decodes each sequence as its single run (the Q8_0 file; `--batch` refuses Q4_K). Twenty-five broken files and nine broken SmolLM2 / Granite files, each refused with its line and exit status 2. Runs `test-gguf-quant` first |
| `test-tie` | `scripts/tie check` on the generated files (`scripts/test_tie.py`, x86 engine): the stock-shaped files pass with their template named; wrong architecture, version, special-token ids, missing keys and K types on short rows refused with their reason; a Q4_0 tensor refused with the requantize advice, an IQ4_XS one naming the tensor; a 4 GiB file refused for the bare-metal image only; a template that is not known but renders as a known one in all 78 test cases is replaced by the known text, the tensor table and data unchanged, the engine (which refuses the original) giving the original file's stdout and logits on the rewritten file; a template that renders otherwise refused, accepted with `--template-as qwen3` and recorded as approved; the compiled `tie check` and `tie raw-memory` print the same of every generated file, byte for byte, or refuse one that the script takes by accident. jinja2 for the template cases (SKIP without it) |
| `test-tie-build` | `scripts/tie build` and the compiled `tie build` side by side (`scripts/dist/test_tie_build.py`; Docker with buildx, a clean checkout): two small models, one with an unknown chat template, `--eval`, a notice and `--raw`, one with `--attest`, and one for `--gpu nvidia-linux --form container`. The images have the same files (bytes, mode, owner), settings and labels, the disks the same files, `BUILD.JSON` the same bytes but for the command; `tie build`'s image serves, `tie verify --url` and `--image --rerun` pass, and its disks boot under QEMU and answer as the script's do |
| `go test ./internal/imagebuild ./cmd/tie` (in `server/`) | the rules in the program against the engine's sources and `scripts/tie`, the licence files against `licenses.sh`, the disk against `mkimage.sh`, `fsck.fat` and `sgdisk`; `check`, `raw-memory`, `build` and `verify` against `scripts/tie`: the same output and exit status; damaged and hostile model files, a registry that hands out other bytes, `--push` with a login |
| `test-hostile-files` | the changed model files that once crashed or hung a CPU engine (`tests/hostile`), with an unmapped page behind every block of memory (`scripts/guard_run.c`) |
| `fuzz-files [FUZZ_FILES_SECONDS=600] [FUZZ_FILES_SEED=1]` | those, then generated GGUF files of every family (`scripts/fuzz_gguf.py`) and `.asmbin` files of versions 1 to 4 (`scripts/fuzz_asmbin.py`) with several changes at once, on this machine's CPU engines, x86-64 or ARM64. Each file is refused with a line or runs. What fails is kept in `build/fuzz-files`: put it into `tests/hostile` with the fix, and run it again with `--replay`. Every night with another seed |
| `test-gpu-hostile-files [HOSTILE_SECONDS=0] [HOSTILE_PART=files]` | the GPU containers' engine without a GPU, on files of every GPU family whose tensors, keys or tables contradict each other (`scripts/gpu/test_hostile_files.py`), under the same guard. The loader is the one of the no-OS GPU images. For the mixtures of experts, gpt-oss, Gemma 4, the models with Mamba-2 layers and Qwen4, `tieops` on the tracing driver, which records a prompt and a decode step. No kernel runs. `HOSTILE_PART=null` or `trace` is one of the two. Changes at random (`HOSTILE_SECONDS` for each file) are the nightly run's |
| `test-gpu-hostile-nv` | the same files on the ARM64 engine for NVIDIA's driver, against the model of a DGX Spark's driver. On a card, after a change to the loader: `sh scripts/gpu/card_families.sh DIR [MODEL.gguf ...]` loads a small file of every family, then the models given, and compares exact logits with the CPU engine's |
| `test-gguf-faults [FAULT_FILES="file ..."]` | both GGUF loaders against each other (`scripts/test_gguf_faults.py`) on every generated file with one fault: a key left out, of another type or with another number, another architecture, a tensor left out, twice, of another type or shape, or past the end. The same line, or the same six tokens and logits in exact mode; no crash. What differs on purpose is listed in the script. An hour or more, most of it the other architecture under emulation; in two halves it takes minutes: `gguf-faults-x86` on x86-64, then `test-gguf-faults-a64` on ARM64 with the file that it wrote |
| `test-gguf-quant` | no engine: the conversions of `scripts/gguf_to_asmbin.py` on random blocks of every type. Decoded weights against the `gguf` Python package's dequantizers (SKIP without the package), the Q8_0 rows within half a step of the decoded weights, F32 rows equal to the bytes of `scripts/export_weights.py` |
| `test-gguf-real-a64 GGUF=file [GGUF_ASMBIN=export]` | the same on a real file, one kernel per build; with the project's export of the same model, that the tokenizer tables built from the GGUF are byte-identical with the export's and the prompts get the same ids |
| `test-arch-a64 ARCH_GGUF="file ..." [ARCH_TEST_FLAGS=...]` | real Llama 3.x, SmolLM2, Qwen2 / Qwen2.5, Qwen3, Granite 3.x and Phi-4-mini GGUF files (`aarch64/tests/arch_test.py`), exact and fast build, against `scripts/arch_ref.py`, a numpy reference written apart from the engine: raw-text token ids on six texts (numbers, punctuation, whitespace runs, contractions, non-ASCII letters, code) from the file's vocabulary, merges and pre-tokenizer; the chat prompt's ids against the file's own `tokenizer.chat_template` rendered with jinja2 in Hugging Face's environment (any jinja2 from 2.10; a Qwen3 file with `enable_thinking` false, as the engine's chat without `--think`; SKIP without jinja2); `--dump-logits` of the chat prompt against a float64 forward pass from the GGUF tensors, matmul inputs rounded to Q8_0 (same top token, KL at most 5e-3); a greedy answer containing "Paris"; the worker's READY frame (the template's kind, its special-token ids and end-of-turn ids as the vocabulary has them; a Qwen3 file: the 36-byte frame, its vocabulary size and end-of-turn ids). `ARCH_TEST_FLAGS`: `-t N`, `--quick` (two texts), `--gen-n N` (answer length, default 96: a DeepSeek-R1 distill thinks first) |
| `test-spm-a64 [SPM_VOCAB=file]` | the SentencePiece tokenizer (Mistral v0.3, `aarch64/tests/spm_test.py`), exact and fast build, on small llama files with a made-up vocabulary and, with `SPM_VOCAB`, a real file's vocabulary (its first megabytes are enough), against `scripts/arch_ref.py`: raw prompt ids (hand-written texts, random texts, a long one), chat prompt ids against the file's template (jinja2), READY, logits, the written bytes of a fixed answer, refusals |
| `test-arch-tok-a64 ARCH_TOK="file ..."` | SmolLM2 and Granite without their weights (only the file's key / value table is read; its first megabytes will do): `gen_gguf.py --tokenizer-from` makes a small random model with the file's vocabulary, merges, chat template and scales, and `arch_test.py --synth` checks it, exact and fast build: READY; raw-text ids of 109 texts (the six above, ten for the digit split and bytes the vocabulary lacks, the 93 cases of `pretok_test.py`) against `scripts/arch_ref.py`, which is itself checked against Hugging Face `tokenizers` (SKIP without the package); the chat prompt against jinja2; logits of the chat prompt and of a raw prompt on three threads within 2% of the reference's spread; on a binary with `--slots`, two sampled requests with LOGPROBS side by side against the same requests alone, and the first token's log-probability against the reference |
| `test-phi3-a64 [PHI3_VOCAB=file]` | Phi-4-mini's architecture on generated GGUF files (`aarch64/tests/phi3_test.py`), exact and fast build, against `scripts/arch_ref.py`: the READY frame (kind 10, special-token and end-of-turn ids, the context capped at the original one), `--dump-logits` of a 24-token prompt (same top token, KL at most 1e-3) and six greedy tokens against the reference's next token, the same prompt twice through the worker with `--slots 2` (side by side where READY grants two slots: the CLI's tokens, LOGPROBS within 0.05 of the reference), on a Q8_0 file with partial RoPE, LongRoPE factors and the attention factor and on a file with Q4_K fused matrices, Q6_K `ffn_down` and an untied head; chat and raw-text ids; twelve broken files refused with their line. `PHI3_VOCAB` (a Phi-4-mini GGUF file or its first megabytes) adds a small model with the real vocabulary: hand-written texts, twelve random texts of 800 characters and `scripts/eval_texts` against the reference tokenizer, and the reference against Hugging Face `tokenizers` (SKIP without it) |
| `test-gemma-a64` | Gemma 4 on generated GGUF files (`aarch64/tests/gemma_test.py`), exact and fast build and the run-time build with `--fast-native`, against a NumPy forward pass of llama.cpp's `gemma4` graph (with and without its 8-bit rounding of matmul inputs): raw and chat token ids against a reference tokenizer (BPE by merge rank, newline runs, byte fallback); `--dump-all-logits` of 24 and 1,100 positions (past the sliding window and one attention chunk), mean, median and 95th-percentile KL within the reference's own rounding noise and the same top token where the reference has a clear lead, on a Q8_0 file with sliding-window and global layers and softcapping and on three of Q4_K, Q5_K and Q6_K matrices (one with a Q4_K embedding, one with a Q4_K_M file's Q6_K attn_v and ffn_down beside Q4_K, whose `--fast-native` copies generate); on files with E2B's and E4B's per-layer embeddings and shared KV layers (global KV rows wider than the sliding ones, layers of two feed-forward widths) and with 26B-A4B's experts beside the dense feed-forward (F32 router, per-expert scales), each also with K-quant matrices and experts; the same bytes at 1 and 3 threads and from every exact binary; prompts read in chunks (1 and 3 threads) against one token at a time; per-layer embeddings, experts and shared KV layers of shapes the engine does not run, missing keys and tensors, wrong shapes and `--kv q8` refused with their line |
| `test-muse-a64` | Muse Glimmer on generated GGUF files (`aarch64/tests/muse_test.py`), exact and fast build and the run-time build with `--fast-native`, against a NumPy forward pass of llama.cpp's `muse-glimmer` graph (sliding-window layers and full ones without RoPE, the gate on the attention's output, the after-norms' epsilon, the logit scale and cap): raw and chat token ids against the o200k reference tokenizer and the file's template rendered by jinja2, also with special tokens and turns written into the messages; `--dump-all-logits` of 24 and 700 positions within the reference's rounding noise on Q8_0, Q4_K and mixed files, one with the real file's 16 query heads to a KV head; the same bytes at 1 and 3 threads and from every exact binary; prompts read in chunks against one token at a time; broken files refused with their line. The script's `--vocab-from REAL.gguf` adds the real file's vocabulary, merges and template |
| `test-gptoss-a64` | gpt-oss on generated GGUF files (`aarch64/tests/gptoss_test.py`), exact and fast build and the run-time build with `--fast-native`, against a NumPy forward pass of llama.cpp's `openai-moe` graph (sinks, YaRN, sliding-window and full layers, softmax-weighted top-k routing, `swiglu_oai`, MXFP4 experts): raw and chat token ids (the harmony template with the date `TIE_DATE` gives) against the o200k reference tokenizer; `--dump-all-logits` of 24 and 700 positions within the reference's rounding noise; a second file with subnormal MXFP4 scales, zero blocks and experts of width 96 (no whole group of four blocks); the same bytes at 1 and 3 threads and from every exact binary; prompts read in chunks against one token at a time; broken files refused with their line. The script's `--vocab-from REAL.gguf` adds the real file's vocabulary, merges and template |
| `test-inkling-a64` | Inkling 2 on generated GGUF files (`aarch64/tests/inkling_test.py`), exact, run-time and fast build and the run-time build with `--fast-native`, against a NumPy forward pass of llama.cpp's `inkling2_loop` graph (the loop with its messages and control matrices, attention residuals, convolutions, clips, the bias by distance, sinks, NVFP4 experts): raw and chat token ids against the o200k reference tokenizer and the file's template rendered by jinja2; every logit of a small model within 1e-3 of the reference (0.3 in fast mode), and of larger random ones within its rounding noise, one of them with all of NVFP4's scales; the same bytes at 1 and 3 threads and from every exact binary; prompts of up to 600 tokens read in chunks against one token at a time, also with `--kv f16`; 18 broken files refused with their line. `test-inkling-x86`: the x86 engine, both kernels; `test-inkling-cross`: x86 and ARM64, byte for byte |
| `test-server-arch-a64 ARCH_GGUF="file ..."` | the Go server with real Llama 3.x, Qwen2 / Qwen2.5 and Phi-4-mini GGUF files and the A64 engine (`server/arch_integration_test.go`): "What is the capital of France?" through `/v1/chat/completions` gives the CLI's answer (which must contain "Paris"), its prompt and generated token counts and `finish_reason` `stop`; `/v1/models` names the file; then streaming with two slots and a `stop` of the template's end-of-turn texts. Prompt rendering per template kind, READY parsing and a fake engine for every kind are in `go test` (`make test-server`) |
| `test-server-arch-x86 ARCH_GGUF="file ..."` | the same with the x86 engine (default build), natively |
| `test-quality [LLAMA_PERPLEXITY=bin]` | `scripts/quality/quality.py` (the comparison with llama.cpp, [below](#quality-against-llamacpp)) without llama.cpp: its reader and writer of llama.cpp's logits file, its statistics against the formulas written out, the engine's ln p of every scored token (one process per chunk, second half of each chunk) against the numpy forward pass of `scripts/gguf_ref.py --act-quant` on a Q8_0 file and on a file whose types change by layer, fast and exact build; a whole run with a stand-in for `llama-perplexity` made of the same numpy pass; a run that its budget cuts. With `LLAMA_PERPLEXITY=` a built `llama-perplexity` runs on the generated Q8_0 file too, and its own `--kl-divergence` comparison must agree with the script's numbers |
| `scripts/gguf_ref.py --gguf file --bin engine [--run ...] [--also-file]` | not a make target: the engine's logits for a GGUF file against a numpy forward pass on the weights the loader makes from it (needed for a Q4_K_M file, which has no `.asmbin` form); `--also-file` adds the distance between the file's own values of the converted tensors and the Q8_0 ones; `--act-quant` makes the reference round matmul inputs as the engine does, which on the generated files brings the agreement from percents of the logit spread to a few thousandths (1.3e-7 on the files where no 8-bit rounding falls the other way; the reference's products are float64) (on the real Q4_K_M file it stays at 1.4%); `--kv f16|f32` is passed to the engine, and with f16 the reference rounds each K and V row to 16 bits as the cache stores it |

| `scripts/gguf_ref.py --gguf file --bin engine [--run ...] [--also-file]` | not a make target: the engine's logits for a GGUF file against a numpy forward pass on the weights the loader makes from it (needed for a Q4_K_M file, which has no `.asmbin` form); `--also-file` adds the distance between the file's own values of the converted tensors and the Q8_0 ones; `--act-quant` makes the reference round matmul inputs as the engine does, which on the generated files brings the agreement from percents of the logit spread to a few thousandths (1.3e-7 on the files where no 8-bit rounding falls the other way; the reference's products are float64) (on the real Q4_K_M file it stays at 1.4%); `--kv f16|f32` is passed to the engine, and with f16 the reference rounds each K and V row to 16 bits as the cache stores it; a Qwen3.5 file runs through the Qwen3.5 forward pass; `--tokens` may be given several times, with `--tight` and `--min-tight` for how many of the prompts must agree closely |

The chat template the generated files carry is `aarch64/tests/qwen3_chat_template.jinja`: Qwen's template, copied unchanged from the stock Qwen3-0.6B GGUF (Qwen/Qwen3-0.6B-GGUF, Apache License 2.0). The Qwen3.5-shaped files carry `aarch64/tests/qwen35_chat_template.jinja`, copied unchanged from Unsloth's Qwen3.5-2B GGUF (Apache License 2.0). `aarch64/tests/qwen3_chat_template_unsloth_a.jinja` and `_b.jinja` are the templates of Unsloth's Qwen3-1.7B and Qwen3-0.6B GGUF files, copied unchanged (Apache License 2.0). `aarch64/tests/qwen3_chat_template_hf.jinja` is the template of ggml-org's Qwen3-0.6B-GGUF files (Apache License 2.0), taken from the `chat_template` field the Hugging Face API reports for that repository: 4168 bytes with the FNV-1a hash the loader holds. The engine holds only its hash; the test files need the text to be accepted.

| Target | Covers |
|---|---|
| `test-pretok-a64 [PRETOK_GGUF=file] [PRETOK_GGUF35=file] [PRETOK_JSON35=tokenizer.json]` | the pre-tokenizer against the reference tokenizer (the Python package `tokenizers`; the test prints SKIP without the package), once per architecture: a Qwen3-shaped file with Qwen3's expression, a Qwen3.5-shaped file with Qwen3.5's (combining marks are letters), the latter as GGUF and as the `.asmbin` made of it. Prompt token ids of 93 hand-written cases (contractions, indentation, digits, punctuation, line ends, other scripts; decomposed accents, Devanagari, Thai, Tamil, Bengali, Arabic and Hebrew points, emoji with variation selectors, joiners and keycaps; a mark after a space, a digit, punctuation, a line end, an apostrophe) and of `scripts/eval_texts` in chunks. On the hand-written cases also the default (the reference's ids without a flag) and `--no-pretok` (the same ids from the exact and the fast build). The default files, `synth-p1.gguf` and `synth-p35.gguf`, have a vocabulary in which every piece of the 38 short cases is one token, so the ids are the cuts; the test prints how many cases the other architecture's expression would tokenize differently (31 of 93). The reference is built from the GGUF file's vocabulary and merges with the expression of its architecture. With `PRETOK_JSON35` (or `PRETOK_JSON` for Qwen3) it is a real `tokenizer.json`, used as it is, and the model file must carry its vocabulary: `aarch64/tests/gen_gguf.py --tokenizer-from REAL.gguf` makes such a small model. The real tokenizer normalizes to NFC and the engines do not: a case NFC changes is compared with the tokenizer without its normalizer, and its normalized form is added as a case for the whole tokenizer |
| `test-pretok-x86` (x86-64 host) | the same for the x86 engines, on the `.asmbin` that `scripts/gguf_to_asmbin.py` makes of each GGUF file: the default build on the Qwen3 file, `build/asm-llm-qwen35` on the Qwen3.5 file. Both suites compare with one reference, so the exact ARM64 build and the x86 engines give the same ids |
| `test-long-prompt-x86` (x86-64 host), `test-long-prompt-a64` | prompts of more bytes than the 8192-token buffer (`scripts/test_long_prompt.py`, numpy) on `long_ctx.asmbin` (context 8448): prompt token ids against a BPE in Python on the model file's own merge table (a heap, checked against the scan of `scripts/verify_ref.py`), for 9918 bytes of `scripts/eval_texts` with `--no-pretok`, with `--pretok` (Qwen3's expression with ASCII classes: the texts are ASCII) and with the chat template, and for a 9000-letter word with and without `--pretok` and after other text; the most whole pieces that fit in 8192 tokens. More than 8192 tokens (20,000 bytes, and that edge plus one piece) is refused: exit status 3, `prompt too long`, no ids. `TEST_LONG_GGUF="file.gguf ..."` adds real Llama 3.x / Qwen2 GGUF files (no generated file has these templates): raw text and the file's own chat template on 9918 bytes against `scripts/arch_ref.py` (the template rendered with jinja2), with and without `--pretok` (Qwen2), and 60,000 bytes refused raw and with the template |
| `test-cli-x86`, `test-cli-a64` | command-line errors (a missing value, an unknown option, an unexpected argument: one `error:` line, the usage text, exit status 1) and `-h` / `--help` (the usage text on stdout, exit status 0), the same on both engines (`scripts/test_inference_cli.py`; `ASMLLM_RUN` for a runner) |

## Q4 targets

Synthetic Qwen3 models with Q4_0 and Q4_K tensors; the x86 reference is the default `build/asm-llm`. The Q4 kernel vectors and Q4 models are also part of `test-kernels-a64`, `test-e2e-a64`, `test-fast-a64`, `test-rt-a64`, `test-worker-a64` and `test-export`.

| Target | Covers |
|---|---|
| `test-q4-kernels-a64` | the fast Q4 kernels against each other, the exact kernels and the error bound |
| `test-q4-e2e-a64` | `--q4-kernel` end to end, with and without the NUMA copy |
| `test-q4-rss-a64` | one copy of the Q4 weights in memory, whatever the kernel |
| `test-q4-a64` | runs the three above |
| `test-q4-plant-a64` | planted Q4 kernel bugs are caught by the suites that should catch them |
| `test-v3-cross` | the two version 3 layouts: each x86 build refuses the other layout by name, the ARM binary runs both, files that mix the layouts give one error line on every engine |

## Qwen3.5 targets

These use `.asmbin` v3 synthetic models, two of them with Q4_0 slots (flags2 EXT_QUANT: every matrix of `synth-q6-v3-q40`, a different set per layer in `synth-q4-v3-q40`); the x86 reference is `build/asm-llm-qwen35`.

| Target | Covers |
|---|---|
| `test-q35-e2e-a64` | exact mode, byte comparison |
| `test-q4-v4-a64` (part of `test-q4-a64`) | every Q4 fixture rewritten with upstream's version 4 header (mask at 120): exact and fast build print the bytes of the version 3 file; a version 4 and a version 2 file with the tied flag and a value at header offset 112 are refused with upstream's line |
| `test-q35-fast-a64` | fast mode against the recordings |
| `test-q35-rt-a64` | every kernel, with and without the NUMA copy |
| `test-q35-ref` | the engines against the numpy reference |
| `test-q35-worker-a64` | the worker protocol on a v3 model |
| `test-q35-server` | the HTTP front end on a v3 model |
| `test-q35-a64` | runs the first five |

## x86 targets

| Target | Covers |
|---|---|
| `make test-math` and `python3 scripts/test_math.py build/test_math` | math kernels |
| `make test-q4` | Q4 kernels against NumPy |
| `make test-threads-x86` | automatic thread count with the quota cap |
| `make test-worker-x86` | worker protocol with the x86 engine |
| `make test-score-cross` | the `score` and `logprobs` groups of the worker test on the exact A64 build and on the x86 engine, then a byte comparison of every SCORED and LOGPROBS payload of the two; `SCORE_Q35=1` adds the Qwen3.5 fixtures and the Qwen3.5 build |
| `make test-point-cross` | the `point` group of the worker test (hidden vectors of a POINT request: the LM head applied to them in Python against the CLI's logits) on the exact A64 build and on the x86 engines, Qwen3 and Qwen3.5 fixtures, then a byte comparison of every HIDDEN payload |
| `make test-kev-export` | the exporter's `--kev` on a fabricated Qwen3.5 checkpoint with a fabricated adapter and head: output equal to an export of the pre-merged checkpoint, the head file, the refusals; the restricted `head.pt` reader against hostile pickles (python3 + numpy, no engine) |
| `make test-gguf-x86 [GGUF_IMAGE=1] [GGUF_A64=1]` | the GGUF loader (`shared/gguf.asm`) on the generated files of `test-gguf-a64`: stdout, stderr and every position's logits equal those of the `.asmbin` that `scripts/gguf_to_asmbin.py --widen` makes of the file (default build on Qwen3 files, Qwen3.5 build on Qwen3.5 files); the Qwen3.5 files with Q4_K matrices (no `.asmbin`) against `scripts/gguf_ref.py`, and with `GGUF_A64=1` byte for byte against the ARM64 exact build (under `A64_RUN`); the bad files refused with the ARM64 engine's line, a file for the other build refused as its `.asmbin` is; the untied-head and long-row files of `test-gguf-a64` with the same checks (no `--batch` on x86); `GGUF_IMAGE=1` (gdb) also compares the image in memory with that `.asmbin`, byte for byte |
| `make test-arch-x86 ARCH_GGUF="file ..." [ARCH_TEST_FLAGS=...]` | Llama 3.x, Qwen2 / Qwen2.5, Mistral v0.3 and Phi-4-mini files (the x86 engine refuses SmolLM2 and Granite): the checks of `test-arch-a64` (`aarch64/tests/arch_test.py` against `scripts/arch_ref.py`) on the x86 default build, natively: the worker's READY frame, raw-text ids, chat prompt ids, logits of the chat prompt (same top token, KL at most 5e-3), a greedy answer containing "Paris" and whether it stopped at an end-of-turn token |
| `make test-phi3-x86 [PHI3_VOCAB=file]` | the checks of `test-phi3-a64` (`aarch64/tests/phi3_test.py`) on the x86 default build, natively |
| `make test-gemma-x86` | the checks of `test-gemma-a64` (`aarch64/tests/gemma_test.py`) on the x86 default build, natively, exact and `--fast-native` |
| `make test-gemma-cross` | x86-64 host: `test-gemma-a64`'s checks on the x86 engine and the ARM64 exact and run-time builds together (the run-time build also with `--kernel il8mmla`, the kernel Graviton4 picks, whose prompt chunks read the experts through another path); the logits, chunked prompts and thread counts byte for byte across all three; `--fast-native` on both engines (x86 also with `--kernel avx2`) byte for byte |
| `make test-muse-x86` | the checks of `test-muse-a64` on the x86 default build, natively, exact (also with `--kernel avx2`) and `--fast-native` |
| `make test-muse-cross` | x86-64 host: `test-muse-a64`'s checks on the x86 engine (also with `--kernel avx2`) and the ARM64 exact and run-time builds together (the run-time build also with `--kernel il8mmla`), byte for byte; `--fast-native` on both engines |
| `make test-gptoss-x86` | the checks of `test-gptoss-a64` on the x86 default build, natively, exact (AVX-512 VNNI where the CPU has it, and `--kernel avx2`) and `--fast-native` |
| `make test-gptoss-cross` | x86-64 host: `test-gptoss-a64`'s checks on the x86 engine (also with `--kernel avx2`) and the ARM64 exact and run-time builds together (the run-time build also with `--kernel il8mmla`, Graviton4's), byte for byte; `--fast-native` on both engines |
| `make test-spm-x86 [SPM_VOCAB=file]` | the checks of `test-spm-a64` (`aarch64/tests/spm_test.py`) on the x86 default build, natively |
| `make test-gguf-real-x86 GGUF=x.gguf [GGUF_ASMBIN=export.asmbin] [GGUF_IMAGE=1]` | the same on a real file, two prompts; with `GGUF_ASMBIN` the header and tokenizer section must equal the export's |
| `make test-server-x86` | front end with the x86 engine |
| `make test-jgram-x86`, `make test-jgram` | structured output: the grammar code (`shared/jgram.asm`; with `test-jgram` also `aarch64/jgram.s` under `A64_RUN`, byte for byte) against the reference model `scripts/jgram_ref.py`: refused schemas and their messages, every mask of random walks against the brute-force mask, finished texts against a validator; `scripts/test_jgram.py --vocab-from x.gguf` walks a real vocabulary, `--bench N` times the mask on it ([STRUCTURED.md](STRUCTURED.md#tests)) |
| `make fuzz-jgram-x86 [FUZZ_VOCAB=model.asmbin]` | the grammar code fuzzed against the reference model (`scripts/fuzz_jgram.py`): adversarial schemas at every limit and random, mutated ones; the same answers, every compile under 50 ms, no hang or crash, walks against the brute-force mask, peak memory under 96 MiB; with `FUZZ_VOCAB` the costliest masks under 50 ms on that vocabulary ([STRUCTURED.md](STRUCTURED.md#tests)) |
| `make test-structured REAL_MODEL=x` | structured output on a real Qwen3 model through the Go front end: invoice and claim extraction, greedy and sampled, plain and streamed, refused schemas, the same replies at 1 and 4 threads; `STRUCTURED_OUT=file` writes their hashes; `make test-structured-perf` times the engine with and without a schema |
| `make test-q35-worker-x86` | worker protocol with the Qwen3.5 build and a v3 model |
| `make test-q35-server-x86` | front end with the Qwen3.5 build and a v3 model |
| `make export-check` | `qwen3-8b-check` (upstream's Qwen3-8B shape, stride and untied-head size contract, no weights) and upstream's exporter test on fabricated checkpoints (`scripts/test_export.py --engine`): shards, atomic output, refused checkpoints, an untied lm_head (header, its rows, the engine's first-position logits against a numpy pass); here it also runs the Q4 and Qwen3.5 parts without the reference exporters |
| `python3 scripts/test_model_check.py` | upstream's load checks: every damaged header or tokenizer table refused with its line, exit status 2 |
| `python3 scripts/test_cpu_check.py [binary]` | upstream's CPU feature check under `qemu-x86_64` CPU models, default and `AVX1=1` build |
| `make isa-check AVX1=1`, `make BUILD=build-sse2 SSE2=1 isa-check` | upstream's scan of the `AVX1=1` binaries and the `SSE2=1` kernel for instructions outside the baseline |

On every push and pull request, `.github/workflows/worker.yml` runs `test-worker-x86`, `test-q35-worker-x86`, `test-export` and `test-receipt-x86` on an x86-64 runner and `test-worker-a64`, `test-q35-worker-a64` and `test-receipt-a64` on an arm64 runner. `.github/workflows/models.yml` runs the model-family suites on generated files: `test-phi3`, `test-granite`, `test-gemma`, `test-gptoss`, `test-spm`, `test-pretok` and `test-cpu-line` on both runners (the ARM64 builds natively on arm64), `test-moe-a64` on arm64, `test-granite-cross` and `test-gptoss-cross` on x86-64, and `test-gemma-cross` nightly and by hand. `suites.yml` runs `golden-pack` on x86-64, `test-a64-native` with it on arm64, and the x86 suites that nothing else runs: by hand, once for each batch of branches, and on pull requests to main. `nightly.yml` runs the slow ones on main (`test-arch-parity`, `test-fast-e2e-x86`, `test-fast-prompt-x86`, `test-fast-native-x86`, `test-tie-chip`, `test-gpu-kq128`, `test-quality`, `test-tp-stress-plant-all`, `test-gguf-faults` in its two halves, and under qemu the checks of `test-rt-sel-a64` and `test-numa-sel-a64` that a real ARM machine skips) when main has changed since the last green night.  It also runs random input for a fixed time: every Go fuzz target (`scripts/ci/fuzz.sh SECONDS`) and `test-vec-attack-x86` with a new seed. No workflow runs the tests on real model files (`make test-real-models`, before a release).

## USB sticks

What `buildusb-writeusb.sh` makes ([USB.md](USB.md)) and the UEFI loader of
the bare-metal OS:

| Test | Covers |
|---|---|
| `bash scripts/test_buildusb.sh` | the writer's refusals and write path against stand-in disks only (fake `lsblk`, `findmnt`, sysfs, `diskutil`; regular files as disks): on Linux an internal disk, a USB disk over 64 GB, a partition, a disk whose sysfs path is not on USB, a disk behind `/home`, one smaller than the image, a drive name that is a path, several USB disks and no name, a wrong confirmation (nothing written), a written stick (partitions unmounted, the image read back) and the only USB disk taken without a name; on macOS the internal disk, a partition, over 64 GB, Thunderbolt, a virtual disk, the external disk behind `/`'s APFS container, several disks, a wrong confirmation, the raw node written; no other stand-in disk touched |
| `python3 scripts/test_uefi_q4.py --loader B --kernel K --ovmf-code C --ovmf-vars V` | the UEFI loader under OVMF: v2 Q8_0, v4 Q4_0 and Q4_K models reach the kernel's prompt; a partial QKV mask, a reserved mask bit, Q4 without fp16 scales and the Q1 flag (`HDR_FLAG_Q1`, upstream's Q1_0 files: no Q1 kernel here) refused before the model is read |
| `python3 scripts/test_uefi_retry.py` | the loader frees the kernel's fixed range before it fails, so the firmware's next try fails the same way (needs an OVMF that tries a failed boot option again: edk2 2025.11, `ubuntu-latest`'s; 2024.02's goes to the shell after one try) |
| `python3 scripts/test_mkuefi_img.py` | the UEFI disk is published whole or not at all (atomic replace, modes kept) |
| `make os UEFI_TP_SELFTEST=1` and its OVMF boot (CI) | the thread pool's run callback on the kernel the loader starts |
| `scripts/test_qemu_boot.py banner --uefi-disk IMG` | a stick image (the UEFI disk, or the hybrid ISO as `dd` writes it) booted under OVMF to the banner and the `asm-llm>` prompt; `gen` with an image built with the gen cmdline |
| `sh scripts/test_usb_images.sh [x86] [arm64]` | the `x86` and `arm64` sticks, built with a synthetic model (`make synth-models`) and an `LLM.CFG` with a prompt, booted from NVMe under OVMF / AAVMF (TCG): the prompt answered (`[done status=0`), the machine powered off |

CI runs the first five on every push and pull request (`build` job;
`test_buildusb.sh` also in the macOS job), `test_usb_images.sh` (`usb` job),
builds the `os` stick and its ISO for Qwen3-0.6B Q8_0 and boots both under
OVMF with KVM (`smoke` job), and builds the two GPU sticks with a stand-in
model and checks what is on them (`gpu.yml`, `usb` job).

Seen under QEMU (TCG, 4 vCPUs, Qwen3-0.6B Q8_0), the images exactly as
`--build-only` made them: the `os` UEFI disk and the ISO (as a disk under
OVMF, and as a CD under SeaBIOS) to the banner and prompt, and the `os` disk
with a baked prompt to a 4-token reply; the `x86` image under OVMF and the
`arm64` image under AAVMF, each on virtio-net: DHCP, `/readyz` "ready" and a
chat completion of 8 tokens. Not yet: a real machine booted from a real stick.

## Under emulation on x86-64

The explicit A64 targets use `aarch64-linux-gnu-` binutils (`A64_PREFIX`) and run the binaries under `qemu-aarch64 -cpu max` (`A64_RUN`). Each test target records the x86 references it needs before comparing.

`test-rss-a64` and `test-q4-rss-a64` read the resident size of the engine (under emulation: of the qemu process) and require it to be the same for every kernel and with the NUMA placement on and off: one copy of the weights. The fixture is made by:

```bash
python3 aarch64/tests/gen_synth_model.py --out build/golden-rss --shapes rss --fp16-only
```

## Natively on an aarch64 host

The references can only be recorded on x86-64, so record them there and copy the tarball over:

```bash
make golden-pack                                          # x86-64: -> build/golden-a64.tar.gz
make test-a64-native GOLDEN=/path/to/golden-a64.tar.gz    # aarch64: every a64 suite, one PASS/FAIL/SKIP line each
```

`test-a64-native` unpacks the tarball into `build/golden-native/`, records nothing, and exits non-zero if any suite fails. Logs are in `build/native-logs/`. `NATIVE_SUITES="e2e rt"` runs a subset.

Suites it runs:

| Suite | Condition |
|---|---|
| `test-kernels-a64`, `test-cpus-a64`, `test-e2e-a64`, `test-fast-a64`, `test-rt-a64`, `test-numa-a64`, `test-tune-a64`, `test-repack-e2e-a64`, `test-tp-stress-a64-all`, `test-worker-a64`, `test-rss-a64`, `test-bigfile`, `test-cli-a64` (suite name `cli`) | always |
| `test-q4-a64` (suite name `q4`) | fails with a tarball that has no Q4 models |
| `test-server` | if Go is installed |
| `test-gguf-a64`, `test-pretok-a64` (suite names `gguf`, `pretok`) | if numpy is installed; the files are generated on the host, nothing of the tarball is used. `pretok` prints SKIP without the Python package `tokenizers` |
| `test-export` | in a git checkout only |
| `test-q35-e2e-a64`, `test-q35-fast-a64`, `test-q35-rt-a64`, `test-q35-worker-a64`, `test-q35-server` (suite names `q35-e2e` ... `q35-server`) | skipped with a tarball made before they existed |
| `test-q35-ref` | if numpy is installed |
| `test-v3-cross` (suite name `v3-cross`) | skipped with a tarball that lacks the Qwen3.5 or Q4 models |

Checks that need qemu (the `-strace` trace of `set_mempolicy`, a `-cpu neoverse-n1` runner without i8mm) print `SKIP`. On a CPU without i8mm the `il8mmla` kernel and the smmla tunables are left out.

## Real weights

`scripts/verify_real_model.sh` is the procedure for the real Qwen3 weights: prompts, hashes to compare between machines, optional comparison with llama.cpp.

```bash
scripts/verify_real_model.sh -e build/a64/exact/asm-llm -m models/qwen3-1.7b-q8_0.asmbin   # hashes to compare with x86
```

`scripts/verify_qwen35_real.sh` is the procedure for the real Qwen3.5-2B weights:

```bash
hf download Qwen/Qwen3.5-2B --include "*.json" "*.safetensors" --local-dir models/qwen3.5-2b-bf16
make inference-a64-exact inference-a64
scripts/verify_qwen35_real.sh -e build/a64/exact/asm-llm -d models/qwen3.5-2b-bf16 -m models/qwen35-2b-q8_0-v3.asmbin
scripts/verify_qwen35_real.sh -e build/a64/asm-llm -m models/qwen35-2b-q8_0-v3.asmbin    # fast mode
```

It exports the model, checks the prompt token ids, the generated ids and the first-token logits against `scripts/qwen35/golden_2b.json` (a Hugging Face float32 run recorded by the upstream author), and prints the hashes that must be equal between machines: exact mode on ARM and `build/asm-llm-qwen35` on x86; all fast kernels with each other.

Kev-0.8B (a decision model: [MODELS.md](MODELS.md#kev-decision-models)) has scripts in `scripts/kev/`, python3 + numpy, that never run Kev's code or unpickle its files:

```bash
# 1. the float32 reference against Kev's own recorded logits (needs the Kev repository for its suite and rows.json,
#    and the Hugging Face `tokenizers` package; about 2.2 GB of memory, 1 to 3 s per question)
python3 scripts/kev/ref_kev.py --base models/qwen3.5-0.8b-base --kev models/kev-0.8b \
    --suite kev/evals/v4/transfer-v4/development.jsonl --golden kev/runs/r15-08b/00-trial-0/transfer/rows.json \
    --every 7 --out ref-fp32.jsonl
# 2. export, then the same rows on the quantized weights, with the hidden vectors
python3 scripts/export_weights.py --model-dir models/qwen3.5-0.8b-base --kev models/kev-0.8b --out models/kev-0.8b.asmbin
python3 scripts/kev/ref_kev.py --asmbin models/kev-0.8b.asmbin --head models/kev-0.8b.asmbin.kev \
    --ids ref-fp32.jsonl --out ref-q8.jsonl --hidden ref-q8-hidden --limit 10
# 3. an engine against that reference, and against its own CLI; --dump for a byte comparison of two engines
python3 scripts/kev/check_kev.py engine --engine build/a64/exact/asm-llm --asmbin models/kev-0.8b.asmbin \
    --head models/kev-0.8b.asmbin.kev --rows ref-q8.jsonl --hidden ref-q8-hidden --cli-check 3 --dump hidden-a64.bin
# 4. the server against Kev's recorded logits, then the summary
python3 scripts/kev/check_kev.py server --url http://127.0.0.1:8080 --suite kev/evals/v4/transfer-v4/development.jsonl \
    --golden kev/runs/r15-08b/00-trial-0/transfer/rows.json --ref ref-fp32.jsonl --out server.jsonl
python3 scripts/kev/check_kev.py report server.jsonl
```

What these gave on the development host: [server/README.md](../server/README.md#kev-08b-on-the-engines).

## Quality against llama.cpp

`scripts/quality/` measures how far this engine's output is from llama.cpp's on the same GGUF file: perplexity on a public text, and agreement token by token. It is a measurement, not a pass / fail test. `make test-quality` tests the script itself (table above).

Per model file (`quality.py run`; the docstring has the details):

- Text: wikitext-2 raw, test split, the file llama.cpp's `scripts/get-wikitext-2.sh` fetches (checked by SHA-256). The first `N_TOKENS` tokens (20480) in chunks of `CTX` (512, `llama-perplexity`'s default), every chunk from an empty context, the second half of each chunk scored: 255 predictions per chunk, 10200 in all.
- Token ids: llama.cpp tokenizes, once. `llama-perplexity --kl-divergence-base` writes the ids and its log-probabilities to a file, and this engine is given the ids from that file (`--raw --tokens ... --dump-all-logits`, one process per chunk). The engine's tokenizer takes no part. A BOS token is put first in a chunk only if the file asks for one (`tokenizer.ggml.add_bos_token`), as `llama-perplexity` does; the Qwen files do not.
- Engines: llama.cpp at the tag and commit in `defaults.sh` (the one of [BENCHMARKS.md](BENCHMARKS.md)), built as there; this engine's fast build over all chunks and the exact build over the first `EXACT_CHUNKS` (8).
- Cross-check: for the first `CROSS_CHUNKS` (8) chunks the fast build's logits are written in llama.cpp's file format and `llama-perplexity --kl-divergence` compares the llama.cpp model with them. Its mean KLD and "Same top p" must equal the script's for those chunks (`agree` in the last table).
- `BUDGET_S` (1500) seconds per file: a file that takes longer is cut and reported with the chunks it got.

On EC2 (the workstation needs the `aws` CLI and the account settings of the bare-metal rig: `BUCKET`, `LAUNCH`, `AWS_PROFILE` in the environment or in `config.local.sh` beside `scripts/quality/config.sh` or `scripts/baremetal/config.sh`; the model files as `s3://$BUCKET/in/<name>` with the names in `defaults.sh`):

```bash
scripts/quality/1-run.sh                # c7g.4xlarge; or: 1-run.sh c8g.4xlarge
scripts/quality/2-cleanup.sh            # only after an interrupted run or KEEP=1; --s3 also deletes the run's files in S3
MODELS="Qwen3-0.6B-Q8_0.gguf" N_TOKENS=4096 scripts/quality/1-run.sh    # a subset
```

`1-run.sh` uploads `git archive HEAD` (commit first), launches the instance with `userdata.sh`, prints the instance's progress lines, fetches `results.md`, `results.json` and the logs into `scripts/quality/out/<run>/` and terminates the instance, also when it is interrupted. The instance halts itself `MAX_HOURS` (6) after boot and 10 minutes after it has finished. It needs outbound HTTPS for `dnf`, GitHub (llama.cpp) and Hugging Face (the text).

On any arm64 Linux host with the files in a directory, or on x86-64 with the engine under emulation (slow: one forward pass per token):

```bash
MODEL_SRC=/path/to/ggufs WORK=/var/tmp/quality scripts/quality/run.sh
MODEL_SRC=/path/to/ggufs MODELS=Qwen3-0.6B-Q8_0.gguf N_TOKENS=1024 EXACT_CHUNKS=1 ENGINE_RUN="qemu-aarch64 -cpu max" \
    LLAMA_PERPLEXITY=/path/to/llama-perplexity WIKI_FILE=/path/to/wiki.test.raw scripts/quality/run.sh
```

It needs up to 7 GiB for its logits files, one model at a time, in `/dev/shm` when that has 8 GiB free, else under `WORK` (`SCRATCH=` names another place): 2.9 GiB per Qwen3 file and 4.7 GiB per Qwen3.5 file from llama.cpp, a fifth of that for the cross-check, and one chunk of float32 logits at a time (0.3 and 0.5 GiB). A model file fetched from S3 is deleted after its run.

Time and cost of the default list (nine files) on c7g.4xlarge: 73 minutes from launch to termination, about $0.70 at $0.58 per hour on demand in us-west-2. Per file, the fast build took 114 to 378 s for 20480 tokens, the exact build 28 to 92 s for its 8 chunks, and llama.cpp 38 to 72 s (600 s for the BF16 file); the rest is booting, building llama.cpp, fetching the files and the numpy statistics. The engine is started once per chunk, and a file of a converted type is converted at every start. The caps: `BUDGET_S` per file (9 x 25 minutes) and `MAX_HOURS`, at most $3.50.

### Reading the tables

First table, per file: the perplexity of llama.cpp (the value `llama-perplexity` prints after as many chunks as the fast build ran), of the fast build with the statistical error of the sample, and fast / llama.cpp; then the same for the exact build over its fewer chunks. Both sides saw the same tokens, so the ratio is far more exact than the `±`, which says how well 10200 tokens of this text stand for text in general.

Second table, per file and pair `A : B`, over the positions both ran:

| Column | Meaning |
|---|---|
| top-1 same | share of positions where A and B rank the same token first |
| mean abs d ln p, p99, max | `abs(ln p_B(t) - ln p_A(t))` for the token `t` the text has next: mean, 99th percentile, largest. 0.01 is a 1% change of that token's probability |
| mean KL, p99 KL, max KL | KL(A, B) in nats per position over the whole vocabulary: `sum p_A (ln p_A - ln p_B)`. `results.json` has the other direction too (`kl_ba_*`) |

- `exact : fast` is the arithmetic of the fast kernels alone (same weights, same rounding of activations).
- `llama.cpp : exact` and `llama.cpp : fast` hold everything that differs between the two programs on the file: this engine rounds the input vector of every matmul to 127 steps per 32 values where llama.cpp keeps floats; summation order; the two `exp` implementations; and for the tensor types this engine has no kernel for (Q5_K, Q6_K, BF16, F16; Q4_K in a Qwen3.5 file) the conversion to Q8_0 at load ([MODELS.md](MODELS.md)). For those files the pair says how far the converted model is from llama.cpp running the original type.
- For scale: llama.cpp's `tools/perplexity/README.md` lists, for Llama 3 8B against its FP16 model, a mean KL of 0.0014 for Q8_0, 0.0055 for Q6_K, 0.011 for Q5_K_M and 0.031 for Q4_K_M. A KL between the engines on one file that is small against the step to the next quantization type means the choice of engine costs less than the choice of file.
- llama.cpp's side is read from its file, which keeps ln p in 16-bit steps between the largest value of a position and 16 below it: a decoded ln p is within 1.3e-4 of the float, which is the floor of every llama.cpp column, and a reference token further down than 16 is left out of the d ln p columns (`floor` in `results.json` counts them).
- Third table: the cross-check, the seconds each program took, and anything that went wrong for the file (not found, a file the loader refuses, a cut).

## Benchmarks

`make bench-a64` runs an interleaved sweep against llama.cpp: [BENCHMARKS.md](BENCHMARKS.md#method). `make bench-q4-a64` (`scripts/bench_q4.sh`) runs the Q8_0 / Q4_0 / Q4_K sweep: [BENCHMARKS.md](BENCHMARKS.md#apple-m5-qwen3-17b-with-q4-weights).
