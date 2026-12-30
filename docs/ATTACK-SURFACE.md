# Attack surface

Every place where something from outside reaches TIE, or where TIE runs or asks something outside, with the test that attacks it.  It's for reviewers: what to attack, what's there against it, and where nothing is tested yet.  What TIE defends against, and what it doesn't, is in [SECURITY.md](SECURITY.md).  The holes found so far are in its [Audit record](SECURITY.md#audit-record).

`scripts/check_attack_surface.py` compares this page with the source in CI.  It fails when a route, setting, source file, client, download or signing job is missing here, when a test named here doesn't exist, or when a line has neither a test nor a reason.  So whoever adds such a place adds its line, and its test, in the same change.  `python3 scripts/check_attack_surface.py --list` prints what the source has.

The check can't tell whether a test is any good.  That takes a full review like the one begun on December 23, 2026: before version 1, and before each release that adds a listening path or a file format.

## Kinds of holes

The **kinds** column says which of these a place can have.  The first eight are the kinds the external audit found.

1. One client keeps the others out: connections, slow readers and writers, places in a queue.
2. Work or memory spent before the request has a place.
3. A setting that is missing, empty or misspelt, and so opens something.
4. A length, count or offset believed as it came.
5. Text from outside in a log, on a terminal or in a command.
6. An answer taken from anybody who sends one.
7. A number that can be guessed.
8. Memory that is writable and executable, or a stack without a guard.
9. A damaged or hostile file that loads, and then crashes or hangs something.
10. A claim (evidence, a receipt, "verified") that says more than was checked.

Who the attacker is depends on the place: a client on the network, the author of a model file, or, on a confidential VM, the cloud's host.

## The Go server

### Routes

All but `/healthz` and `/readyz` need the token, or a client certificate where one is asked for (`TestAPIKey`, `TestTLSClientCert`).  With `ATTEST_OPEN=1` the evidence doesn't need it either.

<!-- checked: server-routes -->
| route | kinds | what stands in the way | tests |
|---|---|---|---|
| `/v1/chat/completions` | 1 2 4 5 | the body's size and shape are checked before it's built; `MAX_PENDING`; the queue, where clients take turns; what an answer keeps is reserved first; functions and calls' arguments have a limit of their own | `TestToolsManyValues` `TestOneClientCantKeepOthersOut` `TestQueueNobodyStarves` `TestPreAdmissionMemoryBounded` `TestCheckShape` `TestSlowBodies` `TestStalledStreamReaderDoesNotHoldEngine` `TestChatAnswerHasALimit` `FuzzChatBody` |
| `/v1/decide` | 1 2 4 | the same | `TestDecideValidation` `FuzzDecideBody` `TestAnswerAsmDecide` |
| `/v1/systemone` | 1 2 4 | the same | `TestKevValidation` `FuzzSystemOneBody` |
| `/v1/embeddings` | 1 2 4 | the same; the frame is packed once | `TestFramesPackedOnce` `TestEmbeddingsKeepTheirMemory` `TestEmbeddingsValidation` `FuzzEmbeddingsBody` |
| `/v1/rerank` | 1 2 4 | the same | `TestFramesPackedOnce` `TestRerankAndDecideKeepTheirMemory` `TestRerankValidation` `FuzzRerankBody` |
| `/v1/attestation` | 1 2 6 10 | one at a time, four wait; the nonce's form is checked | `TestEvidenceTurns` `TestAttestOpen` |
| `/v1/models` `/v1/build` `/metrics` | 5 | the token; no text of a request in them; 256 answers being written, 64 for one client; no lock is held meanwhile | `TestAPIKey` `TestBuildManifestNeedsToken` `TestOutputPlaces` `TestStalledOutputsMakeRoom` `TestMetricsSlowReaderHoldsNobody` |
| `/healthz` `/readyz` | 1 | say only yes or no | `TestOtherEndpoints` `TestConnectionFlood` |
| `/` | 5 | 404, with the token only | `TestAPIKey` |

### Settings

Environment variables; most have a flag too.

<!-- checked: server-settings -->
| setting | kinds | what stands in the way | tests |
|---|---|---|---|
| `API_KEY` `API_KEY_FILE` `NO_API_KEY` | 3 | empty or missing stops the start | `TestEmptyProtectionRefused` `TestAPIKeyConfig` |
| `TLS_CERT` `TLS_KEY` `TLS_CLIENT_CA` `TLS_RELOAD` | 3 | empty, or one without the other, stops the start; a bad new file keeps the old certificate | `TestEmptyProtectionRefused` `TestTLSConfigErrors` `TestTLSReload` |
| `ATTEST_MACHINE_SECRET_FILE` `ATTEST_OPEN` | 3 10 | only with `TIE_ATTEST=1` | `TestAttestMachineSecret` `TestAttestOpen` |
| `TIE_ATTEST` `ATTEST_PLATFORM` `ATTEST_PCR` `ATTEST_TPM` `ATTEST_TSM` `ATTEST_EVENT_LOG` | 3 10 | asked for and not there stops the start; not asked for, the server looks by itself, writes nothing before it knows that somebody signs for the machine, and starts in any case | `TestAttestNotBuilt` `TestAttestConfig` `TestProvable` `TestFindProof` `TestNoProofAnswer` |
| `MODEL_SHA256` `PLE_SHA256` | 3 10 | what the file that is downloaded, or there already, has to have; a server that attests compares its own hash with it in place of the check file | `TestHashDoesForTheCheck` |
| `TIE_RECEIPTS` `TIE_EXACT` `TIE_DATE` `ENGINE_DEFAULT_MODE` | 3 10 | a receipt only in exact mode; a switch that is neither yes nor no stops the start | `TestSwitchesAreClear` `TestReceiptOffAndRefused` `TestExactFlagAndEnv` `TestReceiptPromptDate` |
| `TIE_DRAFT` | 3 | a switch that is neither yes nor no stops the start; a yes reaches the engine as `1` | `TestSwitchesAreClear` `gpu/vfio/draft_test.py` |
| `TIE_KEEP_MB` | 3 | what is no number stops the start; it only decides how much of the card's free memory exact mode uses, and an answer is the same either way | `TestKeepMB` |
| `MAX_CONNECTIONS` `MAX_PENDING` `MAX_BODY_BYTES` `MAX_MESSAGES` `ANSWER_MEMORY` `QUEUE_SIZE` `RETRY_AFTER` `GOMEMLIMIT` | 1 2 3 | limits by default; none can be switched off, though 0 waiting requests is allowed | `TestConnectionFlood` `TestPendingLimitDefault` `TestQueueFIFOAndLimit` `TestHeapLimit` `TestAnswerBudget` `TestAnswerMemorySetting` |
| `PROMPT_CACHE` | 3 7 | what is kept is for the same token, certificate and key, and on an open server for the same address; on by default, so whoever has the token can guess at how a prompt without a key begins | `TestOwnerOf` `TestPromptCacheKey` `TestPromptCacheSetting` `gpu/vfio/state_test.py` `gpu/vfio/cache_default_test.py` `aarch64/tests/keep_test.py` |
| `TRUSTED_PROXIES` | 1 3 6 | without it `X-Forwarded-For` isn't looked at; what is no address or range stops the start | `TestClientOf` |
| `QUEUE_TIMEOUT` `REQUEST_TIMEOUT` `WRITE_TIMEOUT` `SHUTDOWN_TIMEOUT` `ENGINE_STARTUP_TIMEOUT` `ENGINE_CANCEL_TIMEOUT` | 1 | limits by default; one client's long answers make room for others after 5 minutes | `TestTimeout` `TestWaitAndWork` `TestOneClientMakesRoom` `TestStalledReaderReleasesEngine` `TestAnswerHasToKeepGoing` `TestStartupTimeout` |
| `TIE_VERIFY` | 3 9 | on by default; only a clear no turns it off | `TestVerifyFlag` `TestCheckModels` |
| `MODEL_PATH` `PLE_PATH` `DRAFT_MODEL_PATH` `KEV_HEAD` `BUILD_MANIFEST` `MODEL_NAME` | 9 | the files are the operator's; what's in them is under [File formats](#file-formats) | `TestCheckModels` `TestCheckPLE` `TestKevHeadFile` `TestBuildManifest` `TestGPUServerRefuses` |
| `ENGINE_PATH` `ENGINE_RUN` `ENGINE_ARGS` | 5 | no shell: a list of arguments | `TestEngineArgvThreads` |
| `LISTEN` `LOG_FORMAT` `THREADS` `WORKERS` `SLOTS` `CTX_LEN` `DRAFT_K` `DRAFT_ADAPT` `DRAFT_P_MIN` `DEFAULT_MAX_TOKENS` `DEFAULT_TEMPERATURE` `DEFAULT_TOP_P` | 3 | out of range stops the start | `TestConfigEnvAndFlags` |

## The no-OS images

### Routes

On a cloud every `/v1/` route needs the token, and without one they're all refused.  With `TIE_ATTEST_OPEN=1` the evidence doesn't need it.

<!-- checked: image-routes -->
| route | kinds | what stands in the way | tests |
|---|---|---|---|
| `/v1/chat/completions` | 1 2 4 5 | one buffer per connection; at most 256 messages; at most 4 stop texts of 256 bytes, copied out of the body; at most 1024 `logit_bias` entries, each a token id of the model; log-probabilities have a place of their own in the answer's buffer, and an answer that they outgrow ends with an error; at most 128 functions, read by `rulevm`; the queue | `make test-vec-attack-x86` `make test-vec-attack-a64` `make test-answer-x86` `make test-answer-a64` `aarch64/baremetal/tests/sec_test.py: http` `make test-baremetal-server-x86` `make test-baremetal-sec-a64` |
| `/v1/decide` | 1 2 4 | a place of its own for each connection; at most 64 questions, 64 options for each and 1024 in all, the rest only counted; the prompt and the answer's length are tried first; scores count only in the order asked for | `make test-vec-attack-x86` `make test-vec-attack-a64` `make test-answer-x86` `make test-answer-a64` `make test-baremetal-server-x86` |
| `/v1/embeddings` `/v1/rerank` | 1 2 4 | the list is read as far as it was counted; the answer's length is checked first | `make test-vec-attack-x86` `make test-vec-attack-a64` |
| `/v1/attestation` | 1 6 10 | one at a time; one waiting place per connection.  Without the token only with `TIE_ATTEST_OPEN=1`: nothing while a request runs or waits, one stranger at a time, five at once and then one every ten seconds | `make test-baremetal-azure-x86` `make test-baremetal-tdx-x86` `make test-baremetal-nitro-x86` `make test-baremetal-nitro-a64` |
| `/v1/models` `/v1/internal/boot` | 5 | the token | `make test-baremetal-echo-x86` |
| `/v1/internal/poweroff` `/v1/internal/reboot` | 3 | the token, and closed on an image without one | `aarch64/baremetal/tests/sec_test.py: token_empty` `make test-baremetal-power-x86` |
| `/v1/internal/power` `/v1/internal/power/event` | 1 | the token; two waiting places | `make test-baremetal-power-a64` |
| `/healthz` `/readyz` | 1 | say only yes or no | `aarch64/baremetal/tests/multi_test.py: health` |

### Settings

From `LLM.CFG` on the boot volume, `TIE_...` from the cloud's user data; the last three are environment variables of the GPU container's engine.

<!-- checked: image-settings -->
| setting | kinds | what stands in the way | tests |
|---|---|---|---|
| `TIE_TOKEN=` `token=` | 3 | empty is no token; without one a cloud instance refuses `/v1/` | `aarch64/baremetal/tests/sec_test.py: token_empty` `make test-baremetal-md-a64` `make test-baremetal-cvm-x86` |
| `TIE_ALLOW_UNPROTECTED_MEMORY=` `allow_unprotected_memory=` | 3 8 | only a clear `1`, and on a confidential VM not from the user data; said on the console | `make test-baremetal-wx-x86` `make test-baremetal-md-x86` `make test-nic-attack-x86` |
| `TIE_TCP_PEER_CONNS=` `tcp_peer_conns=` `TIE_ALLOW_UNPROTECTED_TCP=` `allow_unprotected_tcp=` | 1 3 | a value not understood keeps the default limit | `make test-baremetal-net-a64` `make test-baremetal-net-x86` |
| `TIE_WATCHDOG=` `watchdog=` | 1 3 | a value not understood keeps the other one's, or the default; it decides only when the machine restarts | `make test-baremetal-wd-x86` `make test-baremetal-wd-a64` `make test-baremetal-md-x86` `make test-baremetal-md-a64` |
| `TIE_ATTEST_OPEN=` `attest_open=` | 1 3 10 | only a clear `1`; opens the evidence and nothing else, and not when `token=` is in `LLM.CFG`, whose hash the evidence has | `make test-baremetal-azure-x86` `make test-baremetal-nitro-x86` `make test-baremetal-nitro-a64` `make test-baremetal-md-x86` `make test-baremetal-md-a64` |
| `metadata=` `metadata_addr=` `ip=` `gw=` | 3 6 | link-local by default | `make test-baremetal-md-x86` |
| `verify=` `model_sha256=` `model_crc=` `engine_version=` `engine_commit=` | 3 9 10 | a check file of another model stops the boot; no receipts then | `make test-baremetal-verify-x86` `make test-baremetal-receipt-x86` |
| `engine=` `TIE_EXACT=` `TIE_FAST=` | 3 10 | an option the engine doesn't know stops the boot; `TIE_FAST=` is for a test on a card, and anything but `t` means no | `make test-baremetal-modes-x86` `make test-baremetal-receipt-a64` `gpu/vfio/refuse_test.py: TIE_FAST` |
| `prompt_cache=` `TIE_PROMPT_CACHE=` | 3 7 | as `PROMPT_CACHE`, on by default; a value that is none of the three stops the start; the user data's can only be stricter, and counts as `off` when it's unclear | `make test-baremetal-multi-a64` `make test-baremetal-multi-x86` `make test-keep-noos-gpu` `make test-baremetal-md-a64` `make test-baremetal-md-x86` |
| `mode=` `model=` `threads=` `ctx=` `port=` `name=` `prompt=` `onexit=` `max_tokens=` `slots=` `queue=` `trace=` `uart=` `power=` `stop_ms=` `sleep_button=` `gvnic=` `selftest=` | 3 | the boot volume is the owner's, and measured on a confidential VM; `uart=` and `power=` only where there is no memory | `make test-firmware-x86` `make test-firmware-a64` `make test-baremetal-boot-x86` `make test-baremetal-measured-x86` `gpu/vfio/ctx_test.py` |
| `TIE_OFF_AFTER=` | 3 | the no-OS GPU image alone; whoever sets the user data can stop the machine anyway; a value not understood is ignored | `gpu/vfio/off_test.py` |
| `TIE_DRAFT=` | 3 9 | the engine by itself: anything but `1` means no; a file or a card that can't draft starts without, and an answer is the same either way | `make test-gpu-draft-switch` `gpu/vfio/draft_test.py` `make test-gpu-draft` |
| `TIE_HOPPER=` | 3 | for a test on an H100 or H200, in an engine built for it (`HOPPER=1`); anything but `t` means no.  What we ship doesn't read it, has no kernels for such a card and doesn't start on one | `gpu/vfio/hopper_test.py` |
| `TIE_KEEP_MB=` | 3 | the engine by itself: what is no number means 0; an answer is the same either way | `TestKeepMB` |
| `TIE_GPU=` `TIE_FIRMWARE=` `TIE_GPU_FULL_HOST_ACCESS=` | 3 | full access to the host only when asked for | `gpu/vfio/refuse_test.py` |
| `TIE_CC_FD=` | 3 | set by the server's own launcher | `TestHandover` |

### Source files

Every file of the platform under the engine, x86 and ARM (`platform/`), and of the GPU container's (`gpu/vfio/`, `gpu/bm/cc/`).  On a confidential VM all that the host supplies counts as hostile.

<!-- checked: image-sources -->
| file | kinds | what comes in | tests |
|---|---|---|---|
| `net` `siphash` | 4 6 7 | Ethernet, ARP, IPv4, DHCP from anybody on the wire | `aarch64/baremetal/tests/sec_test.py: malformed` `aarch64/baremetal/tests/net_test.py: dhcp` `make test-baremetal-net-x86` |
| `tcp` | 1 4 7 | segments from anybody; an address holds 16 of the 32 records in any state, and the last four go to addresses that hold none | `aarch64/baremetal/tests/net_test.py: flood` `aarch64/baremetal/tests/net_test.py: isn` `aarch64/baremetal/tests/net_test.py: peer` `aarch64/baremetal/tests/net_test.py: closing` `make test-baremetal-tcp-x86` `make test-baremetal-sec-x86` |
| `tls` | 1 3 4 7 8 | in the images with HTTPS: TLS records from anybody, for rustls and HACL\* ([shared/tls](../shared/tls/README.md)).  Published holes in them: `scripts/ci/known-holes-tls.py`, each night.  Four handshakes a round, 128 records a round and 32 records without text for each connection, memory of its own for each | `make test-tls` `make fuzz-tls` `make test-baremetal-tls-x86` `make test-baremetal-tls-nitro-x86` `make test-baremetal-tls-a64` `make test-baremetal-tls-nitro-a64` |
| `http` | 1 3 4 5 | requests | `aarch64/baremetal/tests/sec_test.py: slowloris` `aarch64/baremetal/tests/sec_test.py: path_log` |
| `tools` `rulevm` | 1 2 4 | a client's functions, calls and results as JSON, and the chat template in the model's file.  The instructions are ours and in the image.  Values, text, depth, calls, steps, segments and the engine's program have a most each, a request that reaches one is refused, and every store into a buffer looks at its end | `make test-rules-x86` `make test-rules-a64` `make test-answer-x86` `make test-answer-a64` `make test-vec-attack-x86` |
| `api` `fmt` | 1 2 4 | JSON bodies | `make test-vec-attack-x86` `aarch64/baremetal/tests/sec_test.py: fuzz` `make test-baremetal-server-x86` `make test-fmt-x86` |
| `decide` `msgs` | 1 2 4 | JSON bodies | `make test-vec-attack-x86` `make test-vec-attack-a64` |
| `vec` | 1 2 4 | JSON bodies | `make test-vec-attack-x86` `make test-vec-attack-a64` |
| `metadata` | 3 4 6 7 | answers of the cloud's metadata service, over the same wire | `make test-baremetal-md-a64` `make test-baremetal-md-x86` |
| `virtio_net` | 4 | the host's rings | `make test-nic-attack-x86` |
| `ena` `ena_mmio` | 4 | the host's queues | `make test-ena-a64` `make test-ena-x86` |
| `gvnic` `gvnic_mmio` | 4 | the host's queues; on Intel TDX they're hostile | `make test-gvnic-a64` `make test-gvnic-x86` |
| `vmbus` `netvsc` `hv_call` `hv_tdcall` | 4 | channel offers and ring buffers of the Hyper-V host; on a confidential VM they're hostile | `make test-hyperv-a64` `make test-hyperv-cvm-x86` `make test-hyperv-tdx-x86` |
| `hv_ic` `power` | 1 4 | stop requests of the host | `make test-hyperv-x86` `make test-baremetal-power-x86` |
| `nic` `acpi` | 4 | which cards and tables are asked at all; tables that end early | `make test-nic-attack-x86` `make test-firmware-x86` `make test-firmware-a64` |
| `pci` `pci_assign` | 4 | the firmware's list of PCI buses, and the configuration space of the host's cards | `make test-baremetal-boot-x86` `make test-pci-a64` |
| `cvm` `cvmprobe` `tdx` `sev` | 4 6 8 | the paravisor's and the host's word about memory | `make test-baremetal-cvm-x86` `make test-baremetal-tdx-x86` `make test-baremetal-sev-x86` |
| `google` `tis` | 4 6 10 | on Google's machines with a GPU in confidential mode: the virtual TPM's answers and the GPU's report, wrong lengths in the TPM's among them | `TestGPUCCImage` |
| `keep` | 3 7 | a request's `prompt_cache_key` and `Cache-Control`; whose prompt a slot keeps | `make test-baremetal-multi-a64` `make test-baremetal-multi-x86` |
| `tpm` `attest` `evidence` `nitro` `receipt` | 4 6 10 | the TPM's answers, the firmware's event log, a receipt named by a client | `make test-baremetal-azure-x86` `make test-baremetal-nitro-x86` `make test-baremetal-nitro-a64` `TestSimBareMetalForged` `make test-baremetal-receipt-x86` `make test-query-attack-x86` |
| `watchdog` | 1 4 | a request that hangs the engine; the UEFI variable of the last start, which the host can write: its size, mark and count are checked, and it decides only whether one more restart is allowed; firmware that hangs, refuses or is late | `make test-firmware-x86` `make test-firmware-a64` `make test-baremetal-wd-x86` `make test-baremetal-wd-a64` `make test-baremetal-wd-gpu` |
| `verify` `parts` `ple` | 4 9 | `MODEL.CRC`, `PLE.CRC` and the parts of a model | `make test-baremetal-verify-x86` `make test-baremetal-parts-x86` |
| `nvme` `pager` `late` | 4 9 | the disk's controller and the volume's FAT32: the model's first reading, before it is measured, so a mistake here could change what is measured; and a second reading of a model that doesn't fit in memory: only bytes with the SHA-256 of the first one get on | `gpu/vfio/pager_test.py` `gpu/vfio/host_test.py` `make test-nvme-attack-x86` `make test-gpu-receipt` `make test-baremetal-nitro-x86` |
| `min` | 1 | nothing: in the image without a network it stands for `net`, `http` and the others that are left out; what only a server calls stops the machine | `make test-baremetal-min-a64` `make test-baremetal-min-x86` |
| `mmu` `kernel` | 8 | none; they set up the protection | `make test-baremetal-wx-a64` `make test-baremetal-wx-x86` |
| `cfg` `efi` `pe` `boot` `main` `smp` `clock` `clock_pick` `console` | 3 4 | `LLM.CFG`, the firmware's tables and memory map, the CPU list; an address in `LLM.CFG` where there is memory | `make test-baremetal-boot-x86` `make test-clock-x86` `make test-firmware-x86` `make test-firmware-a64` |
| `smmu` `selftest` `sha256` `util` | 4 | nothing directly, but for the SMMU's tables | `make test-firmware-a64` `make test-sha256-a64` `make test-baremetal-wx-a64` `make test-pci-a64` |
| `plat` `loader` `family` `worker` | 4 9 | the GPU container: a card's registers, a model file, frames of the server; `worker` also in the Mac's engine | `gpu/vfio/refuse_test.py` `gpu/vfio/worker_test.py` `gpu/metal/tests/frames_test.py` `gpu/metal/tests/hostile_test.py` |
| `client` `handover` | 4 | messages between the engine and the GPU's secure channel | `TestHandover` `TestRanges` `make test-gpu-cc` |

## File formats

What reads a file that somebody else made.  This table is kept by hand: a new model family, weight format or saved file needs a line here.

<!-- checked: formats -->
| format | kinds | read by | tests |
|---|---|---|---|
| `GGUF` | 4 9 | both CPU engines, for every family; its tokenizer, merges and template with it | `make test-hostile-files` `make fuzz-files` `make test-gguf-faults` `make test-gguf-faults-a64` |
| `GGUF, the GPU engines` | 4 5 9 | the GPU containers and the no-OS GPU images, NVIDIA's and AMD's: one loader for all, and Qwen4's second file; an embedding model whose vectors are longer than a result can be is refused before the GPU is touched | `make test-gpu-hostile-files` `gpu/vfio/embed_width_test.py` `gpu/vfio/no_token_test.py` `scripts/gpu/test_pick.sh` |
| `GGUF, make gpu` | 4 5 9 | upstream's engine, built from this tree and in no release: Qwen4's second file, with the bounds that `scripts/gpu/ple_bounds.py` gives its reader; the rest of it trusts the file | `scripts/gpu/test_ple_bounds.sh` |
| `GGUF, tie-nv` | 4 5 9 | the ARM64 engine for NVIDIA's driver | `make test-gpu-hostile-nv` |
| `GGUF, tie-metal` | 4 5 9 | the Mac's GPU engine; by hand, no CI machine has the GPU | `scripts/gpu/test_hostile_files.py: --metal` |
| `GGUF, its architecture` | 4 5 9 | the server, for the model's default name | `FuzzGGUFArch` |
| `GGUF, before a build` | 2 4 5 9 | `tie check` and `tie build` | `make test-tie` `FuzzModelFile` |
| `chat template` | 2 9 | the same two have one rendered that no engine knows, in a process with limits; the engines and the server never do | `scripts/test_tie.py: loops without end` `TestHostileTemplates` |
| `.asmbin` | 4 9 | both CPU engines, versions 1 to 4; a flag without a meaning is refused by both | `make fuzz-files` `scripts/test_model_check.py` `make test-baremetal-vocab-x86` `make test-baremetal-vocab-a64` |
| `MODEL.CRC` | 4 9 | the server and the images | `TestParseRefusesDamage` `make test-baremetal-verify-a64` |
| `Kev head` | 4 9 | the server | `FuzzKevHeadFile` |
| `BUILD.JSON` | 5 10 | the server, which serves it as it is; `tie` | `TestBuildManifest` |
| `expect.json` | 3 10 | `tie verify`, `tie start` | `TestExpectFile` |
| `saved evidence` | 4 6 10 | `tie verify`, `tie offline` | `TestAzureForgeries` `TestManifestLeftOut` `TestNamesNobodySigned` `TestStartsFrom` `TestSimBareMetalForged` `FuzzEventLog` `FuzzParseGPUReport` |
| `receipt and answer` | 5 10 | `tie replay`, `tie verify --receipt` | `TestReplayComparesTheAnswer` `TestReplayChangedAnswer` `TestReceiptAnswerReadOneWay` `TestTieVerifyReceipt` |
| `AMD revocation list` | 6 10 | `tie verify` | `TestAMDRevocation` `TestAMDRevocationKept` |
| `Intel collateral` | 6 10 | `tie verify` | `TestTDXCollateral` |
| `NVIDIA reference values` | 6 10 | `tie verify` | `TestRefused` `TestFetch` |
| `server.json` | 3 5 | `tie list`, `tie stop` | `TestListAndStop` `TestLeavesOthersAlone` |

## Programs that listen, ask or run something

<!-- checked: go-outside -->
| file | kinds | what it does | tests |
|---|---|---|---|
| `server/main.go` `server/tls.go` `server/connlimit.go` | 1 3 | the server's port, and its own health check | `TestConnectionFlood` `TestConnectionLimitKeepsWork` `TestStalledOutputsMakeRoom` `TestHTTP2StalledConnectionEnds` `TestProbeTLS` |
| `server/engine.go` | 4 5 | runs the engine and reads its frames | `FuzzEngineFrames` `TestSupervisorRestartsCrashedWorker` `TestSupervisorLateFailureLeavesNewWorker` `TestFrameRoom` |
| `server/fetch_off.go` | 3 | in the server of an image that carries its model: listens, and stops when it is told to download | `TestNoFetch` |
| `server/fetch.go` | 5 6 9 | downloads the model, and checks its size and sha256 | `TestFetchRefusesWrongHash` `TestFetchRefusesWrongSizeAnd404` `TestFetchLeavesPlainHTTPAlone` `TestFetchURLNotLogged` `TestFetchTwoStartsOnOneVolume` `TestFetchChecksTheDisk` `TestFetchWritesThroughNoLink` `TestFetchNoFiles` `TestFetchTellsTheHostNothing` |
| `server/internal/attest/azure.go` | 6 10 | asks the VM's metadata service for evidence, which the client checks | `TestFetchTDQuote` |
| `server/internal/attest/google_ca.go` | 5 6 10 | asks Google for the certificates between a VM's key and Google's root, at an address out of a certificate that isn't checked yet: only Google's hosts, no redirects; the root is TIE's own copy | `TestFetchGoogleCARefuses` `TestGoogleImage` |
| `server/cmd/tie/main.go` | 5 6 10 | asks a server for evidence; no redirects | `TestClientFollowsNoRedirect` `TestPrintable` |
| `server/cmd/tie/replay.go` | 5 10 | asks a server, or starts one on a loopback port, with a certificate made for that one start: another program that has the port is told nothing | `TestReplayStartsAServer` `TestReplayHTTPS` |
| `server/internal/imagebuild/build.go` `server/internal/imagebuild/registry.go` | 4 5 6 9 | read a model file, fetch the published engine from a registry by its digest, write an image folder, push it when asked.  A registry can lead a login or a layer only to https, and not to this machine, by whatever name, and the user's login to no other host than the registry's own; the model file is copied first, and all of the build reads the copy; an address goes into the image without its login and signature | `TestBuildPartsHeldToTheirDigests` `TestBuildRefusals` `TestBuildFromURL` `TestBuildPush` `TestRegistryLeadsNowhereElse` `TestRegistryNamesOfThisMachine` `TestLoginStaysWithItsRegistry` `TestDownloadTellsNobodyTheAddress` `TestBuildFromItsOwnCopy` `TestBuildKeepsTheAddressSecret` `TestSparseHeader` `FuzzModelFile` |
| `server/internal/imagebuild/reference.go` `server/internal/imagebuild/template.go` | 1 5 8 9 10 | run the engine once for the reference answer (for `tie verify --image --rerun` it's the one in anybody's image), in a container without a network, rights or a disk of its own where there is Docker, with a limit on what it writes, also into the one file that it's given, and how long; and Python for a chat template TIE doesn't know, with limits, and only with a `jinja2` whose sandbox holds; a list of arguments, no shell | `TestHostileEngine` `TestRenderWithBrokenSandbox` `TestRenderEnds` `TestBuildWithoutDocker` `TestBuildRefusals` |
| `server/internal/imagebuild/row.go` | 4 5 9 | in a checkout: runs its own scripts and `git` (for an engine or a server that the user compiled, `git` alone) with a list of arguments, and reads the first bytes of a pinned model file, for a check that decides nothing about what is downloaded later | `TestRow` `TestRowGPUContainer` `TestContainersFromCheckout` |
| `server/internal/imagebuild/ami.go` | 5 6 | runs `aws` with a list of arguments, no shell: a disk into the user's own bucket, and out of it a private image | `TestMachineImage` |
| `server/cmd/tie/verify_image.go` `server/cmd/tie/chip.go` | 5 6 9 10 | ask a server, or take an image apart, which can be anybody's | `TestVerify` `TestVerifyFollowsNoRedirect` `TestHostileEngine` `TestLargeManifest` `TestNothingRunsFromHere` |
| `server/cmd/tie/start.go` `server/internal/start/start.go` | 5 6 10 | run `az`, `gcloud` or `aws` with a list of arguments, no shell; send the token only after the evidence passed | `TestNoShellCharacters` `TestWaitGoesNowhereElse` `TestStartToTheEnd` |
| `server/internal/start/azure.go` | 6 | asks Azure's public price list | `TestAzurePrice` |
| `server/internal/nvrim/fetch.go` | 6 10 | asks NVIDIA for reference values and revoked certificates, which are signed | `TestFetch` `TestRefused` |
| `server/cmd/tie-boot/main_linux.go` `server/cmd/tie-boot/gpu_linux.go` | 3 5 6 | the parked Linux image for GPUs: settings from the metadata service, NVIDIA's tools | `TestParseSettings` `TestServerEnv` `TestDHCP` |
| `server/cmd/gpucc-engine/main_linux.go` `server/cmd/tie-gpu-cc/main_linux.go` `server/internal/gpucc/card/host.go` `server/internal/gpucc/card/probe.go` | 4 5 | the GPU's secure channel: run the engine, or themselves in a child | `TestChangedMessage` `TestWorkerDies` `TestOneProcess` |
| `server/internal/gpucc/gpucctest/image.go` | 5 | starts QEMU for the simulated card, a test tool | none: it isn't shipped |
| `server/cmd/loadgen/main.go` | 5 | the load generator, a test tool | `TestNoRedirect` |

## Building and publishing

### Downloads

<!-- checked: downloads -->
| host | kinds | what for, and how it's checked | tests |
|---|---|---|---|
| `github.com` `awscli.amazonaws.com` `dl.k8s.io` `get.helm.sh` | 6 | tools, by a sha256 in the script.  The benchmark scripts take llama.cpp by its tag | `scripts/dist/test.sh: cosign` |
| `raw.githubusercontent.com` `static.rust-lang.org` `cloudfront-static.rust-lang.org` `fastly-static.rust-lang.org` `mirrors.edge.kernel.org` `cdn.kernel.org` `mirrors.kernel.org` | 6 | HACL\*, the Rust compiler and gcc for the image with HTTPS, each file by its sha256 (`shared/tls/sources.pins`), whichever address gave it (HACL\* from `codeload.github.com` too).  Its crates come from crates.io, by the sha256 in `Cargo.lock` | `make test-tls` `make test-tls-get` |
| `huggingface.co` | 6 9 | models, by commit and sha256 (`scripts/dist/pins`) | `scripts/dist/test.sh: sha256` |
| `git.kernel.org` | 6 | GPU firmware, by commit and sha256 | `make test-gpu-firmware` |
| `codeload.github.com` | 6 | TIE's own source of one commit, on a test machine | none: the commit's hash is in the address, and the machine is deleted after the test |
| `api.github.com` | 5 | the list of releases, for the import image | `scripts/dist/test.sh: import` |
| `checkip.amazonaws.com` | 3 | the runner's own address, so that a test machine lets only it in | none: a wrong answer closes the test machine to the runner, or opens it to one other address |
| `metadata.google.internal` | 5 | a Google test machine's type | none: a script for test machines |

### Jobs that can write or sign

The program `tie` is built with digests out of the registry, so it takes them only from images that the same release signed, and that say they were built for the tag they are looked up by (`scripts/dist/signed-ref.sh`).  What a job signs or publishes is held to the digest that this run's own build wrote down, not to what a registry, a release's files or a bucket has.  Their workflows run on tags and by hand, `signing.yml` also when the signing scripts change on a branch of this repository.  None runs for a pull request.  In these jobs the check above also asks for five things: every action is named by its commit, no cache that other runs can write, no token left in the checkout, nothing of the event inside a script, and no tool that is whatever was newest that day.  The images that ours are built on have to be named by their digest.  In every workflow it asks for `permissions:` at the top.

<!-- checked: signing-jobs -->
| job | kinds | what it can do | tests |
|---|---|---|---|
| `release.yml: image` `release.yml: importer-build` `release.yml: importer` `release.yml: gpu-container` `release.yml: gpu-container-amd` `release.yml: promote` `gpu-container.yml: build` `release.yml: chart` `release.yml: parts` | 3 6 | push to registries, and sign | `make test-dist` |
| `release.yml: raw` `release.yml: gpu` `release.yml: mac` `release.yml: tie` `release.yml: draft` `release.yml: publish` | 3 6 | write to the release, and sign | `make test-dist` |
| `release.yml: ami` `release.yml: public` `release.yml: boot` `release.yml: prune` `gpu-amis.yml: boot` `gpu-amis.yml: public` | 3 | make, publish and delete AMIs, with a role for this repository's tags | `make test-dist` |
| `release.yml: azure` `release.yml: boot-azure` `release.yml: prune-azure` `release.yml: gcp` `release.yml: boot-gcp` `release.yml: prune-gcp` `release.yml: gcp-gpu` `release.yml: room` | 3 | the same on Azure and Google Cloud | `make test-dist` |
| `release.yml: site` | 3 | writes one file to `gh-pages` | `make test-dist` |
| `gpu-amis.yml: plan` | 3 | reads the files of a release that is still a draft, which takes the right to write them, and the ids of its AMIs, with the role that makes them | `make test-dist` |
| `signing.yml: new` | 6 | signs a test image, with this workflow's name | none: it is a test itself, of the signing tools |

## What no test attacks yet

- **The token on a confidential VM.**  It comes in the user data, so the cloud's host knows it, and can put its own there.  With that it can use the server.  It can't pass off another image or answer as this one ([ATTESTATION.md](ATTESTATION.md)).
- **The GPU engines** while they serve: what one request leaves in a card's memory for the next one.  The state that carries over is set to zero before each request, by reading the code.  In exact mode the recorded answers, asked one after another, would show a mistake (`tests/exact/answers.py`), but only on a card, by hand.
- **The ARM64 engine for NVIDIA's DGX Spark**, which isn't released.  It reads a model file and a file of token ids; ids that the model doesn't have are refused (`make test-arm64-engine`).  Its weights are in memory that only the GPU can touch once it has started: an access by the CPU ends the program (`own_given` in `gpu/spark/nvrm.s`).
- **One client with the token** that takes every place in the queue.  There's no limit per client.
- **A web page against a server without a token** on your own machine: a page you visit can make your browser send requests to `127.0.0.1`.  It can't read the answers, unless its name is made to point there (DNS rebinding).  The server keeps nothing of others' requests that it could read.
- **What builds the images besides that**: BuildKit and its SBOM scanner, which `docker/setup-buildx-action` takes by a tag, and Debian's and Homebrew's packages, which their signatures vouch for.
- **Timing**: what a client can learn about others' requests from how long its own take.
