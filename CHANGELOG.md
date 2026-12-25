# Changelog

What changed for people running TIE, newest first.  Downloads and image ids for each version: [releases](https://github.com/jpr5/llm.asm/releases).

## Unreleased

**Before you upgrade**
- **The server needs a token now, or it doesn't start.**  If you run the container without one, make a token with `export API_KEY=$(openssl rand -hex 32)`, add `-e API_KEY` to `docker run`, and send it with each request as `Authorization: Bearer $API_KEY`.  Or add `-e NO_API_KEY=1` to stay without.  Nothing changes if you already set `API_KEY`, `API_KEY_FILE` or `TLS_CLIENT_CA`, for the Helm chart, or for `tie-serve` on a Mac at its own address, `127.0.0.1` ([docs](server/README.md#bearer-token)).
- **Keep the release that made your receipts.**  The arithmetic of exact mode has a new version, `tie-exact/0.2`, so a receipt from an earlier release doesn't match on this one.  Replay it on the release that made it ([docs](docs/EXACT.md#version)).
- **Run `make tie`** after you check out this release.  The program that checks attestations is now called `tie`, not `tie-attest`, and `scripts/tie verify` won't use the old one.  Its `verify --url` is now `verify --attest`, and its `receipt` is `verify --receipt FILE --evidence DIR`.
- **Check signatures with cosign 3.1.3 or newer,** or with 2.6.5 or newer of the 2.x line.  Images, downloads and the Helm chart are now signed with cosign 3, in its new format, and an older cosign may not find or read that.  Signatures of earlier releases stay as they are, and the same commands check them ([docs](docs/DISTRIBUTION.md#what-a-user-runs-to-verify)).
- **Nemotron 3 and Granite 4.2 now think before they answer,** as their own templates have it.  Their replies start with the reasoning, then `</think>` and the answer.  Give `max_tokens` room for it, or send `"think": false` (`--no-think` on the command line) to get direct answers as before ([docs](server/README.md#thinking)).
- **A switch that a model can't follow is an error now.**  `"think": true` for a model that can't think, `"think": false` for a DeepSeek-R1 distill, and a `reasoning_effort` level for a model that has no such levels get a 400 (`"none"` means thinking off).  Before, the server ignored them.
- **Ask again if you ran a Qwen3 file with YaRN scaling on an NVIDIA GPU,** such as Unsloth's Qwen3-8B-128K.  The answers were wrong (see Fixed).

**Security**
- **Move to this release if others can reach your server or your `tie`.**  Releases up to v0.8.6 were built with Go 1.24.7, which has had holes published since, and gets no fixes any more.  Some are in the parts that read requests and TLS connections.  This release is built with Go 1.26.12, where they're closed.  The engines aren't written in Go and don't change.  On a Mac, `tie` needs macOS 12 or newer now.
- `docker/import`, the image that makes an AMI in your own AWS account, takes Debian's security updates when it's built.
- **`scripts/tie verify --url` and `scripts/tie replay --url` no longer send your token to another server.**  Up to v0.8.6, a server that answered with a redirect was followed, and the token went along to wherever it led.  Now a redirect is an error, and so is an answer that doesn't end.  Take a new token if you asked a server that you don't run.
- `tie replay` and `tie verify` don't hang any more on a file or an answer made for that, with a number of a million digits or a hundred thousand names.
- **Check that your container asks for the token.**  In releases up to v0.8.6, a container started with `API_KEY` set to nothing served everyone, without a warning.  That happens when a secret is missing or a variable isn't set in the shell or the compose file.  `API_KEY_FILE=` and `TLS_CLIENT_CA=` with nothing after them did the same: no token, and no client certificate.  To check, ask without a token: `curl -i http://HOST:8080/v1/models` has to answer 401.  If it answers 200, give the container its token and start it again.  The Helm chart makes a token unless you turned that off, and the no-OS images on a cloud refuse requests without one, so neither is affected.
- The server doesn't start now when one of these is given but empty: `API_KEY`, `API_KEY_FILE`, `TLS_CERT`, `TLS_KEY`, `TLS_CLIENT_CA`.  It says which.  To run without a token on purpose, set `NO_API_KEY=1` ([docs](server/README.md#bearer-token)).
- Nor does it start with a switch that is neither yes nor no, such as `TIE_EXACT=y`.  Before, that meant no, and nothing said so.  `1`, `true`, `yes` and `on` are yes; `0`, `false`, `no` and `off` are no.
- One client can no longer keep the others from the server in five ways: by opening connections and leaving them (`MAX_CONNECTIONS`, 2048, is new), by sending a request's body very slowly, by asking for evidence again and again, by asking for the first receipt while the model file is still being read for it, or with long lists for `/v1/embeddings` and `/v1/rerank`.  ([docs](docs/SECURITY.md#audit-record)).
- **Set `TRUSTED_PROXIES` if your server is behind a load balancer.**  Clients take turns now: one that fills the queue no longer keeps the others out.  When it's full, a client that has fewer requests in work gets the place of the one with the most, and that one gets a 429 with `Retry-After` for its newest request.  Clients are told apart by their address or client certificate, so behind a load balancer they all look like one, and the queue works as before, until you name its addresses in `TRUSTED_PROXIES` ([docs](server/README.md#clients-take-turns)).  The no-OS images keep a plain queue, in which one address can't take all places.
- **Move the GPU images and the Mac download to this release if you run model files from people you don't know.**  In earlier releases, a GGUF file made for it, with sizes that contradict each other, could overwrite the memory of the GPU containers, the no-OS GPU images and the Mac's GPU engine, and crash them or worse.  They refuse such a file now, with a line that says why.  Files that load today still load.  On x86-64 CPUs a Gemma 4 file made for it could crash or hang the engine; that's fixed too ([docs](docs/SECURITY.md#audit-record)).
- A Qwen3.5 file in TIE's own `.asmbin` format, made for it, could fill the memory of an x86-64 machine.  That's fixed.  GGUF files don't have this problem.
- `scripts/tie check` and `scripts/tie build` run a file's chat template in a process with a limit on time and memory, and refuse a jinja2 whose sandbox has a known hole.  Text out of a model file can't move the cursor of your terminal.
- **Move no-OS images to this release if others can send them requests.**  In v0.7.2 to v0.8.6, a malformed request to `/v1/rerank` could overwrite the memory of the image and crash it.  So could a valid one with `"return_documents": true` and about 1 MB of text full of `<`, `>` or `&`.  Whoever sends it needs the token, unless your image runs without one.  This is about the CPU images with a Qwen3 model, on ARM64 and x86-64.  The containers, the Mac download and the GPU images don't have this problem ([docs](docs/SECURITY.md#audit-record)).
- **Move to this release if you run a model on CPUs and others can send requests to it.**  In releases up to v0.8.6, one request could stop the answers for everybody: a `json_schema` with an `anyOf` or `oneOf` where one of the choices is a definition that only refers to itself.  The container went on once the client had hung up, or after `REQUEST_TIMEOUT`, by starting the engine again.  A no-OS image needed a restart.  Now such a schema gets a 400, and so does any other that would keep the engine too long.  It needs the token, unless your server runs without one.  Servers on GPUs, the Mac download among them, don't take a schema and don't have this problem ([docs](docs/SECURITY.md#audit-record)).
- **A no-OS image restarts by itself when its engine hangs.**  Before, it stood still, health checks included, until somebody restarted it.  Now it restarts after two minutes without a step of the engine; a long prompt or a slow machine doesn't count as that.  The console and `/v1/internal/boot` say that it happened and when.  After three restarts in a row it stays down.  Set `watchdog=` in `LLM.CFG`, or `TIE_WATCHDOG=` in the cloud's user data, to another number of seconds, or to `0` to turn it off.  This is in the CPU images for ARM64 and x86-64 and in the GPU images, and needs a machine with two cores or more.  It has run on two CPU instances on AWS; on other clouds, and with a real GPU, it's untested ([docs](docs/BAREMETAL.md#watchdog)).
- One very long word can't hold up the server any more.  In releases up to v0.8.6, a request with a word of 130,000 letters kept the engine busy for more than ten seconds before it was refused, and nobody else got an answer in that time.  This is about models with a byte-level tokenizer, such as Qwen, Llama 3, gpt-oss and Granite, in all containers, images and downloads, for CPUs and GPUs.  The tokens are the same as before.
- The no-OS image for confidential VMs on Azure: Azure's host could have made it change its own memory, by the number it gave a VMBus channel or by offering a PCI network card.  Build the image again if you use it.  We don't publish one.
- `tie replay` and `scripts/tie replay` refuse an answer that programs can read in two ways, with a name given twice or its text under `Choices`.  Before, they compared only the tokens there and said MATCH ([docs](docs/RECEIPTS.md#replaying)).
- A signed `MODEL_URL` isn't written to the log with its signature any more.
- **Look into `BUILD.JSON` if you built an image from an address with a login or a signature in it.**  `scripts/tie build` wrote the whole address into that file, which is in the image and which the server gives out at `/v1/build`.  Renew the login if the image is public.  Now the address goes in without it.
- `scripts/tie verify --image --rerun` doesn't follow a link that the engine in the image leaves in place of its scores.  It led to a file on your computer.

**Added**
- Meta's Muse Glimmer 1.5 30B, text, from its GGUF file, on ARM64 and x86-64 CPUs, in exact and fast mode.  A 4-bit file needs about 16 GB of memory.  `reasoning_effort` sets how long it thinks ([docs](docs/MODELS.md#muse-glimmer-gguf)).
- `scripts/tie build --gpu` makes no-OS GPU images of Muse Glimmer 1.5 30B, gpt-oss-20b, Qwen3.8-27B (for the L40S) and Qwen4-35B-A3B (with `--ple`), with the container's prompts and replies ([docs](gpu/README.md#what-the-images-serve)).
- The no-OS GPU image takes a model file larger than the machine's memory, when it starts from an NVMe disk, as on AWS.  It checks every piece it reads a second time against the first reading, and stops if one has changed.
- The no-OS GPU image switches its machine off by itself with `TIE_OFF_AFTER=MINUTES` in the user data, so that a test machine doesn't run on ([docs](docs/BAREMETAL.md#settings-from-the-user-data)).
- The no-OS images for x86-64 take `prompt_date`, so `tie replay` works on them with gpt-oss and Muse Glimmer ([docs](docs/RECEIPTS.md#receipts-of-the-no-os-image)).
- Muse Glimmer 1.5 30B on NVIDIA's A10G, L4 and L40S, in the container, from Meta's Q4_K file, in fast and exact mode.  Exact mode gives the CPU engine's answers.  Other NVIDIA cards refuse the model, because it hasn't run on them ([docs](docs/GPU-OPS.md#muse-glimmer)).
- Thinking Machines' Inkling 2 Mini, text, on ARM64 and x86-64 CPUs, in exact and fast mode, from a GGUF file that you download yourself.  Unsloth's UD-Q4_K_M file needs about 17 GB of memory.  There's no ready-made image with it, and Thinking Machines' use policy applies to the weights ([docs](docs/MODELS.md#inkling-2-gguf)).
- `tie start` creates a TIE server on a confidential VM in your own Azure, Google Cloud or AWS account, checks its proof, asks it a question and checks the signed answer.  `tie list` shows what is there, and `tie stop` deletes it and looks again.  `--dry-run` only shows the commands.  With `--no-os` (Azure, Google Cloud) or `--gpu g6.xlarge` (AWS) it starts the image without an operating system.  When AWS has no room for the machine, `--wait` asks again until it has.  It needs an image of your own until we publish one with attestation.  So far it ran on Azure, with the container and with `--no-os`, on Google Cloud with the container, and on AWS with the container and with `--gpu` on g5.xlarge, g6.xlarge and g6e.xlarge ([docs](docs/START.md), [the GPU server step by step](docs/ATTESTED-GPU.md)).
- Qwen3.8-27B and Ornith-1.5-9B run on CPUs, from their GGUF files.  Unsloth's UD-Q4_K_M file of Qwen3.8-27B takes 26 GiB of memory, Ornith's Q4_K_M file 6.5 GiB.  With `--think` or `"think": true`, Qwen3.8 takes `reasoning_effort`: `xhigh` (its default), `medium` or `low`.  Ornith-1.5-35B-A3B and the 9B and 27B files of Qwen3.5 and Qwen3.6 load too, but no real one was tried.  NVIDIA GPUs don't start with these files, except as the next line says ([docs](docs/MODELS.md#what-has-been-run)).
- Qwen3.8-27B runs on NVIDIA GPUs, from LM Studio's Q4_K_M file: in fast mode on the A10G, L4 and L40S, and in exact mode on the L40S, with the CPU's bytes.  Exact mode needs 35 GB, more than the A10G and L4 have ([speeds and checks](docs/GPU-OPS.md#qwen38-27b)).
- `tie replay` runs a request again from its receipt, like `scripts/tie replay` but without Python.  The options, the output and the exit status are the same ([docs](docs/RECEIPTS.md#replaying)).
- `tie build` makes a container image of a model of your own without a checkout, a compiler or Python.  It puts your GGUF file beside the engine and the server that the release published, and the files, settings and labels are those of `scripts/tie build`.  For the reference answer it needs Linux, Docker or Podman.  `--gpu nvidia-linux --form container` makes the container for NVIDIA GPUs, which hasn't run on a card yet.  The other GPU images, AMIs and a changed engine still need `scripts/tie build` ([docs](docs/build-your-own.md#tie-and-scriptstie)).
- `tie check`, `tie raw-memory`, `tie chip`, and `tie verify` with `--url`, `--image` or `--model` do what they do in `scripts/tie`, with the same output and exit status, and without Python.  `scripts/tie check`, `raw-memory` and `verify` now run the compiled `tie` when it is there.
- The no-OS image attests on Intel TDX: on Google Cloud, run on a c3-standard-4, and on Azure, run on DC2es_v6 and DC4es_v6 ([docs](docs/BAREMETAL-X86.md#intel-tdx-on-azure)).  It's the image you build for confidential VMs.  `tie verify` checks the cloud's firmware, the boot file, the settings and the model, and it now takes `--efi`, `--image-digest` and `--config` itself ([docs](docs/BAREMETAL-X86.md#intel-tdx-on-google-cloud)).
- The no-OS image for confidential VMs runs with plain AMD SEV on Google Cloud, with its memory encrypted.  It ran on an n2d-standard-2 with a small test model.  It proves nothing there yet: `/v1/attestation` has no answer on such a machine.  With SEV-ES, or SEV-SNP without a paravisor, it says so and stops ([docs](docs/BAREMETAL-X86.md#amd-sev-on-google-cloud)).
- Qwen4-35B-A3B in exact mode on NVIDIA's A10G, L4 and L40S, in the container, from Unsloth's UD-IQ4_XS file: the CPU engine's answers, with a context of 2,048 tokens.  Other cards run it in fast mode ([docs](docs/QWEN4.md#on-an-nvidia-gpu)).
- Qwen3.6-35B-A3B on NVIDIA's A10G and L4, in the container, from Unsloth's UD-Q4_K_M file, in fast mode and in exact mode with the CPU engine's answers ([speeds](docs/GPU-OPS.md#mixture-of-experts-ops-14-16)).
- Gemma 4 26B-A4B on NVIDIA's A10G, L4 and L40S, the 12B on the same cards, and the 31B on the L40S, in fast and in exact mode.  Unsloth's UD-Q4_K_M file of 26B-A4B fits a 24 GB card with a context of 32,768 tokens.  `scripts/tie build MODEL.gguf --form container --gpu nvidia-linux` makes the container ([docs](docs/GPU-OPS.md#gemma-4-12b-31b-26b-a4b)).
- Nemotron 3 Nano 4B on NVIDIA GPUs, from NVIDIA's Q4_K_M file, in a container that you build with `scripts/gpu/container.sh`.  It was run on an A10G, an L4 and an L40S, in fast mode and in exact mode with the CPU engine's answers.  Exact mode starts on these three alone ([docs](docs/GPU-OPS.md#mamba-2-on-sm86-nemotron-3-nemotron-35-granite-40-h)).
- NVIDIA's Nemotron 3.5 Lightning 30B-A3B on NVIDIA's A10G, L4 and L40S, from ggml-org's Q4_0 file, in fast mode and in exact mode with the CPU engine's answers.  It fits a 24 GB card.  You build the container with `scripts/gpu/container.sh`.  Other cards refuse exact mode, and other files of this model don't start on a GPU yet ([docs](docs/GPU-OPS.md#mamba-2-on-sm86-nemotron-3-nemotron-35-granite-40-h)).
- gpt-oss-20b on NVIDIA's A10G, L4 and L40S, from ggml-org's MXFP4 file, in fast mode and in exact mode with the CPU engine's answers.  Make the container with `scripts/tie build`.  Other cards refuse it ([docs](docs/GPU-OPS.md#gpt-oss-on-sm86)).
- The GPU container runs on NVIDIA's Blackwell cards, with Q4_K_M files of Qwen3, Qwen3.5 and Qwen3.5-35B-A3B.  It's the same image as for the other NVIDIA cards, and it picks the kernels by the card.  Exact mode works there for Qwen3 and Qwen3.5, and was checked on an RTX PRO 6000.  With any other model, `TIE_EXACT=1` stops the container, and it says why.  The container itself ran on an RTX PRO 4500 with Qwen3-4B, in fast mode.  Give the card to one container ([docs](gpu/README.md#the-gpu-container)).
- Attestation on Google Cloud's g4-standard-48, a Confidential VM with an NVIDIA RTX PRO 6000.  Google vouches for the VM and NVIDIA for the GPU.  TIE still computes the answers there on the CPU.  The server needs `ATTEST_PLATFORM=google-vtpm`, and `tie verify` takes this evidence only with `--attest-platform google-vtpm`.  The evidence names your Google Cloud project and the VM in clear text ([docs](docs/ATTESTATION.md#google-cloud-with-an-nvidia-gpu)).
- `tie verify --attest` and `--receipt` take the model file you expect: `--model FILE`, or `--model-sha256`.  For Qwen4's second file, the PLE table, it's `--ple` or `--ple-sha256`.  `tie replay --url` takes `--model` and `--ple` too, and compares your files with the receipt ([docs](docs/RECEIPTS.md#replaying)).
- Receipts on a Mac's GPU: `"receipt": true` works with `tie-serve` in exact mode (`TIE_EXACT=1`), for every model that runs there.  They're the CPU's receipts byte for byte, so `tie replay` checks a Mac's answer on a CPU, and the other way round ([docs](docs/RECEIPTS.md)).
- A receipt has the fingerprint of the answer's text, `output.text_sha256`.  `tie verify --receipt` compares it when you give it the whole answer, so a changed word shows without a replay.  Earlier receipts still verify, and the check then says that they don't cover the words ([docs](docs/RECEIPTS.md#the-text)).
- The no-OS image on a confidential VM can prove that an answer is its own.  `tie verify --attest URL --receipt ANSWER --request REQUEST` asks the hardware to sign for that receipt, and fails if anybody changed the request or the answer on the way.  It keeps nothing secret, because the image has no TLS.  It ran on Azure, on an AMD machine; on Intel TDX so far only under QEMU ([docs](docs/RECEIPTS.md#receipts-of-the-no-os-image)).
- The no-OS GPU image can prove what it runs on AWS, with NitroTPM.  AWS signs which image, model, settings and GPU firmware the instance started, and that an answer came from it.  It ran on an A10G, an L4 and an L40S.  Three limits: AWS vouches for this, not a chip maker.  Nobody vouches for the GPU itself.  And the image has no TLS, so others on the way can read the chat, though they can't change it unnoticed.  Receipts need exact mode (`TIE_EXACT=1`), and `tie verify` needs `--attest-platform nitrotpm`.  `--expect` takes one file with everything the image has to prove, and the build writes it beside the image ([docs](docs/ATTESTATION.md#on-awss-gpu-instances)).
- The no-OS CPU image can prove what it runs on AWS too, on Intel, AMD and Graviton instances, with the same NitroTPM evidence and receipts as the GPU image.  AWS vouches for it, not a chip maker: the instance isn't a confidential VM, and AWS can read its memory.  The AMI has to be registered with a TPM.  Ours are from this release on, and an older AMI can't get one.  An AMI with a TPM starts only on instance types that AWS gives one.  While a GGUF model loads, the image needs room for the file and the engine's copy; without it, it starts as before and gives no evidence.  Receipts need exact mode, which the x86-64 images have; the ARM64 images start in fast mode ([docs](docs/ATTESTATION.md#on-awss-cpu-instances)).
- For an NVIDIA GPU's report, `tie verify --fetch-certs` now gets NVIDIA's reference values and checks the GPU's firmware against them, and asks NVIDIA whether a certificate was revoked.  You can keep NVIDIA's answers and check later without a network ([docs](docs/ATTESTATION.md#nvidia-gpu-reports)).
- A container for AMD's Radeon PRO V710 on Azure (Standard_NV24ads_V710_v5), with Qwen3-4B or Qwen3-8B, in fast and exact mode.  It ran on such a machine.  In exact mode it gave the CPU's answers there, and receipts replayed both ways.  Qwen3-4B's image comes with the release, signed.  Qwen3-8B's you build yourself ([docs](docs/GPU-AMD.md#the-container)).
- The GPU containers have an SBOM, provenance and a signed attestation of the model inside, as the CPU images do.  They're also at `public.ecr.aws/jpr5/tie`, under the same tags ([which image for which card](gpu/README.md#the-gpu-container)).
- The Helm chart takes a `strategy` for updates, and has example values for the V710, which haven't run on a cluster yet.
- The no-OS image for confidential VMs measures a GGUF model too.  It used to measure `.asmbin` files only, so with a GGUF file `tie verify` failed.  Build the image again for this ([docs](docs/ATTESTATION.md#the-bare-metal-image)).
- NVIDIA's Nemotron 3.5 Lightning 30B-A3B on CPUs, ARM and x86, from ggml-org's Q4_0 GGUF file (18.9 GB).  It needs about 19 GB of memory.  In fast mode it was faster than llama.cpp, reading and writing, on every CPU we tried, from AWS Graviton, Intel and AMD ([speeds](docs/BENCHMARKS.md#nemotron-35-lightning-30b-a3b-q4_0)).  Exact mode gives the same answers on ARM and x86.  Tools aren't supported ([docs](docs/MODELS.md#nemotron-3-nano-mamba-2-hybrid-gguf)).
- The CPU engines read Q4_0 matrices in GGUF files, for every model family.
- Qwen4-35B-A3B can write faster on an A10G, L4 or L40S: it guesses the token after the next one with an extra layer in its file, and computes two tokens in one pass.  `TIE_DRAFT=1` in the GPU container turns it on; it's off otherwise.  The answers are the same with it.  It gains most on code and arithmetic, and little on a story, which an A10G writes more slowly with it in fast mode ([docs](docs/QWEN4.md#drafting)).

**Changed**
- `make image-server-multi` and `make image-eval-multi` push only with `PUSH=1`, and `scripts/tie build --row` only with `--push`.  Without it, `scripts/tie` writes the image to a file, and `make` asks which you want.
- `tie verify` judges the firmware of AMD's chips by AMD's security bulletins.  It fails when the host could have forged the report, and otherwise a warning names the fixes that are missing.  Azure's chips in westus lack the four newest.  With `--fetch-certs` it also checks AMD's revocation list ([docs](docs/ATTESTATION.md#amds-firmware-levels)).
- On Azure, `tie verify` fails for the no-OS image when the drivers loaded before it (PCR 2) aren't ones you pinned or ones TIE has seen there.  It used to warn ([docs](docs/ATTESTATION.md#the-boot-drivers-on-azure)).
- The no-OS image for confidential VMs answers requests for evidence in the order they came.  On Azure a new report takes up to about two seconds, so requests that come faster wait for each other.  Chats go on meanwhile.
- Exact mode treats a number inside the model that is too small to matter as 0, by one rule on every chip ([docs](docs/EXACT.md#too-small)).  Ordinary answers stay as they were: all 175 reference answers, from 36 model files, came out the same as with 0.1.
- In exact mode, `/v1/decide`, `/v1/rerank` and `/v1/embeddings` can give slightly different numbers for a file with Q6_K tensors, such as a Q4_K_M file.  They now read the same form of the weights for every token.
- When the model's output contains a NaN or an infinity, the request ends with an error: status 500, code `output_not_finite`.  A stream ends with the same error.  Before, you got an answer made from it.  A damaged model file is the likely reason.  On NVIDIA and AMD GPUs, fast mode looks for one when it loads the file.
- `tie verify` on the no-OS image's evidence: when you don't give it the image to compare with, it fails if more than one program booted, on Azure too.  It used to warn.
- The docs say what the no-OS image's evidence for a nonce doesn't show: that your chats are answered by the machine that attests, because the image has no TLS.  For that, check a receipt, or run the server in a container with TLS ([docs](docs/ATTESTATION.md#the-bare-metal-image)).
- On Azure's Cobalt 100 (Neoverse N2: the Dpsv6, Dplsv6 and Epsv6 sizes), prompts are read faster and answers written faster, most of all prompts of 4-bit files in exact mode.  The engine didn't know the chip and took the kernels it keeps for unknown ones.  The answers are the same.  Exact mode takes somewhat more memory for a Q4_K_M file.  It was measured with up to 4 threads on GitHub's runners, not on Azure's own sizes ([speeds](docs/BENCHMARKS.md#neoverse-n2-azure-cobalt-100-december-24-2026)).
- On NVIDIA's L4, fast mode reads the prompts of 7B and 8B Q4_K_M files faster ([speeds](docs/GPU-OPS.md#l4-prompts)).  The answers are the same.
- On NVIDIA's A10G, L4 and L40S, Qwen4-35B-A3B's prompts are read faster, long ones most of all, and exact mode writes faster ([speeds](docs/GPU-OPS.md#qwen4-in-exact-mode)).  Exact mode's answers are the same.
- On NVIDIA's A10G and L4, Qwen3.5-35B-A3B reads long prompts faster, in fast and in exact mode, if the card has room for it beside the context.  A context that the container finds by itself may be up to an eighth smaller for it.
- On NVIDIA's L40S, Qwen3-30B-A3B and Qwen3.5-35B-A3B read prompts and write faster in exact mode, with the same answers ([speeds](docs/GPU-OPS.md#mixture-of-experts-ops-14-16)).
- On NVIDIA's A10G, L4 and L40S, exact mode reads prompts and writes faster, with the same answers ([speeds](docs/GPU-OPS.md#exact-prompt-matrices-through-shared-memory)).
- On NVIDIA's A10G, L4 and L40S, exact mode reads long prompts much faster: SmolLM2-1.7B, Qwen2.5-0.5B and Phi-4-mini most of all, and Llama-3.2-1B, Qwen3-4B and models of their shapes.  The answers are the same ([speeds](docs/GPU-OPS.md#exact-attention-for-long-prompts)).
- On those three cards exact mode writes faster too, most of all after long prompts with SmolLM2-1.7B, Qwen2.5-0.5B and Phi-4-mini.  The answers are the same ([speeds](docs/GPU-OPS.md#exact-attention-for-long-prompts)).
- On NVIDIA's A10G, L4 and L40S, fast mode writes faster after a prompt of more than a few hundred tokens, and the longer the prompt, the more it gains: Llama, Mistral, Qwen2.5, Qwen3, Phi and Granite models, Qwen3-30B-A3B, and Qwen3.5, 3.6 and 3.8 ([speeds](docs/GPU-OPS.md#one-token-after-a-long-prompt-on-sm86-fast-mode)).
- On Apple GPUs, exact mode gives the CPU's bytes for extremely small numbers too.  It reads prompts slightly more slowly in exchange.

**Fixed**
- Fast mode with a Q4_K file on NVIDIA's A10G, L4 and L40S no longer reads a place in the GPU's shared memory that nothing has written, which could happen when a short prompt met a small matrix.  A test found it.  We know of no wrong answer from it.
- `scripts/tie build` labels the image of a model of your own with your licence (`LicenseRef-Weights`).  It said Apache-2.0, whatever the model's licence was.
- `scripts/tie replay --engine` no longer hangs with a model that takes long to load.  `tie replay` never did.
- `scripts/tie check --template-as` works without jinja2, as its message says.  The template is replaced, and the comparison is left out.
- In a conversation with Nemotron 3 or Granite 4.2, spaces and newlines in front of an earlier reply stay in the prompt, as their templates have it.
- `tie verify` says so when a server measures something that this version of `tie` doesn't know, and asks you to update it.  It still doesn't pass.
- `tie verify` compares a Qwen4 model's PLE table with the build manifest's.  Before, it only compared the receipt's table with the measured one.
- On NVIDIA GPUs, fast mode gave wrong answers for Qwen3.5-27B, Qwen3.6-27B and other files of that size, without a warning, from v0.8.0 to v0.8.6.  Unsloth's Q4_K_M file of Qwen3.5-27B is one, LM Studio's of Qwen3.6-27B another.  Don't use what it wrote.  It was so on every card, the A10G, L4 and L40S.  The kernels are corrected, and were checked with Qwen3.8-27B on all three and with those two files on the L4.  Exact mode always refused such a file.  Smaller Qwen3.5 files and Qwen3.5-35B-A3B aren't affected, and neither are CPUs and Apple GPUs.
- When a GPU can't compute an answer, the request ends with an error: status 500, code `engine_error`.  A stream ends with the same error, and there's no receipt.  From v0.8.0 to v0.8.6 you could get an empty, shortened or wrong answer instead, with status 200, when the engine had no kernel for a step, or when the GPU stopped answering.  Since v0.8.4 the container's engine restarts in that second case, but the no-OS image doesn't.  The console or the container's log had a line about it, `ops: no kernel for an op` or `ops: GPU timeout`.
- On NVIDIA GPUs, a Qwen3 file with YaRN scaling ran without that scaling, in fast and exact mode, up to v0.8.6.  Its answers were wrong, and its receipts don't replay on a CPU.  Files without YaRN aren't affected, and CPUs always applied it.
- On NVIDIA GPUs, exact mode didn't give the CPU's answers for a file that mixes weight types inside a layer in an unusual way: `attn_q`, `attn_k` and `attn_v` of different types, or `ffn_gate` and `ffn_up`.  The usual Q4_K_M, Q6_K and Q8_0 files were right, and so was fast mode.
- On a Mac, `tie-serve` starts a Qwen4 model with its second file, the PLE table.  In v0.8.6 it stopped with "needs its PLE table", unless you set `PLE_PATH=TABLE.gguf` yourself ([docs](docs/METAL.md#running-qwen4)).
- gpt-oss with a `response_format` gives the JSON in `content`.  `content` came back empty.
- The GPU containers carry the license of the Go code in their server, in `/licenses`.  It was missing from v0.8.4 to v0.8.6.

## v0.8.6 (December 23, 2026)

**A bug-fix release.  Upgrade and ask again if you use `/v1/decide` on an ARM CPU with a Q8_0 file of Granite 4.0-H or Nemotron 3.**

**Fixed**
- On ARM CPUs, `/v1/decide` gave wrong probabilities for Q8_0 files of Granite 4.0-H and Nemotron 3, from v0.7.0 to v0.8.5: for every question after the first in a request, and for the options after one of several tokens.  A server started with `SLOTS=1` was right.  If you saved decisions from them, ask again.
- A sampled answer can no longer contain a token that you banned or that the format you asked for (`response_format`) rules out.  With `top_p` at 1 it could, very rarely.
- An extremely small `temperature` gives the same answer as 0.  It gave wrong text.
- A Qwen3.5 answer can't turn into nonsense any more when a number inside the model gets extremely small, on CPUs and in exact mode on NVIDIA and Apple GPUs.  The fault was found in the code, and hasn't been seen with a real model.
- The last three fixes, for sampled answers, small temperatures and Qwen3.5, change exact mode too, but only answers that were wrong.  Its arithmetic is still `tie-exact/0.1`, and every other answer is the same as before.  To check a receipt from an earlier release, replay it on that release.  On this one, `tie replay` says when a corrected fault can be why the answers differ ([what was corrected](docs/EXACT.md#corrections-to-01)).
- A damaged model file in TIE's own format (`.asmbin`), whose layers don't start where they should, is refused.  It used to load and give wrong answers.
- On NVIDIA GPUs, `max_tokens` may be larger than the context, as on the CPU, and the answer ends when the context is full.  Such a request got a 400.
- The tool that measures a model's quality, `scripts/eval_quant.py`, no longer mixes up two models with the same file name, and skips a text too short to score.  It and `scripts/make_imatrix.py`, which prepares a model for 4-bit weights, stop instead of writing a file from bad numbers or from no text.

## v0.8.5 (December 23, 2026)

**Upgrade `tie verify` and `tie-attest` first, then check your servers again.**  Up to v0.8.4 it could pass without holding a server to everything you asked for, above all with the no-OS image on Azure.  After you check out v0.8.5, run `make tie-attest` again: `tie verify` won't use one from another release.  It's the tool that changed: your servers and images stay as they are, and evidence you saved can be checked again.

**Changed**
- `tie verify` now fails where it used to pass ([docs](docs/ATTESTATION.md#verifying)):
  - the no-OS image on Azure, unless the image you gave is all that booted;
  - an engine that isn't the manifest's, on every platform;
  - a confidential VM set up so that it can be migrated;
  - an Azure server whose hardware report wasn't made for this check;
  - Intel's collateral past the date Intel gave it.  For evidence saved longer ago, add `--at` with the day you saved it, or `--fetch-certs`.
- `tie verify` stops with status 2 instead of leaving an option out: an empty value (often a shell variable that isn't set), one given twice, a stray word, options that don't go together (`--attest` or `--receipt` with `--url`, `--image` or `--model`), or nothing to check.  Also when `--save` can't write, and when the server redirects.
- `tie verify --image --rerun` exits with status 3 when there's nothing to run again.  It used to exit with 0.
- `tie verify` warns when it compared something with nothing: the server binary, the engine, the manifest, `LLM.CFG`, or, on AWS, the boot drivers.
- `tie replay` compares the whole answer, not just its text.
- `scripts/tie replay` exits with status 2 when it can't read the receipt, the request or the server's answer.  It used to exit with 1, which means "no match".  It also refuses `--engine` together with `--url`.
- `scripts/dist/verify.sh --raw` fails when the signature file isn't beside the download.  It used to pass on the checksum alone, which doesn't show who made the file ([docs](docs/DISTRIBUTION.md#what-a-user-runs-to-verify)).
- The no-OS x86-64 image keeps one copy of the model in memory.  Qwen3-4B runs in 4.2 GiB, and Qwen3-8B in 7.8 GiB, so a 16 GiB machine is enough for it ([sizes](docs/DISTRIBUTION.md#instance-sizes)).
- On AWS's confidential VMs, `tie verify` doesn't warn any more about a launch measurement that TIE has seen there: the line says where and when.  Any other value is still a warning ([docs](docs/ATTESTATION.md#awss-launch-measurements)).
- On Azure, `tie verify` now fails when the launch measurement isn't one you gave or one TIE has seen there.  It used to pass with a warning, though without that check nothing shows that Azure's own vTPM made the evidence.  The line gives the value and the option to pin it ([docs](docs/ATTESTATION.md#azures-launch-measurements)).
- On Google Cloud's Intel TDX, `tie verify` now fails when you give `--rtmr` without `--tdx-measurement`.  On their own, RTMR values can be put there by anyone's firmware.  The line gives the value to add ([docs](docs/ATTESTATION.md#what-an-unknown-launch-measurement-leaves-open)).

**Added**
- Exact mode for Qwen3-30B-A3B and Qwen3.5-35B-A3B on NVIDIA's A10G, L4 and L40S, with the CPU's bytes.  Other GPUs refuse it ([docs](gpu/README.md#what-the-images-serve)).
- `tie verify --server-sha256` and `--engine-sha256` hold a server to the programs you built.
- Receipts on NVIDIA GPUs, in the container and with no operating system.  They're the CPU's receipts byte for byte, so one made on either replays on the other.  The no-OS image has to be a new one ([docs](docs/RECEIPTS.md)).
- Exact mode on the L4 and L40S for every other model file that has it on the A10G, checked against the reference answers ([what was checked](gpu/README.md#what-the-images-serve)).
- The GPU container runs on a Tesla V100 with NVIDIA's 580 driver: Qwen3 Q4_K_M in fast and exact mode, Llama 3 in fast mode.  It picks the card's kernels itself, and `tie build` says whether your file runs there ([docs](gpu/README.md)).
- Attestation and signed receipts on Azure's Intel TDX machines, run on DC2es_v6 and DC4es_v6.  You need a new server image and the new `tie verify` ([docs](docs/ATTESTATION.md#azure)).
- Qwen4-35B-A3B on NVIDIA GPUs with 24 GB, in the container and in fast mode, from Unsloth's UD-IQ4_XS file ([docs](docs/QWEN4.md#on-an-nvidia-gpu)).
- A download for Macs with Apple silicon, on the Mac's own GPU: no Xcode, macOS 26 or newer.  We've run it on an M5; tell us how it does on older chips ([docs](docs/METAL.md#the-download)).
- The no-OS x86-64 image runs on Google Cloud's C3, C4, N4 and C4D, beside N2 ([docs](docs/BAREMETAL-X86.md)).
- Small models on NVIDIA GPUs, in fast and exact mode: Llama-3.2-1B, Granite 3.1-2B, 4.1-3B and 4.2-3B, SmolLM2-1.7B, and Qwen2.5-0.5B from its Q8_0 file ([what was checked](gpu/README.md#what-the-images-serve)).

**Fixed**
- **Rebuild your own no-OS CPU image if it isn't Qwen3 or Qwen3.5.**  An image made with `tie build --raw` from another model family wrote chat prompts in Qwen3's format: it refused every chat, or (Gemma 4, gpt-oss, Phi-4-mini, DeepSeek-R1 distills) answered from a wrong prompt.  Each family now gets its own format, and `tie build --raw` refuses a file whose format it doesn't know.  The images we publish were never affected.
- `tie build --raw` works from an x86-64 or ARM64 Linux host with nothing but Docker and the disk tools installed, and says how much memory the model needs, worked out from its file.
- The GPU engine reads a model file larger than the machine's memory.  It said "cannot read the model file", on a g5.xlarge with either mixture of experts.
- On Azure, a second check within about two seconds of the first could get the earlier report, which `tie verify` refuses.  The server now waits for a fresh one.
- The GPU engine refuses a model file that was cut short, instead of reading past its end.
- On NVIDIA GPUs an answer ends when the context is full, as on the CPU.  A request whose prompt and `max_tokens` together were longer than the context got a 400.
- `tie build` and `tie check` take files with IQ4_XS tensors, and `tie build --gpu` refuses a file the GPU engine doesn't read before building anything, naming the tensor.
- When the GPU is out of memory, the engine says so and how much was missing.  It could say "no kernel for an op".
- When a model doesn't fit in memory, the no-OS x86-64 image says how much it needs and how much there is.
- On Google's C3 the no-OS image's clock ran too fast, so timeouts came early.
- When the no-OS x86-64 image can't start on Google Cloud, it stays up for a minute so you can read why in the serial log.
- `/v1/decide` gave wrong probabilities for every question after the first, and for the options after one of several tokens.  This was Granite 4.0-H and Nemotron 3 on x86 from v0.7.0, and Qwen4 on every CPU and Qwen3.5 and Qwen4 on Apple GPUs from v0.8.0.  If you saved decisions from them, ask again.
- Qwen4 on ARM with a draft model could write other text than without one.
- On Apple GPUs, exact mode could differ from the CPU in the last bits of a Qwen3.5 answer ([docs](docs/METAL.md#subnormals)), and Qwen3 files with YaRN scaling were read without it.

## v0.8.4 (December 23, 2026)

**Upgrade `tie verify` first.**  From v0.6.2 to v0.8.3 it could pass without checking some of the values you gave it: `--pcr`, and on AWS and Google Cloud `--efi`, `--image-digest` and `--config`.  Now those are checked, or the command fails and says why.

**Added**
- Receipts: add `"receipt": true` to an exact-mode request, run it again later with `tie replay`, and get the same bytes.  On a machine that attests, the server signs them, and `tie verify --receipt` checks one offline ([docs](docs/RECEIPTS.md)).
- Attestation on Intel TDX (Google Cloud) and AWS Graviton, beside AMD SEV-SNP ([docs](docs/ATTESTATION.md)).
- NVIDIA GPUs in an ordinary container: `docker run --gpus all`, or Kubernetes.
- Llama 3.x, Qwen2.5, Mistral v0.3, Phi-4-mini, Granite 4.1, Qwen3-Embedding and Qwen3-Reranker on NVIDIA GPUs, in fast and exact mode.  Qwen3-30B-A3B and Qwen3.5-35B-A3B in fast mode ([what was checked](gpu/README.md#what-the-images-serve)).
- Models over 4 GB with no operating system, on CPUs and NVIDIA GPUs.
- Reference answers for all 22 model families, to check your own server against ([docs](docs/EXACT.md#reference-answers)).
- Exact mode's arithmetic has a version, `tie-exact/0.1`, in receipts and `/metrics`.

**Fixed**
- Granite 4.0-H 4-bit files gave wrong exact-mode answers on ARM, from v0.8.0.  If you saved answers from them, record them again.
- The x86 engine hung on Intel TDX machines, from v0.5.5.
- A model the GPU engine can't run stops the container and says why.

## v0.8.3 (December 22, 2026)

**Added**
- Exact mode on NVIDIA GPUs: Qwen3-4B and Qwen3.5-4B give the CPU's bytes on the A10G, L4 and L40S.  Set `TIE_EXACT=1`.
- Qwen4-35B-A3B on ARM and x86 CPUs, from source.

**Fixed**
- On an L4 or L40S, prompts one token longer than a multiple of 512 got a wrong first word.
- Qwen3.5 stopped after 1,024 tokens under Linux with NVIDIA's driver.

## v0.8.2 (December 21, 2026)

**Added**
- NVIDIA GPUs: Qwen3-4B and Qwen3.5-4B boot on the A10G, L4 and L40S with no operating system and no CUDA, on AWS and Google Cloud.
- Qwen3-30B-A3B on ARM and x86 CPUs, from source.
- Tuned kernels for the CPU cores in NVIDIA's GB10.

**Changed**
- The container mirror on AWS moved to `public.ecr.aws/jpr5/tie`.

**Fixed**
- 8-bit models on x86 CPUs that have AVX but not AVX2.

## v0.7.2 (December 12, 2026)

**Added**
- Images with no operating system for Qwen3-4B, Qwen3.5-4B, Qwen3-Embedding and Qwen3-Reranker, on AWS, Azure and Google Cloud.
- A damaged model file stops the start.

## v0.7.1 (December 10, 2026)

**Added**
- Containers for Granite 4.0-H micro, Granite 4.1 3B, Granite 4.2 3B, Nemotron 3 Nano 4B, Gemma 4 E2B and E4B, and gpt-oss-20b.
- Public images on Azure and Google Cloud.

## v0.7.0 (December 9, 2026)

**Added**
- Attestation on AMD SEV-SNP: `tie build --attest`, on Azure, AWS and Google Cloud.
- Context up to 128K tokens.
- Gemma 4 E2B, E4B and 26B-A4B, gpt-oss-20b, Qwen3-Next, Granite 4, and Nemotron 3 Nano 4B and 30B-A3B.
- `tie chip`, which shows what TIE detects about your CPU and what it picks.

## v0.6.2 (December 8, 2026)

**Added**
- Gemma 4 12B container.

**Fixed**
- Two ways a request could take the server down.

## v0.6.1 (December 8, 2026)

**Added**
- `tie build`: your own fine-tuned model in the same images TIE ships.
- Helm chart, structured output from a JSON schema, and speculative decoding with a draft model.
- x86 images with no operating system on Azure and Google Cloud.

## v0.6.0 (December 7, 2026)

**Added**
- Qwen3.6-35B-A3B on ARM and x86.
- Many requests at once in the image with no operating system.
- A container for every model family.

## v0.5.8 (December 6, 2026)

**Changed**
- The image with no operating system is hardened: memory is never both writable and executable, with guard pages, SYN cookies and unpredictable TCP sequence numbers.

## v0.5.7 (December 5, 2026)

**Changed**
- Prompts read faster on Intel CPUs with AMX, and in exact mode on ARM.

## v0.5.6 (December 4, 2026)

**Changed**
- Exact mode has new arithmetic, so its output differs from v0.5.5 in the last digits.
- ARM and x86 have the same modes: `--exact`, `--fast` and `--fast-prompt`.

## v0.5.5 (December 3, 2026)

**Added**
- `/v1/embeddings` and `/v1/rerank`.
- SmolLM2, Granite 3.x and Phi-4-mini.  Larger Qwen3, Qwen2.5 and Llama files.
- The x86 image with no operating system, on AWS.

## v0.5.4 (December 3, 2026)

**Added**
- Mistral 7B v0.3 on ARM.

**Fixed**
- Prompts longer than 8,192 bytes were cut.

## v0.5.3 (December 3, 2026)

**Added**
- Containers, AMIs and raw images for Qwen3-0.6B, Qwen3-1.7B and Kev-4B.
