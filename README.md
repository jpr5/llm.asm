# TIE: Trusted Inference Engine

**An LLM server your security team can sign off on.**  It's built to be audited, secured and trusted: the smallest surface possible, no operating system needed, proof of what's running, and answers that you can replay.  And it's self-hosted: it serves an OpenAI-compatible API inside your own network, on the CPUs and GPUs you already have.  Two forms:

- **A container:** the engine behind a small Go server, one image for ARM64 and x86-64.  Runs anywhere containers run, with TLS and a bearer token built in.
- **A bare-metal image:** the same engine with no operating system at all.  One bootable image holds the engine, network drivers, TCP/IP and an HTTP server, all in assembly, and HTTPS from two components the industry already trusts, [rustls and HACL\*](shared/tls/README.md).  It boots on AWS, Azure and Google Cloud, on ARM64 and x86-64, and [on NVIDIA GPUs](gpu/README.md#ready-made-images).

Site: [trustedinference.ai](https://trustedinference.ai)

[Quick start](#quick-start) · [TIE and llm.asm](#tie-and-llmasm) · [Proof](#proof) · [Models and performance](#models-and-performance) · [What's next](#whats-next) · [Usage](docs/USAGE.md) · [Security](docs/SECURITY.md) · [Verification](docs/VERIFICATION.md) · [Changelog](CHANGELOG.md) · [MIT License](LICENSE)

## Why

- **The smallest surface possible.**  Whatever you run, somebody has to audit, patch and defend.  So TIE leaves out the operating system, the C library, Python, the ML framework and the shell.  The whole system is under 1 MB of code on a CPU server and 9 MB with an NVIDIA GPU.  A typical model server installs 857 MB and 5,700 MB ([how we measured](docs/SIZE.md)).  You patch it by replacing it.
- **Proven parts where it counts.**  None of the encryption in the bare-metal image is ours.  The TLS protocol is [rustls](https://github.com/rustls/rustls), [audited by Cure53](https://cure53.de/pentest-report_rustls.pdf) and [in use at 1Password, Fly.io and FIS](https://memorysafety.org/blog/rustls-adoption-grows).  The cryptography is [HACL\*](https://github.com/hacl-star/hacl-star), formally verified and [built into Firefox, the Linux kernel and WireGuard](https://cordis.europa.eu/project/id/683032/reporting).
- **The same answer on every chip.**  Exact mode gives the same bytes on Intel, AMD, ARM and NVIDIA, at any thread count.
- **Fast.**  Faster than llama.cpp, on x86-64 CPUs and on GPUs.  If you find a case where it isn't, that's a bug, and we'll fix it.  On ARM servers we're measuring again ([benchmarks](docs/BENCHMARKS.md)).
- **Stays in your network.**  No outside API, so no third-party outage, rate limit, price change or data-retention terms.  Works air-gapped.
- **Paid for out of compute you already have.**  An ordinary CPU instance is enough.  No per-token bill.

**Status:** early.  TIE has been audited for security hardening by an independent firm, and it will keep being audited as it changes.  What is and isn't defended: [docs/SECURITY.md](docs/SECURITY.md).  The bare-metal image has [HTTPS of its own](docs/SECURITY.md#https-in-the-image) from v0.9.0 on.  Its encryption comes from audited and formally verified libraries.  What connects them to the image is ours and hasn't had an outside review yet, so keep the image on a private network.

## TIE and llm.asm

TIE started from [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm), a language model engine in pure x86-64 assembly, and the two went in different directions.  **llm.asm goes down into the machine:** a model that boots on your own PC and graphics card, a model inside a hypervisor, even a small neural network inside the Linux kernel.  **TIE goes out onto the network:** a model that runs as a service, in your cloud or your containers, that other systems depend on.  And it's faster than llama.cpp.

**The biggest change is the architecture.**  llm.asm ran on GPUs through a separate hand-written engine for each family of models on each kind of chip.  In TIE's GPU engine those parts come apart:

| Part | What it is | To add one |
|---|---|---|
| Model family | A description of its steps.  Qwen3 is about 75 lines | Write a description |
| Chip | A set of math routines, one table per kind of chip | Write the routines |
| Driver, cloud, server | Each its own piece, behind a fixed interface | Write that piece |

The same description of Qwen3 runs on NVIDIA, AMD and Apple GPUs.  New hardware leaves the models, the server and everything already tested alone, and a reviewer can read a change on its own.  How it fits together: [docs/GPU-OPS.md](docs/GPU-OPS.md).

**What else TIE adds**

- An ARM64 engine, written from scratch in ARM assembly: AWS Graviton, Google Axion, Microsoft Cobalt, Ampere Altra, Apple silicon
- Exact mode across chips, with the arithmetic [written down](docs/EXACT.md), versioned and tested
- Bootable cloud images, with TIE's own network drivers, TCP/IP and HTTP server
- An OpenAI-compatible server with [functions](docs/TOOLS.md) and [JSON schemas](docs/STRUCTURED.md), plus decisions, embeddings and reranking ([server/README.md](server/README.md))
- [Steering](docs/steering-your-model.md): a small file changes how a model answers, and its weights stay as they are.  It's off until you switch it on, and receipts and evidence name the file
- Standard GGUF files, loaded as they are, on CPUs too
- Apple GPUs, through a native macOS program ([docs/METAL.md](docs/METAL.md))
- `tie build`, which turns your own fine-tuned model into the same images we ship

**What's still llm.asm:** the original x86-64 engine, the NVIDIA drivers and many of the GPU kernels, and the idea of booting straight into a model.  Details and credits: [Upstream and license](#upstream-and-license).

**What TIE gives back:** fixes and speedups that help the engine itself are offered to llm.asm.

## Proof

Whoever approves an AI system wants to know what's really running, and whether an answer can be checked later.  Those are two different things, and TIE has one feature for each.

**Attestation: proof of what's running.**  The server measures its engine, model and TLS key at start, and the chip maker or the cloud signs the evidence:

| Machine | Who vouches for it | Run and verified on |
|---|---|---|
| AMD SEV-SNP confidential VM | AMD | AWS, Azure, Google Cloud |
| Intel TDX confidential VM | Intel | Azure, Google Cloud |
| AWS Graviton | AWS | AWS |
| Any EC2 instance with a NitroTPM, with the no-OS image | AWS | AWS |
| Google Cloud's g4-standard-48, with an NVIDIA GPU | Google for the VM, NVIDIA for the GPU | Google Cloud |

Where AWS vouches it isn't a confidential VM: the memory isn't encrypted, and AWS signs the evidence, so `tie verify` accepts it only with `--attest-platform nitrotpm`.  The g4-standard-48 needs `--attest-platform google-vtpm`, and TIE answers there from the CPU so far.  Our no-OS image for its GPU isn't released yet: on a card it gave Qwen3-4B's recorded answers, and evidence that passes every check, in two starts ([docs](docs/GPU-CC.md#what-was-shown-and-where)).  You can build it and start it with `tie start google --gpu g4-standard-48` ([step by step](docs/CONFIDENTIAL-GPU.md)).  Attestation is on by default: every server image finds out by itself whether its machine can prove something, and starts either way.  A container needs the machine's device for it, and its log says which.  `TIE_ATTEST=1` makes the proof a must ([docs](docs/ATTESTATION.md)).  `tie start` sets all of it up, with Qwen3-4B, and on an NVIDIA GPU at AWS with [Qwen3.5-4B and larger models](docs/ATTESTED-GPU.md) too.

```bash
tie build model.gguf --name NAME --base REPO@COMMIT --license FILE
tie verify --attest https://your-server
```

**Receipts: proof of what it said.**  Add `"receipt": true` to a chat request in exact mode, and the answer comes with a small record: fingerprints of the model file, the prompt and the answer, and every setting used.  Anyone with the same model can replay it later and get the same bytes.  Receipts work on CPUs, on NVIDIA GPUs and on the Radeon PRO V710, and one made on any of them replays on the others.

```bash
tie replay answer.json request.json --url http://localhost:8080
```

A receipt shows that an answer follows from its input.  On a server that attests, it's also signed with a key that the evidence names, so saved evidence shows later which engine and model gave the answer.  Neither shows when.

```bash
tie verify --attest https://your-server --save evidence/
tie verify --receipt answer.json --evidence evidence/
```

`tie` is attached to each release ([get it and check it](docs/START.md#get-tie)), or build it with `make tie`.  `tie start` creates such a server in your own cloud account and checks it ([docs/START.md](docs/START.md)).

More: [docs/ATTESTATION.md](docs/ATTESTATION.md), [docs/RECEIPTS.md](docs/RECEIPTS.md).  Step by step: [an NVIDIA GPU server that proves its answers](docs/ATTESTED-GPU.md).

## Quick start

On a Graviton instance, an Apple silicon Mac, or an x86-64 machine with AVX2.  The image picks the right engine, and the model is inside.  To chat:

```bash
docker run --rm -it ghcr.io/jpr5/tie:eval-qwen3-0.6b
```

As an OpenAI-compatible server, then a question from a second window:

```bash
docker run --rm -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 ghcr.io/jpr5/tie:server-qwen3-0.6b
```

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32}'
```

That's for a try on your own machine: `127.0.0.1` keeps it there, and `TIE_NO_API_KEY=1` says that it needs no token.  A server that others reach needs a token and HTTPS, or the token can be read on the way.  With a certificate and its key in `/etc/tie/tls`, readable by user 65532:

```bash
export TIE_API_KEY=$(openssl rand -hex 32)      # clients send: Authorization: Bearer $TIE_API_KEY
docker run --rm -p 8443:8080 -e TIE_API_KEY -v /etc/tie/tls:/tls:ro -e TIE_TLS_CERT=/tls/tls.crt -e TIE_TLS_KEY=/tls/tls.key \
  ghcr.io/jpr5/tie:server-qwen3-0.6b
```

More: [the token](server/README.md#bearer-token), [HTTPS](server/README.md#tls).

For a bigger model, put `qwen3-1.7b` or `qwen3-4b-q4_k_m` in the tag.  Every published image, with its command: `curl -L https://trustedinference.ai/images`.

On a Linux host with an NVIDIA A10G, L4 or L40S, NVIDIA's driver and its container toolkit:

```bash
V=$(basename "$(curl -sLo /dev/null -w '%{url_effective}' https://github.com/jpr5/llm.asm/releases/latest)")   # newest release
docker run --rm --gpus all -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 ghcr.io/jpr5/tie:gpu-qwen3-4b-q4_k_m-$V      # or gpu-qwen3.5-4b-q4_k_m-$V
```

On a Mac with Apple silicon, on its GPU, with macOS 26 or newer (tried on an M5):

```bash
V=$(basename "$(curl -sLo /dev/null -w '%{url_effective}' https://github.com/jpr5/llm.asm/releases/latest)")
F=tie-$V-macos-arm64
curl -fL --remote-name-all https://github.com/jpr5/llm.asm/releases/download/$V/$F.tar.gz{,.sigstore.json}
cosign verify-blob $F.tar.gz --bundle $F.tar.gz.sigstore.json \
  --certificate-identity https://github.com/jpr5/llm.asm/.github/workflows/release.yml@refs/tags/$V \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com &&
  tar xzf $F.tar.gz && $F/bin/tie-serve qwen3-4b-q4_k_m
```

It starts only if [cosign](docs/METAL.md#the-download) (`brew install cosign`) says `Verified OK`: this repository's release workflow made the file.  It downloads the model (2.5 GB) the first time.  Use `curl`, not the browser: macOS stops programs a browser downloaded when Apple hasn't approved them.  More: [docs/METAL.md](docs/METAL.md#the-download).

**Exact mode:** the images pick the fastest mode for the chip, whose answers can differ from exact mode's in the last digits.  Set `TIE_EXACT=1` for exact mode.

### With no operating system, on AWS

The newest releases are public AMIs in us-west-2.  Look up the newest by owner and name:

```bash
AMI=$(aws ec2 describe-images --region us-west-2 --owners 035136508051 \
  --filters 'Name=name,Values=tie-qwen3-4b-q4_k_m-v*-arm64' \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
aws ec2 run-instances --region us-west-2 --image-id "$AMI" --instance-type m7g.large \
  --metadata-options HttpTokens=required --user-data 'TIE_API_KEY=<token>'
```

It answers with HTTPS on port 8443, so open that port to your clients.  The machine makes its key at each start: [how a client knows the right one](docs/build-your-own.md#https-in-a-disk-without-an-operating-system).

Azure, Google Cloud, other regions, and checking an image's signature: [docs/DISTRIBUTION.md](docs/DISTRIBUTION.md).  Commands for each model and cloud: [trustedinference.ai/models](https://trustedinference.ai/models/).

### More ways to run it

| | |
|---|---|
| **NVIDIA GPU**, no operating system | Qwen3-4B and Qwen3.5-4B on A10G, L4 and L40S, on AWS and Google Cloud.  On AWS also gpt-oss-20b, Gemma 4 26B-A4B and, on the L40S, Qwen3.8-27B, and from v0.9.0 on Qwen4-35B-A3B and Muse Glimmer 1.5 30B.  From v0.9.1 on also [NVIDIA's Blackwell cards](docs/ATTESTED-GPU.md#1-start-it) on AWS, for three models: [gpu/README.md](gpu/README.md#ready-made-images) |
| **NVIDIA GPU**, in a container | Ready-made for Qwen3-4B and Qwen3.5-4B ([above](#quick-start)), on Kubernetes too.  From v0.8.7 on those two also run on [NVIDIA's Blackwell cards](gpu/README.md#rtx-pro-6000-blackwell), and there are containers for gpt-oss-20b, Gemma 4 26B-A4B, Qwen3.8-27B, Qwen4-35B-A3B and Nemotron 3.5 Lightning, and from v0.8.9 on for Muse Glimmer and Gemma 4 31B, [which download their model at the first start](gpu/README.md#images-that-download-their-model).  On an RTX PRO 4500 Blackwell gpt-oss-20b, Gemma 4 26B-A4B, Qwen4 and Lightning run too, and with files of your own Qwen3.5-35B-A3B, Qwen3.6-35B-A3B and Nemotron 3 Nano 4B ([what each card runs](gpu/README.md#what-the-images-serve)).  On an L4, A10G or L40S most of them answer several people at once by themselves, up to four.  Each then has a shorter context than one person alone would: on an L4 in fast mode Qwen3.5-9B has 118,784 tokens for each of four in the place of 262,144, and Qwen3.6-35B-A3B 9,216 for each of two in the place of 14,336; `TIE_SLOTS=1` gives all of it to one ([more](docs/GPU-OPS.md#the-container-as-it-comes)).  Other models with `tie build`: [gpu/README.md](gpu/README.md#the-gpu-container) |
| **AMD Radeon PRO V710**, on Azure | A container for Qwen3-4B and 8B, Qwen3.5-4B, Ornith 1.5 9B and Qwen3.6-35B-A3B.  Qwen3-4B's is ready-made from v0.8.7 on, the others you build yourself: [docs/GPU-AMD.md](docs/GPU-AMD.md#the-container) |
| **Apple GPU** | A program for your Mac ([above](#quick-start)), or `make metal-macos` from source.  It runs GGUF files of Qwen3 to Qwen4, gpt-oss, Gemma 4, Llama and more: [docs/METAL.md](docs/METAL.md) |
| **Kubernetes** | `helm install tie oci://ghcr.io/jpr5/charts/tie --set model=qwen3-0.6b-q8_0`: [docs/kubernetes.md](docs/kubernetes.md) |
| **Your own fine-tuned model** | `tie build` makes the same images we ship: [docs/build-your-own.md](docs/build-your-own.md) |

### From source

```bash
git clone https://github.com/jpr5/llm.asm.git && cd llm.asm
make inference                     # Linux on x86-64 (nasm, ld) or ARM64 (GNU as, ld)
./build/asm-llm -m model.gguf -p "Hello" -n 64
make server                        # build/server/server
```

ARM needs ARMv8.2-A with dotprod and LSE (Graviton2 or newer); x86 needs AVX2, FMA and F16C.  Builds for older chips, modes, thread counts and NUMA: [docs/USAGE.md](docs/USAGE.md).  Tests: [docs/TESTING.md](docs/TESTING.md).

## Models and performance

TIE runs standard GGUF files as they are: Qwen, Llama, Mistral, Gemma, Muse Glimmer, gpt-oss, Granite, Nemotron, Phi, SmolLM2, and embedding, reranking and decision models.  DeepSeek V4.1 Flash runs on CPU servers with 300 GB of memory, in exact mode.  The whole list, and what runs on which GPU: [docs/MODELS.md](docs/MODELS.md).

On Intel and AMD servers with 48 and 64 cores it writes 11% to 105% faster than llama.cpp and reads prompts 10% to 119% faster, in fast mode with six models.  With no operating system it answers 15.5 to 22.5 s after launch, against 50 s on Linux.  Every table, with machines and commands: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## What's next

- **Proof from the chip makers for a GPU server,** on NVIDIA's Blackwell cards in confidential mode

Need something that isn't here?  [Ask for it](https://github.com/jpr5/llm.asm/issues/new).

## What's in the repository

| Path | What it is |
|---|---|
| `aarch64/` | The ARM64 engine, and its bare-metal image ([design](aarch64/DESIGN.md)) |
| `01-qwen3-inference/`, `shared/` | The x86-64 engine, from llm.asm |
| `x86/` | The x86-64 bare-metal image |
| `gpu/` | The GPU engine: NVIDIA, AMD and Apple ([gpu/README.md](gpu/README.md)) |
| `server/` | The Go server ([server/README.md](server/README.md)) |
| `docker/`, `deploy/` | Container images, Helm chart, AWS templates |
| `server/cmd/tie/` | The program `tie`: start, build, verify and replay |
| `00-engine/`, `02-`, `03-` | llm.asm's own work |

## Upstream and license

The x86-64 engine, the `.asmbin` format, the exporter, the GPU drivers and engine in `00-engine/`, and phases 02 and 03 are the work of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) and its contributors, under the MIT license.  TIE's changes to the x86-64 engine and the exporter are described in [docs/USAGE.md](docs/USAGE.md#x86-64-engine) and [docs/MODELS.md](docs/MODELS.md#exporter).  TIE's GPU images build on llm.asm's drivers and kernels; the CPU engine and images build to the same bytes with or without them.  The phases are documented in the [upstream README](https://github.com/alesha-pro/llm.asm#readme).

The Qwen3.5 format (`.asmbin` v3), its exporter support and the x86 Qwen3.5 kernel are the work of tcsenpai (upstream pull requests [#5](https://github.com/alesha-pro/llm.asm/pull/5) and [#6](https://github.com/alesha-pro/llm.asm/pull/6)).

This repository includes upstream's code up to its last MIT commit, `c875cf6`, and keeps its original name.  Upstream's experiments 04 to 06 aren't part of TIE and aren't here any more.

**License:** [MIT](LICENSE).  Copyright for the upstream code stays with its authors.
