# Distribution

How the appliance reaches users, and the tooling for it in
`scripts/dist/`. `.github/workflows/release.yml` runs the scripts on every
tag `v*`; what has and has not been run is under
[Tested and not tested](#tested-and-not-tested).

No script or tracked file holds the project name, the owner account or a
registry: the workflow takes them from repository variables, a run by hand
from the environment or from `scripts/dist/config.local.sh`, which git
ignores. The examples below write `OWNER`, `PROJECT` and so on for them;
the values chosen are under [Decisions](#decisions-for-the-owner).

Three forms ship:

- **Container images**: the engine behind the Go server (`server`), or the
  engine alone (`eval`), with the weights inside. One image per model row
  and kind, for linux/amd64 and linux/arm64 where both engines can read the
  model file.
- **A raw disk image**: the no-OS UEFI image, for ARM64 or x86-64, with the
  engine and one model on a FAT partition; for two models also with the
  NVIDIA GPU engine ([GPU images](#gpu-images)). The release workflow attaches it, gzipped and
  signed, to the GitHub release of the tag; the AMI, the Azure gallery image
  and the Google Compute Engine image are made from it.
- **A Mac program**: TIE on the Apple GPU, without a model
  ([the Mac download](#the-mac-download)).

Contents: [Settings](#settings) · [Model matrix](#model-matrix) ·
[Registries](#registries-one-canonical-two-mirrors) · [Tags](#tags) ·
[Signing](#signing-and-attestations) · [Verifying](#what-a-user-runs-to-verify) ·
[Per cloud](#using-the-containers-on-each-cloud) · [Raw image](#the-raw-image) ·
[Mac download](#the-mac-download) · [Licences](#licences-of-what-is-shipped) · [Secrets and size](#what-is-in-an-image-and-what-is-not) ·
[The bearer token](#the-bearer-token) · [Scripts](#scripts) ·
[Azure and Google Cloud](#azure-and-google-cloud-in-the-release) ·
[Before the tag](#before-the-tag) ·
[Tested and not tested](#tested-and-not-tested) · [Decisions](#decisions-for-the-owner)

## Settings

| Variable | Meaning | Default |
|---|---|---|
| `PROJECT` | project name: image names, file names, cloud resource names | none, required |
| `OWNER` | account or organisation on the canonical registry | none, required |
| `REGISTRY` | canonical registry host | `ghcr.io` |
| `IMAGE_NAME` | repository name on the registry | `$PROJECT` |
| `SOURCE_URL` | source repository; also fixes the signer a user verifies | `https://github.com/$OWNER/$PROJECT` |
| `VERSION` | engine version, `MAJOR.MINOR.PATCH`, no `v` | the tag `v*` on `HEAD` |
| `MIRRORS` | mirror repositories, space separated | empty |
| `COPYRIGHT_NOTICE` | copyright line of this project's own code in the notices | none, required |
| `LABEL_NS` | prefix of the model labels | `io.github.$OWNER.$PROJECT` |
| `WEIGHTS` | the model file of the row being built | none |
| `COSIGN_KEY`, `COSIGN_PUBKEY` | signing with a key instead of keyless | empty |

These are the release scripts' own names.  For `tie build --row` run by hand each has `TIE_` in front (`TIE_PROJECT`, `TIE_WEIGHTS`);
`scripts/dist/tie.sh` starts `tie` with the names of this table.

The cloud wrappers add `AWS_PROFILE`, `AWS_REGION`, `BUCKET`,
`PUBLISH_REGIONS`; `SUBSCRIPTION`, `LOCATION`, `RG`, `GALLERY`,
`PUBLISHER_EMAIL`, `EULA_URL`; `GCP_PROJECT`, `GCP_LOCATION`. Each script's
header lists its own. Every script takes `--dry-run` as its first argument
and then prints the commands that would change something.

## Model matrix

`scripts/dist/models.tsv` is the list the scripts read. A row is one model
file: a model, a weight type and where the file comes from. `ship` in that
file is `yes` for the rows whose container images the release builds,
`hold` for rows that need a decision or a first real run, `no` for rows
that cannot be built.

Four kinds of file:

- **export**: this project's own `.asmbin`, made by
  `scripts/export_weights.py` from the Hugging Face checkpoint. Both
  engines read it.
- **gguf**: a stock GGUF file of another publisher, shipped as it is, pinned
  by `scripts/dist/pins/ROW.tsv` (repository, commit, file, sha256, size).
  Both engines read GGUF; `arch` is the engine build (`qwen35` for Qwen3.5
  and Qwen3-Next files on x86-64, `qwen3`, the default build, for Qwen3,
  Llama, Qwen2, Mistral, Granite (3.x, 4.0-H, 4.1, 4.2), Phi-4-mini,
  Gemma 4, gpt-oss and Nemotron 3 Nano files).
- **fetch**: a GGUF file too large for an image. The server image carries
  no model, only the pinned URL, size and sha256 of its pin file, and
  downloads and checks the file into `/models` on first start
  ([Fetch rows](#fetch-rows)).
- **kev**: an export with a Kev adapter merged in, plus the head file.
  Server image only: the `eval` image and the raw image have no
  `/v1/systemone`.

"Q4_K_M" in the request for this plan and "Q4_K" here are not the same
file. A Q4_K_M file is llama.cpp's mix (Q4_K with some Q6_K tensors) and
exists only as GGUF, and the Q6_K tensors run as Q8_0 (on x86, every
tensor of a projection group that holds one). The
project's own 4-bit export is Q4_K (`--quant q4_k`), an `.asmbin` both
engines read. Both are listed; which of them ships is open.

What was verified is taken from [VERIFICATION.md](VERIFICATION.md),
[MODELS.md](MODELS.md) and [BAREMETAL.md](BAREMETAL.md), not re-run.
The release builds the rows of `DIST_ROWS`, starts each server image on both
architectures and asks it a question, and boots the Qwen3-4B and x86-64
Qwen3.5-4B raw images on AWS, Azure and Google Cloud.

| Row | File | Platforms | Container images | Raw image | Engine with these real weights |
|---|---|---|---|---|---|
| `qwen3-0.6b-q8_0` | export, 643 MB | amd64, arm64 | server and eval images from the first release; arm64 run on an Apple M5, amd64 on an EPYC, output hashes of the native binaries | booted on AWS c7g.xlarge and c7g.16xlarge, Azure Standard_D2pls_v5, Google c4a-standard-4; answer equal to the Linux binary's | Graviton2-5, M5, EPYC |
| `qwen3-1.7b-q8_0` | export, 1.8 GB | amd64, arm64 | server and eval images from the first release; run as above | published for both architectures | Graviton2-5, M5, EPYC |
| `qwen3-4b-q8_0` | export, 4.3 GB | amd64, arm64 | not released: the 4-bit row `qwen3-4b-q4_k_m` ships instead | none | Graviton2-5, M5, EPYC |
| `qwen3-0.6b-q4_k` | export, 423 MB | amd64, arm64 | never built | booted on c7g.xlarge, answer equal to the Linux binary's | Graviton2-5 (ARM). x86 Q4 kernels: development host only |
| `qwen3-1.7b-q4_k` | export, 1.1 GB | amd64, arm64 | never built | not booted | Graviton2-5, M5; perplexity measured ([MODELS.md](MODELS.md#quality)). x86: development host only |
| `qwen3-4b-q4_k` | export, 2.5 GB | amd64, arm64 | never built | not booted; over GitHub's 2 GiB per asset, uploaded in parts | Graviton2-5. x86: development host only |
| `qwen3-0.6b-q4_k_m` | gguf | arm64 | never built | no run recorded | Graviton3: perplexity within 0.2% of llama.cpp's on the same file ([VERIFICATION.md](VERIFICATION.md#quality-against-llamacpp)) |
| `qwen3-1.7b-q4_k_m` | gguf (Unsloth), 1.1 GB | arm64 | never built | the stock file booted on c7g.xlarge, answer equal to the Linux binary's, 40.6 tokens/s | Graviton3: perplexity within 0.4% of llama.cpp's on the same file ([VERIFICATION.md](VERIFICATION.md#quality-against-llamacpp)) |
| `qwen3-4b-q4_k_m` | gguf (Unsloth), 2.5 GB | amd64, arm64 | server and eval images from release 0.7.2 (pinned in `pins/qwen3-4b-q4_k_m.tsv`), smoke-tested on both architectures by the release | the stock file built by `raw-image.sh` for both architectures and booted under QEMU (arm64 on an Apple M5 Max with HVF, x86-64 under TCG): a chat completion from each ("Paris."); 3884 MiB in use on arm64; 4259 MiB on x86-64, on an EC2 m7i.large ([Instance sizes](#instance-sizes)). Raw images from release 0.7.2; the release booted both architectures' AMIs and cloud images, as a user would, on AWS m7g.large and m7i.large, Azure Standard_D2ps_v5 and Standard_D2as_v7 and Google c4a-standard-2 and n2-standard-2, and each answered | no quality run recorded |
| `qwen3.5-2b-q8_0` | gguf (Unsloth), 2.0 GB | amd64, arm64 | server image from 0.6.0, Qwen3.5 build of the x86 engine | none | Graviton2-5, M5, EPYC: golden token ids of the Hugging Face reference; the GGUF on the x86 Qwen3.5 build gives the export's image byte for byte ([MODELS.md](MODELS.md#on-the-x86-64-engine)) |
| `qwen3.5-2b-q4_k_m` | gguf (Unsloth) | arm64 | never built | no run recorded | Graviton3: perplexity within 0.1% of llama.cpp's on the same file ([VERIFICATION.md](VERIFICATION.md#quality-against-llamacpp)). Its Q4_K matrices run as Q4_K; the Q5_K and Q6_K ones become Q8_0 |
| `qwen3.5-4b-q4_k_m` | gguf (Unsloth), 2.7 GB | amd64, arm64 | server and eval images from release 0.7.2 (pinned in `pins/qwen3.5-4b-q4_k_m.tsv`), smoke-tested on both architectures by the release; the x86-64 server runs the engine's Qwen3.5 build | the stock file built by `raw-image.sh` for both architectures (x86-64: the image of the engine's Qwen3.5 build, `BMX_ENGINE=asmllm-qwen35`) and booted under QEMU as `qwen3-4b-q4_k_m`: a chat completion and a streamed one ("Paris"); 3406 MiB in use on arm64; 3369 MiB on x86-64, on an EC2 m7i.large. On the ARM image prompts are read one token at a time (the prompt-chunk buffers of the extra sequences do not fit, [BAREMETAL.md](BAREMETAL.md#requests-at-once)). Raw images from release 0.7.2; the release booted the x86-64 image on AWS m7i.large, Azure Standard_D2as_v7 and Google n2-standard-2, and each answered. The arm64 image is not on a cloud yet (the release boots one arm64 image, Qwen3-4B's, which has the same boot file) | no quality run recorded |
| `kev-0.8b-q8_0` | kev export, 814 MB + 2 MB head | amd64, arm64 | server image only; never built. Pinned (`pins/kev-0.8b-q8_0.tsv`); `fetch-weights.sh` made the file on a Graviton4 machine. `ship` still `hold` | none (no `/v1/systemone` in the image) | Graviton4, Sapphire Rapids: the same answers in exact mode ([EXACT.md](EXACT.md#reference-answers)). Accuracy: development host only, x86-64 natively, ARM64 under qemu |
| `kev-4b-q8_0` | kev export, 4.5 GB + 5 MB head | amd64, arm64 | server image only, in every release; pinned in `pins/kev-4b-q8_0.tsv` ([Kev rows](#kev-rows)) | none: no `/v1/systemone` in the bare-metal image | Graviton3: the server on the real weights, `transfer-v4` accuracy 0.840 against Kev's 0.838 (MODELS.md). x86 engine on c7a and c7i: 0.838 and 0.837, median 4.7 s and 5.2 s per request |
| `qwen3-embedding-0.6b-q8_0` | export, 643 MB | amd64, arm64 | server image from 0.5.7, raw images from 0.7.2; pinned in `pins/qwen3-embedding-0.6b-q8_0.tsv`. Built on c7i and c7g from the pinned export; `smoke.sh` passed on both (`/v1/embeddings`, the same numbers on both) | the pinned export built by `raw-image.sh` for both architectures and booted under QEMU's TCG: `smoke.sh` passed on arm64, x86-64 answered the same request (`smoke.sh`'s 120 s per request is too short for x86-64 under TCG); 1781 MiB in use on arm64, 2520 MiB on x86-64. Request by request (49 requests and errors, `bm_test.py server --vec-only`) the same bytes as `server/` on this export, on both architectures under TCG. Not on a cloud yet | Graviton3, Graviton4, c7i, c7a: cosine 0.9985 or more against Hugging Face ([VERIFICATION.md](VERIFICATION.md#embeddings-and-reranking-point-score-v1embeddings-v1rerank)) |
| `qwen3-reranker-0.6b-q8_0` | export, 643 MB | amd64, arm64 | server image from 0.5.7, raw images from 0.7.2; pinned in `pins/qwen3-reranker-0.6b-q8_0.tsv`. Built on c7i and c7g; `smoke.sh` passed on both (`/v1/rerank`, the same scores on both) | as the embedding row: `smoke.sh` passed on arm64 under TCG, x86-64 answered the same request; 1781 MiB in use on arm64, 2520 MiB on x86-64; the same bytes as `server/` request by request under TCG on both architectures. Not on a cloud yet | Graviton3, Graviton4, c7i, c7a: scores within 0.048 of Hugging Face, the same order ([VERIFICATION.md](VERIFICATION.md#embeddings-and-reranking-point-score-v1embeddings-v1rerank)) |
| `qwen2.5-0.5b-instruct-q8_0` | gguf (Qwen), 676 MB | amd64, arm64 | server image from 0.6.0 | none | Graviton4, EPYC Genoa, Sapphire Rapids: output matches an independent reference ([MODELS.md](MODELS.md#llama-3x-and-qwen25-gguf)) |
| `mistral-7b-instruct-v0.3-q8_0` | gguf (bartowski), 7.7 GB | amd64, arm64 | server image from 0.6.0 | none | Graviton4, c7i, c7a: output matches an independent reference ([MODELS.md](MODELS.md#mistral-v03-gguf)) |
| `phi-4-mini-instruct-q8_0` | gguf (bartowski), 4.1 GB | amd64, arm64 | server image from 0.6.0 | none | Graviton4, c7i, c7a: output matches an independent reference ([MODELS.md](MODELS.md#phi-4-mini-gguf)) |
| `granite-3.1-2b-instruct-q8_0` | gguf (bartowski), 2.7 GB | amd64, arm64 | server image from 0.6.0 | none | Graviton4, c7i, c7a: output matches an independent reference ([MODELS.md](MODELS.md#smollm2-and-granite-3x-gguf)) |
| `qwen3.6-35b-a3b-ud-q4_k_m` | fetch (Unsloth), 22.1 GB, and its guessing layer (ggml-org), 2.0 GB, both downloaded on first start | amd64, arm64 | server image from 0.6.0 (no model inside); no smoke run in the release (a hosted runner has neither the disk nor the 25 GiB of memory) | none | M5 Max (ARM engine): correct answers, 24.4 GiB peak; x86 engine reads the same file ([MODELS.md](MODELS.md#qwen36-35b-a3b-mixture-of-experts-gguf-arm-and-x86-engines)) |
| `gemma-4-12b-it-q4_k_m` | gguf (Unsloth), 7.1 GB | amd64, arm64 | server image from 0.6.2; baked in like Mistral's 7.7 GB file (under GHCR's 10 GB per layer) | none: the file (7,121,861,440 B) would go on the disk in parts ([BAREMETAL.md](BAREMETAL.md#models-of-4-gib-and-more)); not built or booted | M5 Max, Graviton4, c7i, c7a and GitHub's runners: one md5 of the exact-mode logits on every machine; 6 of 8 greedy answers equal llama.cpp's on the same file ([VERIFICATION.md](VERIFICATION.md#gemma-4-real-files)) |
| `gemma-4-e2b-it-q8_0` | gguf (ggml-org), 5.0 GB | amd64, arm64 | server image from release 0.7.1; run as `granite-4.0-h-micro-q8_0` (4.6 GB in use). linux/amd64 smoke-tested by the v0.7.1 release | none: the file (4,967,491,520 B) would go on the disk in parts ([BAREMETAL.md](BAREMETAL.md#models-of-4-gib-and-more)); not built or booted | M5 Max: 6 of 8 greedy answers equal llama.cpp's; one md5 of the exact-mode logits on GitHub's runners, Graviton4 and Sapphire Rapids ([VERIFICATION.md](VERIFICATION.md#gemma-4-real-files)) |
| `gemma-4-e4b-it-q8_0` | gguf (ggml-org), 8.0 GB | amd64, arm64 | server image from release 0.7.1; run as `granite-4.0-h-micro-q8_0` (7.5 GB in use). linux/amd64 smoke-tested by the v0.7.1 release | none, as `gemma-4-e2b-it-q8_0` | as E2B |
| `gpt-oss-20b-mxfp4` | fetch (ggml-org), 12.1 GB, downloaded on first start | amd64, arm64 | server image from release 0.7.1 (no model inside; the file is over GHCR's 10 GB per layer). Built with `scripts/tie build` as linux/arm64 and run under Docker on an Apple Mac (16 GB limit): it downloaded and checked the file, `smoke.sh` answered, 11.4 GB in use at most, and `tie verify` matched the served manifest in exact mode (a fetch row records no reference answer). linux/amd64 smoke-tested by the v0.7.1 release; the release smokes it on both runners | none, as `gemma-4-e2b-it-q8_0` | Graviton4, Sapphire Rapids, M5 Max, GitHub's runners: one md5 of the exact-mode logits; 5 of 8 greedy answers equal llama.cpp's ([MODELS.md](MODELS.md#gpt-oss-gguf)) |
| `granite-4.0-h-micro-q8_0` | gguf (IBM), 3.4 GB | amd64, arm64 | server image from release 0.7.1. Built with `scripts/tie build` as linux/arm64 and run under Docker on an Apple Mac (16 GB limit): `smoke.sh` answered, 3.3 GB in use, and with `TIE_EXACT=1` `tie verify` found the reference answer. linux/amd64 smoke-tested by the v0.7.1 release (the release's smoke job is its first run) | none | Graviton3/4, M5, Sapphire Rapids, Zen 4: the same exact-mode bytes; 9 of 10 greedy answers equal llama.cpp's ([MODELS.md](MODELS.md#granite-40-h-mamba-2-hybrid-gguf)) |
| `granite-4.1-3b-q4_k_m` | gguf (IBM), 2.1 GB | amd64, arm64 | server image from release 0.7.1; run as `granite-4.0-h-micro-q8_0` (2.3 GB in use). linux/amd64 smoke-tested by the v0.7.1 release | none | M5: token ids equal llama.cpp's, 6 of 10 greedy answers equal; x86-64 engine only on generated files ([MODELS.md](MODELS.md#granite-41-and-42-gguf)) |
| `granite-4.2-3b-q4_k_m` | gguf (IBM), 2.2 GB | amd64, arm64 | server image from release 0.7.1; run as `granite-4.0-h-micro-q8_0` (2.5 GB in use). linux/amd64 smoke-tested by the v0.7.1 release | none | M5: token ids equal llama.cpp's, 7 of 10 greedy answers equal; x86-64 engine only on generated files |
| `nemotron-3-nano-4b-q4_k_m` | gguf (NVIDIA), 2.8 GB | amd64, arm64 | server image from release 0.7.1; run as `granite-4.0-h-micro-q8_0` (3.7 GB in use). linux/amd64 smoke-tested by the v0.7.1 release. NVIDIA Nemotron Open Model License as `WEIGHTS-LICENSE.TXT` | none | M5 Max, Graviton4, Sapphire Rapids: the same exact-mode bytes; 8 of 10 greedy answers equal llama.cpp's ([MODELS.md](MODELS.md#nemotron-3-nano-mamba-2-hybrid-gguf)) |

Reading it:

- Revisions: `models.tsv` pins the Hugging Face commit for Qwen3-0.6B and
  1.7B (the ones `scripts/ci_fetch_model.sh` uses) and the bases of the two
  Kev rows, whose pin files hold every revision and checksum; the pin file
  of a gguf or fetch row holds its file's commit, sha256 and size. A row
  without either must have them recorded before it ships.

The Dockerfile's settings for rows other than a Qwen3 `.asmbin`:

- `--build-arg MODEL_ARCH=qwen35` builds the Qwen3.5 x86 engine for the
  amd64 image;
- the weights directory may hold one stock `.gguf` instead of an `.asmbin`
  (`docker/export_weights.sh`);
- a Kev head `NAME.asmbin.kev` beside the `.asmbin` goes to
  `/model/model.asmbin.kev`, and `--build-arg TIE_KEV_HEAD=` sets the server's
  `TIE_KEV_HEAD`;
- `--build-context licenses=DIR` puts the licence files into `/licenses`.

### Fetch rows

A fetch row's image is the Dockerfile's `server-fetch` target: engine,
server, Debian's CA list for HTTPS, an empty `/models` (a volume, owned by
the server's user) and `TIE_MODEL_URL`, `TIE_MODEL_SHA256`, `TIE_MODEL_SIZE`,
`TIE_MODEL_PATH=/models/FILE` from the pin file. On first start the server
downloads the file, continues a cut transfer, checks size and sha256 and
only then serves ([server/README.md](../server/README.md#model-file-downloaded-at-start)):

    docker run --rm -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 -v tie-models:/models ghcr.io/jpr5/tie:server-qwen3.6-35b-a3b-ud-q4_k_m

A Qwen4 model is two files. The second line of its pin file, with `ple` as
the sixth field, pins the PLE table: any repository, the file with its folder
there, and a size. The image then has `TIE_PLE_URL`, `TIE_PLE_SHA256`, `TIE_PLE_SIZE` and
`TIE_PLE_PATH` too, labels `LABEL_NS.model.ple.sha256`, `.bytes` and `.url`, and
the table's own paragraph in `NOTICE.TXT`. `FETCH_SMOKE_MAX` is compared with
the sum of both files.

A model's [guessing layer](USAGE.md#the-models-own-guessing-layer) in a file of
its own has a line too, with `mtp` or `mtp-cpu` as the sixth field. The image
then has `TIE_MTP_URL`, `TIE_MTP_SHA256`, `TIE_MTP_SIZE` and `TIE_MTP_PATH`,
the labels `LABEL_NS.model.mtp.sha256`, `.bytes` and `.url`, and a paragraph in
`NOTICE.TXT`. With `mtp-cpu` the CPU engines' images have it, with `mtp` the
NVIDIA container too. The server starts without the layer, and says so in its
log, when the file can't be downloaded or has no room on the volume: answers are the same without it, and slower. A file in its
place that isn't the pinned one stops the start. For another model in such an
image (`TIE_MODEL_URL` or `TIE_MODEL_PATH` of your own) set `TIE_MTP_URL` and
`TIE_MTP_PATH` to nothing; the Helm chart does that with `modelFile`.

The signed image pins the file by its sha256, so the signature covers the
weights as it does for a baked image. The volume serves every later
release that pins the same file. Without network access to Hugging Face,
put the file into the volume first; it is checked the same way.

The release's `smoke` job runs a fetch row's image only when its file fits
a hosted runner: at most 13 GB (`FETCH_SMOKE_MAX` in the workflow's plan
job), so the model plus the server stay inside the runner's 16 GB of
memory. That job frees the runner's disk first, gives the container a
volume and waits up to 40 minutes for the download and the answer.
`gpt-oss-20b-mxfp4` (12.1 GB, over GHCR's 10 GB per layer, so not baked)
is smoked this way; `qwen3.6-35b-a3b-ud-q4_k_m` is not.

Why Qwen3.6-35B-A3B is not baked in: ghcr.io takes at most 10 GB per layer
and allows 10 minutes per layer upload, so the 22.1 GB file would have to
be split across layers, and the engines map one model file. A baked image
needs a loader that maps a file split into parts at consecutive addresses
(both engines), and a release step that streams the parts into
deterministic, uncompressed layers without holding the file several times
on a runner's disk; then each part's digest is the same in every release,
nothing is pushed again, and users upgrading pull only the engine layers.

### Rows past a hosted runner

A row whose model needs more than a hosted runner's 16 GB of memory gets
no image until it has run somewhere that holds it. Four rows are pinned
and `hold` until then, each a fetch row (download on first start, as
`qwen3.6-35b-a3b-ud-q4_k_m`):

| Row | File | Memory | Before `ship` turns `yes` |
|---|---|---|---|
| `nemotron-3-nano-30b-a3b-q4_k_m` | Unsloth's Q4_K_M, 24.6 GB | 25.6 GB on x86-64 (Q5_0 experts kept), about 33 GB on ARM64 | the fetch image on a 64 GiB machine per architecture (r7g.2xlarge, r7i.2xlarge): `smoke.sh`, then `TIE_EXACT=1` and the same bytes on both |
| `gemma-4-26b-a4b-it-q8_0` | ggml-org's Q8_0, 26.9 GB | not measured; the model page sizes it at 32 GB | the same, 64 GiB per architecture |
| `qwen3-next-80b-a3b-instruct-q4_k_m` | Unsloth's Q4_K_M, 48.5 GB | 48.9 GiB peak on x86-64, 48.7 GiB on ARM64 | the same on 128 GiB machines (r7g.4xlarge, r7i.4xlarge) with a 100 GB disk; the Qwen3.5 build of the x86 engine (`arch` `qwen35`) |
| `qwen4-35b-a3b-ud-q4_k_m` | Unsloth's UD-Q4_K_M, 23.7 GB, and the PLE table in its second file, 11.5 GB | 31.6 GiB peak on ARM64, 32.2 GiB on x86-64 at the image's 8,192-token context after a 3,220-token prompt (the IQ4_XS, Q5_K and Q6_K experts become 8-bit rows; the table stays mapped) | run on Dec 22, 2026 on r8g.2xlarge and r7i.2xlarge, from images built there: first start (both files downloaded and checked, ready after 152 s and 180 s), `smoke.sh`, `tie verify`, a restart on the cached files, `TIE_EXACT=1` with the same answers on both. Left: the decision to ship |

The release does not smoke them (over `FETCH_SMOKE_MAX`), as for
Qwen3.6-35B-A3B. A GitHub larger runner (64 GB) would let the release
smoke the first two on x86-64; it is paid by the minute, so it is not set
up. Each also needs a Helm preset and its model page's image once it ships.

### Kev rows

A Kev row is built from the Qwen3.5 base and the Kev checkpoint, both at
pinned commits, by `scripts/export_weights.py --kev` inside the release job
(`fetch-weights.sh`). The pins are in `scripts/dist/pins/ROW.tsv`, one line
per file, tab-separated:

    Qwen/Qwen3.5-4B-Base  1001bb4d...  config.json                                   -
    Qwen/Qwen3.5-4B-Base  1001bb4d...  model.safetensors-00001-of-00002.safetensors  df547074...
    ...
    jaredpalmer/kev-4b    6cfce5c2...  head.pt                                       dd633435...
    export                -            kev-4b-q8_0.asmbin                            4953166a...
    export                -            kev-4b-q8_0.asmbin.kev                        d2049279...

A repository must be the row's `upstream` or `extra_upstream`, each with
one commit; where `models.tsv` pins the upstream revision the pin file must
agree. The sha256 of a file is the LFS checksum Hugging Face reports. A
file stored without one (`config.json`, the index, `tokenizer_config.json`,
`adapter_config.json`) has `-` and is pinned by its commit alone, which is
allowed only when the export is pinned too: every byte that goes into the
export is then checked through the export's checksum. Every line is checked
before the first download, every download against its sha256, and the
exported `.asmbin` and `.kev` against the `export` lines. The two commits go
into the image labels, the model attestation and the notice.

The exports pinned are the files that were validated: for Kev-4B the export
run on Graviton (accuracy 0.840 on `transfer-v4`, [MODELS.md](MODELS.md#kev-decision-models)),
for Kev-0.8B the one MODELS.md names. A release job whose export differs
fails before anything is pushed. The merge of the adapter rounds as the machine's
BLAS does: the pinned Kev-4B comes out on GitHub's `ubuntu-26.04` (packages for x86-64-v3)
and not on Ubuntu 24.04 (December 29, 2026). So the jobs that make model files and images
name that runner, and `ubuntu-26.04-arm`, and don't move with `ubuntu-latest`. Before they go to
another one, export each Kev row there. Kev-4B is pinned to the Hugging Face
`main` of `jaredpalmer/kev-4b` (`6cfce5c2`); Kev's card names Kev 1.0 as
`139fdd94`, and the adapter and head are the bytes that were validated (the
`.kev` header holds their checksums).

Sizes: the image layer holding the model is 4.5 GB: under ECR Public's
10,000 MiB per layer [2] and Cloud Run's 9.9 GB [5], and close to the
4.3 GB layer of `qwen3-4b-q8_0` that GHCR already holds. The release
job downloads the base weights in bfloat16 (about 8.5 GB), writes the
4.5 GB export, deletes the downloads, and builds, on a runner whose disk it
has freed first. There is no raw image: the bare-metal image has no
`/v1/systemone`. (The file's size is no obstacle: it would be stored in
[parts](BAREMETAL.md#models-of-4-gib-and-more).)

## Registries: one canonical, two mirrors

| | Role | Why |
|---|---|---|
| GitHub Container Registry (`ghcr.io`) | canonical: images are built into it and signed there first | beside the source and the release workflow; the workflow's own token can push; storage and bandwidth for the Container registry are free at present [1] |
| Amazon ECR Public (`public.ecr.aws`) | mirror | pulls from inside AWS without Docker Hub's limits; 50 GB of storage per month free, anonymous pulls up to 500 GB per month, 5 TB with an AWS account [2] |
| Docker Hub (`docker.io`) | mirror | the default registry of most tools; Cloud Run takes it directly [5]. Its pull limits and storage terms were not checked here |

A mirror holds **the same digest**, not a rebuild. `scripts/dist/mirror.sh`
copies the manifest list from the canonical repository by digest, under the
same version tag, and fails unless the mirror then reports the canonical
digest.

Which tool copies: `crane copy` by default.

- It copies a manifest list with every platform image and the buildx
  attestation manifests byte for byte, so the digest cannot change; it
  needs no Docker daemon and is one static binary; `crane digest` gives the
  check.
- `COPY_TOOL=skopeo` (`skopeo copy --all --preserve-digests`) does the same
  where skopeo is already installed.
- `COPY_TOOL=imagetools` (`docker buildx imagetools create -t DST SRC@DIGEST`)
  needs nothing beyond Docker. It is meant for assembling lists, so the
  script's digest check matters most there.

None of the three was run (`crane` and `skopeo` are not installed on the
development host and the Go module proxy is not reachable from it).

Signatures are not copied. `sign.sh` runs after `mirror.sh` and signs the
digest in every repository, so each registry holds the signature beside the
image and `cosign verify` works against any of them.

Sizes to plan with: an image is its weights plus about 8 MB. The published
Qwen3 Q8_0 images are 615 MB, 1.8 GB and 4.3 GB per platform. Both
platforms of a row share the layer with the model file, so a registry stores it
once. Releases later than v0.8.6 share it with each other too: the file and its
folder get a fixed date in the image (`Dockerfile`, `scripts/gpu/container.sh`),
and two dry runs of different commits gave the same digest. Up to v0.8.6 the
date was the build's, so each release stored every model again: v0.8.6 added
72 GB to each registry. Nothing deletes old releases from ECR Public, which held
about 810 GB of them on December 25, 2026, and only 50 GB a month are free. The largest layer
(4.3 GB) is under ECR Public's 10,000 MiB per layer [2] and under Cloud
Run's 9.9 GB for images from Docker Hub or a remote repository [5].

## Tags

One repository, `REGISTRY/OWNER/IMAGE_NAME`, as today. A tag names the
kind, the row and the engine version:

| Tag | Example | Moves? |
|---|---|---|
| `KIND-ROW-vVERSION` | `server-qwen3-0.6b-q8_0-v0.1.0` | never. `build-push.sh` and `mirror.sh` refuse to write over one (`build-push.sh` takes up one that is this release's own, for a job run again: [below](#running-a-failed-release-job-again)) |
| `server-ROW-vVERSION-attest`, `server-ROW-attest` | `server-qwen3-4b-q4_k_m-v1.2.3-attest` | as the two others.  Another name of the same image, for the rows of `DIST_ATTEST_ROWS`: up to v0.9.1 it was an image of its own, [with attestation](#images-with-attestation-and-the-program-tie) |
| `KIND-ROW` | `server-qwen3-0.6b-q8_0` | follows the newest release of that row |
| `KIND-MODEL` | `server-qwen3-0.6b` | follows the newest release of the model's Q8_0 row. These are today's tags (`server-qwen3-0.6b`, `eval-qwen3-1.7b`), so existing commands keep working |

- `ROW` is model, then weight type: `qwen3-1.7b-q4_k`, `qwen3.5-2b-q8_0`.
- A decision model is a row like any other, named by the model:
  `server-kev-0.8b-q8_0-v0.1.0`, moving tags `server-kev-0.8b-q8_0` and
  `server-kev-0.8b`. There is no `eval-kev-*` image.
- There is no `latest`: an image without a model in its tag does not exist.
- The moving tags are set by `promote.sh` only after the digest verifies, and
  after the release is out: the workflow's `promote` job, one release at a time.
  Two releases that run side by side can't put them back to the older one.
- Nothing moves back.  What follows the newest release (the moving tags,
  GitHub's "latest", the Compute Engine image family) stays where it is while a
  release with a higher number is published: a fix release of an older line,
  such as a 1.4.4 after 2.0.0, has only its own version tag, a release that
  isn't "latest", and a Compute Engine image in no family.  Azure's `latest` and
  Helm take the highest version by themselves.  `newest-release.sh` asks GitHub
  each time, right before a tag, "latest" or a family would move, and stops the
  job when it gets no answer.  An image goes into no family either while a newer
  release's image is in it, also if that release isn't out yet.
- A version is the engine's. New weights for an old engine version (a
  re-export, another upstream revision) need a new version; the version
  tag is not reused.
- Production pins `@sha256:...`; the version tag is for people.

Open: one repository per kind or per model would give each its own pull
count and its own page on Docker Hub and the ECR Public gallery. The
single repository was kept because today's tags live in one.

### The list on the site

`https://trustedinference.ai/images` is a plain-text list of the published
images: per model row and kind, the reference (the moving tag `KIND-ROW`,
else the newest version tag), what it is, the other tags and versions, and
for a server image its `docker run` line; then the mirrors and the package
page. `images.sh` builds it from the registry's tags (`crane ls`, without
the `sha256-*` signature and attestation tags) matched against
`models.tsv`, so a row's description comes from the same file the release
builds from; a tag that matches no row is listed as it is. The list holds
no date and changes only when the tags do.

The release workflow's `site` job runs after the image jobs, also when some
of them failed, and `site-images.sh` commits the list as `images` at the
top of the `gh-pages` branch: only that file, only when it changed, as
`github-actions[bot]`, on top of the branch as fetched. A push refused
because the branch moved is tried again on the new tip, three times; nothing
is force-pushed, so a squash of `gh-pages` by hand stays as it is. One such
job runs at a time across releases (concurrency group `gh-pages-images`).
Its permissions: `contents: write` and `packages: read`.

## Signing and attestations

**Keyless in CI (the plan).** `.github/workflows/release.yml` signs with
cosign and the OIDC identity of its own run: Fulcio issues a short-lived
certificate that names the workflow file and the ref, the signature goes to
the public transparency log, and there is no key to keep. A user verifies
"signed by the release workflow of `SOURCE_URL` at a tag `v*`". Cost: the
signer's identity is the repository path, so renaming or moving the
repository changes what users must type, and the log entry is public.

Every workflow takes cosign from `scripts/ci/cosign.sh`: one version, by
its sha256 for each platform. `signing.yml` tries it without a release, when
that version or the signing scripts change: it checks the signatures of the
releases that are out, signs an image and a file of its own, and checks them
as below with this version and with the oldest ones allowed below. Its
signatures name `signing.yml`, so no check of a release takes them. Releases
up to 0.8.6 were signed with cosign 2.5.2, in its older format; the commands
below take both formats.

**A key instead.** `COSIGN_KEY` (a file or a KMS URI) makes `sign.sh` and
`raw-image.sh` sign with it; users verify with `COSIGN_PUBKEY`. This works
from a workstation and survives a repository move, and somebody must hold,
rotate and publish the key. `sign.sh` refuses keyless signing outside a
GitHub Actions run unless `KEYLESS_INTERACTIVE=1`, because the certificate
would then name a person's account.

What gets signed and attached:

| | By | Where |
|---|---|---|
| Signature over the image index digest | `cosign sign`, in every repository | registry |
| Model attestation: row, model, weight type, sha256 and size of the weights, upstream and its revision, licences, version, commit | `cosign attest --type SOURCE_URL/attestations/model/v1` | registry |
| Provenance (`--provenance=mode=max`) and SBOM (`--sbom=true`) | buildx, at build time | inside the image index; not signed by themselves, covered by the signature over the index |
| The same facts as OCI labels (`org.opencontainers.image.source`, `.revision`, `.version`, `.licenses`, `LABEL_NS.model.name`, `.quant`, `.sha256`, `.bytes`, `.format`, `.upstream`) | `build-push.sh` | image config |
| Raw image: `cosign sign-blob` bundles (`.sigstore.json`) of the `.img.gz` and the `.img`, their `.sha256`, the `.json` | `raw-image.sh`, keyless in the release workflow | GitHub release |

The SBOM of a `FROM scratch` image with an assembly binary will be nearly
empty; what a scanner can find is the Go build information inside
`/server`. `mode=max` provenance records the build arguments and the build
definition. None of the arguments is a secret, but the first real
attestation should be read before anything is made public
(`docker buildx imagetools inspect IMAGE --format '{{ json .Provenance }}'`).

## What a user runs to verify

For what we release, `OWNER/PROJECT` in the commands below is `jpr5/llm.asm`, and an image is `ghcr.io/jpr5/tie:TAG`.  Ready to paste:

    cosign verify ghcr.io/jpr5/tie:server-qwen3-0.6b \
      --certificate-identity-regexp '^https://github\.com/jpr5/llm\.asm/\.github/workflows/release\.yml@refs/tags/v' \
      --certificate-oidc-issuer https://token.actions.githubusercontent.com

The program `tie`: [START.md](START.md#get-tie).  The same for any project:

    cosign verify REGISTRY/OWNER/IMAGE_NAME:server-qwen3-0.6b \
      --certificate-identity-regexp '^https://github\.com/OWNER/PROJECT/\.github/workflows/release\.yml@refs/tags/v' \
      --certificate-oidc-issuer https://token.actions.githubusercontent.com

or, from a checkout, the same plus the model attestation and the list of
buildx attestations:

    PROJECT=... OWNER=... sh scripts/dist/verify.sh REGISTRY/OWNER/IMAGE_NAME:server-qwen3-0.6b
    PROJECT=... OWNER=... sh scripts/dist/verify.sh --raw PROJECT-qwen3-0.6b-q8_0-v0.5.1-arm64.img.gz
    gunzip -k PROJECT-qwen3-0.6b-q8_0-v0.5.1-arm64.img.gz
    PROJECT=... OWNER=... sh scripts/dist/verify.sh --raw PROJECT-qwen3-0.6b-q8_0-v0.5.1-arm64.img

`--raw` checks the file against the `.sha256` beside it and its signature in
the `.sigstore.json` bundle. The checksum shows that the download is whole. Only
the signature shows that this repository's release workflow made the file, so
without the bundle the check fails (`CHECKSUM_ONLY=1` for an image you built).
From v0.9.4 on the checksum is signed, too (`.sha256.sigstore.json`), and with it the
file's name: a file of another model or release under this name is refused.
Use cosign 3.1.3 or newer, or 2.6.5 or newer of the 2.x line:
[older ones](https://github.com/sigstore/cosign/security/advisories/GHSA-fx35-mq7g-6g98)
can be made to accept a file somebody else signed.
Older ones may also not find or read the signatures of releases after 0.8.6.
Without a checkout:

    cosign verify-blob --bundle FILE.sigstore.json FILE \
      --certificate-identity-regexp '^https://github\.com/OWNER/PROJECT/\.github/workflows/release\.yml@refs/tags/v' \
      --certificate-oidc-issuer https://token.actions.githubusercontent.com

The weights inside an image can be checked against the attested sha256:

    docker create --name m IMAGE && docker cp m:/model/model.asmbin - | tar -xO | sha256sum

(that last line was not run here).

### Right after a release: registries that lag

A registry that has only just received a signature or an attestation can
answer "not there" for a while. In the 0.5.0 release the job for
`eval-qwen3-1.7b-q8_0` failed its verification on the ECR Public mirror:
the signature was found, the model attestation was not ("no model
attestation by the expected signer"), and minutes later the `.att` manifest
with the `model/v1` predicate was there. `cosign attest` reads the `.att`
tag before it writes it, so a cached "not found" for that tag is the likely
cause; that was not confirmed.

`verify.sh` therefore takes `VERIFY_WAIT=SECONDS` (the release workflow
sets 300 for its verify and promote steps; a user's run defaults to 0). It
repeats a check, after 5, 10, 20 and then every 30 seconds, until that much
time was spent waiting, but only while cosign reports that nothing is there
yet:

| cosign says | means | `verify.sh` |
|---|---|---|
| `no signatures found` | no signature for the digest | waits |
| `no matching attestations: ` with nothing after it | no attestation (cosign reads a missing one as an empty list) | waits |
| `none of the attestations matched the predicate type: ..., found: https://sigstore.dev/cosign/sign/v1` | the signature is there and verified, the attestation is not there | waits |
| `no matching signatures exist` | the attestation is there and verified, the signature is not there | waits |
| `image tag not found`, `MANIFEST_UNKNOWN` | the registry does not know the digest | waits |
| HTTP 429 or 5xx, a timeout, a reset connection | the registry is busy | waits |
| `no matching signatures: ...` | a signature is there and does not verify (another signer, a bad signature) | fails at once |
| `no matching attestations: <reason>` | what is there does not verify | fails at once |
| `none of the attestations matched the predicate type`, any other type found | attestations of another type only | fails at once |
| anything else | | fails at once |

cosign 3 keeps a signature and an attestation as referrers of the image: on a
registry without the referrers API (ghcr.io) in an index under the tag
`sha256-DIGEST`. `signing.yml` sees these messages from both kinds of
registry.

### Running a failed release job again

The cloud jobs (`ami`, `azure`, `gcp`) go on where they stopped:
`publish-aws.sh`, `publish-azure.sh` and `publish-gcp.sh` write down each image that they make
in the file `IDS` (`IMG.ids.txt` beside the image, without it): the id that the cloud gave it
(on Azure, which gives a version none, the time at which it was made) and the raw image's sha256.
Run again, they take up what stands there and refuse any other image of that name, because
anybody who may make images in the account can give one a name and a description. The
workflow hands the file from one attempt of a job to the next, as the artifact `ids-JOB-NUMBER`.
A new run of the workflow doesn't have it: delete the image, or, if you know that it was made of
this raw image, add the line that the refusal prints. They take the raw image from the draft release, and hold it to the sha256 that the
job which built it wrote down as an artifact of the run (`made-ROW-ARCH`): a release's
files can be exchanged, and another image of the release is signed too. What passes through a
bucket has a key that no other run has (`dist/32 hex digits/NAME`). S3's SHA-256 of it, or
Google's MD5, has to be the file's after the upload, and the object has to be the very same one after the
import (when it was written; its generation); otherwise no AMI is registered, or the Google image gets neither its
family, its description nor its users, and the object stays, because it is somebody else's. The snapshot or
image that was made of it stays too, private: the log names it. `gpu-amis.yml` asks for an instance type
without capacity for almost two hours more, once the other images are public; after that, start the
workflow again with `-f rows=ROW`.

A job that fails after its push (mirror, sign, verify, promote) can be run
again from the Actions page ("Re-run failed jobs") without deleting
anything. `build-push.sh` finds the version tag and, instead of refusing,
takes it up: it builds nothing, writes the digest behind the tag to
`build/dist/ROW/KIND.digest` with the model attestation's predicate, and the
later steps go on with that digest. `mirror.sh` already skips a mirror that
holds it. The rule:

1. every platform image behind the tag has this build's labels:
   `org.opencontainers.image.revision` (the commit), `.version`, `.ref.name` (the
   tag), and `LABEL_NS.model.sha256` (the weights just fetched), **and**
2. either its digest is the one that an earlier attempt of the same workflow run
   wrote down: the job keeps the digest that its own build gave as an artifact of the
   run, `pushed-KIND-ROW`, and `build-push.sh` gets it as `PUSHED_DIGEST`; or it
   carries a valid cosign signature by this
   ref's release workflow (the workflow passes
   `CERT_IDENTITY_REGEXP` for exactly `release.yml@<this ref>`).

Any other existing version tag is refused as before; `FORCE_TAG=1` still
builds over it. Labels can be written by anyone who can push to the
repository, as can the image itself, so they never decide alone
(`LABEL_NS.build.run`, the run's URL, is only there to be read); the artifact can only
be written by the run's own jobs, and the signature only be made by the
workflow. When a job stopped between its push and that artifact, the tag has
neither: delete the tag, and run the job again. The import image is taken up when
its index is made of the digests that the run's two builds wrote down
(`scripts/ci/index-of.sh`), a GPU container by the same kind of artifact.
A re-run signs and attests the digest once more, so a digest
taken up after its signing step carries two signatures and two model
attestations from the same identity.

The 0.5.0 release predates this: a re-run of its jobs runs the scripts as they were at
`v0.5.0`. Its `eval-qwen3-1.7b-q8_0` image was signed, so it is finished by
hand with `promote.sh` (which verifies first), from a checkout with logins
on both registries:

    PROJECT=tie OWNER=jpr5 SOURCE_URL=https://github.com/jpr5/llm.asm VERSION=0.5.0 \
    MIRRORS=public.ecr.aws/jpr5/tie DIGEST=sha256:<the digest of the job> \
    CERT_IDENTITY_REGEXP='^https://github\.com/jpr5/llm\.asm/\.github/workflows/release\.yml@refs/tags/v0\.5\.0$' \
    VERIFY_WAIT=300 sh scripts/dist/promote.sh qwen3-1.7b-q8_0 eval

## Using the containers on each cloud

| Service | Pulls from | Note |
|---|---|---|
| AWS ECS, EKS | any registry the node or task can reach: GHCR, ECR Public, Docker Hub | ECR Public keeps the pull inside AWS. A private ECR repository is not required |
| AWS Lambda | a private ECR repository in the function's own region only [3] | and a Lambda image needs the Lambda runtime interface; the server image is a plain HTTP server. Not a target |
| Google Cloud Run | Artifact Registry or Docker Hub directly; other registries through an Artifact Registry remote repository [5] | Google's page also says public GHCR images deploy directly and are cached for up to an hour; that is recent, check it before relying on it |
| Google GKE | any registry | |
| Azure AKS, Container Apps | public registries, GHCR among them | not checked here |

So: GHCR alone serves Azure and Kubernetes anywhere; the ECR Public mirror
is for AWS; the Docker Hub mirror is for Cloud Run and for tools that
assume Docker Hub. A user who needs Lambda-style or private-registry
deployment copies the image by digest into their own registry
(`crane copy`), and the signature still verifies against the canonical
one.

On Kubernetes the Helm chart in `deploy/helm/tie` runs any server image
([kubernetes.md](kubernetes.md)). Once a release is published, the
workflow's `chart` job packages it with the release number as version and
appVersion (so its images default to that release's version tags), pushes
it to `oci://REGISTRY/OWNER/charts/tie` and signs it keylessly like the
images. A new ghcr.io package starts private; make it public once.

## The raw image

The canonical artifact is the raw disk image file, one per row with a
`raw` form. The GitHub release of a tag carries, per row:

    PROJECT-ROW-vVERSION-ARCH.img.gz                the image, gzip -9n
    PROJECT-ROW-vVERSION-ARCH.img.gz.sha256         sha256sum format
    PROJECT-ROW-vVERSION-ARCH.img.gz.sigstore.json  cosign bundle
    PROJECT-ROW-vVERSION-ARCH.img.sha256            of the unpacked image
    PROJECT-ROW-vVERSION-ARCH.img.sigstore.json     cosign bundle of the unpacked image
    PROJECT-ROW-vVERSION-ARCH.img.json              what is inside: arch, model, sha256 sums, commit

ARCH is `arm64` and, for a row whose platforms include `linux/amd64`,
`amd64` too (from 0.5.7; `RAW_ARCH=amd64` for `raw-image.sh` and the
`publish-*.sh`). The image is GPT with one FAT32 EFI system partition:
`\EFI\BOOT\BOOTAA64.EFI` (arm64, `make baremetal-a64`, both engine modes in
one file) or `\EFI\BOOT\BOOTX64.EFI` (amd64, `make baremetal-x86`: the AVX2
engine, which turns on its AVX-512 kernels at run time where the CPU has
them; [BAREMETAL-X86.md](BAREMETAL-X86.md)), `\LLM.CFG`, `\MODEL.BIN`,
`\MODEL.CRC` (its check file: one CRC32C per 64 KiB, so the image refuses
to boot a damaged model; [BAREMETAL.md](BAREMETAL.md#the-model-check)); a
model of 4 GiB or more goes on in parts of 4000 MiB, `\MODEL.BIN`,
`\MODEL.BIN.2` ... ([BAREMETAL.md](BAREMETAL.md#models-of-4-gib-and-more)),
`\LICENSES\`. `LLM.CFG` has `mode`, `model_path`, `port`, `model_name` and `engine_args`
only: no token, and the token lookup in the instance metadata left on
(`metadata=auto`, the default). `engine_args=--fast` on arm64, as the server
picks there; `engine_args=--exact` on amd64, which runs on any x86-64 CPU with
AVX2 (`--fast` needs AVX-512 VNNI, and on a Q8_0 file every mode gives the
same bytes). `set-config.sh IMG engine_args=--fast-prompt` changes it in a copy. Every cloud image is made
from the unpacked file, so what runs on a cloud is what was checksummed and
signed. The file is not reproducible bit for bit: `mkfs.fat` picks a volume
id and writes timestamps.

The release workflow's `raw` job runs, for each row of the release with a
`raw` form and each of its two architectures, `fetch-weights.sh` and then `raw-image.sh` with
`STEPS="build pack"`; on a tag also `sign`, `verify.sh --raw` on both files
with exactly this ref's identity, and `upload`. The upload step refuses an
image whose `LLM.CFG` has `api_key=`, `metadata=off` or `metadata_addr=`
(`cfg_gate` in `config.sh`, the check of `publish-*.sh`), and a `.img.gz`
that does not unpack to the checked `.img`. A `draft` job creates the
release as a draft beforehand if the tag has none. Nothing is public
until the `publish` job runs: it needs every image and raw job to pass and,
with `DIST_AMI_ROLE_ARN`, the `boot` job, which launches the new us-west-2
AMI of one raw row per boot file (arm64; on x86-64 the engine's Qwen3 build
and, for qwen35 rows, its Qwen3.5 build), the one that needs the most memory
([Instance sizes](#instance-sizes)), on that row's instance type, with a
token in the user data and port 8080 open to the runner only, waits up to
10 minutes for the answer `smoke.sh` asks of the row, and always terminates
the instance and deletes its security group. It also needs the `smoke` job: each server image of the
run, on each platform, pulled by its version tag on a runner of that
architecture (`ubuntu-26.04`, `ubuntu-26.04-arm`; no emulation), started,
and asked what its model answers by `smoke.sh ROW URL`: three texts to
`/v1/embeddings` for an embedding model (unit vectors, the query nearer the
passage that answers it), a query and three documents to `/v1/rerank` for a
reranker (the answering document first, above 0.5), `/v1/models` for a Kev
row, a chat completion for every other row (gpt-oss: `reasoning_effort`
low and 256 tokens, since it reasons before it answers). A fetch row is
run only up to `FETCH_SMOKE_MAX` ([Fetch rows](#fetch-rows)). A draft whose notes are still a placeholder
gets GitHub's generated notes; the release is marked latest. Any failure
leaves the draft for a re-run. A job run again replaces its files on a
draft; on a published release it refuses any file name that is there
already. Run from the Actions tab on a branch, the job builds and packs
only. Its permissions: `contents: write` (the upload) and `id-token: write`
(keyless signing); the checkout keeps no token and only the upload step
gets one.

GitHub allows a release asset just under 2 GiB, any number of them up to
1000, with no limit on the total or on bandwidth [4]. A `.img.gz` of 2 GiB
or more is uploaded in parts (`split`, `.img.gz.part-aa` ...), put
together again with `cat`; the Q8_0 rows released so far are under it.

Then, per cloud, a wrapper that refuses to run without `PUBLISH=yes` and
first prints what it would create:

| | AWS | Azure | Google Cloud |
|---|---|---|---|
| Wrapper | `publish-aws.sh` | `publish-azure.sh` | `publish-gcp.sh` |
| Public form | a public AMI per region | an image version in a Compute Gallery shared as a community gallery | an image in a family, in a project, with `roles/compute.imageUser` for `allAuthenticatedUsers` |
| How the file gets in | S3, then `aws ec2 import-snapshot` (RAW), then `register-image` with the rig's parameters | `azure/vhd.py` (fixed VHD), page blob, `az sig image-version create` | `gcp/pack.py` (`disk.raw` in a tar.gz), Cloud Storage, `gcloud compute images create` |
| Recurring cost | EBS snapshot storage per GB-month, in every region that has a copy | gallery image versions are charged as snapshot storage, per replica and per region [7] | custom image storage per GB-month |
| One-time cost | S3 upload, inter-region copy | blob storage during the upload | Cloud Storage during the upload |
| Who pays for use | whoever launches | whoever deploys | whoever creates instances |

What the clouds' documents say:

- **AWS.** An AMI is regional: to offer it in another region it is copied
  there and shared there. An AMI with encrypted volumes cannot be public.
  "Block public access for AMIs" is on by default for new accounts and for
  accounts without public AMIs, per region, and must be turned off in each
  region before an AMI there can be made public; a change takes up to 10
  minutes; turning it on again later leaves the AMIs that are public public;
  under an Organizations declarative policy it cannot be changed in the
  account [6]. Public AMIs get a deprecation date two years after creation,
  and AWS removes the public sharing of an AMI from which no instance was
  launched for six months or more [6]. An account may hold only so many
  public AMIs per region, deprecated ones included: the Service Quotas
  quota `ec2` `L-0E3CBAB9` ("Public AMIs"), 5 by default and 500 per
  region for the release account; the total of public and private AMIs is
  50,000 [6].
  `publish-aws.sh` checks every region first (read-only): it stops if EBS
  encryption by default is on (the imported or copied snapshot would be
  encrypted) and, unless `UNBLOCK_PUBLIC_AMIS=yes`, if sharing is blocked.
  With `UNBLOCK_PUBLIC_AMIS=yes` it runs `aws ec2
  disable-image-block-public-access` in the blocked regions and waits for
  `unblocked`. It registers the AMI with `--imds-support v2.0` (the image
  asks for its token with an IMDSv2 session; `IMDS_SUPPORT=none` leaves it
  out), puts the raw image's sha256 into the AMI's description, which any
  account can read with `describe-images`, and writes the AMI ids with the
  owner account to `IMG.aws.txt` for the release. `AMI_ID=ami-...` copies
  and publishes an AMI made before with `VISIBILITY=private`, so the
  private AMI can be booted and tried first.
  Before anything is created it also reads the account's public AMI quota
  in every region (5 if it cannot be read) and counts the account's public
  AMIs there, deprecated ones included; if one more does not fit in a
  region it stops, names the region, the count and the quota, and creates
  nothing. Each AMI gets a deprecation time `DEPRECATE_AFTER_DAYS` days
  out (default 365; 0 leaves AWS's two years). A deprecated AMI drops out
  of default listings but still launches by its id, so an id someone wrote
  down keeps working; the release's `IMG.aws.txt` lists the ids per
  version.

  From 0.5.7 a raw row has an x86-64 AMI too (`--architecture x86_64`,
  named `...-amd64`, booted by the release on a c7i.large). The `public` job
  makes AMIs public in one pass (`public-amis.sh`): every arm64 row first,
  then the amd64 rows, each in `models.tsv` order. The release account's
  quota is 500 public AMIs per region, so every AMI of a release goes
  public; the order matters only if the quota ever fills, when the arm64
  0.6B and 1.7B AMIs go first and a row that does not fit stays private
  with a warning.

  The release makes its AMIs in us-west-2 only (`DIST_AMI_REGIONS`; every
  extra region adds its own snapshots to the storage bill). Once the
  `boot` job passed, the `prune` job (`prune-amis.sh`) keeps the AMIs of
  the ten newest release versions of each row and architecture (the
  repository variable `DIST_AMI_KEEP`, 10 when unset), the release's own,
  the last ones of each exact version with support
  ([below](#exact-versions-with-support)),
  and the newest public AMI of each row and architecture in each region
  (so a region keeps a public AMI when the quota left the newer ones
  private), and deregisters the others and deletes their snapshots, in
  us-west-2 and in us-east-1 and eu-west-1, where releases up to 0.6.0
  also had copies. An AMI's snapshot is 1 to 2 GB, a few cents a month, so
  ten releases cost little; the limit only stops the bill growing without
  end. An older release's AMIs are removed, but its raw images stay on its
  GitHub release, and the import image makes one into an AMI in the user's
  own account ([Your own AMI](#your-own-ami)). To launch a public AMI in
  another region, a user copies it into their own account there:

  ```bash
  aws ec2 copy-image --source-region us-west-2 --source-image-id ami-... --region eu-central-1 --name tie-qwen3-0.6b-q8_0-arm64
  ```

<!-- public-amis:limited (switched off)
  To launch the newest released AMI of a model without an id, look it up
  by owner and name (the owner is `tie-release`, 035136508051). End the
  name with the architecture: from 0.5.7 `tie-<row>-v*` alone also matches
  the x86 AMI.

  ```bash
  AMI=$(aws ec2 describe-images --region us-west-2 --owners 035136508051 \
    --filters 'Name=name,Values=tie-qwen3-0.6b-q8_0-v*-arm64' \
    --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
  aws ec2 run-instances --region us-west-2 --image-id "$AMI" --instance-type c7g.xlarge \
    --metadata-options HttpTokens=required --user-data 'TIE_API_KEY=<token>'
  ```

  The name filter is `tie-<row>-v*-arm64` (or `-amd64`, with a c7i or c7a
  instance type); adding `--include-deprecated` also
  finds AMIs past their deprecation time.

  While AWS holds the account to its default public AMI quota, only recent
  releases are public; any release can be made into an AMI in the user's own
  account: [Your own AMI](#your-own-ami).
/public-amis:limited -->
<!-- public-amis:open -->
  To launch the newest released AMI of a model without an id, look it up
  by owner and name (the owner is `tie-release`, 035136508051). End the
  name with the architecture: from 0.5.7 `tie-<row>-v*` alone also matches
  the x86 AMI.

  ```bash
  AMI=$(aws ec2 describe-images --region us-west-2 --owners 035136508051 \
    --filters 'Name=name,Values=tie-qwen3-0.6b-q8_0-v*-arm64' \
    --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
  aws ec2 run-instances --region us-west-2 --image-id "$AMI" --instance-type c7g.xlarge \
    --metadata-options HttpTokens=required --user-data 'TIE_API_KEY=<token>'
  ```

  The name filter is `tie-<row>-v*-arm64` (or `-amd64`, with a c7i or c7a
  instance type); adding `--include-deprecated` also
  finds AMIs past their deprecation time.
<!-- /public-amis:open -->
- **Azure.** A community gallery is public to every Azure user, and its
  prefix, support address, publisher URL and legal agreement URL are shown
  to them. Microsoft gives no support for community images. The gallery,
  the definition and the version must be created in the same region for
  sharing. Limits per subscription and region: 100 galleries, 1000
  definitions, 10,000 versions; 100 replicas per version [7]. Each row
  and architecture has its own image definition, `<project>-<row>-<arch>`
  (`tie-qwen3-0.6b-q8_0-arm64`, `tie-qwen3-0.6b-q8_0-amd64`: an image
  definition has one architecture), and each release one version,
  `X.Y.Z`. Definitions carry `DiskControllerTypes=SCSI,NVMe`, so the
  same version boots on the SCSI sizes (v5) and the NVMe-only ones (v6,
  v7).
- **Google Cloud.** A custom image is shared with everyone by granting
  `allAuthenticatedUsers` the Compute Image User role on it; an instance
  can then be created from the family in the image's project, which gives
  the newest image that is not deprecated [8]. Image
  `<project>-<row>-v<version>-<arch>` in the family
  `<project>-<row>-<arch>`, dots and underscores as hyphens
  (`tie-qwen3-0-6b-q8-0-v0-7-0-arm64` in `tie-qwen3-0-6b-q8-0-arm64`).
  Both architectures' images carry the `GVNIC` feature, which C3 and later
  need. The x86-64 one has run on N2 (virtio-net) and on C3, C4, N4 and C4D
  (gVNIC); C4, C4D and N4 boot from Hyperdisk (`--boot-disk-type
  hyperdisk-balanced --boot-disk-size 10GB`).

What was checked, on the 0.6.2 raw images of `qwen3-0.6b-q8_0` (both
architectures), in a private gallery in westus2 of the Darkridge
subscription, with the steps and flags of `publish-azure.sh` and
`boot-azure.sh`:

- **The source VHD can go.** An image version made from a VHD in a storage
  account keeps its own copy: the account was deleted once both versions
  were `Succeeded`, and VMs created afterwards from each version booted,
  answered a chat completion with their token and answered 401 without
  it. `publish-azure.sh` deletes the account as its last step.
- **Disk controllers.** With `DiskControllerTypes=SCSI,NVMe` on the
  definition the x86 version booted on Standard_D2as_v5 (SCSI) and on
  Standard_D2as_v7 (NVMe only), the Arm64 one on Standard_D2pls_v5
  (SCSI); each VM was created about 107 s after the request and answered
  within a second of that. The Arm64 v6 sizes
  (Cobalt 100) are refused to this subscription in westus2
  (`NotAvailableForSubscription`), and the Ampere v5 families now have a
  vCPU limit of 0 that the self-service quota request will not raise
  (`QuotaNotAvailableForResource`). The Cobalt 200 v7 sizes are offered:
  the Arm64 version boots from the community gallery on Standard_D2ps_v7
  and D2pls_v7 with the NVMe controller, and the release boots it there.
- **Security type.** A definition without a `SecurityType` feature, and
  `az vm create --security-type Standard`, gives a VM without Secure Boot,
  as the unsigned image needs. Nothing else was needed.
- **`az vm create` and a specialized image.** It wants `--specialized`,
  `--accelerated-networking false` (the image drives the synthetic NIC)
  and, although it then leaves the OS profile out, an SSH key: the CLI
  checks for one before it looks at the image (`--generate-ssh-keys`, or
  any public key; it never reaches the VM).
- **Versions are three numbers.** Azure refuses `0.7.0-rc1`: "The image
  version name should follow Major(int).Minor(int).Patch(int) format,
  where int is between 0 and 2,147,483,647". A release with a suffix is
  not published there (`publish-azure.sh` stops first).
- **Google Cloud names.** Lower-case letters, digits and hyphens, a
  letter first, at most 63 characters: `tie-qwen3-1-7b-q8-0-v0-7-0-amd64`
  is 32.
- **Google Cloud storage location.** `us` (multi-region) is the default
  of `publish-gcp.sh`: an image is global and can be used in any zone
  wherever it is stored; Google's price list shows one rate for image
  storage.
- **Google Cloud and `allAuthenticatedUsers`.** The Darkridge
  organisation limits IAM members to its own domain
  (`iam.allowedPolicyMemberDomains`, one of Google's secure-by-default
  policies) and refuses external addresses (`compute.vmExternalIpAccess`).
  The public images live in a project of their own, `tie-release-images`, with the
  both policies overridden there only (2026-12-09). The release's boot
  test still reaches the instance through an IAP tunnel; the model page's
  commands, which use an external address, ran as printed on both
  architectures.
  ([Azure and Google Cloud in the release](#azure-and-google-cloud-in-the-release)).

Prices, from the providers' own price lists:

| | Rate | One release (0.6B and 1.7B, arm64 and amd64) | Ten releases |
|---|---|---|---|
| AWS, EBS snapshot (standard) | $0.05 per GB-month, per region | about 5 GB: $0.25 a month | about $2.50 a month |
| Azure, gallery image version (Standard_LRS replica: Standard HDD managed disk snapshot, LRS, westus2) | $0.05 per GB-month of the used size, per replica and region [9] | about 5 GB: $0.25 a month | about $2.50 a month |
| Google, custom image storage | $0.000068493 per GiB-hour, about $0.05 per GiB-month [10] | about 5 GiB: $0.25 a month | about $2.50 a month |

The 0.6B image is 0.62 GiB (663,748,608 B), the 1.7B one about 1.8 GiB.
Azure bills a snapshot on the used size; Google's page does not say
whether an image is billed on its archive or its disk size (a whole GiB
per image at most either way). The upload storage (a blob, an object) is
deleted within the run and costs cents.

Still open for AWS, because no document was found or read for it here:

- that `import-snapshot` takes this RAW file as it is (AWS lists raw among
  its formats; this file was never imported). It needs the `vmimport`
  service role: trusted by `vmie.amazonaws.com` with `sts:Externalid` =
  `vmimport`, allowed `s3:GetBucketLocation`, `s3:GetObject`,
  `s3:ListBucket` on the upload bucket and `ec2:ModifySnapshotAttribute`,
  `ec2:CopySnapshot`, `ec2:RegisterImage`, `ec2:Describe*`; the caller needs
  `iam:PassRole` on it;
- whether another account can copy a public AMI whose snapshot is not
  shared: AWS documents that copying an AMI *shared with* an account needs
  read access to its snapshot, and says nothing of public AMIs. Without
  `SHARE_SNAPSHOTS` (next paragraph) the scripts share only the AMI; anyone
  can launch it in us-west-2. The `copy-image` line above depends on the
  answer, and `tie start --copy-image` takes it for a no; the import image
  does not depend on it;

The test rigs (`scripts/baremetal/`, `azure/`, `gcp/`) are not the
publication path. They build an image with a random token and `trace=1`
in `LLM.CFG` for one test run (with `TOKEN_FROM=metadata` the token is
left out of `LLM.CFG` and passed as user data at launch). `publish-*.sh` reuse their pieces (`vhd.py`,
`pack.py`, the `register-image` and `images create` parameters) on the
released file instead.

### Instance sizes

`scripts/dist/raw-sizes.tsv` gives every raw row that ships the instance
type it boots on, per cloud and architecture, by what its image holds in
memory: payload, loaded weights and everything the engine and the platform
took (`memory_bytes` of `GET /v1/internal/boot`), with the released
`LLM.CFG`, under QEMU with 2 cores, after the first answer (the x86-64
figures of the two Q4_K_M rows: on an m7i.large, 2 vCPU). Up to about
3200 MiB a 4 GiB size is enough; above it an 8 GiB one. The release's boot
jobs boot the row that needs the most of each boot file on its size
(`release.yml`, plan job), `boot-azure.sh` and `boot-gcp.sh` take the row's
size unless `VM_SIZE` or `MACHINE_TYPE` is set (`config.sh`, `raw_size`),
and the site's recipes name it. A raw row in `DIST_ROWS` without a line
there stops the plan job. For a model with no measured line,
`raw-image.sh` prints an estimate from the file's header (`ram_note`).

| Row | arm64 MiB | x86-64 MiB | AWS | Azure | Google Cloud |
|---|---|---|---|---|---|
| `qwen3-0.6b-q8_0` | 1780 | 2498 | c7g.large, c7i.large | Standard_D2pls_v7, Standard_D2as_v7 | c4a-standard-2, n2-standard-2 |
| `qwen3-1.7b-q8_0` | 2924 | 3646 | c7g.large, m7i.large | Standard_D2pls_v7, Standard_D2as_v7 | c4a-standard-2, n2-standard-2 |
| `qwen3-4b-q4_k_m` | 3884 | 4259 | m7g.large, m7i.large | Standard_D2ps_v7, Standard_D2as_v7 | c4a-standard-2, n2-standard-2 |
| `qwen3.5-4b-q4_k_m` | 3406 | 3369 | m7g.large, m7i.large | Standard_D2ps_v7, Standard_D2as_v7 | c4a-standard-2, n2-standard-2 |

Both images hold the weights once: they read the file tensor by tensor into
the layout the kernels read. The x86-64 one runs exact mode, in which every
slot has a KV cache of 32-bit floats of its own and a Q6_K matrix is there
twice, as 8-bit rows for prompts and as the file's rows for generating. The
x86-64 1.7B image left 376 MiB free in 4 GiB under QEMU: too little for a
c7i.large, hence the m7i.large. On a cloud the firmware keeps some memory
for itself, so the 4 GiB figures leave less there. On Google Cloud Qwen3-4B ran
on c3-standard-4, c4-standard-4, c4d-standard-4, n4-standard-2 (8 GB) and
c4-standard-2 (7 GB, 2.8 of them free).

## Azure and Google Cloud in the release

The release workflow publishes every raw image of a tag on Azure and
Google Cloud too, the way it makes the AMIs, once the repository has
each cloud's variables; a cloud whose variables are unset is skipped and
does not hold the release back. They, and the `ami` jobs for AWS, take the
raw images from the draft release, side by side.  For each row and
architecture of the `raw` job:

1. `azure` and `gcp` download the image from the draft release
   (`fetch-raw.sh`), check its sha256 and this run's signature, and run
   `publish-azure.sh` or `publish-gcp.sh` with `VISIBILITY=public`; each
   signs its ids (`IMG.azure.txt`, `IMG.gcp.txt`) and attaches them to the release.
   The images that Azure's boot test starts are made by `boot-azure` in the
   same way.  Each of its jobs waits for the `raw` job of its own row alone
   (`scripts/ci/wait-job.sh`), and starts the image as soon as Azure has it.
2. `boot-azure` and `boot-gcp` boot the release's new image of the same rows
   as the AMI boot by its public name, as a user would,
   wait for its answer (`smoke.sh`) and a 401 without the token, and delete
   the VM, on the row's size ([Instance sizes](#instance-sizes)): Azure
   Standard_D2pls_v7 or D2ps_v7 (Arm64, Cobalt 200) and Standard_D2as_v7
   (x86-64), both NVMe, in `tie-boot`; Google c4a-standard-2 and
   n2-standard-2 in us-central1-a, reached through IAP (the instance has no external
   address; the standing firewall rule for the tag `tie-boot` admits
   IAP's range on 8080 and 8443).
3. `publish` needs both, as it needs the AMI boot: a failure leaves the
   draft. As on AWS, the new image is public before the boot test; a
   failed boot leaves it there, unannounced, for the re-run.
4. `prune-azure` and `prune-gcp` keep the newest `DIST_IMAGE_KEEP` (10;
   `DIST_AMI_KEEP` when unset) release versions of each image definition
   and family, the release's own, and the last ones of each exact version
   with support ([below](#exact-versions-with-support)); a failure there does
   not hold back the release.

Compute Engine allows so many images per project (quota `IMAGES`). A release
makes its images before the oldest ones go, so with R raw images (rows times
architectures) and S releases kept for support the project needs room for
R x (`DIST_IMAGE_KEEP` + S). The release workflow's first job (`quota-gcp.sh`)
counts before anything is built. When the release's images do not fit, it
deletes the images that `prune-gcp` would delete after this release, if that is
enough; if not, it deletes nothing and stops the release. Should the release
then fail, the oldest release's Compute Engine images are gone a little early;
its raw images stay on its GitHub release.

### Exact versions with support

From exact version 1 on ([EXACT.md](EXACT.md#version)), each exact version gets
security fixes for a time after the next one is out, on a branch of its own.
`scripts/dist/exact-support.tsv` lists them, one line each, with tabs between
the fields:

| Field | |
|---|---|
| `version` | the exact version, a whole number |
| `branch` | the branch its fixes are made on |
| `last_release` | its newest release, `X.Y.Z`; several with commas are all kept (a row that the newest one no longer has, or while the next one is being made) |
| `support_ends` | the last day of support, `YYYY-MM-DD` |

`prune-amis.sh`, `prune-azure.sh` and `prune-gcp.sh` keep the images of every
release the file names, however old, and ask the file again right before each
deletion. The day `support_ends` deletes nothing by itself: the prune jobs then
warn, and the images go once somebody puts `-` in place of `last_release`. They
delete nothing at all when the file is missing, has a line that is wrong, or
names a release with support that has no image in that cloud. The release
workflow gives them the tag's file and that of `main`, and what either names
stays, so a release from an old branch cannot undo a newer line.

What to do, on `main`:

1. When `server/exact.version` goes from N to N + 1: add N's line, with the
   last release of N. The tests and the release workflow stop without it.
2. Before a fix release of an exact version in the file: add the new release
   to its `last_release`. The release workflow stops a tag that is not there.
   Take the one before it out when the new one is published.
3. When support has ended: `-` for `last_release`. The line stays.

What a user runs (the model pages have the full commands):

```bash
# ud.txt has the token in it, for you alone: delete it afterwards
install -m 600 /dev/null ud.txt && echo "TIE_API_KEY=$(openssl rand -hex 32)" > ud.txt
# Azure: the community gallery's public name is GALLERY
az vm create -g tie -n tie --size Standard_D2pls_v7 --disk-controller-type NVMe \
  --image /CommunityGalleries/GALLERY/Images/tie-qwen3-0.6b-q8_0-arm64/Versions/latest \
  --specialized --security-type Standard --accelerated-networking false \
  --generate-ssh-keys --user-data ud.txt
# Google Cloud: the images' project is PROJECT
gcloud compute instances create tie --zone us-central1-a --machine-type c4a-standard-2 \
  --image-family tie-qwen3-0-6b-q8-0-arm64 --image-project PROJECT \
  --boot-disk-size 10GB --boot-disk-type hyperdisk-balanced --network-interface nic-type=GVNIC \
  --no-shielded-secure-boot --metadata-from-file user-data=ud.txt
```

### Azure: the identity and the gallery

In the subscription "Darkridge Primary":

- resource groups `tie-images` (the gallery, westus2) and `tie-boot`
  (the boot test's VMs);
- the user-assigned managed identity `tie-release-images` in `tie-images`,
  with the federated credential `github-release-tags-ids`: issuer
  `https://token.actions.githubusercontent.com`, subject
  `repo:jpr5@86957/llm.asm@1476643761:environment:tie-release`, audience
  `api://AzureADTokenExchange`. GitHub gives repositories created after
  2026-07-15 (this fork: 2026-11-29) the immutable subject, with the
  owner's and repository's numeric ids after the names
  (`gh api repos/OWNER/REPO/actions/oidc/customization/sub` shows the
  prefix); the name-only subject `repo:jpr5/llm.asm:environment:tie-release`
  (credential `github-release-tags`, kept) never matched, which the first
  tag's Azure jobs found (v0.7.1, AADSTS700213). Azure matches the subject
  exactly (no wildcard), so the Azure jobs run in the GitHub environment
  `tie-release`, which admits tags `v*` only. The AWS role and the Google
  provider check other claims (repository, ref, workflow) and were not
  affected;
- its roles: the custom role "TIE image publisher" on `tie-images` (read
  the group and the gallery; write image definitions; write and delete
  image versions; create, read, delete and list the keys of the upload's
  storage account; nothing on the gallery itself or its sharing), and
  Virtual Machine Contributor and Network Contributor on `tie-boot`.

The community gallery is made once, by hand, because its public prefix,
support address, publisher URL and legal URL are shown to every Azure
user and cannot be changed freely afterwards:

```bash
SUBSCRIPTION="Darkridge Primary" RG=tie-images GALLERY=tie_images VISIBILITY=public CREATE_GALLERY=yes \
  PUBLIC_PREFIX=PREFIX PUBLISHER_EMAIL=EMAIL PUBLISHER_URI=URI EULA_URL=URL \
  PUBLISH=yes sh scripts/dist/publish-azure.sh qwen3-0.6b-q8_0
```

(that run also publishes the row's version; the values chosen are under
[Decisions](#decisions-for-the-owner)). Its public name is the prefix and
a suffix Azure adds (`az sig show`, `sharingProfile.communityGalleryInfo.publicNames`): `trustedinference-da42815b-8a2e-4113-818c-c1afab43d4bd`. The release
workflow never creates a gallery or changes its sharing.

### Google Cloud: the project and the federation

The Darkridge organisation's policies keep `allAuthenticatedUsers` out
(see above), and the project used for the bare-metal tests holds test
images, buckets and instances. The public images go in a project of their
own, as the AMIs have their own account: `tie-release-images`,
on the TIE billing account, with `iam.allowedPolicyMemberDomains`
overridden in that project only. Run once, on 2026-12-09 (the
policy change needs Organization Policy Administrator on the
organisation):

```bash
P=tie-release-images
gcloud projects create $P --organization ORG_ID --name "TIE release images"
gcloud billing projects link $P --billing-account BILLING_ACCOUNT
gcloud services enable compute.googleapis.com iap.googleapis.com iamcredentials.googleapis.com \
  sts.googleapis.com storage.googleapis.com --project $P
cat > policy.yaml <<EOP
name: projects/$P/policies/iam.allowedPolicyMemberDomains
spec:
  rules:
  - allowAll: true
EOP
gcloud org-policies set-policy policy.yaml
N=$(gcloud projects describe $P --format='value(projectNumber)')
gcloud iam workload-identity-pools create github --project $P --location global
gcloud iam workload-identity-pools providers create-oidc llm-asm --project $P --location global \
  --workload-identity-pool github --issuer-uri https://token.actions.githubusercontent.com \
  --attribute-mapping google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref \
  --attribute-condition "assertion.repository=='jpr5/llm.asm' && assertion.ref.startsWith('refs/tags/v') && assertion.workflow_ref.startsWith('jpr5/llm.asm/.github/workflows/release.yml@refs/tags/v')"
gcloud iam service-accounts create tie-release-images --project $P
SA=tie-release-images@$P.iam.gserviceaccount.com
gcloud iam service-accounts add-iam-policy-binding $SA --project $P --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/$N/locations/global/workloadIdentityPools/github/attribute.repository/jpr5/llm.asm"
for r in roles/compute.storageAdmin roles/compute.instanceAdmin.v1 roles/iap.tunnelResourceAccessor; do
  gcloud projects add-iam-policy-binding $P --member serviceAccount:$SA --role $r --condition None
done
gcloud storage buckets create gs://tie-images-$P --project $P --location us \
  --uniform-bucket-level-access --public-access-prevention
gcloud storage buckets add-iam-policy-binding gs://tie-images-$P --member serviceAccount:$SA --role roles/storage.admin
gcloud compute networks describe default --project $P >/dev/null 2>&1 || gcloud compute networks create default --project $P
gcloud compute firewall-rules create tie-boot-iap --project $P --network default --allow tcp:8080,tcp:8443 \
  --source-ranges 35.235.240.0/20 --target-tags tie-boot
```

The provider admits only tokens of this repository's release workflow at
a tag `v*`; `roles/compute.storageAdmin` covers the images and their IAM
policy, `roles/compute.instanceAdmin.v1` and the IAP role the boot test,
and the bucket role the upload, on that bucket only. In the same project
nothing else runs.

### Repository settings

The workflow reads (Settings, Actions variables; `gh variable set`):
`DIST_AZURE_CLIENT_ID`, `DIST_AZURE_TENANT_ID`,
`DIST_AZURE_SUBSCRIPTION_ID` (Azure on), `DIST_AZURE_RG`,
`DIST_AZURE_GALLERY`, `DIST_AZURE_LOCATION`, `DIST_AZURE_BOOT_RG`;
`DIST_GCP_WIF_PROVIDER`, `DIST_GCP_SERVICE_ACCOUNT`, `DIST_GCP_PROJECT`
(Google on), `DIST_GCP_LOCATION`, `DIST_GCP_BUCKET`, `DIST_GCP_ZONE`;
`DIST_IMAGE_KEEP`. The environment `tie-release` must exist with a
deployment rule for tags `v*` before the Azure variables are set.

## Your own AMI

Any release's bare-metal image can be made into a private AMI in the user's
own AWS account, in any region, without our public AMIs: for a release
older than the ten newest (whose AMIs the release removed), for a region
other than us-west-2 without a `copy-image`, or to run only an AMI made in
the user's own account from the signed raw image. Two ways.

**With the import image** (`ghcr.io/jpr5/tie:import-vVERSION`, also on the
mirrors; linux/amd64 and linux/arm64; built, signed and verified by the
release workflow like the other images; one tag per release, nothing moves):

```bash
V=$(basename "$(curl -sLo /dev/null -w '%{url_effective}' https://github.com/jpr5/llm.asm/releases/latest)")
AMI=$(docker run --rm -v ~/.aws:/root/.aws:ro -e AWS_PROFILE \
  ghcr.io/jpr5/tie:import-$V qwen3-0.6b-q8_0 --region us-west-2)
```

`docker/import/tie-import` runs inside it:

1. checks the credentials (`sts get-caller-identity`) and the region, and
   refuses if the account has an AMI of that name there already;
2. downloads `PROJECT-ROW-vV-arm64.img.gz`, its bundle, the bundle of the
   unpacked image and its `.sha256`, from v0.9.4 on with a bundle of its own,
   from the GitHub release `vV`;
3. `cosign verify-blob` on the `.img.gz` and, unpacked, on the `.img`, with
   the certificate identity `https://github.com/jpr5/llm.asm/.github/workflows/release.yml@refs/tags/vV`
   exactly and the GitHub Actions issuer, and compares the sha256.  The same check on
   the `.sha256`, which names the image, shows that it is this one and no other of the release;
4. `coldsnap upload --wait` (EBS direct APIs) makes the snapshot: no S3
   bucket, no `vmimport` role;
5. `aws ec2 register-image` with the settings of `publish-aws.sh` (arm64,
   UEFI, ENA, HVM, `--imds-support v2.0`, `--tpm-support v2.0` (NitroTPM, for
   [evidence](ATTESTATION.md#on-awss-cpu-instances)), `/dev/xvda`, gp3, delete on
   termination), the raw image's sha256 in the description; tags the
   snapshot and the AMI (`tie:version`, `tie:row`, `tie:sha256`);
6. prints the AMI id on stdout, and on stderr a launch command and the two
   commands that remove the AMI and its snapshot.

Options: `--region`, `--version` (another release), `--kms-key-id` (an
encrypted snapshot; the key must be in that region), `--name`,
`--keep-files`. Run without a row it lists the release's rows. The
credentials need `ebs:StartSnapshot`, `ebs:PutSnapshotBlock`,
`ebs:CompleteSnapshot`, `ec2:DescribeSnapshots`, `ec2:RegisterImage`,
`ec2:DescribeImages` and `ec2:CreateTags`
(with a KMS key also `kms:GenerateDataKeyWithoutPlaintext`,
`kms:CreateGrant` and `kms:Decrypt` on it). An AWS SSO login is read from the
mounted `~/.aws` but cannot be renewed in the container: `aws sso login`
first. Keys work as `-e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e
AWS_SESSION_TOKEN`. On an EC2 instance using its role, the container is one
network hop further from the instance metadata than the instance: set its
hop limit to 2 (`aws ec2 modify-instance-metadata-options
--http-put-response-hop-limit 2`).

Tested on 2026-12-03 in our development account, with an image built from
this Dockerfile for v0.5.4: on a c7g.xlarge (arm64) with the instance role's
credentials passed as `-e` variables (qwen3-0.6b-q8_0, 30 s), and on a
c7i.xlarge (amd64) with the instance role reached from the container at hop
limit 2 (qwen3-1.7b-q8_0, 87 s); at hop limit 1 without variables it stops
with the hop limit message. On a Mac with an AWS SSO profile it got as far
as the upload (that account lacked the EBS permissions; the message listed
them). Each AMI booted on a c7g.large, answered a chat with its token and
answered 401 without it. Not tested: an account or region with EBS encryption
by default, `--kms-key-id`, `--network host`.

To check the import image before running it, with Docker alone (Sigstore's
own cosign image):

```bash
docker run --rm ghcr.io/sigstore/cosign/cosign:v3.1.7 verify ghcr.io/jpr5/tie:import-$V \
  --certificate-identity-regexp '^https://github\.com/jpr5/llm\.asm/\.github/workflows/release\.yml@refs/tags/v' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

Its build pins Debian and Rust by digest, coldsnap by its sha256 and its crates by
ours (`docker/import/coldsnap.lock`: those of its own list, and newer ones where
a hole was known), and the cosign and AWS CLI downloads by sha256
(`docker/import/Dockerfile`).

**By hand, without Docker** (AWS CLI and cosign; the route `publish-aws.sh`
takes):

```bash
V=v0.6.0; F=tie-qwen3-0.6b-q8_0-$V-arm64.img; R=https://github.com/jpr5/llm.asm/releases/download/$V
curl -LO $R/$F.gz -LO $R/$F.gz.sigstore.json
cosign verify-blob --bundle $F.gz.sigstore.json $F.gz \
  --certificate-identity https://github.com/jpr5/llm.asm/.github/workflows/release.yml@refs/tags/$V \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
gunzip $F.gz
aws s3 cp $F s3://BUCKET/$F            # a bucket in the AMI's region that nobody else writes to
T=$(aws ec2 import-snapshot --disk-container "Format=RAW,UserBucket={S3Bucket=BUCKET,S3Key=$F}" \
  --query ImportTaskId --output text)
aws ec2 describe-import-snapshot-tasks --import-task-ids $T \
  --query 'ImportSnapshotTasks[0].SnapshotTaskDetail.[Status,SnapshotId]' --output text   # until completed
aws ec2 register-image --name tie-qwen3-0.6b-q8_0-$V-arm64 --architecture arm64 --boot-mode uefi \
  --ena-support --virtualization-type hvm --imds-support v2.0 --tpm-support v2.0 --root-device-name /dev/xvda \
  --block-device-mappings "DeviceName=/dev/xvda,Ebs={SnapshotId=snap-...,VolumeType=gp3,DeleteOnTermination=true}"
aws s3 rm s3://BUCKET/$F
```

`import-snapshot` needs the `vmimport` service role in the account, once:
trusted by `vmie.amazonaws.com` with `sts:Externalid` = `vmimport`, allowed
`s3:GetBucketLocation`, `s3:GetObject` and `s3:ListBucket` on the bucket and
`ec2:ModifySnapshotAttribute`, `ec2:CopySnapshot`, `ec2:RegisterImage` and
`ec2:Describe*`; the caller needs `iam:PassRole` on it. That role is the
step most accounts trip on, which is why the import image uses coldsnap
instead.

## Public AMIs: the limit and the switch

An account may make only so many AMIs public per region (Service Quotas,
`ec2` `L-0E3CBAB9`, 5 by default, deprecated ones counted). The release
account's quota is 500 per region in us-west-2, us-east-1 and eu-west-1
(asked for on 2026-12-03, granted; read back in Service Quotas on
2026-12-09); releases publish in us-west-2 only. With the `prune` job
keeping ten releases, that leaves plenty of room. Should a quota ever
fill, a release makes as many of its AMIs public as fit and
leaves the rest private (the release workflow's `public` job runs
`scripts/dist/public-amis.sh` once, after the `ami` jobs made every AMI with
`publish-aws.sh DEFER_PUBLIC=yes`; rows go public in `models.tsv` order, a
row is public in all its regions or none, and a full quota is a warning,
not a failure; `boot` then boots the AMI that the `ami` job made, public or not).

One switch covers what a user reads about it: `public_amis:` in
`scripts/site/families/release.yml`, `open` now (the ten newest releases
public), `limited` for an account held to the default quota (only recent
releases public, and every instruction says so). The model pages show the
import image recipe either way:

```bash
python3 scripts/site/public-amis.py open      # or limited; status prints the current one
```

It sets that line (the model pages and `/images` read it) and switches the
marked blocks in `README.md` and this file between their two texts; the
inactive one is kept in an HTML comment beside the active one. Then
regenerate the site (`ruby scripts/site/models.rb <gh-pages checkout>`; the
next release, or `scripts/dist/site-images.sh`, rewrites `/images`). The
text from before the limit is also kept verbatim in
[archive/public-amis-open.md](archive/public-amis-open.md).

## GPU images

A row whose model runs on TIE's no-OS GPU engine lists one form
`gpu-FAMILY` per GPU family in `models.tsv` (`gpu-nvidia-ga10x`: A10G, AWS
g5; `gpu-nvidia-ad10x`: L4 and L40S, AWS g6 and g6e; `gpu-nvidia-gb20x`: RTX PRO 4500 and 6000 Blackwell, AWS g7 and g7e), as `tie
build` writes them for a model of your own. The releases have them for `qwen3-4b-q4_k_m` and
`qwen3.5-4b-q4_k_m`, and from v0.8.9 on for those of the larger models that `DIST_GPU_DISK_ROWS` names (below).  For v0.9.1 that's
`gpt-oss-20b-mxfp4 gemma-4-26b-a4b-it-ud-q4_k_m qwen3.8-27b-q4_k_m qwen4-35b-a3b-ud-iq4_xs muse-glimmer-1.5-30b-q4_k`. What the image is:
[gpu/README.md](../gpu/README.md).

The repository variable `DIST_GPU_ROWS` (rows, space separated; unset: no
GPU images and no [GPU containers](#gpu-containers)) turns them on, apart from `DIST_ROWS`, so the CPU jobs stay as
they are. A fetch row's container downloads its model, but a disk image would carry it, 12 GB
and more for each family.  So the release makes disk images of such a row only when the variable
`DIST_GPU_DISK_ROWS` names it too.  AWS then stores the model [once](#a-model-stored-once), not once
for each image.

On a tag the release workflow's `gpu` job, one per row and
family:

1. downloads NVIDIA's pinned driver package from NVIDIA and checks it and
   the two files it keeps (`gsp_ga10x.bin`, NVIDIA's licence) against
   `gpu/firmware.pins` (`scripts/gpu/firmware.sh fetch`; nothing of
   NVIDIA's is in git);
2. builds the image (`tie build --row ROW --form gpu --gpu
   FAMILY`): `build/dist/ROW/gpu/PROJECT-ROW-vVERSION-amd64-FAMILY.img`,
   with `/GSP.DAT` (the firmware, unmodified), `/NVIDIA/LICENSE.txt`
   (NVIDIA's licence, unmodified) and `/NVIDIA/README.txt` on its EFI
   partition;
3. checks those three files against the pins (`firmware.sh check`); the
   upload and the AMI step check them again (`gpu_gate` in `config.sh`) and
   refuse an image without them or with any of them changed;
4. gzips, signs (keyless) and verifies it as the raw images, and attaches
   it to the draft release (`raw-image.sh` with `GPU_FAMILY`), together with
   `IMAGE.img.expect.json` and its signature: what the image has to
   [prove on AWS](ATTESTATION.md#on-awss-gpu-instances);
5. registers the AMI `PROJECT-ROW-vVERSION-amd64-FAMILY` in each region of
   `DIST_AMI_REGIONS` (`publish-aws.sh` with `GPU_FAMILY`, `VISIBILITY=public
   DEFER_PUBLIC=yes`: every check a public AMI needs, then the AMI,
   **private**). Its description names the GPU and NVIDIA's licence.

Google Cloud's G2 (L4) images are published by hand in `tie-release-images`,
in the families `tie-qwen3-4b-q4-k-m-amd64-nvidia-ad10x` and
`tie-qwen3-5-4b-q4-k-m-amd64-nvidia-ad10x`.

No job of `release.yml` boots a GPU (the hosted runners have none) or makes a
GPU AMI public. `publish` waits for the `gpu` jobs, as for the
[GPU containers](#gpu-containers): a failure there holds the release back. To
publish without the GPU images, or without the V710's container, on purpose, name the release in the repository
variable and run the failed jobs again:

```bash
gh variable set DIST_PUBLISH_WITHOUT_GPU --body vX.Y.Z && gh run rerun RUN_ID --failed
```

It counts for that release only, so the next one waits again. The attached image
files are public once the release is published, as every release asset is.

A fetch row's image is 12 GB and more for each family, too large to attach.  Its AMI is the image, and
the release gets what checks it: `IMAGE.img.sha256` and `IMAGE.img.expect.json`, each with its signature, and `IMAGE.img.json`.
The signature is the checksum's, not the image's: cosign needs more than twice a file's size in memory, and GitHub's runner has 16 GB.
That stopped these images in v0.8.8.

**The runner's disk holds the largest of them.**  Qwen4-35B-A3B needs 69 GB while it is made: two files of 32.0 GB together, the image of
32.8 GB, and one part of 4.2 GB at a time.  The runner has 104 GiB free once the job has made room.  A dry run on December 27, 2026 built,
signed (with a key made for it) and verified both of its images there, each in about 40 minutes.

`gpu-amis.yml`, run by hand on the release's tag (`gh workflow run
gpu-amis.yml --ref vVERSION`), boots each GPU AMI on its instance types
(default g5.xlarge for `nvidia-ga10x`, g6.xlarge and g6e.xlarge for
`nvidia-ad10x`, g7.2xlarge and g7e.2xlarge for `nvidia-gb20x`, of those only the ones that `scripts/dist/gpu-instances.tsv` names, if the row
has a line there; side by side as far as the quota goes, on-demand, terminated whatever happens) and
waits for the row's `smoke.sh` answer.  Then the instance has to prove with
NitroTPM that it runs this release's image, model and settings (`tie verify`
with the release's `IMAGE.img.expect.json`); one that can't counts as failed.
With `make_public` it then makes each
GPU AMI public with `public-amis.sh ROW:amd64:FAMILY` (as the quota allows) that answered on at
least one instance type and failed on none (`gpu-outcomes.py`), and attaches its AMI list.  A type
without capacity holds nothing up: when the others are public, every zone is asked for it each minute, for almost two hours, and
what answers then goes public too.  The last job names what is still missing, and is red if an image stays private.  Which AMIs they are is looked up
once, at the start (`ami-ids.sh`).  From then on the workflow goes by their ids, so
what goes public is what answered, also if an AMI's name has passed to another one meanwhile.
To publish AMIs that an earlier run showed, without booting them again:
`-f instances=none -f make_public=true -f shown_by=RUN`, with that run's number.  It has
to be a run of this workflow at the same tag, at most 30 days old, and the ids have to be the same.
It needs, in the release account, the GPU instance types in the role's
`BootRunInstance` statement and an on-demand G and VT instance quota
(`L-DB2E81BA`) of at least 8 vCPUs in us-west-2: g7 and g7e have 8, the others 4.  With more, more of them run at once.

The `prune` job cleans up the GPU AMIs with the others: per row and GPU family,
the newest ten releases stay, the newest public one, and those that
`exact-support.tsv` names.

### A model stored once

An AMI is a snapshot, and AWS bills a snapshot that has a parent only for the blocks in which it differs.
All no-OS GPU images of a model have it at the same place of the disk, whatever the release and the GPU family
(`MODEL_FIRST` in `aarch64/baremetal/mkimage.sh`).  So each model has one **base** at AWS, a snapshot that no
AMI uses, and every image's snapshot is made on top of it.  `scripts/dist/bases.tsv` names the bases.

**The image doesn't know of it.**  It is built first, from the files alone, and the same files give the same
image, byte for byte.  Its sha256, its boot file's digest and what it has to prove are fixed before AWS is asked
anything.

**What the release does** (`publish-aws.sh`, which runs `share-aws.py child`):

1. It reads the model out of the finished image, all of it, and computes its SHA-256.  That has to be the one in the
   row's pin file, and the one in `bases.tsv`.  A Qwen4 model's second file is checked the same way.
2. The base has to be this account's own, complete and not encrypted.  Its tags have to name the row and that SHA-256,
   and the model has to lie at the same place in it.
3. The base has to have every block of the model.  The first, the last and 32 chosen at random are read back and compared
   with the image.
4. It reads what the base has beside the model, block by block, and compares it with the image.  Then it starts a snapshot
   on top of the base and writes, from the image, every block that differs and every one that the base lacks.  That goes for
   zeros too: a block that nobody wrote doesn't read as zeros on an EBS volume.  AWS checks a SHA-256 for each block written
   and one over all of them.

If any of this fails, or there is no base, the release writes the whole image as before and says why.  It makes no base
itself.

The steps above don't read every block of the base again: that was done when it was made (below), and a snapshot can't
be changed once it is complete.  The machine does it too: the image hashes the whole model at each start and measures the result into the TPM, and
`gpu-amis.yml` makes no AMI public before a machine with it has proven that hash (`tie verify --expect`).

**Making a base** is done by hand, once for each model, after a release or a test has written that model's image whole:

    python3 scripts/dist/share-aws.py base SNAPSHOT IMAGE.img ROW --region us-west-2 --yes

It first reads every block of the model in SNAPSHOT and compares it with the image, so run it at AWS.  On a machine there
that has no login of its own, read a volume made from SNAPSHOT instead (`head -c BYTES DEVICE | sha256sum`, as many bytes as
the image has) and give the result as `--read SHA256`: it has to be the image's.  Then it's the word of whoever ran it, and the base says so
in a tag: `tie:compared=read`, not `blocks`.

It prints the line for `bases.tsv`.  A base has the same blocks as the snapshot it is made from, so it costs nothing
beside it, and it stays when that one is deleted.  A row whose pin file changes needs a new base.  Until it has one, its
images are written whole.

**Cleaning up.**  `prune-amis.sh` deletes the snapshots of old releases, and AWS keeps the blocks that others still need.  It
never deletes a base: neither one that `bases.tsv` names nor one with the tag `tie:base`, and no snapshot whose tags it
can't read.  A deleted base breaks no image either, only the next ones are written whole.

The release's role needs these statements beside its others.  Without them the images are written whole:

```json
{"Sid": "ShareStart", "Effect": "Allow", "Action": "ebs:StartSnapshot", "Resource": "arn:aws:ec2:us-west-2::snapshot/*",
 "Condition": {"StringEquals": {"aws:RequestTag/tie:share": "yes"}, "Null": {"ebs:ParentSnapshot": "false"},
               "ForAllValues:StringEquals": {"aws:TagKeys": ["tie:share", "tie:row", "tie:version", "tie:sha256"]}}},
{"Sid": "ShareTagOnStart", "Effect": "Allow", "Action": "ec2:CreateTags", "Resource": "arn:aws:ec2:us-west-2::snapshot/*",
 "Condition": {"ForAllValues:StringEquals": {"aws:TagKeys": ["tie:share", "tie:row", "tie:version", "tie:sha256"]}}},
{"Sid": "ShareWithEverybody", "Effect": "Allow", "Action": "ec2:ModifySnapshotAttribute", "Resource": "arn:aws:ec2:us-west-2::snapshot/*"},
{"Sid": "ShareWriteOwn", "Effect": "Allow", "Action": ["ebs:PutSnapshotBlock", "ebs:CompleteSnapshot"], "Resource": "arn:aws:ec2:us-west-2::snapshot/*",
 "Condition": {"StringEquals": {"aws:ResourceTag/tie:share": "yes"}}},
{"Sid": "ShareReadBase", "Effect": "Allow", "Action": ["ebs:ListSnapshotBlocks", "ebs:GetSnapshotBlock"], "Resource": "arn:aws:ec2:us-west-2::snapshot/*",
 "Condition": {"Null": {"aws:ResourceTag/tie:base": "false"}}},
{"Sid": "ShareKeepBases", "Effect": "Deny", "Action": ["ec2:DeleteSnapshot", "ec2:ModifySnapshotAttribute", "ebs:PutSnapshotBlock", "ec2:CreateTags"], "Resource": "arn:aws:ec2:*::snapshot/*",
 "Condition": {"Null": {"aws:ResourceTag/tie:base": "false"}}}
```

They let it start a snapshot only on top of another one and only with the tag `tie:share`, write only into snapshots
with that tag, and read only bases.  It can't delete a base, nor share one.

`scripts/dist/share_aws_test.py` (in `make test-dist`) runs all this against a stand-in for AWS.

**On AWS itself** (December 25, 2026, private images): gpt-oss-20b, Gemma 4 26B-A4B and Qwen3.8-27B, each with a base and its
images made on top of it.  Read back whole, every image's snapshot had the image's sha256, also after the snapshot that the
base came from was deleted.  gpt-oss's image for the L4 and L40S needed 6 blocks of its own (3 MB), Gemma's 21.  On an L4, an
A10G and an L40S, in this order, they proved their model with NitroTPM, gave the CPU engines' five recorded answers, and
evidence for each receipt.  gpt-oss's image with one bit of the model turned named the damaged block and switched itself off.
The build machine had no login at AWS, so the script ran on another computer, which took the model's sha256 from the build
machine's reading.  The release's role has not made a snapshot this way yet: in v0.8.9 AWS refused it `ec2:CreateTags`, because it doesn't
say `ec2:CreateAction` for a snapshot started like this, and the images were written whole.  The statements above are without that condition.

**Muse Glimmer and Qwen4-35B-A3B** have bases since December 27, 2026.  Each was made from an image's snapshot that had been read back whole,
with the image's sha256.  `share-aws.py child` has not made an image on top of these two yet.

**A new GPU family needs no new base.**  Gemma 4 26B-A4B's image for Blackwell, built on December 28, 2026, has the model at the place where the base has it.
`share-aws.py child` hasn't made that image at AWS yet.

### The image for a GPU in confidential mode

For Google Cloud's g4-standard-48 ([what it is](CONFIDENTIAL-GPU.md)).  **Off by default:** no release makes it until the repository variable `DIST_GPU_CC_ROWS` names a row.  The row needs the form
`confidential-nvidia-gb20x` in `models.tsv`, which it gets once its model has run there.  So far that's `qwen3-4b-q4_k_m`.

- **What the release then makes:** the `gpu` job builds one more image, `tie-ROW-vVERSION-amd64-nvidia-gb20x-cc`, with NVIDIA's firmware 595.112.07 (`gpu/firmware-cc-595.pins`), its licence and README unmodified, and in `NOTICE.TXT` also the texts for ring and webpki.
  It is signed and attached like the others, with its `.expect.json`.  No AMI is made of it.
- **On Google Cloud** the `gcp-gpu` job makes it a public image in the family `tie-ROW-amd64-nvidia-gb20x-cc`, with `SEV_CAPABLE`, where `DIST_GCP_WIF_PROVIDER` is set.  `quota-gcp.sh` counts it before the release starts, and `prune-gcp.sh` deletes old ones.
- **`tie start google --gpu`** then knows it (`machines.sh`, `start-images.py`).
- **The guide has to fit.**  [CONFIDENTIAL-GPU.md](CONFIDENTIAL-GPU.md) says at its top that no release has the image.  `check-guide.py` stops a release whose variable and guide say different things, in both directions.
- **Nothing in the release starts it.**  That takes a machine with this GPU.  Run it there by hand before the variable is set.
- **A dry run** builds it on a branch, signs it with a key of its own and publishes nothing: `gh workflow run "Release images" --ref BRANCH -f version=0.0.0 -f dry_run=true -f gpu_cc_rows=qwen3-4b-q4_k_m -f rows=ROWS -f kinds=server`.
  What Google Cloud would get: `VERSION=0.0.0 PROJECT=tie OWNER=jpr5 GPU_FAMILY=nvidia-gb20x-cc GCP_PROJECT=PROJECT sh scripts/dist/publish-gcp.sh --dry-run qwen3-4b-q4_k_m`.

## GPU containers

`gpu-container.yml` makes the GPU containers, one per row and family:

| Family | For | Tag | Rows |
|---|---|---|---|
| `nvidia-linux` | NVIDIA's kernel driver: A10G, L4, L40S, V100, Blackwell ([gpu/README.md](../gpu/README.md#the-gpu-container)) | `gpu-ROW-vVERSION` | of `DIST_GPU_ROWS` |
| `amd-v710` | AMD's Radeon PRO V710, on TIE's own driver ([GPU-AMD.md](GPU-AMD.md#the-container)) | `gpu-amd-v710-ROW-vVERSION` | those of them with the form `container-amd-v710` in `models.tsv`: `qwen3-4b-q4_k_m` |

**Rows whose container downloads the model.**  ghcr.io takes at most 10 GB in a layer.  A larger model is a
[fetch row](#fetch-rows) with the form `container-nvidia-linux`: the image has the pinned address, size and
SHA-256, and the server downloads the file into `/models` on first start and checks it.  Before the build,
`tie build` reads the header of the real file and holds it against what the GPU engine reads.  To publish them,
the variable is

    gh variable set DIST_GPU_ROWS --body "qwen3-4b-q4_k_m qwen3.5-4b-q4_k_m gpt-oss-20b-mxfp4 gemma-4-26b-a4b-it-ud-q4_k_m qwen3.8-27b-q4_k_m qwen4-35b-a3b-ud-iq4_xs nemotron-3.5-lightning-30b-a3b-q4_0 muse-glimmer-1.5-30b-q4_k gemma-4-31b-it-q4_k_m"

A row that is on `hold` in `models.tsv` is built and checked by hand, and a release refuses it.

For each it

1. builds the image with `tie build` into a registry on the runner, with
   buildx's SBOM and provenance;
2. reads the finished image back and checks it
   (`scripts/gpu/check_container.py`): its files and no other, the model
   against its pin, the notices and licence texts, the labels, the SBOM.  For the
   V710 also AMD's five firmware files and AMD's licence, byte for byte as pinned
   in `gpu/firmware.pins`, that licence in `/licenses` too, and its notice in
   `NOTICE.TXT`;
3. starts it, and it has to say that it finds no GPU.  For the V710 the same
   engine program first has to give the CPU engine's answers on an emulator of
   the card (`make test-gpu-v710`).  An image that downloads its model gets small files from a server on the
   runner instead (`scripts/gpu/fetch_container_test.py`): one cut off, one stopped half-way, wrong ones, and a disk that is
   too small.  Then Hugging Face is asked whether it still has the pinned files, by size and SHA-256;
4. on a version tag, with `push`: copies that image to `ghcr.io/OWNER/IMAGE` by
   digest, mirrors it, signs it and attests its model in every repository, and
   verifies that, with the scripts of the other images (`mirror.sh`, `sign.sh`,
   `verify.sh`; KIND is `gpu` or `gpu-amd-v710`).

The release workflow calls it twice, in its jobs `gpu-container` and
`gpu-container-amd`: with `push` on a tag, without on a branch, so a dry run builds
and checks the containers and pushes nothing.  A failure in either holds the
release back, because the docs and the chart's examples pull these images by the
newest release's number.  `DIST_PUBLISH_WITHOUT_GPU` ([above](#gpu-images)) lets that
one release out without the V710's container.  It doesn't for NVIDIA's, which the
README and the site's front page run.  The variable `DIST_GPU_ROWS` turns both on.

By hand: `gh workflow run gpu-container.yml --ref vVERSION -f push=true`, with
`-f family=amd-v710 -f rows=qwen3-4b-q4_k_m` for the V710, or without `push` to build
and check only.  To try the release's path from a branch, with little
else (one small eval image, and the no-OS GPU images):

    gh workflow run release.yml --ref BRANCH -f version=0.0.0 -f dry_run=true \
      -f rows=qwen3-0.6b-q8_0 -f kinds=eval

A version tag is never moved.  One that is there already is taken up, without
a build, when `gpu-container.yml` signed it at the same tag and commit, or when an earlier
attempt of the same run pushed it and did not get to sign it; the job then
checks, mirrors and signs it again.  Any other stops the job, and so the release.

The runners have no GPU: run the containers of the release's commit on one (13
exact requests, docs/GPU-OPS.md) before the tag.  For the V710 there is a script.
Every run of the workflow keeps its images for 14 days, without the model (the
artifact `image-kit-KIND-ROW`); `scripts/gpu/v710-check.sh` puts that image
together again on an Azure Standard_NV24ads_V710_v5, bit for bit, and runs it there:

```bash
SUBSCRIPTION=... GH_REPO=OWNER/NAME sh scripts/gpu/v710-check.sh RUN_ID COMMIT           # checks and prints the plan
GO=yes SUBSCRIPTION=... GH_REPO=OWNER/NAME sh scripts/gpu/v710-check.sh RUN_ID COMMIT    # does it
```

`RUN_ID` is a run of `gpu-container.yml` or a dry run of `release.yml` on the
release's commit.  Three chats, a stop and start, the recorded answers in exact mode,
and a receipt replayed on the CPU; about 20 minutes and at most $1.20, then the machine
and everything around it is deleted.  A host may refuse AMD's firmware: the first
minute shows that, and the script takes another machine, four at most.

**Checking a signature.**  The certificate names `gpu-container.yml` at the
tag, whether the release called it or it was started by hand: for a called
workflow GitHub's token, and so the certificate, names the called file.  One
command does for every release, v0.8.4 (started by hand) included:

    cosign verify ghcr.io/OWNER/IMAGE:gpu-qwen3-4b-q4_k_m-v0.8.4 \
      --certificate-identity-regexp '^https://github\.com/OWNER/PROJECT/\.github/workflows/gpu-container\.yml@refs/tags/v' \
      --certificate-oidc-issuer https://token.actions.githubusercontent.com

Images later than v0.8.6 also have the model attestation and an SBOM, on the
mirror too; from a checkout, both checks:

    PROJECT=... OWNER=... RELEASE_WORKFLOW=.github/workflows/gpu-container.yml \
      sh scripts/dist/verify.sh ghcr.io/OWNER/IMAGE:gpu-amd-v710-qwen3-4b-q4_k_m-vVERSION

## The Mac download

The release carries TIE for Apple GPUs as a program for Terminal
([METAL.md](METAL.md#the-download)):

    PROJECT-vVERSION-macos-arm64.tar.gz                the programs, licences, BUILD.JSON
    PROJECT-vVERSION-macos-arm64.tar.gz.sha256
    PROJECT-vVERSION-macos-arm64.tar.gz.sigstore.json  cosign bundle

The workflow's `mac` job makes it on GitHub's `macos-26` runner:
`scripts/dist/mac.sh` (`STEPS=build`), then `scripts/metal/test-package.sh`, on a tag
also `sign`, `verify.sh --raw` and `upload`. `publish` waits for it. The runner's
GPU is a virtual one that can't run the kernels, so there the test ends at the
refusal: no answer from a GPU is checked in the workflow. Before a release, run
the test with a model on a Mac with an M5.

### Without an Apple signature

The programs are not signed with an Apple Developer ID, so a copy downloaded with
a browser is stopped ([METAL.md](METAL.md#use-curl-not-the-browser)); the documented
way is `curl`. A signature that a browser download passes takes:

1. Membership in the Apple Developer Program, US$99 a year.
2. A "Developer ID Application" certificate, and its key as secrets of this repository.
3. In the `mac` job: `codesign --options runtime --timestamp` of `tie-metal` and
   `server`, then `xcrun notarytool submit` of a zip of them.

Apple's approval can't be attached to a bare program or a `.tar.gz`, only to a
`.pkg`, `.dmg` or app: a Mac asks Apple for it at the first start and needs the
network then. None of this was tried; `tie-metal` was not run with the hardened
runtime.

## Images with attestation, and the program tie

**Off until `DIST_ATTEST_ROWS` is set.**  That repository variable names rows of `models.tsv`, space separated.  v0.8.7 is the first release that had it.

With it, a tag does two more things:

1. The `promote` job gives each row's server image the names `server-ROW-vVERSION-attest` and `server-ROW-attest` too (`promote.sh` with `ALSO_ATTEST=1`).  Every server image has attestation in it, so nothing is built twice.  People pull by those names since v0.8.7.
2. The `tie` job builds [the program `tie`](START.md) for five systems, signs the files and attaches them:

```
tie-macos-arm64  tie-macos-amd64  tie-linux-amd64  tie-linux-arm64  tie-windows-amd64.exe
tie-splitting-linux-amd64.tar.gz  tie-splitting-linux-arm64.tar.gz
*.sigstore.json  tie-SHA256SUMS  tie-NOTICE.txt
```

The two with splitting are for [one model on several machines](MODELS.md#one-model-on-several-machines): the `tie`, server and engines that have that module, from one build, in one folder.  The other five have nothing of it.

`start-images.py` reads those rows' images back from the registry, without a login, and writes what each has to prove into `server/internal/start/images.json`.  `tie-program.sh` builds that into the program.  So whoever trusts the signed program needs no other file.  The same source, Go version and images give the same bytes.

What [`tie build`](build-your-own.md) puts a model beside goes in too: `parts.py` reads the engine and the server for each platform out of the release's server images, and the GPU program out of its NVIDIA container, each a layer of its own, and writes their digests into `server/internal/imagebuild/parts.json`.  The models are not downloaded.  Those layers have to stay in the registry as long as that `tie` is in use.

With the variable `DIST_PARTS` set to `yes`, the `parts` job also publishes them on their own, as the signed image `parts-vVERSION`, together with the boot files of the images without an operating system, and what a GPU's disk needs: a boot file for each family of cards, and NVIDIA's GSP firmware, unmodified, in a layer with NVIDIA's licence and a README.  `parts.py` takes no other firmware than the one that `gpu/firmware.pins` names.  Only then do `tie build --raw` and `tie build --gpu FAMILY` work, because the boot files are nowhere else but inside whole disks.  It is set, and v0.8.9 has that image.

**Every program is in that image with every choice of modules that `tie build` has:** with the module that steers a model ([STEERING.md](STEERING.md)), as in everything that we publish, and without it; and the engines and servers for CPUs also with the one that runs a model on several machines ([MODELS.md](MODELS.md#one-model-on-several-machines)), which nothing that we publish has.  The job `boot-files` builds each of the four sets once, side by side (`build-parts.sh`), and passes on the sums.  A program without a module says so in a text of its own, and by that `parts.py` marks the others with `"steering": true` and `"splitting": true`.  If one of the programs that `tie build` can ask for is missing, the `parts` job is red and names it.

The no-OS GPU images of the release go in as well, by the names of their AMIs.  Those AMIs are private until `gpu-amis.yml` makes them public, and until then `tie start aws --gpu` finds none.  The program also knows which regions have them, from `DIST_AMI_REGIONS`, the first one first, and sends nobody to another.

**Two ways to other regions.**  The first one is switched on since December 27, 2026, also for v0.8.9's AMIs:

- **Users copy the GPU images themselves** ([`tie start --copy-image`](START.md#an-image-in-another-region)).  With the repository variable `DIST_AMI_SHARE_SNAPSHOTS` set to `yes`, `public-amis.sh` also shares the snapshot of each AMI that it makes public (`SHARE_SNAPSHOTS=yes`).  The release's role needs `ec2:ModifySnapshotAttribute` for that, and "block public access for snapshots" has to be off in the region.  The user pays for the copy's storage.  AWS charges the transfer between regions to the owner of the original, so to us, each time somebody copies.  A shared snapshot can also be made into a disk and read, by anyone; there's nothing in it that the image and the release don't show already.
- **The release puts them there:** another region in `DIST_AMI_REGIONS`.  Each release then has a whole copy of every AMI there, the CPU images included, because a copy in another region doesn't share the model with a base.  We pay for all of it, for as many releases as `DIST_AMI_KEEP` says.  The role's policy names the regions it may use, and "block public access for AMIs" has to be off there.

So do the release's GPU containers, by digest and with the size of disk they need, for [`tie start aws --no-proof`](START.md#with-an-nvidia-gpu-without-a-proof).  Both get the cards on which the model has run from [`gpu-instances.tsv`](../scripts/dist/gpu-instances.tsv): a card that isn't in it is refused, and the first one is what `start` takes by itself.  A new card goes into that file once the model has run on it.

`publish` waits for the `tie` job.  A dry run (`attest_rows`) does the same with its own images.  Each job of a dry run has a registry of its own, so the image jobs keep their images without the models as artifacts of the run, and the later jobs serve them again (`rehearse.py`).  With `tag_jobs` the dry run also makes the parts image, and then `tie build` builds a container, both disk images and one for a GPU from it.

### No-OS images for confidential VMs

**Off until `DIST_CVM` is `yes`,** and then for the rows of `DIST_ATTEST_ROWS` that have a raw image.  No release has had it.  It has run in dry runs of the release workflow only.

With it, `tie start azure --no-os` and `tie start google --no-os` find images.  A tag does this besides:

1. The `raw` job builds each row's image a second time with `tie build --form raw --attest`: `PROJECT-ROW-vVERSION-amd64-attest.img`.  It is signed and attached like the ordinary one, with `IMG.expect.json`, which says what the image has to prove, and that file's signature.  The ordinary image stays as it is, and AWS gets no AMI of this one.
2. `azure` and `gcp` publish it under a name of its own that ends in `-attest`, for confidential VMs only.  On Azure it goes to `westus` too, where `tie start` makes its machines.
3. `boot-azure` starts one for each boot file on AMD SEV-SNP (Standard_DC2as_v5 in `westus`), and `boot-gcp` on Intel TDX (c3-standard-4).  Each has to answer, and to pass `tie verify` against its `IMG.expect.json`.
4. The `tie` job waits for both clouds' jobs of these images (`scripts/ci/wait-job.sh`), and `machines.sh` puts the images' names there into the program.

A cloud without its variables is skipped here too.  A failure holds the release back.

| Before it is switched on | |
|---|---|
| Azure | room for 2 vCPUs of DCasv5 in `westus`, and the release's role has to be allowed to make machines of `tie-boot` there |
| Google Cloud | room for 4 vCPUs of C3 in `us-central1`, and for one more image per row and kept release |
| A look | a dry run with `attest_rows` and `cvm`: it builds the images and publishes nothing |

A row that holds more than 7000 MiB in memory is refused, because `tie start`'s machine on Azure has 8 GB.

They have HTTPS of their own, as every image does.

Tried by hand on December 24, 2026, with Qwen3-0.6B in a private gallery: `publish-azure.sh` made the image, and `boot-azure.sh` started it on Standard_DC2as_v5 (AMD SEV-SNP) and Standard_DC2es_v6 (Intel TDX) in `westus`.  It answered on both, and `tie verify` passed.  Nobody has tried it from a community gallery yet.

By hand: `TIE_RAW_ARCH=amd64 tie build --row ROW --form raw --attest`, then `publish-azure.sh` and `publish-gcp.sh` with `ATTEST=1`, and `start-images.py --machine`.

### The Mac programs

The Mac programs have no Apple signature, like [the Mac download](#without-an-apple-signature): fetched with `curl` they run, from a browser they are stopped.

## Licences of what is shipped

Mechanism: [`licenses/`](../licenses/README.md) holds the licence texts and
one notice fragment per work. `scripts/dist/licenses.sh ROW FORM OUTDIR`
writes, for one artifact, `NOTICE.TXT` (what is inside, whose it is, what
was changed) and the licence texts it refers to. `build-push.sh` passes
that directory to the build as `/licenses`; `raw-image.sh` passes it to
`mkimage.sh` as `\LICENSES`. The notice is generated at build time because
it names the row, the upstream revision and the project's own copyright
line, none of which is fixed yet.

| Work | Licence | Notice | Read where |
|---|---|---|---|
| llm.asm upstream (x86 engine, format, exporter) | MIT | "Copyright (c) 2026 Alexey Fateev (alesha-pro)" | `LICENSE` of this repository |
| ARM64 engine, bare-metal platform, server | MIT | "Copyright (c) 2026 Trusted Inference LLC" (`COPYRIGHT_NOTICE`) | `LICENSE` of this repository |
| Go runtime and standard library in `/server` | BSD-3-Clause | "Copyright 2009 The Go Authors." | `LICENSE` of the Go distribution |
| go-tpm, go-sev-guest, go-configfs-tsm, google/logger (Apache-2.0); google/uuid, golang.org/x/sys, x/crypto, google.golang.org/protobuf (BSD-3-Clause); go.uber.org/multierr (MIT) in `/server` | Apache-2.0; BSD-3-Clause; MIT | "Copyright (c) 2018, Google LLC"; "Copyright 2022 Google LLC"; "Copyright 2023 Google LLC"; "Copyright 2016 Google Inc."; "Copyright (c) 2009,2014 Google Inc."; "Copyright 2009 The Go Authors."; "Copyright (c) 2017-2021 Uber Technologies, Inc." | `LICENSE` of each module |
| goxmldsig, clockwork (Apache-2.0); etree (BSD-2-Clause) and the other modules in `tie`, a program of its own and in no image | Apache-2.0; BSD-2-Clause; others | [`licenses/notices/tie.txt`](../licenses/notices/tie.txt) | `LICENSE` of each module |
| Qwen3-0.6B, 1.7B, 4B | Apache-2.0 | "Copyright 2024 Alibaba Cloud"; no NOTICE file | `LICENSE` of each Hugging Face repository |
| Qwen3.5-2B, Qwen3.5-0.8B-Base, Qwen3.5-4B-Base | Apache-2.0 | "Copyright 2026 Alibaba Cloud"; no NOTICE file | `LICENSE` of each Hugging Face repository |
| Unsloth GGUF conversions | card: `license: apache-2.0`, linking to Qwen's LICENSE | none stated | the cards of `unsloth/Qwen3-1.7B-GGUF` and `unsloth/Qwen3.5-2B-GGUF` |
| Qwen4-35B-A3B; `unsloth/Qwen4-35B-A3B-GGUF` (the model and its PLE table) | Apache-2.0 | "Copyright 2026 Alibaba Cloud"; no NOTICE file for either | `LICENSE` of each Hugging Face repository (the same file) |
| Kev adapter and head | Apache-2.0 | "Copyright 2026 Jared Palmer"; no NOTICE file | `LICENSE` of `jaredpalmer/kev` on GitHub |
| AMD's firmware for the Radeon PRO V710 (`gc_11_0_3_*.bin`, in the V710's container alone) | AMD's own, for redistribution in binary form with its notice; no reverse engineering, export laws apply (`AMD-FIRMWARE.TXT`) | the licence itself | `LICENSE.amdgpu` of linux-firmware at the pinned commit |
| Kev's training data | each dataset its own (`licenses/notices/kev-data.txt`) | CC BY 4.0 credits for Banking77, CodeReviewer, FlakeFlagger, Aegis 2.0 | Kev's model card; the sources' own pages |

An exported `.asmbin` is a modified form of the weights, so the notice
carries a statement of the changes (Apache-2.0, section 4(b)): quantized,
rewritten in the `.asmbin` layout; for Kev also "adapter merged into the
base weights", "head repackaged", and that neither Alibaba Cloud nor Jared
Palmer endorses the image. A stock GGUF is shipped unmodified and the notice says whose
file it is.

Unclear, to be decided by the owner before any weights ship:

1. **This project's own copyright line.** Settled: `Copyright (c) 2026
   Trusted Inference LLC`, in `LICENSE` beside upstream's line and in
   `COPYRIGHT_NOTICE`.
2. **The licence texts, compared word for word.** The
   `LICENSE` files of Qwen3-0.6B, 1.7B and 4B, Qwen3.5-2B and
   Qwen3.5-4B-Base on Hugging Face and of `jaredpalmer/kev` on GitHub are
   the Apache License 2.0 text from apache.org, word for word, with only
   the appendix's copyright line filled in: "2024 Alibaba Cloud" (Qwen3),
   "2026 Alibaba Cloud" (Qwen3.5), "2026 Jared Palmer" (Kev). The notices
   in `licenses/notices/` carry those lines.
3. **Files that others converted.** Settled: GGUF files from other
   publishers are shipped and posted unchanged, with credit to whoever
   converted them and under the model's licence. What the pages of the
   pinned files say of a licence, read at the pinned commits on December
   30, 2026: Unsloth's (Qwen3-4B, Qwen3.5-2B and 4B, Qwen3.6, Qwen4 and
   Gemma 4 12B, 26B-A4B and 31B), the GGML project's of
   Qwen3-Reranker, gpt-oss-20b and Gemma 4 E2B and E4B, bartowski's of
   Mistral 7B and Granite 3.1, and LM Studio's of Qwen3.8 state
   `license: apache-2.0`, as the makers do, and add no terms.
   bartowski's Phi-4-mini states none; the model is Microsoft's, under
   MIT. The GGML project's Nemotron 3.5 Lightning says `license: other`
   without a name; the model is NVIDIA's, under OpenMDW 1.1.
4. **Kev's training data.** Settled: Kev ships with the Apache-2.0
   notices and a training-data notice. Kev's card lists thirteen Hugging
   Face datasets plus CodeReviewer, FlakeFlagger and data Kev's code
   generates. The notice (`licenses/notices/kev-data.txt`) lists them with
   the licence or terms of each at its source, says that each keeps its own
   and that no training or evaluation data is in the image, and carries the
   CC BY 4.0 credits for Banking77, CodeReviewer, FlakeFlagger and Aegis
   2.0. The terms of three sources limit commercial use of the data: the
   Yelp dataset agreement, the Amazon Multilingual Reviews Corpus
   (academic research only) and AG's corpus; the notice says so and that
   whether such terms reach the weights is not settled. Nothing from Kev's
   `evals/` folder is shipped (it holds Yelp and Amazon text). Kev's card
   also says: no use for consequential decisions about people without
   human review.
5. **The Hugging Face repository `jaredpalmer/kev-0.8b` has no licence
   file**, only `license: apache-2.0` in its card; the text and the
   copyright line come from the GitHub repository. Whether
   `jaredpalmer/kev-4b` has one was not checked; the image carries the
   GitHub repository's text and line either way.
6. **Upstream pull request #64 (the Q4 format and x86 kernels)** was not
   merged upstream when its code was taken. It was offered to an MIT
   project; its author has not stated a licence beyond that.
7. **Trademarks.** Settled: the project's name, TIE, does not use "Qwen"
   or "Kev"; they appear only in tags and labels that say which model is
   inside.
8. **Usage terms beyond the licence.** The Qwen cards were not read for
   acceptable-use text; Apache-2.0 has none.

## What is in an image, and what is not

Container images, read from the `Dockerfile` (no image was built here):

- The final stages are `FROM scratch` and receive only `/asm-llm`,
  `/model/model.asmbin`, for a Kev row `/model/model.asmbin.kev`, in the
  server image `/server` and `/model/model.asmbin.crc` (the model's check
  file, written by the `modelcheck` stage; the server compares the model
  with it at every start, [server/README.md](../server/README.md#model-check-at-start)),
  and `/licenses`. No shell, no package lists, no
  Go cache, no sources: those stay in the `tools`, `weights`, `engine` and
  `frontend` stages, which are not pushed.
- The main build context is an allow list (`.dockerignore`: `Makefile`,
  the engine sources, `server/`, the exporter, `docker/export_weights.sh`).
  `scripts/baremetal/` and with it every `config.local.sh`, `.state/` and
  `out/` is outside it; `config.local.sh` and `.env` are excluded by name
  as well. The weights and the licences come in as named contexts that
  hold exactly those files.
- Both engines have the same three modes (`--exact`, the default; `--fast`;
  `--fast-prompt`). They differ for Q4_K matrices in prompt chunks
  ([VERIFICATION.md](VERIFICATION.md#what-exact-means)) and in the KV
  cache, 16-bit floats in fast mode
  ([VERIFICATION.md](VERIFICATION.md#16-bit-kv-cache)); the released
  images, which hold Q8_0 weights, give exact output in fast mode with
  `--kv f32`, and the same bytes on every machine in both modes. The
  server image starts the engine with `--fast` on arm64 and `--fast-prompt`
  on x86-64 CPUs with AMX-INT8 or AVX-512 VNNI; `TIE_EXACT=1` keeps exact
  mode ([server/README.md](../server/README.md#engine-mode)). The AMIs and
  the raw images start the engine with `engine_args=--fast` from their LLM.CFG.
- No build argument is a secret. The optional download in the weights
  stage is anonymous. A Hugging Face token must not be added as a build
  argument (arguments end up in the image history and in the provenance);
  it would have to be a BuildKit secret mount.
- The server binary is built with `-trimpath -ldflags="-s -w"`. Built that
  way on the development host it is 7.4 MB and holds no path of the build
  machine; the bare-metal EFI binary and the x86 Qwen3.5 engine hold none
  either (`strings`, searched for home directories, account names and
  token patterns).
- Size: the weights, plus the engine (about 95 KB on arm64, 45 KB on amd64), the server and about
  25 KB of licence files.

To confirm on the first real build:

    make image-server-multi ... OCI_OUT=build/server.oci.tar    # or build-push.sh, without --push
    crane export IMAGE - | tar -tv                               # every file of the final image
    docker history --no-trunc IMAGE                              # no token in any ARG or ENV

Raw image:

- `raw-image.sh` writes `LLM.CFG` with `mode`, `model`, `port`, `name` and
  nothing else: no `trace`, **no `api_key`**. A token goes in only with
  `BAKE_TOKEN=yes TOKEN_FILE=file`, and the image's `.json` then says
  `"token_baked":true`.
- The upload step of `raw-image.sh` and `publish-*.sh` read `LLM.CFG` out
  of the image (`cfg_gate`) and refuse an `api_key=` line, `metadata=off`
  without a token and `metadata_addr=`. A carriage return counts as a line
  end, as in the image's own parser, and an image whose `LLM.CFG` cannot be
  read is refused. So is one that has anything but zeros where no file is
  (`fat-rest.py`): that could be an earlier `LLM.CFG`, with its token.
- A model's name with a control character, a quote or a backslash, and a token
  file whose first line is empty, make no image: what is asked for with a
  token has it on a line of its own, or isn't made.
- The test rigs bake a random token and `trace=1` (with
  `TOKEN_FROM=metadata`: `trace=1` only, the token goes into the user data
  at launch), keep the token in `.state/token` (ignored by git) and, on
  AWS, upload the `LLM.CFG` to the rig's bucket. An AMI, VHD or image made
  by a rig must never be shared.
- Consequence: a released raw image carries no secret, and on a cloud it
  takes its token from `TIE_API_KEY` in the instance's user data at boot
  ([BAREMETAL.md](BAREMETAL.md#token-from-the-instance-metadata)). An
  instance launched without one refuses every `/v1/` request (`/healthz`
  and `/readyz` stay open). Under QEMU, where there is no metadata service,
  the image without `api_key=` is open as before. [SECURITY.md](SECURITY.md)
  still requires a private network with only the load balancer admitted:
  the token crosses it in clear text.

## The bearer token

Containers: `TIE_API_KEY`, or `TIE_API_KEY_FILE` with a mounted file
([server/README.md](../server/README.md#bearer-token)). Per platform that
is the platform's own secret mechanism (an ECS task `secrets` entry from
Secrets Manager or Parameter Store, a Kubernetes Secret as a volume or
variable, a Cloud Run or Container Apps secret). The ECS template in
`deploy/aws/` sets none. The image itself never contains one.

Raw image: on a cloud it asks the instance metadata service for the
user data right after DHCP and takes the token from a line
`TIE_API_KEY=<token>` (AWS user data through IMDSv2, Azure `userData`,
Google's `user-data` attribute); otherwise it uses `api_key=` of `LLM.CFG`;
with neither it refuses every `/v1/` request
([BAREMETAL.md](BAREMETAL.md#token-from-the-instance-metadata)).

| Option | What it means |
|---|---|
| Public image, token in the user data | one released image for everyone: `TIE_API_KEY=...` in a user-data file at launch (`aws ec2 run-instances --user-data file://ud.txt`, `az vm create --user-data ud.txt`, `gcloud compute instances create --metadata-from-file user-data=ud.txt`). A new token is a new instance (or a restart after the user data is changed), not a new image. User data is not a secret store: anyone allowed to read the instance's attributes can read it ([SECURITY.md](SECURITY.md)) |
| Public image, no user data | `/v1/` refused; only `/healthz` and `/readyz` answer |
| Private copy with a token | download the released file, verify it, `set-config.sh my.img --token-file FILE`, import it into your own account (`VISIBILITY=private PUBLISH=yes publish-*.sh`, or the cloud's own import). Used when the user data has no `TIE_API_KEY`. The token is in the image: whoever can read the image or its snapshot has it. `set-config.sh` also overwrites what the change leaves on the disk, so an old token is gone from the image. On Azure a private image goes only into a gallery that is shared with nobody |
| Build your own image | `BAKE_TOKEN=yes TOKEN_FILE=file raw-image.sh ROW`; the same properties |
| Open on purpose | a private copy with `metadata=off` and no `api_key=` (`set-config.sh my.img --no-token metadata=off`): anyone inside the allowed network can use it |

Not built: a secret manager (it would need TLS and request signing inside
the image; the load balancer or a sidecar would have to do it), and
`LLM.CFG` from a second small volume attached at launch.

## Scripts

Every artifact is built through `tie build` ([build-your-own.md](build-your-own.md)): `--row ROW --form server|eval|raw|gpu|container` for a row of `models.tsv`, in a checkout, with the `tie` that `make tie` builds, a GGUF file for a model of a user's own. It checks the model file, records its reference answer in exact mode with the engine of the image, writes the build manifest (`BUILD.JSON`: `/licenses/BUILD.JSON` in the images, `\LICENSES\BUILD.JSON` on the raw image's boot partition, served at `GET /v1/build`), then for a row runs `build-push.sh` or `raw-image.sh` below with `TIE_BUILD_MANIFEST` set. Those scripts still run alone.

**Nothing is pushed unless you say `--push`.**  Without it `build-push.sh`, and so `tie build --row ROW --form server|eval`, writes the image to `build/dist/ROW/KIND.oci.tar` (or `OCI_OUT=FILE`), which `docker load -i` takes.  The release workflow passes `--push`.  `make image-server-multi` and `image-eval-multi` need `PUSH=1` or `OCI_OUT=FILE`.

All in `scripts/dist/`; each has its usage in its header.

| Script | Does |
|---|---|
| `config.sh` | sourced by the others: settings, `--dry-run`, the model rows |
| `models.tsv` | the model rows |
| `licenses.sh ROW FORM DIR` | notice and licence texts for one artifact |
| `fetch-weights.sh ROW` | the model file from pinned sources: Qwen3-0.6B and 1.7B Q8_0 through `scripts/ci_fetch_model.sh`; a GGUF row with a pinned commit and sha256; a Kev row from its pin file ([Kev rows](#kev-rows)) |
| `build-push.sh [--push] ROW KIND` | wraps `make image-KIND-multi`: licences, labels, provenance and SBOM, records the digest.  With `--push` it pushes the version tag, and takes up the tag of this release on a re-run; without, it writes a file |
| `mirror.sh ROW KIND` | copies that digest to every mirror and checks it |
| `sign.sh ROW KIND` | cosign signature and model attestation, in every repository |
| `verify.sh IMAGE`, `verify.sh --raw FILE` | what a user runs; `VERIFY_WAIT=` waits for a registry that lags |
| `promote.sh ROW KIND` | moves the moving tags to the verified digest, unless a newer release is out |
| `images.sh` | the plain-text list of published images (`TAGS_FILE=` instead of `crane ls`) |
| `site-images.sh DIR` | writes that list as `images` into a `gh-pages` checkout, commits and pushes it if it changed |
| `gpu-instances.tsv` | the cards that `tie start` takes at AWS for each GPU row, the best first, for `start-images.py` and `gpu-amis.yml` |
| `signed-expect.sh IMG.expect.json ...` | for the program `tie`: is what an image has to prove, or what a cloud calls it (`IMG.azure.txt`, `IMG.gcp.txt`), signed by this release's own run |
| `start-images.py MODEL=REF ...` | what `tie start` may run and each image has to prove, read from the registry into `images.json` |
| `parts.py REF ...` | the engine and the server that `tie build` takes, read from the registry into `parts.json`; `--layout DIR` with `--from FOLDER` and `--boot NAME=FILE`: an image of them, the boot files and NVIDIA's firmware |
| `build-parts.sh OUT` | the programs for `parts.py --from`: the boot files and the GPU container's; with `STEERING=0` or `SPLITTING=1` the engines and servers for CPUs, without the module that steers or with the one that splits |
| `rehearse.py keep REF DIR`, `serve PORT DIR ...` | a dry run's images, without their models, from the job that built them to the jobs that read them |
| `tie-program.sh MODEL=REF ...` | [the program `tie`](#images-with-attestation-and-the-program-tie): `STEPS="build sign upload"` |
| `raw-image.sh ROW` | the raw image: `STEPS="build pack sign upload"` builds, gzips, signs and attaches it |
| `set-config.sh IMG ...` | edits `LLM.CFG` inside a private copy |
| `fat-rest.py check\|clear IMG` | whether a raw image has anything on its disk beside its files, and overwrites it |
| `ami-ids.sh list ...` | the ids of a release's AMIs (`gpu-amis.yml`) |
| `gpu-outcomes.py` | which of the GPU AMIs have answered and may be made public, and which cards are missing (`gpu-amis.yml`) |
| `publish-aws.sh`, `publish-azure.sh`, `publish-gcp.sh` | the raw image as a cloud image; nothing without `PUBLISH=yes`; `RAW_ARCH=amd64` for the x86 image: an `x86_64` AMI, an `x64` gallery image definition `<project>-<row>-amd64` (arm64: `-arm64`), an `X86_64` Compute Engine image, named and in a family ending in `-amd64` (arm64: `-arm64`). `publish-azure.sh` makes the gallery only with `CREATE_GALLERY=yes` |
| `fetch-raw.sh ROW` | the raw image of a row from the GitHub release (a draft too) into `build/dist/ROW/raw/`, unpacked, with its `.sha256` and bundle, where `publish-*.sh` look for it |
| `boot-azure.sh ROW IMAGE`, `boot-gcp.sh ROW IMAGE` | boot a gallery image version or Compute Engine image as a user would, wait for `smoke.sh` and a 401 without the token, delete what they made.  With `ATTEST=1` on a confidential VM, and the image has to prove what it runs |
| `machines.sh EXPECT-DIR [NAMED-DIR]` | the no-OS images of a release that prove what they run, as `tie-program.sh` takes them: GPU images by their AMIs, those for confidential VMs by the names the clouds gave them |
| `share-aws.py`, `bases.tsv` | a no-OS GPU image's snapshot on top of its model's base, and the bases ([A model stored once](#a-model-stored-once)) |
| `raw-sizes.tsv` | the instance type each raw row boots on, per cloud and architecture, by its memory in use ([Instance sizes](#instance-sizes)) |
| `exact-support.tsv`, `exact-support.sh list`, `check [vVERSION]` | the exact versions with support and their last releases ([Exact versions with support](#exact-versions-with-support)) |
| `quota-gcp.sh ROW...` | whether the release's Compute Engine images fit the project's quota; if not, deletes the ones that `prune-gcp.sh` would after the release, when that is enough; nothing without `PUBLISH=yes` |
| `newest-release.sh` | whether `VERSION` is the newest release: `yes`, or `no` when a higher one is published |
| `release_test.py` | when the release workflow publishes: its condition worked out for made-up results of the jobs |
| `prune-azure.sh`, `prune-gcp.sh` | keep the newest `KEEP` (10; the release workflow passes `DIST_IMAGE_KEEP`) release versions of each image definition or family, `VERSION`, and the releases `exact-support.tsv` names; delete the others; nothing without `PUBLISH=yes` |
| `public-amis.sh ROW[:ARCH]...` | makes a release's AMIs public in the order given, as many as the quota allows |
| `prune-amis.sh REGION...` | keeps the AMIs of the newest `KEEP` (10; the release workflow passes `DIST_AMI_KEEP`) release versions of each row and architecture, of `VERSION` and of the releases `exact-support.tsv` names, and the newest public one of each row and architecture per region; deregisters the older ones and deletes their snapshots; nothing without `PUBLISH=yes` |
| `smoke.sh ROW URL` | one request a running image of the row must answer: embeddings, rerank, the model list of a Kev row, or a chat completion |
| `image-diff.py A B`, `image-diff.py --raw A.img B.img` | two builds of an image compared file by file (sha256), with their labels and config; `--expect-same` files must be identical (the dry run's comparison) |
| `check-guide.py` | whether the release publishes every image that [ATTESTED-GPU.md](ATTESTED-GPU.md) names: from its settings, and with `--images` in the list built into `tie` |
| `check-release.sh [vVERSION]`, `repository.json` | the description and topics GitHub should show, against the live ones, and the version's entry in `CHANGELOG.md` ([Before the tag](#before-the-tag)) |
| `own-run.py names`, `own-run.py line` | every job that has to have run on a release's commit, out of the workflow files; as one line, what a run on machines of our own says that it ran ([Before the tag](#before-the-tag)) |
| `check-green.py COMMIT` | whether every job ran on exactly this commit and is green ([Before the tag](#before-the-tag)) |
| `test.sh` | the scripts against stand-ins for `cosign`, `docker`, `make`, `aws`, `gh`, `curl` (`make test-dist`, also in CI) |

One row by hand, in order:

    export PROJECT=... OWNER=... COPYRIGHT_NOTICE='Copyright (c) ...' VERSION=0.1.0
    export MIRRORS="public.ecr.aws/ALIAS/NAME docker.io/ACCOUNT/NAME"
    export WEIGHTS=models/qwen3-0.6b-q8_0.asmbin
    make tie
    build/tie build --row qwen3-0.6b-q8_0 --form server --push   # check, reference, manifest, build-push.sh
    sh scripts/dist/mirror.sh     qwen3-0.6b-q8_0 server
    sh scripts/dist/sign.sh       qwen3-0.6b-q8_0 server      # COSIGN_KEY=... outside CI
    sh scripts/dist/promote.sh    qwen3-0.6b-q8_0 server      # verifies first
    STEPS="build pack" build/tie build --row qwen3-0.6b-q8_0 --form raw
    STEPS="sign upload" sh scripts/dist/raw-image.sh qwen3-0.6b-q8_0
    PUBLISH=yes sh scripts/dist/publish-aws.sh qwen3-0.6b-q8_0

`.github/workflows/release.yml` does the container part (build matrix,
push, mirror, sign with OIDC, verify, promote on a tag) and the raw images
([The raw image](#the-raw-image)); on a tag, with `DIST_AMI_ROLE_ARN` set,
the raw job also runs `publish-aws.sh` through that role into
`DIST_AMI_REGIONS` and attaches `IMG.aws.txt`; with the Azure and Google
variables set, the `azure` and `gcp` jobs publish the same files there
([Azure and Google Cloud in the release](#azure-and-google-cloud-in-the-release)). It starts only from the Actions tab or
from a tag `v*`, and every job is skipped unless the repository variables
`DIST_PROJECT`, `DIST_OWNER`, `DIST_REGISTRY` and `DIST_COPYRIGHT_NOTICE`
are set, so a fork does nothing. On a tag it builds the rows of `DIST_ROWS`
in every form they have (`server`, `eval`, `raw`); from the Actions tab the
rows and kinds are inputs. It builds only rows `fetch-weights.sh` can
fetch.

A dry run (from the Actions tab, `dry_run` on a branch; refused on a tag)
builds and tests what a release would, and publishes nothing: no push to a
registry (each job pushes to `registry:2` on its own runner), no mirror,
signature, promotion, site update, release asset or AMI. With `tag_jobs` it
also makes what only a tag makes otherwise: the import image, the Helm chart
and the parts image. Each smoke job
builds its own architecture's image with `tie build`, so its
reference answer is recorded natively, serves it, runs `smoke.sh`, then
restarts it with `TIE_EXACT=1` and checks the served manifest and chat
answer (`tie verify --url`). With `compare_ref` (a branch or tag)
each image and raw image is also built by that ref's `build-push.sh` /
`raw-image.sh`, and `image-diff.py` lists what differs (the engine and the
model file must not), and the reference answer is re-run with that build's
engine and model. The last job, `dry-report`, checks that every row's
reference answers from amd64 and arm64 are the same bytes.

## Before the tag

The release workflow checks 1, 2 and 3, and
`exact-support.tsv` ([Exact versions with support](#exact-versions-with-support)),
and stops the release, before anything is built, if one is missing.  Nothing
checks the others.

It also stops a tag unless every job has run on exactly this commit and is green
(`scripts/dist/check-green.py`).  Two things have to be so:

- Each workflow that a push to main starts has run on this commit on GitHub, and
  the newest run of every workflow that ran on it is green and over.
- Every job of the workflows that can run "every job" (CI, Suites, GPU, Bare metal,
  Models, Worker, Exact contract) has run.  An ordinary run isn't enough for that,
  even if it's green: it leaves out the jobs whose files haven't changed
  ([TESTING.md](TESTING.md)), and the ones that only run at night.

GitHub shows the second one with a green run of each of these workflows with all
jobs: `gh workflow run gpu.yml --ref BRANCH -f full=true`, and so on.  A run on
machines of our own does it too, for all of them at once.  The commit has the status
`own-run` then, set by the repository's owner, with the line that
`python3 scripts/dist/own-run.py line` prints as its description: the number of the
jobs and a sum over their names.  `own-run.py names` lists them.  They come out of the
workflow files, so a job that was left out gives another line, and the tag stops.
The one job that needs a Mac isn't in it: GitHub runs that one on every push.

With our own run, GitHub's GPU and Suites runs needn't be over.  A run of GitHub's
that failed, or that has a failed job so far, always stops the release.

The reasons are in the plan job's log and summary, with the jobs that nothing shows.
Ask it before the tag: `GH_REPO=OWNER/NAME python3 scripts/dist/check-green.py COMMIT`.

1. **Changelog.**  `CHANGELOG.md` has the version's entry,
   `## vVERSION (Month D, YYYY)`, with text under it, and `changelog.d/` has
   none left.  `python3 scripts/changelog.py fold vVERSION "Month D, YYYY"`
   makes the one from the other.
2. **Description and topics on GitHub.**  `scripts/dist/repository.json` still
   describes TIE, and GitHub shows the same.  `GH_REPO=OWNER/NAME sh
   scripts/dist/check-release.sh vVERSION` runs both checks and prints the
   `gh repo edit` command for a difference.  Run that by hand: the workflow's
   token can't change them.
3. **The variables fit what we promise.**  [ATTESTED-GPU.md](ATTESTED-GPU.md) has
   its reader use images, and the release must make them (`check-guide.py`).  The
   variables (`gh variable list`, `gh variable set NAME --body VALUE`):

   | Variable | Without it | On December 27, 2026 |
   |---|---|---|
   | `DIST_ROWS` | no images | 21 rows |
   | `DIST_GPU_ROWS` | no GPU images and no GPU containers | 9 rows: Qwen3-4B, Qwen3.5-4B and the seven larger ones that gpu/README.md names, [the list](#gpu-containers) |
   | `DIST_GPU_DISK_ROWS` | the larger models have no image without an operating system, which ATTESTED-GPU.md promises.  No script checks that | gpt-oss-20b, Gemma 4 26B-A4B, Qwen3.8-27B, Qwen4-35B-A3B and Muse Glimmer: [the list](#gpu-images) |
   | `DIST_ATTEST_ROWS` | no program `tie`, and no container under a name that ends in `-attest` | `qwen3-4b-q4_k_m` |
   | `DIST_PARTS`: `yes` | `tie build` makes no image without an operating system | `yes` |
   | `DIST_CVM`: `yes` | `tie start --no-os` finds nothing on Azure and Google Cloud | not set; [what it needs first](#no-os-images-for-confidential-vms) |
   | `DIST_GPU_CC_ROWS` | no [image for a GPU in confidential mode](#the-image-for-a-gpu-in-confidential-mode), and its guide says so | not set |
   | `DIST_AMI_SHARE_SNAPSHOTS`: `yes` | nobody can copy our GPU images into another region ([how](#images-with-attestation-and-the-program-tie)) | `yes` |
   | `DIST_SITE_HOLD`: `yes` | the release writes the new list of images to the site's `/images` by itself.  With it, run `scripts/dist/site-images.sh` when the site may change | `yes`, from December 28 on |
   | `DIST_PUBLISH_WITHOUT_GPU` | the release waits for its GPU images, as it should | not set |

   **Without `DIST_ATTEST_ROWS` the release stops here,** because the guide needs the program `tie`.
   No release has had `DIST_CVM` yet.  Try it in a dry run, with `attest_rows`, `cvm` and `tag_jobs`.
4. **README.**  Its text and commands are true for the new version.  `git grep -n
   "next release"` finds what we said would come: in the README, `docs/START.md`,
   `docs/ATTESTED-GPU.md` and others.
5. **Both roadmaps.**  "What's next" in the README, and "Ships today" and
   "Coming next" on the site's front page and `/developers/`: what ships moves
   out of next.
6. **GPU containers.**  Run the ones of this commit on a GPU, the V710's with
   `scripts/gpu/v710-check.sh` ([GPU containers](#gpu-containers)).
7. **Real model files.**  `make test-real-models` with files of each family
   ([TESTING.md](TESTING.md)), on an x86-64 and on an ARM64 machine.  No
   workflow runs these.
8. **Security review.**  `docs/ATTACK-SURFACE.md` is checked in CI.  Before version 1,
   and before a release with a new listening path or file format, also a full pass over
   it: what came in since the last one, attacked place by place.
9. **Release notes.**  Written from [RELEASE-NOTES.md](RELEASE-NOTES.md), ready
   to go into the draft release while the workflow runs.  A draft without them
   is published with GitHub's generated notes.

A [dry run](#scripts) on the branch builds and tests all of it first, and publishes nothing.
It gives a warning, not an error, for the second and the third check, and skips the first.
Everything that a release makes, with the variables' rows:

    gh workflow run release.yml --ref BRANCH -f version=0.0.0 -f dry_run=true \
      -f rows="$(gh variable get DIST_ROWS)" -f attest_rows=qwen3-4b-q4_k_m -f cvm=true -f tag_jobs=true

What it can't try: signatures, uploads, the mirrors, the clouds' images and their boots.

## After the release is out

1. **The GPU AMIs.**  They're private until you start their workflow, and until then the
   first command of [ATTESTED-GPU.md](ATTESTED-GPU.md) finds no image:

   ```bash
   gh workflow run gpu-amis.yml --ref vVERSION -f make_public=true
   ```

   It starts each on its cards, has it prove itself, then makes it public ([how](#gpu-images)).
   Look at its summary: the quota may leave some out.  Then run
   `tie start aws --gpu g6.xlarge` with the released `tie`, from another account.
2. **Website and model pages.**  The hand-written pages on `gh-pages`, and the
   model pages, which come from `scripts/site/`.  Not before: their commands use the
   newest release's number.
3. **The site's `docker run` lines.  Once, for the first release after v0.8.6:** the server
   doesn't start without a token any more.  The model pages have `-e TIE_API_KEY` already.  Three
   lines on `gh-pages` don't (December 24, 2026): `run-cmd` in `index.html` and in
   `developers/index.html`, and the first example there.  Each needs `-e TIE_API_KEY` or
   `-e TIE_NO_API_KEY=1`.  The `eval` images have no server and need nothing.
4. **The Big Picture.**  In `scripts/site/coverage.yml`, `next` becomes `released` for what
   the release really has, cell by cell, with the notes and the captions that say "next
   release".  `coverage.rb` writes it into both pages.

## Tested and not tested

Run on the development host (x86-64):

| | How |
|---|---|
| `licenses.sh` | every kind of row; refusals (no copyright line, unknown row, a form the row lacks) |
| `docker/export_weights.sh` | by hand: one `.gguf`; an `.asmbin` with a `.kev`; two model files (refused) |
| `make inference MODEL_ARCH=qwen35` | builds `build/asm-llm-qwen35` (the command the Dockerfile now runs for amd64 Qwen3.5 images) |
| `mkimage.sh` with `LICENSES_DIR` | image of the model-free engine: `sgdisk -v` clean, `mdir` shows `\LICENSES` with the three files |
| `build-push.sh` | `--dry-run`; and for real through `make` with a stand-in `docker` that records its arguments: labels with spaces arrive as single arguments, the digest is read from the metadata file |
| `mirror.sh`, `sign.sh`, `promote.sh`, `verify.sh` | `--dry-run`; with stand-ins for `crane`, `cosign`, `docker`: a tag with another digest is refused, keyless outside CI is refused, tags are not moved when verification fails; the attestation printer on a made-up cosign answer |
| `raw-image.sh` | `--dry-run` of all four steps for `qwen3-0.6b-q8_0`; a real build with the real `BOOTAA64.EFI` and a stand-in model file; the rest in `test.sh` |
| `raw-image.sh` with the real Qwen3-0.6B Q8_0 export | the 664 MB image (model 643,469,504 B, `\LICENSES`, `LLM.CFG` of four lines) booted under `qemu-system-aarch64` (2 cores, 3 GB): listening 1.1 s after entry, `GET /v1/models` 200 without any token, `POST /v1/internal/poweroff` 403. No completion was requested |
| `set-config.sh` | on that image: token from a file, keys replaced and added, token removed, token on the command line refused |
| `publish-*.sh` | without `PUBLISH=yes`: plan printed, exit status 2, no call made; `--dry-run`; `PUBLISH=yes` with stand-ins for `aws`, `az`, `gcloud` (`vhd.py` and `pack.py` really ran on the small image); blocked public sharing stops before anything is created; an image with a token is refused |
| `test.sh` (`make test-dist`) | `verify.sh`: a signature or attestation that comes late is waited for (5, 10, 20 s ...), never longer than `VERIFY_WAIT`; another signer, another predicate type and an attestation that does not verify fail without waiting. `build-push.sh`: a tag of an earlier attempt of the run, or signed by this ref, is taken up without a build; one of another commit, another run unsigned, or signed by someone else is refused. `publish-aws.sh`: unblocking only the blocked region and only with `UNBLOCK_PUBLIC_AMIS=yes`, waiting for `unblocked` before the upload; encryption by default and an encrypted snapshot stop it; `metadata=off` without a token and `api_key=` are refused; `AMI_ID` copies and publishes without an import; the home AMI is available before it is copied; the public AMI quota (one more than the quota in any region stops it before anything is created; a raised quota; an unreadable quota counts as 5; no check for private AMIs) and a deprecation time on every AMI (`DEPRECATE_AFTER_DAYS=0` turns it off). `raw-image.sh`: build and pack (the `.gz` unpacks to the image, no token, metadata lookup on, licences on the volume), keyless signing of both files, what the upload attaches, a new draft, `--clobber` on a draft, refusal on a published release that has the file, refusal of a token, of `metadata=off`, of a `.gz` that is not the image; `cfg_gate` with a token after a carriage return and with no readable `LLM.CFG`. `fetch-weights.sh`: a Kev row from its pin file, and the refusals (wrong sha256, a third repository, short commit, a path, two commits, a base commit other than `models.tsv`'s, an export that differs). `build-push.sh`: a Kev row's labels, attestation and notice name both commits. `images.sh` on a stand-in tag list: header, no `sha256-*` tags, references, versions in version order, `docker run` for server images only, unpublished rows left out, unknown tags kept, mirrors, footer, the same output for the tags in another order. `site-images.sh` against a local bare `gh-pages` that refuses non-fast-forward pushes: one commit with only `images`, none when unchanged, a refused push tried again on top of a commit made meanwhile, a checkout with changes refused. The x86 image: `raw-image.sh` with `RAW_ARCH=amd64` (`make baremetal-x86`, `BOOTX64.EFI`, `engine_args=--exact`, the manifest's `arch`; a qwen35 row with `BMX_ENGINE=asmllm-qwen35`, on arm64 the one image), `raw-sizes.tsv` (a line for every raw row that ships, every line a row of `models.tsv`, `raw_size` per cloud and architecture), `publish-aws.sh` registers `x86_64`, `publish-azure.sh` makes an `x64` definition, `publish-gcp.sh` an `X86_64` image without gVNIC. `public-amis.sh`: arm64 rows take the free places before amd64 ones, a row without `:ARCH` is arm64, a list file only for a public row. `check-release.sh`: the same topics in another order pass; another description, other topics, no answer from GitHub, a description over 350 characters, and a tag whose changelog entry is missing, undated or empty stop, with the command that fixes GitHub. `smoke.sh`: chat, embeddings, rerank and Kev requests, gpt-oss's low reasoning effort and longer answer, wrong answers fail, the retries and `WAIT`. `licenses.sh` for the Nemotron, Granite 4, Gemma 4 E2B / E4B and gpt-oss rows: their own notices, NVIDIA's licence as `WEIGHTS-LICENSE.TXT` and its notice line; `build-push.sh`: the licence label of a Nemotron row |
| `prune-amis.sh` | in `test.sh`: `KEEP` 10 by default; with `KEEP=2`, the newest two versions per row and architecture kept (0.5.10 above 0.5.9), the release's own kept though older, the newest public AMI of a row and architecture kept below the newest two (unless one of those is public), architectures and regions counted apart; an AMI not `available`, of another owner, or named with a version suffix left alone; a snapshot another AMI uses or the account does not own kept; a failed deregistration keeps its snapshots and fails the run; `KEEP=1`; nothing without `PUBLISH=yes`. `--dry-run` against the release account on 2026-12-07 (describe calls only) |
| `prune-azure.sh`, `prune-gcp.sh` | in `test.sh`: the newest two of each image definition or family kept with `KEEP=2` (0.5.10 above 0.5.9), the release's own kept, a version not `Succeeded` or an image not `READY` left alone, a version with a suffix and another name left alone, `KEEP` 10 by default, nothing without `PUBLISH=yes` |
| `publish-azure.sh`, `publish-gcp.sh` in `test.sh` | names (`tie-ROW-ARCH`; `tie-qwen3-0-6b-q8-0-v0-5-0-amd64` in `tie-qwen3-0-6b-q8-0-amd64`), the SCSI and NVMe feature, the sha256 as a tag or in the description, the upload deleted, the ids written for the release; no gallery without `CREATE_GALLERY=yes`, a public version only into a community gallery, the gallery not made or shared twice, a version with a suffix refused; `allAuthenticatedUsers` only when public, an image that exists taken up if it was made of the same raw image and refused if not, the upload deleted when a step fails |
| Azure, for real | on the 0.6.2 raw images of `qwen3-0.6b-q8_0`: `vhd.py` and the page-blob upload, a private gallery, both image definitions and versions with the flags of `publish-azure.sh`, the upload's storage account deleted, then `boot-azure.sh` from each version (x86-64 on D2as_v5 and D2as_v7, Arm64 on D2pls_v5: answer, 401 without the token, everything it made deleted), `prune-azure.sh` without `PUBLISH=yes` against that gallery (its plan only). `publish-azure.sh` itself was not run in one piece against Azure, and nothing in a community gallery |
| Azure and Google Cloud, public, for real (2026-12-09) | the v0.7.0 raw images of `qwen3-0.6b-q8_0`, arm64 and amd64, signature checked: `publish-azure.sh` made the community gallery `trustedinference-da42815b-8a2e-4113-818c-c1afab43d4bd` (with `CREATE_GALLERY=yes`) and both versions; `publish-gcp.sh` both images in `tie-release-images`, `allAuthenticatedUsers` bound. `boot-azure.sh` by the community name (Arm64 on Standard_D2pls_v5, x86-64 on Standard_D2as_v7) and `boot-gcp.sh` by the family through IAP (c4a-standard-2, n2-standard-2): an answer, 401 without the token, everything removed. The release workflow's `azure` and `gcp` jobs have not run on GitHub yet |
| `release.yml` | `actionlint` 1.7.12 with shellcheck: clean |
| `scripts/check_tree.sh`, `shellcheck` | pass; shellcheck's remaining notes are style |

The release workflow runs on every tag. For
v0.8.3 it built, signed and published 21 server images and 4 eval images,
raw images of six rows for both architectures (as AMIs, Azure gallery
versions and Compute Engine images), the GPU images and the Helm chart;
answered from each server image on both architectures but Qwen3.6-35B's;
and booted Qwen3-4B (both architectures) and Qwen3.5-4B (x86-64) on AWS,
Azure and Google Cloud.

Not run:

- the Qwen3.6-35B server image in the workflow (a hosted runner has neither
  the disk nor the memory);
- a boot on a cloud, in the workflow, of the rows other than Qwen3-4B and
  Qwen3.5-4B, and of the arm64 Qwen3.5-4B image;
- a user's own `cosign` key instead of keyless signing.

## Decisions for the owner

Settled:

1. **Name and account**: the project is TIE (Trusted Inference Engine).
   `PROJECT=tie`, `OWNER=jpr5`; the source stays `github.com/jpr5/llm.asm`,
   so signatures name that repository's release workflow (`verify.sh` with
   `SOURCE_URL=https://github.com/jpr5/llm.asm`).
2. **Registry**: `ghcr.io/jpr5/tie` canonical, one repository with a tag
   per model and kind.
3. **Signing identity**: keyless, through the release workflow.
4. **Licences**: see questions 1 to 4 and 7 above.
5. **Cloud images**: AWS us-west-2 (until 0.6.0 also us-east-1 and eu-west-1), from the
   account 035136508051 ("Operations", first named `tie-release`), which
   since December 23, 2026 is in TIE's own organization. It exists because EBS
   encryption by default is on in the Darkridge account in us-west-2:
   there, import and copy make encrypted snapshots, and an AMI with an
   encrypted snapshot cannot be public. In this account encryption by
   default stays off and the block on public AMIs is lifted in the three
   regions. On a tag the release workflow makes the AMIs there through the
   role `tie-release-ami` (OIDC; tags `v*` of `jpr5/llm.asm` only), with
   the repository variables `DIST_AMI_ROLE_ARN`, `DIST_AMI_BUCKET`
   (`tie-release-import-035136508051-usw2`, objects expire after 7 days)
   and `DIST_AMI_REGIONS` (`us-west-2`; it was `us-west-2 us-east-1
   eu-west-1` up to 0.6.0), attaches `IMG.aws.txt` to the release, and
   prunes AMIs older than the ten newest releases (`DIST_AMI_KEEP`) in
   us-west-2, us-east-1 and eu-west-1. The role's inline policy `ami` allows the import, the
   registration, the copy, `ec2:ModifyImageAttribute`,
   `ec2:EnableImageDeprecation`, `ec2:DescribeImages`,
   `ec2:DescribeSnapshots` and the read-only checks in those three
   regions, `servicequotas:GetServiceQuota` on
   `ec2/L-0E3CBAB9` only (added 2026-12-03 for the quota check), the bucket's
   `dist/` prefix (`s3:PutObject`, `s3:DeleteObject`, and `s3:GetObject`, with which `staged.py`
   looks at what was uploaded), and `iam:PassRole` on `vmimport`. The `boot` job launches
   through the statement `BootRunInstance` (`ec2:RunInstances` in
   us-west-2), which names the instance types it may start: c7g.large,
   c7i.large, m7g.large and m7i.large (the last two added 2026-12-11 for
   the 8 GiB rows of `raw-sizes.tsv`). A row on another type needs it
   added there first. The `prune` job uses
   this statement in `ami` (applied 2026-12-07):

   ```json
   {
     "Sid": "Prune",
     "Effect": "Allow",
     "Action": ["ec2:DeregisterImage", "ec2:DeleteSnapshot"],
     "Resource": ["arn:aws:ec2:*::image/*", "arn:aws:ec2:*::snapshot/*"],
     "Condition": {"StringEquals": {"aws:RequestedRegion": ["us-west-2", "us-east-1", "eu-west-1"]}}
   }
   ```

   The account's public
   AMI quota is 500 per region in us-west-2, us-east-1 and eu-west-1
   (raised from AWS's default of 5 at the request of 2026-12-03). Azure: the
   subscription "Darkridge Primary", gallery `tie_images` in `tie-images`
   (westus2), the identity `tie-release-images`
   ([Azure and Google Cloud in the release](#azure-and-google-cloud-in-the-release)).
   The community gallery's public values (2026-12-09): prefix
   `trustedinference`, support address `jpr5@trustedinference.ai`,
   publisher URL `https://trustedinference.ai`, legal URL the repository's
   `LICENSE`. Google Cloud: the project `tie-release-images`, policy
   overridden there only (2026-12-09).
6. **Versioning**: the first release is 0.5.0.

What we do now, as a practice and not as a decision:

- The images are mirrored to ECR Public, `public.ecr.aws/jpr5/tie` (the
  registry's default alias, `public.ecr.aws/l8v8o8l0/tie`, serves the same
  images). They are not on Docker Hub.
- A re-export of weights bumps the patch version.

Still open:

1. **The licence of upstream pull request #64's code** (question 6 above).

## Sources

1. GitHub, billing for GitHub Packages: https://docs.github.com/en/billing/concepts/product-billing/github-packages
2. Amazon ECR pricing: https://aws.amazon.com/ecr/pricing/ and ECR Public service quotas: https://docs.aws.amazon.com/AmazonECR/latest/public/public-service-quotas.html
3. AWS Lambda, container images: https://docs.aws.amazon.com/lambda/latest/dg/images-create.html
4. GitHub, about releases: https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases
5. Cloud Run, deploying container images: https://docs.cloud.google.com/run/docs/deploying
6. Amazon EC2, public AMIs and block public access: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/sharingamis-intro.html and https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/block-public-access-to-amis.html
7. Azure Compute Gallery and community galleries: https://learn.microsoft.com/azure/virtual-machines/azure-compute-gallery and https://learn.microsoft.com/azure/virtual-machines/share-gallery-community
8. Compute Engine, access to custom images: https://docs.cloud.google.com/compute/docs/images/managing-access-custom-images and https://docs.cloud.google.com/compute/docs/instances/create-vm-from-shared-image
9. Azure retail prices (Standard HDD managed disk snapshots, LRS, westus2: $0.05 per GB-month): https://prices.azure.com/api/retail/prices and https://azure.microsoft.com/pricing/details/managed-disks/; snapshots are billed on the used size: https://learn.microsoft.com/azure/virtual-machines/disks-understand-billing
10. Compute Engine disk and image pricing, custom image storage: https://cloud.google.com/compute/disks-image-pricing
