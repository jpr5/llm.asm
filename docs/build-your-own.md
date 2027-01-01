# Build your own model

`tie build` turns a GGUF file of your own (a fine-tune of a model TIE supports) into a container image like the ones we ship, and with `--raw` into a disk image without an operating system.  It runs where you run it, so your weights never leave your hands.

```bash
tie build my-model-Q4_K_M.gguf --name my-model --base Qwen/Qwen3-14B@40c0698 \
    --license LICENSE-weights.txt
```

It does four things, in order:

1. **Checks** the file against the engine's load-time rules and stops with one line per problem ([What is checked](#what-is-checked)).
2. **Runs it once in exact mode** with the engine that goes into the image, and records the answer.
3. **Writes a build manifest**: the model file's sha256, where it came from, its licence, the build recipe and that reference answer.
4. **Writes the images**, with the manifest inside every one of them.

## What it's made of

[The program `tie`](START.md) is one file for Mac, Linux and Windows.  It puts your model beside the engine and the server that its release published.  Their digests are built into it, and nothing is compiled.

**It is attached to each release from v0.8.7 on.**  Built from source with `make tie`, it knows no published engine, so its `build` refuses and says so, unless you give it [programs of your own](#an-engine-that-you-changed).  `check`, `raw-memory`, `chip` and `verify` work.

**The disks without an operating system need boot files** (`--raw`, and `--gpu` but for `nvidia-linux`).  A release that publishes them does so in an image of its own, `parts-vVERSION`.  If yours has none, `build` says so.

## Before you start

- The program.
- For the reference answer: on Linux nothing more, though it uses Docker or Podman when they are there.  On a Mac or on Windows Docker or Podman.  Without them `--skip-reference` builds without that answer, and `verify` then has nothing to compare an answer with.
- For `--ami`: the AWS CLI, signed in to your account, and an S3 bucket (`TIE_BUCKET`), as in [DISTRIBUTION.md](DISTRIBUTION.md#your-own-ami).

## From a fine-tune to a GGUF file

The usual path, with Hugging Face tools and llama.cpp:

```bash
# merge the LoRA adapter into the base and save safetensors (PEFT); a grown
# vocabulary is carried by the adapter, so the base grows to match first
python3 - <<'EOF'
from peft import PeftConfig, PeftModel
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained(PeftConfig.from_pretrained("adapter-dir").base_model_name_or_path)
with safe_open("adapter-dir/adapter_model.safetensors", "pt") as f:
    rows = [f.get_slice(k).get_shape()[0] for k in f.keys() if k.endswith("embed_tokens.weight")]
if rows:
    base.resize_token_embeddings(rows[0])
PeftModel.from_pretrained(base, "adapter-dir").merge_and_unload().save_pretrained("merged")
AutoTokenizer.from_pretrained("adapter-dir").save_pretrained("merged")
EOF
# convert and quantize (llama.cpp; our benchmarks pin tag b12855)
python3 llama.cpp/convert_hf_to_gguf.py merged --outtype bf16 --outfile my-model-BF16.gguf
llama.cpp/build/bin/llama-quantize my-model-BF16.gguf my-model-Q4_K_M.gguf Q4_K_M
```

Q4_K_M or Q8_0 are the types to pick. Others load, see [Weight types](#weight-types).

## Building

```bash
tie build FILE.gguf --name NAME --base REPO[@COMMIT] --license FILE [options]
```

| Option | |
|---|---|
| `FILE.gguf` or a URL | the model; a URL needs `--sha256`.  `tie` works from a copy of its own in the output folder, so that nobody can change the file between the checks and the image: leave room for the model once more, and for its PLE table while it builds |
| `--name` | lower case; names the image tags and files |
| `--base REPO@COMMIT` | the Hugging Face repository (and commit) of the base model, recorded |
| `--license FILE` | the licence of the weights; goes into every image as `/licenses/WEIGHTS-LICENSE.TXT` |
| `--notice FILE` | your own notice, as `MODEL-NOTICE.TXT` |
| `--sha256 HEX` | the file must have this sha256 |
| `--platforms` | default `linux/arm64,linux/amd64` |
| `--eval` | also the `eval` image (engine and model, no server) |
| `--raw arm64,amd64` | raw bare-metal images; a model of 4 GiB or more goes on the disk in parts ([BAREMETAL.md](BAREMETAL.md#models-of-4-gib-and-more)).  Beside each is `IMAGE.img.expect.json`, what the image has to prove where it can (`tie verify --expect`) |
| `--raw amd64-attest` | the disk for confidential VMs, AMD SEV-SNP and Intel TDX ([ATTESTATION.md](ATTESTATION.md)) |
| `--form raw` | the disks alone, without the container images |
| `--ami` | also a private AMI of each disk in your account, by the AWS CLI (`AWS_PROFILE`, `AWS_REGION`, `TIE_BUCKET`).  The disk passes through the bucket under a name of its own, is compared with the file before and after the import, and is deleted there afterwards.  The AMI's id is kept beside the disk (`IMAGE.img.ami`), and the same command again takes that AMI and no other of its name; so your login has to be allowed to write, read and delete there.  For `arm64`, `amd64` and the disks of `--gpu` |
| `--push REGISTRY/OWNER/NAME` | push to your registry, with the login of `docker login` or `podman login`, which goes to that registry alone (one that takes logins at another host: name it in `TIE_REGISTRY_LOGIN_AT`); without it the images are written as OCI archives under `build/tie/NAME/` |
| `--out DIR` | another folder than `build/tie/NAME/` |
| `--skip-reference` | no reference answer |
| `--engine FILE`, `--server FILE` | programs that you compiled, in place of the release's ([below](#an-engine-that-you-changed)) |
| `--attest` | with `--form raw`: the disk for confidential VMs, as `--raw amd64-attest`.  A server image needs no option: each one proves what it runs where the machine can ([ATTESTATION.md](ATTESTATION.md)) |
| `--gpu nvidia-linux --form container` | also the container for NVIDIA GPUs, on NVIDIA's own driver ([which cards and files](../gpu/README.md#the-gpu-container)); with `--platforms ""` that one alone. `--ple FILE`: a Qwen4 model's second file. In a checkout with Docker also `amd-v710`, for AMD's Radeon PRO V710 ([docs](GPU-AMD.md)), and `nvidia-ga10x` and `nvidia-ad10x`, which run without NVIDIA's driver: no release publishes their programs, so they are compiled |
| `--gpu FAMILY` | also the disk without an operating system for an NVIDIA GPU: `nvidia-ga10x` (A10G), `nvidia-ad10x` (L4, L40S), `nvidia-gb20x` (Blackwell), or several with commas.  With `--form gpu` the disks alone.  They carry NVIDIA's firmware for the GPU, unmodified, with NVIDIA's licence beside it: whoever you give a disk to has to get both |
| `--steering` | the module that [steers a model](STEERING.md) goes into the image, for steering files that you give the container with `TIE_STEERING=1`.  Without this option the image has no code for it, and says so to whoever sets it.  The images that we publish have it |
| `--steer FILE`, `--steer-alpha A` | with that module: a steering file goes into the server's image and steers every answer, at this strength or its own |
| `--steer-dir FOLDER`, `--steer-default NAME`, `--steer-max A` | the same for several files, `NAME.gguf` each, from which [requests choose](STEERING.md#a-choice-for-each-request) |
| `--splitting` | the module that runs [one model on several machines](MODELS.md#one-model-on-several-machines) goes into the server's images, for `TIE_SPLIT`.  Without this option they have no code for it, and say so to whoever sets it; the images that we publish are without it.  For containers on CPUs alone: not with `--raw`, `--gpu`, `--ami` or `--eval` |
| `--template-as FORM` | the form of prompt that the model was made for, whatever its file's template writes ([Chat templates](#chat-templates)) |
| `--llama-cpp COMMIT` | recorded in the manifest |
| `--emulated-check` | see [What is checked](#what-is-checked) |

**Programs that you compile yourself can go without more.**  `make VARIABLE=0`, of a server, an image (`make baremetal-x86 RECEIPTS=0`) or both, or the Dockerfile with `--build-arg MODULES="VARIABLE=0 .."`,
leaves a module out: there is no code for it, and the program says so to whoever wants it.  Every program that we release has them.

| Variable | Without it |
|---|---|
| `ATTESTATION=0` | the server can't prove what runs on its machine ([ATTESTATION.md](ATTESTATION.md)), and links nothing but Go's standard library.  `TIE_ATTEST=1` stops it at its start.  An image without an operating system answers `/v1/attestation` with 404; the one for a confidential VM can't be built so |
| `RECEIPTS=0` | no answer has a [receipt](RECEIPTS.md): a request that asks for one is refused, by a server and by an image without an operating system |
| `HTTPS=0` | the server serves plain HTTP alone ([USAGE.md](USAGE.md)): with `TIE_TLS_CERT` it doesn't start.  (An image without an operating system has HTTPS only if you [ask for it](#https-in-a-disk-without-an-operating-system)) |
| `METRICS=0` | the server counts nothing ([USAGE.md](USAGE.md)), and `/metrics` answers 404 |

Without `--push`, load and run the server image:

```bash
docker load -i build/tie/NAME/NAME-server.oci.tar     # needs Docker's containerd image store
docker run --rm -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 <the tag it printed>
```

The same input gives the same image, bit for bit: the times in it are the release's, and nothing is drawn at random.

`tie build` holds the engine and the server that it downloads against the digests built into it, and the registry can't hand out others.  They are kept in `~/.cache/tie` (`TIE_CACHE`).

The Python script that `tie build` replaced, with `--raw arm64,amd64` and the stock Llama-3.2-1B-Instruct Q8_0 file as `my-model` ran on an x86-64 and on an ARM64 Ubuntu 24.04 host (both raw images on each, the other architecture's in the container). The amd64 image of the first booted on m7i.large, the arm64 image of the second on m7g.large, with the token in the user data, and answered 11 requests as the server image of the same build did in the raw image's mode (amd64 exact, arm64 `--fast`).

Signing is the release scripts' too: `COSIGN_KEY=... sh scripts/dist/sign.sh NAME server` with your own key, or keyless from your CI.

### HTTPS in a disk without an operating system

The disks (`--raw arm64`, `--raw amd64`, `--raw amd64-attest`, `--gpu`) answer with HTTPS on port 8443, and with nothing else.  The machine makes its key at each start, and no authority signs it.  So a client has to learn which key is right:

- **Where the machine can prove what it runs,** which is on AWS and on confidential VMs, `tie verify` compares the key with the proof.  Then it writes the certificate to `proof/server.crt`, [for other programs](START.md#using-the-server):

  ```bash
  tie verify --attest https://HOST:8443 --insecure-tls --token "" --attest-platform nitrotpm \
      --expect IMAGE.img.expect.json --machine-id i-… --save proof
  ```

  `nitrotpm` is AWS; [the others](ATTESTATION.md#the-bare-metal-image).  With `TIE_ATTEST_OPEN=1` in the user data this works before you send the token.
- **Elsewhere,** the machine's console has the line `tls: the key's SHA-256: HEX`.  Only your cloud account can read it.  curl takes that number in base64:

  ```bash
  PIN=$(printf %s HEX | xxd -r -p | base64)
  curl -k --pinnedpubkey "sha256//$PIN" https://HOST:8443/v1/models -H "Authorization: Bearer $TOKEN"
  ```

  `-k` because no authority signed the certificate.  The pinned key takes its place.

[What this HTTPS holds and what it doesn't](SECURITY.md#https-in-the-image).  With a checkout on Linux, `TIE_NOOS_HTTPS=0 tie build --row ROW --form raw` builds a disk that speaks plain HTTP on 8080, and its name ends in `-http`.

### Another context length for a GPU disk

A `--gpu` disk takes as long a context as fits into the card's free memory, up to a limit for each model ([how](GPU-OPS.md#the-context-by-itself)).  To ask for another one, put `ctx_len=N` into the disk's `LLM.CFG`, in a checkout and with `mtools`:

```bash
sh scripts/dist/set-config.sh IMAGE.img ctx_len=32768
```

`N` is digits alone: with `ctx_len=32k` the image doesn't start.  If that many tokens don't fit, the engine takes as many as do.  The console, `GET /v1/models` and a receipt say how many there are.

`LLM.CFG` is part of what the image proves, so the disk's `.sha256` and `.expect.json` are no longer right for it.  Make new ones, the second from the files on the disk:

```bash
sha256sum IMAGE.img > IMAGE.img.sha256
for f in EFI/BOOT/BOOTX64.EFI LLM.CFG LICENSES/BUILD.JSON; do mcopy -i IMAGE.img@@1M ::/$f .; done
tie expect --efi BOOTX64.EFI --config LLM.CFG --manifest BUILD.JSON > IMAGE.img.expect.json
```

The new `.expect.json` has the number that was asked for.  How long the context really is stands in the receipt (`settings.context`).

## An engine that you changed

Compile it in a checkout and give the file to `tie build`:

```bash
make -C llm.asm
tie build FILE.gguf --name NAME --base REPO --license FILE --engine llm.asm/build/asm-llm
```

`tie` sees in the file which machine it's for, and builds for that machine alone unless you say otherwise with `--platforms`.  What you don't give is the release's.  Give the option once for each file.

| What you changed | What to give |
|---|---|
| the engine for x86-64 or ARM64 | `--engine asm-llm` |
| the engine of the container for NVIDIA GPUs | `--engine tie-gpu`, under that name |
| the engine in a disk without an operating system | `--engine BOOTX64.EFI` or `BOOTAA64.EFI`, with the one `--raw` or `--gpu` disk it's for |
| the server | `--server FILE` |

**Such an image doesn't pass for the release's.**  Its version gets a mark, `0.9.1+own` for example, in `BUILD.JSON`, in a disk's `LLM.CFG` and so in every receipt, and `-own` in its tag and file name.  `BUILD.JSON` has the sha256 of each of your programs in it, under `own` in `engine`, beside the commit of the release.  `tie verify` names them, with their sha256, and says that they aren't the release's.  An image of the same build that has none of your programs in it stays as the release's.  A `tie` that you built from source knows no release.  In a checkout it takes the version and commit from there, needs `--server` too for a container, and takes NVIDIA's firmware from where `sh scripts/gpu/firmware.sh fetch` puts it.

### Programs without a part

**Programs that you compile yourself can go without more.**  `make VARIABLE=0`, or the Dockerfile with `--build-arg MODULES="VARIABLE=0 .."`,
leaves a module out: there is no code for it, and the program says so to whoever wants it.  Every program that we release has them.

| Variable | Without it |
|---|---|
| `STRUCTURED=0` | no answers in JSON and no grammars ([STRUCTURED.md](STRUCTURED.md)).  A request with a `response_format` other than text, or with tools, is refused |
| `KEPT=0` | each prompt is read whole: nothing of it stays for the [next message of a chat](../server/README.md#the-next-message-of-a-chat), in containers and in [images without an operating system](BAREMETAL.md#kept-prompts).  `TIE_PROMPT_CACHE` and `prompt_cache=` can only be `off` |
| `DECIDE=0` | no [`/v1/decide`](BAREMETAL.md#decisions) and no `/v1/systemone`, in the server and in the disks |
| `EMBEDDINGS=0` | no [`/v1/embeddings` and no `/v1/rerank`](BAREMETAL.md#embeddings-and-reranking), the same |
| `DOWNLOADS=0` | a server that [fetches no model](DISTRIBUTION.md#fetch-rows): what every image that carries its model has |
| `SCORING=0` | an [engine](USAGE.md) for CPUs that writes text alone, and so none of those four routes |
| `CLOUD_START=0` | a `tie` without [`tie start`, `list` and `stop`](START.md) |

## What is checked

The checks are the engine's own rules ([MODELS.md](MODELS.md#limits-checked-at-load)), written out so a problem is named before any build. The engine then loads the file for the reference answer and checks again; it is the authority. `--emulated-check` also loads it with the other platform's engine under emulation (one token); Docker Desktop's x86 emulation on Apple silicon cannot run the x86 engine, so leave it off there.

| Check | Refused when |
|---|---|
| Container | not GGUF version 3 |
| Architecture | `general.architecture` is not one of `qwen3`, `qwen35`, `qwen35moe`, `llama`, `qwen2`, `granite`, `phi3`, `gemma4`, `muse-glimmer` |
| Shapes | dims not multiples of 32, head dim not a multiple of 32, query heads not a multiple of KV heads, more than 255 layers, a matrix row over 32,768 values |
| Weight types | a type the engine has no conversion for (TQ1_0, TQ2_0, ...), or rows that aren't whole blocks of their type (256 weights for a K type) |
| Tokenizer | a Qwen file whose tokenizer is not byte-level BPE (`gpt2`); 2^20 tokens or more; an embedding with fewer rows than the vocabulary; a Qwen3 file without the nine chat-template tokens at the ids the engine has built in |
| Chat template | see below |

`tie check FILE.gguf` runs the checks alone (with `--ple TABLE.gguf` also on a Qwen4 model's second file); with `--raw` it also says which chat template the bare-metal image renders for the file (one it has no program for is refused), about how much memory the machine needs on each architecture and, for a file of 4 GiB or more, how many parts it takes on the bare-metal disk.

## Chat templates

A chat template is a small program in the model's file that writes the prompt.  TIE doesn't write a prompt with it.  It has the prompts of the models that it runs built in, a form for each family, and each form has a name and a number ([the list](USAGE.md#chat-templates)).

Fine-tuning tools often save a template of their own: reformatted, a comment added, the branch for functions rewritten.  So `tie check` and `tie build` run the file's template on ten conversations, with and without thinking, and compare what it writes with each form: turns, a system message and none, white space and other characters at the edges, functions, calls and results.

1. **The same prompts as a form, and the engine knows the template's text:** the file stays as it is.
2. **The same prompts, in a text that the engine doesn't know:** the file gets a line before its template, `{#- TIE's form: 32 #}`, and the engine goes by that.  For any other program it's a comment.  The tensor data stays as it is, and the manifest records the original's sha256 and `"action": "form given, the same prompts"`.
3. **Other prompts, of a family that the engine knows by its control tokens:** many fine-tunes only write another system message.  The file is taken, with a note that shows the first difference.
4. **Other prompts, and nothing that the engine knows:** refused, with the first difference to the closest form.  If your model was trained on one of the forms anyway, name it: `--template-as "Llama 3.1"`, or its number.  The manifest then says `"form given, approved"` and the difference.  Otherwise TIE needs to learn the form.

Where only functions, or only thinking, are written otherwise than TIE does it, `tie check` says so and takes the file.

The template runs in a small interpreter of TIE's own (`server/internal/jinja`).  It has no way to a file, a process or the network, and a limit on steps, text and time.  What it can't read it calls unknown, and doesn't guess.  The disks without an operating system have no interpreter: they go by the line and by the text.  The server in the containers has the same one, and looks at the template once at its start ([docs](USAGE.md#chat-templates)).

## Added tokens and grown vocabularies

The vocabulary is read from the file, so tokens a fine-tune adds load like any other. `tie check` lists the control and user-defined tokens that are not Qwen's own. Two things to know:

- The model can write an added token, and the engine prints its text, control tokens included (the proof fine-tune below answers `<|tie_ok|> Try to go to bed at the same time every night.`). Only the end-of-turn tokens stop the answer.
- Text in a prompt is not split into special tokens: `<|my_token|>` typed into a message is read as ordinary text, not as the token's id ([MODELS.md](MODELS.md#tokenizer)).

A resized embedding (more rows than the base model) loads if the GGUF's vocabulary has the same number of entries; llama.cpp's converter pads the vocabulary to the embedding's size, so this holds for its files.

## Weight types

| Type | |
|---|---|
| Q8_0, Q4_K (and the Q4_K tensors of Q4_K_M) | run as they are |
| Q6_K, Q5_K, Q5_0, Q5_1, Q4_1, Q3_K, Q2_K, Q2_0, Q1_0, the IQ types, MXFP4, NVFP4, F16, BF16, F32 | load, but become Q8_0 at load: Q8_0's memory and speed |
| Q4_0 | loads with the file's exact weights, as Q8_0 rows: Q8_0's memory and speed. If you quantize yourself, take Q4_K_M (about the same size, closer to the original); for Qwen3 checkpoints `scripts/export_weights.py --quant q4_0` writes the engine's own Q4_0 file, which runs as it is |
| anything else | refused |

## The build manifest

`BUILD.JSON`, one per artifact, in:

- the container images at `/licenses/BUILD.JSON`, served by the server at `GET /v1/build` (behind the token, if one is set), and its sha256 in the label `<namespace>.build.manifest.sha256`;
- the raw images at `\LICENSES\BUILD.JSON` on the boot partition, its sha256 in the image's `.img.json`;
- `build/tie/NAME/BUILD-*.json` beside the build.

| Field | |
|---|---|
| `model` | file, bytes, sha256, format, quant, architecture, base model and revision |
| `input` | the file you gave and its sha256 (they differ from `model` only where the template was replaced) |
| `check` | what the checks read: shapes, tensor types, vocabulary, added tokens, `template` (sha256 before and after, `action`) |
| `engine` | TIE version, commit, source |
| `reference` | the exact-mode answers: `raw` (prompt, generated token ids, logits md5, stdout sha256) and `chat` (one user message, the text), the platform it was recorded on and the engine binary's sha256 |
| `steering` | only with `--steer` or `--steer-dir`: the files, as `/v1/models` has them |
| `splitting` | only with `--splitting`: `true` |
| `build` | the command, platforms, raw images, llama.cpp commit |
| `attest` | server manifest only: whether the image's server has the code for attestation (also the label `…build.attest`).  It does, unless it's one that you compiled without |

Exact mode gives the same bytes on every chip and thread count ([VERIFICATION.md](VERIFICATION.md#what-exact-means)), so the reference answer is a fingerprint of the weights and the engine together: any deployment of the image, ARM or x86, must reproduce it. This is the groundwork for attested deployments ([ATTESTATION.md](ATTESTATION.md)).

## Verifying

```bash
# a running server: its manifest, and its chat answer against the reference
docker run -d -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 -e TIE_EXACT=1 IMAGE
tie verify --url http://localhost:8080
# an image: the model file and engine inside it, the label, and the reference re-run with its own engine
tie verify --image IMAGE --platform linux/arm64 --rerun
# a model file against a manifest
tie verify --model my-model-Q4_K_M.gguf --manifest BUILD.JSON
```

Exit status 0: everything you asked for was checked and passed.  1: a check failed.  2: it could not run, or an option does not apply.  3: `--rerun` had nothing to run, because the image has no model in it or the manifest no reference (`--skip-reference`), and the rest passed.  An engine that isn't the manifest's isn't run.

`TIE_EXACT=1`: the server otherwise picks faster modes on some CPUs (ARM, AMX and AVX-512 x86), which are not exact.

### Fidelity against the Hugging Face model

The reference answer says the image runs your file. Whether your file is still your model is the other question:

```bash
scripts/tie_fidelity.py --hf merged/ --gguf my-model-Q4_K_M.gguf --json fidelity.json
```

The engine runs in a container that sees the model file, the engine and an empty folder that is deleted at the end. It feeds the same token ids to the merged Hugging Face model (float32, CPU) and to the engine (exact mode) and compares next-token distributions on the texts in `scripts/eval_texts/` and a chat turn: how often the most likely token agrees (top-1), the mean KL divergence, and the perplexity under each. It also checks that the engine's tokenizer gives Hugging Face's ids. Bounds per type:

| Type | top-1 at least | mean KL at most |
|---|---:|---:|
| Q8_0, F16, BF16 | 0.93 | 0.03 |
| Q6_K | 0.91 | 0.06 |
| Q5_K_M | 0.90 | 0.08 |
| Q4_K_M | 0.80 | 0.30 |

They start from Qwen3-1.7B's measured figures ([MODELS.md](MODELS.md#quality): Q8_0 96.7% and 0.0099, Q4_K 85.8% and 0.233) with room for other models and texts. Larger models lose less to quantization. Needs `torch` and `transformers`.

## How our releases use it

The release workflow builds every published image with `tie build --row ROW --form server|eval|raw|gpu|container` (a row of [models.tsv](../scripts/dist/models.tsv)): the same checks, reference answer and manifest.  With `--row`, in a checkout, the programs are compiled there with Docker. A dry run (`workflow_dispatch` with `dry_run`) builds and tests all of it without pushing, signing or publishing; with `compare_ref` it also builds each artifact the way that ref did and lists what differs, file by file ([DISTRIBUTION.md](DISTRIBUTION.md#scripts)).

## Tested and not tested

Tested: see [VERIFICATION.md](VERIFICATION.md#build-your-own-model-scriptstie).

Not tested: the attestation of a model of your own (that of one of our rows ran and verified on confidential VMs on Azure, AWS and Google Cloud, and on AWS Graviton, [ATTESTATION.md](ATTESTATION.md#tested)); `--ami` end to end; `--push` to a registry other than a local one; signing a user build with a user key; a GPU container or GPU disk on a GPU (their files are the ones that the release's scripts make); `tie build` on Windows; with Podman; a fine-tune of Qwen3.5, Llama, Granite or Phi; `--raw` on a Mac; the bare-metal image serving `GET /v1/build` (it does not: the manifest is on its boot partition only).
