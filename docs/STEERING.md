# Steering

New to this?  [Steering your model](steering-your-model.md) is the short guide.

A steering file changes how a model answers without changing its weights.  It is small: for some of the model's layers it has a direction, a list of as many numbers as the model is wide.  While the model computes, TIE takes the part that points in that direction out of what flows through the layer:

    h <- h - alpha * (h . d) * d

The files are GGUF files in the [GLP format](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md), versions 1 to 4.  TIE's reader and arithmetic are its own, written from that description.  What TIE adds: anyone can check which steering file a server runs, and compute a steered answer again, byte for byte.

[Running it](#running-it) · [A choice for each request](#a-choice-for-each-request) · [In an image of your own](#in-an-image-of-your-own) · [What is proven](#what-is-proven) · [Models](#models) · [On a GPU](#on-a-gpu) · [The format, part by part](#the-format-part-by-part) · [A file of your own](#a-file-of-your-own) · [Limits](#limits)

## Running it

| setting | |
|---|---|
| `TIE_STEERING=1` (`-steering 1`) | steering is on.  Without it nothing is steered, and every answer has the bytes it always had |
| `TIE_STEER=FILE` (`-steer`) | the steering file |
| `TIE_STEER_ALPHA=A` (`-steer-alpha`) | the strength, -100 to 100, in place of the file's own.  1 takes the direction out, 0 changes nothing |

```bash
docker run -p 8080:8080 -v "$PWD/no-french.gguf:/steer.gguf:ro" -e TIE_STEERING=1 -e TIE_STEER=/steer.gguf IMAGE
```

The switch and the file go together.  With a file, a folder or one of the other settings below and without `TIE_STEERING=1` the server doesn't start, and its last line names the setting that is missing.  The same with `TIE_STEERING=1` and no file, and with anything else than `1` or `0`.  So nobody gets the model's own answers where somebody expects steered ones.

`TIE_STEERING=0` turns steering off on purpose, also in an image that has a steering file in it: the server starts, says so in its log, and the receipts of its answers have `"steering": "none"`.

The start log says `the model is STEERED`, with the file's SHA-256, the strength and the layers, and so does `/v1/models`:

```json
"steering": {"sha256": "...", "content_sha256": "...", "alpha": 1, "layers": "5,6,7,8,9,10,11,12,13,14,15"}
```

`sha256` is the whole file's, `content_sha256` the one of its directions and probes alone (`glp.content_sha256`), computed here.

The server reads the file once, at its start.  The bytes it hashes are the bytes that the engine gets, through a pipe, and a file that is changed later changes nothing.  A server that can't apply its steering doesn't start: a file that isn't whole or isn't understood, a model of another kind, width or number of layers, an engine that knows no steering.  It never runs unsteered instead.  `--steer` in `TIE_ENGINE_ARGS` is refused too, because nothing would say it.

With `TIE_STEER` every request is steered with this file, and no request can change that.  To let requests choose, load a folder of files instead.

`tie steer FILE` checks a file and says what is in it.  `tie steer FILE --plan OUT` writes what the engine reads, for `asm-llm --steer OUT`.

## A choice for each request

| setting | |
|---|---|
| `TIE_STEER_DIR=FOLDER` (`-steer-dir`) | every `NAME.gguf` in the folder is loaded under its name, and requests may choose one.  At most 16 files with 256 MiB of directions.  Not together with `TIE_STEER` |
| `TIE_STEER_DEFAULT=NAME` (`-steer-default`) | what a request gets that doesn't choose.  Without it: no steering |
| `TIE_STEER_MAX=A` (`-steer-max`) | the largest strength that a request may ask for.  Without it: each file's own |

```bash
docker run -p 8080:8080 -v "$PWD/steer:/steer:ro" -e TIE_STEERING=1 -e TIE_STEER_DIR=/steer IMAGE
```

A request to `/v1/chat/completions` or `/v1/decide` then says which file it wants, and how strongly:

```json
{"messages": [...], "steering": {"name": "no-french", "strength": 0.8}}
```

- `"steering": "no-french"` is the file at its own strength.  `"steering": "none"` is no steering, whatever the default is.
- The strength is between 0 and the limit.  For a file whose own strength is below 0 it is between that and 0.  `0` gives the bytes of `"none"`.
- Anything else is a 400 that says why: another name (the line has the names there are), a strength outside the limit, a server without a folder, a server with `TIE_STEER`.
- `/v1/embeddings` and `/v1/rerank` get the default.  They refuse the field.
- A request can't bring a file, a path or numbers of its own.

**Every client sees the names.**  `/v1/models` lists each file's name, hashes, strength and layers to whoever may ask the server something, so don't put a secret into a name:

```json
"steering": {"default": "none", "files": [{"name": "no-french", "sha256": "...", "content_sha256": "...", "alpha": 1, "layers": "5,6,7"}]}
```

`max_strength` stands between the two if `TIE_STEER_MAX` is set.

The directions themselves are never sent.  But whoever can ask the same question with a file and without it learns something about what the file does, and with many questions could estimate it.  A server isn't the place to keep a file secret.

A name is the file's name without `.gguf`: letters, digits, `.`, `_` and `-`, 64 at most, a letter or a digit first.  `none` can't be one.  All files are read once and checked at the start, and one bad file stops it.  Other things in the folder are named in the log and left alone.

In exact mode an answer has the bytes that it has on a server with that one file, also when requests with different files are computed together.  A prompt that the engine [keeps](../server/README.md#the-next-message-of-a-chat) for the next request is used again only with the same file at the same strength, so changing the steering in the middle of a chat means that the chat is read again.

## In an image of your own

What steers a model is a module.  Every image that we publish has it.  An image from [`tie build`](build-your-own.md) has it if you ask for it, and with `--steer` or `--steer-dir` the files are in there too, so that nobody has to mount anything:

```bash
tie build model.gguf --name my-model ... --steering          # the module alone: mount the files, as above
tie build model.gguf --name my-model ... --steer no-french.gguf
tie build model.gguf --name my-model ... --steer-dir steer/ --steer-default none
```

An image without the module has no code that reads or applies a steering file, in its engine, its server or on its disk.  Its server doesn't start with `TIE_STEERING=1` or a steering file, and says that it was built without steering.  From source it is `make STEERING=0`.  Every answer has the same bytes with the module switched off and without it.

The files are checked against the model while it builds.  The image's settings (`TIE_STEERING=1`, `TIE_STEER` and the others) and its [manifest](build-your-own.md#the-build-manifest) name them.  Whoever runs the image can still set these to something else, and then receipts, evidence and `/v1/models` say what runs.  The manifest's reference answer stays that of the model alone.  `tie verify --url` asks a server with a choice for an unsteered answer and compares that.  A server with `TIE_STEER` has none.  It fails until you name the file with `--steer` or `--steer-sha256`; then the answer is not compared, and it says so.

With `--raw` or `--gpu` the disks [without an operating system](BAREMETAL.md#steering) get the files too, in one file of their own beside the model.  `--eval` together with a steering file is refused, and so are the GPU containers and the disk for a GPU in confidential mode.

## What is proven

**In a receipt.**  With `"receipt": true` the answer's [receipt](RECEIPTS.md) has the same `steering` member.  `tie replay` computes the answer again, on any CPU:

```bash
tie replay answer.json request.json --engine build/asm-llm --model model.gguf --steer no-french.gguf
```

It says `NO MATCH: steering`, before it computes anything, if the receipt is from a steered model and no `--steer` is given, if the file is another one (one byte is enough), or if the receipt is from a model that nothing steered.  It uses the receipt's strength.

On a server with a folder the receipt also has `steering_list`, the digest of everything that was loaded, and the receipt of an answer that wasn't steered says so: `"steering": "none"`.  With files that `TIE_STEERING=0` turns off there is `"steering": "none"` alone.  Without a file there is neither, and receipts have the bytes they always had.  At strength 0 the receipt keeps the file and the 0, as the request asked.

**In attestation.**  Where the machine can [prove what it runs](ATTESTATION.md), the steering is measured with the engine, the server and the model: the SHA-256 of this text, each line with a line break at its end,

    TIE steering v1
    file "SHA-256 of the file"
    content "SHA-256 of its directions and probes"
    alpha "1"
    layers "5,6,7"

as the event `steer`, after `model`.  The evidence has the four values in `steering`.  With a folder the text is

    TIE steering list v1
    default "none"
    max ""
    name "no-french"
    file "SHA-256 of the file"
    content "SHA-256 of its directions and probes"
    alpha "1"
    layers "5,6,7"

with the last five lines for each file, sorted by the files' names, and the evidence has all of it in `steering_files`.  `tie verify` holds either to the measurement:

| you say | a server without steering | a steered server |
|---|---|---|
| nothing | passes | **fails**: `the model is STEERED, and nothing here says that it should be` |
| `--steer FILE [--steer-alpha A]` | fails | passes only with this file at this strength (the file's own without `--steer-alpha`) |
| `--steer-sha256 HASH` | fails | passes only with this file; a warning says that the strength isn't compared, unless `--steer-alpha` gives it |

With a folder, `tie verify --attest` wants every loaded file to be named: `--steer` and `--steer-sha256` can be given more than once, and one that isn't named fails with its name.

`tie verify --receipt` checks the steering in a signed receipt against the measured one.  Here only the file that this answer used has to be named.  The other loaded ones are listed in one line, and don't fail it.

**What isn't proven:** that the steering does what its maker says, who made it, that the model was right for it (`glp.base_model` is shown as the file's word), or that a steered answer is true.

## Models

The CPU engines, x86-64 and ARM64, steer these.  The kind is `general.architecture` in the model's GGUF file.

| kind | models | what the three places are |
|---|---|---|
| `qwen3`, `qwen3moe`, `llama`, `qwen2`, `phi3` | Qwen3 with and without experts, Llama, Mistral, SmolLM, Qwen2.5, Phi-4-mini | the attention's output, the FFN's or the experts' output, and the stream after both are added |
| `qwen35`, `qwen35moe`, `qwen3next` | Qwen3.5, Qwen3.6, Qwen3-Next | the same; in a layer without attention, the output of what stands in its place (DeltaNet) |
| `granite`, `granitehybrid` | Granite 3, 4.0-H, 4.1 and 4.2 | the same.  A block's output is taken before the model multiplies it by its `residual_scale`; the stream is the model's own, with that factor in it |
| `nemotron_h`, `nemotron_h_moe` | Nemotron-H | each block, a mixer or an FFN, is a layer of its own, as in the model's file.  A file that wants the FFN's output of a mixer, or the other way round, is refused by the engine |
| `gemma4`, `muse-glimmer` | Gemma 4, Muse Glimmer | what a block adds to the stream, so after its last norm (`post_attention_norm`, `post_ffw_norm`).  The stream is taken at the layer's end, after the per-layer embedding and the layer's output scale |
| `gpt-oss` | gpt-oss | the attention's output with its bias, the experts' sum, and the stream after both |
| `qwen4exp` | Qwen4 | the attention's or DeltaNet's output and the experts', before the model adds them to its four copies of the stream; and those copies after the layer, [as the file takes them](#several-copies-of-the-stream) |
| `deepseek41` | DeepSeek V4.1 | the attention's output and the experts' output before they are mixed into the four copies of the stream.  In place of the stream after a layer: [the fold](#the-fold) |

Refused, with a line that says so: **Inkling 2** runs some layers several times, and each layer reads a mix of what groups of layers before it left.  There is no single stream after a layer that a file could mean.

A model in the `.asmbin` format doesn't say which kind it is.  It is steered with a warning: only the width and the layers are compared then.

Every kind above is tested with small made-up models of its own: files at all three places, with everything that version 4 has, and with a vector to add.  The logits after every token of the prompt, and those of generated tokens, have to be the ones of a separate reference in Python, bit for bit, on x86-64 and on ARM64, with the prompt in chunks and token by token (`make test-steer-families`).

## On a GPU

In exact mode the logits and tokens are those of the CPU engine, bit for bit.  These models ran it on December 29 and 30, 2026, each with six choices of three made-up files (after the layer, at the FFN, at the attention) and with none, 28 requests mixed, and 9 others cancelled in the middle.  Qwen4 had ten choices of five files, which take its four copies in every way, 44 requests and 14 cancelled ones:

| | L4, A10G, L40S | RTX PRO 4500 |
|---|---|---|
| Qwen3-4B and 14B, gpt-oss-20b, Qwen3.5-4B and 9B, Qwen3.6-35B-A3B, Qwen4-35B-A3B, Gemma 4 26B-A4B, Nemotron 3 Nano 4B, Nemotron 3.5 Lightning 30B-A3B | exact and fast mode | exact and fast mode |
| Qwen3.8-27B | fast mode; exact mode on the L40S alone | no |
| Gemma 4 31B | the L40S alone, exact and fast mode | no |
| Phi-4-mini, Llama 3.1 and 3.2, Qwen2.5 | exact and fast mode | fast mode alone |
| Gemma 4 12B | exact and fast mode | exact mode alone |
| Granite 3 | exact and fast mode | no |

Where the table has a gap for another model than Gemma 4 31B, the model doesn't start there without steering either.

[The example](#a-file-of-your-own) has the same SHA-256 on all four GPUs as on the Graviton4 machine, and `tie replay` recomputes it on a CPU.  Everything else of [Models](#models) is right on an emulator of the GPU, but no GPU has run it with steering, so the server doesn't start with it there.

Requests with different files, strengths or none share a pass.  [Guessed tokens](USAGE.md#guess-ahead) are computed with the file of their request, so guessing changes no steered answer in exact mode either.  Nemotron and Qwen4 do one request at a time on NVIDIA GPUs, steered or not.  On December 30 four steered requests ran side by side in Qwen3.5-9B on the L4, A10G and L40S, in Qwen3.8-27B on the L40S and in Qwen3-14B on all of these three, with the CPU engine's bytes in exact mode.

Fast mode steers as well, and its answers may differ from the CPU's, as they do without a file.  With Qwen3-4B, 8 prompts on each GPU, one and four at a time, 30 of 64 texts were exact mode's with the example's file and 49 of 64 without.  Gemma 4 differs the most: with the made-up files 3 or 4 of 24 answers of the 12B and the 26B-A4B had exact mode's tokens, and of the 26B-A4B's four without a file none to two.  The CPU engine's fast mode leaves exact mode as early with the 12B.

What it costs, Qwen3-4B in fast mode, one request, 128 tokens written after 512:

| | L4 | A10G | L40S | RTX PRO 4500 |
|---|---|---|---|---|
| 36 layers, one direction each | 2.1% | 3.2% | 3.5% | 3.9% |
| 36 layers, 32 directions each | 6.3% | 10.9% | 11.9% | 13.0% |

The larger models, with three directions and their probes after every layer, writing:

| | L4 | A10G | L40S | RTX PRO 4500 |
|---|---|---|---|---|
| gpt-oss-20b | 1.6% | 2.8% | 3.2% | 4.1% |
| Qwen4-35B-A3B | 3.3% | 6.3% | 6.7% | 7.2% |
| Qwen3.6-35B-A3B | 1.7% | 3.4% | 3.6% | 4.2% |
| Gemma 4 26B-A4B | 1.7% | 2.8% | 3.5% | 4.6% |
| Gemma 4 31B | | | 1.5% | |
| Qwen3.8-27B | 1.2% | 1.9% | 2.2% | |
| Qwen3-14B | 1.4% | 2.6% | 2.7% | 3.4% |
| Qwen3.5-9B | 1.5% | 2.6% | 3.0% | 3.4% |
| Llama 3.1 8B | 1.9% | 3.4% | 3.6% | 4.0% |
| Nemotron 3.5 Lightning 30B-A3B | 2.7% | 5.4% | 5.7% | 7.1% |

Reading 512 tokens took at most 3.1% longer.

Four requests at a time, Qwen3-4B in fast mode, tokens a second in all:

| | L4 | A10G | L40S |
|---|---|---|---|
| without files | 282 | 452.8 | 642.5 |
| files loaded, nobody steered | 281 | 452.2 | 642 |
| one of four steered | 276.5 | 439.5 | 623 |
| all four, three files | 271 | 425 | 602 |

## The format, part by part

"Refused" is one plain line, and the server doesn't start.

| part | version | |
|---|---|---|
| `direction.N` | 1 | applied at layer N, counted from 0, without an offset.  F32, one dimension, all of one width |
| `direction.0` | 1 | applied for `residual_stream_post_layer`, refused for the other places |
| `glp.spec_version` | 1 | 1 to 4; absent is 1; others refused.  A part that is newer than the file's version is refused |
| `glp.mode` | 1 | `project` and `add`; others refused, and a file without it is invalid.  (The format's text still says that absent means `add`; its author says to refuse) |
| `glp.hook_point` | 1 | `residual_stream_post_layer`, `ffn_out_pre_residual` and `attn_out_pre_residual` applied.  `hc_fold_pre_engram` (version 3) is read and checked, and applied to DeepSeek V4.1, the one model here that mixes a layer into its copies of the residual stream at a fold: [the fold](#the-fold).  Other models refuse it, and that one refuses `residual_stream_post_layer`.  Others refused, and a `project` file without one |
| `glp.derived_at` | 1 | another place than `glp.hook_point`: a warning |
| `glp.alpha_default` | 1 | the strength, if you give none.  Absent is 1, for `project` with a warning.  It stays a number of its own and never goes into the directions |
| `glp.content_sha256` | 1 | checked if it is there |
| `glp.layer_ids_zero_based`, `controlvector.layer_count` | 1 | have to agree with the directions |
| `controlvector.model_hint` | 1 | has to be the model's kind (`general.architecture` of its GGUF file), in Hugging Face's or llama.cpp's spelling; absent is a warning |
| the width, the layers | 1 | have to fit the model.  Another base model than the file names (`glp.base_model`) is a warning |
| `general.alignment` | 1 | multiples of 8, as in GGUF |
| `glp.rank`, `direction.N.j`, `glp.orthonormal` | 2 | up to 32 directions a layer, the same number for each.  `glp.orthonormal` has to be true, and the directions have to be: within 0.001 |
| `glp.dir_scales`, `glp.layer_scales` | 2 | applied |
| `glp.clamp` | 4 | `none` and `relu`; others refused |
| `glp.stream_convention` | 4 | `single`, `mean`, `per_stream`, `concat`: all the same in a model with one stream.  Qwen4: [below](#several-copies-of-the-stream).  DeepSeek V4.1 at [the fold](#the-fold): `mean`.  Others refused |
| `glp.orientation_margin` | 4 | every one has to be more than 0; absent with `relu` is a warning |
| `probe.N`, `probe.N.j`, `glp.probe_sha256` | 4 | applied: one for each direction or none, W V^T = I within 0.001.  Longer than 4 is a warning |
| `glp.layer_biases` | 4 | applied, with or without probes |
| `glp.clamp_tau`, `glp.layer_taus` | 4 | with `relu`: only what is above the threshold is taken out.  One number for the file, or `L:t` for layers, where a layer that isn't named has 0.  They work with probes (oblique projection) and without.  Refused: both keys in one file, because the format doesn't say which one a layer has; a number under 0; one for a single direction (`L.j:t`) |
| `glp.base_model`, `glp.method`, `glp.contrast`, `glp.created` and the like, `general.*` | 1 | change nothing; `tie steer` shows the base model |
| any other key or tensor | | refused |

A direction that is taken out has to have length 1, within 0.001 for its square, in version 1 too.  Every number has to be finite.  The strength times the file's scales has to stay between -100 and 100.  A direction whose strength comes out as 0 isn't applied at all.

A Kev head together with steering is refused.  A draft model (`TIE_DRAFT_MODEL_PATH`) works: it isn't steered and only guesses, and the steered model checks every guess, so the answers are the same ones.  It guesses right less often then, so it helps less.

### Several copies of the stream

Every layer of Qwen4 adds to four copies of the residual stream.  A file for the stream after a layer says how it takes them (`glp.stream_convention`):

| | |
|---|---|
| `mean` | what is read from the mean of the four is taken out of each |
| `per_stream` | each copy by itself |
| `single` | the first copy alone; the others stay |
| `concat` | refused: such a direction is four times as wide as the model |
| nothing | a file before version 4 means `mean`, as the format says.  A file of version 4 is refused |

A file for the attention's or the FFN's output needs none of this, and the key changes nothing there.

### The fold

`hc_fold_pre_engram` is for models that carry several copies of the residual stream and mix a layer's output into them later, at a fold, like DeepSeek V4.1.  The CPU engines do what the format asks for:

1. Right after the fold, before Engram's memory goes in: `m` = the mean of the copies at the token, then every copy loses the same `alpha * (m . d) * d`.  With several directions or probes it is the sum of the terms above, read from `m`.
2. `direction.N` belongs to the fold that takes in layer N's FFN output.  That fold runs at the start of layer N+1, and after the last layer for the last one.  There is no `direction.0`.
3. The attention's output (`o_proj`) of the same layers loses the same directions at the same strength before it goes in.

A clamp, biases and `add` are refused at this place: the format doesn't say what they are for the attention's output.  So is a `glp.stream_convention` other than `mean`.

### Not in the file

- **Gating** (steer only some requests, by what the prompt looks like) is something the format leaves to readers.  TIE has none: the owner or the request decides, never the prompt.
- **Versions 5 and 6** (`glp.apply_scope`, `glp.preserve_norm`, a knee, gates, modulators) are proposals.  Files that use them are refused.

The arithmetic is 32-bit floats, with one order of its sums on every CPU: [EXACT.md](EXACT.md#steering).

## A file of your own

`scripts/steer_french.py` makes a harmless one from a Qwen3 model: the mean of what flows through a layer over 16 French sentences, less the mean over the same sentences in English.  With it, the model answers in English when it is asked for French.  `scripts/steer_demo.sh` shows all of the above with it, from start to end.

`tests/steer/example` has such a file for the 1.7B model, and with it an answer, its signed receipt and the evidence from an AWS Graviton4 machine (c8g.xlarge) with a NitroTPM.

## Compared with weightless

[weightless](https://github.com/msuiche/weightless) is where the format comes from, with an exporter and code that steers.  Its versions here are those of commit e7e8b7e.  Its exporter writes versions 1 to 3 with `project`, and its code steers with those; for version 4 and `add` it has nothing to compare with.

- **The arithmetic, number by number.**  Ten files that its exporter wrote, with random directions, in every one of its versions and places.  Its code and our kernel get the same vectors: the results differ by at most 2e-7 of the largest value, which is the rounding of 32-bit floats.  `make test-steer-kernel` repeats that without weightless.
- **The whole engine.**  The same files in a small made-up model, weightless' code in our reference in place of ours: the logits of the x86-64 engine differ by about 1e-7 of their spread, in one case by 1e-3, where one of the engine's 8-bit values was rounded the other way.
- **Version 4 and `add`.**  69 files with every combination of clamp, thresholds, probes, biases, scales, rank and place, and with vectors to add, are read a second time by a reader of its own (`tests/steer/second.py`), written from the format's description, and computed in 64-bit floats.
- **Its file reader's 27 tests.**  Both readers get each file.  They say the same of 23.  The other four are things that the format allows and that reader doesn't do: `add`, another place (twice), version 4.
- **A real model.**  Its exporter took nine directions from Qwen3-0.6B, for three harmless contrasts at three places.  Then the model answered six prompts in transformers, steered by weightless, and in TIE.  The two don't have the same weights: 32-bit floats there, the 8 bits of the Q8_0 file here.  Without steering their logits are 0.062 to 0.073 apart for that alone (the length of the difference over the length of the logits).

| contrast, place | steering moves the logits by | apart with steering | cosine of the two moves, at least | same first choice |
|---|---|---|---|---|
| French or English, after the layer | 1.06 to 1.14 | 0.095 to 0.109 | 0.9944 | 83% |
| French or English, FFN | 0.20 to 0.26 | 0.062 to 0.072 | 0.9683 | 94% |
| French or English, attention | 0.12 to 0.35 | 0.066 to 0.073 | 0.9487 | 95% |
| formal or casual, after the layer | 0.79 to 0.90 | 0.079 to 0.100 | 0.9936 | 92% |
| formal or casual, FFN | 0.28 to 0.35 | 0.061 to 0.068 | 0.9880 | 94% |
| formal or casual, attention | 0.08 to 0.13 | 0.063 to 0.073 | 0.8976 | 90% |
| list or prose, after the layer | 0.96 to 1.02 | 0.076 to 0.083 | 0.9955 | 91% |
| list or prose, FFN | 0.56 to 0.61 | 0.086 to 0.101 | 0.9891 | 93% |
| list or prose, attention | 0.09 to 0.19 | 0.062 to 0.072 | 0.9180 | 95% |

The test's limits are: apart by less than twice what they are without steering, and a cosine over 0.97 for each prompt that steering moves by at least four times that.  The first version of the test wanted 0.97 for every prompt, and four of the nine failed it: French at the FFN, and all three at the attention.  There steering does little, 0.08 to 0.26, and the weights' own difference of 0.06 to 0.07 is a large part of what is compared, so the cosine says little about steering.  The limit was changed after that and the test run again, with the numbers above.  This comparison can't show a small error in the arithmetic; the first three can.

## Limits

- Real models that it was tried with: Qwen3 0.6B and 1.7B (Q8_0), Qwen3-4B, Qwen3.6-35B-A3B and Qwen4-35B-A3B (Q4_K_M), and the ones [above](#on-a-gpu), on CPUs and GPUs.  The other [kinds](#models) were tried with small made-up models only.
- The CPU containers and the CPU images without an operating system steer every kind above.  The GPU containers steer `qwen3`, `gpt-oss`, `qwen35`, `qwen35moe`, `qwen4exp`, `gemma4` (the 12B, the 26B-A4B and the 31B), `granite`, `llama`, `nemotron_h`, `nemotron_h_moe`, `qwen2` and `phi3`, and only on the GPUs of the table.  On any other GPU, and with any other kind, the server doesn't start.  The GPU images without an operating system have the same engine and the same list; [each has run on a GPU](BAREMETAL.md#steering), with Qwen3-1.7B.  The Mac's GPU engine steers every kind that it runs ([METAL.md](METAL.md#steering)).
- One file for a request, and no gate that decides by the prompt.
