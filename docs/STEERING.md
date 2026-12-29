# Steering

A steering file changes how a model answers without changing its weights.  It is small: for some of the model's layers it has a direction, a list of as many numbers as the model is wide.  While the model computes, TIE takes the part that points in that direction out of what flows through the layer:

    h <- h - alpha * (h . d) * d

The files are GGUF files in the [GLP format](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md), versions 1 to 4.  TIE's reader and arithmetic are its own, written from that description.  What TIE adds: anyone can check which steering file a server runs, and compute a steered answer again, byte for byte.

[Running it](#running-it) · [What is proven](#what-is-proven) · [The format, part by part](#the-format-part-by-part) · [A file of your own](#a-file-of-your-own) · [Limits](#limits)

## Running it

| setting | |
|---|---|
| `TIE_STEER=FILE` (`-steer`) | the steering file.  Without it nothing is steered, and every answer has the bytes it always had |
| `TIE_STEER_ALPHA=A` (`-steer-alpha`) | the strength, -100 to 100, in place of the file's own.  1 takes the direction out, 0 changes nothing |

```bash
docker run -p 8080:8080 -v "$PWD/no-french.gguf:/steer.gguf:ro" -e TIE_STEER=/steer.gguf IMAGE
```

The start log says `the model is STEERED`, with the file's SHA-256, the strength and the layers, and so does `/v1/models`:

```json
"steering": {"sha256": "...", "content_sha256": "...", "alpha": 1, "layers": "5,6,7,8,9,10,11,12,13,14,15"}
```

`sha256` is the whole file's, `content_sha256` the one of its directions and probes alone (`glp.content_sha256`), computed here.

The server reads the file once, at its start.  The bytes it hashes are the bytes that the engine gets, through a pipe, and a file that is changed later changes nothing.  A server that can't apply its steering doesn't start: a file that isn't whole or isn't understood, a model of another kind, width or number of layers, an engine that knows no steering.  It never runs unsteered instead.  `--steer` in `ENGINE_ARGS` is refused too, because nothing would say it.

One server has one steering, for every request.  So a prompt that an engine keeps for the next request was computed with the same file, strength and layers.

`tie steer FILE` checks a file and says what is in it.  `tie steer FILE --plan OUT` writes what the engine reads, for `asm-llm --steer OUT`.

## What is proven

**In a receipt.**  With `"receipt": true` the answer's [receipt](RECEIPTS.md) has the same `steering` member.  `tie replay` computes the answer again, on any CPU:

```bash
tie replay answer.json request.json --engine build/asm-llm --model model.gguf --steer no-french.gguf
```

It says `NO MATCH: steering`, before it computes anything, if the receipt is from a steered model and no `--steer` is given, if the file is another one (one byte is enough), or if the receipt is from a model that nothing steered.  It uses the receipt's strength.

**In attestation.**  Where the machine can [prove what it runs](ATTESTATION.md), the steering is measured with the engine, the server and the model: the SHA-256 of this text, each line with a line break at its end,

    TIE steering v1
    file "SHA-256 of the file"
    content "SHA-256 of its directions and probes"
    alpha "1"
    layers "5,6,7"

as the event `steer`, after `model`.  The evidence has the four values in `steering`, and `tie verify` holds them to the measurement:

| you say | a server without steering | a steered server |
|---|---|---|
| nothing | passes | **fails**: `the model is STEERED, and nothing here says that it should be` |
| `--steer FILE [--steer-alpha A]` | fails | passes only with this file at this strength (the file's own without `--steer-alpha`) |
| `--steer-sha256 HASH` | fails | passes only with this file; a warning says that the strength isn't compared, unless `--steer-alpha` gives it |

`tie verify --receipt` checks the steering in a signed receipt against the measured one.

**What isn't proven:** that the steering does what its maker says, who made it, that the model was right for it (`glp.base_model` is shown as the file's word), or that a steered answer is true.

## The format, part by part

For Qwen3 models without experts, on the CPU engines.  "Refused" is one plain line, and the server doesn't start.

| part | version | |
|---|---|---|
| `direction.N` | 1 | applied at layer N, counted from 0, without an offset.  F32, one dimension, all of one width |
| `direction.0` | 1 | applied for `residual_stream_post_layer`, refused for the other places |
| `glp.spec_version` | 1 | 1 to 4; absent is 1; others refused.  A part that is newer than the file's version is refused |
| `glp.mode` | 1 | `project` and `add`; absent is `add`, as the format says and as in llama.cpp's control vectors, with a warning; others refused |
| `glp.hook_point` | 1 | `residual_stream_post_layer`, `ffn_out_pre_residual` and `attn_out_pre_residual` applied.  `hc_fold_pre_engram` (version 3) is read and checked, and refused for every model that TIE steers, because they have one residual stream: [the fold](#the-fold).  Others refused, and a `project` file without one |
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
| `glp.stream_convention` | 4 | `single`, `mean`, `per_stream`, `concat`: all the same in a model with one stream; others refused |
| `glp.orientation_margin` | 4 | every one has to be more than 0; absent with `relu` is a warning |
| `probe.N`, `probe.N.j`, `glp.probe_sha256` | 4 | applied: one for each direction or none, W V^T = I within 0.001.  Longer than 4 is a warning |
| `glp.layer_biases` | 4 | applied, with or without probes |
| `glp.clamp_tau`, `glp.layer_taus` | 4 | with `relu`: only what is above the threshold is taken out.  One number for the file, and `L:t` for layers, which goes before it.  Under 0 refused, one for a single direction (`L.j:t`) too.  The format calls both an experiment and doesn't say how the two go together: this is our reading |
| `glp.base_model`, `glp.method`, `glp.contrast`, `glp.created` and the like, `general.*` | 1 | change nothing; `tie steer` shows the base model |
| any other key or tensor | | refused |

A direction that is taken out has to have length 1, within 0.001 for its square, in version 1 too.  Every number has to be finite.  The strength times the file's scales has to stay between -100 and 100.  A direction whose strength comes out as 0 isn't applied at all.

A draft model or a Kev head together with steering is refused.

### The fold

`hc_fold_pre_engram` is for models that carry several copies of the residual stream and mix a layer's output into them later, at a fold, like DeepSeek V4.1.  TIE reads such a file whole and checks it, and `tie steer` shows it.  No engine here applies it yet.  One that does has to do all of this, or refuse the file:

1. Right after the fold, before Engram's memory goes in: `m` = the mean of the copies at the token, then every copy loses the same `alpha * (m . d) * d`.  With several directions, a clamp, biases or probes it is the sum of the terms above, read from `m`.
2. `direction.N` belongs to the fold that takes in layer N's FFN output.  That fold runs at the start of layer N+1, and after the last layer for the last one.  There is no `direction.0`.
3. The attention's output (`o_proj`) of the same layers loses the same directions at the same strength before it goes in.

### Not in the file

- **Gating** (steer only some requests, by what the prompt looks like) is something the format leaves to readers.  TIE has none: a server steers every request or none.
- **Versions 5 and 6** (`glp.apply_scope`, `glp.preserve_norm`, a knee, gates, modulators) are proposals.  Files that use them are refused.

The arithmetic is 32-bit floats, with one order of its sums on every CPU: [EXACT.md](EXACT.md#steering).

## A file of your own

`scripts/steer_french.py` makes a harmless one from a Qwen3 model: the mean of what flows through a layer over 16 French sentences, less the mean over the same sentences in English.  With it, the model answers in English when it is asked for French.  `scripts/steer_demo.sh` shows all of the above with it, from start to end.

`tests/steer/example` has such a file for the 1.7B model, and with it an answer, its signed receipt and the evidence from an AWS Graviton4 machine (c8g.xlarge) with a NitroTPM.

## Limits

- Tried with Qwen3 0.6B and 1.7B (Q8_0) and with small made-up models.  Llama, Gemma, Qwen3.5 and every other family are refused, and so are Qwen3 models with experts.
- CPU containers only.  The GPU containers' server refuses `TIE_STEER`, and the Apple engine has no such option.  The no-OS images have no setting for it.
- One file for a server.  No choice for each request, and no gate that decides by the prompt.
