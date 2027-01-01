# Licence texts and notices for shipped artifacts

Every container image and every raw disk image carries the licence texts
and one notice file for what is inside it. `scripts/dist/licenses.sh ROW
FORM OUTDIR` assembles them from this directory for one row of
`scripts/dist/models.tsv`; the container build copies the result to
`/licenses`, the raw image gets it as `\LICENSES` on its FAT partition.

| File here | Shipped as | Covers |
|---|---|---|
| `MIT-llm.asm.txt` | `MIT-LLMASM.TXT` | the engine, the bare-metal platform, the server: a copy of the repository's `LICENSE` |
| `Apache-2.0.txt` | `APACHE-2.0.TXT` | Qwen3 and Qwen3.5 weights, Gemma 4 weights, gpt-oss weights, Granite weights, Kev adapters and heads: the Apache License 2.0 text as Debian ships it in `/usr/share/common-licenses` |
| `NVIDIA-Nemotron-Open-Model-License.txt` | `WEIGHTS-LICENSE.TXT` (Nemotron 3 Nano rows) | Nemotron 3 Nano weights: the licence text as NVIDIA's page has it (v. December 15, 2025) |
| `BSD-3-Clause-Go.txt` | `GO-LICENSE.TXT` | the Go runtime and standard library linked into `/server`: the `LICENSE` file of the Go distribution |
| `notices/*.txt` | parts of `NOTICE.TXT` | one fragment per work, with `@FIELDS@` filled in by the script |
| `notices/tools.txt` | part of `NOTICE.TXT`, of the images and of what else has the HTTP server in it | the model makers' words in `server/internal/rules/tools.rules` ([below](#model-makers-words-in-the-server)) |
| `notices/tls.txt` | part of `NOTICE.TXT`, of an image without an operating system, for its HTTPS (all but those built with `TIE_NOOS_HTTPS=0`) | HACL*, rustls and the crates below it: `shared/tls/sources.pins` and `Cargo.lock` |
| `notices/gpu-cc-session.txt` | part of `NOTICE.TXT`, of a no-OS image with a GPU in confidential mode (there is none yet) | ring, webpki and the crates below them: `gpu/cc/session/Cargo.lock` |
| `notices/tie.txt` | the program `tie` of a release, as `tie-NOTICE.txt` | the modules in `tie`, and the chat templates and certificates of others in it; no released image carries it |

What the fragments state, and where it was read:

- Qwen3 (`Qwen/Qwen3-0.6B`, `-1.7B`, `-4B` on Hugging Face): each
  repository has a `LICENSE` file, the Apache License 2.0 with the
  appendix line "Copyright 2024 Alibaba Cloud", and no `NOTICE` file.
- Qwen3.5 (`Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-0.8B-Base`,
  `Qwen/Qwen3.5-4B-Base`): the same with
  "Copyright 2026 Alibaba Cloud"; no `NOTICE` file.
- Unsloth's GGUF repositories (`unsloth/Qwen3-1.7B-GGUF`,
  `unsloth/Qwen3.5-2B-GGUF`): the card says `license: apache-2.0` and links
  to Qwen's `LICENSE`. There is no licence file and no statement about the
  conversion itself.
- Kev (`jaredpalmer/kev` on GitHub): `LICENSE` is the Apache License 2.0
  with "Copyright 2026 Jared Palmer"; no `NOTICE` file. The Hugging Face
  repository `jaredpalmer/kev-0.8b` has no licence file, only
  `license: apache-2.0` in its card.
- Kev's training data (`notices/kev-data.txt`): the datasets of Kev's
  model card with the licence or terms of each at its source, the
  attributions of the CC BY 4.0 ones, and the statement that no training
  or evaluation data is in the image. Nothing from Kev's `evals/` is
  shipped.
- Gemma 4 (`google/gemma-4-12B-it`, GGUF file from
  `ggml-org/gemma-4-12B-it-GGUF`; the 31B, E2B, E4B and 26B-A4B are under
  the same terms, and their model cards say `license: apache-2.0`):
  `general.license` in the GGUF file is `apache-2.0` with a link to
  Google's Gemma 4 licence page, and Google released Gemma 4 under Apache
  2.0. The model pages themselves were not read here.
  Gemma 3 and older are under the Gemma Terms of Use (use restrictions
  passed on to recipients); they are not supported and not shipped.
- gpt-oss (`openai/gpt-oss-20b`, GGUF file from `ggml-org/gpt-oss-20b-GGUF`;
  `gpt-oss-120b` is under the same terms): `general.license` in the GGUF
  file is `apache-2.0`, and OpenAI released both models under Apache 2.0
  with a usage policy (the model repository's `USAGE_POLICY`: use the
  models safely and responsibly and comply with all applicable law),
  which the notice passes on. The `USAGE_POLICY` file was read through a
  summarising fetch; the model card itself was not read here.
- Muse Glimmer 1.5 30B (`meta-models/Muse-Glimmer-1.5-30B`, GGUF file from
  `meta-models/Muse-Glimmer-1.5-30B-GGUF` at 916bf4e): both repositories have
  the Apache License 2.0 as their `LICENSE`, word for word, no `NOTICE` file,
  and the same `USAGE_POLICY.md`: a list of uses that Meta forbids, for
  whoever uses the model or lets others use it. Both files and the model
  card were read on December 25, 2026. The notice links to the policy, and
  so does `gpu/README.md`; an AMI's description names it.
- Granite 4.0-H, 4.1 and 4.2 (`ibm-granite/granite-4.0-h-micro-GGUF` and
  the other `ibm-granite/granite-4.*-GGUF` repositories): `license:
  apache-2.0` in the cards and `general.license` `apache-2.0` in the GGUF
  files; the 4.1 and 4.2 3B repositories hold no `LICENSE` or `NOTICE`
  file. `notices/model-granite-4.*.txt` are the fragments of their images.
- Nemotron 3 Nano (`nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF`,
  `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`): the cards say `license:
  other`, `license_name: nvidia-nemotron-open-model-license`, linking the
  NVIDIA Nemotron Open Model License (last modified December 15, 2025;
  `NVIDIA-Nemotron-Open-Model-License.txt` is its text, taken from the
  page's HTML with the markup removed). It is permissive: perpetual, worldwide,
  royalty-free, irrevocable, commercial use and derivatives allowed, NVIDIA
  claims no outputs. Redistribution must give recipients a copy of the
  licence, keep existing notices, and, where the work has a NOTICE file,
  carry the line "Licensed by NVIDIA Corporation under the NVIDIA Nemotron
  Model License." The grant ends for anyone who sues claiming the model or
  its output infringes; NVIDIA's names and marks only to describe the
  origin; export and sanctions law applies. The 4B GGUF repository's
  `LICENSE` file is empty (0 bytes) and has no `NOTICE` file; some
  third-party 30B-A3B GGUF files carry the older `nvidia-open-model-license`
  in `general.license` (the NVIDIA Open Model License, which adds a
  guardrail clause and NVIDIA's Trustworthy AI terms). The 4B's image (and
  the 30B-A3B's, once it ships) carries the licence text as
  `WEIGHTS-LICENSE.TXT` and the notice line in `NOTICE.TXT`
  (`notices/model-nemotron-3-nano-*.txt`); the image label names it
  `LicenseRef-NVIDIA-Nemotron-Open-Model-License`.
- Qwen3-Next (`Qwen/Qwen3-Next-80B-A3B-Instruct`, a `hold` row): the
  repository's `LICENSE` is the Apache License 2.0 with "Copyright 2024
  Alibaba Cloud"; no `NOTICE` file.
- Qwen4 (`Qwen/Qwen4-35B-A3B`, a `hold` row): the repository's `LICENSE` is
  the Apache License 2.0 with "Copyright 2026 Alibaba Cloud"; no `NOTICE`
  file. `unsloth/Qwen4-35B-A3B-GGUF`, where both files come from, carries the
  same file byte for byte (its DFlash drafter files under `MTP/` have their
  own licence and are not used).
- llm.asm upstream: MIT, the `LICENSE` at the root of this repository.

## Chat templates in the repository

Some models' chat templates are in the source word for word, for tests and to
recognise a file's template: `aarch64/tests/*_chat_template*.jinja`,
`tests/real-headers.json.xz` (metadata of the GGUF files that
`scripts/dist/models.tsv` names). They are the model makers' work, under the
licence of the model's repository, and as in the files on Hugging Face, some of
them with Unsloth's changes, under the same licence. No program has them in it:

| Templates | Licence | Its text and notice |
|---|---|---|
| Qwen2.5, Qwen3, Qwen3-Next, Qwen3-Coder-30B | Apache-2.0, "Copyright 2024 Alibaba Cloud" | `Apache-2.0.txt` |
| Qwen3.5, Qwen3.6, Qwen3.8, Qwen4 | Apache-2.0, "Copyright 2026 Alibaba Cloud" | `Apache-2.0.txt` |
| Gemma 4 (Google), gpt-oss (OpenAI), Granite 3.1, 4.0, 4.1 and 4.2 (IBM), Inkling 2 (Thinking Machines), Mistral 7B v0.3 (Mistral AI), Muse Glimmer (Meta), Qwen3-Coder-Next (Alibaba Cloud), SmolLM2 (Hugging Face) | Apache-2.0; their repositories name no copyright line and have no `NOTICE` | `Apache-2.0.txt` |
| Phi-4, Phi-4-mini | MIT, "Copyright (c) Microsoft Corporation." | `weights-phi-4-mini-instruct.txt` |
| DeepSeek V4.1 (`deepseek-ai/DeepSeek-V4.1-Flash-1214` at 1589ebaa; for tests only) | MIT, "Copyright (c) 2023 DeepSeek": the `LICENSE` of its repository, read on December 29, 2026 | the MIT text as in `MIT-llm.asm.txt` |
| Ornith 1.5 | MIT by its model card; the `LICENSE` that the card links to isn't there, so there is no copyright line to repeat | none |
| Nemotron 3.5 Lightning | OpenMDW-1.1, "Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES" | `weights-nemotron-3.5-lightning-30b-a3b.txt` |

Nemotron 3 Nano's templates (NVIDIA Nemotron Open Model License) are not in
the repository: the record has a text of ours in their place, with the special
tokens that the engines look for. `scripts/record_real_headers.py` does that
for every licence but Apache-2.0 and MIT, and `scripts/test_real_headers.py`
checks it.

## Model makers' words in the server

A model has to see the words that its maker's chat template writes, so some of
them are in our source.  No template code is copied.

`server/internal/rules/tools.rules` says how each model is told about tools.
`notices/tools.txt` goes with the server and with every no-OS image and names the
makers, also of rules that an image for one model leaves out:

| Rules (`fn`) | Whose words | Licence |
|---|---|---|
| `qwen3`, `jsonform`, `SIGNATURES`, `QWEN` | Qwen2.5, Qwen3, Qwen3-Next | Apache-2.0, "Copyright 2024 Alibaba Cloud" |
| `howto`, `qwen35`, `xmlcall`, `result` | Qwen3.5 and 3.8 | Apache-2.0, "Copyright 2026 Alibaba Cloud" |
| `qwen4` | Qwen4 | the same |
| `qwencoder`, `xmlfunction` | Qwen3-Coder-Next, and Qwen3-Coder-30B ("Copyright 2024 Alibaba Cloud") | Apache-2.0 |
| `jsonform`, `granite3`, `lightning` | Granite 4.0 and 4.1, 3.1, 4.2 (IBM) | Apache-2.0 |
| `lightning`, `xmlfunction` (`<enum>`, `<required>`) | Nemotron 3.5 Lightning (NVIDIA) | OpenMDW-1.1 |
| `gemma` and what it calls | Gemma 4 (Google) | Apache-2.0 |
| `harmony`, `harmonyfunctions` | gpt-oss (OpenAI) | Apache-2.0 |
| `muse`, `musefunctions` | Muse Glimmer (Meta) | Apache-2.0 |
| `mistral` | Mistral 7B v0.3 (Mistral AI) | Apache-2.0 |
| `inkling` | Inkling 2 (Thinking Machines) | Apache-2.0 |
| `phi` | Phi-4-mini (Microsoft): a sentence of its model card, the marks of its template | MIT |
| `dsml` and what it calls | DeepSeek V4.1 (DeepSeek) | MIT, "Copyright (c) 2023 DeepSeek" |
| `own` | nobody's, a form of ours | ours |

Nemotron 3 Nano gets its words by the same rules.  On December 29, 2026, its
two templates (30B and 4B) were compared with those in the repository letter by
letter: they have no sentence that isn't in Qwen3.5's or Lightning's too, so
nothing is taken from them.

The message with the functions for Llama 3.1 to 3.3 is in words of Meta's, under
the Llama licence, and they aren't in the repository. `tools.rules` has only
their place in the template, their length and their SHA-256 (`template how`), and
the server and the images take them out of the model's own file.
Three lines of the same template are, in `server/archtmpl.go`,
`shared/chat_rules.inc` and `tools.rules`: "Cutting Knowledge Date: December
2023", "Today Date: 26 Jul 2024" and, with functions, "Environment: ipython".  They come from Llama 3.1's template (Meta),
are in every release that runs these models, and are a form that the models
expect in front of the system message.

A file of somebody else's that is put into a program (`go:embed`, `incbin`,
`include_bytes!`) needs its name in the program's notice:
`server/cmd/tie/notices_test.go` fails without it.

The licence files were read through a summarising fetch, not compared byte
for byte with the Apache text here. Open questions are listed in
[docs/DISTRIBUTION.md](../docs/DISTRIBUTION.md#licences-of-what-is-shipped).
