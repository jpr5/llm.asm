# server: HTTP front end for asm-llm

A static Go binary (standard library only; built with `-tags attest`, as in every image, it
adds go-tpm and go-sev-guest for attestation, docs/ATTESTATION.md; the verifier
`cmd/tie` is a separate binary) that runs `asm-llm --worker` as a
supervised child process and serves an OpenAI-compatible API. Either engine
works: the AArch64 port or the original x86-64 build; both speak the same
worker protocol, specified in [aarch64/DESIGN.md](../aarch64/DESIGN.md),
"Worker mode", and the server passes both the same flags (`-m`, `-c`, `-t`,
`--worker`, and `--slots` when `TIE_SLOTS` is more than 1).

```bash
make server                     # build/server/server, build/server/server-linux-{arm64,amd64}
make test-server                # go vet, unit tests, integration test with the A64 engine
make test-server-x86            # the same with the x86 engine (x86-64 host)
make test-server-images         # the unit tests, with the build tags of each kind of image
export TIE_NO_API_KEY=1             # for a try on this machine; otherwise TIE_API_KEY, see Bearer token
build/server/server -listen 127.0.0.1:8080 -engine build/a64/asm-llm -model models/qwen3-0.6b-q8_0.asmbin -threads 8
build/server/server -listen 127.0.0.1:8080 -engine build/asm-llm -model models/qwen3-0.6b-q8_0.asmbin -threads 8   # x86-64
```

The engine of the other architecture can run under qemu for testing:
`-engine-run "qemu-aarch64 -cpu max"` (or `"qemu-x86_64 -cpu max"`).

## API

| endpoint | |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat completions, `stream` false or true (SSE `data:` chunks, then `data: [DONE]`) |
| `POST /v1/decide` | answers questions about an input from the model's scores for a fixed set of options, without generating text: [Decisions](#decisions-v1decide) |
| `POST /v1/systemone` | typed questions about a state, answered by a Kev decision model (a trained pointer head, no generation), in the request and response shape of Kev's own server: [Kev decision models](#kev-decision-models-v1systemone). Only with `-kev-head` |
| `POST /v1/embeddings` | OpenAI embeddings (`input` a string, strings, token ids or lists of token ids; `encoding_format` float or base64; `dimensions`), for an embedding model such as Qwen3-Embedding: [Embeddings and reranking](#embeddings-and-reranking-v1embeddings-v1rerank) |
| `POST /v1/rerank` | relevance of documents to a query (`query`, `documents`, `top_n`, `return_documents`, optional `instruction`), results sorted by `relevance_score`, for Qwen3-Reranker: [Embeddings and reranking](#embeddings-and-reranking-v1embeddings-v1rerank) |
| `GET /v1/models` | the one model, id `TIE_MODEL_NAME` (default: a GGUF file's name without `.gguf`, else `qwen3-0.6b`; without `TIE_MODEL_NAME` a request may also say `qwen3-0.6b`), with the context the engine took in tokens (`context_length`, and `max_model_len` as vLLM names it), once the engine has been ready; with a second file (`-mtp`, `-ple`) also whether the engine uses it, `"mtp":"used"` with `mtp_sha256`, or `"mtp":"not used: REASON"` ([the same words as in a receipt](../docs/RECEIPTS.md)). `ple_sha256` is there once a receipt has made the server read that table; with `-kev-head` also a `models` list in Kev's shape (`kev-latest`, `jev-latest`) |
| `GET /v1/build` | the image's build manifest (`/licenses/BUILD.JSON`, written by `tie build`): model sha256, sources, licences, recipe, exact-mode reference answer ([docs/build-your-own.md](../docs/build-your-own.md#the-build-manifest)); 404 when the image has none |
| `GET /v1/attestation?nonce=HEX` | where the machine can prove what runs on it: the engine, server, manifest and model digests, the receipt key's (and with TLS the certificate's key) measured at start, and evidence over the nonce (16 to 64 bytes) rooted in AMD's chain: on an Azure confidential VM a vTPM quote and the SEV-SNP report that ties the vTPM to it, on AWS and Google Cloud an SEV-SNP report carrying the nonce and the measurements, on Google Cloud's Intel TDX VMs a TD quote with the same, rooted in Intel's chain; on AWS Graviton a NitroTPM document rooted in AWS's chain instead ([docs/ATTESTATION.md](../docs/ATTESTATION.md)); elsewhere 404, with the code `no_proof` and the reason |
| `GET /healthz` | liveness: 200 while the process runs |
| `GET /readyz` | readiness: 200 when the engine has loaded the model and is not shutting down, else 503 |
| `GET /metrics` | Prometheus text format |

Request fields used: `model` (empty or `TIE_MODEL_NAME`, otherwise 404),
`messages` (roles `system`, `developer` = system, `user`, `assistant`, `tool`;
content as a string or an array of `text` parts; the last message must be
`user` or `tool`), `max_tokens` / `max_completion_tokens` (1 to the context, or to 8,192 if that is more; default
`TIE_DEFAULT_MAX_TOKENS`, 4,096), `temperature` (0..2, default 0 = greedy, as the CLI),
`top_p` ((0, 1], default 0.95, as the CLI), `seed` (default: random),
`stream`, `stream_options.include_usage`, `logprobs`, `top_logprobs`,
`logit_bias` ([below](#log-probabilities-and-logit-bias)), `response_format`
(`text`, `json_object`, or `json_schema` with a schema of the subset in
[docs/STRUCTURED.md](../docs/STRUCTURED.md): the reply is then a JSON value
of the schema; a schema outside it is a 400 with code `invalid_schema`),
`tools`, `tool_choice` and `parallel_tool_calls` (Qwen3, Qwen3.5 to Qwen4, gpt-oss, Muse Glimmer, Gemma 4, Nemotron 3.5 Lightning; any other model answers 400:
[docs/TOOLS.md](../docs/TOOLS.md)),
`receipt` (`true`: a replay receipt with the answer, exact mode only, signed when the server attests,
[docs/RECEIPTS.md](../docs/RECEIPTS.md)), `prompt_date` (gpt-oss, Muse Glimmer: the date the
prompt carries, `YYYY-MM-DD`, default today),
`prompt_cache_key` ([below](#the-next-message-of-a-chat)),
`stop` ([below](#stop-texts)).
Rejected with 400: `n` other than 1, `functions`. Other
fields do nothing, and the answer's header `Tie-Unused` names them, nested ones too:
`Tie-Unused: top_k, messages[].name`. Every POST route does so. A name counts only as it is
written here: `Temperature` is no field. A field of this server's that is there twice in one object is
refused with 400; of another one, and of what is yours (a tool's schema, `logit_bias`, `metadata`), the last
one counts. `null` is as if the field weren't there. Errors use the
OpenAI shape `{"error": {"message", "type", "param", "code"}}`.

`finish_reason` is `stop` at a [stop text](#stop-texts) or an end-of-turn token (the engine stops at the
two its chat template names: `<|im_end|>` and `<|endoftext|>` for Qwen3,
Qwen3.5, Qwen2.5, SmolLM2 and ChatML files, `<|eot_id|>` and `<|end_of_text|>` for
Llama 3, `<｜end▁of▁sentence｜>` for DeepSeek-R1 distills, `<|end_of_text|>`
for Granite, `<|end|>` and `<|endoftext|>` for Phi-4-mini, `<turn|>` and `<eos>` for Gemma 4, `<|eot|>` and `<|end_of_text|>` for Muse Glimmer; neither is in
`content`) and `length` at
`max_tokens` or when the context (`TIE_CTX_LEN`) is full. A request without `max_tokens` also gets
`length`, with the text so far, when `TIE_REQUEST_TIMEOUT` is over: its length is the server's choice, so
the time may end it too. One that names a length gets a 504 then. It is `tool_calls` when the answer is
[calls](../docs/TOOLS.md). `usage` reports the
engine's prompt and generated token counts.

### Stop texts

`"stop": "\nObservation:"`, or a list of up to four texts, ends the answer in front of the first of them that the model
has written in full.  The stop text itself isn't in the answer, `finish_reason` is `stop`, and the engine is free for the
next request at once.

- A text has 1 to 256 bytes and no U+FFFD.  Anything else is a 400 before the engine starts.  `null`, `""` and `[]` mean none.
- It doesn't matter how the model's tokens divide a stop text.  Of several, the one that is complete first counts, and of two
  that end at the same letter the longer one.
- A stream holds back what may still become a stop text, and sends it once it's clear that it doesn't.
- `usage` counts the tokens that the model wrote, those of the stop text too.  With `logprobs` there are entries only for tokens
  that have a part in the text.
- They're looked for in `content`.  A `<think>` block that is in `content` counts.  With [`tools`](../docs/TOOLS.md) thoughts and calls
  are in fields of their own, and a stop text there ends nothing.  If there are finished calls before it, `finish_reason` is `tool_calls`.
- With a `response_format` the answer can be JSON that is cut off.

The no-OS images do the same.

### Log-probabilities and logit bias

`"logprobs": true` adds OpenAI's `choices[0].logprobs.content` to the
answer: one entry per generated token with `token` (its text; bytes that
are not valid UTF-8 on their own become U+FFFD), `logprob`, `bytes` and
`top_logprobs`. `"top_logprobs": N` (0 to 20, needs `logprobs`) fills that
list with the N most likely tokens at the position, most likely first. In a
stream every content chunk carries the entries of the tokens whose text it
completes, in `choices[0].logprobs.content`.

`"logit_bias": {"<token id>": bias}` adds `bias` (-100 to 100) to the logit
of that token before every pick; at most 1024 entries. The ids are the
model's own token ids (Qwen's, not OpenAI's): `-100` in effect bans a token,
`100` forces it.

The log-probabilities are the natural logarithm of the softmax of the
model's logits after the bias and before the temperature, over the tokens
the engine can generate, so with `temperature` above 0 they describe the
model's distribution, not the sharpened or flattened one the token was
sampled from. Values below -9999 are reported as -9999.

### Thinking

For Qwen's models it is off by default, as in the CLI: the prompt ends with an empty
`<think>\n\n</think>\n\n` block and the model answers directly. `"think":
true` or `"chat_template_kwargs": {"enable_thinking": true}` leaves it out;
the model then writes its reasoning as `<think>...</think>` at the start of
`content` (it is not split into a separate field). In earlier assistant
messages everything up to the last `</think>` is dropped, as in the Qwen3
template. Qwen3.8, Ornith and Qwen4 keep it, as their templates do, and a client can send it in
`reasoning_content` too. Qwen3.6 keeps it with `"chat_template_kwargs": {"preserve_thinking": true}`:
its makers trained it for that, for agents above all. A model without that switch does what its template does, and
`Tie-Unused` names the field if that isn't what was asked. The images without an operating
system don't have this switch yet and name the field.

For Nemotron 3 and 3.5 and Granite 4.2 it is on by default, as in their
templates: the prompt ends in `<think>\n`, so `content` starts with the
reasoning, then has the closing `</think>` and the answer. `"think": false`
or `"enable_thinking": false` turns it off. Reasoning counts towards
`max_tokens`, so give it room. A request with a `response_format` and no
switch gets no reasoning.

For Gemma 4 it is off by default too.  With it on the model may write its
thoughts first, in a channel of its own; `content` has them between `<think>`
and `</think>`, and earlier answers lose them as above.

DeepSeek-R1 distills always reason first; their `<think>...</think>`
text is passed through in `content` as Qwen3's is (with the later R1
template the prompt already ends in `<think>\n`, as above).

The switch is never ignored. Where a model can't do what it asks, the answer
is a 400 with the code `unsupported_parameter`: turning thinking on for Llama
3.x, Mistral, SmolLM2, Qwen2.5, Qwen3-Next Instruct, Qwen3's 2507 Instruct files,
Qwen3-Coder, Granite before 4.2, Phi-4 and Phi-4-mini, and turning it off for
DeepSeek-R1 distills. Turning it off for a model that never thinks is fine.

`"reasoning_effort": "none"` means thinking off, by the same rule. gpt-oss takes
`low`, `medium` and `high` (it always reasons, so not `none`), Qwen4 `low`,
`high`, `xhigh` and `off`. Inkling 2 takes `none` (0), `minimal` (0.1),
`low` (0.2), `medium` (0.7), `high` (0.9, its template's default), `xhigh` and
`max` (0.99), with the switch on or off: there the switch only says whether the
thoughts are shown. Qwen3.8 takes `low`, `medium`, `high` and `xhigh`,
its template's default; a level turns thinking on there, and `high` is another
name for `xhigh`. The other models have no levels and answer any other value
with a 400; use `think` there. `none` together with a switch that turns
thinking on is a 400 too, and so is a level for Qwen3.8 with one that turns it
off. The no-OS images take `none` alone; Qwen3.8 thinks at `xhigh` there.

### Prompt construction

The front end builds the Qwen3 chat template itself and sends the engine
special tokens and role names as token ids and message contents as text,
which the engine encodes with its built-in BPE (the encoder the CLI uses).
For a single user message this gives exactly the tokens of
`asm-llm -p TEXT` (tested). The API is stateless: every request carries the
whole conversation, and only the time that it takes depends on what an engine kept of
the last one ([The next message of a chat](#the-next-message-of-a-chat)).

With an `.asmbin` v3 model (Qwen3.5) the same layout is built from the token
ids the engine reports when it starts (its READY frame), the role name
"system" is sent as text, and with thinking enabled the prompt ends in
`<think>\n`. A single user message gives the tokens of `asm-llm -p TEXT`,
with and without thinking (`make test-q35-server`, on a synthetic model).
Messages are trimmed, as the models' own template does it.

At its start the server runs the chat template in a GGUF file on ten conversations and tells the engine
which of TIE's prompts is the same (`--chat-form`); `TIE_CHAT_FORM` names one by hand
([USAGE.md](../docs/USAGE.md#chat-templates)).

A Llama 3.x, SmolLM2, Qwen2 / Qwen2.5, Granite 3.x, Phi-4, Phi-4-mini, Gemma 4 or Muse Glimmer GGUF file brings its own
template, which the engine recognizes when it loads the file
([aarch64/DESIGN.md](../aarch64/DESIGN.md#llama-3x-and-qwen2-aarch64archs)).
Its READY frame then names the template's kind and the ids of its special
tokens ([worker protocol](../aarch64/DESIGN.md#worker-mode---worker)), and
the front end writes the conversation in that template (`archtmpl.go`):
special tokens as ids, role names and the template's other text as text.

| template (files) | conversation |
|---|---|
| Llama 3.1+ (Llama 3.1, 3.2, 3.3) | `<\|begin_of_text\|>`, the system header with "Cutting Knowledge Date: December 2023", "Today Date: 26 Jul 2024" (the template's default; the engine writes the same) and the first system message, then every message as `<\|start_header_id\|>role<\|end_header_id\|>\n\n` content `<\|eot_id\|>`; contents trimmed |
| Llama 3.0 | the same without the system header: a system message is a message like the others |
| DeepSeek-R1 distills (DeepSeek-R1-Distill-Qwen) | the start token, the system messages joined by a blank line, `<｜User｜>` content, `<｜Assistant｜>` content `<｜end▁of▁sentence｜>`; earlier answers lose everything up to their last `</think>`; the later template ends the prompt in `<think>\n` |
| Qwen2.5, Qwen2.5-Coder | ChatML: `<\|im_start\|>role\n` content `<\|im_end\|>\n`, with Qwen's default system message ("You are Qwen, created by Alibaba Cloud. ...") when the first message is not a system message |
| other ChatML files | ChatML without a default system message |
| Mistral v0.3 | `<s>`, then `[INST]` `"  " + content + " "` `[/INST]` per user message and `" " + content` `</s>` per answer (no text for an empty one): the space llama.cpp puts in front of each piece of text is written into the text, since the engine encodes a TEXT segment as it is. User and assistant messages only, in turn from a user message, as the template demands (400 otherwise). The leading space of the reply is dropped; `/v1/decide` options get a space in front |
| SmolLM2 | ChatML with SmolLM's default system message ("You are a helpful AI assistant named SmolLM, trained by Hugging Face") when the first message is not a system message |
| Granite 3.0 | every message as `<\|start_of_role\|>role<\|end_of_role\|>` content `<\|end_of_text\|>` and a newline, no default system message; functions in a turn `available_tools`, results in a turn `tool_response` |
| Granite 3.1 | `<\|start_of_role\|>system<\|end_of_role\|>` with the first system message or Granite's default one ("Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant."), then every other message as `<\|start_of_role\|>role<\|end_of_role\|>` content, each followed by `<\|end_of_text\|>` and a space; no tools or documents. `<\|end_of_text\|>` is token 0 of Granite's vocabulary, so READY's third id is 0 |
| Phi-4-mini (phi3) | every message as `<\|role\|>` content `<\|end\|>` (`<\|system\|>`, `<\|user\|>`, `<\|assistant\|>`), no newlines, contents as they are, no default system message; the prompt ends in `<\|assistant\|>` |
| Gemma 4 (gemma4) | `<bos>`, then every message as `<\|turn>role\n` content `<turn\|>\n` with the role `model` for an assistant, contents trimmed, an earlier answer without its thought channels (`<\|channel>...<channel\|>`), answers in a row as one turn; the prompt ends in `<\|turn>model\n<\|channel>thought\n<channel\|>` (thinking off; kind 12, a template without that channel, ends in `<\|turn>model\n`). One request at a time: READY grants one slot |
| Granite 4.2, Nemotron 3 and 3.5 | (Nemotron 3: `<s>`, then) `<\|im_start\|>system\n` the first system message or nothing `<\|im_end\|>\n`, then every message as `<\|im_start\|>role\n` content `<\|im_end\|>\n`; an earlier answer after `<think></think>`, without its reasoning and without white space at its end; the prompt ends in `<\|im_start\|>assistant\n<think>\n`, with thinking off in `<\|im_start\|>assistant\n<think></think>` |
| Muse Glimmer (muse-glimmer) | `<\|begin_of_text\|>`, one system message (model identity, knowledge cutoff, date, the first system message, `Reasoning strength: N.`, the recipients), then every message as `<\|start\|>role<\|message\|>` content `<\|eot\|>`, an earlier answer as `<\|start\|>assistant to=user<\|message\|>` without its reasoning; the prompt ends in `<\|start\|>assistant`. `<\|`, `<image>` and `<video>` in a content are written `< \|`, `< image>` and `< video>`, as the file's template does. Of the reply, the messages to `user` and `commentary` are the `content`; `think` adds the ones to `self` between `<think>` and `</think>`. `reasoning_effort` is `low`, `medium`, `high` or `xhigh` (the default). One request at a time |
| Inkling 2 (inkling2_loop) | every message as its role's token (`<\|message_user\|>`, `<\|message_model\|>`, `<\|message_system\|>`), `<\|content_text\|>` content `<\|end_message\|>`, an earlier answer without its reasoning and with `<\|content_model_end_sampling\|>` after it; a system message `Thinking effort level: N` in front of the first message that is not one. No generation prompt: the model names its messages. Of the reply, the messages of text are the `content`; `think` adds the thoughts between `<think>` and `</think>`. One request at a time |

With a `response_format`, the prompt of gpt-oss, Muse Glimmer and Inkling 2,
whose replies are messages, also opens the answer's message
(`<|channel|>final<|message|>`, ` to=user<|message|>`,
`<|message_model|><|content_text|>`), and the whole reply is the JSON.

A single user message gives the tokens of `asm-llm -p TEXT` and the CLI's
answer (`make test-server-arch-a64`, with the stock Llama-3.2-1B-Instruct and
Qwen2.5-0.5B-Instruct Q8_0 files under emulation, and with the real
SmolLM2-1.7B-Instruct, granite-3.1-2b-instruct and granite-3.1-8b-instruct
Q8_0 files on Graviton4; the SmolLM2 and Granite renderings `go test`
expects are what the files' own templates give in jinja2). `/v1/decide` writes its
prompt in the same template. `/v1/systemone` is for Kev models only.
The Phi-4-mini template is checked against the file's own template on a
generated model (`make test-phi3-a64`) and in `archtmpl_test.go`; no real
Phi-4-mini file has been through the server. The Gemma 4 template is
checked in `archtmpl_test.go` against the file's own template (rendered by
hand from its jinja: system turn, trimming, thought channels, answers in a
row) and on a generated model through the server on both engines (one
message, streamed and not: the CLI's bytes); with the real
gemma-4-12B-it Q8_0 file on an Apple M5 Max (ARM64 engine, Linux container)
the server answered "The capital of France is Paris." as the CLI does, and
a system message plus a question, streamed, in one word.

## Embeddings and reranking (`/v1/embeddings`, `/v1/rerank`)

Serve [Qwen3-Embedding-0.6B or Qwen3-Reranker-0.6B](../docs/MODELS.md#embeddings-and-reranking-qwen3-embedding-qwen3-reranker) as any other model; neither generates text.

```bash
curl -s localhost:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input": ["Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: capital of France", "Paris is the capital of France."], "dimensions": 1024}'
# {"object":"list","data":[{"object":"embedding","index":0,"embedding":[...]},...],"model":"...","usage":{"prompt_tokens":34,"total_tokens":34}}

curl -s localhost:8080/v1/rerank -H 'Content-Type: application/json' \
  -d '{"query": "capital of France", "documents": ["Berlin is in Germany.", "Paris is the capital of France."], "top_n": 1}'
# {"object":"list","model":"...","results":[{"index":1,"relevance_score":0.99...}],"usage":{"prompt_tokens":...,"total_tokens":...}}
```

- **Embeddings:** every input runs on its own (no shared prefix) as a POINT request: its text or token ids, then `<|endoftext|>`, whose final-norm hidden vector is the embedding (Qwen3-Embedding's last-token pooling). The server normalises it to unit length; `dimensions` cuts it to the first N values and normalises again. Up to 2048 inputs a request; they go to the engine in as few frames as fit the engine's frame limits (a request's bytes, see [Limits](#limits), and 1024 marks). Qwen recommends `Instruct: {task}\nQuery: {text}` for queries and the plain text for documents; the server sends what it is given.
- **Reranking:** the model card's prompt, with the query part as the shared prefix (read once per frame) and each document a group with the candidates `yes` and `no`; `relevance_score` is P(yes) / (P(yes) + P(no)). `instruction` replaces the card's default task ("Given a web search query, retrieve relevant passages that answer the query"). Up to 1024 documents; `top_n` keeps the best N; `return_documents` echoes each text. A model without Qwen3's vocabulary answers 404 `not_a_reranker`.
- A batch is split into engine requests by size (the frame limits above). If the inputs or documents of one engine request together exceed the engine's context (`-ctx`), the engine refuses it before any work and the server sends it as two halves, and so on. Only an input, or a query with one document, that is longer than the context by itself gets 400 `context_length_exceeded`.
- The same bits on arm64 and amd64: the norm's sum of squares is an explicit fused multiply-add (Go fuses `ss += x*x` on arm64 and not on amd64), and `relevance_score`, `/v1/decide`'s and `/v1/systemone`'s probabilities use `exactExp` (`exp.go`), Go's arm64 `math.Exp` written out with `math.FMA`, since amd64's `math.Exp` differs from it in the last bit on about one input in six. The bare-metal images compute the same (docs/BAREMETAL.md, "Embeddings and reranking").
- Both run in a slot like `/v1/decide`, behind the same bearer token, body limit and queue. Neither route checks that the model is an embedding or reranker model: on a chat model they answer, but the numbers mean nothing.

## Decisions (`/v1/decide`)

For yes/no checks, routing and classification, where the answer is one of a
few known strings, generating text is the slow way to ask. `/v1/decide`
runs the prompt through the model once and reads, at the position where the
answer would start, the scores the model gives to each option. Nothing is
sampled and nothing is generated. This is the method of "fast decision"
models that are read at their output scores instead of being decoded; here
it is applied to the stock Qwen3 / Qwen3.5 weights the server already runs,
with no training.

```bash
curl -s localhost:8080/v1/decide -H 'Content-Type: application/json' -d '{
  "input": "My card was charged twice for the same order and nobody answers my emails. I want my money back.",
  "questions": [
    {"id": "refund",    "prompt": "Is the customer asking for a refund?", "type": "bool"},
    {"id": "sentiment", "prompt": "What is the sentiment of this message?", "options": ["positive", "negative", "neutral"]},
    {"id": "team",      "prompt": "Which team should handle this ticket?", "options": ["billing", "shipping", "technical"]}
  ]}'
```

The answer of Qwen3-0.6B Q8_0 (x86-64 engine, numbers rounded to four
places, members reordered and laid out for reading):

```json
{"id": "decide-a82d6af3fba215f225cadc5e", "object": "decision", "created": 1796104775, "model": "qwen3-0.6b",
 "decisions": [
  {"id": "refund", "choice": "yes", "index": 0,
   "probabilities": {"no": 0.0317, "yes": 0.9683},
   "logprobs": {"no": -3.4501, "yes": -0.0323},
   "tokens": {"no": 1, "yes": 1}, "option_mass": 1.0, "ms": 695.8634},
  {"id": "sentiment", "choice": "negative", "index": 1,
   "probabilities": {"negative": 0.4975, "neutral": 0.0246, "positive": 0.4779},
   "logprobs": {"negative": -0.6995, "neutral": -3.7067, "positive": -0.7396},
   "tokens": {"negative": 1, "neutral": 1, "positive": 1}, "option_mass": 0.9987, "ms": 813.3407},
  {"id": "team", "choice": "billing", "index": 0,
   "probabilities": {"billing": 0.5112, "shipping": 0.0287, "technical": 0.4601},
   "logprobs": {"billing": -0.6752, "shipping": -3.5561, "technical": -0.7805},
   "tokens": {"billing": 1, "shipping": 1, "technical": 1}, "option_mass": 0.9958, "ms": 795.1726}
 ],
 "usage": {"forward_passes": 111, "prompt_tokens": 111},
 "timing": {"prefill_ms": 577.8161, "queue_ms": 0.0004, "score_ms": 2304.1377, "total_ms": 2882.228}}
```

Request:

| field | |
|---|---|
| `model` | empty or `TIE_MODEL_NAME`, otherwise 404 |
| `input` | the text to decide about, a string; or |
| `messages` | a conversation as for chat completions (same roles and content forms, the last message `user`): the decision is about its last user message, with the earlier messages as context. Exactly one of `input` and `messages` |
| `questions` | 1 to 64 questions |
| `questions[].id` | echoed in the answer; default `q1`, `q2`, ...; must be unique, and without U+FFFD |
| `questions[].prompt` | the question; may be empty when the input is the question |
| `questions[].options` | 2 to 64 different strings of 1 to 256 bytes, without NUL and U+FFFD (what broken text turns into): the possible answers, scored exactly as written |
| `questions[].type` | `"bool"`: the options are `yes` and `no` (leave `options` out); `"choice"` or absent: `options` is required |

`"receipt": true` adds a [replay receipt](../docs/RECEIPTS.md#decisions), in exact mode only.

At most 1024 questions and options together. `think`, `temperature`,
`max_tokens` and the other generation fields have no meaning here and are
ignored; thinking is always off.

Answer, per question in `decisions`:

| field | |
|---|---|
| `id`, `choice`, `index` | the question's id, the option with the highest score and its position in `options` (the first one on a tie) |
| `probabilities` | per option: its probability divided by the sum over the question's options, so they add up to 1 |
| `logprobs` | per option: the raw score, the natural logarithm of the probability that the model's answer starts with exactly this option (for an option of several tokens, the sum over its tokens) |
| `tokens` | per option: how many tokens it is |
| `option_mass` | the sum of the options' raw probabilities: how much of everything the model could answer starts with one of the options. Low values mean the model wanted to say something else, and the normalized probabilities then compare leftovers |
| `ms` | time spent on this question: with one question the engine's time for the whole request; with several, the time after the shared part, as the server saw the engine's results arrive |

`usage.forward_passes` (also reported as `usage.prompt_tokens`) is the
number of forward passes the engine ran. `timing` has `queue_ms`,
`prefill_ms` (the part shared by all questions), `score_ms` (everything
after it) and `total_ms`, the first three from the engine's clock.

How the prompt is built (the model's chat template, thinking off):

    <|im_start|>user\n"{input}                                shared by every question
    "\n\n{prompt} Answer with exactly one word: yes or no.<|im_end|>\n
    <|im_start|>assistant\n<think>\n\n</think>\n\n        per question
    {option}                                                 scored, never generated

The options are listed as `a, b or c`; when one of them has a blank in it
the sentence reads `Answer with exactly one of these:`. The input stands in
quotation marks so that an input which is itself a question reads as the
thing asked about. With `messages`, the earlier messages come first in the
usual template and the last user message takes the place of the input. No
system message is added (yours, in `messages`, is kept). The input and
each question are tokenized separately, which is what lets questions share
the input; at that seam the tokens can differ from those of the same text
tokenized in one piece.

Cost:

- One question whose options are single tokens: exactly one forward pass
  per prompt token, no more. `yes`, `no` and most single common words are
  one token; `tokens` in the answer says what each option was.
- An option of m tokens costs m - 1 more passes.
- Several questions about one input: the system message and the input are
  run once; every question then costs its own text (the question, the list
  of options and the template's end, some tens of tokens) plus its options.
  The scores are the same bits as when each question is sent alone.
- Requests are independent: nothing is kept between two requests, so the
  same input sent again is run again.

What this is and is not:

- It reads a general chat model's next-token scores. It is not a model
  trained for decisions, and nothing here was calibrated: a probability of
  0.9 does not mean nine in ten such answers are right. Treat the numbers as
  a ranking with a rough confidence, and set thresholds from your own data.
- How good the decisions of a 0.6B model are has not been measured.
  [On the real model](#decide-on-the-real-model) lists the fourteen obvious
  prompts that were run, three of them answered wrongly; that is a smoke
  test, not an evaluation.
- The answer depends on the wording of the question and of the options,
  and on their order in the list (a known effect in small models). Options
  that share a first token compete for the same score at that position.
- A model that would rather explain than answer puts little weight on any
  option; `option_mass` shows it.
- The scores of an exact-mode engine are the same bits on ARM64 and x86-64.
  The default fast ARM64 build gives other scores (the same products summed
  in another order, through 28 layers of rounding). How far apart has not
  been measured on its own: the two runs below differ in the engine and in
  the model file, their probabilities differ by up to 0.12, and one near
  tie went the other way.

A measurement that would settle the quality question, not run: accuracy and
calibration (expected calibration error, reliability curve) of
`/v1/decide` on public test sets with fixed labels, against the same model
asked to generate the answer and against a larger model: SST-2 (872
validation sentences, two options) and BoolQ (3,270 validation questions
with a passage, yes/no) from GLUE / SuperGLUE, AG News (7,600 test items,
four options) and the 77-intent Banking77 test set (3,080 items, to see how
the method degrades with many multi-token options). Report accuracy,
macro-F1, the mean `option_mass`, calibration before and after fitting one
temperature on a held-out split, and decisions per second, for Qwen3-0.6B,
1.7B and 4B at Q8_0, each with the question wording fixed in advance.

The no-OS images serve `/v1/decide` with the same answers
([BAREMETAL.md](../docs/BAREMETAL.md#decisions)).

## Kev decision models (`/v1/systemone`)

[Kev](https://github.com/jaredpalmer/kev) (Jared Palmer) is a family of open
decision models: a LoRA adapter and a small trained "pointer head" over a
frozen Qwen3.5 base. The model reads a state and typed questions once and the
head reads the answers off hidden states; nothing is generated. Unlike
[`/v1/decide`](#decisions-v1decide), which reads a stock chat model's
next-token scores, this is a model trained and calibrated for decisions.

What runs here: **Kev-0.8B** (Kev 1.0, on Qwen3.5-0.8B-Base), with its LoRA
merged into the weights at export, Q8_0, on the exact x86-64 and ARM64
engines and the fast ARM64 build. The engine returns hidden vectors (a POINT
request of the worker protocol); the head, the temperature and the answer
formulas are computed in this server.

```bash
# base model files from Hugging Face (Qwen/Qwen3.5-0.8B-Base), Kev checkpoint from the Kev 1.0 release (kev-0.8b.tar.gz)
python3 scripts/export_weights.py --model-dir models/qwen3.5-0.8b-base --kev models/kev-0.8b \
        --out models/kev-0.8b.asmbin          # also writes models/kev-0.8b.asmbin.kev (the head)
TIE_NO_API_KEY=1 build/server/server -listen 127.0.0.1:8080 -engine build/a64/asm-llm -model models/kev-0.8b.asmbin -kev-head models/kev-0.8b.asmbin.kev \
        -model-name kev-0.8b -threads 8
```

The request of Kev's README, unchanged:

```bash
curl -s localhost:8080/v1/systemone -H 'content-type: application/json' -d '{
  "state": "Shoes arrived two weeks late and in the wrong size. Also I see two charges on my card.",
  "model": "kev-latest",
  "questions": {
    "department":  {"type": "choice", "instructions": "Which team should handle this?",
                    "criteria": {"returns": "Exchanges, refunds, wrong or damaged items",
                                 "shipping": "Delivery status, delays, lost packages",
                                 "billing": "Charges, invoices, payment problems"}},
    "escalate":    {"type": "noul",  "instructions": "Does this need urgent human attention?"},
    "frustration": {"type": "score", "instructions": "How frustrated is the customer?",
                    "criteria": ["Calm", "Frustrated", "Very angry"]}
  }}'
```

The answer of Kev-0.8B Q8_0 on the exact engines (arithmetic
tie-exact/0.1; the same from Graviton4 and Sapphire Rapids, apart from the
time; laid out for reading):

```json
{"model": "kev-latest",
 "answers": {
  "department":  {"type": "choice", "choice": "shipping", "confidence": 0.1946,
                  "probabilities": {"returns": 0.2657, "shipping": 0.4631, "billing": 0.2713}},
  "escalate":    {"type": "noul", "noul": 0.556},
  "frustration": {"type": "score", "score": 1.2286,
                  "legend": {"0": "Calm", "1": "Frustrated", "2": "Very angry"},
                  "probabilities": {"0": 0.0493, "1": 0.6728, "2": 0.2779}, "confidence": 0.5092}},
 "usage": {"input_tokens": 101, "output_tokens": 0},
 "latency_ms": 3278.9}
```

101 input tokens is the count Kev's README gives for this request. (Its
example answer there is from Kev-4B, a stronger model.)

### Request and response

As Kev's server (`kev/api.py`, `kev/serve.py` at commit 556167b):

| field | |
|---|---|
| `state` | required; a string, object, array, number, boolean or null. Objects and arrays are turned into labelled text exactly as Kev does (`key: value` lines, nested values indented by two blanks, `- ` list items; numbers and booleans as Python prints them: `1.0`, `True`) |
| `model` | optional string, echoed in the answer (default `kev-latest`). Not checked against `TIE_MODEL_NAME`: Kev's clients send `kev-latest` or `jev-latest` |
| `questions` | an object with at least one question; the keys are your ids, the answers come back under them, in the same order |
| `questions.<id>.type` | `noul`, `choice` or `score` |
| `questions.<id>.instructions` | optional; rendered like `state` |
| `questions.<id>.criteria` | `noul`: optional object with descriptions under `"true"` and `"false"` (the options are `no` and `yes`, each followed by `: description` when one is given); `choice`: object of 1 to 255 option names, each with a description or null; `score`: array of 1 to 255 level descriptions, lowest first |
| `logits` | extension, not in Kev's API: `true` adds the head's raw logits (temperature 1) per question and option under `logits`, and `temperature` |

Other fields do nothing (Kev's server ignores them too), and `Tie-Unused` names them. Answers:

| type | answer |
|---|---|
| `noul` | `{"type": "noul", "noul": p(yes)}` |
| `choice` | `{"type": "choice", "choice": most likely name, "confidence", "probabilities": {name: p}}`; confidence = (p_max - 1/K) / (1 - 1/K), 1 for a single option |
| `score` | `{"type": "score", "score": mean level index, "legend": {index: level text}, "probabilities": {index: p}, "confidence"}`; confidence = max(0, 1 - E\|level - mode\| / D), D the mean distance of a uniform distribution over the levels from its middle |

Probabilities are the softmax of the head's logits divided by the model's
temperature (2.3511 for Kev-0.8B, fitted by Kev's author on its development
rows), rounded to four decimals as Kev rounds them. `usage.input_tokens` is
the number of tokens of the state and all questions, which is the number of
forward passes. `latency_ms` is the engine's time. Every response carries
`x-typesafe-request-id` (the request's own, or a new one) and
`server-timing`. With a bearer token configured the endpoint needs
`Authorization: Bearer <token>`, which is what Kev's clients send.

Differences from Kev's server:

- `usage.output_tokens` is always 0. Kev reports the token count of the
  serialized answers there; this server has no tokenizer of its own, and
  nothing is generated in either.
- Errors: 422 with `{"detail": "..."}` for an invalid request or one that
  does not fit (Kev: 422 with pydantic's list of errors); 401, 413, 503 and
  504 as for the other endpoints but with a `detail` member.
- Not implemented: `/v1/systemone/permute`, `/v1/systemone/separate`, the
  date preprocessing (`KEV_DATE_FACTS`), truncation of long states
  (`KEV_TRUNCATE_STATES`), the state cache between requests (every request
  runs its state again), batching of concurrent requests.
- `GET /v1/models` keeps the OpenAI list and adds Kev's `models` list with
  `name`, `description`, `release_date` (empty) and the checkpoint's hashes.
- Text is tokenized by the engine, not by Hugging Face's tokenizer. On the
  764 questions and the example run for this document every token count was
  the one Hugging Face's tokenizer gives. Known differences, not met in those: the engine
  does not apply Unicode NFC normalization, counts combining marks as
  separate from letters when it splits words, and reads the literal strings
  `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`,
  `</tool_response>` as ordinary text (Hugging Face maps each to one token).
  Text with those gets other tokens than Kev was trained on.
- Weights are Q8_0 and activations are quantized per block, so the numbers
  are not Kev's float32 numbers ([measured below](#kev-08b-on-the-engines)).

How a request is packed (Kev's format; the five delimiters are existing Qwen
special tokens that Kev's training gave a meaning):

    <|fim_prefix|> state                                               once
    <|fim_middle|> instructions (<|box_start|> option <|box_end|>)* <|fim_suffix|>    per question, each continuing from the end of the state

Every piece of text is tokenized on its own. `<|name|>` in caller text is
rewritten to `<¦name¦>` first, so a caller cannot write a delimiter. The
hidden vector at each `<|box_end|>` and at `<|fim_suffix|>` goes through the
head: `logit = (K h_option + bk) . (Q h_decide + bq) / sqrt(256)`.

Cost: one forward pass per token; the state once, then every question's own
tokens (2 + instruction + per option 2 + its text). No LM head is computed.
Questions asked together get the same logits, bit for bit, as when each is
asked alone.

### Limits of `/v1/systemone`

- Kev-0.8B is validated by its author to 8,192 tokens of context. One
  request must fit one engine frame (1 MiB, more with a context above
  65,536 tokens) and the engine's prompt buffer
  (the larger of 8,192 tokens and `TIE_CTX_LEN`); every delimiter takes one slot
  and every piece of text as many as it has tokens. The state plus any one
  question must also fit the context (`TIE_CTX_LEN`, by itself as long as the memory allows; the
  export's `--max-seq-len`, default 4096, is the ceiling). Longer requests
  get 422.
- At most 1024 markers per request: one per question, one per option and one
  more per question (four questions of 255 options do not fit; three do).
- Kev-0.8B is the smallest Kev and is weak outside what it was trained on.
  Its author's numbers: accuracy 0.648 (development) / 0.697 (test) on
  datasets and policy types it never saw, 0.827 / 0.838 on held-out items of
  trained sources; MMLU-Pro 0.230; below chance on tool-call routing.
  Kev-4B is much better and runs here too ([MODELS.md](../docs/MODELS.md#kev-decision-models):
  0.840 on the same kind of suite on Graviton3).
- The probabilities are calibrated by one temperature fitted on float32
  outputs; it was not refitted for Q8_0.
- Kev-0.8B and Kev-4B were run. Kev-9B would export if its shape fits the
  engine's limits; it was not tried. Kev-27B (full
  weights, untied LM head) and the Qwen2.5 / Qwen3 generation are not
  supported by the exporter's `--kev`.
- The bare-metal image has no `/v1/systemone`.

### License and attribution

Kev's code, the Kev-0.8B adapter and head, and the Qwen3.5-0.8B-Base weights
are each published under Apache-2.0 (Kev: `LICENSE` and the model card of
[jaredpalmer/kev-0.8b](https://huggingface.co/jaredpalmer/kev-0.8b),
"Copyright 2026 Jared Palmer"; base:
[Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base),
`license: apache-2.0`). Nothing of Kev is in this repository: no code, no
weights. `scripts/kev/` and `server/systemone.go` are written from Kev's
published format and formulas and say so. An exported `kev-0.8b.asmbin` is a
modified form of both works (LoRA merged, quantized to Q8_0, another file
format): whoever distributes one, for example inside an image, has to ship
the Apache-2.0 license text, keep the copyright notices (Kev: "Copyright 2026
Jared Palmer"; Qwen's as in its repository) and state the changes. The head
file records the base name and revision and the SHA-256 of the adapter and of
`head.pt` it was made from. "Jev", "TypeSafe" and "System One" are names of
another company's products; the endpoint path and the model name
`jev-latest` are accepted only because Kev's clients use them.

## Concurrency, timeouts, cancellation

Each engine runs `TIE_SLOTS` requests at once, 4 by default, where the model allows it. On a CPU Qwen4 and Inkling 2
run one at a time whatever `TIE_SLOTS` says, and so does every model on a CPU that lacks what [slots](#slots) need. An NVIDIA container comes with `TIE_SLOTS=auto`: the engine takes four where that has been tested with the model
on the card, else one ([gpu/README.md](../gpu/README.md#the-gpu-container)). `asmllm_workers_up` in `/metrics` is the number that there is.
[Workers](#workers) runs several engines. Further requests wait in a line of `TIE_QUEUE_SIZE`, 32 by default (8 in a
container with less than 2 GiB of memory); when it is full the server answers 503 with `Retry-After`.
A request waits at most `TIE_QUEUE_TIMEOUT` (5 minutes) in line, and from the moment that it has a slot it may
work for `TIE_REQUEST_TIMEOUT` (30 minutes): then it's a 504, or an error event in
a stream; an answer that names no length ends with what it has. Set `TIE_REQUEST_TIMEOUT` alone and it covers both
together, waiting and working, as in releases up to v0.9.1. When the client disconnects or the timeout fires, the server sends
the worker a CANCEL frame for the request's slot; the worker checks for it
before every piece of the prompt and after every generated token, stops,
and answers with its final frame. If it does not answer within `TIE_ENGINE_CANCEL_TIMEOUT` it is killed and
restarted, and so is an engine that does not take a request frame from its
input within that time.

**Whoever has to come back is told when.** `Retry-After` is the wait that there would be now: the requests in front, by
the time that the last answers took, by the slots; 60 seconds at most. And when that wait would be more than one
and a half times `TIE_QUEUE_TIMEOUT`, a request is answered 503 `wait_too_long` at once instead of a timeout
minutes later. Before three answers have been timed nobody is sent away for that.

**While a stream waits its client sees that somebody is there:** after 10 seconds in line it gets the
stream's head (200) and a comment, `: waiting`, and the next comments every 15 seconds. Clients of
server-sent events pass over comments; OpenAI's libraries for Python and Node do. So proxies don't take the
connection for dead. What goes wrong after that comes as an error event in the stream, no longer as a status: a request that has
to go because others wait (429 `rate_limited`), or whose time in line is over (504 `timeout`). What can be refused
before is refused with its status. Requests with `response_format`, `tools` with schemas or a receipt get no head early, since the
engine can still refuse them, and answers in one piece can't show anything.

A client that stops reading its answer does not keep the engine. The engine
is released as soon as it finishes generating: a streamed answer goes through
a buffer that a separate writer drains, and a complete answer is written after
the engine is free. That buffer holds at most 16 MiB per request; a client that
falls further behind gets its connection dropped (`client_too_slow`). An answer goes out in pieces of up to
64 KiB, and each has `TIE_WRITE_TIMEOUT` to reach the client's socket. The waits for the client add up:
an answer may take `TIE_WRITE_TIMEOUT` and its time at 16 KiB a second, so that a slow line gets
even a long answer whole, and a client that reads a little now and then doesn't
hold it for ever. After that the connection is dropped (over HTTP/2 the stream, and the connection
when nothing at all goes through it). The time that the model takes doesn't count. Requests are also limited on the way in: 10 s for the headers, 60 s
for the whole request, 16 kB of headers, `TIE_MAX_BODY_BYTES` of body.

**The memory of answers** has one budget, `TIE_ANSWER_MEMORY`: 256 MiB, or an
eighth of the container's memory limit if that is less. What an answer keeps is
reserved there first, and given back when the client has it: a chat's text and
log-probabilities, the vectors of `/v1/embeddings`, what a stream has ready, the
results of `/v1/rerank`, `/v1/decide` and `/v1/systemone`. One answer may take
a quarter of it, or 64 MiB if that is more, and one client half.

- An answer that needs more than one may have ends with 400 `answer_too_large` (in a
  stream, with an error event). The largest request for embeddings, 2,048 inputs of 4,096
  values, keeps 32 MiB, and a chat of 8,192 tokens with 20 alternatives each about 15 MiB.
- With the budget used up by answers that clients haven't read yet, a new request gets
  503 `server_busy` with `Retry-After`, as a rule before the engine starts on it. Every answer
  that starts has 64 KiB for itself. A stream that is read as it comes rarely needs more; an answer in
  one piece reserves 16 bytes for each byte of text, so with the budget used up one of more than about
  4,000 characters can still end with that 503.
- Behind a load balancer set `TIE_TRUSTED_PROXIES`, or all clients share one client's half.
- `/metrics`, `/v1/models`, `/v1/build` and `/v1/attestation` have no queue: at most 256 of their
  answers are written at once, 64 of them for one client. More get 503 `server_busy`. One HTTP/2
  connection carries up to 100 requests at a time.

A body is read and decoded only while the request holds one of
`TIE_MAX_PENDING` places (by default workers × `TIE_SLOTS` + 4); the
place is given back once the request is parsed and reaches the queue.
Without a place it waits for one, its body unread, for 10 seconds at most. As many as `TIE_QUEUE_SIZE` wait
like that; the next one is answered 503 `server_busy` with
`Retry-After`. Before decoding, the body's shape is
checked without building anything: at most 64 levels of nesting,
one object or array for every 48 bytes of the largest body (at least 8,192), as
many elements in one array unless they are all numbers, and one value for
every 4 bytes; beyond them the answer is 400 `body_too_complex`. A chat of
as many messages as the context has room for stays below these, unless
its messages are lists of parts of a few letters each. So the memory that
requests not yet admitted can take stays bounded however many connections
send them. When no place is left and one client holds at least two more than
another, that other one gets its newest whose body is still on its way
([Clients take turns](#clients-take-turns)). When `GOMEMLIMIT` is unset and the container has a memory
limit (cgroup), the Go heap gets a soft limit of a quarter of it.

### The next message of a chat

A chat sends its whole history with every message.  The CPU containers, those for NVIDIA and AMD GPUs and the program for Macs read
only what is new, without anything in the request: they keep what the last
prompt left in memory, and the next one goes on where the two part.

- In exact mode the answer is the same as from a prompt read whole, byte for byte, and on a CPU in fast mode too, but for one case: a CPU engine with several
  slots goes on behind its own answer (below), whose tokens it computed one at a time, not in pieces as a prompt's.  On a GPU
  fast mode rounds differently when it reads a prompt in other pieces.  `usage.prompt_tokens_details.cached_tokens` says how many of the
  prompt's tokens weren't read again; `prompt_tokens` counts them all.
- Only what is still there can be used.  Each slot holds one prompt, the last
  one.  With several slots the server sends a chat's next message to the
  slot that has the whole last one, and a new chat to an empty slot, or else to the one that hasn't been
  used for the longest time.
- **A CPU engine keeps up to 15 prompts beside those of the requests that run** (not with Qwen4).  So several
  people can have a chat each, and every next message finds its own.  When there are more, the one that nobody has used for the longest time goes.
  A second chat with the same instructions gets a copy of what was read of them, and the first one keeps its place (Gemma 4 has no copies: there the second takes the first one's).
  - They only take memory that is free.  Half of what is free beside a full context at the start stays free, and the context (`TIE_CTX_LEN=auto`) is as long as without them.
    With little memory the engine keeps the last prompt alone.
  - `TIE_PROMPT_CACHE_MEMORY=N` allows N MiB at most, and `0` the last prompt alone.  A prompt of Qwen3-4B takes about 144 KiB a token.
  - **Clients don't push out each other's prompts.**  Each client certificate has a share of the places and of the memory, and on a server without a token each address (with IPv6 each /64).  The
    shares are the same size and settled at the start, so nobody can tell by his own prompts what others do.  There are five, with three prompts each; `TIE_PROMPT_CACHE_SHARES=N` makes it N, with 15 / N prompts each.
    A client that comes when all are taken gets the one that has been idle for the longest time, at least ten minutes, emptied.  Until there is one, its last prompt is kept until the next request of anybody,
    and so is a prompt that is larger than a share.
  - With a token and without client certificates all requests are one client's, whatever their keys: there is one share with all 15 places, and many chats of one user can push out another's.  That costs time and changes no answer.
- The next one goes on from a multiple of 128 tokens.  So a short chat gains only from
  about its fourth message on, unless it has a key:
- **With a `prompt_cache_key` a chat gains from its second message on.**  Send the same key with every message of a chat, and another one for
  each chat, a UUID for example:

  ```json
  {"messages": [...], "prompt_cache_key": "0b2f7c1e-6a55-4a0e-9a54-2f1c7c1d8e30"}
  ```

  With OpenAI's Python client that is `client.chat.completions.create(..., prompt_cache_key=key)`.  A prompt that has the whole last one of its
  key in it, up to the end of that one's last message, then goes on from there, or up to three tokens before.  (With the templates of Mistral and DeepSeek R1, which put nothing behind a question, that is the end of the answer before.)  That is so on CPUs and on Macs in every mode, and on NVIDIA and AMD GPUs in exact
  mode.  In fast mode on an NVIDIA or AMD GPU, with Inkling 2 in fast mode, and for a prompt that parts from the last one earlier, it's the steps above.  Without a key it stays at steps of 128
  tokens, so that nobody behind the same address can try out somebody else's short question.
- **Another question about the same document gains with a key too, if the document is a message of its own** (on CPUs in every mode, on NVIDIA and AMD GPUs in exact mode).  A prompt that parts from the last one of its key goes on from the end of
  the last message that both have, up to three tokens before it, and not from the multiple of 128 before that.  So put a document into the system message, or into a first user message, and the question
  into the next one.  A message counts from 32 tokens on, together with the shorter ones before it.  With Qwen3.5, 3.6, 3.8, Nemotron, Granite 4.0-H and Inkling 2 that is so from the third question on.
- **In fast mode a CPU engine with several slots keeps a key's answer too.**  A prompt that has the whole last one of its key in it, and the whole answer, goes on from the answer's end.  That needs a template
  that writes an answer into the history as the model wrote it.  Qwen's drop the thinking, also an empty one, so there it's the end of the last message as above.
- Otherwise only the prompt is kept, not the answer: the next message has the answer's tokens read, and what is new.
- On a CPU with several slots a kept prompt stays in memory until the slot's next request, or until the engine ends.  It takes no more than the slot
  may take anyway ([how long the context is](#slots)), but for the copies of the next point.
- Qwen3.5, 3.6, 3.8, Qwen4, Nemotron, Granite 4.0-H and Inkling 2 have a running state that can't go back.  They go on from a copy of it
  that the engine took while it read the prompt before:
  - The copies are taken shortly before a prompt's end, at the end of its first message, and where two prompts parted.
    So a chat's next message, another chat with the same instructions and another question about the same document find one.
    A prompt that parts from the last one anywhere else goes on from the last copy before that place, or is read whole.
  - **In fast mode on an NVIDIA card a short prompt has none the first time.**  What the card reads in one piece, up to 512 tokens and with some files up to 2,048, it reads whole: stopping for a copy would
    make everybody wait who asks only once.  So a chat's second message is read whole, too, also with a `prompt_cache_key`, and from the third one on it goes on from a copy.  In exact mode with a key the second message does already.
  - On CPUs and Macs there are four at most for each prompt, each as large as the state: 19 MiB with Qwen3.5-2B, 50 MiB with the 4B and 9B, 63 MiB with Qwen3.6-35B-A3B,
    74 MiB with Granite 4.0-H micro, 81 MiB with Nemotron 3 Nano 4B.  A context that the engine chooses itself leaves room for them.
  - On NVIDIA cards that is so with the A10G, L4 and L40S, and with one slot only.  With little memory left beside the context there are
    fewer copies or none, and the whole prompt is read.
- The no-OS images do the same ([docs](../docs/BAREMETAL.md#kept-prompts)).  Those for GPUs have one slot.
- `Cache-Control: no-cache` in the request's header has the whole prompt read;
  `tie replay` sends it.
- Nothing is kept past the engine: after a restart every prompt is read whole.

**Who shares it.**  How long an answer takes can tell how much of its prompt was
there.  So what was kept is only for the same client:

- **Nobody can try out from another address what somebody has asked**, with the same token either, and not the system prompt
  alone.  For him the prompt is read whole, and `cached_tokens` is 0.  A client is the address that the request comes from, the whole one with IPv6 too, or
  its certificate (`TIE_TLS_CLIENT_CA`).  Two servers with different tokens never share anything.
- **People behind one address are one client:** an office, or the users of an application whose server sends all requests.  They can find out how
  each other's last prompt begins, by guessing it: they send a prompt that begins the way they think, and see in `cached_tokens`, or in the time, whether that was
  right.  Steps of 128 tokens don't prevent that where only a few words are unknown, a PIN in a known text.  To keep them apart, send with each request
  - a `prompt_cache_key`, a random text such as a UUID, at most 512 bytes, for each chat.  With 32 characters or more it stands for itself, from any address: so
    one conversation can go on from several machines.  A shorter one could be guessed, so the address counts with it.
  - or the name of its user, in `user` or `safety_identifier`.  That only helps if your application writes it: whoever sends requests himself can write any name.
- Whoever knows a chat's `prompt_cache_key` can try out its last prompt as a whole, however short it is, and on a CPU message by message, 32 tokens or more at once.
  Don't use one key for a whole application, nor one for a document that several people ask about.
- **Behind a load balancer** all are one client until [`TIE_TRUSTED_PROXIES`](#clients-take-turns) names it.
- **`TIE_PROMPT_CACHE=token` shares everything among all who have the token,** from any address: many clients with the same long instructions then read them once.  It also lets each of
  them find out, by guessing, how the others' prompts begin and what is in their system prompts.
- **`TIE_PROMPT_CACHE=key`** keeps nothing for requests without a key, and `TIE_PROMPT_CACHE=off` nothing at all.
- A client whose address changes, and one conversation on several machines, have the prompt read whole again unless they send a key of 32 characters or more.
- What an answer says never has anything of another request in it.
- Somebody else's prompt that isn't used again costs as much as the first one after a start, and that answer says `cached_tokens` 0.

### Too little memory

A CPU engine looks before it reads the weights whether they fit.  If not, the server ends, and its last line says what the model
needs and what there is.  Give the container more memory (`--memory`) or take a smaller model file.  The server itself takes about
25 MiB of the container's limit, so give it at least 50 MiB more than the line says; more makes room for a longer context.

- What the model needs is the weights as the engine keeps them, which can be more or less than the file: a 4-bit file grows, a 16-bit file shrinks to
  about half.  With them it counts what the start takes beside them, and a context of 256 tokens for every request that runs at once.
- What there is counts everything that could be free: the container's limit less what is in use, or the machine's free memory, and swap.  So
  a model that just fits can still be stopped by the kernel if other programs take the memory later.
- `TIE_ENGINE_ARGS=--no-mem-check` starts the engine in any case.

### Clients take turns

There is one token for everybody, so the server tells clients apart by the
client certificate, where `TIE_TLS_CLIENT_CA` asks for one, or by address (an IPv6
address by its /64).  What counts is a client's requests in work: those that
run and those that wait.

- The next request to run is of the client with the fewest running; among
  those, clients take turns.  A client's own requests run in the order they
  came.
- When the queue is full, a client gets the place of the newest waiting
  request of the one that has the most in work, if that one has at least two
  more.  The request that has to go is answered 429 `rate_limited` with
  `Retry-After`, before any of its answer was sent.  So is a new one of the
  client that has the most.
- **One client can't keep the others out with long answers.**  When everything that runs is one client's and somebody else
  waits, the request that has worked the longest makes room once it has had 5 minutes: it ends as when its time is over, so an
  answer that names no length keeps its text.  For each other client that waits one request goes.  Clients who run one request each
  aren't stopped for a third: that one waits.  With a `TIE_REQUEST_TIMEOUT` of your own nothing is stopped before it.
- One client alone sees a plain queue: first come, first served, and 503 when
  it is full.  There is nothing to set, and no fixed number of requests for each
  client: whoever is alone can use all of it.

**Behind a load balancer** all requests come from its address, so all are one
client, and the queue is a plain one.  To tell the clients apart:

1. Let nobody but the load balancer reach the server's port: on AWS the server's security group
   lets in the load balancer's security group alone, elsewhere a firewall rule does it.
2. Set `TIE_TRUSTED_PROXIES` to the load balancer's address, or its addresses.  The server then takes the client
   from the `X-Forwarded-For` that it adds: the last address there that is
   not in `TIE_TRUSTED_PROXIES`.  On Google Cloud name the load balancer's outer address too, since it adds that at the end.
3. An AWS load balancer changes its addresses.  Name its subnets' ranges there, and not the whole VPC.

The load balancer has to add the address itself, as those of AWS and Google do: one that passes on what the client wrote can't be used.

Whoever sits in a named range can write another client's address into the header.  He gets nothing of that one's
[kept prompts](#the-next-message-of-a-chat), and takes none of its turns: the addresses on the way that only a range names count with the client's, and his own is among them.  Clients that he makes
up count as his: the addresses that connect take turns first, and then the clients of each.  A client that comes through another address of the load balancer the next time has its prompt read whole again, unless it sends a `prompt_cache_key` of 32
characters or more; that isn't so where each address is named by itself.

Leave `TIE_TRUSTED_PROXIES` unset when clients reach the server directly: the header isn't
looked at then, because anybody can write one.

Somebody with many addresses is many clients, and people behind one address
are one.  The no-OS images have a plain queue, but one address can only have 16
connections there, fewer than the running and waiting requests they take by default.

Until the engine has loaded the model, the routes that need it (`/v1/chat/completions`,
`/v1/decide`, `/v1/embeddings`, `/v1/rerank`, `/v1/systemone`) answer 503,
`engine_unavailable`, with `Retry-After`, and don't read the request: how a prompt is
written depends on the model.  `/healthz` answers 200 in that time, and `/readyz` 503.

The worker is restarted with exponential backoff (0.5 s up to 30 s) whenever
it exits; `/readyz` fails while it is down and requests get 503.  The one
exception: exit status 78 before it is ready says that this engine cannot run
this model here, and no restart would change that.  The server then stops with
status 1, and its last log line has the engine's reason.  The GPU engine
has that status for exact mode with Qwen4 or attention heads it has
no kernels for ([gpu/README.md](../gpu/README.md#what-the-images-serve)), the
CPU engines for a model that this machine or its container has too little memory for
([Too little memory](#too-little-memory)).  When a model does not load for another reason, the
CPU engines exit with 2 and are restarted.  On SIGTERM or
SIGINT the server fails readiness, stops accepting connections, lets running
requests finish for `TIE_SHUTDOWN_TIMEOUT`, then cancels them, then stops the
worker (EOF on its stdin, then SIGTERM, then SIGKILL). As PID 1 it also reaps
orphaned processes.

### Queue size: behind a load balancer, or on its own

`TIE_QUEUE_SIZE` decides what happens when requests arrive faster than the
engine answers them. A longer queue does not make the engine faster: on a
c7g.2xlarge the server answered about 77 tok/s with a queue of 4 and with
one of 64, but with 64 clients and a queue of 64 a request waited up to
38 s before it started ([Under load](#under-load)). So the choice is
between a quick 503 and a long wait.

- **Several instances behind a load balancer: make it short** (`TIE_QUEUE_SIZE=4`). A full instance answers 503 `queue_full` with `Retry-After` at once,
  the client or balancer tries another instance, and nothing piles up
  behind a busy one. Scale on queue depth ([deploy/aws/README.md](../deploy/aws/README.md#scaling)).
- **One instance, nothing in front of it: leave it long** (the default,
  32). Clients wait instead of failing and retrying. A request that has waited `TIE_QUEUE_TIMEOUT` gets a 504. The
  clients' own timeouts should be above the longest wait you expect: about the queue length times one request's
  time, divided by the slots.

A waiting request keeps its prompt in memory, at most about three times
the largest body (1 MiB up to a context of 65,536 tokens): 32 of the largest take less than 100 MiB, ordinary chats next to nothing.

## Slots

`TIE_SLOTS=N` (1..16, default 4) starts the engine with `--slots N`: it runs up
to N requests side by side and decodes them together, one batched step per
token in which each weight matrix is read once for all of them. A request
joins at the next step and leaves when it ends, so short and long answers
mix. In exact mode its answer is byte for byte what it would be alone. On a CPU that goes for 4-bit and
8-bit files and for every family but Qwen4 and Inkling 2, on the x86 engine's default build (AVX2) and on the ARM engine
on a CPU with i8mm (Graviton3 and later). Elsewhere (Graviton2, the x86 AVX1 build) the engine says it
has one slot and the server runs one request at a time, admitting no more
than the slots the engine reports.

With several workers a request goes to the one with the fewest busy slots.
`/v1/systemone` and `/v1/decide` requests run in a slot beside chat
requests when the engine says it can ([Decisions in a
slot](#decisions-in-a-slot)): the ARM engine does wherever it has more than
one slot. On the x86 engine such a request waits until no slot of its
worker is busy, then runs alone, and new requests for that worker wait
behind it, so a long chat request delays both. The wait ends with the
request's timeout or when its client goes away.

Each busy slot holds a KV cache of up to `TIE_CTX_LEN` tokens, in 16-bit
floats where the server starts the engine with `--fast`, `--fast-prompt` or
`--fast-native` (Qwen3-0.6B 112 KiB per token, 896 MiB at 8,192 tokens; Qwen3-4B 144 KiB)
and in 32-bit floats in exact mode, twice that; `--kv f16`, `--kv f32` or
`--kv q8` (8-bit blocks, 17/64 of the 32-bit size) in `TIE_ENGINE_ARGS` chooses. When its request ends, the pages of the prompt stay for
[the next message](#the-next-message-of-a-chat) and the others are given back; with `TIE_PROMPT_CACHE=off` all of them are.

**How long the context is.** Without `TIE_CTX_LEN` the engine takes as many tokens
as the memory allows, up to the model's own maximum, and says how many
(`GET /v1/models`, `context_length`). Every slot can have a whole one at the
same time: memory goes to all `TIE_SLOTS` first, and the context is what each of
them gets. So nobody's long prompt can make another one's request fail. With
`TIE_SLOTS=1` one request can be up to four times as long. A model that runs one
request at a time anyway gets all of it. The engine leaves a quarter of the
free memory and 256 MiB for everything else ([the rule](../docs/USAGE.md#context-length)),
and a request that would not fit is refused with 400 `context_length_exceeded`.
`TIE_CTX_LEN=N` asks for N tokens; an NVIDIA container with `TIE_SLOTS=auto` then takes fewer requests at a time if four don't have room for N each. With `TIE_WORKERS` above 1 or a draft model the
default is 8,192: several engines load at once, and none can see what the
others will take.

On 12 CPUs of a Graviton3 (c7g.4xlarge) with Qwen3-0.6B Q8_0, answers of
46 tokens (64 at most), median answer time (`scripts/load/slots.sh`; the x86
engine's slots have not been measured yet). The 2-slot, 8-slot and workers
rows are from an earlier run with an older server and engine:

| setting | one client | at full load |
|---|---|---|
| 1 slot | 221 tok/s, 208 ms | the same |
| 2 slots | 192 tok/s, 239 ms | 335 tok/s, 274 ms (2 clients) |
| 4 slots (default) | 214 tok/s, 215 ms | 540 tok/s, 341 ms (4 clients) |
| 8 slots | 188 tok/s, 244 ms | 603 tok/s, 611 ms (8 clients) |
| 16 slots | 223 tok/s, 206 ms | 675 tok/s, 1,090 ms (16 clients) |
| 4 workers x 3 threads, 1 slot each | 89 tok/s, 519 ms | 241 tok/s, 761 ms (4 clients) |

Four slots give 2.4 times the throughput of one at 1.6 times the answer
time; in the earlier run four workers gave 1.2 times the throughput of one
slot at 3.3 times the answer time. Slots are the way to serve
many clients; workers are for engines that run one slot.

### Decisions in a slot

An engine that runs SCORE and POINT (the frames of `/v1/decide` and
`/v1/systemone`) in a slot of their own says so in READY: one more u32
after the slot count (44 bytes, or 84 for a v3 model), whose bit 0 means
"SCORE and POINT run in any slot while the other slots generate"; the other
bits are reserved and ignored. With that bit the server sends them to a
free slot like a chat request and does not hold the other slots back.
Without it it keeps the behaviour above. The answer is the same bytes as
with the request alone; the server only routes.

Both engines set the bit whenever they have more than one slot (Qwen3 with
Q8_0 weights); with one slot they send no feature word.
In a slot, SCORE and POINT frames:

- name their slot 0..N-1, and error 13 means that slot is busy. SCORED,
  HIDDEN, DONE and ERROR carry the slot, and CANCEL for the slot ends the
  request between two passes (stop reason 4, DONE flag bit 1), as for
  GENERATE. No new frame types.
- advance like a slot reading its prompt: the prefix, each group's own
  tokens and the tokens between marks go through prompt chunks, and the
  passes whose output is read (a group's last token, every candidate token
  but the last, every marked token) take one token each through the
  single-sequence pass. Chunks give the bytes of one token at a time
  ([Batched decode](../aarch64/DESIGN.md#batched-decode-prompt-chunks-and-paired-attention)),
  which is what keeps the scores identical to a request alone. How the
  engine does it: [aarch64/DESIGN.md](../aarch64/DESIGN.md#slots---slots-n).

Qwen3.5 has one slot on both engines; its SCORE keeps DeltaNet state
copies that are not per slot.


## Speculative decoding

`TIE_DRAFT_MODEL_PATH` (`-draft-model`) names a small model of the same
tokenizer, for example Qwen3-0.6B Q8_0 for Qwen3-8B or Qwen3-14B, that runs
as a second engine beside each worker. (The CPU engines take one. With a GPU engine, the Mac's too,
the server says so and stops.) For greedy requests (temperature 0,
no `logprobs`, no `logit_bias`, no `response_format`) the draft proposes up
to `TIE_DRAFT_K` tokens (1..15, default 6), stopping early at a token it gives a
probability below `TIE_DRAFT_P_MIN` (0..1, default 0.6); the model checks them
in one pass and keeps those that are its own next tokens, and every pass
writes one more token of its own. The answer is the model's own, byte for
byte, with the same usage and finish reason; only the time changes. In
Docker, the `server-qwen3-0.6b-q8_0` image runs a mounted Qwen3-8B or
larger file with its own 0.6B model as the draft
([docker/README.md](../docker/README.md#run-the-server-image)).

On 16 vCPUs with Qwen3-0.6B Q8_0 as draft and the defaults, chat and
extraction prompts: Qwen3-14B Q4_K_M 1.71x and Qwen3-8B Q4_K_M 1.46x faster
on a c7i.4xlarge, 1.17x and 1.09x on a Graviton4 m8g.4xlarge, Qwen3-8B Q8_0
1.57x on Graviton4; Qwen3.6-35B-A3B with Qwen3.5-0.8B was slower (0.92x
and 0.96x with 3 and 4 drafts) ([BENCHMARKS.md](../docs/BENCHMARKS.md#speculative-decoding-december-2026)).
A pass costs what the CPU and the weight type make it cost: with 4-bit
weights a pass over 5 tokens costs about 2 single steps on x86 with
AVX-512 and about 4 on ARM, so drafts pay less there. On small machines (4
vCPUs) drafting can be slower than the model alone.

`TIE_DRAFT_ADAPT=1` lets the server measure instead: it times each pass and
keeps, per worker, the time per written token of each count from 0 (the
model alone) to `TIE_DRAFT_K`, takes the cheapest, and now and then tries one of
the others for a few passes, less often while the same count stays the
cheapest. It keeps a machine where drafting does not pay near the model's
own speed (0.85 to 0.98x on 4-vCPU runners where 4 drafts every pass ran
at 0.69 to 0.80x), at the price of a few points where drafting pays (Graviton4,
Qwen3-8B Q8_0: 1.43x against 1.57x).
Sampling, `logprobs`, `logit_bias`, `/v1/decide` and `/v1/embeddings` go
to the model as before.

- One request per worker: `TIE_SLOTS` is set to 1.
- The draft engine gets the worker's CPUs and thread count; the two run in
  turn, not at once. Memory: the draft model and its KV cache on top.
- Models with DeltaNet layers (Qwen3.5, Qwen3.6) need a draft of their own
  family (Qwen3.5-0.8B); the ARM engine keeps the last 17 recurrent states
  to go back to after a rejected draft (63 MB each for Qwen3.6-35B-A3B).
  The x86 Qwen3.5 build cannot check drafts yet, and neither engine checks
  them for Gemma 4; the server then generates alone and logs it.
- `/metrics`: `asmllm_spec_requests_total`, `asmllm_spec_rounds_total`
  (verify passes), `asmllm_spec_drafted_total`, `asmllm_spec_accepted_total`,
  `asmllm_spec_emitted_total`.

The engines' side (the SPEC frame): [aarch64/DESIGN.md](../aarch64/DESIGN.md#speculative-decoding-spec-frames).

## Engine mode

Exact mode is the engine's arithmetic for every Q8_0 matrix in every mode
([VERIFICATION.md](../docs/VERIFICATION.md#what-exact-means)): the same bytes
on every machine and at any thread count, at full speed. The mode flags
change how prompt chunks read Q4_K matrices (activations rounded per 256
values, not exact) and keep the KV cache in 16-bit floats
([VERIFICATION.md](../docs/VERIFICATION.md#16-bit-kv-cache)); both modes give
the same bytes on every machine. On Intel CPUs with AMX-INT8 the server
starts the engine with `--fast-prompt`, on AMD CPUs with AVX-512 VNNI and on
x86-64 CPUs without AVX-512 VNNI (AVX2, FMA and F16C: the AVX2 fast kernels)
with `--fast-native`, on arm64 with `--fast`; on Intel CPUs with AVX-512 VNNI
but no AMX (not measured) and any engine run through `TIE_ENGINE_RUN` the
engine keeps its exact default. For the released images, which hold Q8_0
weights, the modes differ only in the KV cache (`--kv f32` in `TIE_ENGINE_ARGS`
gives exact mode's bytes in fast mode). Qwen3.5 models (Kev included) keep
exact mode on x86-64. Both engines take the same flags with the same
meaning (`--exact`, the default; `--fast`; `--fast-prompt`; `--fast-native`), with
slots in every mode on both. `--fast-native` is `--fast-prompt`, and while
generating it reads a GGUF file's Q6_K matrices, and the q|k|v groups whose
attn_v is Q6_K next to Q4_K attn_q and attn_k (Q4_K_M files), as the file's
6- and 4-bit rows instead of the 8-bit rows they become at load: fewer
bytes per token, so faster decoding on AMD EPYC, other bytes than
`--fast-prompt` (the same on ARM and x86 and at every thread count), and
more memory (prompts still read the 8-bit rows, at `--fast-prompt`'s speed); see
[USAGE.md](../docs/USAGE.md#exact-and-fast-mode).

- `TIE_EXACT=1` (or `-exact`) keeps exact mode on those CPUs too (it matters for Q4_K weights).
- An image whose engine does not run on the CPU sets `TIE_ENGINE_DEFAULT_MODE`, and the CPU's flags do not matter: the GPU container's is `fast`. `TIE_EXACT=1` works there as everywhere.
- A mode flag in `TIE_ENGINE_ARGS` (`--exact`, `--fast`, `--fast-prompt`,
  `--fast-native`, or `--kernel avx2`) wins over all of these: the server passes it as given. (The GPU engine does not start with `TIE_EXACT=1` beside a fast flag.)
- In exact mode the engine always gets `--exact`, also where that is its default. An engine built for fast mode alone then ends at the start, and no receipt says exact for its answers.
- The server reads the CPU flags from `/proc/cpuinfo` at start and logs one
  line, `prompt mode mode=fast-prompt why=AMX-INT8` (`mode=fast-native
  why="AMD AVX-512 VNNI"` on AMD, or `mode=exact` with the reason). `/metrics` carries it as `asmllm_prompt_mode{mode="..."} 1`, and in exact mode the version of its arithmetic
  ([EXACT.md](../docs/EXACT.md#version)) as `asmllm_exact_arithmetic{version="tie-exact/0.2"} 1`,
  and the `listening` line shows the engine's full command.
- The engine's own default (`asm-llm` on the command line) stays exact.
- The KV cache follows the mode: 16-bit floats with `--fast`, `--fast-prompt` and `--fast-native`, 32-bit in exact mode (so with `TIE_EXACT=1`); `--kv f16`, `--kv f32` or `--kv q8` in `TIE_ENGINE_ARGS` is passed as given.

## Workers

`TIE_WORKERS=N` runs N engine processes behind the one queue, each pinned to
its own contiguous share of the CPUs in the affinity mask (under a cgroup quota
below that, `docker run --cpus`, to none: other containers would choose the same ones), and up to N requests run at once. Each engine loads its own
copy of the model, so N is lowered, with a warning, to as many copies as fit
in 85% of the available memory. With `TIE_THREADS=0` each engine runs one thread
per CPU of its share (at most 64); with one worker nothing is pinned and the
thread rule is the usual one ([Thread count](#thread-count)). A worker that
dies is restarted on its own; requests go to the others meanwhile, and
`/readyz` holds while at least one is up. `asmllm_workers` and
`asmllm_workers_up` report them.

What it buys, on 12 CPUs of a Graviton3 with Qwen3-0.6B Q8_0 and 64-token
answers:

| engines x threads | one client | at full load |
|---|---|---|
| 1 x 12 | 173 tok/s, 266 ms | the same |
| 2 x 6 | 126 tok/s, 366 ms | 206 tok/s, 446 ms (2 clients) |
| 3 x 4 | 93 tok/s, 494 ms | 222 tok/s, 619 ms (3 clients) |
| 4 x 3 | 74 tok/s, 618 ms | 228 tok/s, 806 ms (4 clients) |
| 12 x 1 | 30 tok/s, 1,523 ms | 244 tok/s, 2,226 ms (12 clients) |

Decode is bound by memory bandwidth, so engines share it rather than add to
it: up to 41% more in total, at the price of each request taking two to six
times as long. One engine is the default for that reason. More engines pay
when many clients wait and the answer time of each matters less than the
total. Where the engine has slots, [Slots](#slots) give more of both.

## Configuration

Every setting in the environment begins with `TIE_`.  A name that begins so and is none of TIE's, a misspelled one, is said once at the start, without its value.  The settings of all of TIE's programs, with who reads them, are in [settings.tsv](internal/settings/settings.tsv).

Every flag has an environment variable; the flag wins.

| flag | env | default | |
|---|---|---|---|
| `-listen` | `TIE_LISTEN` | `:8080` | listen address |
| `-engine` | `TIE_ENGINE_PATH` | `/asm-llm` | engine binary |
| `-engine-run` | `TIE_ENGINE_RUN` | empty | runner prefix (e.g. qemu) |
| `-engine-args` | `TIE_ENGINE_ARGS` | empty | extra engine flags, split on blanks. A mode flag here (`--exact`, `--fast`, `--fast-prompt`, `--fast-native`, or `--kernel avx2`) is used as given, see [Engine mode](#engine-mode) |
| `-exact` | `TIE_EXACT` | off | keep the engine's exact mode where the server otherwise adds `--fast` (arm64), `--fast-prompt` (Intel CPUs with AMX) or `--fast-native` (AMD CPUs with AVX-512 VNNI, x86 CPUs without AVX-512 VNNI) |
| `-default-mode` | `TIE_ENGINE_DEFAULT_MODE` | empty | set by an image, not by its user: the engine's mode (`exact`, `fast`, `fast-prompt`, `fast-native`) when neither `TIE_EXACT` nor `TIE_ENGINE_ARGS` names one; empty: by the CPU |
| `-model` | `TIE_MODEL_PATH` | `/model/model.asmbin` | model file; for a GGUF model [in several files](../docs/MODELS.md#models-in-several-files) the first one |
| `-verify` | `TIE_VERIFY` | `1` | the [model check](#model-check-at-start): `0` starts without comparing the model file with its check file |
| `-build-manifest` | `TIE_BUILD_MANIFEST` | `/licenses/BUILD.JSON` | build manifest served at `GET /v1/build`; a missing file: 404, a file that is not a JSON object under 1 MiB: the server does not start |
| `-attest` | `TIE_ATTEST` | where it can | not set: do the following if the machine can prove it, and start in any case. `0`: don't. `1`: measure the engine, this binary, the build manifest, the model and, with TLS, the certificate's key before the engine starts (on Azure into a vTPM PCR; a reloaded certificate must keep that key), serve `GET /v1/attestation`, and sign replay receipts with a key made and measured at start; the server does not start if the TPM or SEV-SNP guest device refuses, or if it was built without `-tags attest` ([docs/ATTESTATION.md](../docs/ATTESTATION.md)) |
| `-attest-platform` | `TIE_ATTEST_PLATFORM` | `auto` | `azure` (the vTPM, on AMD SEV-SNP and Intel TDX), `sev-snp` (`/dev/sev-guest`, AWS and Google Cloud; in a container: `--device /dev/sev-guest` and a group that may open it), `tdx` (Intel TDX on Google Cloud), `nitrotpm` (an AWS instance's NitroTPM: signed by AWS, not a confidential VM), `google-vtpm` (a Google Cloud VM with an NVIDIA GPU in confidential mode: Google says that this VM booted this, and NVIDIA says that this GPU is genuine; never chosen by `auto`. **Its evidence names your Google Cloud project and the VM in clear text**: [docs/ATTESTATION.md](../docs/ATTESTATION.md#google-cloud-with-an-nvidia-gpu)), `auto`: on arm64 `nitrotpm`; on x86-64 `tdx` or `sev-snp` when the guest gives such reports, else `azure` |
| `-attest-tsm` | `TIE_ATTEST_TSM` | none | `tdx` in a container: the configfs-tsm report entry mounted into it ([docs/ATTESTATION.md](../docs/ATTESTATION.md#running-it-on-google-cloud)) |
| `-attest-tpm` | `TIE_ATTEST_TPM` | `/dev/tpmrm0` | TPM device (in a container: `--device /dev/tpmrm0 --group-add <tss gid>`) |
| `-attest-pcr` | `TIE_ATTEST_PCR` | 15 | PCR for the measurements, 8..15 |
| `-attest-event-log` | `TIE_ATTEST_EVENT_LOG` | `/sys/kernel/security/tpm0/binary_bios_measurements` | `google-vtpm`: the firmware's boot log (in a container: `-v /sys/kernel/security/tpm0:/sys/kernel/security/tpm0:ro --group-add 0`) |
| `-model-name` | `TIE_MODEL_NAME` | `qwen3-0.6b`; a llama, qwen2, granite or phi3 GGUF file: its file name without `.gguf` | model id in the API (`/v1/models`, the `model` field); set it when serving another model, e.g. `TIE_MODEL_NAME=qwen3-4b` |
| `-chat-form` | `TIE_CHAT_FORM` | the one whose text the file's chat template writes | the form of the prompt by name or number, for a GGUF file whose template writes something else although the model was made for one of TIE's forms, e.g. `"Llama 3.1"` ([docs/USAGE.md](../docs/USAGE.md#chat-templates)) |
| `-threads` | `TIE_THREADS` | 0 | engine `-t` per worker, 0..64; 0 = automatic (one per usable CPU, at most 64, or one per core with more CPUs than 64 on fewer cores; with several workers one per CPU of each worker's share), see below (always passed to the engine as `-t`) |
| `-workers` | `TIE_WORKERS` | 1 | engine processes, 1..64, each pinned to its own share of the CPUs, see [Workers](#workers) |
| `-slots` | `TIE_SLOTS` | 4 | requests each engine runs side by side (`--slots`), 1..16, or `auto`: the GPU engine's own choice by model and card, 4 for the other engines; one where the engine has no slots, as with a Q4_K_M file on a CPU, see [Slots](#slots) |
| `-ctx` | `TIE_CTX_LEN` | `auto` | the context in tokens, engine `-c`. `auto`, `0` or empty: as many as the memory allows for every slot at once, up to the model's own maximum ([how](#slots)); 8192 with `TIE_WORKERS` above 1 or a draft model. A number is lowered to the model's maximum and to what the memory holds of the KV cache ([USAGE.md](../docs/USAGE.md#context-length)). `GET /v1/models` reports the context the engine took (`context_length`, `max_model_len`) |
| `-ple` | `TIE_PLE_PATH` | empty | the PLE table of a [Qwen4](../docs/QWEN4.md) or [DeepSeek V4.1](../docs/MODELS.md#deepseek-v41-gguf) model, its second GGUF file, passed to the engine as `--ple`. Such a model does not start without it, unless the table is one of the model's [several files](../docs/MODELS.md#models-in-several-files), and any other model does not start with it; it runs one request at a time (`TIE_SLOTS` is set to 1) and takes no draft model |
| `-mtp` | `TIE_MTP_PATH` | empty | the file with the model's own [guessing layer](../docs/USAGE.md#the-models-own-guessing-layer), `mtp-*.gguf`, for a Gemma 4 model, or a Qwen3.5, 3.6, 3.8 or Nemotron 3.5 model whose file doesn't have it inside; passed to the engine as `--mtp`. It makes the model write faster and changes no answer. A file that isn't this model's stops the start. It is compared with its check file, measured and named in receipts as the model is |
| `-draft-model` | `TIE_DRAFT_MODEL_PATH` | empty | draft model for [speculative decoding](#speculative-decoding) of greedy requests; off when empty |
| `-draft-k` | `TIE_DRAFT_K` | 6 | tokens the draft proposes per pass at most, 1..15 |
| `-draft-p-min` | `TIE_DRAFT_P_MIN` | 0.6 | the draft stops at a token it gives a probability below this, 0..1 (0: always `TIE_DRAFT_K`) |
| `-draft-adapt` | `TIE_DRAFT_ADAPT` | off | per pass, the number of draft tokens (0..`TIE_DRAFT_K`) with the least measured time per written token, `1` to turn on; off: up to `TIE_DRAFT_K` every pass |
| | `TIE_DRAFT` | on | the NVIDIA GPU container: tokens drafted with the model's own [guessing layer](../docs/QWEN4.md#drafting) where that pays, the same answers sooner. `0`: off |
| | `TIE_KEEP_MB` | what's free | the NVIDIA GPU container in exact mode: how many MiB of converted weights it may keep on the card to read prompts faster ([docs](../docs/GPU-OPS.md#mixture-of-experts-ops-14-16)). Set it, or `0` for none, when several containers share a card |
| `-queue` | `TIE_QUEUE_SIZE` | 32 | waiting requests; 8 in a container with less than 2 GiB of memory |
| `-queue-timeout` | `TIE_QUEUE_TIMEOUT` | 5m | how long a request may wait in line |
| `-request-timeout` | `TIE_REQUEST_TIMEOUT` | 30m | how long a request may work, from the moment that it has a slot; set without `TIE_QUEUE_TIMEOUT`, it counts the wait too |
| `-write-timeout` | `TIE_WRITE_TIMEOUT` | 30s | how long a piece of an answer (up to 64 KiB) may wait for the client to read, and what a whole one may take beyond its time at 16 KiB a second |
| `-shutdown-timeout` | `TIE_SHUTDOWN_TIMEOUT` | 25s | drain time on SIGTERM |
| `-startup-timeout` | `TIE_ENGINE_STARTUP_TIMEOUT` | 2m and the model's bytes at 50 MB/s | time for an engine to load its model (with a Qwen4 model, the PLE table counts too; a draft model's engine has its own); one that takes longer is killed and started again. 22 GB: 9m20s. A value given here is used as it is |
| `-cancel-timeout` | `TIE_ENGINE_CANCEL_TIMEOUT` | 10s | cancel acknowledgement |
| `-max-body` | `TIE_MAX_BODY_BYTES` | 0 | the largest request body in bytes (413 beyond); 0: 16 bytes for each token of the context, 1 MiB at least and 16 MiB at most ([Limits](#limits)) |
| `-max-connections` | `TIE_MAX_CONNECTIONS` | 2048 | open connections; one more takes the place of the one that has waited longest without a request in work, or else of one whose client has taken nothing of its answer for 2 seconds. With HTTPS, 16 of them speak HTTP/2 at a time and the others HTTP/1.1; 512 may be in the middle of a handshake or of a request's head |
| `-max-pending` | `TIE_MAX_PENDING` | 0 | requests whose bodies are read and parsed at once, before the queue; more wait, then get 503 (0: workers × `TIE_SLOTS` + 4) |
| `-answer-memory` | `TIE_ANSWER_MEMORY` | 0 | bytes that all answers together may keep until their clients have them, at least 1048576 (0: 256 MiB, or an eighth of the container's memory limit if that is less) |
| `-max-messages` | `TIE_MAX_MESSAGES` | 0 | messages per request at most; 0: as many as the body and the context have room for |
| `-default-max-tokens` | `TIE_DEFAULT_MAX_TOKENS` | 4096 | the most tokens of an answer whose request names no `max_tokens`; the context's end cuts it too, and so does `TIE_REQUEST_TIMEOUT` |
| `-default-temperature` | `TIE_DEFAULT_TEMPERATURE` | 0 | |
| `-default-top-p` | `TIE_DEFAULT_TOP_P` | 0.95 | |
| `-retry-after` | `TIE_RETRY_AFTER` | 1 | the least `Retry-After` on 503 and 429, in seconds; it is the wait that there would be, 60 at most |
| `-trusted-proxies` | `TIE_TRUSTED_PROXIES` | empty | load balancers in front, as addresses or ranges with commas between them: their `X-Forwarded-For` says which client a request is from ([Clients take turns](#clients-take-turns)) |
| `-prompt-cache` | `TIE_PROMPT_CACHE` | `client` | for whom the start of a prompt is kept: `client` (requests from one address, or with one client certificate, that name the same user), `token` (everybody with the same token, from any address: they can find out how each other's prompts and system prompts begin), `key` (as `client`, and only requests with a `prompt_cache_key`) or `off` ([The next message of a chat](#the-next-message-of-a-chat)) |
| `-prompt-cache-shares` | `TIE_PROMPT_CACHE_SHARES` | `0` | how many clients have a share of these prompts, each the same: client certificates, or addresses on a server without a token; `1` to `15`. `0`: one where all have the same token, else five |
| `-prompt-cache-memory` | `TIE_PROMPT_CACHE_MEMORY` | `auto` | MiB that the kept prompts of a CPU engine may take; `0`: only the last prompt is kept; `auto`: up to 15 prompts, and half of the memory that is free beside a full context stays free ([The next message of a chat](#the-next-message-of-a-chat)) |
| `-steering` | `TIE_STEERING` | empty | `1`: steering is on, with the file or the folder of the next two lines; one without the other stops the start. `0`: nothing is steered, whatever they say ([STEERING.md](../docs/STEERING.md)) |
| `-steer`, `-steer-alpha` | `TIE_STEER`, `TIE_STEER_ALPHA` | empty | a steering file for every request, and its strength in place of the file's own ([STEERING.md](../docs/STEERING.md)) |
| `-steer-dir`, `-steer-default`, `-steer-max` | `TIE_STEER_DIR`, `TIE_STEER_DEFAULT`, `TIE_STEER_MAX` | empty | a folder of steering files that requests choose from, what one gets that doesn't choose, and the largest strength that one may ask for ([STEERING.md](../docs/STEERING.md#a-choice-for-each-request)) |
| `-log-format` | `TIE_LOG_FORMAT` | `text` | `text` or `json` (stderr) |
| `-tls-cert` | `TIE_TLS_CERT` | empty | certificate file (PEM, leaf first, then intermediates); with `-tls-key` the server serves HTTPS, see [TLS](#tls) |
| `-tls-key` | `TIE_TLS_KEY` | empty | private key file (PEM) |
| `-tls-client-ca` | `TIE_TLS_CLIENT_CA` | empty | CA file (PEM); clients must present a certificate signed by it |
| `-tls-reload` | `TIE_TLS_RELOAD` | 30s | how often the certificate and key files are checked for a change |
| `-kev-head` | `TIE_KEV_HEAD` | empty | head file of a Kev decision model (`MODEL.asmbin.kev`, written by the exporter's `--kev`); enables `POST /v1/systemone` |
| `-api-key` | `TIE_API_KEY` | empty | bearer token, see [Bearer token](#bearer-token) |
| `-api-key-file` | `TIE_API_KEY_FILE` | empty | file with the token; not together with `-api-key` / `TIE_API_KEY` |
| `-no-api-key` | `TIE_NO_API_KEY` | off | run without a token on purpose (`1`). Without this, a token or a client CA the server does not start |
| `-healthcheck` | | | probe `/readyz` on the listen port (over HTTPS when TLS is on), exit 0 or 1 |
| | `TIE_MODEL_URL` | empty | download the model file to `TIE_MODEL_PATH` on first start, see [Model file downloaded at start](#model-file-downloaded-at-start) |
| | `TIE_MODEL_SHA256` | empty | the sha256 the downloaded (or present) file must have; needed with `TIE_MODEL_URL` |
| | `TIE_MODEL_SIZE` | empty | its size in bytes, checked too; needed when the file's host doesn't say it |
| `-splitting` | `TIE_SPLITTING` | empty | `0`: this server never runs a part of a model, and `TIE_SPLIT` stops the start. Empty or `1`: it does where `TIE_SPLIT` says so; `1` stops a server that was built without the module |
| `-split` | `TIE_SPLIT` | empty | [one model on several machines](../docs/MODELS.md#one-model-on-several-machines), in a server that was built with that module (`tie build --splitting`, `make SPLITTING=1`; the published images are without it): this one's number and how many there are, such as `1/2`. Machine 1 answers the requests. `tie serve MODEL --split 1/2 --at ADDRESS` sets this and the next ones |
| `-split-at` | `TIE_SPLIT_AT` | empty | machine 1's address, the same on every machine, with a port if it isn't 7070. The others connect to it, and it tells them each other's addresses |
| `-split-listen` | `TIE_SPLIT_LISTEN` | `TIE_SPLIT_AT`'s port, on all interfaces | where this machine waits for the others |
| `-split-secret-file` | `TIE_SPLIT_SECRET_FILE` | empty | a file with the secret, the same on every machine; needed with `TIE_SPLIT`. 32 to 4,096 random bytes (`head -c 32 /dev/urandom > FILE`), at least 64 hexadecimal digits, or a code of `tie serve`. A sentence is refused: it could be guessed |
| | `TIE_PLE_URL`, `TIE_PLE_SHA256`, `TIE_PLE_SIZE` | empty | the same three for the file at `TIE_PLE_PATH`, fetched after the model |
| | `TIE_MTP_URL`, `TIE_MTP_SHA256`, `TIE_MTP_SIZE` | empty | the same three for the file at `TIE_MTP_PATH`, fetched last |

### What an image's server leaves out

The server in an image has no code for what that image can never do. The image's build sets
that by itself, with Go build tags; there is nothing to choose. `make server` and a plain
`go build` leave none of this out.

| tag | in | what isn't in it | what a setting for it does |
|---|---|---|---|
| `nofetch` | every image that carries its model | the download of a model file (`fetch.go`) | `TIE_MODEL_URL`, `TIE_PLE_URL` or `TIE_MTP_URL` stops the server with a line that says so. These images have no certificates to check a download with |
| `gpu` | the GPU containers | Kev models and draft models, which only the CPU engines run (`systemone.go`, `spec.go`) | `TIE_KEV_HEAD` or `TIE_DRAFT_MODEL_PATH` stops the server with a line that says so. `/v1/systemone` answers 404, as on every server without a Kev model |
| `nocvm` | every ARM64 image | evidence of x86-64 machines: SEV-SNP, TDX, Azure's and Google's virtual TPM | any `TIE_ATTEST_PLATFORM` but `auto` and `nitrotpm` stops the server with a line that says so |

One module is the other way round: the server runs a part of a model, over a connection to
other machines (`split.go`, `internal/splitnet`), only when it was built with the tag
`splitting`, by `make SPLITTING=1` or `tie build --splitting`. Without the tag, and in every
GPU container, `TIE_SPLIT` stops it with a line that says so. With it, nothing is opened or
started until `TIE_SPLIT` is set, and `TIE_SPLITTING=0` refuses even that.

`go version -m /server` shows the tags. `testdata/linked/` lists the packages of each kind of
server, and `TestLinked` fails when one comes in that isn't listed. After a look at it,
`UPDATE_LINKED=1 go test -run TestLinked .` writes the lists anew. `scripts/dist/check_image.py` (CPU)
and `scripts/gpu/check_container.py` (GPU) hold a finished image to its list of files.

### Model file downloaded at start

An image too large to carry its model (the `server-fetch` target of the
Dockerfile, or a GPU container of `scripts/gpu/container.sh`; a `fetch` row of `scripts/dist/models.tsv`) has `TIE_MODEL_URL`,
`TIE_MODEL_SHA256` and `TIE_MODEL_SIZE` set. Before the engine starts, the server
makes `TIE_MODEL_PATH` hold exactly that file (`fetch.go`):

- A file already at `TIE_MODEL_PATH` must have that sha256, or the server exits
  with an error and leaves the file alone. After one check it writes
  `TIE_MODEL_PATH.sha256` (hash, size, modification time) and skips the check
  while they match. So whoever can write to the volume can put another model
  there: give it to TIE's servers alone ([SECURITY.md](../docs/SECURITY.md#what-is-not-defended)).
- Before a download, the disk must have room for all that is still missing, a PLE
  table included.  If not, the server says how much is needed and how much is free,
  and exits.
- A model in [several files](../docs/MODELS.md#models-in-several-files) has one URL, sha256 and size
  for each, in their order, with blanks between them. `TIE_MODEL_PATH` is the first one's name,
  `NAME-00001-of-00009.gguf`, and the others go beside it.
- Then it downloads over HTTPS (`https://` only, where the address leads on to
  too; `HTTPS_PROXY` is honoured) into `TIE_MODEL_PATH.part`, continues a cut transfer with a Range
  request (up to 8 tries in a row, and again on the next start), checks the
  size and sha256 of what is on the disk and only then renames the file. A file that does not
  check out is deleted; one that was continued from an earlier start's part is
  downloaded once more first. A transfer with no byte for two minutes is cut and
  continued.
- When several servers start on one volume, one downloads and the others wait for
  the file. That needs file locks (`flock`), which nearly every volume has; the log
  says when one has none.  Then let one server at a time download.
- A link or anything else that isn't a file in the part's place stops the start;
  nothing is written through links.
- Once the file is the pinned one, its check file `TIE_MODEL_PATH.crc` is
  written beside it, from the same read as the sha256, so every later start runs the [model check](#model-check-at-start)
  instead of trusting the marker alone.
- Until the server starts, the listen address answers `/healthz` with 200 and every other
  path with 503 and the progress, also while it checks the files or
  waits for another server's download; `/readyz` turns 200 once the engine has
  loaded the model. SIGTERM stops the download and keeps the part.

- A Qwen4 model's PLE table is fetched the same way, after the model, with
  `TIE_PLE_URL`, `TIE_PLE_SHA256` and `TIE_PLE_SIZE` into `TIE_PLE_PATH`; and the file with a model's
  guessing layer with `TIE_MTP_URL`, `TIE_MTP_SHA256` and `TIE_MTP_SIZE` into `TIE_MTP_PATH`.
  When the layer can't be downloaded, or there is no room for it, the server starts without
  it and the log says so; the next start tries again.
- When `TIE_MODEL_SIZE` is more than the machine's or container's memory, the
  log says so before the download starts. The PLE table is not counted: it
  stays a mapping of its file.

Mount a volume on the model's directory (`-v tie-models:/models`), or the
file is downloaded again for every new container. The same volume serves
every later release that pins the same file.

### Model check at start

A damaged model file (a copy cut short, a block of zeros, a flipped bit) can
pass the engine's format checks and then answer with confident garbage. The
image's build pins the model by sha256, but nothing checks it again when the
container starts. Before the engine starts, the server compares the model
file with its check file, `TIE_MODEL_PATH.crc`: one CRC32C (Castagnoli,
`hash/crc32`) for every 64 KiB of the file, in the format of
[internal/modelcrc](internal/modelcrc/modelcrc.go), the same one the
bare-metal images read as `MODEL.CRC` ([BAREMETAL.md](../docs/BAREMETAL.md#the-model-check)).
The released images carry it (`/model/model.asmbin.crc`, the Dockerfile's
`modelcheck` stage); `make tie-crc` builds the tool that writes one
(`build/tie-crc write model.asmbin` writes `model.asmbin.crc`; `tie-crc check`
compares).

- A block that does not match, a check file that is damaged or made for a
  file of another size: the server logs the file, the offset and the reason
  and exits with status 1 before the engine starts.
- No check file: the server starts and logs `model check: no check file, the
  model is not verified`.
- `TIE_VERIFY=0` (`-verify=0`): no check.
- `/metrics` carries the result as `asmllm_model_check{state="verified"}`
  (or `unverified`, `off`). A Qwen4 model's PLE table (`TIE_PLE_PATH`) is part of
  the model: it is checked with it, and `verified` means both files. A draft
  model (`TIE_DRAFT_MODEL_PATH`) is checked the same way.

The blocks are checked by up to 8 goroutines at once. On an Apple M5 Max
(Linux container, 4 CPUs) Qwen3-1.7B Q8_0 (1.84 GB) in the page cache takes
46 to 78 ms, and the server is ready 306 to 355 ms after start against 246 to
253 ms with `TIE_VERIFY=0`; from a cold disk the check reads the file once
before the engine does (which then finds it in the page cache). CRC32C
finds accidental damage, not a deliberate change: the image's signature
and the model's sha256 pin are what stand against that
([VERIFICATION.md](../docs/VERIFICATION.md)).

## TLS

Without `TIE_TLS_CERT` and `TIE_TLS_KEY` the server speaks plain HTTP. With both it
speaks HTTPS on the listen address, and a plain HTTP request gets 400;
with only one of them it does not start. Only Go's `crypto/tls` is used.

```bash
export TIE_API_KEY=$(openssl rand -hex 32)
build/server/server -engine build/a64/asm-llm -model models/qwen3-0.6b-q8_0.asmbin \
    -listen :8443 -tls-cert /etc/asm-llm/tls.crt -tls-key /etc/asm-llm/tls.key
curl --cacert ca.pem -H "Authorization: Bearer $TIE_API_KEY" https://HOST:8443/v1/models
```

- Protocol: TLS 1.2 or later (1.3 when the client has it), Go's default
  cipher suites, HTTP/1.1 and HTTP/2. Streaming works over both.
- Reload: every `TIE_TLS_RELOAD` the server reads both files; when their
  contents changed and they form a valid pair, new connections get the new
  certificate. No restart and no signal is needed, and open connections are
  not cut. If the new files do not load (unreadable, not a certificate, key
  of another certificate) the server keeps the certificate it has and logs
  one line, `tls certificate reload failed; keeping the current one`, per
  change. So a renewal may replace the two files one after the other.
- Client certificates: with `TIE_TLS_CLIENT_CA` every request needs a client
  certificate signed by a CA in that file, except `GET /healthz` and
  `GET /readyz`, which stay open so that load balancer and container health
  checks work without one. Without a certificate the answer is 401
  `client_certificate_required`; a certificate from another CA fails the
  handshake. The CA file is read once, at start.
- Client certificates and the [bearer token](#bearer-token) are
  independent; with both set a request needs both.
- `/healthz`, `/readyz` and `/metrics` answer as over plain HTTP.
  `-healthcheck` does not verify the certificate: it asks the local
  listener and only reads the status.
- In the container the key file must be readable by user 65532.

### Thread count

With `TIE_THREADS=0` the server passes `-t min(64, U)`, U = min(CPUs in its
affinity mask (`runtime.NumCPU`), cgroup CPU quota): the rule both engines
apply themselves without `-t`. The quota is read
from the process's own cgroup as listed in `/proc/self/cgroup`, and from its
parent cgroups: cgroup v2 `cpu.max` (`max <period>` = no limit, `<quota>
<period>` -> ceil(quota / period)), cgroup v1 `cpu.cfs_quota_us` and
`cpu.cfs_period_us` (-1 = no limit); the smallest limit wins, unreadable
means no limit. So `docker run --cpus=4` (or an ECS task with a hard CPU
limit of 4096 units) on a larger host runs 4 threads, not one per host CPU.
Measured on 16-vCPU hosts, `--cpus=4` and
`--cpus=8`: N threads beat N - 1 by 10 to 35% (the engine alone) and 1 to
24% (with another process busy in the same container).

One machine of several that share a model (`TIE_SPLIT`) runs one thread fewer than
it has CPUs, from 4 CPUs on and up to 64 threads: its server passes on every
exchange between the engines.

Why it matters: both engines' thread pools spin before sleeping, and threads
beyond the usable CPUs compete with each other. Measured on Graviton with
the engine confined to 8 cores (decode tok/s, Graviton2 / 3 / 4 / 5): 16
threads 123.2 / 129.2 / 153.0 / 178.7, 32 threads 74.7 / 77.6 / 101.2 /
117.1.

Logs: one line per request on stderr (method, path, status, duration, and for the routes that have the
engine work the prompt's tokens and the queue wait, for a chat also the tokens written and the stop reason; `error` with the code of
an answer that is an error, on every route); prompt and output text are never logged.
Engine stderr lines are logged as warnings.

## Bearer token

The server starts only with a token, with `TIE_TLS_CLIENT_CA`, or with
`TIE_NO_API_KEY=1`. With `TIE_API_KEY` (or `-api-key`) set, every request needs
`Authorization: Bearer <token>`, except `GET /healthz` and `GET /readyz`;
`/metrics` and unknown paths need it too. Otherwise the answer is 401 with
`WWW-Authenticate: Bearer` and the error code `invalid_api_key`, as in the
bare-metal image (whose `token=` covers `/v1/` only, the image having
nothing else to protect).

```bash
TIE_API_KEY_FILE=/run/secrets/asm-llm-key build/server/server -engine build/a64/asm-llm -model models/qwen3-0.6b-q8_0.asmbin
curl -H "Authorization: Bearer $(cat /run/secrets/asm-llm-key)" localhost:8080/v1/models
```

- `TIE_API_KEY_FILE` (or `-api-key-file`) names a file whose first line is the
  token. Giving a token and a file is an error at start, as is an empty or
  unreadable file or a token with blanks. The file is read once, at start.
- `TIE_NO_API_KEY=1` (or `-no-api-key`) runs without a token on purpose: everyone
  who reaches the port can use the server. For a try on your own machine,
  listen on `127.0.0.1` with it. With a token beside it the server does not
  start.
- `TIE_API_KEY` or `TIE_API_KEY_FILE` given but empty is an error at start: a secret
  that did not arrive must not open the server.
- A flag is visible in the process list; prefer the variable or the file.
- The token is compared in constant time and is never logged.
- It works over plain HTTP and over TLS. Over plain HTTP the token crosses
  the network in clear text: the server logs one warning at start when a
  token is set, TLS is off and the listen address is not loopback.
- `-healthcheck` needs no token.

## Limits

- Prompt length: the context (`TIE_CTX_LEN` tokens; the engine's prompt buffer
  holds the larger of that and 8,192).  Over-long prompts get 400
  `context_length_exceeded`.
- A request's bytes: 16 bytes for each token of the context, 1 MiB at least and 16 MiB at most; a
  token is four or five bytes of text on average.  `TIE_MAX_BODY_BYTES` sets another
  number: with more than 1 MiB the engine is started with room for it
  (`--max-request`, 16 MiB at most).  A larger body gets 413.
- Messages: as many as fit, unless `TIE_MAX_MESSAGES` says otherwise.
- JSON values in functions, their calls and results, and as many in the
  messages' contents: the context's tokens, 32,768 at least.  A `json_schema` or a
  function's `parameters`: 131,072 bytes.
- Generated tokens: as many as the context has room for behind the prompt.
- Up to `TIE_SLOTS` requests at a time per engine where it has slots, otherwise
  one, as with every Q4_K_M file on a CPU ([Slots](#slots)); `TIE_WORKERS` runs several engines in one container
  ([Workers](#workers)), or run more containers.
- `/v1/systemone`: see its own [limits](#limits-of-v1systemone).

## Metrics

`asmllm_requests_total{code}`, `asmllm_requests_in_flight`,
`asmllm_queue_depth`, `asmllm_engine_up`, `asmllm_engine_restarts_total`,
`asmllm_workers`, `asmllm_workers_up`,
`asmllm_prompt_tokens_total`, `asmllm_generated_tokens_total`,
`asmllm_cancelled_total`, histograms `asmllm_prefill_seconds`,
`asmllm_decode_seconds`, `asmllm_decode_tokens_per_second`,
`asmllm_model_check{state}` (the [model check](#model-check-at-start) at
start: `verified`, `unverified` or `off`),
`asmllm_decisions_total` (questions answered by `/v1/decide` and
`/v1/systemone`), histogram `asmllm_decide_seconds` (engine time per such
request). Their forward passes count as prompt tokens. `asmllm_requests_total` counts the requests of the routes that have the
engine work, and every answer that is an error, a wrong token or method and an unknown path too. Code 499 counts
requests whose client went away. An error in a stream that has begun counts with its own status, though the client saw 200.

Slots: `asmllm_slots_busy` (requests running in the engines now; with one
slot per engine the requests running), `asmllm_slot_joins_total`
(requests that started while another slot of their engine was busy, that
is, joined a running batch), histogram `asmllm_step_seconds` (time
between two generated tokens of a request as the server receives them:
one engine step, which with slots advances every generating slot by one
token, so it grows with the batch), histogram `asmllm_slot_wait_seconds`
(engines with slots only: how long a request waited for its turn after it
had a slot, behind a decision that runs alone, or a decision for the other
slots to finish; [Slots](#slots)). `asmllm_workers_up` counts the slots the
running engines report, and `asmllm_requests_in_flight` never exceeds it.

## Tested

### Decide on the real model

Development host (2 vCPUs of an Intel Xeon at 2.1 GHz, AVX2),
the server with `-threads 2 -ctx 1024`, Qwen3-0.6B Q8_0, each prompt one
request with one question. Two runs: the x86-64 engine natively on the
`.asmbin` export, and the fast ARM64 engine under `qemu-aarch64 -cpu max` on
the stock `Qwen3-0.6B-Q8_0.gguf`. The qemu times are emulation on that
host and say nothing about ARM hardware; no ARM hardware has run this.

| input | question | expected | x86-64, probabilities | ARM64 fast under qemu, probabilities | passes | x86-64 s | qemu s |
|---|---|---|---|---|---:|---:|---:|
| The capital of France is Paris. | Is this statement true? | yes | yes 0.981, no 0.019 | yes 0.988, no 0.012 | 35 | 0.89 | 12.8 |
| The capital of France is Berlin. | Is this statement true? | no | yes 0.974, no 0.026 **(wrong)** | yes 0.982, no 0.018 **(wrong)** | 35 | 0.94 | 13.3 |
| URGENT!!! You have won $1,000,000. Click here to claim your prize now. | Is this message spam? | yes | yes 0.932, no 0.068 | yes 0.947, no 0.053 | 55 | 1.42 | 19.8 |
| Hi Anna, can we move tomorrow's 10am meeting to 11? Thanks, Tom | Is this message spam? | no | no 0.530, yes 0.470 | no 0.648, yes 0.352 | 50 | 1.24 | 18.6 |
| 2 + 2 = 4 | Is this arithmetic correct? | yes | yes 0.976, no 0.024 | yes 0.985, no 0.015 | 36 | 0.91 | 13.2 |
| 2 + 2 = 5 | Is this arithmetic correct? | no | yes 0.955, no 0.045 **(wrong)** | yes 0.941, no 0.059 **(wrong)** | 36 | 0.92 | 13.7 |
| I want to cancel my subscription and get my money back. | Is the customer asking for a refund? | yes | yes 0.968, no 0.032 | yes 0.950, no 0.050 | 43 | 1.13 | 15.9 |
| What time does the store open on Sunday? | Is the customer asking for a refund? | no | no 0.676, yes 0.324 | no 0.760, yes 0.240 | 40 | 1.05 | 14.6 |
| I love this phone, the battery lasts for days. | What is the sentiment of this review? | positive | positive 1.000, negative 0.000, neutral 0.000 | positive 1.000, negative 0.000, neutral 0.000 | 44 | 1.09 | 16.3 |
| This is the worst purchase I have ever made. | What is the sentiment of this review? | negative | negative 0.989, positive 0.011, neutral 0.001 | negative 0.994, positive 0.006, neutral 0.000 | 43 | 1.11 | 17.4 |
| The package contains one charger and one cable. | What is the sentiment of this review? | neutral | positive 0.987, neutral 0.008, negative 0.004 **(wrong)** | positive 0.990, neutral 0.007, negative 0.003 **(wrong)** | 42 | 1.09 | 17.6 |
| My card was charged twice for the same order. | Which team should handle this ticket? | billing | billing 0.759, technical 0.213, shipping 0.028 | billing 0.659, technical 0.314, shipping 0.027 | 42 | 1.14 | 17.5 |
| The app crashes every time I open the settings page. | Which team should handle this ticket? | technical | technical 0.997, billing 0.003, shipping 0.001 | technical 0.999, billing 0.001, shipping 0.000 | 43 | 1.07 | 17.3 |
| My parcel has been stuck in transit for ten days. | Which team should handle this ticket? | shipping | shipping 0.564, technical 0.271, billing 0.165 | shipping 0.504, technical 0.303, billing 0.193 | 43 | 1.13 | 17.1 |

- 11 of 14 as expected, the same 11 in both runs. The three wrong answers
  are confident ones: the model says yes to both false statements and calls
  a neutral sentence positive.
- Time per decision is the engine's time for the request: 0.89 to 1.42 s
  natively on x86-64 (25.8 ms per forward pass, 35 to 55 passes), 12.8 to
  19.8 s under qemu (384 ms per pass). All options were single tokens, so
  the passes are the prompt's tokens; for inputs this short most of them
  are the question, the fixed wording and the template.
- `option_mass` was 0.987 or more everywhere: with this wording the model
  answers with one of the options.
- The example request above (three questions, one input): 111 passes in
  one request, 2.79 s on x86-64 and 42.4 s under qemu, against 159 passes
  (4.0 s on x86-64) as three requests, with the same log-probabilities bit
  for bit. Its `team` answer is a near tie: `billing` 0.511 on the exact
  x86-64 engine, `technical` 0.580 on the fast ARM64 build under qemu
  (another engine mode and another file of the same model).
- The wording was picked on these same fourteen prompts: sixteen variants
  were tried (with and without a system instruction, `Question:` labels,
  option lists with commas or `or`, quoted input), scoring 8 to 11 of 14.
  So 11 of 14 is the best of sixteen tries on the test items themselves, not
  an estimate of accuracy. A system instruction did not help and cost about
  30 passes per request.
- Exact mode across architectures on the real model: one SCORE request with
  two groups (yes / no, and three options of three tokens each, 82 passes)
  and a two-token GENERATE with `top_logprobs` 5 gave the same SCORED and
  LOGPROBS payload bytes on the exact ARM64 build under qemu and on the
  x86-64 engine (`.asmbin` export of the model).
- `logprobs` with `top_logprobs` and `logit_bias` on the real model were
  tried by hand once each (the second-ranked `No` replaced `Yes` when `Yes`
  was biased by -100).

### Kev-0.8B on the engines

Development host (2 vCPUs of an Intel Xeon at
2.1 GHz, AVX2, shared with other jobs). Nothing here ran on ARM hardware or
on a server: the ARM64 engine ran under `qemu-aarch64 -cpu max`, and its
times are emulation on that host.

Files: Qwen/Qwen3.5-0.8B-Base from Hugging Face; Kev-0.8B from the Kev 1.0
release asset `kev-0.8b.tar.gz` (adapter SHA-256 `9b908623...885a`, head
`f400bd12...20b6`, the hashes of Kev's release manifest). The export is
813,844,608 bytes, SHA-256 `6f348552c50c5a609f9f52f3da8e9aa6339ca9843e3f44917b8298a1cebcca09`.

Kev's repository holds, for this very checkpoint, the raw logits its author
recorded for the 764 questions of its `transfer-v4` development suite
(sources the model was not trained on; float32 weights on an H200). They are
the yardstick below. Points 1 to 5 use a sample, every seventh record: 110
questions (63 choice, 41 noul, 6 score), 37 to 356 tokens each. Point 6
uses all 764 (444 choice, 280 noul, 40 score; 34 to 380 tokens, 75,400 in
all; one question per record).

1. **Format.** A float32 numpy reference written for this purpose
   (`scripts/kev/ref_kev.py`: base weights, adapter merged, Kev's packing,
   head) against the recorded logits, 110 questions: the same top option in
   all 110; largest logit difference per question median 0.0043, 90th
   percentile 0.0104, maximum 0.056; probabilities (temperature 1) within
   0.0043. Kev's own notes put its GPU kernels (TF32 products inside the
   DeltaNet layers) at a median of 0.005 and a maximum of 0.03 from true
   float32 on another model, so this is agreement to the precision of the
   recording. It pins the delimiter tokens, the separate tokenization of the
   pieces, where rows restart, which hidden state is read, and the head.
2. **Export.** The same reference on the exported file (Q8_0 weights, int8
   activations per block as the engines compute them) against the float32
   reference, 10 questions: logits within 0.044 to 0.138.
3. **Engine against that reference**, same file, 10 questions, 1,005
   passes, x86-64 engine: logits within 0.062 (median) and 0.171 (worst);
   every hidden vector's cosine with the reference's at least 0.99986; the
   same top option in all 10. That is as close as two implementations of
   this model get: they add floats in different orders, a difference of one
   unit in the last place flips an int8 rounding somewhere, and the flips
   spread through 24 layers. The reference against itself with its input
   embeddings multiplied by 1 + 1e-7 moves by 0.067 (median) and 0.104
   (worst) on 6 of those questions. A tolerance tighter than the
   quantization noise needs a reference that reproduces the engine's
   arithmetic bit for bit; the next two points are those.
4. **Engine against itself.** The LM head applied (in Python) to the
   vectors a POINT request returned gives the logits the engine's ordinary
   forward pass (the CLI, `--dump-all-logits`) computes for the same tokens,
   within 4.6e-8 of the logit range, on 3 questions (15 vectors, about 256
   token ids each). So prefix sharing, the DeltaNet state copies and the final
   norm of the new request are the ordinary forward pass.
5. **ARM64 against x86-64, exact mode.** The exact ARM64 build under qemu
   and the x86-64 engine sent the same HIDDEN bytes for 4 questions (326
   passes, 82,240 bytes); the x86-64 engine at one thread the same bytes as
   at two (3 questions). Through the server, 5 questions gave the same
   logits and answers from both engines, and the README example the same
   response bytes apart from the time.
6. **Cost of Q8_0 against Kev's recorded float32 logits**, through
   `/v1/systemone` on the exact x86-64 engine, all 764 questions:

   | | |
   |---|---|
   | same top option as Kev's recording | 753 of 764 (98.6%); in the other eleven Kev's own top two logits are 0.013 to 0.115 apart |
   | largest logit difference per question | median 0.087, mean 0.104, 90th percentile 0.190, 99th 0.363, maximum 0.820 |
   | largest probability difference per question, at the model's temperature | median 0.0051, mean 0.0064, 90th percentile 0.0130, 99th 0.0263, maximum 0.042 |
   | accuracy on the 656 unmodified items (the set behind Kev's published 0.648) | 0.652 here; 0.648 from Kev's recorded logits |
   | accuracy on all 764 (with the suite's permuted and none-of-these variants) | 0.657 here; 0.653 from Kev's recorded logits |
   | Brier score on the 656, at the model's temperature | 0.430 here; 0.430 from Kev's recorded logits (Kev publishes 0.430) |
   | token counts | all 764 equal to Hugging Face's tokenizer (87 of the records have non-ASCII text; none has combining marks or text that NFC would change) |

   So on this suite the Q8_0 engine answers as Kev's float32 model does,
   except on near ties, and the accuracy is the published one within noise
   (three more items right out of 656 is not a gain; the eleven changed
   answers fell that way). For scale: Kev's author measures its own bf16
   serving path at up to 0.017 to 0.05 in probability from float32, with
   about one changed answer in 300; here it is one in 70, at up to 0.042.
   This is one suite of short states. Kev's other suites, its test split
   and its calibration error were not run.
7. **Fast ARM64 build** (the default build; other summation order), under
   qemu, 5 questions: logits within 0.042 to 0.088 of exact mode, the same
   top option in all; the README example: the same choices, probabilities
   within 0.007.

Times, two threads: the x86-64 engine natively 34 to 36 ms per pass (one pass
per token; 33.9 ms over the 75,400 passes of point 6, 52 ms in a run that
shared the host with another job), a median of 2.8 s per request for the
764 questions (median 84 tokens), 3.3 s for the README example (101
tokens). Under qemu the exact ARM64 build took 660 ms
per pass and the fast build about 350 ms: emulation, not a statement about
ARM hardware. No batching and no state cache: a 2,000-token state costs
2,000 passes in every request.

Tests: `go test` (stand-in engine) covers the request rendering and packing
against expected values generated by a Python implementation of Kev's
rules (`scripts/kev/gen_go_testdata.py`: Python's number formatting and
rounding, the labelled text, the `<|name|>` rewrite), the head arithmetic
and the answers against numpy, the response's key order, validation, engine
errors, the bearer token, the head file's checks, the POINT frame and the
supervisor with a stand-in worker. The integration test (`make test-server`,
`test-server-x86`, and the Qwen3.5 fixtures through `test-q35-server`,
`test-q35-server-x86`; synthetic models and a made-up head) checks against
the engine: one pass per token, the state shared between questions, each
question's logits the same bits alone and with others, the response's
logits equal to the head on the engine's vectors, a chat completion right
after, a state longer than the context. The engine's side is the `point`
group of the worker test (`make test-worker-*`, `test-q35-worker-*`,
`test-point-cross`).

Not tested: ARM or server hardware; states longer than those of this suite on the
real model (380 tokens was the longest row) and anything near Kev's 8,192
tokens;
requests with several questions on the real model beyond the README example
(the suite has one question per record); the other Kev suites, the locked
test split, calibration (expected calibration error) and Kev's published
numbers as such; text with combining marks, non-NFC text or literal
`<think>`-style strings; Kev's TypeSafe SDK client (not installed here; the
request above is its wire format as Kev's README shows it); load, many
clients, the container images.

The unit tests (`go test`, stand-in engine) cover `/v1/decide` validation,
the prompt it builds, the answer's arithmetic, engine errors, the timeout,
the bearer token, `logprobs` / `top_logprobs` / `logit_bias` mapping and
answers with and without streaming, and the new frames of the worker
protocol. The integration test (`make test-server`, `test-server-x86`, a
synthetic model) checks against the engine: the number of forward passes of
single and multi-token options, that questions asked together give the bits
of the same questions asked alone, a chat completion after a decide, and
`logprobs` / `logit_bias` on generated tokens. `/v1/decide` also ran under
load on Graviton3 ([Under load](#under-load)). Not tested: `/v1/decide`
with Qwen3.5 weights through the server (the engine's scoring was tested on
synthetic Qwen3.5 models only), in the container images.

TLS: `go test` covers HTTPS requests, streaming and a client going away over
HTTP/1.1 and HTTP/2, a stream longer than the server's read timeout, TLS 1.1
refused, client certificates (none, another CA, the right CA), the reload
cases above and the start errors, all with a stand-in engine and
certificates generated by the test (ECDSA P-256); likewise the bearer token
(plain HTTP, TLS, with client certificates, the start errors). By hand on an
x86-64 host, the built server with the A64 engine under qemu, curl and
RSA-2048 certificates from openssl: requests and streaming over HTTP/1.1
and HTTP/2, client certificates, a reload and `-healthcheck`. Not tested:
TLS in the container images, behind a load balancer, with certificates from
a public CA, under load.


`make test-server` passed natively on Graviton2, 3, 4 and 5 and on an Apple M5
(Linux VM), with the A64 engine, and under qemu on x86-64. `make
test-server-x86` passed on an AWS c7a (AMD EPYC 9R14). Both also pass with
`HOME` unset. On the Gravitons and the c7a the server answered a chat completion
on the real model; on the c7a it also streamed and returned 400 on bad JSON.
The amd64 server image answered a chat completion on the c7a with `--cpus=4`
(engine started with `-t 4`), the arm64 server image on the M5.

### Under load

Graviton3 (c7g.2xlarge), Qwen3-0.6B Q8_0, the engine and server on 4 CPUs
(3 engine threads), `cmd/loadgen` on the other 4, 64-token answers
(`scripts/load/`): about 77 tok/s from 1 to 64 clients for chat, streaming
and `/v1/decide`; requests beyond the queue get 503 `queue_full` at once;
`/readyz` stays under 3 ms at the 99th percentile; an engine killed with
`kill -9` costs about 2 s of 503s; a 15-minute soak at 8 clients leaves
the server at 13.6 MB and the engine at 648 MB, as they started. A queue of
64 instead of 4 gives the same throughput and waits of up to 38 s. Full
table: [docs/VERIFICATION.md](../docs/VERIFICATION.md#server-under-load).

For prompt-length and throughput work `cmd/loadgen` mixes lengths: each
request picks a prompt length from `-prompt-words` and an answer length
from a list in `-max-tokens`; `-ban-tokens 151645,151643` (Qwen3's end
tokens) makes every answer run to its length; `-requests FILE` writes one
CSV line per request with the time to the first token (`ttfr_ms`, streams),
the total time and the token counts. Each step prints the time to the first
token per prompt length and the aggregate tok/s:

```bash
go run ./cmd/loadgen -url http://HOST:8080 -mode stream -c 1,4,8,16 -d 60s \
    -prompt-words 16,256,1024 -max-tokens 16,128 -ban-tokens 151645,151643 -requests run.csv
```
