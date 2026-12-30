## Added

- **Tools work with every model that chats.**  New are Qwen2.5, Qwen3-Next, Qwen3-Coder-Next, Ornith 1.5, Gemma 4 E2B and E4B, Granite 3 and 4, Nemotron 3 Nano, Mistral, Llama 3, Phi-4-mini, Inkling 2, SmolLM2 and DeepSeek-R1's distilled models.  A request with `tools` was a 400 there ([docs](docs/TOOLS.md)).
- For Llama 3.0, SmolLM2, DeepSeek-R1's distilled models and ChatML files of other makers, the way to write a call is ours: their makers gave them none.  The arguments fit your schema all the same, but these models choose functions less well.  `GET /v1/models` says which kind a model is, in `tool_format`.
- **On a Mac's GPU, `tools`, `response_format`, `logprobs` and `logit_bias` work.**  They were a 400 there.  In exact mode the answers are the CPU's.

## Fixed

- On a Mac's GPU, files whose template keeps the thoughts of earlier answers (Qwen3.8, Ornith 1.5) are asked in that template.  They were asked in Qwen3.5's.
