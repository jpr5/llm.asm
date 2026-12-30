## Added

- **On a Mac's GPU, Llama 3, Mistral v0.3, SmolLM2, Qwen2.5 and Phi-4-mini run,** in fast and exact mode, and Q5_K_M files of Qwen3 ([docs](docs/METAL.md#llama-qwen25-and-phi)).
- **On a Mac's GPU, Qwen3's mixture of experts runs** (Qwen3-30B-A3B), in fast and exact mode ([docs](docs/METAL.md#qwen35-moe-the-qwen35moe-program)).

## Faster

- **On a Mac's GPU, Qwen3.5 reads prompts 1.5 to 2.5 times as fast** in fast mode ([docs](docs/METAL.md#a-prompt-in-fast-mode-dec-29)).
- **On a Mac's GPU, mixtures of experts write up to 1.6 times and read about 1.2 times as fast** in fast mode, measured with Qwen3.5-35B-A3B ([docs](docs/METAL.md#faster-experts-dec-29)).

## Fixed

- On a Mac's GPU, Qwen3.6's files start in fast mode, and models with a feed-forward of more than 16,384 values (Qwen3-14B and 32B, Qwen3.5-27B, Qwen3.6-27B, Qwen3.8-27B) in exact mode.  They were refused.
