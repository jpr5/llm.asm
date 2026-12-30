## Upgrade notes
- **Nemotron 3.5 Lightning and Nemotron 3 Nano 4B don't start on a Blackwell card in confidential mode.**  No card has run them so.  Lightning started there before.  The other models start as they did.

## Faster
- **Qwen3-4B and Qwen3.5-4B in fast mode on an RTX PRO 4500** (Q4_K_M): Qwen3-4B writes 15% more tokens a second and Qwen3.5-4B 4%, and both read prompts of 4,096 and 8,000 tokens 4 to 9% faster.  Fast mode's answers can
  differ from earlier ones there.  Exact mode's stay the same ([docs](docs/GPU-OPS.md#one-token-on-blackwell)).
- **Nemotron 3.5 Lightning reads long prompts 19% faster and writes 3% faster in fast mode on an RTX PRO 4500** (Q4_0).  The same goes for its answers ([docs](docs/GPU-OPS.md#nemotron-prompts-on-blackwell)).
- **Nemotron 3 Nano 4B starts on an RTX PRO 4500 without a switch**, in fast and in exact mode (Q4_K_M) ([docs](docs/GPU-OPS.md#nemotron-prompts-on-blackwell)).
- **Qwen4-35B-A3B reads a prompt of 1,920 tokens 42% faster in exact mode on an RTX PRO 4500**, and one of 512 24%; gpt-oss-20b 1 to 2%.  The answers are the same ([docs](docs/GPU-OPS.md#exact-prompts-of-experts-on-blackwell)).
- **On a DGX Spark mixtures of experts read prompts faster** ([docs](gpu/arm64/README.md)).  Gemma 4 26B-A4B, Qwen3.6-35B-A3B and Qwen3.5-35B-A3B read up to 2,048 tokens at once and not 512, and fast mode has programs of its own for their
  experts.  Qwen4-35B-A3B has those programs in fast mode and the longer pieces in exact mode.  A Spark has run Gemma 4 exactly so; Qwen3.6's each alone, and both together with two more that are not on by
  themselves; Qwen4's exact mode with its experts' converted rows kept, which isn't on by itself either.  Exact mode gave every recorded token and probability.  No Spark has run Qwen3.5-35B-A3B so.
