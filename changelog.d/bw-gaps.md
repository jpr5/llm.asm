**Changed**
- **Qwen3-4B and Qwen3.5-4B in fast mode on an RTX PRO 4500** (Q4_K_M): Qwen3-4B writes 15% more tokens a second and Qwen3.5-4B 4%, and both read prompts of 4,096 and 8,000 tokens 4 to 9% faster.  Fast mode's answers can
  differ from earlier ones there.  Exact mode's stay the same ([docs](docs/GPU-OPS.md#one-token-on-blackwell)).
- **Nemotron 3.5 Lightning reads long prompts 19% faster in fast mode on an RTX PRO 4500** (Q4_0).  The same goes for its answers ([docs](docs/GPU-OPS.md#nemotron-prompts-on-blackwell)).
