## Faster
- **Fast mode reads prompts of more than 512 tokens faster on NVIDIA's L4, A10G and L40S** with dense models: Llama, Mistral, Granite 4.1, Phi-4-mini, Qwen2.5, Qwen3 and the 27B files of Qwen3.5, 3.6 and 3.8, on the A10G and the L40S also Qwen3.5-4B,
  and on all three with Gemma 4 12B and 26B-A4B, on the L40S with the 31B.  How much of a prompt it takes at once follows from the model's width and the card, so a new dense model of these architectures has it from its first day.
  Fast mode's answers can differ from earlier ones there.  Exact mode's stay the same.  The context that the engine takes by itself is a few percent shorter with some files.  `CTX_LEN` sets it, and a long one goes before
  the speed ([docs](docs/GPU-OPS.md#l4-chunks)).
- **Fast mode writes faster on the same three cards** with the Q4_K_M files of Qwen2.5-7B, Phi-4-mini and Gemma 4 12B, on the L4 and the L40S also of Qwen3-4B, and on the L40S of Llama 3.2 1B and SmolLM2 1.7B.  Its answers don't change with that ([docs](docs/GPU-OPS.md#l4-c4)).
  Qwen2.5-3B writes faster on all three too; its answers in fast mode can differ from earlier ones.
