# The kernels that keep a state from token to token, in whole small files whose heads, states and widths are the least and the odd ones that
# the packs' conditions let through: no byte outside what was asked for, and the CPU engine's logits.  No GPU.  PACK=sm86 or sm120; NARROW: options
.PHONY: test-gpu-narrow
test-gpu-narrow: export PACK := $(PACK)
test-gpu-narrow: $(BUILD)/asm-llm $(BUILD)/asm-llm-qwen35
	sh scripts/gpu/test_narrow.sh $(NARROW)
