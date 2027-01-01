# Whole small mixtures of experts (Qwen3.5's, 3.6's) on AMD's kernels against the CPU engine: test-gfx11-q35's test (mk/amd-q35.mk) with
# the experts a route at a time (1, 3, 9 tokens in chunks of 4) and by lists of tokens (21, 40), in both modes, and with the layer that guesses.
.PHONY: test-gfx11-moe
test-gfx11-moe:
	$(MAKE) test-gfx11-q35 CASES="$(or $(MOE_CASES),moe-g4/1+2 moe-g4/9:4+1 moe-g4/21+1 moe-f4/40+1 moe-g4/21+2$(comma)fast moe-mtp/3+4 moe-mtp/9+5$(comma)draft=2/2 moe-mtp/3+7$(comma)draft=4$(comma)fast)"
