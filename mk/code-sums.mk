# The sum beside a block's 8-bit codes is the codes' own, in every engine, and the planted mistake (no GPU; x86-64 Linux)
.PHONY: test-gpu-code-sums
test-gpu-code-sums:
	sh scripts/gpu/test_code_sums.sh
