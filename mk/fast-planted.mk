# Wrong kernels that test-gpu-prompts-dense has to find (scripts/gpu/test_fast_planted.sh)
.PHONY: test-gpu-fast-planted
test-gpu-fast-planted: $(TARGET)
	sh scripts/gpu/test_fast_dense.sh llama mistral
	sh scripts/gpu/test_fast_planted.sh
