# The host's part of Qwen4's n-gram layer (gpu/bm/kernels/sm86/qwen4_ple.inc, shared/ple_rows.inc) and its call to the host (shared/host_ahead.inc), without a GPU
.PHONY: test-gpu-ple-rows
test-gpu-ple-rows:
	$(PYTHON) tests/exact/gpu/test_ple_rows.py
