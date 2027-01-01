# The kernels that a release assembles once, for all its GPU images and containers (scripts/gpu/runtimes.sh)
.PHONY: test-gpu-runtimes
test-gpu-runtimes:
	sh scripts/gpu/test_runtimes.sh
