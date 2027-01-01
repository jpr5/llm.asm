# A pass that can't be made whole, ended at each third of its operations, for every family, without a GPU: the next request's launches are a new worker's
.PHONY: test-gpu-early-end
test-gpu-early-end:
	sh scripts/gpu/test_early_end.sh --step 3
