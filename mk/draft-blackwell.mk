# test-gpu-draft's cases with Blackwell's launches, their kernels in the form that the emulator reads.
# CASES="5:4+4/2,q35 ..." picks the runs (tests/exact/gpu/test_draft.py). x86-64 Linux with nasm, ld and numpy, no GPU
.PHONY: test-gpu-draft-blackwell
test-gpu-draft-blackwell:
	sh scripts/gpu/draft.sh kernels120 $(CASES)
# Nothing that the layer keeps of a request gets into the next one's answer there (scripts/gpu/test_left.py --drafts).  LEFT: its options
.PHONY: test-gpu-left-drafts-blackwell
test-gpu-left-drafts-blackwell:
	mkdir -p $(BUILD)/gpu/edges/gguf
	sh scripts/gpu/ops.sh > /dev/null
	sh scripts/gpu/ops_sm120.sh > /dev/null
	TRACE_DATA=1 TRACE_GUARD=1 TRACE_SMS=82 sh scripts/gpu/trace/link120.sh ops $(BUILD)/gpu/edges/tieops120
	$(PYTHON) scripts/gpu/test_left.py $(BUILD)/gpu/edges/tieops120 $(BUILD)/gpu/edges/gguf --code $(BUILD)/gpu/ops/tieops --drafts --only draft-q3 $(LEFT)
