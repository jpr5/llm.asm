# What the launches of every family of the NVIDIA engine read and write, without a GPU (nightly.yml).  EDGES and LEFT: their options.
# test-gpu-edges: nothing outside its allocation, and nothing that a launch beside it writes, up to the context's last position (test_edges.py).
# test-gpu-upstream-kernels: each of upstream's kernels that the engine is linked with is launched, and stays inside too (test_upstream_kernels.py).  UPSTREAM: its options
# test-gpu-left: nothing that a request before left on the card (test_left.py).
# test-gpu-file-edges: nothing outside its allocation for every model file of tests/readers that the engine takes (run.py --edges).  READERS: its options
.PHONY: test-gpu-edges test-gpu-upstream-kernels test-gpu-left test-gpu-file-edges
$(BUILD)/gpu/edges/tieops: FORCE
	mkdir -p $(BUILD)/gpu/edges/gguf
	sh scripts/gpu/ops.sh > /dev/null
	TRACE_DATA=1 TRACE_GUARD=1 sh scripts/gpu/trace/link.sh ops $@
EDGES ?= --contexts 64,257
test-gpu-edges: $(BUILD)/gpu/edges/tieops
	$(PYTHON) scripts/gpu/test_edges.py $< $(BUILD)/gpu/edges/gguf $(EDGES)
test-gpu-upstream-kernels: $(BUILD)/gpu/edges/tieops
	$(PYTHON) scripts/gpu/test_upstream_kernels.py $(BUILD)/gpu $(UPSTREAM)
test-gpu-left: $(BUILD)/gpu/edges/tieops
	$(PYTHON) scripts/gpu/test_left.py $< $(BUILD)/gpu/edges/gguf $(LEFT)
test-gpu-file-edges: readers-files $(BUILD)/gpu/edges/tieops
	$(PYTHON) scripts/gpu/test_model_shapes.py --write $(BUILD)/gpu/edges/gm-shared.gguf
	$(PYTHON) tests/readers/run.py --jobs $(FAULT_JOBS) $(READERS) --edges $(BUILD)/gpu/edges/tieops --also $(BUILD)/gpu/edges/gm-shared.gguf
