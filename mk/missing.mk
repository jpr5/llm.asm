# A model file without one of its tensors, each in turn, on the NVIDIA engines without a GPU (tests/exact/gpu/test_missing.py)
.PHONY: test-gpu-missing
test-gpu-missing:
	sh scripts/gpu/ops.sh > /dev/null
	sh scripts/gpu/trace/link.sh ops $(BUILD)/gpu/tieops-missing
	$(PYTHON) tests/exact/gpu/test_missing.py $(BUILD)/missing --trace $(BUILD)/gpu/tieops-missing --nv
