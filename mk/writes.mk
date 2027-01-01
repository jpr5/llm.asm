# A run whose output is cut short or missing says so and doesn't end with 0 (tests/exact/writes_test.py), on this machine's CPU engine.
.PHONY: test-writes
test-writes: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_DUAL_TARGET))
	$(PYTHON) tests/exact/writes_test.py --bin $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_DUAL_TARGET))
# The same for the GPU engine's command line, without a GPU (after test-readers-gpu, which builds it, or alone)
.PHONY: test-gpu-writes
test-gpu-writes:
	sh scripts/gpu/ops.sh > /dev/null
	@mkdir -p $(BUILD)/hostile-gpu
	sh scripts/gpu/trace/link.sh ops $(BUILD)/hostile-gpu/tieops-trace
	$(PYTHON) tests/exact/writes_test.py --tieops $(BUILD)/hostile-gpu/tieops-trace
