# The load checks of .asmbin files on this machine's engine: each damaged field refused with its own line, sound files run
.PHONY: test-model-check
test-model-check: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_DUAL_TARGET))
	$(PYTHON) scripts/test_model_check.py $<
