# A row of a prompt that isn't finite ends the request, wherever it stands and however the prompt is read (tests/exact/rows_test.py), on
# this machine's CPU engines
.PHONY: test-rows
test-rows: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_DUAL_TARGET))
	$(PYTHON) tests/exact/rows_test.py $(if $(filter x86_64,$(HOST_ARCH)),--bin $(TARGET) --bin35 $(Q35_TARGET),--bin $(A64_DUAL_TARGET))
