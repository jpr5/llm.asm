# A row of a matrix is at most as long as every buffer for one, also where its length is a product of two of the file's numbers
# (tests/exact/widths_test.py), on this machine's CPU engines. WIDTHS_BIG=1: Qwen4's streams too, 4 GB of memory.
WIDTHS_BIG ?= 1
.PHONY: test-widths
test-widths: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_DUAL_TARGET))
	$(PYTHON) tests/exact/widths_test.py $(if $(filter x86_64,$(HOST_ARCH)),--bin $(TARGET) --bin35 $(Q35_TARGET),--bin $(A64_DUAL_TARGET)) $(if $(filter 1,$(WIDTHS_BIG)),--big)
