# The rows of Qwen4's n-gram table that don't lie in memory are asked for together (shared/ple.inc, aarch64/ple.inc): a small model, its table on a disk
.PHONY: test-table-rows-x86 test-table-rows-a64
test-table-rows-x86: $(Q35_TARGET)
	mkdir -p $(BUILD)/table-rows
	$(PYTHON) $(A64_DIR)/tests/table_rows_test.py --bin $(Q35_TARGET) --dir $(BUILD)/table-rows
test-table-rows-a64: $(A64_DUAL_TARGET)
	mkdir -p $(BUILD)/table-rows
	$(PYTHON) $(A64_DIR)/tests/table_rows_test.py --bin $(A64_DUAL_TARGET) --dir $(BUILD)/table-rows
