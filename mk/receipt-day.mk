# test-baremetal-receipt with a model whose prompt names the day and a reasoning effort (gpt-oss, a synthetic file)
.PHONY: test-baremetal-receipt-day-x86 test-baremetal-receipt-day-a64
RECEIPT_DAY = --model $(GUESS_DIR)/gptoss/synth-go.gguf --smp 2 --go-server $(BUILD)/server/server
test-baremetal-receipt-day-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(BUILD)/server/server $(BUILD)/tie $(WORKER_DEP) $(GUESS_DIR)/stamp
	$(PYTHON) $(BM_TEST_PY) receipt $(BMX_TEST_ENG) $(RECEIPT_DAY)
test-baremetal-receipt-day-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/server/server $(BUILD)/tie $(WORKER_DEP) $(GUESS_DIR)/stamp
	$(PYTHON) $(BM_TEST_PY) receipt --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) --run "$(A64_RUN)" $(RECEIPT_DAY)
