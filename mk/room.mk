# A no-OS image whose engine is asked for more context than the machine has memory for: the server has what it needs all the same
.PHONY: test-baremetal-room-x86 test-baremetal-room-a64
test-baremetal-room-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_DIR)/tests/defaults_test.py room --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(BMX_BUILD)/asmllm/BOOTX64.EFI --model $(GGUF_DIR)/synth-g1.gguf
test-baremetal-room-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_DIR)/tests/defaults_test.py room --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --qemu "$(BM_QEMU)" --model $(GGUF_DIR)/synth-g1.gguf
# (by its name for either CPU, as the list of tests/security asks for it)
.PHONY: test-context-auto-x86
test-context-auto-x86: test-context-auto
