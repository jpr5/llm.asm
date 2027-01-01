# DeepSeek V4.1 (GGUF deepseek41): shared/deepseek.inc, aarch64/deepseek.inc.

# its word split against the regex engine of Hugging Face `tokenizers` (skipped without that package)
.PHONY: test-joyai-pretok test-deepseek-chat test-deepseek-finite
ifeq ($(HOST_ARCH),x86_64)
test-joyai-pretok: $(TARGET)
	$(PYTHON) tests/joyai_pretok_test.py --bin $(TARGET)
# its chat format, from the command line and in READY
test-deepseek-chat: $(TARGET)
	$(PYTHON) tests/deepseek_chat_test.py --bin $(TARGET)
# a weight that isn't a finite number ends the answer
test-deepseek-finite: $(TARGET)
	$(PYTHON) tests/exact/deepseek_finite_test.py --bin $(TARGET)
else
test-joyai-pretok: $(A64_DUAL_TARGET)
	$(PYTHON) tests/joyai_pretok_test.py --bin $(A64_DUAL_TARGET) --run "$(A64_RUN)"
test-deepseek-chat: $(A64_DUAL_TARGET)
	$(PYTHON) tests/deepseek_chat_test.py --bin "$(strip $(A64_RUN) $(A64_DUAL_TARGET))"
test-deepseek-finite: $(A64_DUAL_TARGET)
	$(PYTHON) tests/exact/deepseek_finite_test.py --bin "$(strip $(A64_RUN) $(A64_DUAL_TARGET))"
endif

# the image without an operating system on files that have the table of n-gram rows inside, DeepSeek V4.1's and Qwen4's: the answers
# of the Go front end with the Linux engine (bm_test.py chat)
TABLED_DIR := $(BUILD)/tabled
TABLED_DS  := $(TABLED_DIR)/synth-ds-joined.gguf
TABLED_Q4  := $(TABLED_DIR)/t/synth-q4-joined.gguf
$(TABLED_DIR)/stamp: aarch64/tests/gen_deepseek_gguf.py aarch64/tests/gen_qwen4_gguf.py aarch64/tests/gen_tools.py
	$(PYTHON) aarch64/tests/gen_deepseek_gguf.py --out $(TABLED_DIR) --joined
	$(PYTHON) aarch64/tests/gen_qwen4_gguf.py --out $(TABLED_DIR) --joined
	$(PYTHON) aarch64/tests/gen_tools.py $(TABLED_DIR)/t $(TABLED_DIR)/synth-q4-joined.gguf
	touch $@
.PHONY: test-baremetal-tabled-a64 test-baremetal-tabled-x86
test-baremetal-tabled-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/server/server $(TABLED_DIR)/stamp
	$(PYTHON) $(BM_TEST_PY) chat --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) --run "$(A64_RUN)" \
		--model $(TABLED_DS) --model $(TABLED_Q4) --smp 2 --go-server $(BUILD)/server/server
	$(PYTHON) $(BM_DIR)/tests/wd_test.py --qemu "$(BM_QEMU)" --model-efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --tabled $(TABLED_DS) pooled
test-baremetal-tabled-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(BMX_BUILD)/asmllm-qwen35/BOOTX64.EFI $(TARGET) $(Q35_TARGET) $(BUILD)/server/server $(TABLED_DIR)/stamp
	$(PYTHON) $(BM_TEST_PY) chat $(BMX_TEST_ENG) --model $(TABLED_DS) --smp 2 --timeout 1200 --go-server $(BUILD)/server/server
	$(PYTHON) $(BM_TEST_PY) chat --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(BMX_BUILD)/asmllm-qwen35/BOOTX64.EFI --linux $(Q35_TARGET) \
		--run "$(X86_RUN)" --model $(TABLED_Q4) --smp 2 --timeout 1200 --go-server $(BUILD)/server/server
	$(PYTHON) $(BM_DIR)/tests/wd_test.py --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --model-efi $(BMX_BUILD)/asmllm/BOOTX64.EFI --tabled $(TABLED_DS) pooled
