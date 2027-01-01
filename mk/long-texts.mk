# A tokenizer whose texts have 4 GiB together is refused (scripts/test_long_texts.py): a file for each tokenizer, SentencePiece's and BPE
.PHONY: test-long-texts
test-long-texts: $(HOSTILE_DEPS)
	$(PYTHON) $(A64_DIR)/tests/gemma_test.py --out $(FAULT_DIR)/gemma --only none
	$(PYTHON) $(A64_DIR)/tests/gen_qwen4_gguf.py --out $(FAULT_DIR)/qwen4
	$(PYTHON) scripts/test_long_texts.py --bin $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) --bin35 $(Q35_TARGET),$(A64_DUAL_TARGET)) \
		$(FAULT_DIR)/gemma/synth-gm-k.gguf $(FAULT_DIR)/qwen4/synth-q1.gguf
