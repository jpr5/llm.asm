# Files as people make them (aarch64/tests/qwen4_types_test.py): Qwen4's n-gram table in any type and in the model's own file, its small
# matrices in F16, BF16 or F32; on this machine's CPU engine.
.PHONY: test-qwen4-types
test-qwen4-types: $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET),$(A64_DUAL_TARGET))
	$(PYTHON) $(A64_DIR)/tests/qwen4_types_test.py --bin $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET),$(A64_DUAL_TARGET))

# Qwen4 in exact mode: a prompt in chunks has the bytes of one token at a time, past the first position where the indexer leaves cells out,
# too, and so has a request behind others in one process; on this machine's CPU engine.
.PHONY: test-qwen4-chunks
test-qwen4-chunks: $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET),$(A64_DUAL_TARGET))
	$(PYTHON) $(A64_DIR)/tests/qwen4_same.py --bin $(abspath $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET),$(A64_DUAL_TARGET)))

# shared/gguf_rows.inc by itself, as a program that isn't the loader includes it: every type against scripts/gguf_to_asmbin.py (x86-64).
.PHONY: test-gguf-rows
test-gguf-rows:
	$(PYTHON) tests/gguf_rows_test.py

# The form of the prompt that a template of its own gets, and --chat-form (aarch64/tests/forms_test.py); on this machine's CPU engines.
.PHONY: test-chat-forms
test-chat-forms: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_DUAL_TARGET))
	$(PYTHON) $(A64_DIR)/tests/forms_test.py $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_DUAL_TARGET))
	$(if $(filter x86_64,$(HOST_ARCH)),$(PYTHON) $(A64_DIR)/tests/forms_test.py $(Q35_TARGET))

# One model in files of two forms (types of small matrices, joined tensors): the same logits; on this machine's CPU engine.
.PHONY: test-same-model
test-same-model: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_EXACT_TARGET))
	$(PYTHON) $(A64_DIR)/tests/same_model_test.py $(if $(filter x86_64,$(HOST_ARCH)),--bin $(TARGET) --bin35 $(Q35_TARGET),--bin $(A64_EXACT_TARGET))
