# the small model that guesses for a Gemma 4 model, from its own file (shared/gemma_mtp.inc, aarch64/gemma_mtp.inc)
.PHONY: test-gemma-mtp
ifeq ($(HOST_ARCH),x86_64)
test-gemma-mtp: $(TARGET) $(BUILD)/ways/asm-llm
	$(PYTHON) tests/gemma_mtp_test.py --lib-dir $(BUILD)/exact-ref --engine "x86-64=$(TARGET)" --left $(BUILD)/ways/asm-llm
else
test-gemma-mtp: $(A64_DUAL_TARGET) $(BUILD)/ways/asm-llm-a64
	$(PYTHON) tests/gemma_mtp_test.py --lib-dir $(BUILD)/exact-ref --engine "arm64=$(strip $(A64_RUN) $(A64_DUAL_TARGET))" $(if $(filter aarch64 arm64,$(HOST_ARCH)),--left $(BUILD)/ways/asm-llm-a64)
endif
