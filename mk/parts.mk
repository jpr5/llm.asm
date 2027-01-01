# a GGUF model in several files gives the bytes of the whole one (shared/parts.inc, aarch64/parts.inc)
.PHONY: test-parts
ifeq ($(HOST_ARCH),x86_64)
test-parts: $(TARGET) $(Q35_TARGET)
	$(PYTHON) tests/parts_test.py --bin $(TARGET) --bin35 $(Q35_TARGET)
else
test-parts: $(A64_DUAL_TARGET)
	$(PYTHON) tests/parts_test.py --bin "$(strip $(A64_RUN) $(A64_DUAL_TARGET))"
endif
