# The CPU engines with a fence behind each piece of memory that they map, a page that nothing may touch, and 256 bytes before each buffer in the
# first of them that have to stay 0 (BUF_FENCE in syscalls and transformer): a part that is too small for what a kernel writes ends the engine,
# or is seen in the bytes.  Every small model, requests beside each other and cancelled ones (tests/exact/together_test.py)
.PHONY: test-fence
FENCE = $(BUILD)/fence
test-fence:
ifeq ($(HOST_ARCH),x86_64)
	NASMENV=-DBUF_FENCE $(MAKE) BUILD=$(FENCE) $(FENCE)/asm-llm-dbg $(FENCE)/asm-llm-qwen35-dbg
	$(PYTHON) tests/exact/together_test.py --fence --bin $(FENCE)/asm-llm-dbg --bin35 $(FENCE)/asm-llm-qwen35-dbg $(FENCE_OPTS)
else
	$(MAKE) BUILD=$(FENCE) A64_AS="$(A64_AS) --defsym BUF_FENCE=1" $(FENCE)/a64/dual/asm-llm-dbg
	$(PYTHON) tests/exact/together_test.py --fence --bin $(FENCE)/a64/dual/asm-llm-dbg $(FENCE_OPTS)
endif
