# A text begins with nothing that the one before it set in the GPU engines' op runtime (gpu/bm/runtime/ops/text.inc), in an empty cache and behind
# a kept prompt: tests/exact/gpu/test_text_new.py, no GPU (x86-64 Linux with nasm, GNU ld and numpy)
.PHONY: test-gpu-text-new
test-gpu-text-new:
	mkdir -p $(BUILD)/gpu/text-new
	sh scripts/gpu/ops.sh > /dev/null
	TRACE_DATA=1 IMAGE_BASE=0x40000000 sh scripts/gpu/trace/link.sh ops $(BUILD)/gpu/text-new/tieops > /dev/null
	$(PYTHON) tests/exact/gpu/test_text_new.py $(BUILD)/gpu/text-new/tieops
