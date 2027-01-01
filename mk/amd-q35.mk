# Whole small Qwen3.5 files on AMD's kernels against the CPU engine, with and without the layer that guesses: the wave32 emulator, no GPU.
# CASES="27b/9+3 ..." picks the runs (tests/exact/gpu/test_amd35.py).  x86-64 Linux with nasm, GNU ld and numpy
.PHONY: test-gfx11-q35
test-gfx11-q35: $(Q35_TARGET)
	sh scripts/gpu/g11run.sh > /dev/null
	sh scripts/gpu/ops_gfx11.sh $(CURDIR)/build/gpu/g11run/emuamd.o > /dev/null
	$(PYTHON) -B tests/exact/gpu/test_amd35.py build/gpu/ops_gfx11/tieops $(Q35_TARGET) $(BUILD)/amd35 $(CASES)
