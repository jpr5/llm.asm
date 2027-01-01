# Exact mode on the GPU packs with files in which no two numbers are the same (scripts/gpu/test_apart.sh), on the emulator, no GPU.
# The CPU engines take the same files, apart-gpu-* and apart-*, in test-exact-models, the Mac's in test-exact-metal (here by themselves).
# APART=NAMES: those files alone (a Mac's: a pattern, apart-gpu-qwen3)
.PHONY: test-metal-apart test-gpu-apart test-gpu-apart-sm120 test-gpu-apart-gfx11 test-gpu-rare test-gpu-rare-sm120 test-gpu-rare-gfx11
test-gpu-apart: $(TARGET) $(Q35_TARGET)
	sh scripts/gpu/test_apart.sh $(APART)
test-gpu-apart-sm120: $(TARGET) $(Q35_TARGET)
	PACK=sm120 sh scripts/gpu/test_apart.sh $(APART)
test-gpu-apart-gfx11: $(TARGET) $(Q35_TARGET)
	PACK=gfx11 sh scripts/gpu/test_apart.sh $(APART)
# The same files with numbers near zero, zeros and equal ones (tests/exact/rare_test.py), as test-exact-rare and test-exact-rare-metal have
# them on the CPUs and a Mac.  TWIST=equal, tiny or zero: that alone
test-gpu-rare: $(TARGET) $(Q35_TARGET)
	PACK=sm86 TWIST="$(or $(TWIST),equal tiny zero)" sh scripts/gpu/test_apart.sh $(APART)
test-gpu-rare-sm120: $(TARGET) $(Q35_TARGET)
	PACK=sm120 TWIST="$(or $(TWIST),equal tiny zero)" sh scripts/gpu/test_apart.sh $(APART)
test-gpu-rare-gfx11: $(TARGET) $(Q35_TARGET)
	PACK=gfx11 TWIST="$(or $(TWIST),equal tiny zero)" sh scripts/gpu/test_apart.sh $(APART)
test-metal-apart:
	sh scripts/metal/build.sh
	$(PYTHON) tests/exact/models_test.py --lib-dir $(BUILD)/exact/ref --metal build/metal/tie-metal --only '$(or $(APART),apart-*)'
# Files whose matrices are in types that no kernel of a place reads, or in mixtures (tests/exact/gpu/formats.tsv): each as the CPU engine
# reads it, in exact and in fast mode (scripts/gpu/test_formats.sh).  FORMATS=WORD: the lines with it.  AMD's: test-amd-formats.
# Blackwell's: the files in Q8_0 without a word (its rows take fewer types than sm86's)
.PHONY: test-gpu-formats test-gpu-formats-sm120
test-gpu-formats: $(TARGET) $(Q35_TARGET)
	JOBS=$(or $(FORMAT_JOBS),4) sh scripts/gpu/test_formats.sh '$(FORMATS)'
test-gpu-formats-sm120: $(TARGET) $(Q35_TARGET)
	PACK=sm120 JOBS=$(or $(FORMAT_JOBS),4) sh scripts/gpu/test_formats.sh '$(or $(FORMATS),q35-.*q80|(phi3|gh|gm.*)-q80)'
