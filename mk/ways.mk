# A test that compares two ways of the CPU engines really has two: for each switch that tests use for that, the functions that the engine comes to
# with and without it (tests/exact/ways.py, ways.txt).  Needs qemu-user and numpy.  WAYS=WORD: some lines; WAYS_OPTS=--show: what changes
WAYS_DIR := $(BUILD)/ways
.PHONY: test-ways-x86 test-ways-a64
$(WAYS_DIR)/asm-llm: $(P1_OBJS)
	mkdir -p $(WAYS_DIR)
	$(LD) $(filter-out -s,$(LDFLAGS)) $(P1_OBJS) -o $@
$(WAYS_DIR)/asm-llm-qwen35: $(Q35_OBJS)
	mkdir -p $(WAYS_DIR)
	$(LD) $(filter-out -s,$(LDFLAGS)) $(Q35_OBJS) -o $@
$(WAYS_DIR)/asm-llm-a64: $(subst @MM@,$(A64_DDIR)/matmul.o,$(A64_P1_TMPL))
	mkdir -p $(WAYS_DIR)
	$(A64_LD) $(filter-out -s,$(A64_P1_LDFLAGS)) $^ -o $@
test-ways-x86: $(WAYS_DIR)/asm-llm $(WAYS_DIR)/asm-llm-qwen35
	$(PYTHON) tests/exact/ways.py --arch x86 --bin $(WAYS_DIR)/asm-llm --bin35 $(WAYS_DIR)/asm-llm-qwen35 --only='$(WAYS)' $(WAYS_OPTS)
test-ways-a64: $(WAYS_DIR)/asm-llm-a64
	$(PYTHON) tests/exact/ways.py --arch a64 --bin $(WAYS_DIR)/asm-llm-a64 --nm $(A64_NM) --only='$(WAYS)' $(WAYS_OPTS)
# A pass of 2 to 8 tokens (guesses, a prompt's end) does no kernel's work for 16: instructions counted, no clock (tests/exact/few_tokens_test.py).
# On a machine of that kind, not under qemu-user or another tracer: it steps through the engine with ptrace
FEW_FILES = $(GGUF_DIR)/synth-g2-q4k.gguf $(GGUF_DIR)/synth-g3-q6k.gguf
FEW_FILES35 = $(GGUF_DIR)/synth-q3-q4km.gguf
.PHONY: test-few-tokens-x86 test-few-tokens-a64
test-few-tokens-x86: $(WAYS_DIR)/asm-llm $(WAYS_DIR)/asm-llm-qwen35 $(GGUF_DIR)/gguf.json
	tests/exact/few_tokens_test.py --bin $(WAYS_DIR)/asm-llm $(FEW_FILES)
	tests/exact/few_tokens_test.py --bin $(WAYS_DIR)/asm-llm-qwen35 --modes=--exact,--fast,--fast-native $(FEW_FILES35)
test-few-tokens-a64: $(WAYS_DIR)/asm-llm-a64 $(GGUF_DIR)/gguf.json
	tests/exact/few_tokens_test.py --bin $(WAYS_DIR)/asm-llm-a64 --modes=--exact,--fast,--fast-native $(FEW_FILES) $(FEW_FILES35)
