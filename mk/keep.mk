# What a slot keeps of its last prompt (OWNER): exact mode at every place where two prompts can part, the other modes and models at
# every KEEP_EVERY-th
KEEP_EVERY ?= 17
KEEP_PY     = $(PYTHON) $(A64_DIR)/tests/keep_test.py --modes "--exact --fast --fast-native"
KEEP_MODELS = $(addprefix $(GGUF_DIR)/synth-,$(addsuffix .gguf,g1 g4-mix g2-q4k g5-q5km ta tc w1-wide y1-yarn))
KEEP_MOE    = $(MOE_DIR)/synth-q2-q4km.gguf
# models with a running state: they go on from copies of it
KEEP_STATE  = $(GGUF_DIR)/synth-q1.gguf $(MOE_DIR)/synth-n1.gguf $(MOE_DIR)/synth-m1.gguf $(BUILD)/keep/synth-qwen4.gguf
$(BUILD)/keep/synth-qwen4.gguf:
	$(PYTHON) gpu/metal/tests/gen_models.py $(BUILD)/keep synth-qwen4
KEEP_SERVER = $(PYTHON) gpu/vfio/cache_default_test.py --server $(BUILD)/server/server --model $(GGUF_DIR)/synth-g1.gguf --gpu
.PHONY: test-keep-a64 test-keep-x86
test-keep-a64: $(A64_DUAL_TARGET) $(GGUF_DIR)/gguf.json $(MOE_DIR)/moe.json $(BUILD)/keep/synth-qwen4.gguf $(BUILD)/server/server
	$(KEEP_PY) --bin $(A64_DUAL_TARGET) --run "$(A64_RUN)" --modes=--exact --model $(GGUF_DIR)/synth-g1.gguf $(GGUF_DIR)/synth-g4-mix.gguf
	$(KEEP_PY) --bin $(A64_DUAL_TARGET) --run "$(A64_RUN)" --every $(KEEP_EVERY) --model $(KEEP_MODELS) $(KEEP_MOE)
	$(KEEP_PY) --bin $(A64_DUAL_TARGET) --run "$(A64_RUN)" --every $(KEEP_EVERY) --slots 1 --state --model $(KEEP_STATE)
	$(if $(A64_RUN),,$(KEEP_SERVER) $(A64_DUAL_TARGET))
test-keep-x86: $(TARGET) $(Q35_TARGET) $(GGUF_DIR)/gguf.json $(MOE_DIR)/moe.json $(BUILD)/keep/synth-qwen4.gguf $(BUILD)/server/server
	$(KEEP_PY) --bin $(TARGET) --run "$(X86_RUN)" --modes=--exact --model $(GGUF_DIR)/synth-g1.gguf $(GGUF_DIR)/synth-g4-mix.gguf
	$(KEEP_PY) --bin $(TARGET) --run "$(X86_RUN)" --every $(KEEP_EVERY) --model $(KEEP_MODELS)
	$(KEEP_PY) --bin $(Q35_TARGET) --run "$(X86_RUN)" --every $(KEEP_EVERY) --model $(KEEP_MOE)
	$(KEEP_PY) --bin $(Q35_TARGET) --run "$(X86_RUN)" --every $(KEEP_EVERY) --slots 1 --state --model $(KEEP_STATE)
	$(if $(X86_RUN),,$(KEEP_SERVER) $(TARGET))
# The same plan on a Mac's GPU; -null: without one, the worker and its plan with made-up tokens
.PHONY: test-keep-metal test-keep-metal-null
test-keep-metal test-keep-metal-null:
	sh scripts/metal/build.sh $(if $(findstring null,$@),null)
	mkdir -p build/metal/keep
	$(PYTHON) gpu/metal/tests/gen_models.py build/metal/keep synth-qwen3 $(if $(findstring null,$@),,synth-gptoss synth-q35-g4 synth-q35moe-g4 synth-qwen4)
	$(KEEP_PY) --bin build/metal/$(if $(findstring null,$@),null/)tie-metal --slots 1 --fast-step 512 --every $(KEEP_EVERY) --modes="--exact --fast" \
		--model build/metal/keep/synth-qwen3.gguf $(if $(findstring null,$@),,build/metal/keep/synth-gptoss.gguf)
	$(if $(findstring null,$@),,$(KEEP_PY) --bin build/metal/tie-metal --slots 1 --fast-step 512 --every $(KEEP_EVERY) --modes="--exact --fast" --state \
		--model $(patsubst %,build/metal/keep/synth-%.gguf,q35-g4 q35moe-g4 qwen4))
# ... and in the no-OS GPU image, without a GPU
.PHONY: test-keep-noos-gpu
test-keep-noos-gpu:
	sh scripts/gpu/test_noos_keep.sh
