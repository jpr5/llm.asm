# What a slot keeps of its last prompt (OWNER): exact mode at every place where two prompts can part, the other modes and models at
# every KEEP_EVERY-th
KEEP_EVERY ?= 17
KEEP_PY     = $(PYTHON) $(A64_DIR)/tests/keep_test.py --modes "--exact --fast --fast-native"
KEEP_MODELS = $(addprefix $(GGUF_DIR)/synth-,$(addsuffix .gguf,g1 g4-mix g2-q4k g5-q5km ta tc w1-wide y1-yarn))
KEEP_MOE    = $(MOE_DIR)/synth-q2-q4km.gguf
# models with a running state: they go on from copies of it
KEEP_STATE  = $(addprefix $(GGUF_DIR)/synth-,q1.gguf q3-q4km.gguf q6-q4k.gguf) $(MOE_DIR)/synth-n1.gguf $(MOE_DIR)/synth-m1.gguf $(BUILD)/keep/synth-qwen4.gguf
# gpt-oss: a message doesn't end with the token that ends an answer
KEEP_OSS    = $(BUILD)/keep/synth-gptoss.gguf
$(BUILD)/keep/synth-qwen4.gguf $(KEEP_OSS):
	$(PYTHON) gpu/metal/tests/gen_models.py $(BUILD)/keep $(basename $(notdir $@))
# DeepSeek V4.1: a running state, too, and rows that are no position's
KEEP_DS     = $(BUILD)/keep/synth-deepseek.gguf
$(KEEP_DS): $(A64_DIR)/tests/gen_deepseek_gguf.py
	$(PYTHON) $< --out $(BUILD)/keep
	mv $(BUILD)/keep/synth-ds.gguf.ple $@.ple && mv $(BUILD)/keep/synth-ds.gguf $@
KEEP_SERVER = $(PYTHON) gpu/vfio/cache_default_test.py --server $(BUILD)/server/server --model $(GGUF_DIR)/synth-g1.gguf --any-token --gpu
.PHONY: test-keep-a64 test-keep-x86
test-keep-a64: test-keep-places $(KEEP_OSS) $(KEEP_DS) $(A64_DUAL_TARGET) $(GGUF_DIR)/gguf.json $(MOE_DIR)/moe.json $(BUILD)/keep/synth-qwen4.gguf $(BUILD)/server/server
	$(KEEP_PY) --bin $(A64_DUAL_TARGET) --run "$(A64_RUN)" --modes=--exact --model $(GGUF_DIR)/synth-g1.gguf $(GGUF_DIR)/synth-g4-mix.gguf
	$(KEEP_PY) --bin $(A64_DUAL_TARGET) --run "$(A64_RUN)" --every $(KEEP_EVERY) --model $(KEEP_MODELS) $(KEEP_OSS) $(KEEP_MOE)
	$(KEEP_PY) --bin $(A64_DUAL_TARGET) --run "$(A64_RUN)" --every $(KEEP_EVERY) --slots 1 --state --model $(KEEP_STATE) $(KEEP_DS)
	$(if $(A64_RUN),,$(KEEP_SERVER) $(A64_DUAL_TARGET))
test-keep-x86: test-keep-places $(KEEP_OSS) $(KEEP_DS) $(TARGET) $(Q35_TARGET) $(GGUF_DIR)/gguf.json $(MOE_DIR)/moe.json $(BUILD)/keep/synth-qwen4.gguf $(BUILD)/server/server
	$(KEEP_PY) --bin $(TARGET) --run "$(X86_RUN)" --modes=--exact --model $(GGUF_DIR)/synth-g1.gguf $(GGUF_DIR)/synth-g4-mix.gguf
	$(KEEP_PY) --bin $(TARGET) --run "$(X86_RUN)" --every $(KEEP_EVERY) --model $(KEEP_MODELS) $(KEEP_OSS)
	$(KEEP_PY) --bin $(Q35_TARGET) --run "$(X86_RUN)" --every $(KEEP_EVERY) --model $(KEEP_MOE)
	$(KEEP_PY) --bin $(Q35_TARGET) --run "$(X86_RUN)" --every $(KEEP_EVERY) --slots 1 --state --model $(KEEP_STATE)
	$(KEEP_PY) --bin $(TARGET) --run "$(X86_RUN)" --every $(KEEP_EVERY) --slots 1 --state --model $(KEEP_DS)
	$(if $(X86_RUN),,$(KEEP_SERVER) $(TARGET))
# The same plan on a Mac's GPU, with layers that see a window and layers that read another one's rows, too; -null: without one, the worker and its plan with made-up tokens
.PHONY: test-keep-metal test-keep-metal-null
test-keep-metal test-keep-metal-null: test-keep-places
	sh scripts/metal/build.sh $(if $(findstring null,$@),null)
	mkdir -p build/metal/keep
	$(PYTHON) gpu/metal/tests/gen_models.py build/metal/keep synth-qwen3 $(if $(findstring null,$@),,synth-gptoss synth-q35-g4 synth-q35moe-g4 synth-qwen4)
	$(if $(findstring null,$@),,$(PYTHON) tests/exact/models_test.py --lib-dir $(BUILD)/exact/ref --save build/metal/keep --only gemma4-window$(comma)gemma4-ple)
	$(MAKE) --no-print-directory $(BUILD)/server/server
	$(KEEP_SERVER) build/metal/$(if $(findstring null,$@),null/)tie-metal --two-people --one-slot --model build/metal/keep/synth-qwen3.gguf
	$(if $(findstring null,$@),$(MAKE) --no-print-directory test-others-metal-null)
	$(KEEP_PY) --bin build/metal/$(if $(findstring null,$@),null/)tie-metal --slots 1 --near 0.05 --every $(KEEP_EVERY) --modes="--exact --fast" \
		--model build/metal/keep/synth-qwen3.gguf $(if $(findstring null,$@),,$(patsubst %,build/metal/keep/%.gguf,synth-gptoss gemma4-window gemma4-ple))
	$(if $(findstring null,$@),,$(KEEP_PY) --bin build/metal/tie-metal --slots 1 --near 0.05 --fast-step 512 --every $(KEEP_EVERY) --modes="--exact --fast" --state \
		--model $(patsubst %,build/metal/keep/synth-%.gguf,q35-g4 q35moe-g4 qwen4))
# ... and what an answer and its counts say about another client's text; then both as one client, whose numbers have to move
.PHONY: test-others-metal-null
test-others-metal-null: $(BUILD)/together/synth-q3-tools.gguf $(BUILD)/server/server
	[ -x build/metal/null/tie-metal ] || sh scripts/metal/build.sh null
	for share in "" --share; do $(PYTHON) tests/security/others_text.py --server $(BUILD)/server/server --engine build/metal/null/tie-metal --model $< --slots 1 --counts $$share || exit 1; done
# ... and in the no-OS GPU image, without a GPU
.PHONY: test-keep-noos-gpu
test-keep-noos-gpu:
	sh scripts/gpu/test_noos_keep.sh
# Several kept prompts (keep_many.inc), on a model of every family that the loaders know (KEEP_MANY_OPTS=--all: every small model)
.PHONY: test-keep-many-a64 test-keep-many-x86
test-keep-many-a64: $(A64_DUAL_TARGET)
	$(PYTHON) tests/keep/families.py --bin $(A64_DUAL_TARGET) --run "$(A64_RUN)" $(KEEP_MANY_OPTS)
test-keep-many-x86: $(TARGET) $(Q35_TARGET)
	$(PYTHON) tests/keep/families.py --bin $(TARGET) --bin35 $(Q35_TARGET) --run "$(X86_RUN)" $(KEEP_MANY_OPTS)
# From where a prompt goes on, the one rule of all engines: this machine's code of it on tests/keep/places.txt.  And what may be done with
# a family of models (shared/family_rules.inc): nothing with one that has no line there
.PHONY: test-keep-places
test-keep-places:
	$(PYTHON) tests/keep/place_test.py
	$(PYTHON) tests/keep/family_test.py
