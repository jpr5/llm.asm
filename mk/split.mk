# One model over several machines (docs/MODELS.md): a module that isn't in what is built without SPLITTING=1
$(BUILD)/main.o $(Q35_BUILD)/main.o: $(SHARED_DIR)/splitnone.inc
$(A64_BUILD)/main.o: $(A64_DIR)/splitnone.inc

SPLIT_BIN = $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_DUAL_TARGET))
SPLIT_Q35 = $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET))
SPLIT_RUN = $(if $(filter x86_64,$(HOST_ARCH)),,--run "$(A64_RUN)")
.PHONY: test-split test-split-worker test-split-server test-split-serve test-split-plain
ifeq ($(SPLITTING),0)
test-split test-split-worker test-split-server test-split-serve:
	$(MAKE) SPLITTING=1 $@
# the engine without the module: nothing of it is in there, the same bytes as from the one with it, and a line for who wants to split
test-split-plain: $(SPLIT_BIN) $(SPLIT_Q35)
	$(MAKE) SPLITTING=1 $(patsubst $(BUILD)/%,$(BUILD)/split/%,$^)
	$(PYTHON) tests/split_plain_test.py --plain $< --bin $(patsubst $(BUILD)/%,$(BUILD)/split/%,$<) $(SPLIT_RUN) --objects $(dir $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_BUILD)/x)) $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_BUILD))
else
# over 2, 3 and 4 engine processes (--split: shared/split.inc, aarch64/split.inc): one engine's bytes; who may be at the other ends
# (split_open); several requests at once, and kept prompts on machines with other memory (split_worker); one that sends what it shouldn't (split_hostile)
# (x86-64: Qwen's mixtures of experts have a build of their own)
test-split: $(SPLIT_BIN) $(SPLIT_Q35) test-split-worker
	$(PYTHON) tests/split_test.py --bin $< $(SPLIT_RUN)
	$(foreach q,$(SPLIT_Q35),$(PYTHON) tests/split_test.py --bin $(q))
	$(if $(filter x86_64,$(HOST_ARCH)),,$(MAKE) test-split-portable)
	$(PYTHON) tests/split_open_test.py --bin $< $(SPLIT_RUN)
	$(PYTHON) tests/split_hostile_test.py --bin $< $(SPLIT_RUN)
# (ARM64: the ARMv8.0 build, whose experts' rows are never in groups, so that their products and exchanges are others)
.PHONY: test-split-portable
test-split-portable:
	$(MAKE) A64_PORTABLE=1 BUILD=$(PORTABLE_BUILD) inference-a64-exact
	$(PYTHON) tests/split_test.py --bin $(PORTABLE_BUILD)/a64/exact/asm-llm $(SPLIT_RUN) --machines 3 --only qwen3.6,"gemma4 26b"
SPLIT_PARTS ?= first false context slots keep room
test-split-worker: $(SPLIT_BIN) $(SPLIT_Q35)
	$(foreach b,$^,$(PYTHON) tests/split_worker_test.py --bin $(b) $(SPLIT_RUN) --parts "$(SPLIT_PARTS)" &&) true
# the same behind the server (TIE_SPLIT): 2 and 3 servers on this machine, joined over TLS 1.3
test-split-server: $(SPLIT_BIN) $(SPLIT_Q35) $(BUILD)/server/server
	$(PYTHON) tests/split_server_test.py --bin $< --server $(BUILD)/server/server
	$(PYTHON) tests/split_blame_test.py --bin $< --server $(BUILD)/server/server
# the same by tie serve, one command for each machine
test-split-serve: $(SPLIT_BIN) $(SPLIT_Q35) $(BUILD)/server/server $(BUILD)/tie
	$(PYTHON) tests/split_serve_test.py --bin $< --server $(BUILD)/server/server --tie $(BUILD)/tie
	$(PYTHON) tests/split_leaks_test.py --bin $< --server $(BUILD)/server/server --tie $(BUILD)/tie
endif
