# The module that writes answers in JSON (docs/STRUCTURED.md): what includes its files, and what programs without it (STRUCTURED=0) say
$(BUILD)/main.o $(Q35_BUILD)/main.o: $(SHARED_DIR)/jgmake.inc $(SHARED_DIR)/jgpick.inc $(SHARED_DIR)/jgnone.inc $(SHARED_DIR)/modules.inc
$(BUILD)/jgram.o $(Q35_BUILD)/jgram.o: $(SHARED_DIR)/modules.inc
$(A64_BUILD)/main.o: $(A64_DIR)/jgpick.inc $(A64_DIR)/jgnone.inc $(A64_DIR)/modules_a64.inc
$(A64_BUILD)/jgram.o: $(A64_DIR)/modules_a64.inc
$(foreach d,platform platform-ship platform-st platform-tls,$(BM_BUILD)/$(d)/api.o): $(BM_DIR)/platform/rformat.inc $(BM_DIR)/platform/rformatnone.inc
$(foreach d,platform platform-ship platform-st platform-probe platform-cvm platform-tdxsim platform-sevsim platform-tls platform-tdxsim-tls platform-nitro-tls platform-gpu platform-gpu-tls platform-gpu-cc platform-gpu-cc-tls platform-gpu-ccsim platform-gpu-ccsim-tls,$(BMX_BUILD)/$(d)/api.o): \
	$(BMX_DIR)/platform/rformat.inc $(BMX_DIR)/platform/rformatnone.inc

# make test-module-plain MODULE=structured goes on with this: a request for JSON, or with tools, has one answer that says why not, from the engine behind an
# ordinary server, from the server and from the images' code, whose every other answer is the server's
.PHONY: test-structured-refused
MODULE_ALSO_structured = test-structured-refused
STRUCTURED_ENGINE = $(patsubst $(BUILD)/%,$(BUILD)/nostructured/%,$(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_DUAL_TARGET)))
test-structured-refused: $(WORKER_DEP)
	$(MAKE) STRUCTURED=0 $(STRUCTURED_ENGINE) test-answer-$(if $(filter x86_64,$(HOST_ARCH)),x86,a64)
	cd server && $(GO_ENV) $(GO) vet -tags nostructured . && $(GO_ENV) $(GO_TEST) -count=1 -tags nostructured -run '^TestWithoutStructured$$' .
	cd server && ASMLLM_ENGINE=$(abspath $(STRUCTURED_ENGINE)) ASMLLM_MODEL=$(abspath $(WORKER_MODELS))/synth-s1-v2.asmbin STRUCTURED_ENGINE=plain \
		TIE_ENGINE_RUN="$(if $(filter x86_64,$(HOST_ARCH)),,$(A64_RUN))" $(GO_ENV) $(GO) test -count=1 -v -run '^TestIntegrationEngineWithoutStructured$$' .
