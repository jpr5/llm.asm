# The module that keeps the start of a prompt for its owner's next one: what includes its files
$(BUILD)/main.o $(Q35_BUILD)/main.o: $(SHARED_DIR)/keep_calls.inc $(addprefix $(SHARED_DIR)/,keepnone.inc keep_code_none.inc keep_cache.inc keep_ended.inc) $(SHARED_DIR)/longrope_marks.inc $(SHARED_DIR)/modules.inc
$(A64_BUILD)/main.o: $(A64_DIR)/keep_calls.inc $(addprefix $(A64_DIR)/,keepnone.inc keep_code_none.inc keep_cache.inc keep_ended.inc) $(A64_DIR)/modules_a64.inc
$(foreach d,platform platform-ship platform-st platform-tls,$(BM_BUILD)/$(d)/keep.o): $(BM_DIR)/platform/keep_none.inc
$(foreach d,platform platform-ship platform-st platform-probe platform-cvm platform-tdxsim platform-sevsim platform-tls platform-tdxsim-tls platform-nitro-tls platform-gpu platform-gpu-tls platform-gpu-cc platform-gpu-cc-tls platform-gpu-ccsim platform-gpu-ccsim-tls,$(BMX_BUILD)/$(d)/keep.o): \
	$(BMX_DIR)/platform/keep_none.inc
