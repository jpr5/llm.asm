# The objects of test-vec-attack, a whole request at a time: the answers of the images against the server's
# (x86/baremetal/tests/answer_drv.c, server/answer_asm_test.go)
answer_objs = $(call over_objs,$(1),api msgs unused tools rulevm vec decide http fmt receipt sha256 util keep steer)
$(BMX_BUILD)/answer_drv: $(BMX_DIR)/tests/answer_drv.c $(BMX_DIR)/tests/unset.h $(call answer_objs,$(BMX_BUILD))
	$(BMX_CC) $(VEC_ATTACK_LD) $(filter-out %.h,$^) -o $@
	$(all_vars)
$(BM_BUILD)/answer_drv: $(BMX_DIR)/tests/answer_drv.c $(BMX_DIR)/tests/unset.h $(call answer_objs,$(BM_BUILD))
	$(A64_CC) $(VEC_ATTACK_LD) $(filter-out %.h,$^) -o $@
	$(all_vars)
.PHONY: test-answer-x86 test-answer-a64
test-answer-x86: $(BMX_BUILD)/answer_drv $(BMX_BUILD)/unused_drv $(BMX_BUILD)/cfg_drv
	cd server && ANSWER_DRV="$(strip $(BMX_MOCK_RUN) $(abspath $<))" UNUSED_DRV="$(strip $(BMX_MOCK_RUN) $(abspath $(word 2,$^)))" $(GO) test -tags "$(SERVER_TAGS:$(comma)%=%)" -count=1 -v -run '^Test(Answer|Unused)Asm' .
	cd server && CFG_DRV="$(strip $(BMX_MOCK_RUN) $(abspath $(word 3,$^)))" $(GO) test -count=1 -v -run '^TestSettingsAsm$$' ./internal/attest/verify
test-answer-a64: $(BM_BUILD)/answer_drv $(BM_BUILD)/unused_drv $(BM_BUILD)/cfg_drv
	cd server && ANSWER_DRV="$(strip $(A64_RUN) $(abspath $<))" UNUSED_DRV="$(strip $(A64_RUN) $(abspath $(word 2,$^)))" $(GO) test -tags "$(SERVER_TAGS:$(comma)%=%)" -count=1 -v -run '^Test(Answer|Unused)Asm' .
	cd server && CFG_DRV="$(strip $(A64_RUN) $(abspath $(word 3,$^)))" $(GO) test -count=1 -v -run '^TestSettingsAsm$$' ./internal/attest/verify

# The reader of a request's fields that did nothing (unused.asm, unused.s) by the table that the server's structures write, against the server's
$(foreach b,$(BMX_BUILD) $(BM_BUILD),$(foreach d,platform platform-ship platform-st platform-probe platform-cvm platform-tdxsim platform-sevsim platform-tls platform-tdxsim-tls platform-nitro-tls platform-gpu platform-gpu-tls platform-gpu-cc platform-gpu-cc-tls platform-gpu-ccsim platform-gpu-ccsim-tls,$(b)/$(d)/unused.o)): $(SHARED_DIR)/request_fields.inc
$(BMX_BUILD)/unused_drv: $(BMX_DIR)/tests/unused_drv.c $(BMX_DIR)/tests/guarded.h $(BMX_BUILD)/platform/unused.o $(BMX_BUILD)/platform/util.o
	$(BMX_CC) $(VEC_ATTACK_LD) $(filter-out %.h,$^) -o $@
	$(all_vars)
$(BM_BUILD)/unused_drv: $(BMX_DIR)/tests/unused_drv.c $(BMX_DIR)/tests/guarded.h $(BM_BUILD)/platform/unused.o $(BM_BUILD)/platform/util.o
	$(A64_CC) $(VEC_ATTACK_LD) $(filter-out %.h,$^) -o $@
	$(all_vars)

# The reader of LLM.CFG (cfg.asm, cfg.s) against tie's own
$(BMX_BUILD)/cfg_drv: $(BMX_DIR)/tests/cfg_drv.c $(BMX_DIR)/tests/guarded.h $(BMX_BUILD)/platform/cfg.o $(BMX_BUILD)/platform/util.o
	$(BMX_CC) $(VEC_ATTACK_LD) $(filter-out %.h,$^) -o $@
	$(all_vars)
$(BM_BUILD)/cfg_drv: $(BMX_DIR)/tests/cfg_drv.c $(BMX_DIR)/tests/guarded.h $(BM_BUILD)/platform/cfg.o $(BM_BUILD)/platform/util.o
	$(A64_CC) $(VEC_ATTACK_LD) $(filter-out %.h,$^) -o $@
	$(all_vars)
