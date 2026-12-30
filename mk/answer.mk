# The objects of test-vec-attack, a whole request at a time: the answers of the images against the server's
# (x86/baremetal/tests/answer_drv.c, server/answer_asm_test.go)
answer_objs = $(addprefix $(1)/platform/,$(addsuffix .o,api msgs tools rulevm vec decide http fmt receipt sha256 util keep))
$(BMX_BUILD)/answer_drv: $(BMX_DIR)/tests/answer_drv.c $(call answer_objs,$(BMX_BUILD))
	$(BMX_CC) $(VEC_ATTACK_LD) $(filter-out %.h,$^) -o $@
$(BM_BUILD)/answer_drv: $(BMX_DIR)/tests/answer_drv.c $(call answer_objs,$(BM_BUILD))
	$(A64_CC) $(VEC_ATTACK_LD) $(filter-out %.h,$^) -o $@
.PHONY: test-answer-x86 test-answer-a64
test-answer-x86: $(BMX_BUILD)/answer_drv
	cd server && ANSWER_DRV="$(strip $(BMX_MOCK_RUN) $(abspath $<))" $(GO) test -count=1 -v -run '^TestAnswerAsm' .
test-answer-a64: $(BM_BUILD)/answer_drv
	cd server && ANSWER_DRV="$(strip $(A64_RUN) $(abspath $<))" $(GO) test -count=1 -v -run '^TestAnswerAsm' .
