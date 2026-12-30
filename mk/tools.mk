# The no-OS images' code for tools: every build of rulevm reads the rules that the server's own write (go test ./internal/rules -write)
$(foreach d,platform platform-ship platform-st platform-tls,$(BM_BUILD)/$(d)/rulevm.o): $(SHARED_DIR)/tool_rules.inc
$(foreach d,platform platform-ship platform-st platform-tls,$(BM_BUILD)/$(d)/api.o $(BM_BUILD)/$(d)/tools.o): $(BM_DIR)/platform/job.inc
$(foreach d,platform platform-ship platform-st platform-probe platform-cvm platform-tls platform-nitro-tls platform-gpu platform-gpu-tls platform-gpu-cc platform-gpu-cc-tls platform-gpu-ccsim platform-gpu-ccsim-tls platform-tdxsim platform-tdxsim-tls platform-sevsim,$(BMX_BUILD)/$(d)/rulevm.o): $(SHARED_DIR)/tool_rules.inc
$(foreach d,platform platform-ship platform-st platform-probe platform-cvm platform-tls platform-nitro-tls platform-gpu platform-gpu-tls platform-gpu-cc platform-gpu-cc-tls platform-gpu-ccsim platform-gpu-ccsim-tls platform-tdxsim platform-tdxsim-tls platform-sevsim,$(BMX_BUILD)/$(d)/api.o $(BMX_BUILD)/$(d)/tools.o): $(BMX_DIR)/platform/job.inc
# The images' rules for tools alone (rulevm.asm, rulevm.s: shared/tool_rules.inc, which the server's rules write), against the
# server's (x86/baremetal/tests/rules_drv.c, server/rules_asm_test.go)
$(BMX_BUILD)/rules_drv $(BM_BUILD)/rules_drv: $(BMX_DIR)/tests/guarded.h
rules_objs = $(addprefix $(1)/platform/,$(addsuffix .o,rulevm fmt sha256 util))
$(BMX_BUILD)/rules_drv: $(BMX_DIR)/tests/rules_drv.c $(call rules_objs,$(BMX_BUILD))
	$(BMX_CC) $(VEC_ATTACK_LD) $(filter-out %.h,$^) -o $@
$(BM_BUILD)/rules_drv: $(BMX_DIR)/tests/rules_drv.c $(call rules_objs,$(BM_BUILD))
	$(A64_CC) $(VEC_ATTACK_LD) $(filter-out %.h,$^) -o $@
# and as an image for one model has it, with the rules of its kind alone
RULE_KINDS := $(patsubst RK_%$(comma),%,$(filter RK_%,$(shell grep '^TR_NUM RK_' $(SHARED_DIR)/tool_rules.inc | grep -v RK_ALL)))
rules_kind = $$(sed -n 's/^TR_NUM RK_$*, //p' $(SHARED_DIR)/tool_rules.inc)
$(BMX_BUILD)/rules_drv_%: $(BMX_DIR)/tests/rules_drv.c $(BMX_BUILD)/rules_drv $(BMX_DIR)/platform/rulevm.asm $(SHARED_DIR)/tool_rules.inc
	$(BMX_NASM) -DTR_KINDS=$(rules_kind) $(BMX_DIR)/platform/rulevm.asm -o $@.o
	$(BMX_CC) $(VEC_ATTACK_LD) $< $@.o $(filter-out %/rulevm.o,$(call rules_objs,$(BMX_BUILD))) -o $@
$(BM_BUILD)/rules_drv_%: $(BMX_DIR)/tests/rules_drv.c $(BM_BUILD)/rules_drv $(BM_DIR)/platform/rulevm.s $(SHARED_DIR)/tool_rules.inc
	$(A64_AS) $(BM_ASFLAGS) --defsym TR_KINDS=$(rules_kind) $(BM_DIR)/platform/rulevm.s -o $@.o
	$(A64_CC) $(VEC_ATTACK_LD) $< $@.o $(filter-out %/rulevm.o,$(call rules_objs,$(BM_BUILD))) -o $@
.PHONY: test-rules-x86 test-rules-a64
test-rules-x86: $(BMX_BUILD)/rules_drv $(RULE_KINDS:%=$(BMX_BUILD)/rules_drv_%)
	cd server && RULES_DRV="$(strip $(BMX_MOCK_RUN) $(abspath $<))" RULES_KINDS="$(strip $(BMX_MOCK_RUN) $(abspath $<))_" $(GO) test -count=1 -v -run '^TestRulesAsm' .
test-rules-a64: $(BM_BUILD)/rules_drv $(RULE_KINDS:%=$(BM_BUILD)/rules_drv_%)
	cd server && RULES_DRV="$(strip $(A64_RUN) $(abspath $<))" RULES_KINDS="$(strip $(A64_RUN) $(abspath $<))_" $(GO) test -count=1 -v -run '^TestRulesAsm' .
