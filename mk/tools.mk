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

# The chat templates in the files that people download, against the forms of prompt that TIE has (go, and the network: headers alone)
.PHONY: test-chat-templates
test-chat-templates:
	$(PYTHON) scripts/scan_templates.py

# The GPU engine's front end (gpu/bm/front.asm: the containers' and the no-OS images') on files whose template is a form of its
# own: READY says of it what the CPU engine's does, and the ids of its prompts are the same.  x86-64 Linux, no GPU.  test-metal-chat-forms: what READY says of such files on a
# Mac, whose worker has its own code for it; no GPU either
FRONT_FORMS = $(GGUF_DIR)/synth-q3n.gguf $(MOE_DIR)/synth-q3-2507.gguf $(MOE_DIR)/synth-q4-coder.gguf
.PHONY: test-gpu-chat-forms test-metal-chat-forms
test-gpu-chat-forms: $(TARGET) $(Q35_TARGET) $(BUILD)/server/server $(GGUF_DIR)/gguf.json $(MOE_DIR)/moe.json
	sh scripts/gpu/vfio.sh nvidia-linux
	$(PYTHON) gpu/vfio/front_test.py --server $(BUILD)/server/server --cpu $(TARGET) --cpu35 $(Q35_TARGET) --front $(BUILD)/gpu/vfio/nvidia-linux/front $(FRONT_FORMS)
	$(PROMPT_IDS) --front $(BUILD)/gpu/vfio/nvidia-linux/front
test-metal-chat-forms:
	sh scripts/metal/build.sh null
	$(PYTHON) $(A64_DIR)/tests/forms_test.py build/metal/null/tie-metal

# The recorded answers' prompts as token ids, with each model's own words and without its weights: this machine's engine behind the server
# (and in test-gpu-chat-forms the GPU engine's front end).  After a new recorded model: scripts/record_prompt_words.py
.PHONY: test-prompt-ids
PROMPT_IDS = $(PYTHON) tests/exact/prompt_ids_test.py --server $(BUILD)/server/server $(if $(filter x86_64,$(HOST_ARCH)),--engine $(TARGET) --engine35 $(Q35_TARGET),--engine $(A64_DUAL_TARGET))
test-prompt-ids: $(BUILD)/server/server $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_DUAL_TARGET))
	$(PROMPT_IDS)
	$(PROMPT_IDS) --planted
