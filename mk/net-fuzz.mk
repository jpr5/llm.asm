# From a frame to an answer: the no-OS images' network, HTTP and JSON code as one Linux program, at random, guided by what an input
# reaches (x86/baremetal/tests/net_fuzz.c); a name that no object has stops the link.  It is a new part of the images, or one that net_fuzz.c stands in for.  NET_FUZZ_DIR keeps what was found from one run to the next; a fault's input is in its fault/
NET_FUZZ_SECONDS ?= 600
NET_FUZZ_JOBS    ?= $(shell nproc 2>/dev/null || echo 4)
NET_FUZZ_DIR     ?= $(BUILD)/net-fuzz-$(1)
NET_FUZZ_NAMES := eth_input md_parse md_userdata md_tcp cfg_parse g_dhcp_xid g_dhcp_state http_conn g_net_mask g_net_gw g_net_ip g_tcp_port
NET_FUZZ_OBJS  := net tcp http rest metadata cfg api vec decide msgs tools unused rulevm fmt receipt sha256 siphash util keep steer
# $(1) x86 or a64, $(2) the images' objects, $(3) compiler, $(4) objcopy, $(5) objdump
define net_fuzz_rules
$(2)/net_fuzz: $(BMX_DIR)/tests/net_fuzz.c $(BMX_DIR)/tests/net_fuzz.py $(BMX_DIR)/tests/guarded.h $(foreach o,$(NET_FUZZ_OBJS),$(2)/platform/$(o).o)
	for o in $(NET_FUZZ_OBJS); do $(4) $(addprefix --globalize-symbol=,$(NET_FUZZ_NAMES)) $(2)/platform/$$$$o.o $$@.$$$$o.o || exit 1; done
	$(3) $(VEC_ATTACK_LD) -include stdarg.h -Wl,-Map=$$@.map $$< $(foreach o,$(NET_FUZZ_OBJS),$$@.$(o).o) -Wl,--unresolved-symbols=report-all -o $$@
	$$(PYTHON) $(BMX_DIR)/tests/net_fuzz.py blocks $$@ $$@.map $(5) > $$@.blocks
.PHONY: fuzz-images-$(1)
fuzz-images-$(1): $(2)/net_fuzz
	$$< $$<.blocks $$(call NET_FUZZ_DIR,$(1)) $$(NET_FUZZ_SECONDS) $$(NET_FUZZ_JOBS) $$(NET_FUZZ_SEED)
	$$(PYTHON) $(BMX_DIR)/tests/net_fuzz.py reached $$< $$<.map $$(call NET_FUZZ_DIR,$(1))/reached
endef
$(eval $(call net_fuzz_rules,x86,$(BMX_BUILD),$(BMX_CC),$(X86_OBJCOPY),objdump))
$(eval $(call net_fuzz_rules,a64,$(BM_BUILD),$(A64_CC),$(A64_OBJCOPY),objdump))

# What the server refuses, sent to the images' same way from a frame to an answer (net_fuzz serve): the same status, the same error
# (server/refused_test.go); and what an answer tells one client about another one's text (server/others_asm_test.go)
.PHONY: test-refused-x86 test-refused-a64
test-refused-x86: $(BMX_BUILD)/net_fuzz
	cd server && NET_DRV="$(strip $(BMX_MOCK_RUN) $(abspath $<))" $(GO) test -count=1 -v -run '^Test(RefusedAsm|RefusedAsmSpelled|OthersTextAsm|LimitsAsm)$$' .
test-refused-a64: $(BM_BUILD)/net_fuzz
	cd server && NET_DRV="$(strip $(A64_RUN) $(abspath $<))" $(GO) test -count=1 -v -run '^Test(RefusedAsm|RefusedAsmSpelled|OthersTextAsm|LimitsAsm)$$' .

# The question of test-others-text to a no-OS image with the real engine and what its slots keep
.PHONY: test-baremetal-others-x86 test-baremetal-others-a64
test-baremetal-others-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(BUILD)/together/synth-q3-tools.gguf
	$(PYTHON) $(BM_DIR)/tests/multi_test.py $(subst echo/BOOT,asmllm/BOOT,$(BMX_TEST_ARGS)) --model-efi $< --others $(BUILD)/together/synth-q3-tools.gguf others
test-baremetal-others-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(BUILD)/together/synth-q3-tools.gguf
	$(PYTHON) $(BM_DIR)/tests/multi_test.py --efi $< --qemu "$(BM_QEMU)" --model-efi $< --others $(BUILD)/together/synth-q3-tools.gguf others
