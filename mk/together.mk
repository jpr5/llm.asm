# From the HTTP API to the CPU engine's slots, at random (gpu/vfio/slots_server_test.py): every answer, and every refusal, is the one that a
# request has alone, with kept prompts of several owners, clients that leave, and an engine that is killed.  test-together has the engine alone
.PHONY: test-together-server
TOGETHER_CPU = $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_DUAL_TARGET))
$(BUILD)/together/synth-q3-tools.gguf: tests/exact/gpu/gen_fam_gguf.py
	@mkdir -p $(dir $@)
	$(PYTHON) $< --out $(dir $@) --only $(notdir $@) > /dev/null
test-together-server: $(TOGETHER_CPU) $(BUILD)/server/server $(BUILD)/together/synth-q3-tools.gguf
	$(PYTHON) gpu/vfio/slots_server_test.py --server $(BUILD)/server/server --gpu $(TOGETHER_CPU) --model $(BUILD)/together/synth-q3-tools.gguf --slow 4 $(TOGETHER_SERVER_OPTS)

# The same question of the server and this machine's engine, with the prompts that it keeps: whatever another client sends, all that one gets stays the same.
# Then both as one client, whose own prompts it may go on from: the numbers have to move, or the program sees nothing
.PHONY: test-others-text
test-others-text: $(TOGETHER_CPU) $(BUILD)/server/server $(BUILD)/together/synth-q3-tools.gguf
	$(PYTHON) tests/security/others_text.py --server $(BUILD)/server/server --engine $(TOGETHER_CPU) --model $(BUILD)/together/synth-q3-tools.gguf
	$(PYTHON) tests/security/others_text.py --server $(BUILD)/server/server --engine $(TOGETHER_CPU) --model $(BUILD)/together/synth-q3-tools.gguf --share

# What comes only under load (tests/pressure_test.py): the two tests above, 4 at once on every 4 CPUs whose threads are interrupted some thousand
# times a second, every model with other seeds, for as long as PRESSURE_OPTS says (--minutes 10).  Half of the machine's CPUs; it stops at its limit
.PHONY: test-pressure
test-pressure: $(TOGETHER_CPU) $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET)) $(BUILD)/server/server $(BUILD)/together/synth-q3-tools.gguf
	$(PYTHON) tests/pressure_test.py --bin $(TOGETHER_CPU) $(if $(filter x86_64,$(HOST_ARCH)),--bin35 $(Q35_TARGET)) --server $(BUILD)/server/server --model $(BUILD)/together/synth-q3-tools.gguf $(PRESSURE_OPTS)
