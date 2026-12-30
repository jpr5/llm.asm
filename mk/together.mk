# From the HTTP API to the CPU engine's slots, at random (gpu/vfio/slots_server_test.py): every answer, and every refusal, is the one that a
# request has alone, with kept prompts of several owners, clients that leave, and an engine that is killed.  test-together has the engine alone
.PHONY: test-together-server
TOGETHER_CPU = $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_DUAL_TARGET))
$(BUILD)/together/synth-q3-tools.gguf: tests/exact/gpu/gen_fam_gguf.py
	@mkdir -p $(dir $@)
	$(PYTHON) $< --out $(dir $@) --only $(notdir $@) > /dev/null
test-together-server: $(TOGETHER_CPU) $(BUILD)/server/server $(BUILD)/together/synth-q3-tools.gguf
	$(PYTHON) gpu/vfio/slots_server_test.py --server $(BUILD)/server/server --gpu $(TOGETHER_CPU) --model $(BUILD)/together/synth-q3-tools.gguf --slow 4 $(TOGETHER_SERVER_OPTS)
