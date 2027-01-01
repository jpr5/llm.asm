# The one gate for model files: this machine's body (shared/model_gate.asm, aarch64/model_gate.s) against tests/gate/gate_test.py's
.PHONY: test-gate-x86 test-gate-a64 test-gate-go test-gate-image-x86 test-gate-image-a64
$(BUILD)/model_gate.o $(A64_BUILD)/model_gate.o: $(SHARED_DIR)/model_rules.inc
$(A64_BUILD)/model_gate.o $(A64_BUILD)/transformer.o $(A64_BUILD)/gguf.o: $(A64_DIR)/model_gate.inc
test-gate-x86: $(BUILD)/model_gate.o tests/gate/gate_drv.c
	$(CC) -O2 -Wall -Wextra -o $(BUILD)/gate_drv tests/gate/gate_drv.c $<
	$(PYTHON) tests/gate/gate_test.py --drv "x86=$(X86_RUN) $(BUILD)/gate_drv" $(GATE_FILES)
test-gate-a64: $(A64_BUILD)/model_gate.o tests/gate/gate_drv.c
	$(A64_CC) -O2 -Wall -Wextra -static -o $(A64_BUILD)/gate_drv tests/gate/gate_drv.c $<
	$(PYTHON) tests/gate/gate_test.py --drv "a64=$(A64_RUN) $(A64_BUILD)/gate_drv" $(GATE_FILES)
test-gate-go:
	cd server && CGO_ENABLED=0 go test -c -o $(abspath $(BUILD))/gate_go ./internal/modelgate
	$(PYTHON) tests/gate/gate_test.py --drv "go=env GATE_DRV=1 $(BUILD)/gate_go" $(GATE_FILES)
# The images without an operating system: a start for each reason, with the same line on the console as every other engine gives
$(BUILD)/gate/gate.json: tests/gate/gate_test.py $(SHARED_DIR)/model_rules.inc
	$(PYTHON) tests/gate/gate_test.py --bad $(@D)
test-gate-image-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(BUILD)/gate/gate.json $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_TEST_PY) load --efi $< --linux $(A64_DUAL_TARGET) --run "$(A64_RUN)" --model $(GGUF_DIR)/synth-g4-mix.gguf --smp 2 --bad $(BUILD)/gate/gate.json --bad-only
test-gate-image-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(BUILD)/gate/gate.json $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_TEST_PY) load $(BMX_TEST_ENG) --model $(GGUF_DIR)/synth-g4-mix.gguf --smp 2 --timeout 1200 --bad $(BUILD)/gate/gate.json --bad-only
