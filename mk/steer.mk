# Steering (docs/STEERING.md): what the engines include for it, and its tests
$(BUILD)/main.o $(Q35_BUILD)/main.o: $(SHARED_DIR)/steernone.inc $(SHARED_DIR)/steerload.inc $(SHARED_DIR)/steercheck.inc $(SHARED_DIR)/steer_rules.inc
$(BUILD)/transformer.o $(Q35_BUILD)/transformer.o $(OS_BUILD)/transformer.o: $(SHARED_DIR)/steer.inc
$(A64_BUILD)/main.o: $(A64_DIR)/steernone.inc $(A64_DIR)/steerload.inc $(A64_DIR)/steercheck.inc $(SHARED_DIR)/steer_rules.inc
$(A64_BUILD)/transformer.o $(BM_BUILD)/engine/transformer.o: $(A64_DIR)/steer.inc

# Steering (docs/STEERING.md) in this machine's engine: the reference's logits, the same bytes on every chip, broken plans refused
STEER_BIN ?= $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_DUAL_TARGET))
.PHONY: test-steer
test-steer: $(STEER_BIN) $(BUILD)/tie $(BUILD)/server/server $(GGUF_DIR)/gguf.json
	$(PYTHON) tests/steer/steer_test.py --bin $(STEER_BIN) --tie $(BUILD)/tie --gguf $(GGUF_DIR)/synth-g10-f32.gguf
	$(PYTHON) tests/steer/steer_test.py --bin $(STEER_BIN) --tie $(BUILD)/tie --gguf $(GGUF_DIR)/synth-g2-q4k.gguf
	$(PYTHON) tests/steer/server_test.py --bin $(STEER_BIN) --server $(BUILD)/server/server --tie $(BUILD)/tie --gguf $(GGUF_DIR)/synth-g2-q4k.gguf

# the two routines of steering by themselves: their arithmetic to the bit, weightless' own files and numbers, broken plans
$(BUILD)/steer/kernel.so: tests/steer/kernel.asm tests/steer/kernel.s $(SHARED_DIR)/steer.inc $(SHARED_DIR)/steercheck.inc $(SHARED_DIR)/steer_rules.inc $(A64_DIR)/steer.inc $(A64_DIR)/steercheck.inc
	mkdir -p $(@D)
ifeq ($(HOST_ARCH),x86_64)
	$(NASM) -f elf64 -I$(SHARED_DIR)/ tests/steer/kernel.asm -o $(@D)/kernel.o
else
	as -march=armv8.2-a+dotprod -I$(A64_DIR) -I$(SHARED_DIR) tests/steer/kernel.s -o $(@D)/kernel.o
endif
	objcopy -L g_steer_tab -L g_steer_flags $(@D)/kernel.o
	ld -shared -z noexecstack -o $@ $(@D)/kernel.o

.PHONY: test-steer-kernel
STEER_SECONDS ?= 20
test-steer-kernel: $(BUILD)/steer/kernel.so $(BUILD)/tie
	$(PYTHON) tests/steer/kernel_test.py --lib $(BUILD)/steer/kernel.so --tie $(BUILD)/tie --seconds $(STEER_SECONDS)

# steering in every family, against the exact-mode reference, byte for byte
.PHONY: test-steer-families
STEER_FAMILIES_OPTS ?=
test-steer-families: $(STEER_BIN) $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET)) $(BUILD)/tie
	$(PYTHON) tests/steer/families_test.py --lib-dir $(BUILD)/exact/ref --tie $(BUILD)/tie --bin $(STEER_BIN) $(if $(filter x86_64,$(HOST_ARCH)),--bin35 $(Q35_TARGET)) $(STEER_FAMILIES_OPTS)

# requests that choose their file and strength, mixed in the worker's slots, each against an engine with that file alone
.PHONY: test-steer-choice
STEER_CHOICE_OPTS ?=
test-steer-choice: $(STEER_BIN) $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET)) $(BUILD)/tie
	$(PYTHON) tests/steer/choice_test.py --tie $(BUILD)/tie --bin $(STEER_BIN) $(if $(filter x86_64,$(HOST_ARCH)),--bin35 $(Q35_TARGET)) $(STEER_CHOICE_OPTS)

# the engine and the server without the module (make STEERING=0; tie build without --steering): the same answers, and a line for who wants it to steer
.PHONY: test-steer-plain
STEER_PLAIN = $(patsubst $(BUILD)/%,build/plain/%,$(1))
test-steer-plain: $(STEER_BIN) $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET))
	$(MAKE) STEERING=0 $(call STEER_PLAIN,$^)
	cd tests/steer && $(PYTHON) plain_test.py --bin ../../$(STEER_BIN) --plain ../../$(call STEER_PLAIN,$(STEER_BIN)) $(if $(filter x86_64,$(HOST_ARCH)),--bin35 ../../$(Q35_TARGET) \
		--plain35 ../../$(call STEER_PLAIN,$(Q35_TARGET)) --objects ../../build/plain ../../build/plain/q35,--objects ../../$(call STEER_PLAIN,$(A64_BUILD)))
	cd server && $(GO_ENV) $(GO) vet -tags nosteer . && $(GO_ENV) $(GO_TEST) -count=1 -tags nosteer -run 'NoSteer|Receipt|Models' .

# steering in the image without an operating system, under QEMU: the answers, receipts and refusals of the server, and what doesn't start
.PHONY: test-steer-image-a64 test-steer-image-x86
test-steer-image-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/tie $(BUILD)/server/server $(GGUF_DIR)/gguf.json
	$(PYTHON) tests/steer/image_test.py --efi $< --linux $(A64_DUAL_TARGET) --run "$(A64_RUN)" --tie $(BUILD)/tie --go-server $(BUILD)/server/server \
		--qemu "$(BM_QEMU)" --model $(GGUF_DIR)/synth-g2-q4k.gguf
test-steer-image-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(BUILD)/tie $(BUILD)/server/server $(GGUF_DIR)/gguf.json
	$(PYTHON) tests/steer/image_test.py --arch x86 --fw $(BMX_FW) --efi $< --linux $(TARGET) --run "$(X86_RUN)" --tie $(BUILD)/tie --go-server $(BUILD)/server/server \
		--qemu "$(BMX_QEMU)" --model $(GGUF_DIR)/synth-g2-q4k.gguf

# and with a small file of every kind of model that is steered: requests that choose, against the server
.PHONY: test-steer-image-kinds-a64 test-steer-image-kinds-x86
STEER_KINDS = $(filter-out %/synth-ink.gguf,$(CHAT_MODELS))
# STEER_PART=1/2: every second one
STEER_SHARE = $(shell printf '%s\n' $(1) | awk -v p='$(STEER_PART)' 'BEGIN { split(p, a, "/") } p == "" || NR % a[2] == a[1] % a[2]')
test-steer-image-kinds-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/tie $(BUILD)/server/server $(GGUF_DIR)/gguf.json $(CHAT_DIR)/stamp
	@bad=0; for m in $(call STEER_SHARE,$(STEER_KINDS) $(CHAT_Q35)); do echo "== $$m"; $(PYTHON) tests/steer/image_test.py --answers --efi $< --linux $(A64_DUAL_TARGET) --run "$(A64_RUN)" \
		--tie $(BUILD)/tie --go-server $(BUILD)/server/server --qemu "$(BM_QEMU)" --model $$m || bad=1; done; exit $$bad
test-steer-image-kinds-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(BUILD)/tie $(BUILD)/server/server $(GGUF_DIR)/gguf.json $(CHAT_DIR)/stamp
	@bad=0; for m in $(call STEER_SHARE,$(STEER_KINDS)); do echo "== $$m"; $(PYTHON) tests/steer/image_test.py --answers --arch x86 --fw $(BMX_FW) --efi $< --linux $(TARGET) --run "$(X86_RUN)" \
		--tie $(BUILD)/tie --go-server $(BUILD)/server/server --qemu "$(BMX_QEMU)" --model $$m || bad=1; done; exit $$bad

# steering files and plans changed at random (scripts/fuzz_steer.py), for STEER_FUZZ_SECONDS; what fails is kept in $(FUZZ_FILES_KEEP)
.PHONY: fuzz-steer test-steer-all
STEER_FUZZ_SECONDS ?= 60
fuzz-steer: $(STEER_BIN) $(BUILD)/tie $(GUARD_RUN)
	$(PYTHON) scripts/fuzz_steer.py --tie $(BUILD)/tie --bin $(STEER_BIN) $(GUARD) --seconds $(STEER_FUZZ_SECONDS) --seed $(FUZZ_FILES_SEED) --jobs $(FUZZ_FILES_JOBS) --keep $(FUZZ_FILES_KEEP)
test-steer-all: test-steer test-steer-kernel test-steer-families test-steer-choice test-steer-plain fuzz-steer
