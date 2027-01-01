# The modules of server/internal/modules/modules.tsv, all by one test: without one, nothing of it is in the programs, and the answers are the same bytes.
#   make test-module-plain MODULE=steering      this machine's engine and the server
#   make test-modules-plain                     every module, one after the other
#   make test-module-image MODULE=receipts      the images without an operating system without it, under QEMU: the whole image's answers
#   make test-modules-images                    every module that such an image can be without
.PHONY: test-module-plain test-modules-plain
test-modules-plain:
	set -e; for m in $(foreach m,$(MODULES),$(call module_word,$(m),1)); do $(MAKE) test-module-plain MODULE=$$m; done
# MODULE_ALSO_NAME: a target with more to look at in the programs without the module NAME
MODULE_ROW = $(filter $(MODULE):%,$(MODULES))
MODULE_IS = $(call module_word,$(MODULE_ROW),$(1))
# (the programs as published, and the same in the folder of the module's other way)
MODULE_BIN = $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_DUAL_TARGET))
MODULE_OTHER = $(patsubst $(BUILD)/%,$(BUILD)/$(call MODULE_IS,5)/%,$(1))
MODULE_PLAIN = $(if $(filter 1,$(call MODULE_IS,3)),$(call MODULE_OTHER,$(1)),$(1))
MODULE_FULL = $(if $(filter 1,$(call MODULE_IS,3)),$(1),$(call MODULE_OTHER,$(1)))
# (the programs that can have it; an image is looked at for a module with "boot" in its line. Steering, in "all", has test-steer-image)
MODULE_PARTS = $(subst $(comma), ,$(call MODULE_IS,7))
MODULE_BM = $(if $(filter x86_64,$(HOST_ARCH)),$(BMX_BUILD),$(BM_BUILD))
MODULE_EFI = $(MODULE_BM)/echo/$(if $(filter x86_64,$(HOST_ARCH)),BOOTX64.EFI,BOOTAA64.EFI)
MODULE_HAS_ENGINE = $(filter all engine,$(MODULE_PARTS))
MODULE_HAS_IMAGE = $(filter boot,$(MODULE_PARTS))
MODULE_ENGINE_TEST = --plain $(call MODULE_PLAIN,$(firstword $(MODULE_BIN))) \
	$(if $(filter x86_64,$(HOST_ARCH)),--objects x86-64=$(patsubst %/x,%,$(call MODULE_PLAIN,$(BUILD)/x)) --objects x86-64=$(call MODULE_PLAIN,$(Q35_BUILD)),--run "$(A64_RUN)" --objects ARM64=$(call MODULE_PLAIN,$(A64_BUILD)))
MODULE_IMAGE_TEST = --image "$(if $(filter x86_64,$(HOST_ARCH)),x86-64,ARM64)=$(call MODULE_PLAIN,$(MODULE_BM))" --full-image $(call MODULE_FULL,$(MODULE_BM)) \
	--qemu "$(if $(filter x86_64,$(HOST_ARCH)),$(BMX_QEMU),$(BM_QEMU))" --fw "$(if $(filter x86_64,$(HOST_ARCH)),$(BMX_FW),$(BM_FW))"
MODULE_PROGRAMS = $(if $(MODULE_HAS_ENGINE),$(MODULE_BIN)) $(if $(MODULE_HAS_IMAGE),$(MODULE_EFI))
test-module-plain: $(if $(filter all engine server,$(MODULE_PARTS)),$(MODULE_BIN)) $(if $(MODULE_ROW),$(if $(MODULE_HAS_IMAGE),$(MODULE_EFI)))
	@test -n "$(MODULE_ROW)" || { echo "MODULE is one of $(foreach m,$(MODULES),$(call module_word,$(m),1))" >&2; exit 2; }
	$(if $(strip $(MODULE_PROGRAMS)),$(MAKE) $(call MODULE_IS,2)=$(if $(filter 1,$(call MODULE_IS,3)),0,1) $(call MODULE_OTHER,$(MODULE_PROGRAMS)))
	$(PYTHON) tests/module_plain_test.py --module $(MODULE) --bin $(if $(MODULE_HAS_ENGINE),$(call MODULE_FULL,$(firstword $(MODULE_BIN))),$(firstword $(MODULE_BIN))) $(if $(filter all server,$(MODULE_PARTS)),--server) $(if $(filter tie,$(MODULE_PARTS)),--tie) \
		$(if $(MODULE_HAS_ENGINE),$(MODULE_ENGINE_TEST)) $(if $(MODULE_HAS_IMAGE),$(MODULE_IMAGE_TEST)) $(MODULE_OPTS)
	$(if $(MODULE_ALSO_$(MODULE)),$(MAKE) $(MODULE_ALSO_$(MODULE)))

# the image without an operating system and a GPU's engine without the module, on x86-64 and on ARM64 (the DGX Spark's): they build, and nothing of it
# is in their objects
.PHONY: test-module-plain-more test-modules-plain-more module-image module-gpu
MODULES_MORE := structured kept
test-modules-plain-more:
	set -e; for m in $(MODULES_MORE); do $(MAKE) test-module-plain-more MODULE=$$m; done
MODULE_X86 := $(filter x86_64,$(HOST_ARCH))
test-module-plain-more:
	@test -n "$(MODULE_ROW)"
	$(MAKE) $(call MODULE_IS,2)=0 module-image BMX_ENGINE=asmllm BM_ENGINE=asmllm
	$(MAKE) $(call MODULE_IS,2)=0 module-gpu
	$(PYTHON) tests/module_plain_test.py --module $(MODULE) --objects "image, $(if $(MODULE_X86),x86-64,ARM64)=$(call MODULE_PLAIN,$(if $(MODULE_X86),$(BMX_BUILD),$(BM_BUILD))/platform)" \
		--objects $(if $(MODULE_X86),x86-64=build/gpu/bm/null,ARM64=build/gpu/vfio/nvidia-linux-arm64/build)
module-image: $(if $(MODULE_X86),baremetal-x86,baremetal-a64)
module-gpu:
	sh scripts/gpu/vfio.sh $(if $(MODULE_X86),null,nvidia-linux-arm64)

# What the images' files of a module include, in every folder that has them
MODULE_FOLDERS = platform platform-ship platform-st platform-probe platform-cvm platform-tdxsim platform-sevsim platform-tls platform-tdxsim-tls platform-nitro-tls \
	platform-gpu platform-gpu-tls platform-gpu-cc platform-gpu-cc-tls platform-gpu-ccsim platform-gpu-ccsim-tls
$(foreach d,$(MODULE_FOLDERS),$(BMX_BUILD)/$(d)/decide.o): $(BMX_DIR)/platform/decidenone.inc $(SHARED_DIR)/decide_rules.inc
$(foreach d,$(MODULE_FOLDERS),$(BM_BUILD)/$(d)/decide.o): $(BM_DIR)/platform/decidenone.inc $(SHARED_DIR)/decide_rules.inc
$(foreach d,$(MODULE_FOLDERS),$(BMX_BUILD)/$(d)/vec.o): $(BMX_DIR)/platform/embed.inc $(BMX_DIR)/platform/embednone.inc
$(foreach d,$(MODULE_FOLDERS),$(BM_BUILD)/$(d)/vec.o): $(BM_DIR)/platform/embed.inc $(BM_DIR)/platform/embednone.inc
$(BUILD)/main.o $(Q35_BUILD)/main.o: $(SHARED_DIR)/scores.inc $(SHARED_DIR)/scoresnone.inc
$(A64_BUILD)/main.o: $(A64_DIR)/scores.inc $(A64_DIR)/scoresnone.inc

.PHONY: test-module-image test-modules-images
MODULE_BOOT = $(foreach m,$(MODULES),$(if $(filter 1,$(call module_word,$(m),3)),$(if $(filter all boot,$(subst $(comma), ,$(call module_word,$(m),7))),$(call module_word,$(m),1))))
test-modules-images:
	set -e; for m in $(MODULE_BOOT); do $(MAKE) test-module-image MODULE=$$m; done
# MODULE_ON=a64 or x86: that machine's image alone
MODULE_ON ?= a64 x86
MODULE_WHOLE = $(if $(filter a64,$(MODULE_ON)),$(BM_BUILD)/asmllm-dual/BOOTAA64.EFI) $(if $(filter x86,$(MODULE_ON)),$(BMX_BUILD)/asmllm/BOOTX64.EFI)
MODULE_QEMU_a64 = --qemu "$(BM_QEMU)"
MODULE_QEMU_x86 = --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)"
test-module-image: $(MODULE_WHOLE) $(WORKER_DEP)
	$(MAKE) $(call MODULE_IS,2)=0 $(call MODULE_OTHER,$(MODULE_WHOLE))
	$(PYTHON) tests/module_plain_test.py --module $(MODULE) $(foreach e,$(MODULE_WHOLE),--efi $(call MODULE_OTHER,$(e))=$(e))
	set -e; $(foreach m,$(MODULE_ON),$(PYTHON) $(BM_TEST_PY) without --module $(MODULE) $(MODULE_QEMU_$(m)) --efi $(call MODULE_OTHER,$(filter $(MODULE_IS_$(m)),$(MODULE_WHOLE))) \
		--whole $(filter $(MODULE_IS_$(m)),$(MODULE_WHOLE)) --model $(firstword $(BM_TEST_MODELS)) --smp 2;)
MODULE_IS_a64 := %AA64.EFI
MODULE_IS_x86 := %X64.EFI
