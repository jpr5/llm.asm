# A no-OS CPU image without the other models' code (scripts/image_parts.py) in QEMU: every kind of request that the API takes,
# against the engine and the Go server on Linux, over HTTPS.  A part that the API needs and the image doesn't have stops it.
CUT_DIR   := $(BUILD)/image_cut
CUT_MODEL  = $(firstword $(BM_TEST_MODELS))
CUT_BUILD  = TRY=yes $(PYTHON) scripts/image_parts.py build $(CUT_MODEL) any $(abspath $(CUT_DIR))
.PHONY: test-baremetal-cut-a64 test-baremetal-cut-x86
test-baremetal-cut-a64: tls-sources $(A64_DUAL_TARGET) $(BUILD)/server/server $(WORKER_DEP)
	$(MAKE) tls TLS_ARCHS=aarch64
	RAW_ARCH=arm64 $(CUT_BUILD)
	$(BM_TLS_TEST) server --efi $(CUT_DIR)/BOOTAA64.EFI --qemu "$(BM_QEMU)" --linux $(A64_DUAL_TARGET) --run "$(A64_RUN)" \
		--model $(CUT_MODEL) --smp $(BM_TEST_SMP) --go-server $(BUILD)/server/server
test-baremetal-cut-x86: tls-sources $(TARGET) $(BUILD)/server/server $(WORKER_DEP)
	$(MAKE) tls TLS_ARCHS=x86_64
	RAW_ARCH=amd64 $(CUT_BUILD)
	$(BMX_TLS_TEST) server --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(CUT_DIR)/BOOTX64.EFI --linux $(TARGET) \
		--run "$(X86_RUN)" --model $(CUT_MODEL) --smp $(BM_TEST_SMP) --go-server $(BUILD)/server/server
