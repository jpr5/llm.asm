# The model check of the no-OS images against a firmware and a disk that a Linux program plays (x86/baremetal/tests/check_test.c,
# linked with the images' own objects): on x86-64 with the GPU images' second file and what is read after ExitBootServices
CHECK_OBJS_X86 := $(addprefix $(BMX_BUILD)/platform-gpu/,$(addsuffix .o,verify parts util late ple))
CHECK_OBJS_A64 := $(addprefix $(BM_BUILD)/platform/,$(addsuffix .o,verify parts util))
$(BMX_BUILD)/check_test: $(BMX_DIR)/tests/check_test.c $(BMX_DIR)/tests/guarded.h $(CHECK_OBJS_X86) $(BMX_BUILD)/platform-gpu/efi.o
	$(X86_OBJCOPY) --globalize-symbol=g_efi_root --globalize-symbol=g_efi_model $(BMX_BUILD)/platform-gpu/efi.o $@.efi.o
	$(BMX_CC) $(VEC_ATTACK_LD) $< $(CHECK_OBJS_X86) $@.efi.o -o $@
$(BM_BUILD)/check_test: $(BMX_DIR)/tests/check_test.c $(BMX_DIR)/tests/guarded.h $(CHECK_OBJS_A64) $(BM_BUILD)/platform/efi.o
	$(A64_OBJCOPY) --globalize-symbol=g_efi_root --globalize-symbol=g_efi_model $(BM_BUILD)/platform/efi.o $@.efi.o
	$(A64_CC) $(VEC_ATTACK_LD) $< $(CHECK_OBJS_A64) $@.efi.o -o $@
.PHONY: test-model-check-x86 test-model-check-a64
test-model-check-x86: $(BMX_BUILD)/check_test
	$(BMX_MOCK_RUN) $<
test-model-check-a64: $(BM_BUILD)/check_test
	$(A64_RUN) $<
