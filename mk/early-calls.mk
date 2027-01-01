# No system call in the no-OS CPU images before the firmware is left (tests/security/early_calls.py)
.PHONY: test-early-calls-x86 test-early-calls-a64
test-early-calls-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(BMX_BUILD)/asmllm-qwen35/BOOTX64.EFI
	$(PYTHON) tests/security/early_calls.py $(X86_OBJCOPY:objcopy=objdump) $(patsubst %/BOOTX64.EFI,%/image.elf,$^)
test-early-calls-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI
	$(PYTHON) tests/security/early_calls.py $(A64_OBJCOPY:objcopy=objdump) $(patsubst %/BOOTAA64.EFI,%/image.elf,$^)
