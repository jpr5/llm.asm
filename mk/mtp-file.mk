# a model whose guessing layer lies in a file of its own (shared/parts_mtp.inc, aarch64/parts_mtp.inc, shared/mtp_rules.inc)
.PHONY: test-mtp-file
ifeq ($(HOST_ARCH),x86_64)
test-mtp-file: $(TARGET) $(Q35_TARGET)
	$(PYTHON) tests/mtp_file_test.py --engine "x86-64=$(Q35_TARGET)" --other "x86-64, the default build=$(TARGET)"
else
test-mtp-file: $(A64_DUAL_TARGET)
	$(PYTHON) tests/mtp_file_test.py --engine "arm64=$(strip $(A64_RUN) $(A64_DUAL_TARGET))"
endif
# the same with the GPU containers' engine, without a GPU: it maps the two files as one (gpu/vfio/cpuparts.asm)
.PHONY: test-mtp-file-gpu
test-mtp-file-gpu:
	sh scripts/gpu/null_linux.sh
	$(NASM) -f elf64 -I$(SHARED_DIR)/ gpu/vfio/cpuparts.asm -o $(BUILD)/gpu/cpuparts.o
	$(NASM) -f elf64 -I$(SHARED_DIR)/ shared/model_gate.asm -o $(BUILD)/gpu/model_gate.o
	$(CC) -O1 -Wall -Werror -no-pie -o $(BUILD)/gpu/mtp_map tests/mtp_map.c $(BUILD)/gpu/cpuparts.o $(BUILD)/gpu/model_gate.o
	$(PYTHON) tests/mtp_file_test.py --starts nvidia=$(BUILD)/gpu/vfio/null-linux/tie-gpu --map $(BUILD)/gpu/mtp_map
# the same on a Mac's GPU
.PHONY: test-metal-mtp-file
test-metal-mtp-file: metal
	$(PYTHON) tests/mtp_file_test.py --metal build/metal/tie-metal --jobs 2
