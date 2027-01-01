# Nothing is asked of a part of an engine before the start has come to it (tests/security/start_order.py): the linked programs are read, not run
.PHONY: test-start-order-x86 test-start-order-a64 test-start-order-gpu test-start-order-mac
START_ORDER = $(PYTHON) tests/security/start_order.py
test-start-order-x86: $(TARGET)-dbg $(Q35_TARGET)-dbg
	$(START_ORDER) x86-64=$(TARGET)-dbg x86-64=$(Q35_TARGET)-dbg
$(A64_BUILD)/start-order/asm-llm: $(subst @MM@,$(A64_DDIR)/matmul.o,$(A64_P1_TMPL))
	mkdir -p $(@D)
	$(A64_LD) $(filter-out -s,$(A64_P1_LDFLAGS)) $^ -o $@
# ... of the ARM64 CPU engine, and the ARM64 engine for NVIDIA GPUs (a DGX Spark)
test-start-order-a64: $(A64_BUILD)/start-order/asm-llm
	BUILD_DIR=$(A64_BUILD)/start-order TOOL=$(A64_PREFIX) sh gpu/arm64/build.sh > /dev/null
	$(START_ORDER) --objdump $(A64_PREFIX)objdump arm64=$< spark=$(A64_BUILD)/start-order/tie-nv
# ... of the container's workers, and of the op runtime with each family of cards' kernels
test-start-order-gpu:
	STRIP= sh scripts/gpu/vfio.sh nvidia-linux > /dev/null
	STRIP= sh scripts/gpu/vfio.sh amd-v710 > /dev/null
	$(START_ORDER) nvidia=$(BUILD)/gpu/vfio/nvidia-linux/tie-gpu amd=$(BUILD)/gpu/vfio/amd-v710/tie-gpu programs= \
		$(foreach p,ops ops_sm120 ops_sm70,ops=$(BUILD)/gpu/$(p)/tieops) ops=$(BUILD)/gpu/ops_gfx11/tieops-null
test-start-order-mac:
	sh scripts/metal/build.sh null
	$(START_ORDER) mac=build/metal/null/tie-metal
