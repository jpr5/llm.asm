# Steering on the NVIDIA engine (docs/STEERING.md), without a GPU: the kernel on the SASS emulator, a whole model's launches there
# against the CPU engine with the same plan, on both packs; and the container's worker and server in front of a GPU that is none
.PHONY: test-gpu-builds test-gpu-steer test-gpu-steer-plain test-gpu-steer-kernel test-gpu-steer-sm120 test-gpu-steer-gfx11 test-gpu-steer-families-1 test-gpu-steer-families-2 test-gpu-steer-families-3 test-gpu-steer-worker
.PHONY: test-gpu-steer-kernel-sm86 test-gpu-steer-kernel-sm120
test-gpu-steer-kernel: test-gpu-steer-kernel-sm86 test-gpu-steer-kernel-sm120
test-gpu-steer-kernel-sm86:
	$(PYTHON) tests/exact/gpu/test_xsteer.py
test-gpu-steer-kernel-sm120:
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_xsteer.py
test-gpu-steer: $(TARGET) $(BUILD)/tie
	sh scripts/gpu/test_steer.sh
# (an engine without the module, as tie build takes without --steering)
test-gpu-steer-plain: $(TARGET) $(BUILD)/tie
	STEERING=0 PART=plain sh scripts/gpu/test_steer.sh plain
# every GPU's engine assembles and links, with the module and without it (one after the other: they share build/gpu/ops-src;
# GPU_BUILDS: patterns of their names, for a part of them)
GPU_BUILDS ?= ops ops_*
test-gpu-builds:
	@mkdir -p $(BUILD); for f in $(patsubst %,scripts/gpu/%.sh,$(GPU_BUILDS)); do for s in 1 0; do \
		STEERING=$$s sh $$f > $(BUILD)/gpu-build.log 2>&1 || { cat $(BUILD)/gpu-build.log; echo "FAIL: STEERING=$$s $$f"; exit 1; }; \
		echo "ok   STEERING=$$s $$f"; done; done
test-gpu-steer-sm120: $(TARGET) $(BUILD)/tie
	PACK=sm120 sh scripts/gpu/test_steer.sh all ffn
# AMD's, on its emulator: the kernel, then a whole model against the CPU engine
test-gpu-steer-gfx11: $(TARGET) $(BUILD)/tie
	$(PYTHON) gpu/bm/kernels/gfx11/tests/test_kernels.py -k steer
	PACK=gfx11 sh scripts/gpu/test_steer.sh
# every other family, in three parts that run side by side
STEER_FAMILIES_1 := qwen4-ud
STEER_FAMILIES_2 := synth-gptoss synth-gptoss-q8 synth-gh-g4 synth-mu-g16 synth-nm-g4 synth-nl-g4
STEER_FAMILIES_3 := synth-ll-g4 synth-q2-g4 synth-gr-g4 synth-phi3-g4 synth-q3moe-g4 synth-q35-g4 synth-q35moe-g4 synth-gm-g16 synth-gm-g8 synth-gm-a4b synth-gm-e2q
test-gpu-steer-families-1 test-gpu-steer-families-2 test-gpu-steer-families-3: $(TARGET) $(Q35_TARGET) $(BUILD)/tie
	PART=$@ sh scripts/gpu/test_steer.sh families $(STEER_FAMILIES_$(lastword $(subst -, ,$@)))
test-gpu-steer-worker:
	sh scripts/gpu/test_steer_worker.sh
