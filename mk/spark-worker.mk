# The ARM64 engine for NVIDIA GPUs behind TIE's server, without a GPU: its worker against the model of a DGX Spark (gpu/arm64/tests/spark.py),
# with the tests that the other engines have.  Any Linux: on x86-64 with aarch64 binutils and qemu-aarch64.
# test-spark-frames: frames cut off and changed.  test-spark-ended: an engine that ended leaves nothing to the next one.  test-spark-others-text: no
# number of an answer says what somebody else asked.  test-spark-growth: the work for a text grows as it does.  test-spark-room: the context that
# fits the free memory.  -emu, with the kernels on the emulator: test-spark-left, a row of requests, each with the CPU engine's bytes whatever was
# before it (SPARK_LEFT="Q4_K_M gpt-oss": other files).  test-spark-file-rooms (x86-64): for each file of tests/readers the x86-64 engine's launches, no buffer smaller than there.
SPARK := $(abspath $(BUILD)/arm64/model/tie-gpu)
SPARK_ENV := TIE_EXACT=t TIE_FAST=t
SPARK_MODEL := $(BUILD)/spark/synth-qwen3.gguf
.PHONY: spark-model test-spark-worker test-spark-frames test-spark-ended test-spark-others-text test-spark-growth test-spark-room test-spark-left test-spark-file-rooms
spark-model:
	$(PYTHON) -B gpu/arm64/tests/spark.py --build
$(SPARK_MODEL): gpu/metal/tests/gen_models.py
	$(PYTHON) $< $(dir $@) synth-qwen3
test-spark-worker: test-spark-frames test-spark-ended test-spark-others-text test-spark-growth test-spark-room test-spark-kept test-spark-guesses
test-spark-frames: spark-model $(SPARK_MODEL)
	$(SPARK_ENV) $(PYTHON) gpu/metal/tests/frames_test.py --metal $(SPARK) $(SPARK_MODEL) --mutate $(or $(SPARK_MUTATE),2000)
test-spark-ended: spark-model $(SPARK_MODEL) $(BUILD)/server/server
	$(SPARK_ENV) $(PYTHON) gpu/vfio/ended_test.py --server $(BUILD)/server/server --gpu $(SPARK) $(SPARK_MODEL)
test-spark-others-text: spark-model $(BUILD)/server/server $(BUILD)/together/synth-q3-tools.gguf
	$(SPARK_ENV) SPARK_WAIT=2 $(PYTHON) tests/security/others_text.py --server $(BUILD)/server/server --engine $(SPARK) --model $(BUILD)/together/synth-q3-tools.gguf
	$(SPARK_ENV) SPARK_WAIT=2 $(PYTHON) tests/security/others_text.py --server $(BUILD)/server/server --engine $(SPARK) --model $(BUILD)/together/synth-q3-tools.gguf --share
test-spark-growth: spark-model $(SPARK_MODEL)
	$(SPARK_ENV) $(PYTHON) scripts/test_text_growth.py --bin "$(SPARK) --exact" --ctx 32768 $(SPARK_MODEL)
test-spark-room:
	$(PYTHON) -B gpu/arm64/tests/engine_test.py room
test-spark-left: $(TARGET) $(Q35_TARGET)
	for m in $(or $(SPARK_LEFT),Qwen3.5); do $(PYTHON) -B gpu/arm64/tests/engine_test.py worker --only $$m --cpu $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_DUAL_TARGET)) || exit 1; done
test-spark-file-rooms: readers-files
	sh scripts/gpu/ops_sm120.sh > /dev/null
	TRACE_SMS=48 sh scripts/gpu/trace/link120.sh ops $(abspath $(BUILD)/gpu/trace120)
	$(PYTHON) tests/readers/run.py --rooms $(BUILD)/gpu/trace120 --jobs $(FAULT_JOBS) $(READERS)
# test-spark-kept: Qwen4 goes on from a kept prompt with its own tokens
.PHONY: test-spark-kept
test-spark-kept:
	$(PYTHON) -B gpu/arm64/tests/engine_test.py kept
# test-spark-guesses: guesses with the model's own layer change no answer, a wrong one is taken back, and nothing of a request stays in the layer's keys
# and values.  On a GPU that computes nothing but a token that hangs on what came before.  -emu: with the kernels on the emulator, and no two launches side by
# side touch what one of them writes (hours)
.PHONY: test-spark-guesses test-spark-guesses-emu
test-spark-guesses:
	$(PYTHON) -B gpu/arm64/tests/engine_test.py guesses --made-up $(SPARK_GUESSES)
	$(PYTHON) -B gpu/arm64/tests/engine_test.py guesses --made-up --last-first --guess auto+3 $(SPARK_GUESSES)
test-spark-guesses-emu:
	$(PYTHON) -B gpu/arm64/tests/engine_test.py guesses $(SPARK_GUESSES)
	$(PYTHON) -B gpu/arm64/tests/engine_test.py guesses --touch --guess auto+3 $(SPARK_GUESSES)
	$(PYTHON) -B gpu/arm64/tests/engine_test.py guesses --picks --modes=--exact --guess auto+1 $(SPARK_GUESSES)
# test-spark-guess-job: gpu/spark/guess.py, the job that compares them on a real Spark, against the model of one
.PHONY: test-spark-guess-job
test-spark-guess-job:
	$(PYTHON) -B gpu/spark/guess_test.py
# test-spark-kept-job: gpu/spark/kept.py, the job that compares such an answer on a real Spark, against the model of one
.PHONY: test-spark-kept-job
test-spark-kept-job:
	$(PYTHON) -B gpu/spark/kept_test.py
# test-spark-code-sums: the sum beside a row's 8-bit codes is the codes' own, in this engine's launches on the emulator
.PHONY: test-spark-code-sums
test-spark-code-sums:
	$(PYTHON) -B gpu/arm64/tests/engine_test.py sums
# test-spark-launch-types: each launch's kernel reads the type that its matrix has, for the files that people run (scripts/gpu/test_launch_types.py)
# The GPU's addresses begin at 908 GB there: at 64 GB, where they do otherwise, two small numbers side by side among a launch's look like one of them.
.PHONY: test-spark-launch-types
SPARK_HIGH := $(abspath $(BUILD)/arm64/high)
test-spark-launch-types:
	SPARK_BUILD=$(SPARK_HIGH) VA_BASE=0xe300000000 $(PYTHON) -B gpu/arm64/tests/spark.py --build
	$(PYTHON) scripts/gpu/test_launch_types.py spark=$(SPARK_HIGH)/tie-nv $(LAUNCH_KNOWN) $(LAUNCH_TYPES)
