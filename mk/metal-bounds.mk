# Model files of every width: each launch of tie-metal stays inside its buffers, or the file is refused.  On any Mac, with
# nasm: the launches are looked at and none runs; -gpu: they run, with a strip on both sides of every buffer
.PHONY: test-metal-shapes test-metal-shapes-gpu
test-metal-shapes:
	sh scripts/metal/build.sh trace
	$(PYTHON) gpu/metal/tests/shapes_test.py --metal build/metal/trace/tie-metal --cases $(or $(SHAPES),1500)
test-metal-shapes-gpu:
	sh scripts/metal/build.sh guard
	$(PYTHON) gpu/metal/tests/shapes_test.py --metal build/metal/guard/tie-metal --gpu --cases $(or $(SHAPES),150)
# The context that it takes by itself fits beside the model in what the Mac's GPU takes.  On any Mac, with nasm and numpy
.PHONY: test-metal-room
test-metal-room:
	sh scripts/metal/build.sh trace
	$(PYTHON) gpu/metal/tests/room_test.py build/metal/trace/tie-metal
# On a Mac's GPU, one request after the other on every small model that it takes: nothing of one gets into the next
# With guesses of the model's own layer (gpu/metal/draft.s): every frame is the one without, and nothing of a request stays in the
# layer's memory.  On a Mac's GPU, with numpy
.PHONY: test-metal-guess
test-metal-guess: metal
	sh scripts/metal/build.sh guard
	$(PYTHON) gpu/metal/tests/guess_test.py --metal build/metal/tie-metal --guard build/metal/guard/tie-metal

.PHONY: test-metal-after
test-metal-after: metal $(BUILD)/server/server
	sh scripts/metal/build.sh guard
	$(PYTHON) gpu/metal/tests/after_test.py --metal build/metal/tie-metal --guard build/metal/guard/tie-metal
	$(PYTHON) tests/exact/gpu/gen_fam_gguf.py --out build/metal/left --only synth-q3-tools.gguf > /dev/null
	for m in exact fast; do $(PYTHON) gpu/vfio/frames_fuzz.py build/metal/tie-metal build/metal/left/synth-q3-tools.gguf --mode $$m --slots 1 --behind 1/1 || exit 1; done
	$(PYTHON) aarch64/baremetal/tests/multi_test.py --go-server $(BUILD)/server/server --linux build/metal/tie-metal --model build/metal/left/synth-q3-tools.gguf --n 8 left
# Every number that a model file or a frame has, one after the other at and past its ends, and files without one of their
# tensors.  On any Mac, with nasm and numpy.  FUZZ=N/M: every Mth case from the Nth on
.PHONY: test-metal-fuzz test-metal-planted test-metal-planted-gpu test-metal-validate
test-metal-fuzz:
	sh scripts/metal/build.sh trace
	sh scripts/metal/build.sh null
	$(PYTHON) gpu/metal/tests/fuzz_test.py --trace build/metal/trace/tie-metal --null build/metal/null/tie-metal --share $(or $(FUZZ),0/100)
# The tests' own test: faults put there have to be found
test-metal-planted:
	sh scripts/metal/build.sh trace
	$(PYTHON) gpu/metal/tests/shapes_test.py --metal build/metal/trace/tie-metal --planted
test-metal-planted-gpu: metal
	sh scripts/metal/build.sh guard
	$(PYTHON) gpu/metal/tests/shapes_test.py --metal build/metal/guard/tie-metal --gpu --planted
	$(PYTHON) gpu/metal/tests/after_test.py --metal build/metal/tie-metal --guard build/metal/guard/tie-metal --planted
# Metal's own checks, on a Mac's GPU
test-metal-validate: metal
	$(PYTHON) gpu/metal/tests/after_test.py --metal build/metal/tie-metal --validate
# On any Mac, no GPU used: every kind of request behind every kind that ended another way, with a pattern in all that a request leaves
# (scripts/metal/build.sh null; gpu/vfio/frames_fuzz.py --behind).  BEHIND=N/M: the Nth of M pieces
.PHONY: test-metal-behind
test-metal-behind:
	sh scripts/metal/build.sh null
	$(PYTHON) tests/exact/gpu/gen_fam_gguf.py --out build/metal/left --only synth-q3-tools.gguf > /dev/null
	$(PYTHON) gpu/vfio/frames_fuzz.py build/metal/null/tie-metal build/metal/left/synth-q3-tools.gguf --mode exact --slots 1 --behind $(or $(BEHIND),1/1)
# On any Mac, no GPU used: a file whose merges or texts all belong in one place of the tokenizer's tables is refused
.PHONY: test-metal-tables
test-metal-tables:
	sh scripts/metal/build.sh null
	$(PYTHON) $(A64_DIR)/tests/gen_gguf.py --out build/metal/gguf > /dev/null
	$(PYTHON) $(A64_DIR)/tests/table_runs_test.py --bin build/metal/null/tie-metal --base build/metal/gguf/synth-g1.gguf --llama build/metal/gguf/synth-sm1.gguf
# On a Mac's GPU: neither the numbers of an answer nor the time that it took say what another client has asked
.PHONY: test-metal-others
test-metal-others: metal $(BUILD)/server/server
	$(PYTHON) tests/exact/gpu/gen_fam_gguf.py --out build/metal/left --only synth-q3-tools.gguf > /dev/null
	for m in "" --share; do $(PYTHON) tests/security/others_text.py --server $(BUILD)/server/server --engine build/metal/tie-metal --model build/metal/left/synth-q3-tools.gguf $$m || exit 1; done
