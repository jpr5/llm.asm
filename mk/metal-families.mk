# The families of gpu/metal/fam.h in fast mode on small files against a float64 reference
.PHONY: test-metal-families
test-metal-families: metal
	$(PYTHON) gpu/metal/tests/fam_fast.py build/metal/tie-metal
# A result that isn't finite ends its request and nothing else; a GPU that keeps giving such ones ends the worker
.PHONY: test-metal-finite
test-metal-finite: metal
	sh scripts/metal/build.sh guard
	$(PYTHON) gpu/metal/tests/finite_test.py --metal build/metal/tie-metal --guard build/metal/guard/tie-metal
# A model file with a weight that isn't finite doesn't start, whichever kind of tensor and type has it, and the line names it
.PHONY: test-metal-weights
test-metal-weights: metal
	$(PYTHON) tests/exact/weights_test.py --bin build/metal/tie-metal --gpu --jobs $(or $(JOBS),4) $(WEIGHTS_OPTS)
# Exact mode behind 66,100 tokens: the CPU engine's bytes
.PHONY: test-metal-context
test-metal-context: metal
	$(PYTHON) gpu/metal/tests/context_test.py build/metal/tie-metal
# A model in several files gives the bytes of the whole one, and a damaged or mixed-up set is refused
.PHONY: test-parts-metal
test-parts-metal: metal
	$(PYTHON) tests/parts_test.py --metal build/metal/tie-metal
# LongRoPE (Phi-4-mini): which rotary factors a text has, as with the CPU engines
.PHONY: test-metal-longrope
test-metal-longrope: metal
	$(PYTHON) gpu/metal/tests/longrope_test.py build/metal/tie-metal
# Rows of the vocabulary that have no token, louder than all others: no way to choose a token sees them, in both modes
.PHONY: test-unused-ids-metal
test-unused-ids-metal: metal
	$(PYTHON) tests/exact/unused_ids_test.py --bin "exact=build/metal/tie-metal --exact" --bin "fast=build/metal/tie-metal --fast"
# A real model that knows functions, FUNCTIONS_GGUF=FILE (Gemma 4 E2B does), asked with them through the server: the right call, exact and fast.
# Under a minute of the GPU
.PHONY: test-metal-functions
test-metal-functions: metal $(BUILD)/server/server
	$(PYTHON) gpu/metal/tests/functions_test.py --server $(BUILD)/server/server --metal build/metal/tie-metal $(FUNCTIONS_GGUF)

# files in the types that no kernel of the Mac reads (IQ1, IQ2, IQ3_XXS, Q1_0, Q2_0): the same bytes as their weights in another type have
.PHONY: test-metal-types
test-metal-types: metal
	$(PYTHON) gpu/metal/tests/types_test.py build/metal/tie-metal
# fast mode reads each matrix of a layer by its own type (near-* of tests/exact/models_test.py).  On a Mac's GPU, with numpy
.PHONY: test-metal-near-fast
test-metal-near-fast: metal
	$(PYTHON) tests/exact/near_fast.py --metal build/metal/tie-metal
