# ============================================================================
# The exact-mode contract (docs/EXACT.md): reference, golden suite, harness.
# Included by the top-level Makefile.
#
#   make exact-golden          golden records + expected bytes from the reference
#                              (build/exact/golden), checked against
#                              tests/exact/golden.sha256
#   make test-exact-ref        the reference alone: golden bytes as recorded,
#                              and the reference answers those of this version
#   make test-exact-answers    the reference answers alone (tests/exact/answers:
#                              whole requests to whole models), no model needed;
#                              ANSWERS_BASE=REF: none that two engines gave at
#                              the git revision REF has changed
#   make exact-answers URL=... a running server against them (docs/EXACT.md,
#                              "Reference answers")
#   make test-exact-contract   every exact-mode kernel of this host's family
#                              against the goldens, byte for byte (x86-64:
#                              AVX2, AVX-512 VNNI, AMX paths as the CPU has
#                              them; arm64: every Q8 / Q4 / Q6_K kernel of the
#                              run-time selection build, the A64_EXACT=1
#                              build and the ARMv8.0 build, A64_PORTABLE=1)
#   make test-exact-models     whole small models of every family by the reference
#                              (ref/model.py) against this host's engine
#   make test-exact-metal      both on an Apple GPU (macOS)
#   make test-exact-rare       files with equal numbers, numbers near zero and zeros;
#                              -metal: on an Apple GPU
#   make test-exact-cert       exact mode refuses / avoids kernels whose
#                              descriptor is not exact-certified (cert_test.py)
#   make test-exact-plant      breaks the contract on purpose in throwaway
#                              copies of the kernels and requires the suite to
#                              fail on each (tests/exact/plant.py)
#
# The reference is portable C (any C99 compiler with a correct fmaf and
# IEEE binary32 arithmetic); it is built with -ffp-contract=off.
# ============================================================================

EXACT_DIR    := tests/exact
EXACT_BUILD  := $(BUILD)/exact
EXACT_GOLDEN := $(EXACT_BUILD)/golden
EXACT_CC     ?= cc
EXACT_CFLAGS := -std=c99 -O2 -Wall -ffp-contract=off -fno-fast-math
EXACT_REF_SRC := $(EXACT_DIR)/ref/exact_ref.c $(EXACT_DIR)/ref/exact_gen.c \
                 $(EXACT_DIR)/ref/exact_ref.h $(EXACT_DIR)/exc_proto.h
EXACT_PY     := $(PYTHON) $(EXACT_DIR)/run_exact.py
# extra harness options, e.g. EXACT_OPTS="--groups mv_*" or "--edge require"
EXACT_OPTS   ?=

.PHONY: exact-golden test-exact-ref test-exact-answers exact-answers test-exact-contract test-exact-contract-x86 \
        test-exact-contract-a64 test-exact-plant

$(EXACT_BUILD)/exact_gen: $(EXACT_REF_SRC)
	@mkdir -p $(EXACT_BUILD)
	$(EXACT_CC) $(EXACT_CFLAGS) $(EXACT_DIR)/ref/exact_gen.c $(EXACT_DIR)/ref/exact_ref.c -lm -o $@

$(EXACT_GOLDEN)/.stamp: $(EXACT_BUILD)/exact_gen $(EXACT_DIR)/server_ref.py $(EXACT_DIR)/server.txt
	rm -rf $(EXACT_GOLDEN) && mkdir -p $(EXACT_GOLDEN)
	$(EXACT_BUILD)/exact_gen $(EXACT_GOLDEN)
	$(PYTHON) $(EXACT_DIR)/server_ref.py --out $(EXACT_GOLDEN)/server.exp --same $(EXACT_DIR)/server.txt
	@touch $@

exact-golden: $(EXACT_GOLDEN)/.stamp
	@$(PYTHON) $(EXACT_DIR)/run_exact_test.py
	@$(PYTHON) $(EXACT_DIR)/golden_sum.py --check $(EXACT_DIR)/golden.sha256 $(EXACT_GOLDEN)

test-exact-ref: exact-golden test-exact-answers
	@$(PYTHON) $(EXACT_DIR)/versions_test.py

ANSWERS_BASE ?=
test-exact-answers:
	@$(PYTHON) $(EXACT_DIR)/answers.py check $(if $(ANSWERS_BASE),--base $(ANSWERS_BASE))
	@$(PYTHON) $(EXACT_DIR)/answers_test.py

exact-answers:
	@test -n "$(URL)" || { echo "make exact-answers URL=http://HOST:PORT [ANSWERS_OPTS=...]"; exit 2; }
	@$(PYTHON) $(EXACT_DIR)/answers.py run --url $(URL) $(ANSWERS_OPTS)

# ---- x86-64 family ---------------------------------------------------------
EXACT_X86    := $(EXACT_BUILD)/x86
EXACT_X86_RUN ?=
# name=select[:required bits] (tests/exact/exc_proto.h EXC_SELECT): AVX2;
# AVX-512 VNNI as on Intel (1-token Q8_0 on q8v_range, Q4_K on q4k1v_body);
# the same with threads sharing cores (Q8_0 rows on AVX2); as on AMD (Q8_0
# rows on q8z_rows, Q4_K on q4k1v_body or, many threads per L3, AVX2);
# auto (AMX where the CPU and kernel allow it); the Q4_K families forced
# (select bit 16, shared/q4ksel.inc): q4r1 (the engine's rows) and q4il (the
# 16-row interleaved copy, q4x_range / q4x_batch_range, each Q4_K record's W
# laid out as the loader does). Variants the CPU cannot run are skipped.
EXACT_X86_VARIANTS ?= avx2@1 vnni@2:3 vnni-paired@2,2,0,1:3 vnni-amd@2,15,0,0,0,0:1 \
                      vnni-amd-dense@2,15,0,0,1,0:1 auto@0 \
                      q4r1@2,16,0,0,0,0,0:1 q4il@2,16,0,0,0,0,1:1 q4il-intel@2,31,1,0,0,1,1:1
$(EXACT_X86):
	mkdir -p $@
# EXACT_X86_XFLAGS / EXACT_A64_XFLAGS: extra assembler flags (cert_test.py:
# -DXC_<NAME>=0 / --defsym XC_<NAME>=0, a kernel path left uncertified)
EXACT_X86_XFLAGS ?=
$(EXACT_X86)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc | $(EXACT_X86)
	$(NASM) -f elf64 -DFAST_Q8=1 -DAVX1=0 $(EXACT_X86_XFLAGS) -I$(SHARED_DIR)/ $< -o $@
$(EXACT_X86)/matmul.o: $(wildcard $(SHARED_DIR)/matmul_*.inc)
$(EXACT_X86)/matmul_t.o: $(EXACT_X86)/matmul.o
	$(OBJCOPY) --globalize-symbol=q8_xq --globalize-symbol=q8_xs --globalize-symbol=q8_xsum \
		--globalize-symbol=g_fp16_scales $< $@
$(EXACT_X86)/kx_x86.o: $(EXACT_DIR)/drv/kx_x86.asm $(SHARED_DIR)/constants.inc | $(EXACT_X86)
	$(NASM) -f elf64 -I$(SHARED_DIR)/ $< -o $@
$(EXACT_X86)/kx_x86: $(EXACT_X86)/kx_x86.o $(EXACT_X86)/syscalls.o $(EXACT_X86)/math.o $(EXACT_X86)/matmul_t.o
	$(LD) -z noexecstack $^ -o $@

test-exact-contract-x86: exact-golden $(EXACT_X86)/kx_x86
	$(EXACT_PY) --golden $(EXACT_GOLDEN) $(if $(EXACT_X86_RUN),--run "$(EXACT_X86_RUN)") $(EXACT_OPTS) \
		$(foreach v,$(EXACT_X86_VARIANTS),--driver "x86-$(firstword $(subst @, ,$(v)))=$(EXACT_X86)/kx_x86@$(word 2,$(subst @, ,$(v)))")

# ---- arm64 family ----------------------------------------------------------
EXACT_A64    := $(EXACT_BUILD)/a64
EXACT_A64_RUN ?= $(A64_RUN)
EXACT_A64_XFLAGS ?=
EXACT_A64_ASFLAGS := -march=armv8.2-a+dotprod+lse -I$(A64_DIR) -I$(SHARED_DIR) $(EXACT_A64_XFLAGS)
# the run-time selection build's kernels (q8sel.inc ids): every Q8 kernel
# with each Q4 kernel, each on the copy the loader makes (q8_register) with
# the Q6_K kernel of the Q4 family (q6_kdesc); il8mmla is skipped without i8mm
EXACT_A64_Q8 := r1legacy:0 r1none:1 r2pf512:2 il16sdot:3 il8mmla:4 il4sdot:5
EXACT_A64_Q4 := q4r1:0 q4il:1
EXACT_A64_GLOBALS := --globalize-symbol=q8_xq --globalize-symbol=q8_xs --globalize-symbol=q8_xsum \
	--globalize-symbol=g_fp16_scales --globalize-symbol=q6i_range --globalize-symbol=q6i_range_x \
	--globalize-symbol=q8_miss_fn --globalize-symbol=q8_hit_fn --globalize-symbol=q8_miss_xfn \
	--globalize-symbol=q8_hit_xfn --globalize-symbol=q4_sel_id --globalize-symbol=q8_sel_id
$(EXACT_A64):
	mkdir -p $@
$(EXACT_A64)/%.o: $(A64_DIR)/%.s $(A64_DIR)/constants.inc | $(EXACT_A64)
	$(A64_AS) $(EXACT_A64_ASFLAGS) $< -o $@
$(EXACT_A64)/matmul-rt.o: $(A64_MM_DEPS) | $(EXACT_A64)
	$(A64_AS) $(EXACT_A64_ASFLAGS) --defsym A64_EXACT=0 --defsym Q8_RTSEL=1 $< -o $@.tmp
	$(A64_OBJCOPY) $(EXACT_A64_GLOBALS) $@.tmp $@ && rm -f $@.tmp
$(EXACT_A64)/matmul-exact.o: $(A64_MM_DEPS) | $(EXACT_A64)
	$(A64_AS) $(EXACT_A64_ASFLAGS) --defsym A64_EXACT=1 $< -o $@.tmp
	$(A64_OBJCOPY) $(EXACT_A64_GLOBALS) $@.tmp $@ && rm -f $@.tmp
$(EXACT_A64)/kx_a64.o: $(EXACT_DIR)/drv/kx_a64.s $(A64_DIR)/constants.inc | $(EXACT_A64)
	$(A64_AS) $(EXACT_A64_ASFLAGS) $< -o $@
$(EXACT_A64)/kx_a64-%: $(EXACT_A64)/kx_a64.o $(EXACT_A64)/syscalls.o $(EXACT_A64)/math.o $(EXACT_A64)/matmul-%.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@
# the ARMv8.0 build (A64_PORTABLE=1: no sdot; its kernels and its own Q6_K rows, q6k.inc Q6DOT0),
# assembled for ARMv8.0 so that no later instruction gets in; the driver links it as any other.
# That build reads prompts one token at a time (no prompt chunks), so the batch groups (mm_*)
# are not its own and are left out for it.
$(EXACT_A64)/matmul-portable.o: $(A64_MM_DEPS) | $(EXACT_A64)
	$(A64_AS) -march=armv8-a --defsym A64_PORTABLE=1 -I$(A64_DIR) -I$(SHARED_DIR) $(EXACT_A64_XFLAGS) --defsym A64_EXACT=1 $< -o $@.tmp
	$(A64_OBJCOPY) $(EXACT_A64_GLOBALS) $@.tmp $@ && rm -f $@.tmp

EXACT_A64_DRIVERS := --driver "a64-exact-build=$(EXACT_A64)/kx_a64-exact" \
	$(foreach q8,$(EXACT_A64_Q8),$(foreach q4,$(EXACT_A64_Q4), \
	--driver "a64-$(firstword $(subst :, ,$(q8)))+$(firstword $(subst :, ,$(q4)))=$(EXACT_A64)/kx_a64-rt@$(word 2,$(subst :, ,$(q8))),$(word 2,$(subst :, ,$(q4))),1,1"))
# the kernel-test drivers' way too (no copy table: interleaved kernels repack
# each matrix per call), one-token rows only
EXACT_A64_MISS := $(foreach q8,$(EXACT_A64_Q8),$(foreach q4,$(EXACT_A64_Q4), \
	--driver "a64-$(firstword $(subst :, ,$(q8)))+$(firstword $(subst :, ,$(q4)))-percall=$(EXACT_A64)/kx_a64-rt@$(word 2,$(subst :, ,$(q8))),$(word 2,$(subst :, ,$(q4))),0,0"))

test-exact-contract-a64: exact-golden $(EXACT_A64)/kx_a64-rt $(EXACT_A64)/kx_a64-exact $(EXACT_A64)/kx_a64-portable
	$(EXACT_PY) --golden $(EXACT_GOLDEN) $(if $(EXACT_A64_RUN),--run "$(EXACT_A64_RUN)") $(EXACT_OPTS) $(EXACT_A64_DRIVERS)
	$(EXACT_PY) --golden $(EXACT_GOLDEN) $(if $(EXACT_A64_RUN),--run "$(EXACT_A64_RUN)") --groups 'mv_*,quant' $(EXACT_A64_MISS)
	$(EXACT_PY) --golden $(EXACT_GOLDEN) $(if $(EXACT_A64_RUN),--run "$(EXACT_A64_RUN)") $(EXACT_OPTS) \
		--skip-groups 'mm_*' --driver "a64-portable-build=$(EXACT_A64)/kx_a64-portable"

ifeq ($(HOST_ARCH),x86_64)
test-exact-contract: test-exact-contract-x86
else ifeq ($(HOST_ARCH),aarch64)
test-exact-contract: test-exact-contract-a64
else
test-exact-contract:
	@echo "test-exact-contract: x86_64 or aarch64 Linux hosts only"; exit 1
endif

test-exact-plant:
	$(PYTHON) $(EXACT_DIR)/plant.py --arch $(HOST_ARCH)

# certification in dispatch: exact mode selects exact-certified kernels only
.PHONY: test-exact-cert
test-exact-cert:
	$(PYTHON) $(EXACT_DIR)/cert_test.py --arch $(HOST_ARCH)

# ---- every build with an exact mode, end to end (builds_test.py) -----------
# The kernels above can all pass while a build still reads other rows in exact
# mode (a GGUF file's Q6_K rows while generating, the Q8_0 rows while a prompt
# is read). On generated GGUF files (gen_gguf.py: Q8_0 only, every matrix
# Q6_K, the types of a Q4_K_M file, a Q6_K head, the types of a Q5_K_M file),
# every build that has an exact mode gives the same logits and text, at 1 and
# 3 threads, with prompt chunks and one token at a time, however exact mode
# is asked for (no flag, --exact, --exact-q6), and the files with Q6_K
# tensors not the widened rows' bytes. arm64: the default build, the
# one-mode exact build (A64_EXACT=1) and the ARMv8.0 build (A64_PORTABLE=1;
# EXACT_PORTABLE_RUN="qemu-aarch64 -cpu cortex-a72" runs it on a core without
# dotprod); x86-64: the build and its AVX2 kernels (--kernel avx2). The
# bare-metal images run the same engines: test-baremetal-gguf-x86 and
# test-baremetal-gguf-a64 compare them with these on such files.
#   make test-exact-builds
EXACT_BUILDS_MODELS ?= $(GGUF_DIR)/synth-g1.gguf $(GGUF_DIR)/synth-g3-q6k.gguf $(GGUF_DIR)/synth-g4-mix.gguf \
                       $(GGUF_DIR)/synth-u3-q6k.gguf $(GGUF_DIR)/synth-g5-q5km.gguf
EXACT_BUILDS_SAME ?= --same "default,--exact,--exact-q6,--exact --no-batch"
EXACT_PORTABLE_RUN ?= $(A64_RUN)
# which Q6_K rows generating reads, for every loader path (steps_test.py): this host's engine
# against the table in docs/EXACT.md; an x86-64 host with the ARM64 cross tools and
# qemu-aarch64 runs both engines on each file (EXACT_STEPS_A64=1).  python3 + numpy
#   make test-exact-steps
EXACT_STEPS_PY = $(PYTHON) $(EXACT_DIR)/steps_test.py
.PHONY: test-exact-steps
ifeq ($(HOST_ARCH),x86_64)
test-exact-steps: $(TARGET) $(Q35_TARGET) $(if $(EXACT_STEPS_A64),$(A64_EXACT_TARGET))
	$(EXACT_STEPS_PY) --bin "x86=$(X86_RUN) $(TARGET)" --bin35 "x86=$(X86_RUN) $(Q35_TARGET)" $(if $(EXACT_STEPS_A64), \
		--bin "a64=$(A64_RUN) $(A64_EXACT_TARGET)" --bin35 "a64=$(A64_RUN) $(A64_EXACT_TARGET)")
else
test-exact-steps: $(A64_DUAL_TARGET) $(A64_EXACT_TARGET)
	$(EXACT_STEPS_PY) --bin "dual=$(A64_RUN) $(A64_DUAL_TARGET)" --bin "exact=$(A64_RUN) $(A64_EXACT_TARGET)"
endif
# whole models by the reference (ref/model.py) against this host's engine, byte for byte, and the
# reference's bytes against golden.sha256 (models_test.py).  python3 + numpy, a C compiler
#   make test-exact-models [EXACT_MODELS_OPTS="--only 'llama-*'"]
#   make exact-models-golden     the reference alone, no engine (EXACT_MODELS_OPTS=--write: adds new cases)
EXACT_MODELS_OPTS ?=
EXACT_MODELS_PY = $(PYTHON) $(EXACT_DIR)/models_test.py --lib-dir $(EXACT_BUILD)/ref --cc $(EXACT_CC) $(EXACT_MODELS_OPTS)
.PHONY: test-exact-models exact-models-golden
ifeq ($(HOST_ARCH),x86_64)
test-exact-models: $(TARGET) $(Q35_TARGET)
	$(EXACT_MODELS_PY) --bin "x86=$(X86_RUN) $(TARGET)" --bin35 "x86=$(X86_RUN) $(Q35_TARGET)" --bin35 "avx2=$(X86_RUN) $(Q35_TARGET) --kernel avx2"
else
test-exact-models: $(A64_DUAL_TARGET)
	$(EXACT_MODELS_PY) --bin "a64=$(A64_RUN) $(A64_DUAL_TARGET)"
endif
# fast mode reads each matrix of a layer by its own type, too: the files near-* against exact mode (near_fast.py)
.PHONY: test-near-fast
NEAR_FAST_PY = $(PYTHON) $(EXACT_DIR)/near_fast.py $(NEAR_FAST_OPTS)
ifeq ($(HOST_ARCH),x86_64)
test-near-fast: $(TARGET) $(Q35_TARGET)
	$(NEAR_FAST_PY) --modes="--fast --fast-native" --bin "$(X86_RUN) $(TARGET)" --bin35 "$(X86_RUN) $(Q35_TARGET)"
else
test-near-fast: $(A64_DUAL_TARGET)
	$(NEAR_FAST_PY) --bin "$(A64_RUN) $(A64_DUAL_TARGET)"
endif
# one file of each family with equal numbers, with numbers near zero and with zeros in it, against the reference (rare_test.py)
.PHONY: test-exact-rare test-exact-rare-metal
EXACT_RARE_PY = $(PYTHON) $(EXACT_DIR)/rare_test.py --lib-dir $(EXACT_BUILD)/ref --cc $(EXACT_CC)
ifeq ($(HOST_ARCH),x86_64)
test-exact-rare: $(TARGET) $(Q35_TARGET)
	$(EXACT_RARE_PY) --bin "x86=$(X86_RUN) $(TARGET)" --bin35 "x86=$(X86_RUN) $(Q35_TARGET)"
else
test-exact-rare: $(A64_DUAL_TARGET)
	$(EXACT_RARE_PY) --bin "a64=$(A64_RUN) $(A64_DUAL_TARGET)"
endif
test-exact-rare-metal:
	sh scripts/metal/build.sh
	$(EXACT_RARE_PY) --metal build/metal/tie-metal
# DeepSeek V4.1's reference (ref/deepseek.py) against DeepSeek's own code: THEIRS is the inference/ folder of the
# model's page on Hugging Face.  PyTorch 2.10 and sympy
.PHONY: test-deepseek-reference
test-deepseek-reference:
	$(PYTHON) $(EXACT_DIR)/deepseek_theirs.py --theirs "$(THEIRS)" --lib-dir $(EXACT_BUILD)/ref
# logits and hidden vectors that are not finite end an answer with an error (finite_test.py)
EXACT_FINITE_PY = $(PYTHON) $(EXACT_DIR)/finite_test.py --lib-dir $(EXACT_BUILD)/ref --cc $(EXACT_CC)
.PHONY: test-exact-finite
ifeq ($(HOST_ARCH),x86_64)
test-exact-finite: $(TARGET) $(Q35_TARGET)
	$(EXACT_FINITE_PY) --proves --bin "x86=$(X86_RUN) $(TARGET)" --bin35 "x86=$(X86_RUN) $(Q35_TARGET)"
	$(EXACT_FINITE_PY) --proves --bin "x86=$(X86_RUN) $(TARGET)" --slots 3
else
test-exact-finite: $(A64_DUAL_TARGET)
	$(EXACT_FINITE_PY) --proves --bin "a64=$(A64_RUN) $(A64_DUAL_TARGET)" --bin35 "a64=$(A64_RUN) $(A64_DUAL_TARGET)"
	$(EXACT_FINITE_PY) --proves --bin "a64=$(A64_RUN) $(A64_DUAL_TARGET)" --slots 3
endif
# A GGUF file with one number that is an infinity or a NaN doesn't start: every kind of tensor and weight type
.PHONY: test-weights
test-weights: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_DUAL_TARGET))
	$(PYTHON) $(EXACT_DIR)/weights_test.py $(if $(filter x86_64,$(HOST_ARCH)),--bin $(TARGET) --bin35 $(Q35_TARGET),--bin $(A64_DUAL_TARGET)) $(WEIGHTS_OPTS)
# an Apple GPU's kernels and engine (a Mac with the Metal toolchain; tests/exact/metal.sh)
.PHONY: test-exact-metal test-exact-metal-near
# (the files in which every matrix once has another type than its neighbours, by themselves; NEAR='near-q4k-*': those)
test-exact-metal-near:
	sh scripts/metal/build.sh
	$(EXACT_MODELS_PY) --metal build/metal/tie-metal --only '$(or $(NEAR),near-*)'
test-exact-metal: exact-golden
	BUILD=$(BUILD) PYTHON=$(PYTHON) sh $(EXACT_DIR)/metal.sh
exact-models-golden:
	$(EXACT_MODELS_PY)
EXACT_BUILDS_PY = $(PYTHON) $(EXACT_DIR)/builds_test.py $(EXACT_BUILDS_SAME) $(foreach m,$(EXACT_BUILDS_MODELS),--model $(m))
.PHONY: test-exact-builds test-exact-builds-a64 test-exact-builds-x86
test-exact-builds-a64: $(A64_DUAL_TARGET) $(A64_EXACT_TARGET) $(GGUF_DIR)/gguf.json
	$(PORTABLE_MAKE) inference-a64-exact
	$(EXACT_BUILDS_PY) --bin "dual=$(A64_RUN) $(A64_DUAL_TARGET)" --bin "exact=$(A64_RUN) $(A64_EXACT_TARGET)" \
		--bin "portable=$(EXACT_PORTABLE_RUN) $(PORTABLE_BUILD)/a64/exact/asm-llm"
test-exact-builds-x86: $(TARGET) $(GGUF_DIR)/gguf.json
	$(EXACT_BUILDS_PY) --bin "x86=$(X86_RUN) $(TARGET)" --bin "x86-avx2=$(X86_RUN) $(TARGET) --kernel avx2"
ifeq ($(HOST_ARCH),x86_64)
test-exact-builds: test-exact-builds-x86
else
test-exact-builds: test-exact-builds-a64
endif
