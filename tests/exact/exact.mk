# ============================================================================
# The exact-mode contract (docs/EXACT.md): reference, golden suite, harness.
# Included by the top-level Makefile.
#
#   make exact-golden          golden records + expected bytes from the reference
#                              (build/exact/golden), checked against
#                              tests/exact/golden.sha256
#   make test-exact-ref        the reference alone: golden bytes as recorded
#   make test-exact-contract   every exact-mode kernel of this host's family
#                              against the goldens, byte for byte (x86-64:
#                              AVX2, AVX-512 VNNI, AMX paths as the CPU has
#                              them; arm64: every Q8 / Q4 / Q6_K kernel of the
#                              run-time selection build, and the A64_EXACT=1
#                              build)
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

.PHONY: exact-golden test-exact-ref test-exact-contract test-exact-contract-x86 \
        test-exact-contract-a64 test-exact-plant

$(EXACT_BUILD)/exact_gen: $(EXACT_REF_SRC)
	@mkdir -p $(EXACT_BUILD)
	$(EXACT_CC) $(EXACT_CFLAGS) $(EXACT_DIR)/ref/exact_gen.c $(EXACT_DIR)/ref/exact_ref.c -lm -o $@

$(EXACT_GOLDEN)/.stamp: $(EXACT_BUILD)/exact_gen
	rm -rf $(EXACT_GOLDEN) && mkdir -p $(EXACT_GOLDEN)
	$(EXACT_BUILD)/exact_gen $(EXACT_GOLDEN)
	@touch $@

exact-golden: $(EXACT_GOLDEN)/.stamp
	@$(PYTHON) $(EXACT_DIR)/golden_sum.py --check $(EXACT_DIR)/golden.sha256 $(EXACT_GOLDEN)

test-exact-ref: exact-golden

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
EXACT_A64_ASFLAGS := -march=armv8.2-a+dotprod+lse -I$(A64_DIR) $(EXACT_A64_XFLAGS)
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

EXACT_A64_DRIVERS := --driver "a64-exact-build=$(EXACT_A64)/kx_a64-exact" \
	$(foreach q8,$(EXACT_A64_Q8),$(foreach q4,$(EXACT_A64_Q4), \
	--driver "a64-$(firstword $(subst :, ,$(q8)))+$(firstword $(subst :, ,$(q4)))=$(EXACT_A64)/kx_a64-rt@$(word 2,$(subst :, ,$(q8))),$(word 2,$(subst :, ,$(q4))),1,1"))
# the kernel-test drivers' way too (no copy table: interleaved kernels repack
# each matrix per call), one-token rows only
EXACT_A64_MISS := $(foreach q8,$(EXACT_A64_Q8),$(foreach q4,$(EXACT_A64_Q4), \
	--driver "a64-$(firstword $(subst :, ,$(q8)))+$(firstword $(subst :, ,$(q4)))-percall=$(EXACT_A64)/kx_a64-rt@$(word 2,$(subst :, ,$(q8))),$(word 2,$(subst :, ,$(q4))),0,0"))

test-exact-contract-a64: exact-golden $(EXACT_A64)/kx_a64-rt $(EXACT_A64)/kx_a64-exact
	$(EXACT_PY) --golden $(EXACT_GOLDEN) $(if $(EXACT_A64_RUN),--run "$(EXACT_A64_RUN)") $(EXACT_OPTS) $(EXACT_A64_DRIVERS)
	$(EXACT_PY) --golden $(EXACT_GOLDEN) $(if $(EXACT_A64_RUN),--run "$(EXACT_A64_RUN)") --groups 'mv_*,quant' $(EXACT_A64_MISS)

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
