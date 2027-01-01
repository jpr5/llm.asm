# What the jobs of ci.yml and suites.yml run, one target a job, for .github/actions/test: a job is left out while nothing that
# it read has changed (scripts/ci/needed).  `make ci-NAME` does the same on any Linux machine with
# the job's packages.
CI_JOBS := scripts/ci/jobs
OVMF_CODE ?= /usr/share/OVMF/OVMF_CODE_4M.fd
OVMF_VARS ?= /usr/share/OVMF/OVMF_VARS_4M.fd
.PHONY: ci-tree ci-os ci-older ci-tools ci-usb ci-attest ci-smoke ci-bench ci-structured ci-race ci-arm-kernels ci-arm-inference ci-arm-boot \
	ci-mac ci-files ci-readers ci-schemas ci-suite-arm test-tie-programs

# The tree itself.  It reads every file, so it runs every time: some seconds
CI_TREE := ci-tree-files ci-tree-copies ci-tree-surface ci-tree-source ci-tree-buffers ci-tree-card-plan ci-tree-cmp ci-tree-separation ci-tree-spark-names ci-tree-security-list ci-tree-promises ci-tree-look ci-tree-keys ci-tree-skips ci-tree-sources ci-tree-names ci-tree-changelog-test ci-tree-best ci-tree-hf ci-tree-docs ci-tree-changelog ci-tree-exact-versions ci-tree-modules ci-tree-cards
.PHONY: $(CI_TREE)
# (they share nothing, so they run side by side)
# (a note beside the checkout: what whoever has several of them wants to be told first)
ci-tree:
	@cat ../ci-tree.note 2> /dev/null || :
	$(MAKE) --no-print-directory -j8 $(CI_TREE)
ci-tree-modules:
	$(PYTHON) tests/modules_test.py
ci-tree-files:
	sh scripts/check_tree.sh
ci-tree-copies:
	$(PYTHON) scripts/check_copies.py --self-test
ci-tree-surface:
	$(PYTHON) scripts/check_attack_surface.py
ci-tree-source:
	$(PYTHON) tests/security/source.py
ci-tree-look:
	$(PYTHON) tests/security/look_said.py --self-test
ci-tree-buffers:
	$(PYTHON) tests/security/buffers.py --self-test
ci-tree-card-plan:
	$(PYTHON) tests/security/card_plan.py --self-test
ci-tree-separation:
	sh scripts/gpu/test_separation.sh names
ci-tree-cmp:
	$(PYTHON) scripts/gpu/trace/cmp_test.py
ci-tree-spark-names:
	$(PYTHON) -B gpu/arm64/gen.py --names
ci-tree-security-list:
	$(MAKE) test-security-list
ci-tree-promises:
	$(PYTHON) tests/security/promises.py
ci-tree-keys:
	$(PYTHON) tests/readers/keys.py check
ci-tree-skips:
	$(PYTHON) scripts/ci/skips.py --self-test
ci-tree-sources:
	$(PYTHON) scripts/ci/test_copied_sources.py --self-test
ci-tree-names:
	MAKE="$(MAKE)" sh scripts/test_make_names.sh
ci-tree-changelog-test:
	$(PYTHON) scripts/test_changelog.py
ci-tree-best:
	$(PYTHON) scripts/bench/test_best.py
ci-tree-hf:
	$(PYTHON) scripts/hf/test_hf.py
ci-tree-docs:
	$(PYTHON) scripts/ci/docs.py --self-test
ci-tree-changelog:
	$(PYTHON) scripts/changelog.py check $(BASE)
ci-tree-exact-versions:
	$(PYTHON) tests/exact/versions_test.py

# The no-OS image of the CPU engine: its two loaders, its own checks, its network stack, and the trainer beside it
ci-os:
	$(MAKE) all
	mkdir -p build/uefi
	nasm -f bin -w+all -I02-baremetal-os/ -Ishared/ 02-baremetal-os/uefi_loader.asm -o build/uefi/BOOTX64.EFI
	test -s build/uefi/BOOTX64.EFI
	$(PYTHON) scripts/test_uefi_retry.py --timeout 45
	$(PYTHON) scripts/test_own_port.py
	$(MAKE) check-all
	$(PYTHON) scripts/test_uefi_q4.py --loader build/uefi/BOOTX64.EFI --kernel build/os/asm-llm-os.elf64 --ovmf-code $(OVMF_CODE) --ovmf-vars $(OVMF_VARS)
	$(PYTHON) scripts/test_mkuefi_img.py
	sh $(CI_JOBS)/tp-run-boot.sh $(OVMF_CODE) $(OVMF_VARS)
	grub-file --is-x86-multiboot build/asm-llm-os.elf
	bash scripts/test_tokens_bounds.sh
	$(MAKE) fuzz-net
	$(MAKE) fuzz-net-run FUZZ_SECONDS=30
	$(MAKE) train
	$(PYTHON) scripts/test_train_checkpoint.py
	$(PYTHON) scripts/test_tokhost.py

# The builds for processors without AVX2, FMA or F16C, and without the fast kernels; the kernels against NumPy in each; no locked
# instruction across a cache line in any
ci-older:
	$(MAKE) BUILD=build/avx1 AVX1=1 inference os isa-check build/avx1/test_math build/avx1/test_q4
	$(MAKE) BUILD=build/fq0 FAST_Q8=0 inference os test-math
	$(MAKE) BUILD=build/fq0-avx1 FAST_Q8=0 AVX1=1 inference os isa-check
	$(MAKE) check-locks
	$(PYTHON) scripts/check_split_locks.py build/avx1/asm-llm build/fq0/asm-llm build/fq0-avx1/asm-llm
	$(MAKE) inference build/test_math
	$(PYTHON) scripts/test_math.py
	$(PYTHON) scripts/test_sampling_cdf.py
	$(PYTHON) scripts/test_exp_range.py
	$(PYTHON) scripts/test_sampling_topk.py
	$(MAKE) test-q4
	$(PYTHON) scripts/test_math.py build/avx1/test_math
	$(PYTHON) scripts/test_math.py build/fq0/test_math
	$(PYTHON) scripts/test_q4.py --bin build/avx1/test_q4 --avx1

# Model files: damaged ones and those that once crashed an engine; every number that a reader takes out of one
ci-files:
	$(MAKE) inference
	$(MAKE) BUILD=build/avx1 AVX1=1 inference
	$(PYTHON) scripts/test_model_check.py build/avx1/asm-llm
	$(PYTHON) scripts/test_q4_forward.py --mode avx1 --bin build/avx1/asm-llm --work build/avx1/q4_forward
	$(MAKE) test-hostile-files
	$(if $(GUARD),$(PYTHON) scripts/test_guard_run.py)

ci-readers:
	$(MAKE) test-readers-cpu
	$(MAKE) test-real-headers-check
	$(MAKE) test-cards-tie
	$(PYTHON) tests/readers/tables.py

# The programs around the engine
ci-tools:
	$(MAKE) test-eval
	$(MAKE) test-tie
	bash scripts/test_buildusb.sh

# The no-OS servers' USB sticks, x86-64 under OVMF and ARM64 under AAVMF
ci-usb:
	sh scripts/test_usb_images.sh

# The attestation, the server that links none of it, and tie for every system
ci-attest:
	$(MAKE) test-attest
	sh $(CI_JOBS)/attest-builds.sh

# The no-OS image with Qwen3 on KVM: SIZE, QUANT; the model's file is there already or fetched here
ci-smoke:
	bash $(CI_JOBS)/smoke.sh $(SIZE) $(QUANT)

# Q8_0, Q4_0 and Q4_K on one machine: numbers to read, nothing that can fail.  At night
ci-bench:
	bash $(CI_JOBS)/bench.sh $(SIZE)

# Answers with a schema: the grammar against its model, the worker and the server on generated models, then a real one, whose
# answers have to be the recorded ones, on both architectures
ci-structured:
	bash $(CI_JOBS)/structured.sh $(SIZE)

# Random schemas on Qwen3's vocabulary, and what a schema costs a token: at night
ci-schemas:
	test -f models/qwen3-$(SIZE)-q8_0.asmbin || scripts/ci_fetch_model.sh $(SIZE) q8_0
	$(MAKE) fuzz-jgram-$(if $(filter x86_64,$(HOST_ARCH)),x86,a64) FUZZ_VOCAB=models/qwen3-$(SIZE)-q8_0.asmbin
	$(MAKE) test-structured-perf REAL_MODEL=models/qwen3-$(SIZE)-q8_0.asmbin

# The tests of tie that start hundreds of programs, which the race detector's jobs leave out (race.sh), and what vet says
test-tie-programs: $(TARGET) synth-models
	cd server && $(GO_ENV) $(GO) vet ./...
	cd server && ASMLLM_ENGINE=$(abspath $(TARGET)) ASMLLM_MODEL=$(abspath $(SYNTH_DIR))/synth-s1-v2.asmbin $(GO_ENV) $(GO_TEST) -count=1 \
		-run '^(TestCheck|TestVerify|TestReplaySays|TestReplayNotes|TestReplayNotRun|TestBuildRefusals)$$' ./cmd/tie

# go test -race: WHAT is server, attest (the server built with attestation), or 0..5 for a sixth of tie's tests
ci-race:
	$(MAKE) $(if $(filter arm64 aarch64,$(HOST_ARCH)),$(A64_TARGET),$(TARGET)) synth-models
	bash $(CI_JOBS)/race.sh $(WHAT)

# The ARMv8.0 port (01-qwen3-inference/arm64, shared/arm64, 02-baremetal-os/arm64), under QEMU
ci-arm-kernels:
	$(MAKE) -C shared/arm64 test
	bash $(CI_JOBS)/arm-clang.sh

ci-arm-inference:
	bash $(CI_JOBS)/arm-inference.sh

ci-arm-boot:
	$(MAKE) -C 02-baremetal-os/arm64 test

ci-mac:
	bash $(CI_JOBS)/mac.sh

# suites.yml: the ARM engine against what the x86 engine recorded: GOLDEN, NATIVE_SUITES, then AFTER with the recordings too
ci-suite-arm:
	$(MAKE) test-a64-native GOLDEN=$(GOLDEN) NATIVE_SUITES="$(NATIVE_SUITES)"
	$(if $(AFTER),$(MAKE) $(AFTER) A64_PREFIX= A64_RUN= GOLDEN=$(abspath build/golden-native/golden) GOLDEN_E2E=$(abspath build/golden-native/golden-e2e) \
		GOLDEN_RSS=$(abspath build/golden-native/golden-rss) GOLDEN_Q35=$(abspath build/golden-native/golden-q35))
