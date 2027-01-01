# The CPU engines with a page that nobody can touch behind every array of their own memory (scripts/redzones.py): whoever reads or writes past one
# ends with signal 11, and doesn't get, or change, what lies behind it.  x86-64 and ARM64 Linux, this machine's.
# What a request leaves is filled with a pattern in them (shared/request_rules.inc, RQ_PLANTED): whoever reads it in the next one shows.
#   make guarded                    builds them, into build/guarded
#   make GUARDED=1 test-...         a test of the CPU engines, on them.  test-guarded: those of GUARDED_TESTS
#   make fuzz-rooms                 files whose numbers have products about as large as those arrays (scripts/fuzz_gguf.py --products); ROOMS_SECONDS: for how long
GUARD_DIR := $(BUILD)/guarded
ROOMS_SECONDS ?= 600
ROOMS_SEED ?= 1
ROOMS_JOBS ?= $(FAULT_JOBS)
GUARDED_TESTS ?= test-exact-models test-widths test-together test-slots-$(if $(filter x86_64,$(HOST_ARCH)),x86,a64) test-readers-cpu test-hostile-files
GUARD_BINS := $(if $(filter x86_64,$(HOST_ARCH)),build/asm-llm build/asm-llm-qwen35,build/a64/dual/asm-llm)
GUARD_FROM = $(if $(filter x86_64,$(HOST_ARCH)),shared/*.asm shared/*.inc 01-qwen3-inference/main.asm,./aarch64/*.s ./aarch64/*.inc)
.PHONY: guarded test-guarded fuzz-rooms
guarded: $(GUARD_RUN)
	rm -rf $(GUARD_DIR) && mkdir -p $(GUARD_DIR)/src
	tar cf - Makefile mk shared aarch64 x86 scripts tests 01-qwen3-inference server/exact.version server/internal/modules | tar xf - -C $(GUARD_DIR)/src
	sed 's/^RQ_RULE RQ_PLANTED, 0/RQ_RULE RQ_PLANTED, 1/' shared/request_rules.inc > $(GUARD_DIR)/src/shared/request_rules.inc
	cd $(GUARD_DIR)/src && $(PYTHON) scripts/redzones.py . $$(ls $(GUARD_FROM) | grep -v _rules)
	$(MAKE) -C $(GUARD_DIR)/src GUARDED= LDFLAGS="$(filter-out -s,$(LDFLAGS))" $(GUARD_BINS)
	for b in $(GUARD_BINS); do mv $(GUARD_DIR)/src/$$b $(GUARD_DIR)/ && $(PYTHON) scripts/redzones.py --close $(GUARD_DIR)/$${b##*/} || exit 1; done
	rm -rf $(GUARD_DIR)/src
test-guarded: guarded
	$(MAKE) GUARDED=1 $(GUARDED_TESTS)
fuzz-rooms: guarded gguf-faults-files $(HOSTILE_TINY)
	$(PYTHON) scripts/fuzz_gguf.py $(if $(filter x86_64,$(HOST_ARCH)),--x86 $(GUARD_DIR)/asm-llm --x86-35 $(GUARD_DIR)/asm-llm-qwen35,--a64 $(GUARD_DIR)/asm-llm) \
		--guard $(GUARD_RUN) --products --seconds $(ROOMS_SECONDS) --seed $(ROOMS_SEED) --jobs $(ROOMS_JOBS) --keep $(BUILD)/fuzz-rooms $(FAULT_ALL) $(QWEN4_TABLES)
# (what a recipe says by these names, for every target above and below; what builds them has the names of before)
ifneq ($(GUARDED),)
TARGET := $(GUARD_DIR)/asm-llm
Q35_TARGET := $(GUARD_DIR)/asm-llm-qwen35
A64_DUAL_TARGET := $(GUARD_DIR)/asm-llm
endif
