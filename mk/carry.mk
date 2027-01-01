# What an engine keeps from one step to the next, and whose it is (tests/exact/carry_test.py). This machine's engine, with its names
.PHONY: test-carry test-carry-exact test-carry-fast
test-carry-exact test-carry-fast: test-carry-%:
	$(MAKE) test-carry CARRY_OPTS="--modes=--$* $(CARRY_OPTS)"
$(A64_DUAL_TARGET)-dbg: $(A64_DUAL_TARGET)
	$(A64_LD) $(filter-out -s,$(A64_P1_LDFLAGS)) $(subst @MM@,$(A64_DDIR)/matmul.o,$(A64_P1_TMPL)) -o $@
CARRY_CPU = $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET)-dbg $(Q35_TARGET)-dbg,$(A64_DUAL_TARGET)-dbg)
test-carry: $(CARRY_CPU)
	$(PYTHON) tests/exact/carry_test.py --bin $(word 1,$(CARRY_CPU)) $(addprefix --bin35 ,$(word 2,$(CARRY_CPU))) $(CARRY_OPTS)
