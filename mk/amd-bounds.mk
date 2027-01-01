# The V710's launches (the gfx11 pack) on the wave32 emulator: each stays inside what was asked for, for shapes that a file
# may have, and nothing of what a prompt left gets into the next one's answer.  x86-64 Linux with nasm, GNU ld and numpy.
# AMD_ONLY=edges or left: one of the two.  AMD_SECONDS=N, AMD_SEED=N: shapes by chance, too, for so long; AMD_LEFT: more options of scripts/gpu/test_amd_left.py
.PHONY: test-amd-left test-amd-host
test-amd-left:
	sh scripts/gpu/g11run.sh > /dev/null
	sh scripts/gpu/ops_gfx11.sh $(CURDIR)/build/gpu/g11run/emuamd.o > /dev/null
	$(PYTHON) scripts/gpu/test_amd_left.py build/gpu/ops_gfx11/tieops build/amd-left --only $(or $(AMD_ONLY),edges$(comma)left) --seconds $(or $(AMD_SECONDS),1) --seed $(or $(AMD_SEED),1) $(AMD_LEFT)
# What the V710's driver reads by numbers that others give it (AMD's firmware files, the host's table and memory size, the
# tool's check file), and the case files of the kernels' runner: each number wrong in turn.  x86-64 Linux, some seconds
test-amd-host:
	sh scripts/gpu/test_amd_host.sh
# The same for the model files of tests/readers, each with one number changed: what the runtime of each AMD pack takes and refuses, with
# nothing behind it (run.py --amd), then where the launches for the files that it takes read and write (--amd-edges).
# AMD_PACKS=gfx11: one of them.  AMD_ONLY=files or edges.  READERS: run.py's options.  x86-64 Linux, as the others
.PHONY: test-amd-files
AMD_PACKS ?= gfx11 gfx10 gfx12
test-amd-files: readers-files
	sh scripts/gpu/g11run.sh > /dev/null
	set -e; for g in $(AMD_PACKS); do o=build/gpu/ops_$$g; \
		sh scripts/gpu/ops_$$g.sh $(CURDIR)/build/gpu/g11run/emuamd.o > /dev/null; \
		ld -static -nostdlib -z noexecstack -o $$o/tieops-nothing $$(cat $$o/tieops.o-list) build/gpu/g11run/nullamd.o; \
		$(if $(filter edges,$(AMD_ONLY)),,$(PYTHON) tests/readers/run.py $(GUARD) --jobs $(FAULT_JOBS) $(READERS) --amd $$o/tieops-nothing;) \
		$(if $(filter files,$(AMD_ONLY)),,$(PYTHON) tests/readers/run.py --jobs $(FAULT_JOBS) $(READERS) --amd-edges $$o/tieops;) done
# An AMD GPU whose memory ends just behind what the engine takes: what it promises itself it has (scripts/gpu/test_memory_end.py), with the
# layers and widths of the real files that these packs run.  No GPU; x86-64 Linux, a minute a pack
.PHONY: test-amd-memory
test-amd-memory:
	set -e; for g in $(AMD_PACKS); do \
		sh scripts/gpu/ops_$$g.sh > /dev/null; \
		$(PYTHON) scripts/gpu/test_memory_end.py build/gpu/ops_$$g/tieops-null build/gpu/memory-end-$$g Qwen3-; done
# No register is touched while a load into it is in flight, on every way through every kernel of the three AMD packs: nasm and python3, some seconds
.PHONY: test-gfx-waits
test-gfx-waits:
	$(PYTHON) gpu/bm/kernels/gfx11/tests/waits.py
# Files whose matrices are in types that no AMD kernel reads, or in mixtures: the lines of tests/exact/gpu/formats.tsv for the families
# that AMD's packs have, on the wave32 emulator, against the CPU engine.  AMD_PACKS=gfx11: one of them; FORMATS=WORD: the lines with it
.PHONY: test-amd-formats
test-amd-formats: inference
	JOBS=$(or $(FORMAT_JOBS),4) sh scripts/gpu/test_formats.sh --amd '$(AMD_PACKS)' '$(FORMATS)'
