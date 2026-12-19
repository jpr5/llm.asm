# Launch traces of the SM86 engines, without a GPU.
#
# Each engine is linked against trace_nvrm.asm (build/asm-llm-gpu-trace and
# build/qwen35-trace in the engines' directories, nasm + ld only) and run on
# a synthetic GGUF: a real model's header with zero tensor data, written by
# synth_gguf.py. It records every allocation, copy, submit and launch to
# trace.bin; cmp.py compares two traces launch by launch.
#
#   make test                        record twice, check the traces agree, check
#                                    cmp.py, check baseline.txt (CI)
#   make record TAG=before           record every engine and prompt into build/before/
#   make compare A=before B=after    compare two recordings (launches, and the
#                                    bytes the host wrote: cmp.py --hashes)
#   make list TAG=before             list each recorded launch stream
#   make baseline                    rewrite baseline.txt from a new recording
#
# Before and after a change: `make record TAG=before`, change the engine,
# `make record TAG=after`, `make compare A=before B=after`. build/ is not
# tracked, so the first recording survives a git checkout.
#
# baseline.txt holds each stream's launch count, a digest of its launches
# (kernel, shape, parameters with pointers as allocation + offset) and its
# launches per kernel. `make test` fails when a recording does not match it,
# so a change to what the engines launch shows up in CI. When the change is
# meant, run `make baseline` and commit baseline.txt with it; the diff shows
# which kernels' counts moved.
#
# Host memory: the fake GPU's memory is host memory, so a recording holds the
# weights twice (the GGUF's pages and the copy). The engines run one at a
# time; Qwen3-4B Q4_K_M peaks at 5.0 GiB RSS, Qwen3.5-0.8B at 1.6 GiB. On a
# smaller machine, LAYERS=N records the models cut to their first N layers
# (synth_gguf.py --layers): `make test LAYERS=8` peaks at 1.6 GiB, launches
# the same kernels as the full models (both of Qwen3.5's layer kinds, both
# of Q4_K_M's quant mixes) and checks everything but baseline.txt, which is
# for the full models.

DENSE  := ../../kernels/sm86/dense
QWEN35 := ../../kernels/sm86/qwen35-moe
BUILD  := build
GEN    := 8
LAYERS :=
L      := $(if $(LAYERS),-L$(LAYERS))
SHORT  := Explain x86 assembly language in one sentence.
# 14 times SHORT, about 650 tokens with the synthetic byte-level vocabulary:
# two prompt chunks of up to 512 tokens
LONG   := $(foreach i,1 2 3 4 5 6 7 8 9 10 11 12 13 14,$(SHORT))

ENGINES := dense qwen35
PROMPTS := short long
dense_bin    := $(DENSE)/build/asm-llm-gpu-trace
dense_model  := qwen3-4b
dense_args   := --gpu 0 --kv-fp16 --raw --tokens -n $(GEN)
qwen35_bin   := $(QWEN35)/build/qwen35-trace
qwen35_model := qwen35-0.8b
qwen35_args  := --gpu 0 --raw -n $(GEN)

.PHONY: all bins record compare list digest baseline check-baseline test clean FORCE

all: bins

bins:
	$(MAKE) -C $(DENSE) build/asm-llm-gpu-trace
	$(MAKE) -C $(QWEN35) build/qwen35-trace

$(BUILD):
	mkdir -p $@

# MODEL.gguf, or MODEL-LN.gguf: the first N layers
$(BUILD)/%.gguf: synth_gguf.py | $(BUILD)
	python3 -B synth_gguf.py $(subst -L, --layers ,$*) $@

# record TAG=name: each engine on each prompt, into build/TAG/ENGINE-PROMPT/
record: bins $(foreach e,$(ENGINES),$(BUILD)/$($(e)_model)$(L).gguf)
	@test -n "$(TAG)" || { echo "record: set TAG" >&2; exit 2; }
	@set -e; for e in $(ENGINES); do \
		for p in $(PROMPTS); do \
			d=$(BUILD)/$(TAG)/$$e-$$p; rm -rf $$d; mkdir -p $$d; \
			case $$e in dense) bin=$(dense_bin); model=$(dense_model); args="$(dense_args)";; \
			            qwen35) bin=$(qwen35_bin); model=$(qwen35_model); args="$(qwen35_args)";; esac; \
			case $$p in short) prompt="$(SHORT)";; long) prompt="$(LONG)";; esac; \
			cp $$bin $$d/engine; \
			(cd $$d && ./engine -m ../../$$model$(L).gguf $$args -p "$$prompt" > out.txt 2>&1) || \
				{ cat $$d/out.txt; echo "record: $$e $$p failed" >&2; exit 1; }; \
			printf '%-14s ' $$e-$$p; python3 -B cmp.py --list $$d/engine $$d/trace.bin | tail -n 1; \
		done; \
	done

# compare A=tag B=tag
compare:
	@test -n "$(A)" -a -n "$(B)" || { echo "compare: set A and B" >&2; exit 2; }
	@rc=0; for e in $(ENGINES); do for p in $(PROMPTS); do \
		echo "== $$e-$$p"; \
		python3 -B cmp.py --hashes $(BUILD)/$(A)/$$e-$$p/engine $(BUILD)/$(A)/$$e-$$p/trace.bin \
			$(BUILD)/$(B)/$$e-$$p/engine $(BUILD)/$(B)/$$e-$$p/trace.bin || rc=1; \
	done; done; exit $$rc

list:
	@test -n "$(TAG)" || { echo "list: set TAG" >&2; exit 2; }
	@for e in $(ENGINES); do for p in $(PROMPTS); do \
		echo "== $$e-$$p"; python3 -B cmp.py --list $(BUILD)/$(TAG)/$$e-$$p/engine $(BUILD)/$(TAG)/$$e-$$p/trace.bin; \
	done; done

# digest TAG=name: the recording's lines for baseline.txt, into build/TAG/digest.txt
digest:
	@test -n "$(TAG)" || { echo "digest: set TAG" >&2; exit 2; }
	@set -e; for e in $(ENGINES); do for p in $(PROMPTS); do \
		python3 -B cmp.py --digest $$e-$$p $(BUILD)/$(TAG)/$$e-$$p/engine $(BUILD)/$(TAG)/$$e-$$p/trace.bin; \
	done; done > $(BUILD)/$(TAG)/digest.txt

baseline:
	@test -z "$(LAYERS)" || { echo "baseline: baseline.txt is for the full models; unset LAYERS" >&2; exit 2; }
	$(MAKE) record TAG=baseline
	$(MAKE) digest TAG=baseline
	{ echo "# make -C 00-engine/tools/trace baseline: launches per stream (GEN=$(GEN), full models)"; \
	  cat $(BUILD)/baseline/digest.txt; } > baseline.txt
	@echo "baseline.txt written"

check-baseline:
	@test -n "$(TAG)" || { echo "check-baseline: set TAG" >&2; exit 2; }
	@$(MAKE) --no-print-directory digest TAG=$(TAG)
	@if grep -v '^#' baseline.txt | diff -u - $(BUILD)/$(TAG)/digest.txt; then \
		echo "launch streams match baseline.txt"; \
	else \
		echo "The launch streams differ from baseline.txt (above: - baseline, + this build)." >&2; \
		echo "If the change is meant: make -C 00-engine/tools/trace baseline, and commit baseline.txt." >&2; \
		exit 1; \
	fi

# The same build twice: the same launch stream, byte for byte; cmp.py catches
# a swapped pointer; the streams match baseline.txt (full models only).
test:
	$(MAKE) record TAG=run1
	$(MAKE) record TAG=run2
	$(MAKE) compare A=run1 B=run2
	@set -e; for e in $(ENGINES); do for p in $(PROMPTS); do \
		cmp $(BUILD)/run1/$$e-$$p/trace.bin $(BUILD)/run2/$$e-$$p/trace.bin; \
	done; done; echo "traces identical"
	@set -e; for e in $(ENGINES); do \
		python3 -B test_cmp.py $(BUILD)/run1/$$e-short/engine $(BUILD)/run1/$$e-short/trace.bin; \
	done
ifeq ($(LAYERS),)
	$(MAKE) check-baseline TAG=run1
else
	@echo "baseline.txt not checked (LAYERS=$(LAYERS); it is for the full models)"
endif

clean:
	rm -rf $(BUILD)
