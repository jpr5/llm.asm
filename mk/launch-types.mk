
# Each launch's kernel reads the type that its matrix has, for every length of a prompt at which a kernel changes, on the headers of the
# models that people run (scripts/gpu/test_launch_types.py; gpu/bm/kernels/reads.tsv is what the kernels read): no GPU, no weights
# (x86-64 Linux with nasm, GNU ld and numpy).  LAUNCH_TYPES: its options, all files without --only
#   test-gpu-launch-types        an L4, an A10G and an L40S, and that the test finds a kernel for another type
#   test-gpu-launch-types-more   a V100, Blackwell, Hopper, and AMD's three generations
#   test-gpu-kernel-widths       the check beside a kernel lets no width through that the kernel can't do, and a chunk's buffers are whole
#                                tiles, whatever TIE_CHUNK says (test_kernel_widths.py)
.PHONY: test-gpu-launch-types test-gpu-launch-types-more test-gpu-kernel-widths
LAUNCH_DIR := $(BUILD)/gpu/launch-types
LAUNCH_SM86 = l4=$(LAUNCH_DIR)/l4,58 a10g=$(LAUNCH_DIR)/a10g,80 l40s=$(LAUNCH_DIR)/l40s,142
LAUNCH_MORE = v100=$(LAUNCH_DIR)/sm70 blackwell=$(LAUNCH_DIR)/sm120 hopper=$(LAUNCH_DIR)/sm90 $(foreach v,10 11 12,gfx$(v)=$(LAUNCH_DIR)/gfx$(v))
LAUNCH_KNOWN = --known scripts/gpu/launch_types_known.txt
LAUNCH_TYPES ?=
test-gpu-launch-types:
	mkdir -p $(LAUNCH_DIR)
	sh scripts/gpu/ops.sh > /dev/null
	TRACE_TENSORS=1 sh scripts/gpu/trace/link.sh ops $(LAUNCH_DIR)/a10g
	TRACE_TENSORS=1 CARD=l4 sh scripts/gpu/trace/link.sh ops $(LAUNCH_DIR)/l4
	TRACE_TENSORS=1 CARD=l40s sh scripts/gpu/trace/link.sh ops $(LAUNCH_DIR)/l40s
	$(PYTHON) scripts/gpu/test_launch_types.py $(LAUNCH_SM86) --plant
	$(PYTHON) scripts/gpu/test_launch_types.py $(LAUNCH_SM86) $(LAUNCH_KNOWN) --save $(LAUNCH_DIR)/sm86.json $(LAUNCH_TYPES)
test-gpu-launch-types-more:
	mkdir -p $(LAUNCH_DIR)
	sh scripts/gpu/ops_sm70.sh > /dev/null
	TRACE_TENSORS=1 sh scripts/gpu/trace/link.sh ops70 $(LAUNCH_DIR)/sm70
	sh scripts/gpu/ops_sm120.sh > /dev/null
	TRACE_TENSORS=1 TRACE_SMS=82 sh scripts/gpu/trace/link120.sh ops $(LAUNCH_DIR)/sm120
	sh scripts/gpu/ops_sm90.sh > /dev/null
	TRACE_TENSORS=1 TRACE_SMS=132 sh scripts/gpu/trace/link120.sh ops90 $(LAUNCH_DIR)/sm90
	sh scripts/gpu/g11run.sh > /dev/null
	set -e; for v in 10 11 12; do sh scripts/gpu/ops_gfx$$v.sh $(CURDIR)/build/gpu/g11run/launchamd.o > /dev/null; cp build/gpu/ops_gfx$$v/tieops $(LAUNCH_DIR)/gfx$$v; done
	$(PYTHON) scripts/gpu/test_launch_types.py $(LAUNCH_MORE) $(LAUNCH_KNOWN) --save $(LAUNCH_DIR)/more.json $(LAUNCH_TYPES)
test-gpu-kernel-widths:
	mkdir -p $(LAUNCH_DIR)
	OPS_TEST=-DOPS_TIGHT sh scripts/gpu/ops.sh > /dev/null
	TRACE_DATA=1 TRACE_FILLS=1 TRACE_GUARD=1 sh scripts/gpu/trace/link.sh ops $(LAUNCH_DIR)/tight
	sh scripts/gpu/ops.sh > /dev/null
	TRACE_DATA=1 TRACE_FILLS=1 TRACE_GUARD=1 sh scripts/gpu/trace/link.sh ops $(LAUNCH_DIR)/ends
	$(PYTHON) scripts/gpu/test_kernel_widths.py $(LAUNCH_DIR)/tight --only Qwen3-4B-Q4 --widths 2560 --tokens 128 --short 64
	$(PYTHON) scripts/gpu/test_kernel_widths.py $(LAUNCH_DIR)/ends --only Qwen3-4B-Q4 --widths 2560 --tokens 576
	$(PYTHON) scripts/gpu/test_kernel_widths.py $(LAUNCH_DIR)/tight --tokens 128 $(KERNEL_WIDTHS)
# The switches by which a test makes a GPU engine go a second way make it go one (scripts/gpu/test_card_ways.py, tests/exact/card_ways.txt): after the
# two above, whose engines it runs (and behind them when one make is given both).  CARD_WAYS: its options
.PHONY: test-gpu-ways test-gpu-ways-more
test-gpu-ways: | $(filter test-gpu-launch-types,$(MAKECMDGOALS))
	$(PYTHON) scripts/gpu/test_card_ways.py $(LAUNCH_SM86) $(CARD_WAYS)
test-gpu-ways-more: | $(filter test-gpu-launch-types-more,$(MAKECMDGOALS))
	$(PYTHON) scripts/gpu/test_card_ways.py $(LAUNCH_MORE) $(CARD_WAYS)
