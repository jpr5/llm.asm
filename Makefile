# (first of all: what whoever calls make has given.  The containers' stages have no mk/, and nobody gives them a name)
-include mk/names.mk

# --- Cross-platform toolchain detection ---
# Linux  : GNU binutils (ld, objcopy) supports all ELF and linker-script flags natively.
# macOS  : Apple ld/objcopy only targets Mach-O; use LLVM (ld.lld, llvm-objcopy) or mold.
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

#Default to using kvm if we are running on Linux and the architecture is x86_64.
ifeq ($(UNAME_S),Linux)
	ifeq ($(UNAME_M),x86_64)
		QEMU_ACCEL := -enable-kvm -cpu host
	endif
endif

#For macOS, we use TCG or HVF depending on the architecture.
ifeq ($(UNAME_S),Darwin)
        ifeq ($(UNAME_M),arm64)
                QEMU_ACCEL := -accel tcg,thread=multi -cpu max
        endif
        ifeq ($(UNAME_M),x86_64)
                QEMU_ACCEL := -accel hvf -cpu host
        endif 
endif

ifeq ($(UNAME_S),Darwin)
  LLVM_BIN := $(firstword \
    $(wildcard /opt/homebrew/opt/llvm/bin) \
    $(wildcard /usr/local/opt/llvm/bin) \
    $(wildcard /opt/local/libexec/llvm-devel/bin) \
    $(wildcard /opt/local/libexec/llvm-21/bin) \
    $(wildcard /opt/local/libexec/llvm-19/bin) \
    $(wildcard /opt/local/libexec/llvm-18/bin) \
    $(wildcard /opt/local/libexec/llvm-17/bin) \
    $(patsubst %/,%,$(dir $(shell command -v ld.lld 2>/dev/null))) \
  )
  LLD_BIN := $(firstword \
	$(wildcard /opt/homebrew/opt/lld/bin) \
	$(wildcard /usr/local/opt/lld/bin) \
    $(wildcard $(LLVM_BIN)) \
    $(patsubst %/,%,$(dir $(shell command -v ld.lld 2>/dev/null))) \
  )
  OS_LD   := $(if $(LLD_BIN),$(LLD_BIN)/ld.lld,ld.lld)
  OBJCOPY := $(if $(LLVM_BIN),$(LLVM_BIN)/llvm-objcopy,llvm-objcopy)
  LD      := $(if $(shell command -v mold 2>/dev/null),mold,$(OS_LD))
else
  LD      := ld
  OBJCOPY := objcopy
  OS_LD   := ld
endif

NASM := nasm

comma := ,
# The modules that a build has or hasn't, each a variable that is 1 or 0 (server/internal/modules/modules.tsv; STEERING=0, SPLITTING=1).
# What isn't as we publish it goes into a folder of build/ of its own.
# A word for each: NAME:VARIABLE:PUBLISHED:TAG:FOLDER:OPTION (of tie build; -: none):PARTS
MODULES := $(shell awk -F '\t' 'NR > 1 { print $$1 ":" $$2 ":" $$3 ":" $$4 ":" $$5 ":" $$7 ":" $$6 }' server/internal/modules/modules.tsv)
$(if $(MODULES),,$(error server/internal/modules/modules.tsv: no module in it))
# $(1) = its variable, $(2) = as we publish it, $(3) = its tag, $(4) = its folder, $(5) = its option
define MODULE_LINE
$(1) ?= $(2)
$$(if $$(filter 0 1,$$($(1))),,$$(error $(1) is 1 or 0))
MODULE_ARGS += $(if $(filter -,$(5)),,--build-arg $(1)=$$($(1)))
ifneq ($$($(1)),$(2))
export $(1)
MODULE_DEFS += -D$(1)=$$($(1))
MODULE_SYMS += --defsym $(1)=$$($(1))
MODULE_TAGS := $$(MODULE_TAGS)$(if $(filter +% -,$(3)),,$$(comma)$(3))
MODULE_DIR := $$(MODULE_DIR)/$(4)
MODULE_MORE += $(if $(filter -,$(5)),$(1)=$$($(1)))
endif
ifeq ($(patsubst +%,1,$(3))$$($(1)),11)
MODULE_TAGS := $$(MODULE_TAGS)$(patsubst +%,$$(comma)%,$(3))
endif
endef
MODULE_ARGS :=
MODULE_MORE :=
MODULE_DEFS :=
MODULE_SYMS :=
MODULE_TAGS :=
MODULE_DIR :=
module_word = $(word $(2),$(subst :, ,$(1)))
$(foreach m,$(MODULES),$(eval $(call MODULE_LINE,$(call module_word,$(m),2),$(call module_word,$(m),3),$(call module_word,$(m),4),$(call module_word,$(m),5),$(call module_word,$(m),6))))
MODULE_ARGS += $(if $(strip $(MODULE_MORE)),--build-arg MODULES="$(strip $(MODULE_MORE))")
NASM += $(MODULE_DEFS)

LDFLAGS := --gc-sections -s -z noexecstack -z noseparate-code
BUILD   := build$(MODULE_DIR)
SPLIT_OBJS := $(if $(filter 1,$(SPLITTING)),split_open sha256)
# (HTTPS is the same with the modules and without them)
TLS_BUILD := $(patsubst build$(MODULE_DIR)/%,build/%,$(BUILD)/tls)

# MODEL_ARCH selects the bare-metal kernel: qwen3 (default, .asmbin v1/v2, Qwen3-0.6B) or
# qwen35 (-DQWEN35=1, .asmbin v3, Qwen3.5-2B: DeltaNet + gated attention). `make os-qwen35` builds the latter.
MODEL_ARCH ?= qwen3
ifeq ($(MODEL_ARCH),qwen35)
OS_SUFFIX := -qwen35
MODEL     ?= models/qwen35-2b-q8_0-v3.asmbin
# the ~2 GB module needs a 4G guest
RAM       ?= 4G
endif

# Portable defaults (override on CLI, e.g. make inference FAST_Q8=0)
FAST_Q8 ?= 1
AVX1    ?= 0
# SSE2=1: x86-64 BASELINE build of the bare-metal OS only (`make os`): no AVX/AVX2/FMA/F16C/
# SSSE3 at all, so it runs on any x86-64 CPU (Core 2, Athlon 64/Phenom, ...). Implies
# FAST_Q8=1 and uses shared/matmul_sse2.asm. The Linux phases are not ported:
#   make BUILD=build-sse2 SSE2=1 os
SSE2    ?= 0
ifeq ($(SSE2),1)
FAST_Q8 := 1
MATMUL_SRC := matmul_sse2
ifeq ($(AVX1),1)
$(error SSE2=1 and AVX1=1 are different baselines; pick one)
endif
else
MATMUL_SRC := matmul
endif
MODEL   ?= models/qwen3-0.6b-q8_0.asmbin
DATA    ?= data/tinyshakespeare.txt
SMP     ?= 16
RAM     ?= 2G
CMDLINE ?=
CHAT_SESSIONS ?= 1
# Optional bare-metal features, independent of each other, each built in its own directory; with
# all off the kernel has none of their code:
#   TLOG=1  token log and /tlog (tlog= tlog_wrap= boot options)
#   NET=1   network drivers (PCI cards) and /net (ip= gw=)
#   NIC_LOG=1  with NET=1: the Intel driver's step-by-step [i219] log on COM1 (off by default)
#   KVM_IDLE=1  halt idle vCPUs at the console on KVM with xAPIC
TLOG ?= 0
NET ?= 0
NIC_LOG ?= 0
KVM_IDLE ?= 0

ifneq ($(words $(CHAT_SESSIONS)),1)
$(error CHAT_SESSIONS must be one integer from 1 to 4)
endif
ifeq ($(filter 1 2 3 4,$(CHAT_SESSIONS)),)
$(error CHAT_SESSIONS must be an integer from 1 to 4)
endif
ifneq ($(words $(NET)),1)
$(error NET must be 0 or 1)
endif
ifeq ($(filter 0 1,$(NET)),)
$(error NET must be 0 or 1)
endif
ifneq ($(words $(TLOG)),1)
$(error TLOG must be 0 or 1)
endif
ifeq ($(filter 0 1,$(TLOG)),)
$(error TLOG must be 0 or 1)
endif

# Host architecture. On x86_64 the targets below build the x86 projects. On
# aarch64, inference / test-math / check / all build the A64 port of project
# 01 instead (see "AArch64 port" below); projects 02-05 are x86-64 only.
#
# Compile-time kernel toggles:
#   FAST_Q8=1|0    x86 only: INT8xINT8 AVX2 kernel (default) or FP32 activations
#   AVX1=1         x86 only: Sandy Bridge / Ivy Bridge build (no AVX2, FMA, F16C;
#                  Q8_0 files only: no Q4 kernels, no Qwen3.5 build)
#   SSE2=1         x86 only: baseline build of the bare-metal OS (see above)
#   A64_EXACT=0|1  AArch64 only: fast kernel (default, Q8_VARIANT=rt|n) or the kernel
#                  that is bit-exact with the x86 FAST_Q8=1 build
HOST_ARCH := $(shell uname -m)

# Stamp file tracks FAST_Q8 / AVX1 / SSE2 compile-time toggles so toggling rebuilds cleanly
FAST_Q8_STAMP := $(BUILD)/.cfg_q8_$(FAST_Q8)_avx1_$(AVX1)_sse2_$(SSE2)
CHAT_SESSIONS_STAMP := $(BUILD)/.chat_sessions_$(CHAT_SESSIONS)

# --- Shared x86-64 NASM modules ---
SHARED_DIR := shared
# AVX_VNNI=0: upstream's 256-bit AVX-VNNI Q8_0 path is not in this matmul.asm (shared/isa.inc
# and 02-baremetal-os/smp.asm default it to 1)
AFLAGS     := -f elf64 -DFAST_Q8=$(FAST_Q8) -DAVX1=$(AVX1) -DAVX_VNNI=0 -I$(SHARED_DIR)/

# --- Phase 1: Qwen3-0.6B Linux Inference Engine (static ELF) ---
P1_DIR  := 01-qwen3-inference
TARGET  := $(BUILD)/asm-llm
TEST    := $(BUILD)/test_math
TEST_Q4 := $(BUILD)/test_q4

P1_SHARED_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/threads.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/pretok.o \
	$(BUILD)/transformer.o \
	$(BUILD)/gguf.o \
	$(BUILD)/arch.o \
	$(BUILD)/jgram.o $(BUILD)/guess.o

# split_open (--split) proves its secret with the images' SHA-256: an image has its own sha256.o
P1_OBJS := $(P1_SHARED_OBJS) $(SPLIT_OBJS:%=$(BUILD)/%.o) $(BUILD)/main.o

TEST_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_math.o

# Qwen3.5 build of the same engine (x86_64 hosts; rules in the Phase 1 section)
Q35_BUILD  := $(BUILD)/q35
Q35_TARGET := $(BUILD)/asm-llm-qwen35
Q35_AFLAGS := -f elf64 -DFAST_Q8=1 -DQWEN35=1 -I$(SHARED_DIR)/
Q35_OBJS   := $(foreach o,syscalls math matmul threads tokenizer pretok transformer gguf jgram guess $(filter-out sha256,$(SPLIT_OBJS)) main,$(Q35_BUILD)/$(o).o) $(patsubst %,$(BUILD)/%.o,$(filter sha256,$(SPLIT_OBJS)))

TEST_Q4_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_q4.o

TEST_Q8B := $(BUILD)/test_q8b
TEST_Q8B_OBJS := $(BUILD)/syscalls.o $(BUILD)/math.o $(BUILD)/matmul.o $(BUILD)/test_q8b.o
TEST_Q4KF := $(BUILD)/test_q4kf
TEST_Q4KF_OBJS := $(BUILD)/syscalls.o $(BUILD)/math.o $(BUILD)/matmul.o $(BUILD)/test_q4kf.o
TEST_Q8F := $(BUILD)/test_q8f
TEST_Q8F_OBJS := $(BUILD)/syscalls.o $(BUILD)/math.o $(BUILD)/matmul.o $(BUILD)/test_q8f.o

# --- Phase 2: Bare-Metal Bootable LLM OS (Multiboot 1 kernel) ---
P2_DIR     := 02-baremetal-os
UEFI_TP_SELFTEST ?= 0
ifeq ($(TLOG),1)
OS_SUFFIX := $(OS_SUFFIX)-tlog
endif
ifeq ($(NET),1)
OS_SUFFIX := $(OS_SUFFIX)-net
ifeq ($(NIC_LOG),1)
OS_SUFFIX := $(OS_SUFFIX)-niclog
endif
endif
ifeq ($(KVM_IDLE),1)
IDLE_SUFFIX := -idle
OS_SUFFIX := $(OS_SUFFIX)$(IDLE_SUFFIX)
endif
ifeq ($(UEFI_TP_SELFTEST),1)
OS_SUFFIX := $(OS_SUFFIX)-tp-run-selftest
endif
OS_BUILD   := $(BUILD)/os$(OS_SUFFIX)
OS_ELF64   := $(OS_BUILD)/asm-llm-os.elf64
OS_ELF     := $(BUILD)/asm-llm-os$(OS_SUFFIX).elf
OS_ISO     := $(BUILD)/asm-llm-os$(OS_SUFFIX).iso
OS_AFLAGS  := -f elf64 -DBARE_METAL -DFAST_Q8=$(FAST_Q8) -DAVX1=$(AVX1) -DAVX_VNNI=0 -DSSE2=$(SSE2) -DMAX_CHAT_SESSIONS=$(CHAT_SESSIONS) -DTLOG=$(TLOG) -DNET=$(NET) -I$(SHARED_DIR)/ -I$(P2_DIR)/
ifeq ($(UEFI_TP_SELFTEST),1)
OS_AFLAGS += -DTP_RUN_SELFTEST=1
endif
ifeq ($(MODEL_ARCH),qwen35)
OS_AFLAGS  += -DQWEN35=1
ifneq ($(AVX1)$(SSE2),00)
$(error MODEL_ARCH=qwen35 has no AVX1=1 or SSE2=1 build (the Qwen3.5 kernels need AVX2 + FMA + F16C))
endif
endif
ifeq ($(KVM_IDLE),1)
OS_AFLAGS  += -DKVM_IDLE=1
endif
ifeq ($(NIC_LOG),1)
OS_AFLAGS  += -DNIC_LOG=1
endif
OS_LDFLAGS := -m elf_x86_64 -T $(P2_DIR)/linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack

OS_OBJS := \
	$(OS_BUILD)/boot.o \
	$(OS_BUILD)/drivers.o \
	$(OS_BUILD)/fbcon.o \
	$(OS_BUILD)/runtime.o \
	$(OS_BUILD)/smp.o \
	$(OS_BUILD)/cpupm.o \
	$(OS_BUILD)/kernel.o \
	$(OS_BUILD)/math.o \
	$(OS_BUILD)/matmul.o \
	$(OS_BUILD)/tokenizer.o \
	$(OS_BUILD)/transformer.o \
	$(OS_BUILD)/ctxshift.o \
	$(OS_BUILD)/usb2ps2.o \
	$(OS_BUILD)/xhci.o \
	$(OS_BUILD)/pci.o
ifeq ($(UEFI_TP_SELFTEST),1)
OS_OBJS += $(OS_BUILD)/tp_run_selftest.o
endif
ifeq ($(TLOG),1)
OS_OBJS += $(OS_BUILD)/tlog.o $(OS_BUILD)/tlogcmd.o
ifeq ($(NET),1)
OS_OBJS += $(OS_BUILD)/tlognet.o $(OS_BUILD)/tokxfer.o   # /tlog send, load, host=
endif
endif

# NET=1 adds the network drivers (shared/net/) and /net (02-baremetal-os/net/). The xhci class
# driver table then also lists the USB Ethernet driver; without it the table is keyboard / mouse only.
NET_CORE    := nic nicutil netstack dhcp
NET_DRIVERS := e1000 r8169 rtl8139 virtio_net i219 usb_ecm
ifeq ($(NET),1)
OS_OBJS += $(OS_BUILD)/netcmd.o $(foreach m,$(NET_CORE) $(NET_DRIVERS),$(OS_BUILD)/$(m).o) $(OS_BUILD)/xhci_drivers_net.o
else
OS_OBJS += $(OS_BUILD)/xhci_drivers_hid.o
endif

# --- Phase 3: Pure x86-64 Mini-GPT Training & Inference Engine (static ELF) ---
P3_DIR       := 03-minigpt-train
TRAIN_BUILD  := $(BUILD)/train
TRAIN_TARGET := $(BUILD)/asm-gpt-train
TRAIN_AFLAGS := -f elf64 -I$(SHARED_DIR)/ -I$(P3_DIR)/

TRAIN_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(TRAIN_BUILD)/sgemm.o \
	$(TRAIN_BUILD)/kernels.o \
	$(TRAIN_BUILD)/model.o \
	$(TRAIN_BUILD)/tui.o \
	$(TRAIN_BUILD)/main.o

.PHONY: fuzz-net fuzz-net-run all inference inference-qwen35 test-math test-q4 check os os-qwen35 os-check os-iso os-iso-dual os-run isa-check train train-check check-all export-check qwen3-8b-check pretok-check nettest clean

ifneq ($(HOST_ARCH),aarch64)

all: inference $(TEST) os train

# --- Phase 1 Targets ---
# MODEL_ARCH=qwen35 builds the Qwen3.5 engine (build/asm-llm-qwen35, below) instead.
ifeq ($(MODEL_ARCH),qwen35)
inference: $(Q35_TARGET)
else
inference: $(TARGET)
endif

test-math: $(TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(FAST_Q8_STAMP): | $(BUILD)
	rm -f $(BUILD)/.cfg_* $(BUILD)/.fast_q8_* && touch $@

$(CHAT_SESSIONS_STAMP): | $(BUILD)
	rm -f $(BUILD)/.chat_sessions_* && touch $@

$(BUILD)/threads.o $(Q35_BUILD)/threads.o: $(SHARED_DIR)/split.inc
$(BUILD)/sha256.o: x86/baremetal/platform/sha256.asm | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@
$(BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/main.o $(Q35_BUILD)/main.o: $(SHARED_DIR)/guess_rows.inc $(SHARED_DIR)/files_read.inc $(SHARED_DIR)/guess.inc $(SHARED_DIR)/guess_rules.inc
$(BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/pick.inc $(SHARED_DIR)/prove.inc $(SHARED_DIR)/prove_rules.inc $(SHARED_DIR)/request_rules.inc $(SHARED_DIR)/kept_rules.inc $(SHARED_DIR)/keep.inc $(SHARED_DIR)/keep_many.inc $(SHARED_DIR)/keep_state.inc $(SHARED_DIR)/keep_same.inc $(SHARED_DIR)/keep_rules.inc $(SHARED_DIR)/file_rules.inc $(SHARED_DIR)/family_rules.inc $(SHARED_DIR)/pickrec.inc $(SHARED_DIR)/wproto.inc $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(TARGET): $(P1_OBJS)
	$(LD) $(LDFLAGS) $(P1_OBJS) -o $@

$(TEST): $(TEST_OBJS)
	$(LD) $(LDFLAGS) $(TEST_OBJS) -o $@

$(BUILD)/pretok.o $(Q35_BUILD)/pretok.o: $(SHARED_DIR)/unicode.inc
$(BUILD)/matmul.o $(Q35_BUILD)/matmul.o $(OS_BUILD)/matmul.o: $(SHARED_DIR)/matmul_fast.inc $(SHARED_DIR)/matmul_q40.inc $(SHARED_DIR)/matmul_q4g.inc $(SHARED_DIR)/matmul_q4kv.inc $(SHARED_DIR)/matmul_q4ka.inc $(SHARED_DIR)/matmul_q4kf.inc $(SHARED_DIR)/matmul_q4kfa.inc $(SHARED_DIR)/matmul_q4kf2.inc $(SHARED_DIR)/matmul_q6k.inc $(SHARED_DIR)/matmul_q8e.inc $(SHARED_DIR)/matmul_mx.inc $(SHARED_DIR)/matmul_nv.inc $(SHARED_DIR)/matmul_q4x.inc $(SHARED_DIR)/matmul_q4k8.inc $(SHARED_DIR)/matmul_q40.inc $(SHARED_DIR)/q4ksel.inc
$(BUILD)/transformer.o $(Q35_BUILD)/transformer.o $(OS_BUILD)/transformer.o: $(SHARED_DIR)/row_rs.inc $(SHARED_DIR)/row_sizes.inc $(SHARED_DIR)/ple.inc $(SHARED_DIR)/ple_rows.inc $(SHARED_DIR)/ple_nums.inc $(SHARED_DIR)/host_ahead.inc $(SHARED_DIR)/load_ahead.inc $(SHARED_DIR)/parts.inc $(SHARED_DIR)/att_heads.inc $(SHARED_DIR)/deepseek.inc $(SHARED_DIR)/ds_rules.inc $(SHARED_DIR)/gemma.inc $(SHARED_DIR)/gptoss.inc $(SHARED_DIR)/inkling.inc $(SHARED_DIR)/granite.inc $(SHARED_DIR)/nemoe.inc $(SHARED_DIR)/state.inc $(SHARED_DIR)/family_rules.inc $(SHARED_DIR)/ht_runs.inc $(SHARED_DIR)/mtp.inc $(SHARED_DIR)/parts_mtp.inc $(SHARED_DIR)/mtp_rules.inc $(SHARED_DIR)/gemma_mtp.inc $(SHARED_DIR)/gemma_mtp_rules.inc

# Q4_0 / Q4_K x86 kernels against a NumPy reference (python3 + numpy);
# AVX1=1 checks Q4_0 only
$(BUILD)/test_q4.o: $(P1_DIR)/test_q4.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(BUILD) q4-build-guard
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_Q4): $(TEST_Q4_OBJS) | q4-build-guard
	$(LD) $(LDFLAGS) $(TEST_Q4_OBJS) -o $@

.PHONY: q4-build-guard
q4-build-guard:
	@test "$(SSE2)" != 1 || { echo "test-q4 has no SSE2 build" >&2; exit 2; }
	@test "$(FAST_Q8)" = 1 || { echo "test-q4 requires FAST_Q8=1" >&2; exit 2; }

# The AVX2 batched / VNNI kernel tests: no AVX1 or SSE2 build
.PHONY: q4-avx-guard
q4-avx-guard:
	@test "$(AVX1)" != 1 -a "$(SSE2)" != 1 || { echo "this test has no AVX1/SSE2 build (its kernels need AVX2+FMA+F16C)" >&2; exit 2; }

.PHONY: test-q4
test-q4: q4-build-guard $(TEST_Q4)
	$(PYTHON) scripts/test_q4.py --bin $(TEST_Q4) $(if $(filter 1,$(AVX1)),--avx1)

# Guess-ahead: the guesser (shared/guess.asm, aarch64/guess.s) against its reference (tests/guess/ref.py)
$(BUILD)/guess.o $(Q35_BUILD)/guess.o $(BUILD)/test_guess.o: $(SHARED_DIR)/guess.inc $(SHARED_DIR)/guess_rules.inc
$(BUILD)/test_guess.o: $(P1_DIR)/test_guess.asm | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@
$(BUILD)/test_guess: $(BUILD)/test_guess.o $(BUILD)/guess.o $(BUILD)/syscalls.o
	$(LD) $(LDFLAGS) $^ -o $@

# The GPU engine's: with gs_fix, which goes by constants instead of the clock
$(BUILD)/test_guess_fixed: $(P1_DIR)/test_guess.asm $(SHARED_DIR)/guess.asm $(SHARED_DIR)/guess.inc $(SHARED_DIR)/guess_rules.inc $(BUILD)/syscalls.o
	$(NASM) $(AFLAGS) -DGS_FIXED $< -o $@.t.o
	$(NASM) $(AFLAGS) -DGS_FIXED $(SHARED_DIR)/guess.asm -o $@.g.o
	$(LD) $(LDFLAGS) $@.t.o $@.g.o $(BUILD)/syscalls.o -o $@

# Structured output: the grammar code (shared/jgram.asm) against the reference
# model (scripts/jgram_ref.py) through a test binary; test-jgram runs the ARM
# code (aarch64/jgram.s, under A64_RUN) beside it and compares the bytes.
TEST_JGRAM := $(BUILD)/test_jgram
$(BUILD)/test_jgram.o: $(P1_DIR)/test_jgram.asm | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_JGRAM): $(BUILD)/test_jgram.o $(BUILD)/jgram.o
	$(LD) $(LDFLAGS) $^ -o $@

# The compiler's limit on its own steps: a build with few of them, and without
# the limit on references that ends the one loop known, refuses and goes on.
JGRAM_STEPS := $(BUILD)/test_jgram_steps
$(BUILD)/jgram_steps.o: $(SHARED_DIR)/jgram.asm | $(BUILD)
	$(NASM) $(AFLAGS) -DMAX_STEPS=1000 -DMAX_REFS=0x7FFFFFFF $< -o $@
$(JGRAM_STEPS): $(BUILD)/test_jgram.o $(BUILD)/jgram_steps.o
	$(LD) $(LDFLAGS) $^ -o $@

# The same tests with a page behind each part of the arena, each node and each table that nobody may touch (JG_GUARD): who reads or
# writes past one ends there.
JGRAM_GUARD := $(BUILD)/test_jgram_guard
$(BUILD)/jgram_guard.o: $(SHARED_DIR)/jgram.asm | $(BUILD)
	$(NASM) $(AFLAGS) -DJG_GUARD $< -o $@
$(JGRAM_GUARD): $(BUILD)/test_jgram.o $(BUILD)/jgram_guard.o
	$(LD) $(LDFLAGS) $^ -o $@
.PHONY: test-jgram-guard-x86
test-jgram-guard-x86: $(JGRAM_GUARD)
	$(call JGRAM_GUARDED,$<,)

.PHONY: test-jgram-x86 test-jgram
test-jgram-x86: $(TEST_JGRAM) $(JGRAM_STEPS)
	$(PYTHON) scripts/test_jgram.py --bin $(TEST_JGRAM)
	$(PYTHON) scripts/test_jgram.py --few-steps --bin $(JGRAM_STEPS)
	$(PYTHON) scripts/test_jgram_growth.py --bin $(TEST_JGRAM)

test-jgram: $(TEST_JGRAM) $(BUILD)/a64/jgram_test
	$(PYTHON) scripts/test_jgram.py --bin $(TEST_JGRAM) --run "" --bin $(A64_JGRAM_TEST) --run "$(A64_RUN)"

# The schema compiler fuzzed against the reference, with time and memory
# limits (scripts/fuzz_jgram.py): adversarial and random schemas, walks of the
# accepted ones; FUZZ_VOCAB (an .asmbin or .gguf) also times the costliest
# masks on that vocabulary. fuzz-jgram-a64 is beside test-jgram-a64.
FUZZ_ARGS ?=
.PHONY: fuzz-jgram-x86
fuzz-jgram-x86: $(TEST_JGRAM)
	$(PYTHON) scripts/fuzz_jgram.py --bin $(TEST_JGRAM) $(if $(FUZZ_VOCAB),--vocab-from $(FUZZ_VOCAB)) $(FUZZ_ARGS)

# Batched Q8_0 kernels byte for byte: AVX2, AVX-512 VNNI (where the CPU has
# it) and the 1-token kernel (python3 + numpy). Q8B_FLAGS=--need-vnni fails
# on a CPU without VNNI; make bench-q8b times the two batched kernels.
Q8B_FLAGS ?=
$(BUILD)/test_q8b.o: $(P1_DIR)/test_q8b.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD) q4-avx-guard
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_Q8B): $(TEST_Q8B_OBJS) | q4-avx-guard
	$(LD) $(LDFLAGS) $(TEST_Q8B_OBJS) -o $@

.PHONY: test-q8b bench-q8b test-q4kv bench-q4kv
test-q8b: $(TEST_Q8B)
	$(PYTHON) scripts/test_q8b.py --bin $(TEST_Q8B) $(Q8B_FLAGS)

bench-q8b: $(TEST_Q8B)
	$(PYTHON) scripts/test_q8b.py --bin $(TEST_Q8B) --bench

# Q4_K batched prefill (q4kv_batch_range, AVX-512 VNNI) and the AVX-512 VNNI
# 1-token kernel (q4k1v_body) against the AVX2 paths, Q4_0 the AVX2 path
# against the 1-token kernel, byte for byte; make bench-q4kv times them.
test-q4kv: $(TEST_Q8B)
	$(PYTHON) scripts/test_q4kv.py --bin $(TEST_Q8B) $(Q8B_FLAGS)

bench-q4kv: $(TEST_Q8B)
	$(PYTHON) scripts/test_q4kv.py --bin $(TEST_Q8B) --bench

# Fast Q4_K prompt chunks (q4kf, --fast / --fast-prompt) against a reference
# of their arithmetic, and the exact kernel for the tokens after q4kf_nf;
# make bench-q4kf times q4kf against the exact batched kernel.
$(BUILD)/test_q4kf.o: $(P1_DIR)/test_q4kf.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD) q4-avx-guard
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_Q4KF): $(TEST_Q4KF_OBJS) | q4-avx-guard
	$(LD) $(LDFLAGS) $(TEST_Q4KF_OBJS) -o $@

.PHONY: test-q4kf bench-q4kf
test-q4kf: $(TEST_Q4KF)
	$(PYTHON) scripts/test_q4kf.py --bin $(TEST_Q4KF) $(Q8B_FLAGS)

bench-q4kf: $(TEST_Q4KF)
	$(PYTHON) scripts/test_q4kf.py --bin $(TEST_Q4KF) --bench

# Fast-mode kernels (--fast, shared/matmul_fast.inc) byte for byte: the batched
# kernel (AMX where the CPU has AMX-INT8, and VNNI) and the 1-token kernel
# against the reference row kernel, and against the ARM fast build's kernel
# (kt_a64-v19, the A5 family, under $(A64_RUN)) on the same inputs.
# Q8F_FLAGS=--need-amx fails on a CPU without AMX; make bench-q8f times them.
Q8F_FLAGS ?=
$(BUILD)/test_q8f.o: $(P1_DIR)/test_q8f.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD) q4-avx-guard
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_Q8F): $(TEST_Q8F_OBJS) | q4-avx-guard
	$(LD) $(LDFLAGS) $(TEST_Q8F_OBJS) -o $@


check: $(TARGET)
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) || true
	wc -l $(SHARED_DIR)/*.asm $(SHARED_DIR)/*.inc $(P1_DIR)/*.asm

# Qwen3.5 build of the Linux engine: the same sources with -DQWEN35=1 (reads
# .asmbin v3 only), objects in build/q35. FAST_Q8=1 only.
#   make inference-qwen35   or   make inference MODEL_ARCH=qwen35
$(Q35_BUILD):
	mkdir -p $(Q35_BUILD)

$(Q35_BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc | $(Q35_BUILD)
	$(NASM) $(Q35_AFLAGS) $< -o $@

$(Q35_BUILD)/transformer.o: $(SHARED_DIR)/moe.inc $(SHARED_DIR)/qwen4.inc $(SHARED_DIR)/q4_mtp.inc $(SHARED_DIR)/state.inc $(SHARED_DIR)/family_rules.inc

$(BUILD)/gguf.o $(Q35_BUILD)/gguf.o: $(SHARED_DIR)/row_rs.inc $(SHARED_DIR)/row_sizes.inc

$(BUILD)/gguf.o $(Q35_BUILD)/gguf.o: $(SHARED_DIR)/model_gate.asm $(SHARED_DIR)/model_gate.inc $(SHARED_DIR)/model_rules.inc $(SHARED_DIR)/finite_rules.inc $(SHARED_DIR)/ds_rules.inc $(SHARED_DIR)/gguf_ds.inc $(SHARED_DIR)/iq3s_grid.inc $(SHARED_DIR)/iq_grids.inc $(SHARED_DIR)/gguf_iq.inc $(SHARED_DIR)/gguf_rows.inc $(SHARED_DIR)/gguf_what.asm $(SHARED_DIR)/gguf_what.inc $(SHARED_DIR)/ht_runs.inc

$(BUILD)/matmul.o $(Q35_BUILD)/matmul.o $(OS_BUILD)/matmul.o $(BUILD)/gguf.o $(Q35_BUILD)/gguf.o: $(SHARED_DIR)/compact_rows.inc $(SHARED_DIR)/cr_names.inc
$(BUILD)/threads.o $(Q35_BUILD)/threads.o $(OS_BUILD)/threads.o $(BUILD)/transformer.o $(Q35_BUILD)/transformer.o $(OS_BUILD)/transformer.o: $(SHARED_DIR)/compact_rows.inc $(SHARED_DIR)/cr_names.inc
$(Q35_BUILD)/matmul.o: $(SHARED_DIR)/matmul_cr.inc
$(Q35_BUILD)/gguf.o: $(SHARED_DIR)/gguf_cr.inc

$(Q35_BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/pick.inc $(SHARED_DIR)/prove.inc $(SHARED_DIR)/prove_rules.inc $(SHARED_DIR)/request_rules.inc $(SHARED_DIR)/kept_rules.inc $(SHARED_DIR)/keep.inc $(SHARED_DIR)/keep_many.inc $(SHARED_DIR)/keep_state.inc $(SHARED_DIR)/keep_same.inc $(SHARED_DIR)/keep_rules.inc $(SHARED_DIR)/file_rules.inc $(SHARED_DIR)/family_rules.inc $(SHARED_DIR)/pickrec.inc $(SHARED_DIR)/wproto.inc $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc | $(Q35_BUILD)
	$(NASM) $(Q35_AFLAGS) $< -o $@

$(Q35_TARGET): $(Q35_OBJS)
	$(LD) $(LDFLAGS) $(Q35_OBJS) -o $@

inference-qwen35: $(Q35_TARGET)

# --- Phase 2 Targets ---
$(OS_BUILD):
	mkdir -p $(OS_BUILD)

$(OS_BUILD)/%.o: $(P2_DIR)/%.asm $(P2_DIR)/os_constants.inc $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/fbcon.o: $(P2_DIR)/font8x8.inc

$(OS_BUILD)/boot.o $(OS_BUILD)/kernel.o: $(P2_DIR)/uefi_handoff.inc
$(OS_BUILD)/kernel.o: $(P2_DIR)/pcicmd.inc

# both are assembled with MAX_CHAT_SESSIONS: tlogcmd.o picks the current session's ring with it
$(OS_BUILD)/kernel.o $(OS_BUILD)/tlogcmd.o: $(CHAT_SESSIONS_STAMP)

$(OS_BUILD)/math.o: $(SHARED_DIR)/math.asm $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/matmul.o: $(SHARED_DIR)/$(MATMUL_SRC).asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tokenizer.o: $(SHARED_DIR)/tokenizer.asm $(SHARED_DIR)/constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/ctxshift.o: $(SHARED_DIR)/ctxshift.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tlog.o: $(SHARED_DIR)/tlog/tlog.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tlogcmd.o: $(P2_DIR)/tlog/tlogcmd.asm $(P2_DIR)/os_constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tlognet.o: $(P2_DIR)/tlog/tlognet.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/netcmd.o: $(P2_DIR)/net/netcmd.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tokxfer.o: $(SHARED_DIR)/net/tokxfer.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(foreach m,$(NET_CORE),$(OS_BUILD)/$(m).o): $(OS_BUILD)/%.o: $(SHARED_DIR)/net/%.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/pci.o: $(SHARED_DIR)/pci/pci.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(foreach m,$(NET_DRIVERS) xhci_drivers_net,$(OS_BUILD)/$(m).o): $(OS_BUILD)/%.o: $(SHARED_DIR)/net/drivers/%.asm $(SHARED_DIR)/usb/xhci.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) -I$(SHARED_DIR)/usb/ $< -o $@

$(foreach m,usb2ps2 xhci xhci_drivers_hid,$(OS_BUILD)/$(m).o): $(OS_BUILD)/%.o: $(SHARED_DIR)/usb/%.asm $(SHARED_DIR)/usb/xhci.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) -I$(SHARED_DIR)/usb/ $< -o $@

$(OS_BUILD)/tp_run_selftest.o: $(P2_DIR)/tp_run_selftest.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/transformer.o: $(SHARED_DIR)/transformer.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_ELF64): $(OS_OBJS) $(P2_DIR)/linker.ld
	$(OS_LD) $(OS_LDFLAGS) $(OS_OBJS) -o $@

$(OS_ELF): $(OS_ELF64)
	$(OBJCOPY) -O elf32-i386 $< $@

os: $(OS_ELF)

os-qwen35:
	$(MAKE) os MODEL_ARCH=qwen35

os-check: $(OS_ELF)
	ls -la $(OS_ELF)
	file $(OS_ELF)
	readelf -S $(OS_ELF)
	readelf -l $(OS_ELF)
	readelf -d $(OS_ELF) || true
	wc -l $(P2_DIR)/*.asm $(P2_DIR)/*.inc $(P2_DIR)/linker.ld

os-iso: $(OS_ELF)
	bash scripts/mkiso.sh "$(OS_ELF)" "$(MODEL)" "$(OS_ISO)" '$(CMDLINE)'

# Scan built binaries for instructions outside the selected baseline.
#   AVX1=1: Phase 1 + Phase 2 binaries against the AVX1 (Sandy Bridge) profile
#   SSE2=1: the Phase 2 kernel against the x86-64 SSE2 profile
# need-isa comes first, so a run without AVX1=1 / SSE2=1 stops before it rebuilds anything
ifeq ($(SSE2),1)
isa-check: need-isa $(OS_ELF)
	python3 scripts/check_isa.py --profile sse2 $(OS_ELF)
else
isa-check: need-isa $(TARGET) $(OS_ELF)
	python3 scripts/check_isa.py --profile avx1 $(TARGET) $(OS_ELF)
endif

.PHONY: need-isa
need-isa:
	@test "$(AVX1)" = 1 -o "$(SSE2)" = 1 || { echo "isa-check needs AVX1=1 or SSE2=1 (it scans the AVX1 / SSE2 binaries)" >&2; exit 2; }

# One ISO with a GRUB menu: MODEL on the default kernel (Qwen3) and MODEL2 on the qwen35 kernel
# (Qwen3.5-2B); needs a 4G+ VM
MODEL2  ?= models/qwen35-2b-q8_0-v3.asmbin
os-iso-dual:
	$(MAKE) os
	$(MAKE) os-qwen35
	KERNEL2=$(BUILD)/asm-llm-os-qwen35$(IDLE_SUFFIX).elf MODEL2="$(MODEL2)" \
	  bash scripts/mkiso.sh $(BUILD)/asm-llm-os$(IDLE_SUFFIX).elf "$(MODEL)" $(BUILD)/asm-llm-os-dual$(IDLE_SUFFIX).iso '$(CMDLINE)'

os-run: $(OS_ELF)
	qemu-system-x86_64 $(QEMU_ACCEL) -m $(RAM) -smp $(SMP) \
		-kernel $(OS_ELF) -initrd "$(MODEL)" \
		-append '$(CMDLINE)' -nographic

# Bare-metal console regression tests (no generation).
# KVM by default; CONSOLE_ACCEL=tcg works without /dev/kvm.
CONSOLE_ACCEL ?= kvm
CONSOLE_LOG_DIR ?= $(BUILD)/console-logs

.PHONY: keyboard-check completion-check console-check

keyboard-check: $(OS_ELF)
	@test "$(MODEL_ARCH)" = qwen3
	mkdir -p "$(CONSOLE_LOG_DIR)"
	python3 scripts/verify_keyboard.py --accel $(CONSOLE_ACCEL) \
	    --kernel "$(OS_ELF)" --model "$(MODEL)" \
	    --log "$(CONSOLE_LOG_DIR)/keyboard.raw"

completion-check: $(OS_ELF)
	@test "$(MODEL_ARCH)" = qwen3
	mkdir -p "$(CONSOLE_LOG_DIR)"
	python3 scripts/verify_completion.py --accel $(CONSOLE_ACCEL) \
	    --kernel "$(OS_ELF)" --model "$(MODEL)" \
	    --sessions $(CHAT_SESSIONS) \
	    $(if $(filter 1,$(NET)),--net) \
	    $(if $(filter 1,$(TLOG)),--tlog) \
	    --input serial --vga-colors \
	    --log "$(CONSOLE_LOG_DIR)/completion-serial.raw"
	python3 scripts/verify_completion.py --accel $(CONSOLE_ACCEL) \
	    --kernel "$(OS_ELF)" --model "$(MODEL)" \
	    --sessions $(CHAT_SESSIONS) \
	    $(if $(filter 1,$(NET)),--net) \
	    $(if $(filter 1,$(TLOG)),--tlog) \
	    --input ps2 --vga-colors \
	    --log "$(CONSOLE_LOG_DIR)/completion-ps2.raw"

console-check:
	$(MAKE) keyboard-check
	$(MAKE) completion-check

# --- Phase 3 Targets ---
$(TRAIN_BUILD):
	mkdir -p $(TRAIN_BUILD)

$(TRAIN_BUILD)/%.o: $(P3_DIR)/%.asm $(P3_DIR)/train_constants.inc $(SHARED_DIR)/constants.inc | $(TRAIN_BUILD)
	$(NASM) $(TRAIN_AFLAGS) $< -o $@

$(TRAIN_TARGET): $(TRAIN_OBJS)
	$(LD) $(LDFLAGS) $(TRAIN_OBJS) -o $@

train: $(TRAIN_TARGET)

# Phase 3 has its own AVX2 + FMA kernels; an AVX1 math.o would make a mixed, untested trainer
$(TRAIN_TARGET): | avx1-guard
.PHONY: avx1-guard
avx1-guard:
	@test "$(AVX1)" != 1 || { echo "Phase 3 (train) has no AVX1 build; build it without AVX1=1" >&2; exit 2; }

train-check: $(TRAIN_TARGET)
	ls -la $(TRAIN_TARGET)
	file $(TRAIN_TARGET)
	readelf -d $(TRAIN_TARGET) || true
	readelf -S $(TRAIN_TARGET)
	wc -l $(P3_DIR)/*.asm $(P3_DIR)/*.inc

check-all: check os-check train-check

# Upstream's Qwen3-8B shape/stride/untied-head contract; no large weights needed.
qwen3-8b-check:
	python3 scripts/test_qwen3_8b_geometry.py

# Offline exporters on fabricated checkpoints (no real weights) with Phase 1
# loader checks: single file vs shards, tied and untied lm_head, Q8_0 GGUF.
export-check: qwen3-8b-check $(TARGET)
	python3 scripts/test_export.py --work $(BUILD)/export-test --engine $(TARGET)
	python3 scripts/test_verify_export_qwen35.py --work $(BUILD)/verify-qwen35-test
	python3 scripts/test_export_gguf_qwen3.py --engine $(TARGET) --expect-q1-rejection \
		$(if $(filter 0,$(FAST_Q8)),--expect-q4-rejection)

else
# --- aarch64 host: the documented top-level targets build the A64 port ---
# build/asm-llm and build/test_math are copies of the A64 binaries selected by
# A64_EXACT / Q8_VARIANT (defined in the AArch64 section).

all: inference test-math
	@echo "all: built project 01 for aarch64; 02-baremetal-os and 03-minigpt-train are x86-64 only (skipped)"

inference: $(TARGET)

test-math: $(TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(TARGET): $(BUILD)/a64/asm-llm | $(BUILD)
	cp $< $@

$(TEST): $(BUILD)/a64/test_math | $(BUILD)
	cp $< $@

check: $(TARGET)
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) || true
	wc -l aarch64/*.s aarch64/*.inc

check-all: check
	@echo "check-all: os-check and train-check are x86-64 only (skipped)"

os os-check os-iso os-run train train-check:
	@echo "make $@: x86-64 only (host is $(HOST_ARCH))"; exit 1

endif

# =============================================================================
# AArch64 port of project 01 (aarch64/, design and test notes in aarch64/DESIGN.md)
# =============================================================================
# Cross build on x86_64 (binutils A64_PREFIX, runner A64_RUN) or native build on
# aarch64 (no prefix needed, no runner). Explicit *-a64 targets work on both.
#
#   1. Toolchain and host          5. End-to-end tests (x86 recordings)
#   2. Engine build modes          6. Thread pool: tiny-spin builds, stress, soak
#   3. Engine binaries, variants   7. Fast-mode tests
#   4. Kernel golden tests         8. Worker mode, benchmark, front end, images

# --- 1. Toolchain and host ---------------------------------------------------
ifeq ($(HOST_ARCH),aarch64)
A64_PREFIX  ?=
A64_RUN     ?=
else
A64_PREFIX  ?= aarch64-linux-gnu-
A64_RUN     ?= qemu-aarch64 -cpu max
endif
X86_RUN     ?=
A64_AS      := $(A64_PREFIX)as $(MODULE_SYMS)
A64_LD      := $(A64_PREFIX)ld
A64_OBJCOPY := $(A64_PREFIX)objcopy
A64_NM      := $(A64_PREFIX)nm
A64_MARCH   ?= -march=armv8.2-a+dotprod+lse
# A64_PORTABLE=1: ARMv8.0-A build (no dotprod, no LSE) for Cortex-A72/A53
# boards such as the Radxa ROCK 4D. The exact kernel still produces the same
# bytes as x86: Q8DOT is an exact SDOT replacement, and the thread pool uses
# LL/SC instead of LSE atomics. The fast build takes Q8_VARIANT 1, 2 or 15
# (matmul.s refuses to assemble the four-row and the run-time-selected kernels)
# and runs Q4_0 / Q4_K, as the exact build does (with the default exact build's bytes).
# One BUILD directory holds the objects of one setting: every A64 object
# depends on a stamp that changes with A64_PORTABLE and TFB_PF.
A64_PORTABLE ?= 0
ifeq ($(A64_PORTABLE),1)
A64_MARCH    := -march=armv8-a
A64_PORTABLE_DEFSYM := --defsym A64_PORTABLE=1
else ifeq ($(A64_PORTABLE),0)
A64_PORTABLE_DEFSYM :=
else
$(error A64_PORTABLE must be 0 or 1)
endif
A64_CLANG   ?= clang
PYTHON      ?= python3
GO          ?= $(shell command -v go 2>/dev/null || echo /usr/local/go/bin/go)
# go test, which says which tests it left out, too
GO_TEST     = $(PYTHON) $(abspath scripts/ci/skips.py) $(GO) test
DOCKER      ?= docker
A64_DIR     := aarch64
A64_BUILD   := $(BUILD)/a64
A64_ASFLAGS := $(A64_MARCH) $(A64_PORTABLE_DEFSYM) $(if $(TFB_PF),--defsym TFB_PF_MAX=$(TFB_PF)) -I$(A64_DIR) -I$(SHARED_DIR)
A64_LDFLAGS := -static -z noexecstack
A64_P1_LDFLAGS := -static $(LDFLAGS)

.PHONY: FORCE
FORCE:

$(A64_BUILD):
	mkdir -p $(A64_BUILD)

A64_PSTAMP  := $(A64_BUILD)/portable.stamp
$(A64_PSTAMP): FORCE | $(A64_BUILD)
	@echo '$(A64_PORTABLE) $(TFB_PF)' | cmp -s - $@ || echo '$(A64_PORTABLE) $(TFB_PF)' > $@

# Mode-independent objects: aarch64/*.s, and the test drivers in aarch64/tests/
$(A64_BUILD)/%.o: $(A64_DIR)/%.s $(A64_DIR)/constants.inc $(A64_DIR)/crnum.inc $(SHARED_DIR)/compact_rows.inc $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_BUILD)/sha256.o: $(A64_DIR)/baremetal/platform/sha256.s $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_BUILD)/gguf.o: $(A64_DIR)/row_rs.inc $(SHARED_DIR)/row_sizes.inc $(SHARED_DIR)/model_rules.inc $(SHARED_DIR)/finite_rules.inc $(SHARED_DIR)/ds_rules.inc $(A64_DIR)/gguf_ds.inc $(SHARED_DIR)/iq3s_grid.inc $(SHARED_DIR)/iq_grids.inc $(A64_DIR)/gguf_iq.inc $(A64_DIR)/gguf_what.s $(SHARED_DIR)/gguf_what.inc
$(A64_BUILD)/main.o: $(A64_DIR)/pick.inc $(A64_DIR)/keep.inc $(A64_DIR)/keep_place.inc $(A64_DIR)/keep_many.inc $(A64_DIR)/keep_state.inc $(SHARED_DIR)/keep_rules.inc $(SHARED_DIR)/file_rules.inc $(SHARED_DIR)/family_rules.inc $(A64_DIR)/logprobs.inc
$(A64_BUILD)/pretok.o: $(SHARED_DIR)/unicode.inc
$(A64_BUILD)/loader.o: $(A64_DIR)/load_ahead.inc $(A64_DIR)/spread.inc
$(A64_BUILD)/transformer.o: $(A64_DIR)/row_rs.inc $(A64_DIR)/mtp.inc $(A64_DIR)/q4_mtp.inc $(SHARED_DIR)/row_sizes.inc $(A64_DIR)/gablock.inc $(A64_DIR)/ple.inc $(A64_DIR)/ple_rows.inc $(SHARED_DIR)/ple_nums.inc $(A64_DIR)/parts.inc $(A64_DIR)/parts_mtp.inc $(SHARED_DIR)/mtp_rules.inc $(A64_DIR)/gemma_mtp.inc $(SHARED_DIR)/gemma_mtp_rules.inc $(A64_DIR)/deepseek.inc $(SHARED_DIR)/ds_rules.inc $(A64_DIR)/moe.inc $(A64_DIR)/q40.inc $(A64_DIR)/q4g.inc $(A64_DIR)/gemma.inc $(A64_DIR)/gptoss.inc $(A64_DIR)/inkling.inc $(A64_DIR)/qwen4.inc $(A64_DIR)/state.inc $(SHARED_DIR)/family_rules.inc
$(A64_BUILD)/%.o: $(A64_DIR)/tests/%.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

# --- 2. Engine build modes ---------------------------------------------------
# Q8 kernel (only matmul.o depends on it; assembled per mode into its own dir):
#   (default)     both, chosen at run time: --exact (the default), --fast,
#                 --fast-prompt, as on x86 (mmdual.s)       -> build/a64/dual/
#   A64_EXACT=1   the exact kernel only (smaller)            -> build/a64/exact/
#   A64_EXACT=0   the fast kernel only, Q8_VARIANT=rt|n      -> build/a64/fast/
#                 rt (default): run-time kernel selection (matmul.s Q8_RTSEL,
#                 q8sel.inc); n: one fixed variant
#   every variant in Q8_VARIANTS                              -> build/a64/var/
#   the run-time selection build, whatever Q8_VARIANT is      -> build/a64/rt/
# The golden tests (test-kernels-a64, test-e2e-a64) always use the exact kernel.
A64_EXACT   ?=
Q8_VARIANT  ?= rt
ifeq ($(A64_PORTABLE),1)
ifeq ($(Q8_VARIANT),rt)
$(warning A64_PORTABLE=1: run-time kernel selection needs SDOT; using Q8_VARIANT=15)
Q8_VARIANT := 15
endif
ifneq ($(filter 1 2 15,$(Q8_VARIANT)),$(Q8_VARIANT))
$(error A64_PORTABLE=1 supports Q8_VARIANT 1, 2 and 15 only: variants 16/19 (Q8_R=4) use v30/v31 as accumulators, which the portable SDOT emulation needs as scratch)
endif
endif
Q8_VARIANTS := 1 2 15 16 19
A64_MODE    := $(if $(filter 1,$(A64_EXACT)),exact,$(if $(filter 0,$(A64_EXACT)),fast,dual))
A64_XDIR    := $(A64_BUILD)/exact
A64_FDIR    := $(A64_BUILD)/fast
A64_VDIR    := $(A64_BUILD)/var
A64_RDIR    := $(A64_BUILD)/rt
A64_DDIR    := $(A64_BUILD)/dual
A64_MM_DEPS := $(A64_DIR)/matmul.s $(A64_DIR)/q8il.inc $(A64_DIR)/q8sel.inc $(A64_DIR)/q4.inc \
               $(A64_DIR)/q4il.inc $(A64_DIR)/q4ck.inc $(A64_DIR)/q4cm.inc $(A64_DIR)/q4cp.inc $(A64_DIR)/q4kb.inc $(A64_DIR)/q6k.inc $(A64_DIR)/cr.inc $(A64_DIR)/crnum.inc $(SHARED_DIR)/compact_rows.inc $(A64_DIR)/mx.inc $(A64_DIR)/nv.inc $(A64_DIR)/constants.inc
Q8_FAST_DEFSYM := $(if $(filter rt,$(Q8_VARIANT)),--defsym Q8_RTSEL=1,--defsym Q8_VARIANT=$(Q8_VARIANT))
# objcopy makes matmul's file-local shared state visible to the test drivers only
KT_GLOBALS  := --globalize-symbol=q8_xq --globalize-symbol=q8_xs --globalize-symbol=g_fp16_scales \
               --globalize-symbol=q8_xsum

$(A64_XDIR) $(A64_FDIR) $(A64_VDIR) $(A64_RDIR) $(A64_DDIR):
	mkdir -p $@

# Both modes in one object: matmul.s assembled with A64_DUAL (the data the engine
# reads directly left to mmdual.s), every defined global renamed mf_*, linked
# with the stubs of mmdual.s.
$(A64_DDIR)/mf.o: $(A64_MM_DEPS) $(A64_FDIR)/.variant_$(Q8_VARIANT) $(A64_PSTAMP) | $(A64_DDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=0 $(Q8_FAST_DEFSYM) --defsym A64_DUAL=1 $< -o $@.tmp
	$(A64_NM) -g --defined-only $@.tmp | awk '{print $$3" mf_"$$3}' > $@.syms
	$(A64_OBJCOPY) --redefine-syms=$@.syms $@.tmp $@
	rm -f $@.tmp $@.syms

$(A64_DDIR)/mmdual.o: $(A64_DIR)/mmdual.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_DDIR)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_DDIR)/matmul.o: $(A64_DDIR)/mf.o $(A64_DDIR)/mmdual.o
	$(A64_LD) -r $(filter %.o,$^) -o $@

$(A64_XDIR)/matmul.o: $(A64_MM_DEPS) $(A64_PSTAMP) | $(A64_XDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=1 $< -o $@

$(A64_FDIR)/.variant_$(Q8_VARIANT): | $(A64_FDIR)
	rm -f $(A64_FDIR)/.variant_* && touch $@

$(A64_FDIR)/matmul.o: $(A64_MM_DEPS) $(A64_FDIR)/.variant_$(Q8_VARIANT) $(A64_PSTAMP) | $(A64_FDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=0 $(Q8_FAST_DEFSYM) $< -o $@

$(A64_RDIR)/matmul.o: $(A64_MM_DEPS) $(A64_PSTAMP) | $(A64_RDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=0 --defsym Q8_RTSEL=1 $< -o $@

$(A64_RDIR)/matmul_t.o: $(A64_RDIR)/matmul.o
	$(A64_OBJCOPY) $(KT_GLOBALS) $< $@

$(A64_VDIR)/matmul-v%.o: $(A64_MM_DEPS) $(A64_PSTAMP) | $(A64_VDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=0 --defsym Q8_VARIANT=$* $< -o $@

$(A64_XDIR)/matmul_t.o: $(A64_XDIR)/matmul.o
	$(A64_OBJCOPY) $(KT_GLOBALS) $< $@

$(A64_VDIR)/matmul_t-v%.o: $(A64_VDIR)/matmul-v%.o
	$(A64_OBJCOPY) $(KT_GLOBALS) $< $@

.PRECIOUS: $(A64_VDIR)/matmul-v%.o $(A64_VDIR)/matmul_t-v%.o

# Thread-pool knobs (assemble time, defaults in threads.s; DESIGN.md "Tuning knobs"):
#   A64_SPIN_LIMIT=N         poll-count cap, workers and join (default 1000000)
#   A64_SPIN_US=N            fixed worker spin budget, microseconds (default: chosen
#                            at tp_init, 500 if threads <= usable CPUs, else 50)
#   A64_JOIN_SPIN_US=N       fixed main-thread join spin budget (default: as above)
#   A64_STATIC_PARTITION=1   x86 static per-tid partition instead of dynamic claiming
#   A64_MM_CHUNK_MIN=N       min rows per matmul chunk (default 16)
#   A64_CHUNKS_PER_THREAD=N  target matmul chunks per thread (default 4)
#   A64_ATTN_CHUNK=N         heads per attention chunk (default 1)
#   A64_POOL=0               the shared claim word instead of per-thread ranges
#   A64_NCH=N                a thread takes half of what is left of its range, an N-th of it at least (default 16)
#   A64_STEAL_WIN=N          ranges a thread takes leftovers from, its own included (default 8, 16 above 32 threads)
#   A64_MM_UNIT_SHIFT=N      matmul ranges and chunks in units of 2^N rows (default 2)
#   A64_SPIN_ISB=1           isb in the workers' wait for a job (default 0)
#   A64_TP_PROF=1            timing build: per-job times to stderr at tp_shutdown
# A stamp file rebuilds threads.o when the set of values changes.
A64_TP_KNOBS    := A64_SPIN_LIMIT A64_SPIN_US A64_JOIN_SPIN_US A64_STATIC_PARTITION \
                   A64_MM_CHUNK_MIN A64_CHUNKS_PER_THREAD A64_ATTN_CHUNK \
                   A64_POOL A64_NCH A64_STEAL_WIN A64_TP_PROF A64_SPIN_ISB A64_MM_UNIT_SHIFT
A64_SPIN_DEFSYM := $(foreach k,$(A64_TP_KNOBS),$(if $(strip $($(k))),--defsym $(k)=$(strip $($(k)))))

$(A64_BUILD)/spin.stamp: FORCE | $(A64_BUILD)
	@echo '$(strip $(A64_SPIN_DEFSYM))' | cmp -s - $@ || echo '$(strip $(A64_SPIN_DEFSYM))' > $@

$(A64_BUILD)/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/split.inc $(A64_DIR)/constants.inc $(A64_BUILD)/spin.stamp $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $(strip $(A64_SPIN_DEFSYM)) $< -o $@

# --- 3. Engine binaries, variants --------------------------------------------
#   build/a64/asm-llm                  A64_EXACT-selected binary (relinked on mode change)
#   build/a64/exact/asm-llm, fast/     both modes side by side (fast uses Q8_VARIANT)
#   build/a64/var/{asm-llm,q8_bench,kt_a64}-vN   every Q8_VARIANTS entry (+ q8_bench-exact)
A64_TARGET       := $(A64_BUILD)/asm-llm
A64_EXACT_TARGET := $(A64_XDIR)/asm-llm
A64_DUAL_TARGET  := $(A64_DDIR)/asm-llm
# (the worker's tests: here, as rules above theirs name it too)
WORKER_BIN       ?= $(A64_TARGET)
A64_FAST_TARGET  := $(A64_FDIR)/asm-llm
A64_P1_OBJS      := $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_BUILD)/$(A64_MODE)/matmul.o \
                    $(A64_BUILD)/threads.o $(A64_BUILD)/tokenizer.o $(A64_BUILD)/pretok.o $(A64_BUILD)/transformer.o \
                    $(A64_BUILD)/loader.o $(A64_BUILD)/gguf.o $(A64_BUILD)/model_gate.o $(A64_BUILD)/arch.o $(A64_BUILD)/jgram.o $(A64_BUILD)/guess.o \
                    $(SPLIT_OBJS:%=$(A64_BUILD)/%.o) $(A64_BUILD)/main.o
A64_COMMON_OBJS  := $(filter-out %/matmul.o,$(A64_P1_OBJS))
# same link order as A64_P1_OBJS, so build/a64/asm-llm equals the per-mode binary
A64_P1_TMPL      := $(foreach o,$(A64_P1_OBJS),$(if $(filter %/matmul.o,$(o)),@MM@,$(o)))
A64_OBJS         := $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_XDIR)/matmul.o
A64_KT           := $(A64_BUILD)/kt_a64
A64_TESTMATH     := $(A64_BUILD)/test_math
A64_VAR_LLM      := $(foreach v,$(Q8_VARIANTS),$(A64_VDIR)/asm-llm-v$(v))
A64_VAR_BENCH    := $(foreach v,$(Q8_VARIANTS),$(A64_VDIR)/q8_bench-v$(v)) $(A64_VDIR)/q8_bench-exact
A64_VAR_KT       := $(foreach v,$(Q8_VARIANTS),$(A64_VDIR)/kt_a64-v$(v))

.PHONY: inference-a64 inference-a64-exact inference-a64-fast check-a64 a64-objs a64-variants \
        q8-bench-a64 check-a64-clang check-a64-clang-fast

inference-a64: $(A64_TARGET)
inference-a64-exact: $(A64_EXACT_TARGET)
inference-a64-fast: $(A64_FAST_TARGET)

$(A64_BUILD)/.mode_$(A64_MODE): | $(A64_BUILD)
	rm -f $(A64_BUILD)/.mode_* && touch $@

$(A64_TARGET): $(A64_P1_OBJS) $(A64_BUILD)/.mode_$(A64_MODE)
	$(A64_LD) $(A64_P1_LDFLAGS) $(A64_P1_OBJS) -o $@

$(A64_EXACT_TARGET): $(subst @MM@,$(A64_XDIR)/matmul.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_FAST_TARGET): $(subst @MM@,$(A64_FDIR)/matmul.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_DUAL_TARGET): $(subst @MM@,$(A64_DDIR)/matmul.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_VDIR)/asm-llm-v%: $(subst @MM@,$(A64_VDIR)/matmul-v%.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_RDIR)/asm-llm: $(subst @MM@,$(A64_RDIR)/matmul.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

# Kernel-test drivers of the run-time selection build: kt_a64 with every call
# forced to one kernel (tests/kt_sel.s, KT_KERNEL = index in RT_KERNELS, which
# is the kernel id order of q8sel.inc).
RT_KERNELS := r1legacy r1none r2pf512 il16sdot il8mmla il4sdot
RT_KID_r1legacy := 0
RT_KID_r1none   := 1
RT_KID_r2pf512  := 2
RT_KID_il16sdot := 3
RT_KID_il8mmla  := 4
RT_KID_il4sdot  := 5

$(A64_RDIR)/kt_sel-%.o: $(A64_DIR)/tests/kt_sel.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_RDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym KT_KERNEL=$(RT_KID_$*) $< -o $@

$(A64_RDIR)/kt_a64-%: $(A64_BUILD)/kt_a64.o $(A64_RDIR)/kt_sel-%.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_RDIR)/matmul_t.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

.PRECIOUS: $(A64_RDIR)/kt_sel-%.o

# The same for the Q4 kernels (ids of q8sel.inc); the Q8 kernel stays r2pf512.
Q4_KERNELS := q4r1 q4il
Q4_KID_q4r1 := 0
Q4_KID_q4il := 1

$(A64_RDIR)/kt_selq4-%.o: $(A64_DIR)/tests/kt_sel.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_RDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym KT_KERNEL=2 --defsym KT_Q4KERNEL=$(Q4_KID_$*) $< -o $@

$(A64_RDIR)/kt_a64-q4%: $(A64_BUILD)/kt_a64.o $(A64_RDIR)/kt_selq4-q4%.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_RDIR)/matmul_t.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

.PRECIOUS: $(A64_RDIR)/kt_selq4-%.o

$(A64_VDIR)/q8_bench-v%: $(A64_BUILD)/q8_bench.o $(A64_BUILD)/syscalls.o $(A64_VDIR)/matmul-v%.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_VDIR)/q8_bench-exact: $(A64_BUILD)/q8_bench.o $(A64_BUILD)/syscalls.o $(A64_XDIR)/matmul.o | $(A64_VDIR)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

# q8_bench on the run-time selection build: the Q4 kernels by name (q4r1, q4il)
$(A64_RDIR)/q8_bench: $(A64_BUILD)/q8_bench.o $(A64_BUILD)/syscalls.o $(A64_RDIR)/matmul.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_VDIR)/kt_a64-v%: $(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_VDIR)/matmul_t-v%.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_KT): $(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_XDIR)/matmul_t.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_TESTMATH): $(A64_BUILD)/test_math.o $(A64_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

a64-objs: $(A64_OBJS)
a64-variants: $(A64_VAR_LLM) $(A64_VAR_BENCH) $(A64_VAR_KT)
q8-bench-a64: $(A64_VAR_BENCH) $(A64_RDIR)/q8_bench

# Tunable kernel (Q8_VARIANT=0, knobs in matmul.s "Tunable build"); several
# names coexist, only matmul.o is per name:
#   make tune-a64 TUNE_NAME=r1-pf512 TUNE="Q8T_R=1 Q8T_LEGACYPF=0 Q8T_PFD=512"
#   -> build/a64/tune/<name>/{asm-llm,q8_bench} (+ kt_a64 via tune-kt-a64)
TUNE_NAME   ?= default
TUNE        ?=
A64_TDIR    := $(A64_BUILD)/tune/$(TUNE_NAME)
TUNE_DEFSYM := --defsym A64_EXACT=0 --defsym Q8_VARIANT=0 $(foreach d,$(TUNE),--defsym $(d))

.PHONY: tune-a64 tune-kt-a64

$(A64_TDIR)/tune.stamp: FORCE
	@mkdir -p $(A64_TDIR)
	@echo '$(strip $(TUNE_DEFSYM))' | cmp -s - $@ || echo '$(strip $(TUNE_DEFSYM))' > $@

$(A64_TDIR)/matmul.o: $(A64_MM_DEPS) $(A64_TDIR)/tune.stamp $(A64_PSTAMP)
	$(A64_AS) $(A64_ASFLAGS) $(TUNE_DEFSYM) $< -o $@

$(A64_TDIR)/matmul_t.o: $(A64_TDIR)/matmul.o
	$(A64_OBJCOPY) $(KT_GLOBALS) $< $@

$(A64_TDIR)/asm-llm: $(subst @MM@,$(A64_TDIR)/matmul.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_TDIR)/q8_bench: $(A64_BUILD)/q8_bench.o $(A64_BUILD)/syscalls.o $(A64_TDIR)/matmul.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_TDIR)/kt_a64: $(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_TDIR)/matmul_t.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

tune-a64: $(A64_TDIR)/asm-llm $(A64_TDIR)/q8_bench
	@echo "tune-a64: $(A64_TDIR) [$(strip $(TUNE))]"
tune-kt-a64: $(A64_TDIR)/kt_a64

check-a64: $(A64_TARGET)
	ls -la $(A64_TARGET)
	file $(A64_TARGET)
	readelf -d $(A64_TARGET) || true
	wc -l $(A64_DIR)/*.s $(A64_DIR)/*.inc

# Every A64 source, and matmul.s in every fast variant, must also assemble with
# clang's integrated assembler.
check-a64-clang: check-a64-clang-fast | $(A64_BUILD)
	mkdir -p $(A64_BUILD)/clang
	@set -e; for f in $(A64_DIR)/*.s $(A64_DIR)/tests/*.s; do \
		echo "clang -c $$f"; \
		$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) -c $$f \
			-o $(A64_BUILD)/clang/$$(basename $$f .s).o; \
	done
	@echo "clang -c $(A64_DIR)/threads.s (A64_SPIN_US=123 A64_JOIN_SPIN_US=77)"
	@$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) \
		-Wa,-defsym,A64_SPIN_US=123 -Wa,-defsym,A64_JOIN_SPIN_US=77 -c $(A64_DIR)/threads.s \
		-o $(A64_BUILD)/clang/threads-fixed.o
	@set -e; for f in threads transformer main; do \
		echo "clang -c $(A64_DIR)/$$f.s (A64_TRACE=1)"; \
		$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) \
			-Wa,-defsym,A64_TRACE=1 -c $(A64_DIR)/$$f.s -o $(A64_BUILD)/clang/$$f-trace.o; \
	done
	@echo "check-a64-clang: all A64 sources assemble with clang"

check-a64-clang-fast: | $(A64_BUILD)
	mkdir -p $(A64_BUILD)/clang
	@set -e; for v in $(Q8_VARIANTS); do \
		echo "clang -c $(A64_DIR)/matmul.s (A64_EXACT=0 Q8_VARIANT=$$v)"; \
		$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) \
			-Wa,-defsym,A64_EXACT=0 -Wa,-defsym,Q8_VARIANT=$$v -c $(A64_DIR)/matmul.s \
			-o $(A64_BUILD)/clang/matmul-v$$v.o; \
	done
	@echo "clang -c $(A64_DIR)/matmul.s (A64_EXACT=0 Q8_RTSEL=1)"
	@$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) \
		-Wa,-defsym,A64_EXACT=0 -Wa,-defsym,Q8_RTSEL=1 -c $(A64_DIR)/matmul.s -o $(A64_BUILD)/clang/matmul-rt.o
	@set -e; for c in $(TUNE_TESTS); do \
		echo "clang -c $(A64_DIR)/matmul.s (tunable $$c)"; \
		$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) \
			-Wa,-defsym,A64_EXACT=0 -Wa,-defsym,Q8_VARIANT=0 \
			$$(echo $${c#*/} | tr , '\n' | sed 's/^/-Wa,-defsym,/') -c $(A64_DIR)/matmul.s \
			-o $(A64_BUILD)/clang/matmul-tune.o; \
	done
	@echo "check-a64-clang-fast: all fast variants assemble with clang"

# --- 4. Kernel golden tests --------------------------------------------------
# Step 1 (x86 host: nasm, AVX2/FMA/F16C, or X86_RUN): run the x86 kernels and
# write portable golden vectors to $(GOLDEN). Step 2 (any host, python3 stdlib):
# compare the A64 kernels byte for byte. On x86 step 1 runs automatically;
# elsewhere $(GOLDEN) must already exist (make golden-pack on x86; on aarch64
# make test-a64-native GOLDEN=<tarball> runs every suite from it).
# KERNEL=name[,name] selects groups.
GOLDEN      ?= $(BUILD)/golden
KERNEL      ?=
KT_X86      := $(BUILD)/kt/x86

.PHONY: golden-x86 golden-kernels-pack test-kernels-a64 test-kernels-a64-list test-math-a64

$(KT_X86):
	mkdir -p $(KT_X86)

# -DQWEN35=1: math.asm then also holds the Qwen3.5 kernels (the Qwen3 ones
# assemble to the same code either way). Rebuilt when the driver changes, so
# objects from before the driver used those kernels are not reused.
$(KT_X86)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(A64_DIR)/tests/kt_x86.asm | $(KT_X86)
	$(NASM) -f elf64 -DFAST_Q8=1 -DQWEN35=1 -I$(SHARED_DIR)/ $< -o $@

$(KT_X86)/matmul_t.o: $(KT_X86)/matmul.o
	$(OBJCOPY) $(KT_GLOBALS) $< $@

$(KT_X86)/kt_x86.o: $(A64_DIR)/tests/kt_x86.asm $(SHARED_DIR)/constants.inc | $(KT_X86)
	$(NASM) -f elf64 -I$(SHARED_DIR)/ $< -o $@

$(KT_X86)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc | $(KT_X86)
	$(NASM) -f elf64 -DFAST_Q8=1 -DAVX1=0 -DAVX_VNNI=0 -I$(SHARED_DIR)/ $< -o $@

$(KT_X86)/kt_x86: $(KT_X86)/kt_x86.o $(KT_X86)/syscalls.o $(KT_X86)/math.o $(KT_X86)/matmul_t.o
	$(LD) -z noexecstack $^ -o $@

$(KT_X86)/test_math: $(KT_X86)/test_math.o $(KT_X86)/syscalls.o $(KT_X86)/math.o $(KT_X86)/matmul.o
	$(LD) -z noexecstack $^ -o $@

$(GOLDEN)/MANIFEST.json: $(KT_X86)/kt_x86 $(KT_X86)/test_math $(A64_DIR)/tests/gen_golden.py
	rm -rf $(GOLDEN)
	$(PYTHON) -W ignore $(A64_DIR)/tests/gen_golden.py --x86 $(KT_X86)/kt_x86 \
		--test-math $(KT_X86)/test_math --x86-run "$(X86_RUN)" --out $(GOLDEN)

golden-x86: $(GOLDEN)/MANIFEST.json

golden-kernels-pack: $(GOLDEN)/MANIFEST.json
	tar czf $(BUILD)/golden.tar.gz -C $(dir $(GOLDEN)) $(notdir $(GOLDEN))
	@ls -la $(BUILD)/golden.tar.gz

ifeq ($(HOST_ARCH),x86_64)
GOLDEN_DEP := $(GOLDEN)/MANIFEST.json
else
GOLDEN_DEP := golden-check
endif

# Other hosts never record: say what is missing instead of failing later.
.PHONY: golden-check golden-e2e-check
golden-check:
	@test -f $(GOLDEN)/MANIFEST.json || { echo "missing $(GOLDEN)/MANIFEST.json: kernel goldens are recorded on x86 (make golden-pack there, then make test-a64-native GOLDEN=<tarball> here)"; exit 1; }
golden-e2e-check:
	@test -f $(GOLDEN_E2E)/MANIFEST.json || { echo "missing $(GOLDEN_E2E)/MANIFEST.json: e2e recordings and synthetic models are made on x86 (make golden-pack there, then make test-a64-native GOLDEN=<tarball> here)"; exit 1; }

test-kernels-a64: $(A64_KT) $(A64_TESTMATH) $(GOLDEN_DEP)
	$(PYTHON) $(A64_DIR)/tests/cmp_golden.py --a64 $(A64_KT) --test-math $(A64_TESTMATH) \
		--a64-run "$(A64_RUN)" --golden $(GOLDEN) --kernel "$(KERNEL)"

test-kernels-a64-list:
	$(PYTHON) $(A64_DIR)/tests/cmp_golden.py --a64 $(A64_KT) --golden $(GOLDEN) --list

# Accuracy of the A64 kernels against the NumPy references in scripts/test_math.py
# (byte equality with x86 test_math is part of test-kernels-a64).
test-math-a64: $(A64_TESTMATH)
	printf '#!/bin/sh\nexec $(A64_RUN) "%s" "$$@"\n' "$(abspath $(A64_TESTMATH))" > $(A64_BUILD)/test_math.run
	chmod +x $(A64_BUILD)/test_math.run
	$(PYTHON) scripts/test_math.py $(A64_BUILD)/test_math.run

# --- 5. End-to-end tests (aarch64/tests/e2e.py) ------------------------------
# Step 1 (x86 host): synthetic models + x86 recordings -> $(GOLDEN_E2E).
# Step 2 (any host, python3 stdlib): the A64 binary over the same matrix, byte
# compare. E2E=<regex> selects cases ($$ for a literal $), E2E_JOBS=N parallel
# runs, E2E_TIMEOUT seconds per invocation.
GOLDEN_E2E  ?= $(BUILD)/golden-e2e
E2E         ?=
E2E_JOBS    ?=
E2E_FLAGS   ?=
ifeq ($(strip $(A64_RUN)),)
E2E_TIMEOUT ?= 40
else
E2E_TIMEOUT ?= 600
endif
E2E_PY      := $(A64_DIR)/tests/e2e.py
SYNTH_PY    := $(A64_DIR)/tests/gen_synth_model.py

.PHONY: golden-e2e-x86 golden-e2e-pack test-e2e-a64 test-e2e-a64-list

$(GOLDEN_E2E)/MANIFEST.json: $(TARGET) $(SYNTH_PY) $(E2E_PY)
	@test "$(HOST_ARCH)" = x86_64 || { echo "golden-e2e-x86 records the x86 binary: x86_64 host only"; exit 1; }
	@test "$(FAST_Q8)" = 1 || { echo "golden-e2e-x86 needs FAST_Q8=1"; exit 1; }
	rm -rf $(GOLDEN_E2E)
	$(PYTHON) $(SYNTH_PY) --out $(GOLDEN_E2E)/models
	$(PYTHON) $(E2E_PY) record --bin $(TARGET) --run "$(X86_RUN)" --golden $(GOLDEN_E2E) \
		--timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

golden-e2e-x86: $(GOLDEN_E2E)/MANIFEST.json

golden-e2e-pack: $(GOLDEN_E2E)/MANIFEST.json
	tar czf $(BUILD)/golden-e2e.tar.gz -C $(dir $(GOLDEN_E2E)) $(notdir $(GOLDEN_E2E))
	@ls -la $(BUILD)/golden-e2e.tar.gz

ifeq ($(HOST_ARCH),x86_64)
GOLDEN_E2E_DEP := $(GOLDEN_E2E)/MANIFEST.json
else
GOLDEN_E2E_DEP := golden-e2e-check
endif

test-e2e-a64: $(A64_EXACT_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(A64_EXACT_TARGET) --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter "$(E2E)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS)) $(E2E_FLAGS)

test-e2e-a64-list:
	$(PYTHON) $(E2E_PY) list --golden $(GOLDEN_E2E)

# --- 5b. Qwen3.5 (.asmbin v3) --------------------------------------------------
# Same flow as section 5 with its own golden directory: gen_synth_model.py
# --arch qwen35 writes the v3 fixtures, the x86 Qwen3.5 build
# (build/asm-llm-qwen35) is recorded over e2e.py's qwen35 matrix, and the A64
# engine (one binary for v1 / v2 / v3) is compared with it.
#   test-q35-e2e-a64     exact build, byte for byte against the x86 recordings
#   test-q35-fast-a64    fast build against the recordings (fast_e2e.py rules)
#   test-q35-rt-a64      every selectable kernel, then every kernel with the
#                        NUMA copy, against the V19 engine: same bytes
#   test-q35-ref         engines against the numpy reference of the model
#                        (aarch64/tests/q35_ref.py; python3 + numpy)
#   test-q35-worker-a64  worker protocol on a v3 model (test-q35-worker-x86:
#                        the x86 Qwen3.5 build)
#   test-q35-server      HTTP front end on a v3 model (needs Go; -x86 likewise)
#   (test-export, section 8, also exports a fabricated Qwen3.5 checkpoint)
#   test-q35-a64         all of the a64 ones
# Q35=<regex> selects cases, as E2E does in section 5.
GOLDEN_Q35 ?= $(BUILD)/golden-q35
Q35        ?=
Q35_REF_PY := $(A64_DIR)/tests/q35_ref.py

.PHONY: golden-q35-x86 golden-q35-check test-q35-e2e-a64 test-q35-fast-a64 test-q35-rt-a64 test-q35-ref \
        test-q35-worker-a64 test-q35-worker-x86 test-q35-server test-q35-server-x86 test-q35-a64

$(GOLDEN_Q35)/MANIFEST.json: $(Q35_TARGET) $(SYNTH_PY) $(E2E_PY)
	@test "$(HOST_ARCH)" = x86_64 || { echo "golden-q35-x86 records the x86 binary: x86_64 host only"; exit 1; }
	rm -rf $(GOLDEN_Q35)
	$(PYTHON) $(SYNTH_PY) --arch qwen35 --out $(GOLDEN_Q35)/models
	$(PYTHON) $(E2E_PY) record --matrix qwen35 --bin $(Q35_TARGET) --run "$(X86_RUN)" --golden $(GOLDEN_Q35) \
		$(if $(E2E_JOBS),-j $(E2E_JOBS))

golden-q35-x86: $(GOLDEN_Q35)/MANIFEST.json

# one Qwen3.5 model without the recordings
Q35_ONE := $(BUILD)/q35-one/synth-q1-v3.asmbin
$(Q35_ONE): $(SYNTH_PY)
	$(PYTHON) $(SYNTH_PY) --arch qwen35 --shapes q1 --out $(BUILD)/q35-one

golden-q35-check:
	@test -f $(GOLDEN_Q35)/MANIFEST.json || { echo "missing $(GOLDEN_Q35)/MANIFEST.json: the Qwen3.5 recordings and models are made on x86 (make golden-pack there, then make test-a64-native GOLDEN=<tarball> here)"; exit 1; }

ifeq ($(HOST_ARCH),x86_64)
GOLDEN_Q35_DEP := $(GOLDEN_Q35)/MANIFEST.json
else
GOLDEN_Q35_DEP := golden-q35-check
endif

test-q35-e2e-a64: $(A64_EXACT_TARGET) $(GOLDEN_Q35_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(A64_EXACT_TARGET) --run "$(A64_RUN)" --golden $(GOLDEN_Q35) \
		--filter "$(Q35)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-q35-fast-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(GOLDEN_Q35_DEP)
	$(PYTHON) $(FAST_E2E_PY) --fast $(A64_FAST_TARGET) --exact $(A64_EXACT_TARGET) --run "$(A64_RUN)" \
		--golden $(GOLDEN_Q35) --filter "$(Q35)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-q35-rt-a64: $(A64_RDIR)/asm-llm $(A64_VDIR)/asm-llm-v19 $(GOLDEN_Q35_DEP)
	$(PYTHON) $(RT_SEL_PY) e2e --rt $(A64_RDIR)/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 \
		--kernels "$(RT_KERNELS)" --run "$(A64_RUN)" --golden $(GOLDEN_Q35) --filter "$(Q35)" \
		--timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))
	$(PYTHON) $(RT_SEL_PY) e2e --rt $(A64_RDIR)/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --rt-args="--numa-interleave=1" \
		--kernels "$(RT_KERNELS)" --run "$(A64_RUN)" --golden $(GOLDEN_Q35) --filter "$(Q35)" \
		--timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-q35-ref: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET)) $(GOLDEN_Q35_DEP)
	$(PYTHON) $(Q35_REF_PY) --models $(GOLDEN_Q35)/models \
		$(if $(filter x86_64,$(HOST_ARCH)),--engine "x86=$(X86_RUN) $(Q35_TARGET)") \
		--engine "a64-exact=$(A64_RUN) $(A64_EXACT_TARGET)" --engine "a64-fast=$(A64_RUN) $(A64_FAST_TARGET)"

# The two .asmbin version 3 layouts (Qwen3.5 / Qwen3 with Q4 tensors) against
# every engine: each x86 build refuses the other layout by name, ARM runs
# both, files that mix the two are one error line everywhere.
.PHONY: test-v3-cross
test-v3-cross: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET)) $(GOLDEN_E2E_DEP) $(GOLDEN_Q35_DEP)
	$(PYTHON) $(A64_DIR)/tests/v3_cross.py --models $(GOLDEN_E2E)/models --models35 $(GOLDEN_Q35)/models \
		$(if $(filter x86_64,$(HOST_ARCH)),--x86 $(TARGET) --x86-q35 $(Q35_TARGET) --x86-run "$(X86_RUN)") \
		--a64 a64-exact=$(A64_EXACT_TARGET) --a64 a64-fast=$(A64_FAST_TARGET) --a64-run "$(A64_RUN)"

test-q35-worker-a64: $(WORKER_BIN) $(GOLDEN_Q35_DEP)
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --arch qwen35 --bin $(WORKER_BIN) --models $(GOLDEN_Q35)/models \
		--run "$(A64_RUN)" $(WORKER_ARGS)

# --fast-native's matrices in the file's 4 to 6 bits (shared/compact_rows.inc), near exact mode's logits
.PHONY: test-compact-rows
test-compact-rows: $(Q35_TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/compact_rows_test.py --out $(BUILD)/compact --bin $(Q35_TARGET) --run "$(X86_RUN)"

test-q35-worker-x86: $(Q35_TARGET) $(GOLDEN_Q35_DEP)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --arch qwen35 --bin $(Q35_TARGET) --models $(GOLDEN_Q35)/models \
		--run "$(X86_RUN)" $(WORKER_ARGS)

# The HTTP front end with a v3 model: its chat template uses the ids of the
# engine's READY frame. The tests that start an engine; the others are test-server's.
test-q35-server: $(A64_TARGET) $(GOLDEN_Q35_DEP)
	cd server && ASMLLM_ENGINE=$(abspath $(A64_TARGET)) ASMLLM_MODEL=$(abspath $(GOLDEN_Q35))/models/synth-q1-v3.asmbin \
		TIE_ENGINE_RUN="$(A64_RUN)" $(GO_ENV) $(GO_TEST) -count=1 -run '^TestIntegration' .

test-q35-server-x86: $(Q35_TARGET) $(GOLDEN_Q35_DEP)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	cd server && ASMLLM_ENGINE=$(abspath $(Q35_TARGET)) ASMLLM_MODEL=$(abspath $(GOLDEN_Q35))/models/synth-q1-v3.asmbin \
		TIE_ENGINE_RUN="$(X86_RUN)" $(GO_ENV) $(GO_TEST) -count=1 -run '^TestIntegration' .

test-q35-a64: test-q35-e2e-a64 test-q35-fast-a64 test-q35-rt-a64 test-q35-ref test-q35-worker-a64

# --- 6. Thread pool: tiny-spin builds, stress driver, isolation, soak ---------
# build/a64/tiny/ binaries use A64_SPIN_LIMIT=$(A64_TINY_SPIN), which sends
# nearly every wait through both futex sleep/wake paths.
A64_TINY_SPIN    ?= 2
A64_TINY         := $(A64_BUILD)/tiny
A64_P1_TINY_OBJS := $(filter-out $(A64_BUILD)/threads.o %/matmul.o,$(A64_P1_OBJS)) $(A64_XDIR)/matmul.o $(A64_TINY)/threads.o

.PHONY: inference-a64-tiny test-e2e-a64-tiny test-tp-stress-a64 test-tp-stress-a64-all soak-a64 \
        tp-stress-vars test-tp-stress-var tp-stress-plant test-tp-stress-plant test-tp-stress-plant-all

$(A64_TINY):
	mkdir -p $(A64_TINY)

$(A64_TINY)/spin.stamp: FORCE | $(A64_TINY)
	@echo '$(A64_TINY_SPIN)' | cmp -s - $@ || echo '$(A64_TINY_SPIN)' > $@

$(A64_TINY)/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/split.inc $(A64_DIR)/constants.inc $(A64_TINY)/spin.stamp $(A64_PSTAMP) | $(A64_TINY)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_SPIN_LIMIT=$(A64_TINY_SPIN) $< -o $@

$(A64_TINY)/asm-llm: $(A64_P1_TINY_OBJS)
	$(A64_LD) $(A64_P1_LDFLAGS) $(A64_P1_TINY_OBJS) -o $@

inference-a64-tiny: $(A64_TINY)/asm-llm

# Whole e2e matrix with the tiny-spin binary (futex path on almost every job).
test-e2e-a64-tiny: $(A64_TINY)/asm-llm $(GOLDEN_E2E_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(A64_TINY)/asm-llm --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter "$(E2E)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS)) $(E2E_FLAGS)

# Pool stress driver (aarch64/tests/tp_stress.s). Parameters:
#   TP_THREADS  pool size (default 8)        TP_SECONDS  duration (default 10)
#   TP_ITERS    max jobs, 0 = no limit        TP_MIX      mixed | matmul | attn
#   TP_SIZE     mixed | small | large         TP_PAUSE_US / TP_PAUSE_EVERY  sleep
#               TP_PAUSE_US us after every TP_PAUSE_EVERY jobs (0 = never)
#   TP_REINIT   tp_shutdown + tp_init every N jobs (0 = never)
#   TP_SEED     RNG seed                      TP_SPIN     normal | tiny (binary)
#   TP_ARGS     extra raw arguments
# Stress binaries link a debug-instrumented pool (A64_TP_DEBUG=1: per-thread
# state words + claim log, dumped on watchdog / mismatch); asm-llm never does.
TP_THREADS     ?= 8
TP_SECONDS     ?= 10
TP_ITERS       ?= 0
TP_MIX         ?= mixed
TP_SIZE        ?= mixed
TP_PAUSE_US    ?= 0
TP_PAUSE_EVERY ?= 0
TP_REINIT      ?= 0
TP_SEED        ?= 1
TP_SPIN        ?= normal
TP_ARGS        ?=
TP_STRESS_OBJS := $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_XDIR)/matmul.o \
                  $(A64_BUILD)/transformer.o $(A64_BUILD)/loader.o $(A64_BUILD)/gguf.o $(A64_BUILD)/model_gate.o $(A64_BUILD)/pretok.o \
                  $(A64_BUILD)/tokenizer.o $(A64_BUILD)/arch.o
TP_STRESS_BIN  := $(if $(filter tiny,$(TP_SPIN)),$(A64_TINY),$(A64_BUILD))/tp_stress
TP_RUN_ARGS     = -t $(TP_THREADS) -s $(TP_SECONDS) -i $(TP_ITERS) -m $(TP_MIX) -z $(TP_SIZE) \
                  -p $(TP_PAUSE_US) -P $(TP_PAUSE_EVERY) -r $(TP_REINIT) -S $(TP_SEED) $(TP_ARGS)

$(A64_BUILD)/threads_dbg.o: $(A64_DIR)/threads.s $(A64_DIR)/split.inc $(A64_DIR)/constants.inc $(A64_BUILD)/spin.stamp $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $(strip $(A64_SPIN_DEFSYM)) --defsym A64_TP_DEBUG=1 $< -o $@

$(A64_TINY)/threads_dbg.o: $(A64_DIR)/threads.s $(A64_DIR)/split.inc $(A64_DIR)/constants.inc $(A64_TINY)/spin.stamp $(A64_PSTAMP) | $(A64_TINY)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_SPIN_LIMIT=$(A64_TINY_SPIN) --defsym A64_TP_DEBUG=1 $< -o $@

$(A64_BUILD)/tp_stress: $(A64_BUILD)/tp_stress.o $(A64_BUILD)/threads_dbg.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_TINY)/tp_stress: $(A64_BUILD)/tp_stress.o $(A64_TINY)/threads_dbg.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

test-tp-stress-a64: $(TP_STRESS_BIN)
	$(A64_RUN) $(TP_STRESS_BIN) $(TP_RUN_ARGS)

# Usable-CPU count, spin budget choice and default -t (tests/cpus_test.py):
# cpus_probe links the normal pool, cpus_probe-fixed one with explicit
# A64_SPIN_US / A64_JOIN_SPIN_US (budgets must stay fixed).
$(A64_BUILD)/threads_fixed.o: $(A64_DIR)/threads.s $(A64_DIR)/split.inc $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_SPIN_US=123 --defsym A64_JOIN_SPIN_US=77 $< -o $@

$(A64_BUILD)/cpus_probe: $(A64_BUILD)/cpus_probe.o $(A64_BUILD)/threads.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_BUILD)/cpus_probe-fixed: $(A64_BUILD)/cpus_probe.o $(A64_BUILD)/threads_fixed.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

.PHONY: test-cpus-a64
test-cpus-a64: $(A64_BUILD)/cpus_probe $(A64_BUILD)/cpus_probe-fixed $(A64_TARGET) $(BUILD)/synth/models.json
	$(PYTHON) $(A64_DIR)/tests/cpus_test.py --probe $(A64_BUILD)/cpus_probe \
		--probe-fixed $(A64_BUILD)/cpus_probe-fixed --bin $(A64_TARGET) \
		--model $(WORKER_MODELS)/synth-s1-v2.asmbin --run "$(A64_RUN)"

# Fixed short preset over both builds (hot spin, pauses, re-init, futex path,
# oversubscription). TP_ALL_SECONDS is per configuration (default 4).
TP_ALL_SECONDS ?= 4
test-tp-stress-a64-all: $(A64_BUILD)/tp_stress $(A64_TINY)/tp_stress
	@set -e; S=$(TP_ALL_SECONDS); N=$(TP_THREADS); \
	for cfg in \
	  "$(A64_BUILD)/tp_stress -t $$N -s $$S" \
	  "$(A64_BUILD)/tp_stress -t $$N -s $$S -z small" \
	  "$(A64_BUILD)/tp_stress -t $$N -s $$S -p 3000 -P 7" \
	  "$(A64_BUILD)/tp_stress -t $$N -s $$S -r 25" \
	  "$(A64_BUILD)/tp_stress -t 64 -s $$S -z small" \
	  "$(A64_TINY)/tp_stress -t $$N -s $$S" \
	  "$(A64_TINY)/tp_stress -t $$N -s $$S -p 200 -P 3 -r 40" \
	  "$(A64_TINY)/tp_stress -t 33 -s $$S -z small -r 50" \
	  "$(A64_BUILD)/tp_stress -t 1 -s 1" ; do \
	  echo "+ $$cfg"; $(A64_RUN) $$cfg; done
	@echo "test-tp-stress-a64-all: all configurations passed"

# Mechanism-isolation variants of the stress driver, for bisecting on hardware:
#   make test-tp-stress-var TPV=<name> [TP_THREADS=8 TP_SECONDS=30 ...]
# -> build/a64/tpv/<name>/tp_stress. Every variant is A64_TP_DEBUG=1 except dyn-nodbg.
#   dyn       default pool (dynamic claiming, both sleep paths)
#   static    x86 static partition (A64_STATIC_PARTITION=1)
#   nosleep   dynamic, nobody ever futex-sleeps (pure spin on both sides)
#   wsleep    dynamic, only workers may sleep (main join spins forever)
#   jsleep    dynamic, only the main-thread join may sleep (workers spin forever)
#   <name>-tiny  same with A64_SPIN_LIMIT=2 (sleep paths taken almost always)
#   dyn-nodbg default pool without debug instrumentation
TPV              ?= dyn
TPV_DEFS_dyn     :=
TPV_DEFS_static  := A64_STATIC_PARTITION=1
TPV_DEFS_nosleep := A64_WORKER_SLEEP=0 A64_JOIN_SLEEP=0
TPV_DEFS_wsleep  := A64_JOIN_SLEEP=0
TPV_DEFS_jsleep  := A64_WORKER_SLEEP=0
TPV_BASE         := dyn static nosleep wsleep jsleep
$(foreach n,$(TPV_BASE),$(eval TPV_DEFS_$(n)-tiny := $(TPV_DEFS_$(n)) A64_SPIN_LIMIT=$(A64_TINY_SPIN)))
TPV_NAMES        := $(TPV_BASE) $(addsuffix -tiny,$(TPV_BASE)) dyn-nodbg

$(A64_BUILD)/tpv/dyn-nodbg/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/split.inc $(A64_DIR)/constants.inc $(A64_PSTAMP)
	mkdir -p $(@D)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_BUILD)/tpv/%/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/split.inc $(A64_DIR)/constants.inc $(A64_PSTAMP)
	mkdir -p $(@D)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_TP_DEBUG=1 $(foreach d,$(TPV_DEFS_$*),--defsym $(d)) $< -o $@

$(A64_BUILD)/tpv/%/tp_stress: $(A64_BUILD)/tp_stress.o $(A64_BUILD)/tpv/%/threads.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

tp-stress-vars: $(foreach n,$(TPV_NAMES),$(A64_BUILD)/tpv/$(n)/tp_stress)

test-tp-stress-var: $(A64_BUILD)/tpv/$(TPV)/tp_stress
	$(A64_RUN) $< $(TP_RUN_ARGS)

# Planted concurrency bugs (aarch64/tests/plant_bugs.py patches a copy of
# threads.s per bug; debug-instrumented): build/a64/plant/<bug>/tp_stress.
#   make tp-stress-plant ; make test-tp-stress-plant PLANT=<bug> [TP_*=...]
#   python3 aarch64/tests/plant_bugs.py --list
PLANT          ?= b13_claim_trusts_ctl_M
PLANT_PY       := $(A64_DIR)/tests/plant_bugs.py

tp-stress-plant: $(A64_BUILD)/tp_stress.o $(TP_STRESS_OBJS)
	$(PYTHON) $(PLANT_PY) --build --src $(A64_DIR)/threads.s --out $(A64_BUILD)/plant \
		--as "$(A64_AS) $(A64_ASFLAGS)" --ld "$(A64_LD) $(A64_LDFLAGS)" \
		--objs "$(A64_BUILD)/tp_stress.o $(TP_STRESS_OBJS)"

test-tp-stress-plant: tp-stress-plant
	$(A64_RUN) $(A64_BUILD)/plant/$(PLANT)/tp_stress $(TP_RUN_ARGS)

# Every planted bug with its own arguments for TP_SECONDS: each logic bug must be caught, the
# controls must pass, the ordering bugs are reported (plant_bugs.py --run).
test-tp-stress-plant-all: tp-stress-plant
	$(PYTHON) $(PLANT_PY) --run --out $(A64_BUILD)/plant --runner "$(A64_RUN)" --seconds $(TP_SECONDS)

# Full-binary soak: loops the thread-determinism e2e invocations at many -t
# values for SOAK_SECONDS, byte-comparing every run against the x86 golden.
# SOAK_SPIN=tiny uses the tiny-spin binary.
SOAK_SECONDS ?= 30
SOAK_THREADS ?= 1 2 3 4 5 6 7 8 12 16 17 18
SOAK_FILTER  ?=
SOAK_SEED    ?= 1
SOAK_JOBS    ?= 1
SOAK_SPIN    ?= normal
SOAK_BIN     := $(if $(filter tiny,$(SOAK_SPIN)),$(A64_TINY)/asm-llm,$(A64_EXACT_TARGET))

soak-a64: $(SOAK_BIN) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(E2E_PY) soak --bin $(SOAK_BIN) --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--seconds $(SOAK_SECONDS) --threads "$(SOAK_THREADS)" --filter "$(SOAK_FILTER)" \
		--seed $(SOAK_SEED) -j $(SOAK_JOBS) --timeout $(E2E_TIMEOUT)

# --- 7. Fast-mode tests ------------------------------------------------------
# Kernel tests (golden inputs vs exact within the derived bound, V1 byte-identical,
# row independence, family equivalence) and end to end; planted matmul bugs.
FAST_PY       := $(A64_DIR)/tests/fast_kernels.py
FAST_E2E_PY   := $(A64_DIR)/tests/fast_e2e.py
BUGS_PY       := $(A64_DIR)/tests/plant_matmul_bugs.py
FAST_VARIANTS ?= $(Q8_VARIANTS)

.PHONY: test-fast-a64 test-fast-kernels-a64 test-fast-e2e-a64 test-fast-bugs-a64 test-a64-modes

test-fast-kernels-a64: $(A64_KT) $(foreach v,$(FAST_VARIANTS),$(A64_VDIR)/kt_a64-v$(v)) $(GOLDEN_DEP)
	$(PYTHON) $(FAST_PY) --exact-kt $(A64_KT) --var-dir $(A64_VDIR) --variants "$(FAST_VARIANTS)" \
		--a64-run "$(A64_RUN)" --golden $(GOLDEN)

test-fast-e2e-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(FAST_E2E_PY) --fast $(A64_FAST_TARGET) --exact $(A64_EXACT_TARGET) --fast-args="--no-q4k-batch" --run "$(A64_RUN)" \
		--golden $(GOLDEN_E2E) --filter "$(E2E)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS)) $(E2E_FLAGS)

test-fast-a64: test-fast-kernels-a64 test-fast-e2e-a64

# x86 fast-mode kernels against the ARM fast build's kernel (see test_q8f.o above)
.PHONY: test-q8f bench-q8f
test-q8f: $(TEST_Q8F) $(A64_VDIR)/kt_a64-v19
	$(PYTHON) scripts/test_q8f.py --bin $(TEST_Q8F) --a64-kt $(A64_VDIR)/kt_a64-v19 --a64-run "$(A64_RUN)" $(Q8F_FLAGS)

bench-q8f: $(TEST_Q8F)
	$(PYTHON) scripts/test_q8f.py --bin $(TEST_Q8F) --bench

# x86 --fast against the ARM fast build end to end: the e2e matrix recorded with
# the ARM fast build (under $(A64_RUN) on x86) into $(GOLDEN_FAST), less usage
# and argument errors and Q4 models (x86 fast mode is Q8_0 only); every case
# then runs on the x86 engine with --fast and must give the same bytes.
GOLDEN_FAST ?= $(BUILD)/golden-fast
GOLDEN_FAST_FILTER := ^(?!usage-|err-)(?!.*q4)
.PHONY: golden-fast-a64 test-fast-e2e-x86
$(GOLDEN_FAST)/MANIFEST.json: $(A64_FAST_TARGET) $(SYNTH_PY) $(E2E_PY)
	rm -rf $(GOLDEN_FAST)
	$(PYTHON) $(SYNTH_PY) --out $(GOLDEN_FAST)/models
	$(PYTHON) $(E2E_PY) record --bin $(A64_FAST_TARGET) --run "$(A64_RUN)" --golden $(GOLDEN_FAST) \
		--filter '$(GOLDEN_FAST_FILTER)' --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

golden-fast-a64: $(GOLDEN_FAST)/MANIFEST.json

GGUF_DIR ?= $(BUILD)/gguf
.PHONY: test-context-auto test-context-auto-a64 test-rows-a64
# What --fast writes from the file's own 5- and 6-bit rows, where there is memory for them, against exact mode
test-rows-a64: $(A64_DUAL_TARGET)
	$(PYTHON) aarch64/tests/rows_test.py --bin $(abspath $(A64_DUAL_TARGET)) --run "$(A64_RUN)"
# The context that nobody asks for (-c auto): scripts/test_context_auto.py. With root also under a real memory limit
test-context-auto: $(TARGET) $(Q35_TARGET) $(GGUF_DIR)/gguf.json $(BUILD)/server/server
	$(PYTHON) scripts/test_context_auto.py --bin $(TARGET) --bin35 $(Q35_TARGET) --run "$(X86_RUN)" --gguf-dir $(GGUF_DIR) --server $(BUILD)/server/server
test-context-auto-a64: $(A64_DUAL_TARGET) $(GGUF_DIR)/gguf.json $(BUILD)/server/server
	$(PYTHON) scripts/test_context_auto.py --bin $(A64_DUAL_TARGET) --run "$(A64_RUN)" --gguf-dir $(GGUF_DIR) --server $(BUILD)/server/server

# What does not depend on the CPU behaves the same on both engines: usage text,
# refusals (error line, exit status), each mode's bytes, the other engine's
# --kernel names (scripts/arch_parity_test.py). x86-64 host with AVX-512 VNNI;
# the A64 binary runs under qemu.
.PHONY: test-arch-parity
test-arch-parity: $(TARGET) $(Q35_TARGET) $(A64_DUAL_TARGET) $(GOLDEN_E2E_DEP) $(GGUF_DIR)/gguf.json
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ runs both engines: x86_64 host only"; exit 1; }
	$(PYTHON) scripts/arch_parity_test.py --x86 $(TARGET) --x86-q35 $(Q35_TARGET) --a64 $(A64_DUAL_TARGET) \
		--models $(GOLDEN_E2E)/models --run "$(A64_RUN)" --gguf-dir $(GGUF_DIR)

# The default (both-mode) binary: no flag and --exact give the exact build's
# bytes, --fast the fast build's, --fast-prompt --fast's prompt logits and the
# exact kernels' tokens after (aarch64/tests/dual_test.py); one-mode builds
# refuse the other modes.
.PHONY: test-dual-a64
test-dual-a64: $(A64_DUAL_TARGET) $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(A64_DIR)/tests/dual_test.py --dual $(A64_DUAL_TARGET) --exact $(A64_EXACT_TARGET) \
		--fast $(A64_FAST_TARGET) --models $(GOLDEN_E2E)/models --run "$(A64_RUN)"

test-fast-e2e-x86: $(TARGET) $(GOLDEN_FAST)/MANIFEST.json
	$(PYTHON) scripts/x86_fast_e2e.py --bin $(TARGET) --golden $(GOLDEN_FAST) $(if $(E2E_JOBS),-j $(E2E_JOBS))

# x86 --fast-prompt (fast kernels while reading a prompt, exact ones while
# generating) on the synthetic models: prompt logits are --fast's, the bytes do
# not depend on threads, --no-batch, AMX or --chat turns (AVX-512 VNNI host).
.PHONY: test-fast-prompt-x86
test-fast-prompt-x86: $(TARGET) $(GOLDEN_E2E)/MANIFEST.json
	$(PYTHON) scripts/x86_fast_prompt_test.py --bin $(TARGET) --models $(GOLDEN_E2E)/models

# x86 --fast-native (--fast-prompt, and generating reads Q6_K rows as the
# file has them) on the synthetic GGUF files: the bytes do not depend on
# threads, AMX or --chat turns; a file without Q6_K matrices gives
# --fast-prompt's (AVX-512 VNNI host). ARM against x86: test-arch-parity.
.PHONY: test-fast-native-x86
test-fast-native-x86: $(TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) scripts/x86_fast_native_test.py --bin $(TARGET) --dir $(GGUF_DIR)

# Tunable kernel: name/knob,knob,... ; each config is checked by fast_kernels.py
# (parts A and B) for byte-identity with V2 (A2) or V19 (A5). The tunables
# that name a variant must also assemble to that variant's exact .text.
TUNE_TESTS ?= r1-none/Q8T_LEGACYPF=0 \
              r1-pf/Q8T_LEGACYPF=0,Q8T_PFD=512,Q8T_PFHINT=2,Q8T_PFSTEP=128,Q8T_PFSCALE=1,Q8T_PFNEXT=1,Q8T_UNROLL=8 \
              r2/Q8T_R=2,Q8T_PFD=256,Q8T_PFHINT=1,Q8T_PFNEXT=1 \
              r2-u8/Q8T_R=2,Q8T_PFD=1024,Q8T_PFSTEP=128,Q8T_PFSCALE=1,Q8T_UNROLL=8,Q8T_LEGACYPF=0,Q8T_R1_PFD=512 \
              r4-u8/Q8T_R=4,Q8T_PFD=1024,Q8T_PFHINT=3,Q8T_PFSCALE=1,Q8T_PFNEXT=1,Q8T_PFNEXT_BYTES=512,Q8T_UNROLL=8,Q8T_R1_PFSCALE=1,Q8T_R1_PFNEXT=1 \
              a5-r1/Q8T_ARITH=5,Q8T_LEGACYPF=0,Q8T_PFD=512,Q8T_PFSCALE=1,Q8T_UNROLL=8 \
              a5-r2-u8/Q8T_ARITH=5,Q8T_R=2,Q8T_PFD=512,Q8T_PFNEXT=1,Q8T_UNROLL=8 \
              a5-r4/Q8T_ARITH=5,Q8T_R=4,Q8T_PFD=128,Q8T_PFHINT=2,Q8T_PFSCALE=1,Q8T_R1_PFD=256 \
              il8-mmla/Q8T_REPACK=1,Q8T_REPACK_TEST=1,Q8T_IL=8,Q8T_MMLA=1 \
              il8-sdot/Q8T_REPACK=1,Q8T_REPACK_TEST=1,Q8T_IL=8 \
              il16-sdot/Q8T_REPACK=1,Q8T_REPACK_TEST=1,Q8T_IL=16 \
              il32-sdot/Q8T_REPACK=1,Q8T_REPACK_TEST=1,Q8T_IL=32,Q8T_R=4
TUNE_SAME  := 2/ 15/Q8T_R=2,Q8T_PFD=512,Q8T_PFSCALE=1 16/Q8T_R=4,Q8T_PFD=256,Q8T_PFSCALE=1 \
              19/Q8T_ARITH=5,Q8T_R=4,Q8T_PFD=256,Q8T_PFSCALE=1

# Repacked (interleaved) engine builds must give the same bytes as the V19
# build on the whole e2e matrix (all thread counts, chat, logit dumps).
REPACK_E2E ?= il8-mmla/Q8T_REPACK=1,Q8T_MMLA=1 il16-sdot/Q8T_REPACK=1,Q8T_IL=16
.PHONY: test-repack-e2e-a64
test-repack-e2e-a64: $(A64_VDIR)/asm-llm-v19 $(GOLDEN_E2E_DEP)
	@set -e; for c in $(REPACK_E2E); do n=e2e-$${c%%/*}; o=$$(echo $${c#*/} | tr , ' '); \
		$(MAKE) --no-print-directory tune-a64 TUNE_NAME=$$n TUNE="$$o"; \
		$(PYTHON) $(A64_DIR)/tests/same_bytes.py --a $(A64_VDIR)/asm-llm-v19 --b $(A64_BUILD)/tune/$$n/asm-llm \
			--run "$(A64_RUN)" --golden $(GOLDEN_E2E) --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS)); done

.PHONY: test-tune-a64
test-tune-a64: $(A64_KT) $(A64_VDIR)/kt_a64-v2 $(A64_VDIR)/kt_a64-v19 \
               $(foreach v,2 15 16 19,$(A64_VDIR)/matmul-v$(v).o) $(GOLDEN_DEP)
	@set -e; for c in $(TUNE_SAME); do v=$${c%%/*}; \
		$(MAKE) --no-print-directory $(A64_BUILD)/tune/same-v$$v/matmul.o TUNE_NAME=same-v$$v TUNE="$$(echo $${c#*/} | tr , ' ')"; \
		$(A64_OBJCOPY) -O binary -j .text $(A64_BUILD)/tune/same-v$$v/matmul.o $(A64_BUILD)/tune/same-v$$v/text.bin; \
		$(A64_OBJCOPY) -O binary -j .text $(A64_VDIR)/matmul-v$$v.o $(A64_BUILD)/tune/same-v$$v/text-v.bin; \
		cmp $(A64_BUILD)/tune/same-v$$v/text.bin $(A64_BUILD)/tune/same-v$$v/text-v.bin; \
		echo "PASS  tunable [$${c#*/}] assembles to V$$v's .text"; done
	@set -e; ex=""; for c in $(TUNE_TESTS); do n=test-$${c%%/*}; o=$$(echo $${c#*/} | tr , ' '); \
		$(MAKE) --no-print-directory tune-kt-a64 TUNE_NAME=$$n TUNE="$$o"; \
		f=2; case "$$o" in *Q8T_ARITH=5*|*Q8T_REPACK=1*) f=5;; esac; \
		ex="$$ex $$n:$$f:$(A64_BUILD)/tune/$$n/kt_a64"; done; \
	$(PYTHON) $(FAST_PY) --exact-kt $(A64_KT) --var-dir $(A64_VDIR) --variants "2 19" --tuned "$$ex" \
		--a64-run "$(A64_RUN)" --golden $(GOLDEN)

# Prompt-chunk trace build (build/a64/trace/asm-llm): the run-time selection
# build with threads.s, transformer.s and main.s assembled with A64_TRACE=1,
# plus trace.s. Per prompt chunk it prints the main thread's wall time and each
# thread's busy time and rows per job kind on stderr (aarch64/DESIGN.md,
# "Prompt-chunk trace build"). No other binary contains any of it.
A64_TRDIR := $(A64_BUILD)/trace
A64_TR_SRCS := $(A64_BUILD)/threads.o $(A64_BUILD)/transformer.o $(A64_BUILD)/main.o
A64_TR_OBJS := $(subst @MM@,$(A64_RDIR)/matmul.o,$(foreach o,$(A64_P1_TMPL),$(if $(filter $(A64_TR_SRCS),$(o)),$(A64_TRDIR)/$(notdir $(o)),$(o)))) \
               $(A64_TRDIR)/trace.o
.PHONY: inference-a64-trace
inference-a64-trace: $(A64_TRDIR)/asm-llm

$(A64_TRDIR):
	mkdir -p $@

$(A64_TRDIR)/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/split.inc $(A64_DIR)/constants.inc $(A64_BUILD)/spin.stamp $(A64_PSTAMP) | $(A64_TRDIR)
	$(A64_AS) $(A64_ASFLAGS) $(strip $(A64_SPIN_DEFSYM)) --defsym A64_TRACE=1 $< -o $@

$(A64_TRDIR)/%.o: $(A64_DIR)/%.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_TRDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_TRACE=1 $< -o $@

$(A64_TRDIR)/asm-llm: $(A64_TR_OBJS)
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

# Run-time kernel selection build (build/a64/rt): every kernel it can select
# must give V19's bytes. Kernel level: fast_kernels.py parts A and B on kt_a64
# forced to each kernel (family A5, byte-identical with V19). End to end: the
# whole e2e matrix with --kernel <each> and without, against the V19 engine.
# Selection: the MIDR table via --midr, the i8mm fallback and error paths
# (RT_RUN_NOI8MM: runner for a CPU without i8mm; empty skips those checks).
ifeq ($(strip $(A64_RUN)),)
RT_RUN_NOI8MM ?=
else
RT_RUN_NOI8MM ?= qemu-aarch64 -cpu neoverse-n1
endif
RT_SEL_PY := $(A64_DIR)/tests/rt_sel.py
.PHONY: inference-a64-rt test-rt-kernels-a64 test-rt-e2e-a64 test-rt-sel-a64 test-rt-a64 test-rt-plant-a64
inference-a64-rt: $(A64_RDIR)/asm-llm

test-rt-kernels-a64: $(A64_KT) $(A64_VDIR)/kt_a64-v2 $(A64_VDIR)/kt_a64-v19 \
                     $(foreach k,$(RT_KERNELS),$(A64_RDIR)/kt_a64-$(k)) $(GOLDEN_DEP)
	$(PYTHON) $(FAST_PY) --exact-kt $(A64_KT) --var-dir $(A64_VDIR) --variants "2 19" \
		--tuned "$(foreach k,$(RT_KERNELS),rt-$(k):5:$(A64_RDIR)/kt_a64-$(k))" \
		--a64-run "$(A64_RUN)" --golden $(GOLDEN)

test-rt-e2e-a64: $(A64_RDIR)/asm-llm $(A64_VDIR)/asm-llm-v19 $(GOLDEN_E2E_DEP)
	$(PYTHON) $(RT_SEL_PY) e2e --rt $(A64_RDIR)/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --rt-args="--no-q4k-batch" \
		--kernels "$(RT_KERNELS)" --run "$(A64_RUN)" --golden $(GOLDEN_E2E) --filter "$(E2E)" \
		--timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-rt-sel-a64: $(A64_RDIR)/asm-llm $(A64_EXACT_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(RT_SEL_PY) sel --rt $(A64_RDIR)/asm-llm --exact $(A64_EXACT_TARGET) \
		--model $(GOLDEN_E2E)/models/synth-s3-v2.asmbin --q4-model $(GOLDEN_E2E)/models/synth-q0-q40e.asmbin \
		--run "$(A64_RUN)" \
		$(if $(strip $(RT_RUN_NOI8MM)),--run-noi8mm "$(RT_RUN_NOI8MM)")

test-rt-a64: test-rt-sel-a64 test-rt-kernels-a64 test-rt-e2e-a64

# The startup line of both engines (docs/USAGE.md "The cpu line") against one
# grammar (parse in cpu_line_test.py): ARM64 chips through --midr (and
# RT_RUN_NOI8MM), x86-64 natively on an x86_64 host (and X86_RUN_NOVNNI: a
# runner for a CPU without AVX-512 VNNI). test-tie-chip: tie chip and tie chip
# --bench on a small GGUF file, with the x86 engine natively (x86_64 host) and
# the ARM64 one (A64_RUN: under qemu-user), and on a CPU without i8mm
# (RT_RUN_NOI8MM: il8mmla refused).
CPU_LINE_PY    := $(A64_DIR)/tests/cpu_line_test.py
X86_RUN_NOVNNI ?= $(if $(filter x86_64,$(HOST_ARCH)),$(if $(shell command -v qemu-x86_64 2>/dev/null),qemu-x86_64 -cpu Haswell-noTSX))
CPU_LINE_X86   := $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET))
.PHONY: test-cpu-line test-tie-chip
test-cpu-line: $(A64_DUAL_TARGET) $(A64_RDIR)/asm-llm $(A64_EXACT_TARGET) $(CPU_LINE_X86) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(CPU_LINE_PY) line --a64 $(A64_DUAL_TARGET) --a64-rt $(A64_RDIR)/asm-llm \
		--a64-exact $(A64_EXACT_TARGET) --run "$(A64_RUN)" \
		$(if $(strip $(RT_RUN_NOI8MM)),--run-noi8mm "$(RT_RUN_NOI8MM)") \
		$(if $(CPU_LINE_X86),--x86 $(TARGET) --x86-q35 $(Q35_TARGET) \
			$(if $(strip $(X86_RUN_NOVNNI)),--x86-run-novnni "$(X86_RUN_NOVNNI)")) \
		--model $(GOLDEN_E2E)/models/synth-s3-v2.asmbin --q4-model $(GOLDEN_E2E)/models/synth-q0-q40e.asmbin

test-tie-chip: $(A64_DUAL_TARGET) $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET)) $(GGUF_DIR)/gguf.json $(BUILD)/tie
	$(if $(filter x86_64,$(HOST_ARCH)),$(PYTHON) $(CPU_LINE_PY) bench --tie $(BUILD)/tie --engine $(TARGET) \
		--model $(GGUF_DIR)/synth-g4-mix.gguf)
	$(PYTHON) $(CPU_LINE_PY) bench --tie $(BUILD)/tie --engine $(A64_DUAL_TARGET) --run "$(A64_RUN)" \
		--model $(GGUF_DIR)/synth-g4-mix.gguf
	$(if $(strip $(RT_RUN_NOI8MM)),$(PYTHON) $(CPU_LINE_PY) bench --tie $(BUILD)/tie --engine $(A64_DUAL_TARGET) \
		--run "$(RT_RUN_NOI8MM)" --model $(GGUF_DIR)/synth-g4-mix.gguf)

# Planted bug in one selectable kernel (il16sdot: one sdot reads the wrong
# activation half). test-rt-kernels-a64 and test-rt-e2e-a64 must fail for
# il16sdot and pass for the other kernels; the target fails if they do not.
# The run without --kernel takes a fixed chip's row (--midr), not the row of
# the machine the test happens to run on: Neoverse N1's (il4sdot) here,
# Neoverse V2's (q4il at every thread count) in test-q4-plant-a64.
PLANT_MIDR_IL4  := 0x413fd0c1
PLANT_MIDR_Q4IL := 0x410fd4f1
RT_PLANT_OLD := sdot    v26.4s, v6.16b, v1.16b
RT_PLANT_NEW := sdot    v26.4s, v6.16b, v0.16b
test-rt-plant-a64: $(A64_BUILD)/kt_a64.o $(A64_COMMON_OBJS) $(A64_KT) $(A64_VDIR)/kt_a64-v2 \
                   $(A64_VDIR)/kt_a64-v19 $(A64_VDIR)/asm-llm-v19 $(GOLDEN_DEP) $(GOLDEN_E2E_DEP)
	@set -e; d=$(A64_BUILD)/rtplant; rm -rf $$d; mkdir -p $$d; \
	cp $(A64_DIR)/matmul.s $(A64_DIR)/q8sel.inc $$d/; \
	test "$$(grep -c '$(RT_PLANT_OLD)' $(A64_DIR)/q8il.inc)" = 1; \
	sed 's/$(RT_PLANT_OLD)/$(RT_PLANT_NEW)/' $(A64_DIR)/q8il.inc > $$d/q8il.inc; \
	$(A64_AS) -I$$d $(A64_ASFLAGS) --defsym A64_EXACT=0 --defsym Q8_RTSEL=1 $$d/matmul.s -o $$d/matmul.o; \
	$(A64_OBJCOPY) $(KT_GLOBALS) $$d/matmul.o $$d/matmul_t.o; \
	$(A64_LD) $(A64_P1_LDFLAGS) $(subst @MM@,$$d/matmul.o,$(A64_P1_TMPL)) -o $$d/asm-llm; \
	for k in $(RT_KERNELS); do \
		$(MAKE) --no-print-directory $(A64_RDIR)/kt_sel-$$k.o; \
		$(A64_LD) $(A64_LDFLAGS) $(A64_BUILD)/kt_a64.o $(A64_RDIR)/kt_sel-$$k.o $(A64_BUILD)/syscalls.o \
			$(A64_BUILD)/math.o $$d/matmul_t.o -o $$d/kt_a64-$$k; done; \
	echo "== planted: il16sdot only, kernel level (must FAIL for rt-il16sdot only)"; \
	for k in $(RT_KERNELS); do \
		if $(PYTHON) $(FAST_PY) --exact-kt $(A64_KT) --var-dir $(A64_VDIR) --variants "2 19" \
			--tuned "rt-$$k:5:$$d/kt_a64-$$k" --a64-run "$(A64_RUN)" --golden $(GOLDEN) > $$d/kt-$$k.log 2>&1; \
		then r=pass; else r=fail; fi; echo "   kernel test rt-$$k: $$r"; \
		if [ $$k = il16sdot ]; then [ $$r = fail ]; else [ $$r = pass ]; fi; done; \
	echo "== planted: e2e (must FAIL for --kernel il16sdot only)"; \
	if $(PYTHON) $(RT_SEL_PY) e2e --rt $$d/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --rt-args="--no-q4k-batch --midr $(PLANT_MIDR_IL4)" --kernels "$(RT_KERNELS)" \
		--run "$(A64_RUN)" --golden $(GOLDEN_E2E) --filter '$(if $(E2E),$(E2E),^tdet-)' --timeout $(E2E_TIMEOUT) \
		$(if $(E2E_JOBS),-j $(E2E_JOBS)) > $$d/e2e.log 2>&1; then echo "   e2e passed (wrong)"; exit 1; fi; \
	grep '^PASS\|^FAIL' $$d/e2e.log | sed 's/^/   /'; \
	test "$$(grep -c '^FAIL' $$d/e2e.log)" = 1; grep -q '^FAIL .*--kernel il16sdot' $$d/e2e.log; \
	echo "test-rt-plant-a64: the planted il16sdot bug is caught by both tests, the other kernels pass"

# --- 7a. Q4 weights (.asmbin v3: Q4_0, Q4_K; q4.inc, q4il.inc) ----------------
# The exact Q4 kernels and the loader are covered by the golden suites above:
# test-kernels-a64 (groups quantize_x_q4, dequant_row_q4_0, matmul_q4_0_range,
# matmul_q4k_range) and test-e2e-a64 (cases q4-*, tdet-q4-*, err-q4-*); the
# fast build against exact by test-fast-e2e-a64 (same cases). Here:
#   test-q4-kernels-a64  fast Q4 kernels (plain, and q4r1 / q4il of the
#                        run-time selection build) on the golden Q4 inputs
#                        and on random matrices: identical bytes, row
#                        independence, derived bound vs exact
#   test-q4-e2e-a64      the Q4 e2e cases with --q4-kernel <each>, without
#                        and with the NUMA copy, identical to the V19 engine;
#                        the worker's Q4 group with --q4-kernel q4il
#   test-q4-rss-a64      one copy of the Q4 matrices, whatever the kernel
#   test-q4-plant-a64    planted bugs in the exact Q4_K kernel, the q4il
#                        kernel and the Q4_K repack are each caught
Q4_PY         := $(A64_DIR)/tests/fast_q4_kernels.py
Q4_E2E_FILTER ?= ^q4-|^tdet-q4
Q4_KT_FAST    := --kt plain-v19:$(A64_VDIR)/kt_a64-v19 --kt plain-v2:$(A64_VDIR)/kt_a64-v2 \
                 $(foreach k,$(Q4_KERNELS),--kt rt-$(k):$(A64_RDIR)/kt_a64-$(k))
$(A64_BUILD)/main.o: $(A64_DIR)/guess_rows.inc $(A64_DIR)/files_read.inc $(A64_DIR)/prove.inc $(A64_DIR)/request.inc $(A64_DIR)/request_rec.inc $(SHARED_DIR)/prove_rules.inc $(SHARED_DIR)/request_rules.inc $(SHARED_DIR)/kept_rules.inc
$(A64_BUILD)/guess.o $(A64_BUILD)/guess_test.o $(A64_BUILD)/main.o: $(A64_DIR)/guess.inc $(SHARED_DIR)/guess_rules.inc
$(A64_BUILD)/test_guess: $(A64_BUILD)/guess_test.o $(A64_BUILD)/guess.o $(A64_BUILD)/syscalls.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

# Structured output on ARM: aarch64/jgram.s against scripts/jgram_ref.py
A64_JGRAM_TEST := $(A64_BUILD)/jgram_test
$(A64_JGRAM_TEST): $(A64_BUILD)/jgram_test.o $(A64_BUILD)/jgram.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_BUILD)/jgram_steps.o: $(A64_DIR)/jgram.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) --defsym MAX_STEPS=1000 --defsym MAX_REFS=0x7FFFFFFF $< -o $@
$(A64_JGRAM_TEST)_steps: $(A64_BUILD)/jgram_test.o $(A64_BUILD)/jgram_steps.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

JGRAM_GUARDED = $(PYTHON) scripts/fuzz_jgram.py --bin $(1) --run "$(2)" --compile-ms 5000 --rss-mb 4000 $(FUZZ_ARGS) && \
	$(PYTHON) scripts/test_jgram.py --bin $(1) --run "$(2)" --patterns 100 --deep 100 && $(PYTHON) scripts/test_jgram.py --bin $(1) --run "$(2)" --tools 60
$(A64_BUILD)/jgram_guard.o: $(A64_DIR)/jgram.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) --defsym JG_GUARD=1 $< -o $@
$(A64_JGRAM_TEST)_guard: $(A64_BUILD)/jgram_test.o $(A64_BUILD)/jgram_guard.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@
.PHONY: test-jgram-guard-a64
test-jgram-guard-a64: $(A64_JGRAM_TEST)_guard
	$(call JGRAM_GUARDED,$<,$(A64_RUN))

.PHONY: test-jgram-a64
test-jgram-a64: $(A64_JGRAM_TEST) $(A64_JGRAM_TEST)_steps
	$(PYTHON) scripts/test_jgram.py --bin $(A64_JGRAM_TEST) --run "$(A64_RUN)"
	$(PYTHON) scripts/test_jgram.py --few-steps --bin $(A64_JGRAM_TEST)_steps --run "$(A64_RUN)"
	$(PYTHON) scripts/test_jgram_growth.py --bin $(A64_JGRAM_TEST) --run "$(A64_RUN)"

.PHONY: fuzz-jgram-a64
fuzz-jgram-a64: $(A64_JGRAM_TEST)
	$(PYTHON) scripts/fuzz_jgram.py --bin $(A64_JGRAM_TEST) --run "$(A64_RUN)" \
		$(if $(FUZZ_VOCAB),--vocab-from $(FUZZ_VOCAB)) $(FUZZ_ARGS)

.PHONY: test-q4-a64 test-q4-kernels-a64 test-q4-e2e-a64 test-q4-rss-a64 test-q4-plant-a64

test-q4-kernels-a64: $(A64_KT) $(A64_VDIR)/kt_a64-v19 $(A64_VDIR)/kt_a64-v2 \
                     $(foreach k,$(Q4_KERNELS),$(A64_RDIR)/kt_a64-$(k)) $(GOLDEN_DEP)
	$(PYTHON) $(Q4_PY) --exact-kt $(A64_KT) $(Q4_KT_FAST) --a64-run "$(A64_RUN)" --golden $(GOLDEN)

test-q4-e2e-a64: $(A64_RDIR)/asm-llm $(A64_VDIR)/asm-llm-v19 $(GOLDEN_E2E_DEP)
	$(PYTHON) $(RT_SEL_PY) e2e --rt $(A64_RDIR)/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --rt-args="--no-q4k-batch" \
		--kernels "$(foreach k,$(Q4_KERNELS),q4:$(k))" --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter '$(if $(E2E),$(E2E),$(Q4_E2E_FILTER))' --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))
	$(PYTHON) $(RT_SEL_PY) e2e --rt $(A64_RDIR)/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --rt-args="--numa-interleave=1 --no-q4k-batch" \
		--kernels "$(foreach k,$(Q4_KERNELS),q4:$(k))" --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter '$(if $(E2E),$(E2E),$(Q4_E2E_FILTER))' --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --bin $(A64_RDIR)/asm-llm --models $(GOLDEN_E2E)/models \
		--run "$(A64_RUN)" --group q4 --engine-args "--q4-kernel q4il --kernel il16sdot"

# Version 4 header (upstream's Q4 layout) against the version 3 Q4 fixtures,
# and the refusal of a non-zero output head offset (tests/q4_v4.py)
.PHONY: test-q4-v4-a64
test-q4-v4-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET)
	$(PYTHON) $(A64_DIR)/tests/q4_v4.py --models $(GOLDEN_E2E)/models --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET)

# q4kb (prompt chunks x Q4_K with i8mm, aarch64/q4kb.inc) byte for byte against
# the Python reference of its arithmetic (kt_q4kb driver on the fast build's
# matmul.o; needs i8mm: qemu -cpu max or Graviton3 and later).
A64_KTQ4KB := $(A64_BUILD)/kt_q4kb
$(A64_BUILD)/kt_q4kb.o: $(A64_DIR)/tests/kt_q4kb.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@
$(A64_KTQ4KB): $(A64_BUILD)/kt_q4kb.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_FDIR)/matmul.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@
.PHONY: test-q4kb-a64
test-q4kb-a64: $(A64_KTQ4KB)
	$(PYTHON) $(A64_DIR)/tests/q4kb_test.py --bin $(A64_KTQ4KB) --run "$(A64_RUN)"

# q4kp / q4kq (the same with sdot, on the file layout / the q4il copy) and
# q4kpm (smmla on the file layout):
# the same reference, and on a CPU without i8mm (Graviton2 / Neoverse N1).
A64_KTQ4KP := $(A64_BUILD)/kt_q4kp
A64_KTQ4KQ := $(A64_BUILD)/kt_q4kq
A64_KTQ4KPM := $(A64_BUILD)/kt_q4kpm
A64_RUN_N1 ?= $(if $(A64_RUN),qemu-aarch64 -cpu neoverse-n1,)
$(A64_BUILD)/kt_q4kp.o: $(A64_DIR)/tests/kt_q4kp.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@
$(A64_KTQ4KP): $(A64_BUILD)/kt_q4kp.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_FDIR)/matmul.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@
$(A64_BUILD)/kt_q4kq.o: $(A64_DIR)/tests/kt_q4kq.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@
$(A64_KTQ4KQ): $(A64_BUILD)/kt_q4kq.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_FDIR)/matmul.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@
$(A64_BUILD)/kt_q4kpm.o: $(A64_DIR)/tests/kt_q4kpm.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@
$(A64_KTQ4KPM): $(A64_BUILD)/kt_q4kpm.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_FDIR)/matmul.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@
.PHONY: test-q4kp-a64
test-q4kp-a64: $(A64_KTQ4KP) $(A64_KTQ4KQ) $(A64_KTQ4KPM)
	$(PYTHON) $(A64_DIR)/tests/q4kb_test.py --bin $(A64_KTQ4KPM) --run "$(A64_RUN)"
	$(PYTHON) $(A64_DIR)/tests/q4kb_test.py --sdot --bin $(A64_KTQ4KP) --run "$(A64_RUN)"
	$(PYTHON) $(A64_DIR)/tests/q4kb_test.py --sdot --bin $(A64_KTQ4KQ) --run "$(A64_RUN)"
	$(if $(A64_RUN_N1),$(PYTHON) $(A64_DIR)/tests/q4kb_test.py --sdot --bin $(A64_KTQ4KP) --run "$(A64_RUN_N1)")
	$(if $(A64_RUN_N1),$(PYTHON) $(A64_DIR)/tests/q4kb_test.py --sdot --bin $(A64_KTQ4KQ) --run "$(A64_RUN_N1)")

test-q4-a64: test-q4-kernels-a64 test-q4-e2e-a64 test-q4-rss-a64 test-q4-v4-a64 test-q4kb-a64 test-q4kp-a64

# Planted bugs, each in a copy of the sources (build/a64/q4plant/<name>):
#   exact-q4k   exact Q4_K kernel adds the min term instead of subtracting it:
#               the golden kernel test must fail for matmul_q4k_range only and
#               the exact e2e run for a Q4_K model only
#   q4il        q4il kernel: one code vector meets the wrong activations: the
#               fast Q4 kernel test must fail for rt-q4il only, the e2e run
#               for --q4-kernel q4il and for the choice on a Neoverse V2
#               (--midr: q4il, on whatever chip this runs), not for q4r1
#   q4k-repack  Q4_K repack takes a min's high bits from the wrong place: as
#               q4il, visible only through Q4_K matrices
Q4_PLANT_X_OLD  := fsub    s16, s16, s17
Q4_PLANT_X_NEW  := fadd    s16, s16, s17
Q4_PLANT_IL_OLD := Q4IV    80, 1, 3, 1
Q4_PLANT_IL_NEW := Q4IV    80, 1, 3, 2
Q4_PLANT_RP_OLD := ubfx    w11, w20, \#18, \#2
Q4_PLANT_RP_NEW := ubfx    w11, w20, \#16, \#2
Q4_PLANT_SRCS   := matmul.s q8il.inc q8sel.inc q4.inc q4il.inc
test-q4-plant-a64: $(A64_BUILD)/kt_a64.o $(A64_COMMON_OBJS) $(A64_KT) $(A64_TESTMATH) $(A64_VDIR)/kt_a64-v19 \
                   $(A64_VDIR)/kt_a64-v2 $(A64_VDIR)/asm-llm-v19 $(foreach k,$(Q4_KERNELS),$(A64_RDIR)/kt_selq4-$(k).o) \
                   $(GOLDEN_DEP) $(GOLDEN_E2E_DEP)
	@set -e; d=$(A64_BUILD)/q4plant/exact-q4k; rm -rf $(A64_BUILD)/q4plant; mkdir -p $$d; \
	for f in $(Q4_PLANT_SRCS); do cp $(A64_DIR)/$$f $$d/; done; \
	test "$$(grep -c '$(Q4_PLANT_X_OLD)' $(A64_DIR)/q4.inc)" = 1; \
	sed 's/$(Q4_PLANT_X_OLD)/$(Q4_PLANT_X_NEW)/' $(A64_DIR)/q4.inc > $$d/q4.inc; \
	$(A64_AS) -I$$d $(A64_ASFLAGS) --defsym A64_EXACT=1 $$d/matmul.s -o $$d/matmul.o; \
	$(A64_OBJCOPY) $(KT_GLOBALS) $$d/matmul.o $$d/matmul_t.o; \
	$(A64_LD) $(A64_LDFLAGS) $(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $$d/matmul_t.o -o $$d/kt_a64; \
	$(A64_LD) $(A64_P1_LDFLAGS) $(subst @MM@,$$d/matmul.o,$(A64_P1_TMPL)) -o $$d/asm-llm; \
	echo "== planted: exact Q4_K kernel (golden kernel test must FAIL for matmul_q4k_range only)"; \
	if $(PYTHON) $(A64_DIR)/tests/cmp_golden.py --a64 $$d/kt_a64 --a64-run "$(A64_RUN)" --golden $(GOLDEN) \
		--kernel matmul_q4k_range > $$d/kt-q4k.log 2>&1; then echo "   matmul_q4k_range passed (wrong)"; exit 1; fi; \
	echo "   matmul_q4k_range: fail"; \
	$(PYTHON) $(A64_DIR)/tests/cmp_golden.py --a64 $$d/kt_a64 --a64-run "$(A64_RUN)" --golden $(GOLDEN) \
		--kernel matmul_q4_0_range,matmul_q8_0_range,dequant_row_q4_0,quantize_x_q4 > $$d/kt-other.log 2>&1; \
	echo "   matmul_q4_0_range, matmul_q8_0_range, dequant_row_q4_0, quantize_x_q4: pass"; \
	echo "== planted: exact e2e (must FAIL on the Q4_K models only)"; \
	if $(PYTHON) $(E2E_PY) compare --bin $$d/asm-llm --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter '^q4-q1-q4k-dump-logits$$' --timeout $(E2E_TIMEOUT) > $$d/e2e-q4k.log 2>&1; then \
		echo "   Q4_K case passed (wrong)"; exit 1; fi; \
	echo "   q4-q1-q4k-dump-logits: fail"; \
	$(PYTHON) $(E2E_PY) compare --bin $$d/asm-llm --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter '^q4-q2-q40-dump-logits$$|^s1-v2-dump-logits$$' --timeout $(E2E_TIMEOUT) > $$d/e2e-other.log 2>&1; \
	echo "   q4-q2-q40-dump-logits, s1-v2-dump-logits: pass"
	@set -e; for b in q4il q4k-repack; do d=$(A64_BUILD)/q4plant/$$b; mkdir -p $$d; \
	for f in $(Q4_PLANT_SRCS); do cp $(A64_DIR)/$$f $$d/; done; \
	if [ $$b = q4il ]; then \
		test "$$(grep -c '$(Q4_PLANT_IL_OLD)' $(A64_DIR)/q4il.inc)" = 1; \
		sed 's/$(Q4_PLANT_IL_OLD)/$(Q4_PLANT_IL_NEW)/' $(A64_DIR)/q4il.inc > $$d/q4il.inc; \
		bad="q4_0 q4_k"; kf='^tdet-q4-q2-q40-greedy-t[13]$$|^tdet-q4-q1-q4k-greedy-t[13]$$'; \
	else \
		test "$$(grep -c '$(Q4_PLANT_RP_OLD)' $(A64_DIR)/q4il.inc)" = 1; \
		sed 's/$(Q4_PLANT_RP_OLD)/$(Q4_PLANT_RP_NEW)/' $(A64_DIR)/q4il.inc > $$d/q4il.inc; \
		bad="q4_k"; kf='^tdet-q4-q1-q4k-greedy-t[13]$$'; \
	fi; \
	! cmp -s $(A64_DIR)/q4il.inc $$d/q4il.inc; \
	$(A64_AS) -I$$d $(A64_ASFLAGS) --defsym A64_EXACT=0 --defsym Q8_RTSEL=1 $$d/matmul.s -o $$d/matmul.o; \
	$(A64_OBJCOPY) $(KT_GLOBALS) $$d/matmul.o $$d/matmul_t.o; \
	$(A64_LD) $(A64_P1_LDFLAGS) $(subst @MM@,$$d/matmul.o,$(A64_P1_TMPL)) -o $$d/asm-llm; \
	for k in $(Q4_KERNELS); do \
		$(A64_LD) $(A64_LDFLAGS) $(A64_BUILD)/kt_a64.o $(A64_RDIR)/kt_selq4-$$k.o $(A64_BUILD)/syscalls.o \
			$(A64_BUILD)/math.o $$d/matmul_t.o -o $$d/kt_a64-$$k; done; \
	echo "== planted: $$b, kernel level (must FAIL for rt-q4il only)"; \
	for k in $(Q4_KERNELS); do \
		if $(PYTHON) $(Q4_PY) --exact-kt $(A64_KT) --kt plain-v19:$(A64_VDIR)/kt_a64-v19 --kt rt-$$k:$$d/kt_a64-$$k \
			--a64-run "$(A64_RUN)" --golden $(GOLDEN) > $$d/kt-$$k.log 2>&1; then r=pass; else r=fail; fi; \
		echo "   fast Q4 kernel test rt-$$k: $$r"; \
		if [ $$k = q4il ]; then [ $$r = fail ]; else [ $$r = pass ]; fi; done; \
	echo "== planted: $$b, e2e (must FAIL for --q4-kernel q4il and for the choice on a Neoverse V2, q4il)"; \
	if $(PYTHON) $(RT_SEL_PY) e2e --rt $$d/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --rt-args="--no-q4k-batch --midr $(PLANT_MIDR_Q4IL)" --kernels "q4:q4r1 q4:q4il" \
		--run "$(A64_RUN)" --golden $(GOLDEN_E2E) --filter "$$kf" --timeout $(E2E_TIMEOUT) \
		$(if $(E2E_JOBS),-j $(E2E_JOBS)) > $$d/e2e.log 2>&1; then echo "   e2e passed (wrong)"; exit 1; fi; \
	grep '^PASS\|^FAIL' $$d/e2e.log | sed 's/^/   /'; \
	test "$$(grep -c '^FAIL' $$d/e2e.log)" = 2; grep -q '^FAIL .*--q4-kernel q4il' $$d/e2e.log; \
	grep -q '^PASS .*--q4-kernel q4r1' $$d/e2e.log; \
	done; \
	echo "test-q4-plant-a64: every planted Q4 bug is caught by the kernel test and the e2e test of its kernel only"

# NUMA weight copy (q8sel.inc q8_numa_init, q8il.inc q8_register): forced on
# under qemu (set_mempolicy fails there with ENOSYS; the copy is still made).
# rt_sel.py numa: copy made or not per option / node list, set_mempolicy calls,
# rejection by other builds; then the e2e matrix with --numa-interleave=1 for
# every kernel against V19.
.PHONY: test-numa-a64
.PHONY: test-numa-sel-a64
test-numa-sel-a64: $(A64_RDIR)/asm-llm $(A64_EXACT_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(RT_SEL_PY) numa --rt $(A64_RDIR)/asm-llm --exact $(A64_EXACT_TARGET) \
		--model $(GOLDEN_E2E)/models/synth-s1-v2.asmbin --run "$(A64_RUN)"
test-numa-a64: test-numa-sel-a64 $(A64_VDIR)/asm-llm-v19
	$(PYTHON) $(RT_SEL_PY) e2e --rt $(A64_RDIR)/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --rt-args="--numa-interleave=1 --no-q4k-batch" \
		--kernels "$(RT_KERNELS)" --run "$(A64_RUN)" --golden $(GOLDEN_E2E) --filter "$(E2E)" \
		--timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

# A model file larger than 4 GiB (tests/bigfile_test.py): sparse copy of
# synth-s1-v2 with the embedding straddling 2^32 and the layers above it; every
# engine / kernel / NUMA copy must print the same bytes as on the original, and
# the file cut short must be rejected. Needs ~4.3 GB of apparent file size
# (about 21 MB on disk on a file system with sparse files).
.PHONY: test-bigfile
test-bigfile: $(A64_EXACT_TARGET) $(A64_RDIR)/asm-llm $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET)) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(A64_DIR)/tests/bigfile_test.py --src $(GOLDEN_E2E)/models/synth-s1-v2.asmbin --dir $(BUILD)/bigfile \
		$(if $(filter x86_64,$(HOST_ARCH)),--bin "x86=$(TARGET)") \
		--bin "a64-exact=$(A64_EXACT_TARGET)|$(A64_RUN)" \
		$(foreach k,$(RT_KERNELS),--bin "a64-rt=$(A64_RDIR)/asm-llm|$(A64_RUN)|--kernel $(k)") \
		--bin "a64-rt=$(A64_RDIR)/asm-llm|$(A64_RUN)|--numa-interleave=1"

# One copy of the weights whatever the kernel (loader.s):
# tests/rss_test.py on a model with large layers (gen_synth_model.py --shapes
# rss, python3 + numpy; made on x86 and shipped in the golden-pack tarball).
GOLDEN_RSS ?= $(BUILD)/golden-rss
RSS_DEP    := $(if $(and $(filter-out x86_64,$(HOST_ARCH)),$(wildcard $(GOLDEN_RSS)/models.json)),,$(GOLDEN_RSS)/models.json)
.PHONY: test-rss-a64 rss-model
$(GOLDEN_RSS)/models.json: $(SYNTH_PY)
	$(PYTHON) $(SYNTH_PY) --out $(GOLDEN_RSS) --shapes rss --fp16-only

rss-model: $(GOLDEN_RSS)/models.json

test-rss-a64: $(A64_RDIR)/asm-llm $(RSS_DEP)
	$(PYTHON) $(A64_DIR)/tests/rss_test.py --bin $(A64_RDIR)/asm-llm \
		--model $(GOLDEN_RSS)/synth-rss-v2.asmbin --run "$(A64_RUN)"

# The same for a model with Q4_K layers and a Q4_0 embedding (q4il).
test-q4-rss-a64: $(A64_RDIR)/asm-llm $(RSS_DEP)
	$(PYTHON) $(A64_DIR)/tests/rss_test.py --bin $(A64_RDIR)/asm-llm \
		--model $(GOLDEN_RSS)/synth-rss-q4k.asmbin --q4 --run "$(A64_RUN)"

# Each mutant of matmul.s must make the fast tests fail.
test-fast-bugs-a64: $(A64_KT) $(A64_EXACT_TARGET) $(A64_BUILD)/kt_a64.o $(A64_COMMON_OBJS) $(GOLDEN_DEP) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(BUGS_PY) --src $(A64_DIR)/matmul.s --out $(A64_BUILD)/bugs --as "$(A64_AS) $(A64_ASFLAGS)" \
		--ld "$(A64_LD)" --objcopy "$(A64_OBJCOPY) $(KT_GLOBALS)" --kt-objs "$(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o" \
		--llm-objs "$(A64_COMMON_OBJS)" --llm-ldflags "$(A64_P1_LDFLAGS)" --exact-kt $(A64_KT) \
		--exact $(A64_EXACT_TARGET) --a64-run "$(A64_RUN)" --golden $(GOLDEN) --golden-e2e $(GOLDEN_E2E) \
		--timeout $(E2E_TIMEOUT)

# Everything: exact golden tests + fast-mode tests.
test-a64-modes: test-kernels-a64 test-e2e-a64 test-fast-a64

# --- 7b. Native runs on an aarch64 host from x86-made goldens ---------------
# x86:      make golden-pack   -> build/golden-a64.tar.gz: kernel goldens
#           (golden/), e2e recordings + synthetic models (golden-e2e/), the
#           RSS-test model (golden-rss/), the Qwen3.5 recordings + models
#           (golden-q35/): everything the a64 suites read.
# aarch64:  make test-a64-native GOLDEN=build/golden-a64.tar.gz [NATIVE_SUITES="e2e rt"]
#           unpacks it to build/golden-native/ and runs every a64 suite
#           (scripts/test_a64_native.sh: one PASS / FAIL / SKIP line each,
#           logs in build/native-logs/, exit 1 on any failure). Nothing is
#           recorded; qemu-only checks print SKIP.
GOLDEN_PACK   := $(BUILD)/golden-a64.tar.gz
NATIVE_SUITES ?=
.PHONY: golden-pack test-a64-native
golden-pack: $(GOLDEN)/MANIFEST.json $(GOLDEN_E2E)/MANIFEST.json $(GOLDEN_RSS)/models.json $(GOLDEN_Q35)/MANIFEST.json
	@test "$(HOST_ARCH)" = x86_64 || { echo "golden-pack records with the x86 binary: x86_64 host only"; exit 1; }
	rm -rf $(BUILD)/golden-pack && mkdir -p $(BUILD)/golden-pack
	ln -s $(abspath $(GOLDEN)) $(BUILD)/golden-pack/golden
	ln -s $(abspath $(GOLDEN_E2E)) $(BUILD)/golden-pack/golden-e2e
	ln -s $(abspath $(GOLDEN_RSS)) $(BUILD)/golden-pack/golden-rss
	ln -s $(abspath $(GOLDEN_Q35)) $(BUILD)/golden-pack/golden-q35
	tar czhf $(GOLDEN_PACK) -C $(BUILD)/golden-pack golden golden-e2e golden-rss golden-q35
	@ls -la $(GOLDEN_PACK)

test-a64-native:
	@case "$(GOLDEN)" in *.tar.gz|*.tgz) ;; *) echo "usage: make test-a64-native GOLDEN=<golden-a64.tar.gz from make golden-pack on x86>"; exit 2;; esac
	MAKE="$(MAKE)" GO="$(GO)" sh scripts/test_a64_native.sh $(GOLDEN) $(NATIVE_SUITES)

print-%:
	@echo '$($*)'

# --- 8. Worker mode, benchmark, HTTP front end, container images --------------
# Synthetic models for the worker and server tests: the e2e recordings' copy
# when present, otherwise generated into build/synth (python3 + numpy).
SYNTH_DIR     := $(BUILD)/synth
WORKER_MODELS ?= $(if $(wildcard $(GOLDEN_E2E)/models/synth-s1-v2.asmbin),$(GOLDEN_E2E)/models,$(SYNTH_DIR))
WORKER_ARGS   ?=
WORKER_DEP    := $(if $(filter $(SYNTH_DIR),$(WORKER_MODELS)),$(SYNTH_DIR)/models.json)

.PHONY: tie test-attest synth-models test-worker-a64 test-worker-x86 test-slots-a64 test-slots-x86 test-spec-a64 test-spec-x86 bench-a64 server test-server \
        test-server-x86 test-server-arch-a64 test-server-arch-x86 \
        image-eval image-server image-test

$(SYNTH_DIR)/models.json: $(SYNTH_PY)
	$(PYTHON) $(SYNTH_PY) --out $(SYNTH_DIR)

synth-models: $(SYNTH_DIR)/models.json

# Worker protocol tests (aarch64/tests/worker_test.py, python3 stdlib):
# WORKER_ARGS="--group cancel,fuzz --fuzz-iters 2000" etc.
test-worker-a64: $(WORKER_BIN) $(WORKER_DEP)
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --bin $(WORKER_BIN) --models $(WORKER_MODELS) \
		--run "$(A64_RUN)" $(WORKER_ARGS)

# Batched decode (fast build): --batch B against single runs, chunked prompt
# reading against one token at a time (aarch64/DESIGN.md, "Batched decode"),
# per Q8 and Q4 kernel and in the exact build.
test-batch-a64: $(A64_FAST_TARGET) $(A64_EXACT_TARGET) $(WORKER_DEP)
	$(PYTHON) $(A64_DIR)/tests/batch_test.py --bin $(A64_FAST_TARGET) --exact $(A64_EXACT_TARGET) --models $(WORKER_MODELS) \
		$(if $(wildcard $(GOLDEN_Q35)/models/synth-q2-v3.asmbin),--models35 $(GOLDEN_Q35)/models) --run "$(A64_RUN)"

# Worker slots (--slots): requests side by side against one at a time, in the fast build with il8mmla
# (every group, i8mm CPUs), and in the default binary's --exact and --fast with the kernel it picks.
test-slots-a64: $(A64_FAST_TARGET) $(A64_DUAL_TARGET) $(WORKER_DEP)
	$(PYTHON) $(A64_DIR)/tests/slots_test.py --bin $(A64_FAST_TARGET) --models $(WORKER_MODELS) \
		$(if $(wildcard $(GOLDEN_Q35)/models/synth-q1-v3.asmbin),--q35-models $(GOLDEN_Q35)/models) --run "$(A64_RUN)"
	for m in --exact --fast --fast-prompt; do \
		$(PYTHON) $(A64_DIR)/tests/slots_test.py --bin $(A64_DUAL_TARGET) --kernel "" --engine-args=$$m \
			--group equal,cancel,unsupported,exclusive,decide --models $(WORKER_MODELS) --run "$(A64_RUN)" || exit 1; done

# How long a row is, once: the engine's rows (shared/row_sizes.inc), the rows of a file that become them (shared/gguf_rows.inc) and the
# blocks that are searched for an infinity (shared/finite_rules.inc) against the types of shared/model_rules.inc. The loader doesn't
# assemble where two of them differ, so every build is this test; here it is assembled by itself
.PHONY: test-row-sizes
test-row-sizes: $(if $(filter x86_64,$(HOST_ARCH)),$(BUILD)/gguf.o $(Q35_BUILD)/gguf.o,$(A64_BUILD)/gguf.o)
	@echo "$@: ok, every row has one size"

# Nothing of one request gets into another, on every small model there is: requests at the same time, one after the other
# and cancelled ones, each against itself alone (tests/exact/together_test.py). This machine's engine; TOGETHER_OPTS="--only 'granite*'"
.PHONY: test-together
TOGETHER_OPTS ?=
test-together: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_DUAL_TARGET))
	$(PYTHON) tests/exact/together_test.py $(if $(filter x86_64,$(HOST_ARCH)),--bin $(TARGET) --bin35 $(Q35_TARGET),--bin $(A64_DUAL_TARGET)) $(TOGETHER_OPTS)

# Prompts on the command line, read in pieces by the engine without a worker; test-merge runs the first of the models
.PHONY: test-command-line
test-command-line: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_DUAL_TARGET))
	$(PYTHON) tests/exact/command_line_test.py $(if $(filter x86_64,$(HOST_ARCH)),--bin $(TARGET) --bin35 $(Q35_TARGET),--bin $(A64_DUAL_TARGET)) $(COMMAND_LINE_OPTS)

# The ARM64 engine isn't made with a prompt's chunk that its buffers have no room for (TFB_PF)
.PHONY: test-chunk-size
test-chunk-size:
	sh scripts/test_chunk_size.sh $(A64_PREFIX)as
# Prompts of exactly the context and of more, on every way into the engine (frames of all kinds, one slot and four, --batch)
.PHONY: test-length-a64 test-length-x86
test-length-a64: $(A64_DUAL_TARGET) $(WORKER_DEP)
	for m in --exact --fast; do \
		$(PYTHON) $(A64_DIR)/tests/length_test.py --bin $(A64_DUAL_TARGET) --engine-args=$$m --batch --models $(WORKER_MODELS) --run "$(A64_RUN)" || exit 1; done
test-length-x86: $(TARGET) $(WORKER_DEP)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/length_test.py --bin $(TARGET) --models $(WORKER_MODELS) --run "$(X86_RUN)"

# Worker slots on the x86 engine (default build; x86_64 host); the Qwen3.5
# build is checked to keep one slot when the Qwen3.5 fixtures exist, and
# REAL_MODEL=<Qwen3 Q8_0 .asmbin> adds a real model.
test-slots-x86: $(TARGET) $(WORKER_DEP) $(if $(wildcard $(GOLDEN_Q35)/models/synth-q1-v3.asmbin),$(Q35_TARGET))
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/slots_test.py --bin $(TARGET) --kernel "" --models $(WORKER_MODELS) \
		$(if $(wildcard $(GOLDEN_Q35)/models/synth-q1-v3.asmbin),--q35-bin $(Q35_TARGET) --q35-models $(GOLDEN_Q35)/models) \
		$(if $(REAL_MODEL),--real-model $(abspath $(REAL_MODEL))) --run "$(X86_RUN)"

# Speculative decoding (SPEC frames, aarch64/DESIGN.md "Speculative
# decoding"): greedy generation verifying a draft's tokens against the target
# alone, token ids and stop reasons. Drafts: the target itself with every
# third draft changed (verify passes end at every place), the target itself
# (every draft kept), another model of the vocabulary (none kept), and a
# p_min. The Qwen3.5 fixtures (DeltaNet state rollback) when present.
SPEC_PY     = $(PYTHON) $(A64_DIR)/tests/spec_test.py --threads 2 --max 40 -k 6 \
              --prompt "Explain how a CPU cache works." --prompt "List five uses of copper."
SPEC_MODELS = synth-s1-v2 synth-q1-q4k synth-q1-mixk synth-q2-q40
define spec_run
	for m in $(SPEC_MODELS); do for a in $(2); do \
		$(SPEC_PY) --engine $(1) --run "$(3)" --engine-args="$$a" --target $(WORKER_MODELS)/$$m.asmbin \
			--draft $(WORKER_MODELS)/$$m.asmbin --perturb 3 || exit 1; done; done
	$(SPEC_PY) --engine $(1) --run "$(3)" --target $(WORKER_MODELS)/synth-s1-v2.asmbin --draft $(WORKER_MODELS)/synth-s1-v2.asmbin
	$(SPEC_PY) --engine $(1) --run "$(3)" --target $(WORKER_MODELS)/synth-s1-v2.asmbin --draft $(WORKER_MODELS)/synth-s3-v2.asmbin
	$(SPEC_PY) --engine $(1) --run "$(3)" --target $(WORKER_MODELS)/synth-q1-q4k.asmbin --draft $(WORKER_MODELS)/synth-q1-q4k.asmbin \
		--perturb 4 --pmin 0.5
endef
test-spec-a64: $(A64_TARGET) $(WORKER_DEP)
	$(call spec_run,$(A64_TARGET),--exact --fast,$(A64_RUN))
	$(if $(wildcard $(GOLDEN_Q35)/models/synth-q2-v3.asmbin),for m in synth-q1-v3 synth-q3-v3 synth-q6-v3-q40; do \
		for p in 0 3; do $(SPEC_PY) --engine $(A64_TARGET) --run "$(A64_RUN)" --target $(GOLDEN_Q35)/models/$$m.asmbin \
			--draft $(GOLDEN_Q35)/models/$$m.asmbin --perturb $$p || exit 1; done; done)

test-spec-x86: $(TARGET) $(WORKER_DEP)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(call spec_run,$(TARGET),"" $(if $(shell grep -m1 -o avx512_vnni /proc/cpuinfo 2>/dev/null),--fast),$(X86_RUN))

# Guess-ahead (docs/USAGE.md): the guesser against its reference, then an engine's frames with --guess N and auto against
# those without, in both modes
.PHONY: test-guess-x86 test-guess-a64
GUESS_PY = $(PYTHON) tests/guess/test_engine.py --models $(WORKER_MODELS)
# Files whose passes with guesses are built in another way: gpt-oss, Gemma 4 (its experts, a Q4_K_M file's mix), and those with layers
# whose state goes back from a copy: Mamba-2's (Nemotron, Granite 4.0-H) and Qwen3.5's
GUESS_DIR := $(BUILD)/guess-files
MOE_DIR ?= $(BUILD)/moe
$(GUESS_DIR)/stamp: $(foreach t,gptoss gemma nemotron granite,$(A64_DIR)/tests/$(t)_test.py) $(A64_DIR)/tests/gen_gguf.py
	for t in gptoss gemma nemotron granite; do $(PYTHON) $(A64_DIR)/tests/$${t}_test.py --out $(GUESS_DIR)/$$t --only none || exit 1; done
	touch $@
# GUESS_MORE: ENGINE RUN GGUF-FILES (GUESSES)
GUESS_MORE = for f in $(3); do for m in --exact --fast --fast-native; do $(PYTHON) tests/guess/test_engine.py --bin $(1) --run "$(2)" --models $$(dirname $$f) \
	--only $$(basename $$f) --engine-args=$$m --at $(or $(5),1,4) --ctx 512 --guess $(or $(4),$(GUESSES)) || exit 1; done; done
GUESSES := 1,15,auto
# where each of several requests has its own state (and its own record of the layer): from the first beside another to a full pass
GUESS_AT := 1,2,4,16
# a file whose own guessing layer is often right, and often not: with so many of its guesses, and where the text has none
GUESSES_LAYER := auto+1,auto+3,4+2
# Qwen4 has more in its state: its text's guesses too, and an engine that keeps no copy of that part has to show in the answers
GUESSES_QWEN4 := $(GUESSES),$(GUESSES_LAYER)
GUESS_QWEN4 = $(TABLED_DIR)/synth-q4-layer.gguf
# where an engine can't give each token of a pass the list of cells that Qwen4's indexer picks for it (x86-64 without VNNI, three query heads
# for a key's), it has to run one token at a time.  GUESS_CELLS: ENGINE RUN KERNEL-SWITCHES
GUESS_CELLS = for m in --exact --fast; do for k in '' $(3); do $(PYTHON) tests/guess/test_engine.py --bin $(1) --run "$(2)" --models $(TABLED_DIR) \
	--only synth-q4-odd.gguf --engine-args="$$m $$k" --at 1 --ctx 512 --guess 3,auto+1 --none-is-fine || exit 1; done; done
# GUESS_PLANT: ENGINE RUN NM
GUESS_PLANT = $(PYTHON) tests/guess/test_engine.py --bin $(1) --run "$(2)" --nm $(3) --models $(TABLED_DIR) --only synth-q4-layer.gguf --ctx 512 --engine-args=--exact --plant q4_keep --guess auto+1,4+2
GUESS_GGUF := $(GUESS_DIR)/gptoss/synth-go.gguf $(GUESS_DIR)/gemma/synth-gm-moek.gguf $(GUESS_DIR)/gemma/synth-gm-k.gguf \
	$(GUESS_DIR)/nemotron/synth-nm-k.gguf $(GUESS_DIR)/nemotron/synth-nm35.gguf $(GUESS_DIR)/granite/synth-gh-k.gguf
GUESS_GGUF35 := $(MOE_DIR)/synth-m2-q4km.gguf $(GGUF_DIR)/synth-q3-q4km.gguf $(GGUF_DIR)/synth-q10-9b.gguf
test-guess-x86 test-guess-a64: $(GUESS_DIR)/stamp $(MOE_DIR)/moe.json $(GGUF_DIR)/gguf.json $(BUILD)/tabled/stamp
test-guess-x86: $(Q35_TARGET)
test-guess-x86: $(BUILD)/test_guess $(BUILD)/test_guess_fixed $(TARGET) $(WORKER_DEP) $(BUILD)/ways/asm-llm $(BUILD)/ways/asm-llm-qwen35
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) tests/guess/test_guess.py $< --run "$(X86_RUN)"
	$(PYTHON) tests/guess/test_guess.py $(BUILD)/test_guess_fixed --run "$(X86_RUN)" --fixed
	for m in --exact --fast; do $(GUESS_PY) --bin $(TARGET) --run "$(X86_RUN)" --engine-args=$$m --only synth-s1-v2,synth-q1-q4k || exit 1; done
	$(call GUESS_MORE,$(TARGET),$(X86_RUN),$(GUESS_GGUF))
	$(call GUESS_MORE,$(Q35_TARGET),$(X86_RUN),$(GUESS_GGUF35),,$(GUESS_AT))
	$(call GUESS_MORE,$(Q35_TARGET),$(X86_RUN),$(GGUF_DIR)/synth-q16-layer.gguf,$(GUESSES_LAYER),$(GUESS_AT))
	$(call GUESS_MORE,$(Q35_TARGET),$(X86_RUN),$(GUESS_QWEN4),$(GUESSES_QWEN4))
	$(call GUESS_CELLS,$(Q35_TARGET),$(X86_RUN),'--kernel avx2')
	$(call GUESS_PLANT,$(BUILD)/ways/asm-llm-qwen35,$(X86_RUN),nm)
	$(call GUESS_MORE,$(TARGET),$(X86_RUN),$(GUESS_DIR)/nemotron/synth-nm35l.gguf,$(GUESSES_LAYER),$(GUESS_AT))
	$(PYTHON) tests/guess/test_left.py --bin $(BUILD)/ways/asm-llm-qwen35 --model $(GGUF_DIR)/synth-q16-layer.gguf --alone $(GUESS_QWEN4)
	$(PYTHON) tests/guess/test_left.py --bin $(BUILD)/ways/asm-llm --model $(GUESS_DIR)/nemotron/synth-nm35l.gguf
test-guess-a64: $(A64_BUILD)/test_guess $(A64_DUAL_TARGET) $(WORKER_DEP) $(BUILD)/ways/asm-llm-a64
	$(PYTHON) tests/guess/test_guess.py $< --run "$(A64_RUN)"
	for m in --exact --fast; do $(GUESS_PY) --bin $(A64_DUAL_TARGET) --run "$(A64_RUN)" --engine-args=$$m || exit 1; done
	$(call GUESS_MORE,$(A64_DUAL_TARGET),$(A64_RUN),$(GUESS_GGUF))
	$(call GUESS_MORE,$(A64_DUAL_TARGET),$(A64_RUN),$(GUESS_GGUF35),,$(GUESS_AT))
	$(call GUESS_MORE,$(A64_DUAL_TARGET),$(A64_RUN),$(GGUF_DIR)/synth-q16-layer.gguf $(GUESS_DIR)/nemotron/synth-nm35l.gguf,$(GUESSES_LAYER),$(GUESS_AT))
	$(call GUESS_MORE,$(A64_DUAL_TARGET),$(A64_RUN),$(GUESS_QWEN4),$(GUESSES_QWEN4))
	$(call GUESS_CELLS,$(A64_DUAL_TARGET),$(A64_RUN))
	$(call GUESS_PLANT,$(BUILD)/ways/asm-llm-a64,$(A64_RUN),$(A64_NM))
	$(if $(filter aarch64 arm64,$(HOST_ARCH)),$(PYTHON) tests/guess/test_left.py --bin $(BUILD)/ways/asm-llm-a64 --model $(GGUF_DIR)/synth-q16-layer.gguf \
		--model $(GUESS_DIR)/nemotron/synth-nm35l.gguf --alone $(GUESS_QWEN4),@echo "the layer's memory (tests/guess/test_left.py) is looked at on an ARM64 host alone")

# Same tests against the x86 engine (build/asm-llm; x86_64 host).
# Replay receipts (docs/RECEIPTS.md): the server and an engine end to end, and tie replay
.PHONY: test-receipt-x86 test-receipt-a64
test-receipt-x86: $(TARGET) $(BUILD)/server/server $(BUILD)/tie $(GGUF_DIR)/gguf.json
	$(PYTHON) scripts/test_receipt.py --server $(BUILD)/server/server --bin $(TARGET) --run "$(X86_RUN)" \
		--model $(GGUF_DIR)/synth-g5-q5km.gguf --tie $(BUILD)/tie
test-receipt-a64: $(A64_DUAL_TARGET) $(BUILD)/server/server $(BUILD)/tie $(GGUF_DIR)/gguf.json
	$(PYTHON) scripts/test_receipt.py --server $(BUILD)/server/server --bin $(A64_DUAL_TARGET) --run "$(A64_RUN)" \
		--model $(GGUF_DIR)/synth-g5-q5km.gguf --tie $(BUILD)/tie

test-worker-x86: $(TARGET) $(WORKER_DEP)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --bin $(TARGET) --models $(WORKER_MODELS) \
		--run "$(X86_RUN)" $(WORKER_ARGS)

# The READY frame of a Qwen4 file (generated, python3 + numpy): the template kind and ids the
# HTTP server writes its chat turns from.  The x86 engine for Qwen4 is the Qwen3.5 build.
.PHONY: test-qwen4-ready-a64 test-qwen4-ready-x86
test-qwen4-ready-a64: $(WORKER_BIN)
	$(PYTHON) $(A64_DIR)/tests/qwen4_ready_test.py --bin $(WORKER_BIN) --run "$(A64_RUN)"
test-qwen4-ready-x86: $(Q35_TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/qwen4_ready_test.py --bin $(Q35_TARGET) --run "$(X86_RUN)"

# Kev checkpoints: the exporter's --kev (LoRA merge, head file) and the
# restricted head.pt reader, on a fabricated checkpoint (python3 + numpy).
.PHONY: test-kev-export
test-kev-export:
	$(PYTHON) scripts/kev/test_kev_export.py --work $(BUILD)/kev-export-test
# scripts/export_weights.py on checkpoints and adapters that somebody made to break it (numpy)
.PHONY: test-export-hostile
test-export-hostile:
	$(PYTHON) scripts/test_export_hostile.py

# Default thread count of the x86 engine (aarch64/tests/x86_threads_test.py):
# fake cgroup trees, --cpus and taskset against the harness rule.
.PHONY: test-threads-x86
test-threads-x86: $(TARGET) $(WORKER_DEP) $(GGUF_DIR)/gguf.json
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/x86_threads_test.py --bin $(TARGET) --gguf $(GGUF_DIR)/synth-g1.gguf \
		--model $(WORKER_MODELS)/synth-s1-v2.asmbin --run "$(X86_RUN)"

# Exporter (scripts/test_export.py): fabricated checkpoints (scripts/make_synth_hf.py),
# single file vs shards vs the exporter at EXPORT_REF (byte-identical), an untied
# lm_head; on an x86_64 host also x86 vs A64 exact on the exported files.
EXPORT_REF ?= 47808f6
# The exporter of the upstream change that defined .asmbin v3 (Qwen3.5), for
# the byte comparison; skipped with a SKIP line when the commit is not in this
# clone.
EXPORT_REF35 ?= b8f5612
# Upstream's exporter with Qwen3.5 Q4_0 slots (#116), for the byte comparison of those files
EXPORT_REF35Q4 ?= 22f9298
.PHONY: test-export
# Upstream's exporter of version 4 Q4 files (its pull request #64), the same way
Q4_EXPORT_REF ?= cecd4bf95997e935b615c4cd9db12844a433a678
test-export: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET) $(A64_EXACT_TARGET))
	mkdir -p $(BUILD)/export-test
	@git cat-file -e $(EXPORT_REF)^{commit} 2>/dev/null \
		|| { test "$$(git rev-parse --is-shallow-repository)" = true && echo "test-export: shallow clone, fetching history" && git fetch -q --unshallow; } \
		|| { echo "test-export: $(EXPORT_REF) is not in this clone"; exit 1; }
	git show $(EXPORT_REF):scripts/export_weights.py > $(BUILD)/export-test/export_weights_ref.py
	rm -f $(BUILD)/export-test/export_weights_ref35.py $(BUILD)/export-test/export_weights_q4ref.py
	-git show $(EXPORT_REF35):scripts/export_weights.py > $(BUILD)/export-test/export_weights_ref35.py 2>/dev/null \
		|| rm -f $(BUILD)/export-test/export_weights_ref35.py
	-git show $(Q4_EXPORT_REF):scripts/export_weights.py > $(BUILD)/export-test/q4ref.tmp 2>/dev/null \
		&& mv $(BUILD)/export-test/q4ref.tmp $(BUILD)/export-test/export_weights_q4ref.py
	rm -f $(BUILD)/export-test/export_weights_up35q4.py
	-git show $(EXPORT_REF35Q4):scripts/export_weights.py > $(BUILD)/export-test/up35q4.tmp 2>/dev/null \
		&& mv $(BUILD)/export-test/up35q4.tmp $(BUILD)/export-test/export_weights_up35q4.py
	$(PYTHON) scripts/test_export.py --work $(BUILD)/export-test --old $(BUILD)/export-test/export_weights_ref.py \
		$$(test -s $(BUILD)/export-test/export_weights_q4ref.py && echo --q4-ref $(BUILD)/export-test/export_weights_q4ref.py) \
		$(if $(filter x86_64,$(HOST_ARCH)),--engines $(TARGET) $(A64_EXACT_TARGET) --run "$(A64_RUN)") \
		$$(test -f $(BUILD)/export-test/export_weights_ref35.py && echo --old35 $(BUILD)/export-test/export_weights_ref35.py) \
		$$(test -f $(BUILD)/export-test/export_weights_up35q4.py && echo --up35q4 $(BUILD)/export-test/export_weights_up35q4.py) \
		$(if $(filter x86_64,$(HOST_ARCH)),--engines35 $(Q35_TARGET) $(A64_EXACT_TARGET))

# Decode benchmark (scripts/bench_compare.sh; sh + awk only, see its header).
#   make bench-a64 MODEL=models/qwen3-0.6b-q8_0.asmbin [BENCH_THREADS="1 2 4 8 16 32 64"]
#        [BENCH_ROUNDS=5] [BENCH_NGEN=64] [VARIANTS="15 16 19 2 exact"]
#        [LLAMA_BENCH=/path/llama-bench GGUF=/path/model.gguf] [BENCH_OUT=dir] [OVERSUB=1]
BENCH_THREADS ?= 1 2 4 8 16 32 64
BENCH_ROUNDS  ?= 5
BENCH_NGEN    ?= 64
BENCH_OUT     ?=
VARIANTS      ?=
LLAMA_BENCH   ?=
GGUF          ?=
OVERSUB       ?= 0
A64_MODE_NAME := $(if $(filter 1,$(A64_EXACT)),exact,$(if $(filter rt,$(Q8_VARIANT)),fast-rt,fast-v$(Q8_VARIANT)))
# the default build has both modes: benchmark its fast kernels (the one-mode fast build)
A64_BENCH_BIN := $(if $(filter dual,$(A64_MODE)),$(A64_FAST_TARGET),$(A64_TARGET))
BENCH_BINS    := $(if $(strip $(VARIANTS)),$(foreach v,$(VARIANTS),$(if $(filter exact,$(v)),$(A64_EXACT_TARGET),$(if $(filter fast,$(v)),$(A64_FAST_TARGET),$(A64_VDIR)/asm-llm-v$(v)))),$(A64_BENCH_BIN))

bench-a64: $(BENCH_BINS)
	MODEL="$(MODEL)" ENGINE="$(A64_BENCH_BIN)" MODE="$(A64_MODE_NAME)" VARIANTS="$(VARIANTS)" \
	BUILD_DIR="$(A64_BUILD)" THREADS="$(BENCH_THREADS)" ROUNDS="$(BENCH_ROUNDS)" NGEN="$(BENCH_NGEN)" \
	RUN="$(A64_RUN)" LLAMA_BENCH="$(LLAMA_BENCH)" GGUF="$(GGUF)" OVERSUB="$(OVERSUB)" \
	$(if $(BENCH_OUT),OUT="$(BENCH_OUT)") sh scripts/bench_compare.sh

# Q8_0 vs Q4_0 vs Q4_K on one machine (scripts/bench_q4.sh, see its header):
#   make bench-q4-a64 MODELS="q8_0=a.asmbin q4_0=b.asmbin q4_k=c.asmbin" [Q4_BENCH_KERNELS="auto q4r1 q4il"]
#        [BENCH_THREADS=..] [BENCH_ROUNDS=5] [BENCH_NGEN=64] [LLAMA_BENCH=/path/llama-bench
#        GGUFS="gguf-q4_k_m=x.gguf gguf-q4_0=y.gguf"] [BENCH_OUT=dir] [OVERSUB=1]
# Also runs the kernel micro-benchmark (build/a64/rt/q8_bench).
MODELS            ?=
GGUFS             ?=
Q4_BENCH_KERNELS  ?= auto q4r1 q4il
.PHONY: bench-q4-a64
bench-q4-a64: $(A64_RDIR)/asm-llm $(A64_RDIR)/q8_bench
	MODELS="$(MODELS)" ENGINE="$(A64_RDIR)/asm-llm" Q4_KERNELS="$(Q4_BENCH_KERNELS)" \
	THREADS="$(BENCH_THREADS)" ROUNDS="$(BENCH_ROUNDS)" NGEN="$(BENCH_NGEN)" RUN="$(A64_RUN)" \
	LLAMA_BENCH="$(LLAMA_BENCH)" GGUFS="$(GGUFS)" OVERSUB="$(OVERSUB)" MICRO="$(A64_RDIR)/q8_bench" \
	$(if $(BENCH_OUT),OUT="$(BENCH_OUT)") sh scripts/bench_q4.sh

# HTTP front end (server/): as in the images, with attestation (go-tpm, go-sev-guest; docs/ATTESTATION.md).  With ATTESTATION=0, and by a go
# build without tags, it is Go's standard library only.
#   build/server/server              host build
#   build/server/server-linux-arm64  static linux/arm64 build
#   build/server/server-linux-amd64  static linux/amd64 build
# test-server: go vet + unit tests + an integration test that drives the real
# A64 engine (under A64_RUN when cross) with a synthetic model; test-server-x86
# the same with the x86 engine (x86_64 host).
# the exact-mode contract's version (docs/EXACT.md): the server embeds the file, the bare-metal images get it here
EXACT_VERSION := $(strip $(shell cat server/exact.version))
# (every file but the tests': a list of folders goes stale, and with it the program that a test runs)
SERVER_SRC := $(shell find server -type f ! -name '*_test.go' ! -path '*/testdata/*' 2> /dev/null)
# Without HOME (cloud-init, some CI runners) go has no build cache directory.
GO_ENV     := $(if $(HOME)$(GOCACHE),,GOCACHE=$(abspath $(BUILD))/gocache)

server: $(BUILD)/server/server $(BUILD)/server/server-linux-arm64 $(BUILD)/server/server-linux-amd64

SERVER_TAGS := $(MODULE_TAGS)

$(BUILD)/server/server: $(SERVER_SRC)
	cd server && $(GO_ENV) CGO_ENABLED=0 $(GO) build -trimpath -tags "$(SERVER_TAGS:$(comma)%=%)" -o ../$@ .

$(BUILD)/server/server-linux-%: $(SERVER_SRC)
	cd server && $(GO_ENV) CGO_ENABLED=0 GOOS=linux GOARCH=$* $(GO) build -trimpath -tags "$(SERVER_TAGS:$(comma)%=%)" -ldflags="-s -w" -o ../$@ .

# tie-crc: writes and checks model check files (server/cmd/tie-crc; MODEL.CRC
# on a bare-metal volume, model.asmbin.crc beside a container's model).
.PHONY: tie-crc
tie-crc: $(BUILD)/tie-crc

$(BUILD)/tie-crc: $(SERVER_SRC)
	cd server && $(GO_ENV) CGO_ENABLED=0 $(GO) build -trimpath -o ../$@ ./cmd/tie-crc

# tie: the program for whoever runs a server, for this host: tie start, list and stop, and
# the attestation verifier, tie verify.
# test-attest: the attestation tests against the TCG reference TPM (go-tpm-tools'
# simulator; needs cgo and libcrypto headers, e.g. libssl-dev) and
# go-sev-guest's test-only AMD signer.
tie: $(BUILD)/tie

$(BUILD)/tie: $(SERVER_SRC)
	cd server && $(GO_ENV) CGO_ENABLED=0 $(GO) build -trimpath -tags "$(SERVER_TAGS:$(comma)%=%)" -o ../$@ ./cmd/tie

# (the packages that the tags change something in: those with a file of theirs, and those that use the proofs; the others run in ci-race)
ATTEST_USERS := ./internal/attest/... ./internal/gpucc/recording ./internal/imagebuild ./internal/nvrim ./cmd/tie
test-attest:
	cd server && $(GO_ENV) $(GO) vet -tags tpmsim,attest ./...
	cd server && $(GO_ENV) CGO_ENABLED=1 $(GO_TEST) -count=1 -tags tpmsim $(ATTEST_USERS)
	cd server && $(GO_ENV) CGO_ENABLED=1 $(GO_TEST) -count=1 -tags tpmsim,attest -run 'Attest|TLS' .
	cd server && $(GO_ENV) $(GO) vet -tags attest,nofetch,nocvm . ./internal/attest
	cd server && $(GO_ENV) $(GO_TEST) -count=1 -tags attest,nofetch,nocvm -run 'NoFetch|Attest|Proof|TLS|Receipt|Evidence|NoTPM' .

# test-server-images: the unit tests of the server as each kind of image has it (the tags are the
# Dockerfile's and scripts/gpu/container.sh's; server/README.md, "What an image's server leaves out")
.PHONY: test-server-images
test-server-images:
	cd server && for t in attest,nofetch attest gpu,attest gpu,attest,nofetch; do $(GO_ENV) $(GO) vet -tags $$t . && $(GO_ENV) $(GO_TEST) -count=1 -tags $$t . || exit 1; done

# (the servers of the images are test-server-images', which CI runs on x86 alone: what their tags leave out is the same on ARM)
test-server: $(A64_TARGET) $(WORKER_DEP)
	cd server && $(GO_ENV) $(GO) vet ./...
	cd server && ASMLLM_ENGINE=$(abspath $(A64_TARGET)) ASMLLM_MODEL=$(abspath $(WORKER_MODELS))/synth-s1-v2.asmbin \
		TIE_ENGINE_RUN="$(A64_RUN)" $(GO_ENV) $(GO_TEST) -count=1 ./...

# test-server-arch-a64: the server with real Llama 3.x / Qwen2 / Qwen2.5 / Phi-4-mini GGUF files
# (TestIntegrationArchGGUF): "What is the capital of France?" through
# /v1/chat/completions gives the CLI's answer and tokens, ends at the
# template's end of turn, and streams with two slots. Minutes per file under
# emulation.
#   make test-server-arch-a64 ARCH_GGUF="Llama-3.2-1B-Instruct-Q8_0.gguf qwen2.5-0.5b-instruct-q8_0.gguf"
test-server-arch-a64: $(A64_TARGET)
	@test -n "$(strip $(ARCH_GGUF))" || { echo "$@: give ARCH_GGUF=\"file.gguf ...\""; exit 1; }
	cd server && ASMLLM_ENGINE=$(abspath $(A64_TARGET)) ASMLLM_ARCH_GGUF="$(abspath $(ARCH_GGUF))" \
		TIE_ENGINE_RUN="$(A64_RUN)" $(GO_ENV) $(GO) test -count=1 -timeout 2h -v -run '^TestIntegrationArchGGUF$$' .

# The same with the x86 engine (default build; x86_64 host), natively.
#   make test-server-arch-x86 ARCH_GGUF="Llama-3.2-1B-Instruct-Q8_0.gguf qwen2.5-0.5b-instruct-q8_0.gguf"
test-server-arch-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	@test -n "$(strip $(ARCH_GGUF))" || { echo "$@: give ARCH_GGUF=\"file.gguf ...\""; exit 1; }
	cd server && ASMLLM_ENGINE=$(abspath $(TARGET)) ASMLLM_ARCH_GGUF="$(abspath $(ARCH_GGUF))" \
		TIE_ENGINE_RUN="$(X86_RUN)" $(GO_ENV) $(GO) test -count=1 -timeout 2h -v -run '^TestIntegrationArchGGUF$$' .

# Before a release: every test that reads real model files, on this machine's engine
# (docs/DISTRIBUTION.md, "Before the tag"). They are not downloaded here.
#   make test-real-models GGUF=Qwen3-1.7B-Q4_K_M.gguf ARCH_TOK="SmolLM2-1.7B-Instruct-Q8_0.gguf" \
#     ARCH_GGUF="Llama-3.2-1B-Instruct-Q8_0.gguf qwen2.5-0.5b-instruct-q8_0.gguf"
.PHONY: test-real-models
REAL_ARCH := $(if $(filter x86_64,$(HOST_ARCH)),x86,a64)
test-real-models:
	@test -n "$(strip $(GGUF))" -a -n "$(strip $(ARCH_GGUF))" -a -n "$(strip $(ARCH_TOK))" || \
		{ echo "$@: give GGUF=file.gguf ARCH_GGUF=\"file.gguf ...\" ARCH_TOK=\"file.gguf ...\""; exit 1; }
	$(MAKE) test-gguf-real-$(REAL_ARCH)
	$(MAKE) test-arch-$(REAL_ARCH)
	$(MAKE) test-arch-tok-$(REAL_ARCH)
	$(MAKE) test-server-arch-$(REAL_ARCH)

test-server-x86: $(TARGET) $(WORKER_DEP) test-server-images
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	cd server && $(GO_ENV) $(GO) vet ./...
	cd server && ASMLLM_ENGINE=$(abspath $(TARGET)) ASMLLM_MODEL=$(abspath $(WORKER_MODELS))/synth-s1-v2.asmbin \
		TIE_ENGINE_RUN="$(X86_RUN)" $(GO_ENV) $(GO_TEST) -count=1 ./...

# Structured output end to end (scripts/test_structured.py): extraction
# requests with response_format through the Go front end on a real Qwen3
# model, at 1 and 4 threads; STRUCTURED_OUT=file writes the replies' hashes
# (CI compares x86 with arm64). test-structured-perf times the engine alone.
#   make test-structured REAL_MODEL=models/qwen3-0.6b-q8_0.asmbin
.PHONY: test-structured test-structured-perf
test-structured: $(TARGET) $(BUILD)/server/server
	@test -n "$(REAL_MODEL)" || { echo "$@: give REAL_MODEL=<Qwen3 .asmbin or .gguf>"; exit 1; }
	$(PYTHON) scripts/test_structured.py server --engine $(TARGET) --server $(BUILD)/server/server \
		--model $(abspath $(REAL_MODEL)) --threads 1,4 $(if $(STRUCTURED_OUT),--out $(STRUCTURED_OUT))

test-structured-perf: $(TARGET)
	@test -n "$(REAL_MODEL)" || { echo "$@: give REAL_MODEL=<Qwen3 .asmbin or .gguf>"; exit 1; }
	$(PYTHON) scripts/test_structured.py perf --engine $(TARGET) --model $(abspath $(REAL_MODEL)) --threads 4

# Container images (Dockerfile): linux/amd64 ships the x86 engine, linux/arm64
# the A64 engine; every build step runs on the build platform (no emulation).
# WEIGHTS: directory with the Hugging Face files of a Qwen3 model with tied
# embeddings (0.6B, 1.7B, 4B; one model.safetensors or shards) or one
# pre-exported .asmbin. HF_DOWNLOAD=1 downloads HF_REPO from huggingface.co
# instead (then WEIGHTS may be absent). TIE_MODEL_NAME sets the server image's
# model id (default qwen3-0.6b), e.g. for Qwen3-1.7B:
#   make image-server WEIGHTS=models/qwen3-1.7b-bf16 TIE_MODEL_NAME=qwen3-1.7b TAG=qwen3-1.7b
#   make image-eval / image-server     one platform, PLATFORM (default: the host's),
#                                      loaded into the local image store as IMAGE:TAG-eval|-server
#   make image-eval-multi / image-server-multi IMAGE=registry/name:tag
#                                      one multi-arch tag (PLATFORMS), with buildx:
#                                      PUSH=1 pushes it, OCI_OUT=file.tar writes an OCI
#                                      layout archive; without either nothing is built
#   make image-test                    worker + server tests inside a PLATFORM build
# ATTESTATION=0: a server image without the code for attestation (docs/ATTESTATION.md);
# default 1, as in every image we publish.
IMAGE        ?= asm-llm
TAG          ?= latest
WEIGHTS      ?= models/qwen3-0.6b-bf16
HF_DOWNLOAD  ?= 0
HF_REPO      ?=
TIE_MODEL_NAME   ?=
DOCKER_FLAGS ?=
PLATFORM     ?= linux/$(if $(filter aarch64,$(HOST_ARCH)),arm64,amd64)
PLATFORMS    ?= linux/amd64,linux/arm64
OCI_OUT      ?=
PUSH         ?=
# server-fetch: the image without its model, which downloads it on first start
SERVER_TARGET ?= server
IMAGE_BUILD_ARGS = --build-arg FAST_Q8=$(FAST_Q8) --build-arg A64_EXACT=$(A64_EXACT) \
                --build-arg Q8_VARIANT=$(Q8_VARIANT) --build-arg HF_DOWNLOAD=$(HF_DOWNLOAD) $(MODULE_ARGS) \
                $(if $(HF_REPO),--build-arg HF_REPO=$(HF_REPO)) $(if $(TIE_MODEL_NAME),--build-arg TIE_MODEL_NAME=$(TIE_MODEL_NAME)) \
                $(if $(wildcard $(WEIGHTS)),--build-context hf-weights=$(WEIGHTS)) $(DOCKER_FLAGS)
IMAGE_ARGS    = --platform $(PLATFORM) $(IMAGE_BUILD_ARGS)
MULTI_ARGS    = --platform $(PLATFORMS) $(IMAGE_BUILD_ARGS) \
                $(if $(OCI_OUT),--output type=oci$(comma)dest=$(OCI_OUT),$(if $(filter 1,$(PUSH)),--push))

.PHONY: image-eval-multi image-server-multi image-multi-check

image-eval:
	$(DOCKER) build $(IMAGE_ARGS) --target eval -t $(IMAGE):$(TAG)-eval .

image-server:
	$(DOCKER) build $(IMAGE_ARGS) --target $(SERVER_TARGET) -t $(IMAGE):$(TAG)-server .

image-multi-check:
	@test -n "$(OCI_OUT)" || test "$(PUSH)" = 1 || { echo "a multi-arch image goes to a registry (PUSH=1) or into a file (OCI_OUT=file.tar): say which"; exit 1; }
	@test -n "$(OCI_OUT)" || case "$(IMAGE)" in */*:*) ;; *) \
		echo "pushing a multi-arch image needs IMAGE=registry/name:tag (or OCI_OUT=file.tar)"; exit 1;; esac

image-eval-multi: image-multi-check
	$(DOCKER) buildx build $(MULTI_ARGS) --target eval -t $(IMAGE) .

image-server-multi: image-multi-check
	$(DOCKER) buildx build $(MULTI_ARGS) --target $(SERVER_TARGET) -t $(IMAGE) .

# The tests that hold security faults fixed: tests/security/cases.txt, run by tests/security/run.py.  PART=go,scripts,engine,noos,gpu
# and JOBS=N choose; test-security-rest runs only those that no workflow runs, test-security-list looks whether all are there.
SECURITY_RUN = $(PYTHON) tests/security/run.py
SECURITY_ARGS = $(if $(PART),--part $(PART)) $(if $(JOBS),--jobs $(JOBS))
.PHONY: test-security test-security-rest test-security-list
test-security:
	$(SECURITY_RUN) run $(SECURITY_ARGS)
test-security-rest:
	$(SECURITY_RUN) run --rest $(SECURITY_ARGS)
test-security-list:
	$(SECURITY_RUN) check
	$(PYTHON) -B tests/security/prove.py check
	$(PYTHON) -B tests/security/kinds.py --allow-unscanned
	$(PYTHON) -B tests/security/ran.py self-test
	$(PYTHON) -B tests/security/ran.py check

# The release scripts (scripts/dist/) against stand-ins for cosign, docker,
# make, aws: verify.sh's wait for a lagging registry, build-push.sh taking up
# its own version tag, publish-aws.sh's checks. No registry, no cloud.
.PHONY: test-dist test-tie-build
test-dist:
	sh scripts/dist/test.sh

# tie build and the release's own scripts make the same images of two small models (Docker with buildx, a clean checkout)
test-tie-build: $(BUILD)/tie $(GGUF_DIR)/gguf.json
	$(PYTHON) scripts/dist/test_tie_build.py --tie $(BUILD)/tie --dir $(GGUF_DIR) $(if $(TIE_BUILD_PART),--part $(TIE_BUILD_PART))

# Runs the worker and server tests (make test-worker-x86 test-server-x86 or
# test-worker-a64 test-server) inside a PLATFORM build, on that platform.
image-test:
	$(DOCKER) build --platform $(PLATFORM) --progress=plain --target test $(DOCKER_FLAGS) .

# --pretok against the reference tokenizer (Hugging Face `tokenizers`; skipped
# without it) and the default against plain BPE, on a fabricated model.
pretok-check: $(TARGET)
	$(PYTHON) scripts/test_pretok.py $(TARGET)

# Parser fuzzers for the network stack (shared/net/fuzz/): the real netstack.asm, dhcp.asm and
# tokxfer.asm are linked into a shared object with a stand-in for the card, and fuzz_net.py drives
# them through ctypes. `fuzz-net` replays the committed seeds (the CI gate); `fuzz-net-run`
# mutates them for FUZZ_SECONDS. Needs nasm, ld and python3 only.
FUZZ_SECONDS ?= 30
NETFUZZ_DIR  := shared/net/fuzz
NETFUZZ_SO   := $(BUILD)/netfuzz/libnetfuzz.so
NETFUZZ_OBJ  := $(addprefix $(BUILD)/netfuzz/,nicshim.o netstack.o dhcp.o tokxfer.o)

$(BUILD)/netfuzz/nicshim.o: $(NETFUZZ_DIR)/nicshim.asm
	mkdir -p $(BUILD)/netfuzz
	$(NASM) -Werror -f elf64 $< -o $@
$(BUILD)/netfuzz/%.o: shared/net/%.asm
	mkdir -p $(BUILD)/netfuzz
	$(NASM) -Werror -f elf64 $< -o $@
$(NETFUZZ_SO): $(NETFUZZ_OBJ)
	ld -shared -Bsymbolic -z noexecstack -o $@ $^

fuzz-net: $(NETFUZZ_SO)
	NETFUZZ_SO=$(NETFUZZ_SO) python3 $(NETFUZZ_DIR)/fuzz_net.py replay $(NETFUZZ_DIR)/corpus/*

# A failing input is saved in build/netfuzz/.
fuzz-net-run: $(NETFUZZ_SO)
	NETFUZZ_SO=$(NETFUZZ_SO) python3 $(NETFUZZ_DIR)/fuzz_net.py run --seconds $(FUZZ_SECONDS) --dir $(BUILD)/netfuzz $(NETFUZZ_DIR)/corpus/*

# nettest: a boot image that only tests the network (no model), shared/net/nettest/.
# nettest.elf draws on the screen; nettest-serial.elf also writes to COM1 (QEMU -kernel).
# It links the drivers listed in NET_DRIVERS, so a driver that is not in the tree is simply
# not in the image; the r8169 and USB Ethernet detail lines are built only with those drivers.
NT_DIR   := $(SHARED_DIR)/net/nettest
NT_BUILD := $(BUILD)/nettest
NT_USB   := $(filter usb_ecm,$(NET_DRIVERS))
NT_MODS  := $(addprefix $(NT_BUILD)/,pci.o $(addsuffix .o,$(NET_CORE) $(NET_DRIVERS)))
NT_FLAGS := $(if $(filter r8169,$(NET_DRIVERS)),-DNT_R8169) $(if $(NT_USB),-DNT_USB)
ifneq ($(NT_USB),)
NT_MODS  += $(addprefix $(NT_BUILD)/,xhci_drivers_net.o xhci.o usb2ps2.o)
endif
NT_AS     = $(NASM) -f elf64 -DBARE_METAL -I$(SHARED_DIR)/usb/ $< -o $@
NT_DEPS  := $(wildcard $(SHARED_DIR)/usb/xhci.inc)

nettest: $(BUILD)/nettest.elf $(BUILD)/nettest-serial.elf

$(NT_BUILD):
	mkdir -p $@

$(NT_BUILD)/video.o: $(NT_DIR)/nettest.asm $(P2_DIR)/font8x8.inc | $(NT_BUILD)
	$(NASM) -f elf64 $(NT_FLAGS) -I$(P2_DIR)/ $< -o $@

$(NT_BUILD)/serial.o: $(NT_DIR)/nettest.asm $(P2_DIR)/font8x8.inc | $(NT_BUILD)
	$(NASM) -f elf64 -DNOVIDEO $(NT_FLAGS) -I$(P2_DIR)/ $< -o $@

$(NT_BUILD)/%.o: $(SHARED_DIR)/net/%.asm $(NT_DEPS) | $(NT_BUILD)
	$(NT_AS)

$(NT_BUILD)/pci.o: $(SHARED_DIR)/pci/pci.asm | $(NT_BUILD)
	$(NT_AS)

$(NT_BUILD)/%.o: $(SHARED_DIR)/net/drivers/%.asm $(NT_DEPS) | $(NT_BUILD)
	$(NT_AS)

$(NT_BUILD)/%.o: $(SHARED_DIR)/usb/%.asm $(NT_DEPS) | $(NT_BUILD)
	$(NT_AS)

# its console on screens of any size, as a Linux program (screen_test.asm)
.PHONY: test-nettest-screen
$(NT_BUILD)/screen_test: $(NT_DIR)/screen_test.asm $(NT_DIR)/nettest.asm $(P2_DIR)/font8x8.inc | $(NT_BUILD)
	$(NASM) -f elf64 -I$(P2_DIR)/ -I$(NT_DIR)/ $< -o $@.o
	$(X86_LD) -static -z noexecstack --unresolved-symbols=ignore-all $@.o -o $@
test-nettest-screen: $(NT_BUILD)/screen_test
	$(BMX_MOCK_RUN) $< && echo ok

# linked as ELF64, then rewritten as the ELF32 that Multiboot 1 loaders take
$(BUILD)/nettest.elf: $(NT_BUILD)/video.o $(NT_MODS) $(NT_DIR)/linker.ld
$(BUILD)/nettest-serial.elf: $(NT_BUILD)/serial.o $(NT_MODS) $(NT_DIR)/linker.ld
$(BUILD)/nettest.elf $(BUILD)/nettest-serial.elf:
	$(OS_LD) -m elf_x86_64 -T $(NT_DIR)/linker.ld -z max-page-size=0x1000 -z noexecstack $(filter %.o,$^) -o $@.elf64
	$(OBJCOPY) -O elf32-i386 $@.elf64 $@

clean:
	rm -rf $(BUILD)

# --- 9. Bare-metal UEFI image (aarch64/baremetal/, docs/BAREMETAL.md) ------------------
# Platform objects (model-agnostic, aarch64/baremetal/platform/) are built once.
# BM_ENGINE picks the engine objects linked with them:
#   asmllm  the inference engine of aarch64/*.s, its Linux objects unchanged,
#           run through engine/linux_abi.s; A64_EXACT / Q8_VARIANT as for the
#           Linux binary (build/a64/bm/asmllm-dual by default; -exact, -fast);
#           engine_args=--exact / --fast / --fast-prompt in LLM.CFG picks the mode
#   echo    engine/echo.s: no model, for platform tests (build/a64/bm/echo)
#
#   make baremetal-a64 [BM_ENGINE=..] [A64_EXACT=1]    -> .../BOOTAA64.EFI
#   make baremetal-image-a64 MODEL=x.asmbin [BM_CFG=file]  -> .../disk.img (GPT + ESP)
#   make baremetal-run-a64 MODEL=x.asmbin               boot it under QEMU, serial on stdio
#   make test-baremetal-a64                             QEMU boots compared with the Linux binary
#   make test-ena-a64 / test-gvnic-a64                  ENA / gVNIC driver against a device model
#   make test-chat-a64 / test-chat-x86                  the images' chat templates against the Go server (Go)
#   make test-baremetal-chat-a64 / -x86                 a small file of each family behind the image and the Go server
#   make test-baremetal-formats-a64                     every tensor format of every family, small files: the image's text is the Linux binary's
#   make test-fmt-a64 / test-fmt-x86                    embeddings / rerank numbers and exp against the Go server (Go)
#   make test-baremetal-tcp-a64                         TCP against a peer that loses and repeats segments
#   make test-baremetal-wd-a64                          the watchdog: an engine that hangs, the restart, its limit
#   make test-baremetal-sec-a64                         malformed frames and requests, slow clients, a fuzz pass
#   make test-baremetal-md-a64                          token from a stand-in AWS, Azure, Google metadata service
#   make test-baremetal-wx-a64                          W^X and guard pages: deliberate faults (test image)
#   make test-baremetal-net-a64                         SipHash, ISNs, SYN cookies, DHCP and ARP checks
#   make test-baremetal-multi-a64                       requests at once in the engine's slots, queue, slow readers
#   make test-baremetal-big-a64                         644 MB model
#   make test-baremetal-verify-a64                      the model check (MODEL.CRC): damaged files refused
#   make test-baremetal-parts-a64                       a model in parts (4 GiB and more), with small parts
#   make test-hyperv-a64                                VMBus, netvsc, shutdown channel against a host model
BM_DIR      := $(A64_DIR)/baremetal
BM_BUILD    := $(A64_BUILD)/bm
BM_ENGINE   ?= asmllm
BM_PLAT_SRC := pe efi cfg util acpi console kernel mmu smp main boot power pci nic virtio_net ena ena_mmio gvnic gvnic_mmio smmu \
               hv_call vmbus netvsc hv_ic net tcp http rest api msgs unused tools rulevm vec decide fmt metadata siphash verify parts sha256 receipt keep steer watchdog $(if $(filter 1,$(ATTESTATION)),tpm nitro)
BM_PLAT_OBJS := $(foreach o,$(BM_PLAT_SRC),$(BM_BUILD)/platform/$(o).o)
BM_ASMLLM   := $(BM_BUILD)/engine/linux_abi.o $(BM_BUILD)/engine/asmllm.o \
               $(subst $(A64_BUILD)/transformer.o,$(BM_BUILD)/engine/transformer.o,$(subst @MM@,,$(filter-out @MM@ %/sha256.o,$(A64_P1_TMPL))))
BM_ENG_asmllm-exact := $(BM_ASMLLM) $(A64_XDIR)/matmul.o
BM_ENG_asmllm-fast  := $(BM_ASMLLM) $(A64_FDIR)/matmul.o
BM_ENG_asmllm-dual  := $(BM_ASMLLM) $(A64_DDIR)/matmul.o
BM_ENG_echo := $(BM_BUILD)/engine/echo.o
# BM_NET=no: the image without a network (platform/min.s): these files are not linked
BM_NET      ?= yes
$(if $(filter yes no,$(BM_NET)),,$(error BM_NET is yes or no))
BM_MIN_OUT  := nic virtio_net ena ena_mmio gvnic gvnic_mmio smmu netvsc net tcp http rest api msgs unused tools rulevm vec decide fmt metadata siphash sha256 receipt keep steer tpm nitro
BM_MIN_OBJS := $(foreach o,$(filter-out $(BM_MIN_OUT),$(BM_PLAT_SRC)) min,$(BM_BUILD)/platform/$(o).o)
BM_MIN      := $(if $(filter no,$(BM_NET)),min-)
BM_TAG      := $(BM_MIN)$(BM_ENGINE)$(if $(filter asmllm,$(BM_ENGINE)),-$(A64_MODE))
BM_EFI      := $(BM_BUILD)/$(BM_TAG)/BOOTAA64.EFI
# what an image leaves out (platform/bm.inc: BM_CLOUD); scripts/image_parts.py writes it for a row
BM_PARTS    ?=
BM_ASFLAGS  := -march=armv8.2-a+lse -I$(BM_DIR)/platform -I$(BM_BUILD) -I$(A64_DIR) -I$(SHARED_DIR) $(BM_PARTS)
BM_CFG      ?= $(BM_DIR)/llm.cfg
BM_SMP      ?= 4
BM_RAM      ?= 2G
BM_PORT     ?= 8080
BM_QEMU     ?= qemu-system-aarch64
BM_FW       ?= $(firstword $(wildcard /usr/share/qemu-efi-aarch64/QEMU_EFI.fd /usr/share/AAVMF/AAVMF_CODE.fd /usr/share/edk2/aarch64/QEMU_EFI.fd))
BM_TEST_MODELS ?= $(WORKER_MODELS)/synth-s1-v2.asmbin $(WORKER_MODELS)/synth-s3-v1.asmbin
BM_TEST_SMP ?= 1,4
BM_TEST_PY  := $(BM_DIR)/tests/bm_test.py

.PHONY: baremetal-a64 baremetal-image-a64 baremetal-run-a64 test-baremetal-a64 \
        test-baremetal-console-a64 test-baremetal-server-a64 test-baremetal-echo-a64 test-ena-a64 test-fmt-a64 test-gvnic-a64 test-baremetal-big-a64 test-baremetal-models-a64 \
        test-baremetal-power-a64 test-power-scan-a64 test-pci-a64 test-baremetal-big-q4k-a64 test-hyperv-a64 \
        test-baremetal-load-a64 test-baremetal-tcp-a64 test-baremetal-sec-a64 test-baremetal-md-a64 \
        test-baremetal-wx-a64 test-baremetal-net-a64 test-baremetal-multi-a64
baremetal-a64: $(BM_EFI)
.PHONY: baremetal-min-a64
baremetal-min-a64: $(BM_BUILD)/min-$(patsubst min-%,%,$(BM_TAG))/BOOTAA64.EFI

$(BM_BUILD)/platform/%.o: $(BM_DIR)/platform/%.s $(BM_DIR)/platform/bm.inc $(BM_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) --defsym BM_PROMPT=1 $< -o $@
$(BM_BUILD)/platform/fmt.o: $(SHARED_DIR)/pow10.inc
$(foreach d,platform platform-st platform-tls,$(BM_BUILD)/$(d)/receipt.o) $(BM_BUILD)/platform/min.o: $(BM_DIR)/platform/date.inc
$(A64_BUILD)/jgram.o $(A64_BUILD)/jgram_steps.o $(A64_BUILD)/jgram_guard.o $(BM_BUILD)/platform/min.o: $(A64_DIR)/jgfind.inc
$(BM_BUILD)/platform/receipt.o $(BM_BUILD)/platform-st/receipt.o: $(BM_BUILD)/exact_version.inc
$(BM_BUILD)/exact_version.inc: server/exact.version
	@mkdir -p $(dir $@)
	printf '        .ascii  "%s"\n' "$(EXACT_VERSION)" > $@

$(BM_BUILD)/engine/asmllm.o: $(A64_DIR)/chat.inc $(SHARED_DIR)/chat_rules.inc
$(BM_BUILD)/engine/%.o: $(BM_DIR)/engine/%.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@

# the engine's transformer.s with BM_KV: KV caches for the slots asked for, not
# TFB_MAX, since a mapping is committed memory here (the Linux objects stay as they are)
$(BM_BUILD)/engine/loader.o: $(A64_DIR)/load_ahead.inc $(A64_DIR)/spread.inc
$(BM_BUILD)/engine/transformer.o: $(A64_DIR)/transformer.s $(A64_DIR)/gablock.inc $(A64_DIR)/ple.inc $(A64_DIR)/ple_rows.inc $(SHARED_DIR)/ple_nums.inc $(A64_DIR)/parts.inc $(A64_DIR)/parts_mtp.inc $(SHARED_DIR)/mtp_rules.inc $(A64_DIR)/gemma_mtp.inc $(SHARED_DIR)/gemma_mtp_rules.inc $(A64_DIR)/deepseek.inc $(SHARED_DIR)/ds_rules.inc $(A64_DIR)/moe.inc $(A64_DIR)/q40.inc $(A64_DIR)/q4g.inc $(A64_DIR)/gemma.inc $(A64_DIR)/gptoss.inc $(A64_DIR)/inkling.inc $(A64_DIR)/qwen4.inc $(A64_DIR)/state.inc $(SHARED_DIR)/family_rules.inc $(A64_DIR)/constants.inc $(A64_PSTAMP)
	@mkdir -p $(dir $@)
	$(A64_AS) $(A64_ASFLAGS) --defsym BM_KV=1 $< -o $@

# $(1) = image tag: link platform + engine at address 0 as a PIE, flatten to PE32+
define BM_IMAGE_RULES
$(BM_BUILD)/$(1)/image.elf: $$(BM_PLAT_OBJS) $$(BM_ENG_$(1)) $$(BM_DIR)/platform/link.ld
	@mkdir -p $$(dir $$@)
	$$(A64_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $$(BM_DIR)/platform/link.ld $$(BM_PLAT_OBJS) $$(BM_ENG_$(1)) -o $$@

$(BM_BUILD)/$(1)/BOOTAA64.EFI: $(BM_BUILD)/$(1)/image.elf
	$$(A64_OBJCOPY) -O binary $$< $$@
	truncate -s %4096 $$@
	@ls -l $$@
endef
$(foreach t,asmllm-exact asmllm-fast asmllm-dual echo,$(eval $(call BM_IMAGE_RULES,$(t))))

# the same without a network
define BM_MIN_RULES
$(BM_BUILD)/min-$(1)/image.elf: $$(BM_MIN_OBJS) $$(filter-out %/jgram.o,$$(BM_ENG_$(1))) $$(BM_DIR)/platform/link.ld
	@mkdir -p $$(dir $$@)
	$$(A64_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $$(BM_DIR)/platform/link.ld $$(BM_MIN_OBJS) $$(filter-out %/jgram.o,$$(BM_ENG_$(1))) -o $$@

$(BM_BUILD)/min-$(1)/BOOTAA64.EFI: $(BM_BUILD)/min-$(1)/image.elf
	$$(A64_OBJCOPY) -O binary $$< $$@
	truncate -s %4096 $$@
	@ls -l $$@
endef
$(foreach t,asmllm-exact asmllm-fast asmllm-dual echo,$(eval $(call BM_MIN_RULES,$(t))))

# What a released image (baremetal-a64-tls) does without a network, with the echo engine and without HTTPS: no prompt
# at the serial console (BM_PROMPT, which the images above have), and it asks 45 s for an address in place of 300.
BM_SHIP_OBJS := $(foreach o,main net console,$(BM_BUILD)/platform-ship/$(o).o)
$(BM_SHIP_OBJS): $(BM_BUILD)/platform-ship/%.o: $(BM_DIR)/platform/%.s $(BM_DIR)/platform/bm.inc $(BM_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) --defsym NET_WAIT_S=45 $< -o $@
$(BM_BUILD)/ship-echo/BOOTAA64.EFI: $(BM_SHIP_OBJS) $(BM_PLAT_OBJS) $(BM_ENG_echo) $(BM_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(A64_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BM_DIR)/platform/link.ld $(BM_SHIP_OBJS) $(filter-out %/main.o %/net.o %/console.o,$(BM_PLAT_OBJS)) $(BM_ENG_echo) -o $(dir $@)image.elf
	$(A64_OBJCOPY) -O binary $(dir $@)image.elf $@
	truncate -s %4096 $@
.PHONY: test-baremetal-defaults-a64
test-baremetal-defaults-a64: $(BM_BUILD)/ship-echo/BOOTAA64.EFI $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_DIR)/tests/defaults_test.py net --efi $(BM_BUILD)/ship-echo/BOOTAA64.EFI --qemu "$(BM_QEMU)"
	$(PYTHON) $(BM_DIR)/tests/defaults_test.py ctx --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --qemu "$(BM_QEMU)" --model $(GGUF_DIR)/synth-g1.gguf

# The test image of the memory protection: the platform assembled with
# BM_SELFTEST (selftest.s, LLM.CFG selftest=) and the echo engine. Never shipped.
BM_ST_OBJS := $(foreach o,$(BM_PLAT_SRC) selftest,$(BM_BUILD)/platform-st/$(o).o)
$(BM_BUILD)/platform-st/%.o: $(BM_DIR)/platform/%.s $(BM_DIR)/platform/bm.inc $(BM_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) --defsym BM_SELFTEST=1 --defsym BM_PROMPT=1 $< -o $@
$(BM_BUILD)/selftest/image.elf: $(BM_ST_OBJS) $(BM_ENG_echo) $(BM_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(A64_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BM_DIR)/platform/link.ld $(BM_ST_OBJS) $(BM_ENG_echo) -o $@
$(BM_BUILD)/selftest/BOOTAA64.EFI: $(BM_BUILD)/selftest/image.elf
	$(A64_OBJCOPY) -O binary $< $@
	truncate -s %4096 $@

# The images' attestation on AWS (nitro.s) with a stand-in for NitroTPM, whose registers
# are a page of the guest's memory in these two (tpm.s, BM_TPMSIM; image_nitro_qemu_test.go).
# Never shipped.
$(BM_BUILD)/platform-sim/tpm.o: $(BM_DIR)/platform/tpm.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) --defsym BM_TPMSIM=1 $< -o $@
BM_SIM_OBJS := $(BM_BUILD)/platform-sim/tpm.o $(filter-out %/tpm.o,$(BM_PLAT_OBJS))
define BM_SIM_RULES
$(BM_BUILD)/tpmsim-$(1)/BOOTAA64.EFI: $$(BM_SIM_OBJS) $$(BM_ENG_$(1)) $$(BM_DIR)/platform/link.ld
	@mkdir -p $$(dir $$@)
	$$(A64_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $$(BM_DIR)/platform/link.ld $$(BM_SIM_OBJS) $$(BM_ENG_$(1)) -o $$(dir $$@)image.elf
	$$(A64_OBJCOPY) -O binary $$(dir $$@)image.elf $$@
	truncate -s %4096 $$@
endef
$(foreach t,echo asmllm-dual,$(eval $(call BM_SIM_RULES,$(t))))
.PHONY: test-baremetal-nitro-a64
test-baremetal-nitro-a64: $(BM_BUILD)/tpmsim-echo/BOOTAA64.EFI $(BM_BUILD)/tpmsim-asmllm-dual/BOOTAA64.EFI $(GGUF_DIR)/gguf.json
	cd server && TIE_ARCH=arm64 TIE_NITRO_CPU_IMAGE=$(abspath $<) \
		TIE_NITRO_ENGINE_IMAGE=$(abspath $(BM_BUILD)/tpmsim-asmllm-dual/BOOTAA64.EFI) TIE_NITRO_GGUF=$(abspath $(firstword $(BM_GGUF_MODELS))) TIE_FW=$(BM_FW) TIE_QEMU="$(BM_QEMU)" TIE_MKIMAGE=$(abspath $(BM_DIR)/mkimage.sh) \
		CGO_ENABLED=1 $(GO) test -count=1 -v -timeout 60m -tags tpmsim -run '^TestNitro(Image|Engine|PowerCuts)$$' ./internal/attest/verify

# The images with HTTPS, as a release has them: BM_TLS (tls.s) and rustls and HACL* as one object
# (shared/tls; make tls-sources first, which needs a network).
#   make baremetal-a64-tls [BM_ENGINE=echo|asmllm]
BM_TLS_LIB := $(TLS_BUILD)/tls-aarch64.o
BM_TLS_OBJS := $(foreach o,$(BM_PLAT_SRC) tls,$(BM_BUILD)/platform-tls/$(o).o)
$(BM_BUILD)/platform-tls/%.o: $(BM_DIR)/platform/%.s $(BM_DIR)/platform/bm.inc $(BM_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) --defsym BM_TLS=1 $< -o $@
$(BM_BUILD)/platform-tls/fmt.o: $(SHARED_DIR)/pow10.inc
$(BM_BUILD)/platform-tls/receipt.o: $(BM_BUILD)/exact_version.inc
# $(1) = folder, $(2) = platform objects, $(3) = engine
define BM_TLS_RULES
$(BM_BUILD)/$(1)/BOOTAA64.EFI: $(2) $$(BM_TLS_LIB) $$(BM_ENG_$(3)) $$(BM_DIR)/platform/link.ld
	@mkdir -p $$(dir $$@)
	$$(A64_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $$(BM_DIR)/platform/link.ld $(2) $$(BM_TLS_LIB) $$(BM_ENG_$(3)) -o $$(dir $$@)image.elf
	$$(A64_OBJCOPY) -O binary $$(dir $$@)image.elf $$@
	truncate -s %4096 $$@
	@ls -l $$@
endef
$(foreach t,asmllm-exact asmllm-fast asmllm-dual echo,$(eval $(call BM_TLS_RULES,tls-$(t),$(BM_TLS_OBJS),$(t))))
# for the tests: whose connections run out of memory with the first long record, and with the stand-in for NitroTPM
$(BM_BUILD)/platform-tls-small/tls.o: $(BM_DIR)/platform/tls.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) --defsym BM_TLS=1 --defsym TLS_POOL=8192 $< -o $@
$(eval $(call BM_TLS_RULES,tls-small,$(BM_BUILD)/platform-tls-small/tls.o $(filter-out %/tls.o,$(BM_TLS_OBJS)),echo))
$(foreach t,echo asmllm-dual,$(eval $(call BM_TLS_RULES,tpmsim-tls-$(t),$(BM_BUILD)/platform-sim/tpm.o $(filter-out %/tpm.o,$(BM_TLS_OBJS)),$(t))))
.PHONY: baremetal-a64-tls test-baremetal-tls-a64 test-baremetal-tls-wire-a64 test-baremetal-tls-server-a64 test-baremetal-tls-nitro-a64
baremetal-a64-tls: $(BM_BUILD)/tls-$(BM_TAG)/BOOTAA64.EFI
# test-baremetal-tls-x86 and test-baremetal-tls-nitro-x86 with these
BM_TLS_TEST = $(PYTHON) x86/baremetal/tests/tls_test.py
BM_TLS_ARGS = --efi $(BM_BUILD)/tls-echo/BOOTAA64.EFI --qemu "$(BM_QEMU)"
BM_TLS_ENG = $(BM_BUILD)/tls-asmllm-dual/BOOTAA64.EFI
test-baremetal-tls-a64: test-baremetal-tls-wire-a64 test-baremetal-tls-server-a64
test-baremetal-tls-wire-a64: tls-sources $(foreach t,tls-echo tls-asmllm-dual tls-small,$(BM_BUILD)/$(t)/BOOTAA64.EFI) $(WORKER_DEP)
	$(GO_ENV) CGO_ENABLED=0 GO111MODULE=off $(GO) build -o $(BUILD)/tls/client shared/tls/tests/client.go
	$(BM_TLS_TEST) https $(BM_TLS_ARGS) --go-client $(BUILD)/tls/client --small-efi $(BM_BUILD)/tls-small/BOOTAA64.EFI \
		--model-efi $(BM_TLS_ENG) --model $(firstword $(BM_TEST_MODELS)) --seconds $(BM_SEC_SECONDS) --seed $(BM_SEC_SEED)
	$(BM_TLS_TEST) echo $(BM_TLS_ARGS) --smp $(BM_TEST_SMP)
	$(BM_TLS_TEST) tcp $(BM_TLS_ARGS)
	$(BM_TLS_TEST) sec $(BM_TLS_ARGS) --seconds $(BM_SEC_SECONDS) --seed $(BM_SEC_SEED)
test-baremetal-tls-server-a64: tls-sources $(BM_BUILD)/tls-echo/BOOTAA64.EFI $(BM_TLS_ENG) $(A64_DUAL_TARGET) $(BUILD)/server/server $(WORKER_DEP)
	$(BM_TLS_TEST) server --efi $(BM_TLS_ENG) --qemu "$(BM_QEMU)" --linux $(A64_DUAL_TARGET) --run "$(A64_RUN)" \
		--model $(firstword $(BM_TEST_MODELS)) --smp $(BM_TEST_SMP) --go-server $(BUILD)/server/server
	$(BM_TLS_TEST) multi $(BM_TLS_ARGS) --model-efi $(BM_TLS_ENG) --model $(firstword $(BM_TEST_MODELS)) \
		--model1 $(WORKER_MODELS)/synth-q1-q4k.asmbin
	$(BM_TLS_TEST) https $(BM_TLS_ARGS) --model-efi $(BM_TLS_ENG) --model $(firstword $(BM_TEST_MODELS)) tiny
test-baremetal-tls-nitro-a64: tls-sources $(BM_BUILD)/tpmsim-tls-echo/BOOTAA64.EFI $(BM_BUILD)/tpmsim-tls-asmllm-dual/BOOTAA64.EFI $(GGUF_DIR)/gguf.json
	cd server && TIE_ARCH=arm64 TIE_IMAGE_TLS=1 TIE_NITRO_CPU_IMAGE=$(abspath $(BM_BUILD)/tpmsim-tls-echo/BOOTAA64.EFI) \
		TIE_NITRO_ENGINE_IMAGE=$(abspath $(BM_BUILD)/tpmsim-tls-asmllm-dual/BOOTAA64.EFI) TIE_NITRO_GGUF=$(abspath $(firstword $(BM_GGUF_MODELS))) TIE_FW=$(BM_FW) TIE_QEMU="$(BM_QEMU)" TIE_MKIMAGE=$(abspath $(BM_DIR)/mkimage.sh) \
		CGO_ENABLED=1 $(GO) test -count=1 -v -timeout 40m -tags tpmsim -run '^TestNitro(Image|Engine)$$' ./internal/attest/verify

# Disk image: GPT, one FAT32 EFI system partition with the image, LLM.CFG and
# the model as MODEL.BIN (the default model_path= name).
baremetal-image-a64: $(BM_EFI)
	sh $(BM_DIR)/mkimage.sh $(BM_BUILD)/$(BM_TAG)/disk.img $(BM_EFI) $(BM_CFG) \
		$(if $(filter echo,$(BM_ENGINE)),,"$(MODEL)" MODEL.BIN)

# Serial console on stdio, HTTP on 127.0.0.1:$(BM_PORT). Ctrl-A X leaves QEMU.
baremetal-run-a64: baremetal-image-a64
	$(BM_QEMU) -M virt -cpu neoverse-n2 -smp $(BM_SMP) -m $(BM_RAM) -bios $(BM_FW) \
		-drive if=none,file=$(BM_BUILD)/$(BM_TAG)/disk.img,format=raw,id=d0 \
		-device nvme,drive=d0,serial=bm0,bootindex=0 \
		$(if $(BM_MIN),-nic none,-netdev user$(comma)id=n0$(comma)hostfwd=tcp:127.0.0.1:$(BM_PORT)-:8080 -device virtio-net-pci$(comma)netdev=n0) \
		-nographic

# Console: every model x core count x machine (EL1 GICv2, GICv3, EL2), generated
# bytes equal to the Linux binary's, on the image with both modes, the one that is
# shipped (each mode by its engine_args= word: test-baremetal-dual-a64).
.PHONY: test-baremetal-console-a64
test-baremetal-console-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) console --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" $(foreach m,$(BM_TEST_MODELS),--model $(m)) --smp $(BM_TEST_SMP) \
		--machine "virt;virt,gic-version=3;virt,virtualization=on"

# The image without a network: what is linked, typed prompts, a network card that nothing touches
.PHONY: test-baremetal-min-a64 test-baremetal-min-x86
test-baremetal-min-a64: $(BM_BUILD)/min-asmllm-dual/BOOTAA64.EFI $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(WORKER_DEP)
	$(PYTHON) $(BM_DIR)/tests/min_test.py --efi $(BM_BUILD)/min-asmllm-dual/BOOTAA64.EFI --full-efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI \
		--qemu "$(BM_QEMU)" --linux $(A64_DUAL_TARGET) --run "$(A64_RUN)" --model $(firstword $(BM_TEST_MODELS))

# Server: the same requests to the bare-metal machine and to the Go front end
# driving the Linux binary; answers must agree. (The build with both modes, as it
# ships: the server names a mode, which a build with one refuses.)
test-baremetal-server-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/server/server $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) server --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" --model $(firstword $(BM_TEST_MODELS)) --smp $(BM_TEST_SMP) \
		--go-server $(BUILD)/server/server

# The other model formats the engine reads: Q4_K and Q4_0 weights
# (.asmbin v3 with a layer table) and Qwen3.5 (.asmbin v3), console output
# against the Linux binary; then the HTTP comparison on the Qwen3.5 model,
# whose chat template ids come from the engine.
BM_MORE_MODELS ?= $(WORKER_MODELS)/synth-q1-q4k.asmbin $(WORKER_MODELS)/synth-q2-q40.asmbin \
                  $(GOLDEN_Q35)/models/synth-q1-v3.asmbin
test-baremetal-models-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/server/server $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) console --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" $(foreach m,$(BM_MORE_MODELS),--model $(m)) --smp $(BM_TEST_SMP)
	$(PYTHON) $(BM_TEST_PY) server --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" --model $(GOLDEN_Q35)/models/synth-q1-v3.asmbin --smp $(BM_TEST_SMP) \
		--go-server $(BUILD)/server/server

# --- GGUF (aarch64/gguf.s) -----------------------------------------------------
# gen_gguf.py writes small Qwen3-shaped GGUF files (python3 + numpy);
# gguf_test.py requires the engine to print for each the bytes it prints for
# the .asmbin scripts/gguf_to_asmbin.py makes of it (exact build, fast build
# with every kernel), and to refuse the broken ones with their one line.
#   make test-gguf-a64
#   make test-gguf-quant     the script's conversions against the gguf package and export_weights.py
#                            (python3 + numpy only; part of test-gguf-a64)
#   make test-gguf-real-a64 GGUF=x.gguf [GGUF_ASMBIN=export.asmbin]   a real file (slow under emulation)
GGUF_DIR ?= $(BUILD)/gguf
.PHONY: test-gguf-a64 test-gguf-real-a64 test-gguf-quant
$(GGUF_DIR)/gguf.json: $(A64_DIR)/tests/gen_gguf.py $(A64_DIR)/tests/qwen3_chat_template.jinja \
                       $(A64_DIR)/tests/qwen35_chat_template.jinja $(wildcard $(A64_DIR)/tests/qwen3_chat_template_*.jinja) \
                       $(A64_DIR)/tests/smollm2_chat_template.jinja $(A64_DIR)/tests/granite31_chat_template.jinja
	$(PYTHON) $(A64_DIR)/tests/gen_gguf.py --out $(GGUF_DIR)

test-gguf-quant:
	$(PYTHON) $(A64_DIR)/tests/gguf_quant_test.py

test-gguf-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(A64_DUAL_TARGET) $(GGUF_DIR)/gguf.json test-gguf-quant $(WORKER_DEP)
	$(PYTHON) $(A64_DIR)/tests/gguf_test.py --dir $(GGUF_DIR) --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET) --dual $(A64_DUAL_TARGET)
	$(PYTHON) $(A64_DIR)/tests/table_runs_test.py --bin $(A64_DUAL_TARGET) --run "$(A64_RUN)" --base $(GGUF_DIR)/synth-g1.gguf --llama $(GGUF_DIR)/synth-sm1.gguf \
		--asmbin $(WORKER_MODELS)/synth-s1-v2.asmbin

# --- Mixture of experts (aarch64/moe.inc; GGUF qwen35moe, Qwen3.6-35B-A3B; qwen3next;
# qwen3moe, Qwen3-30B-A3B) ---
# gen_moe_gguf.py writes small qwen35moe, qwen3next and qwen3moe files (router ties, Q8_0
# and Q4_K_M-shaped experts, grouped DeltaNet heads, refusals); moe_test.py runs the exact
# and fast builds against scripts/gguf_ref.py, across thread counts and prompt modes.
#   make test-moe-a64
MOE_DIR ?= $(BUILD)/moe
.PHONY: test-moe-a64
$(MOE_DIR)/moe.json: $(A64_DIR)/tests/gen_moe_gguf.py $(A64_DIR)/tests/gen_gguf.py \
                     $(A64_DIR)/tests/qwen36_chat_template.jinja $(A64_DIR)/tests/qwen3next_chat_template.jinja \
                     $(A64_DIR)/tests/qwen3_chat_template.jinja $(A64_DIR)/tests/qwen3codernext_chat_template.jinja $(A64_DIR)/tests/qwen3n_chat_template.jinja $(A64_DIR)/tests/qwen3coder_chat_template.jinja
	$(PYTHON) $(A64_DIR)/tests/gen_moe_gguf.py --out $(MOE_DIR)

test-moe-a64: $(A64_TARGET) $(MOE_DIR)/moe.json
	$(PYTHON) $(A64_DIR)/tests/moe_test.py --dir $(MOE_DIR) --run "$(A64_RUN)" \
		--bin $(A64_TARGET) --bin "$(A64_TARGET) --fast"

# the x86 engine with its AVX-512 VNNI (where the CPU has them) and AVX2 rows
.PHONY: test-moe-x86
test-moe-x86: $(Q35_TARGET) $(MOE_DIR)/moe.json
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/moe_test.py --dir $(MOE_DIR) --run "$(X86_RUN)" --same --bin $(Q35_TARGET) --bin "$(Q35_TARGET) --kernel avx2"

# The ARMv8.0 build (A64_PORTABLE=1, built in its own directory) on Q8_0, Q4_0 and Q4_K models,
# .asmbin and GGUF, under a CPU model without dotprod and LSE: nothing ends with SIGILL, and
# the exact build gives the bytes of PORTABLE_REF, the default exact build, run under A64_RUN
# (aarch64/tests/portable_test.py; PORTABLE_REF= leaves that out, as on a CPU without dotprod).
#   make test-portable-a64 [PORTABLE_RUN="qemu-aarch64 -cpu cortex-a72"]
PORTABLE_BUILD  ?= $(BUILD)/portable
PORTABLE_REF    ?= $(A64_EXACT_TARGET)
PORTABLE_RUN    ?= $(if $(strip $(A64_RUN)),qemu-aarch64 -cpu cortex-a72)
PORTABLE_MAKE    = $(MAKE) --no-print-directory A64_PORTABLE=1 Q8_VARIANT=15 BUILD=$(PORTABLE_BUILD) \
                   A64_RUN="$(PORTABLE_RUN)"
.PHONY: test-portable-a64 portable-a64 test-portable-guard-a64
portable-a64:
	$(PORTABLE_MAKE) inference-a64-exact inference-a64-fast

# matmul.s itself refuses the kernels the ARMv8.0 build cannot hold (four rows per pass, run-time
# selection), whichever target asks for them; the one- and two-row variants assemble.
PORTABLE_REFUSED := var/matmul-v16.o var/matmul-v19.o rt/matmul.o tune/r4/matmul.o
test-portable-guard-a64:
	$(PORTABLE_MAKE) -s $(foreach v,1 2 15,$(PORTABLE_BUILD)/a64/var/matmul-v$(v).o)
	@for o in $(PORTABLE_REFUSED); do \
		if $(PORTABLE_MAKE) -s TUNE_NAME=r4 TUNE="Q8T_R=4" $(PORTABLE_BUILD)/a64/$$o > $(PORTABLE_BUILD)/guard.log 2>&1; then \
			echo "FAIL  $$o assembled in an A64_PORTABLE build"; exit 1; fi; \
		grep -q 'Error: A64_PORTABLE: ' $(PORTABLE_BUILD)/guard.log || { cat $(PORTABLE_BUILD)/guard.log; exit 1; }; \
		echo "PASS  $$o refused: $$(grep -o 'A64_PORTABLE: .*' $(PORTABLE_BUILD)/guard.log | head -1)"; \
	done

# The fast ARMv8.0 kernels give the bytes of the same variant's sdot build: the kernel drivers
# on the golden inputs and on random matrices (fast_kernels.py; the portable V1 also equals the
# exact kernel, that is x86; fast_q4_kernels.py: the Q4 kernels of both builds side by side
# under A64_RUN, which runs either, then the portable ones against the portable exact driver
# under PORTABLE_RUN), then the engines on the e2e matrix (same_bytes.py). The sdot build runs under
# A64_RUN, the portable build under PORTABLE_RUN. PORTABLE_E2E filters the cases.
PORTABLE_VARIANTS := 1 2 15
PORTABLE_E2E      ?= $(E2E)
PORTABLE_VDIR     := $(PORTABLE_BUILD)/a64/var
.PHONY: test-portable-fast-a64 test-portable-fast-kernels-a64 test-portable-fast-e2e-a64
test-portable-fast-kernels-a64: $(A64_KT) $(foreach v,$(PORTABLE_VARIANTS),$(A64_VDIR)/kt_a64-v$(v)) $(GOLDEN_DEP)
	$(PORTABLE_MAKE) $(foreach v,$(PORTABLE_VARIANTS),$(PORTABLE_VDIR)/kt_a64-v$(v)) $(PORTABLE_BUILD)/a64/kt_a64
	$(PYTHON) $(FAST_PY) --exact-kt $(A64_KT) --var-dir $(A64_VDIR) --variants "$(PORTABLE_VARIANTS)" \
		--tuned "$(foreach v,$(PORTABLE_VARIANTS),portable-v$(v):$(if $(filter 1,$(v)),1,2):$(PORTABLE_VDIR)/kt_a64-v$(v))" \
		--a64-run "$(A64_RUN)" --tuned-run "$(PORTABLE_RUN)" --golden $(GOLDEN)
	$(PYTHON) $(Q4_PY) --exact-kt $(A64_KT) --kt v2:$(A64_VDIR)/kt_a64-v2 \
		$(foreach v,$(PORTABLE_VARIANTS),--kt portable-v$(v):$(PORTABLE_VDIR)/kt_a64-v$(v)) \
		--a64-run "$(A64_RUN)" --golden $(GOLDEN)
	$(PYTHON) $(Q4_PY) --exact-kt $(PORTABLE_BUILD)/a64/kt_a64 \
		$(foreach v,$(PORTABLE_VARIANTS),--kt portable-v$(v):$(PORTABLE_VDIR)/kt_a64-v$(v)) \
		--a64-run "$(PORTABLE_RUN)" --golden $(GOLDEN)

test-portable-fast-e2e-a64: $(foreach v,$(PORTABLE_VARIANTS),$(A64_VDIR)/asm-llm-v$(v)) $(GOLDEN_E2E_DEP)
	$(PORTABLE_MAKE) $(foreach v,$(PORTABLE_VARIANTS),$(PORTABLE_VDIR)/asm-llm-v$(v))
	@set -e; for v in $(PORTABLE_VARIANTS); do \
		$(PYTHON) $(A64_DIR)/tests/same_bytes.py --a $(A64_VDIR)/asm-llm-v$$v --run "$(A64_RUN)" \
			--b $(PORTABLE_VDIR)/asm-llm-v$$v --run-b "$(PORTABLE_RUN)" --golden $(GOLDEN_E2E) \
			--filter "$(PORTABLE_E2E)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS)); done

test-portable-fast-a64: test-portable-fast-kernels-a64 test-portable-fast-e2e-a64

# The exact ARMv8.0 build against the x86 recordings: every kernel group, the e2e matrix with
# the Q4 models and the Qwen3.5 matrix with its Q4_0 slots (byte-identical, as test-e2e-a64 and
# test-q35-e2e-a64), and test_math against NumPy.
PORTABLE_E2E_EXACT ?=
.PHONY: test-portable-kernels-a64 test-portable-e2e-a64 test-portable-q35-e2e-a64 test-portable-math-a64
test-portable-kernels-a64: $(GOLDEN_DEP)
	$(PORTABLE_MAKE) $(PORTABLE_BUILD)/a64/kt_a64 $(PORTABLE_BUILD)/a64/test_math
	$(PYTHON) $(A64_DIR)/tests/cmp_golden.py --a64 $(PORTABLE_BUILD)/a64/kt_a64 \
		--test-math $(PORTABLE_BUILD)/a64/test_math --a64-run "$(PORTABLE_RUN)" --golden $(GOLDEN)

test-portable-e2e-a64: portable-a64 $(GOLDEN_E2E_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(PORTABLE_BUILD)/a64/exact/asm-llm --run "$(PORTABLE_RUN)" \
		--golden $(GOLDEN_E2E) --filter '$(PORTABLE_E2E_EXACT)' --timeout $(E2E_TIMEOUT) \
		$(if $(E2E_JOBS),-j $(E2E_JOBS)) $(E2E_FLAGS)

test-portable-q35-e2e-a64: portable-a64 $(GOLDEN_Q35_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(PORTABLE_BUILD)/a64/exact/asm-llm --run "$(PORTABLE_RUN)" \
		--golden $(GOLDEN_Q35) --filter "$(Q35)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-portable-math-a64:
	$(PORTABLE_MAKE) test-math-a64

# The thread pool with LL/SC in place of the LSE instructions: the stress driver's configurations,
# the usable-CPU rule, the worker protocol (the fast ARMv8.0 build).
.PHONY: test-portable-pool-a64
test-portable-pool-a64: $(WORKER_DEP)
	$(PORTABLE_MAKE) test-tp-stress-a64-all
	$(PORTABLE_MAKE) test-cpus-a64 WORKER_MODELS=$(abspath $(WORKER_MODELS))
	$(PORTABLE_MAKE) test-worker-a64 WORKER_MODELS=$(abspath $(WORKER_MODELS))

test-portable-a64: portable-a64 test-portable-guard-a64 $(PORTABLE_REF) $(WORKER_DEP) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(A64_DIR)/tests/portable_test.py --exact $(PORTABLE_BUILD)/a64/exact/asm-llm \
		--fast $(PORTABLE_BUILD)/a64/fast/asm-llm --models $(WORKER_MODELS) --gguf $(GGUF_DIR) \
		$(if $(wildcard $(GOLDEN_Q35)/models/synth-q6-v3-q40.asmbin),--q35-models $(GOLDEN_Q35)/models) \
		$(if $(PORTABLE_REF),--ref-exact $(PORTABLE_REF) --ref-run "$(A64_RUN)") \
		--run "$(PORTABLE_RUN)" --objdump $(A64_PREFIX)objdump

# The accuracy test of the GPU's fast kernels (scripts/quality/gpu_accuracy.py), without a GPU: its limits
# on made-up runs, its files and calls with stand-ins for tieops and llama-perplexity.
.PHONY: test-gpu-accuracy
test-gpu-accuracy:
	$(PYTHON) scripts/quality/test_gpu_accuracy.py

# quality.py (perplexity and per-token agreement with llama.cpp, scripts/quality/) on the generated
# files against the numpy reference; LLAMA_PERPLEXITY=<built llama-perplexity> adds a run with the real one.
.PHONY: test-quality
test-quality: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) scripts/quality/test_quality.py --dir $(GGUF_DIR) --run "$(A64_RUN)" \
		--fast $(A64_FAST_TARGET) --exact $(A64_EXACT_TARGET) \
		$(if $(LLAMA_PERPLEXITY),--llama-perplexity "$(LLAMA_PERPLEXITY)")

# Llama 3.x, Mistral v0.3, SmolLM2, Qwen2 / Qwen2.5 (Qwen2.5-Coder, DeepSeek-R1-Distill-Qwen),
# Granite 3.x and Phi-4-mini GGUF files: tokenizer, chat template, logits against
# scripts/arch_ref.py (numpy; jinja2 for the template check), a greedy answer. Real files
# only, given by path.
#   make test-arch-a64 ARCH_GGUF="Llama-3.2-1B-Instruct-Q8_0.gguf qwen2.5-0.5b-instruct-q8_0.gguf"
ARCH_GGUF ?=
.PHONY: test-arch-a64 test-arch-tok-a64
test-arch-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET)
	@test -n "$(strip $(ARCH_GGUF))" || { echo "test-arch-a64: give ARCH_GGUF=\"file.gguf ...\""; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/arch_test.py $(foreach f,$(ARCH_GGUF),--gguf $(f)) --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET) $(ARCH_TEST_FLAGS)

# SentencePiece vocabularies (tokenizer.ggml.model llama: Mistral v0.3): small llama files with a
# made-up vocabulary and, with SPM_VOCAB, a real file's (its first megabytes are enough), against
# scripts/arch_ref.py: raw and chat prompt ids, READY, logits, the bytes of a fixed answer, refusals.
#   make test-spm-a64 [SPM_VOCAB=Mistral-7B-Instruct-v0.3-Q8_0.gguf]
SPM_VOCAB ?=
.PHONY: test-spm-a64
test-spm-a64: $(A64_TARGET)
	$(PYTHON) $(A64_DIR)/tests/spm_test.py --run "$(A64_RUN)" --bin exact=$(A64_TARGET) \
		--bin "fast=$(A64_TARGET) --fast" $(if $(SPM_VOCAB),--vocab-from $(SPM_VOCAB)) $(SPM_TEST_FLAGS)

.PHONY: test-spm-x86
test-spm-x86: $(TARGET)
	$(PYTHON) $(A64_DIR)/tests/spm_test.py --run "$(X86_RUN)" --bin x86=$(TARGET) \
		$(if $(SPM_VOCAB),--vocab-from $(SPM_VOCAB)) $(SPM_TEST_FLAGS)

# SmolLM2 and Granite (tokenizer.ggml.pre smollm / refact) without their weights: a small
# random model with a real file's vocabulary, merges, chat template and scales (only the
# file's key / value table is read, so its first megabytes will do), through arch_test.py
# --synth: READY, 100+ tokenizer texts against arch_ref.py and Hugging Face `tokenizers`,
# the chat prompt, logits, two slots.
#   make test-arch-tok-a64 ARCH_TOK="SmolLM2-1.7B-Instruct-Q8_0.gguf granite-3.1-2b-instruct-Q8_0.gguf"
ARCH_TOK     ?=
ARCH_TOK_DIR ?= $(BUILD)/arch-tok
test-arch-tok-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET)
	@test -n "$(strip $(ARCH_TOK))" || { echo "test-arch-tok-a64: give ARCH_TOK=\"file.gguf ...\""; exit 1; }
	@mkdir -p $(ARCH_TOK_DIR)
	$(foreach f,$(ARCH_TOK),$(PYTHON) $(A64_DIR)/tests/gen_gguf.py --out $(ARCH_TOK_DIR) --tokenizer-from $(f) \
		--name $(notdir $(f)).tok.gguf &&) true
	$(PYTHON) $(A64_DIR)/tests/arch_test.py --synth $(foreach f,$(ARCH_TOK),--gguf $(ARCH_TOK_DIR)/$(notdir $(f)).tok.gguf) \
		--run "$(A64_RUN)" --bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET)

# Phi-4-mini's architecture (GGUF phi3) on generated files: READY, logits and greedy tokens
# against scripts/arch_ref.py, chat and raw token ids, refusals (aarch64/tests/phi3_test.py;
# numpy, jinja2 for the template check). PHI3_VOCAB (a Phi-4-mini GGUF file, or its first
# megabytes) adds a small model with the real vocabulary: hand-written, random and
# scripts/eval_texts texts against the reference tokenizer (and Hugging Face tokenizers
# when installed).
#   make test-phi3-a64 [PHI3_VOCAB=microsoft_Phi-4-mini-instruct-Q8_0.gguf]
PHI3_VOCAB ?=
.PHONY: test-phi3-a64
test-phi3-a64: $(A64_TARGET)
	$(PYTHON) $(A64_DIR)/tests/phi3_test.py --out $(BUILD)/phi3 --run "$(A64_RUN)" \
		--bin exact=$(A64_TARGET) --bin "fast=$(A64_TARGET) --fast" \
		$(if $(PHI3_VOCAB),--vocab-from $(PHI3_VOCAB) $(PRETOK_TEXTS))

# Granite 4.0-H (GGUF granitehybrid: Mamba-2 and attention layers), Granite 4.1 and 4.2
# (granite: the dbrx and granite-docling pre-tokenizers, templates 14 to 16): small generated
# files (aarch64/tests/granite_test.py) against scripts/arch_ref.py: logits after prompts of 5,
# 17 and 40 tokens (Q8_0 and Q4_K / Q5_K / Q6_K matrices, one and two B / C groups), the same
# bytes at 1 and 3 threads, one token at a time and in chunks, and from every exact binary
# given; token ids, chat ids, refusals (experts, RoPE, conv kernel, state size).
#   make test-granite-a64          exact and fast builds (under qemu on x86 hosts)
#   make test-granite-x86          the x86 engine
.PHONY: test-granite-a64 test-granite-x86
test-granite-a64: $(A64_TARGET)
	$(PYTHON) $(A64_DIR)/tests/granite_test.py --out $(BUILD)/granite --run "$(A64_RUN)" \
		--bin exact=$(A64_TARGET) --bin "fast=$(A64_TARGET) --fast"

test-granite-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/granite_test.py --out $(BUILD)/granite-x86 --run "$(X86_RUN)" --bin x86=$(TARGET) \
		--bin "fastx86=$(TARGET) --fast"


# Nemotron 3 Nano (GGUF nemotron_h: each layer one Mamba-2, attention or ReLU^2 FFN block;
# nemotron_h_moe: sigmoid-routed experts in the FFN blocks): small generated files
# (aarch64/tests/nemotron_test.py) against scripts/arch_ref.py: logits after prompts of 5, 17
# and 40 tokens (Q5_0 / Q8_0 and Q4_K / Q6_K matrices), the same bytes at 1 and 3 threads, one
# token at a time and in chunks, and from every exact binary given; token ids (tekken, pixtral,
# BOS), chat ids, refusals.
#   make test-nemotron-a64         exact and fast builds (under qemu on x86 hosts)
#   make test-nemotron-x86         the x86 engine
# Under qemu the ARM exact build also runs as on a CPU without i8mm (Neoverse N1), and the
# x86 engine also with its AVX2 kernels: the same bytes.
.PHONY: test-nemotron-a64 test-nemotron-x86
NEMOTRON_N1 = $(if $(strip $(A64_RUN)),--native "n1=$(A64_RUN_N1) $(A64_TARGET)",)
test-nemotron-a64: $(A64_TARGET)
	$(PYTHON) $(A64_DIR)/tests/nemotron_test.py --out $(BUILD)/nemotron --run "$(A64_RUN)" \
		--bin exact=$(A64_TARGET) --bin "fast=$(A64_TARGET) --fast" $(NEMOTRON_N1) $(NEMOTRON_TEST_ARGS)

test-nemotron-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/nemotron_test.py --out $(BUILD)/nemotron-x86 --run "$(X86_RUN)" --bin x86=$(TARGET) \
		--bin "avx2=$(TARGET) --kernel avx2" --bin "fastx86=$(TARGET) --fast" $(NEMOTRON_TEST_ARGS)


# Gemma 4 dense (GGUF gemma4): small generated files (sliding-window and global layers,
# softcapping, a BPE vocabulary with merges; one of Q4_K, Q5_K and Q6_K matrices) against a
# NumPy forward pass of llama.cpp's graph (aarch64/tests/gemma_test.py): token ids, chat ids,
# logits at 24 and 1,100 positions (past the window and one attention chunk), the same bytes at
# 1 and 3 threads and from every binary given, prompts read in chunks against one token at a
# time, refusals (E2B / E4B, 26B-A4B, missing keys).
#   make test-gemma-a64            exact and fast builds (under qemu on x86 hosts)
#   make test-gemma-x86            the x86 engine
.PHONY: test-gemma-a64 test-gemma-x86
test-gemma-a64: $(A64_TARGET)
	$(PYTHON) $(A64_DIR)/tests/gemma_test.py --out $(BUILD)/gemma --run "$(A64_RUN)" \
		--bin exact=$(A64_TARGET) --bin "fast=$(A64_TARGET) --fast" --bin "fastn=$(A64_TARGET) --fast-native"

test-gemma-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/gemma_test.py --out $(BUILD)/gemma-x86 --run "$(X86_RUN)" --bin x86=$(TARGET) \
		--bin "x86avx2=$(TARGET) --kernel avx2" --bin "fastn=$(TARGET) --fast-native" \
		--bin "fastnavx2=$(TARGET) --fast-native --kernel avx2"


# gpt-oss (GGUF gpt-oss): small generated files (MXFP4 experts with top-k routing and the
# clamped SwiGLU, attention sinks, sliding-window and full layers, YaRN RoPE, the harmony
# template and a BPE vocabulary with its special tokens; one file with edge-case MXFP4 scales
# and zero blocks) against a NumPy forward pass of llama.cpp's graph
# (aarch64/tests/gptoss_test.py): token ids, chat ids, logits at 24 and 700 positions, the
# same bytes at 1 and 3 threads and from every binary given, prompts read in chunks against
# one token at a time, refusals.
#   make test-gptoss-a64           exact and fast builds (under qemu on x86 hosts)
#   make test-gptoss-x86           the x86 engine (also with --kernel avx2)
.PHONY: test-gptoss-a64 test-gptoss-x86
test-gptoss-a64: $(A64_TARGET)
	$(PYTHON) $(A64_DIR)/tests/gptoss_test.py --out $(BUILD)/gptoss --run "$(A64_RUN)" \
		--bin exact=$(A64_TARGET) --bin "fast=$(A64_TARGET) --fast" --bin "fastn=$(A64_TARGET) --fast-native"

test-gptoss-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/gptoss_test.py --out $(BUILD)/gptoss-x86 --run "$(X86_RUN)" --bin x86=$(TARGET) \
		--bin "x86avx2=$(TARGET) --kernel avx2" --bin "fastn=$(TARGET) --fast-native"


# Muse Glimmer (GGUF muse-glimmer): small generated files (three sliding-window layers to a full
# one without RoPE, a gate on the attention output, two norm epsilons, softcapping, 16 query heads
# to a KV head, an untied LM head; one all Q4_K as the real files, one a mix) against a NumPy
# forward pass of llama.cpp's graph (aarch64/tests/muse_test.py): token ids, chat ids, logits at 24
# and 700 positions, the same bytes at 1 and 3 threads and from every binary given, prompts read
# in chunks against one token at a time, refusals.
#   make test-muse-a64             exact and fast builds (under qemu on x86 hosts)
#   make test-muse-x86             the x86 engine (also with --kernel avx2)
.PHONY: test-muse-a64 test-muse-x86
test-muse-a64: $(A64_TARGET)
	$(PYTHON) $(A64_DIR)/tests/muse_test.py --out $(BUILD)/muse --run "$(A64_RUN)" \
		--bin exact=$(A64_TARGET) --bin "fast=$(A64_TARGET) --fast" --bin "fastn=$(A64_TARGET) --fast-native"

test-muse-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/muse_test.py --out $(BUILD)/muse-x86 --run "$(X86_RUN)" --bin x86=$(TARGET) \
		--bin "x86avx2=$(TARGET) --kernel avx2" --bin "fastn=$(TARGET) --fast-native" \
		--bin "fastnavx2=$(TARGET) --fast-native --kernel avx2" --bin "fast=$(TARGET) --fast"


# Inkling 2 (GGUF inkling2_loop): small generated files (NVFP4, Q4_K and Q8_0 experts, a loop of
# layers with its control matrices, attention residuals, short convolutions, a bias per distance,
# the effort template and a BPE vocabulary) against a NumPy forward pass of llama.cpp's graph
# (aarch64/tests/inkling_test.py): token ids, chat ids, logits, the same bytes at 1 and 3 threads
# and from every binary given, prompts read in chunks against one token at a time, refusals.
#   make test-inkling-a64          exact and fast builds (under qemu on x86 hosts)
#   make test-inkling-x86          the x86 engine (also with --kernel avx2)
.PHONY: test-inkling-a64 test-inkling-x86
test-inkling-a64: $(A64_TARGET)
	$(PYTHON) $(A64_DIR)/tests/inkling_test.py --out $(BUILD)/inkling --run "$(A64_RUN)" \
		--bin exact=$(A64_TARGET) --bin "fast=$(A64_TARGET) --fast" --bin "fastn=$(A64_TARGET) --fast-native"

test-inkling-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/inkling_test.py --out $(BUILD)/inkling-x86 --run "$(X86_RUN)" --bin x86=$(TARGET) \
		--bin "x86avx2=$(TARGET) --kernel avx2" --bin "fastn=$(TARGET) --fast-native"


test-gguf-real-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(A64_DUAL_TARGET)
	$(PYTHON) $(A64_DIR)/tests/gguf_test.py --real "$(GGUF)" $(if $(GGUF_ASMBIN),--real-asmbin "$(GGUF_ASMBIN)") \
		--run "$(A64_RUN)" --bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET) --dual $(A64_DUAL_TARGET)

# The x86 engines' GGUF loader (shared/gguf.asm, x86-64 hosts): the same generated files, each
# against the .asmbin `scripts/gguf_to_asmbin.py --widen` makes of it (the default build on the
# Qwen3 files, the Qwen3.5 build on the Qwen3.5 ones), and the refusals with the ARM64 engine's
# lines. GGUF_IMAGE=1 (needs gdb) also compares the image the loader builds with that .asmbin.
#   make test-gguf-x86 [GGUF_IMAGE=1] [GGUF_A64=1: Qwen3.5 Q4_K files byte for byte against the ARM64 exact build]
#   make test-gguf-real-x86 GGUF=x.gguf [GGUF_ASMBIN=export.asmbin] [GGUF_IMAGE=1]
# tie check on the generated files: what it refuses, the chat
# template test and rewrite, and the engine on a rewritten file (same bytes).
.PHONY: test-tie
test-tie: $(TARGET) $(GGUF_DIR)/gguf.json $(BUILD)/tie
	$(PYTHON) scripts/test_tie.py --dir $(GGUF_DIR) --bin $(TARGET) --tie $(BUILD)/tie

# The quality check (scripts/eval_quant.py) and the calibration tool
# (scripts/make_imatrix.py) on tiny checkpoints: numpy only, no engine, a second.
.PHONY: test-eval
test-eval:
	cd scripts && $(PYTHON) -B -m unittest test_token_redirect test_qemu_file test_artifact_access test_golden_pack test_tie_fidelity test_eval_quant_checkpoint test_eval_quant_model_labels test_eval_short_texts \
		test_eval_mixed test_eval_stream test_eval_thread_policy test_causal_attention test_reference_head_dim \
		test_calibration_atomic test_calibration_text_only test_imatrix_activations

# Both CPU loaders on files with one fault (scripts/test_gguf_faults.py): the same line, or the
# same answer and logits. Small generated files of every family; needs both architectures'
# engines, one of them through qemu-user.
FAULT_DIR := $(BUILD)/faults
FAULT_FILES ?= $(GGUF_DIR)/synth-g4-mix.gguf $(GGUF_DIR)/synth-u1-untied.gguf $(GGUF_DIR)/synth-gr1.gguf $(GGUF_DIR)/synth-sm1.gguf \
	$(GGUF_DIR)/synth-y1-yarn.gguf $(GGUF_DIR)/synth-q3-q4km.gguf $(MOE_DIR)/synth-m2-q4km.gguf $(MOE_DIR)/synth-n1.gguf \
	$(MOE_DIR)/synth-q2-q4km.gguf $(FAULT_DIR)/qwen4/synth-q3-udq4km.gguf
# All in one runs on a machine of either kind, and emulates the other for hours. In two halves
# (nightly.yml) it takes minutes: make gguf-faults-x86 on x86 writes what those engines say of every
# file to $(FAULT_JSON), then make test-gguf-faults-a64 with that file on ARM64 makes the same files and compares.
FAULT_JSON ?= $(BUILD)/gguf-faults-x86.json
FAULT_JOBS ?= $(shell nproc 2>/dev/null || echo 4)
FAULT_ALL = $(FAULT_DIR)/gemma/synth-*.gguf $(FAULT_DIR)/muse/synth-mu.gguf $(FAULT_DIR)/muse/synth-mu-f.gguf $(FAULT_DIR)/gptoss/synth-*.gguf $(FAULT_DIR)/deepseek/synth-ds.gguf \
	$(FAULT_DIR)/inkling/synth-ink-s.gguf $(FAULT_DIR)/granite/synth-*.gguf $(FAULT_DIR)/nemotron/synth-*.gguf $(FAULT_DIR)/phi3/synth-*.gguf $(FAULT_FILES)
.PHONY: test-gguf-faults gguf-faults-files gguf-faults-x86 test-gguf-faults-a64
gguf-faults-files: $(A64_EXACT_TARGET) $(GGUF_DIR)/gguf.json $(MOE_DIR)/moe.json
	for t in gemma muse gptoss inkling granite nemotron; do $(PYTHON) $(A64_DIR)/tests/$${t}_test.py --out $(FAULT_DIR)/$$t --only none || exit 1; done
	$(PYTHON) $(A64_DIR)/tests/phi3_test.py --out $(FAULT_DIR)/phi3 --bin none=true > /dev/null 2>&1 || true
	$(PYTHON) $(A64_DIR)/tests/gen_qwen4_gguf.py --out $(FAULT_DIR)/qwen4
	$(PYTHON) $(A64_DIR)/tests/gen_deepseek_gguf.py --out $(FAULT_DIR)/deepseek

test-gguf-faults: $(TARGET) $(Q35_TARGET) gguf-faults-files
	$(PYTHON) scripts/test_gguf_faults.py --a64 $(A64_EXACT_TARGET) --a64-run "$(A64_RUN)" --x86 $(TARGET) --x86-35 $(Q35_TARGET) \
		--x86-run "$(X86_RUN)" --jobs $(FAULT_JOBS) $(FAULT_ALL)

gguf-faults-x86: $(TARGET) $(Q35_TARGET) gguf-faults-files
	$(PYTHON) scripts/test_gguf_faults.py --x86 $(TARGET) --x86-35 $(Q35_TARGET) --x86-run "$(X86_RUN)" --jobs $(FAULT_JOBS) \
		--json $(FAULT_JSON) $(FAULT_ALL)

test-gguf-faults-a64: gguf-faults-files
	$(PYTHON) scripts/test_gguf_faults.py --a64 $(A64_EXACT_TARGET) --a64-run "$(A64_RUN)" --jobs $(FAULT_JOBS) \
		--with $(FAULT_JSON) $(FAULT_ALL)

# A model file is hostile.  test-hostile-files: the changes to small generated files that once made an engine crash
# or hang (tests/hostile), on this machine's engines, with a guard behind every block of memory (scripts/guard_run.c).
# fuzz-files: those, then changes at random to GGUF and .asmbin files of every family, for FUZZ_FILES_SECONDS; what
# fails is kept in $(FUZZ_FILES_KEEP), and belongs in tests/hostile with the fix.  Native: x86-64 or ARM64 Linux.
.PHONY: test-hostile-files fuzz-files hostile-asmbin
GUARD_RUN := $(BUILD)/guard_run
# (GUARD= : without it, for a run that something else traces, scripts/ci/needed/reads.py)
GUARD ?= --guard $(GUARD_RUN)
FUZZ_FILES_SECONDS ?= 600
FUZZ_FILES_SEED ?= 1
FUZZ_FILES_JOBS ?= $(FAULT_JOBS)
FUZZ_FILES_KEEP ?= $(BUILD)/fuzz-files
HOSTILE_BINS = $(if $(filter x86_64,$(HOST_ARCH)),--x86 $(TARGET) --x86-35 $(Q35_TARGET),--a64 $(A64_DUAL_TARGET))
HOSTILE_DEPS := $(GUARD_RUN) $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_DUAL_TARGET))
$(GUARD_RUN): scripts/guard_run.c
	mkdir -p $(BUILD)
	$(CC) -O2 -o $@ $<
hostile-asmbin:
	$(PYTHON) $(A64_DIR)/tests/gen_synth_model.py --out $(BUILD)/asmbin --shapes s1,s2 --q4 q0-q40e,q1-mixk,q2-mix0
	$(PYTHON) $(A64_DIR)/tests/gen_synth_model.py --out $(BUILD)/asmbin35 --arch qwen35 --shapes q2,q3

# a qwen4exp or deepseek41 file runs with its table only (fuzz_gguf.py's --ple)
QWEN4_TABLES := $(FAULT_DIR)/qwen4/synth-ple-iq4nl.gguf $(FAULT_DIR)/qwen4/synth-ple-q8.gguf
DEEPSEEK_TABLE := $(FAULT_DIR)/deepseek/synth-ds.gguf.ple
HOSTILE_TINY := $(BUILD)/hostile/synth-q0-tiny.gguf
$(HOSTILE_TINY): $(A64_DIR)/tests/gen_moe_gguf.py $(A64_DIR)/tests/gen_gguf.py
	$(PYTHON) $(A64_DIR)/tests/gen_moe_gguf.py --tiny --out $(BUILD)/hostile
test-hostile-files: $(HOSTILE_DEPS) $(HOSTILE_TINY)
	$(PYTHON) $(A64_DIR)/tests/gemma_test.py --out $(FAULT_DIR)/gemma --only none
	$(PYTHON) $(A64_DIR)/tests/inkling_test.py --out $(FAULT_DIR)/inkling --only none
	$(PYTHON) $(A64_DIR)/tests/gen_qwen4_gguf.py --out $(FAULT_DIR)/qwen4
	$(PYTHON) scripts/fuzz_gguf.py $(HOSTILE_BINS) $(GUARD) --replay tests/hostile $(FAULT_DIR)/gemma/synth-*.gguf $(FAULT_DIR)/inkling/synth-ink-s.gguf $(FAULT_DIR)/qwen4/synth-q1.gguf $(QWEN4_TABLES) $(HOSTILE_TINY)
	$(PYTHON) $(A64_DIR)/tests/gen_synth_model.py --out $(BUILD)/asmbin35 --arch qwen35 --shapes q2,q3
	$(PYTHON) scripts/fuzz_asmbin.py --bin $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET),$(A64_DUAL_TARGET)) $(GUARD) \
		--replay tests/hostile-asmbin $(BUILD)/asmbin35/synth-*.asmbin
	$(PYTHON) -B gpu/arm64/tests/table_test.py --cpu $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET),$(A64_DUAL_TARGET))
	$(MAKE) test-long-texts
	$(PYTHON) $(A64_DIR)/tests/state_memory_test.py $(if $(filter x86_64,$(HOST_ARCH)),--bin $(TARGET) --bin35 $(Q35_TARGET),--bin $(A64_DUAL_TARGET))
	$(PYTHON) scripts/test_gguf_to_asmbin.py
	$(MAKE) test-widths WIDTHS_BIG=
	$(MAKE) test-writes
	$(MAKE) test-model-check
	$(MAKE) test-real-headers

# The checks refuse none of the real files: what the headers of the GGUF rows of scripts/dist/models.tsv say, recorded in
# tests/real-headers.json.xz (no download), on this machine's engines.  After a new row or pin: scripts/record_real_headers.py
.PHONY: test-real-headers
test-real-headers: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_DUAL_TARGET))
	$(PYTHON) scripts/test_real_headers.py $(if $(filter x86_64,$(HOST_ARCH)),--x86 $(TARGET) --x86-35 $(Q35_TARGET),--a64 $(A64_DUAL_TARGET))

# Every reader of a model file on the same files (tests/readers/run.py): each key that a reader's source reads and each kind of
# tensor with other numbers, for every family.  readers-files makes the files; test-readers-cpu asks this machine's CPU engine and
# tie check, test-readers-gpu the GPU engines without a GPU (x86-64 Linux), beside what the CPU engine said if that ran before.
# READERS=--every: all of the numbers, not one of each kind.
.PHONY: readers-files test-readers-cpu test-readers-gpu test-readers-nv test-readers-mac
READERS ?=
READERS_DIR := $(BUILD)/readers
READERS_RUN = $(PYTHON) tests/readers/run.py $(GUARD) --go $(BUILD)/tie --jobs $(FAULT_JOBS) $(READERS)
readers-files: hostile-asmbin $(if $(filter Linux,$(shell uname -s)),$(GUARD_RUN)) $(BUILD)/tie $(HOSTILE_TINY) $(GGUF_DIR)/gguf.json $(MOE_DIR)/moe.json
	$(PYTHON) tests/exact/gpu/gen_fam_gguf.py --out $(BUILD)/hostile-gpu
	mkdir -p $(BUILD)/hostile-gpu/golden
	$(PYTHON) tests/exact/models_test.py --lib-dir $(BUILD)/hostile-gpu/golden/lib --save $(BUILD)/hostile-gpu/golden --only qwen4-ud > /dev/null
	$(PYTHON) tests/readers/small.py $(foreach f,llama:ll-g4 qwen2:q2-g4 qwen3moe:q3moe-g4 qwen35:q35-g4 qwen35moe:q35moe-g4,$(BUILD)/hostile-gpu/synth-$(lastword $(subst :, ,$(f))).gguf $(READERS_DIR)/$(firstword $(subst :, ,$(f))).gguf) \
		$(MOE_DIR)/synth-n1.gguf $(READERS_DIR)/qwen3next.gguf $(BUILD)/hostile-gpu/golden/qwen4-ud.gguf $(READERS_DIR)/qwen4exp.gguf
	$(PYTHON) aarch64/tests/gen_deepseek_gguf.py --out $(READERS_DIR) --joined
	for f in qwen35 llama; do cp $(READERS_DIR)/$$f.gguf $(READERS_DIR)/numbers-$$f.gguf; done
test-readers-cpu: $(HOSTILE_DEPS) readers-files
	$(READERS_RUN) $(HOSTILE_BINS) --json $(READERS_DIR)/cpu.json
	$(PYTHON) tests/readers/same_test.py $(GUARD) $(HOSTILE_BINS)
# on a Mac, whose GPU isn't asked for anything: tie-metal's trace build (scripts/metal/build.sh)
test-readers-mac: readers-files
	sh scripts/metal/build.sh trace
	$(PYTHON) tests/readers/run.py --metal build/metal/trace/tie-metal --jobs $(FAULT_JOBS) $(READERS)
	$(PYTHON) tests/readers/same_test.py --metal build/metal/trace/tie-metal
test-readers-nv: readers-files
	$(PYTHON) tests/readers/run.py --nv --jobs $(FAULT_JOBS) $(READERS)
	$(PYTHON) tests/readers/same_test.py --nv
test-readers-gpu: readers-files
	sh scripts/gpu/null_linux.sh
	sh scripts/gpu/ops.sh > /dev/null
	sh scripts/gpu/trace/link.sh ops $(BUILD)/hostile-gpu/tieops-trace
	$(READERS_RUN) --gpu $(BUILD)/gpu/vfio/null-linux/tie-gpu --trace $(BUILD)/hostile-gpu/tieops-trace $(addprefix --with ,$(wildcard $(READERS_DIR)/cpu.json))
	$(PYTHON) tests/readers/same_test.py $(GUARD) --gpu $(BUILD)/gpu/vfio/null-linux/tie-gpu --trace $(BUILD)/hostile-gpu/tieops-trace

fuzz-files: $(HOSTILE_DEPS) $(HOSTILE_TINY) gguf-faults-files hostile-asmbin
	$(PYTHON) scripts/fuzz_gguf.py $(HOSTILE_BINS) $(GUARD) --replay tests/hostile $(FAULT_DIR)/gemma/synth-*.gguf $(FAULT_DIR)/inkling/synth-ink-s.gguf $(FAULT_DIR)/qwen4/synth-q1.gguf $(QWEN4_TABLES) $(HOSTILE_TINY)
	$(PYTHON) scripts/fuzz_gguf.py $(HOSTILE_BINS) $(GUARD) --seconds $(FUZZ_FILES_SECONDS) --seed $(FUZZ_FILES_SEED) \
		--jobs $(FUZZ_FILES_JOBS) --keep $(FUZZ_FILES_KEEP) $(FAULT_ALL) $(QWEN4_TABLES) $(DEEPSEEK_TABLE)
	$(PYTHON) scripts/fuzz_asmbin.py --bin $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_DUAL_TARGET)) $(GUARD) \
		--seconds $$(($(FUZZ_FILES_SECONDS) / 4)) --seed $(FUZZ_FILES_SEED) --jobs $(FUZZ_FILES_JOBS) --keep $(FUZZ_FILES_KEEP) \
		$(BUILD)/asmbin/synth-*.asmbin
	$(PYTHON) scripts/fuzz_asmbin.py --bin $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET),$(A64_DUAL_TARGET)) $(GUARD) \
		--seconds $$(($(FUZZ_FILES_SECONDS) / 4)) --seed $(FUZZ_FILES_SEED) --jobs $(FUZZ_FILES_JOBS) --keep $(FUZZ_FILES_KEEP) \
		$(BUILD)/asmbin35/synth-*.asmbin

.PHONY: test-gguf-x86 test-gguf-real-x86
$(TARGET)-dbg: $(P1_OBJS)
	$(LD) $(filter-out -s,$(LDFLAGS)) $(P1_OBJS) -o $@
$(Q35_TARGET)-dbg: $(Q35_OBJS)
	$(LD) $(filter-out -s,$(LDFLAGS)) $(Q35_OBJS) -o $@
GGUF_X86_DEP = $(TARGET) $(Q35_TARGET) $(if $(GGUF_IMAGE),$(TARGET)-dbg $(Q35_TARGET)-dbg) \
	$(if $(GGUF_A64),$(A64_EXACT_TARGET))
test-gguf-x86: $(GGUF_X86_DEP) $(GGUF_DIR)/gguf.json $(WORKER_DEP)
	$(PYTHON) scripts/test_gguf.py --dir $(GGUF_DIR) --bin $(TARGET) --bin35 $(Q35_TARGET) \
		$(if $(GGUF_IMAGE),--image) $(if $(GGUF_A64),--a64 $(A64_EXACT_TARGET) --a64-run "$(A64_RUN)")
	$(PYTHON) $(A64_DIR)/tests/table_runs_test.py --bin $(TARGET) --base $(GGUF_DIR)/synth-g1.gguf --llama $(GGUF_DIR)/synth-sm1.gguf \
		--asmbin $(WORKER_MODELS)/synth-s1-v2.asmbin

# Llama 3.x and Qwen2 / Qwen2.5 GGUF files on the x86 engine (default build): the checks of
# test-arch-a64 (aarch64/tests/arch_test.py against scripts/arch_ref.py), native.
#   make test-arch-x86 ARCH_GGUF="Llama-3.2-1B-Instruct-Q8_0.gguf qwen2.5-0.5b-instruct-q8_0.gguf"
.PHONY: test-arch-x86
test-arch-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	@test -n "$(strip $(ARCH_GGUF))" || { echo "test-arch-x86: give ARCH_GGUF=\"file.gguf ...\""; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/arch_test.py $(foreach f,$(ARCH_GGUF),--gguf $(f)) --run "$(X86_RUN)" \
		--bin x86=$(TARGET) $(ARCH_TEST_FLAGS)

# SmolLM2 and Granite 3.x on the x86 engine (default build): test-arch-tok-a64's generated
# models with each file's tokenizer, native.
#   make test-arch-tok-x86 ARCH_TOK="SmolLM2-1.7B-Instruct-Q8_0.gguf granite-3.1-2b-instruct-Q8_0.gguf"
.PHONY: test-arch-tok-x86
test-arch-tok-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	@test -n "$(strip $(ARCH_TOK))" || { echo "test-arch-tok-x86: give ARCH_TOK=\"file.gguf ...\""; exit 1; }
	@mkdir -p $(ARCH_TOK_DIR)
	$(foreach f,$(ARCH_TOK),$(PYTHON) $(A64_DIR)/tests/gen_gguf.py --out $(ARCH_TOK_DIR) --tokenizer-from $(f) \
		--name $(notdir $(f)).tok.gguf &&) true
	$(PYTHON) $(A64_DIR)/tests/arch_test.py --synth $(foreach f,$(ARCH_TOK),--gguf $(ARCH_TOK_DIR)/$(notdir $(f)).tok.gguf) \
		--run "$(X86_RUN)" --bin x86=$(TARGET)

# Phi-4-mini (GGUF phi3) on the x86 engine (default build): test-phi3-a64's generated files, native.
#   make test-phi3-x86 [PHI3_VOCAB=microsoft_Phi-4-mini-instruct-Q8_0.gguf]
.PHONY: test-phi3-x86
test-phi3-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/phi3_test.py --out $(BUILD)/phi3 --run "$(X86_RUN)" --bin x86=$(TARGET) \
		$(if $(PHI3_VOCAB),--vocab-from $(PHI3_VOCAB) $(PRETOK_TEXTS))

test-gguf-real-x86: $(GGUF_X86_DEP)
	$(PYTHON) scripts/test_gguf.py --real "$(GGUF)" $(if $(GGUF_ASMBIN),--real-asmbin "$(GGUF_ASMBIN)") \
		--bin $(TARGET) --bin35 $(Q35_TARGET) $(if $(GGUF_IMAGE),--image)

# --pretok against the reference tokenizer (Hugging Face `tokenizers`, a Python
# package the test needs; without it the test prints SKIP): the generated GGUF
# files' vocabulary, hand-written cases and scripts/eval_texts, once on a
# Qwen3-shaped file (Qwen3's expression) and once on a Qwen3.5-shaped one
# (Qwen3.5's: combining marks are letters). Defaults and switches of both
# builds on the hand-written cases.
#   make test-pretok-a64 [PRETOK_GGUF=file.gguf] [PRETOK_GGUF35=file.gguf]
#   make test-pretok-a64 PRETOK_GGUF35=small.gguf PRETOK_JSON35=tokenizer.json
#       a real tokenizer.json as the Qwen3.5 reference; small.gguf from
#       gen_gguf.py --tokenizer-from a real Qwen3.5 GGUF (PRETOK_JSON: the same for Qwen3)
PRETOK_GGUF ?= $(GGUF_DIR)/synth-p1.gguf
PRETOK_GGUF35 ?= $(GGUF_DIR)/synth-p35.gguf
PRETOK_TEXTS := --texts $(wildcard scripts/eval_texts/*.txt)
.PHONY: test-pretok-a64
test-pretok-a64: $(A64_TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(A64_DIR)/tests/pretok_test.py --bin $(A64_TARGET) --fast "$(A64_TARGET) --fast" \
		--gguf $(PRETOK_GGUF) $(if $(PRETOK_JSON),--tokenizer-json $(PRETOK_JSON)) --run "$(A64_RUN)" $(PRETOK_TEXTS)
	$(PYTHON) $(A64_DIR)/tests/pretok_test.py --bin $(A64_TARGET) --fast "$(A64_TARGET) --fast" \
		--gguf $(PRETOK_GGUF35) $(if $(PRETOK_JSON35),--tokenizer-json $(PRETOK_JSON35)) --run "$(A64_RUN)" $(PRETOK_TEXTS)
	$(PYTHON) $(A64_DIR)/tests/pretok_test.py --bin $(A64_TARGET) \
		--gguf $(PRETOK_GGUF35) $(if $(PRETOK_JSON35),--tokenizer-json $(PRETOK_JSON35)) --run "$(A64_RUN)" --asmbin

# The x86 engines' --pretok against the same references, on the .asmbin made of
# the same GGUF files (x86-64 hosts): the default build on the Qwen3 file, the
# Qwen3.5 build on the Qwen3.5 file
.PHONY: test-pretok-x86
test-pretok-x86: $(TARGET) $(Q35_TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(A64_DIR)/tests/pretok_test.py --bin $(TARGET) --gguf $(PRETOK_GGUF) --asmbin \
		$(if $(PRETOK_JSON),--tokenizer-json $(PRETOK_JSON)) $(PRETOK_TEXTS)
	$(PYTHON) $(A64_DIR)/tests/pretok_test.py --bin $(Q35_TARGET) --gguf $(PRETOK_GGUF35) --asmbin \
		$(if $(PRETOK_JSON35),--tokenizer-json $(PRETOK_JSON35)) $(PRETOK_TEXTS)

# Prompts of more than 8192 bytes: the ids of a piece longer than its room for
# tokens against a BPE in Python on the model's merge table, with and without
# --pretok and with the chat template; prompts of more tokens than the buffer
# (the larger of 8192 and -c) refused (exit status 3). long_ctx.asmbin: a
# context of 8448.
.PHONY: test-long-prompt-x86 test-long-prompt-a64
# TEST_LONG_GGUF="file.gguf ...": real Llama 3.x / Qwen2 GGUF files, their chat templates.
TEST_LONG_GGUF ?=
test-long-prompt-x86: $(TARGET) $(SYNTH_DIR)/models.json
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) scripts/test_long_prompt.py --bin $(TARGET) --model $(SYNTH_DIR)/long_ctx.asmbin --run "$(X86_RUN)" \
		$(foreach f,$(TEST_LONG_GGUF),--gguf $(f))
test-long-prompt-a64: $(A64_TARGET) $(SYNTH_DIR)/models.json
	$(PYTHON) scripts/test_long_prompt.py --bin $(A64_TARGET) --model $(SYNTH_DIR)/long_ctx.asmbin --run "$(A64_RUN)" \
		$(foreach f,$(TEST_LONG_GGUF),--gguf $(f))

# Texts of 200,000 characters through the worker: the ids that a reference gives them, with each kind of tokenizer; refused for
# their length alone when their tokens don't fit the context (scripts/test_long_text.py; the engine runs on this machine's kind of
# CPU, or under A64_RUN).  TEST_LONG_TEXT="--time": also how long one MiB of hard texts takes.
# TEST_LONG_TEXT="--real file.gguf tokenizer.json": a real vocabulary against Hugging Face's tokenizers (pip install tokenizers==0.23.3)
.PHONY: test-long-text-x86 test-long-text-a64
TEST_LONG_TEXT ?=
test-long-text-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) scripts/test_long_text.py --bin $(TARGET) --run "$(X86_RUN)" $(TEST_LONG_TEXT)
test-long-text-a64: $(A64_TARGET)
	$(PYTHON) scripts/test_long_text.py --bin $(A64_TARGET) --run "$(A64_RUN)" $(TEST_LONG_TEXT)

# Command-line errors (missing value, unknown option, unexpected argument:
# exit status 1 with the usage text) and -h / --help (usage on stdout, exit
# status 0), the same on both engines
.PHONY: test-cli-x86 test-cli-a64
test-cli-x86: $(TARGET)
	ASMLLM_RUN="$(X86_RUN)" $(PYTHON) scripts/test_inference_cli.py $(TARGET)
test-cli-a64: $(A64_TARGET)
	ASMLLM_RUN="$(A64_RUN)" $(PYTHON) scripts/test_inference_cli.py $(A64_TARGET)

# The load step: models streamed into the layouts of forced kernels, files the
# engine refuses, and a case the load step leaves to the engine.
BM_LOAD_MODELS ?= $(WORKER_MODELS)/synth-s1-v2.asmbin $(WORKER_MODELS)/synth-q1-q4k.asmbin \
                  $(WORKER_MODELS)/synth-q0-q40e.asmbin $(GOLDEN_Q35)/models/synth-q1-v3.asmbin \
                  $(GGUF_DIR)/synth-g1.gguf $(GGUF_DIR)/synth-g4-mix.gguf
test-baremetal-load-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(GGUF_DIR)/gguf.json $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) load --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" $(foreach m,$(BM_LOAD_MODELS),--model $(m)) --smp 2

# The model check (platform/verify.s): the models with their check files (tie-crc)
# boot and give the Linux binary's bytes, also through an interleaved layout and
# at 4 KiB and 8 MiB blocks; a zeroed tail, a flipped byte, a cut-short or
# foreign check file and a cut-short model each stop the boot with their own
# line; no check file boots unverified; verify=0 skips the check; the state
# in /v1/internal/boot. First the two check-file writers against each other.
BM_VERIFY_MODELS ?= $(WORKER_MODELS)/synth-s1-v2.asmbin $(WORKER_MODELS)/synth-q1-q4k.asmbin $(GGUF_DIR)/synth-g1.gguf
.PHONY: test-baremetal-verify-a64 test-baremetal-verify-x86
test-baremetal-verify-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/tie-crc $(GGUF_DIR)/gguf.json $(WORKER_DEP)
	TIE_CRC=$(BUILD)/tie-crc $(PYTHON) scripts/test_tiecrc.py
	$(PYTHON) $(BM_TEST_PY) verify --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" $(foreach m,$(BM_VERIFY_MODELS),--model $(m)) --smp 2 --tie-crc $(BUILD)/tie-crc

# A model stored in parts, as one of 4 GiB or more is (platform/parts.s), with
# parts of a few MB: 2, 3 and 20 of them give the Linux binary's bytes; a part
# missing, short, one too many, swapped or changed stops the boot, named; no
# check file, verify=0; /v1/internal/boot and a receipt of the whole file.
BM_PARTS_MODELS ?= $(WORKER_MODELS)/synth-s1-v2.asmbin $(GGUF_DIR)/synth-g1.gguf
.PHONY: test-baremetal-parts-a64 test-baremetal-parts-x86
test-baremetal-parts-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/tie-crc $(GGUF_DIR)/gguf.json $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) parts --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" $(foreach m,$(BM_PARTS_MODELS),--model $(m)) --smp 2 --tie-crc $(BUILD)/tie-crc

# A model file over 4 GiB in parts of the real size (sparse, as test-bigfile's; about
# 9 GB of disk under TMPDIR while it runs; x86: a guest of 8 GiB). Not in the suites.
.PHONY: test-baremetal-bigfile-a64 test-baremetal-bigfile-x86
test-baremetal-bigfile-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/tie-crc $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) bigfile --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" --model $(firstword $(BM_PARTS_MODELS)) --smp 2 --mem 3G --timeout 1200 --tie-crc $(BUILD)/tie-crc

# a message of 200,000 characters through the image, against the Go front end with the Linux engine
.PHONY: test-baremetal-long-text-a64
test-baremetal-long-text-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/server/server
	$(PYTHON) $(BM_DIR)/tests/long_text_test.py --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) --run "$(A64_RUN)" \
		--qemu "$(BM_QEMU)" --go-server $(BUILD)/server/server

# As test-baremetal-vocab-x86
.PHONY: test-baremetal-vocab-a64
test-baremetal-vocab-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(Q35_ONE)
	$(PYTHON) $(BM_TEST_PY) vocab --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --smp 2 --model $(Q35_ONE)

# The default (both-mode) image: each mode picked by engine_args= in LLM.CFG gives the
# Linux binary's bytes with the same flag (released images: engine_args=--fast).
test-baremetal-dual-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) load --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" $(foreach m,$(BM_TEST_MODELS),--model $(m)) --smp 2 \
		--engine-opts=--fast --engine-opts=--exact --engine-opts=--fast-prompt \
		"--engine-opts=--fast --kernel il16sdot --q4-kernel q4il"

# Exact mode (no engine_args= word, --exact, --exact-q6) on GGUF files with Q6_K
# tensors through the image (docs/EXACT.md): the load
# step lays the model out for the mode before
# the engine starts (main.s mode_settle), and the engine refuses a model laid
# out for another mode (loader.s ld_layout_key); console bytes against the
# Linux binary with the same words.
BM_GGUF_MODELS ?= $(GGUF_DIR)/synth-g4-mix.gguf $(GGUF_DIR)/synth-u3-q6k.gguf $(GGUF_DIR)/synth-g3-q6k.gguf
.PHONY: test-baremetal-gguf-a64
test-baremetal-gguf-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_TEST_PY) load --models-only --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI \
		--linux $(A64_DUAL_TARGET) --run "$(A64_RUN)" $(foreach m,$(BM_GGUF_MODELS),--model $(m)) --smp 2 \
		--engine-opts= --engine-opts=--exact --engine-opts=--exact-q6 --engine-opts=--fast

test-baremetal-echo-a64: $(BM_BUILD)/echo/BOOTAA64.EFI
	$(PYTHON) $(BM_TEST_PY) echo --efi $(BM_BUILD)/echo/BOOTAA64.EFI --smp $(BM_TEST_SMP)

# TCP against a peer driven by hand (tests/tcp_test.py): lost and repeated
# segments, port scans, abandoned handshakes, port reuse, resets, bursts
# and, with the real engine at work on an answer, connections opened meanwhile
test-baremetal-tcp-a64: $(BM_BUILD)/echo/BOOTAA64.EFI $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(WORKER_DEP)
	$(PYTHON) $(BM_DIR)/tests/tcp_test.py --efi $(BM_BUILD)/echo/BOOTAA64.EFI
	$(PYTHON) $(BM_DIR)/tests/tcp_test.py --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI \
		--model $(firstword $(BM_TEST_MODELS)) busy

# The image against a hostile peer on the same wire (tests/sec_test.py):
# malformed frames, segments, requests and JSON bodies, and a seeded fuzz
# pass of BM_SEC_SECONDS; the image must report no fault and keep answering
BM_SEC_SECONDS ?= 20
BM_SEC_SEED    ?= 1
test-baremetal-sec-a64: $(BM_BUILD)/echo/BOOTAA64.EFI
	$(PYTHON) $(BM_DIR)/tests/sec_test.py --efi $(BM_BUILD)/echo/BOOTAA64.EFI \
		--seconds $(BM_SEC_SECONDS) --seed $(BM_SEC_SEED)

# The watchdog (platform/watchdog.s): an engine that hangs, one that only takes long, the
# limit on restarts in a row; EL1, and EL2 for the restart itself
.PHONY: test-baremetal-wd-a64 test-baremetal-wd-x86 test-baremetal-wd-gpu
test-baremetal-wd-a64: $(BM_BUILD)/echo/BOOTAA64.EFI $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(WORKER_DEP) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_DIR)/tests/wd_test.py --qemu "$(BM_QEMU)" --efi $(BM_BUILD)/echo/BOOTAA64.EFI \
		--model-efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --model $(firstword $(BM_TEST_MODELS)) --gguf $(GGUF_DIR)/synth-g1.gguf
	$(PYTHON) $(BM_DIR)/tests/wd_test.py --qemu "$(BM_QEMU)" --efi $(BM_BUILD)/echo/BOOTAA64.EFI \
		--machine virt,virtualization=on hang limit

# Memory protection: writes to code and constants and execution of data, heap
# and stack fault; a stack overflow stops at its guard page (EL1 and EL2)
test-baremetal-wx-a64: $(BM_BUILD)/selftest/BOOTAA64.EFI
	$(PYTHON) $(BM_DIR)/tests/wx_test.py --efi $(BM_BUILD)/selftest/BOOTAA64.EFI \
		--machine "virt;virt,virtualization=on"

# Keyed numbers and what the stack accepts from the wire (tests/net_test.py):
# SipHash-2-4 against the reference vectors, ISNs with RNDR and with the
# fallback secret, SYN cookies under a flood, DHCP and ARP from a hostile neighbour
test-baremetal-net-a64: $(BM_BUILD)/echo/BOOTAA64.EFI $(BM_BUILD)/selftest/BOOTAA64.EFI
	$(PYTHON) $(BM_DIR)/tests/net_test.py --efi $(BM_BUILD)/echo/BOOTAA64.EFI \
		--selftest-efi $(BM_BUILD)/selftest/BOOTAA64.EFI

# More than one request at a time (tests/multi_test.py), the shipped image (exact
# mode): requests in the engine's slots against the same requests alone, streamed
# or not; health during a long generation; queue_size= and its 503; clients that leave;
# a Q4_K model (one slot); what a slot keeps of its last prompt; slow and stalled readers (echo engine)
test-baremetal-multi-a64: $(BM_BUILD)/echo/BOOTAA64.EFI $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(WORKER_DEP) $(GGUF_DIR)/gguf.json $(BUILD)/server/server \
                          $(if $(filter aarch64,$(HOST_ARCH)),$(A64_DUAL_TARGET))
	$(PYTHON) $(BM_DIR)/tests/multi_test.py --efi $(BM_BUILD)/echo/BOOTAA64.EFI --kept $(GGUF_DIR)/synth-g1.gguf $(GGUF_DIR)/synth-q1.gguf \
		--model-efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --model $(firstword $(BM_TEST_MODELS)) \
		--model1 $(WORKER_MODELS)/synth-q1-q4k.asmbin $(if $(filter aarch64,$(HOST_ARCH)),--go-server $(BUILD)/server/server --linux $(A64_DUAL_TARGET)) $(BM_MULTI_ARGS)

# The bearer token from the instance metadata service (tests/md_test.py): a
# stand-in for each cloud's service on the host, reached through QEMU's user
# network; user data with and without TIE_API_KEY, api_key= of LLM.CFG as fallback,
# no answer, a silent service, no ARP answer, oversized and malformed answers
test-baremetal-md-a64: $(BM_BUILD)/echo/BOOTAA64.EFI
	$(PYTHON) $(BM_DIR)/tests/md_test.py --efi $(BM_BUILD)/echo/BOOTAA64.EFI

# the stop request (power button over QMP, HTTP route) on the GED and PL061 machines
test-baremetal-power-a64: $(BM_BUILD)/echo/BOOTAA64.EFI $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(WORKER_DEP) test-power-scan-a64
	$(PYTHON) $(BM_TEST_PY) power --efi $(BM_BUILD)/echo/BOOTAA64.EFI \
		--model-efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --model $(firstword $(BM_TEST_MODELS))

# ENA driver against a device model (tests/ena_mock.s), no hardware: admin
# commands, descriptors and ring arithmetic checked against the reference layouts.
$(BM_BUILD)/ena_mock.o: $(BM_DIR)/tests/ena_mock.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@

$(BM_BUILD)/ena_mock: $(BM_BUILD)/ena_mock.o $(BM_BUILD)/platform/ena.o $(BM_BUILD)/platform/util.o
	$(A64_LD) -static $^ -o $@

test-ena-a64: $(BM_BUILD)/ena_mock
	$(PYTHON) $(BM_DIR)/tests/ena_test.py --bin $(BM_BUILD)/ena_mock --run "$(A64_RUN)"

# fmt.s (the embeddings and rerank numbers, exp) against the Go server's own
# strconv / encoding/json output and exactExp, as a Linux program; needs Go.
# The table of powers of ten is checked against its generator.
FMT_N ?= 100000
$(BM_BUILD)/fmt_drv.o: $(BM_DIR)/tests/fmt_drv.s
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@

$(BM_BUILD)/fmt_drv: $(BM_BUILD)/fmt_drv.o $(BM_BUILD)/platform/fmt.o
	$(A64_LD) -static $^ -o $@

# The text of the numbers in answers (server/internal/decimal; docs/EXACT.md, "How numbers are written"): every float32
.PHONY: test-decimal
test-decimal:
	cd server && DECIMAL_ALL=1 $(GO) test -count=1 -v -timeout 60m ./internal/decimal

test-fmt-a64: $(BM_BUILD)/fmt_drv
	$(PYTHON) scripts/gen_pow10.py --check
	$(PYTHON) $(BM_DIR)/tests/fmt_test.py --bin $(BM_BUILD)/fmt_drv --run "$(A64_RUN)" --n $(FMT_N) --go $(GO)

# The images' chat templates (shared/chat_rules.inc through aarch64/chat.inc and
# shared/chat.inc), as Linux programs, against the Go server's (server/template.go,
# archtmpl.go): the same prompt for random conversations over every kind,
# the same reply for random token streams; needs Go.
.PHONY: test-chat-a64 test-chat-x86 test-baremetal-chat-a64 test-baremetal-chat-x86
$(BM_BUILD)/chat_drv: $(BM_DIR)/tests/chat_drv.s $(A64_DIR)/chat.inc $(SHARED_DIR)/chat_rules.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@.o
	$(A64_LD) -static $@.o -o $@
test-chat-a64: $(BM_BUILD)/chat_drv
	cd server && CHAT_DRV="$(strip $(A64_RUN) $(abspath $<))" $(GO_TEST) -count=1 -run '^TestChatAsm$$' .

# A small generated file of each family (gen_gguf.py, and the generators of the
# families' engine tests): CHAT_REQUESTS of bm_test.py to the image and to the Go
# front end driving the Linux binary; the answers and the token counts must agree.
CHAT_DIR ?= $(BUILD)/chat-models
CHAT_FAMILIES := gemma/synth-gm muse/synth-mu gptoss/synth-go inkling/synth-ink granite/synth-g41 granite/synth-g42 granite/synth-gh-k \
                 nemotron/synth-nm-k nemotron/synth-nm35 phi3/synth-phi3-k phi3/synth-phi4 spm/spm-made-rand
# each with room and tokens for functions (gen_tools.py), in $(CHAT_DIR)/t
CHAT_MADE   := $(CHAT_FAMILIES:%=$(CHAT_DIR)/%.gguf) $(addprefix $(GGUF_DIR)/,synth-gr1.gguf synth-gr30.gguf synth-sm1.gguf synth-ll31.gguf synth-g4-mix.gguf synth-q3n.gguf)
CHAT_MADE35 := $(GGUF_DIR)/synth-q1.gguf $(GGUF_DIR)/synth-q8-head.gguf
CHAT_MOE35  := $(CHAT_DIR)/moe/synth-n1.gguf $(CHAT_DIR)/moe/synth-q1.gguf $(CHAT_DIR)/moe/synth-q3-2507.gguf $(CHAT_DIR)/moe/synth-q4-coder.gguf
CHAT_MODELS ?= $(addprefix $(CHAT_DIR)/t/,$(notdir $(CHAT_MADE)))
CHAT_Q35    ?= $(addprefix $(CHAT_DIR)/t/,$(notdir $(CHAT_MADE35))) $(addprefix $(CHAT_DIR)/t/moe/,$(notdir $(CHAT_MOE35)))
$(CHAT_DIR)/stamp: $(GGUF_DIR)/gguf.json $(addprefix $(A64_DIR)/tests/,gen_tools.py gemma_test.py muse_test.py gptoss_test.py inkling_test.py granite_test.py nemotron_test.py \
                   phi3_test.py spm_test.py gen_gguf.py gen_moe_gguf.py)
	for f in gemma muse gptoss inkling granite nemotron phi3 spm; do mkdir -p $(CHAT_DIR)/$$f; done
	for f in gemma muse gptoss inkling granite nemotron; do \
		$(PYTHON) $(A64_DIR)/tests/$${f}_test.py --out $(CHAT_DIR)/$$f --only none || exit 1; done
	$(PYTHON) $(A64_DIR)/tests/phi3_test.py --out $(CHAT_DIR)/phi3 --bin none=true > /dev/null || [ -s $(CHAT_DIR)/phi3/synth-phi3-k.gguf ]
	$(PYTHON) $(A64_DIR)/tests/spm_test.py --keep $(CHAT_DIR)/spm --bin none=true > /dev/null || [ -s $(CHAT_DIR)/spm/spm-made-rand.gguf ]
	$(PYTHON) $(A64_DIR)/tests/gen_moe_gguf.py --out $(CHAT_DIR)/moe
	$(PYTHON) $(A64_DIR)/tests/gen_tools.py $(CHAT_DIR)/t $(CHAT_MADE) $(CHAT_MADE35)
	$(PYTHON) $(A64_DIR)/tests/gen_tools.py $(CHAT_DIR)/t/moe $(CHAT_MOE35)
	touch $@
test-baremetal-chat-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/server/server $(GGUF_DIR)/gguf.json $(CHAT_DIR)/stamp
	$(PYTHON) $(BM_TEST_PY) chat --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" $(foreach m,$(CHAT_MODELS) $(CHAT_Q35),--model $(m)) --smp 2 --go-server $(BUILD)/server/server $(if $(CHAT_PART),--share $(CHAT_PART))

# Every tensor format of every family through the image's load step, in both modes: the Linux binary's text.  -cpu neoverse-n2 has
# i8mm, which lays out rows in groups for the CPUs that have it
.PHONY: test-baremetal-formats-a64
test-baremetal-formats-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(GGUF_DIR)/gguf.json $(CHAT_DIR)/stamp
	ls $(CHAT_DIR)/*/synth-*.gguf $(CHAT_DIR)/spm/spm-*.gguf $(GGUF_DIR)/synth-*.gguf | grep -v '^$(CHAT_DIR)/t/' | \
		xargs -P $$(( ($$(nproc) + 1) / 2 )) -I{} $(PYTHON) $(BM_TEST_PY) formats --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI \
			--linux $(A64_DUAL_TARGET) --run "$(A64_RUN)" --model {} --smp 2

# Replay receipts from the image: the Go front end's bytes, tie replay, the refusals
.PHONY: test-baremetal-receipt-a64
test-baremetal-receipt-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/server/server $(BUILD)/tie $(WORKER_DEP) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_TEST_PY) receipt --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" --model $(firstword $(BM_TEST_MODELS)) --gguf $(GGUF_DIR)/synth-u3-q6k.gguf --smp $(BM_TEST_SMP) \
		--go-server $(BUILD)/server/server

# platform/sha256.s against the official vectors and hashlib, as a Linux program
.PHONY: test-sha256-a64
$(BM_BUILD)/sha256_drv.o: $(BM_DIR)/tests/sha256_drv.s
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@
$(BM_BUILD)/sha256_drv: $(BM_BUILD)/sha256_drv.o $(BM_BUILD)/platform/sha256.o
	$(A64_LD) $^ -o $@
test-sha256-a64: $(BM_BUILD)/sha256_drv
	$(PYTHON) $(BM_DIR)/tests/sha256_test.py --bin $< --run "$(A64_RUN)"

# an answer's text as a client gets it and its hash in the receipt: platform/http.s and receipt.s in a
# Linux program that calls nothing else of theirs, on the cases of tests/receipt/text.json
.PHONY: test-receipt-text-a64
$(BM_BUILD)/text_drv.o: $(BM_DIR)/tests/text_drv.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@
$(BM_BUILD)/text_drv: $(BM_BUILD)/text_drv.o $(addprefix $(BM_BUILD)/platform/,http.o receipt.o sha256.o util.o steer.o)
	$(A64_LD) --unresolved-symbols=ignore-all $^ -o $@
test-receipt-text-a64: $(BM_BUILD)/text_drv
	$(PYTHON) $(BM_DIR)/tests/text_test.py --bin $< --run "$(A64_RUN)"

# power.s's scan of the ACPI tables on tables built by the test (QEMU's and an
# AWS Graviton's layout), as a Linux program
$(BM_BUILD)/power_scan.o: $(BM_DIR)/tests/power_scan.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) -march=armv8.2-a+lse -I$(BM_DIR)/platform -I$(SHARED_DIR) $< -o $@
$(BM_BUILD)/power_scan: $(BM_BUILD)/power_scan.o $(BM_BUILD)/platform/power.o $(BM_BUILD)/platform/util.o
	$(A64_LD) -static $^ -o $@
test-power-scan-a64: $(BM_BUILD)/power_scan
	$(PYTHON) $(BM_DIR)/tests/power_test.py --bin $(BM_BUILD)/power_scan --run "$(A64_RUN)"

# pci.s and smmu.s on PCI layouts built by the test: several ECAM windows and segments, an AWS c8g's among them
$(BM_BUILD)/pci_scan.o: $(BM_DIR)/tests/pci_scan.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) -march=armv8.2-a+lse -I$(BM_DIR)/platform -I$(SHARED_DIR) $< -o $@
$(BM_BUILD)/pci_scan: $(BM_BUILD)/pci_scan.o $(BM_BUILD)/platform/pci.o $(BM_BUILD)/platform/smmu.o
	$(A64_LD) -static $^ -o $@
test-pci-a64: $(BM_BUILD)/pci_scan
	$(PYTHON) $(BM_DIR)/tests/pci_test.py --bin $(BM_BUILD)/pci_scan --run "$(A64_RUN)"

# VMBus, netvsc and the shutdown channel against a model of the Hyper-V host
# (tests/hv_mock.s + hv_test.py), no Hyper-V: hypercalls, channel messages,
# ring buffers, NVSP and RNDIS checked against the reference layouts, then a
# seeded fuzz pass (HV_FUZZ_ITERS, HV_SEED; the x86 section sets them).
$(BM_BUILD)/hv_mock.o: $(BM_DIR)/tests/hv_mock.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@

$(BM_BUILD)/hv_mock: $(BM_BUILD)/hv_mock.o $(BM_BUILD)/platform/vmbus.o $(BM_BUILD)/platform/netvsc.o \
                     $(BM_BUILD)/platform/hv_ic.o $(BM_BUILD)/platform/power.o $(BM_BUILD)/platform/util.o
	$(A64_LD) -static $^ -o $@

test-hyperv-a64: $(BM_BUILD)/hv_mock
	$(PYTHON) $(BM_DIR)/tests/hv_test.py --bin $(BM_BUILD)/hv_mock --run "$(A64_RUN)" \
		--fuzz-iters $(HV_FUZZ_ITERS) --seed $(HV_SEED)

# gVNIC driver against a device model (tests/gvnic_mock.s), no hardware: probe
# (PCI, MSI-X), admin commands, both queue formats with either addressing,
# checked against the reference layouts.
$(BM_BUILD)/gvnic_mock.o: $(BM_DIR)/tests/gvnic_mock.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@

$(BM_BUILD)/gvnic_mock: $(BM_BUILD)/gvnic_mock.o $(BM_BUILD)/platform/gvnic.o $(BM_BUILD)/platform/util.o
	$(A64_LD) -static $^ -o $@

test-gvnic-a64: $(BM_BUILD)/gvnic_mock
	$(PYTHON) $(BM_DIR)/tests/gvnic_test.py --bin $(BM_BUILD)/gvnic_mock --run "$(A64_RUN)"

# A synthetic model with the shape and size of Qwen3-0.6B (644 MB): FAT32 image,
# UEFI load and memory at the real scale, output equal to the Linux binary's.
$(BUILD)/bm-big/q06.asmbin: $(BM_DIR)/tests/big_model.py $(SYNTH_PY)
	@mkdir -p $(dir $@)
	$(PYTHON) $(BM_DIR)/tests/big_model.py $@

test-baremetal-big-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/bm-big/q06.asmbin
	$(PYTHON) $(BM_TEST_PY) console --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" --model $(BUILD)/bm-big/q06.asmbin --smp 2 --mem 3G --timeout 600 --prompts 1

# The same shape with Q4_K projections (424 MB), as the exporter writes for --quant q4_k
$(BUILD)/bm-big/q06-q4k.asmbin: $(BM_DIR)/tests/big_model.py $(SYNTH_PY)
	@mkdir -p $(dir $@)
	$(PYTHON) $(BM_DIR)/tests/big_model.py $@ q4k

test-baremetal-big-q4k-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(BUILD)/bm-big/q06-q4k.asmbin
	$(PYTHON) $(BM_TEST_PY) console --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" --model $(BUILD)/bm-big/q06-q4k.asmbin --smp 2 --mem 3G --timeout 600 --prompts 1

test-baremetal-a64: test-ena-a64 test-gvnic-a64 test-hyperv-a64 test-chat-a64 test-baremetal-chat-a64 test-baremetal-formats-a64 test-baremetal-console-a64 test-baremetal-server-a64 test-baremetal-models-a64 \
                    test-baremetal-echo-a64 test-baremetal-tcp-a64 test-baremetal-power-a64 test-baremetal-load-a64 \
                    test-baremetal-sec-a64 test-baremetal-wd-a64 test-baremetal-md-a64 test-baremetal-wx-a64 test-baremetal-net-a64 \
                    test-baremetal-multi-a64 test-baremetal-verify-a64 test-baremetal-parts-a64

# --- 10. Bare-metal UEFI image, x86-64 (x86/baremetal/, docs/BAREMETAL-X86.md) ----------
# The x86 counterpart of section 9: BOOTX64.EFI, nasm objects linked at address 0 as a PIE
# and flattened to PE32+. Builds on either host (on aarch64: X86_LD=x86_64-linux-gnu-ld).
# Phases 1 to 5: platform (UEFI entry and exit, page tables, console, ACPI, cores, clock),
# PCI, virtio-net, ARP / IPv4 / ICMP / DHCP, TCP, HTTP and the chat API, the power button
# and the metadata token; the model-free engine (build/x86/bm/echo) and the asm-llm
# engine as a guest (build/x86/bm/asmllm).
#
#   make baremetal-x86 [BMX_ENGINE=asmllm]   -> build/x86/bm/echo/BOOTX64.EFI (or .../asmllm/)
#   make baremetal-x86 BMX_ENGINE=asmllm-qwen35   the Qwen3.5 build of the engine (.../asmllm-qwen35/)
#   make baremetal-image-x86 [BMX_CFG=file] [BMX_ENGINE=asmllm MODEL=x.asmbin] -> .../disk.img (GPT + ESP)
#   make baremetal-run-x86 [BM_SMP=4 BM_RAM=2G]   boot it under QEMU (q35, OVMF), serial on stdio
#   make test-baremetal-boot-x86             QEMU boots checked against the serial console
#   make test-baremetal-echo-x86             HTTP server and chat API with the echo engine
#   make test-baremetal-tcp-x86              TCP against a peer that loses and repeats segments
#   make test-baremetal-wd-x86               the watchdog: an engine that hangs, the restart, its limit
#   make test-baremetal-sec-x86              malformed frames and requests, slow clients, a fuzz pass
#   make test-baremetal-console-x86          the asm-llm engine's console bytes against build/asm-llm
#   make test-baremetal-server-x86           its HTTP answers against the Go front end + build/asm-llm
#   make test-baremetal-models-x86           Q4_K and Q4_0 models, console bytes
#   make test-baremetal-gguf-x86             GGUF files (Q4_K_M types), console bytes
#   make test-baremetal-load-x86            the load step: memory, refused files
#   make test-baremetal-q35-x86              the Qwen3.5 image against build/asm-llm-qwen35
#   make test-baremetal-power-x86            the stop request: power button over QMP, HTTP routes
#   make test-baremetal-md-x86               TIE_API_KEY from stand-in metadata services
#   make test-baremetal-wx-x86               W^X and guard pages: deliberate faults (test image)
#   make test-baremetal-net-x86              SipHash, ISNs, SYN cookies, DHCP and ARP checks
#   make test-clock-x86                      which figure for the TSC's frequency is used
#   make test-baremetal-multi-x86            requests at once in the engine's slots, queue, slow readers
#   make test-baremetal-cvm-x86              the confidential VM image: api_key= in LLM.CFG refused
#   make test-baremetal-sev-x86              its AMD SEV paths, by the page tables (test image)
#   make test-baremetal-tdx-x86              its Intel TDX paths, a stand-in for the TDX module (test image)
#   make test-baremetal-nitro-x86            the images' attestation on AWS, a stand-in for NitroTPM
#   make test-gvnic-x86                      gVNIC driver against a device model, also with shared memory
#   make test-hyperv-x86                     VMBus, netvsc, shutdown channel against a host model; fuzz pass
#   make test-hyperv-cvm-x86                 the same with the confidential VM image's objects
BMX_DIR      := x86/baremetal
BMX_BUILD    := $(BUILD)/x86/bm
BMX_ENGINE   ?= echo
BMX_PLAT_SRC := efi cfg util acpi console kernel mmu clock clock_pick smp boot main pci pci_assign nic ena ena_mmio gvnic gvnic_mmio virtio_net hv_call vmbus netvsc hv_ic net tcp http rest api msgs unused tools rulevm vec decide fmt metadata power siphash verify parts sha256 receipt keep steer watchdog
# what attests on an AWS instance with NitroTPM (nitro.asm); it does nothing anywhere else
BMX_NITRO_SRC := $(if $(filter 1,$(ATTESTATION)),tpm evidence nitro)
BMX_PLAT_OBJS := $(foreach o,$(BMX_PLAT_SRC) $(BMX_NITRO_SRC),$(BMX_BUILD)/platform/$(o).o)
$(foreach d,platform platform-st platform-probe platform-cvm platform-tdxsim platform-sevsim platform-gpu platform-tls platform-tdxsim-tls platform-nitro-tls platform-gpu-tls platform-gpu-cc platform-gpu-ccsim platform-gpu-cc-tls platform-gpu-ccsim-tls,$(BMX_BUILD)/$(d)/receipt.o) $(BMX_BUILD)/platform-min/min.o: $(BMX_DIR)/platform/date.inc
$(BUILD)/jgram.o $(BUILD)/jgram_steps.o $(BUILD)/jgram_guard.o $(Q35_BUILD)/jgram.o $(BMX_BUILD)/platform-min/min.o: $(SHARED_DIR)/jgfind.inc
$(BMX_BUILD)/platform-min/clock.o $(BMX_BUILD)/platform-min/clock_pick.o: $(BMX_DIR)/platform/clock_src.inc
$(BMX_BUILD)/platform/fmt.o: $(SHARED_DIR)/pow10.inc
$(foreach d,platform-cvm platform-tdxsim platform-tls platform-tdxsim-tls,$(BMX_BUILD)/$(d)/attest.o) $(foreach d,platform platform-gpu platform-nitro-tls platform-gpu-tls,$(BMX_BUILD)/$(d)/nitro.o) $(foreach d,platform-gpu-cc platform-gpu-ccsim platform-gpu-cc-tls platform-gpu-ccsim-tls,$(BMX_BUILD)/$(d)/google.o): $(BMX_DIR)/platform/evidence.inc
$(foreach d,platform-gpu-cc platform-gpu-ccsim platform-gpu-cc-tls platform-gpu-ccsim-tls,$(BMX_BUILD)/$(d)/google.o): server/internal/attest/verify/nvidia-gb202.pem
$(foreach d,platform platform-st platform-probe platform-cvm platform-tdxsim platform-gpu platform-tls platform-tdxsim-tls platform-nitro-tls platform-gpu-tls platform-gpu-cc platform-gpu-ccsim platform-gpu-cc-tls platform-gpu-ccsim-tls,$(BMX_BUILD)/$(d)/receipt.o): server/exact.version
$(foreach d,platform platform-st platform-probe platform-cvm platform-tdxsim platform-gpu platform-tls platform-tdxsim-tls platform-nitro-tls platform-gpu-tls platform-gpu-cc platform-gpu-ccsim platform-gpu-cc-tls platform-gpu-ccsim-tls,$(BMX_BUILD)/$(d)/clock.o $(BMX_BUILD)/$(d)/clock_pick.o): $(BMX_DIR)/platform/clock_src.inc
BMX_ENG_echo := $(BMX_BUILD)/engine/echo.o
BMX_ENG_asmllm := $(BMX_BUILD)/engine/linux_abi.o $(BMX_BUILD)/engine/asmllm.o $(filter-out %/sha256.o,$(P1_OBJS))
# the Qwen3.5 build of the engine (-DQWEN35=1, build/q35): Qwen3.5 .asmbin v3 and qwen35 GGUF files
BMX_ENG_asmllm-qwen35 := $(BMX_BUILD)/engine/linux_abi.o $(BMX_BUILD)/engine/asmllm.o $(filter-out %/sha256.o,$(Q35_OBJS))
# BMX_NET=no: the image without a network (platform/min.asm): these files are not linked, and the
# rest is assembled without BM_NITRO_CPU, as nothing in it attests
BMX_NET      ?= yes
$(if $(filter yes no,$(BMX_NET)),,$(error BMX_NET is yes or no))
BMX_MIN_OUT  := pci pci_assign nic ena ena_mmio gvnic gvnic_mmio virtio_net netvsc net tcp http rest api msgs unused tools rulevm vec decide fmt metadata siphash sha256 receipt keep steer
BMX_MIN_OBJS := $(foreach o,$(filter-out $(BMX_MIN_OUT),$(BMX_PLAT_SRC)) min,$(BMX_BUILD)/platform-min/$(o).o)
BMX_TAG      := $(if $(filter no,$(BMX_NET)),min-)$(BMX_ENGINE)
BMX_EFI      := $(BMX_BUILD)/$(BMX_TAG)/BOOTX64.EFI
# what an image leaves out (platform/bm.inc: BM_CLOUD), as BM_PARTS above
BMX_PARTS    ?=
BMX_NASM     := $(NASM) -f elf64 -I$(BMX_DIR)/platform/ -I$(SHARED_DIR)/ -DTIE_EXACT_VERSION='"$(EXACT_VERSION)"' $(BMX_PARTS)
BMX_CC       ?= $(if $(filter x86_64,$(HOST_ARCH)),cc,x86_64-linux-gnu-gcc)
X86_LD       ?= $(if $(filter x86_64,$(HOST_ARCH)),ld,x86_64-linux-gnu-ld)
# how to run the x86-64 Linux test programs (an emulator on another host)
BMX_MOCK_RUN ?= $(if $(filter x86_64,$(HOST_ARCH)),,qemu-x86_64)
X86_OBJCOPY  ?= $(if $(filter x86_64,$(HOST_ARCH)),objcopy,x86_64-linux-gnu-objcopy)
BMX_CFG      ?= $(BMX_DIR)/llm.cfg
BMX_QEMU     ?= qemu-system-x86_64
BMX_FW       ?= $(firstword $(wildcard /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd \
                    /usr/share/ovmf/OVMF.fd /usr/share/edk2/x64/OVMF_CODE.fd /usr/share/edk2/ovmf/OVMF_CODE.fd))
BMX_TEST_PY  := $(BMX_DIR)/tests/boot_test.py

.PHONY: baremetal-x86 baremetal-image-x86 baremetal-run-x86 test-baremetal-boot-x86 \
        test-baremetal-echo-x86 test-baremetal-tcp-x86 test-baremetal-sec-x86 \
        test-baremetal-console-x86 test-baremetal-server-x86 test-baremetal-models-x86 \
        test-baremetal-power-x86 test-baremetal-md-x86 test-ena-x86 test-gvnic-x86 test-fmt-x86 test-baremetal-wx-x86 test-baremetal-net-x86 \
        test-baremetal-multi-x86 test-baremetal-cvm-x86 test-hyperv-x86 test-hyperv-cvm-x86
baremetal-x86: $(BMX_EFI)
# (with the engine unless BMX_ENGINE= says otherwise)
.PHONY: baremetal-min-x86
baremetal-min-x86: $(BMX_BUILD)/min-$(if $(filter file,$(origin BMX_ENGINE)),asmllm,$(BMX_ENGINE))/BOOTX64.EFI

$(BMX_BUILD)/platform/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_NITRO_CPU -DBM_PROMPT $< -o $@

$(BMX_BUILD)/engine/asmllm.o: $(SHARED_DIR)/chat.inc $(SHARED_DIR)/chat_rules.inc
$(BMX_BUILD)/engine/%.o: $(BMX_DIR)/engine/%.asm $(BMX_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@

# $(1) = image tag: link platform + engine at address 0 as a PIE, flatten to PE32+
define BMX_IMAGE_RULES
$(BMX_BUILD)/$(1)/image.elf: $$(BMX_PLAT_OBJS) $$(BMX_ENG_$(1)) $$(BMX_DIR)/platform/link.ld
	@mkdir -p $$(dir $$@)
	$$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $$(BMX_DIR)/platform/link.ld $$(BMX_PLAT_OBJS) $$(BMX_ENG_$(1)) -o $$@

$(BMX_BUILD)/$(1)/BOOTX64.EFI: $(BMX_BUILD)/$(1)/image.elf
	$$(X86_OBJCOPY) -O binary $$< $$@
	truncate -s %4096 $$@
	@ls -l $$@
endef
$(foreach t,echo asmllm asmllm-qwen35,$(eval $(call BMX_IMAGE_RULES,$(t))))

# the same without a network
$(BMX_BUILD)/platform-min/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_PROMPT $< -o $@
define BMX_MIN_RULES
$(BMX_BUILD)/min-$(1)/image.elf: $$(BMX_MIN_OBJS) $$(filter-out %/jgram.o,$$(BMX_ENG_$(1))) $$(BMX_DIR)/platform/link.ld
	@mkdir -p $$(dir $$@)
	$$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $$(BMX_DIR)/platform/link.ld $$(BMX_MIN_OBJS) $$(filter-out %/jgram.o,$$(BMX_ENG_$(1))) -o $$@

$(BMX_BUILD)/min-$(1)/BOOTX64.EFI: $(BMX_BUILD)/min-$(1)/image.elf
	$$(X86_OBJCOPY) -O binary $$< $$@
	truncate -s %4096 $$@
	@ls -l $$@
endef
$(foreach t,echo asmllm asmllm-qwen35,$(eval $(call BMX_MIN_RULES,$(t))))

# As ship-echo on ARM: what a released image does without a network
BMX_SHIP_OBJS := $(foreach o,main net console power,$(BMX_BUILD)/platform-ship/$(o).o)
$(BMX_SHIP_OBJS): $(BMX_BUILD)/platform-ship/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_NITRO_CPU -DNET_WAIT_S=45 $< -o $@
$(BMX_BUILD)/ship-echo/BOOTX64.EFI: $(BMX_SHIP_OBJS) $(BMX_PLAT_OBJS) $(BMX_ENG_echo) $(BMX_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BMX_DIR)/platform/link.ld $(BMX_SHIP_OBJS) $(filter-out %/main.o %/net.o %/console.o %/power.o,$(BMX_PLAT_OBJS)) $(BMX_ENG_echo) -o $(dir $@)image.elf
	$(X86_OBJCOPY) -O binary $(dir $@)image.elf $@
	truncate -s %4096 $@
.PHONY: test-baremetal-defaults-x86
test-baremetal-defaults-x86: $(BMX_BUILD)/ship-echo/BOOTX64.EFI $(BMX_BUILD)/asmllm/BOOTX64.EFI $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_DIR)/tests/defaults_test.py net --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(BMX_BUILD)/ship-echo/BOOTX64.EFI
	$(PYTHON) $(BM_DIR)/tests/defaults_test.py ctx --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(BMX_BUILD)/asmllm/BOOTX64.EFI --model $(GGUF_DIR)/synth-g1.gguf

# The test image of the memory protection: the platform assembled with
# BM_SELFTEST (selftest.asm, LLM.CFG selftest=) and the echo engine. Never shipped.
BMX_ST_OBJS := $(foreach o,$(BMX_PLAT_SRC) selftest,$(BMX_BUILD)/platform-st/$(o).o)
$(BMX_BUILD)/platform-st/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_SELFTEST -DBM_PROMPT $< -o $@
$(BMX_BUILD)/selftest/image.elf: $(BMX_ST_OBJS) $(BMX_ENG_echo) $(BMX_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BMX_DIR)/platform/link.ld $(BMX_ST_OBJS) $(BMX_ENG_echo) -o $@
$(BMX_BUILD)/selftest/BOOTX64.EFI: $(BMX_BUILD)/selftest/image.elf
	$(X86_OBJCOPY) -O binary $< $@
	truncate -s %4096 $@

# The Azure confidential VM probe: the platform assembled with BM_CVMPROBE
# (cvmprobe.asm) and the echo engine. Never shipped.
#   make baremetal-image-x86-probe [BMX_CFG=file] -> $(BMX_BUILD)/probe/disk.img
BMX_PR_OBJS := $(foreach o,$(BMX_PLAT_SRC) cvmprobe,$(BMX_BUILD)/platform-probe/$(o).o)
$(BMX_BUILD)/platform-probe/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_CVMPROBE -DBM_PROMPT $< -o $@
$(BMX_BUILD)/probe/image.elf: $(BMX_PR_OBJS) $(BMX_ENG_echo) $(BMX_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BMX_DIR)/platform/link.ld $(BMX_PR_OBJS) $(BMX_ENG_echo) -o $@
$(BMX_BUILD)/probe/BOOTX64.EFI: $(BMX_BUILD)/probe/image.elf
	$(X86_OBJCOPY) -O binary $< $@
	truncate -s %4096 $@
.PHONY: baremetal-image-x86-probe
baremetal-image-x86-probe: $(BMX_BUILD)/probe/BOOTX64.EFI
	BOOT_NAME=BOOTX64.EFI sh $(BM_DIR)/mkimage.sh $(BMX_BUILD)/probe/disk.img $< $(BMX_CFG)

# The confidential VM image: the platform assembled with BM_CVM. On Azure's
# SEV-SNP (cvm.asm): VMBus through the GHCB page and host-visible memory under a
# paravisor. On Google Cloud's Intel TDX (tdx.asm): the host asked for by TDCALL.
# attest.asm: measured boot and GET /v1/attestation on both, with tpm.asm and
# evidence.asm. Release images of the CPU engine have nitro.asm in its place (AWS).
#   [LICENSES_DIR=dir] make baremetal-image-x86-cvm [BMX_ENGINE=echo|asmllm] [BMX_CFG=file] [MODEL=file]
#     -> $(BMX_BUILD)/cvm-$(BMX_ENGINE)/disk.img (LICENSES_DIR/BUILD.JSON: the measured manifest)
BMX_CVM_OBJS := $(foreach o,$(BMX_PLAT_SRC) cvm hv_tdcall tpm evidence attest tdx sev,$(BMX_BUILD)/platform-cvm/$(o).o)
$(BMX_BUILD)/platform-cvm/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_CVM $< -o $@
define BMX_CVM_RULES
$(BMX_BUILD)/cvm-$(1)/image.elf: $$(BMX_CVM_OBJS) $$(BMX_ENG_$(1)) $$(BMX_DIR)/platform/link.ld
	@mkdir -p $$(dir $$@)
	$$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $$(BMX_DIR)/platform/link.ld $$(BMX_CVM_OBJS) $$(BMX_ENG_$(1)) -o $$@
$(BMX_BUILD)/cvm-$(1)/BOOTX64.EFI: $(BMX_BUILD)/cvm-$(1)/image.elf
	$$(X86_OBJCOPY) -O binary $$< $$@
	truncate -s %4096 $$@
endef
$(foreach t,echo asmllm asmllm-qwen35,$(eval $(call BMX_CVM_RULES,$(t))))
# HTTPS for that image (shared/tls: rustls and HACL*, pinned by hash). tls-sources is the one step that needs a network.
.PHONY: tls-sources tls test-tls test-tls-get
TLS_DIR := shared/tls
TLS_IN := $(wildcard $(TLS_DIR)/* $(TLS_DIR)/src/* $(TLS_DIR)/include/*.h $(TLS_DIR)/include/sys/*.h)
# whose images: x86_64, aarch64 (tls-aarch64.o), or both
TLS_ARCHS ?= x86_64 aarch64
tls-sources:
	TLS_ARCH="$(TLS_ARCHS)" BUILD=$(TLS_BUILD) sh $(TLS_DIR)/build.sh fetch
# asked for together (make -j), the sources are there first
TLS_FIRST = $(if $(filter tls-sources test-tls fuzz-tls test-baremetal-tls-%,$(MAKECMDGOALS)),tls-sources)
$(TLS_BUILD)/tls.o: $(TLS_IN) | $(TLS_FIRST)
	TLS_ARCH=x86_64 BUILD=$(TLS_BUILD) sh $(TLS_DIR)/build.sh lib $@
$(TLS_BUILD)/tls-aarch64.o: $(TLS_IN) | $(TLS_FIRST)
	TLS_ARCH=aarch64 BUILD=$(TLS_BUILD) sh $(TLS_DIR)/build.sh lib $@
TLS_OBJ_x86_64 := $(TLS_BUILD)/tls.o
TLS_OBJ_aarch64 := $(TLS_BUILD)/tls-aarch64.o
tls: $(foreach a,$(TLS_ARCHS),$(TLS_OBJ_$(a)))
# how tls-sources waits for a server that doesn't answer, and what it takes from one (curl, python3)
test-tls-get:
	sh $(TLS_DIR)/tests/test_get.sh
# x86-64 or ARM64 Linux with openssl, curl, go: the machine's own. The same bytes again from another folder, then the tests
TLS_HERE = TLS_ARCH=$(HOST_ARCH) BUILD=$(TLS_BUILD) sh $(TLS_DIR)
TLS_IMAGE_ROUNDS ?= 20000
TLS_IMAGE_SEED ?= 1
test-tls: test-tls-get tls-sources $(TLS_OBJ_$(HOST_ARCH))
	$(TLS_HERE)/tests/same.sh $(TLS_BUILD)
	$(TLS_HERE)/build.sh test $(TLS_BUILD)/tls_test
	$(TLS_HERE)/build.sh hostile $(TLS_BUILD)/tls_hostile
	$(TLS_BUILD)/tls_hostile cases
	$(TLS_HERE)/build.sh image $(TLS_BUILD)/tls_image
	$(TLS_BUILD)/tls_image $(TLS_IMAGE_ROUNDS) $(TLS_IMAGE_SEED)
	TLS_TEST_RANDOM=1 $(TLS_HERE)/build.sh image $(TLS_BUILD)/tls_image_seeded
	$(TLS_BUILD)/tls_image_seeded $(TLS_IMAGE_ROUNDS) $(TLS_IMAGE_SEED)
	$(PYTHON) $(TLS_DIR)/tests/test_tls.py $(TLS_BUILD)
# Hostile clients found by libFuzzer (clang). What it learned stays in build/tls/corpus
.PHONY: fuzz-tls
TLS_FUZZ_SECONDS ?= 600
fuzz-tls: tls-sources
	$(TLS_HERE)/build.sh hostile $(TLS_BUILD)/tls_hostile
	$(TLS_HERE)/build.sh fuzz $(TLS_BUILD)/tls_fuzz
	mkdir -p $(TLS_BUILD)/corpus $(TLS_BUILD)/seeds && $(TLS_BUILD)/tls_hostile seeds $(TLS_BUILD)/seeds
	cd $(TLS_BUILD) && ./tls_fuzz -max_len=20000 -timeout=10 -max_total_time=$(TLS_FUZZ_SECONDS) -print_final_stats=1 corpus seeds
# The images with HTTPS, as a release has them: BM_TLS (tls.asm) and the object above.
#   make baremetal-x86-tls [BMX_ENGINE=echo|asmllm]        the confidential VM image
#   make baremetal-x86-nitro-tls [BMX_ENGINE=echo|asmllm]  the ordinary one, which attests on AWS
#   NOOS_HTTPS=1 scripts/gpu/bm.sh FAMILY                  a GPU's (baremetal-gpu-tls-objs)
BMX_TLS_OBJS := $(foreach o,$(BMX_PLAT_SRC) cvm hv_tdcall tpm evidence attest tdx sev tls,$(BMX_BUILD)/platform-tls/$(o).o)
$(BMX_BUILD)/platform-tls/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_CVM -DBM_TLS $< -o $@
define BMX_TLS_RULES
$(BMX_BUILD)/tls-$(1)/image.elf: $$(BMX_TLS_OBJS) $(TLS_BUILD)/tls.o $$(BMX_ENG_$(1)) $$(BMX_DIR)/platform/link.ld
	@mkdir -p $$(dir $$@)
	$$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $$(BMX_DIR)/platform/link.ld $$(BMX_TLS_OBJS) $(TLS_BUILD)/tls.o $$(BMX_ENG_$(1)) -o $$@
$(BMX_BUILD)/tls-$(1)/BOOTX64.EFI: $(BMX_BUILD)/tls-$(1)/image.elf
	$$(X86_OBJCOPY) -O binary $$< $$@
	truncate -s %4096 $$@
endef
$(foreach t,echo asmllm asmllm-qwen35,$(eval $(call BMX_TLS_RULES,$(t))))
BMX_NITRO_TLS_OBJS := $(foreach o,$(BMX_PLAT_SRC) $(BMX_NITRO_SRC) tls,$(BMX_BUILD)/platform-nitro-tls/$(o).o)
$(BMX_BUILD)/platform-nitro-tls/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_NITRO_CPU -DBM_TLS $< -o $@
define BMX_NITRO_TLS_RULES
$(BMX_BUILD)/nitro-tls-$(1)/image.elf: $$(BMX_NITRO_TLS_OBJS) $(TLS_BUILD)/tls.o $$(BMX_ENG_$(1)) $$(BMX_DIR)/platform/link.ld
	@mkdir -p $$(dir $$@)
	$$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $$(BMX_DIR)/platform/link.ld $$(BMX_NITRO_TLS_OBJS) $(TLS_BUILD)/tls.o $$(BMX_ENG_$(1)) -o $$@
$(BMX_BUILD)/nitro-tls-$(1)/BOOTX64.EFI: $(BMX_BUILD)/nitro-tls-$(1)/image.elf
	$$(X86_OBJCOPY) -O binary $$< $$@
	truncate -s %4096 $$@
endef
$(foreach t,echo asmllm asmllm-qwen35,$(eval $(call BMX_NITRO_TLS_RULES,$(t))))
.PHONY: baremetal-x86-nitro-tls
baremetal-x86-nitro-tls: $(BMX_BUILD)/nitro-tls-$(BMX_ENGINE)/BOOTX64.EFI
# and one whose connections run out of memory with the first long record
$(BMX_BUILD)/tls-small/image.elf: $(BMX_TLS_OBJS) $(TLS_BUILD)/tls.o $(BMX_ENG_echo) $(BMX_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_CVM -DBM_TLS -DTLS_POOL=8192 $(BMX_DIR)/platform/tls.asm -o $(dir $@)tls.o
	$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BMX_DIR)/platform/link.ld $(filter-out %/tls.o,$(BMX_TLS_OBJS)) $(dir $@)tls.o $(TLS_BUILD)/tls.o $(BMX_ENG_echo) -o $@
# and the stand-in for Intel TDX (test-baremetal-tdx-x86) with it
$(BMX_BUILD)/platform-tdxsim-tls/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_CVM -DBM_TDXSIM -DBM_SIM -DBM_TLS $< -o $@
BMX_TDXSIM_TLS_OBJS := $(BMX_TLS_OBJS:$(BMX_BUILD)/platform-tls/%=$(BMX_BUILD)/platform-tdxsim-tls/%) $(BMX_BUILD)/platform-tdxsim/tdx_sim.o
$(BMX_BUILD)/tdxsim-tls/image.elf: $(BMX_TDXSIM_TLS_OBJS) $(TLS_BUILD)/tls.o $(BMX_ENG_echo) $(BMX_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BMX_DIR)/platform/link.ld $(BMX_TDXSIM_TLS_OBJS) $(TLS_BUILD)/tls.o $(BMX_ENG_echo) -o $@
$(BMX_BUILD)/tdxsim-tls/BOOTX64.EFI $(BMX_BUILD)/tls-small/BOOTX64.EFI: %/BOOTX64.EFI: %/image.elf
	$(X86_OBJCOPY) -O binary $< $@
	truncate -s %4096 $@
.PHONY: baremetal-x86-tls test-baremetal-tls-x86 test-baremetal-tls-wire-x86 test-baremetal-tls-server-x86 test-baremetal-tls-evidence-x86
baremetal-x86-tls: $(BMX_BUILD)/tls-$(BMX_ENGINE)/BOOTX64.EFI
# Its evidence, over HTTPS: test-baremetal-tdx-x86 and test-baremetal-azure-x86 with this image
test-baremetal-tls-evidence-x86: tls-sources $(BMX_BUILD)/tdxsim-tls/BOOTX64.EFI $(BMX_BUILD)/tls-echo/BOOTX64.EFI
	cd server && TIE_IMAGE_TLS=1 TIE_TDX_IMAGE=$(abspath $(BMX_BUILD)/tdxsim-tls/BOOTX64.EFI) TIE_CVM_IMAGE=$(abspath $(BMX_BUILD)/tls-echo/BOOTX64.EFI) \
		TIE_FW=$(BMX_FW) TIE_QEMU="$(BMX_QEMU)" TIE_MKIMAGE=$(abspath $(BM_DIR)/mkimage.sh) CGO_ENABLED=1 $(GO) test -count=1 -v -timeout 40m \
		-tags tpmsim -run '^(TestTDXImage|TestAzureTDXImage)$$' ./internal/attest/verify
# That image in QEMU: the ordinary images' tests over HTTPS, and HTTPS itself
BMX_TLS_TEST = $(PYTHON) $(BMX_DIR)/tests/tls_test.py
BMX_TLS_ARGS = --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(BMX_BUILD)/tls-echo/BOOTX64.EFI
BMX_TLS_ENG = $(BMX_BUILD)/tls-asmllm/BOOTX64.EFI
test-baremetal-tls-x86: test-baremetal-tls-wire-x86 test-baremetal-tls-server-x86
test-baremetal-tls-wire-x86: tls-sources $(BMX_BUILD)/tls-echo/BOOTX64.EFI $(BMX_BUILD)/tls-asmllm/BOOTX64.EFI \
		$(BMX_BUILD)/tls-small/BOOTX64.EFI $(WORKER_DEP)
	$(GO_ENV) CGO_ENABLED=0 GO111MODULE=off $(GO) build -o $(TLS_BUILD)/client $(TLS_DIR)/tests/client.go
	$(BMX_TLS_TEST) https $(BMX_TLS_ARGS) --go-client $(TLS_BUILD)/client \
		--small-efi $(BMX_BUILD)/tls-small/BOOTX64.EFI --model-efi $(BMX_TLS_ENG) --model $(firstword $(BM_TEST_MODELS)) --seconds $(BM_SEC_SECONDS) --seed $(BM_SEC_SEED)
	$(BMX_TLS_TEST) echo $(BMX_TLS_ARGS) --smp $(BM_TEST_SMP)
	$(BMX_TLS_TEST) tcp $(BMX_TLS_ARGS)
	$(BMX_TLS_TEST) sec $(BMX_TLS_ARGS) --seconds $(BM_SEC_SECONDS) --seed $(BM_SEC_SEED)
test-baremetal-tls-server-x86: tls-sources $(BMX_BUILD)/tls-echo/BOOTX64.EFI $(BMX_BUILD)/tls-asmllm/BOOTX64.EFI \
		$(TARGET) $(BUILD)/server/server $(WORKER_DEP)
	$(BMX_TLS_TEST) server --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(BMX_TLS_ENG) --linux $(TARGET) \
		--run "$(X86_RUN)" --model $(firstword $(BM_TEST_MODELS)) --smp $(BM_TEST_SMP) --go-server $(BUILD)/server/server
	$(BMX_TLS_TEST) multi $(BMX_TLS_ARGS) --model-efi $(BMX_TLS_ENG) --model $(firstword $(BM_TEST_MODELS)) \
		--model1 $(WORKER_MODELS)/synth-q1-q4k.asmbin $(BMX_MULTI_ARGS)
	$(BMX_TLS_TEST) https $(BMX_TLS_ARGS) --model-efi $(BMX_TLS_ENG) --model $(firstword $(BM_TEST_MODELS)) tiny
.PHONY: baremetal-x86-cvm
baremetal-x86-cvm: $(BMX_BUILD)/cvm-$(BMX_ENGINE)/BOOTX64.EFI
# The GPU images' platform (scripts/gpu/bm.sh): BM_NITRO, which attests on an AWS
# instance with NitroTPM (nitro.asm) and measures the GPU's firmware too, and takes a model
# larger than the memory (pager.asm) and a second file (ple.asm), and reads them after
# ExitBootServices on AWS (late.asm). nitro-echo is the same with
# the test engine.
BMX_GPU_SRC := $(BMX_PLAT_SRC) tpm evidence nitro nvme pager ple late
ifneq ($(ATTESTATION),1)
BMX_GPU_SRC := $(filter-out tpm evidence nitro,$(BMX_GPU_SRC))
endif
BMX_GPU_OBJS := $(foreach o,$(BMX_GPU_SRC),$(BMX_BUILD)/platform-gpu/$(o).o)
$(BMX_BUILD)/platform-gpu/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_NITRO -DBM_PROMPT $(BM_GPU_FLAGS) $< -o $@
$(BMX_BUILD)/platform-gpu/echo.o: $(BMX_DIR)/engine/echo.asm $(BMX_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_NITRO $< -o $@
.PHONY: baremetal-gpu-objs
baremetal-gpu-objs: $(BMX_GPU_OBJS)
# and with HTTPS (NOOS_HTTPS=1 scripts/gpu/bm.sh)
BMX_GPU_TLS_OBJS := $(foreach o,$(BMX_GPU_SRC) tls,$(BMX_BUILD)/platform-gpu-tls/$(o).o)
$(BMX_BUILD)/platform-gpu-tls/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_NITRO -DBM_TLS $(BM_GPU_FLAGS) $< -o $@
.PHONY: baremetal-gpu-tls-objs
baremetal-gpu-tls-objs: $(BMX_GPU_TLS_OBJS) $(TLS_BUILD)/tls.o
# The same for a confidential VM with a GPU in confidential mode (docs/GPU-CC.md, being
# built): with what the confidential VM image has for encrypted and shared memory, and what
# attests on Google Cloud (google.asm) in nitro.asm's place.
BMX_GPU_CC_SRC := $(filter-out nitro,$(BMX_GPU_SRC)) google tis cvm hv_tdcall tdx sev
BMX_GPU_CC_OBJS := $(foreach o,$(BMX_GPU_CC_SRC),$(BMX_BUILD)/platform-gpu-cc/$(o).o)
$(BMX_BUILD)/platform-gpu-cc/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_NITRO -DBM_CVM -DBM_TIS $(BM_GPU_FLAGS) $< -o $@
.PHONY: baremetal-gpu-cc-objs baremetal-gpu-ccsim-objs
baremetal-gpu-cc-objs: $(BMX_GPU_CC_OBJS)
# and for its test (make test-gpu-gb20x-cc), with sev_sim.asm: "encrypted" is a bit that the CPU ignores
BMX_GPU_CCSIM_OBJS := $(foreach o,$(BMX_GPU_CC_SRC) sev_sim,$(BMX_BUILD)/platform-gpu-ccsim/$(o).o)
$(BMX_BUILD)/platform-gpu-ccsim/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_NITRO -DBM_CVM -DBM_TIS -DBM_SEVSIM -DBM_SIM $(BM_GPU_FLAGS) $< -o $@
$(BMX_BUILD)/platform-gpu-ccsim/sev_sim.o: $(BMX_DIR)/tests/sev_sim.asm $(BMX_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@
baremetal-gpu-ccsim-objs: $(BMX_GPU_CCSIM_OBJS)
# and both with HTTPS (NOOS_HTTPS=1 GB20X_CC=595 scripts/gpu/bm.sh nvidia-gb20x)
BMX_GPU_CC_TLS_OBJS := $(foreach o,$(BMX_GPU_CC_SRC) tls,$(BMX_BUILD)/platform-gpu-cc-tls/$(o).o)
$(BMX_BUILD)/platform-gpu-cc-tls/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_NITRO -DBM_CVM -DBM_TIS -DBM_TLS $(BM_GPU_FLAGS) $< -o $@
BMX_GPU_CCSIM_TLS_OBJS := $(foreach o,$(BMX_GPU_CC_SRC) tls sev_sim,$(BMX_BUILD)/platform-gpu-ccsim-tls/$(o).o)
$(BMX_BUILD)/platform-gpu-ccsim-tls/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_NITRO -DBM_CVM -DBM_TIS -DBM_SEVSIM -DBM_SIM -DBM_TLS $(BM_GPU_FLAGS) $< -o $@
$(BMX_BUILD)/platform-gpu-ccsim-tls/sev_sim.o: $(BMX_DIR)/tests/sev_sim.asm $(BMX_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@
.PHONY: baremetal-gpu-cc-tls-objs baremetal-gpu-ccsim-tls-objs
baremetal-gpu-cc-tls-objs: $(BMX_GPU_CC_TLS_OBJS) $(TLS_BUILD)/tls.o
baremetal-gpu-ccsim-tls-objs: $(BMX_GPU_CCSIM_TLS_OBJS) $(TLS_BUILD)/tls.o
$(BMX_BUILD)/nitro-echo/image.elf: $(BMX_GPU_OBJS) $(BMX_BUILD)/platform-gpu/echo.o $(BMX_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BMX_DIR)/platform/link.ld $(BMX_GPU_OBJS) $(BMX_BUILD)/platform-gpu/echo.o -o $@
$(BMX_BUILD)/nitro-echo-tls/image.elf: $(BMX_GPU_TLS_OBJS) $(TLS_BUILD)/tls.o $(BMX_BUILD)/platform-gpu/echo.o $(BMX_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BMX_DIR)/platform/link.ld $(BMX_GPU_TLS_OBJS) $(TLS_BUILD)/tls.o $(BMX_BUILD)/platform-gpu/echo.o -o $@
$(BMX_BUILD)/nitro-echo/BOOTX64.EFI $(BMX_BUILD)/nitro-echo-tls/BOOTX64.EFI: %/BOOTX64.EFI: %/image.elf
	$(X86_OBJCOPY) -O binary $< $@
	truncate -s %4096 $@

.PHONY: baremetal-image-x86-cvm
baremetal-image-x86-cvm: $(BMX_BUILD)/cvm-$(BMX_ENGINE)/BOOTX64.EFI
	BOOT_NAME=BOOTX64.EFI sh $(BM_DIR)/mkimage.sh $(BMX_BUILD)/cvm-$(BMX_ENGINE)/disk.img $< $(BMX_CFG) \
		$(if $(filter echo,$(BMX_ENGINE)),,"$(MODEL)" MODEL.BIN)

# The TDX paths of that image under QEMU: BM_TDXSIM puts x86/baremetal/tests/
# tdx_sim.asm in the place of the TDX module, the host and the firmware, and a Go
# test plays the quoting service and checks the evidence (server/internal/attest/
# verify/image_qemu_test.go). Never shipped, and not TDX.
BMX_TDXSIM_OBJS := $(foreach o,$(BMX_PLAT_SRC) cvm hv_tdcall tpm evidence attest tdx sev,$(BMX_BUILD)/platform-tdxsim/$(o).o) $(BMX_BUILD)/platform-tdxsim/tdx_sim.o
$(BMX_BUILD)/platform-tdxsim/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_CVM -DBM_TDXSIM -DBM_SIM $< -o $@
$(BMX_BUILD)/platform-tdxsim/tdx_sim.o: $(BMX_DIR)/tests/tdx_sim.asm $(BMX_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@
$(BMX_BUILD)/tdxsim/image.elf: $(BMX_TDXSIM_OBJS) $(BMX_ENG_echo) $(BMX_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BMX_DIR)/platform/link.ld $(BMX_TDXSIM_OBJS) $(BMX_ENG_echo) -o $@
$(BMX_BUILD)/tdxsim/BOOTX64.EFI: $(BMX_BUILD)/tdxsim/image.elf
	$(X86_OBJCOPY) -O binary $< $@
	truncate -s %4096 $@
.PHONY: test-baremetal-tdx-x86
test-baremetal-tdx-x86: $(BMX_BUILD)/tdxsim/BOOTX64.EFI
	cd server && TIE_TDX_IMAGE=$(abspath $<) TIE_FW=$(BMX_FW) TIE_QEMU="$(BMX_QEMU)" TIE_MKIMAGE=$(abspath $(BM_DIR)/mkimage.sh) \
		$(GO) test -count=1 -v -timeout 20m -run '^TestTDXImage$$' ./internal/attest/verify

# Its AMD SEV paths (sev.asm) under QEMU: "encrypted" is a bit that the CPU ignores, and
# x86/baremetal/tests/sev_sim.asm looks at the page tables. Never shipped, and not SEV.
BMX_SEVSIM_OBJS := $(foreach o,$(BMX_PLAT_SRC) cvm hv_tdcall tpm evidence attest tdx sev,$(BMX_BUILD)/platform-sevsim/$(o).o) $(BMX_BUILD)/platform-sevsim/sev_sim.o
$(BMX_BUILD)/platform-sevsim/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_CVM -DBM_SEVSIM -DBM_SIM -DBM_PROMPT $< -o $@
$(BMX_BUILD)/platform-sevsim/sev_sim.o: $(BMX_DIR)/tests/sev_sim.asm $(BMX_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@
$(BMX_BUILD)/sevsim/image.elf: $(BMX_SEVSIM_OBJS) $(BMX_ENG_echo) $(BMX_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BMX_DIR)/platform/link.ld $(BMX_SEVSIM_OBJS) $(BMX_ENG_echo) -o $@
$(BMX_BUILD)/sevsim/BOOTX64.EFI: $(BMX_BUILD)/sevsim/image.elf
	$(X86_OBJCOPY) -O binary $< $@
	truncate -s %4096 $@
.PHONY: test-baremetal-sev-x86
test-baremetal-sev-x86: $(BMX_BUILD)/sevsim/BOOTX64.EFI
	$(PYTHON) $(BMX_TEST_PY) --efi $< --fw $(BMX_FW) --mkimage $(BM_DIR)/mkimage.sh --qemu "$(BMX_QEMU)" sev

# That image itself, with stand-ins for what it finds on Azure's Intel TDX but
# VMBus (test-hyperv-tdx-x86): the vTPM and its paravisor, and the host's quoting
# service (image_azure_qemu_test.go; cgo and libcrypto headers, as test-attest).
.PHONY: test-baremetal-azure-x86
test-baremetal-azure-x86: $(BMX_BUILD)/cvm-echo/BOOTX64.EFI
	cd server && TIE_CVM_IMAGE=$(abspath $<) TIE_FW=$(BMX_FW) TIE_QEMU="$(BMX_QEMU)" TIE_MKIMAGE=$(abspath $(BM_DIR)/mkimage.sh) \
		CGO_ENABLED=1 $(GO) test -count=1 -v -timeout 20m -tags tpmsim -run '^TestAzureTDXImage$$' ./internal/attest/verify

# The images' attestation with a stand-in for AWS's NitroTPM (image_nitro_qemu_test.go).
.PHONY: test-baremetal-nitro-x86 test-baremetal-tls-nitro-x86
test-baremetal-nitro-x86: $(BMX_BUILD)/nitro-echo/BOOTX64.EFI $(BMX_BUILD)/echo/BOOTX64.EFI $(BMX_BUILD)/asmllm/BOOTX64.EFI $(GGUF_DIR)/gguf.json
	cd server && TIE_NITRO_IMAGE=$(abspath $<) TIE_NITRO_CPU_IMAGE=$(abspath $(BMX_BUILD)/echo/BOOTX64.EFI) \
		TIE_NITRO_ENGINE_IMAGE=$(abspath $(BMX_BUILD)/asmllm/BOOTX64.EFI) TIE_NITRO_GGUF=$(abspath $(firstword $(BMX_LOAD_MODELS))) \
		TIE_NITRO_LARGE=$(abspath $(GGUF_DIR)/synth-u3-q6k.gguf) TIE_FW=$(BMX_FW) TIE_QEMU="$(BMX_QEMU)" TIE_MKIMAGE=$(abspath $(BM_DIR)/mkimage.sh) \
		CGO_ENABLED=1 $(GO) test -count=1 -v -timeout 60m -tags tpmsim -run '^TestNitro(Image|Engine|PowerCuts)$$' ./internal/attest/verify
# and of the images with HTTPS, over HTTPS; then tie start, verify and stop with one of them
test-baremetal-tls-nitro-x86: tls-sources $(foreach t,nitro-echo-tls nitro-tls-echo nitro-tls-asmllm,$(BMX_BUILD)/$(t)/BOOTX64.EFI) $(GGUF_DIR)/gguf.json
	cd server && TIE_IMAGE_TLS=1 TIE_NITRO_IMAGE=$(abspath $(BMX_BUILD)/nitro-echo-tls/BOOTX64.EFI) TIE_NITRO_CPU_IMAGE=$(abspath $(BMX_BUILD)/nitro-tls-echo/BOOTX64.EFI) \
		TIE_NITRO_ENGINE_IMAGE=$(abspath $(BMX_BUILD)/nitro-tls-asmllm/BOOTX64.EFI) TIE_NITRO_GGUF=$(abspath $(firstword $(BMX_LOAD_MODELS))) \
		TIE_NITRO_LARGE=$(abspath $(GGUF_DIR)/synth-u3-q6k.gguf) TIE_FW=$(BMX_FW) TIE_QEMU="$(BMX_QEMU)" TIE_MKIMAGE=$(abspath $(BM_DIR)/mkimage.sh) \
		CGO_ENABLED=1 $(GO) test -count=1 -v -timeout 40m -tags tpmsim -run '^TestNitro(Image|Engine)$$' ./internal/attest/verify
	cd server && TIE_IMAGE_TLS=1 TIE_NITRO_IMAGE=$(abspath $(BMX_BUILD)/nitro-echo-tls/BOOTX64.EFI) TIE_FW=$(BMX_FW) TIE_QEMU="$(BMX_QEMU)" \
		TIE_MKIMAGE=$(abspath $(BM_DIR)/mkimage.sh) CGO_ENABLED=1 $(GO) test -count=1 -v -timeout 25m -tags tpmsim -run '^TestStartImage$$' ./cmd/tie

# What a no-OS CPU image is built without (scripts/image_parts.py, ROW_PARTS=yes of raw-image.sh): that the lists leave out
# nothing which a model needs. test-image-parts: the catalogue's rows, from their headers. test-image-lists (Linux; x86-64 host
# for both kinds of image): what the smallest images have, and that a list names it. test-image-parts-a64 (ARM64 host)
# and -x86 (x86-64 host with AVX-512 VNNI), with python3-numpy and 5 GB of small models of every family: an engine for each
# set of parts against the whole one, then the image of such a set, what it still names, and that the rest is gone.
.PHONY: test-image-parts test-image-lists test-image-parts-a64 test-image-parts-x86
PARTS_DIR    := $(BUILD)/image_parts
PARTS_SMALL  := $(PARTS_DIR)/small
test-image-parts:
	$(PYTHON) scripts/image_parts_test.py rows
	RAW_ARCH=amd64 $(PYTHON) scripts/image_parts_test.py rows
test-image-lists:
	@rc=0; for a in arm64 $(if $(filter x86_64,$(HOST_ARCH)),amd64); do RAW_ARCH=$$a $(PYTHON) scripts/image_parts_test.py lists || rc=1; done; exit $$rc
test-image-parts-a64: PARTS_ARCH := aarch64
test-image-parts-a64: PARTS_ENV := RAW_ARCH=arm64
test-image-parts-a64: PARTS_BIN := $(A64_DUAL_TARGET)
test-image-parts-a64: $(A64_DUAL_TARGET)
test-image-parts-x86: PARTS_ARCH := x86_64
test-image-parts-x86: PARTS_ENV := RAW_ARCH=amd64
test-image-parts-x86: PARTS_BIN := $(TARGET)
test-image-parts-x86: $(TARGET)
test-image-parts-a64 test-image-parts-x86: test-image-parts test-image-lists tls-sources
	@test "$$(uname -m)" = $(PARTS_ARCH) || { echo "$@ runs the engine: $(PARTS_ARCH) host only"; exit 1; }
	@test $(PARTS_ARCH) = aarch64 || grep -q avx512_vnni /proc/cpuinfo || { echo "$@ needs AVX-512 VNNI, for the fast mode"; exit 1; }
	$(PYTHON) scripts/$(if $(filter aarch64,$(PARTS_ARCH)),asm,nasm)_split_test.py
	mkdir -p $(foreach f,gemma gptoss granite nemotron inkling muse phi3,$(PARTS_SMALL)/$(f))
	$(PYTHON) $(A64_DIR)/tests/gen_gguf.py --out $(PARTS_SMALL)/gguf
	$(PYTHON) $(A64_DIR)/tests/gen_moe_gguf.py --out $(PARTS_SMALL)/moe
	$(PYTHON) $(A64_DIR)/tests/gen_synth_model.py --out $(PARTS_SMALL)/asmbin
	$(PYTHON) $(A64_DIR)/tests/gen_synth_model.py --arch qwen35 --out $(PARTS_SMALL)/asmbin35
	for f in gemma gptoss granite nemotron inkling muse; do $(PYTHON) $(A64_DIR)/tests/$${f}_test.py --out $(PARTS_SMALL)/$$f --only none || exit 1; done
	$(PYTHON) $(A64_DIR)/tests/phi3_test.py --out $(PARTS_SMALL)/phi3 --bin whole=$(PARTS_BIN)
	$(PARTS_ENV) $(PYTHON) scripts/image_parts_test.py run $(PARTS_SMALL)/*/ --out $(abspath $(PARTS_DIR))
	$(MAKE) tls TLS_ARCHS=$(PARTS_ARCH)
	for m in gguf/synth-g2-q4k moe/synth-m1 gptoss/synth-go gemma/synth-gm; do o=$(PARTS_DIR)/image/$$(basename $$m); \
		$(PARTS_ENV) TRY=yes $(PYTHON) scripts/image_parts.py build $(PARTS_SMALL)/$$m.gguf any $$o && \
		$(PARTS_ENV) $(PYTHON) scripts/image_parts_test.py calls $$o && $(PARTS_ENV) $(PYTHON) scripts/image_parts.py prove $$o || exit 1; done

# No locked instruction of the x86 engine or images may straddle a cache line
# (scripts/check_split_locks.py says why). x86-64 host.
.PHONY: check-locks
check-locks: $(TARGET) $(Q35_TARGET) $(foreach t,echo asmllm asmllm-qwen35 cvm-echo cvm-asmllm nitro-echo,$(BMX_BUILD)/$(t)/image.elf) $(OS_ELF64)
	$(PYTHON) scripts/check_split_locks.py $^

baremetal-image-x86: $(BMX_EFI)
	BOOT_NAME=BOOTX64.EFI sh $(BM_DIR)/mkimage.sh $(BMX_BUILD)/$(BMX_TAG)/disk.img $(BMX_EFI) $(BMX_CFG) \
		$(if $(filter echo,$(BMX_ENGINE)),,"$(MODEL)" MODEL.BIN)

# Serial console on stdio. Ctrl-A X leaves QEMU. The firmware's variable store is a
# copy beside the image (OVMF_VARS of the same directory as the code).
baremetal-run-x86: baremetal-image-x86
	cp $(dir $(BMX_FW))$(subst CODE,VARS,$(notdir $(BMX_FW))) $(BMX_BUILD)/$(BMX_TAG)/vars.fd
	$(BMX_QEMU) -M q35 -cpu max -smp $(BM_SMP) -m $(BM_RAM) \
		-drive if=pflash,format=raw,readonly=on,file=$(BMX_FW) \
		-drive if=pflash,format=raw,file=$(BMX_BUILD)/$(BMX_TAG)/vars.fd \
		-drive if=none,file=$(BMX_BUILD)/$(BMX_TAG)/disk.img,format=raw,id=d0 \
		-device nvme,drive=d0,serial=bm0,bootindex=0 -nic none -nographic

# Boots under QEMU (TCG), serial log checked: banner, ACPI, exit from boot services,
# console, clock, cores started (1, 2, 4; xAPIC and x2APIC), page tables, the pool,
# the echo engine's answer, power-off; DHCP under user networking; ARP and ping from a
# peer on a socket network.
test-baremetal-boot-x86: $(BMX_BUILD)/echo/BOOTX64.EFI
	$(PYTHON) $(BMX_TEST_PY) --efi $(BMX_BUILD)/echo/BOOTX64.EFI --fw $(BMX_FW) \
		--mkimage $(BM_DIR)/mkimage.sh --qemu "$(BMX_QEMU)"

# The confidential VM image under QEMU (no SEV-SNP, no TPM: its CVM code stays
# dormant): api_key= in LLM.CFG stops the boot, without it the echo answer
# (test-baremetal-measured-x86: with swtpm as the TPM, what goes into PCR 15 for a
# model in parts and for a GGUF file)
.PHONY: test-baremetal-measured-x86
test-baremetal-measured-x86: $(BMX_BUILD)/cvm-echo/BOOTX64.EFI $(BMX_BUILD)/cvm-asmllm/BOOTX64.EFI $(GGUF_DIR)/gguf.json $(BUILD)/tie
	$(PYTHON) $(BMX_TEST_PY) --efi $(BMX_BUILD)/cvm-echo/BOOTX64.EFI --fw $(BMX_FW) \
		--mkimage $(BM_DIR)/mkimage.sh --qemu "$(BMX_QEMU)" \
		--gguf-efi $(BMX_BUILD)/cvm-asmllm/BOOTX64.EFI --gguf $(firstword $(BMX_LOAD_MODELS)) measured

test-baremetal-cvm-x86: $(BMX_BUILD)/cvm-echo/BOOTX64.EFI
	$(PYTHON) $(BMX_TEST_PY) --efi $(BMX_BUILD)/cvm-echo/BOOTX64.EFI --fw $(BMX_FW) \
		--mkimage $(BM_DIR)/mkimage.sh --qemu "$(BMX_QEMU)" cvm

# The ARM image's HTTP, TCP and hostile-peer rigs (aarch64/baremetal/tests) with
# --arch x86: q35, OVMF in pflash, the echo engine
BMX_TEST_ARGS = --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(BMX_BUILD)/echo/BOOTX64.EFI
test-baremetal-echo-x86: $(BMX_BUILD)/echo/BOOTX64.EFI
	$(PYTHON) $(BM_TEST_PY) echo $(BMX_TEST_ARGS) --smp $(BM_TEST_SMP)

test-baremetal-tcp-x86: $(BMX_BUILD)/echo/BOOTX64.EFI
	$(PYTHON) $(BM_DIR)/tests/tcp_test.py $(BMX_TEST_ARGS)

# As test-baremetal-wd-a64; and on the confidential VM image with swtpm: the restart
# changes nothing of what is measured. wd-gpu: the no-OS GPU image without a GPU, with a
# kernel that never ends (needs what scripts/gpu/bm.sh needs, and numpy)
test-baremetal-wd-x86: $(BMX_BUILD)/echo/BOOTX64.EFI $(BMX_BUILD)/asmllm/BOOTX64.EFI $(BMX_BUILD)/cvm-echo/BOOTX64.EFI $(WORKER_DEP) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_DIR)/tests/wd_test.py $(BMX_TEST_ARGS) --model-efi $(BMX_BUILD)/asmllm/BOOTX64.EFI \
		--model $(WORKER_MODELS)/synth-s1-v2.asmbin --gguf $(GGUF_DIR)/synth-g1.gguf --measured-efi $(BMX_BUILD)/cvm-echo/BOOTX64.EFI

test-baremetal-wd-gpu:
	sh scripts/gpu/hang.sh
	$(PYTHON) tests/exact/gpu/gen_fam_gguf.py --out $(BUILD)/wd-gpu
	$(PYTHON) $(BM_DIR)/tests/wd_test.py --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --mem 4G \
		--gpu-efi $(BUILD)/gpu/bm/null/BOOTX64.EFI --model $(BUILD)/wd-gpu/synth-phi3-g4.gguf
	sh scripts/gpu/hang.sh lost
	$(PYTHON) $(BM_DIR)/tests/wd_test.py --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --mem 4G \
		--lost-efi $(BUILD)/gpu/bm/null/BOOTX64.EFI --model $(BUILD)/wd-gpu/synth-phi3-g4.gguf
	$(PYTHON) tests/exact/gpu/gen_fam_gguf.py --out $(BUILD)/wd-gpu --only synth-q3-tools.gguf
	sh scripts/gpu/hang.sh odd
	$(PYTHON) $(BM_DIR)/tests/wd_test.py --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --mem 4G \
		--wrong-efi $(BUILD)/gpu/bm/null/BOOTX64.EFI --model $(BUILD)/wd-gpu/synth-q3-tools.gguf
	rm -rf $(BUILD)/wd-gpu $(BUILD)/gpu/bm/null

# As test-baremetal-long-text-a64
.PHONY: test-baremetal-long-text-x86
test-baremetal-long-text-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(BUILD)/server/server
	$(PYTHON) $(BM_DIR)/tests/long_text_test.py $(BMX_TEST_ENG) --go-server $(BUILD)/server/server

# As test-baremetal-long-text-x86, through the no-OS GPU image without a GPU (needs what scripts/gpu/bm.sh needs), with a test's scores
# (runtime/ops/null_model.inc)
.PHONY: test-baremetal-long-text-gpu
test-baremetal-long-text-gpu: $(BUILD)/server/server
	OPS_TEST="-DNULL_MODEL -DNULL_ENDLESS -DNM_MAX=16385" sh scripts/gpu/null_linux.sh
	$(PYTHON) $(BM_DIR)/tests/long_text_test.py --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(BUILD)/gpu/bm/null/BOOTX64.EFI \
		--linux $(BUILD)/gpu/vfio/null-linux/tie-gpu --fast --smp 1 --mem 4G --go-server $(BUILD)/server/server

# A model file whose vocabulary has no usable token (bm_test.py vocab): the requests end with an error
.PHONY: test-baremetal-vocab-x86
test-baremetal-vocab-x86: $(BMX_BUILD)/asmllm-qwen35/BOOTX64.EFI $(Q35_ONE)
	$(PYTHON) $(BM_TEST_PY) vocab --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --smp 2 --model $(Q35_ONE) \
		--efi $(BMX_BUILD)/asmllm-qwen35/BOOTX64.EFI

test-baremetal-sec-x86: $(BMX_BUILD)/echo/BOOTX64.EFI
	$(PYTHON) $(BM_DIR)/tests/sec_test.py $(BMX_TEST_ARGS) \
		--seconds $(BM_SEC_SECONDS) --seed $(BM_SEC_SEED)

# The real engine (build/x86/bm/asmllm) against the Linux binary build/asm-llm:
# console bytes for every model x core count, and the HTTP answers against the
# Go front end driving the same binary
BMX_TEST_ENG = --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(BMX_BUILD)/asmllm/BOOTX64.EFI \
               --linux $(TARGET) --run "$(X86_RUN)"
test-baremetal-console-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) console $(BMX_TEST_ENG) $(foreach m,$(BM_TEST_MODELS),--model $(m)) \
		--smp $(BM_TEST_SMP)

test-baremetal-min-x86: $(BMX_BUILD)/min-asmllm/BOOTX64.EFI $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(WORKER_DEP)
	$(PYTHON) $(BM_DIR)/tests/min_test.py --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(BMX_BUILD)/min-asmllm/BOOTX64.EFI \
		--full-efi $(BMX_BUILD)/asmllm/BOOTX64.EFI --linux $(TARGET) --run "$(X86_RUN)" --model $(firstword $(BM_TEST_MODELS))

# The three modes through engine_args= in LLM.CFG: each gives the Linux binary's bytes
# with the same flag. Under TCG (no AVX-512 in QEMU's CPU model) the fast modes run on
# the AVX2 kernels; BMX_QEMU="qemu-system-x86_64 -accel kvm" on a host with AVX-512 VNNI
# runs them on the VNNI ones.
test-baremetal-modes-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) console $(BMX_TEST_ENG) $(foreach m,$(BM_TEST_MODELS),--model $(m)) \
		--smp $(BM_TEST_SMP) --prompts 2 --engine-opts=--exact --engine-opts=--fast --engine-opts=--fast-prompt

# BMX_VEC_SPLIT=--vec-split: the embeddings / rerank requests of two frames too
# (minutes under TCG; CI passes it with KVM)
BMX_VEC_SPLIT ?=
# Replay receipts from the image: the Go front end's bytes, tie replay, the refusals
.PHONY: test-baremetal-receipt-x86
test-baremetal-receipt-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(BUILD)/server/server $(BUILD)/tie $(WORKER_DEP) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_TEST_PY) receipt $(BMX_TEST_ENG) --model $(firstword $(BM_TEST_MODELS)) --gguf $(GGUF_DIR)/synth-u3-q6k.gguf \
		--smp $(BM_TEST_SMP) --go-server $(BUILD)/server/server

# platform/sha256.asm against the official vectors and hashlib, as a Linux program (qemu-x86_64
# -cpu max has the SHA extensions where the host has not: BMX_MOCK_RUN)
.PHONY: test-sha256-x86
$(BMX_BUILD)/sha256_drv.o: $(BMX_DIR)/tests/sha256_drv.asm
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@
$(BMX_BUILD)/sha256_drv: $(BMX_BUILD)/sha256_drv.o $(BMX_BUILD)/platform/sha256.o
	$(X86_LD) $^ -o $@
test-sha256-x86: $(BMX_BUILD)/sha256_drv
	$(PYTHON) $(BM_DIR)/tests/sha256_test.py --bin $< --run "$(BMX_MOCK_RUN)"

# test-receipt-text-a64's x86 twin
.PHONY: test-receipt-text-x86
$(BMX_BUILD)/text_drv.o: $(BMX_DIR)/tests/text_drv.asm $(BMX_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@
$(BMX_BUILD)/text_drv: $(BMX_BUILD)/text_drv.o $(addprefix $(BMX_BUILD)/platform/,http.o receipt.o sha256.o util.o steer.o)
	$(X86_LD) --unresolved-symbols=ignore-all $^ -o $@
test-receipt-text-x86: $(BMX_BUILD)/text_drv
	$(PYTHON) $(BM_DIR)/tests/text_test.py --bin $< --run "$(BMX_MOCK_RUN)"

# platform/clock_pick.asm: which figure for the TSC's frequency is used, on real machines' figures
.PHONY: test-clock-x86
$(BMX_BUILD)/clock_drv.o: $(BMX_DIR)/tests/clock_drv.asm
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@
$(BMX_BUILD)/clock_drv: $(BMX_BUILD)/clock_drv.o $(BMX_BUILD)/platform/clock_pick.o
	$(X86_LD) $^ -o $@
test-clock-x86: $(BMX_BUILD)/clock_drv
	$(PYTHON) $(BMX_DIR)/tests/clock_test.py --bin $< --run "$(BMX_MOCK_RUN)"

test-baremetal-server-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(BUILD)/server/server $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) server $(BMX_TEST_ENG) --model $(firstword $(BM_TEST_MODELS)) \
		--smp $(BM_TEST_SMP) --go-server $(BUILD)/server/server $(BMX_VEC_SPLIT)

# The stop request: QEMU's system_powerdown (q35's ACPI fixed power button) and the
# HTTP routes, idle, mid-answer of the real engine, at the console prompt
test-baremetal-power-x86: $(BMX_BUILD)/echo/BOOTX64.EFI $(BMX_BUILD)/asmllm/BOOTX64.EFI $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) power $(BMX_TEST_ARGS) --model-efi $(BMX_BUILD)/asmllm/BOOTX64.EFI \
		--model $(firstword $(BM_TEST_MODELS))

# Memory protection: writes to code and constants and execution of data, heap
# and stack fault; a stack overflow stops at its guard page
test-baremetal-wx-x86: $(BMX_BUILD)/selftest/BOOTX64.EFI
	$(PYTHON) $(BM_DIR)/tests/wx_test.py --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" \
		--efi $(BMX_BUILD)/selftest/BOOTX64.EFI

# Keyed numbers and what the stack accepts from the wire, as on ARM
test-baremetal-net-x86: $(BMX_BUILD)/echo/BOOTX64.EFI $(BMX_BUILD)/selftest/BOOTX64.EFI
	$(PYTHON) $(BM_DIR)/tests/net_test.py $(BMX_TEST_ARGS) --selftest-efi $(BMX_BUILD)/selftest/BOOTX64.EFI

# More than one request at a time (tests/multi_test.py, as on ARM); fewer tokens
# per request and a looser bound on a health check: one engine step of the x86
# engine under TCG can take a second. Its timing cases need answers that outlast
# the clients' start; under KVM this small model answers in milliseconds, so CI
# runs it under TCG
BMX_MULTI_ARGS ?= --n 8 --n-health 40 --n-queue 24 --health-max 5
test-baremetal-multi-x86: $(BMX_BUILD)/echo/BOOTX64.EFI $(BMX_BUILD)/asmllm/BOOTX64.EFI $(WORKER_DEP) $(GGUF_DIR)/gguf.json $(BUILD)/server/server $(TARGET)
	$(PYTHON) $(BM_DIR)/tests/multi_test.py $(BMX_TEST_ARGS) --kept $(GGUF_DIR)/synth-g1.gguf --model-efi $(BMX_BUILD)/asmllm/BOOTX64.EFI \
		--model $(firstword $(BM_TEST_MODELS)) --model1 $(WORKER_MODELS)/synth-q1-q4k.asmbin \
		--go-server $(BUILD)/server/server --linux $(TARGET) $(BMX_MULTI_ARGS)

# The bearer token from a stand-in AWS, Azure and Google metadata service on the host
test-baremetal-md-x86: $(BMX_BUILD)/echo/BOOTX64.EFI
	$(PYTHON) $(BM_DIR)/tests/md_test.py $(BMX_TEST_ARGS)

# ENA driver against a device model (x86/baremetal/tests/ena_mock.asm, a
# Linux program), no hardware: the ARM driver's checks (ena_test.py)
$(BMX_BUILD)/ena_mock.o: $(BMX_DIR)/tests/ena_mock.asm
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@
$(BMX_BUILD)/ena_mock: $(BMX_BUILD)/ena_mock.o $(BMX_BUILD)/platform/ena.o $(BMX_BUILD)/platform/util.o
	$(X86_LD) -static $^ -o $@
test-ena-x86: $(BMX_BUILD)/ena_mock
	$(PYTHON) $(BM_DIR)/tests/ena_test.py --bin $(BMX_BUILD)/ena_mock --run "$(BMX_MOCK_RUN)"

# gVNIC driver against a device model (x86/baremetal/tests/gvnic_mock.c, a Linux
# program), no hardware: the ARM driver's checks (gvnic_test.py). Then the
# confidential VM image's object as in an Intel TDX guest, where the card and the
# image know the shared memory by different addresses.
$(BMX_BUILD)/gvnic_mock: $(BMX_DIR)/tests/gvnic_mock.c $(BMX_BUILD)/platform/gvnic.o $(BMX_BUILD)/platform/util.o
	$(BMX_CC) -O1 -Wall -Wextra -static $^ -o $@
$(BMX_BUILD)/gvnic_mock_tdx: $(BMX_DIR)/tests/gvnic_mock.c $(BMX_BUILD)/platform-cvm/gvnic.o $(BMX_BUILD)/platform-cvm/util.o
	$(BMX_CC) -O1 -Wall -Wextra -DTDX -static $^ -o $@
test-gvnic-x86: $(BMX_BUILD)/gvnic_mock $(BMX_BUILD)/gvnic_mock_tdx
	$(PYTHON) $(BM_DIR)/tests/gvnic_test.py --arch x86 --bin $(BMX_BUILD)/gvnic_mock --run "$(BMX_MOCK_RUN)"
	$(PYTHON) $(BM_DIR)/tests/gvnic_test.py --arch x86 --bin $(BMX_BUILD)/gvnic_mock_tdx --run "$(BMX_MOCK_RUN)"

# The cards a hostile host offers (x86/baremetal/tests/nic_attack.c, a Linux program):
# virtio-net with a used ring that runs past its buffers, and which drivers a
# confidential VM image asks
$(BMX_BUILD)/virtio_attack: $(BMX_DIR)/tests/nic_attack.c $(BMX_BUILD)/platform/virtio_net.o
	$(BMX_CC) -O1 -Wall -Wextra -static -DVIRTIO $^ -o $@
$(BMX_BUILD)/nic_pick: $(BMX_DIR)/tests/nic_attack.c $(BMX_BUILD)/platform-cvm/nic.o $(BMX_BUILD)/platform-cvm/acpi.o $(BMX_BUILD)/platform-cvm/metadata.o
	$(BMX_CC) -O1 -Wall -Wextra -static -no-pie -Wl,-z,muldefs,-z,noexecstack,--unresolved-symbols=ignore-all $^ -o $@
$(BM_BUILD)/virtio_attack: $(BMX_DIR)/tests/nic_attack.c $(BM_BUILD)/platform/virtio_net.o
	$(A64_CC) -O1 -Wall -Wextra -static -DVIRTIO $^ -o $@
.PHONY: test-nic-attack-x86 test-nic-attack-a64
test-nic-attack-a64: $(BM_BUILD)/virtio_attack
	$(A64_RUN) $<
test-nic-attack-x86: $(BMX_BUILD)/virtio_attack $(BMX_BUILD)/nic_pick
	$(BMX_MOCK_RUN) $(BMX_BUILD)/virtio_attack
	$(BMX_MOCK_RUN) $(BMX_BUILD)/nic_pick

# The query of /v1/attestation with a nonce and a receipt of every length
# (x86/baremetal/tests/query_attack.c, a Linux program)
$(BMX_BUILD)/query_attack: $(BMX_DIR)/tests/query_attack.c $(BMX_BUILD)/platform-cvm/evidence.o $(BMX_BUILD)/platform-cvm/attest.o
	$(X86_OBJCOPY) $(foreach s,rec rec_on bind,--globalize-symbol=g_att_$(s)) $(BMX_BUILD)/platform-cvm/evidence.o $@.o
	$(X86_OBJCOPY) --globalize-symbol=tpm_userdata $(BMX_BUILD)/platform-cvm/attest.o $@.attest.o
	$(BMX_CC) -O1 -Wall -Wextra -static -no-pie -Wl,-z,noexecstack,--unresolved-symbols=ignore-all $< $@.o $@.attest.o -o $@
.PHONY: test-query-attack-x86
test-query-attack-x86: $(BMX_BUILD)/query_attack
	$(BMX_MOCK_RUN) $(BMX_BUILD)/query_attack

# A disk controller that lies to the GPU images' driver (x86/baremetal/tests/nvme_attack.c, a Linux
# program around it). NVME_ATTACK="SECONDS SEED"
NVME_ATTACK  ?= 20 1
$(BMX_BUILD)/nvme_attack: $(BMX_DIR)/tests/nvme_attack.c $(BMX_BUILD)/platform-gpu/nvme.o
	$(X86_OBJCOPY) $(foreach s,known open first mem ns ahead seg piece,--globalize-symbol=g_nv_$(s)) $(BMX_BUILD)/platform-gpu/nvme.o $@.o
	$(BMX_CC) -O1 -Wall -Wextra -static -no-pie -Wl,-z,noexecstack $< $@.o -o $@
.PHONY: test-nvme-attack-x86
test-nvme-attack-x86: $(BMX_BUILD)/nvme_attack
	$(BMX_MOCK_RUN) $(BMX_BUILD)/nvme_attack $(NVME_ATTACK)

# Hostile bodies for the routes that read JSON (x86/baremetal/tests/vec_attack.c, a
# Linux program around the images' own objects): lists longer than they were counted,
# answers longer than their buffer, and random ones
VEC_ATTACK_N ?= 200000
VEC_ATTACK_SEED ?=
A64_CC       ?= $(if $(filter aarch64 arm64,$(HOST_ARCH)),cc,aarch64-linux-gnu-gcc)
VEC_ATTACK_LD = -O1 -Wall -Wextra -static -no-pie -Wl,-z,muldefs,-z,noexecstack,--unresolved-symbols=ignore-all
# all_vars: every variable of the images that a program's objects name is in it (--unresolved-symbols lets one that isn't there pass, at address 0)
all_vars = @for v in $$(readelf -sW $(filter %.o,$^) | awk '$$7 == "UND" && $$8 ~ /^g_/ {print $$8}' | sort -u); do readelf -sW $@ | \
	awk -v v=$$v '$$8 == v && $$7 != "UND" {f = 1} END {exit !f}' || { echo "$@: $$v isn't there and would be read at address 0"; rm -f $@; exit 1; }; done
$(foreach b,$(BMX_BUILD) $(BM_BUILD),$(addprefix $(b)/,vec_attack answer_drv input_attack firmware_test)): $(BMX_DIR)/tests/guarded.h
# (platform-over: what is over is filled with A5h and not with 0 (platform/bm.inc OVER), for whoever reads it)
$(BMX_BUILD)/platform-over/%.o: $(BMX_DIR)/platform/%.asm $(BMX_BUILD)/platform/%.o
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_NITRO_CPU -DBM_PROMPT -DOVER=0xA5 $< -o $@
$(BM_BUILD)/platform-over/%.o: $(BM_DIR)/platform/%.s $(BM_BUILD)/platform/%.o
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) --defsym BM_PROMPT=1 --defsym OVER=0xA5 $< -o $@
over_objs = $(addprefix $(1)/platform-over/,$(addsuffix .o,$(2)))
vec_attack_objs = $(call over_objs,$(1),vec decide msgs unused tools rulevm api http fmt receipt sha256 util steer)
$(BMX_BUILD)/vec_attack: $(BMX_DIR)/tests/vec_attack.c $(BMX_DIR)/tests/unset.h $(call vec_attack_objs,$(BMX_BUILD))
	$(BMX_CC) $(VEC_ATTACK_LD) $(filter-out %.h,$^) -o $@
	$(all_vars)
$(BM_BUILD)/vec_attack: $(BMX_DIR)/tests/vec_attack.c $(BMX_DIR)/tests/unset.h $(call vec_attack_objs,$(BM_BUILD))
	$(A64_CC) $(VEC_ATTACK_LD) $(filter-out %.h,$^) -o $@
	$(all_vars)
# What the images make of the firmware's tables and memory map, of addresses in LLM.CFG and
# of a firmware call that hangs (x86/baremetal/tests/firmware_test.c, linked the same way)
$(BMX_BUILD)/firmware_test: $(BMX_DIR)/tests/firmware_test.c \
		$(addprefix $(BMX_BUILD)/platform/,$(addsuffix .o,acpi console efi parts smp kernel mmu watchdog power sha256 util pci clock clock_pick tpm)) \
		$(BMX_BUILD)/platform-gpu-cc/google.o $(BMX_BUILD)/platform-gpu-cc/evidence.o $(BMX_BUILD)/platform-cvm/tdx.o $(BMX_BUILD)/platform-gpu-cc/pager.o $(BMX_BUILD)/platform-gpu/mmu.o \
		$(BMX_DIR)/tests/gsp_dat.asm gpu/bm/nvidia/gsp_dat.inc 00-engine/baremetal/crc32.inc
	$(NASM) -f elf64 -DGSP_BYTES=1000 -DGSP_CRC32=0xe1af9bce -I00-engine/baremetal/ -Igpu/bm/ $(BMX_DIR)/tests/gsp_dat.asm -o $@.gsp.o
	$(X86_OBJCOPY) $(addprefix --globalize-symbol=,g_pg_ch g_pg_fr g_pg_chunks g_pg_bio vol_read block_of) --redefine-sym vol_read=block_of $(BMX_BUILD)/platform-gpu-cc/pager.o $@.pager.o
	$(X86_OBJCOPY) $(foreach s,crb_find crb_buf_ok g_crb,--globalize-symbol=$(s)) $(BMX_BUILD)/platform/tpm.o $@.tpm.o
	$(X86_OBJCOPY) --globalize-symbol=g_regions --globalize-symbol=g_nregions --redefine-sym plat_reset=real_reset --redefine-sym plat_reset_raw=real_reset_raw $(BMX_BUILD)/platform/kernel.o $@.kernel.o
	$(X86_OBJCOPY) --redefine-sym plat_map_mmio=real_map_mmio --redefine-sym g_map_top=mmu_map_top $(BMX_BUILD)/platform/mmu.o $@.mmu.o
	$(X86_OBJCOPY) --redefine-sym plat_map_mmio=pager_map_mmio --redefine-sym g_pml4=pager_pml4 --redefine-sym g_map_top=pager_map_top $(BMX_BUILD)/platform-gpu/mmu.o $@.gpummu.o
	$(X86_OBJCOPY) $(foreach s,g_pf ipi g_lapic cpu_wake_all,--globalize-symbol=$(s)) --redefine-sym g_cpus_up=smp_cpus_up $(BMX_BUILD)/platform/smp.o $@.smp.o
	$(X86_OBJCOPY) --redefine-sym g_efi_systab=vol_systab --redefine-sym efi_slurp=real_slurp --globalize-symbol=g_efi_root --globalize-symbol=g_cfg_err $(BMX_BUILD)/platform/efi.o $@.efi.o
	$(X86_OBJCOPY) --globalize-symbol=log_len --globalize-symbol=mailbox $(BMX_BUILD)/platform-cvm/tdx.o $@.tdx.o
	$(BMX_CC) $(VEC_ATTACK_LD) $(filter-out %.h %.asm %.inc %/tpm.o %/tdx.o %/kernel.o %/mmu.o %/smp.o %/efi.o %/pager.o,$^) $@.gsp.o $@.kernel.o $@.mmu.o $@.smp.o $@.efi.o $@.tpm.o $@.tdx.o $@.pager.o $@.gpummu.o -o $@ -lpthread
$(BM_BUILD)/firmware_test: $(BMX_DIR)/tests/firmware_test.c \
		$(addprefix $(BM_BUILD)/platform/,$(addsuffix .o,acpi console efi parts smp smmu watchdog power util pci gvnic vmbus kernel mmu tpm))
	$(A64_OBJCOPY) --globalize-symbol=crb_buf_ok --globalize-symbol=g_crb $(BM_BUILD)/platform/tpm.o $@.tpm.o
	$(A64_OBJCOPY) --globalize-symbol=g_pt_root $(BM_BUILD)/platform/mmu.o $@.mmu.o
	$(A64_OBJCOPY) --globalize-symbol=g_regions --globalize-symbol=g_nregions --redefine-sym plat_reset=real_reset $(BM_BUILD)/platform/kernel.o $@.kernel.o
	$(A64_OBJCOPY) --globalize-symbol=gv_its $(BM_BUILD)/platform/gvnic.o $@.gvnic.o
	$(A64_OBJCOPY) --redefine-sym hv_detect=hv_detect_fadt $(BM_BUILD)/platform/vmbus.o $@.vmbus.o
	$(A64_OBJCOPY) --globalize-symbol=g_pf $(BM_BUILD)/platform/smp.o $@.smp.o
	$(A64_OBJCOPY) --globalize-symbol=g_power_reset $(BM_BUILD)/platform/power.o $@.power.o
	$(A64_OBJCOPY) --redefine-sym g_efi_systab=vol_systab --redefine-sym efi_slurp=real_slurp --globalize-symbol=g_efi_root --globalize-symbol=g_efi_model --globalize-symbol=g_cfg_err $(BM_BUILD)/platform/efi.o $@.efi.o
	$(A64_CC) $(VEC_ATTACK_LD) $(filter-out %.h %/gvnic.o %/vmbus.o %/kernel.o %/smp.o %/efi.o %/power.o %/mmu.o %/tpm.o,$^) $@.tpm.o $@.power.o $@.mmu.o $@.gvnic.o $@.smp.o $@.efi.o $@.kernel.o $@.vmbus.o -o $@ -lpthread
# Frames, HTTP requests, the metadata service's answers and LLM.CFG, cut off at every byte and with other bytes
# (x86/baremetal/tests/input_attack.c, linked the same way, but that nothing may be missing: a variable that is would be read at 0;
# its private entry points made global)
INPUT_NAMES := g_open eth_input g_dhcp_xid g_dhcp_state http_conn md_parse md_userdata md_tcp g_net_mask g_net_gw g_net_ip g_tcp_port g_att_done g_att_ndig
INPUT_OBJS  := net tcp http rest metadata cfg util steer keep sha256 nitro
INPUT_NITRO := `[ $$o != nitro ] || echo --redefine-sym attest_http=nitro_attest_http`
$(BMX_BUILD)/input_attack: $(BMX_DIR)/tests/input_attack.c $(foreach o,$(INPUT_OBJS) evidence,$(BMX_BUILD)/platform/$(o).o)
	for o in $(INPUT_OBJS) evidence; do $(X86_OBJCOPY) $(addprefix --globalize-symbol=,$(INPUT_NAMES)) $(INPUT_NITRO) $(BMX_BUILD)/platform/$$o.o $@.$$o.o || exit 1; done
	$(BMX_CC) $(VEC_ATTACK_LD) $< $(foreach o,$(INPUT_OBJS) evidence,$@.$(o).o) -Wl,--unresolved-symbols=report-all -o $@
$(BM_BUILD)/input_attack: $(BMX_DIR)/tests/input_attack.c $(foreach o,$(INPUT_OBJS),$(BM_BUILD)/platform/$(o).o)
	for o in $(INPUT_OBJS); do $(A64_OBJCOPY) $(addprefix --globalize-symbol=,$(INPUT_NAMES)) $(INPUT_NITRO) $(BM_BUILD)/platform/$$o.o $@.$$o.o || exit 1; done
	$(A64_CC) $(VEC_ATTACK_LD) $< $(foreach o,$(INPUT_OBJS),$@.$(o).o) -Wl,--unresolved-symbols=report-all -o $@
.PHONY: test-input-attack-x86 test-input-attack-a64
test-input-attack-x86: $(BMX_BUILD)/input_attack
	$(BMX_MOCK_RUN) $<
test-input-attack-a64: $(BM_BUILD)/input_attack
	$(A64_RUN) $<
.PHONY: test-firmware-x86 test-firmware-a64
test-firmware-x86: $(BMX_BUILD)/firmware_test
	$(BMX_MOCK_RUN) $<
test-firmware-a64: $(BM_BUILD)/firmware_test
	$(A64_RUN) $<
.PHONY: test-vec-attack-x86 test-vec-attack-a64
test-vec-attack-x86: $(BMX_BUILD)/vec_attack
	$(BMX_MOCK_RUN) $(BMX_BUILD)/vec_attack $(VEC_ATTACK_N) $(VEC_ATTACK_SEED)
test-vec-attack-a64: $(BM_BUILD)/vec_attack
	$(A64_RUN) $(BM_BUILD)/vec_attack $(VEC_ATTACK_N) $(VEC_ATTACK_SEED)

# fmt.asm against the Go server, as test-fmt-a64 (the same cases)
$(BMX_BUILD)/fmt_drv.o: $(BMX_DIR)/tests/fmt_drv.asm
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@
$(BMX_BUILD)/fmt_drv: $(BMX_BUILD)/fmt_drv.o $(BMX_BUILD)/platform/fmt.o
	$(X86_LD) -static $^ -o $@
test-fmt-x86: $(BMX_BUILD)/fmt_drv
	$(PYTHON) scripts/gen_pow10.py --check
	$(PYTHON) $(BM_DIR)/tests/fmt_test.py --bin $(BMX_BUILD)/fmt_drv --run "$(BMX_MOCK_RUN)" --n $(FMT_N) --go $(GO)

# the chat templates against the Go server's, as test-chat-a64, and through the images
$(BMX_BUILD)/chat_drv: $(BMX_DIR)/tests/chat_drv.asm $(SHARED_DIR)/chat.inc $(SHARED_DIR)/chat_rules.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@.o
	$(X86_LD) -static $@.o -o $@
test-chat-x86: $(BMX_BUILD)/chat_drv
	cd server && CHAT_DRV="$(strip $(BMX_MOCK_RUN) $(abspath $<))" $(GO_TEST) -count=1 -run '^TestChatAsm$$' .
test-baremetal-chat-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(BMX_BUILD)/asmllm-qwen35/BOOTX64.EFI $(TARGET) $(Q35_TARGET) \
                         $(BUILD)/server/server $(GGUF_DIR)/gguf.json $(CHAT_DIR)/stamp
	$(PYTHON) $(BM_TEST_PY) chat $(BMX_TEST_ENG) $(foreach m,$(CHAT_MODELS),--model $(m)) \
		--smp 2 --timeout 1200 --go-server $(BUILD)/server/server $(if $(CHAT_PART),--share $(CHAT_PART))
	$(PYTHON) $(BM_TEST_PY) chat --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" \
		--efi $(BMX_BUILD)/asmllm-qwen35/BOOTX64.EFI --linux $(Q35_TARGET) --run "$(X86_RUN)" \
		$(foreach m,$(CHAT_Q35),--model $(m)) --smp 2 --timeout 1200 --go-server $(BUILD)/server/server $(if $(CHAT_PART),--share $(CHAT_PART))

# VMBus, netvsc, the shutdown channel and power.asm's Hyper-V side against a
# host model (x86/baremetal/tests/hv_mock.asm, a Linux program, and the ARM
# driver's hv_test.py with --arch x86), no Hyper-V: the same checks as on ARM
# and a seeded fuzz pass over what the host writes (HV_FUZZ_ITERS, HV_SEED).
# test-hyperv-cvm-x86: the same with the confidential VM image's objects
# (BM_CVM; outside an isolated guest its CVM paths stay dormant) and the
# cases only that image handles (several shutdown channels, a late offer).
# test-hyperv-tdx-x86: those objects as an Azure guest on Intel TDX (MOCK_TDX).
HV_FUZZ_ITERS ?= 20000
HV_SEED ?= 1
HV_TEST_ARGS = --arch x86 --run "$(BMX_MOCK_RUN)" --fuzz-iters $(HV_FUZZ_ITERS) --seed $(HV_SEED)
BMX_HV_DRV := vmbus netvsc hv_ic power util
$(BMX_BUILD)/hv_mock.o: $(BMX_DIR)/tests/hv_mock.asm $(BMX_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@
$(BMX_BUILD)/hv_mock: $(BMX_BUILD)/hv_mock.o $(foreach o,$(BMX_HV_DRV),$(BMX_BUILD)/platform/$(o).o)
	$(X86_LD) -static $^ -o $@
$(BMX_BUILD)/hv_mock_cvm: $(BMX_BUILD)/hv_mock.o $(foreach o,$(BMX_HV_DRV) cvm,$(BMX_BUILD)/platform-cvm/$(o).o)
	$(X86_LD) -static $^ -o $@
$(BMX_BUILD)/hv_mock_tdx.o: $(BMX_DIR)/tests/hv_mock.asm $(BMX_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DMOCK_TDX $< -o $@
$(BMX_BUILD)/hv_mock_tdx: $(BMX_BUILD)/hv_mock_tdx.o $(foreach o,$(BMX_HV_DRV) cvm,$(BMX_BUILD)/platform-cvm/$(o).o)
	$(X86_LD) -static $^ -o $@
test-hyperv-x86: $(BMX_BUILD)/hv_mock
	$(PYTHON) $(BM_DIR)/tests/hv_test.py --bin $(BMX_BUILD)/hv_mock $(HV_TEST_ARGS)
test-hyperv-cvm-x86: $(BMX_BUILD)/hv_mock_cvm
	$(PYTHON) $(BM_DIR)/tests/hv_test.py --bin $(BMX_BUILD)/hv_mock_cvm $(HV_TEST_ARGS)
.PHONY: test-hyperv-tdx-x86
test-hyperv-tdx-x86: $(BMX_BUILD)/hv_mock_tdx
	$(PYTHON) $(BM_DIR)/tests/hv_test.py --bin $(BMX_BUILD)/hv_mock_tdx --tdx $(HV_TEST_ARGS)

# Q4_K and Q4_0 weights (.asmbin v3 with a layer table), console bytes against the
# Linux binary (Qwen3.5 needs the engine's QWEN35 build: test-baremetal-q35-x86). The Q4
# kernels run at about 4 s per token under TCG, hence the long timeout per boot.
BMX_MORE_MODELS ?= $(WORKER_MODELS)/synth-q1-q4k.asmbin $(WORKER_MODELS)/synth-q2-q40.asmbin
# The load step (engine_load on a GGUF file: the tensors through the firmware's reads into
# the engine's image), as test-baremetal-load-a64: each mode gives the Linux binary's bytes,
# the file is never in memory beside the image; the files the engine refuses, with their lines
BMX_LOAD_MODELS ?= $(GGUF_DIR)/synth-g4-mix.gguf $(GGUF_DIR)/synth-u3-q6k.gguf $(GGUF_DIR)/synth-g12-all.gguf
.PHONY: test-baremetal-load-x86
test-baremetal-load-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_TEST_PY) load $(BMX_TEST_ENG) $(foreach m,$(BMX_LOAD_MODELS),--model $(m)) \
		--smp 2 --timeout 1200 --bad $(GGUF_DIR)/gguf.json

# The model check, as test-baremetal-verify-a64 (the x86 image reads an .asmbin file
# whole, in order: the first block that differs is the one named), and again on a GGUF
# file, which the load step reads tensor by tensor
BMX_STREAMED ?= $(GGUF_DIR)/synth-g4-mix.gguf
test-baremetal-verify-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(BUILD)/tie-crc $(GGUF_DIR)/gguf.json $(WORKER_DEP)
	TIE_CRC=$(BUILD)/tie-crc $(PYTHON) scripts/test_tiecrc.py
	$(PYTHON) $(BM_TEST_PY) verify $(BMX_TEST_ENG) $(foreach m,$(BM_VERIFY_MODELS),--model $(m)) \
		--smp 2 --timeout 1200 --tie-crc $(BUILD)/tie-crc
	$(PYTHON) $(BM_TEST_PY) verify $(BMX_TEST_ENG) --model $(BMX_STREAMED) --smp 2 --timeout 1200 --tie-crc $(BUILD)/tie-crc

test-baremetal-parts-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(BUILD)/tie-crc $(GGUF_DIR)/gguf.json $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) parts $(BMX_TEST_ENG) $(foreach m,$(BM_PARTS_MODELS),--model $(m)) \
		--smp 2 --timeout 1200 --tie-crc $(BUILD)/tie-crc
	$(PYTHON) $(BM_TEST_PY) parts $(BMX_TEST_ENG) --model $(BMX_STREAMED) --smp 2 --timeout 1200 --tie-crc $(BUILD)/tie-crc

test-baremetal-bigfile-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(BUILD)/tie-crc $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) bigfile $(BMX_TEST_ENG) --model $(firstword $(BM_PARTS_MODELS)) \
		--smp 2 --mem 8G --timeout 1200 --tie-crc $(BUILD)/tie-crc

test-baremetal-models-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) console $(BMX_TEST_ENG) $(foreach m,$(BMX_MORE_MODELS),--model $(m)) \
		--smp $(BM_TEST_SMP) --timeout 1200

# GGUF files through the image (the engine's own load step, as on Linux): one
# with the types of a Q4_K_M file (its vocabulary writes no text: the run and
# the answer's end are compared), an untied and an F32 one, console bytes
# against build/asm-llm. Then the Qwen3.5 image (BMX_ENGINE=asmllm-qwen35, the engine's
# QWEN35 build: the raw images of qwen35 rows) against build/asm-llm-qwen35 on a
# v3 .asmbin, a Qwen3.5 GGUF file and one with the types of a Q4_K_M file.
BMX_GGUF_MODELS ?= $(GGUF_DIR)/synth-g4-mix.gguf $(GGUF_DIR)/synth-u1-untied.gguf $(GGUF_DIR)/synth-g10-f32.gguf
BMX_Q35_MODELS  ?= $(GOLDEN_Q35)/models/synth-q1-v3.asmbin $(GGUF_DIR)/synth-q1.gguf $(GGUF_DIR)/synth-q3-q4km.gguf
.PHONY: test-baremetal-gguf-x86 test-baremetal-q35-x86
test-baremetal-gguf-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_TEST_PY) console $(BMX_TEST_ENG) $(foreach m,$(BMX_GGUF_MODELS),--model $(m)) \
		--smp $(BM_TEST_SMP) --prompts 2 --timeout 1200
test-baremetal-q35-x86: $(BMX_BUILD)/asmllm-qwen35/BOOTX64.EFI $(Q35_TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(BM_TEST_PY) console --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" \
		--efi $(BMX_BUILD)/asmllm-qwen35/BOOTX64.EFI --linux $(Q35_TARGET) --run "$(X86_RUN)" \
		$(foreach m,$(BMX_Q35_MODELS),--model $(m)) --smp $(BM_TEST_SMP) --prompts 2 --timeout 1200

# Upstream's GPU engine (00-engine), built apart from the CPU engine, against
# upstream's own shared code in gpu/upstream (gpu/README.md). No CPU target
# depends on these.
GPU_TARGET ?= nvidia-ga10x
.PHONY: gpu test-gpu-separation test-gpu-programs test-gpu-contexts test-gpu-receipt gpu-firmware test-gpu-firmware
gpu:
	sh scripts/gpu/build.sh $(GPU_TARGET)
test-gpu-separation:
	sh scripts/gpu/test_separation.sh
# Upstream's Qwen3.5 code as TIE stages it, on files that contradict themselves: Qwen4's second file and the engine for it,
# and the tokenizers that the op runtime has from there (x86-64 Linux, no GPU; numpy)
.PHONY: test-gpu-qwen35-bounds
test-gpu-qwen35-bounds:
	sh scripts/gpu/test_ple_bounds.sh
	sh scripts/gpu/test_tok_unwind.sh
	python3 scripts/gpu/test_vocab_runs.py
# The op layer's graph programs (NASM source through
# gpu/bm/runtime/ops/opg.inc): each assembles with nasm alone and reads back
# whole; sources with errors are refused (needs nasm, python3)
test-gpu-programs:
	sh gpu/bm/runtime/ops/tests/test_programs.sh
	$(PYTHON) tests/exact/gpu/test_kqctas.py
	$(PYTHON) tests/exact/gpu/test_kqwhole.py
	$(PYTHON) tests/exact/gpu/test_kgdown.py
# A model file is hostile, the GPU engines' part (scripts/gpu/test_hostile_files.py), without a GPU: files whose
# tensors, keys and tables contradict each other.  -files: the GPU containers' engine (and so the no-OS images'), its
# null family under scripts/guard_run.c, with HOSTILE_SECONDS more of changes at random for each file; x86-64 Linux
# with nasm; HOSTILE_PART=amd: the V710's engine; HOSTILE_PART=null or trace: half of it (scripts/gpu/hostile.sh).  -nv: the ARM64 engine for NVIDIA's driver, against the model of it (qemu-aarch64 on x86-64).
.PHONY: test-gpu-hostile-files test-gpu-hostile-nv
HOSTILE_SECONDS ?= 0
HOSTILE_PART ?= files
test-gpu-hostile-files:
	sh scripts/gpu/hostile.sh $(HOSTILE_PART) $(HOSTILE_SECONDS) $(FUZZ_FILES_SEED) $(FUZZ_FILES_KEEP)
test-gpu-hostile-nv:
	sh scripts/gpu/hostile.sh nv $(HOSTILE_SECONDS) $(FUZZ_FILES_SEED) $(FUZZ_FILES_KEEP)
# Every context size from 512 to 262,144 has kernels for its graphs, fast and
# exact, or the engine takes a smaller one and says so; and the headers of real
# files fit their graph programs; and how a dense model's prompt is cut up (no GPU)
test-gpu-contexts:
	sh scripts/gpu/ops.sh
	$(PYTHON) tests/exact/gpu/test_dense_rule.py
	$(PYTHON) tests/exact/gpu/test_contexts.py
	$(PYTHON) tests/exact/gpu/test_real_files.py
# The Blackwell engine on a card in confidential mode, which the Go server
# owns (docs/GPU-CC.md), against the model of such a card: before every launch
# its protected memory is what today's engine would have written, byte for
# byte. No GPU. x86-64 Linux with nasm, ld, Go and numpy.
.PHONY: test-gpu-cc
test-gpu-cc: $(GGUF_DIR)/gguf.json
	sh scripts/gpu/test_cc.sh
# The system image for a Google Cloud VM with a GPU in confidential mode
# (docs/GPU-CC.md, "The image for it"): ENGINE=FILE, KEYS=DIR and the rest as
# scripts/gpu/cc-image.sh says; Linux or Docker.
#   make test-gpu-cc-image    two test images, with keys made for the test,
#                             started under QEMU without a GPU (x86-64 Linux:
#                             the tools of scripts/gpu/cc-image-tools.Dockerfile
#                             with TEST=1, and python3-virt-firmware's Python)
.PHONY: gpu-cc-image test-gpu-cc-image
gpu-cc-image:
	sh scripts/gpu/cc-image.sh $(or $(CC_STEPS),build sign pack)
test-gpu-cc-image: $(TARGET) $(SYNTH_DIR)/models.json
	sh scripts/gpu/test_cc_image.sh $(TARGET) $(SYNTH_DIR)/synth-q2-q40.asmbin $(CC_CASES)
# What a DGX Spark tells about itself (gpu/spark/look.py: reads only), on a
# made-up one: the summary, and nothing private in it (needs python3)
.PHONY: test-spark-look
test-spark-look:
	$(PYTHON) -B gpu/spark/look_test.py
# One kernel through the ARM64 client of NVIDIA's driver (gpu/spark/hello.py,
# nvrm.s) against a model of the driver and the GPU; needs python3, aarch64
# binutils (TOOL=prefix) and, off ARM64, qemu-aarch64; with nasm on x86-64 also
# that sm120.s is current and the launch descriptor is upstream's
.PHONY: test-spark-hello
test-spark-hello:
	$(PYTHON) -B gpu/spark/hello_test.py
# Buffers of 5 and 13 GiB as the engine has its weights, read back whole
# (gpu/spark/big.py), against the same model (2 GB of disk while it runs)
.PHONY: test-spark-big
test-spark-big:
	$(PYTHON) -B gpu/spark/big_test.py
# What the engine starts on the GPU for a small Qwen3 and a small Qwen3.5 in
# exact mode, played launch by launch (gpu/spark/steps.py, tapes/) against the
# same model; with nasm and numpy on x86-64 also that the tapes hold today's
# kernels (made by gpu/spark/tape.py; test-spark-steps-emu: the tapes' sums
# again, their kernels on the SASS emulator, about an hour)
.PHONY: test-spark-steps test-spark-steps-emu
test-spark-steps:
	$(PYTHON) -B gpu/spark/spark_steps_test.py
	[ "$$(uname -m)" != x86_64 ] || ! command -v nasm > /dev/null || $(PYTHON) -B gpu/spark/tape.py --check
test-spark-steps-emu:
	sh scripts/gpu/ops.sh > /dev/null
	$(PYTHON) -B gpu/spark/spark_steps_test.py --emu qwen3
	$(PYTHON) -B gpu/spark/spark_steps_test.py --emu qwen35
	$(PYTHON) -B gpu/spark/spark_steps_test.py --emu qwen3-new
# The ARM64 engine for NVIDIA GPUs (gpu/arm64): its launches and weights are the
# x86-64 engine's, for a small Qwen3 and a small Qwen3.5; needs nasm, numpy, x86-64 Linux, aarch64
# binutils (TOOL=prefix) and qemu-aarch64. -emu: whole models on the SASS
# emulator, the CPU engine's scores, then fast mode's near them (an hour or more)
.PHONY: test-arm64-engine test-arm64-engine-emu
test-arm64-engine:
	$(PYTHON) -B gpu/arm64/gen.py --check
	$(PYTHON) -B gpu/arm64/tests/engine_test.py launches
	$(PYTHON) -B gpu/arm64/tests/engine_test.py tried
	$(PYTHON) -B gpu/arm64/tests/att_test.py
	XEMU_SCHED=sm120 $(PYTHON) -B gpu/arm64/tests/att_test.py
# Qwen3-4B's four recorded questions on a Spark (gpu/spark/ask.py): the job's
# verdicts, the engine reading a file of that shape against the model
test-spark-ask:
	$(PYTHON) -B gpu/spark/ask_test.py
# How fast, and where the time goes (gpu/spark/pace.py): the job against the model
test-spark-pace:
	$(PYTHON) -B gpu/spark/pace_test.py
# Beside llama.cpp and vLLM (gpu/spark/versus.py), with stand-ins for all three
test-spark-versus:
	$(PYTHON) -B gpu/spark/versus_test.py
# A prompt's matrix products one by one (gpu/spark/gemm.py): small ones, today's
# kernels and the int8 ones on the SASS emulator, against sums in binary64
test-spark-gemm:
	$(PYTHON) -B gpu/spark/gemm_test.py
test-arm64-engine-emu: build/asm-llm build/asm-llm-qwen35
	$(PYTHON) -B gpu/arm64/tests/engine_test.py turned
	$(PYTHON) -B gpu/arm64/tests/engine_test.py whole --cpu build/asm-llm
	$(PYTHON) -B gpu/arm64/tests/engine_test.py fast --cpu build/asm-llm
	$(PYTHON) -B gpu/arm64/tests/engine_test.py fast --cpu build/asm-llm --how 563
	$(PYTHON) -B gpu/arm64/tests/engine_test.py fast --cpu build/asm-llm --only gpt-oss --how 563
	$(PYTHON) -B gpu/arm64/tests/engine_test.py fast --cpu build/asm-llm --only gpt-oss-q8 --how 563
	for m in Gemma-4 Qwen3.6 Qwen3.6-Q4_K_M; do $(PYTHON) -B gpu/arm64/tests/engine_test.py fast --cpu build/asm-llm --only $$m --how 8243 || exit 1; done
	$(PYTHON) -B gpu/arm64/tests/engine_test.py keep
	$(PYTHON) -B gpu/arm64/tests/engine_test.py left
	$(PYTHON) -B gpu/arm64/tests/engine_test.py lost
# A request whose graph the GPU has no kernel for, or never finishes, ends in an
# error, in the GPU container and the no-OS GPU image, without a GPU: the null
# family with a fault in it, and under QEMU (test-gpu-receipt's tools, no root).
# The synthetic models alone (plain numpy) for suites that need no recordings of the x86 engine's
.PHONY: golden-q35-models golden-e2e-models
golden-q35-models:
	$(PYTHON) $(A64_DIR)/tests/gen_synth_model.py --arch qwen35 --out $(BUILD)/golden-q35/models
golden-e2e-models:
	$(PYTHON) $(A64_DIR)/tests/gen_synth_model.py --out $(BUILD)/golden-e2e/models
# A GPU engine that ended in the middle of something leaves nothing to the next one: the worker and the no-OS image
.PHONY: test-gpu-ended
test-gpu-ended:
	sh scripts/gpu/test_ended.sh --image
.PHONY: test-gpu-fail
test-gpu-fail:
	sh scripts/gpu/test_fail.sh --image
# response_format, logprobs and logit_bias in the GPU container against the CPU
# engine, the same logits for both, without a GPU, root or a hugepage
.PHONY: test-gpu-choice
test-gpu-choice:
	sh scripts/gpu/test_choice.sh
# Replay receipts of the GPU container and the no-OS GPU image without a GPU
# (docs/RECEIPTS.md): the null family against the CPU engine, and under QEMU.
# Needs root and a 1 GiB hugepage. RECEIPT_PART="plain filters ...": these parts only.
RECEIPT_PART ?=
test-gpu-receipt:
	sh scripts/gpu/test_receipt.sh $(RECEIPT_PART)
# An image for one model (docs/GPU-OPS.md): the op runtime cut to each family's small file starts the whole one's launches,
# and the image's answers and receipts are the container's (QEMU, no root)
.PHONY: test-gpu-cut test-gpu-cut-image test-gpu-cut-container
test-gpu-cut:
	python3 scripts/nasm_split_test.py
	OPS_PARTS=1 sh scripts/gpu/ops.sh > /dev/null
	python3 scripts/gpu/test_cut.py
test-gpu-cut-image:
	sh scripts/gpu/test_cut_image.sh
# the same of the NVIDIA container's engine, as on an A10G, a V100 and a Blackwell card (the tracing driver)
test-gpu-cut-container:
	sh scripts/gpu/test_cut_container.sh
# The sm70 (Volta) pack without a GPU: its build, then its own kernels for
# the timing a V100 needs and the SASS emulator does not model (a wait on a
# scoreboard set the cycle before; a SHFL or memory op reading a fixed-latency
# result within 6 cycles), and its Q4_K prompt GEMM against upstream's on the
# SASS emulator, byte for byte. Needs nasm, ld (LD=ld.lld elsewhere),
# python3 with numpy (PYTHON for check_sm70.sh)
.PHONY: test-gpu-sm70
test-gpu-sm70: $(TARGET) $(GGUF_DIR)/gguf.json
	sh scripts/gpu/ops_sm70.sh
	sh scripts/gpu/check_sm70.sh
	mkdir -p $(BUILD)/gpu/prompts-sm70
	TRACE_DATA=1 sh scripts/gpu/trace/link.sh ops70 $(BUILD)/gpu/prompts-sm70/tieops-trace
	XEMU_ARCH=sm70 EMU_LOGITS=256 sh scripts/gpu/exact_prompts.sh --emu $(BUILD)/gpu/prompts-sm70/tieops-trace $(TARGET) $(GGUF_DIR)/synth-g4-mix.gguf 1 3 5:4 9 140
# The GPU container's engine on a V100, without one: its choice of the kernel
# pack, its refusals, its launches (VOLTA_OPTS="--logits --quick": and the
# logits, on the SASS emulator)
.PHONY: test-gpu-volta
test-gpu-volta:
	sh scripts/gpu/test_volta.sh $(VOLTA_OPTS)
# The GPU container's engine on a Blackwell card, without one: the driver code
# of the other cards unchanged, its choice of the kernel pack, its refusals
# (exact mode among them), its launches
.PHONY: test-gpu-blackwell
test-gpu-blackwell:
	sh scripts/gpu/test_blackwell.sh
# Hopper (H100, H200), without a card: the sm90 build against Blackwell's, its launch descriptors, the container's
# engine as on such a GPU, and the logits from the build's own bytes on the SASS emulator
.PHONY: test-gpu-hopper test-exact-gpu-hopper
test-gpu-hopper:
	sh scripts/gpu/test_hopper.sh
test-exact-gpu-hopper: $(TARGET) $(Q35_TARGET) $(GGUF_DIR)/gguf.json
	sh scripts/gpu/test_hopper.sh --logits
# The no-OS Blackwell image's start under QEMU, on upstream's simulated GPU
.PHONY: test-gpu-gb20x test-gpu-gb20x-faults
test-gpu-gb20x:
	sh scripts/gpu/test_gb20x.sh
# ... with a card that still has what an earlier start left (FAULTS: others of the simulated GPU's)
test-gpu-gb20x-faults:
	FAULTS="$(or $(FAULTS),2 13)" sh scripts/gpu/test_gb20x.sh
# The same driver on a card in confidential mode (docs/GPU-CC.md; being built); also needs what
# gpu/cc/session/build.sh needs
.PHONY: test-gpu-gb20x-cc
test-gpu-gb20x-cc:
	sh scripts/gpu/test_gb20x_cc.sh
# The GPU container's engine for the Radeon PRO V710 (scripts/gpu/vfio.sh
# amd-v710) without the card: what it refuses and takes. V710_OPTS=--emulate:
# also the whole program on the wave32 emulator against the CPU engine;
# --images: also the container (needs Docker, and git.kernel.org for AMD's
# firmware) (x86-64 Linux; needs nasm, GNU ld, go, python3 with numpy)
V710_OPTS ?=
.PHONY: test-gpu-v710
test-gpu-v710:
	sh scripts/gpu/test_v710.sh $(V710_OPTS)
# The sm86 exact kernels (gpu/bm/kernels/sm86/exact_*.inc) under upstream's
# SM86 emulator audit, without a GPU: a static pass over the whole image
# (every fixed-latency result and predicate against its first reader on every
# path, a MOV from c[0x0] 6 cycles; stalls over 11 yield; operand alignment;
# no wait on a scoreboard set the cycle before), then the emulator tests'
# cases (test_xmath, test_xrows, test_xattn, test_xmoe, test_x35) with every hazard
# collected, each still checked byte for byte. Fails on any hazard or failed case (needs nasm,
# python3 with numpy, cc). EXACT_GPU_AUDIT_OPTS=--static-only: the static
# pass alone; --part=NAME: a share of the cases (PARTS there). Then every exact row's register count against
# its kernel, and test_x35's and test_xmoe's binary64 kernels on TIE's emulator, whose
# instructions upstream's does not have.
EXACT_GPU_AUDIT_OPTS ?=
.PHONY: test-exact-gpu-audit test-exact-gpu-audit-cases test-exact-gpu-audit-f64
test-exact-gpu-audit: test-exact-gpu-audit-cases test-exact-gpu-audit-f64
test-exact-gpu-audit-cases:
	$(PYTHON) tests/exact/gpu/audit_exact.py $(EXACT_GPU_AUDIT_OPTS)
test-exact-gpu-audit-f64:
	$(PYTHON) tests/exact/gpu/test_xregs.py
	XEMU_COLLECT=1 $(PYTHON) tests/exact/gpu/test_x35.py gate
	XEMU_COLLECT=1 $(PYTHON) tests/exact/gpu/test_xmoe.py route gate
	XEMU_COLLECT=1 $(PYTHON) tests/exact/gpu/test_x4.py f64
# Every row of the NVIDIA packs as they are built (sm86, sm120, sm70, and the ARM64 engine's), and every launch that a row's
# writer adds: does a card of that kind start it, and has it the registers that its kernel names?  No emulator shows either
# (x86-64 Linux; needs nasm, GNU ld, make, python3 with numpy)
.PHONY: test-gpu-packregs
test-gpu-packregs:
	sh scripts/gpu/ops.sh > /dev/null
	sh scripts/gpu/ops_sm120.sh > /dev/null
	sh scripts/gpu/ops_sm70.sh > /dev/null
	sh scripts/gpu/test_launch_refused.sh
	$(PYTHON) tests/exact/gpu/test_packregs.py
	$(PYTHON) tests/exact/gpu/test_load_barriers.py
# The mixtures' kernels (gpt-oss, Qwen3.5 and 3.6, Qwen4) as a Blackwell build schedules them (gpu/bm/kernels/sm86/moe120_rows.inc): the first
# hazard under Blackwell's distances ends it (needs nasm, python3 with numpy, cc)
.PHONY: test-exact-gpu-moe120
test-exact-gpu-moe120:
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_xgptoss.py gemms gemv act sum rdots norm bias
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_moe_fast.py
	$(PYTHON) tests/exact/gpu/test_gemv120.py
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_xk64.py embed gemv
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_xattn.py rope_v_h64 attnw_h64 attnbw_h64 attncw_h64
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_xmoe.py
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_x4.py
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_x4i.py
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_x35.py dot delta attnr conv gnorm
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_xelem.py
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_xrows.py gemm gemms
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_xheads.py
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_xmamba.py
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_xnmoe.py
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_xgemma.py
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_gemma_fast.py
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_xmuse.py
# Fast mode's gated attention (upstream's Qwen3.5 kernels as the build makes
# them) on the same emulator, for groups of 1 to 8 query heads a KV head,
# against binary64 (needs nasm, GNU ld, make, python3 with numpy)
.PHONY: test-gpu-gated
test-gpu-gated:
	sh scripts/gpu/ops.sh > /dev/null
	XEMU_COLLECT=1 $(PYTHON) tests/exact/gpu/test_gated.py
# The 128 x 128 prompt GEMMs of the sm86 pack's Ada rows (gpu/bm/kernels/
# sm86/kq128.inc) on the same emulator: the static pass over their image,
# then each against upstream's 64 x 128 kernels on the same rows, every
# hazard collected (needs nasm, python3 with numpy)
.PHONY: test-gpu-kq128
test-gpu-kq128:
	XEMU_COLLECT=1 $(PYTHON) tests/exact/gpu/test_kq128.py
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_kq128.py
# Fast mode's own kernels for Qwen3.5 files (gpu/bm/kernels/sm86/fast35.inc) against upstream's that they
# replace, bit for bit, and the static pass
.PHONY: test-gpu-fast35
test-gpu-fast35:
	sh scripts/gpu/ops.sh > /dev/null
	$(PYTHON) tests/exact/gpu/test_fast35.py
	XEMU_SCHED=sm120 $(PYTHON) tests/exact/gpu/test_fast35.py many
# The Ada rows' prompt attention (gpu/bm/kernels/sm86/attn_kv.inc) on the same
# emulator: the static pass, then bit for bit against upstream's kernel, with
# whole and odd groups of heads (needs nasm, python3 with numpy)
.PHONY: test-gpu-attnkv
test-gpu-attnkv:
	$(PYTHON) tests/exact/gpu/test_attnkv.py
# The sm86 images the pack links (upstream's dense, qwen35-moe and multi-arch
# kernels, the pack's own), without a GPU: no FMAX / FMIN reads a register
# less than 5 cycles after the immediate MOV that wrote it, on any path. At 4
# a GA102 read the old value (the PLE gate's 1e-6 clamp: Qwen4's logits
# differed between fresh runs). And nothing reads a FMAX / FMIN result less
# than 6 cycles after it: scripts/gpu/fmnmx_stalls.py adds the cycle to
# upstream's kernels at the build. Needs nasm, make, awk, python3
.PHONY: test-gpu-fmnmx-imm
test-gpu-fmnmx-imm:
	$(PYTHON) tests/exact/gpu/test_fmnmx_imm.py
# Every kernel of the NVIDIA packs as they are built (sm86, sm120, sm70): no register that a load or a store may still have to read
# is written without a wait for it.  An L4 stopped over one (Xid 31), several requests side by side: scripts/gpu/load_barriers.py
# (x86-64 Linux; needs nasm, GNU ld, make, python3 with numpy). test-gpu-packregs, which has the same builds, runs it too
.PHONY: test-gpu-load-barriers
test-gpu-load-barriers:
	sh scripts/gpu/ops.sh > /dev/null
	sh scripts/gpu/ops_sm120.sh > /dev/null
	sh scripts/gpu/ops_sm70.sh > /dev/null
	$(PYTHON) tests/exact/gpu/test_load_barriers.py
# Every kernel of the NVIDIA packs as they are built (sm86, sm120, sm90, sm70): no register and no predicate is read before it is there.  A
# loop that read its predicate too soon ran once too often on an L40S: scripts/gpu/early_reads.py.  EARLY="sm86 sm70": these alone
# (x86-64 Linux; needs nasm, GNU ld, make, python3 with numpy)
.PHONY: test-gpu-early-reads
test-gpu-early-reads:
	sh scripts/gpu/test_early_reads.sh $(EARLY)
# The sm86 pack's own products with IQ4_XS and IQ4_NL matrices (gpu/bm/
# kernels/sm86/iq4.inc: dense UD files) on the same emulator: the static pass,
# then against the CPU engines' reference decoder (needs nasm, python3 with numpy)
# and the types rewritten as Q6_K at the upload (runtime/ops/recode.inc; ld)
.PHONY: test-gpu-iq4
test-gpu-iq4:
	$(PYTHON) tests/exact/gpu/test_recode.py
	$(PYTHON) tests/exact/gpu/test_iq4.py
# Files whose widths, offsets and tensors stand to each other as no released model's do: each launch of theirs reads
# and writes inside its buffers, or the file is refused
.PHONY: test-gpu-widths
test-gpu-widths:
	sh scripts/gpu/ops.sh > /dev/null
	TRACE_DATA=1 TRACE_GUARD=1 CARD=l4 sh scripts/gpu/trace/link.sh ops build/gpu/tieops-guard
	$(PYTHON) tests/exact/gpu/test_widths.py build/gpu/tieops-guard
# The IQ4_XS expert gates and ups of the sm86 pack (Qwen4's UD-IQ4_XS files):
# upstream's few-row and grouped kernels on the SASS emulator, launched as the
# pack launches them, against NumPy (needs nasm, make, python3 with numpy)
.PHONY: test-gpu-iq4xs
test-gpu-iq4xs:
	$(PYTHON) tests/exact/gpu/test_iq4xs.py
	$(PYTHON) tests/exact/gpu/test_moe_ahead.py
	$(PYTHON) tests/exact/gpu/test_route_ids.py
# One token's products on an L4 with the experts' rows loaded whole: upstream's kernels with those loads against
# themselves without, then a few tokens written as on that card
.PHONY: test-gpu-row-ahead
test-gpu-row-ahead:
	$(PYTHON) tests/exact/gpu/test_row_ahead.py
	sh scripts/gpu/test_row_ahead.sh
# The op layer's AMD RDNA3 backend (gpu/bm/kernels/gfx11, docs/GPU-OPS.md
# "The gfx11 backend") without a GPU. test-gfx11-isa: every instruction form
# and kernel against llvm-mc for gfx1100 and gfx1101, byte for byte (llvm-mc
# is the checker only, never in the build; LLVM_MC= its path).
# test-gfx11-kernels (and gfx10's, gfx12's): no way through a kernel is without a case (scripts/gpu/xemu/ways.py), and
# each kernel on the wave32 emulator against the exact
# reference (tests/exact/ref), byte for byte, in both wave orders and with
# perturbed v_rcp / v_sqrt (needs nasm, python3 with numpy, cc).
# test-gfx11-programs: tieops and the blob built with the gfx11 pack, the
# kernel cases through the runner and the PM4 encoder on fakeamd.o (whose
# GPU runs nothing: the runner's own verdicts fail), replayed on the
# emulator against the expected bytes (needs GNU ld for x86-64 as well).
# test-gfx-hazards: the gfx11 and gfx10 kernels through LLVM's hazard
# recognizer, which must add no wait (LLVM 20 or newer; LLVM_BIN= its folder).
.PHONY: test-gfx-hazards
test-gfx-hazards:
	$(PYTHON) gpu/bm/kernels/gfx11/tests/hazards.py gfx11 gfx10
.PHONY: test-gfx11-isa test-gfx11-kernels test-gfx11-programs
test-gfx11-isa:
	$(PYTHON) gpu/bm/kernels/gfx11/tests/isa_check.py
test-gfx11-kernels:
	rm -rf $(BUILD)/ways-gfx11 && mkdir -p $(BUILD)/ways-gfx11
	KERNEL_COVER=$(abspath $(BUILD)/ways-gfx11) $(PYTHON) gpu/bm/kernels/gfx11/tests/test_kernels.py
	KERNEL_COVER=$(abspath $(BUILD)/ways-gfx11) $(PYTHON) gpu/bm/kernels/gfx11/tests/test_q35.py
	KERNEL_COVER=$(abspath $(BUILD)/ways-gfx11) $(PYTHON) gpu/bm/kernels/gfx11/tests/test_moe.py
	$(PYTHON) scripts/gpu/xemu/ways.py $(BUILD)/ways-gfx11 gfx11
test-gfx11-programs:
	sh scripts/gpu/ops_gfx11.sh
	sh scripts/gpu/g11run.sh
	rm -rf $(BUILD)/gfx11-cases && $(PYTHON) gpu/bm/kernels/gfx11/tests/test_kernels.py --quick --write $(BUILD)/gfx11-cases
	cd $(BUILD)/gfx11-cases && { $(CURDIR)/build/gpu/g11run/g11run-fake . > g11run.log || true; } && \
		$(PYTHON) $(CURDIR)/gpu/bm/kernels/gfx11/tests/hw/replay.py g11trace.bin .
# The op layer's AMD RDNA2 kernel pack (gpu/bm/kernels/gfx10: gfx1030, the
# Radeon PRO V620) without a GPU. test-gfx10-isa: every instruction form and
# kernel of the gfx10 image against llvm-mc -mcpu=gfx1030, byte for byte.
# test-gfx10-kernels: the gfx11 cases of every kernel the gfx10 image has, and
# the gfx10 pack's own, on the gfx10 image (gfx11's emulator) against the
# exact reference, byte for byte, both wave orders, perturbed v_rcp / v_sqrt.
.PHONY: test-gfx10-isa test-gfx10-kernels
test-gfx10-isa:
	$(PYTHON) gpu/bm/kernels/gfx10/tests/isa_check.py
test-gfx10-kernels:
	rm -rf $(BUILD)/ways-gfx10 && mkdir -p $(BUILD)/ways-gfx10
	KERNEL_COVER=$(abspath $(BUILD)/ways-gfx10) $(PYTHON) gpu/bm/kernels/gfx10/tests/test_kernels.py
	$(PYTHON) scripts/gpu/xemu/ways.py $(BUILD)/ways-gfx10 gfx10
# test-gfx10-prompts: test-gfx11-prompts on the gfx10 pack: tieops with the
# gfx10 rows on emuamd.o, its submits on the emulator with the gfx10 image
# (gfx10's tests/hw/cosim.py), exact mode's prompt logits against the CPU
# engine's (x86-64 Linux; needs nasm, an ELF linker, python3 with numpy)
.PHONY: test-gfx10-prompts
test-gfx10-prompts: $(TARGET) $(GGUF_DIR)/gguf.json
	sh scripts/gpu/g11run.sh > /dev/null
	sh scripts/gpu/ops_gfx10.sh $(CURDIR)/build/gpu/g11run/emuamd.o > /dev/null
	sh scripts/gpu/exact_prompts.sh --cosim-gfx10 build/gpu/ops_gfx10/tieops $(TARGET) $(GGUF_DIR)/synth-g4-mix.gguf 1 3 5:4 9
# The RDNA4 kernel pack (gpu/bm/kernels/gfx12: gfx1201, the Radeon AI PRO
# R9700; no GPU of it has run it): the same three checks, against llvm-mc
# -mcpu=gfx1201 and on the gfx12 image.
.PHONY: test-gfx12-isa test-gfx12-kernels test-gfx12-prompts
test-gfx12-isa:
	$(PYTHON) gpu/bm/kernels/gfx12/tests/isa_check.py
test-gfx12-kernels:
	rm -rf $(BUILD)/ways-gfx12 && mkdir -p $(BUILD)/ways-gfx12
	KERNEL_COVER=$(abspath $(BUILD)/ways-gfx12) $(PYTHON) gpu/bm/kernels/gfx12/tests/test_kernels.py
	$(PYTHON) scripts/gpu/xemu/ways.py $(BUILD)/ways-gfx12 gfx12
test-gfx12-prompts: $(TARGET) $(GGUF_DIR)/gguf.json
	sh scripts/gpu/g11run.sh > /dev/null
	sh scripts/gpu/ops_gfx12.sh $(CURDIR)/build/gpu/g11run/emuamd.o > /dev/null
	sh scripts/gpu/exact_prompts.sh --cosim-gfx12 build/gpu/ops_gfx12/tieops $(TARGET) $(GGUF_DIR)/synth-g4-mix.gguf 1 3 5:4 9
# Exact mode's prompt logits on the gfx11 rows against the CPU engine's,
# without a GPU: tieops linked with emuamd.o, its submits run on the wave32
# emulator (tests/hw/cosim.py), on synth-g4-mix.gguf, the LM head's first
# 2,048 logits compared, for the prompts the runtime treats apart (as
# test-exact-gpu-prompts): a one-token call (the B = 1 chunk graph,
# pack_tail_batch, which reads a layer's Q6_K matrices as the CPU engines'
# prompt rows; a decode step would not), three tokens (the GEMVs on the
# prompt rows), a one-token tail after a chunk of four, and a chunk of nine
# (the GEMMs) (x86-64 Linux; needs nasm, GNU ld, python3 with numpy)
.PHONY: test-gfx11-prompts
test-gfx11-prompts: $(TARGET) $(GGUF_DIR)/gguf.json
	sh scripts/gpu/g11run.sh > /dev/null
	sh scripts/gpu/ops_gfx11.sh $(CURDIR)/build/gpu/g11run/emuamd.o > /dev/null
	sh scripts/gpu/exact_prompts.sh --cosim build/gpu/ops_gfx11/tieops $(TARGET) $(GGUF_DIR)/synth-g4-mix.gguf 1 3 5:4 9
# Exact mode's prompt logits on the op runtime's sm86 rows against the CPU
# engine's, without a GPU: tieops linked against the tracing NVRM, each
# prompt's launches replayed on the SASS emulator, on synth-g4-mix.gguf (a
# Q4_K_M file's types) for a one-token prompt, three tokens, a one-token
# tail after a chunk and a chunk of nine (x86-64 Linux; needs nasm, GNU ld,
# python3 with numpy)
.PHONY: test-exact-gpu-prompts
test-exact-gpu-prompts: $(TARGET) $(GGUF_DIR)/gguf.json
	sh scripts/gpu/test_exact_prompts.sh
# What replay.py keeps of an emulator run (scripts/gpu/xemu/memo.py) is taken only for the same launches of the same
# kernels on the same data: a small model's trace, changed byte by byte (x86-64 Linux; needs nasm, GNU ld, numpy)
.PHONY: test-gpu-memo
test-gpu-memo:
	sh scripts/gpu/test_memo.sh
	$(PYTHON) scripts/gpu/xemu/test_ways.py
# Several requests in one pass of the model (tieops slots, gpu/bm/runtime/ops/slots.inc), the same way: in exact mode
# each one's logits are the bytes it has alone
.PHONY: test-gpu-slots
test-gpu-slots:
	sh scripts/gpu/test_slots.sh
# ... its parts, for the workflow: what a request may touch, requests that come and end, the other families
.PHONY: test-gpu-slots-touch test-gpu-slots-passes test-gpu-slots-kernels test-gpu-slots-guesses test-gpu-slots-families
test-gpu-slots-touch:
	SLOTS_PART=touch sh scripts/gpu/test_slots.sh
test-gpu-slots-passes:
	SLOTS_PART=passes sh scripts/gpu/test_slots.sh
test-gpu-slots-kernels:
	SLOTS_PART=kernels sh scripts/gpu/test_slots.sh
test-gpu-slots-guesses:
	SLOTS_PART=guesses ONLY="$(ONLY)" sh scripts/gpu/test_slots.sh
test-gpu-slots-families:
	SLOTS_PART=families sh scripts/gpu/test_slots.sh
# ... and the context that fits for so many
.PHONY: test-gpu-slots-memory
test-gpu-slots-memory:
	sh scripts/gpu/test_slots_memory.sh
# ... at random, for every family that has such passes: SLOTS_SECONDS=600, JOBS=N at a time (a GB or two each)
.PHONY: fuzz-gpu-slots
fuzz-gpu-slots:
	sh scripts/gpu/fuzz_slots.sh $(or $(SLOTS_SECONDS),600)
# ... and in the GPU container's worker (tie-gpu --slots N), without a GPU: each request's frames
.PHONY: test-gpu-slots-worker
test-gpu-slots-worker:
	sh scripts/gpu/test_slots_worker.sh
# ... and what it submits: no launch is started twice (builds the container's program; test-gpu-ink-server runs it too)
.PHONY: test-gpu-slots-again
test-gpu-slots-again:
	sh scripts/gpu/test_slots_again.sh
# The next token out of the logits on the host: the GPU engine's code (gpu/bm/pickfast.inc) against the CPU engine's
.PHONY: test-gpu-pick
test-gpu-pick:
	sh scripts/gpu/test_pick.sh
# Several requests from the HTTP API on: clients at random, their answers against a server with one slot
.PHONY: test-gpu-slots-server
test-gpu-slots-server:
	sh scripts/gpu/test_slots_server.sh
# The same for Qwen3.5, on synth-q35-g4.gguf (the types of Unsloth's
# Qwen3.5-4B Q4_K_M), and the logits of a decode step (about ten minutes:
# most of it the weight rows made at load)
.PHONY: test-exact-gpu-prompts-q35
test-exact-gpu-prompts-q35: $(Q35_TARGET)
	sh scripts/gpu/test_exact_prompts.sh q35
# The same for Qwen3.8-27B's shape, on synth-q35-27b.gguf (6 query heads a KV
# head, F32 and Q4_K ssm_alpha and ssm_beta, an MTP block)
.PHONY: test-exact-gpu-prompts-q35-27b
test-exact-gpu-prompts-q35-27b: $(Q35_TARGET)
	sh scripts/gpu/test_exact_prompts.sh q35-27b
# (a Qwen3.5 file's own LM head: Q5_K as the CPU's, Q4_K refused in exact mode)
.PHONY: test-exact-gpu-prompts-heads
test-exact-gpu-prompts-heads: $(Q35_TARGET)
	sh scripts/gpu/test_exact_prompts.sh heads
# The same for YaRN scaling, and for layers whose q, k and v are of mixed types
.PHONY: test-exact-gpu-prompts-groups
test-exact-gpu-prompts-groups: $(TARGET)
	sh scripts/gpu/test_exact_prompts.sh groups
# The same for Phi-4-mini's types (synth-phi3-g4.gguf), with a decode step
.PHONY: test-exact-gpu-prompts-phi3
test-exact-gpu-prompts-phi3: $(TARGET)
	sh scripts/gpu/test_exact_prompts.sh phi3
# The same for attention heads of 64 values (Llama-3.2-1B, Granite-3.1-2B,
# Qwen2.5-0.5B: synth-ll-h64, synth-gr-h64, synth-q2-h64), with generated
# tokens; and fast mode's kernels at that width against a binary64 reference
.PHONY: test-exact-gpu-prompts-h64
test-exact-gpu-prompts-h64: $(TARGET)
	$(PYTHON) tests/exact/gpu/test_xheads.py
	sh scripts/gpu/test_exact_prompts.sh h64
# The same for Qwen3-30B-A3B's types (synth-q3moe-g4.gguf: experts), with a
# decode step and a chunk that runs by expert
.PHONY: test-exact-gpu-prompts-q3moe
test-exact-gpu-prompts-q3moe: $(Q35_TARGET)
	sh scripts/gpu/test_exact_prompts.sh q3moe
# The same for Qwen3.5-35B-A3B's types (synth-q35moe-g4.gguf: the DeltaNet and
# gated attention with experts, a shared expert and Q8_0 projections)
.PHONY: test-exact-gpu-prompts-q35moe
test-exact-gpu-prompts-q35moe: $(Q35_TARGET)
	sh scripts/gpu/test_exact_prompts.sh q35moe
# (Qwen4-35B-A3B's kind of file: hyper-connections, the n-gram layer, IQ4_XS
# experts; needs cc too)
.PHONY: test-exact-gpu-prompts-q4
test-exact-gpu-prompts-q4: $(Q35_TARGET)
	sh scripts/gpu/test_exact_prompts.sh q4
# (past the positions where its indexer keeps every cell: the kernels each, then whole prompts and generated tokens)
.PHONY: test-exact-gpu-prompts-q4idx test-exact-gpu-prompts-q4idx-l4 test-exact-gpu-prompts-q4idx-cards
.PHONY: test-exact-gpu-prompts-q4idx-l4 test-exact-gpu-prompts-q4idx-hv test-exact-gpu-prompts-q4idx-l40s test-exact-gpu-prompts-q4idx-sm120 test-exact-gpu-prompts-q4idx-hv-sm120
test-exact-gpu-prompts-q4idx: test-exact-gpu-prompts-q4idx-l4 test-exact-gpu-prompts-q4idx-hv test-exact-gpu-prompts-q4idx-l40s test-exact-gpu-prompts-q4idx-sm120 test-exact-gpu-prompts-q4idx-hv-sm120
test-exact-gpu-prompts-q4idx-l4: $(Q35_TARGET)
	$(PYTHON) tests/exact/gpu/test_x4i.py
	sh scripts/gpu/test_exact_prompts.sh q4idx
test-exact-gpu-prompts-q4idx-hv: $(Q35_TARGET)
	sh scripts/gpu/test_exact_prompts.sh q4hv
test-exact-gpu-prompts-q4idx-l40s: $(Q35_TARGET)
	sh scripts/gpu/test_exact_prompts.sh q4idx l40s 24:8+2
test-exact-gpu-prompts-q4idx-sm120: $(Q35_TARGET)
	PACK=sm120 CASES=24:8+2 sh scripts/gpu/test_exact_prompts.sh q4idx
test-exact-gpu-prompts-q4idx-hv-sm120: $(Q35_TARGET)
	PACK=sm120 sh scripts/gpu/test_exact_prompts.sh q4hv
# Drafting with Qwen4's or Qwen3.5's own layer (docs/QWEN4.md "Drafting"): every token's
# logits as without drafts, right and wrong ones, on the same emulator.
# CASES="5:4+4/2 ..." picks the runs (tests/exact/gpu/test_draft.py)
.PHONY: test-gpu-draft
test-gpu-draft:
	sh scripts/gpu/draft.sh kernels $(CASES)
# Its switch, TIE_DRAFT, against values and files it isn't meant for, and on cards without the kernels: the container's
# engine on the tracing driver, no GPU (gpu/vfio/draft_test.py). x86-64 Linux with nasm, ld, numpy and Go
.PHONY: test-gpu-draft-switch
test-gpu-draft-switch: build/server/server
	sh scripts/gpu/draft.sh switch
# A prompt that begins like the last one is read from where they part, in the bytes of a fresh start, and each rule left out is
# found: on the emulator, no GPU (QUICK=1: one model). x86-64 Linux with nasm, ld and numpy. test-gfx11-prefix: AMD's kernels alone
.PHONY: test-gpu-prefix test-gfx11-prefix
test-gpu-prefix:
	sh scripts/gpu/test_prefix.sh $(if $(QUICK),quick)
test-gfx11-prefix:
	PAR=4 sh scripts/gpu/test_prefix.sh amd
# Gemma 4 (12B, 31B, 26B-A4B) on the NVIDIA GPU engine, no GPU: exact mode's
# logits as above, prompts and generated tokens (GEMMA=g16, the 12B's grouping of
# heads, g8, the 31B's, or a4b, 26B-A4B's experts: one alone); its kernels each,
# and the load-time rows of Q5_0, Q5_1 and an expert's K-quants; the Go server's
# engine: ids, launches, refusals, the real models' shapes; fast mode's logits
# near the CPU's (GEMMA: g16)
.PHONY: test-exact-gpu-prompts-gemma test-gpu-gemma-kernels test-gpu-gemma-server test-gpu-gemma-fast
test-exact-gpu-prompts-gemma: $(TARGET)
	sh scripts/gpu/test_exact_prompts.sh gemma
test-gpu-gemma-kernels:
	sh scripts/gpu/test_gemma.sh kernels
test-gpu-gemma-server:
	sh scripts/gpu/test_gemma.sh server
test-gpu-gemma-fast:
	sh scripts/gpu/test_gemma.sh fast
# The same for Muse Glimmer (MUSE=g16 or mix: one of the two files alone)
.PHONY: test-exact-gpu-prompts-muse test-gpu-muse-kernels test-gpu-muse-server test-gpu-muse-fast
test-exact-gpu-prompts-muse: $(TARGET)
	sh scripts/gpu/test_exact_prompts.sh muse
test-gpu-muse-kernels:
	sh scripts/gpu/test_muse.sh kernels
test-gpu-muse-server:
	sh scripts/gpu/test_muse.sh server
test-gpu-muse-fast:
	sh scripts/gpu/test_muse.sh fast
# The same for gpt-oss's shapes (synth-gptoss.gguf, synth-gptoss-e.gguf: MXFP4
# experts, attention with biases, sinks and a window on every second layer),
# and its kernels one by one
.PHONY: test-exact-gpu-prompts-gptoss
test-exact-gpu-prompts-gptoss: $(TARGET)
	$(PYTHON) tests/exact/gpu/test_xgptoss.py
	sh scripts/gpu/test_exact_prompts.sh gptoss
# Its fast mode's logits, close to the CPU engine's exact ones
.PHONY: test-gpu-prompts-gptoss
test-gpu-prompts-gptoss: $(TARGET)
	sh scripts/gpu/test_fast_prompts.sh

# The state block and a prompt's ids in the card's memory: the same logits as with them in the computer's, no kernel
# reads the computer's memory (FILES="synth-ll-g4 ..": those alone); and the block from request to request
.PHONY: test-gpu-state test-gpu-state-requests
test-gpu-state:
	sh scripts/gpu/test_state.sh $(FILES)
test-gpu-state-requests:
	sh scripts/gpu/test_state.sh requests

# A chunk of 512 tokens takes tiles and no GEMV a token, for each family with experts as each card: the
# launches are written down and counted, none runs (CARDS="l4": that one alone)
.PHONY: test-gpu-expert-tiles
test-gpu-expert-tiles:
	sh scripts/gpu/test_expert_tiles.sh $(CARDS)

# Fast mode of the dense families: Qwen3, Llama, Mistral, Qwen2, Phi and Granite (FAMILIES="qwen3 phi3": those alone;
# CARD=l4 or l40s: as that card)
# The same on a V100, and no way through one of the kernels that it launches in fast mode is without a case
.PHONY: test-gpu-prompts-dense-v100
test-gpu-prompts-dense-v100: $(TARGET) $(GGUF_DIR)/gguf.json
	sh scripts/gpu/test_fast_v100.sh
.PHONY: test-gpu-prompts-dense
test-gpu-prompts-dense: $(TARGET)
	sh scripts/gpu/test_fast_dense.sh $(FAMILIES)
# ... and one token after a long prompt, whose positions several workgroups share: the dense families', Qwen3.5's
.PHONY: test-gpu-prompts-long test-gpu-prompts-long35
test-gpu-prompts-long: $(TARGET)
	sh scripts/gpu/test_fast_prompts.sh long
test-gpu-prompts-long35: $(Q35_TARGET)
	sh scripts/gpu/test_fast_prompts.sh long35

# The same for the hybrids with Mamba-2 mixers: Nemotron 3 Nano 4B's and
# Granite 4.0-H's shapes (mamba), and Nemotron 3.5 Lightning's and Nemotron 3
# Nano 30B-A3B's with experts (nmoe)
#   make test-exact-gpu-prompts-mamba
#   make test-exact-gpu-prompts-nmoe
# Inkling 2 Mini's shape (ink): the same three, and the real model's shape
#   make test-exact-gpu-prompts-ink test-gpu-prompts-ink test-gpu-ink-server
.PHONY: test-exact-gpu-prompts-ink test-gpu-prompts-ink test-gpu-ink-server
test-exact-gpu-prompts-ink: $(TARGET)
	$(PYTHON) tests/exact/gpu/test_xink.py
	sh scripts/gpu/test_exact_prompts.sh ink
test-gpu-prompts-ink: $(TARGET)
	sh scripts/gpu/test_fast_prompts.sh ink
test-gpu-ink-server:
	sh scripts/gpu/test_ink_server.sh
.PHONY: test-exact-gpu-prompts-mamba test-exact-gpu-prompts-nmoe
test-exact-gpu-prompts-mamba: $(TARGET)
	$(PYTHON) tests/exact/gpu/test_xmamba.py
	sh scripts/gpu/test_exact_prompts.sh mamba
test-exact-gpu-prompts-nmoe: $(TARGET)
	$(PYTHON) tests/exact/gpu/test_xnmoe.py
	sh scripts/gpu/test_exact_prompts.sh nmoe
# Their fast mode's logits, close to the CPU engine's exact ones
.PHONY: test-gpu-prompts-mamba test-gpu-prompts-nmoe
test-gpu-prompts-mamba test-gpu-prompts-nmoe: $(TARGET)
	sh scripts/gpu/test_fast_prompts.sh $(@:test-gpu-prompts-%=%)
# The same for a Blackwell build's launches, and Qwen3.5-4B's kind and 26B-A4B's prompts
.PHONY: test-gpu-prompts-blackwell
test-gpu-prompts-blackwell: $(TARGET) $(Q35_TARGET)
	PACK=sm120 sh scripts/gpu/test_fast_prompts.sh q35
	PACK=sm120 sh scripts/gpu/test_fast_prompts.sh mamba
	PACK=sm120 sh scripts/gpu/test_fast_prompts.sh nmoe
	PACK=sm120 MODELS=synth-gm-a4m sh scripts/gpu/test_fast_prompts.sh gemma
# Fast mode of Qwen3.5-35B-A3B's shapes: a prompt of 600 equal tokens in one chunk, so that a few experts get all
# of them, more than one of their lists holds
.PHONY: test-gpu-prompts-q35moe
test-gpu-prompts-q35moe: $(Q35_TARGET)
	sh scripts/gpu/test_fast_lists.sh
# ... and of Qwen4's, past the positions where its indexer keeps every cell
.PHONY: test-gpu-prompts-q4idx test-gpu-prompts-q4idx-l4 test-gpu-prompts-q4idx-sm120
test-gpu-prompts-q4idx: test-gpu-prompts-q4idx-l4 test-gpu-prompts-q4idx-sm120
test-gpu-prompts-q4idx-l4: $(Q35_TARGET)
	$(PYTHON) tests/exact/gpu/test_xheads.py list256
	sh scripts/gpu/test_fast_lists.sh q4idx
test-gpu-prompts-q4idx-sm120: $(Q35_TARGET)
	PACK=sm120 CASES="17+4 24:8+2" sh scripts/gpu/test_fast_lists.sh q4idx
	sh scripts/gpu/test_fast_lists.sh ends
# The same files on the container's engine: it starts with them, and their prompts have the CPU engine's ids;
# without a switch for tests, only those that a card has run start
.PHONY: test-gpu-mamba-server
test-gpu-mamba-server:
	sh scripts/gpu/test_mamba_server.sh
# Prompts whose last chunk is one token (512 k + 1 tokens, or any chunk
# size), Qwen3 and Qwen3.5, fast and exact, as on a GA10x and as on an Ada
# GPU: tieops on the tracing NVRM; no kernel reads the fused gate|up's int8
# rows but their own down GEMM, and Qwen3.5's attention past position 1,024
# has the scratch it writes (x86-64 Linux; needs nasm, GNU ld, python3 with
# numpy)
.PHONY: test-gpu-tails
test-gpu-tails: $(GGUF_DIR)/gguf.json
	sh scripts/gpu/test_tails.sh
# Fast mode and a model file with an infinity or a NaN in it: the requests that
# read it get no token, the others the whole file's (no GPU; FINITE_OPTS=--amd:
# AMD's packs, on the emulator)
.PHONY: test-gpu-finite
test-gpu-finite: $(GGUF_DIR)/gguf.json
	sh scripts/gpu/test_finite.sh $(FINITE_OPTS)
# A prompt chunk's matrix products end inside their activation's buffer, on
# files whose attention rows are wider than their DeltaNet rows (Qwen3.5-27B's
# shape): the launch streams, no GPU (needs what test-gpu-tails does)
.PHONY: test-gpu-bounds
test-gpu-bounds:
	sh scripts/gpu/test_act_bounds.sh
# NVIDIA's GSP firmware for GPU images: downloaded from NVIDIA and checked
# against pinned sums (NVIDIA_RUN= a local copy of the driver package).
NVIDIA_RUN ?=
gpu-firmware:
	sh scripts/gpu/firmware.sh fetch $(NVIDIA_RUN)
test-gpu-firmware: gpu-firmware
	sh scripts/gpu/firmware.sh test
# TIE's own driver for the Azure V710 SR-IOV VF (gfx1101) over VFIO, no amdgpu
# (docs/GPU-AMD.md): build/gpu/amdvf/tie-amdvf; its RDNA3 kernels against
# llvm-mc (a checker only); AMD's CP/MES firmware from linux-firmware, pinned;
# and the probe and the kernel tests on a V710 VM (as root).
.PHONY: amdvf amdvf-engine amdvf-engine-vf amdvf-ops amdvf-verify-isa gpu-firmware-amd test-amdvf
amdvf:
	sh scripts/gpu/amdvf.sh build
amdvf-engine:
	sh scripts/gpu/amdvf.sh engine
amdvf-engine-vf:
	sh scripts/gpu/amdvf.sh engine-vf
amdvf-ops:
	sh scripts/gpu/amdvf.sh ops
amdvf-verify-isa:
	sh scripts/gpu/amdvf.sh verify-isa
gpu-firmware-amd:
	sh scripts/gpu/firmware.sh fetch-amd
test-amdvf:
	sh scripts/gpu/amdvf.sh test

# The exact-mode contract: reference, golden suite, harness (docs/EXACT.md)
-include tests/exact/exact.mk

# The Apple GPU engine as a native macOS program (docs/METAL.md "Packaging"):
# build/metal/tie-macos and its .tar.gz (tie-metal, the server for
# darwin/arm64, tie-serve, licenses; MODEL=FILE.gguf adds the model,
# PLE=FILE.gguf Qwen4's PLE table, LINK=1 their paths instead of copies)
.PHONY: metal metal-macos
metal:
	sh scripts/metal/build.sh
# tie-metal's exact logits on small Qwen3.5 files whose attention rows are
# wider than their DeltaNet rows (Qwen3.5-27B's shape), against the CPU
# engine's md5s (macOS, python3 with numpy; no workflow has a Metal GPU)
.PHONY: test-metal-wide
test-metal-wide: metal
	$(PYTHON) gpu/metal/tests/wide_test.py
# Qwen4's n-gram rows with n-grams of 2, 3 and 4 tokens: exact logits of small files against the
# CPU engine's md5s, on a Mac; -kernels: the rows alone, from the kernels' own text compiled for the CPU, anywhere
.PHONY: test-metal-ngram test-metal-ngram-kernels
test-metal-ngram: metal
	$(PYTHON) gpu/metal/tests/ngram_test.py
test-metal-ngram-kernels:
	$(PYTHON) gpu/metal/tests/ngram_kernels.py
# gpt-oss in fast mode on small files against its float64 reference
.PHONY: test-metal-gptoss
test-metal-gptoss: metal
	$(PYTHON) gpu/metal/tests/gptoss_fast.py build/metal/tie-metal
# Steering (docs/STEERING.md) on the Mac's GPU: small files of every program that has it, against the reference's logits; the
# worker with requests that pick a file; then the server with it
.PHONY: test-metal-steer
test-metal-steer: metal $(BUILD)/tie
	sh scripts/metal/build.sh guard
	STEERING=0 sh scripts/metal/build.sh
	$(PYTHON) gpu/metal/tests/steer_test.py --tie $(BUILD)/tie --guard build/metal/guard/tie-metal --plain build/plain/metal/tie-metal
	$(PYTHON) gpu/metal/tests/gen_models.py build/metal/steer synth-qwen3
	cd server && $(GO_ENV) $(GO) build -o ../$(BUILD)/metal/server .
	$(PYTHON) tests/steer/server_test.py --no-draft --bin $(abspath build/metal/tie-metal) --server $(BUILD)/metal/server --tie $(BUILD)/tie --gguf build/metal/steer/synth-qwen3.gguf
# tie-metal with files made to break it, and ids that a model doesn't have; -null: without a GPU
.PHONY: test-metal-hostile test-metal-hostile-null
test-metal-hostile test-metal-hostile-null:
	sh scripts/metal/build.sh null
	mkdir -p build/metal/hostile
	$(PYTHON) gpu/metal/tests/gen_models.py build/metal/hostile synth-qwen3
	$(PYTHON) gpu/metal/tests/hostile_test.py --metal build/metal/null/tie-metal build/metal/hostile/synth-qwen3.gguf
	$(if $(findstring null,$@),,sh scripts/metal/build.sh && $(PYTHON) gpu/metal/tests/hostile_test.py --gpu --metal build/metal/tie-metal build/metal/hostile/synth-qwen3.gguf && \
		$(PYTHON) tests/exact/gpu/gen_fam_gguf.py --out build/metal/hostile --only synth-gm-g16.gguf && \
		$(PYTHON) scripts/gpu/test_hostile_files.py --metal build/metal/tie-metal build/metal/hostile/synth-gm-g16.gguf && \
		$(PYTHON) -B gpu/arm64/tests/table_test.py --metal build/metal/tie-metal)
# Replay receipts of tie-metal against the CPU engine's (docs/RECEIPTS.md "Tests"):
# on Linux `sh scripts/metal/test_receipt.sh cpu DIR`, then with that DIR here, and
# back there. -null: without a GPU, as CI does it
.PHONY: test-metal-receipt test-metal-receipt-null
test-metal-receipt test-metal-receipt-null:
	@test -d "$(DIR)/cpu" || { echo "$@ DIR=...: made on Linux by scripts/metal/test_receipt.sh cpu DIR"; exit 1; }
	sh scripts/metal/test_receipt.sh mac "$(DIR)" $(if $(findstring null,$@),null)
metal-macos:
	PLE="$(PLE)" LINK="$(LINK)" sh scripts/metal/package.sh $(MODEL)

# A feature's targets and variables have a file of their own, mk/FEATURE.mk, so that branches don't meet here.  They
# come last: all of the variables above are there, and nothing above may need theirs.
include $(filter-out mk/names.mk,$(sort $(wildcard mk/*.mk)))
