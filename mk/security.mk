# Does every security test of tests/security/cases.txt see what it is there for?  A planted mistake for each of them, in a copy of the
# tree (tests/security/prove.py, faults.txt): SHARD=N/M a part of them, PART=, ONLY=, JOBS=N as test-security has them
.PHONY: test-security-prove test-security-reads test-security-kinds
# Each kind of mistake that was found is searched for in the whole tree, or this fails (tests/security/kinds.txt),
# and in each engine (engines.txt): KINDS=--closed fails while a cell of it is open
test-security-kinds:
	$(PYTHON) -B tests/security/kinds.py $(KINDS)
PROVE = $(PYTHON) -B -u tests/security/prove.py
PROVE_ARGS = $(if $(SHARD),--shard $(SHARD)) $(if $(PART),--part $(PART)) $(if $(ONLY),--only "$(ONLY)") $(if $(JOBS),--jobs $(JOBS))
test-security-prove:
	$(PROVE) run $(PROVE_ARGS) $(PROVE_FLAGS)
# (every file of the tree, for the record of the workflow's job: a proof counts for the tree that it was made on)
test-security-reads:
	$(PROVE) reads

# The test programs that no other target has: the converters, the trainer, the no-OS image of upstream's kind, the checks that read
# an exported model.  Half a minute, x86-64 Linux; nasm, python3 with numpy, qemu-system-x86.  Those of unittest without a main of
# their own are run by unittest: started by themselves they test nothing and end with 0
LEFT_UNITTEST := test_checkpoint_rows test_merge_io test_verify_logits test_verify_model_header test_verify_tokenizer_blob
LEFT_PROGRAMS := test_cpu_check.py test_dense_tokenizer_config.py test_diff_taps.py test_export_embedding_width.py \
	test_export_quant_selection.py test_export_qwen35_streaming.py test_merge_safetensors.py test_os_cmdline.py test_os_mmap_anon.py \
	test_os_msr_lock.py test_os_status.py test_os_status_client.py test_os_tokens.py test_plain_checkpoint_atomic.py test_q4_workspace.py \
	test_q4k_workspace.py test_q8_reference.py test_q8_subnormal.py test_q8_workspace.py test_quantization_finite.py \
	test_tlog2txt.py test_train_dump_path.py test_train_eval.py test_train_finite.py test_train_float_args.py \
	test_train_integer_args.py test_train_resume.py test_train_vocab.py test_train_windows.py test_verify_empty_bpe.py \
	test_verify_fp32.py test_verify_qwen35_status.py test_verify_ref_lm_head.py test_verify_tiny_weights.py \
	test_verify_ungated.py
.PHONY: test-left-scripts test-left-a64 test-gpu-frames-fuzz
test-left-scripts: $(TARGET)
	$(MAKE) train os
	$(MAKE) export-check pretok-check
	cd scripts && $(PYTHON) -B -m unittest $(LEFT_UNITTEST)
	@for t in $(LEFT_PROGRAMS); do echo "== $$t"; $(PYTHON) -B scripts/$$t || exit 1; done
# How the ARM64 sources are cut for an image with one model, against the assembler alone (an ARM64 machine)
test-left-a64:
	$(PYTHON) scripts/asm_split_test.py
# The worker's protocol in this machine's CPU engine: every field with other numbers, and requests in every order of three.
# ONLY=fields, orders or back, EVERY=N, RUN="one run's arguments": scripts/test_frames_cpu.sh
.PHONY: test-frames-cpu
test-frames-cpu: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET),$(A64_DUAL_TARGET))
	ONLY="$(ONLY)" EVERY=$(or $(EVERY),1) RUN="$(RUN)" sh scripts/test_frames_cpu.sh $<
# The same requests in every order for a model with a state that can't go back to any position
.PHONY: test-frames-cpu-state
test-frames-cpu-state: $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET),$(A64_DUAL_TARGET))
	SLOTS= MODES=exact ONLY="$(ONLY)" NO_FIELDS=1 EVERY=$(or $(EVERY),1) RUN="$(RUN)" sh scripts/test_frames_cpu.sh $< synth-q35-g4.gguf
# Every kind of request behind every kind that was answered, refused at any step of its reading, or cancelled: what it gets by itself, on every small
# model.  BEHIND_OPTS="--only qwen3 --parts 1"; -gpu: the GPU containers' engine, without a GPU
.PHONY: test-behind test-behind-gpu
test-behind: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_DUAL_TARGET))
	$(PYTHON) tests/exact/behind_test.py $(if $(filter x86_64,$(HOST_ARCH)),--bin $(TARGET) --bin35 $(Q35_TARGET),--bin $(A64_DUAL_TARGET)) $(BEHIND_OPTS)
test-behind-gpu:
	BEHIND=$(or $(BEHIND),1) sh scripts/gpu/test_frames_fuzz.sh
# The worker's protocol in the GPU containers' engine, every field with other numbers, without a GPU
test-gpu-frames-fuzz:
	sh scripts/gpu/test_frames_fuzz.sh
