# After a merge: every program is made and every rule about the source looked at, and nothing else runs.  Minutes, on a tree
# that has been built before; on an x86-64 machine, on an ARM64 one, and on a Mac
.PHONY: test-builds test-merge test-container
# The containers, built whole from generated models; the server's is started and answers.  Needs docker (scripts/ci/container.sh)
test-container:
	sh scripts/ci/container.sh $(CONTAINER)
test-builds:
	$(PYTHON) scripts/ci/builds.py
# An engine writes: this machine's, with the small Qwen3 and Qwen3.5 models, prompts of 12 to 640 tokens, against the exact
# contract's bytes.  Under a minute; the other families: exact-contract.yml
.PHONY: test-first-tokens
test-first-tokens: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET),$(A64_DUAL_TARGET))
	@mkdir -p $(BUILD)/first-tokens
	$(PYTHON) tests/exact/models_test.py --lib-dir $(BUILD)/first-tokens --only 'qwen3*' $(if $(filter x86_64,$(HOST_ARCH)),--bin x86=$(TARGET) --bin35 x86=$(Q35_TARGET),--bin a64=$(A64_DUAL_TARGET))
	$(MAKE) test-command-line COMMAND_LINE_OPTS="--only 'qwen3*'" \
		test-together TOGETHER_OPTS="--rounds 2 --only $(TOGETHER_FAMILIES)"
# (and a model of each family runs several requests at once: two branches that are right by themselves met there twice)
TOGETHER_FAMILIES := qwen3-q8,qwen3-moe-mix,phi3-mix,granite4h-mix,nemotron-moe-mix,qwen35-mix,qwen35-moe-mix,qwen4-mix,qwen4-ud,gemma4-moe-mix,muse-q4,gpt-oss,inkling-mix,deepseek
# (the lists of what is in an image: two branches that each add a function to the engines are seen only here)
test-merge: ci-tree test-builds
	[ "$$(uname)" = Darwin ] || $(MAKE) test-image-lists test-first-tokens
