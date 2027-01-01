# The names that whoever calls make gives: of models, of other files, of images.  make expands $ in them, and the recipes hand them to the
# shell, so a file that somebody else has named could bring a command along.  Such a name is refused before anything looks at it: this file
# is read first.  Nothing of ours has one of these characters in its name, and a file that has can be renamed or linked.
NAMES_GIVEN := MODEL MODEL2 MODELS GGUF GGUFS ARCH_GGUF ARCH_TOK ARCH_TOK_DIR PRETOK_GGUF PRETOK_GGUF35 PRETOK_JSON PRETOK_JSON35 PHI3_VOCAB SPM_VOCAB FUZZ_VOCAB \
	TEST_LONG_GGUF TEST_LONG_TEXT CHAT_MODELS CHAT_Q35 BM_TEST_MODELS BM_MORE_MODELS BM_GGUF_MODELS BM_LOAD_MODELS BM_PARTS_MODELS BM_VERIFY_MODELS \
	BMX_MORE_MODELS BMX_GGUF_MODELS BMX_LOAD_MODELS BMX_Q35_MODELS BMX_STREAMED WORKER_MODELS FAULT_FILES READERS PLE DATA WEIGHTS HF_REPO TUNE_NAME \
	BM_CFG BMX_CFG BM_FW BMX_FW OVMF_CODE OVMF_VARS IMAGE TAG TIE_MODEL_NAME PLATFORM PLATFORMS BENCH_OUT OCI_OUT GGUF_DIR MOE_DIR CHAT_DIR
NAMES_HASH := \#
NAMES_NEVER := $$ ` " ' \ ; & | < > ( ) { } ! $(NAMES_HASH)
define NAMES_LINE


endef
NAMES_FROM_OUTSIDE = $(filter command environment,$(firstword $(origin $(1))))
NAMES_REFUSE = $(error $(1) has a character in it that make or the shell would run: a name may have none of $(NAMES_NEVER), and no line's end)
$(foreach v,$(NAMES_GIVEN),$(if $(call NAMES_FROM_OUTSIDE,$(v)),$(foreach c,$(NAMES_NEVER),$(if $(findstring $(c),$(value $(v))),$(call NAMES_REFUSE,$(v))))$(if $(findstring $(NAMES_LINE),$(value $(v))),$(call NAMES_REFUSE,$(v)))))
