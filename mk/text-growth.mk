# How the work of a request grows before its model runs: each tokenizer (a small file of a family that has it) and the frames of a
# request, at a quarter, half and all of the largest size (scripts/test_text_growth.py).
TEXT_GROWTH_DIR := $(BUILD)/text-growth
TEXT_GROWTH := $(addprefix $(TEXT_GROWTH_DIR)/,qwen3.gguf phi3.gguf gemma4.gguf spm/spm-made-rand.gguf)
.PHONY: test-text-growth-x86 test-text-growth-a64 test-text-growth-mac text-growth-files
text-growth-files:
	@mkdir -p $(TEXT_GROWTH_DIR)/lib $(TEXT_GROWTH_DIR)/spm
	$(PYTHON) tests/exact/models_test.py --lib-dir $(TEXT_GROWTH_DIR)/lib --save $(TEXT_GROWTH_DIR) --only qwen3,phi3,gemma4 > /dev/null
	$(PYTHON) $(A64_DIR)/tests/spm_test.py --keep $(TEXT_GROWTH_DIR)/spm --bin none=true > /dev/null || test -f $(TEXT_GROWTH_DIR)/spm/spm-made-rand.gguf
test-text-growth-x86: $(TARGET) text-growth-files
	$(PYTHON) scripts/test_text_growth.py --bin $(TARGET) --run "$(X86_RUN)" $(TEXT_GROWTH)
test-text-growth-a64: $(A64_TARGET) text-growth-files
	$(PYTHON) scripts/test_text_growth.py --bin $(A64_TARGET) --run "$(A64_RUN)" $(TEXT_GROWTH)
# and in what a no-OS image does of a request by itself (scripts/test_image_growth.py); http_conn, which looks at a connection, is made global for it
.PHONY: test-image-growth-x86 test-image-growth-a64
growth_objs = $(filter-out %/http.o,$(call answer_objs,$(1))) $(1)/growth_http.o
$(foreach b,$(BMX_BUILD) $(BM_BUILD),$(b)/growth_drv): $(BMX_DIR)/tests/answer_drv.c $(BMX_DIR)/tests/guarded.h $(BMX_DIR)/tests/unset.h
$(BMX_BUILD)/growth_http.o: $(filter %/http.o,$(call answer_objs,$(BMX_BUILD)))
	$(X86_OBJCOPY) --globalize-symbol=http_conn $< $@
$(BM_BUILD)/growth_http.o: $(filter %/http.o,$(call answer_objs,$(BM_BUILD)))
	$(A64_OBJCOPY) --globalize-symbol=http_conn $< $@
$(BMX_BUILD)/growth_drv: $(BMX_DIR)/tests/growth_drv.c $(call growth_objs,$(BMX_BUILD))
	$(BMX_CC) $(VEC_ATTACK_LD) $(filter-out %.h %/answer_drv.c,$^) -o $@
	$(all_vars)
$(BM_BUILD)/growth_drv: $(BMX_DIR)/tests/growth_drv.c $(call growth_objs,$(BM_BUILD))
	$(A64_CC) $(VEC_ATTACK_LD) $(filter-out %.h %/answer_drv.c,$^) -o $@
	$(all_vars)
test-image-growth-x86: $(BMX_BUILD)/growth_drv
	$(PYTHON) scripts/test_image_growth.py --bin $< --run "$(BMX_MOCK_RUN)"
test-image-growth-a64: $(BM_BUILD)/growth_drv
	$(PYTHON) scripts/test_image_growth.py --bin $< --run "$(A64_RUN)"
# (on any Mac: the worker's own part of tie-metal, with made-up tokens in place of the GPU's)
test-text-growth-mac: text-growth-files
	sh scripts/metal/build.sh null
	$(PYTHON) scripts/test_text_growth.py --bin build/metal/null/tie-metal $(TEXT_GROWTH)
