# The test programs in assembly take no case that is larger than their room for it (scripts/test_driver_input.py)
$(BUILD)/test_jgram.o $(BUILD)/test_q4.o $(BUILD)/test_q4kf.o $(BUILD)/test_q8f.o $(BUILD)/test_q8b.o $(BUILD)/test_guess.o $(BUILD)/test_guess_fixed \
	$(BMX_BUILD)/chat_drv $(BMX_BUILD)/sha256_drv.o $(BMX_BUILD)/text_drv.o: $(SHARED_DIR)/test_in.inc
$(A64_BUILD)/jgram_test.o $(A64_BUILD)/guess_test.o $(BM_BUILD)/chat_drv $(BM_BUILD)/sha256_drv.o $(BM_BUILD)/text_drv.o: $(A64_DIR)/test_in.inc
$(foreach n,kb kp kpm kq,$(A64_BUILD)/kt_q4$(n).o): $(A64_DIR)/test_in.inc $(A64_DIR)/tests/kt_q4k_in.inc

.PHONY: test-driver-input-x86 test-driver-input-a64
test-driver-input-x86: $(TEST_JGRAM) $(TEST_Q4) $(TEST_Q4KF) $(TEST_Q8F) $(TEST_Q8B) $(BUILD)/test_guess $(BMX_BUILD)/chat_drv $(BMX_BUILD)/sha256_drv $(BMX_BUILD)/text_drv
	$(PYTHON) scripts/test_driver_input.py --run "$(X86_RUN)" $(join jgram= q4= q4kf= q8f= q8b= guess= chat= sha256= text=,$^)
test-driver-input-a64: $(A64_JGRAM_TEST) $(A64_BUILD)/test_guess $(BM_BUILD)/chat_drv $(BM_BUILD)/sha256_drv $(BM_BUILD)/text_drv $(A64_KTQ4KB) $(A64_KTQ4KP) $(A64_KTQ4KPM) $(A64_KTQ4KQ)
	$(PYTHON) scripts/test_driver_input.py --run "$(A64_RUN)" $(join jgram= guess= chat= sha256= text= q4kb= q4kp= q4kpm= q4kq=,$^)
