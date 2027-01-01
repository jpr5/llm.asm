# shared/limits.inc comes in through constants.inc and bm.inc: whatever is assembled already is assembled again after a change
limits_objs := $(wildcard $(BUILD)/*.o) $(foreach d,a64 a64/dual q35 os a64/bm a64/bm/platform* a64/bm/engine* x86/bm x86/bm/platform* x86/bm/engine*,$(wildcard $(BUILD)/$(d)/*.o))
$(limits_objs): $(SHARED_DIR)/limits.inc
# LongRoPE (Phi-4-mini): the texts' two sets of rotary factors
$(BUILD)/transformer.o: $(SHARED_DIR)/longrope.inc
$(A64_BUILD)/transformer.o $(BM_BUILD)/engine/transformer.o: $(A64_DIR)/longrope.inc
