# No name of the platform's shared numbers has two values (scripts/gpu/bm.sh asks the same for what has a GPU)
$(BUILD)/bm-names: scripts/bm_names.sh $(wildcard $(foreach d,x86 aarch64,$(foreach f,bm job,$(d)/baremetal/platform/$(f).inc)))
	@mkdir -p $(dir $@)
	sh scripts/bm_names.sh
	@touch $@
$(foreach d,platform platform-min platform-ship platform-cvm,$(BUILD)/x86/bm/$(d)/util.o) $(foreach d,platform platform-ship,$(A64_BUILD)/bm/$(d)/util.o): | $(BUILD)/bm-names
