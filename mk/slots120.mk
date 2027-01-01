# Several requests at a time on a Blackwell card's launches, without a GPU (its kernels in their sm86 form on the emulator)
.PHONY: test-gpu-slots-120
test-gpu-slots-120:
	sh scripts/gpu/vfio.sh nvidia-linux > /dev/null
	PART=$(SLOTS120_PART) sh scripts/gpu/test_slots_120.sh
