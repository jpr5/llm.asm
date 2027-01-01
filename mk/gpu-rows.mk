# Each row of a kernel pack's table with the sizes that its condition takes, the least and those behind it, on the emulator: no byte outside its
# tensors, each row and value counts, all of the result is written.  No GPU.  PACK=sm86 (CARD=l4: Ada's rows), sm120, sm70, gfx11, gfx10, gfx12; ROWS: options
.PHONY: test-gpu-rows test-gpu-rows-small
test-gpu-rows: export CARD := $(CARD)
test-gpu-rows: export PACK := $(PACK)
test-gpu-rows:
	sh scripts/gpu/test_rows.sh $(ROWS)
test-gpu-rows-small:
	for p in sm70 gfx11 gfx10 gfx12; do PACK=$$p sh scripts/gpu/test_rows.sh --first 3 || exit 1; done
