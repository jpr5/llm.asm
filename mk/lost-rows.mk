# A prompt's row that isn't finite is found before it looks like any other one, in every family (no GPU)
.PHONY: test-gpu-lost-rows
LOST_PACKS ?= sm86 sm120 sm90 sm70
test-gpu-lost-rows:
	for p in $(LOST_PACKS); do PACK=$$p sh scripts/gpu/test_lost_rows.sh || exit 1; done
