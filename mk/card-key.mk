# Which card the NVIDIA engine takes a card for: by chip, SMs and memory together (gpu/bm/runtime/ops/cards.inc)
.PHONY: test-gpu-card-key
test-gpu-card-key:
	sh scripts/gpu/ops.sh > /dev/null
	sh scripts/gpu/ops_sm120.sh > /dev/null
	sh scripts/gpu/ops_sm70.sh > /dev/null
	$(PYTHON) scripts/gpu/test_card_key.py
