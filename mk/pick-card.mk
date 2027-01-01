# Which of a host's GPUs an engine takes (gpu/bm/linux/pick_card.inc; AMD's: gpu/vfio/plat.asm), and that nothing is asked of a card before it is started
.PHONY: test-gpu-pick-card
test-gpu-pick-card:
	$(PYTHON) scripts/gpu/test_pick_vfio.py
	sh scripts/gpu/test_pick_card.sh
