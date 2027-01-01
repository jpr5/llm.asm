# The no-OS NVIDIA drivers, and their platform in a Linux process, with a card, a firmware or a ROM that answers wrongly
# (gpu/bm/tests/lying_card.py): no card, no firmware.  Then once more without each of their checks: a case has to see that
.PHONY: test-gpu-lying-card
test-gpu-lying-card:
	python3 gpu/bm/tests/lying_card.py --planted
