# A GPU whose work did not end in time gets nothing more, and the worker ends (scripts/gpu/test_lost.sh; the passes that never
# end are in test-gpu-slots-worker, the images' restart in test-baremetal-wd-gpu)
# A copy that never ends: the driver's code of each build, with a card that doesn't answer (test_wait_ends.py)
.PHONY: test-gpu-lost test-gpu-odd
test-gpu-lost:
	sh scripts/gpu/test_lost.sh
	$(PYTHON) scripts/gpu/test_wait_ends.py
# A result that is no number, or whose numbers are all the same: that request's fault, or the GPU's?  (The images: test-baremetal-wd-gpu)
test-gpu-odd:
	sh scripts/gpu/test_odd.sh
