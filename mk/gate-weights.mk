# Weights in front of a sigmoid gate that are not finite: the GPU runtime finds them at the upload (finite.inc), without a GPU
.PHONY: test-gpu-gate-weights
test-gpu-gate-weights:
	sh scripts/gpu/ops.sh > /dev/null
	sh scripts/gpu/trace/link.sh ops build/gpu/tieops-trace
	$(PYTHON) tests/exact/gpu/test_gate_weights.py build/gpu/tieops-trace
