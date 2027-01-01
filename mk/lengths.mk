# A model that starts has kernels for a prompt of every length: every family's small file in every NVIDIA build, on the tracing NVRM
.PHONY: test-gpu-lengths
test-gpu-lengths:
	sh scripts/gpu/ops.sh > /dev/null
	sh scripts/gpu/ops_sm120.sh > /dev/null
	sh scripts/gpu/ops_sm90.sh > /dev/null
	sh scripts/gpu/ops_sm70.sh > /dev/null
	$(PYTHON) -B tests/exact/gpu/test_lengths.py $(if $(JOBS),--jobs $(JOBS))
