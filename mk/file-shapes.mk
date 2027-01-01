# Model files whose numbers are each allowed and don't fit together, on the NVIDIA engine without a GPU: scripts/gpu/test_model_shapes.py (one
# layer against another), test_weights_apart.py (one tensor against another), test_own_choice.py (the tokens against the matrices)
.PHONY: test-gpu-file-shapes
test-gpu-file-shapes:
	sh scripts/gpu/vfio.sh nvidia-linux > /dev/null
	mkdir -p $(BUILD)/gpu/shapes
	TRACE_FB_MB=60000 sh scripts/gpu/trace/link.sh gpu86 $(BUILD)/gpu/shapes/tie-gpu
	sh scripts/gpu/ops.sh > /dev/null
	sh scripts/gpu/trace/link.sh ops $(BUILD)/gpu/shapes/tieops
	TRACE_DATA=1 sh scripts/gpu/trace/link.sh ops $(BUILD)/gpu/shapes/tieops-data
	$(PYTHON) scripts/gpu/test_model_shapes.py $(BUILD)/gpu/shapes/tieops-data $(BUILD)/gpu/shapes/tie-gpu
	$(PYTHON) scripts/gpu/test_weights_apart.py $(BUILD)/gpu/shapes/tieops
	$(PYTHON) scripts/gpu/test_own_choice.py $(BUILD)/gpu/shapes/tie-gpu
