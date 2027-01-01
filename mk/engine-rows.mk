# A GPU container's engine without a GPU, held to what every engine is held to (scripts/gpu/test_engine_rows.sh says what).  ROWS=ended+used: some of its parts
.PHONY: test-amd-engine test-gpu-engine-rows
test-amd-engine:
	sh scripts/gpu/test_engine_rows.sh amd $(subst +, ,$(ROWS))
test-gpu-engine-rows:
	sh scripts/gpu/test_engine_rows.sh nvidia $(subst +, ,$(ROWS))
