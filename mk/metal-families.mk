# The families of gpu/metal/fam.h in fast mode on small files against a float64 reference
.PHONY: test-metal-families
test-metal-families: metal
	$(PYTHON) gpu/metal/tests/fam_fast.py build/metal/tie-metal
