# The GPU engines refuse none of the files that they are for: the headers of the downloaded models, weights of zeros, a stand-in for the driver and
# the card (scripts/test_real_headers.py --gpu; tests/real-headers-refused.txt has what each engine isn't for, and why).  No GPU.
#   test-real-headers-spark   the ARM64 engine for a DGX Spark: x86-64 or ARM64 Linux with aarch64 binutils and qemu-aarch64 (three minutes)
.PHONY: test-real-headers-spark
test-real-headers-spark:
	$(PYTHON) -B scripts/test_real_headers.py --gpu spark
#   test-real-headers-nvidia, -blackwell and -amd   NVIDIA's engine with sm86's pack and with sm120's, AMD's with each of its three: x86-64 Linux,
#                             what scripts/gpu/ops.sh needs
#   test-real-headers-cards   the container's engine on each NVIDIA card: the mode that the server picks by itself starts wherever one does, and the
#                             engine says why where none does
#   test-real-headers-check   `tie check`: any machine with Go
#   test-real-headers-mac     tie-metal, its launches written down and none run: any Mac, with nasm
.PHONY: test-real-headers-nvidia test-real-headers-blackwell test-real-headers-amd test-real-headers-cards test-real-headers-check test-real-headers-mac
test-real-headers-nvidia:
	$(PYTHON) -B scripts/test_real_headers.py --gpu nvidia
test-real-headers-blackwell:
	$(PYTHON) -B scripts/test_real_headers.py --gpu blackwell
test-real-headers-cards:
	$(PYTHON) -B scripts/test_real_headers.py --gpu cards
test-real-headers-check:
	$(PYTHON) -B scripts/test_real_headers.py --gpu check
test-real-headers-mac:
	$(PYTHON) -B scripts/test_real_headers.py --gpu mac
test-real-headers-amd:
	for g in amd amd-gfx10 amd-gfx12; do $(PYTHON) -B scripts/test_real_headers.py --gpu $$g || exit 1; done
