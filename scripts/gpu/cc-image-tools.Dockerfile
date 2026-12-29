# What cc-image.sh needs on a host that does not have it (another Linux, a
# Mac), and with TEST=1 what test_cc_image.py needs too. The programs that go
# into the image do not come from here: cc-image.lock names them.
FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
ARG TEST=0
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl cryptsetup-bin dosfstools dpkg \
	gdisk mtools openssl python3 sbsigntool squashfs-tools systemd-ukify zstd \
	&& if [ "$TEST" = 1 ]; then apt-get install -y --no-install-recommends ovmf python3-virt-firmware qemu-system-x86 swtpm; fi \
	&& rm -rf /var/lib/apt/lists/*
