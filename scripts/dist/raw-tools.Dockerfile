# What raw-image.sh needs to make a bare-metal disk image on a host that does not
# have it (raw_tools in config.sh): the assemblers and linkers of both
# architectures and the tools for a FAT32 volume on a GPT disk.
ARG DEBIAN_IMAGE=debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c
FROM ${DEBIAN_IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends make nasm binutils mtools dosfstools gdisk \
	"$(case $(dpkg --print-architecture) in arm64) echo binutils-x86-64-linux-gnu ;; *) echo binutils-aarch64-linux-gnu ;; esac)" \
	&& rm -rf /var/lib/apt/lists/*
