# The import image: makes an AMI of a released bare-metal image in the
# caller's own AWS account (docker/import/README.md). linux/amd64 and
# linux/arm64; everything it downloads at build time is pinned by version and
# sha256.
#
#   docker buildx build --platform linux/amd64,linux/arm64 \
#     --build-arg TIE_VERSION=0.6.0 -f docker/import/Dockerfile docker/import
ARG RUST_IMAGE=rust:1-slim-bookworm@sha256:47145dcd375f5f2a29b245a79009b5a341c6001cf42e9bff5f5e5ab9f4abf16a
ARG DEBIAN_IMAGE=debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c

FROM ${RUST_IMAGE} AS coldsnap
ARG COLDSNAP_VERSION=0.12.0
# aws-sdk-ec2 at opt-level 3 needs more than 7 GB to compile (killed on an
# 8 GB c7i); at opt-level 1 it fits, and coldsnap only waits on it
ARG CARGO_BUILD_JOBS=2
ENV CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS}
# Its own Cargo.lock has crates with published holes, and there is no newer coldsnap: ours has the same crates, those with their
# repairs. scripts/ci/known-holes-tls.py asks about each of them every night. A new version: its sha256, and a new coldsnap.lock
ADD --checksum=sha256:731bf6e1fac9ccf757e67b1732f1eac1f253f14e4a8e85fb94b5bf326777e798 https://static.crates.io/crates/coldsnap/coldsnap-${COLDSNAP_VERSION}.crate /src/coldsnap.crate
COPY coldsnap.lock /src/
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config libssl-dev ca-certificates \
 && tar -xzf /src/coldsnap.crate -C /src && cp /src/coldsnap.lock "/src/coldsnap-${COLDSNAP_VERSION}/Cargo.lock" \
 && cargo install --locked --root /out --path "/src/coldsnap-${COLDSNAP_VERSION}" \
      --config 'profile.release.package.aws-sdk-ec2.opt-level=1' \
 && /out/bin/coldsnap upload --help

FROM ${DEBIAN_IMAGE}
ARG TARGETARCH
ARG TIE_VERSION
ARG COSIGN_VERSION=3.1.7
ARG COSIGN_SHA256_AMD64=51c91de4d1a42872db0067b48518175e8cb08f6c1d53c21bdc8cb1c552f53afe
ARG COSIGN_SHA256_ARM64=c84ae4e7cf6e53144927a255cc74f160d737d916332d2e78eec681ec33b90977
ARG AWSCLI_VERSION=2.43.2
ARG AWSCLI_SHA256_AMD64=2202f3325020120d15bb607616addab35844abc415ed948a325aa8d6b634b705
ARG AWSCLI_SHA256_ARM64=52e04e8ca1543c04096cbea59e5cad719b7f3fbefe78745ada59eab35cee1a04
RUN test -n "${TIE_VERSION}" || { echo "build with --build-arg TIE_VERSION=MAJOR.MINOR.PATCH" >&2; exit 1; }
RUN set -eu; \
    apt-get update; \
    apt-get upgrade -y; \
    apt-get install -y --no-install-recommends ca-certificates curl unzip gzip; \
    case "${TARGETARCH}" in \
      amd64) CS=${COSIGN_SHA256_AMD64}; AA=x86_64;  AS=${AWSCLI_SHA256_AMD64} ;; \
      arm64) CS=${COSIGN_SHA256_ARM64}; AA=aarch64; AS=${AWSCLI_SHA256_ARM64} ;; \
      *) echo "unsupported ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    curl -fsSLo /usr/local/bin/cosign "https://github.com/sigstore/cosign/releases/download/v${COSIGN_VERSION}/cosign-linux-${TARGETARCH}"; \
    echo "${CS}  /usr/local/bin/cosign" | sha256sum -c -; \
    chmod 755 /usr/local/bin/cosign; \
    curl -fsSLo /tmp/awscli.zip "https://awscli.amazonaws.com/awscli-exe-linux-${AA}-${AWSCLI_VERSION}.zip"; \
    echo "${AS}  /tmp/awscli.zip" | sha256sum -c -; \
    unzip -q /tmp/awscli.zip -d /tmp; /tmp/aws/install; \
    rm -rf /tmp/aws /tmp/awscli.zip; \
    apt-get purge -y unzip; apt-get autoremove -y; rm -rf /var/lib/apt/lists/*
COPY --from=coldsnap /out/bin/coldsnap /usr/local/bin/coldsnap
COPY tie-import /usr/local/bin/tie-import
ENV TIE_VERSION=${TIE_VERSION} \
    TIE_SOURCE=https://github.com/jpr5/llm.asm \
    TIE_PROJECT=tie \
    AWS_PAGER=""
LABEL org.opencontainers.image.title="tie import" \
      org.opencontainers.image.description="Makes an AMI of a released TIE bare-metal image in your own AWS account" \
      org.opencontainers.image.source="https://github.com/jpr5/llm.asm" \
      org.opencontainers.image.version="${TIE_VERSION}" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"
WORKDIR /work
ENTRYPOINT ["/usr/local/bin/tie-import"]
