# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
#
# asm-llm images for linux/amd64 (x86-64 engine, AVX2/FMA/F16C) and
# linux/arm64 (AArch64 engine, dotprod + LSE) from one file. Every build step
# runs on the build platform (cross binutils, nasm, Go cross-compilation), so
# neither platform needs emulation to build. Commands and options:
# docker/README.md. Short form:
#
#   docker build --platform linux/amd64 --target server \
#       --build-context hf-weights=models/qwen3-0.6b-bf16 -t asm-llm:server .
#   docker buildx build --platform linux/amd64,linux/arm64 --target server \
#       --build-context hf-weights=models/qwen3-0.6b-bf16 -t REGISTRY/asm-llm:server --push .
#
# hf-weights: a directory with the Hugging Face files of a Qwen3 model with
# tied embeddings, Qwen3-0.6B (default), -1.7B or -4B (config.json,
# tokenizer.json, model.safetensors or model-0000N-of-0000M.safetensors shards),
# or with exactly one pre-exported .asmbin. Nothing is downloaded unless
# --build-arg HF_DOWNLOAD=1 (then HF_REPO, default Qwen/Qwen3-0.6B).
# TIE_MODEL_NAME (default qwen3-0.6b) is the model id the server image reports.
# Another model, e.g.:
#   docker build --target eval --build-context hf-weights=models/qwen3-1.7b-bf16 \
#       -t asm-llm:eval-qwen3-1.7b .
#   docker build --target server --build-arg HF_DOWNLOAD=1 --build-arg HF_REPO=Qwen/Qwen3-4B \
#       --build-arg TIE_MODEL_NAME=qwen3-4b -t asm-llm:server-qwen3-4b .

# What builds the images, by digest: a tag can be given to another image. The import
# image (docker/import) and the GPU container (scripts/gpu/container.sh) do the same.
ARG GO_IMAGE=golang:1.26.12-bookworm@sha256:d82c8c8dab5c865232fec0667bc1d1e7796800739ec1cac0c9ba88dd744adeb0
ARG DEBIAN_IMAGE=debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c

# Replaced by --build-context hf-weights=DIR. Empty by default.
FROM scratch AS hf-weights

# Replaced by --build-context licenses=DIR: the licence texts and the notice
# for this image's contents (scripts/dist/licenses.sh), copied to /licenses.
# Empty by default: an image built without it carries no notices and is not
# for redistribution (docs/DISTRIBUTION.md).
FROM scratch AS licenses

# ---- tools (build platform): nasm + binutils for both engines, python3 + numpy for the export ----
FROM --platform=$BUILDPLATFORM ${DEBIAN_IMAGE} AS tools
RUN apt-get update \
 && apt-get install -y --no-install-recommends make nasm binutils-x86-64-linux-gnu binutils-aarch64-linux-gnu \
      python3 python3-numpy ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src

# ---- (a) weights: Hugging Face files -> .asmbin (the same file for every platform) ----
FROM tools AS weights
ARG SCALE_DTYPE=fp16
ARG HF_DOWNLOAD=0
ARG HF_REPO=Qwen/Qwen3-0.6B
ARG HF_REVISION=main
COPY scripts/export_weights.py /src/scripts/export_weights.py
COPY scripts/atomic_output.py /src/scripts/atomic_output.py
COPY docker/export_weights.sh /src/docker/export_weights.sh
COPY --from=hf-weights / /weights/
RUN SCALE_DTYPE="$SCALE_DTYPE" HF_DOWNLOAD="$HF_DOWNLOAD" HF_REPO="$HF_REPO" HF_REVISION="$HF_REVISION" \
    WEIGHTS_IN=/weights OUT=/out/model.asmbin EXTRA_OUT=/out/extra EXPORT_PY=/src/scripts/export_weights.py \
    sh /src/docker/export_weights.sh \
 && mkdir -p /out/image/model && ln /out/model.asmbin /out/image/model/model.asmbin \
 && touch -d @946684800 /out/image/model/model.asmbin /out/image/model
# (always the same date: so the layer with the model is the same in every release that has the
# same model, a registry keeps it once, and an upgrade doesn't download it again)

# ---- (b) engine for TARGETARCH, built with the top-level Makefile ----
FROM tools AS engine
ARG TARGETARCH
ARG FAST_Q8=1
ARG A64_EXACT=
ARG Q8_VARIANT=rt
# x86-64 only: qwen3 (default build) or qwen35 (the Qwen3.5 build, which reads
# Qwen3.5 files only). The ARM engine is one binary for both.
ARG MODEL_ARCH=qwen3
# 0: without the module that steers a model (docs/STEERING.md)
ARG STEERING=1
# 1: with the module that runs one model on several machines (docs/MODELS.md)
ARG SPLITTING=0
# the other modules (server/internal/modules/modules.tsv) that aren't as published: "VARIABLE=0 VARIABLE=0 .."
ARG MODULES=
COPY Makefile /src/Makefile
COPY server/internal/modules/ /src/server/internal/modules/
COPY shared/ /src/shared/
COPY 01-qwen3-inference/ /src/01-qwen3-inference/
COPY aarch64/ /src/aarch64/
COPY x86/baremetal/platform/sha256.asm /src/x86/baremetal/platform/sha256.asm
RUN mkdir -p /out && export STEERING SPLITTING $MODULES && B=/src/image-build && case "$TARGETARCH" in \
      amd64) case "$MODEL_ARCH" in \
               qwen3)  make inference BUILD=$B HOST_ARCH=x86_64 LD=x86_64-linux-gnu-ld FAST_Q8="$FAST_Q8" \
                       && cp $B/asm-llm /out/asm-llm ;; \
               qwen35) make inference BUILD=$B MODEL_ARCH=qwen35 HOST_ARCH=x86_64 LD=x86_64-linux-gnu-ld FAST_Q8="$FAST_Q8" \
                       && cp $B/asm-llm-qwen35 /out/asm-llm ;; \
               *) echo "unsupported MODEL_ARCH '$MODEL_ARCH' (qwen3 or qwen35)" >&2; exit 1 ;; \
             esac ;; \
      arm64) make inference-a64 BUILD=$B A64_PREFIX=aarch64-linux-gnu- A64_EXACT="$A64_EXACT" Q8_VARIANT="$Q8_VARIANT" \
             && cp $B/a64/asm-llm /out/asm-llm ;; \
      *) echo "unsupported TARGETARCH '$TARGETARCH' (amd64 or arm64)" >&2; exit 1 ;; \
    esac

# The engine binary alone, for tie build: it runs the model once in
# exact mode to record the reference answer before the images are made
# (docker buildx build --target engine-bin --output type=local,dest=DIR).
FROM scratch AS engine-bin
COPY --from=engine /out/asm-llm /asm-llm

# ---- (c) front end: static Go binary, cross-compiled on the build platform ----
# What an image can never need stays out of its server, by build tags that are
# set here and nowhere else (server/README.md, "What an image's server leaves out"):
#   nofetch  an image that carries its model: no download code
#   nocvm    ARM64: no SEV-SNP, TDX, Azure or Google evidence,
#            which only x86-64 machines give
# The module of attestation is in it by default: the server finds out at its start whether the machine can prove what runs on it
# (docs/ATTESTATION.md).  MODULES="ATTESTATION=0" is for an image of your own without that code: standard library only.
# STEERING=0 leaves out the module that steers a model, in the engine too; SPLITTING=1 puts in the one that runs a model on several machines;
# MODULES: the others (above).  Each one's tag is in server/internal/modules/modules.tsv.
FROM --platform=$BUILDPLATFORM ${GO_IMAGE} AS server-src
ARG TARGETOS
ARG TARGETARCH
ARG STEERING=1
# gpu: the server of a GPU container (scripts/gpu/container.sh), for scripts/dist/build-parts.sh
ARG FRONT=
ARG SPLITTING=0
ARG MODULES=
ENV GOTOOLCHAIN=local CGO_ENABLED=0 GOOS=$TARGETOS GOARCH=$TARGETARCH
WORKDIR /src/server
COPY server/ /src/server/
COPY scripts/modules.sh /src/scripts/modules.sh
RUN export $MODULES STEERING SPLITTING top=/src && . /src/scripts/modules.sh && tags=$MODULE_TAGS \
 && case "$tags,$TARGETARCH" in *,attest,*arm64) tags=$tags,nocvm ;; esac \
 && case "$FRONT" in "") ;; gpu) tags=,gpu$tags ;; *) echo "FRONT is gpu, or nothing" >&2; exit 1 ;; esac \
 && echo "$tags" > /tags

FROM server-src AS frontend
RUN go build -trimpath -tags "nofetch$(cat /tags)" -ldflags="-s -w" -o /out/server .

# the server alone, for scripts/dist/build-parts.sh
FROM scratch AS server-bin
COPY --from=frontend /out/server /server

# for the target server-fetch, whose server downloads the model
FROM server-src AS frontend-fetch
RUN go build -trimpath -tags "$(sed 's/^,//' /tags)" -ldflags="-s -w" -o /out/server .

# ---- (c2) the model's check file, model.asmbin.crc: one CRC32C per 64 KiB of
# the model (server/cmd/tie-crc, on the build platform). The server compares
# the model with it at every start and refuses a damaged file (TIE_VERIFY=0
# skips that). Standard library only: nothing is downloaded. ----
FROM --platform=$BUILDPLATFORM ${GO_IMAGE} AS modelcheck
ENV GOTOOLCHAIN=local CGO_ENABLED=0
WORKDIR /src/server
COPY server/go.mod server/go.sum /src/server/
COPY server/internal/access/ /src/server/internal/access/
COPY server/internal/modelcrc/ /src/server/internal/modelcrc/
COPY server/internal/onefile/ /src/server/internal/onefile/
COPY server/internal/stdout/ /src/server/internal/stdout/
COPY server/cmd/tie-crc/ /src/server/cmd/tie-crc/
COPY --from=weights /out/model.asmbin /out/model.asmbin
RUN go build -trimpath -o /tie-crc ./cmd/tie-crc && /tie-crc write /out/model.asmbin && rm /out/model.asmbin

# ---- test: worker and front-end tests on the target platform (make image-test) ----
FROM ${GO_IMAGE} AS gotoolchain
FROM ${DEBIAN_IMAGE} AS test
ARG TARGETARCH
RUN apt-get update \
 && apt-get install -y --no-install-recommends binutils make nasm python3 python3-numpy ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY --from=gotoolchain /usr/local/go /usr/local/go
ENV PATH=/usr/local/go/bin:$PATH GOTOOLCHAIN=local CGO_ENABLED=0
COPY Makefile /src/Makefile
COPY shared/ /src/shared/
COPY 01-qwen3-inference/ /src/01-qwen3-inference/
COPY aarch64/ /src/aarch64/
COPY x86/baremetal/platform/sha256.asm /src/x86/baremetal/platform/sha256.asm
COPY server/ /src/server/
RUN case "$TARGETARCH" in \
      amd64) make inference test-worker-x86 test-server-x86 ;; \
      arm64) make inference-a64 test-worker-a64 test-server ;; \
      *) echo "unsupported TARGETARCH '$TARGETARCH'" >&2; exit 1 ;; \
    esac

# ---- (d) eval: engine + model; REPL by default, `-p "question"` answers once ----
FROM scratch AS eval
LABEL org.opencontainers.image.source="https://github.com/jpr5/llm.asm" \
      org.opencontainers.image.licenses="MIT"
COPY --from=engine /out/asm-llm /asm-llm
COPY --from=weights /out/image/ /
COPY --from=licenses / /licenses/
USER 65532:65532
ENTRYPOINT ["/asm-llm", "-m", "/model/model.asmbin"]
CMD ["--chat"]

# ---- (e) server: engine + model + HTTP front end (PID 1), non-root ----
FROM scratch AS server
ARG TIE_MODEL_NAME=qwen3-0.6b
# /model/model.asmbin.kev for an image of a Kev decision model (the head file
# beside the pre-exported .asmbin in hf-weights); empty: no /v1/systemone
ARG TIE_KEV_HEAD=""
LABEL org.opencontainers.image.source="https://github.com/jpr5/llm.asm" \
      org.opencontainers.image.licenses="MIT"
COPY --from=engine /out/asm-llm /asm-llm
COPY --from=weights /out/image/ /
COPY --from=modelcheck /out/model.asmbin.crc /model/model.asmbin.crc
COPY --from=weights /out/extra/ /model/
COPY --from=frontend /out/server /server
COPY --from=licenses / /licenses/
ENV TIE_LISTEN=:8080 TIE_ENGINE_PATH=/asm-llm TIE_MODEL_PATH=/model/model.asmbin TIE_MODEL_NAME=${TIE_MODEL_NAME} TIE_KEV_HEAD=${TIE_KEV_HEAD}
USER 65532:65532
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 CMD ["/server", "-healthcheck"]
ENTRYPOINT ["/server"]

# ---- (f) server-fetch: engine + HTTP front end, no model inside. The server
# downloads the pinned file (TIE_MODEL_URL, TIE_MODEL_SHA256, TIE_MODEL_SIZE) into
# /models on first start and checks it (server/fetch.go): for a model too
# large to carry in an image. PLE_*: the second file of a Qwen4 model, its
# PLE table, fetched the same way. TIE_MTP_*: the file with the model's guessing
# layer, which the server starts without when it can't be had. TIE_CTX_LEN: the image's default context;
# empty: the server's own, as long as the memory allows. Mount a volume on /models to keep it:
#   docker run --rm -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 -v tie-models:/models IMAGE
FROM tools AS fetchdir
RUN mkdir -p /models /fetch-licenses \
 && cp /usr/share/common-licenses/MPL-2.0 /fetch-licenses/MPL-2.0.TXT \
 && cp /usr/share/doc/ca-certificates/copyright /fetch-licenses/CA-CERTIFICATES.TXT

FROM scratch AS server-fetch
ARG TIE_MODEL_NAME=qwen3-0.6b
ARG MODEL_FILE=model.gguf
ARG TIE_MODEL_URL=""
ARG TIE_MODEL_SHA256=""
ARG TIE_MODEL_SIZE=""
ARG PLE_FILE=""
ARG TIE_PLE_URL=""
ARG TIE_PLE_SHA256=""
ARG TIE_PLE_SIZE=""
ARG MTP_FILE=""
ARG TIE_MTP_URL=""
ARG TIE_MTP_SHA256=""
ARG TIE_MTP_SIZE=""
ARG TIE_CTX_LEN=""
LABEL org.opencontainers.image.source="https://github.com/jpr5/llm.asm" \
      org.opencontainers.image.licenses="MIT"
COPY --from=engine /out/asm-llm /asm-llm
COPY --from=frontend-fetch /out/server /server
COPY --from=tools /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=fetchdir /fetch-licenses/ /licenses/
COPY --from=licenses / /licenses/
COPY --from=fetchdir --chown=65532:65532 /models /models
ENV TIE_LISTEN=:8080 TIE_ENGINE_PATH=/asm-llm TIE_MODEL_PATH=/models/${MODEL_FILE} TIE_MODEL_NAME=${TIE_MODEL_NAME} \
    TIE_MODEL_URL=${TIE_MODEL_URL} TIE_MODEL_SHA256=${TIE_MODEL_SHA256} TIE_MODEL_SIZE=${TIE_MODEL_SIZE} \
    TIE_PLE_PATH=${PLE_FILE:+/models/${PLE_FILE}} TIE_PLE_URL=${TIE_PLE_URL} TIE_PLE_SHA256=${TIE_PLE_SHA256} TIE_PLE_SIZE=${TIE_PLE_SIZE} \
    TIE_MTP_PATH=${MTP_FILE:+/models/${MTP_FILE}} TIE_MTP_URL=${TIE_MTP_URL} TIE_MTP_SHA256=${TIE_MTP_SHA256} TIE_MTP_SIZE=${TIE_MTP_SIZE} \
    TIE_CTX_LEN=${TIE_CTX_LEN}
USER 65532:65532
VOLUME /models
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 CMD ["/server", "-healthcheck"]
ENTRYPOINT ["/server"]
