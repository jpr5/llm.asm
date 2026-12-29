# How much code a model server is

Lines of code in different languages don't compare: a line of assembly does less than a line of C, and C++ libraries come without their source. What compares is **machine code**: the bytes that the processor can run. So that's what we measured, on December 29, 2026, for x86-64, with [scripts/stack_size.py](../scripts/stack_size.py).

## A server with an NVIDIA card

| What is installed | Machine code |
|---|---:|
| Linux 7.0 for AWS (`linux-image` and `linux-modules` 7.0.0-1021-aws): kernel 24 MB, modules 110 MB | 134 MB |
| Ubuntu 24.04, the server cloud image's root file system | 194 MB |
| Docker (`docker.io` 29.1.3, `containerd` 2.2.1, `runc` 1.3.4) | 112 MB |
| NVIDIA's driver 620, server edition with the open kernel modules: what a server without a screen needs | 230 MB |
| vLLM's container, `docker.io/vllm/vllm-openai:latest`, with CUDA and PyTorch (`sha256:690e6f539ad5745f0637f6eb0aff180733778e80c3a15fbed66952b131456aa2`) | 5,031 MB |
| **Typical server, together** | **5,701 MB** |
| **TIE's image without an operating system for the L4 and L40S**, the whole file | **9.4 MB** |

The typical server also has 12.3 million lines of Python, which run as they are.

## A server without a card

| What is installed | Machine code |
|---|---:|
| Linux, Ubuntu and Docker, as above | 440 MB |
| llama.cpp's server container, `ghcr.io/ggml-org/llama.cpp:server` (`sha256:f4f011fbe563d864a1cac994d9f12962c58ce6b2cc62eaf75da758a85e2fb6b2`) | 417 MB |
| **Typical server, together** | **857 MB** |
| **TIE's CPU image without an operating system**, the whole file, HTTPS included | **0.96 MB** |

## What counts, and what doesn't

- **Machine code** is the size of all sections marked executable in every program, library and kernel module. A file that is there twice counts once. For TIE the whole boot file counts, tables and texts included, so its side is rounded up.
- **It's what is installed, not what runs.** No server uses all of it at once. But all of it is there, has to be kept up to date, and is what a security review has to cover or explain away.
- **You can build a leaner server** than these packages make, by hand. We measured what the makers' own images and packages install.
- **Not counted on either side:** the model, the firmware of the machine, and the firmware that NVIDIA's cards run. The kernels that run on the card itself are in TIE's 9.4 MB, and not in the other side's number.
- **TIE's containers** run on a server with an operating system, so there the operating system counts for you as well.

## In lines

The CPU image is about 150,000 lines without comments and blank lines, on ARM64 and x86-64:

- **About 100,000 are ours,** in assembly: the engine, the boot code, network drivers, TCP/IP and HTTP.
- **About 50,000 are rustls and HACL\*,** for HTTPS. rustls was [audited by Cure53](https://cure53.de/pentest-report_rustls.pdf) in 2020. HACL\* is formally verified. We use [a small part of each](../shared/tls/README.md): only about 4,000 of these lines produce code in the image.

`python3 scripts/count_image_lines.py` counts them, layer by layer.
