# HTTPS for the no-OS image

One code for x86-64 and ARM64.  Every image without an operating system has it, and where the image can prove what it runs, the evidence names the key: the images for x86-64 and ARM64 CPUs, for confidential VMs, and for NVIDIA's A10G, L4 and L40S on AWS.  `NOOS_HTTPS=0` builds one without.  [What it holds and what it doesn't](../../docs/SECURITY.md#https-in-the-image).  [REVIEW.md](REVIEW.md) is for somebody who reviews it.

| image | build it with | where it ran |
|---|---|---|
| for confidential VMs | `tie build --row ROW --form raw --attest` with `TIE_RAW_ARCH=amd64`, or `make baremetal-x86-tls` | QEMU, Azure's AMD SEV-SNP and Intel TDX, Google Cloud's Intel TDX |
| for CPUs, attests on AWS | `tie build --row ROW --form raw` with `TIE_RAW_ARCH=amd64`, or `make baremetal-x86-nitro-tls` | QEMU, AWS (c7i.large), Azure (Standard_D2as_v7), Google Cloud (n2-standard-2) |
| for ARM64 CPUs, attests on AWS | `tie build --row ROW --form raw`, or `make baremetal-a64-tls` | QEMU, AWS (c6g.large with Graviton2, c7g.large with Graviton3, c8g.large with Graviton4), Azure (Standard_D2pls_v7), Google Cloud (c4a-standard-2 with Axion) |
| with an NVIDIA GPU in confidential mode (RTX PRO 6000), attests on Google Cloud, in no release yet | `tie build --row ROW --form gpu --gpu nvidia-gb20x-cc` | QEMU, with a simulated card |
| with an NVIDIA GPU (A10G, L4, L40S), attests on AWS | `tie build --row ROW --form gpu --gpu FAMILY`, or `NOOS_HTTPS=1 scripts/gpu/bm.sh FAMILY` | QEMU, with a test engine; AWS's L4 (g6.xlarge) and A10G (g5.xlarge), with Qwen3-4B |

Some of these machines ran an earlier build: [what ran where](REVIEW.md#what-has-run).

| part | whose code | checked how |
|---|---|---|
| the TLS 1.3 protocol | [rustls](https://github.com/rustls/rustls), without its standard library and without its own crypto | an audit in 2020 (Cure53), and wide use |
| the crypto: ChaCha20-Poly1305, SHA-256, HMAC, HKDF, HMAC_DRBG, X25519, ECDSA on P-256 | [HACL*](https://github.com/hacl-star/hacl-star), in C.  ChaCha20-Poly1305 is its version for vectors of 128 bits (SSE4.2, NEON) | formally proven, but for the C compiler and what a vector instruction does |
| the glue: `src/hacl.rs` (rustls to HACL*), `src/random.rs` (where random numbers come from), `src/cert.rs` (the certificate), `src/lib.rs` (the server and a connection), `src/image.rs` (between the image's TCP and its HTTP), `src/pool.rs` (each connection's memory) | ours | the tests here |
| for each kind of CPU: its random instructions, and the way out of a call that can't go on ([tls.asm](../../x86/baremetal/platform/tls.asm), [tls.s](../../aarch64/baremetal/platform/tls.s)) | ours, about 100 lines each | the tests here |

**No crypto of our own.**  The glue moves bytes.  What it decides is this:

- **One choice of everything.**  TLS 1.3, X25519, ECDSA P-256, and one cipher: `TLS_CHACHA20_POLY1305_SHA256`.  HACL\* has it in C for every CPU, and AES-GCM for x86-64 alone.  A client that has none of these is turned away.  Sessions aren't taken up again, and there is no early data.
- **Every record is filled up** to a multiple of 512 bytes, so that the length of a streamed word doesn't show.  Its time does.
- **Random numbers come from one place** (`src/random.rs`): keys, and the nonce of each signature.  A guessable nonce would give the key away.
- **The certificate vouches for nothing else.**  It is no authority, and it lasts 825 days, the most that Apple's clients take.
- **A panic or no memory ends the connection, not the server.**  Rust can't go on after either.  So the call ends in `tls_abort`, and the caller drops the connection together with all its memory.  A connection takes about 19 kB.

## Clients

- **`tie start` and `tie verify`** hold the key of their connection to the evidence, and `curl.conf` pins it.
- **Everything else can take the certificate from a file.**  When a server has passed, and `--machine-id` said which machine it has to be, `tie verify --save DIR` writes `DIR/server.crt`, and `tie start` keeps one beside `curl.conf`.  A program has to be told to trust nothing else beside it, or an authority that the computer trusts can still let somebody in between ([START.md](../../docs/START.md#using-the-server)).  The certificate is new at every start, so check again then.  That's wanted: what restarted could be something else.
- **A certificate of your own isn't possible.**  Its private key would have to come through the user data, which people in your cloud account can read, or lie on the disk.  Then the key in the evidence would no longer be one that only this image has.

## In the image

[src/image.rs](src/image.rs) stands between TCP and HTTP in an image built with `BM_TLS`.  It is not there in the others.

- Everything on the port is HTTPS, and `tie start` looks for it on 8443.  Nothing goes out in the clear, and plain HTTP gets no answer.
- The key is made at every start, before the image leaves boot services, and stays in memory.  Its public half is the last measurement but for the session with a GPU in confidential mode ([ATTESTATION.md](../../docs/ATTESTATION.md#the-bare-metal-image)), and `tie verify` compares it with the key of its connection.
- **Trust the key, not the certificate's name.**  The certificate names the image's own address, the one that the cloud's metadata service says it has on the outside, and `localhost`.
- The console says the key's SHA-256: `tls: the key's SHA-256: HEX`.  For an image that nobody signs for, on Azure or Google Cloud, that's how its owner knows the key.
- Random numbers come from HACL\*'s HMAC_DRBG.  The CPU seeds it (RDSEED or RDRAND, on ARM64 RNDRRS or RNDR), and adds 32 new bytes before each number.  For a CPU without them, such as Graviton2, the UEFI firmware gives the seed before boot services end (`EFI_RNG_PROTOCOL`), and nothing new comes after it.  The console says which it is.  Without either the image stops and says so.
- Up to four handshakes go on in each round of the server, between two steps of the engine, so that opening connections doesn't hold up other people's answers.  So a new connection waits for two steps or more while the engine works, and that wait isn't taken off its time.
- With `TIE_ATTEST_OPEN=1` in the user data, a client can check the server before it sends its token ([ATTESTATION.md](../../docs/ATTESTATION.md#evidence-without-a-token)).
- Each of the 32 connections has 96 kB for TLS and 1.1 MB for its request.  A client has 30 seconds for its hello, its answer to the handshake and the request, and as many again for each of the two times that it waits for the server: 90 at the most.
- At most 128 records of a connection are read in each round, and the rest wait for the next one.  A client whose records are 1 kB or longer doesn't notice: TCP takes no more than 128 kB from it at a time.  Without that, records of one byte would hold up other people's answers.
- A client that sends more than 32 records without text, such as new keys over and over, is refused.
- When a connection ends, its memory is cleared, and its request too, in both places where it was.  The stack and the vector registers are cleared after every call into rustls and HACL\*.  The answer's text and what the engine keeps of a conversation are in the engine's memory, as in the images without HTTPS.

```bash
make tls-sources    # the sources, the crates and the compiler, each by its sha256
make tls            # build/tls/tls.o and tls-aarch64.o. No network
make test-tls       # x86-64 or ARM64 Linux, for the images of that CPU: the same bytes from another folder, published vectors, OpenSSL, curl, Python, Go, hostile clients, and 32 of them at once
make fuzz-tls       # the same with clang: more of those, found by libFuzzer (TLS_FUZZ_SECONDS=600)
make baremetal-x86-tls BMX_ENGINE=asmllm    # build/x86/bm/tls-asmllm/BOOTX64.EFI
make test-baremetal-tls-x86                 # that image in QEMU: the ordinary images' tests over HTTPS, and more
make test-baremetal-tls-evidence-x86        # its evidence, with stand-ins for Azure's and Google's hardware
make baremetal-x86-nitro-tls BMX_ENGINE=asmllm  # build/x86/bm/nitro-tls-asmllm/BOOTX64.EFI, for AWS
make test-baremetal-tls-nitro-x86           # the evidence of that one and of a GPU's, with a stand-in for NitroTPM
make baremetal-a64-tls BM_ENGINE=asmllm         # build/a64/bm/tls-asmllm-dual/BOOTAA64.EFI, for ARM64
make test-baremetal-tls-a64 test-baremetal-tls-nitro-a64  # the same tests with it
python3 scripts/ci/known-holes-tls.py       # published holes in all of this. Needs a network
```

`sources.pins` and `Cargo.lock` name every file by its sha256: HACL\*, the crates, the Rust compiler, and gcc with binutils, as kernel.org builds them.  `include/` stands in for the C library's headers, so nothing of the build machine gets into `tls.o`.  While a server doesn't answer, `make tls-sources` asks a second official address and tries again for ten minutes ([get.sh](get.sh)).  `crates.pins` says with which features each crate is built; a build stops if cargo would do anything else.  To move to another version, change them, run `make test-tls`, and read what changed.
