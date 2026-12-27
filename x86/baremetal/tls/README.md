# HTTPS for the no-OS image

Every x86-64 image that proves what it runs has it, and the evidence names the key: the images for CPUs, for confidential VMs, and for NVIDIA's A10G, L4 and L40S.  `NOOS_HTTPS=0` builds one without.  The ARM64 images stay on plain HTTP ([why](#not-on-arm64)).  [What it holds and what it doesn't](../../../docs/SECURITY.md#https-in-the-image).  [REVIEW.md](REVIEW.md) is for somebody who reviews it.

| image | build it with | where it ran |
|---|---|---|
| for confidential VMs | `tie build --row ROW --form raw --attest` with `RAW_ARCH=amd64`, or `make baremetal-x86-tls` | QEMU, Azure's AMD SEV-SNP and Intel TDX, Google Cloud's Intel TDX |
| for CPUs, attests on AWS | `tie build --row ROW --form raw` with `RAW_ARCH=amd64`, or `make baremetal-x86-nitro-tls` | QEMU, AWS (c7i.large), Azure (Standard_D2as_v7), Google Cloud (n2-standard-2) |
| with an NVIDIA GPU (A10G, L4, L40S), attests on AWS | `tie build --row ROW --form gpu --gpu FAMILY`, or `NOOS_HTTPS=1 scripts/gpu/bm.sh FAMILY` | QEMU, with a test engine; AWS's L4 (g6.xlarge) and A10G (g5.xlarge), with Qwen3-4B |

| part | whose code | checked how |
|---|---|---|
| the TLS 1.3 protocol | [rustls](https://github.com/rustls/rustls), without its standard library and without its own crypto | an audit in 2020 (Cure53), and wide use |
| the crypto: AES-128-GCM, SHA-256, HMAC, HKDF, X25519, ECDSA on P-256 | [HACL*](https://github.com/hacl-star/hacl-star), in C, and AES-GCM in Vale's assembly | formally proven, but for the C compiler |
| the glue: `src/hacl.rs` (rustls to HACL*), `src/cert.rs` (the certificate), `src/lib.rs` (what the image calls) | ours | the tests here |

**No crypto of our own.**  The glue moves bytes.  What it decides is this:

- **One choice of everything.**  TLS 1.3, `TLS_AES_128_GCM_SHA256`, X25519, ECDSA P-256.  A client that has none of these is turned away.  Sessions aren't taken up again, and there is no early data.
- **Every record is filled up** to a multiple of 512 bytes, so that the length of a streamed word doesn't show.  Its time does.
- **Random numbers come from the image** (`tls_random`): keys, and the nonce of each signature.  A guessable nonce would give the key away.
- **The certificate vouches for nothing else.**  It is no authority, and it lasts 825 days, the most that Apple's clients take.
- **A panic or no memory ends the connection, not the server.**  Rust can't go on after either.  So the call ends in `tls_abort`, and the caller drops the connection together with all its memory.  A connection takes about 19 kB.

## Clients

- **`tie start` and `tie verify`** hold the key of their connection to the evidence, and `curl.conf` pins it.
- **Everything else can take the certificate from a file.**  When a server has passed, and `--machine-id` said which machine it has to be, `tie verify --save DIR` writes `DIR/server.crt`, and `tie start` keeps one beside `curl.conf`.  A program has to be told to trust nothing else beside it, or an authority that the computer trusts can still let somebody in between ([START.md](../../../docs/START.md#using-the-server)).  The certificate is new at every start, so check again then.  That's wanted: what restarted could be something else.
- **A certificate of your own isn't possible.**  Its private key would have to come through the user data, which people in your cloud account can read, or lie on the disk.  Then the key in the evidence would no longer be one that only this image has.

## In the image

[platform/tls.asm](../platform/tls.asm) stands between TCP and HTTP in an image built with `BM_TLS`.  It is not there in the others.

- Everything on the port is HTTPS, and `tie start` looks for it on 8443.  Nothing goes out in the clear, and plain HTTP gets no answer.
- The key is made at every start, before the image leaves boot services, and stays in memory.  Its public half is the last measurement ([ATTESTATION.md](../../../docs/ATTESTATION.md#the-bare-metal-image)), and `tie verify` compares it with the key of its connection.
- **Trust the key, not the certificate's name.**  The certificate names the image's own address, the one that the cloud's metadata service says it has on the outside, and `localhost`.
- The console says the key's SHA-256: `tls: the key's SHA-256: HEX`.  For an image that nobody signs for, on Azure or Google Cloud, that's how its owner knows the key.
- Random numbers come from the CPU (RDSEED, or RDRAND).  Without them, or without AES-NI, the image stops and says so.
- Up to four handshakes go on in each round of the server, between two steps of the engine, so that opening connections doesn't hold up other people's answers.  So a new connection waits for two steps or more while the engine works, and that wait isn't taken off its time.
- With `TIE_ATTEST_OPEN=1` in the user data, a client can check the server before it sends its token ([ATTESTATION.md](../../../docs/ATTESTATION.md#evidence-without-a-token)).
- Each of the 32 connections has 96 kB for TLS and 1.1 MB for its request.  A client has 30 seconds for its hello, its answer to the handshake and the request, and as many again for each of the two times that it waits for the server: 90 at the most.
- A client that sends more than 32 records without text, such as new keys over and over, is refused.
- When a connection ends, its memory is cleared, and its request too, in both places where it was.  The stack is cleared after every call into rustls and HACL\*.  The answer's text and what the engine keeps of a conversation are in the engine's memory, as in the images without HTTPS.

```bash
make tls-sources    # the sources, the crates and the compiler, each by its sha256
make tls            # build/tls/tls.o. No network
make test-tls       # x86-64 Linux: the same bytes from another folder, published vectors, OpenSSL, curl, Python, Go, hostile clients, and tls.asm itself with 32 clients at once
make fuzz-tls       # x86-64 Linux with clang: more of those, found by libFuzzer (TLS_FUZZ_SECONDS=600)
make baremetal-x86-tls BMX_ENGINE=asmllm    # build/x86/bm/tls-asmllm/BOOTX64.EFI
make test-baremetal-tls-x86                 # that image in QEMU: the ordinary images' tests over HTTPS, and more
make test-baremetal-tls-evidence-x86        # its evidence, with stand-ins for Azure's and Google's hardware
make baremetal-x86-nitro-tls BMX_ENGINE=asmllm  # build/x86/bm/nitro-tls-asmllm/BOOTX64.EFI, for AWS
make test-baremetal-tls-nitro-x86           # the evidence of that one and of a GPU's, with a stand-in for NitroTPM
python3 scripts/ci/known-holes-tls.py       # published holes in all of this. Needs a network
```

`sources.pins` and `Cargo.lock` name every file by its sha256: HACL\*, the crates, the Rust compiler, and gcc with binutils, as kernel.org builds them.  `include/` stands in for the C library's headers, so nothing of the build machine gets into `tls.o`.  To move to another version, change them, run `make test-tls`, and read what changed.

## Not on ARM64

The ARM64 images have no HTTPS.  This is missing:

- **A proven AES-GCM for ARM.**  Vale's is assembly for x86-64.  HACL\* has ChaCha20-Poly1305 in portable C, which would do as the one cipher suite.
- **[platform/tls.asm](../platform/tls.asm) in ARM assembly,** and the places in TCP, HTTP, the start and the metadata that call it.
- **Random numbers.**  Graviton2 has no instruction for them, so they'd have to come from the firmware (`EFI_RNG_PROTOCOL`), or the image refuses to start there.
- **The pinned compilers for ARM,** and tests of all this.
