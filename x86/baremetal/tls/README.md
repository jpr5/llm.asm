# HTTPS for the no-OS image

Being built, and in no release.  It is meant for the image with attestation only.  The other no-OS images stay on plain HTTP behind a load balancer.

It works under QEMU and on Azure's confidential VMs, AMD SEV-SNP and Intel TDX, and the image's evidence names its key.  It has not run on Google Cloud, and nobody outside has audited it.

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

## In the image

[platform/tls.asm](../platform/tls.asm) stands between TCP and HTTP in an image built with `BM_TLS`.  It is not there in the others, whose bytes are the same as before.

- Everything on the port is HTTPS.  Nothing goes out in the clear, and plain HTTP gets no answer.
- The key is made at every start, before the image leaves boot services, and stays in memory.  Its public half is measured after the model ([ATTESTATION.md](../../../docs/ATTESTATION.md#the-bare-metal-image)), and `tie verify` compares it with the key of its connection.
- **Trust the key, not the certificate's name.**  The certificate names the image's own address and `localhost`, and no address that a cloud gives it.
- Random numbers come from the CPU (RDSEED, or RDRAND).  Without them, or without AES-NI, the image stops and says so.
- Up to four handshakes go on in each round of the server, between two steps of the engine, so that opening connections doesn't hold up other people's answers.  So a new connection waits for two steps or more while the engine works, and that wait isn't taken off its time.
- With a line `TIE_ATTEST_OPEN=1` in the user data, `GET /v1/attestation` needs no token, so a client can check the server before it sends one: five at once, then one every ten seconds.  Everything else still needs the token.
- Each of the 32 connections has 96 kB for TLS and 1.1 MB for its request.  A client has 30 seconds for its hello, its answer to the handshake and the request, and as many again for each of the two times that it waits for the server: 90 at the most.
- A client that sends more than 32 records without text, such as new keys over and over, is refused.
- A connection's keys are cleared when it ends.

```bash
make tls-sources    # the sources, the crates and the compiler, each by its sha256
make tls            # build/tls/tls.o. No network
make test-tls       # x86-64 Linux: the same bytes from another folder, published vectors, OpenSSL, curl, Python, Go, hostile clients
make fuzz-tls       # x86-64 Linux with clang: more of those, found by libFuzzer (TLS_FUZZ_SECONDS=600)
make baremetal-x86-tls BMX_ENGINE=asmllm    # build/x86/bm/tls-asmllm/BOOTX64.EFI
make test-baremetal-tls-x86                 # that image in QEMU: the ordinary images' tests over HTTPS, and more
make test-baremetal-tls-evidence-x86        # its evidence, with stand-ins for Azure's and Google's hardware
```

`sources.pins` and `Cargo.lock` name every file by its sha256.  To move to another version, change them, run `make test-tls`, and read what changed.
