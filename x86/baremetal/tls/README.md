# HTTPS for the no-OS image

Being built, and in no release.  It is meant for the image with attestation only.  The other no-OS images stay on plain HTTP behind a load balancer.

It works in the image under QEMU.  The key is not in the image's evidence yet.  Until it is, a client can't tell our image from somebody in between, so don't rely on it.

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
- The key and the certificate are made at every start, and stay in memory.  The certificate names the image's own address and `localhost`.
- Random numbers come from the CPU (RDSEED, or RDRAND).  Without them, or without AES-NI, the image stops and says so.
- Each of the 32 connections has 96 kB for TLS and 1.1 MB for its request.  A handshake has 30 seconds, together with the request.

```bash
make tls-sources    # the sources, the crates and the compiler, each by its sha256
make tls            # build/tls/tls.o. No network
make test-tls       # x86-64 Linux: the same bytes from another folder, published vectors, OpenSSL, curl, Python, Go
make baremetal-x86-tls BMX_ENGINE=asmllm    # build/x86/bm/tls-asmllm/BOOTX64.EFI
make test-baremetal-tls-x86                 # that image in QEMU: the ordinary images' tests over HTTPS, and more
```

`sources.pins` and `Cargo.lock` name every file by its sha256.  To move to another version, change them, run `make test-tls`, and read what changed.
