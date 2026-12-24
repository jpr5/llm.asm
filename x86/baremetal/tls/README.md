# HTTPS for the no-OS image

Being built, and in no image yet.  It is meant for the image with attestation only.  The other no-OS images stay on plain HTTP behind a load balancer.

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
- **A fault or no memory ends the connection, not the server.**  Rust can't go on after either.  So the call ends in `tls_abort`, and the caller drops the connection together with all its memory.  A connection takes about 19 kB.

```bash
make tls-sources    # the sources, the crates and the compiler, each by its sha256
make tls            # build/tls/tls.o. No network
make test-tls       # x86-64 Linux: the same bytes from another folder, published vectors, OpenSSL, curl, Python, Go
```

`sources.pins` and `Cargo.lock` name every file by its sha256.  To move to another version, change them, run `make test-tls`, and read what changed.
