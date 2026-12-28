# A GPU in confidential mode, for the no-OS image

In no released image yet ([how to start one of your own](../../../docs/CONFIDENTIAL-GPU.md)).  On a card (RTX PRO 6000 Blackwell) it has opened the session, made the keys and encrypted everything for a model's right answers.  What it does and where it comes from: [docs/GPU-CC.md](../../../docs/GPU-CC.md#without-nvidias-driver).

| part | whose code | checked how |
|---|---|---|
| the cryptography: ECDHE and ECDSA on P-384, SHA-384, HMAC, HKDF, AES-256-GCM | [ring](https://github.com/briansmith/ring) | with rustls by Cure53, in 2020.  Not formally proven |
| the GPU's certificates | [webpki](https://github.com/rustls/webpki) | the same audit |
| the messages, the transcript, the key names, the queue (`src/`) | ours | the tests here |

**No crypto of our own.**  `src/` lays out bytes, counts and compares.  It allocates nothing, and the build fails if it ever does.

- **One choice of everything,** the one NVIDIA's driver makes for this chip.  Any other ends the session.
- **Only a GB202** (RTX PRO 6000 Blackwell).  It trusts NVIDIA's certificate for that chip (`gb202.der`), and no other.
- **After an error the session is over.**  The GPU then needs a reset.
- **`random/`** stands in for the crate getrandom: ring asks it for random numbers, and it asks the image.
- The caller gives it memory, a way to carry a frame, the time, random numbers, and `cc_abort` ([cc.h](cc.h)).

```bash
sh gpu/cc/session/build.sh fetch           # the compiler and the crates, each by its sha256
sh gpu/cc/session/build.sh lib OUT.o       # the object for the image.  No network
make test-gpu-cc                           # with the rest: a model of the GPU, and DMTF's libspdm in its place
```
