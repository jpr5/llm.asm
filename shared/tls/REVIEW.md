# For a reviewer from outside

TIE runs a language model as a server.  One form of it is a disk image without an operating system: the machine's firmware starts our program, and nothing else runs there.  Such an image can prove to its users which program and model it runs.  This is its HTTPS.

This page says what to look at first, why, how to build it and how to attack it.  Nobody outside has gone through it yet.  The images of the releases have it, from v0.9.0 on:

```bash
git clone https://github.com/jpr5/llm.asm && cd llm.asm
```

If you find something that could be used against a server, please tell Jordan Ritter directly, not in a public issue.

[README.md](README.md) says what it is made of.  In one sentence: rustls speaks TLS 1.3, HACL\* does the crypto, and ours connects them to the image: 1,400 lines of Rust in [src](src), the same for both kinds of CPU, and about 100 in assembly for each ([tls.asm](../../x86/baremetal/platform/tls.asm) for x86-64, [tls.s](../../aarch64/baremetal/platform/tls.s) for ARM64).

## What it has to hold

1. Somebody on the way reads nothing and changes nothing: no token, no question, no answer.
2. A client that has checked the evidence is connected to the image that the evidence is about.
3. A stranger without the token can't stop the server, slow it down much, or make it read or write outside its buffers.

The cloud's operator is another matter.  On a confidential VM the memory is encrypted against it.  On AWS with NitroTPM, a GPU's image included, it isn't: there you trust AWS, and HTTPS keeps out everybody else.

## Where to look

**1. The glue to the crypto: [src/hacl.rs](src/hacl.rs).**  We write no crypto, but a proven function called wrongly is worth nothing.
- *Record nonces* (`Direction::encrypt`, `decrypt`): `Nonce::new(iv, seq)` is rustls's, `seq` is counted by rustls, and there's one `Direction` for each key.  Can one key ever see the same `seq` twice, after a new key or a failure too?  `confidentiality_limit` is none, as RFC 8446 (5.5) has it for ChaCha20-Poly1305.
- *The ECDSA nonce* (`p256_sign_der`): 32 fresh random bytes for each signature, thrown away if out of range.  Whoever can guess one has the server's key.  It isn't derived from the message (RFC 6979), and nothing of the message is mixed in.  Should it be?  Random numbers that are weak once cost a connection its keys, but here they would cost the server's.
- *Decryption in place* (`open`): input and output are the same bytes.  HACL\*'s contract allows that.  The text is there before the tag is found to be wrong.  Does it get anywhere?
- *Failures*: every return value of HACL\* is looked at or can't fail by its contract.  Is that so?  An X25519 result of zero is refused (`x25519`).
- *Filling up* (`filled`): records are padded to multiples of 512 bytes.  The time of each streamed word still shows.

**2. The way out of a fault: `guarded` in [src/image.rs](src/image.rs), `tls_guard` and `tls_abort` in tls.asm and tls.s.**  Rust can't go on after a panic or without memory, so `tls_abort` puts the stack back to where the call began, over all of Rust's frames, without running their destructors.  Then the connection is reset and its memory starts over.
- Is there anything outside the connection's own memory that such a call leaves half done?  The server's settings are shared.  Their reference count stays one too high after every connection, not only after a fault: a connection's memory is thrown away as a whole, and `Conn` is never dropped.
- What runs outside `guarded` in image.rs must not panic: `tls_abort` stops the machine there.  It counts bytes and moves them.  Can a client bring it to an overflow, or past the end of a buffer?
- Can `tls_guard` be entered twice?  Everything runs on one core, and no interrupt handler calls it.
- After each call it clears 16 kB of the stack, where HACL\* leaves expanded keys, and a signature its nonce.  Is that all that a call uses?  `make test-tls` looks.
- It clears the vector registers too, as HACL\*'s ChaCha20-Poly1305 leaves pieces of its state there: on ARM64 those that a call may use, v0 to v7 and v16 to v31.
- Only those three files of HACL\* are built with vector registers (`build.sh`), and nothing in them calls `tls_abort`.  So the ones that a caller on ARM64 may count on, v8 to v15, are always given back.
- A CPU fault, such as a bad address, doesn't come here.  It stops the machine, and says so.

**3. Our allocator: [src/pool.rs](src/pool.rs).**  A list of blocks in 96 kB for each connection, with headers of 16 bytes and no checks of them.  Freed blocks keep what they had until the connection ends, when all of it is set to zero.

**4. Random numbers: [src/random.rs](src/random.rs).**  One way for every CPU: HACL\*'s HMAC_DRBG with SHA-256.
- *A CPU with a generator* (RDSEED, or RDRAND when that has nothing; on ARM64 RNDRRS, or RNDR) gives the seed, 96 bytes as the entropy and 32 as the nonce, and 32 new bytes before every answer.  Zeros, all ones and the same word twice are refused, and if nothing good comes, the call ends in `tls_abort`.
- *Why that isn't weaker than the CPU's numbers themselves:* each answer is made from 256 new bits, so whoever reads the generator's state once doesn't know the next answer.  It depends on all the earlier ones too, so a CPU that gets worse later, or a hypervisor that begins to answer for it, doesn't make it guessable to somebody who hasn't seen the state.  What it costs is trust in HMAC-SHA-256, which TLS needs anyway.
- *A CPU without one* (Graviton2): `from_firmware` asks the UEFI firmware twice for 64 bytes (`EFI_RNG_PROTOCOL`, its default algorithm), before boot services end.  How good they are is the firmware's word, which the cloud makes.  Is that check of them (no word 0, all ones or there twice) worth anything?
- *No new entropy after that.*  HACL\* wants a new seed after 1,024 answers, and gets 48 bytes of the generator's own.  Its state is in memory as long as the server runs: whoever reads it on such a machine knows the keys of all later connections.
- A CPU that has a generator is never replaced by the firmware.  Should both be mixed?
- A hypervisor can be set up to answer these instructions itself.  On AWS that is part of trusting AWS.  What about AMD SEV-SNP and Intel TDX?

**5. The link between the key and the evidence.**  `tls_key` makes the key before the firmware's services end.  SHA-256 of its public half (SubjectPublicKeyInfo) is the last measurement: [platform/attest.asm](../../x86/baremetal/platform/attest.asm) for confidential VMs, [platform/nitro.asm](../../x86/baremetal/platform/nitro.asm) and ARM64's [nitro.s](../../aarch64/baremetal/platform/nitro.s) for AWS.  A GPU's image measures only after it has read the model, when the firmware is gone.  The checks are `BeforeTLS` in `server/internal/attest/evidence.go`, and `TLSKey` in `server/internal/attest/verify/verify.go`.
- Is there evidence that passes and names a key which isn't the image's?
- Evidence for one answer (`receipt=`) needs the token.  `tie start` sends it on a new connection, but only to the key that has just passed (`verifyWith` in `server/cmd/tie/main.go`).  `tie verify --attest URL --receipt FILE --insecure-tls` asks for evidence without the token first, and sends the token only to the key of a server that passes and is the machine named, or to the one that `--tls-key` names (`passes` in the same file).
- Somebody with a machine of their own that runs the same image has good evidence for their key.  Only `--machine-id` tells the machines apart, and `tie start` gives it.  Without it `tie verify` warns, and doesn't write `server.crt`.  Is that enough?
- The certificate vouches for nothing.  It names the machine's address, and on the outside the one that the cloud's metadata service says (`md_public` in [platform/metadata.asm](../../x86/baremetal/platform/metadata.asm)).

**6. Strangers before the token.**  32 connections in all and 16 from one address, four handshakes in each round of the server, 128 records of a connection in each round, 32 records without text for each connection, 30 seconds for each wait.  `tls_turn` and `tls_pump` in [src/image.rs](src/image.rs), and `QUIET` and `RECORDS` in [src/lib.rs](src/lib.rs).  A request is decrypted in full before its token is looked at, up to 1.1 MB.  Two addresses can still keep the 32 places busy ([SECURITY.md](../../docs/SECURITY.md#what-is-not-defended)).

**7. rustls as we use it.**  The audit that rustls names (Cure53) is from 2020.  We use 0.23.49, without its standard library and through its unbuffered interface, which is newer than that audit and less used than the ordinary one.  `Conn::step` in [src/lib.rs](src/lib.rs) drives it, one record at a time.

## Build it

On Linux with an x86-64 or ARM64 CPU, each for its own images.  On Ubuntu 24.04, with Go as `server/go.mod` names it:

```bash
sudo apt-get install nasm binutils make gcc libc6-dev libssl-dev curl openssl python3-numpy \
    qemu-system-x86 qemu-user ovmf ipxe-qemu mtools dosfstools gdisk swtpm clang-18 libclang-rt-18-dev
```

Of these lines the first needs a network, the others don't:

```bash
make tls-sources                               # rustls, its crates, HACL*, Rust and gcc, each by its sha256
make tls && sha256sum build/tls/tls.o          # what the images link
make baremetal-x86-nitro-tls BMX_ENGINE=echo   # build/x86/bm/nitro-tls-echo/BOOTX64.EFI: an image with a test engine
```

`tls.o` should have the same bytes on every machine of one kind with Linux: gcc and binutils are pinned too, and no header of the machine gets in.  Compared so far on Ubuntu 24.04 only; a whole GPU image with it came out the same on two machines.  Made on the other kind of CPU, ARM64's differs in names that Rust gives its sections, and the boot file made from it is the same.  The image's last step uses the machine's own `nasm`, `ld` and `objcopy`.

## Attack it

```bash
make test-tls                       # published vectors, OpenSSL, curl, Python, Go, and what has gone wrong before
make fuzz-tls CLANG=clang-18 TLS_FUZZ_SECONDS=3600  # libFuzzer, as a stranger and as somebody who has the connection's keys
make test-baremetal-tls-wire-x86    # the image in QEMU: floods, halves of handshakes, damaged records
make test-baremetal-tls-nitro-x86   # its evidence on AWS, with a stand-in for NitroTPM, and somebody in between
make test-baremetal-tls-evidence-x86  # the same for Azure and Google
```

- On an ARM64 machine: `make test-tls fuzz-tls test-baremetal-tls-a64 test-baremetal-tls-nitro-a64`.
- `tests/tls_image.c` runs all that an image links for HTTPS as a Linux program, `tls.asm` or `tls.s` too: 32 clients at once, some of them broken, buffers that end at pages which fault, and a look for keys and requests that stay behind.  `build/tls/tls_image ROUNDS SEED`.
- `tests/tls_hostile.c` runs the same with one connection after the other and fixed random numbers, and is what the fuzzer drives.  A new input goes into `build/tls/corpus`, or by hand into `cases`.
- By hand, against an image in QEMU: `make baremetal-x86-tls BMX_ENGINE=echo`, then `python3 x86/baremetal/tests/tls_test.py https --arch x86 --efi build/x86/bm/tls-echo/BOOTX64.EFI`.  It leaves out the parts that need a model.

## What has run

- **In QEMU and as a Linux program:** everything under "Attack it", and `fuzz-tls` for ten minutes on each kind of CPU, x86-64 and ARM64, on December 27, 2026.  It found nothing.
- **On AWS's L4** (g6.xlarge, the same day): the GPU's image with Qwen3-4B, started by `tie start` as a user would.  Its evidence, a chat and the receipt passed, before and after a restart.  Refused were another machine's id, another image's digest, somebody in between with a key of their own, TLS 1.2, a wrong token, and after the restart the old certificate.  Ten damaged records ended their own connections, and nobody else's.  24 clients that said nothing kept nobody waiting, and were gone after 45 seconds.
- **On AWS's c7i.large, c8g.large (Graviton4) and c6g.large (Graviton2)**, whose random numbers came from the firmware: the CPU's images with Qwen3-0.6B.  NitroTPM's evidence named the key, and after a restart the new one.  Each gave an answer, and refused a request without the token.
- **On Google Cloud** (n2-standard-2, the same day): the x86-64 image with Qwen3-0.6B.  The console named the key of the connection, before and after a restart.  It gave an answer, and refused a request without the token, another key's pin and plain HTTP.

An earlier build ran on more machines, on the same day.  There x86-64 had AES-128-GCM, and most of `src/image.rs`, `src/pool.rs` and `src/random.rs` was assembly, once for each kind of CPU:

- **On AWS's L4 and A10G** (g6.xlarge and g5.xlarge, December 27, 2026): the GPU's image with Qwen3-4B, started by `tie start` as a user would.  Its evidence, a chat and the receipt passed.  Refused were another machine's id, another image's digest, somebody in between with a key of their own, TLS 1.2, a wrong token, and after a restart the old certificate.  Damaged records ended their own connection, and nobody else's.
- **The CPU's images on real machines,** with Qwen3-0.6B, on the same day: the ordinary one on AWS (c7i.large), where NitroTPM's evidence named its key, and on Azure (Standard_D2as_v7) and Google Cloud (n2-standard-2), where the console did.  The one for confidential VMs on Azure's AMD SEV-SNP and Google Cloud's Intel TDX, with the evidence.  Each gave an answer over the checked connection and refused a request without the token.
- **The ARM64 image on real machines,** with Qwen3-0.6B, on the same day.  On AWS's Graviton2 (c6g.large) the random numbers came from the firmware, on Graviton3 (c7g.large) and Graviton4 (c8g.large) from the CPU.  NitroTPM's evidence named the key on all three, and a restart gave a new one, which passed too.  On Azure (Standard_D2pls_v7) and on Google Cloud's Axion (c4a-standard-2, random numbers from the CPU, with a restart) the console named the key.  Each gave an answer over the checked connection and refused a request without the token.
- The first run on the L4 found a mistake in `tie start`: it asked for the evidence of an answer without the token, and gave a good server up.  `test-baremetal-tls-nitro-x86` runs `tie start` and `tie verify` to their end since then.
- **Not on a real machine:** clients that hold all the places, records of one byte, and floods.  Those ran in QEMU alone.  The L40S hasn't run an image with HTTPS, nor has Google Cloud's L4.  On Azure's Intel TDX an earlier build ran.

## Known limits

- **The key is in the same memory as everything else.**  One address space, no separation: a bug anywhere in the image that reads any address can read it.  So can the network card, the disk's controller and a GPU, on a machine that isn't a confidential VM.
- **No protection against a quantum computer of later years.**  X25519 alone: what is recorded today could be read then.
- **Not validated by FIPS 140.**  HACL\* is proven, which is something else.  Who needs the certificate puts a load balancer in front that has it, and then has plain HTTP behind it.
- **The proofs of HACL\* don't cover** the C compiler, what a vector instruction does (`libintvector.h`), our glue, nor rustls.
- **One cipher suite.**  A client without TLS 1.3, X25519, ECDSA on P-256 and ChaCha20-Poly1305 is turned away.  So a client that takes only what FIPS 140 allows can't connect.  The Python that comes with Apple's Xcode is one: its LibreSSL has no TLS 1.3.
- **The certificate tells strangers two things** before any token: the machine's address inside your network, and, but for an hour, when it started.
- **A new key at every start**, so clients have to check again after a restart.
- **Known holes** in rustls, its crates and HACL\* are looked up for every change and each night (`scripts/ci/known-holes-tls.py`).  gcc and the Rust compiler aren't.
