# Our own work on a GPU in confidential mode

A design, and the smallest proof of it, run on a card on December 23, 2026: one
encrypted copy in and out, then one kernel of ours with the right result. **No TIE
server does this yet.**

In confidential mode an NVIDIA GPU's memory is closed to the CPU, and the GPU
reads its work only from that memory. So `tieops`, which writes queues and
launch descriptors through a window into GPU memory, stops there
(docs/GPU-OPS.md, "Confidential mode"). This page says how to start work
anyway, with no NVIDIA library.

**Where it comes from.** NVIDIA's open kernel modules (MIT), 620.85.02, commit
f6913565, compared with 595.91.07: `kernel-open/nvidia-uvm` (`uvm_channel.c`,
`uvm_hopper_sec2.c`, `uvm_hopper_ce.c`, `uvm_conf_computing.c`) and
`src/nvidia` (`ccsl.c`, `kernel_channel.c`, the `conf_compute` and `spdm`
folders). Nothing was observed from CUDA. The text here is ours and the code
was written from it; one author did both, so it is not a clean room of two
teams. Method numbers and structure layouts are NVIDIA's facts, and the MIT
notice goes with whatever ships that code (`licenses/notices/nvidia-open.txt`).

## The two memories and the three channels

| memory | who can read it | what is in it |
|---|---|---|
| shared: system memory the VM opens to devices | the host, the GPU | ciphertext, tags, signatures, "done" counters |
| protected: the GPU's memory | the GPU only | weights, KV cache, programs, launch descriptors, the queues of the copy and compute channels |

A channel is a queue of pushbuffers for one engine. Which memory its queue lies
in is fixed by the hardware:

| channel | its queue | what crosses with it |
|---|---|---|
| security engine (class CBA2) | shared, and every operation signed | decrypts shared to protected, up to 2 MiB at a time, 16-byte steps; writes a 32-bit counter |
| copy engine (class CAB5, opened with keys) | protected | decrypts in, encrypts out, 32-byte steps |
| compute (class CEC0) | protected | nothing: it has no keys and cannot touch shared memory |

**May an ordinary process open them? Yes, by the source.** The class CBA2 is
marked for callers without privileges, and so is the control that returns a
channel's keys (GET_KMB, C56F010B). The driver keeps a key pair for user
processes' security-engine channels apart from the kernel's, and its memory
manager has a path for registering such a channel. What it needs first is the
GPU's ready state (`nvidia-smi conf-compute -srs 1`, root, once per boot).

## Starting work

At the start the security engine is the only way in. For each submission to
another channel the CPU encrypts three things into shared memory: the
pushbuffer, the 16 bytes around its queue entry, and the 16 bytes around the
queue's end pointer. One security-engine pushbuffer decrypts them in that order
into protected memory and raises a counter in shared memory; the CPU sees it and
rings the other channel's doorbell.

Answers come back through the copy engine. It waits for the compute channel's
semaphore in protected memory, encrypts the bytes into shared memory with a tag,
then copies a counter the CPU left in shared memory to where the CPU watches.

## Encryption, IVs, keys

- **Data**: AES-256-GCM, a key for each direction, 16-byte tags. The 96-bit IV is
  a 32-bit message count, then a 64-bit channel count, XORed with a mask from the
  driver (zero for a Blackwell copy channel). Both ends count, starting with 1;
  the IV is not sent. So a message changed, repeated, dropped or out of order
  fails, and the channel ends. On the card we ran, the GPU then had to be reset.
- **Signatures** on the security engine: HMAC-SHA-256 over the operation's
  (method, value) pairs as little-endian words, then a 256-bit nonce whose low
  192 bits count.
- **IV rotation**: at half of a channel's 2^32 messages, wait until it is idle and
  ask the driver for the next channel count (C56F010C). At 500 tokens a second
  that is every 50 days.
- **Key rotation** is the driver's: it adds up what clients report in a buffer
  given with GET_KMB (blocks of 16 bytes plus messages). At the default setting
  (attacker's advantage 2^-60) new keys are due after 24.3 billion, about 389 GB.
  It announces 16 GB before that, in the channel's third notifier; the client has
  5 seconds to finish, stop its channels (A06F0112), and take new keys. At the
  limit it kills channels that did not. The security engine's user key is shared by
  all processes on the card; a copy channel's is its own.
- **We write no cryptography.** Go's crypto/aes, crypto/cipher, crypto/hmac and
  crypto/sha256 do it, in the server.

## Go and the assembly worker

The worker keeps what it has: the driver's ioctls, memory, channels, doorbells,
pushbuffers. The Go server, already its parent, gets the keys and does the
cryptography, through one block of the VM's own (encrypted) memory that both map,
passed as a file descriptor at the start:

1. The worker opens the channels, puts each key bundle in the block, and Go takes
   and wipes it.
2. To send, the worker writes the clear bytes in the block and raises a request
   counter. Go encrypts (and signs) into the block and raises the answer counter.
   The worker copies the ciphertext to shared memory and rings.
3. To receive, the worker copies ciphertext and tag from shared memory into the
   block; Go opens them there. Nothing is read twice from shared memory.

Go never maps the GPU and the worker never computes a tag. The price is one more
copy of what crosses.

## What crosses for one token

Today the host writes a small state block (token, position), a semaphore value, a
pushbuffer, a queue entry and a pointer, and reads the next token, which the GPU
has chosen. In protected memory all but the token can stay still:

- The decode graph's descriptors, constants and pushbuffer are recorded once.
- **In: one 32-byte message** (token, position, stop) to a copy channel whose
  pushbuffer never changes: decrypt it into the state block, move the compute
  channel's end pointer, ring its doorbell from the GPU.
- **Out: one 32-byte message** (token, sequence number), by a second copy
  channel with a fixed pushbuffer, which also re-arms the first.

That is NVIDIA's own fast path (its WLC and LCIC channel pair) with the token in
place of a pushbuffer: one encryption, one decryption, no signature, no use of the
security engine, 0.2 us of a CPU's time (measured). It is not built. It needs a
fixed schedule that never runs early: a decryption of bytes not yet written would
end the channel. The simple way, every submission through the security engine,
comes first and adds about 1.2 ms a token (below): a model that makes 200 tokens a
second would make about 160. A prompt's launches are recorded per chunk today and
would cross as one batch of up to 2 MiB.

## Who is at the other end

- The driver makes the channel keys in a session (SPDM) with the GPU. The GPU signs
  the session's key exchange; the driver checks that signature with the certificate
  chain the GPU gave, but leaves the chain itself unchecked, to the verifier.
- The report `tie-attest gpu` checks is asked for inside that session, and the chain
  that comes with it is the session's. So a chain up to NVIDIA's root and a
  good report say that the keys are shared with that GPU, not with a machine in
  between. This is read from the source, not tried with a false GPU. It holds only if
  the driver in the VM is the real one, so the VM's evidence has to cover the kernel
  and its modules, not just the server and the engine it names today.
- The binding stays as it is (docs/ATTESTATION.md): the GPU signs
  SHA-256("TIE GPU nonce v1\0", SHA-256(nonce), the VM's measurements replayed),
  among them the TLS key, the receipt key and the model's hash. A receipt
  signed by that key then says: this server, in this VM, sent this model to a GPU of
  NVIDIA's in confidential mode.
- The server must refuse to load a model until the GPU's own report has passed, with
  confidential mode on, developer mode off and NVIDIA's reference values met. The
  last is not in `tie-attest` yet.
- Not covered: the host can always stop the machine, and sees sizes and times.

## What a session costs

| when | what | time |
|---|---|---|
| start | opening the driver, memory, three channels and their keys | 1.9 s, most of it the driver's |
| start | the model: encrypted by the CPU, 3.4 GB/s on one core; decrypted by one copy engine, 3.2 to 3.7 GB/s in pieces of 4 MiB, each piece's launch not counted | about 2 s for a 5 GB file if both run at once (an estimate) |
| a token, the simple way | two launches through the security engine, one answer out | 1.2 ms |
| a token, the fixed schedule | two messages of 32 bytes | not built, not measured |

The security engine is only for small things: 0.17 GB/s, and 0.58 ms for one
decryption of 64 bytes.

## The proof

`server/cmd/gpucc-probe` is a static Go program: no NVIDIA library, no C. For the
test it makes the ioctls itself. It launches one kernel whose answer is known
(`gpu/cc/page.asm`: 256 threads, thread t writes 3t + 4096), after filling the
answer's place with other bytes. `server/internal/gpucc` is the part to keep; its
tests run it against a model of the card written from this page.

Run on an RTX PRO 6000 Blackwell in a Google Cloud g4-standard-48 Confidential VM
(AMD SEV), us-central1-f, driver 595.112.07, firmware 98.02.C4.00.02,
confidential mode on, environment production, developer mode off, as an ordinary
user:

| step | result |
|---|---|
| a security-engine channel and its keys, without root | given |
| 64 bytes into protected memory by the security engine, back by the copy engine | the same |
| 4 KiB in and out by the copy engine | the same |
| the kernel | 256 of 256 right, 1.18 ms from the first byte sent to the last read |
| the secret, the code and the result searched for in shared memory | not there |
| the whole run again | right in all 10 runs whose output was kept, over 4 boots (two more were cut off by the tests of refused messages) |
| one bit of a tag changed, to the security engine | refused (Xid 60) |
| the same, to the copy engine | refused (Xid 71) |

After a refused message the program did not exit and the driver kept logging
errors; after the first, `nvidia-smi` hung too. A reset of the VM cleared it. So a host
that changes bytes can stop the service, which it can do anyway, but the server must
treat a refused message as the end of the card's session.

## Before this is more than a proof

1. Give the driver the buffer where it counts our messages, and follow its key
   rotation. Without the buffer it logs a failed assertion when a channel closes, and
   nothing would rotate the keys. IV rotation is not run either.
2. The two-message schedule for a token, with the GPU ringing the doorbell.
3. The block shared by the worker and the server, and `tieops` on protected memory:
   its launch slots and code are written through the window today.
4. Loading a model through the copy engine.
5. The order at start: report checked, then the model sent.
6. One driver (595) and one card were tried. The channel structure is different from
   driver 610 on; the probe has only the older one.
