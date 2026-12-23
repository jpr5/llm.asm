# Our own work on a GPU in confidential mode

A design, and the smallest proof of it. No TIE server does this yet.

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
rings the other channel's doorbell. Nothing about a doorbell is secret: rung
early or twice, it finds no new entry.

Answers come back through the copy engine. It waits for the compute channel's
semaphore in protected memory, encrypts the bytes into shared memory with a tag,
then copies a counter the CPU left in shared memory to where the CPU watches.

## Encryption, IVs, keys

- **Data**: AES-256-GCM, a key for each direction, 16-byte tags. The 96-bit IV is
  a 32-bit message count, then a 64-bit channel count, XORed with a mask from the
  driver (zero for a Blackwell copy channel). Both ends count, starting with 1;
  the IV is not sent. So a message changed, repeated, dropped or out of order
  fails, and the channel ends.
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

Go never maps the GPU and the worker never computes a tag. The cost is one more
copy of what crosses: nothing for a token, a few percent of a model's loading.

## What crosses for one token

Today the host writes a small state block (token, position), a semaphore value, a
pushbuffer, a queue entry and a pointer, and reads the next token, which the GPU
has chosen. In protected memory all but the token can stay still:

- The decode graph's descriptors, constants and pushbuffer are recorded once.
  Its semaphore is set and cleared by the GPU; the position is counted there.
- **In: one 32-byte message** (token, position, stop) to a copy channel whose
  pushbuffer never changes: decrypt it into the state block, move the compute
  channel's end pointer, ring its doorbell from the GPU.
- **Out: one 32-byte message** (token, sequence number), by a second copy
  channel with a fixed pushbuffer, which also re-arms the first.

That is NVIDIA's own fast path (its WLC and LCIC channel pair) with the token in
place of a pushbuffer: one encryption, one decryption, no signature, no use of the
security engine, about 0.5 us of a CPU's time. It needs a fixed schedule that never
runs early; a decryption of bytes not yet written would end the channel. The simple
way, every submission through the security engine, comes first and costs what the
proof below measured. Sampling on the CPU, if a request needs it, sends the top
candidates out in the same message. A prompt sends its token ids in one message;
its launches are recorded per chunk today (about 0.6 us each) and would cross as one
batch of up to 2 MiB.

## Who is at the other end

- The driver makes the channel keys in a session (SPDM) with the GPU. The GPU signs
  the session's key exchange; the driver checks that signature with the certificate
  chain the GPU gave, but leaves the chain itself unchecked, to the verifier.
- The report `tie-attest gpu` checks is asked for inside that session, and the chain
  that comes with it is the session's. So a chain up to NVIDIA's root and a
  good report say that the keys are shared with that GPU, not with a machine in
  between. This is read from the source; it holds as far as the driver in the VM is
  the real one, which the VM's evidence measures.
- The binding stays as it is (docs/ATTESTATION.md): the GPU signs
  SHA-256("TIE GPU nonce v1\0", SHA-256(nonce), the VM's measurements replayed),
  among them the TLS key, the receipt key and the model's hash. The VM's evidence
  measures the server, the worker and the driver. A receipt signed by that key then
  says: this server, in this VM, sent this model to a GPU of NVIDIA's in
  confidential mode.
- The server must refuse to load a model until the GPU's own report has passed, with
  confidential mode on, developer mode off and NVIDIA's reference values met. The
  last is not in `tie-attest` yet.
- Not covered: the host can always stop the machine, and sees sizes and times. One
  answer per message, padded to a fixed size, hides the token's length but not its
  time.

## What a session costs

Per start: channels and keys once, then the model encrypted on the CPU and
decrypted by a copy engine. Per token: the two messages above. The numbers the
proof gave are below.

## The proof

`server/cmd/gpucc-probe` (Go only, for the test: it makes the ioctls itself). It
opens the three channels, sends 64 bytes and 4 KiB in and back, launches one
kernel whose answer is known (`gpu/cc/page.asm`: 256 threads, thread t writes
3t + 4096), looks for clear text in shared memory, measures, and last changes one
bit of a message. `server/internal/gpucc` is the part to keep; its tests run it
against a model of the card written from this page.

Not run on a card yet.
