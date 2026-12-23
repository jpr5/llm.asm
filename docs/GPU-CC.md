# Our own work on a GPU in confidential mode

A design, and the smallest proof of it, run on a card on December 23, 2026: one
encrypted copy in and out, then one kernel of ours with the right result. **No TIE
server does this yet.** The rotation of IVs and keys, the fixed schedule for a token and
the clean end after a refused message are built since, and so far tested only
against a model of the card in software. They are marked "not run on a card" below.

In confidential mode an NVIDIA GPU's memory is closed to the CPU, and the GPU
reads its work only from that memory. So `tieops`, which writes queues and
launch descriptors through a window into GPU memory, stops there
(docs/GPU-OPS.md, "Confidential mode"). This page says how to start work
anyway, with no NVIDIA library.

**Where it comes from.** NVIDIA's open kernel modules (MIT), 620.85.02, commit
f6913565, compared with 595.91.07: `kernel-open/nvidia-uvm` (`uvm_channel.c`,
`uvm_hopper_sec2.c`, `uvm_hopper_ce.c`, `uvm_conf_computing.c`) and
`src/nvidia` (`ccsl.c`, `kernel_channel.c`, the `conf_compute` and `spdm`
folders). Nothing was observed from CUDA. The text and the code are ours, written after reading
that source. Method numbers and structure layouts are NVIDIA's facts, and the MIT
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
  that is every 50 days. Built, not run on a card.
- **Key rotation** on Blackwell is **the client's job**. The driver neither watches
  the counts nor gives notice there: its timer and its trigger exist for Hopper
  only (read in 595.91.07). So for each channel:
  1. With GET_KMB the client hands the driver a small buffer: four 64-bit counts,
     messages and bytes, for each direction. The driver sets it to zero whenever it
     gives keys, and reads it when the channel closes. Without it the driver logs a
     failed assertion there.
  2. The client adds every message to it. New keys are due after 24.3 billion blocks of
     16 bytes plus messages, about 389 GB, at the default setting (attacker's
     advantage 2^-60). `Keys.Due` says so from the lower mark the driver gives on,
     23.3 billion.
  3. With both copy channels idle, one control asks for new keys (2080111C, open to an
     ordinary user), and GET_KMB returns them. The IVs start again from zero. The old
     keys open nothing any more.

  Built, not run on a card. On Hopper (H100) the driver does watch: it gives notice in the
  channel's third notifier, and the client has to stop and report itself idle
  (2080111A). That path is not built.
- **The security engine's key** is one for all user processes on the card, and NVIDIA's own
  memory manager leaves it unrotated. After the start we send nothing through that
  engine, so it stays far below the limit.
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
has chosen. In protected memory all but the token can stay still, on three channels
whose queues hold the same entry in every place:

1. **In: one 32-byte message** (token, position, stop). The CPU encrypts it and rings
   the *message channel*. Its fixed pushbuffer decrypts it into the state block, moves
   the ends of the other two queues on by one, and rings their doorbells.
2. The *compute channel* runs the launch and raises a semaphore in protected memory.
3. **Out: one 32-byte message** (token, sequence number). The *answer channel*, a
   second copy channel in the same group, waits for that semaphore, clears it,
   encrypts the answer, moves the end of the message channel's queue on, and says
   "done".

It never runs early: the message channel's queue always ends one entry ahead, but
nobody has rung for that entry, and only the CPU does, after the message is there. The
GPU rings through a mapping of the doorbell page (class C661). If a driver does not
give that mapping, the CPU rings all three.

That is NVIDIA's own fast path (its WLC and LCIC channel pair) with the token in
place of a pushbuffer: one encryption, one decryption, no signature, no use of the
security engine, 0.2 us of a CPU's time (measured). **It is built
(`gpucc.Turn`) and not run on a card**, so there is no time for it yet. The simple way,
every submission through the security engine, adds about 1.2 ms a token (below): a
model that makes 200 tokens a second would make about 160. A prompt's launches are
recorded per chunk today and would cross as one batch of up to 2 MiB.

## Who is at the other end

- The driver makes the channel keys in a session (SPDM) with the GPU. The GPU signs
  the session's key exchange; the driver checks that signature with the certificate
  chain the GPU gave, but leaves the chain itself unchecked, to the verifier.
- The report `tie-attest gpu` checks is asked for inside that session, and the chain
  that comes with it is the session's. So a chain up to NVIDIA's root and a
  good report say that the keys are shared with that GPU, not with a machine in
  between. This is read from the source, not tried with a false GPU. It holds only if
  the driver in the VM is the real one: see the next section.
- The binding stays as it is (docs/ATTESTATION.md): the GPU signs
  SHA-256("TIE GPU nonce v1\0", SHA-256(nonce), the VM's measurements replayed),
  among them the TLS key, the receipt key and the model's hash. A receipt
  signed by that key then says: this server, in this VM, sent this model to a GPU of
  NVIDIA's in confidential mode.
- The server must refuse to load a model until the GPU's own report has passed, with
  confidential mode on, developer mode off and NVIDIA's reference values met. The
  last is not in `tie-attest` yet.
- Not covered: the host can always stop the machine, and sees sizes and times.

## What the VM's evidence must add

The driver, not the server, checks the GPU's signature and holds the session's keys. A
changed driver could talk to a false GPU and hand over a true report. So the VM's
evidence has to show which kernel ran and which modules of NVIDIA's were in it.
**No platform of ours shows the modules today.**

These have to be measured before they run. In TPM terms (PCRs), and Intel's (RTMRs):

| | what | started by GRUB | one signed file (UKI) | Intel TDX |
|---|---|---|---|---|
| 1 | boot loader; Secure Boot on, its keys, the owner's added keys | PCR 4, 7, 14 | PCR 4, 7, 14 | RTMR0, RTMR1 |
| 2 | the kernel | PCR 9 | PCR 4 | RTMR2; UKI: RTMR1 |
| 3 | its command line | PCR 8 | in the file: PCR 4; added to it: PCR 12 | RTMR2; UKI: RTMR1 |
| 4 | the initrd | PCR 9 | PCR 4 | RTMR2; UKI: RTMR1 |
| 5 | `nvidia.ko`, `nvidia-uvm.ko`, and any other module loaded, such as the kernel's ECDH and ECDSA modules that the driver uses | see below | see below | see below |
| 6 | the files that set the driver's options (`/etc/modprobe.d`), NVIDIA's root programs (`nvidia-persistenced`, `nvidia-modprobe`), whatever starts the server | see below | see below | see below |

Rows 5 and 6 lie on the disk, which nothing measures by itself. Two ways:

- **A sealed disk (our choice).** The system disk is read-only under dm-verity, and its root
  hash stands on the command line. Row 3 then covers rows 5 and 6 with one value, and
  the build that makes the image can print it, as `BUILD.JSON` does for the bare-metal
  images today.
- **A log of each file (IMA).** With `ima_policy=tcb` on the command line, the kernel measures each
  module, program and file that root reads into PCR 10. Any Ubuntu image can do it.
  But the order changes from boot to boot, so the evidence has to carry the log, and
  the verifier needs a list of good hashes. The kernel puts it into a TPM only; we know
  of no way into an RTMR but to write one from user space (kernel 6.16 or later).

Either way, three more things:

- `module.sig_enforce=1` and `lockdown=integrity` on the command line, and
  `kernel.modules_disabled=1` once the driver is loaded: otherwise root can add a module
  after the evidence was made. A signature alone is not enough. It says that Canonical
  built the module, not which version, and an old one with a known hole is signed too.
- No root shell in the VM. Root can read the server's memory without touching the driver.
- The driver's version, from the evidence, held against NVIDIA's security bulletins.

The GPU's own firmware (`gsp_*.bin`) needs none of this: the GPU checks its signature, and its
report covers it.

What each platform shows today:

| platform | a GPU that can do it | its evidence now | kernel, command line, initrd | NVIDIA's modules | to add |
|---|---|---|---|---|---|
| `tdx` (Google) | H100, a3-highgpu-1g | MRTD, RTMR0-3 | **yes**, RTMR2 (`--rtmr 2=HEX`) for kernel and command line. The initrd too by GRUB's rules, still to be checked in the event log | no | the sealed disk. The evidence keeps its form |
| `azure-sev-snp` | H100, NCC40ads_H100_v5 | PCRs 0-7 and 15 | kernel and initrd only if the image starts them as one signed file, which [Canonical says](https://discourse.ubuntu.com/t/ubuntu-22-04-kernel-update-impact-on-azure-cvms/48245) of its images for these VMs and we have not checked; an added command line no | no | PCRs 8-14 in the quote (`QuotedPCRs`) and in the verifier, and the sealed disk |
| `azure-tdx` | none we know of | the same | the same | no | the same |
| `sev-snp` (AWS, Google) | none | the firmware's launch measurement | no | no | there is no register to put it in |
| none yet: Google G4 (AMD SEV without SNP) | RTX PRO 6000, g4-standard-48 | TIE has no platform for it | Google's virtual TPM has the PCRs, signed by Google, not by AMD | no | a new platform with a weaker promise: "Google says so" |
| `nitrotpm` (AWS Graviton) | none | PCRs, 4, 7 and 12 to pin | only as one signed file | no | |
| our bare-metal image | none: it has no NVIDIA driver | the whole image in PCR 4 | yes, there is no Linux | does not apply | |

So the first machine on which the whole chain can hold is Google's a3-highgpu-1g, then
Azure's NCC40ads_H100_v5. Both have an H100, on which none of this has run and for which TIE
has no kernels. The card we have used (G4) is right for building it, but not for the full
claim.

The columns for PCRs and RTMRs follow [GRUB's manual](https://www.gnu.org/software/grub/manual/html_node/Measured-Boot.html),
the [Linux TPM registry](https://uapi-group.org/specifications/specs/uapi.7) and
[Google's list](https://docs.cloud.google.com/confidential-computing/confidential-vm/docs/measurement-register-contents),
and for `tdx` our own reading of an event log ([ATTESTATION.md](ATTESTATION.md)). That a UKI
lands in RTMR1 is UEFI's rule for PCR 4, not something we have seen.

## What a session costs

| when | what | time |
|---|---|---|
| start | opening the driver, memory, three channels and their keys | 1.9 s, most of it the driver's |
| start | the model: encrypted by the CPU, 3.4 GB/s on one core; decrypted by one copy engine, 3.2 to 3.7 GB/s in pieces of 4 MiB, each piece's launch not counted | about 2 s for a 5 GB file if both run at once (an estimate) |
| a token, the simple way | two launches through the security engine, one answer out | 1.2 ms |
| a token, the fixed schedule | two messages of 32 bytes | built, not measured |

The security engine is only for small things: 0.17 GB/s, and 0.58 ms for one
decryption of 64 bytes.

## The proof

`server/cmd/gpucc-probe` is a static Go program: no NVIDIA library, no C. For the
test it makes the ioctls itself. It launches one kernel whose answer is known
(`gpu/cc/page.asm`: 256 threads, thread t writes 3t + 4096), after filling the
answer's place with other bytes. `server/internal/gpucc` is the part to keep; its
tests run it against a model of the card written from this page
(`gpucctest`), which refuses a wrong tag, IV, signature, alignment or kind of memory as
the card does.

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

The program now works in a child process, with a parent that only watches. On a refused
message the child says which channel ended and what the driver's notifier holds, stops
its channels and frees them, each step timed. If it stays stuck in the driver, the parent
stops waiting after 20 seconds, prints the last step and whether the card needs a reset, and
ends. Exit codes: 0 all right, 1 a failure, 3 the card's session is lost. Whether stopping the
channels first spares the reset is **not known until it runs on a card**.

## Before this is more than a proof

1. Run on a card what is built: the count buffer, IV and key rotation, the fixed
   schedule with its time per token, the end after a refused message.
2. The sealed disk and the evidence for it, above.
3. The block shared by the worker and the server, and `tieops` on protected memory:
   its launch slots and code are written through the window today.
4. Loading a model through the copy engine.
5. The order at start: report checked, then the model sent.
6. One driver (595) and one card were tried. The channel structure is different from
   driver 610 on; the probe has only the older one. Hopper needs its own key rotation.
