# Our own work on a GPU in confidential mode

A design, and a proof of it, run on a card on December 23, 2026: encrypted copies in and
out, a kernel of ours with the right result, new keys while it works, and a fixed
schedule that takes about 0.02 ms a token. **No TIE server does this yet.** A hang that we had at the start
of some sessions has not come back since we changed one thing ([below](#the-proof)).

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
  that is every 50 days.
- **Key rotation** on Blackwell is **the client's job**. The driver neither watches
  the counts nor gives notice there: its timer and its trigger exist for Hopper
  only (read in 595.91.07). So for each channel:
  1. The client counts blocks and messages for itself. For a copy channel the driver looks at
     no count. GET_KMB takes a buffer for them all the same, and on Blackwell the
     driver never gives it back: it stays mapped in the kernel after the channel is gone,
     two failed assertions a session in the log. So we hand one over for the security engine's
     channel only, where the driver reads it at the close.
  2. New keys are due after 24.3 billion blocks of
     16 bytes plus messages, about 389 GB, at the default setting (attacker's
     advantage 2^-60). `Keys.Due` says so from the lower mark the driver gives on,
     23.3 billion.
  3. With both copy channels idle, one control asks for new keys (2080111C, open to an
     ordinary user), and GET_KMB returns them. The IVs start again from zero. The old
     keys open nothing any more.

  Forced on the card: 50 key changes for both channels and 100 new IVs in one run, with right
  answers after each and an old key that opens nothing. The security engine's count buffer must be
  ordinary memory: the driver refuses one allocated as a notifier. On Hopper (H100) the driver does
  watch: it gives notice in the channel's third notifier, and the client has to stop
  and report itself idle (2080111A). That path is not built.
- **The security engine's key** is one for all user processes on the card, and NVIDIA's own
  memory manager leaves it unrotated. After the start we send nothing through that
  engine, so it stays far below the limit. Changing it works on the card
  (`-security-key`), but every other user process there would have to take the new one.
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
security engine, 0.2 us of a CPU's time (`gpucc.Turn`). Measured on the card, a whole turn
with a small kernel in it takes **0.02 ms**; the simple way, every submission through the
security engine, takes 1 to 1.2 ms ([below](#what-a-session-costs)). A model that makes 200
tokens a second would lose nearly a fifth of them the simple way, and less than one in a hundred
with the fixed schedule. A prompt's launches are recorded per chunk today and would
cross as one batch of up to 2 MiB.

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
| `google-vtpm`: Google G4 (AMD SEV without SNP) | RTX PRO 6000, g4-standard-48 | PCRs 0-9 and 11-15, the boot log, the GPU's report | Google's virtual TPM has them (PCRs 4, 8, 9), signed by Google, not by AMD | no | the sealed disk |
| `nitrotpm` (AWS Graviton) | none | PCRs, 4, 7 and 12 to pin | only as one signed file | no | |
| our bare-metal image | none: it has no NVIDIA driver | the whole image in PCR 4 | yes, there is no Linux | does not apply | |

**We build for the G4 first**, with the weaker claim, as for AWS Graviton: Google vouches for
the VM. The full chain, with Intel or AMD vouching, would need Google's
a3-highgpu-1g or Azure's NCC40ads_H100_v5. Both have an H100, on which none of this has run
and for which TIE has no kernels. That stays on paper.

The columns for PCRs and RTMRs follow [GRUB's manual](https://www.gnu.org/software/grub/manual/html_node/Measured-Boot.html),
the [Linux TPM registry](https://uapi-group.org/specifications/specs/uapi.7) and
[Google's list](https://docs.cloud.google.com/confidential-computing/confidential-vm/docs/measurement-register-contents),
and for `tdx` our own reading of an event log ([ATTESTATION.md](ATTESTATION.md)). That a UKI
lands in RTMR1 is UEFI's rule for PCR 4, not something we have seen.

## The platform for Google's G4

Built, tested in software, not yet run on a G4 as a whole. The name says who vouches: `google-vtpm`. How to use it,
and what it gives away about you, is in [ATTESTATION.md](ATTESTATION.md#google-cloud-with-an-nvidia-gpu).

**The claim: Google says that this VM booted this, and NVIDIA says that this GPU is genuine.**
The VM's memory is encrypted with AMD SEV, but AMD signs nothing, so that too is Google's word.
It catches a wrong or changed model, engine, server or driver, and anything between client
and server. It does not protect against Google. Same rank as `nitrotpm`.

```
Google's EK/AK root ─► intermediate ─► certificate of the VM's attestation key
                                          │ signs (ECDSA P-256)
                                          ▼
TPM quote  (SHA-256(nonce); PCRs 0-9, 11-15)
   ├─ PCR 0: the firmware, and Google's word that memory encryption is on
   ├─ PCR 4, 7: our one signed file (kernel, command line with the disk's root hash, initrd), Secure Boot's keys
   └─ PCR 15 = base ⊕ engine ⊕ server ⊕ manifest ⊕ model ⊕ tls ⊕ receipt
                                          │ replayed, hashed with the nonce
                                          ▼
GPU report  (signed by the GPU, certified by NVIDIA)
```

- **Server.** The quote and the events in PCR 15 are the Azure path's code. New is where the key
  comes from: Google keeps its certificate in the TPM at 0x01c10002 and the key's template at
  0x01c10003 ([Google's list](https://docs.cloud.google.com/confidential-computing/confidential-vm/docs/vtpm-nv-storage)).
  Both were there on our G4.
- **Verifier.** Google's root built in, the chain, the quote, the replay, the GPU's report over the
  same nonce. It refuses unless asked for by name (`--attest-platform google-vtpm`), and then
  opens with a warning that says whose word it is. A GPU report that is missing or bad fails.
- **Pins.** `--pcr` for 4 and 7 with [our image](#the-image-for-it); 8, 9 and 14 too on one that GRUB
  starts. Without them the driver is not covered, and the output has to say so.
- **Google's root.** `EK/AK CA Root`, valid to 2122, SHA-256
  `594759594b9b61524f6c8ef668f7177f7b9066bc0674f2f49fe9e052be78beb2`. Google's documentation names
  the places in the TPM but, as far as we found, no fingerprint. Google publishes the certificate itself in its
  open source [go-tpm-tools](https://github.com/google/go-tpm-tools/tree/main/server/ca-certs) and at
  the address its intermediates name. Both copies are the same (December 23, 2026).
  The intermediates change: the one that signed our VM's certificate is from May 2026 and not in that repository.
  So the server fetches it from the address in the certificate and sends it along.
- **SEV.** The certificate says nothing about it. By Google's source it names the zone, the project's
  number and name, the VM's number and name, a security version and whether it is production. Which
  technology is on stands in the boot log, in an event of PCR 0 (`GCE NonHostInfo`: 0 none, 1 SEV, 2
  SEV-ES, 3 TDX, 4 SEV-SNP). So the evidence carries the boot log, the verifier replays it to the
  quoted PCR 0, and fails if the log is missing or says "none".
- **Privacy.** The certificate names the Google Cloud project and the VM in clear text. Google's
  signature covers it, so it cannot be cut out. Whoever gets the evidence can read it.

What our G4 showed, with Ubuntu's stock image and driver package:

| | on December 23, 2026 | must be |
|---|---|---|
| PCRs 4, 7, 8, 9, 10, 14 | filled | |
| PCRs 11, 12, 15 | zero | 15 is TIE's |
| Secure Boot | off: a Google VM has it only if asked for | on (`--shielded-secure-boot`) |
| lockdown | none | integrity |
| unsigned modules | allowed | refused |
| `nvidia.ko` | signed by Canonical | the same, and under the disk's root hash |
| initrd | the kernel is started without one first | a measured one, to open the sealed disk |

### The image for it

Secure Boot on and unsigned modules refused is a matter of the image and of how the VM is made. The build
needs:

1. **Keys of our own.** A platform key, a key exchange key and a signing key, given to Google with the image
   (`gcloud compute images create --platform-key-file --key-exchange-key-file --signature-database-file`).
   Then the firmware starts what we signed and nothing else, not every system that
   Microsoft's key covers. The signing key stays off the build machine.
2. **One signed file** (UKI): Ubuntu's kernel, our initrd and the command line, made with `ukify`, signed, at
   `EFI/BOOT/BOOTX64.EFI`. No shim, no GRUB, so no keys an owner could add.
3. **The command line**: the root hash of the system disk, `module.sig_enforce=1`, `lockdown=integrity`.
   Fixed in the file. The stub ignores any other while Secure Boot is on.
4. **The system disk**, read-only under dm-verity, with what changes in memory only.
5. **NVIDIA's modules from Ubuntu's package.** Canonical signed them (seen on our G4) and Ubuntu's kernel
   trusts that key, so nothing of ours has to be signed again. The kernel and the module package have to be the same
   version, pinned in the build.
6. **Module loading closed** (`kernel.modules_disabled=1`) once `nvidia`, `nvidia-uvm`, the kernel's
   ECDH and ECDSA modules, the network and the disk drivers are in, before the server opens its port.
7. **No way in for root**: no SSH, no login on the serial console, no cloud-init, and **not Google's guest agent**,
   which runs scripts from the VM's metadata as root. The token and the model's address come in as data that
   the server reads.
8. **The driver's start**: `nvidia-persistenced` with UVM persistence, the module options for the key
   exchange, and the ready state, set only after the card's report has passed.
9. **For Google**: the image marked as able to do UEFI, SEV and gVNIC, and the VM made with
   `--shielded-secure-boot`.
10. **The expected values**: the build prints PCR 4 and PCR 7 into `BUILD.JSON`. A new kernel or driver is a new
    image with new values.

Not tried: any of it. The first test is whether Ubuntu's kernel, started this way, loads NVIDIA's
modules on a G4 at all.

## What a session costs

| when | what | time |
|---|---|---|
| start | opening the driver, memory, three channels and their keys | 1.9 s, most of it the driver's |
| start | the model: encrypted by the CPU, 3.4 GB/s on one core; decrypted by one copy engine, 3.2 to 3.7 GB/s in pieces of 4 MiB, each piece's launch not counted | about 2 s for a 5 GB file if both run at once (an estimate) |
| now and then | new keys for both copy channels | 5 to 14 ms, once in 389 GB |
| now and then | a new IV | 2 to 3 ms, once in 2^31 messages |

One token: 32 bytes in, a kernel of 256 threads, 32 bytes out, every answer checked.

| way | tokens | median | 99% within | worst |
|---|---|---|---|---|
| fixed schedule, the GPU rings | 3 x 20,000 | 18.3, 18.5, 20.3 us | 24.5 to 26.6 us | 2.14 ms |
| the same after new keys | 3 x 20,000 | 18.3, 18.7, 19.2 us | 22.0 to 24.3 us | 0.10 ms |
| the same, longer | 200,000 and 200,000 | 19.3 and 18.9 us | 25.8 and 23.5 us | 2.13 and 0.11 ms |
| fixed schedule, the CPU rings | 16 x 20,000 | 25.1 to 29.4 us | 32 to 47 us | 2.21 ms |
| simple way, one push | 3 x 2,000 | 0.98 ms | 0.99 to 1.03 ms | 1.59 ms |
| simple way, two pushes | 3 x 2,000 | 1.23 ms | 1.32 to 2.09 ms | 3.96 ms |

The worst case of the fixed schedule is near 2.14 ms in every run before the first key change and gone after it;
we have not looked for the reason.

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

The second run, the same day in us-central1-b, 8:21 to 8:54 am Pacific, had the count buffer, the
rotations and the fixed schedule: about 1.4 million tokens, all right.

**A refused message ends the card's session, and nothing we tried saves it.** The driver
stays in its error handling, whether the program first resets the channel or only stops it. A
normal run after it does not start. The VM needs a reset, about 50 seconds until the card is ready
again. A host that changes bytes can so stop the service, which it can do anyway.

The program itself always ends. It works in a child process, with a parent that only watches,
says which channel ended and what the driver's notifier holds, and stops waiting for the
driver after 20 seconds: 27 to 31 seconds in all. Exit codes: 0 all right, 1 a failure, 3 the
card's session is lost. The child stays in the driver, using a CPU, until the reset. It holds
nothing of the caller's open; the first version did, and a caller that read its output waited.

**A hang, and what makes it go away.** With the count buffers for the copy channels (above), the card
sometimes hung at the start of a session: the security engine stopped answering within the first few
messages, once inside NVIDIA's own setup, before we had sent any. It happened only after a long run
(20,000 tokens or more, with key changes): 7 of 30 such starts, and none of the 41 after a short run or
the first after a boot. The driver logs no error of its own before it.

| December 23, 2026 | starts after a long run | hung |
|---|---|---|
| with count buffers for the copy channels (8:22 to 8:52 am) | 26 | 6 |
| without them (9:10 to 9:12 am) | 20 | 0 |
| with them again, the same boot (9:15 am) | 4 | 1 |

By chance alone a result this clear comes about once in 50 times, so this is strong evidence and
not proof. We leave the buffers out; on Blackwell the driver has no use for them. **Why** a buffer that stays
mapped stops the security engine, and why only after long runs, we do not know. The first suspect, the
card dropping its clocks, looks innocent: one session rested eight times for 20 seconds, the stall of 2.1 ms
that we take for the clocks going up came back after each rest, and every answer was right, the security
engine's in 0.55 ms. We did not read the clocks, and the test with locked clocks was not run, as there was no
hang left to explain.

## Before this is more than a proof

1. More long runs, to be sure that the hang is gone.
2. The platform for Google's G4 on a real one; the sealed disk.
3. The block shared by the worker and the server, and `tieops` on protected memory:
   its launch slots and code are written through the window today.
4. Loading a model through the copy engine.
5. The order at start: report checked, then the model sent.
6. One driver (595) and one card were tried. The channel structure is different from
   driver 610 on; the probe has only the older one. Hopper needs its own key rotation.
